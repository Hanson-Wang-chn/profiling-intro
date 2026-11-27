"""
================================================================================
extras/05_compile_modes_and_dynamic_shapes.py
进阶实验 5：解开第 1 篇与第 2 篇留下的两大课后悬念
================================================================================

本脚本把前两篇博客里提到的两个「思考题 / 课后练习」用可运行的代码直接验证给你看：

  实验 A（呼应第 1 篇 TIP 练习）：
      第 1 篇结尾问：单算子下 `torch.compile` 的 CPU 开销反而变高了，哪个 `mode`
      能压低 CPU 调度开销？
      答案：`mode="reduce-overhead"`（底层启用 **CUDA Graphs**）！
      原理：把一整串 CUDA 内核发射动作录制成一张「GPU 执行图」，之后每轮 CPU 只需
      调用一次 `cudaGraphLaunch` 就能整包重放，彻底甩掉逐算子派发与大部分 Python 开销。

  实验 B（呼应第 2 篇结尾的核心工程取舍）：
      第 2 篇说：`torch.compile` 针对「静态形状」特化，一旦 batch/seq 发生变化就会
      重新追踪和编译；而手写内核 `LigerGEGLUMLP` 无需编译即可通吃任意动态形状。
      这里我们依次喂入 4 种不同序列长度 (128 -> 256 -> 512 -> 192)，现场计时对比：
        1) `torch.compile(mlp)`（静态特化：每次遇到新形状都会暴涨一次编译延迟！）
        2) `torch.compile(mlp, dynamic=True)`（符号动态形状：减少重编译）
        3) `LigerGEGLUMLP`（手写融合内核：零重编译，全程毫秒级稳态！）

用法：
    .venv/bin/python extras/05_compile_modes_and_dynamic_shapes.py
"""

import argparse
import os
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(REPO_DIR / ".cache" / "huggingface"))

import torch
import torch.nn as nn
from torch.nn import functional as F
from kernels import get_kernel


class SimpleGeGLUMLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


def run_lab_a_compile_modes(trace_dir: str):
    """实验 A：在开销受限的小矩阵 (64×64) 上对比 eager / default / reduce-overhead (CUDA Graphs)。"""
    print("=" * 84)
    print("【实验 A】破解第 1 篇课后题：用 torch.compile(mode='reduce-overhead') 压低 CPU 派发开销")
    print("=" * 84)

    device = "cuda"
    dtype = torch.bfloat16
    size = 64
    x = torch.randn(size, size, device=device, dtype=dtype)
    w = torch.randn(size, size, device=device, dtype=dtype)
    b = torch.randn(size, size, device=device, dtype=dtype)

    # 连续做 8 次小矩阵乘加，放大 CPU 派发瓶颈，让 CUDA Graphs 效果一目了然
    def small_chain(x, w, b):
        out = x
        for _ in range(8):
            out = torch.add(torch.matmul(out, w), b)
        return out

    os.makedirs(trace_dir, exist_ok=True)
    modes = [
        ("eager", None),
        ("compile_default", "default"),
        ("compile_reduce_overhead", "reduce-overhead"),
    ]

    print(f"  {'模式':<26} {'稳态墙钟耗时 / iter':>22}  {'说明'}")
    print("  " + "-" * 78)

    for name, mode in modes:
        torch._dynamo.reset()
        fn = small_chain if mode is None else torch.compile(small_chain, mode=mode)

        # 预热（reduce-overhead 会在预热期间录制 CUDA Graph）
        for _ in range(5):
            if mode == "reduce-overhead":
                torch.compiler.cudagraph_mark_step_begin()
            with torch.no_grad():
                _ = fn(x, w, b)
        torch.cuda.synchronize()

        # 正式计时（取 200 次均值以获得稳定墙钟耗时）
        iters = 200
        t0 = time.perf_counter()
        for _ in range(iters):
            if mode == "reduce-overhead":
                torch.compiler.cudagraph_mark_step_begin()
            with torch.no_grad():
                _ = fn(x, w, b)
        torch.cuda.synchronize()
        avg_us = (time.perf_counter() - t0) * 1e6 / iters

        # 同时导出一份小轨迹，方便去 Perfetto 里亲眼看 cudaGraphLaunch！
        schedule = torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=schedule,
        ) as prof:
            for _ in range(5):
                if mode == "reduce-overhead":
                    torch.compiler.cudagraph_mark_step_begin()
                with torch.profiler.record_function(f"chain_{name}"), torch.no_grad():
                    _ = fn(x, w, b)
                prof.step()
        torch.cuda.synchronize()
        trace_path = os.path.join(trace_dir, f"labA_{name}.json")
        prof.export_chrome_trace(trace_path)

        note = {
            "eager": "每轮逐个从 CPU 发射 16 个内核，明显开销受限",
            "compile_default": "有 Dynamo/Inductor 固定帧，小算子收益有限",
            "compile_reduce_overhead": "启用 CUDA Graphs (cudaGraphLaunch)，大幅削减 CPU 发射开销",
        }[name]
        print(f"  {name:<26} {avg_us:>19.1f} µs  {note}")

    print(f"\n  轨迹已保存到 {trace_dir}/labA_*.json，可用 tools/analyze_trace.py 查看 cudaGraphLaunch 计数！\n")


def run_lab_b_dynamic_shapes():
    """实验 B：动态改变序列长度，直击 torch.compile 重编译代价 vs Liger 零重编译优势。"""
    print("=" * 84)
    print("【实验 B】验证第 2 篇工程取舍：动态形状下 torch.compile 重编译 vs Liger 手写融合内核")
    print("=" * 84)

    device = "cuda"
    dtype = torch.bfloat16
    batch, dim, hidden = 32, 768, 3072
    seq_schedule = [128, 128, 256, 256, 512, 512, 192, 192]

    inputs = {s: torch.randn(batch, s, dim, device=device, dtype=dtype) for s in set(seq_schedule)}

    # 1) 静态编译版 SimpleGeGLUMLP（默认 dynamic=False）
    torch._dynamo.reset()
    mlp_static = torch.compile(SimpleGeGLUMLP(dim, hidden).to(device, dtype=dtype).eval())

    # 2) 动态符号编译版 SimpleGeGLUMLP（dynamic=True）
    mlp_dynamic = torch.compile(SimpleGeGLUMLP(dim, hidden).to(device, dtype=dtype).eval(), dynamic=True)

    # 3) 手写融合版 LigerGEGLUMLP
    class Config:
        hidden_size = dim
        intermediate_size = hidden
        hidden_act = "gelu_pytorch_tanh"

    liger_cls = get_kernel("kernels-community/liger-kernels", version=1).layers.LigerGEGLUMLP
    mlp_liger = liger_cls(Config()).to(device, dtype=dtype).eval()
    # 先给 Liger 做 1 次通用预热（仅首次 Triton JIT，后续任意形状都不再重编译）
    with torch.no_grad():
        _ = mlp_liger(torch.randn(batch, 64, dim, device=device, dtype=dtype))
    torch.cuda.synchronize()

    def bench_one(model, x):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(x)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3  # ms

    print(f"  按顺序喂入不同序列长度（同一长度连跑 2 次：第 1 次看是否触发重编译，第 2 次看稳态耗时）：\n")
    print(f"  {'轮次':>4}  {'seq':>5}  {'compile(static)':>18}  {'compile(dynamic=True)':>22}  {'LigerGEGLUMLP':>16}")
    print("  " + "-" * 74)
    for idx, seq in enumerate(seq_schedule, 1):
        x = inputs[seq]
        t_static = bench_one(mlp_static, x)
        t_dyn = bench_one(mlp_dynamic, x)
        t_liger = bench_one(mlp_liger, x)
        print(f"  {idx:>4d}  {seq:>5d}  {t_static:>15.2f} ms  {t_dyn:>19.2f} ms  {t_liger:>13.2f} ms")

    print("\n  观察结论：")
    print("    1. compile(static) 每次遇到新 seq 都会触发 Dynamo 重新编译（数百~数千 ms 尖峰），")
    print("       但第二次遇到相同形状时命中缓存，立刻回落到 < 1 ms；")
    print("    2. compile(dynamic=True) 仅首次泛化编译较慢，之后换新 seq 也能复用同一套动态内核；")
    print("    3. LigerGEGLUMLP 无需等待编译器，面对线上变长请求全程保持亚毫秒级稳定延迟！")
    print("=" * 84)


def main():
    p = argparse.ArgumentParser(description="进阶实验 5: compile mode (CUDA Graphs) 与动态形状重编译对比")
    p.add_argument("--trace_dir", default="./traces/05_compile_modes", help="实验 A 轨迹输出目录")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU。")

    run_lab_a_compile_modes(args.trace_dir)
    run_lab_b_dynamic_shapes()


if __name__ == "__main__":
    main()
