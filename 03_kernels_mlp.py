"""
================================================================================
03_kernels_mlp.py — PyTorch 性能剖析第 2 课（下）：手工调优内核 (LigerGEGLUMLP)
================================================================================

对应教程：
    PyTorch 性能剖析（第 2 部分）：从 nn.Linear 到融合 MLP
    https://huggingface.co/blog/zh/torch-mlp-fusion

核心学习目标：
    1. 理解 Hugging Face `kernels` 库的价值：
       将「编译与分发」从用户本机移走，通过 get_kernel(..., version=1) 下载
       版本固定、预构建好的内核包，无需用户折腾 nvcc/依赖版本。
    2. 对比「手写融合 Triton 内核 (Liger)」与「编译器自动融合 (torch.compile)」：
       - 两者都将 gelu(g) * u 融合成了单个 Triton 内核，省去中间张量往返 HBM；
       - Liger 内核不需要编译器：没有 TorchDynamo Cache Lookup、没有 guard 校验、
         没有 AOTDispatcher prologue，也完全没有动态形状触发重编译的风险；
       - 工程取舍：torch.compile 针对「单一静态形状」深度特化，在固定形状下可能快几微秒；
         Liger 是「通用高性能内核」，一套启动参数直接通吃任意变化的 batch/seq 形状。

常用实验命令：
    # 实验 1：运行 LigerGEGLUMLP（从 HF Hub 加载预构建手写融合内核）
    .venv/bin/python 03_kernels_mlp.py --batch 64 --seq 128 --dim 768 --hidden 3072

    # 实验 2：同时验证 LigerGEGLUMLP 与 PyTorch Eager 版本的数值等价性
    .venv/bin/python 03_kernels_mlp.py --batch 64 --seq 128 --dim 768 --hidden 3072 --verify

    # 进阶对比：把 LigerGEGLUMLP 再包一层 torch.compile（看看 CPU 视图链是否也会被简化）
    .venv/bin/python 03_kernels_mlp.py --batch 64 --seq 128 --dim 768 --hidden 3072 --compile
"""

import argparse
import os
from pathlib import Path

# ------------------------------------------------------------------------------
# 重要环保设计：默认将 Hugging Face 缓存目录固定在本仓库的 .cache/huggingface 下，
# 避免污染用户家目录 (~/.cache)，满足「不修改当前目录之外的文件」的要求。
# 注意：必须在 import kernels / huggingface_hub 之前设置 HF_HOME。
# ------------------------------------------------------------------------------
REPO_DIR = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(REPO_DIR / ".cache" / "huggingface"))

import torch
import torch.nn as nn
from torch.nn import functional as F
from kernels import get_kernel


def verify_against_eager(liger_mlp: nn.Module, x: torch.Tensor):
    """使用完全相同的权重，验证 Liger 融合内核的输出与手写 PyTorch Eager 数值一致。"""
    with torch.no_grad():
        y_liger = liger_mlp(x)
        # 复用 liger_mlp 的三组权重手算一次标准 GeGLU
        g = liger_mlp.gate_proj(x)
        u = liger_mlp.up_proj(x)
        y_ref = liger_mlp.down_proj(F.gelu(g, approximate="tanh") * u)
        max_diff = (y_liger - y_ref).abs().max().item()
        mean_diff = (y_liger - y_ref).abs().mean().item()
    print(f"[数值校验] LigerGEGLUMLP vs Eager: max_abs_diff={max_diff:.6f}, mean_abs_diff={mean_diff:.6f} (bf16 精度下属正常误差)")


def main():
    p = argparse.ArgumentParser(description="Part 2c: 剖析 Hugging Face Kernels Hub 的 LigerGEGLUMLP")
    p.add_argument("--batch", type=int, default=64, help="Batch size (默认: 64)")
    p.add_argument("--seq", type=int, default=128, help="序列长度 (默认: 128)")
    p.add_argument("--dim", type=int, default=768, help="模型隐藏维 (默认: 768)")
    p.add_argument("--hidden", type=int, default=3072, help="MLP 中间维 (默认: 3072)")
    p.add_argument("--compile", action="store_true", help="对 LigerGEGLUMLP 叠加 torch.compile")
    p.add_argument("--verify", action="store_true", help="验证与 Eager SimpleGeGLUMLP 的输出数值一致性")
    p.add_argument("--trace_dir", default="./traces/03_kernels_mlp", help="输出目录")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU。")

    device = "cuda"
    x = torch.randn(args.batch, args.seq, args.dim, device=device, dtype=torch.bfloat16)

    # LigerGEGLUMLP 按 Hugging Face transformers 的 config 风格接收超参数
    class Config:
        hidden_size = args.dim
        intermediate_size = args.hidden
        hidden_act = "gelu_pytorch_tanh"

    # 从 Hugging Face Hub 拉取版本固定 (version=1) 的 liger-kernels 并缓存到本地 .cache/
    # 其内部直接封装了手写 Triton 内核 `_geglu_tanh_forward_kernel`，一次完成 gelu(gate) * up
    kernels_layers = get_kernel("kernels-community/liger-kernels", version=1).layers
    kernels_geglu_mlp = kernels_layers.LigerGEGLUMLP(Config()).to(
        device=device, dtype=torch.bfloat16
    ).eval()

    if args.verify:
        verify_against_eager(kernels_geglu_mlp, x)

    fwd = torch.compile(kernels_geglu_mlp) if args.compile else kernels_geglu_mlp

    def step():
        # 自定义标签设为 kernels_mlp_fwd，便于与 03_simple_mlp.py 的 mlp_fwd 区分对比
        with torch.profiler.record_function("kernels_mlp_fwd"), torch.no_grad():
            return fwd(x)

    # 预热 3 轮（包含 Triton 内核首次 JIT 编译与 cuBLAS 初始化）
    for _ in range(3):
        step()
    torch.cuda.synchronize()

    os.makedirs(args.trace_dir, exist_ok=True)
    compile_tag = "compile" if args.compile else "eager"
    tag = f"{args.batch}_{args.seq}_{args.dim}_{args.hidden}_{compile_tag}"

    table_path = os.path.join(args.trace_dir, f"{tag}.txt")
    trace_path = os.path.join(args.trace_dir, f"{tag}.json")

    schedule = torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1)
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        schedule=schedule,
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        for _ in range(5):
            step()
            prof.step()
    torch.cuda.synchronize()

    prof.export_chrome_trace(trace_path)
    table_str = prof.key_averages().table(sort_by="cuda_time_total", row_limit=15)
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(table_str + "\n")

    print(f"[03_kernels_mlp] GPU: {torch.cuda.get_device_name(0)} | tag={tag}")
    print(f"  -> 轨迹已保存: {trace_path}")
    print(f"  -> 表格已保存: {table_path}")
    print("\n" + table_str)


if __name__ == "__main__":
    main()
