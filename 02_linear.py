"""
================================================================================
02_linear.py — PyTorch 性能剖析第 2 课（上）：从手写 matmul+add 到 nn.Linear
================================================================================

对应教程：
    PyTorch 性能剖析（第 2 部分）：从 nn.Linear 到融合 MLP
    https://huggingface.co/blog/zh/torch-mlp-fusion

核心学习目标：
    1. 理解 nn.Linear(in_dim, out_dim, bias=True) 的底层执行路径：
       y = x @ W.T + b
       对应 CPU 调度链：aten::linear -> aten::t -> aten::addmm。
    2. 理解「视图 (view) 与步长 (stride)」：
       aten::t 仅在 CPU 上修改张量的 shape/stride 元数据，绝不搬运显存数据，
       因此不启动任何 GPU 内核（表格中 CUDA 耗时为 0.000us）。
    3. 理解 GEMM Epilogue（收尾阶段）：
       为什么没有单独的 aten::add？因为偏置加法被折叠进了 cuBLAS GEMM 内核的
       写回阶段（epilogue），避免把中间矩阵写回 HBM 再读出来做加法。
    4. 学会像看指纹一样读 GPU 内核名中的布局后缀（如 _tn / _nn / NT）：
       GEMM 内核直接按转置后的步长读取权重，所以无需真正转置显存数据。
    5. 验证「单层 nn.Linear 上 --compile 几乎不加速 GPU」：
       GPU 内核与 Eager 逐字节相同；compile 仅消除了 CPU 上 aten::t 的视图账本开销，
       同时引入了 TorchDynamo/Inductor 的固定调度开销。

常用实验命令：
    # 概念小实验：先直观验证张量转置 (M.t()) 只改 stride 不改内存（对应教程内联代码）
    .venv/bin/python 02_linear.py --demo_stride

    # 实验 1：Eager 模式 nn.Linear（与教程默认参数一致）
    .venv/bin/python 02_linear.py --batch 1024 --in_dim 32 --out_dim 64

    # 实验 2：启用 --compile 对比（观察 aten::t 消失，但 GPU GEMM 内核完全不变）
    .venv/bin/python 02_linear.py --batch 1024 --in_dim 32 --out_dim 64 --compile

    # 拓展对比：关闭 bias（观察调度从 aten::addmm 变为 aten::mm）
    .venv/bin/python 02_linear.py --batch 1024 --in_dim 32 --out_dim 64 --no_bias
"""

import argparse
import os
import torch
from torch import nn


def run_stride_view_demo():
    """复现教程第 2 部分中讲解 stride（步长）与 view（视图）的经典示例。"""
    print("=" * 72)
    print("【概念演示】为什么 aten::t（转置）不启动 GPU 内核？—— Stride 与 View")
    print("=" * 72)

    m = torch.tensor([[0, 1], [2, 3], [4, 5]])
    t = m.t()  # 转置

    print(f"原矩阵 M:\n{m}")
    print(f"  M.shape = {tuple(m.shape)}, M.stride() = {m.stride()}, data_ptr = {hex(m.data_ptr())}")
    print("  解释：步长 (2, 1) 表示向下跨一行跳 2 个元素，向右跨一列跳 1 个元素。\n")

    print(f"转置矩阵 T = M.t():\n{t}")
    print(f"  T.shape = {tuple(t.shape)}, T.stride() = {t.stride()}, data_ptr = {hex(t.data_ptr())}")
    print(f"  T 与 M 是否共享同一块底层内存? -> {t.data_ptr() == m.data_ptr()} (True! 零拷贝!)")
    print(f"  T.is_contiguous() = {t.is_contiguous()} (False，因为按行读现在要跨步长 2)\n")

    # 只有强制 flatten / contiguous 物化时，才会真正重排内存中的数字
    flat = t.flatten()
    print(f"强制物化 T.flatten() = {flat.tolist()}")
    print(f"  flat.data_ptr = {hex(flat.data_ptr())} (新地址，此时才发生了数据拷贝重排)")
    print("=" * 72 + "\n")


def main():
    p = argparse.ArgumentParser(description="Part 2a: 剖析单个 nn.Linear 层 (Eager vs Compile)")
    p.add_argument("--batch", type=int, default=1024, help="输入样本数 M (默认: 1024)")
    p.add_argument("--in_dim", type=int, default=32, help="输入特征维 K (默认: 32)")
    p.add_argument("--out_dim", type=int, default=64, help="输出特征维 N (默认: 64)")
    p.add_argument("--no_bias", action="store_true", help="关闭 bias，对比 aten::mm 与 aten::addmm")
    p.add_argument("--compile", action="store_true", help="使用 torch.compile 编译 nn.Linear")
    p.add_argument("--demo_stride", action="store_true", help="运行 stride/view 零拷贝演示后继续剖析")
    p.add_argument("--trace_dir", default="./traces/02_linear", help="输出目录")
    args = p.parse_args()

    if args.demo_stride:
        run_stride_view_demo()

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU。")

    device = "cuda"
    use_bias = not args.no_bias

    # 输入 x: [batch, in_dim]
    x = torch.randn(args.batch, args.in_dim, device=device, dtype=torch.bfloat16)

    # nn.Linear 内部存储的 weight 形状是 [out_dim, in_dim]（注意不是 [in_dim, out_dim]！）
    # 因此前向计算 y = x @ weight.T + bias 时，必然要先对 weight 做一次逻辑转置 (aten::t)
    linear_layer = nn.Linear(args.in_dim, args.out_dim, bias=use_bias).to(
        device, dtype=torch.bfloat16
    )
    linear_layer.eval()

    print(f"weight.shape = {tuple(linear_layer.weight.shape)} (存储为 [out_dim, in_dim]，计算时需转置)")
    print(f"bias.shape   = {tuple(linear_layer.bias.shape) if use_bias else None}")

    fwd = torch.compile(linear_layer) if args.compile else linear_layer

    def step():
        # 使用 torch.no_grad() 模拟推理场景，关闭自动求导图构建开销
        with torch.profiler.record_function("linear_fwd"), torch.no_grad():
            return fwd(x)

    # 剖析前手动预热 3 轮，并同步 GPU，避免把首次编译/cuBLAS 初始化混入轨迹
    for _ in range(3):
        step()
    torch.cuda.synchronize()

    os.makedirs(args.trace_dir, exist_ok=True)
    compile_tag = "compile" if args.compile else "eager"
    bias_suffix = "_nobias" if not use_bias else ""
    tag = f"{args.batch}_{args.in_dim}_{args.out_dim}_{compile_tag}{bias_suffix}"

    table_path = os.path.join(args.trace_dir, f"{tag}.txt")
    trace_path = os.path.join(args.trace_dir, f"{tag}.json")

    schedule = torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1)
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        schedule=schedule,
        record_shapes=False,   # 关闭以减少 CPU 剖析干扰
        profile_memory=False,  # 关闭以减少 CPU 剖析干扰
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

    print(f"[02_linear] GPU: {torch.cuda.get_device_name(0)} | tag={tag}")
    print(f"  -> 轨迹已保存: {trace_path}")
    print(f"  -> 表格已保存: {table_path}")
    print("\n" + table_str)


if __name__ == "__main__":
    main()
