"""
================================================================================
04_c_sdpa_attention.py — PyTorch 性能剖析第 3 课（3/4）：透视 SDPA 四大后端
================================================================================

对应教程：
    Profiling in PyTorch (Part 3): Attention is all you profile
    https://huggingface.co/blog/torch-attention-profile

核心学习目标：
    把整个自注意力换成一行 `F.scaled_dot_product_attention(q, k, v, is_causal=True)`，
    并用 `sdpa_kernel(SDPBackend.*)` 逐一固定并剖析它底层的 4 个截然不同的后端：

    1. math (SDPBackend.MATH) —— 兜底参考实现，却反直觉地比手写朴素版慢数倍！
       - 启动约 20 个 GPU 内核（朴素原地版仅 5 个）；
       - 为追求数值安全把 bf16 升精度为 FP32，在普通 CUDA Core 上跑 sgemm，浪费 Tensor Core；
       - 每次前向都从零重建 [seq, seq] 因果掩码 (ones -> tril -> fill_ -> where)；
       - 使用 aten::_safe_softmax 防止整行全为 -inf 时产生 0/0 = NaN。

    2. efficient (SDPBackend.EFFICIENT_ATTENTION) —— Meta xFormers / CUTLASS 融合内核
       - 将全部计算折叠为【1 个融合内核】（如 fmha_cutlassF_bf16_aligned_...）；
       - 全程留在 bf16 + Tensor Core，工作集放入片上寄存器 (rf)。

    3. flash (SDPBackend.FLASH_ATTENTION) —— PyTorch 内置 FlashAttention-2
       - 将全部计算折叠为【1 个融合内核】（pytorch_flash / flash_fwd_kernel）；
       - 利用分块 (tiling) + 在线 Softmax (online softmax)，永不把 O(S^2) 分数矩阵写回 HBM；
       - 经典剖析陷阱：明明最快，Perfetto 里显示的 Estimated Achieved Occupancy 却只有 ~13%！
         这不是优化差，而是刻意让每个线程块占用海量寄存器 + 共享内存，换取片上数据极致复用！

    4. cudnn (SDPBackend.CUDNN_ATTENTION) —— NVIDIA cuDNN 按问题形状生成的融合内核
       - 同样是【1 个融合内核】（cudnn_generated_...）；
       - 直接消费 [B, H, S, D] 布局，零 aten::transpose（flash/efficient 各有 4 次元数据转置）；
       - 通过底层驱动 API `cuLaunchKernelEx` 启动（区别于常见的 `cudaLaunchKernel`），
         因此 CUPTI 统计不出占用率而显示 0% —— 这是测量盲区，不是 GPU 空转！
       - 看似 CPU 轨道更“干净”了，但 CPU 总耗时反而可能更高：因为调优选型（knob search）
         被藏进了 cuDNN 内部，在轨迹上表现为一个粗壮不透明的 CPU 条。

常用实验命令：
    # 逐个运行 4 大后端（强烈建议按教程顺序逐个运行并观察轨迹）：
    .venv/bin/python 04_c_sdpa_attention.py --backend math
    .venv/bin/python 04_c_sdpa_attention.py --backend efficient
    .venv/bin/python 04_c_sdpa_attention.py --backend flash
    .venv/bin/python 04_c_sdpa_attention.py --backend cudnn

    # 或者让 PyTorch 自动择优（看看在 H200 上默认选了哪个后端！）：
    .venv/bin/python 04_c_sdpa_attention.py --backend auto

    # 一键跑完全部 4 后端 + auto 并输出对比：
    .venv/bin/python 04_c_sdpa_attention.py --backend all
"""

import argparse
import os
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


# PyTorch SDPA 支持显式固定的四个后端枚举
BACKENDS = {
    "math": SDPBackend.MATH,
    "flash": SDPBackend.FLASH_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "cudnn": SDPBackend.CUDNN_ATTENTION,
}


def profile_one_backend(args, backend_name: str):
    """针对单个指定 SDPA 后端运行一次完整剖析并导出轨迹与统计表。"""
    device = "cuda"
    dtype = torch.bfloat16
    shape = (args.batch, args.heads, args.seq, args.head_dim)
    q = torch.randn(shape, device=device, dtype=dtype)
    k = torch.randn(shape, device=device, dtype=dtype)
    v = torch.randn(shape, device=device, dtype=dtype)

    def attn(q, k, v):
        # is_causal=True 告诉 SDPA 在内部处理因果掩码，我们无需自己构造 [seq, seq] 掩码张量
        # （不过 math 后端会在底层每轮重建一次掩码，而 flash/efficient/cudnn 则直接按坐标跳过上三角！）
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    fwd = torch.compile(attn) if args.compile else attn

    def step():
        with torch.profiler.record_function("sdpa_fwd"), torch.no_grad():
            if backend_name == "auto":
                # auto 模式：交由 PyTorch 按输入形状、精度和 GPU 架构自动选择最快的后端
                return fwd(q, k, v)
            # 通过 sdpa_kernel 上下文强行锁定单个后端，便于独立剖析每个后端的轨迹特征
            with sdpa_kernel(BACKENDS[backend_name]):
                return fwd(q, k, v)

    # 预热 3 轮（特别是 cuDNN 首次会生成/编译针对当前形状的执行计划）
    for _ in range(3):
        step()
    torch.cuda.synchronize()

    os.makedirs(args.trace_dir, exist_ok=True)
    compile_tag = "compile" if args.compile else "eager"
    tag = f"{args.batch}_{args.heads}_{args.seq}_{args.head_dim}_{backend_name}_{compile_tag}"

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

    print("=" * 80)
    print(f"[04_c_sdpa_attention] backend={backend_name} | GPU={torch.cuda.get_device_name(0)} | tag={tag}")
    print(f"  -> 轨迹已保存: {trace_path}")
    print(f"  -> 表格已保存: {table_path}")
    print("=" * 80)
    print(table_str)


def main():
    p = argparse.ArgumentParser(description="Part 3c: 剖析 PyTorch SDPA 四大后端 (math/efficient/flash/cudnn)")
    p.add_argument("--batch", type=int, default=8, help="Batch size (默认: 8)")
    p.add_argument("--heads", type=int, default=16, help="注意力头数 (默认: 16)")
    p.add_argument("--seq", type=int, default=1024, help="序列长度 (默认: 1024)")
    p.add_argument("--head_dim", type=int, default=64, help="每个头的维度 (默认: 64)")
    p.add_argument(
        "--backend",
        choices=["auto", "math", "flash", "efficient", "cudnn", "all"],
        default="auto",
        help="指定 SDPA 后端；设为 all 可依次跑完 math/efficient/flash/cudnn/auto (默认: auto)",
    )
    p.add_argument("--compile", action="store_true", help="叠加 torch.compile")
    p.add_argument("--trace_dir", default="./traces/04_c_sdpa_attention", help="输出目录")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU。")

    if args.backend == "all":
        for name in ["math", "efficient", "flash", "cudnn", "auto"]:
            profile_one_backend(args, name)
    else:
        profile_one_backend(args, args.backend)


if __name__ == "__main__":
    main()
