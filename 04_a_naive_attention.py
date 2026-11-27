"""
================================================================================
04_a_naive_attention.py — PyTorch 性能剖析第 3 课（1/4）：手写朴素注意力 (Naive Attention)
================================================================================

对应教程：
    Profiling in PyTorch (Part 3): Attention is all you profile
    https://huggingface.co/blog/torch-attention-profile

核心学习目标：
    1. 将自注意力公式拆解为最原始的 5 个 PyTorch 算子：
       scores = Q @ K^T -> scores * scale -> masked_fill -> softmax -> attn @ V
    2. 践行「先猜，再看」的方法论，收获第一个“啊哈”瞬间：
       - 我们看代码写了 5 步，直觉猜测 GPU 上会启动 5 个内核；
       - 打开轨迹一看，GPU 竟然启动了 【6 个】内核！
       - 多出来的那一个不速之客是隐藏的 `Memcpy (Device to Device)`！
    3. 定位元凶：out-of-place（非原地）的 `scores.masked_fill(mask, -inf)` 为了不破坏
       原张量 scores，会先额外拷贝一份巨大的 `[B, H, S, S]` 分数矩阵，再在新副本上填 `-inf`。
    4. 直观感受注意力的 O(S^2) 显存带宽瓶颈：
       默认 [8, 16, 1024, 1024] bf16 的 scores 矩阵单份就占 256 MiB！每步算子都在反复
       向 GPU 主存（HBM）读写这 256 MiB。

常用实验命令：
    # 实验 1：运行 Eager 朴素注意力（然后用 tools/analyze_trace.py 或 Perfetto 找出隐藏的 Memcpy！）
    .venv/bin/python 04_a_naive_attention.py

    # 进阶对比：看看 torch.compile 能否自动消除朴素注意力的逐元素往返
    .venv/bin/python 04_a_naive_attention.py --compile
"""

import argparse
import math
import os
import torch
import torch.nn as nn


class NaiveCausalAttention(nn.Module):
    """最直观的手写因果自注意力：softmax(QK^T / sqrt(d) + causal_mask) @ V。"""

    def __init__(self, head_dim: int):
        super().__init__()
        self.scale = 1.0 / math.sqrt(head_dim)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        # 输入 q, k, v 形状均为 [batch, heads, seq, head_dim]
        # 1) 计算注意力打分矩阵 Q @ K^T -> [batch, heads, seq, seq]
        #    注意：k.transpose(-2, -1) 只是零拷贝视图变换；真正干活的是批量矩阵乘 (BMM)
        scores = torch.matmul(q, k.transpose(-2, -1))

        # 2) 按 1 / sqrt(head_dim) 缩放（把 256 MiB 矩阵从 HBM 读出、乘标量、再写回 HBM）
        scores = torch.mul(scores, self.scale)

        # 3) 应用上三角因果掩码（防止看到未来 token）
        #    【性能陷阱就在这一行！】
        #    masked_fill（末尾没有下划线）是「非原地 (out-of-place)」操作：
        #    PyTorch 会先分配一份新的 [B, H, S, S] 显存并执行一次 DtoD Memcpy 拷贝 scores，
        #    然后再在副本上把 mask=True 的位置覆写成 -inf！
        scores = scores.masked_fill(mask, float("-inf"))

        # 4) 沿最后一维做 Softmax 归一化得到注意力权重 [batch, heads, seq, seq]
        attn = torch.softmax(scores, dim=-1)

        # 5) 用注意力权重对 Value 加权求和 -> [batch, heads, seq, head_dim]
        out = torch.matmul(attn, v)
        return out


def main():
    p = argparse.ArgumentParser(description="Part 3a: 剖析手写朴素注意力 (含隐藏 Memcpy)")
    p.add_argument("--batch", type=int, default=8, help="Batch size (默认: 8)")
    p.add_argument("--heads", type=int, default=16, help="注意力头数 (默认: 16)")
    p.add_argument("--seq", type=int, default=1024, help="序列长度 (默认: 1024)")
    p.add_argument("--head_dim", type=int, default=64, help="每个头的维度 (默认: 64)")
    p.add_argument("--compile", action="store_true", help="使用 torch.compile 编译朴素注意力")
    p.add_argument("--trace_dir", default="./traces/04_a_naive_attention", help="输出目录")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU。")

    device = "cuda"
    dtype = torch.bfloat16
    shape = (args.batch, args.heads, args.seq, args.head_dim)
    q = torch.randn(shape, device=device, dtype=dtype)
    k = torch.randn(shape, device=device, dtype=dtype)
    v = torch.randn(shape, device=device, dtype=dtype)

    # 预先构造一次 [seq, seq] 布尔上三角掩码并复用于后续每轮前向
    # diagonal=1 表示严格上三角（j > i 的未来位置）为 True，需要屏蔽为 -inf
    mask = torch.triu(
        torch.ones(args.seq, args.seq, device=device, dtype=torch.bool),
        diagonal=1,
    )

    scores_mib = (args.batch * args.heads * args.seq * args.seq * 2) / (1024 ** 2)
    print(f"[理论估算] scores 矩阵形状 = [{args.batch}, {args.heads}, {args.seq}, {args.seq}] (bf16)")
    print(f"[理论估算] 单份 scores 矩阵占 HBM = {scores_mib:.1f} MiB（随序列长度呈 O(S^2) 平方增长！）")

    attn = NaiveCausalAttention(args.head_dim).to(device, dtype=dtype)
    attn.eval()

    fwd = torch.compile(attn) if args.compile else attn

    def step():
        # 同样在推理模式 torch.no_grad() 下剖析
        with torch.profiler.record_function("attn_fwd"), torch.no_grad():
            return fwd(q, k, v, mask)

    for _ in range(3):
        step()
    torch.cuda.synchronize()

    os.makedirs(args.trace_dir, exist_ok=True)
    compile_tag = "compile" if args.compile else "eager"
    tag = f"{args.batch}_{args.heads}_{args.seq}_{args.head_dim}_{compile_tag}"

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

    print(f"\n[04_a_naive_attention] GPU: {torch.cuda.get_device_name(0)} | tag={tag}")
    print(f"  -> 轨迹已保存: {trace_path}")
    print(f"  -> 表格已保存: {table_path}")
    print("\n" + table_str)


if __name__ == "__main__":
    main()
