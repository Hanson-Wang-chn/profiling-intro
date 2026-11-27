"""
================================================================================
04_b_inplace_ops_attention.py — PyTorch 性能剖析第 3 课（2/4）：一行改写消除隐藏 Memcpy
================================================================================

对应教程：
    Profiling in PyTorch (Part 3): Attention is all you profile
    https://huggingface.co/blog/torch-attention-profile

核心学习目标：
    1. 验证只改一个字符（`masked_fill` -> `masked_fill_`）对 GPU 时间线的立竿见影效果：
       - CPU 侧 masking 的调度包装明显变少；
       - GPU 侧原本多出来的 `Memcpy (Device to Device)` 彻底消失，每轮从 6 个内核降为 5 个！
    2. 理解为什么 PyTorch 默认采用「非原地 (out-of-place)」操作：
       - 在训练态（需要 autograd 反向传播）时，很多算子的反向公式需要用到前向保存下来的
         张量原值；如果原地覆写了原张量，反向传播会算错或直接报 RuntimeError；
       - 而在 `torch.no_grad()` 推理模式下没有反向传播，使用原地操作不仅省下一次
         Memcpy 的时间，还直接省下了一整份 [B, H, S, S] (256 MiB) 的峰值显存！
       （关于训练态误用 in-place 报错的现场演示，见 extras/06_memory_and_backward_profile.py）

常用实验命令：
    # 运行原地掩码优化版（对比 04_a 的 6 个内核 -> 本脚本的 5 个内核）
    .venv/bin/python 04_b_inplace_ops_attention.py

    # 用终端解析工具直接并排对比 04_a 与 04_b 的差异：
    .venv/bin/python tools/analyze_trace.py --compare \\
        traces/04_a_naive_attention/8_16_1024_64_eager.json \\
        traces/04_b_inplace_ops_attention/8_16_1024_64_eager.json
"""

import argparse
import math
import os
import torch
import torch.nn as nn


class NaiveInplaceCausalAttention(nn.Module):
    """使用原地掩码 masked_fill_ 消除隐藏 Memcpy 的朴素因果注意力。"""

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
        # q, k, v: [batch, heads, seq, head_dim]
        scores = torch.matmul(q, k.transpose(-2, -1))  # [batch, heads, seq, seq]
        scores = scores * self.scale

        # 【核心改动（仅加一个下划线 `_`）】
        # 原地修改 scores 的显存，不再先 Memcpy 拷贝一份新张量！
        # 注意：此处在 torch.no_grad() 推理上下文中安全；训练时请勿随意对需反传的张量做 in-place。
        scores.masked_fill_(mask, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)  # [batch, heads, seq, head_dim]
        return out


def main():
    p = argparse.ArgumentParser(description="Part 3b: 使用 masked_fill_ 消除隐藏 Memcpy")
    p.add_argument("--batch", type=int, default=8, help="Batch size (默认: 8)")
    p.add_argument("--heads", type=int, default=16, help="注意力头数 (默认: 16)")
    p.add_argument("--seq", type=int, default=1024, help="序列长度 (默认: 1024)")
    p.add_argument("--head_dim", type=int, default=64, help="每个头的维度 (默认: 64)")
    p.add_argument("--compile", action="store_true", help="使用 torch.compile 编译")
    p.add_argument("--trace_dir", default="./traces/04_b_inplace_ops_attention", help="输出目录")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU。")

    device = "cuda"
    dtype = torch.bfloat16
    shape = (args.batch, args.heads, args.seq, args.head_dim)
    q = torch.randn(shape, device=device, dtype=dtype)
    k = torch.randn(shape, device=device, dtype=dtype)
    v = torch.randn(shape, device=device, dtype=dtype)

    # 因果掩码只构造一次
    mask = torch.triu(
        torch.ones(args.seq, args.seq, device=device, dtype=torch.bool),
        diagonal=1,
    )

    attn = NaiveInplaceCausalAttention(args.head_dim).to(device, dtype=dtype)
    attn.eval()

    fwd = torch.compile(attn) if args.compile else attn

    def step():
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

    print(f"[04_b_inplace_ops_attention] GPU: {torch.cuda.get_device_name(0)} | tag={tag}")
    print(f"  -> 轨迹已保存: {trace_path}")
    print(f"  -> 表格已保存: {table_path}")
    print("\n" + table_str)


if __name__ == "__main__":
    main()
