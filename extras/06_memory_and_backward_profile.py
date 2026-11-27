"""
================================================================================
extras/06_memory_and_backward_profile.py
进阶实验 6：从推理走向训练 —— 反向传播剖析、显存剖析与 in-place 陷阱验证
================================================================================

为什么要做这个实验？
    三篇入门教程为了保持轨迹简洁，全部使用了 `torch.no_grad()`（纯推理前向）并且
    关闭了 `profile_memory=False`。当你真正拿去排查训练任务时，会立刻遇到三个新问题：
      1) 第 3 篇博客提醒「训练时不能随便用 in-place (`masked_fill_`)」，否则 autograd 会
         出问题——具体会发生什么？本实验现场复现一次给你看！
      2) 如何用 `profile_memory=True` + `record_shapes=True` + `torch.cuda.max_memory_allocated()`
         看清 Naive Attention 的 O(S^2) 显存爆炸 vs FlashAttention 的 O(S) 线性显存？
      3) 包含 `loss.backward()` 的完整训练步在 Perfetto 里长什么样？（你会看到前向、
         反向 `autograd::engine::evaluate_function` 以及 FlashAttention 反向内核！）

用法：
    .venv/bin/python extras/06_memory_and_backward_profile.py
"""

import argparse
import math
import os
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def demo_inplace_autograd_pitfall():
    """实验 A：现场复现训练态下误用 in-place 操作破坏 autograd 计算图的经典报错。"""
    print("=" * 84)
    print("【实验 A】验证第 3 篇警告：为什么训练态 (requires_grad=True) 不能随意做 in-place？")
    print("=" * 84)

    # 构造一个最小可复现案例：softmax 反向传播必须读取其输出 attn 的原值；
    # 如果在 forward 中对保存给反向用的张量做了原地修改 (mul_)，backward 会立刻报错！
    q = torch.randn(2, 4, 32, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)

    scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(16))
    attn = torch.softmax(scores, dim=-1)
    # 故意对 softmax 输出做一次原地缩放：破坏了 softmax 反向传播保存的张量版本计数！
    attn.mul_(1.0)
    out = torch.matmul(attn, v)

    try:
        out.sum().backward()
        print("  (未触发错误)")
    except RuntimeError as e:
        first_line = str(e).splitlines()[0]
        print("  ✓ 成功捕获 PyTorch Autograd 保护报错：")
        print(f"    RuntimeError: {first_line}")
        print("  解释：PyTorch 为每个张量维护了 `_version` 版本号；一旦前向被保存用于反向的张量")
        print("        遭到原地修改，版本号不匹配，backward 就会拒绝计算以避免产出错误梯度。")
        print("        这就是为什么第 3 篇只在 `torch.no_grad()` 推理模式下放心使用 `masked_fill_`！\n")


def demo_memory_scaling():
    """实验 B：横跨 4 个序列长度，实测 Naive Attention O(S^2) vs SDPA Flash O(S) 峰值显存。"""
    print("=" * 84)
    print("【实验 B】实测训练态峰值显存：Naive Attention O(S^2) 显存爆炸 vs SDPA Flash O(S)")
    print("=" * 84)

    batch, heads, head_dim = 4, 16, 64
    seqs = [512, 1024, 2048, 4096]
    device = "cuda"
    dtype = torch.bfloat16

    print(f"  配置: batch={batch}, heads={heads}, head_dim={head_dim}, bf16, 前向 + 反向传播\n")
    print(f"  {'seq_len':>8}  {'Naive 峰值显存':>16}  {'SDPA Flash 峰值显存':>20}  {'显存节省倍数':>14}")
    print("  " + "-" * 66)

    for seq in seqs:
        # 1) 测 Naive Attention 前向 + 反向峰值显存
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        q = torch.randn(batch, heads, seq, head_dim, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn_like(q, requires_grad=True)
        v = torch.randn_like(q, requires_grad=True)
        mask = torch.triu(torch.ones(seq, seq, device=device, dtype=torch.bool), diagonal=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out.sum().backward()
        torch.cuda.synchronize()
        naive_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
        del q, k, v, mask, scores, attn, out

        # 2) 测 SDPA FlashAttention 前向 + 反向峰值显存
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        q = torch.randn(batch, heads, seq, head_dim, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn_like(q, requires_grad=True)
        v = torch.randn_like(q, requires_grad=True)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out.sum().backward()
        torch.cuda.synchronize()
        flash_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
        del q, k, v, out

        print(f"  {seq:>8d}  {naive_mib:>12.1f} MiB  {flash_mib:>16.1f} MiB  {naive_mib / flash_mib:>13.1f}x")

    print("\n  观察结论：当序列长度翻倍 (×2) 时，Naive Attention 显存暴涨约 4 倍 (O(S^2))，")
    print("            而 FlashAttention 仅线性增长约 2 倍 (O(S))——因为它反向时用重计算代替保存分数矩阵！\n")


def profile_training_step(trace_dir: str):
    """实验 C：开启 profile_memory=True + record_shapes=True，采集完整训练步（前向+反向）轨迹。"""
    print("=" * 84)
    print("【实验 C】采集带显存统计与反向传播的训练态轨迹 (profile_memory=True, record_shapes=True)")
    print("=" * 84)

    os.makedirs(trace_dir, exist_ok=True)
    batch, heads, seq, head_dim = 4, 16, 1024, 64
    device = "cuda"
    dtype = torch.bfloat16

    for mode in ("naive", "flash"):
        q = torch.randn(batch, heads, seq, head_dim, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn_like(q, requires_grad=True)
        v = torch.randn_like(q, requires_grad=True)
        mask = torch.triu(torch.ones(seq, seq, device=device, dtype=torch.bool), diagonal=1)

        def train_step():
            q.grad = k.grad = v.grad = None
            with torch.profiler.record_function(f"{mode}_forward"):
                if mode == "naive":
                    scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))
                    scores = scores.masked_fill(mask, float("-inf"))
                    out = torch.matmul(torch.softmax(scores, dim=-1), v)
                else:
                    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            with torch.profiler.record_function(f"{mode}_backward"):
                out.sum().backward()

        for _ in range(2):
            train_step()
        torch.cuda.synchronize()

        schedule = torch.profiler.schedule(wait=1, warmup=1, active=2, repeat=1)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=schedule,
            record_shapes=True,   # 记录张量形状，便于按输入尺寸分组
            profile_memory=True,  # 开启显存分配追踪，表格将多出 Self CUDA Mem / CUDA Mem 两列
            with_stack=False,
        ) as prof:
            for _ in range(4):
                train_step()
                prof.step()
        torch.cuda.synchronize()

        trace_path = os.path.join(trace_dir, f"train_{mode}_seq{seq}.json")
        table_path = os.path.join(trace_dir, f"train_{mode}_seq{seq}.txt")
        prof.export_chrome_trace(trace_path)

        # 按自申请 CUDA 显存 (self_cuda_memory_usage) 排序，一眼抓出“显存刺客”！
        table_str = prof.key_averages(group_by_input_shape=True).table(
            sort_by="self_cuda_memory_usage", row_limit=12
        )
        with open(table_path, "w", encoding="utf-8") as f:
            f.write(table_str + "\n")

        print(f"\n[{mode.upper()} 训练步] 按 Self CUDA 显存占用 Top-12（轨迹: {trace_path}）：")
        print(table_str)


def main():
    p = argparse.ArgumentParser(description="进阶实验 6: 训练态反向传播、显存剖析与 in-place 陷阱")
    p.add_argument("--trace_dir", default="./traces/06_memory_and_backward", help="输出目录")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU。")

    demo_inplace_autograd_pitfall()
    demo_memory_scaling()
    profile_training_step(args.trace_dir)


if __name__ == "__main__":
    main()
