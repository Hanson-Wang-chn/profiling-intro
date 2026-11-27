"""
================================================================================
extras/07_mini_transformer_block.py
进阶实验 7：融会贯通 —— 把前 3 篇全部技巧合体到一个 Transformer Block！
================================================================================

前 3 篇教程分别拆解了：
  - Part 1: matmul + add（基础剖析 + torch.compile 调度架构）
  - Part 2: nn.Linear -> GeGLU MLP（GEMM epilogue + Triton 融合 + Liger 手写内核）
  - Part 3: Attention（Naive -> In-place -> SDPA Flash / cuDNN）

本脚本把它们拼装成一个完整的现代 LLM 解码器层（Pre-Norm Transformer Block）：
    x -> RMSNorm -> QKV Linear -> Causal Attention -> O Linear -> Residual
      -> RMSNorm -> GeGLU MLP -> Residual

并对比三种工程实现（使用完全相同的权重，且自动校验数值等价性）：
  1. `naive`     : 全手写 PyTorch Eager（手写 RMSNorm + 朴素注意力 + 朴素 GeGLU MLP）
  2. `compiled`  : PyTorch 官方生态推荐组合（SDPA Flash + torch.compile 整块融合）
  3. `liger_hub` : 手写融合内核组合（LigerRMSNorm + SDPA Flash + LigerGEGLUMLP，零编译延迟）

用 `tools/analyze_trace.py` 或 Perfetto 打开三份轨迹，你能直观看到整个模块的
GPU 内核数量、HBM 往返与端到端延迟是如何一步步瘦身加速的！

用法：
    .venv/bin/python extras/07_mini_transformer_block.py
    .venv/bin/python extras/07_mini_transformer_block.py --batch 8 --seq 1024 --dim 1024 --heads 16
"""

import argparse
import math
import os
import statistics
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(REPO_DIR / ".cache" / "huggingface"))

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from kernels import get_kernel


class NaiveRMSNorm(nn.Module):
    """手写版 RMSNorm：Eager 模式下会触发多次逐元素与规约内核（pow -> mean -> rsqrt -> mul）。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed.to(x.dtype)) * self.weight


class MiniTransformerBlock(nn.Module):
    """可切换实现方式的迷你 Transformer Decoder Block。"""

    def __init__(self, dim: int, heads: int, hidden: int, impl: str):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.impl = impl

        # 归一化层：naive/compiled 用手写 RMSNorm，liger_hub 用手写融合 LigerRMSNorm
        if impl == "liger_hub":
            liger = get_kernel("kernels-community/liger-kernels", version=1).layers
            self.norm1 = liger.LigerRMSNorm(dim)
            self.norm2 = liger.LigerRMSNorm(dim)

            class Config:
                hidden_size = dim
                intermediate_size = hidden
                hidden_act = "gelu_pytorch_tanh"

            self.mlp = liger.LigerGEGLUMLP(Config())
        else:
            self.norm1 = NaiveRMSNorm(dim)
            self.norm2 = NaiveRMSNorm(dim)
            self.mlp = None
            self.gate_proj = nn.Linear(dim, hidden, bias=False)
            self.up_proj = nn.Linear(dim, hidden, bias=False)
            self.down_proj = nn.Linear(hidden, dim, bias=False)

        # 注意力投影层
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def _attention(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q_proj(x).view(b, s, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.heads, self.head_dim).transpose(1, 2)

        if self.impl == "naive":
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            scores = scores.masked_fill(mask, float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, v)
        else:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        out = out.transpose(1, 2).contiguous().view(b, s, self.dim)
        return self.o_proj(out)

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        if self.impl == "liger_hub":
            return self.mlp(x)
        g = self.gate_proj(x)
        u = self.up_proj(x)
        return self.down_proj(F.gelu(g, approximate="tanh") * u)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with torch.profiler.record_function("attn_block"):
            x = x + self._attention(self.norm1(x), mask)
        with torch.profiler.record_function("mlp_block"):
            x = x + self._mlp(self.norm2(x))
        return x


def copy_weights(src: MiniTransformerBlock, dst: MiniTransformerBlock):
    """将 naive 块的权重精确复制到对比块中，确保三种实现的数学计算完全一致。"""
    with torch.no_grad():
        dst.norm1.weight.copy_(src.norm1.weight)
        dst.norm2.weight.copy_(src.norm2.weight)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            getattr(dst, name).weight.copy_(getattr(src, name).weight)
        if dst.impl == "liger_hub":
            dst.mlp.gate_proj.weight.copy_(src.gate_proj.weight)
            dst.mlp.up_proj.weight.copy_(src.up_proj.weight)
            dst.mlp.down_proj.weight.copy_(src.down_proj.weight)
        else:
            dst.gate_proj.weight.copy_(src.gate_proj.weight)
            dst.up_proj.weight.copy_(src.up_proj.weight)
            dst.down_proj.weight.copy_(src.down_proj.weight)


def main():
    p = argparse.ArgumentParser(description="进阶实验 7: 端到端 Transformer Block 三种优化路线对比")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--dim", type=int, default=1024)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--hidden", type=int, default=3072)
    p.add_argument("--trace_dir", default="./traces/07_mini_transformer_block")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU。")

    device = "cuda"
    dtype = torch.bfloat16
    x = torch.randn(args.batch, args.seq, args.dim, device=device, dtype=dtype)
    mask = torch.triu(torch.ones(args.seq, args.seq, device=device, dtype=torch.bool), diagonal=1)

    os.makedirs(args.trace_dir, exist_ok=True)

    # 创建三套权重完全一致的 Transformer Block
    base_block = MiniTransformerBlock(args.dim, args.heads, args.hidden, impl="naive").to(device, dtype).eval()
    comp_block = MiniTransformerBlock(args.dim, args.heads, args.hidden, impl="compiled").to(device, dtype).eval()
    liger_block = MiniTransformerBlock(args.dim, args.heads, args.hidden, impl="liger_hub").to(device, dtype).eval()
    copy_weights(base_block, comp_block)
    copy_weights(base_block, liger_block)

    variants = [
        ("naive", base_block),
        ("sdpa_compile", torch.compile(comp_block)),
        ("liger_hub_sdpa", liger_block),
    ]

    ref_out = None
    results = []

    for name, fn in variants:
        def step():
            with torch.profiler.record_function(f"block_{name}"), torch.no_grad():
                return fn(x, mask)

        # 预热 3 轮
        for _ in range(3):
            out = step()
        torch.cuda.synchronize()

        # 数值一致性检查
        if ref_out is None:
            ref_out = out
            max_diff = 0.0
        else:
            max_diff = (out - ref_out).abs().max().item()

        # 用 CUDA Event 精确测量稳态 GPU 执行耗时（20 次取中位数）
        gpu_times_ms = []
        for _ in range(20):
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            with torch.no_grad():
                _ = fn(x, mask)
            ev_e.record()
            torch.cuda.synchronize()
            gpu_times_ms.append(ev_s.elapsed_time(ev_e))
        med_ms = statistics.median(gpu_times_ms)

        # 导出 profiler 轨迹与统计表
        schedule = torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=schedule,
        ) as prof:
            for _ in range(5):
                step()
                prof.step()
        torch.cuda.synchronize()

        trace_path = os.path.join(args.trace_dir, f"block_{name}.json")
        table_path = os.path.join(args.trace_dir, f"block_{name}.txt")
        prof.export_chrome_trace(trace_path)
        with open(table_path, "w", encoding="utf-8") as f:
            f.write(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15) + "\n")

        results.append((name, med_ms, max_diff, trace_path))

    base_ms = results[0][1]
    print("=" * 88)
    print(f"[07_mini_transformer_block] GPU: {torch.cuda.get_device_name(0)} | B={args.batch}, S={args.seq}, D={args.dim}, H={args.heads}, FF={args.hidden}")
    print("=" * 88)
    print(f"  {'实现方案':<18} {'GPU 中位耗时':>14} {'相对 naive 加速':>16} {'最大数值误差':>14}  {'轨迹文件'}")
    print("  " + "-" * 84)
    for name, med_ms, max_diff, trace_path in results:
        print(f"  {name:<18} {med_ms:>11.3f} ms {base_ms / med_ms:>15.2f}x {max_diff:>14.5f}  {trace_path}")
    print("=" * 88)


if __name__ == "__main__":
    main()
