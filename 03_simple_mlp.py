"""
================================================================================
03_simple_mlp.py — PyTorch 性能剖析第 2 课（中）：GeGLU MLP 与算子融合
================================================================================

对应教程：
    PyTorch 性能剖析（第 2 部分）：从 nn.Linear 到融合 MLP
    https://huggingface.co/blog/zh/torch-mlp-fusion

核心学习目标：
    1. 养成「先猜，再看（guess first, then look）」的性能剖析习惯：
       看懂 SimpleGeGLUMLP.forward 后，先在脑中预测 Eager 模式会启动 5 个 GPU 内核
       （3 个 GEMM + 1 个 GeLU + 1 个逐元素乘法），再打开轨迹验证猜测。
    2. 理解「相同计算量（FLOPs），不同形状选出不同 GEMM 内核」：
       gate_proj / up_proj: [8192, 768] @ [768, 3072] -> 38.7 GFLOP
       down_proj          : [8192, 3072] @ [3072, 768] -> 38.7 GFLOP
       cuBLAS 会根据 (M, K, N) 挑选不同的分块（tile）与流水线内核，甚至耗时也有差异。
    3. 真正看清 torch.compile 的威力（与单层 nn.Linear 形成鲜明对比！）：
       - 消除每个 Linear 周围的视图包装链（linear -> t -> transpose -> matmul -> reshape），
         只剩 3 次干净的裸 aten::mm；
       - 最关键：将 gelu + mul + reshape 融合成【单个 Triton 内核】
         （triton_poi_fused_...），让 ~48 MiB 的中间张量 h 留在片上寄存器，
         省掉一次完整的 HBM 写出 + 读回！

常用实验命令：
    # 实验 1：Eager 模式 GeGLU MLP（观察 5 个 GPU 内核与中间张量 HBM 往返）
    .venv/bin/python 03_simple_mlp.py --batch 64 --seq 128 --dim 768 --hidden 3072

    # 实验 2：Compiled 模式 GeGLU MLP（观察 5 个内核降为 4 个：3 GEMM + 1 融合 Triton 内核）
    .venv/bin/python 03_simple_mlp.py --batch 64 --seq 128 --dim 768 --hidden 3072 --compile
"""

import argparse
import os
import torch
import torch.nn as nn
from torch.nn import functional as F


class SimpleGeGLUMLP(nn.Module):
    """现代大语言模型（如 Gemma / PaLM）常用的 GeGLU 门控前馈网络。

    数学公式：
        MLP(x) = down_proj( GELU_tanh(gate_proj(x)) * up_proj(x) )
    """

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        # 现代 LLM 的 MLP 通常关闭 bias，聚焦纯矩阵乘计算
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 输入 x: [batch, seq, dim]
        # 1) 门控分支投影 -> [batch, seq, hidden]  (底层展平为 [B*S, dim] @ [dim, hidden])
        g = self.gate_proj(x)
        # 2) 上投影分支   -> [batch, seq, hidden]
        u = self.up_proj(x)
        # 3) 对门控分支做 tanh 近似的 GeLU 激活 -> [batch, seq, hidden]
        #    [Eager 痛点] 这里会把完整的中间张量 h（默认约 48 MiB）写回 GPU 主存 HBM！
        h = F.gelu(g, approximate="tanh")
        # 4) 门控逐元素相乘 -> [batch, seq, hidden]
        #    [Eager 痛点] 下一个内核又必须立刻把刚写进 HBM 的 h 全部重新读回芯片！
        #    [Compile 融合] Inductor 会把 (3) 和 (4) 合并成一个 Triton 内核，h 仅停留在寄存器中！
        m = h * u
        # 5) 下投影回原始隐藏维 -> [batch, seq, dim]
        y = self.down_proj(m)
        return y


def main():
    p = argparse.ArgumentParser(description="Part 2b: 剖析 GeGLU MLP (Eager vs torch.compile 融合)")
    p.add_argument("--batch", type=int, default=64, help="Batch size (默认: 64)")
    p.add_argument("--seq", type=int, default=128, help="序列长度 (默认: 128)")
    p.add_argument("--dim", type=int, default=768, help="模型隐藏维 d_model (默认: 768)")
    p.add_argument("--hidden", type=int, default=3072, help="MLP 中间维 d_ff (默认: 3072)")
    p.add_argument("--compile", action="store_true", help="启用 torch.compile 观察 Triton 算子融合")
    p.add_argument("--trace_dir", default="./traces/03_simple_mlp", help="输出目录")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU。")

    device = "cuda"
    x = torch.randn(args.batch, args.seq, args.dim, device=device, dtype=torch.bfloat16)

    mlp = SimpleGeGLUMLP(args.dim, args.hidden).to(device, dtype=torch.bfloat16)
    mlp.eval()

    # 打印计算量与中间张量显存开销，帮助建立「从公式估算性能」的直觉
    m_tokens = args.batch * args.seq
    gemm_gflops = (2 * m_tokens * args.dim * args.hidden) / 1e9
    inter_mib = (m_tokens * args.hidden * 2) / (1024 ** 2)  # bf16 每元素 2 字节
    print(f"[理论估算] 展平后 token 数 M = {args.batch}×{args.seq} = {m_tokens}")
    print(f"[理论估算] 每个 GEMM 计算量 = 2 × {m_tokens} × {args.dim} × {args.hidden} ≈ {gemm_gflops:.2f} GFLOP (共 3 个)")
    print(f"[理论估算] 中间张量 h = gelu(g) 大小 = {m_tokens}×{args.hidden}×2B = {inter_mib:.1f} MiB")
    print(f"[理论估算] Eager 模式中 h 需「写出 HBM + 读回 HBM」约 {2 * inter_mib:.1f} MiB 冗余流量；融合后省去这部分流量！")

    fwd = torch.compile(mlp) if args.compile else mlp

    def step():
        with torch.profiler.record_function("mlp_fwd"), torch.no_grad():
            return fwd(x)

    # 预热 3 轮（包含首次 compile 编译耗时）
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

    print(f"\n[03_simple_mlp] GPU: {torch.cuda.get_device_name(0)} | tag={tag}")
    print(f"  -> 轨迹已保存: {trace_path}")
    print(f"  -> 表格已保存: {table_path}")
    print("\n" + table_str)


if __name__ == "__main__":
    main()
