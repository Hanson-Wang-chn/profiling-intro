"""
================================================================================
04_d_kernels_attention.py — PyTorch 性能剖析第 3 课（4/4）：独立 FlashAttention 内核
================================================================================

对应教程：
    Profiling in PyTorch (Part 3): Attention is all you profile
    https://huggingface.co/blog/torch-attention-profile
    (官方配套脚本 `04_d_kernels_attention.py`)

核心学习目标：
    1. 对比张量内存布局对 CPU 调度的影响：
       - PyTorch SDPA 要求输入为 `[batch, heads, seq, head_dim]` (BHSD)；
         而底层 FlashAttention 内核期望 `[batch, seq, heads, head_dim]` (BSHD)，
         所以 SDPA(flash) 每次调用都要在 CPU 上多做 4 次 `aten::transpose` 元数据变换；
       - 本脚本直接按 `[batch, seq, heads, head_dim]` 布局传入独立的 `flash_attn_func`，
         可以观察到 CPU 调度链更加干脆利落！
    2. 真实工程中的「预编译内核分发 vs 本地二进制兼容」现身说法：
       - 原教程脚本通过 `kernels.get_kernel("kernels-community/flash-attn", version=1)`
         从 Hugging Face Hub 拉取预编译 FlashAttention；
       - 但如第 2 部分博客所述，C++/CUDA 扩展内核严格绑定 `PyTorch 版本 + CUDA 版本 + ABI`！
         本机是 NVIDIA NGC 容器（PyTorch 2.7.0a0 + CUDA 12.9），HF Hub 上暂无 `cu129`
         对应的预编译二进制；好在本机已经原厂编译好了 `flash_attn 2.7.3`！
       - 本脚本支持 `--source auto|hub|local`：默认 `auto` 会清晰说明加载来源并在 Hub
         不匹配当前 NGC CUDA 版本时无缝切换到本机原厂编译的 `flash_attn.flash_attn_func`。

常用实验命令：
    # 默认 auto 模式（在当前 H200 NGC 环境下自动使用本机编译好的 flash_attn 2.7.3）
    .venv/bin/python 04_d_kernels_attention.py

    # 强制体验尝试从 Hub 拉取预编译二进制时的真实版本匹配机制
    .venv/bin/python 04_d_kernels_attention.py --source hub

    # 与 04_c 的 SDPA flash 后端做并排终端对比：
    .venv/bin/python tools/analyze_trace.py --compare \\
        traces/04_c_sdpa_attention/8_16_1024_64_flash_eager.json \\
        traces/04_d_flash_kernels/8_16_1024_64_flashattn.json
"""

import argparse
import os
from pathlib import Path

# 同样默认将 HF 缓存目录限定在当前仓库 .cache/huggingface 下
REPO_DIR = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(REPO_DIR / ".cache" / "huggingface"))

import torch


def load_flash_attn_func(source: str):
    """按指定策略加载独立 FlashAttention-2 函数，并打印透明的来源说明。"""
    if source in ("auto", "hub"):
        try:
            from kernels import get_kernel

            # 尝试按原教程方式从 Hugging Face Hub 加载预编译 FlashAttention
            # 注：HF 社区近期也提供了 kernels-community/flash-attn2，这里依次尝试
            last_err = None
            for repo_id in ("kernels-community/flash-attn", "kernels-community/flash-attn2"):
                try:
                    flash_mod = get_kernel(repo_id, version=1)
                    print(f"[内核来源] 成功从 Hugging Face Hub 加载预编译内核: {repo_id} (version=1)")
                    return flash_mod.flash_attn_func, "hub"
                except Exception as e:
                    last_err = e
            if source == "hub":
                raise RuntimeError(
                    f"无法从 Hub 为当前环境 (PyTorch {torch.__version__} + CUDA {torch.version.cuda}) "
                    f"加载预编译 flash-attn 二进制。\n原始报错: {last_err}\n"
                    f"提示：这正好印证了第 2 篇博客讲的 CUDA 扩展严格绑定 PyTorch+CUDA 版本的痛点；"
                    f"请改用 `--source auto` 或 `--source local` 使用本机已适配的 flash_attn。"
                )
            print(
                f"[内核来源说明] 当前环境为定制版 PyTorch {torch.__version__} + CUDA {torch.version.cuda}，"
                f"HF Hub 暂无匹配该 CUDA 组合的预编译二进制（{type(last_err).__name__}）；\n"
                f"              自动回退至本机原厂预装的 `flash_attn` 包（同一套 FlashAttention-2 CUDA 内核）。"
            )
        except ImportError:
            if source == "hub":
                raise

    # 回退或显式使用本机预装的 flash_attn
    import flash_attn
    from flash_attn import flash_attn_func

    print(f"[内核来源] 使用本机预装 flash_attn v{flash_attn.__version__} (flash_attn_func)")
    return flash_attn_func, "local"


def main():
    p = argparse.ArgumentParser(description="Part 3d: 剖析独立 FlashAttention 内核 (BSHD 布局)")
    p.add_argument("--batch", type=int, default=8, help="Batch size (默认: 8)")
    p.add_argument("--heads", type=int, default=16, help="注意力头数 (默认: 16)")
    p.add_argument("--seq", type=int, default=1024, help="序列长度 (默认: 1024)")
    p.add_argument("--head_dim", type=int, default=64, help="每个头的维度 (默认: 64)")
    p.add_argument(
        "--source",
        choices=["auto", "hub", "local"],
        default="auto",
        help="FlashAttention 来源：auto (先尝 Hub 再用本地)、hub、local (默认: auto)",
    )
    p.add_argument("--trace_dir", default="./traces/04_d_flash_kernels", help="输出目录")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU。")

    device = "cuda"
    dtype = torch.bfloat16

    # 注意这里的形状差异！
    # flash-attn 要求 [batch, seq, heads, head_dim] (BSHD)，
    # 与 PyTorch SDPA 的 [batch, heads, seq, head_dim] (BHSD) 中间两维恰好相反。
    shape = (args.batch, args.seq, args.heads, args.head_dim)
    q = torch.randn(shape, device=device, dtype=dtype)
    k = torch.randn(shape, device=device, dtype=dtype)
    v = torch.randn(shape, device=device, dtype=dtype)

    flash_fn, actual_source = load_flash_attn_func(args.source)

    def attn(q, k, v):
        return flash_fn(q, k, v, causal=True)

    def step():
        with torch.profiler.record_function("flash_kernel_fwd"), torch.no_grad():
            return attn(q, k, v)

    for _ in range(3):
        step()
    torch.cuda.synchronize()

    os.makedirs(args.trace_dir, exist_ok=True)
    tag = f"{args.batch}_{args.heads}_{args.seq}_{args.head_dim}_flashattn"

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

    print(f"\n[04_d_kernels_attention] source={actual_source} | GPU: {torch.cuda.get_device_name(0)} | tag={tag}")
    print(f"  -> 轨迹已保存: {trace_path}")
    print(f"  -> 表格已保存: {table_path}")
    print("\n" + table_str)


if __name__ == "__main__":
    main()
