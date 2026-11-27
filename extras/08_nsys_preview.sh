#!/usr/bin/env bash
# ==============================================================================
# extras/08_nsys_preview.sh — 入门之后的下一站：NVIDIA Nsight Systems (nsys) 初体验
# ==============================================================================
#
# 说明：
#   1. torch.profiler 是 PyTorch 算子级剖析的最佳入门工具，因为你能直接看到
#      aten::mm、TorchDynamo、Python record_function 与 GPU 内核的对应关系。
#   2. 当你未来需要排查多卡 NCCL 通信、CUDA Stream 并发重叠、DataLoader I/O 或
#      C++/CUDA 驱动级时间线时，工业界最常用的系统级工具是 NVIDIA Nsight Systems (nsys)。
#   3. 【避坑细节 A — 无 root 权限】
#      本机没有管理员权限（perf_event_paranoid=4），无法启用 Linux 硬件 CPU 采样；
#      只需传入 `--sample=none --cpuctxsw=none`，即可无 root 完美抓取 CUDA + NVTX + OSRT！
#   4. 【避坑细节 B — 切勿同时嵌套 nsys 与 torch.profiler】
#      两者底层都独占 NVIDIA CUPTI 硬件接口。用 nsys 抓取时，应改用轻量级的
#      `torch.cuda.nvtx.range(...)` 打标签，而不要再包一层 `torch.profiler.profile`。
#
# 用法：
#   bash extras/08_nsys_preview.sh
#
# 在 Mac 上查看生成的 .nsys-rep 文件：
#   1. 从 NVIDIA 官网免费下载安装 macOS 版 Nsight Systems GUI（纯客户端，Mac 无需 GPU）；
#   2. 用 scp 把 traces/08_nsys/sdpa_flash.nsys-rep 下载到 Mac 并双击打开即可！
# ==============================================================================

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${REPO_DIR}/traces/08_nsys"
mkdir -p "${OUT_DIR}"

if ! command -v nsys >/dev/null 2>&1; then
    echo "未找到 nsys 命令，跳过本演示。"
    exit 1
fi

echo "========================================================================"
echo "使用 Nsight Systems (无 root 模式 + NVTX 标注) 抓取 SDPA 对比时间线..."
echo "========================================================================"

nsys profile \
    --force-overwrite=true \
    --sample=none \
    --cpuctxsw=none \
    --trace=cuda,nvtx,osrt \
    --cuda-memory-usage=true \
    --output="${OUT_DIR}/sdpa_compare" \
    "${REPO_DIR}/.venv/bin/python" - <<'PY'
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

q = torch.randn(8, 16, 1024, 64, device="cuda", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)

# 预热各后端
for backend in (SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION):
    with sdpa_kernel(backend), torch.no_grad():
        for _ in range(3):
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
torch.cuda.synchronize()

# 用 NVTX 打标签（与 torch.profiler.record_function 类似，但专供 nsys/ncu 识别）
for name, backend in [
    ("sdpa_efficient", SDPBackend.EFFICIENT_ATTENTION),
    ("sdpa_flash", SDPBackend.FLASH_ATTENTION),
    ("sdpa_cudnn", SDPBackend.CUDNN_ATTENTION),
]:
    with torch.cuda.nvtx.range(name), sdpa_kernel(backend), torch.no_grad():
        for _ in range(5):
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
torch.cuda.synchronize()
print("NVTX 标注采样完成 ✓")
PY

echo ""
echo "========================================================================"
echo "终端直接查看 nsys stats 内核耗时汇总（无需打开 GUI 也能先看数据）："
echo "========================================================================"
nsys stats --force-export=true --report cuda_gpu_kern_sum --format table "${OUT_DIR}/sdpa_compare.nsys-rep" || true

echo ""
echo "生成的 Nsight Systems 报告位于: ${OUT_DIR}/sdpa_compare.nsys-rep"
echo "在 Mac 上拉取命令示例："
echo "  scp <用户名>@<服务器IP>:${OUT_DIR}/sdpa_compare.nsys-rep ~/Downloads/"
