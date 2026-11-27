#!/usr/bin/env bash
# ==============================================================================
# setup_env.sh — 无 root 权限、零污染的项目本地环境配置与自检脚本
#
# 设计目标：
#   1. 严格不修改当前目录之外的任何系统文件或 ~/.cache；
#   2. 复用本机预装的 NVIDIA PyTorch / CUDA / Triton / flash_attn（通过
#      --system-site-packages 继承），仅在当前目录 .venv 中补充缺失的
#      `kernels` 库；
#   3. 固定安装 `kernels==0.12.2`，它与系统自带的 huggingface-hub 0.34.x
#      完全兼容，不会破坏系统预装的 transformers / datasets；
#   4. 将 Hugging Face 缓存目录（HF_HOME）指向本仓库下的 .cache/huggingface，
#      确保下载的预编译内核也留在当前目录中。
#
# 用法：
#   bash setup_env.sh
# ==============================================================================

set -euo pipefail

# 获取当前脚本所在目录作为项目根目录
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${REPO_DIR}/.venv"
CACHE_DIR="${REPO_DIR}/.cache/huggingface"

# 检查是否已激活其他不相关的虚拟环境，避免干扰
unset VIRTUAL_ENV || true

echo "============================================================"
echo "[1/4] 检查本机 GPU 与基础 Python 环境"
echo "============================================================"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
python3 --version

echo ""
echo "============================================================"
echo "[2/4] 创建项目本地虚拟环境 (.venv，继承系统 PyTorch/CUDA)"
echo "============================================================"
# 若已有旧 .venv 且希望重装，传入 --recreate 即可重建
if [[ "${1:-}" == "--recreate" && -d "${VENV_DIR}" ]]; then
    echo "检测到 --recreate，正在删除旧的 ${VENV_DIR} ..."
    rm -rf "${VENV_DIR}"
fi

if [[ ! -d "${VENV_DIR}" ]]; then
    # --system-site-packages 让我们直接复用容器/系统里的 PyTorch + CUDA + Triton + flash_attn
    # 既不需要管理员权限，也不用重新下载几个 GB 的 CUDA/PyTorch 轮子
    python3 -m venv --system-site-packages "${VENV_DIR}"
    echo "已创建虚拟环境：${VENV_DIR}"
else
    echo "已存在虚拟环境：${VENV_DIR}（如需重建请运行 bash setup_env.sh --recreate）"
fi

echo ""
echo "============================================================"
echo "[3/4] 在 .venv 中安装兼容版本的 Hugging Face kernels 库"
echo "============================================================"
# 说明：部分开发机环境变量 PIP_INDEX_URL 指向内网镜像，可能未同步 kernels；
# 因此这里显式指定官方 PyPI 源（通过本机代理访问），并锁定 kernels==0.12.2
# 以兼容系统自带的 huggingface-hub<1.0（保证 transformers 也能正常导入）。
if "${VENV_DIR}/bin/python" -c "import kernels" >/dev/null 2>&1; then
    echo "kernels 已安装：$( "${VENV_DIR}/bin/python" -c 'import kernels; print(kernels.__version__)' )"
else
    "${VENV_DIR}/bin/pip" install --no-cache-dir \
        --index-url https://pypi.org/simple \
        "kernels==0.12.2"
fi

echo ""
echo "============================================================"
echo "[4/4] 全面自检（PyTorch / CUDA / torch.compile / SDPA / Liger / FlashAttn）"
echo "============================================================"
mkdir -p "${CACHE_DIR}"
export HF_HOME="${CACHE_DIR}"

"${VENV_DIR}/bin/python" - <<'PY'
import os
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import triton
import kernels
import flash_attn
import transformers

print(f"Python / PyTorch : {torch.__version__}")
print(f"CUDA / cuDNN     : CUDA {torch.version.cuda} / cuDNN {torch.backends.cudnn.version()}")
print(f"Triton           : {triton.__version__}")
print(f"kernels          : {kernels.__version__}")
print(f"flash_attn       : {flash_attn.__version__}")
print(f"transformers     : {transformers.__version__}")
print(f"HF_HOME          : {os.environ.get('HF_HOME')}")
print(f"可见 GPU 数量     : {torch.cuda.device_count()} ({torch.cuda.get_device_name(0)}, sm{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]})")

# 1. 验证全部 4 个 SDPA 后端
q = torch.randn(2, 4, 128, 64, device="cuda", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)
for name, backend in [
    ("math", SDPBackend.MATH),
    ("efficient", SDPBackend.EFFICIENT_ATTENTION),
    ("flash", SDPBackend.FLASH_ATTENTION),
    ("cudnn", SDPBackend.CUDNN_ATTENTION),
]:
    with sdpa_kernel(backend), torch.no_grad():
        _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
torch.cuda.synchronize()
print("SDPA 4 后端自检   : math / efficient / flash / cudnn 全部通过 ✓")

# 2. 验证 Liger Kernels（从 HF Hub 加载预构建 Triton 内核并缓存至本地 .cache/）
liger = kernels.get_kernel("kernels-community/liger-kernels", version=1)
assert hasattr(liger.layers, "LigerGEGLUMLP")
print("LigerGEGLUMLP    : 加载通过 ✓")

# 3. 验证本地预装 FlashAttention-2
from flash_attn import flash_attn_func
q_fa = torch.randn(2, 128, 4, 64, device="cuda", dtype=torch.bfloat16)
with torch.no_grad():
    _ = flash_attn_func(q_fa, q_fa, q_fa, causal=True)
torch.cuda.synchronize()
print("flash_attn_func  : 运行通过 ✓")
PY

echo ""
echo "============================================================"
echo "环境准备完成！接下来可以："
echo "  方式 A：先激活虚拟环境：source .venv/bin/activate"
echo "  方式 B：直接运行：.venv/bin/python 01_matmul_add.py --size 64"
echo "============================================================"
