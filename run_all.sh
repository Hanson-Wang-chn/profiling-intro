#!/usr/bin/env bash
# ==============================================================================
# run_all.sh — 一键按学习顺序跑完三篇教程全部核心实验（可选附带进阶实验）
#
# 用法：
#   bash run_all.sh              # 仅跑三篇教程的全部核心实验（约 1~2 分钟）
#   bash run_all.sh --with-extras # 连同 extras/ 全部进阶实验一起跑完
# ==============================================================================

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_DIR}"

PY="${REPO_DIR}/.venv/bin/python"
if [[ ! -x "${PY}" ]]; then
    echo "未检测到 .venv，先自动运行 setup_env.sh ..."
    bash "${REPO_DIR}/setup_env.sh"
fi

export HF_HOME="${REPO_DIR}/.cache/huggingface"
WITH_EXTRAS=0
if [[ "${1:-}" == "--with-extras" ]]; then
    WITH_EXTRAS=1
fi

echo "======================================================================"
echo ">>> Part 1: torch.profiler 入门指南 (01_matmul_add.py)"
echo "======================================================================"
"${PY}" 01_matmul_add.py --size 64
"${PY}" 01_matmul_add.py --size 64 --warmup
"${PY}" 01_matmul_add.py --size 64 --warmup --wait 0 --warmup_steps 0 --active 3
"${PY}" 01_matmul_add.py --size 64 --batch 8 --warmup
"${PY}" 01_matmul_add.py --size 4096 --warmup
"${PY}" 01_matmul_add.py --size 4096 --warmup --wait 0 --warmup_steps 0 --active 20
"${PY}" 01_matmul_add.py --size 4096 --warmup --compile
"${PY}" 01_matmul_add.py --size 4096 --warmup --op addmm

echo ""
echo "======================================================================"
echo ">>> Part 2: 从 nn.Linear 到融合 MLP (02 / 03)"
echo "======================================================================"
"${PY}" 02_linear.py --batch 1024 --in_dim 32 --out_dim 64 --demo_stride
"${PY}" 02_linear.py --batch 1024 --in_dim 32 --out_dim 64 --compile
"${PY}" 03_simple_mlp.py --batch 64 --seq 128 --dim 768 --hidden 3072
"${PY}" 03_simple_mlp.py --batch 64 --seq 128 --dim 768 --hidden 3072 --compile
"${PY}" 03_kernels_mlp.py --batch 64 --seq 128 --dim 768 --hidden 3072 --verify

echo ""
echo "======================================================================"
echo ">>> Part 3: Attention is all you profile (04_a ~ 04_d)"
echo "======================================================================"
"${PY}" 04_a_naive_attention.py
"${PY}" 04_b_inplace_ops_attention.py
"${PY}" 04_c_sdpa_attention.py --backend all
"${PY}" 04_d_kernels_attention.py

if [[ "${WITH_EXTRAS}" -eq 1 ]]; then
    echo ""
    echo "======================================================================"
    echo ">>> Extras: 进阶扩展实验 (05 ~ 08)"
    echo "======================================================================"
    "${PY}" extras/05_compile_modes_and_dynamic_shapes.py
    "${PY}" extras/06_memory_and_backward_profile.py
    "${PY}" extras/07_mini_transformer_block.py
    bash extras/08_nsys_preview.sh
fi

echo ""
echo "======================================================================"
echo "全部实验运行完成！可使用以下命令在终端查看对比，或启动 Mac Perfetto 浏览台："
echo "  1) 终端分析对比："
echo "     .venv/bin/python tools/analyze_trace.py --compare \\"
echo "         traces/04_a_naive_attention/8_16_1024_64_eager.json \\"
echo "         traces/04_b_inplace_ops_attention/8_16_1024_64_eager.json"
echo "  2) 启动本地 Perfetto 浏览台 (配合 Mac SSH 端口转发 8765)："
echo "     .venv/bin/python tools/serve_traces.py --port 8765"
echo "======================================================================"
