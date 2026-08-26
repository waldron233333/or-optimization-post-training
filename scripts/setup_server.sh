#!/usr/bin/env bash
# =============================================================================
# setup_server.sh —— A800 训练服务器一键环境搭建（§6.4 软件环境）
# =============================================================================
# 前置假设：Ubuntu 22.04 + NVIDIA 驱动已装 + CUDA 12.4 运行时可用
# 验证: nvidia-smi 应显示驱动 550+ / CUDA 12.4
#
# 安装策略(踩坑预防)：
#   1) torch 用官方 cu124 索引装，避免 pip 默认源装成 CPU 版 —— 新服务器第一大坑
#   2) vllm 必须在 verl 之前装：verl 会复用已装的 vllm，版本冲突概率大幅下降
#   3) flash-attn 可选且放最后单独装(编译耗时长，失败不阻断主流程)
#   4) 全程固定版本号 = 复现性的底线
# =============================================================================
set -euo pipefail

echo "=== [0/5] 环境自检 ==="
nvidia-smi || { echo "❌ GPU 不可见"; exit 1; }
python3 --version   # 需要 3.10 (§6.4)；若为系统 3.12 需先 conda create -n orpt python=3.10

echo "=== [1/5] PyTorch 2.6.0 + cu124 ==="
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

echo "=== [2/5] vLLM(先于verl) + transformers 栈 ==="
# 🔧 review-fix：原直连官方 PyPI，违背 D0-17 教训（国内直连大包必卡）；
#    torch 的 cu124 索引无国内镜像只能直连，其余一律走清华源（P2 同款）。
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    "vllm>=0.8.0" "transformers>=4.48.0" "peft>=0.14.0" "trl>=0.15.0"
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    accelerate datasets pandas pyarrow tensorboard

echo "=== [3/5] verl（钉住 v0.7.1 稳定版，review-R8）==="
# verl HEAD 正在重构 v1 结构，CLI flag 会漂移；train_grpo_verl.sh 的参数
# 是按 v0.7.1 的 ppo_trainer.yaml 核对的 —— 换版本必须同步核对脚本。
if [ ! -d third_party/verl ]; then
    mkdir -p third_party
    git clone --depth 1 --branch v0.7.1 https://github.com/volcengine/verl.git third_party/verl
fi
pip install -e third_party/verl

echo "=== [4/5] OR-Tools 与项目依赖 ==="
pip install -r requirements.txt

echo "=== [5/5] 可选: flash-attn（失败可跳过）==="
pip install flash-attn --no-build-isolation || \
    echo "⚠️ flash-attn 安装失败——不影响训练，verl/vllm 自带 sdpa 注意力"

echo ""
echo "✅ 环境就绪。验证清单:"
echo "   python -c 'import torch;print(torch.cuda.is_available(), torch.__version__)'"
echo "   python -c 'import verl; print(verl.__file__)'"
echo "   python -c 'from ortools.linear_solver import pywraplp; print(pywraplp)'"
echo "下一步: bash scripts/download_models.sh && python data/generate_self_built.py"
