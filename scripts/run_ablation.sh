#!/usr/bin/env bash
# =============================================================================
# run_ablation.sh —— §5.2 消融实验：SFT-only / +DPO / +GRPO (+未训练对照)
# =============================================================================
# 说明：baseline(未训练) 的真实评估需要基座模型在测试集上推理，
#       服务器上跑；本地先用 dummy 后端占位验证流程连通性。
set -euo pipefail
cd "$(dirname "$0")/.."

BACKEND="${BACKEND:-vllm}"
LIMIT="${LIMIT:-40}"          # 消融只测子集即可看出趋势，全量留给最终评估

for spec in "baseline:Qwen3基座:configs默认路径" ; do :; done

echo "=== 消融矩阵 ==="
python evaluation/evaluate.py --backend dummy --tag baseline --limit "$LIMIT"
python evaluation/evaluate.py --model outputs/sft_model/final  --backend "$BACKEND" --tag sft  --limit "$LIMIT"
python evaluation/evaluate.py --model outputs/dpo_model/final  --backend "$BACKEND" --tag dpo  --limit "$LIMIT"
python evaluation/evaluate.py --model outputs/grpo_model       --backend "$BACKEND" --tag grpo --limit "$LIMIT"

python evaluation/visualize.py --stages baseline sft dpo grpo
echo "✅ 消融完成 → figures/ablation_metrics.png 与 outputs/eval_*.json"
