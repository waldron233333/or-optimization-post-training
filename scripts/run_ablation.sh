#!/usr/bin/env bash
# =============================================================================
# run_ablation.sh —— §5.2 消融实验：SFT-only / +DPO / +GRPO (+未训练对照)
# =============================================================================
# 说明：baseline(未训练) 必须是「真实基座模型」的推理结果 —— 消融对照的
#       唯一变量是训练阶段。参考解包装的 dummy 数字(≈100%命中)只配做本地
#       流程连通性验证，绝不能混进正式消融图（review-fix：此前硬编码 dummy，
#       服务器上跑出的 ablation_metrics.png 会显示 baseline 最优）。
set -euo pipefail
cd "$(dirname "$0")/.."

BACKEND="${BACKEND:-vllm}"
LIMIT="${LIMIT:-40}"          # 消融只测子集即可看出趋势，全量留给最终评估

echo "=== 消融矩阵 ==="
# review-R7: adapter 目录必须先合并才能给 vLLM；已合并过则跳过(merge脚本幂等重建)
[ -d outputs/merged_sft_model ] || python training/merge_lora.py --adapter outputs/sft_model/final
[ -d outputs/merged_dpo_model ] || python training/merge_lora.py --adapter outputs/dpo_model/final

if [ "$BACKEND" = "dummy" ]; then
    # 本地连通性验证模式：baseline 行也走 dummy（数字无意义，只验流程）
    python evaluation/evaluate.py --backend dummy --tag baseline --limit "$LIMIT"
else
    # 正式消融：对照组 = 未训练基座（configs 默认的服务器权重路径）
    BASE_MODEL="${BASE_MODEL:-$(python -c 'from configs import pipeline_config as c; print(c.DEFAULT_MODEL.model_name_or_path)')}"
    echo "▶ baseline 对照组模型: $BASE_MODEL"
    python evaluation/evaluate.py --model "$BASE_MODEL" --backend "$BACKEND" --tag baseline --limit "$LIMIT"
fi
python evaluation/evaluate.py --model outputs/merged_sft_model  --backend "$BACKEND" --tag sft  --limit "$LIMIT"
python evaluation/evaluate.py --model outputs/merged_dpo_model  --backend "$BACKEND" --tag dpo  --limit "$LIMIT"
python evaluation/evaluate.py --model outputs/grpo_model        --backend "$BACKEND" --tag grpo --limit "$LIMIT"

python evaluation/visualize.py --stages baseline sft dpo grpo
echo "✅ 消融完成 → figures/ablation_metrics.png 与 outputs/eval_*.json"
