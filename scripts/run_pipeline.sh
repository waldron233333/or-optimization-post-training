#!/usr/bin/env bash
# =============================================================================
# run_pipeline.sh —— 全流程编排：数据 → SFT → DPO → GRPO → 评估 → 可视化
# =============================================================================
# 用法:
#   bash scripts/run_pipeline.sh              # 从头跑全部
#   STAGE=sft bash scripts/run_pipeline.sh    # 从指定阶段开始(断点续跑)
#
# 设计原则：
#   - 每个阶段有幂等的「已完成」标记(.done/<name>)，重跑自动跳过；
#     想强制重跑某阶段: rm .done/<name> 后再执行
#   - 每阶段日志独立落盘 logs/pipeline_<name>.log，出问题按阶段排查
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

DONE_DIR=".done"; mkdir -p "$DONE_DIR" logs
START_STAGE="${STAGE:-data}"

run_stage() {  # run_stage <name> <command...>
    local name="$1"; shift
    if [ -f "$DONE_DIR/$name" ]; then echo "⏭️  [$name] 已完成，跳过"; return; fi
    echo "▶▶▶ [$name] $(date '+%F %T')"
    "$@" 2>&1 | tee "logs/pipeline_${name}.log"
    touch "$DONE_DIR/$name"
    echo "✅ [$name] 完成 $(date '+%F %T')"
}

# STAGES 数组 + 起点索引：比嵌套 if 直白，也方便以后插新阶段
STAGES=(data sft dpo grpo eval)
START_IDX=0
for i in "${!STAGES[@]}"; do
    [ "${STAGES[$i]}" = "$START_STAGE" ] && START_IDX=$i
done

for ((i = START_IDX; i < ${#STAGES[@]}; i++)); do
    case "${STAGES[$i]}" in
        data)
            run_stage gen_self_built python data/generate_self_built.py
            run_stage prep_sft       python data/prepare_sft_data.py
            run_stage prep_dpo       python data/build_dpo_pairs.py
            run_stage prep_grpo      python training/prepare_grpo_parquet.py
            ;;
        sft)
            run_stage sft_train      python training/sft_train.py --data data/processed/sft_train.jsonl
            # review-R7: vLLM 不认裸 PEFT adapter，评估前必须合并
            run_stage merge_sft      python training/merge_lora.py \
                                         --adapter outputs/sft_model/final
            run_stage eval_sft       python evaluation/evaluate.py \
                                         --model outputs/merged_sft_model --backend vllm \
                                         --tag sft --limit 40
            ;;
        dpo)
            run_stage dpo_train      python training/dpo_train.py --sft-model outputs/sft_model/final
            run_stage merge_dpo      python training/merge_lora.py \
                                         --adapter outputs/dpo_model/final
            run_stage eval_dpo       python evaluation/evaluate.py \
                                         --model outputs/merged_dpo_model --backend vllm \
                                         --tag dpo --limit 40
            ;;
        grpo)
            # review-R7: verl 的 model.path 同样需要完整权重（merge_dpo 已在上一步完成）
            run_stage grpo_train     bash scripts/train_grpo_verl.sh outputs/merged_dpo_model
            ;;
        eval)
            # ⚠️ review-fix 前置检查：verl 的 default_local_dir 下是
            #    global_step_*/actor/ 布局（可能含 FSDP 分片），顶层未必有
            #    config.json —— vLLM 的 LLM(model=...) 会直接加载失败。
            #    先验一下布局，缺就给出可执行的下一步，而不是深夜报错。
            if [ ! -f outputs/grpo_model/config.json ]; then
                echo "❌ outputs/grpo_model 顶层缺 config.json —— verl checkpoint"
                echo "   的实际布局是 global_step_*/actor/（可能为 FSDP 分片格式）。"
                echo "   处置：① 确认 trainer.save_freq 已产出 checkpoint；"
                echo "         ② 若是分片格式，用 verl 的模型合并工具导出完整权重到"
                echo "            outputs/grpo_model（或改传导出目录）后重跑 STAGE=eval。"
                exit 1
            fi
            run_stage eval_grpo      python evaluation/evaluate.py \
                                         --model outputs/grpo_model --backend vllm --tag grpo
            run_stage ablation       bash scripts/run_ablation.sh
            ;;
    esac
done

echo ""
echo "🎉 pipeline 全部完成。交付物清单:"
echo "   figures/*.png          消融对比/gap分布/reward曲线"
echo "   outputs/eval_*.json    各阶段六指标明细"
echo "   docs/case_study.md     面试用案例"
echo "   logs/pipeline_*.log    各阶段完整日志(DEVLOG 素材)"
