#!/usr/bin/env bash
# =============================================================================
# train_grpo_verl.sh —— GRPO 正式训练（verl 主方案，§4.4）
# =============================================================================
# 用法:
#   bash scripts/train_grpo_verl.sh [MERGED_DPO_MODEL_DIR]
#   缺省=outputs/merged_dpo_model （⚠️ 必须是 merge_lora.py 合并后的完整权重，
#        verl 的 model.path 不认裸 PEFT adapter 目录）
#
# ⚠️ 版本契约（review-R8）：本脚本 flag 按 **verl v0.7.1** 的
#    verl/trainer/config/ppo_trainer.yaml 核对（setup_server.sh 已钉住该 tag）。
#    verl 迭代很快（HEAD 正在重构 v1 结构），换版本前先 diff 一下：
#      - rollout.mode 合法值是 sync/async（没有 colocate，那是旧版概念）
#      - custom_reward_function 在 reward. 之下（旧版在顶层）
#
# 本脚本是「一行一注释」的活文档：每个覆盖项写明它控制什么、出问题时往哪调。
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."                       # 永远从仓库根出发

DPO_MODEL="${1:-outputs/merged_dpo_model}"
TRAIN_PARQUET="data/processed/grpo_train.parquet"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG="logs/grpo_verl_${TIMESTAMP}.log"
mkdir -p logs outputs

[ -f "$TRAIN_PARQUET" ] || { echo "缺 $TRAIN_PARQUET，先跑: python training/prepare_grpo_parquet.py"; exit 1; }
# 🔴 review-fix：原默认值是裸 adapter 目录(outputs/dpo_model/final)，与头注
#    「必须合并后权重」自相矛盾；补存在性检查（P2 同款），错误指向下一步动作。
[ -d "$DPO_MODEL" ] || { echo "缺合并后的 DPO 模型 $DPO_MODEL，先跑: python training/merge_lora.py --adapter outputs/dpo_model/final"; exit 1; }

echo "▶ GRPO(verl) 启动: base=$DPO_MODEL  log=$LOG"

python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    \
    data.train_files="$TRAIN_PARQUET" \
    data.train_batch_size=8 \
    data.max_prompt_length=2048 \
    data.max_response_length=4096 \
    \
    actor_rollout_ref.model.path="$DPO_MODEL" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=128 \
    \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=sync \
    actor_rollout_ref.rollout.temperature=0.7 \
    actor_rollout_ref.rollout.top_p=0.85 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    \
    reward.custom_reward_function.path=reward/grpo_reward.py \
    reward.custom_reward_function.name=verl_compute_score \
    \
    trainer.total_epochs=1 \
    trainer.project_name=or-post-training \
    trainer.experiment_name=grpo_v1 \
    trainer.logger='["console","tensorboard"]' \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=1 \
    trainer.save_freq=25 \
    trainer.default_local_dir=outputs/grpo_model \
    2>&1 | tee "$LOG"

echo "✅ GRPO 完成。检查点在 outputs/grpo_model/，日志在 $LOG"
echo "   OOM 应急(§8): rollout.n 8→4, data.max_response_length 4096→2048, gpu_memory_utilization 0.5→0.4"
