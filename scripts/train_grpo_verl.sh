#!/usr/bin/env bash
# =============================================================================
# train_grpo_verl.sh —— GRPO 正式训练（verl 主方案，§4.4）
# =============================================================================
# 用法:
#   bash scripts/train_grpo_verl.sh [DPO_MODEL_DIR]
#   缺省 DPO_MODEL_DIR=outputs/dpo_model/final
#
# 本脚本是「一行一注释」的活文档：每个 verl 覆盖项都写明它控制什么、
# 出问题时往哪调（对应计划文档 §8 风险表）。
# 训练日志 tee 到 logs/，tensorboard 曲线在 outputs/grpo_model/tensorboard/。
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."                       # 永远从仓库根出发

DPO_MODEL="${1:-outputs/dpo_model/final}"
TRAIN_PARQUET="data/processed/grpo_train.parquet"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG="logs/grpo_verl_${TIMESTAMP}.log"
mkdir -p logs outputs

[ -f "$TRAIN_PARQUET" ] || { echo "缺 $TRAIN_PARQUET，先跑: python training/prepare_grpo_parquet.py"; exit 1; }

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
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=colocate \
    actor_rollout_ref.rollout.temperature=0.7 \
    actor_rollout_ref.rollout.top_p=0.85 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    \
    custom_reward_function.path=reward/grpo_reward.py \
    custom_reward_function.name=verl_compute_score \
    \
    trainer.total_epochs=1 \
    trainer.project_name=or-post-training \
    trainer.experiment_name=grpo_v1 \
    trainer.logger='["console","wandb"]' \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=1 \
    trainer.default_local_dir=outputs/grpo_model \
    2>&1 | tee "$LOG"

echo "✅ GRPO 完成。检查点在 outputs/grpo_model/，日志在 $LOG"
echo "   OOM 应急(§8): rollout.n 8→4, data.max_response_length 4096→2048, gpu_memory_utilization 0.5→0.4"
echo "下一步: python evaluation/evaluate.py --model outputs/grpo_model --tag grpo"
