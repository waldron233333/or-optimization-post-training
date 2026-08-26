# -*- coding: utf-8 -*-
"""
grpo_train_trl.py —— GRPO 备用方案（TRL，plan B）
=================================================

什么时候用它：
    verl 在服务器上依赖翻车（ray/vllm/fsdp 版本冲突）且 2 小时内修不好时，
    切这条路径保住 Day 4 的训练窗口 —— 这是 D0-3 决策的保险丝。

与 verl 版的差异（面试可讲的工程权衡）：
    - TRL 的 GRPOTrainer 单进程跑 policy+generation，vLLM 以 colocate 模式内嵌；
    - reward 函数签名不同：TRL 传 (prompts, completions, **kwargs)；
    - 组内相对优势逻辑一致（num_generations 个采样互为 baseline）。

用法：
    python training/grpo_train_trl.py --base-model outputs/dpo_model/final
    # 冒烟：微型模型走两步
    python training/grpo_train_trl.py --smoke-test --cpu
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import pipeline_config as cfg                  # noqa: E402
from data.prepare_sft_data import SYSTEM_PROMPT             # noqa: E402
from data.schemas import load_problems                      # noqa: E402
from training.common import (attach_lora, load_base_model,  # noqa: E402
                             load_tokenizer, setup_logging)
from training.prepare_grpo_parquet import build_prompt_text  # noqa: E402
from reward.grpo_reward import compute_reward               # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=cfg.PROCESSED_DIR / "self_built_train.jsonl")
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--output-dir", type=Path, default=cfg.OUTPUT_DIR / "grpo_model_trl")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    log_path = setup_logging("grpo_trl")
    print(f"📄 日志: {log_path}")

    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    gcfg = cfg.DEFAULT_GRPO
    tok = load_tokenizer(args.base_model)
    problems = load_problems(args.train)

    # 每条数据只含 prompt；instance/validator 通过 columns 塞给 reward 函数
    rows = []
    for p in problems:
        rows.append({
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt_text(p)},
            ],
            "instance": json.dumps(p.instance, ensure_ascii=False),
            "validator_code": p.validator_code,
            "optimal_value": p.optimal_value,
        })
    ds = Dataset.from_list(rows)

    def trl_reward(prompts, completions, instance=None, validator_code=None,
                   optimal_value=None, **kwargs):
        """TRL 约定：返回 list[float]，长度=len(completions)。
        额外列(instance等)按同名参数注入 —— 这就是上面 Dataset 里塞列的原因。

        🟡 review-R5：对话式数据集下 completion 可能是纯文本，也可能是
        消息列表([{"role","content"},...])——随 TRL 版本漂移。统一归一化成文本，
        compute_reward 才能稳定提取代码块。"""
        def as_text(c):
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return "".join(m.get("content", "") for m in c if isinstance(m, dict))
            return str(c)

        rewards = []
        for traj, inst, vc, ov in zip(completions, instance, validator_code, optimal_value):
            rewards.append(compute_reward(
                as_text(traj),
                instance=json.loads(inst) if isinstance(inst, str) else inst,
                validator_code=vc,
                optimal_value=ov,
            ))
        return rewards

    model = load_base_model(args.base_model, args.smoke_test, args.cpu)
    model = attach_lora(model, args.smoke_test)
    if args.cpu:
        model = model.float()

    targs = GRPOConfig(
        output_dir=str(args.output_dir),
        max_steps=args.max_steps or (2 if args.smoke_test else gcfg.total_steps),
        # 🔴 review-R4：TRL 要求 batch×grad_accum 能被 num_generations 整除。
        # 冒烟 num_generations=2 ⇒ batch 必须是 2（1 会启动即报错）。
        per_device_train_batch_size=2 if args.smoke_test else 1,
        gradient_accumulation_steps=1 if args.smoke_test else gcfg.grad_accum,
        learning_rate=gcfg.learning_rate,
        num_generations=2 if args.smoke_test else gcfg.num_generations,
        temperature=gcfg.temperature,
        top_p=gcfg.top_p,
        # 🔴 review-R11：TRL 1.x 的 GRPOConfig 没有 max_prompt_length
        #（prompt 截断交给数据侧/分词器），只保留 completion 长度控制。
        max_completion_length=256 if args.smoke_test else cfg.DEFAULT_MODEL.max_length_grpo_completion,
        beta=gcfg.kl_coef,
        logging_steps=1 if args.smoke_test else 10,
        save_steps=10_000_000 if args.smoke_test else 50,
        bf16=(not args.cpu) and __import__("torch").cuda.is_available(),
        gradient_checkpointing=not args.smoke_test,
        report_to="tensorboard",
        use_vllm=not args.cpu and not args.smoke_test,   # CPU/冒烟必须关掉 vLLM 后端
    )

    trainer = GRPOTrainer(model=model, args=targs, train_dataset=ds,
                          reward_funcs=[trl_reward], processing_class=tok)
    trainer.train()
    trainer.save_model(str(args.output_dir / "final"))
    print(f"✅ TRL-GRPO adapter: {args.output_dir / 'final'}")


if __name__ == "__main__":
    main()
