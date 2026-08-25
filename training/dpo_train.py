# -*- coding: utf-8 -*-
"""
dpo_train.py —— DPO 偏好对齐训练（§4.3）
========================================

用 TRL DPOTrainer 加载 SFT adapter，在三型 rejected 的偏好对上做对齐。

关键配置的「为什么」：
    ref_model=None + PEFT：DPO 需要 reference 模型算 KL。PEFT 下 TRL 会自动
    用「禁用 adapter 的同一模型」当 reference —— 显存直接省一半（§6 80G 预算的关键）。
    beta=0.1：越大越贴 reference 越保守；文档 §3.2 定的 0.1，先照抄，
    若训练后 chosen/rejected reward margin 拉不开再调（记录到 DEVLOG）。
    max_prompt_length=2048 / max_length=4096：与 SFT/GRPO 对齐，避免长度分布突变。

用法：
    # 本地冒烟
    python training/dpo_train.py --smoke-test --data data/processed/dpo_pairs.jsonl
    # 服务器
    python training/dpo_train.py --sft-model outputs/sft_model/final
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import pipeline_config as cfg              # noqa: E402
from training.common import (attach_lora, load_base_model,     # noqa: E402
                             load_tokenizer, resolve_model_arg, setup_logging)


def load_pairs(path: Path, limit: int | None = None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            rows.append(json.loads(line))
    assert rows, f"{path} 为空"
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=cfg.PROCESSED_DIR / "dpo_pairs.jsonl")
    ap.add_argument("--sft-model", type=Path, default=cfg.DEFAULT_SFT.output_dir / "final",
                    help="SFT 阶段产出的 adapter 目录")
    ap.add_argument("--output-dir", type=Path, default=cfg.DEFAULT_DPO.output_dir)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    log_path = setup_logging("dpo_train")
    print(f"📄 日志: {log_path}")

    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    dcfg = cfg.DEFAULT_DPO
    tok = load_tokenizer(None)      # 冒烟/正式都用 Qwen 分词器（本地需网络，见 common）

    rows = load_pairs(args.data, args.limit or (4 if args.smoke_test else None))
    ds = Dataset.from_list([
        {
            "prompt": tok.apply_chat_template(r["prompt"], tokenize=False,
                                              add_generation_prompt=True),
            "chosen": r["chosen"],
            "rejected": r["rejected"],
        }
        for r in rows
    ])
    print(f"偏好对: {len(ds)} 条（来源: {args.data}）")

    # 🔴 review-R6：原非冒烟分支把基座加载了两次(4B×2 显存翻倍浪费)，且
    # PeftModel.from_pretrained 路径没有 attach_lora 里的 enable_input_require_grads，
    # gradient_checkpointing 下会崩。统一改为单次加载 + 补调该函数。
    import torch
    from peft import PeftModel

    if args.smoke_test:
        model = attach_lora(load_base_model(None, True, args.cpu), True)
    else:
        print(f"加载基座 + SFT adapter: {resolve_model_arg(args)} + {args.sft_model}")
        model = load_base_model(resolve_model_arg(args), False, args.cpu)
        model = PeftModel.from_pretrained(model, str(args.sft_model))
        model.enable_input_require_grads()   # 同 review-R2，gradient checkpointing 前置条件
    if args.cpu:
        model = model.float()

    targs = DPOConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=1 if args.smoke_test else dcfg.num_epochs,
        per_device_train_batch_size=1 if args.smoke_test else dcfg.per_device_batch_size,
        gradient_accumulation_steps=1 if args.smoke_test else dcfg.grad_accum,
        learning_rate=dcfg.learning_rate,
        beta=dcfg.beta,                       # KL 系数：贴 reference 的力度
        # 🔴 review-R11：TRL 1.x 移除了 DPOConfig.max_prompt_length，
        # 长度控制只剩 max_length（prompt+completion 一起截）。
        max_length=1024 if args.smoke_test else dcfg.max_length,
        logging_steps=1,
        save_steps=10_000_000 if args.smoke_test else 100,
        bf16=(not args.cpu) and torch.cuda.is_available(),
        gradient_checkpointing=not args.smoke_test,
        report_to="tensorboard",
        remove_unused_columns=False,
    )

    trainer = DPOTrainer(model=model, args=targs, train_dataset=ds,
                         processing_class=tok, ref_model=None)
    trainer.train()

    final_dir = args.output_dir / "final"
    trainer.save_model(str(final_dir))
    tok.save_pretrained(str(final_dir))
    print(f"✅ DPO adapter 已保存: {final_dir}")
    if not args.smoke_test:
        # review-R7：verl/vLLM 都只吃完整权重，先合并再进 GRPO/评估
        print(f"下一步: python training/merge_lora.py --adapter {final_dir}")
        print(f"然后:   bash scripts/train_grpo_verl.sh outputs/merged_dpo_model")


if __name__ == "__main__":
    main()
