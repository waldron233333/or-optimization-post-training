# -*- coding: utf-8 -*-
"""
sft_train.py —— SFT 冷启动训练（§4.2）
======================================

核心实现点（区别于"照抄文档示例"的地方）：

1) Retrieved Token Masking（RTM，简历叙事的实现落点）：
   助手回复中 <execution_result>...</execution_result> 之间的 token 是
   环境观测（沙箱执行结果），不是模型生成的决策 —— label 置 -100 不计 loss。
   实现方式：对 completion 用 return_offsets_mapping 拿到每个 token 的字符区间，
   与标签 span 求交集 → 精确到 token 的 masking，不靠字符串 hack。

2) prompt 部分整体 -100：只学回答，不背题目（SFT 基本功，但常被忽略）。

3) --smoke-test：微型随机模型 + 2 步训练，本地 CPU 就能跑通全链路。
   服务器开训前先跑一次 smoke 是零成本的保险丝。

用法：
    # 本地冒烟（无 GPU、无需下载权重）
    python training/sft_train.py --smoke-test
    # 服务器正式训练
    python training/sft_train.py --data data/processed/sft_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch                                            # noqa: E402
from torch.utils.data import Dataset                    # noqa: E402

from configs import pipeline_config as cfg              # noqa: E402
from training.common import (attach_lora, load_base_model,    # noqa: E402
                             load_tokenizer, resolve_model_arg, setup_logging)

RESULT_OPEN, RESULT_CLOSE = "<execution_result>", "</execution_result>"


# ---------------------------------------------------------------------------
# 数据集：文本 → 带标签掩码的 input_ids/labels
# ---------------------------------------------------------------------------

def find_mask_char_spans(text: str) -> list[tuple[int, int]]:
    """定位所有 <execution_result>...</execution_result> 字符区间（含闭合标签）。"""
    spans = []
    pos = 0
    while True:
        start = text.find(RESULT_OPEN, pos)
        if start < 0:
            break
        end = text.find(RESULT_CLOSE, start)
        end = end + len(RESULT_CLOSE) if end >= 0 else len(text)
        spans.append((start, end))
        pos = end
    return spans


class SFTDataset(Dataset):
    """
    每条样本的组装流程：
      prompt_ids   = chat_template(system+user+generation_prompt)   → labels 全 -100
      completion   = assistant 文本 + eos                            → labels 正常
      RTM          = completion 内执行结果区间的 token labels 置 -100
    """

    def __init__(self, path: Path, tokenizer, max_length: int,
                 enable_rtm: bool = True, limit: int | None = None):
        self.tok = tokenizer
        self.max_length = max_length
        self.enable_rtm = enable_rtm
        self.rows = []
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if limit and i >= limit:
                    break
                self.rows.append(json.loads(line))
        assert self.rows, f"{path} 为空"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        messages = row["messages"]
        tok = self.tok

        # 分两段编码：prompt 用模板补齐生成位；completion 裸文本 + eos
        prompt_text = tok.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True)
        completion_text = messages[-1]["content"] + tok.eos_token

        prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        comp_enc = tok(completion_text, add_special_tokens=False,
                       return_offsets_mapping=True)
        comp_ids = comp_enc["input_ids"]
        offsets = comp_enc["offset_mapping"]

        labels = list(comp_ids)
        if self.enable_rtm and row.get("mask_spans_hint", True):
            masked = 0
            for c_start, c_end in find_mask_char_spans(completion_text):
                for t_idx, (t_s, t_e) in enumerate(offsets):
                    if t_e <= c_start or t_s >= c_end:
                        continue                      # 与区间不相交
                    if labels[t_idx] != -100:
                        labels[t_idx] = -100
                        masked += 1
            if idx == 0:                              # 只在首样本打印，日志可追溯
                ratio = masked / max(len(labels), 1)
                print(f"🩹 [RTM] 样本0: 共{len(labels)}个token，mask掉{masked}个"
                      f"(环境观测占比{ratio:.1%}) —— 这些token不计loss")

        input_ids = (prompt_ids + comp_ids)[: self.max_length]
        lab = ([-100] * len(prompt_ids) + labels)[: self.max_length]
        attn = [1] * len(input_ids)

        pad = self.max_length - len(input_ids)        # 右 padding，labels 补 -100
        return {
            "input_ids": input_ids + [tok.pad_token_id] * pad,
            "labels": lab + [-100] * pad,
            "attention_mask": attn + [0] * pad,
        }


class Collator:
    """张量化。预padding到max_length后这里只需堆叠 —— 简单路径最少bug。"""

    def __call__(self, features):
        return {
            k: torch.tensor([f[k] for f in features], dtype=torch.long)
            for k in ("input_ids", "labels", "attention_mask")
        }


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=cfg.PROCESSED_DIR / "sft_train.jsonl")
    ap.add_argument("--output-dir", type=Path, default=cfg.DEFAULT_SFT.output_dir)
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="只用前N条(调试)")
    ap.add_argument("--smoke-test", action="store_true", help="微型随机模型走通链路")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    log_path = setup_logging("sft_train")
    print(f"📄 日志: {log_path}")

    from transformers import Trainer, TrainingArguments

    scfg = cfg.DEFAULT_SFT
    # 🟡 review-R3：原写法 `A or B if not smoke else None` 优先级晦涩。
    # 冒烟模式传 None → common.load_tokenizer 会回退到在线 Qwen 分词器
    # （本地跑需网络，必要时 export HF_ENDPOINT=https://hf-mirror.com）。
    if args.smoke_test:
        tok = load_tokenizer(None)
    else:
        tok = load_tokenizer(args.base_model or cfg.DEFAULT_MODEL.model_name_or_path)
    ds = SFTDataset(args.data, tok, scfg_maxlen(args), enable_rtm=not args.smoke_test,
                    limit=args.limit or (8 if args.smoke_test else None))
    print(f"数据集: {args.data} → {len(ds)} 条样本")

    model = load_base_model(resolve_model_arg(args), args.smoke_test, args.cpu)
    model = attach_lora(model, args.smoke_test)
    if args.cpu:
        model = model.float()

    targs = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs or (1 if args.smoke_test else scfg.num_epochs),
        per_device_train_batch_size=1 if args.smoke_test else scfg.per_device_batch_size,
        gradient_accumulation_steps=1 if args.smoke_test else scfg.grad_accum,
        learning_rate=scfg.learning_rate,
        lr_scheduler_type=scfg.lr_scheduler,
        warmup_steps=0 if args.smoke_test else scfg.warmup_steps,
        logging_steps=1 if args.smoke_test else scfg.logging_steps,
        save_steps=10_000_000 if args.smoke_test else scfg.save_steps,
        bf16=(not args.cpu) and torch.cuda.is_available(),
        gradient_checkpointing=not args.smoke_test,
        report_to="tensorboard",
        optim="adamw_torch",
        remove_unused_columns=False,       # 我们自己产字段，关掉 HF 的自动裁剪
        dataloader_num_workers=0,          # Windows/Mac 下 0 最稳；服务器可调 4
    )

    trainer = Trainer(model=model, args=targs, train_dataset=ds, data_collator=Collator())
    trainer.train()

    final_dir = args.output_dir / "final"
    trainer.save_model(str(final_dir))     # PEFT 模型保存的是 adapter
    tok.save_pretrained(str(final_dir))
    print(f"✅ SFT adapter 已保存: {final_dir}")
    if not args.smoke_test:
        print(f"下一步: python training/dpo_train.py --sft-model {final_dir}")


def scfg_maxlen(args) -> int:
    return 1024 if args.smoke_test else cfg.DEFAULT_MODEL.max_length_sft


if __name__ == "__main__":
    main()
