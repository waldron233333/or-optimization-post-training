# -*- coding: utf-8 -*-
"""
prepare_grpo_parquet.py —— 把题目转成 verl 要求的 parquet 格式
==============================================================

verl 数据管线约定（以 verl 官方 examples 为准的三个关键列）：
    prompt       list[{"role","content"}] —— chat 格式，verl 内部再套模板
    data_source  str   —— 原样传给 custom_reward_function 的 data_source 参数
    reward_model {"ground_truth": ...} —— 传给 ground_truth 参数

我们把 instance/validator_code/optimal_value 全部 JSON 序列化进 ground_truth
（见 reward/grpo_reward.py::pack_ground_truth），reward worker 收到后自行解包。

GRPO 的 prompt 只含题面（不含任何轮次）—— 迭代行为完全靠模型自由展开，
reward 负责告诉它哪种展开方式得分高。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd                                     # noqa: E402

from configs import pipeline_config as cfg              # noqa: E402
from data.prepare_sft_data import SYSTEM_PROMPT         # noqa: E402
from data.schemas import load_problems                  # noqa: E402
from reward.grpo_reward import pack_ground_truth        # noqa: E402


def build_prompt_text(p) -> str:
    """与 SFT/DPO 同源的题面渲染（保持三阶段输入分布一致，降低冷启动落差）。"""
    from data.prepare_sft_data import USER_TEMPLATE
    return USER_TEMPLATE.format(
        nl=p.natural_language,
        variables=p.mathematical_model.get("variables", ""),
        objective=p.mathematical_model.get("objective", ""),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=cfg.PROCESSED_DIR / "self_built_train.jsonl")
    ap.add_argument("--test", type=Path, default=cfg.PROCESSED_DIR / "self_built_test.jsonl")
    ap.add_argument("--out-dir", type=Path, default=cfg.PROCESSED_DIR)
    args = ap.parse_args()

    cfg.ensure_dirs()
    for split, path in [("train", args.train), ("test", args.test)]:
        problems = load_problems(path)
        rows = []
        for p in problems:
            rows.append({
                "data_source": p.domain,
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_prompt_text(p)},
                ],
                "ability": "or_optimization",
                "reward_model": {"ground_truth": pack_ground_truth(p.to_dict())},
            })
        out = args.out_dir / f"grpo_{split}.parquet"
        pd.DataFrame(rows).to_parquet(out)
        print(f"✅ {split}: {len(rows)} 条 → {out}")


if __name__ == "__main__":
    main()
