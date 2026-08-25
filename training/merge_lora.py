# -*- coding: utf-8 -*-
"""
merge_lora.py —— 把 LoRA adapter 合并进基座，导出完整模型
==========================================================

为什么需要这步（review-R7）：
    SFT/DPO 保存的是 PEFT adapter（只有 ~100MB 的低秩增量），而
    vLLM 的 LLM(model=path) 不认裸 adapter 目录 —— 直接传会加载失败或
    静默退化。评估前先合并成完整模型是标准做法。

显存/内存：在 CPU 上合并（device_map="cpu"），4B 模型约需 16GB 内存，
    不占 GPU 显存 —— 服务器上训练间隙跑即可。

用法：
    python training/merge_lora.py --adapter outputs/sft_model/final --tag sft
    python evaluation/evaluate.py --model outputs/merged_sft --backend vllm --tag sft
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import pipeline_config as cfg      # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="PEFT adapter 目录")
    ap.add_argument("--base", default=None, help="基座模型路径(默认配置中的 Qwen3-4B)")
    ap.add_argument("--out", default=None, help="输出目录(默认 outputs/merged_<adapter名>)")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = args.base or cfg.DEFAULT_MODEL.model_name_or_path
    out = args.out or str(cfg.OUTPUT_DIR / f"merged_{Path(args.adapter).parent.name}")

    print(f"▶ 基座: {base}")
    print(f"▶ adapter: {args.adapter}")

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype,
                                                 device_map="cpu", trust_remote_code=True)
    model = PeftModel.from_pretrained(model, args.adapter)
    print("▶ 合并中 (merge_and_unload)...")
    model = model.merge_and_unload()

    Path(out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True)
    tok.save_pretrained(out)
    print(f"✅ 完整模型已保存: {out}")


if __name__ == "__main__":
    main()
