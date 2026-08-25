# -*- coding: utf-8 -*-
"""
common.py —— 训练侧公共工具：模型/分词器加载、LoRA 挂载、冒烟模型构造
====================================================================

为什么单独一个 common：
    SFT/DPO/GRPO 三份脚本都要「按同一套配置加载同一个基座 + 同一副 LoRA」，
    散落三处迟早改出三个版本 —— 这是复现性事故的头号来源。

--smoke-test 的意义（本地无 GPU 也能验证训练脚本接线正确）：
    用 AutoModelForCausalLM.from_config 构造一个 hidden_size≈64 的随机权重小模型，
    走一遍 dataloader → forward → loss → backward 的完整链路。
    它验证的是**我们的代码**（数据格式/collator/masking/trainer参数），
    不是模型能力 —— 把「代码有没有写对」和「训练效果好不好」两类问题解耦，
    是服务器时间紧张时最重要的工程习惯。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import pipeline_config as cfg      # noqa: E402


def load_tokenizer(model_name_or_path: str | None = None):
    from transformers import AutoTokenizer

    name = model_name_or_path or cfg.DEFAULT_MODEL.model_name_or_path
    try:
        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    except OSError:
        # 本地没有模型权重目录时回退到在线名（服务器上不会走到这）
        print(f"⚠️ 本地路径 {name} 不存在，回退到 {cfg.DEFAULT_MODEL.hf_fallback}")
        tok = AutoTokenizer.from_pretrained(cfg.DEFAULT_MODEL.hf_fallback, trust_remote_code=True)
    if tok.pad_token is None:                   # Qwen 系列 pad=eos 是常规操作
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(model_name_or_path: str | None, smoke_test: bool, cpu: bool):
    """按需返回真模型或冒烟小模型。bf16 只在 CUDA 上开（Mac MPS 对 bf16 支持不全）。"""
    import torch
    from transformers import AutoModelForCausalLM

    if smoke_test:
        # 随机初始化微型 Qwen3 结构：只保证张量形状与真实模型同构
        from transformers import Qwen3Config
        import transformers

        tiny_cfg = Qwen3Config(
            vocab_size=151936 if not cpu else 2048,   # CPU 上连词表都缩小，快出结果
            hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=1024,
        )
        print("🧪 [SMOKE] 构造微型随机模型(hidden=64, layers=2)")
        return AutoModelForCausalLM.from_config(tiny_cfg)

    name = model_name_or_path or cfg.DEFAULT_MODEL.model_name_or_path
    dtype_kwargs = {}
    if not cpu and torch.cuda.is_available():
        dtype_kwargs["torch_dtype"] = torch.bfloat16     # A800: bf16 比 fp16 数值稳(§3.2)
    model = AutoModelForCausalLM.from_pretrained(
        name,
        trust_remote_code=True,
        **dtype_kwargs,
    )
    return model


def attach_lora(model, smoke_test: bool = False):
    """挂 LoRA。r/alpha/target_modules 全部来自 configs（§3.2 表）。"""
    from peft import LoraConfig, get_peft_model

    if smoke_test:                       # 冒烟时目标模块名随微型结构变化，宽松匹配
        targets = [".*q_proj.*", ".*k_proj.*", ".*v_proj.*", ".*o_proj.*"]
    else:
        targets = list(cfg.DEFAULT_MODEL.lora_target_modules)

    lora = LoraConfig(
        r=cfg.DEFAULT_MODEL.lora_r,
        lora_alpha=cfg.DEFAULT_MODEL.lora_alpha,
        lora_dropout=cfg.DEFAULT_MODEL.lora_dropout,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model


def setup_logging(output_name: str):
    """所有训练脚本统一的日志落盘：logs/<name>_<ts>.log + stdout 双写。"""
    import logging
    from datetime import datetime

    cfg.ensure_dirs()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    logfile = cfg.LOG_DIR / f"{output_name}_{ts}.log"
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(logfile)]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=handlers, force=True)
    logging.getLogger("Training").info(f"log file: {logfile}")
    return logfile


def resolve_model_arg(args) -> str | None:
    """--base-model 覆盖 > 配置默认；DPO/GRPO 阶段通常指向上游 adapter 合并目录。"""
    return getattr(args, "base_model", None) or cfg.DEFAULT_MODEL.model_name_or_path
