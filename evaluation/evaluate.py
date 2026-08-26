# -*- coding: utf-8 -*-
"""
evaluate.py —— 六指标评估器（§5.1）+ 消融数据源
================================================

指标口径（与计划文档 §5.1 一一对应）：
    最优解命中率   hit_rate        gap<1% 且约束全满足的题占比      目标 >40%
    约束满足率     constraint_rate validator 零违规占比            目标 >90%
    平均迭代轮次   avg_rounds      轨迹中「第N轮」最大值均值         目标 <3.0
    平均推理时间   avg_latency     单题生成+校验耗时                 目标 <30s
    格式合规率     format_rate     能从轨迹提取出代码块(执行成败另计) 目标 >95%
    反思质量分     reflection      启发式分(人工抽检另行组织)        目标 >3.5/5

三种生成后端：
    vllm   服务器正式评估（吞吐高）
    hf     transformers 原生 generate（无 vllm 环境时的兜底）
    dummy  不加载任何模型，用「参考解包装成标准轨迹」当假输出 ——
           本地无 GPU 验证评估链路本身，以及给消融脚本当 SFT-only 前的 sanity check

用法：
    python evaluation/evaluate.py --model outputs/sft_model/final --tag sft --backend vllm
    python evaluation/evaluate.py --tag dummy_smoke --backend dummy     # 本地可跑
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import pipeline_config as cfg                      # noqa: E402
from data.prepare_sft_data import SYSTEM_PROMPT                 # noqa: E402
from data.schemas import load_problems                          # noqa: E402
from reward.grpo_reward import (count_iterations_in_trajectory, # noqa: E402
                                extract_code_from_trajectory,
                                score_reflection_quality)
from training.prepare_grpo_parquet import build_prompt_text     # noqa: E402


# ---------------------------------------------------------------------------
# 后端：模型路径 → 文本生成函数
#   vllm  → 批量签名 generate_many(list[p]) -> list[str]（吞吐优先）
#   hf/dummy → 单题签名 generate_one(p) -> str
# ---------------------------------------------------------------------------

def make_vllm_generator(model_path: str | None):
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_path or cfg.DEFAULT_MODEL.model_name_or_path,
              dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=8192)
    # 评估用贪心解码(temperature=0)：指标可复现，不引入采样噪声
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=4096)
    tok = llm.get_tokenizer()

    def render(p):
        return tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": build_prompt_text(p)}],
            tokenize=False, add_generation_prompt=True)

    def generate_many(problems):
        outs = llm.generate([render(p) for p in problems], sp)
        return [o.outputs[0].text for o in outs]

    return generate_many


def make_hf_generator(model_path: str | None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    # 🔧 review-fix：原实现无条件 PeftModel.from_pretrained(model_path)，与
    #    --model 帮助文本「传合并后完整模型目录」自相矛盾——裸 from_pretrained
    #    加载不了完整模型目录以外的 adapter，而传 merged 目录又因缺
    #    adapter_config.json 直接崩。与 P2 的 HFEngine 对齐：检测到
    #    adapter_config.json 才挂增量，否则按完整权重加载。
    base_path = cfg.DEFAULT_MODEL.model_name_or_path
    # 🔧 review-fix(第二轮)：dtype/device_map 按 CUDA 可用性选择（P2 HFEngine 同款）。
    #    原来无条件 bf16+device_map="auto"，本机 CPU-only torch 下 auto 分发
    #    会原生崩溃(SIGABRT)；服务器(CUDA)行为不变。
    load_kwargs = {"torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                   "device_map": "auto" if torch.cuda.is_available() else "cpu",
                   "trust_remote_code": True}
    adapter_cfg = Path(model_path) / "adapter_config.json" if model_path else None
    if adapter_cfg and adapter_cfg.exists():
        meta = json.loads(adapter_cfg.read_text(encoding="utf-8"))
        base_path = meta.get("base_model_name_or_path") or base_path
        # 路径型基座必须存在，否则 transformers 会把它当 HF repo id 抛出
        # 难懂的 HFValidationError（review-fix 第二轮）。hub id 不受影响。
        if (base_path.startswith("/") or base_path.startswith("./")) \
                and not Path(base_path).exists():
            raise FileNotFoundError(
                f"adapter 记录的基座不存在: {base_path} —— "
                "服务器上确认已执行 download_models.sh；或先用 training/merge_lora.py "
                "合并后把合并目录传给 --model")
        print(f"▶ 检测到 PEFT adapter，基座={base_path}")
        base = AutoModelForCausalLM.from_pretrained(base_path, **load_kwargs)
        model = PeftModel.from_pretrained(base, model_path)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path or base_path, **load_kwargs)
    model.eval()
    try:
        from training.common import load_tokenizer
        tok = load_tokenizer(model_path)
    except Exception:                                        # noqa: BLE001
        from training.common import load_tokenizer as lt
        tok = lt(None)

    def generate_one(p) -> str:
        text = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": build_prompt_text(p)}],
            tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(model.device)
        out = model.generate(**ids, max_new_tokens=4096, do_sample=False)
        return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

    return generate_one


def make_dummy_generator():
    """假输出 = 参考解包装成标准三轮轨迹。用途：
    ① 本地无 GPU 时验证「评估链路」本身；
    ② 消融实验里充当『未训练基座』的理想化对照（真实基座评估在服务器跑）。"""

    def generate_one(p) -> str:
        return (
            "<think>\n第1轮：建立数学模型并直接编写完整求解代码。\n```python\n"
            f"{p.solution_code}\n```\n"
            f"<execution_result>\n状态：optimal\n目标值：{p.optimal_value}\n"
            "</execution_result>\n验证：代入全部约束检查，均满足；目标值与最优一致。\n"
            "</think>\n"
            f"最终方案已通过验证，目标值为 {p.optimal_value}。"
        )

    return generate_one


# ---------------------------------------------------------------------------
# 单题评估 + 聚合
# ---------------------------------------------------------------------------

def evaluate_one(p, completion: str, latency_s: float) -> dict:
    """一道题的完整判定链路：格式 → 沙箱执行 → 独立校验 → 各分量得分。"""
    from verifier.ortools_verifier import verify_problem

    code = extract_code_from_trajectory(completion)
    vr = verify_problem(code, p.to_dict()) if code else None
    return {
        "problem_id": p.problem_id,
        "domain": p.domain,
        "difficulty": p.difficulty,
        "format_ok": vr is not None,
        "status": vr.status if vr else "no_code",
        "violations": vr.violations if vr else ["未提取到代码"],
        "gap": round(vr.gap, 6) if vr else 1.0,
        "rounds": count_iterations_in_trajectory(completion),
        "reflection": round(score_reflection_quality(completion), 3),
        "latency_s": round(latency_s, 2),
        "completion_chars": len(completion),
    }


def aggregate(records: list[dict]) -> dict:
    if not records:
        raise SystemExit("❌ 没有任何评估记录（测试文件为空或 --limit 0）")
    n = len(records)
    hit = sum(1 for r in records if r["status"] == "optimal")
    feas = sum(1 for r in records if r["status"] in ("feasible", "optimal"))
    fmt = sum(1 for r in records if r["format_ok"])
    by_domain: dict[str, dict] = {}
    for r in records:
        d = by_domain.setdefault(r["domain"], {"n": 0, "hit": 0, "feasible": 0})
        d["n"] += 1
        d["hit"] += r["status"] == "optimal"
        d["feasible"] += r["status"] in ("feasible", "optimal")

    return {
        "num_problems": n,
        "hit_rate": round(hit / n, 4),
        "constraint_rate": round(feas / n, 4),
        "avg_rounds": round(sum(r["rounds"] for r in records) / n, 2),
        "avg_latency_s": round(sum(r["latency_s"] for r in records) / n, 2),
        "format_rate": round(fmt / n, 4),
        "avg_reflection": round(sum(r["reflection"] for r in records) / n, 3),
        "by_domain": {k: {**v, "hit_rate": round(v["hit"] / v["n"], 4)}
                      for k, v in by_domain.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="vllm 后端必须传**合并后**的完整模型目录"
                         "(adapter 请先用 training/merge_lora.py 合并)；"
                         "hf 后端两者皆可(adapter 目录会自动回退加载基座)；dummy 后端忽略")
    ap.add_argument("--test", type=Path, default=cfg.PROCESSED_DIR / "self_built_test.jsonl")
    ap.add_argument("--backend", choices=["vllm", "hf", "dummy"], default="dummy")
    ap.add_argument("--tag", required=True, help="输出文件标识，如 sft/dpo/grpo")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cfg.ensure_dirs()
    problems = load_problems(args.test)[: args.limit]
    print(f"▶ 评估 [{args.tag}] backend={args.backend} 题数={len(problems)}")

    # ---- 生成（后端差异封装在 make_*_generator 里）----
    t0 = time.time()
    if args.backend == "vllm":
        completions = make_vllm_generator(args.model)(problems)
        per_item_latency = (time.time() - t0) / max(len(problems), 1)
    else:
        gen = make_hf_generator(args.model) if args.backend == "hf" else make_dummy_generator()
        completions, lats = [], []
        for p in problems:                       # 逐题计时：avg_latency 指标的原始数据
            ti = time.time()
            completions.append(gen(p))
            lats.append(time.time() - ti)
        per_item_latency = sum(lats) / max(len(lats), 1)
    print(f"  生成完成({time.time()-t0:.1f}s)，开始逐题校验")

    records = []
    for i, (p, comp) in enumerate(zip(problems, completions)):
        rec = evaluate_one(p, comp, per_item_latency)
        records.append(rec)
        print(f"  [{i+1}/{len(problems)}] {rec['problem_id']}: "
              f"{rec['status']} gap={rec['gap']} rounds={rec['rounds']}")

    summary = aggregate(records)
    # 保留前几条完整输出做 case study（§5.3）—— 全量存会撑爆 json，截断到 5 条
    samples = [
        {"problem_id": p.problem_id, "completion": comp[:4000]}
        for p, comp in list(zip(problems, completions))[:5]
    ]
    out = {
        "tag": args.tag,
        "model": args.model or "(none)",
        "backend": args.backend,
        "summary": summary,
        "records": records,
        "case_samples": samples,
    }
    out_path = cfg.OUTPUT_DIR / f"eval_{args.tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    s = summary
    print("\n" + "=" * 52)
    print(f"  [{args.tag}] 六指标汇总（§5.1 目标值对照）")
    print("=" * 52)
    print(f"  最优解命中率   {s['hit_rate']:.1%}   (目标 >40%)")
    print(f"  约束满足率     {s['constraint_rate']:.1%}   (目标 >90%)")
    print(f"  平均迭代轮次   {s['avg_rounds']}    (目标 <3.0)")
    print(f"  平均推理时间   {s['avg_latency_s']}s   (目标 <30s)")
    print(f"  格式合规率     {s['format_rate']:.1%}   (目标 >95%)")
    print(f"  反思质量分     {s['avg_reflection']}/1  (启发式；人工5分制另评)")
    print(f"\n✅ 明细: {out_path}")
    print("下一步: python evaluation/visualize.py")


if __name__ == "__main__":
    main()
