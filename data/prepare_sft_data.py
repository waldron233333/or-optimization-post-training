# -*- coding: utf-8 -*-
"""
prepare_sft_data.py —— SFT 冷启动数据集组装（§2.2 数据格式 → 训练用 jsonl）
==========================================================================

输入：data/processed/self_built_all.jsonl（必须）
      data/raw/resocratic/*.jsonl、data/raw/optibench/*.jsonl（可选，有就合并）

输出：data/processed/sft_train.jsonl，每行：
    {
      "messages": [ {"role":"system",...}, {"role":"user",...}, {"role":"assistant",...} ],
      "problem_id": ..., "source": ..., "num_rounds": 3,
      "mask_spans_hint": true        # 提示训练侧对 <execution_result> 做 loss masking
    }

Retrieved Token Masking（RTM）的数据侧约定：
    助手回复里的执行结果段统一包在 <execution_result> ... </execution_result> 里。
    这些内容来自环境（沙箱执行），不是模型自己生成的 token ——
    training/sft_train.py 的 LossMaskingTrainer 会把这段的 label 置为 -100，
    让模型只对自己「建模/决策/修正」的部分负责（§10 面试话术的实现落点）。

用法：
    python data/prepare_sft_data.py                    # 自研题 + 已下载的外部数据
    python data/prepare_sft_data.py --only self_built  # 只用自研20题(最小可跑)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import pipeline_config as cfg                      # noqa: E402
from data.schemas import Problem, load_problems                 # noqa: E402
from data.trajectory_synthesis import build_iterations          # noqa: E402

SYSTEM_PROMPT = (
    "你是一位资深运筹优化专家。请针对给定问题完成：建立数学模型 → 编写 Python 代码求解 "
   "→ 执行验证约束满足性 → 若有问题则修正并重新求解。全程使用给定的迭代格式输出。"
)

USER_TEMPLATE = (
    "解决以下运筹优化问题：\n{nl}\n\n"
    "数学模型提示：\n- 变量：{variables}\n- 目标：{objective}\n"
    "请按以下步骤思考：\n"
    "1. 建立数学模型\n2. 编写 Python 代码求解（读取全局变量 INSTANCE 获取题面参数）\n"
    "3. 验证约束满足性\n4. 如有问题，修正模型并重新求解\n"
    "每轮以「第N轮：」开头，代码放进 ```python 围栏；执行结果将由环境回填。\n"
)

_FINAL_MODELING = {
    "logistics_vrp": ("完整模型：客户访问约束+车辆流平衡+MTZ载重消子回路一起交给精确求解器(SCIP)，"
                      "并从最优解反解出各车路径。"),
    "inventory_eoq": ("完整模型：引入拉格朗日乘子 λ 处理仓储容量约束，Q_i(λ)=√(2DS/(h+2λv))，"
                      "对 λ 二分至容量恰好卡满。"),
    "facility_location": "完整模型：开门变量+单源指派+容量约束交给 CP-SAT 精确求解。",
    "network_design": "完整模型：开弧固定成本与流量可变成本联合优化，CP-SAT 精确求解。",
}


def render_execution_result(er: dict) -> str:
    """执行结果 → 文本块。**必须**用 <execution_result> 包裹 —— RTM 靠它定位。"""
    lines = ["<execution_result>"]
    lines.append(f"状态：{er['status']}")
    lines.append(f"目标值：{er['objective']}")
    if er.get("constraint_violations"):
        for v in er["constraint_violations"][:5]:
            lines.append(f"- 违规：{v}")
    if er.get("gap_to_optimal"):
        lines.append(f"与最优差距：{er['gap_to_optimal']}")
    lines.append("</execution_result>")
    return "\n".join(lines)


def render_assistant_completion(iterations: list[dict]) -> str:
    """三轮迭代 → 助手单条回复文本（§4.2 的 format_sft_example 的落地版）。"""
    parts = ["<think>"]
    for it in iterations:
        parts.append(f"\n第{it['round']}轮：")
        parts.append(f"建模：{it['modeling']}")
        parts.append(f"```python\n{it['code']}\n```")
        parts.append(render_execution_result(it["execution_result"]))
        parts.append(f"反馈：{it['feedback']}")
    final = iterations[-1]["execution_result"]
    parts.append("</think>")
    parts.append(
        f"\n最终方案已通过全部约束校验：目标值 {final['objective']}，"
        f"完整求解代码见第{iterations[-1]['round']}轮。"
    )
    return "\n".join(parts)


def make_sample(p: Problem) -> dict:
    """一道自研题 → 一条 SFT 样本（含真实计算的三轮轨迹）。"""
    iterations = build_iterations(
        p.domain, p.instance, p.optimal_value,
        final_modeling=_FINAL_MODELING[p.domain],
        final_code=p.solution_code,
    )
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(
                nl=p.natural_language,
                variables=p.mathematical_model.get("variables", ""),
                objective=p.mathematical_model.get("objective", ""),
            )},
            {"role": "assistant", "content": render_assistant_completion(iterations)},
        ],
        "problem_id": p.problem_id,
        "source": "self_built",
        "num_rounds": len(iterations),
        "optimal_value": p.optimal_value,
        "mask_spans_hint": True,
    }


# ---------------------------------------------------------------------------
# 外部数据适配器（数据未下载时自动跳过，不报错 —— 服务器上下载后重跑即可并入）
# ---------------------------------------------------------------------------

def _load_external(path_glob: str, source_name: str, limit: int, rng: random.Random):
    """容错式外部数据加载：解析失败跳过并计数，绝不因脏样本中断整个 pipeline。"""
    samples, failed = [], 0
    files = sorted(Path(cfg.RAW_DIR).glob(path_glob))
    if not files:
        print(f"  ⏭️ [{source_name}] 未找到原始数据({path_glob})，跳过 —— "
              f"服务器上执行 scripts/download_*.sh 后重跑本脚本即会并入")
        return samples

    for fp in files:
        with open(fp, encoding="utf-8") as f:
            for line in f:
                if len(samples) >= limit:
                    break
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    failed += 1
                    continue
                sample = _adapt_record(rec, source_name)
                if sample is None:
                    failed += 1
                else:
                    samples.append(sample)
    print(f"  ✅ [{source_name}] 收纳 {len(samples)} 条（解析失败跳过 {failed} 条）")
    return samples


def _adapt_record(rec: dict, source_name: str) -> dict | None:
    """
    外部记录 → 统一 SFT 格式的最小适配。

    ReSocratic/OptiBench 字段随版本漂移，这里只做「尽力提取」：
    必须能找到题目文本与解答文本，否则返回 None（计入失败数，写日志可查）。
    """
    problem_text = rec.get("question") or rec.get("problem") or rec.get("input")
    answer_text = rec.get("solution") or rec.get("answer") or rec.get("output")
    if not problem_text or not answer_text:
        return None
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"解决以下运筹优化问题：\n{problem_text}"},
            {"role": "assistant", "content": str(answer_text)},
        ],
        "problem_id": f"{source_name}_{rec.get('id', 'NA')}",
        "source": source_name,
        "num_rounds": 0,
        "mask_spans_hint": False,       # 外部数据没有我们的 execution_result 协议
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["self_built"], default=None)
    args = ap.parse_args()

    cfg.ensure_dirs()
    rng = random.Random(cfg.DEFAULT_DATA.split_seed)
    dc = cfg.DEFAULT_DATA

    # ---- 自研题（领域验证的核心，永远纳入）----
    problems = load_problems(cfg.PROCESSED_DIR / "self_built_all.jsonl")
    print(f"▶ 合成自研题轨迹：{len(problems)} 题")
    samples = []
    for p in problems:
        try:
            samples.append(make_sample(p))
        except Exception as e:                                   # noqa: BLE001
            print(f"  ❌ {p.problem_id} 轨迹合成失败: {type(e).__name__}: {e}")
    print(f"  ✅ 自研样本 {len(samples)} 条")

    # ---- 外部数据（可选）----
    if args.only != "self_built":
        samples += _load_external("resocratic/*.jsonl", "resocratic",
                                  dc.sft_resocratic_sample, rng)
        samples += _load_external("optibench/*.jsonl", "optibench",
                                  dc.optibench_lp_max, rng)

    rng.shuffle(samples)                                          # 打混来源，防分布偏斜
    out = cfg.PROCESSED_DIR / "sft_train.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    from collections import Counter
    src_counter = Counter(s["source"] for s in samples)
    print(f"\n✅ 写出 {len(samples)} 条 → {out}")
    print(f"   来源分布: {dict(src_counter)}")


if __name__ == "__main__":
    main()
