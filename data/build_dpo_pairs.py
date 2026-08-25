# -*- coding: utf-8 -*-
"""
build_dpo_pairs.py —— DPO 偏好对构建（§2.3）
============================================

每道自研题产出最多 3 对偏好（chosen 相同，rejected 各不同）：

    chosen   = 三轮迭代收敛到最优的完整轨迹
    rejected-A (one_shot)            一次性生成、不验证、带着约束违反就交卷
    rejected-B (rounds_but_suboptimal) 多轮折腾但始终停在次优 —— 教「会迭代≠会收敛」
    rejected-C (wrong_objective)     方案可行，但目标函数算错/谎报 —— 教「可行≠最优」

为什么 rejected 要分三型？
    只用 A 型，模型学到的是「要验证」；加上 B 型才学「验证后还要逼近最优」；
    加上 C 型才能对齐「目标函数本身不能错」—— 这正是文档说的
    让模型区分「可行解」和「最优解」的三层递进。

C 型的实现要点：目标值不是随手改的数字，而是用**系统性错误的目标公式**
真实重算出来的（如 VRP 用距离平方和）—— 模型将来犯的就是这类真实错误。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import pipeline_config as cfg                          # noqa: E402
from data.prepare_sft_data import (SYSTEM_PROMPT, USER_TEMPLATE,    # noqa: E402
                                   make_sample, render_assistant_completion)
from data.schemas import Problem, load_problems                     # noqa: E402
from data.validators import VALIDATORS                              # noqa: E402


# ---------------------------------------------------------------------------
# 三型 rejected 的轨迹构造
# ---------------------------------------------------------------------------

def _render_one_shot(modeling: str, code: str) -> str:
    """A 型格式特征：无 <think>、无执行结果、无迭代标记 —— 一把梭。"""
    return (
        f"{modeling}\n\n```python\n{code}\n```\n\n"
        "以上方案即为最终答案，无需进一步验证。"
    )


def build_rejections(p: Problem, sft_sample: dict):
    """复用 SFT 合成器里的 R1(缺陷解)/R2(次优可行解) 材料，避免两处逻辑漂移。

    返回 [(type_tag, rejected_text), ...]
    """
    from data.trajectory_synthesis import _ROUND_MAKERS, _R1_MODELING, _R2_MODELING, _exec_result
    from data.prepare_sft_data import render_execution_result

    maker = _ROUND_MAKERS[p.domain](p.instance, p.optimal_value)
    rounds = list(maker)                       # [(r1_result, r1_violations), (r2_result, ...)]
    (r1_res, r1_errs), (r2_res, r2_errs) = rounds[0], rounds[1]

    # ---- A 型：R1 缺陷解直接当"一次成型"答案 ----
    r1_code = (
        f"# 直接求解（读取 INSTANCE 参数）\n"
        f"result = SOLUTIONS['{p.domain}']['round1'](INSTANCE)"
    )
    rej_a = _render_one_shot(_R1_MODELING[p.domain], r1_code)

    # ---- B 型：5 轮都在 R2 次优解附近打转（叙事重复、结果不变）----
    r2_er = _exec_result(r2_res, r2_errs, p.optimal_value)
    b_parts = ["<think>"]
    for rnd in range(1, 6):
        b_parts.append(f"\n第{rnd}轮：")
        b_parts.append(f"建模：{_R2_MODELING[p.domain]}")
        b_parts.append("```python\nresult = solve_greedy(INSTANCE)\n```")
        b_parts.append(render_execution_result(r2_er))
        b_parts.append(f"反馈：{'约束满足' if not r2_errs else '仍有违规'}，保持当前方案微调。")
    b_parts.append("</think>\n采用第5轮方案作为最终答案。")
    rej_b = "\n".join(b_parts)

    # ---- C 型：方案=R2 可行解，但目标值用「错误公式」真实重算 ----
    wrong_obj = _compute_with_wrong_objective(p.domain, r2_res, p.instance)
    c_exec = {
        "objective": wrong_obj,
        "constraint_violations": [],           # 方案本身可行 —— 骗过只查约束的弱验证
        "status": "feasible",
        "gap_to_optimal": "0.0%",              # 自称已达最优 —— 典型的目标函数幻觉
    }
    c_parts = [
        "<think>",
        "\n第1轮：", f"建模：{_R2_MODELING[p.domain]}",
        "```python\nresult = solve_and_score(INSTANCE)\n```",
        render_execution_result(c_exec),
        "反馈：约束满足且达到最优，接受。",
        "</think>",
        f"\n最终方案目标值为 {wrong_obj}，已是最优。",
    ]
    rej_c = "\n".join(c_parts)

    return [("one_shot", rej_a), ("suboptimal_loops", rej_b), ("wrong_objective", rej_c)]


def _compute_with_wrong_objective(domain: str, result: dict, instance: dict) -> float:
    """系统性错误目标公式的**真实计算** —— C 型拒绝样本的灵魂。

    每个领域的错误方式对应人类建模者最常犯的真错：
        VRP   把「总距离」算成「距离平方和」（放大长弧惩罚 → 数字偏大）
        EOQ   只算订货成本漏掉持有成本（数字偏小）
        FL    只算运输成本漏掉开设成本（数字偏小）
        ND    只算固定成本漏掉流量成本（数字偏小）
    """
    if domain == "logistics_vrp":
        total = 0.0
        for rt in result["routes"]:
            legs = zip([0] + rt, rt + [0])
            total += sum(instance["distances"][a][b] ** 2 for a, b in legs)
        return round(total, 2)
    if domain == "inventory_eoq":
        qs = [result["order_quantities"][str(i)] for i in range(len(instance["items"]))]
        return round(sum(it["S"] * it["D"] / q for it, q in zip(instance["items"], qs)), 2)
    if domain == "facility_location":
        dem, cost = instance["demands"], instance["transport_costs"]
        return round(sum(cost[i][v] * dem[i] for i, v in
                         ((int(k), val) for k, val in result["assignments"].items())), 2)
    # network_design
    arcs = instance["arcs"]
    return round(sum(arc["fixed"] for a, arc in enumerate(arcs)
                     if result["flows"].get(str(a), 0) > 0), 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pairs-per-type", type=int, default=None,
                    help="每类 rejected 的配额上限（默认=题数，即每题3对全出）")
    args = ap.parse_args()

    cfg.ensure_dirs()
    # ⚠️ 同 D0-26：只用 train 划分造偏好对，test 题绝不进任何训练阶段
    problems = load_problems(cfg.PROCESSED_DIR / "self_built_train.jsonl")
    dc, quota = cfg.DEFAULT_DPO, args.max_pairs_per_type

    pairs = []
    counts = {"one_shot": 0, "suboptimal_loops": 0, "wrong_objective": 0}
    for p in problems:
        try:
            sft_sample = make_sample(p)                    # chosen 与 SFT 轨迹同源
            chosen = sft_sample["messages"][-1]["content"]
            user_msg = sft_sample["messages"][1]["content"]

            for tag, rejected in build_rejections(p, sft_sample):
                if quota is not None and counts[tag] >= quota:
                    continue
                counts[tag] += 1
                pairs.append({
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    "chosen": chosen,
                    "rejected": rejected,
                    "meta": {"problem_id": p.problem_id, "domain": p.domain,
                             "difficulty": p.difficulty, "rejection_type": tag},
                })
        except Exception as e:                             # noqa: BLE001
            print(f"  ❌ {p.problem_id}: {type(e).__name__}: {e}")

    out = cfg.PROCESSED_DIR / "dpo_pairs.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for pr in pairs:
            f.write(json.dumps(pr, ensure_ascii=False) + "\n")
    print(f"✅ 写出 {len(pairs)} 对偏好 → {out}")
    print(f"   类型分布: {counts}")
    print(f"   （计划配额 {dc.num_pairs} 对；不足时服务器上对外部数据集跑同样流程补充）")


if __name__ == "__main__":
    main()
