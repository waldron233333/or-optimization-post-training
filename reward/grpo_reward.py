# -*- coding: utf-8 -*-
"""
grpo_reward.py —— GRPO 四维奖励函数（§4.4）+ verl 接入适配器
============================================================

reward = 0.5·gap分 + 0.3·约束分 + 0.1·迭代效率分 + 0.1·反思质量分

四个分量怎么算（口径必须写死并保持全 pipeline 一致）：
    gap 分     = max(0, 1 - gap/0.10)，gap=0 → 1 分，gap≥10% → 0 分
    约束分     = validator 零违规 → 1，否则 0
    效率分     = max(0, 1 - (轮次-2)·0.2)，2 轮内拿满分（§5.1 目标 <3 轮）
    反思分     = 启发式打分 ∈ [0,1]（见 score_reflection_quality 的诚实说明）

两个刻意偏离计划文档公式的地方（都记录在 DEVLOG，面试可以主动讲）：
    1) 不可行解的 gap 分清零：原公式里一个「目标值很近但约束违反」的样本
       能拿 0.5 分 —— 这是在奖励「碰巧算对数字的错误建模」，必须堵死。
    2) 代码提取失败/执行报错统一给 error_penalty=-1 而不是 0：
       GRPO 是组内相对优势，-1 让坏样本在组内有明确的负梯度信号。

verl 接入：custom_reward_function 需要 (data_source, solution_str, ground_truth, extra_info)
签名，见文件底部的 verl_compute_score。problem 的全部校验材料打包在 extra_info 里，
由 prepare_grpo_parquet 写入数据集。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import pipeline_config as cfg                  # noqa: E402
from verifier.ortools_verifier import VerificationResult, verify  # noqa: E402


# ---------------------------------------------------------------------------
# 轨迹文本解析
# ---------------------------------------------------------------------------

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
_ROUND_RE = re.compile(r"(?:第\s*(\d+)\s*轮|[Rr]ound\s*(\d+))")


def extract_code_from_trajectory(trajectory: str) -> Optional[str]:
    """取**最后一个** python 代码块 —— 迭代式输出中最后一块才是最终方案。"""
    blocks = _CODE_BLOCK_RE.findall(trajectory or "")
    if blocks:
        return blocks[-1].strip()
    # 兜底：没有 markdown 围栏时，若全文像一段裸代码就直接当代码用
    stripped = (trajectory or "").strip()
    if ("def " in stripped or "import" in stripped) and "=" in stripped:
        return stripped
    return None


def count_iterations_in_trajectory(trajectory: str) -> int:
    """数迭代轮次：取所有「第 N 轮 / Round N」标记的最大值；无标记按 1 轮计。"""
    nums = [int(a or b) for a, b in _ROUND_RE.findall(trajectory or "")]
    return max(nums) if nums else 1


_REFLECT_POSITIVE = (
    "验证", "检查", "核对", "代入", "回代",
    "verify", "check", "constraint",
)
_REFLECT_FIX = ("修正", "修复", "改进", "调整", "fix", "revise", "improve")
_REFLECT_TARGET = ("目标值", "最优", "gap", "objective")


def score_reflection_quality(trajectory: str) -> float:
    """
    启发式反思质量分 ∈ [0,1]，三个维度各占 1/3：
        是否做了验证动作 / 是否有修正行为 / 是否围绕目标值讨论。

    ⚠️ 诚实声明：这是词面启发式，模型学会堆关键词就可能刷分（Goodhart 定律）。
    缓解手段：① 权重只占 0.1，刷分收益有限；② 评估阶段保留人工抽检
    （§5.1 的「反思质量分>3.5/5」本来就是人工口径）。后续可换成 LLM-as-judge。
    """
    t = (trajectory or "").lower()
    hit_verify = any(k.lower() in t for k in _REFLECT_POSITIVE)
    hit_fix = any(k.lower() in t for k in _REFLECT_FIX)
    hit_target = any(k.lower() in t for k in _REFLECT_TARGET)
    return (hit_verify + hit_fix + hit_target) / 3.0


# ---------------------------------------------------------------------------
# 主奖励计算
# ---------------------------------------------------------------------------

def compute_reward(
    trajectory: str,
    instance: Optional[dict],
    validator_code: Optional[str],
    optimal_value: Optional[float],
    rcfg: "cfg.RewardConfig | None" = None,
    return_breakdown: bool = False,
):
    """对一条完整轨迹打分。返回 float，或 (float, breakdown_dict)。"""
    rcfg = rcfg or cfg.DEFAULT_REWARD

    code = extract_code_from_trajectory(trajectory)
    if code is None:
        reward = rcfg.error_penalty
        breakdown = {"status": "no_code", "reason": "未找到可执行的代码块"}
        return (reward, breakdown) if return_breakdown else reward

    vr: VerificationResult = verify(code, instance, validator_code, optimal_value)

    if vr.status == "error":
        reward = rcfg.error_penalty * 0.5      # 执行报错比"没代码"轻一点，但仍是负信号
        breakdown = {"status": "error", **vr.to_dict()}
        return (reward, breakdown) if return_breakdown else reward

    # ---- 四个分量 ----
    constraints_ok = vr.constraints_satisfied
    reward_constraints = 1.0 if constraints_ok else 0.0
    # 刻意偏离①：不可行解不发放 gap 分（防止"数字对了但方案不可行"骗分）
    reward_gap = (max(0.0, 1.0 - vr.gap / rcfg.gap_scale)) if constraints_ok else 0.0

    n_rounds = count_iterations_in_trajectory(trajectory)
    reward_efficiency = max(0.0, 1.0 - (max(n_rounds, 1) - 2) * 0.2)

    reward_reflection = score_reflection_quality(trajectory)

    reward = (
        rcfg.w_gap * reward_gap
        + rcfg.w_constraints * reward_constraints
        + rcfg.w_efficiency * reward_efficiency
        + rcfg.w_reflection * reward_reflection
    )

    breakdown = {
        "status": vr.status,
        "rounds": n_rounds,
        "gap": round(vr.gap, 6),
        "components": {
            "gap": round(reward_gap, 4),
            "constraints": reward_constraints,
            "efficiency": round(reward_efficiency, 4),
            "reflection": round(reward_reflection, 4),
        },
        "weighted": {
            "gap": round(rcfg.w_gap * reward_gap, 4),
            "constraints": round(rcfg.w_constraints * reward_constraints, 4),
            "efficiency": round(rcfg.w_efficiency * reward_efficiency, 4),
            "reflection": round(rcfg.w_reflection * reward_reflection, 4),
        },
    }
    return (reward, breakdown) if return_breakdown else reward


# ---------------------------------------------------------------------------
# verl 适配层
# ---------------------------------------------------------------------------

def pack_ground_truth(problem: dict) -> str:
    """把校验材料压成 JSON 字符串存进 parquet 的 ground_truth 列。

    为什么塞字符串而不是分开多列？—— verl 的数据管线对自定义列的支持
    以 extra_info dict 最稳，序列化成 JSON 是社区通用做法。
    """
    return json.dumps({
        "instance": problem.get("instance"),
        "validator_code": problem.get("validator_code"),
        "optimal_value": problem.get("optimal_value"),
    }, ensure_ascii=False)


def verl_compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[dict] = None,
    return_breakdown: bool = False,
):
    """verl custom_reward_function 入口（配置指向本函数：path=..., name=verl_compute_score）。

    注意：这个函数跑在 verl 的 reward worker 进程里（CPU），不在训练主进程，
    所以沙箱超时只会拖慢该条样本，不会打断 GPU 训练循环。
    """
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    return compute_reward(
        solution_str,
        instance=gt.get("instance"),
        validator_code=gt.get("validator_code"),
        optimal_value=gt.get("optimal_value"),
        return_breakdown=return_breakdown,
    )


if __name__ == "__main__":
    # 冒烟：对一道题的三种典型轨迹打分，肉眼检查区分度
    from data.schemas import load_problems

    cfg.ensure_dirs()
    path = cfg.PROCESSED_DIR / "self_built_all.jsonl"
    problems = load_problems(path)
    p = problems[0]

    good = f"第1轮：建模。\n```python\n{p.solution_code}\n```\n验证：约束满足，目标值={p.optimal_value}"
    lazy = "直接给答案：\n```python\nresult={'objective': 999999}\n```"
    liar = f"第1轮：\n```python\n{p.solution_code}\n```\n"
    liar = liar.replace(str(p.optimal_value), "0.01")   # 伪造结果数字

    for name, traj in [("good", good), ("lazy", lazy)]:
        r, bd = compute_reward(traj, p.instance, p.validator_code, p.optimal_value, return_breakdown=True)
        print(f"{name}: reward={r:.4f}  {bd}")
