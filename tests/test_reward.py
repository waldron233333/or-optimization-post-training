# -*- coding: utf-8 -*-
"""
test_reward.py —— 四维奖励函数的区分度测试（GRPO 成败的关键假设）
================================================================

GRPO 依赖一个核心前提：reward 必须把「好轨迹」和「坏轨迹」拉开差距。
这组测试就是在**训练开始之前**验证这个前提 —— reward 没有区分度，
训出来的模型必然学不到东西（§8 风险表「reward 不收敛」的第一排查项）。
"""

import pytest

from configs import pipeline_config as cfg
from data.generate_self_built import generate_domain
from reward.grpo_reward import (compute_reward, count_iterations_in_trajectory,
                                extract_code_from_trajectory,
                                score_reflection_quality, verl_compute_score)


@pytest.fixture(scope="module")
def problem():
    return generate_domain("logistics_vrp", count=1, seed=cfg.DEFAULT_DATA.self_built_seed)[0]


def test_extract_code_takes_last_block():
    traj = "第一版\n```python\nresult={'objective':1}\n```\n修正后\n```python\nresult={'objective':2}\n```"
    assert "objective':2" in extract_code_from_trajectory(traj)


def test_count_iterations():
    assert count_iterations_in_trajectory("第1轮...\n第2轮...\n第5轮...") == 5
    assert count_iterations_in_trajectory("Round 3 done") == 3
    assert count_iterations_in_trajectory("没有任何标记") == 1


def test_reward_separates_good_from_lazy(problem):
    """满分轨迹 vs 躺平轨迹：差距必须显著（>0.4），否则 GRPO 无从学习。"""
    good = (f"第1轮：建模求解。\n```python\n{problem.solution_code}\n```\n"
            f"<execution_result>\n状态：optimal\n目标值：{problem.optimal_value}\n"
            "</execution_result>\n验证：约束全部满足，gap=0%。\n")
    lazy = "直接给答案，不验证：\n```python\nprint('答案大概是100')\n```"

    r_good = compute_reward(good, problem.instance, problem.validator_code, problem.optimal_value)
    r_lazy = compute_reward(lazy, problem.instance, problem.validator_code, problem.optimal_value)
    assert r_good > r_lazy + 0.4, f"区分度不足: good={r_good}, lazy={r_lazy}"


def test_liar_gets_zero_gap_points(problem):
    """防作弊断言②：谎报 objective 的「方案」即使代码能跑也拿不到 gap 分。"""
    liar_code = (
        f"{problem.solution_code}\nresult['objective'] = 12345678.0\n"
        f"result = {{'objective': 12345678.0}}"
    )
    traj = f"```python\n{liar_code}\n```"
    r, bd = compute_reward(traj, problem.instance, problem.validator_code,
                           problem.optimal_value, return_breakdown=True)
    assert bd["components"]["gap"] == 0.0          # 重算不符 → gap 分清零
    assert bd["status"] == "invalid"


def test_no_code_and_error_are_negative(problem):
    r_nocode = compute_reward("我不会做", problem.instance, problem.validator_code,
                              problem.optimal_value)
    r_error = compute_reward("```python\nraise ValueError('x')\n```",
                             problem.instance, problem.validator_code, problem.optimal_value)
    assert r_nocode <= -1.0                        # error_penalty
    assert r_error < 0                             # 报错也是负信号但轻于 no_code


def test_verl_adapter_signature(problem):
    """verl custom_reward_function 的四参签名必须原样可用（集成前先单测）。"""
    gt = '{"instance": null, "validator_code": null, "optimal_value": 10}'
    score = verl_compute_score("logistics_vrp", "```python\nresult={'objective':10}\n```", gt)
    assert isinstance(score, float)


def test_reflection_heuristic_bounded():
    assert score_reflection_quality("") == 0.0
    s = score_reflection_quality("我验证了每条约束，发现超容量，于是修正了指派并复核目标值 objective")
    assert s == 1.0                                # 三类关键词全命中
    assert 0 <= score_reflection_quality("随便说两句") <= 1
