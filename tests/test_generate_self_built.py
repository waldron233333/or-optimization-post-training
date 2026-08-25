# -*- coding: utf-8 -*-
"""
test_generate_self_built.py —— 数据生成器 + 参考求解器 + validator 的闭环自洽测试
==============================================================================

这组测试回答一个面试必问的问题：「你怎么保证 ground truth 是对的？」
答案就藏在这些断言里：
    1) 参考解必须通过自家 validator（独立重算，不是自己信自己）
    2) solution_code 放进沙箱重跑一遍，结果必须仍是 optimal
       （验证「存进数据集的代码」和「算出 optimal_value 的代码」是同一份行为）
    3) 同种子重跑，optimal_value 必须逐位一致（可复现性）
"""

import pytest

from configs import pipeline_config as cfg
from data.generate_self_built import MAKERS, generate_domain
from data.reference_solvers import DOMAIN_TAG, SOLVERS
from data.validators import VALIDATORS, build_validator_program

ALL_DOMAINS = list(MAKERS)


@pytest.fixture(scope="module")
def one_problem_per_domain():
    """module 级夹具：每个领域只生成 easy 一题，控制测试时长。"""
    out = {}
    for domain in ALL_DOMAINS:
        problems = generate_domain(domain, count=1, seed=cfg.DEFAULT_DATA.self_built_seed)
        out[domain] = problems[0]
    return out


@pytest.mark.parametrize("domain", ALL_DOMAINS)
def test_schema_valid(domain, one_problem_per_domain):
    p = one_problem_per_domain[domain]
    assert p.validate() == [], f"schema 校验失败: {p.validate()}"
    assert p.instance is not None and p.validator_code
    assert "solve" in p.solution_code


@pytest.mark.parametrize("domain", ALL_DOMAINS)
def test_reference_solution_passes_own_validator(domain, one_problem_per_domain):
    """参考解过自家校验 —— generator 内部也做了，这里独立再验一次（防御性冗余）。"""
    p = one_problem_per_domain[domain]
    result = SOLVERS[domain](p.instance)
    errs = VALIDATORS[domain](result, p.instance)
    assert errs == []
    assert abs(result["objective"] - p.optimal_value) < 1e-6 * max(1, abs(p.optimal_value))


@pytest.mark.parametrize("domain", ALL_DOMAINS)
def test_solution_code_in_sandbox_is_optimal(domain, one_problem_per_domain):
    """端到端：solution_code → 沙箱执行 → validator → 判定 optimal。
    这正是 GRPO 里一条「满分样本」的完整判定链路。"""
    from verifier.ortools_verifier import verify_problem

    p = one_problem_per_domain[domain]
    vr = verify_problem(p.solution_code, p.to_dict())
    assert vr.status == "optimal", f"{p.problem_id}: {vr.to_dict()}"
    assert vr.violations == []


def test_validator_catches_objective_lying():
    """防作弊核心断言：决策变量合法但谎报 objective → 必须抓出来。
    模拟 reward hacking：模型抄了最优路线却把分数改大/改小。"""
    domain = "facility_location"
    p = generate_domain(domain, count=1, seed=7)[0]
    honest = SOLVERS[domain](p.instance)

    liar = dict(honest, objective=honest["objective"] * 0.5)   # 谎报一半成本
    assert any("不符" in e for e in VALIDATORS[domain](liar, p.instance))


def test_validator_catches_constraint_violation():
    """构造一个可行但超容量的指派方案，validator 必须拒绝。"""
    domain = "facility_location"
    p = generate_domain(domain, count=1, seed=7)[0]
    inst = p.instance
    # 全部塞给 0 号设施：几乎必然超容量；即便没超，固定成本项也会让目标值对不上
    fake = {
        "objective": sum(inst["fixed_costs"]) + 0,
        "open_facilities": list(range(inst["num_facilities"])),
        "assignments": {str(i): 0 for i in range(inst["num_customers"])},
    }
    errs = VALIDATORS[domain](fake, inst)
    assert errs, "明显违规的方案竟然通过了校验？"


def test_validator_program_executes_standalone():
    """build_validator_program 产出的片段必须在空命名空间可独立 exec。
    （回归测试：曾经只导出函数体导致 NameError，见 DEVLOG。）"""
    for domain in ALL_DOMAINS:
        program = build_validator_program(domain)
        ns: dict = {}
        exec(compile(program, "<validator_test>", "exec"), ns)  # noqa: S102
        assert callable(ns["VALIDATE"])
        # 对参考解跑一次完整独立校验
        p = generate_domain(domain, count=1, seed=11)[0]
        result = SOLVERS[domain](p.instance)
        assert ns["VALIDATE"](result, p.instance) == []


def test_reproducibility_same_seed():
    """同种子两次生成，题面与 optimal_value 完全一致 —— 数据集可复现的底线。"""
    a = generate_domain("inventory_eoq", count=2, seed=99)
    b = generate_domain("inventory_eoq", count=2, seed=99)
    assert [x.to_dict() for x in a] == [x.to_dict() for x in b]


def test_difficulty_scaling_changes_instance_size():
    """难度参数确实在放大规模（否则「hard」就是自欺欺人）。"""
    from data.generate_self_built import make_vrp
    import random

    easy, _, _ = make_vrp(random.Random(1), "easy")
    hard, _, _ = make_vrp(random.Random(1), "hard")
    assert hard["num_customers"] > easy["num_customers"]
    assert hard["num_vehicles"] >= easy["num_vehicles"]


def test_vrp_route_reconstruction_terminates():
    """回归测试（DEVLOG D0-18）：路径反解的 genexp 曾因自由变量 `j`
    解析到外层残留值导致 cur 永不推进、无限循环。本测试保证：
    反解出的 routes 必须恰好覆盖全部客户且与 validator 和解。"""
    from data.reference_solvers import solve_vrp

    p = generate_domain("logistics_vrp", count=2, seed=5)[1]   # medium 规模即可
    result = solve_vrp(p.instance)
    visited = sorted(n for rt in result["routes"] for n in rt)
    assert visited == list(range(1, p.instance["num_customers"] + 1))
    assert VALIDATORS["logistics_vrp"](result, p.instance) == []
