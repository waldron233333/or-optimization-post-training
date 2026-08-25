# -*- coding: utf-8 -*-
"""
ortools_verifier.py —— 语义校验层：沙箱结果 → 「可行/最优/作弊/报错」判定
========================================================================

在 sandbox（能跑、跑出数）之上回答三个问题：
    1) 约束满足吗？   → exec 数据集里的 validator_code，从**原始决策变量**独立重算
    2) 离最优多远？   → gap = |objective − optimal_value| / |optimal_value|
    3) 这个数可信吗？ → validator 会把「自报 objective vs 重算值」交叉核对，
                        对不上直接判 invalid（防 reward hacking）

输出 VerificationResult 直接被 reward/grpo_reward.py 和 evaluation/ 消费。

status 判定规则（与 §4.4 / §5.1 口径对齐）：
    error      沙箱没跑出结果（超时/异常/no_result）
    invalid    跑出来了但 validator 报告违规（不可行 or 谎报目标值）
    feasible   约束满足，gap ≥ 1%
    optimal    约束满足且 gap < 1%（§5.1「最优解命中」口径）
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import pipeline_config as cfg          # noqa: E402
from verifier.sandbox import ExecResult, run_code   # noqa: E402


@dataclass
class VerificationResult:
    status: str                          # error | invalid | feasible | optimal
    violations: list[str] = field(default_factory=list)
    reported_objective: Optional[float] = None
    optimal_value: Optional[float] = None
    gap: float = 1.0                     # 默认最差；error 时也保持 1.0 方便 reward 计算
    elapsed_s: float = 0.0
    debug: str = ""                      # 沙箱 stderr/stdout 摘录（写日志用）

    @property
    def constraints_satisfied(self) -> bool:
        return self.status in ("feasible", "optimal")

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "violations": self.violations,
            "reported_objective": self.reported_objective,
            "optimal_value": self.optimal_value,
            "gap": round(self.gap, 6),
            "elapsed_s": round(self.elapsed_s, 3),
        }


def verify(
    code: str,
    instance: dict | None,
    validator_code: str | None,
    optimal_value: float | None,
    sandbox_cfg: "cfg.SandboxConfig | None" = None,
) -> VerificationResult:
    """执行 + 校验一条模型生成的求解代码。纯函数、无副作用，方便单测。"""
    sb = sandbox_cfg or cfg.DEFAULT_SANDBOX

    # ---- 第 1 层：能不能跑、跑出数 ----
    er: ExecResult = run_code(
        code,
        instance=instance,
        timeout=sb.timeout_seconds,
        mem_limit_mb=sb.mem_limit_mb,
        cpu_seconds=sb.cpu_seconds,
        max_output_bytes=sb.max_output_bytes,
    )
    if not er.ok:
        return VerificationResult(
            status="error",
            optimal_value=optimal_value,
            elapsed_s=er.elapsed_s,
            debug=er.summary(),
        )

    reported = er.result.get("objective")
    if not isinstance(reported, (int, float)):
        return VerificationResult(
            status="invalid",
            violations=["objective 不是数值"],
            optimal_value=optimal_value,
            elapsed_s=er.elapsed_s,
            debug=er.summary(),
        )

    vr = VerificationResult(
        status="feasible",               # 临时占位，下面按违规/gap 正式判定覆盖
        reported_objective=float(reported),
        optimal_value=optimal_value,
        elapsed_s=er.elapsed_s,
    )
    if optimal_value is not None and abs(optimal_value) > 1e-12:
        vr.gap = abs(float(reported) - float(optimal_value)) / abs(float(optimal_value))

    # ---- 第 2 层：validator 独立重算（有 validator_code 才做）----
    # 外部数据集(OptiBench等)没有 instance/validator_code，退化为「信任自报告+gap核对」，
    # 这是数据集质量上限决定的，在 DEVLOG 里明确记过这个妥协。
    if validator_code:
        try:
            ns: dict = {}
            exec(compile(validator_code, "<validator>", "exec"), ns)  # noqa: S102
            validate_fn = ns["VALIDATE"]
        except Exception as e:                       # noqa: BLE001
            return VerificationResult(
                status="error",
                violations=[f"validator 本身出错: {type(e).__name__}: {e}"],
                optimal_value=optimal_value,
                elapsed_s=er.elapsed_s,
                debug=er.summary(),
            )
        try:
            vr.violations = list(validate_fn(er.result, instance) or [])
        except Exception as e:                       # noqa: BLE001
            # 模型输出的决策变量形状怪异导致 validator 崩溃 ⇒ 视为违规而非系统错误：
            # 这类样本恰恰是训练早期最常见的「半成品代码」。
            vr.violations = [f"validator 无法解析模型结果: {type(e).__name__}: {e}"]

    if vr.violations:
        vr.status = "invalid"
    elif vr.gap < cfg.DEFAULT_REWARD.gap_target:
        vr.status = "optimal"
    else:
        vr.status = "feasible"

    vr.debug = er.summary()
    return vr


def verify_problem(code: str, problem: dict) -> VerificationResult:
    """便捷入口：直接吃 schemas.Problem.to_dict() 的字典。"""
    return verify(
        code,
        instance=problem.get("instance"),
        validator_code=problem.get("validator_code") or None,
        optimal_value=problem.get("optimal_value"),
    )


if __name__ == "__main__":
    # 冒烟：拿一道自研题的 solution_code 跑全链路（生成器先跑过才有数据）
    from data.schemas import load_problems

    problems = load_problems(cfg.PROCESSED_DIR / "self_built_all.jsonl")
    for p in problems[:4]:
        r = verify_problem(p.solution_code, p.to_dict())
        print(f"{p.problem_id}: {r.to_dict()}")
