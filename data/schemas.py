# -*- coding: utf-8 -*-
"""
schemas.py —— 项目一统一数据格式定义
=====================================

设计动机（面试要点）：
    训练/验证/DPO 三个阶段共用同一套问题表示，避免各脚本各自解析、格式漂移。
    所有下游模块（SFT 轨迹合成、DPO 偏好对构建、GRPO 奖励函数、评估器）
    都只依赖 ProblemSchema，保证 pipeline 可组合。

一条标准样本的字段与计划文档 §2.2 完全一致：
{
  "problem_id": "vrp_001",
  "domain": "logistics_vrp",
  "difficulty": "medium",
  "natural_language": "某电商公司有3个仓库...",
  "mathematical_model": {
      "variables": "...",
      "objective": "...",
      "constraints": [...]
  },
  "solution_code": "参考求解代码(调用OR-Tools)",
  "optimal_value": 12800,
  "iterations": [...]          # 仅 SFT 样本需要，由 prepare_sft_data.py 合成
}
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional


# 支持的四个自研领域（对应计划文档 §2.1 "自研运筹问题(结合论文方向)"）
DOMAINS = ("logistics_vrp", "inventory_eoq", "facility_location", "network_design")

DIFFICULTIES = ("easy", "medium", "hard")


@dataclass
class Problem:
    """运筹优化问题的统一表示。"""

    problem_id: str
    domain: str
    difficulty: str
    natural_language: str                       # 题目自然语言描述（中文）
    mathematical_model: dict                    # {variables, objective, constraints[]}
    solution_code: str                          # 参考求解代码（可执行，产出最优解）
    optimal_value: float                        # 最优目标值（ground truth，用于 gap 计算）
    iterations: list = field(default_factory=list)   # 迭代轨迹（SFT 用，可为空）
    source: str = "self_built"                  # 数据来源: self_built / optibench / resocratic / searchbench

    # ---- 自研题专属：机器可校验的"独立验证器" ----
    # instance 是结构化的数值参数（距离矩阵、需求量等），
    # validator_code 定义 validate(result, instance) -> list[str]，
    # 能"独立重算"约束满足性与目标值一致性，而不信任模型自报告。
    # 外部数据集(OptiBench等)没有这两个字段时，退化为"信任自报告+gap核对"。
    instance: Optional[dict] = None
    validator_code: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Problem":
        known = {f for f in cls.__dataclass_fields__}  # noqa: C416
        return cls(**{k: v for k, v in d.items() if k in known})

    def validate(self) -> list[str]:
        """轻量校验：返回错误信息列表，空列表代表合法样本。"""
        errs = []
        if not self.problem_id:
            errs.append("problem_id 为空")
        if self.domain not in DOMAINS and self.source == "self_built":
            errs.append(f"domain 非法: {self.domain}")
        if not self.natural_language or len(self.natural_language) < 20:
            errs.append("natural_language 过短")
        if "objective" not in self.mathematical_model:
            errs.append("mathematical_model 缺少 objective")
        if not isinstance(self.optimal_value, (int, float)):
            errs.append("optimal_value 必须是数值")
        return errs


# ---------------------------------------------------------------------------
# JSONL 读写工具（整个项目统一走这两个函数）
# ---------------------------------------------------------------------------

def save_problems(problems: list[Problem], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in problems:
            f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")


def load_problems(path: str | Path) -> list[Problem]:
    problems = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                problems.append(Problem.from_dict(json.loads(line)))
    return problems


def split_dataset(
    problems: list[Problem],
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[list[Problem], list[Problem]]:
    """
    划分训练/测试集。
    注意：按 domain 分层抽样，保证两边领域分布一致，
    否则测试指标会被某个领域的难度波动主导。
    """
    rng = random.Random(seed)
    by_domain: dict[str, list] = {}
    for p in problems:
        by_domain.setdefault(p.domain, []).append(p)

    train, test = [], []
    for dom, items in sorted(by_domain.items()):
        rng.shuffle(items)
        k = max(1, round(len(items) * train_ratio))
        train.extend(items[:k])
        test.extend(items[k:])
    return train, test


def dataset_stats(problems: list[Problem]) -> str:
    """人读友好的统计摘要，写日志用。"""
    from collections import Counter
    dom = Counter(p.domain for p in problems)
    dif = Counter(p.difficulty for p in problems)
    lines = [f"共 {len(problems)} 题"]
    lines.append(f"  按领域: {dict(dom)}")
    lines.append(f"  按难度: {dict(dif)}")
    return "\n".join(lines)
