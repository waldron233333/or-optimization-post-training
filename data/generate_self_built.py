# -*- coding: utf-8 -*-
"""
generate_self_built.py —— 自研运筹题生成器（§2.1 的 20 题领域验证集）
====================================================================

产出（data/processed/ 下）：
    self_built_all.jsonl     全部题目
    self_built_train.jsonl   训练划分
    self_built_test.jsonl    测试划分（按 domain 分层抽样，见 schemas.split_dataset）

一条样本 = Problem schema（见 schemas.py），其中：
    instance        结构化数值参数 —— 给 validator 和沙箱里的模型代码用
    validator_code  独立校验函数源码 —— GRPO reward 的防作弊层
    optimal_value   由 reference_solvers **真实求解**得到（不是手填！）
    solution_code   参考求解脚本源码（inspect 抽取，与实际运行代码同源）

难度设计（easy/medium/hard 只影响规模，不影响建模套路）：
    VRP   4/6 客户×1车 → 8客户×2车 → 10客户×3车
    EOQ   3 品种       → 5 品种     → 7 品种（容量从"不紧"到"卡满"）
    FL    4设施6客户   → 6设施10客户 → 8设施14客户
    ND    5节点7弧     → 7节点11弧  → 9节点15弧

用法：
    python data/generate_self_built.py                # 全量生成
    python data/generate_self_built.py --domain vrp   # 只生成单领域(调试用)
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 仓库根入 path

from configs import pipeline_config as cfg                      # noqa: E402
from data.schemas import Problem, dataset_stats, save_problems, split_dataset  # noqa: E402
from data.validators import VALIDATORS, get_validator_code      # noqa: E402
from data.reference_solvers import DOMAIN_TAG, SOLVERS, build_solution_code  # noqa: E402


# ---------------------------------------------------------------------------
# 各领域 instance 构造器：返回 (instance, 数学模型文本dict)
# 所有随机数都走传入的 rng —— 固定种子 ⇒ 数据集完全可复现
# ---------------------------------------------------------------------------

def _mat_text(variables: str, objective: str, constraints: list[str]) -> dict:
    return {"variables": variables, "objective": objective, "constraints": constraints}


def make_vrp(rng: random.Random, difficulty: str):
    """仓库配送：K 辆车、容量 C、n 个客户点，最小化总行驶距离。"""
    size = {"easy": (4, 1), "medium": (8, 2), "hard": (10, 3)}[difficulty]
    n, K = size
    coords = [(rng.randint(0, 30), rng.randint(0, 30)) for _ in range(n + 1)]
    dist = [[0] * (n + 1) for _ in range(n + 1)]
    for i in range(n + 1):                       # 对称距离矩阵（欧氏取整）
        for j in range(i + 1, n + 1):
            d = round(((coords[i][0] - coords[j][0]) ** 2 +
                       (coords[i][1] - coords[j][1]) ** 2) ** 0.5)
            dist[i][j] = dist[j][i] = max(d, 1)  # 至少为1，避免零距离退化
    demands = [0] + [rng.randint(1, 4) for _ in range(n)]
    total = sum(demands)
    cap = -(-total // K) + rng.randint(1, 3)     # ceil(total/K)+松弛：保证可行且容量是紧约束
    instance = {
        "num_customers": n, "num_vehicles": K,
        "distances": dist, "demands": demands, "capacity": int(cap),
    }
    mm = _mat_text(
        variables="x_ij_k∈{0,1}: 车k是否走弧(i,j)；u_i: 到达客户i时的累计载重",
        objective="min Σ_i Σ_j Σ_k dist_ij · x_ij_k",
        constraints=[
            "每个客户恰被一辆车访问一次",
            "每辆车从仓库出发恰好一次并最终回到仓库",
            "u_j ≥ u_i + d_j − C·(1−x_ij_k) （MTZ消子回路）",
            "d_i ≤ u_i ≤ C （容量约束）",
        ],
    )
    nl = (
        f"某区域配送中心（节点0）需向 {n} 个零售点送货，共有 {K} 辆配送车，"
        f"每辆车载重上限 {cap}。零售点 i 的需求量为 {demands[1:]} 中的对应值"
        f"（按编号顺序），各点间行驶距离由坐标 {coords} 计算的对称整数距离矩阵给出。"
        f"要求每辆车从配送中心出发、服务若干零售点后返回，每个零售点恰好被访问一次，"
        f"任一车辆所载货物总量不超过载重上限。请给出总行驶距离最小的路线方案。"
    )
    return instance, nl, mm


def make_eoq(rng: random.Random, difficulty: str):
    """多品种 EOQ + 仓储容量：经典库存模型的带约束变体。"""
    n_items = {"easy": 3, "medium": 5, "hard": 7}[difficulty]
    items = []
    for _ in range(n_items):
        D = rng.randint(500, 2000)               # 年需求
        S = rng.randint(50, 150)                 # 单次订货固定成本
        h = round(rng.uniform(1.0, 5.0), 2)      # 单位年持有成本
        v = rng.randint(1, 5)                    # 单位体积
        items.append({"D": D, "S": S, "h": h, "v": v})
    unconstrained_cap = sum(
        it["v"] * (2 * it["D"] * it["S"] / it["h"]) ** 0.5 for it in items
    )
    # 容量取无约束最优占用的 60%~90% ⇒ 容量必然生效（否则退化成 N 个独立EOQ）
    V = round(unconstrained_cap * rng.uniform(0.6, 0.9))
    instance = {"items": items, "warehouse_capacity": V}
    mm = _mat_text(
        variables="Q_i: 品种i每次订货量（连续决策变量）",
        objective="min Σ_i [ S_i·D_i/Q_i + h_i·Q_i/2 ] （年订货成本+年持有成本）",
        constraints=[
            "Σ_i v_i·Q_i ≤ V （仓储总占用不超过容量）",
            "Q_i > 0",
        ],
    )
    item_desc = "；".join(
        f"品种{i}：年需求{it['D']}件、单次订货费{it['S']}元、单位年存储费{it['h']}元、单位体积{it['v']}"
        for i, it in enumerate(items)
    )
    nl = (
        f"某仓储中心经营 {n_items} 种货品，采用整批间隔订货策略。{item_desc}。"
        f"仓库总容量为 {V}（体积单位）。请确定各品种的经济订货批量 Q_i，"
        f"使年总订货成本与总持有成本之和最小，且所有品种同时在库的总体积不超过仓库容量。"
    )
    return instance, nl, mm


def make_fl(rng: random.Random, difficulty: str):
    """带容量的设施选址：开哪些仓、客户指派给谁。"""
    F, D = {"easy": (4, 6), "medium": (6, 10), "hard": (8, 14)}[difficulty]
    fixed = [rng.randint(80, 200) for _ in range(F)]
    dem = [rng.randint(10, 40) for _ in range(D)]
    caps = [round(sum(dem) / rng.uniform(1.8, 2.6)) for _ in range(F)]  # 需开≥2家才装得下
    cost = [[rng.randint(2, 12) for _ in range(F)] for _ in range(D)]
    instance = {
        "num_facilities": F, "num_customers": D,
        "fixed_costs": fixed, "capacities": caps, "demands": dem,
        "transport_costs": cost,
    }
    mm = _mat_text(
        variables="y_j∈{0,1}: 是否开放设施j；x_ij∈{0,1}: 客户i是否指派给设施j",
        objective="min Σ_j f_j·y_j + Σ_i Σ_j c_ij·d_i·x_ij",
        constraints=[
            "Σ_j x_ij = 1 ∀i （单源：每客户整体指派给一家设施）",
            "x_ij ≤ y_j （只能指派给已开放的设施）",
            "Σ_i d_i·x_ij ≤ Cap_j·y_j ∀j （容量约束）",
        ],
    )
    nl = (
        f"某物流企业计划在 {F} 个候选位置中选择若干处开设中转仓。开设第 j 处的一次性固定成本"
        f"分别为 {fixed}（按编号顺序），容量分别为 {caps}。现有 {D} 个客户点，"
        f"需求量依次为 {dem}，单位货物运输成本矩阵为 {cost}（行=客户，列=候选仓）。"
        f"每个客户的需求必须整体由恰好一个已开放仓库供应，且仓库承载不超过其容量。"
        f"请给出总成本（固定开设成本+运输成本）最小的选址与指派方案。"
    )
    return instance, nl, mm


def make_nd(rng: random.Random, difficulty: str):
    """Fixed-Charge 网络流：修哪些管道、各走多少流量。"""
    spec = {"easy": (5, 7), "medium": (7, 11), "hard": (9, 15)}[difficulty]
    n_nodes, n_arcs = spec
    arcs, seen = [], set()
    while len(arcs) < n_arcs:
        u, v = rng.randrange(n_nodes), rng.randrange(n_nodes)
        if u == v or (min(u, v), max(u, v)) in seen and rng.random() < 0.7:
            continue                            # 允许少量双向弧，但抑制重复
        seen.add((min(u, v), max(u, v)))
        arcs.append({
            "u": u, "v": v,
            "fixed": rng.randint(20, 80),       # 开弧固定投资
            "unit": rng.randint(1, 6),          # 单位流量成本
            "cap": rng.randint(15, 60),         # 弧容量：与需求同量级，保证可行
        })
    s, t = 0, n_nodes - 1
    Q = rng.randint(25, 45)
    instance = {
        "num_nodes": n_nodes, "arcs": arcs,
        "source": s, "sink": t, "demand": Q,
    }
    arc_desc = "；".join(
        f"弧a{a}：{arc['u']}→{arc['v']}，固定成本{arc['fixed']}、单位成本{arc['unit']}、容量{arc['cap']}"
        for a, arc in enumerate(arcs)
    )
    mm = _mat_text(
        variables="y_a∈{0,1}: 弧a是否被修建；f_a≥0: 弧a上的流量",
        objective="min Σ_a [ F_a·y_a + c_a·f_a ]",
        constraints=[
            "f_a ≤ U_a·y_a ∀a （有流量必须修弧）",
            "节点流量守恒：源点净流出=Q，汇点净流入=Q，中间节点进出相等",
            "0 ≤ f_a ≤ U_a",
        ],
    )
    nl = (
        f"某运输网络包含 {n_nodes} 个节点（编号0..{n_nodes-1}），拟新建若干条单向输送通道。"
        f"{arc_desc}。需要将 {Q} 单位的货物从节点{s}输送到节点{t}，"
        f"总成本=被修建通道的固定成本之和+各通道流量×单位成本之和。"
        f"请决定修建哪些通道及各通道流量，使总成本最小。"
    )
    return instance, nl, mm


MAKERS = {
    "logistics_vrp": make_vrp,
    "inventory_eoq": make_eoq,
    "facility_location": make_fl,
    "network_design": make_nd,
}

# 每 domain 内的难度分布：easy×1 + medium×2 + hard×2 = 5 题/domain × 4 domain = 20 题
DIFFICULTY_PLAN = ["easy", "medium", "medium", "hard", "hard"]


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def generate_domain(domain: str, count: int, seed: int, log=print) -> list[Problem]:
    """生成单个领域的全部题目：造实例 → 真实求解 → 自校验 → 组装 Problem。"""
    tag = DOMAIN_TAG[domain]
    problems: list[Problem] = []
    solver = SOLVERS[domain]

    for idx in range(count):
        difficulty = DIFFICULTY_PLAN[idx % len(DIFFICULTY_PLAN)]
        # 每题独立子种子：增删题目不影响已有题目的内容
        rng = random.Random(f"{seed}-{domain}-{idx}")
        instance, nl, mm = MAKERS[domain](rng, difficulty)

        t0 = time.time()
        result = solver(instance)                    # ← ground truth 在这里产生
        solve_s = time.time() - t0

        violations = VALIDATORS[domain](result, instance)   # 用自己的刀削自己的把柄
        if violations:
            raise RuntimeError(
                f"[自检失败] {tag}_{idx:03d} 参考解未通过自家 validator:\n"
                + "\n".join(violations)             # 有 bug 就当场炸，绝不带病入库
            )

        pid = f"{tag}_{difficulty}_{idx:03d}"
        problems.append(Problem(
            problem_id=pid,
            domain=domain,
            difficulty=difficulty,
            natural_language=nl,
            mathematical_model=mm,
            solution_code=build_solution_code(domain),
            optimal_value=result["objective"],
            iterations=[],                           # 轨迹留给 prepare_sft_data 合成
            source="self_built",
            instance=instance,
            validator_code=get_validator_code(domain),
        ))
        log(f"  ✅ {pid}: optimal={result['objective']} ({solve_s:.2f}s)")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description="生成自研运筹题数据集")
    ap.add_argument("--domain", choices=list(MAKERS), default=None, help="只生成指定领域")
    args = ap.parse_args()

    cfg.ensure_dirs()
    domains = [args.domain] if args.domain else list(MAKERS)
    all_problems: list[Problem] = []

    print("=" * 60)
    print("自研运筹题生成（ground truth 由 OR-Tools 精确求解）")
    print("=" * 60)
    for domain in domains:
        print(f"\n▶ {domain}")
        all_problems.extend(generate_domain(
            domain, cfg.DEFAULT_DATA.self_built_per_domain, cfg.DEFAULT_DATA.self_built_seed
        ))

    all_path = cfg.PROCESSED_DIR / "self_built_all.jsonl"
    save_problems(all_problems, all_path)

    train, test = split_dataset(
        all_problems, cfg.DEFAULT_DATA.train_ratio, cfg.DEFAULT_DATA.split_seed
    )
    save_problems(train, cfg.PROCESSED_DIR / "self_built_train.jsonl")
    save_problems(test, cfg.PROCESSED_DIR / "self_built_test.jsonl")

    print("\n" + "=" * 60)
    print(f"全部: {all_path}")
    print(dataset_stats(all_problems))
    print(f"train={len(train)}  test={len(test)}")


if __name__ == "__main__":
    main()
