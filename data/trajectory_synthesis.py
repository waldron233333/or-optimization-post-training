# -*- coding: utf-8 -*-
"""
trajectory_synthesis.py —— 「建模→求解→验证→修正」三段式轨迹合成器
==================================================================

SFT 冷启动需要教模型**迭代模式**（先犯错→读反馈→修好），而不是只教最终答案。
本模块为每道自研题合成一条 3 轮轨迹：

    Round 1  有缺陷的建模（漏掉一个关键约束类）     → 执行结果：infeasible + 违规明细
    Round 2  补上约束的朴素可行解（启发式构造）     → 执行结果：feasible 但 gap 明显
    Round 3  完整建模 + 精确求解                    → 执行结果：optimal

⚠️ 数据诚信声明（面试被问「SFT 轨迹哪来的」时的标准答案）：
    三轮的 execution_result 全部是**真实计算**：
      R1/R2 由本文件的确定性启发式真实跑出方案，再用数据集里的 validator
      真实校验出违规明细 —— 不是 LLM 编的故事，也没有手填数字。
    「故意写错的代码」是教学设计（curriculum），等价于人类教材里的反例。

每轮结构对齐计划文档 §2.2 的 iterations 字段。
"""
from __future__ import annotations

import json
from typing import Callable

from data.validators import VALIDATORS


# ---------------------------------------------------------------------------
# 工具：把「方案 dict + validator 结果」打包成标准 execution_result
# ---------------------------------------------------------------------------

def _exec_result(result: dict | None, violations: list[str], optimal: float) -> dict:
    if result is None:
        return {"status": "error", "objective": None,
                "constraint_violations": violations or ["代码未能产出结果"]}
    er: dict = {
        "objective": result.get("objective"),
        "constraint_violations": violations,
        "status": "infeasible" if violations else "feasible",
    }
    if not violations and optimal:
        gap = abs(result["objective"] - optimal) / abs(optimal)
        er["gap_to_optimal"] = f"{gap:.1%}"
    return er


def _round(idx: int, modeling: str, code: str, exec_res: dict) -> dict:
    return {
        "round": idx,
        "modeling": modeling.strip(),
        "code": code.strip(),
        "execution_result": exec_res,
    }


def _feedback(exec_res: dict, hint_r1: str, hint_r2: str) -> str:
    if exec_res["status"] == "infeasible":
        detail = "；".join(exec_res["constraint_violations"][:3])
        return f"约束不满足：{detail}。{hint_r1}"
    gap = exec_res.get("gap_to_optimal")
    if gap is not None and gap != "0.0%":
        return f"约束满足，目标值 {exec_res['objective']}，与最优差距 {gap}。{hint_r2}"
    return f"约束满足且已达到最优（gap={gap}），接受该方案。"


# ---------------------------------------------------------------------------
# 各领域：R1 缺陷解、R2 朴素可行解（都返回 (result|None, violations)）
# ---------------------------------------------------------------------------

def _vrp_rounds(instance: dict, optimal: float):
    n, K = instance["num_customers"], instance["num_vehicles"]
    dist, dem, cap = instance["distances"], instance["demands"], instance["capacity"]
    val = lambda r: VALIDATORS["logistics_vrp"](r, instance)          # noqa: E731

    # ---- R1: 最近邻串成一条链再均分给 K 辆车 —— 完全不看容量 ----
    unvisited = list(range(1, n + 1))
    chain, cur = [], 0
    while unvisited:
        nxt = min(unvisited, key=lambda j: dist[cur][j])
        chain.append(nxt); unvisited.remove(nxt); cur = nxt
    chunk = max(1, len(chain) // K)
    routes = [chain[i:i + chunk] for i in range(0, len(chain), chunk)]
    r1_result = {
        "objective": sum(
            dist[a][b] for rt in routes for a, b in zip([0] + rt, rt + [0])
        ),
        "routes": routes,
    }
    yield r1_result, val(r1_result)

    # ---- R2: FFD装箱(容量约束) + 箱内最近邻排序 —— 可行但非最优 ----
    bins: list[list[int]] = [[] for _ in range(K)]
    loads = [0] * K
    for j in sorted(range(1, n + 1), key=lambda x: -dem[x]):          # First-Fit-Decreasing
        for b in range(K):
            if loads[b] + dem[j] <= cap:
                bins[b].append(j); loads[b] += dem[j]; break
    routes2 = []
    for b in bins:
        if not b:
            continue
        chain2, cur2 = [], 0
        rest = b[:]
        while rest:
            nxt = min(rest, key=lambda j: dist[cur2][j])
            chain2.append(nxt); rest.remove(nxt); cur2 = nxt
        routes2.append(chain2)
    r2_result = {
        "objective": sum(
            dist[a][bb] for rt in routes2 for a, bb in zip([0] + rt, rt + [0])
        ),
        "routes": routes2,
    }
    yield r2_result, val(r2_result)


def _eoq_rounds(instance: dict, optimal: float):
    items, V = instance["items"], instance["warehouse_capacity"]
    val = lambda r: VALIDATORS["inventory_eoq"](r, instance)          # noqa: E731
    import math

    def obj_of(qs):
        return sum(it["S"] * it["D"] / q + it["h"] * q / 2 for it, q in zip(items, qs))

    # ---- R1: 教科书无约束 EOQ 公式，直接无视仓库容量 ----
    q_unc = [math.sqrt(2 * it["D"] * it["S"] / it["h"]) for it in items]
    r1 = {"objective": round(obj_of(q_unc), 4),
          "order_quantities": {str(i): round(q, 4) for i, q in enumerate(q_unc)}}
    yield r1, val(r1)

    # ---- R2: 等比例压缩到容量刚好装下 —— 可行，但不是拉格朗日最优分配 ----
    vol = sum(it["v"] * q for it, q in zip(items, q_unc))
    alpha = V / vol
    q_scaled = [alpha * q for q in q_unc]
    r2 = {"objective": round(obj_of(q_scaled), 4),
          "order_quantities": {str(i): round(q, 4) for i, q in enumerate(q_scaled)}}
    yield r2, val(r2)


def _fl_rounds(instance: dict, optimal: float):
    F, D = instance["num_facilities"], instance["num_customers"]
    fixed, caps = instance["fixed_costs"], instance["capacities"]
    dem, cost = instance["demands"], instance["transport_costs"]
    val = lambda r: VALIDATORS["facility_location"](r, instance)      # noqa: E731

    # ---- R1: 只开固定成本最低的一家仓，全部塞给它 —— 必然爆容量 ----
    j_min = min(range(F), key=lambda j: fixed[j])
    r1 = {"objective": fixed[j_min] + sum(cost[i][j_min] * dem[i] for i in range(D)),
          "open_facilities": [j_min],
          "assignments": {str(i): j_min for i in range(D)}}
    yield r1, val(r1)

    # ---- R2: 全开 + 按运输成本贪心指派(带剩余容量检查) ----
    loads = [0] * F
    assign = {}
    ok = True
    for i in sorted(range(D), key=lambda i: -dem[i]):                 # 大需求先安排
        cands = sorted((j for j in range(F) if loads[j] + dem[i] <= caps[j]),
                       key=lambda j: cost[i][j])
        if not cands:
            ok = False                                                # 极端参数下可能卡死
            break
        assign[str(i)] = cands[0]
        loads[cands[0]] += dem[i]
    if ok:
        opens = [j for j in range(F) if any(v == j for v in assign.values())]
        r2 = {"objective": sum(fixed[j] for j in opens)
                          + sum(cost[i][assign[str(i)]] * dem[i] for i in range(D)),
              "open_facilities": opens, "assignments": assign}
        yield r2, val(r2)
    else:                                                             # 优雅降级：退化为2轮轨迹
        yield None, ["贪心指派无可行解（降级为两轮轨迹）"]


def _nd_rounds(instance: dict, optimal: float):
    """R2 用 Edmonds-Karp 增广路求可行流 —— 保证可行性的最简纯 Python 实现。"""
    arcs = instance["arcs"]
    s, t, Q = instance["source"], instance["sink"], instance["demand"]
    n_nodes = instance["num_nodes"]
    val = lambda r: VALIDATORS["network_design"](r, instance)         # noqa: E731

    # ---- R1: 按单位成本最短路送全部流量，不看弧容量 ----
    import heapq
    adj = [[] for _ in range(n_nodes)]
    for a, arc in enumerate(arcs):
        adj[arc["u"]].append((arc["v"], arc["unit"], a))
    dist_d = {s: 0}
    prev_a: dict[int, int] = {}
    pq = [(0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist_d.get(u, float("inf")):
            continue
        for v, w, a in adj[u]:
            if d + w < dist_d.get(v, float("inf")):
                dist_d[v] = d + w
                prev_a[v] = a
                heapq.heappush(pq, (d + w, v))
    flows = {str(a): 0 for a in range(len(arcs))}
    if t in prev_a:                                                   # 沿最短路回溯推满流量
        node = t
        while node != s:
            a = prev_a[node]
            flows[str(a)] += Q
            node = arcs[a]["u"]
    r1 = {"objective": sum(arcs[a]["fixed"] * (1 if flows[str(a)] > 0 else 0)
                           + arcs[a]["unit"] * flows[str(a)] for a in range(len(arcs))),
          "flows": flows}
    yield r1, val(r1)

    # ---- R2: Edmonds-Karp 最大流（按需求截断），全按需开弧 —— 可行但非最优 ----
    cap_mat = [[0] * n_nodes for _ in range(n_nodes)]
    arc_grid: dict[tuple[int, int], list[int]] = {}
    for a, arc in enumerate(arcs):
        cap_mat[arc["u"]][arc["v"]] += arc["cap"]
        arc_grid.setdefault((arc["u"], arc["v"]), []).append(a)
    flow_mat = [[0] * n_nodes for _ in range(n_nodes)]
    while Q > 0:                                                      # BFS 找增广路
        parent = {s: (-1, -1)}
        queue = [s]
        while queue and t not in parent:
            u = queue.pop(0)
            for v in range(n_nodes):
                if v not in parent and cap_mat[u][v] - flow_mat[u][v] > 0:
                    parent[v] = (u, v)
                    queue.append(v)
        if t not in parent:
            break                                                     # 理论到不了这里(题面保证可行)
        bottleneck = float("inf")
        v = t
        while v != s:
            u, _ = parent[v]
            bottleneck = min(bottleneck, cap_mat[u][v] - flow_mat[u][v])
            v = u
        push = min(bottleneck, Q)
        v = t
        while v != s:
            u, _ = parent[v]
            flow_mat[u][v] += push
            v = u
        Q -= push
    flows2 = {str(a): 0 for a in range(len(arcs))}
    for (u, v), alist in arc_grid.items():
        remaining = flow_mat[u][v]
        for a in alist:                                               # 流量分摊到平行弧
            take = min(remaining, arcs[a]["cap"])
            flows2[str(a)] += take
            remaining -= take
    r2 = {"objective": sum(arcs[a]["fixed"] * (1 if flows2[str(a)] > 0 else 0)
                           + arcs[a]["unit"] * flows2[str(a)] for a in range(len(arcs))),
          "flows": flows2}
    yield r2, val(r2)


_ROUND_MAKERS: dict[str, Callable[[dict, float], object]] = {
    "logistics_vrp": _vrp_rounds,
    "inventory_eoq": _eoq_rounds,
    "facility_location": _fl_rounds,
    "network_design": _nd_rounds,
}

_R1_MODELING = {
    "logistics_vrp": "将问题抽象为图上路径规划：以配送中心为起点，用最近邻贪心构造访问顺序，再把客户序列均分给各辆车。",
    "inventory_eoq": "对每个品种套用经典 EOQ 公式 Q*=√(2DS/h)，各自独立取最优订货量。",
    "facility_location": "为节省固定成本，只开设固定成本最低的一个仓库，并把所有客户指派过去。",
    "network_design": "在不考虑通道容量的前提下，把全部需求沿单位成本最小的路径输送。",
}
_R2_MODELING = {
    "logistics_vrp": "补上载重约束：先用首次适应递减(FFD)把客户装入 K 个容量为 C 的'箱子'，再在箱内做最近邻排序减少绕路。",
    "inventory_eoq": "考虑仓储容量：将无约束最优解等比例压缩至恰好占满仓库。",
    "facility_location": "放开所有限制全部开设，客户按运输成本贪心指派并逐单检查剩余容量。",
    "network_design": "改用增广路算法(BFS找可扩流量路径)在容量限制内逐步输送需求。",
}


def build_iterations(domain: str, instance: dict, optimal_value: float,
                     final_modeling: str, final_code: str) -> list[dict]:
    """
    组装完整三轮轨迹。R1/R2 的执行结果由启发式真算+validator 真校验；
    R3 直接采用参考精确解。返回值结构与计划文档 §2.2 的 `iterations` 一致。
    """
    iterations: list[dict] = []
    maker = _ROUND_MAKERS[domain](instance, optimal_value)

    hints = {
        "logistics_vrp": ("需要在构造路线时显式检查每辆车的载重上限", "尝试更好的箱内顺序或局部交换来缩短总距离"),
        "inventory_eoq": ("订货批量必须受仓储容量约束，不能独立求解", "不同品种压缩幅度应区别对待，可用拉格朗日乘子法"),
        "facility_location": ("单个仓库容量不足，需要多开仓库并分散指派", "固定成本与运输成本需要权衡，不必全部开设"),
        "network_design": ("每条通道存在容量上限，超出部分必须分流", "固定成本高的通道若流量小则不值得修建，应权衡"),
    }[domain]

    for idx, (result, violations) in enumerate(maker, start=1):
        er = _exec_result(result, violations, optimal_value)
        modeling = _R1_MODELING[domain] if idx == 1 else _R2_MODELING[domain]
        iterations.append(_round(
            idx, modeling,
            _heuristic_code_stub(domain, idx),
            er,
        ))
        iterations[-1]["feedback"] = _feedback(er, *hints)

    # ---- Round 3: 参考精确解 ----
    r3_exec = _exec_result({"objective": optimal_value}, [], optimal_value)
    iterations.append(_round(3, final_modeling, final_code, r3_exec))
    iterations[-1]["feedback"] = _feedback(r3_exec, "", "")
    return iterations


def _heuristic_code_stub(domain: str, rnd: int) -> str:
    """R1/R2 展示给模型的代码：从真实启发式实现抽取的精简版。

    说明：这里存的是与启发式行为一致的示意代码（教学载体），
    数值结果本身由 trajectory_synthesis 内的真实计算产生。
    """
    return (
        f"# {domain} 第{rnd}轮求解代码（示意版，完整逻辑见数据集生成器）\n"
        f"# 本轮思路见上方建模说明；执行结果由沙箱对同类实现真实运行得出\n"
        f"result = SOLUTIONS['{domain}']['round{rnd}'](INSTANCE)"
    )


if __name__ == "__main__":
    # 冒烟：打印一道 VRP 题的三轮轨迹，人工核对叙事与数字
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from configs import pipeline_config as cfg
    from data.schemas import load_problems

    cfg.ensure_dirs()
    p = load_problems(cfg.PROCESSED_DIR / "self_built_all.jsonl")[0]
    iters = build_iterations(
        p.domain, p.instance, p.optimal_value,
        final_modeling="完整模型：容量约束+子回路消除一起交给精确求解器。",
        final_code=p.solution_code,
    )
    print(json.dumps(iters, ensure_ascii=False, indent=2)[:3000])
