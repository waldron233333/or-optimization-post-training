# -*- coding: utf-8 -*-
"""
validators.py —— 机器可校验的「独立验证器」（防作弊的核心层）
============================================================

为什么需要它？
    GRPO 的 reward 由「模型代码跑出来的 objective」驱动。如果不做独立校验，
    模型学会的最短路径是：直接输出 {"objective": <背下来的最优值>} —— reward 拉满，
    但什么都没学到（reward hacking，面试高频考点）。

防御机制：validator 只信**原始决策变量**（routes / order_quantities / assignments / flows），
    自己重算目标值、自己检查每一条约束：
    - 重算目标值 vs 模型自报 objective → 抓"谎报分数"
    - 重算约束（容量/单源/守恒）      → 抓"不可行解"
    - 与 optimal_value 的 gap        → 衡量离最优多远

硬性约束：本文件所有 validator 必须 **零第三方依赖**（纯 stdlib）。
    因为它们会被 verifier 在受限命名空间里 exec，依赖越少越安全、越可移植。
    （对比：reference_solvers 可以随便用 ortools，因为它只在我们手里跑。）
"""
from __future__ import annotations

from typing import Callable

# 相对容差：浮点累加误差 + EOQ 的 Q 四舍五入都会引入微小偏差，
# 0.5% 足以容纳舍入误差，又远小于有意义的建模错误(通常 >1%)。
TOL = 0.005


def _close(a: float, b: float, tol: float = TOL) -> bool:
    if b == 0:
        return abs(a) <= tol
    return abs(a - b) / max(abs(b), 1e-12) <= tol


# ---------------------------------------------------------------------------
# VRP：从 routes 重算总距离与载重
# ---------------------------------------------------------------------------

def validate_vrp(result: dict, instance: dict) -> list[str]:
    errs: list[str] = []
    dist = instance["distances"]
    demand = instance["demands"]
    cap = instance["capacity"]
    n_cust = instance["num_customers"]
    routes = result.get("routes")

    if not isinstance(routes, list) or not routes:
        return ["缺少 routes 或格式非法"]

    visited: list[int] = []
    recomputed = 0.0
    for r_idx, route in enumerate(routes):
        # 路径合法性：节点在范围内、不重复
        for node in route:
            if not isinstance(node, int) or not (1 <= node <= n_cust):
                errs.append(f"route{r_idx} 含非法节点 {node!r}（客户编号应为 1..{n_cust}）")
                continue
            if node in visited:
                errs.append(f"客户 {node} 被访问多次")
            visited.append(node)
        # 载重约束独立重算
        load = sum(demand[node] for node in route)
        if load > cap:
            errs.append(f"route{r_idx} 载重 {load} 超容量 {cap}")
        # 距离重算：depot -> r[0] -> r[1] ... -> depot
        prev = 0
        for node in route:
            recomputed += dist[prev][node]
            prev = node
        recomputed += dist[prev][0]

    missed = set(range(1, n_cust + 1)) - set(visited)
    if missed:
        errs.append(f"未覆盖客户: {sorted(missed)}")
    if len(routes) > instance["num_vehicles"]:
        errs.append(f"使用了 {len(routes)} 辆车 > 可用 {instance['num_vehicles']} 辆")

    # 目标值交叉核对：模型自报 vs 独立重算
    reported = result.get("objective")
    if not isinstance(reported, (int, float)):
        errs.append("缺少数值型 objective")
    elif not _close(reported, recomputed):
        errs.append(f"objective 自报 {reported} 与重算 {recomputed:.2f} 不符")
    return errs


# ---------------------------------------------------------------------------
# EOQ：从订货量重算年总成本与仓储占用
# ---------------------------------------------------------------------------

def validate_eoq(result: dict, instance: dict) -> list[str]:
    errs: list[str] = []
    items = instance["items"]
    V = instance["warehouse_capacity"]
    qs = result.get("order_quantities")

    if not isinstance(qs, dict) or len(qs) != len(items):
        return ["order_quantities 缺失或数量与品种数不符"]

    total_cost, total_volume = 0.0, 0.0
    for i, it in enumerate(items):
        q = qs.get(str(i))
        if not isinstance(q, (int, float)) or q <= 0:
            errs.append(f"品种{i} 订货量非法: {q!r}")
            continue
        total_cost += it["S"] * it["D"] / q + it["h"] * q / 2   # 订货成本+持有成本
        total_volume += it["v"] * q

    if total_volume > V * (1 + TOL):                             # 容量留容差
        errs.append(f"仓储占用 {total_volume:.1f} 超容量 {V}")

    reported = result.get("objective")
    if not isinstance(reported, (int, float)):
        errs.append("缺少数值型 objective")
    elif not _close(reported, total_cost):
        errs.append(f"objective 自报 {reported} 与重算 {total_cost:.2f} 不符")
    return errs


# ---------------------------------------------------------------------------
# 设施选址：从开门集合+指派重算建设与运输成本
# ---------------------------------------------------------------------------

def validate_fl(result: dict, instance: dict) -> list[str]:
    errs: list[str] = []
    F, D = instance["num_facilities"], instance["num_customers"]
    fixed, cap = instance["fixed_costs"], instance["capacities"]
    dem, cost = instance["demands"], instance["transport_costs"]
    opens = result.get("open_facilities")
    assign = result.get("assignments")

    if not isinstance(opens, list) or not isinstance(assign, dict):
        return ["open_facilities / assignments 缺失或格式非法"]
    open_set = set(opens)
    if any(not isinstance(j, int) or not (0 <= j < F) for j in open_set):
        errs.append("open_facilities 含非法设施编号")

    total_open, load = 0.0, [0] * F
    total_transport = 0.0
    for i in range(D):
        fac = assign.get(str(i))
        if not isinstance(fac, int) or not (0 <= fac < F):
            errs.append(f"客户{i} 指派非法: {fac!r}")
            continue
        if fac not in open_set:
            errs.append(f"客户{i} 指派给了未开放设施 {fac}")
        load[fac] += dem[i]
        total_transport += cost[i][fac] * dem[i]
    for j in open_set:
        total_open += fixed[j]
        if j < len(load) and load[j] > cap[j]:
            errs.append(f"设施{j} 承载 {load[j]} 超容量 {cap[j]}")

    missing = [i for i in range(D) if str(i) not in assign]
    if missing:
        errs.append(f"客户未被指派: {missing}")

    reported = result.get("objective")
    recomputed = total_open + total_transport
    if not isinstance(reported, (int, float)):
        errs.append("缺少数值型 objective")
    elif not _close(reported, recomputed):
        errs.append(f"objective 自报 {reported} 与重算 {recomputed:.2f} 不符")
    return errs


# ---------------------------------------------------------------------------
# 网络设计：从弧流量重算固定+可变成本与流量守恒
# ---------------------------------------------------------------------------

def validate_nd(result: dict, instance: dict) -> list[str]:
    errs: list[str] = []
    arcs = instance["arcs"]
    s, t, Q = instance["source"], instance["sink"], instance["demand"]
    flows = result.get("flows")

    if not isinstance(flows, dict) or len(flows) != len(arcs):
        return ["flows 缺失或弧数不符"]

    total_fixed, total_var = 0.0, 0.0
    balance = [0] * instance["num_nodes"]    # 约定：流出记负、流入记正 ⇒
    for a, arc in enumerate(arcs):           # 源点 balance=-Q，汇点 balance=+Q
        amt = flows.get(str(a), 0)
        if not isinstance(amt, (int, float)) or amt < 0:
            errs.append(f"弧{a} 流量非法: {amt!r}")
            continue
        if amt > arc["cap"]:
            errs.append(f"弧{a} 流量 {amt} 超容量 {arc['cap']}")
        if amt > 0:
            total_fixed += arc["fixed"]          # 有流量 ⇒ 该弧必须被修建（计入固定成本）
            balance[arc["u"]] -= amt
            balance[arc["v"]] += amt
        total_var += arc["unit"] * amt

    # 🐛 历史bug(D0-19)：最初把源点判据写成 balance[s]==Q，与上面的累计约定相反，
    #    导致所有合法解被判违规 —— 生成器自检当场拦截（这正是自检存在的意义）。
    if balance[s] != -Q:
        errs.append(f"源点净流出 {-balance[s]} ≠ 需求 {Q}")
    if balance[t] != Q:
        errs.append(f"汇点净流入 {balance[t]} ≠ 需求 {Q}")
    for node in range(instance["num_nodes"]):
        if node not in (s, t) and balance[node] != 0:
            errs.append(f"中间节点{node} 流量不守恒: {balance[node]}")

    reported = result.get("objective")
    recomputed = total_fixed + total_var
    if not isinstance(reported, (int, float)):
        errs.append("缺少数值型 objective")
    elif not _close(reported, recomputed):
        errs.append(f"objective 自报 {reported} 与重算 {recomputed:.2f} 不符")
    return errs


VALIDATORS: dict[str, Callable[[dict, dict], list[str]]] = {
    "logistics_vrp": validate_vrp,
    "inventory_eoq": validate_eoq,
    "facility_location": validate_fl,
    "network_design": validate_nd,
}


def get_validator_code(domain: str) -> str:
    """抽出 validator 函数源码存进数据集。

    存源码字符串而非 import 引用：数据集 jsonl 是自包含的，
    换一台机器、换一个进程都能独立校验（这也是能进沙箱 exec 的前提）。
    """
    import inspect
    return inspect.getsource(VALIDATORS[domain])


# ---------------------------------------------------------------------------
# 可执行程序片段：preamble(容差工具) + validator 函数体
#
# 踩坑记录：最初只存 validate_xxx 函数源码，结果它在受限命名空间里
# 找不到 `_close`/`TOL` 直接 NameError —— 函数体引用了模块级符号。
# 所以数据集里存的必须是「preamble + 函数」的完整可 exec 片段。
# ---------------------------------------------------------------------------

_VALIDATOR_PREAMBLE = '''\
# --- validator 公共工具（与 data/validators.py 保持一致，勿单独修改）---
TOL = {tol!r}


def _close(a, b, tol=None):
    tol = TOL if tol is None else tol
    if b == 0:
        return abs(a) <= tol
    return abs(a - b) / max(abs(b), 1e-12) <= tol

'''


def build_validator_program(domain: str) -> str:
    """返回可在空命名空间直接 exec 的完整校验程序（零依赖、纯 stdlib）。"""
    return (
        _VALIDATOR_PREAMBLE.format(tol=TOL)
        + "\n"
        + get_validator_code(domain)
        + "\n\nVALIDATE = "
        + VALIDATORS[domain].__name__
        + "\n"
    )
