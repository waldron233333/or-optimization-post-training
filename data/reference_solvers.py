# -*- coding: utf-8 -*-
"""
reference_solvers.py —— 四个领域的参考精确求解器（ground truth 的来源）
======================================================================

职责边界（面试常问「你的最优解哪来的」）：
    本模块只做一件事：给定结构化 instance，用 OR-Tools **精确**求出最优解，
    返回统一协议的 result dict。`optimal_value` 字段就是运行这里得到的。

设计原则：
    1) 精确优先：题目规模刻意压小（VRP≤10客户、选址≤14客户点），
       保证 SCIP/CP-SAT 秒级出可证明最优 —— 宁可题目小，也不要 heuristic 的假最优。
    2) 求解器选择：
       - VRP   → pywraplp(SCIP) 三下标 MTZ-load 公式（多车+容量，经典教科书建模）
       - EOQ   → 不用MILP！带容量约束的多品种EOQ有拉格朗日闭式解，二分法求 λ 精确到 1e-9
                 （这是给模型留的"惊喜"：暴力枚举订货量很难贴到这个精度）
       - 选址FL → CP-SAT（二元开门变量+单源分配，天然整数规划）
       - 网络ND → CP-SAT（fixed-charge 流量：开弧二元变量 + 弧流量上界联动）
    3) result 统一协议：{"objective": float, ...原始决策变量...}
       原始决策变量是关键 —— 下游 validator 要能**从决策变量独立重算**目标值，
       模型只报一个数字是无法通过校验的（防幻觉/防作弊的核心机制）。

本模块同时负责把求解函数序列化成 `solution_code` 字符串（写入数据集的
`solution_code` 字段），保证「我们跑的」和「数据集里存的」是同一份代码。
"""
from __future__ import annotations

import inspect
import json
from typing import Callable

# ---------------------------------------------------------------------------
# 各领域求解器
# ---------------------------------------------------------------------------


def solve_vrp(instance: dict) -> dict:
    """带容量约束的多车 VRP：SCIP + 三下标变量 + MTZ 载重消子回路。

    变量: x[i][j][k]=1 表示车 k 走弧(i,j)；u[i]=到达客户i时的累计载重
    为什么用 MTZ 而不是 OR-Tools RoutingModel？
        RoutingModel 默认是启发式搜索，不提供最优性证明；
        小规模下 SCIP 直接给出 certified optimum，ground trust 更硬。

    ⚠️ 实测教训（DEVLOG D0-18）：三下标 MTZ 公式的 LP 松弛很弱，
    加上车辆互换对称性，10客户×3车的实例能让 SCIP 磨掉十几分钟。
    所以必须：① 设时限，超时宁可报错也不给"假最优"；② 控制实例规模。
    """
    from ortools.linear_solver import pywraplp

    n_cust = instance["num_customers"]
    K = instance["num_vehicles"]
    dist = instance["distances"]          # (n+1)x(n+1)，节点0是仓库
    demand = instance["demands"]          # 长度 n+1，depot 为 0
    cap = instance["capacity"]

    solver = pywraplp.Solver.CreateSolver("SCIP") or pywraplp.Solver.CreateSolver("CBC")
    if solver is None:
        raise RuntimeError("SCIP/CBC 均不可用，请检查 ortools 安装")
    solver.SetTimeLimit(60_000)           # 毫秒。超时 → status=NOT_SOLVED，见下方检查

    nodes = range(n_cust + 1)             # 0=depot, 1..n=客户
    x = {}                                # x[i][j][k]
    for k in range(K):
        for i in nodes:
            for j in nodes:
                if i != j:
                    x[i, j, k] = solver.BoolVar(f"x_{i}_{j}_{k}")
    u = {i: solver.NumVar(demand[i], cap, f"u_{i}") for i in range(1, n_cust + 1)}

    # 每个客户恰好被访问一次（任一辆车）
    for h in range(1, n_cust + 1):
        solver.Add(sum(x[i, h, k] for k in range(K) for i in nodes if i != h) == 1)
    # 每辆车从仓库出发恰一次、回到仓库恰一次
    for k in range(K):
        solver.Add(sum(x[0, j, k] for j in range(1, n_cust + 1)) == 1)
        solver.Add(sum(x[i, 0, k] for i in range(1, n_cust + 1)) == 1)
    # 流守恒：到h的车也从h离开
    for k in range(K):
        for h in range(1, n_cust + 1):
            solver.Add(
                sum(x[i, h, k] for i in nodes if i != h)
                == sum(x[h, j, k] for j in nodes if j != h)
            )
    # MTZ 载重约束：既消子回路又编码容量（M 取 cap 即可）
    big_m = cap
    for k in range(K):
        for i in range(1, n_cust + 1):
            for j in range(1, n_cust + 1):
                if i != j:
                    solver.Add(u[j] >= u[i] + demand[j] - big_m * (1 - x[i, j, k]))

    solver.Minimize(
        sum(dist[i][j] * x[i, j, k] for (i, j, k) in x)
    )
    status = solver.Solve()
    if status != pywraplp.Solver.OPTIMAL:
        # 超时/不可行都不允许静默降级 —— ground truth 宁缺毋滥
        raise RuntimeError(
            f"VRP 未证得最优: status={status}（超时就缩小实例规模，别硬扛）"
        )

    # 从 x 反解路径：沿弧走回仓库即得到一条 route（客户id列表，不含仓库）
    # 🐛 历史bug(D0-18)：下面这行曾写成 `next(j for (i, jj, kk) in x ...)` ——
    #    genexp 绑定的是 (i, jj, kk)，yield 的 j 却解析到外层循环残留的
    #    局部变量 j(=n_cust)，导致 cur 永远不变、无限循环。
    #    教训：genexp 内的每个名字要么在 for 子句显式绑定，要么明确来自闭包；
    #    解包名和引用名必须逐字符一致。
    routes: list[list[int]] = []
    for k in range(K):
        start = next(jj for (ii, jj, kk) in x
                     if ii == 0 and kk == k and x[ii, jj, k].solution_value() > 0.5)
        route, cur = [], start
        while cur != 0:
            route.append(cur)
            cur = next(jj for (ii, jj, kk) in x
                       if ii == cur and kk == k and x[ii, jj, k].solution_value() > 0.5)
        if route:
            routes.append(route)

    return {"objective": round(solver.Objective().Value(), 4), "routes": routes}


def solve_eoq(instance: dict) -> dict:
    """带仓储容量约束的多品种 EOQ：拉格朗日松弛 + 一维二分，精确解。

    无约束时 Q*_i = sqrt(2*D_i*S_i/h_i)；加容量 sum(v_i*Q_i) <= V 后，
    KKT 条件给出 Q_i(λ) = sqrt(2*D_i*S_i / (h_i + 2*λ*v_i))，
    λ 是使容量恰好卡满的非负乘子 → 对 λ 二分即可（g(λ)=Σv_i·Q_i(λ)−V 单调递减）。

    为什么不用 MILP？—— 订货量是连续变量，离散化会引入系统性偏差，
    而 λ-二分能到机器精度。这个精度差正是后面 GRPO gap 奖励的区分度来源。
    """
    # ⚠️ import 必须写在函数体内：本函数源码会被 inspect.getsource 抽出去
    # 单独执行（build_solution_code），模块级 import 不会被带走 ——
    # 否则独立脚本里 NameError: math（D0-20 调试实录）。
    import math

    items = instance["items"]             # [{D,S,h,v}, ...]
    V = instance["warehouse_capacity"]

    def q_of(lam: float) -> list[float]:
        return [math.sqrt(2 * it["D"] * it["S"] / (it["h"] + 2 * lam * it["v"])) for it in items]

    def g(lam: float) -> float:           # 容量违反量，λ↑ 则 g↓
        return sum(it["v"] * q for it, q in zip(items, q_of(lam))) - V

    lo, hi = 0.0, 1.0
    if g(0.0) <= 1e-9:                    # 无约束最优就已满足容量 → λ*=0
        lam = 0.0
    else:
        while g(hi) > 0:                  # 扩张上界直到跨越零点
            hi *= 2
            if hi > 1e12:
                raise RuntimeError("EOQ 二分上界溢出")
        for _ in range(200):              # 200 次二分：区间宽 2^-200，远超需求
            mid = (lo + hi) / 2
            if g(mid) > 0:
                lo = mid
            else:
                hi = mid
        lam = (lo + hi) / 2

    qs = [round(q, 4) for q in q_of(lam)]
    obj = sum(it["S"] * it["D"] / q + it["h"] * q / 2 for it, q in zip(items, qs))
    return {
        "objective": round(obj, 4),
        "order_quantities": {str(i): q for i, q in enumerate(qs)},
        "lambda": round(lam, 8),          # 记录乘子便于 debug，validator 不使用
    }


def solve_fl(instance: dict) -> dict:
    """带容量的设施选址(CFLP)：CP-SAT，开门变量 y + 单源分配 x。

    单源约束(每个客户的需求整体指派给一家设施)让 NL 描述和 validator 都更干净；
    规模小(F<=8, D<=14)，CP-SAT 毫无压力地证得最优。
    """
    from ortools.sat.python import cp_model

    F, D = instance["num_facilities"], instance["num_customers"]
    fixed = instance["fixed_costs"]
    cap = instance["capacities"]
    dem = instance["demands"]
    cost = instance["transport_costs"]    # D x F

    m = cp_model.CpModel()
    y = [m.NewBoolVar(f"y_{j}") for j in range(F)]
    x = {(i, j): m.NewBoolVar(f"x_{i}_{j}") for i in range(D) for j in range(F)}
    for i in range(D):                    # 单源：每个客户恰选一家已开的设施
        m.AddExactlyOne(x[i, j] for j in range(F))
        for j in range(F):
            m.AddImplication(x[i, j], y[j])
    for j in range(F):                    # 容量
        m.Add(sum(dem[i] * x[i, j] for i in range(D)) <= cap[j] * y[j])

    m.Minimize(
        sum(fixed[j] * y[j] for j in range(F))
        + sum(cost[i][j] * dem[i] * x[i, j] for i in range(D) for j in range(F))
    )
    resolver = cp_model.CpSolver()
    resolver.parameters.max_time_in_seconds = 30.0
    status = resolver.Solve(m)
    if status != cp_model.OPTIMAL:
        raise RuntimeError(f"FL 未证得最优: status={resolver.StatusName(status)}")

    opens = [j for j in range(F) if resolver.Value(y[j])]
    assign = {}
    for i in range(D):
        chosen = next(j for j in range(F) if resolver.Value(x[i, j]))
        assign[str(i)] = chosen
    obj = resolver.ObjectiveValue()
    return {"objective": round(obj, 4), "open_facilities": opens, "assignments": assign}


def solve_nd(instance: dict) -> dict:
    """Fixed-Charge 网络流设计：CP-SAT。开弧 y(固定成本) 与弧流量 f(单位成本) 联动。

    这是网络设计类问题的最小完整形态：单商品、确定需求 s->t、容量弧。
    现实对应：要不要修这条运输通道（固定投资）+ 走多少货（运营成本）。
    """
    from ortools.sat.python import cp_model

    arcs = instance["arcs"]               # [{u,v,fixed,unit,cap}, ...]
    s, t, Q = instance["source"], instance["sink"], instance["demand"]
    A = len(arcs)

    m = cp_model.CpModel()
    y = [m.NewBoolVar(f"y_{a}") for a in range(A)]
    f = [m.NewIntVar(0, arcs[a]["cap"], f"f_{a}") for a in range(A)]
    for a in range(A):                    # 有流量⇒必须开弧；开弧才允许流量
        m.Add(f[a] <= arcs[a]["cap"] * y[a])
    for node in range(instance["num_nodes"]):
        inflow = sum(f[a] for a in range(A) if arcs[a]["v"] == node)
        outflow = sum(f[a] for a in range(A) if arcs[a]["u"] == node)
        balance = Q if node == s else (-Q if node == t else 0)
        m.Add(outflow - inflow == balance)

    m.Minimize(sum(arcs[a]["fixed"] * y[a] + arcs[a]["unit"] * f[a] for a in range(A)))
    resolver = cp_model.CpSolver()
    resolver.parameters.max_time_in_seconds = 30.0
    status = resolver.Solve(m)
    if status != cp_model.OPTIMAL:
        raise RuntimeError(f"ND 未证得最优: status={resolver.StatusName(status)}")

    flows = {str(a): resolver.Value(f[a]) for a in range(A)}
    return {"objective": round(resolver.ObjectiveValue(), 4), "flows": flows}


# ---------------------------------------------------------------------------
# 注册表：domain -> 求解函数（generate_self_built.py 和测试都从这里取）
# ---------------------------------------------------------------------------

DOMAIN_TAG = {
    "logistics_vrp": "vrp",
    "inventory_eoq": "eoq",
    "facility_location": "fl",
    "network_design": "nd",
}

SOLVERS: dict[str, Callable[[dict], dict]] = {
    "logistics_vrp": solve_vrp,
    "inventory_eoq": solve_eoq,
    "facility_location": solve_fl,
    "network_design": solve_nd,
}


# ---------------------------------------------------------------------------
# solution_code 组装：把求解器源码打包成「沙箱可直接执行」的独立脚本
#
# 协议约定（verifier/sandbox.py 同款）：
#   - 环境变量 INSTANCE_PATH 指向 instance json
#   - 结果以最后一行 stdout JSON 输出，必含 "objective" 键
# ---------------------------------------------------------------------------

_RUNNER_TEMPLATE = '''# -*- coding: utf-8 -*-
# 自动生成的参考求解脚本（由 data/reference_solvers.py 打包，勿手改）
import json, os

with open(os.environ["INSTANCE_PATH"], encoding="utf-8") as f:
    instance = json.load(f)

{solver_source}

solve = {solver_name}          # 统一入口别名（协议约定：下游统一调 solve()）

if __name__ == "__main__":
    result = solve(instance)
    print(json.dumps(result, ensure_ascii=False))
'''


def build_solution_code(domain: str) -> str:
    """把某领域的 solve 函数源码抽出来拼成独立脚本字符串。

    用 inspect.getsource 而不是复制粘贴：源码与行为永远一致，
    避免「数据集里的代码」和「实际跑出 optimal_value 的代码」悄悄分叉。
    🐛 历史bug(D0-20)：初版模板直接调 solve()，但注入的函数名是
       solve_vrp/solve_eoq 等领域专名 → NameError。加别名行解决。
    """
    src = inspect.getsource(SOLVERS[domain])
    return _RUNNER_TEMPLATE.format(solver_source=src,
                                   solver_name=SOLVERS[domain].__name__)


if __name__ == "__main__":
    # 冒烟：打印各领域 solution_code 前 10 行，肉眼检查模板拼接
    for dom in SOLVERS:
        code = build_solution_code(dom)
        print(f"===== {dom} ({len(code)} chars) =====")
        print("\n".join(code.splitlines()[:10]))
