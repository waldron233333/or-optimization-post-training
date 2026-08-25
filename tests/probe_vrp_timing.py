# -*- coding: utf-8 -*-
"""
probe_vrp_timing.py —— VRP 实例规模的求解耗时探针（调试辅助脚本，非正式测试）
============================================================================
背景见 DEVLOG D0-18：生成器全量跑了 10 分钟没出结果，定位到 hard VRP
(10客户×3车) 的 MTZ 公式搜索爆炸。本脚本单独扫一遍候选规模，
用数据决定 DIFFICULTY_PLAN 的尺寸，而不是拍脑袋。

用法: python tests/probe_vrp_timing.py
"""

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.generate_self_built import make_vrp
from data.reference_solvers import solve_vrp

CANDIDATES = [(4, 1), (6, 2), (8, 2), (8, 3), (9, 2), (10, 3)]

for n, k in CANDIDATES:
    rng = random.Random(f"42-logistics_vrp-probe-{n}-{k}")
    # 借用 make_vrp 的构造逻辑但强制指定规模：直接复制其参数化部分
    coords = [(rng.randint(0, 30), rng.randint(0, 30)) for _ in range(n + 1)]
    dist = [[0] * (n + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(i + 1, n + 1):
            d = round(((coords[i][0] - coords[j][0]) ** 2 +
                       (coords[i][1] - coords[j][1]) ** 2) ** 0.5)
            dist[i][j] = dist[j][i] = max(d, 1)
    demands = [0] + [rng.randint(1, 4) for _ in range(n)]
    total = sum(demands)
    cap = -(-total // k) + rng.randint(1, 3)
    instance = {"num_customers": n, "num_vehicles": k,
                "distances": dist, "demands": demands, "capacity": int(cap)}

    t0 = time.time()
    try:
        result = solve_vrp(instance)
        print(f"n={n:>2} K={k}: ✅ {time.time()-t0:6.1f}s  obj={result['objective']}")
    except RuntimeError as e:
        print(f"n={n:>2} K={k}: ❌ {time.time()-t0:6.1f}s  {e}")
