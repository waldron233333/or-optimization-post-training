# -*- coding: utf-8 -*-
"""
sandbox_worker.py —— 沙箱「子进程侧」脚本（被父进程以独立解释器启动）
====================================================================

为什么拆成独立文件而不是在训练进程里直接 exec？
    计划文档 §4.4 的示例用的是进程内 `exec(code, {"__builtins__": {}})`，这有两个致命问题：
    1) `{"__builtins__": {}}` 挡不住 import —— `import os; os.system(...)` 照样能跑；
       而模型代码又必须 import ortools，所以白名单根本做不了；
    2) 死循环/OOM 直接打死训练主进程。GRPO 一步要执行 num_generations×batch 次
       模型代码，一次事故 = 一次训练崩溃。

因此采用 subprocess 隔离 + rlimit 三重限制（CPU 秒数 / 内存 / 墙钟超时）。
诚实声明：这不是安全级沙箱（防恶意攻击请上 docker/gVisor，见 server_runbook），
但足够防住「训练事故」——我们的对手是模型的 bug，不是黑客。

结果协议（与 data/reference_solvers.py 的 solution_code 模板一致）：
    - 优先取执行命名空间里的 `result` 变量（dict 且含 "objective"）
    - 否则回退扫描 stdout：从后往前找第一行可解析 JSON 且含 "objective"
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys


def apply_limits(mem_limit_mb: int, cpu_seconds: int) -> None:
    """必须在 exec 用户代码**之前**调用；子进程里设 rlimit 天然继承给 ortools 子线程。"""
    try:  # Linux 上可靠；macOS 对 RLIMIT_AS 可能报 EINVAL —— 失败仅告警不阻断
        resource.setrlimit(resource.RLIMIT_AS, (mem_limit_mb << 20, mem_limit_mb << 20))
    except (ValueError, OSError) as e:
        print(f"[worker] RLIMIT_AS 未生效: {e}", file=sys.stderr)
    # CPU 时间硬上限：死循环的最后防线（墙钟 timeout 由父进程把守，双保险）
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 2))
    # 输出文件大小限制：防止 print 万行刷爆管道
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))


def extract_result(namespace: dict, stdout_text: str) -> dict | None:
    """两层协议解析：先看变量，再扫 stdout。"""
    candidate = namespace.get("result")
    if isinstance(candidate, dict) and "objective" in candidate:
        return candidate

    for line in reversed(stdout_text.splitlines()):        # 从最后一行往前找
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "objective" in obj:
            return obj
    return None


def main() -> int:
    import contextlib
    import io

    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--instance", default=None)
    ap.add_argument("--mem-mb", type=int, default=1024)
    ap.add_argument("--cpu-s", type=int, default=25)
    args = ap.parse_args()

    apply_limits(args.mem_mb, args.cpu_s)

    with open(args.code, encoding="utf-8") as f:
        code = f.read()

    instance = None
    if args.instance:
        with open(args.instance, encoding="utf-8") as f:
            instance = json.load(f)
        # 同时支持两种题面获取约定：
        #   全局变量 INSTANCE        —— GRPO 提示词教给模型的约定
        #   环境变量 INSTANCE_PATH  —— reference_solvers 生成的 solution_code 模板
        # （集成走查时发现的协议不一致 bug，两种都兼容才不会顾此失彼）
        os.environ["INSTANCE_PATH"] = args.instance

    # 执行环境：给全量 builtins（模型代码要 import ortools/pandas 等，
    # 白名单方案不可行）；INSTANCE 是注入的全局题面参数。
    #
    # 🐛 历史bug(D0-20)：__name__ 曾设为 "__sandbox__"，导致所有带
    #    `if __name__ == "__main__":` 入口的脚本（包括参考解模板）在沙箱里
    #    只定义不执行 → 永远 no_result。改为 "__main__"，语义=「当脚本运行」。
    namespace: dict = {"__name__": "__main__", "INSTANCE": instance}

    # 捕获用户代码的 stdout：既防刷屏，又让 extract_result 能扫到它打印的结果行。
    # （注：ortools C++ 层的日志绕过这层重定向，但协议优先读 result 变量，不受影响。）
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<model_code>", "exec"), namespace)  # noqa: S102
    except SystemExit as e:
        print(f"[worker] 用户代码调用 exit({e.code})", file=sys.stderr)
        return 4
    except BaseException as e:                     # 故意连 KeyboardInterrupt 都接住：
        print(f"{type(e).__name__}: {e}", file=sys.stderr)   # 异常只属于这一次采样，
        return 5                                              # 不能影响后续采样和父进程

    result = extract_result(namespace, buf.getvalue())
    if result is None:
        print("[worker] 未找到含 objective 的 result", file=sys.stderr)
        return 3
    print(json.dumps(result, ensure_ascii=False))  # 真实 stdout 的最后一行 = 结构化结果
    return 0


if __name__ == "__main__":
    sys.exit(main())
