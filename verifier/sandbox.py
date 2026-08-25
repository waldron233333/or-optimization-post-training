# -*- coding: utf-8 -*-
"""
sandbox.py —— 沙箱「父进程侧」：启动 worker 子进程、限时、收割结果
================================================================

调用方（ortools_verifier / GRPO reward 函数）只需要一个函数：

    ExecResult = run_code(code, instance=..., timeout=...)

生命周期：
    父进程                                子进程(worker)
    ────                                ─────────────
    写临时 code.py / instance.json  →
    Popen(start_new_session=True)   →   apply_limits() → exec(用户代码)
    communicate(timeout=T)          →   打印最后一行 JSON
    超时 → killpg 整组杀掉           ←
    解析 stdout / returncode

细节坑位（都是真实会踩的）：
    - start_new_session=True + killpg：只 kill 子进程杀不死它的子子进程
      （ortools 可能起线程池），必须按进程组杀。
    - TimeoutExpired 后必须再 communicate() 回收，否则留僵尸进程。
    - stdout 截断要在父侧做（RLIMIT_FSIZE 管不了管道写入）。
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

WORKER_PATH = Path(__file__).resolve().parent / "sandbox_worker.py"


@dataclass
class ExecResult:
    """一次沙箱执行的完整档案 —— 也是 DEVLOG/日志的原始素材。"""

    status: str                     # ok | timeout | error | no_result
    result: dict | None = None      # 协议解析出的 {"objective": ..., ...}（ok 时非空）
    returncode: int = -1
    elapsed_s: float = 0.0
    stdout_tail: str = ""
    stderr_tail: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok" and isinstance(self.result, dict)

    def summary(self, max_len: int = 400) -> str:
        """单行摘要，喂给日志或 reward 的 debug 字段。"""
        return (
            f"[{self.status}] rc={self.returncode} {self.elapsed_s:.2f}s "
            f"stdout={self.stdout_tail[:max_len]!r} stderr={self.stderr_tail[:max_len]!r}"
        )


def run_code(
    code: str,
    instance: dict | None = None,
    timeout: float = 20.0,
    mem_limit_mb: int = 1024,
    cpu_seconds: int = 25,
    max_output_bytes: int = 64 * 1024,
    python_executable: str | None = None,
) -> ExecResult:
    """
    在受限子进程中执行一段（不可信的）求解代码。

    python_executable 参数的意义：服务器上训练环境可能跑在 conda/venv 里，
    模型代码需要同一个解释器才能 import ortools；默认用当前解释器。
    """
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="orsandbox_") as td:
        code_path = Path(td) / "model_code.py"
        code_path.write_text(code, encoding="utf-8")

        cmd = [
            python_executable or sys.executable,
            str(WORKER_PATH),
            "--code", str(code_path),
            "--mem-mb", str(mem_limit_mb),
            "--cpu-s", str(cpu_seconds),
        ]
        if instance is not None:
            inst_path = Path(td) / "instance.json"
            inst_path.write_text(json.dumps(instance, ensure_ascii=False), encoding="utf-8")
            cmd += ["--instance", str(inst_path)]

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,     # 独立进程组，超时能整组击杀
                env={**os.environ, "PYTHONHASHSEED": "0"},   # 结果可复现
            )
        except OSError as e:
            return ExecResult(status="error", stderr_tail=f"Popen失败: {e}", elapsed_s=time.time() - t0)

        try:
            out, err = proc.communicate(timeout=timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            _kill_process_group(proc)
            out, err = proc.communicate()   # 收割残留输出，防僵尸
            return ExecResult(
                status="timeout",
                returncode=proc.returncode if proc.poll() is not None else -9,
                elapsed_s=time.time() - t0,
                stdout_tail=(out or "")[-max_output_bytes:],
                stderr_tail=(err or "")[-max_output_bytes:],
            )

    status_map = {0: "ok", 3: "no_result"}
    status = status_map.get(rc, "error")
    result = None
    if status == "ok":
        for line in reversed(out.splitlines()):              # 最后一行合法 JSON 即结果
            line = line.strip()
            if line.startswith("{"):
                try:
                    candidate = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(candidate, dict) and "objective" in candidate:
                    result = candidate
                    break
        if result is None:
            status = "no_result"

    return ExecResult(
        status=status,
        result=result,
        returncode=rc,
        elapsed_s=time.time() - t0,
        stdout_tail=(out or "")[-max_output_bytes:],
        stderr_tail=(err or "")[-max_output_bytes:],
    )


def _kill_process_group(proc: subprocess.Popen) -> None:
    """按进程组整组击杀。SIGTERM 不行就 SIGKILL，两步走。"""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=5)
    except (ProcessLookupError, PermissionError):
        proc.kill()
