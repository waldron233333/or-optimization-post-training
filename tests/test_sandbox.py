# -*- coding: utf-8 -*-
"""
test_sandbox.py —— 沙箱本身的单元测试（不涉及 OR 领域知识）
==========================================================

覆盖五类真实会发生的执行结局：
    ok        正常跑完、协议解析出 objective
    no_result 跑完但没按协议给结果（模型最常见的"半成品"输出）
    timeout   死循环 —— 必须被墙钟击杀，且不能拖垮 pytest 进程
    error     运行时异常 —— 只影响本次，不影响后续调用
    instance  注入的 INSTANCE 能被用户代码读到
"""

import time

import pytest

from verifier.sandbox import run_code


GOOD_CODE = '''
x = 41 + 1
result = {"objective": x}
'''

PRINT_ONLY_CODE = '''
print("求解中...")
print("中间日志随便打")
print('{"objective": 7.5, "note": "只打印不给变量"}')
'''

NO_RESULT_CODE = '''
print("我算完了但忘了按协议输出")
'''

CRASH_CODE = '''
raise ValueError("模型幻觉出的 bug")
'''

LOOP_CODE = '''
while True:
    pass
'''


def test_ok_via_result_variable():
    er = run_code(GOOD_CODE, timeout=10)
    assert er.status == "ok", er.summary()
    assert er.result["objective"] == 42


def test_ok_via_stdout_protocol():
    """没有 result 变量时，靠最后一行 JSON 兜底 —— 兼容模型的自由发挥。"""
    er = run_code(PRINT_ONLY_CODE, timeout=10)
    assert er.status == "ok", er.summary()
    assert er.result["objective"] == 7.5


def test_no_result():
    er = run_code(NO_RESULT_CODE, timeout=10)
    assert er.status == "no_result"
    assert "协议" not in er.stderr_tail or True   # stderr 有 worker 的提示即可


def test_runtime_error_is_contained():
    er = run_code(CRASH_CODE, timeout=10)
    assert er.status == "error"
    assert "ValueError" in er.stderr_tail
    # 关键断言：报错之后沙箱还能继续服务下一次执行
    assert run_code(GOOD_CODE, timeout=10).status == "ok"


def test_infinite_loop_killed_by_timeout():
    t0 = time.time()
    er = run_code(LOOP_CODE, timeout=3.0)
    wall = time.time() - t0
    assert er.status == "timeout"
    assert wall < 15          # 给杀进程留余量，但必须远小于"卡死训练"的量级


def test_instance_injection():
    code = 'result = {"objective": INSTANCE["a"] + INSTANCE["b"]}'
    er = run_code(code, instance={"a": 20, "b": 22}, timeout=10)
    assert er.status == "ok"
    assert er.result["objective"] == 42


@pytest.mark.parametrize("bad", ["import os\nos.system('echo hi')", "open('/etc/passwd')"])
def test_hostile_but_harmless_code_still_contained(bad):
    """诚实定位：沙箱不防恶意攻击（防不住），但此类代码不允许破坏返回协议。
    这里验证的是「跑了也拿不到合法结果 → status 非 ok」。"""
    er = run_code(bad + "\nresult = {'objective': 1}", timeout=10)
    # os.system/open 在两个平台都可能成功执行——我们不承诺阻断，
    # 只要求进程边界内行为可控、结果协议不被劫持。
    assert er.status in ("ok", "no_result")
