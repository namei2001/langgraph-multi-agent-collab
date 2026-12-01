"""真实密钥下的单步连通性验证：DeepSeek 开思考能否拿到结构化结果。

这是第 2 项整改的验收脚本，**不在 pytest 里跑**：它要打真实 API，
既慢又花钱，跑测试时不该被默默触发。用法：

    .venv\\Scripts\\python.exe _live_check.py

它会依次验证：
1. ``deepseek_execute`` 节点在思考模式开启下产出合法 ``ExecutionReport``；
2. ``deepseek_fix`` 节点在思考模式开启下产出合法 ``FixReport``；
3. 两者都不出现 ``Thinking mode does not support this tool_choice``。
"""

from __future__ import annotations

import sys

from env_file import load_env_file
from graph import build_models_lenient, load_config, make_deepseek_execute_node, make_deepseek_fix_node
from sandbox import Sandbox
from schemas import ExecutionReport, ExecutionReport as ExecR, FixReport, Plan, PlanStep, RevisedPlan


class _State(dict):
    pass


def _plan() -> Plan:
    return Plan(
        version=1,
        goal="实现 safe_divide",
        approach="用 try/except 捕获除零",
        steps=[
            PlanStep(step_id="S1", step="实现函数", detail="除数为 0 时抛 ValueError"),
            PlanStep(step_id="S2", step="写 pytest", detail="覆盖正常与除零两种情况"),
        ],
        acceptance=["正常除法返回结果", "除零抛 ValueError"],
        risks=[],
    )


def main() -> int:
    applied = load_env_file()
    if applied:
        print(f"[env] 从 .env 载入：{', '.join(sorted(applied))}")

    cfg = load_config()
    (gemini, gpt, deepseek), errors = build_models_lenient(cfg)
    if errors:
        print(f"[config] 部分角色不可用：{errors}", file=sys.stderr)

    plan = _plan()
    state = {
        "messages": [],
        "plan": plan,
        "plan_iterations": 1,
        "iterations": 0,
        "extra_retries": 0,
    }

    print("\n=== 1) deepseek_execute（思考模式开启）===")
    execute = make_deepseek_execute_node(deepseek)
    try:
        out = execute(dict(state), config={"configurable": {"thread_id": "live-exec"}})
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] deepseek_execute 抛错：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    execution: ExecutionReport = out["execution"]
    print(f"[ok] 产物 {len(execution.artifact)} 字符，logs {len(execution.logs)} 字符")
    print(f"     errors={execution.errors!r}")
    print(f"     产物前 200 字：{execution.artifact[:200]!r}")

    print("\n=== 2) deepseek_fix（思考模式开启）===")
    fix_state = dict(state)
    fix_state["execution"] = ExecR(artifact="def safe_divide(a, b):\n    return a / b\n", logs="（无）", errors="除零未抛 ValueError")
    fix_state["revised_plan"] = RevisedPlan(
        feedback="补上除零检查",
        patches=[],
        acceptance=["除零抛 ValueError"],
    )
    fix_node = make_deepseek_fix_node(deepseek)
    try:
        fix_out = fix_node(fix_state, config={"configurable": {"thread_id": "live-fix"}})
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] deepseek_fix 抛错：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    fix: FixReport = fix_out["fix"]
    print(f"[ok] final_artifact {len(fix.final_artifact)} 字符，changelog={fix.changelog[:120]!r}")
    print(f"     remaining_errors={fix.remaining_errors[:200]!r}")
    print(f"     verification_passed={fix.verification_passed}")

    print("\n=== 3) 沙箱真实执行一次（可选）===")
    box = Sandbox(base_dir=".sandbox/_live")
    result = box.run(execution.artifact, thread_id="live-exec", round_index=0)
    print(f"[sandbox] {result.summary}")
    print(f"          files={result.files}")

    print("\n[PASS] DeepSeek 思考模式下结构化输出可用。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
