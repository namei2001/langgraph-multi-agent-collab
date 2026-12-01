"""故意喂一份有缺陷的产物，看沙箱能否把失败回填、并驱动真实修复闭环。

为什么不让真实模型自己写第一版：模型写代码 + 模型写测试，两边常常自洽，
第一次就绿，很难稳定复现"首轮失败"。所以这里**人为注入**一份带 bug 的产物
（把导数为 0 的边界写错），后面的 gpt_refine / deepseek_fix 仍然用真实模型，
沙箱也真实跑 pytest——验证的是回填与闭环本身，而不是模型的发挥。

    .venv\\Scripts\\python.exe _demo_fix_loop.py
"""

from __future__ import annotations

from env_file import load_env_file
from graph import (
    build_models_lenient,
    load_config,
    make_deepseek_fix_node,
    make_gpt_refine_node,
    make_route_after_refine,
)
from sandbox import Sandbox, apply_to_execution, apply_to_fix
from schemas import ExecutionReport, Plan, PlanStep

# 缺陷点：boundaries 本应排好序，这里故意不排序也不合并重叠区间。
BROKEN = """interval_merge.py:
def merge(intervals):
    return intervals


test_interval_merge.py:
from interval_merge import merge


def test_merges_overlapping():
    assert merge([[1, 3], [2, 6]]) == [[1, 6]]


def test_keeps_disjoint():
    assert merge([[1, 2], [5, 7]]) == [[1, 2], [5, 7]]
"""


def main() -> int:
    load_env_file()
    cfg = load_config()
    (gemini, gpt, deepseek), errors = build_models_lenient(cfg)
    if errors:
        print(f"[config] 部分角色不可用：{errors}")

    plan = Plan(
        version=1,
        goal="实现 merge(intervals) 合并重叠区间",
        approach="按起点排序后线性扫描合并",
        steps=[
            PlanStep(step_id="S1", step="实现 merge", detail="排序后合并相邻重叠区间"),
            PlanStep(step_id="S2", step="写 pytest", detail="覆盖重叠与不相交两种情况"),
        ],
        acceptance=["merge([[1,3],[2,6]]) == [[1,6]]", "不相交区间原样返回"],
        risks=[],
    )

    box = Sandbox(base_dir=".sandbox/_demo")
    state: dict = {"messages": [], "plan": plan, "plan_iterations": 1, "iterations": 0, "extra_retries": 0}

    print("=== 第 0 轮：注入缺陷产物，沙箱执行 ===")
    execution = ExecutionReport(artifact=BROKEN, logs="（模型自报日志：代码看起来没问题）", errors="")
    result = box.run(BROKEN, thread_id="demo-fix", round_index=0)
    execution = apply_to_execution(execution, result)
    print(f"[sandbox] {result.summary}")
    print(f"[回填] errors = {execution.errors!r}")
    print(f"[回填] logs 已替换为真实输出，含 FAILED: {'FAILED' in execution.logs}")
    state["execution"] = execution

    print("\n=== gpt_refine（真实模型）===")
    refine = make_gpt_refine_node(gpt, (cfg.get("prompts") or {}).get("gpt_refine"))
    refined = refine(dict(state))
    revised = refined["revised_plan"]
    state["revised_plan"] = revised
    print(f"[patches] {len(revised.patches)} 个")
    print(f"[feedback] {revised.feedback[:200]}")

    route = make_route_after_refine(cfg["workflow"]["max_iterations"])(state)
    print(f"[route] {route}（有报错就必须进修复，不能直接 done）")
    if route != "fix":
        print("[FAIL] 首轮有真实失败却没有进入修复环节")
        return 1

    print("\n=== deepseek_fix（真实模型 + 沙箱复跑）===")
    fix_node = make_deepseek_fix_node(
        deepseek, (cfg.get("prompts") or {}).get("deepseek_fix"), sandbox=box
    )
    fixed = fix_node(dict(state), config={"configurable": {"thread_id": "demo-fix"}})
    fix = fixed["fix"]
    print(f"[verification_passed] {fix.verification_passed}")
    print(f"[remaining_errors] {fix.remaining_errors[:200]!r}")
    print(f"[verification_logs 尾部]\n{fix.verification_logs[-400:]}")

    if not fix.verification_passed:
        print("[FAIL] 修复后沙箱仍未通过")
        return 1

    print("\n[PASS] 失败已回填、修复已触发、沙箱复跑通过且 verification_passed=True。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
