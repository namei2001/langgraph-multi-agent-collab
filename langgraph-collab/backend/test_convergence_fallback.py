"""双条件客观兜底收敛：路由层面的负向用例。

核心断言：模型主观返回 ``patches=[]`` 不足以让流程结束——
只要"最新产物仍存在报错"，就必须继续修复或进入二次中断。
"""

from graph import _get_current_errors, make_route_after_refine, route_after_exhausted
from schemas import ExecutionReport, FixReport, Patch, Plan, PlanStep, RevisedPlan


def _plan() -> Plan:
    return Plan(
        version=1,
        goal="测试客观兜底",
        approach="分步验证",
        steps=[PlanStep(step_id="S1", step="执行校验", detail="运行测试")],
        acceptance=["无报错"],
        risks=[],
    )


def test_route_blocks_false_empty_patches_when_errors_exist():
    """patches 为空但 execution.errors 非空时，不得提前 done。"""
    router = make_route_after_refine(max_iterations=3)
    state = {
        "plan": _plan(),
        "execution": ExecutionReport(
            artifact="draft_v1",
            logs="pytest failed",
            errors="AssertionError: 订单扣减并发测试未通过",
        ),
        "revised_plan": RevisedPlan(feedback="模型误判为已达标", patches=[], acceptance=["无报错"]),
        "iterations": 1,
        "extra_retries": 0,
        "force_stop": False,
    }
    assert router(state) == "fix"


def test_route_completes_only_when_patches_and_errors_both_empty():
    router = make_route_after_refine(max_iterations=3)
    state = {
        "execution": ExecutionReport(artifact="final_v1", logs="all tests passed", errors=""),
        "revised_plan": RevisedPlan(feedback="全部达标", patches=[], acceptance=["通过"]),
        "iterations": 1,
        "extra_retries": 0,
        "force_stop": False,
    }
    assert router(state) == "done"


def test_route_uses_latest_fix_remaining_errors_over_stale_execution_errors():
    """修复后的 fix 已成为最新事实，不能被过期 execution.errors 拖回修复。"""
    router = make_route_after_refine(max_iterations=3)
    state = {
        "execution": ExecutionReport(
            artifact="draft_v1",
            logs="pytest failed (旧)",
            errors="TimeoutError: 旧执行期锁等待超时",
        ),
        "fix": FixReport(
            final_artifact="fixed_v2",
            changelog="修复锁等待，补充幂等键",
            remaining_errors="",
            verification_passed=True,
        ),
        "revised_plan": RevisedPlan(feedback="修复后校验通过", patches=[], acceptance=["通过"]),
        "iterations": 1,
        "extra_retries": 0,
        "force_stop": False,
    }
    assert router(state) == "done"


def test_route_continues_when_fix_verification_failed_despite_clean_errors():
    """remaining_errors 为空但 verification_passed=False，仍算有报错。"""
    router = make_route_after_refine(max_iterations=3)
    state = {
        "execution": ExecutionReport(artifact="a", logs="L", errors=""),
        "fix": FixReport(final_artifact="fa", changelog="c", remaining_errors="", verification_passed=False),
        "revised_plan": RevisedPlan(feedback="f", patches=[], acceptance=["x"]),
        "iterations": 1,
        "extra_retries": 0,
        "force_stop": False,
    }
    assert router(state) == "fix"


def test_route_goes_exhausted_at_iteration_limit():
    """次数达到上限仍未收敛 → exhausted（触发二次中断）。"""
    router = make_route_after_refine(max_iterations=3)
    state = {
        "execution": ExecutionReport(artifact="a", logs="L", errors="仍然报错"),
        "revised_plan": RevisedPlan(feedback="f", patches=[Patch(target="t", action="a")], acceptance=["x"]),
        "iterations": 3,
        "extra_retries": 0,
        "force_stop": False,
    }
    assert router(state) == "exhausted"


def test_extra_retries_extends_the_budget():
    """人工追加 extra_retries 后上限顺延，仍可继续修复。"""
    router = make_route_after_refine(max_iterations=3)
    state = {
        "execution": ExecutionReport(artifact="a", logs="L", errors="仍然报错"),
        "revised_plan": RevisedPlan(feedback="f", patches=[Patch(target="t", action="a")], acceptance=["x"]),
        "iterations": 3,
        "extra_retries": 2,
        "force_stop": False,
    }
    assert router(state) == "fix"


def test_force_stop_short_circuits_to_done():
    """人工选择终止后，即便仍有报错/补丁也必须收敛到 done。"""
    router = make_route_after_refine(max_iterations=3)
    state = {
        "execution": ExecutionReport(artifact="a", logs="L", errors="仍有报错"),
        "revised_plan": RevisedPlan(feedback="f", patches=[Patch(target="t", action="a")], acceptance=["x"]),
        "iterations": 9,
        "extra_retries": 0,
        "force_stop": True,
    }
    assert router(state) == "done"


def test_route_after_exhausted_maps_force_stop():
    assert route_after_exhausted({"force_stop": True}) == "stop"
    # 旧式输出（无归因字段）没有可用的去向信息，从执行重来；
    # 回 gpt_refine 只会拿同一份产物得出同一结论，是空转。
    assert route_after_exhausted({"force_stop": False}) == "execute"
    assert route_after_exhausted({}) == "execute"


def test_route_after_exhausted_follows_latest_attribution():
    """超限后按最近一次归因决定重试起点，而不是固定回复核节点。"""
    plan_defect = {
        "execution": ExecutionReport(artifact="a", logs="L", errors="E"),
        "revised_plan": RevisedPlan(
            feedback="f",
            patches=[Patch(target="t", action="a")],
            acceptance=["x"],
            status="FAIL",
            route_to="GEMINI",
            error_type="PLAN_DEFECT",
            reason="方案前提不成立",
        ),
    }
    assert route_after_exhausted(plan_defect) == "replan"

    exec_error = dict(plan_defect)
    exec_error["revised_plan"] = RevisedPlan(
        feedback="f",
        patches=[Patch(target="t", action="a")],
        acceptance=["x"],
        status="FAIL",
        route_to="DEEPSEEK",
        error_type="EXECUTION_ERROR",
        reason="实现写错",
    )
    assert route_after_exhausted(exec_error) == "execute"

    ambiguous = dict(plan_defect)
    ambiguous["revised_plan"] = RevisedPlan(
        feedback="f",
        patches=[],
        acceptance=["x"],
        status="FAIL",
        route_to="HUMAN",
        error_type="AMBIGUOUS_INPUT",
        reason="缺关键前提",
    )
    assert route_after_exhausted(ambiguous) == "human"


# ------------------------------------------------------- 报错来源优先级


def test_current_errors_prefers_fix_residual_text():
    state = {
        "execution": ExecutionReport(artifact="a", logs="L", errors="execution 报错"),
        "fix": FixReport(final_artifact="fa", changelog="c", remaining_errors="fix 残错"),
    }
    assert _get_current_errors(state) == "fix 残错"


def test_current_errors_uses_fixed_marker_when_verification_failed():
    state = {
        "expectation": "verification 未通过要有可读标识",
        "fix": FixReport(final_artifact="fa", changelog="c", remaining_errors="", verification_passed=False),
    }
    assert _get_current_errors(state) == "fix.verification_passed is False"


def test_current_errors_falls_back_to_execution_before_any_fix():
    state = {"execution": ExecutionReport(artifact="a", logs="L", errors="  仅执行期报错  ")}
    assert _get_current_errors(state) == "仅执行期报错"


def test_current_errors_empty_for_fresh_state():
    assert _get_current_errors({}) == ""
