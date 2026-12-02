"""字段统一性、原始日志保留与双条件收敛的核心单测。

这些用例不依赖 LangGraph 运行时，直接调用节点工厂产出的函数，
因此也不需要任何 API 密钥。节点内部的 ``get_stream_writer()`` 已由图模块
兜底为 no-op（见 ``graph._safe_stream_writer``）。
"""

from fakes import FakeModels
from graph import (
    make_deepseek_execute_node,
    make_deepseek_fix_node,
    make_gemini_plan_node,
    make_gpt_refine_node,
    make_route_after_approval,
    make_route_after_refine,
)
from schemas import (
    ExecutionReport,
    FixReport,
    Patch,
    Plan,
    PlanStep,
    RevisedPlan,
    Review,
)


def _plan(version: int = 1) -> Plan:
    return Plan(
        version=version,
        goal="高并发订单扣减",
        approach="分布式锁 + 幂等表",
        steps=[PlanStep(step_id="S1", step="实现扣减", detail="加锁与幂等")],
        acceptance=["无超卖"],
        risks=[],
    )


# ------------------------------------------------------------------ 字段统一


def test_default_fix_report_fields_are_consistent():
    """FixReport 默认值口径：无残余报错 + 视为通过校验。"""
    report = FixReport(final_artifact="art", changelog="chg")
    assert report.remaining_errors == ""
    assert report.verification_passed is True


def test_plan_default_version_and_revision_notes():
    """Plan 的 version 默认 1，revision_notes 默认空串。"""
    plan = Plan(
        goal="g",
        approach="a",
        steps=[PlanStep(step_id="S1", step="s", detail="d")],
        acceptance=["x"],
        risks=[],
    )
    assert plan.version == 1
    assert plan.revision_notes == ""


# ------------------------------------------- 修复回写：保留原始日志、同步报错


def test_fix_syncs_errors_keeps_original_logs_and_feeds_refine_prompt():
    """修复节点必须保留执行期原始日志，并把两字段显式透传给复核提示词。"""
    captured_refine_prompts = []

    class FakeFixModel:
        def with_structured_output(self, schema):
            class _Runner:
                def invoke(self, messages):
                    return FixReport(
                        final_artifact="fixed_artifact_v1",
                        changelog="修复锁超时并补充幂等键",
                        remaining_errors="",
                        verification_passed=True,
                    )

            return _Runner()

    class FakeRefineModel:
        def with_structured_output(self, schema):
            class _Runner:
                def invoke(self, messages):
                    captured_refine_prompts.append(messages[-1].content)
                    return RevisedPlan(
                        feedback="已无报错且达标",
                        patches=[],
                        acceptance=["通过"],
                    )

            return _Runner()

    base_plan = _plan()
    raw_exec = ExecutionReport(
        artifact="raw_artifact_v0",
        logs="EXEC_RAW_LOG_LINE_1\nEXEC_RAW_LOG_LINE_2",
        errors="TimeoutError: lock timeout",
    )
    revised = RevisedPlan(feedback="需修复锁超时", patches=[], acceptance=["无超卖"])

    fix_node = make_deepseek_fix_node(FakeFixModel())
    fix_out = fix_node(
        {
            "plan": base_plan,
            "execution": raw_exec,
            "revised_plan": revised,
            "iterations": 0,
        }
    )

    # 1) FixReport 统一字段与默认值语义
    assert fix_out["fix"].remaining_errors == ""
    assert fix_out["fix"].verification_passed is True
    assert fix_out["iterations"] == 1

    # 2) execution.errors 已同步清零；logs 严格保留执行期原始日志
    assert fix_out["execution"].errors == ""
    assert fix_out["execution"].logs == "EXEC_RAW_LOG_LINE_1\nEXEC_RAW_LOG_LINE_2"
    assert "修复锁超时并补充幂等键" not in fix_out["execution"].logs
    # 产物已换成修复后的版本
    assert fix_out["execution"].artifact == "fixed_artifact_v1"

    # 3) 复核提示词显式包含 previous fix 的两个关键字段
    refine_node = make_gpt_refine_node(FakeRefineModel())
    refine_node(
        {
            "plan": base_plan,
            "execution": fix_out["execution"],
            "fix": fix_out["fix"],
            "iterations": fix_out["iterations"],
        }
    )
    prompt = captured_refine_prompts[-1]
    assert "verification_passed: True" in prompt
    assert "remaining_errors: 无" in prompt

    # 4) 双条件收敛路由放行
    router = make_route_after_refine(max_iterations=3)
    assert (
        router(
            {
                "execution": fix_out["execution"],
                "fix": fix_out["fix"],
                "revised_plan": revised,
                "iterations": fix_out["iterations"],
                "extra_retries": 0,
                "force_stop": False,
            }
        )
        == "done"
    )


def test_fix_syncs_residual_errors_into_execution():
    """修复后仍有残余报错时，execution.errors 必须回写成该报错。"""
    models = FakeModels(
        deepseek=[
            FixReport(
                final_artifact="art_v2",
                changelog="部分修复",
                remaining_errors="AssertionError: 仍超卖",
                verification_passed=False,
            )
        ]
    )
    node = make_deepseek_fix_node(models.deepseek)
    out = node(
        {
            "plan": _plan(),
            "execution": ExecutionReport(artifact="v1", logs="RAW_LOG", errors="old error"),
            "revised_plan": RevisedPlan(feedback="f", patches=[Patch(target="t", action="a")], acceptance=["x"]),
            "iterations": 0,
        }
    )
    assert out["execution"].errors == "AssertionError: 仍超卖"
    assert out["execution"].logs == "RAW_LOG"


def test_fix_syncs_verification_failure_when_no_residual_text():
    """verification_passed=False 且无残余文字时，报错快照写成固定标识串。"""
    models = FakeModels(
        deepseek=[
            FixReport(
                final_artifact="art_v2",
                changelog="改了但没通过校验",
                remaining_errors="",
                verification_passed=False,
            )
        ]
    )
    node = make_deepseek_fix_node(models.deepseek)
    out = node(
        {
            "plan": _plan(),
            "execution": ExecutionReport(artifact="v1", logs="RAW", errors=""),
            "revised_plan": RevisedPlan(feedback="f", patches=[], acceptance=["x"]),
            "iterations": 0,
        }
    )
    assert out["execution"].errors == "fix.verification_passed is False"


# ------------------------------------------------------------ 提示词透传约束


def test_refine_prompt_includes_previous_fix_section():
    """有上一轮修复时，复核提示词必须带上完整修复报告。"""
    models = FakeModels(gpt=[RevisedPlan(feedback="f", patches=[], acceptance=["x"])])
    node = make_gpt_refine_node(models.gpt)
    node(
        {
            "plan": _plan(),
            "execution": ExecutionReport(artifact="a", logs="L", errors="E"),
            "fix": FixReport(
                final_artifact="fa",
                changelog="CHANGELOG_MARKER",
                remaining_errors="RESIDUAL_MARKER",
                verification_passed=False,
            ),
            "iterations": 2,
        }
    )
    prompt = models.gpt.last_prompt()
    assert "CHANGELOG_MARKER" in prompt
    assert "RESIDUAL_MARKER" in prompt
    assert "上一轮修复状态" in prompt
    # 有报错时必须出现"不得返回空 patches"的硬性约束
    assert "不得返回空 patches" in prompt


def test_refine_prompt_marks_clean_state_when_no_errors():
    """无报错时提示词应给出明确的"当前无报错"状态行。"""
    models = FakeModels(gpt=[RevisedPlan(feedback="f", patches=[], acceptance=["x"])])
    node = make_gpt_refine_node(models.gpt)
    node(
        {
            "plan": _plan(),
            "execution": ExecutionReport(artifact="a", logs="L", errors=""),
            "iterations": 0,
        }
    )
    assert "当前无报错且校验通过" in models.gpt.last_prompt()


# -------------------------------------------------------------- 规划双模式


def test_gemini_plan_partial_mode_reuses_approach_and_bumps_version():
    """局部微调应保留原 approach，并把 version 递增、写入 revision_notes。"""
    revised_plan = _plan(version=99)
    revised_plan.revision_notes = "仅调整 S1"
    models = FakeModels(gemini=[revised_plan])
    node = make_gemini_plan_node(models.gemini)

    out = node(
        {
            "messages": [type("M", (), {"content": "原始需求"})()],
            "plan": _plan(version=1),
            "review": Review(
                approved=False,
                revision_scope="partial",
                issues=[],
                summary="需要微调",
            ),
            "human_comment": "补充锁超时处理",
            "plan_mode": "partial",
            "plan_iterations": 1,
        }
    )

    assert out["plan"].version == 2  # 由节点强制覆盖为 prev+1
    assert out["plan_iterations"] == 2
    prompt = models.gemini.last_prompt()
    assert "局部微调模式" in prompt
    assert "补充锁超时处理" in prompt


def test_gemini_plan_full_mode_asks_for_rebuild():
    """方向重构模式下提示词应要求推翻原路径。"""
    models = FakeModels(gemini=[_plan()])
    node = make_gemini_plan_node(models.gemini)
    node(
        {
            "messages": [type("M", (), {"content": "原始需求"})()],
            "plan": _plan(version=2),
            "review": Review(approved=False, revision_scope="full", issues=[], summary="方向错"),
            "human_comment": "改走消息队列",
            "plan_mode": "full",
            "plan_iterations": 2,
        }
    )
    prompt = models.gemini.last_prompt()
    assert "方向重构模式" in prompt
    assert "推翻原路径" in prompt


# ---------------------------------------------------------------- 审批路由


def test_route_after_approval_executes_on_approve():
    router = make_route_after_approval(max_plan_iterations=3)
    assert router({"human_action": "approve", "plan_iterations": 1}) == "execute"


def test_route_after_approval_routes_partial_and_full():
    router = make_route_after_approval(max_plan_iterations=3)
    assert router({"human_action": "revise_partial", "plan_iterations": 1}) == "revise_partial"
    assert router({"human_action": "replan_full", "plan_iterations": 1}) == "replan_full"


def test_route_after_approval_escalates_to_budget_interrupt_when_exhausted():
    """规划次数耗尽时人工要求重构不再静默放行，而是进"规划预算耗尽"断点。

    旧行为是 ``return "execute"``——用户的 revise_partial / replan_full 被悄悄
    改写成"直接照当前计划执行"，审批意见等于被吞掉。现在改为挂到一个显式的
    决策断点，让人明确选「按现状执行 / 追加预算重规划 / 终止」。
    """
    router = make_route_after_approval(max_plan_iterations=3)
    assert router({"human_action": "replan_full", "plan_iterations": 3}) == "plan_exhausted"
    assert router({"human_action": "revise_partial", "plan_iterations": 3}) == "plan_exhausted"
    # 人工显式追加了预算时，仍应放行到规划节点，不再次进断点。
    assert (
        router({"human_action": "revise_partial", "plan_iterations": 3, "extra_plan_budget": 1})
        == "revise_partial"
    )


def test_route_after_approval_approve_still_executes_when_exhausted():
    """预算耗尽不影响 approve：人工明确放行时照旧执行。"""
    router = make_route_after_approval(max_plan_iterations=3)
    assert router({"human_action": "approve", "plan_iterations": 3}) == "execute"


# ------------------------------------------------------------ 执行节点透传


def test_execute_node_passes_human_comment_to_model():
    """人工审批备注必须透传到执行提示词里。"""
    models = FakeModels(
        deepseek=[ExecutionReport(artifact="a", logs="L", errors="")]
    )
    node = make_deepseek_execute_node(models.deepseek)
    node(
        {
            "plan": _plan(),
            "human_comment": "注意幂等键必须用订单号",
        }
    )
    assert "注意幂等键必须用订单号" in models.deepseek.last_prompt()
