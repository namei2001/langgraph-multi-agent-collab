"""归因分流路由：执行后复核按问题归因决定"该改谁"。

覆盖三类归因去向与三道防死循环闸门：

- EXECUTION_ERROR → deepseek_fix（执行层返工）
- 连续执行层返工超限 → 升级 gemini_plan 重新审视方案
- PLAN_DEFECT → 直接打回 gemini_plan
- AMBIGUOUS_INPUT → 人工挂起（human_escalation interrupt）
- 全局复核轮次上限、上下文瘦身

路由测试分两层：纯路由函数直接断言返回值（快、精确），图级用例验证真实
LangGraph 运行时下的分流与 interrupt 载荷（证明边接对了）。
"""

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from unittest.mock import patch

import graph as graph_module
from fakes import FakeModels
from graph import (
    ATTRIBUTION_ERROR_TYPES,
    ATTRIBUTION_ROUTES,
    build_graph,
    human_approval_node,
    make_gemini_plan_node,
    make_gpt_refine_node,
    make_human_escalation_node,
    make_route_after_refine,
    route_after_escalation,
    route_after_plan,
    _clip,
    _failure_digest,
    _get_current_errors,
    _normalize_escalation,
    _resolve_attribution,
)
from schemas import ExecutionReport, FixReport, Patch, Plan, PlanStep, RevisedPlan, Review


CFG = {"configurable": {"thread_id": "attr-t"}}


def mock_interrupt(resume_values):
    """把 ``graph.interrupt`` 换成按序返回脚本值的替身。

    节点函数在模块全局上查找 ``interrupt``，所以必须打在 ``graph`` 模块上，
    而不是打在 ``langgraph.types`` 上。
    """
    return patch.object(graph_module, "interrupt", side_effect=lambda _payload: next(resume_values))


def _plan(version: int = 1) -> Plan:
    return Plan(
        version=version,
        goal="实现高并发订单扣减",
        approach="分布式锁 + 幂等表",
        steps=[PlanStep(step_id="S1", step="实现扣减", detail="加锁与幂等")],
        acceptance=["无超卖"],
        risks=[],
    )


def _review(scope: str = "none", approved: bool = True) -> Review:
    return Review(approved=approved, revision_scope=scope, issues=[], summary="审核")


def _fail(error_type: str, route_to: str, patches=None, reason="核心问题") -> RevisedPlan:
    return RevisedPlan(
        feedback="未达标",
        patches=patches if patches is not None else [Patch(target="S1", action="补 try/except")],
        acceptance=["通过"],
        status="FAIL",
        route_to=route_to,
        error_type=error_type,
        reason=reason,
        actionable_feedback="按指令修改",
    )


def _pass(reason: str = "") -> RevisedPlan:
    return RevisedPlan(
        feedback="达标",
        patches=[],
        acceptance=["通过"],
        status="PASS",
        route_to="NONE",
        error_type="NONE",
        reason=reason,
    )


def _state(revised, errors="E1", iterations=1, **extra):
    state = {
        "execution": ExecutionReport(artifact="ART", logs="LOG", errors=errors),
        "revised_plan": revised,
        "iterations": iterations,
        "extra_retries": 0,
        "force_stop": False,
    }
    state.update(extra)
    return state


# ---------------------------------------------------------------- 常量契约


def test_attribution_enums_match_schema_literals():
    """graph 侧的路由/归因常量必须与 Schema 的 Literal 取值保持一致。"""
    fields = RevisedPlan.model_fields
    assert tuple(fields["route_to"].annotation.__args__) == ATTRIBUTION_ROUTES
    assert tuple(fields["error_type"].annotation.__args__) == ATTRIBUTION_ERROR_TYPES


# ---------------------------------------------------------------- 归因解析


def test_resolve_attribution_returns_none_for_legacy_output():
    """只填 feedback/patches/acceptance 的旧式输出 → 无归因，走旧逻辑。"""
    legacy = RevisedPlan(feedback="继续修", patches=[], acceptance=["x"])
    assert _resolve_attribution(legacy, "E1") is None


def test_resolve_attribution_infers_route_from_error_type():
    """只给 error_type、route_to 留默认 NONE 时，按归因表补齐去向。"""
    revised = RevisedPlan(
        feedback="f", patches=[], acceptance=["a"], status="FAIL", error_type="PLAN_DEFECT"
    )
    resolved = _resolve_attribution(revised, "E1")
    assert resolved["error_type"] == "PLAN_DEFECT"
    assert resolved["route_to"] == "GEMINI"


def test_resolve_attribution_vetoes_pass_when_errors_remain():
    """模型判 PASS 但客观报错仍非空时，必须改判 FAIL 并留下说明。"""
    resolved = _resolve_attribution(_pass(reason="认为已完成"), "TimeoutError: 仍超时")
    assert resolved["status"] == "FAIL"
    assert resolved["notes"]


# ---------------------------------------------------------------- 纯路由断言


def test_execution_error_routes_to_fix():
    """EXECUTION_ERROR / route_to=DEEPSEEK → 执行层返工（deepseek_fix）。"""
    router = make_route_after_refine(max_iterations=3)
    assert router(_state(_fail("EXECUTION_ERROR", "DEEPSEEK"))) == "fix"


def test_plan_defect_routes_to_replan_immediately():
    """PLAN_DEFECT → 立刻打回 gemini_plan，不再让执行层空转。"""
    router = make_route_after_refine(max_iterations=3)
    assert router(_state(_fail("PLAN_DEFECT", "GEMINI"))) == "replan"


def test_ambiguous_input_routes_to_human():
    """AMBIGUOUS_INPUT → 人工挂起。"""
    router = make_route_after_refine(max_iterations=3)
    assert router(_state(_fail("AMBIGUOUS_INPUT", "HUMAN"))) == "human"


def test_consecutive_execution_errors_escalate_to_replan():
    """连续执行层返工达到局部上限 → 升级重规划（默认上限 2）。"""
    router = make_route_after_refine(max_iterations=99, max_local_retries=2)
    revised = _fail("EXECUTION_ERROR", "DEEPSEEK")
    # 第 1 次：还没到上限，继续修
    assert router(_state(revised, consecutive_execution_errors=1)) == "fix"
    # 第 2 次：连续两次未通过，说明不是执行细节问题
    assert router(_state(revised, consecutive_execution_errors=2)) == "replan"


def test_local_escalation_can_be_disabled():
    """max_local_retries=0 关闭升级，只靠修复预算兜底。"""
    router = make_route_after_refine(max_iterations=99, max_local_retries=0)
    state = _state(_fail("EXECUTION_ERROR", "DEEPSEEK"), consecutive_execution_errors=9)
    assert router(state) == "fix"


def test_local_retries_respect_fix_budget():
    """未触发升级时，仍受 max_iterations 修复预算约束。"""
    router = make_route_after_refine(max_iterations=2, max_local_retries=0)
    state = _state(_fail("EXECUTION_ERROR", "DEEPSEEK"), iterations=2)
    assert router(state) == "exhausted"


def test_global_round_cap_wins_over_every_route():
    """全局复核轮次上限是最后一道闸门，任何归因分支都不得突破。"""
    router = make_route_after_refine(max_iterations=99, max_local_retries=0, max_total_rounds=3)
    for revised in (
        _fail("EXECUTION_ERROR", "DEEPSEEK"),
        _fail("PLAN_DEFECT", "GEMINI"),
        _fail("AMBIGUOUS_INPUT", "HUMAN"),
    ):
        assert router(_state(revised, review_rounds=3)) == "exhausted"


def test_pass_with_residual_errors_cannot_shortcut_round_cap():
    """模型每轮都判 PASS 但客观未收敛时，轮次闸门必须仍然生效。

    回归用例：若把"PASS 但未收敛 → fix"排在轮次闸门之前，这条分支会绕过
    闸门无限续命，流程永不结束。
    """
    router = make_route_after_refine(max_iterations=99, max_local_retries=0, max_total_rounds=4)
    # 带上 reason 才算显式归因，否则会走旧式的双条件兜底
    state = _state(_pass(reason="模型自称已完成"), review_rounds=4)  # errors 非空 → 未收敛
    assert router(state) == "exhausted"


def test_pass_with_clean_state_is_done_despite_round_count():
    """真正达标时轮次再高也该收尾：收尾判定优先于轮次闸门。"""
    router = make_route_after_refine(max_iterations=3, max_total_rounds=2)
    explicit = _pass(reason="全部验收通过")
    assert router(_state(explicit, errors="", review_rounds=9)) == "done"


def test_legacy_output_keeps_old_three_way_behaviour():
    """无归因字段时行为与改造前完全一致（done / fix / exhausted）。"""
    router = make_route_after_refine(max_iterations=2)
    legacy = RevisedPlan(feedback="继续", patches=[], acceptance=["x"])
    assert router(_state(legacy, errors="", iterations=0)) == "done"
    assert router(_state(legacy, errors="E", iterations=1)) == "fix"
    assert router(_state(legacy, errors="E", iterations=2)) == "exhausted"


# ---------------------------------------------------------------- 人工挂起归一


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("replan", "replan"),
        ("retry", "retry"),
        ("stop", "stop"),
        ({"action": "stop"}, "stop"),
        ({"action": "RETRY"}, "retry"),
        # 未知词默认 replan：缺前提时默认 retry 必然再失败，默认 stop 等于放弃
        ("随便写点什么", "replan"),
        ("", "replan"),
        ("approved", "replan"),
        ("rejected", "stop"),
    ],
)
def test_normalize_escalation(raw, expected):
    assert _normalize_escalation(raw, None) == expected


def test_route_after_escalation_prefers_force_stop():
    assert route_after_escalation({"escalation_action": "replan"}) == "replan"
    assert route_after_escalation({"escalation_action": "retry"}) == "retry"
    assert route_after_escalation({"escalation_action": "retry", "force_stop": True}) == "stop"


def test_route_after_plan_skips_review_only_for_attribution():
    """归因打回的计划自动返工，不打断人工；其余来源仍走审核+审批。"""
    assert route_after_plan({"plan_origin": "attribution"}) == "execute"
    assert route_after_plan({"plan_origin": "user_revise"}) == "review"
    assert route_after_plan({}) == "review"


# ---------------------------------------------------------------- 上下文瘦身


def test_clip_keeps_head_and_tail():
    """裁剪保留头尾：报错栈开头是异常类型、结尾是触发位置。"""
    text = "HEAD" + "x" * 500 + "TAIL"
    clipped = _clip(text, 100)
    assert clipped.startswith("HEAD")
    assert clipped.endswith("TAIL")
    assert "中间省略" in clipped
    assert len(clipped) < len(text)


def test_clip_passthrough_when_short_or_disabled():
    assert _clip("short", 100) == "short"
    assert _clip("short", 0) == "short"


def test_failure_digest_carries_only_latest_failure():
    """失败摘要只带归因原因/指令/待修目标/最新报错，不灌历史废稿。"""
    state = {
        "execution": ExecutionReport(artifact="A", logs="LOG", errors="OLD_STALE_ERROR"),
        "revised_plan": _fail("EXECUTION_ERROR", "DEEPSEEK", reason="漏了异常处理"),
        "fix": FixReport(
            final_artifact="A2",
            changelog="改了 A",
            remaining_errors="NEWEST_ERROR",
            verification_passed=False,
        ),
    }
    digest = _failure_digest(state, 1200)
    assert "漏了异常处理" in digest
    assert "按指令修改" in digest
    assert "NEWEST_ERROR" in digest
    # 已被 fix 覆盖的旧报错不再回灌
    assert "OLD_STALE_ERROR" not in digest


def test_failure_digest_is_clipped_to_budget():
    """超长报错被压到预算内，避免提示词随轮次线性膨胀。"""
    state = {
        "execution": ExecutionReport(artifact="A", logs="L", errors="E" * 5000),
        "revised_plan": _fail("EXECUTION_ERROR", "DEEPSEEK"),
    }
    digest = _failure_digest(state, 200)
    assert "中间省略" in digest
    assert len(digest) < 400


def test_gpt_refine_counts_rounds_and_consecutive_failures():
    """复核节点推进累计轮次与连续执行层失败计数，并清零其它归因。"""
    models = FakeModels(
        gpt={
            RevisedPlan: [
                _fail("EXECUTION_ERROR", "DEEPSEEK"),
                _fail("EXECUTION_ERROR", "DEEPSEEK"),
                _fail("PLAN_DEFECT", "GEMINI"),
            ]
        }
    )
    node = make_gpt_refine_node(models.gpt)
    state = {"plan": _plan(), "execution": ExecutionReport(artifact="A", logs="L", errors="E")}

    out1 = node(state)
    assert out1["review_rounds"] == 1
    assert out1["consecutive_execution_errors"] == 1

    state["revised_plan"] = out1["revised_plan"]
    state["review_rounds"] = out1["review_rounds"]
    state["consecutive_execution_errors"] = out1["consecutive_execution_errors"]
    out2 = node(state)
    assert out2["review_rounds"] == 2
    assert out2["consecutive_execution_errors"] == 2

    state["revised_plan"] = out2["revised_plan"]
    state["review_rounds"] = out2["review_rounds"]
    state["consecutive_execution_errors"] = out2["consecutive_execution_errors"]
    out3 = node(state)
    # 换方向（PLAN_DEFECT）是新一轮，不该被上一轮的连续计数拖去升级
    assert out3["review_rounds"] == 3
    assert out3["consecutive_execution_errors"] == 0


def test_gpt_refine_prompt_embeds_attribution_rules():
    """归因铁律必须钉在代码发出的提示词里，而非只靠可替换的 config system。"""
    models = FakeModels(gpt={RevisedPlan: [_pass()]})
    node = make_gpt_refine_node(models.gpt)
    node(
        {
            "plan": _plan(),
            "execution": ExecutionReport(artifact="A", logs="L", errors=""),
        }
    )
    prompt = models.gpt.last_prompt()
    assert "【审核输出规范】" in prompt
    assert "【归因铁律】" in prompt
    for field in ("route_to", "error_type", "actionable_feedback", "reason"):
        assert field in prompt
    for error_type in ("EXECUTION_ERROR", "PLAN_DEFECT", "AMBIGUOUS_INPUT"):
        assert error_type in prompt


def test_attribution_plan_prompt_is_slimmed():
    """打回规划时只给原始需求 + 最新 plan + 最近一次失败，且清掉人工动作残留。"""
    models = FakeModels(gemini=[_plan(version=2)])
    node = make_gemini_plan_node(models.gemini)
    state = {
        "messages": [type("M", (), {"content": "原始需求文本"})()],
        "plan": _plan(version=1),
        "plan_origin": "attribution",
        "revised_plan": _fail("PLAN_DEFECT", "GEMINI", reason="方案前提不成立"),
        "execution": ExecutionReport(artifact="A", logs="L", errors=""),
        "human_action": "approve",
        "human_approved": True,
        "human_comment": "上一轮人工意见",
    }
    out = node(state)
    prompt = models.gemini.last_prompt()
    assert "【原始需求】" in prompt
    assert "【最新一版计划（待修订）】" in prompt
    assert "【最近一次失败反馈】" in prompt
    assert "方案前提不成立" in prompt
    assert out["plan"].version == 2
    # 归因回环是自动返工，不是人工放行：陈旧标记必须清掉
    assert out["plan_origin"] == "attribution"
    assert out["human_action"] == ""
    assert out["human_approved"] is False
    assert out["human_comment"] == ""


# ---------------------------------------------------------------- 图级端到端


async def test_graph_execution_error_goes_to_deepseek_fix():
    """图级：EXECUTION_ERROR 经 deepseek_fix 修好后收尾。"""
    models = FakeModels(
        gemini=[_plan()],
        gpt={
            Review: [_review("none")],
            RevisedPlan: [
                _fail("EXECUTION_ERROR", "DEEPSEEK"),
                _pass(),
            ],
        },
        deepseek={
            ExecutionReport: [ExecutionReport(artifact="ART_V1", logs="LOG", errors="E1")],
            FixReport: [
                FixReport(
                    final_artifact="ART_V2",
                    changelog="补了异常处理",
                    remaining_errors="",
                    verification_passed=True,
                )
            ],
        },
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)
    final = await graph.ainvoke(Command(resume={"action": "approve"}), CFG)

    assert "__interrupt__" not in final
    assert final["iterations"] == 1
    assert final["execution"].artifact == "ART_V2"
    assert models.deepseek.calls_for(FixReport)


async def test_graph_consecutive_execution_errors_escalate_to_planner():
    """图级：连续三轮执行层返工仍未通过 → 自动升级到 gemini_plan 重规划。

    ``max_local_retries`` 的口径是"容忍几次连续执行层失败"：默认 3 表示前两轮
    继续在实现层修（正常的两步修复不该被升级打断），第三轮仍失败才抬到规划层。
    这里刻意走满三轮，钉住"不要过早打回 gemini_plan"这条边界。
    """
    models = FakeModels(
        gemini=[_plan(), _plan(version=2)],
        gpt={
            Review: [_review("none")],
            RevisedPlan: [
                _fail("EXECUTION_ERROR", "DEEPSEEK"),
                _fail("EXECUTION_ERROR", "DEEPSEEK"),
                _fail("EXECUTION_ERROR", "DEEPSEEK"),
                _pass(reason="重规划后达标"),
            ],
        },
        deepseek={
            ExecutionReport: [
                ExecutionReport(artifact="A1", logs="LOG", errors="E1"),
                ExecutionReport(artifact="A2", logs="LOG2", errors=""),
            ],
            FixReport: [
                FixReport(final_artifact="A1F", changelog="c", remaining_errors="E2", verification_passed=False),
                FixReport(final_artifact="A1F2", changelog="c2", remaining_errors="E2", verification_passed=False),
            ],
        },
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)
    final = await graph.ainvoke(Command(resume={"action": "approve"}), CFG)

    snapshot = await graph.aget_state(CFG)
    # 第三次连续失败后自动打回规划节点：plan 升到 v2，来源标记为归因修订
    assert snapshot.values["plan"].version == 2
    assert models.gemini.call_count == 2
    # 前两轮确实留在了实现层返工，第三轮才升级
    assert len(models.deepseek.calls_for(FixReport)) == 2
    # 归因打回是自动返工，不打断人工；最后一轮收尾
    assert "__interrupt__" not in final
    assert final["execution"].errors == ""


async def test_graph_plan_defect_returns_to_planner_without_human_gate():
    """图级：PLAN_DEFECT 打回 gemini_plan，且不再次触发人工审批。"""
    models = FakeModels(
        gemini=[_plan(), _plan(version=2)],
        gpt={
            Review: [_review("none")],
            RevisedPlan: [_fail("PLAN_DEFECT", "GEMINI"), _pass(reason="新方案达标")],
        },
        deepseek={
            ExecutionReport: [
                ExecutionReport(artifact="A1", logs="LOG", errors=""),
                ExecutionReport(artifact="A2", logs="LOG2", errors=""),
            ],
        },
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)
    final = await graph.ainvoke(Command(resume={"action": "approve"}), CFG)

    # 关键：整个归因回环没有第二次审批中断
    assert "__interrupt__" not in final
    assert final["plan"].version == 2
    # gpt_review 只跑了首轮那一次（归因打回的计划跳过审核与审批）
    assert len(models.gpt.calls_for(Review)) == 1


async def test_graph_ambiguous_input_suspends_for_human_replan():
    """图级：AMBIGUOUS_INPUT 触发人工挂起；选 replan 后回到规划并重新走人工审批。"""
    models = FakeModels(
        gemini=[_plan(), _plan(version=2)],
        gpt={
            Review: [_review("none"), _review("none")],
            RevisedPlan: [_fail("AMBIGUOUS_INPUT", "HUMAN"), _pass(reason="补充前提后达标")],
        },
        deepseek={
            ExecutionReport: [
                ExecutionReport(artifact="A1", logs="LOG", errors=""),
                ExecutionReport(artifact="A2", logs="LOG2", errors=""),
            ],
        },
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)

    suspended = await graph.ainvoke(Command(resume={"action": "approve"}), CFG)
    assert "__interrupt__" in suspended
    payload = suspended["__interrupt__"][0].value
    assert payload["stage"] == "human_escalation"
    assert payload["error_type"] == "AMBIGUOUS_INPUT"
    assert payload["reason"]
    snapshot = await graph.aget_state(CFG)
    assert snapshot.next == ("human_escalation",)

    # 人工选择重规划：回到 gemini_plan，但人工参与过的计划仍要审核与审批
    replanned = await graph.ainvoke(Command(resume={"action": "replan"}), CFG)
    assert "__interrupt__" in replanned
    assert replanned["__interrupt__"][0].value["stage"] == "human_approval"
    snapshot = await graph.aget_state(CFG)
    assert snapshot.values["plan"].version == 2
    # 人工参与过的计划来源是 user_revise；attribution 只用于自动返工
    assert snapshot.values["plan_origin"] == "user_revise"

    final = await graph.ainvoke(Command(resume={"action": "approve"}), CFG)
    assert "__interrupt__" not in final
    assert final["execution"].artifact == "A2"


async def test_graph_ambiguous_input_stop_ends_flow():
    """图级：人工挂起选 stop 直接终止，不再调模型。"""
    models = FakeModels(
        gemini=[_plan()],
        gpt={Review: [_review("none")], RevisedPlan: [_fail("AMBIGUOUS_INPUT", "HUMAN")]},
        deepseek={ExecutionReport: [ExecutionReport(artifact="A1", logs="LOG", errors="")]},
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)
    suspended = await graph.ainvoke(Command(resume={"action": "approve"}), CFG)
    assert suspended["__interrupt__"][0].value["stage"] == "human_escalation"

    final = await graph.ainvoke(Command(resume={"action": "stop"}), CFG)
    assert final["force_stop"] is True
    assert "__interrupt__" not in final


async def test_graph_global_round_cap_hands_over_to_human():
    """图级：全局轮次上限用尽 → 衔接既有二次中断，不无限回环。"""
    cfg = {"workflow": {"max_iterations": 99, "max_local_retries": 0, "max_total_rounds": 2}}
    models = FakeModels(
        gemini=[_plan()],
        gpt={
            Review: [_review("none")],
            RevisedPlan: [_fail("EXECUTION_ERROR", "DEEPSEEK")],
        },
        deepseek={
            ExecutionReport: [ExecutionReport(artifact="A1", logs="LOG", errors="E1")],
            FixReport: [
                FixReport(final_artifact="A2", changelog="c", remaining_errors="E2", verification_passed=False)
            ],
        },
        # 每轮都判执行层失败：靠全局轮次闸门收口，而不是靠模型自己收敛
        gpt_defaults={RevisedPlan: _fail("EXECUTION_ERROR", "DEEPSEEK")},
        deepseek_defaults={
            ExecutionReport: ExecutionReport(artifact="AX", logs="L", errors="E"),
            FixReport: FixReport(
                final_artifact="AX", changelog="c", remaining_errors="E", verification_passed=False
            ),
        },
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver(), cfg=cfg)
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)

    result = await graph.ainvoke(Command(resume={"action": "approve"}), CFG)
    assert "__interrupt__" in result
    payload = result["__interrupt__"][0].value
    # 衔接的是既有的超限中断，而不是新造一个
    assert payload["stage"] == "gpt_refine"

    final = await graph.ainvoke(Command(resume={"action": "stop"}), CFG)
    assert final["force_stop"] is True


def test_build_graph_reads_new_workflow_limits(tmp_path):
    """build_graph 必须从 config.yaml 的 workflow 段读到新增的三个上限。"""
    from graph import load_config

    cfg = load_config()
    workflow = cfg["workflow"]
    assert workflow["max_local_retries"] == 3
    assert workflow["max_total_rounds"] == 12
    assert workflow["max_feedback_chars"] == 3000

    # 传自定义 cfg 时以传入值为准
    custom = {"workflow": {"max_local_retries": 5, "max_total_rounds": 20, "max_feedback_chars": 300}}
    graph = build_graph(*FakeModels().as_tuple(), cfg=custom)
    assert graph is not None


# ---------------------------------------------------------------- 人工指定返工尺度


def test_escalation_replan_honours_explicit_plan_mode():
    """人工挂起后选 replan：显式要求 full 才方向重构，缺省走局部修订。"""
    node = make_human_escalation_node()

    resumed = iter(
        [
            {"action": "replan", "plan_mode": "full", "comment": "技术路径不行"},
            {"action": "replan"},
        ]
    )

    with mock_interrupt(resumed):
        out_full = node({"plan": _plan(), "revised_plan": _fail("AMBIGUOUS_INPUT", "HUMAN")})
        out_default = node({"plan": _plan(), "revised_plan": _fail("AMBIGUOUS_INPUT", "HUMAN")})

    assert out_full["plan_mode"] == "full"
    assert out_full["plan_origin"] == "user_revise"
    assert out_full["human_comment"] == "技术路径不行"
    # 缺省不推翻方向：缺前提时的最小改动是补前提，不是重做方案
    assert out_default["plan_mode"] == "partial"


def test_approval_node_honours_explicit_plan_mode():
    """人工审批时也接受显式返工尺度，不被动作默认值覆盖。"""
    node = human_approval_node
    resumed = iter([{"action": "revise_partial", "plan_mode": "full"}])

    with mock_interrupt(resumed):
        out = node({"plan": _plan(), "review": _review("partial", approved=False)})

    assert out["human_action"] == "revise_partial"
    assert out["plan_mode"] == "full"


# ------------------------------------------------------- 归因偏差边界（两类误判）


def test_plan_defect_signal_survives_when_model_omits_route():
    """偏差防护①：方案层缺口不能被当成执行层问题留在 deepseek_fix 空转。

    模型只填了 error_type=PLAN_DEFECT、route_to 忘了填时，路由必须按归因类型
    补齐成 GEMINI 而不是默认留在执行层——否则 deepseek_fix 会反复改代码，
    永远改不到方案层的根因。
    """
    revised = RevisedPlan(
        feedback="路径不可行",
        patches=[Patch(target="S1", action="继续微调")],
        acceptance=["x"],
        status="FAIL",
        error_type="PLAN_DEFECT",
        # route_to 刻意留空
        reason="接口契约要求同步写，方案选的是异步消息队列",
    )
    parsed = _resolve_attribution(revised, "E1")
    assert parsed["route_to"] == "GEMINI"
    assert parsed["error_type"] == "PLAN_DEFECT"

    router = make_route_after_refine(max_iterations=3)
    assert router(_state(revised)) == "replan"


def test_local_implementation_defect_stays_in_fix_until_threshold():
    """偏差防护②：局部实现偏差不能过早打回 gemini_plan。

    默认 max_local_retries=3 的口径是"容忍几次连续执行层失败"，所以第 1、2 次
    连续失败仍应留在 deepseek_fix（正常的两步修复不该被打断），第 3 次才升级。
    """
    router = make_route_after_refine(max_iterations=99, max_local_retries=3)
    revised = _fail("EXECUTION_ERROR", "DEEPSEEK")

    for consecutive in (1, 2):
        state = _state(revised, consecutive_execution_errors=consecutive)
        assert router(state) == "fix", f"第 {consecutive} 次连续失败不该升级"
    assert router(_state(revised, consecutive_execution_errors=3)) == "replan"


def test_execution_error_without_escalation_never_reaches_planner():
    """偏差防护②补充：关闭升级时，执行层问题永远打到执行层，不会误伤规划层。"""
    router = make_route_after_refine(max_iterations=99, max_local_retries=0)
    revised = _fail("EXECUTION_ERROR", "DEEPSEEK")
    for consecutive in (1, 5, 20):
        state = _state(revised, consecutive_execution_errors=consecutive)
        assert router(state) == "fix"


def test_gemini_route_respects_plan_budget():
    """PLAN_DEFECT 也受规划预算约束：预算耗尽后继续打回只是换措辞。"""
    revised = _fail("PLAN_DEFECT", "GEMINI")

    router = make_route_after_refine(max_iterations=99, max_plan_iterations=3)
    assert router(_state(revised, plan_iterations=2)) == "replan"
    # 已达规划预算 → 交给既有超限中断，而不是让规划层原地重复
    assert router(_state(revised, plan_iterations=3)) == "exhausted"


def test_escalation_respects_plan_budget_too():
    """连续执行层失败要升级时，同样受规划预算约束。"""
    revised = _fail("EXECUTION_ERROR", "DEEPSEEK")
    router = make_route_after_refine(
        max_iterations=99, max_local_retries=3, max_plan_iterations=2
    )
    assert (
        router(_state(revised, consecutive_execution_errors=3, plan_iterations=1))
        == "replan"
    )
    assert (
        router(_state(revised, consecutive_execution_errors=3, plan_iterations=2))
        == "exhausted"
    )


def test_plan_budget_gate_can_be_disabled():
    """max_plan_iterations=0 表示不限规划轮次，升级路径不被误拦。"""
    revised = _fail("PLAN_DEFECT", "GEMINI")
    router = make_route_after_refine(max_iterations=99, max_plan_iterations=0)
    assert router(_state(revised, plan_iterations=99)) == "replan"


def test_failure_digest_carries_error_type_for_planner():
    """上下文瘦身必须保留 error_type：规划层要靠它区分"怀疑方案"与"已确认方案有错"。"""
    state = {
        "execution": ExecutionReport(artifact="A", logs="LOG", errors="E1"),
        "revised_plan": _fail("EXECUTION_ERROR", "DEEPSEEK", reason="同一处反复修不好"),
        "consecutive_execution_errors": 3,
    }
    digest = _failure_digest(state, 1200)
    assert "归因类型：EXECUTION_ERROR" in digest
    assert "已连续 3 轮判为执行层问题" in digest
    # 关键线索都要在，避免升级到规划层时丢报错
    assert "同一处反复修不好" in digest
    assert "按指令修改" in digest
    assert "E1" in digest


def test_failure_digest_omits_error_type_when_none():
    """没有归因时不要凭空补一行"归因类型"，避免旧式输出被污染。"""
    state = {
        "execution": ExecutionReport(artifact="A", logs="LOG", errors="E1"),
        "revised_plan": RevisedPlan(feedback="继续", patches=[], acceptance=["x"]),
    }
    assert "归因类型" not in _failure_digest(state, 1200)


def test_attribution_rules_state_the_boundary_test():
    """铁律里必须有"是否需要改接口/模块拆分/数据结构"这条可执行的边界裁决。"""
    rules = graph_module.ATTRIBUTION_RULES
    assert "是否需要改动接口签名、模块拆分或数据结构" in rules
    # actionable_feedback 要按目标节点区分写什么
    assert "判 DEEPSEEK 时" in rules
    assert "判 GEMINI 时" in rules
    assert "判 HUMAN 时" in rules
    # 两条禁止性条款，分别防两个方向的误判
    assert "严禁把执行层问题打回 GEMINI" in rules
    assert "严禁把方案层缺陷留在执行层" in rules


def test_escalation_prompt_does_not_claim_plan_defect_for_execution_errors():
    """连续执行层失败被抬到规划层时，提示词不能谎称"执行完全符合方案"。"""
    models = FakeModels(gemini=[_plan(version=2)])
    node = make_gemini_plan_node(models.gemini)
    node(
        {
            "messages": [type("M", (), {"content": "原始需求"})()],
            "plan": _plan(version=1),
            "plan_origin": "attribution",
            "revised_plan": _fail("EXECUTION_ERROR", "DEEPSEEK", reason="同一处反复修不好"),
            "consecutive_execution_errors": 3,
            "execution": ExecutionReport(artifact="A", logs="L", errors="E1"),
        }
    )
    prompt = models.gemini.last_prompt()
    assert "同一处实现已连续多轮返工仍未通过" in prompt
    # 这条路径下执行并不符合方案，不能说"上一轮执行基本符合方案"
    assert "上一轮执行基本符合方案" not in prompt
    # error_type 必须透传，规划层才知道这轮是"怀疑方案"
    assert "EXECUTION_ERROR" in prompt


def test_refine_system_prompt_carries_attribution_guidance():
    """config.yaml 的 gpt_refine system 也要写上归因要点（双保险）。"""
    from graph import load_config

    system = load_config()["prompts"]["gpt_refine"]["system"]
    assert "归因要点" in system
    assert "接口签名" in system and "数据结构" in system
    assert "EXECUTION_ERROR" in system and "PLAN_DEFECT" in system
