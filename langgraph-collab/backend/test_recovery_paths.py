"""人工卡点保护、超限断点动作分支、审计留痕与推理预算兜底。

这几条都是实测里"人工意见被静默吞掉"的现场还原，每条用例都钉住一类旧行为：

* ``plan_origin`` 改写曾经无条件覆盖 ``user_revise``：人工刚要求改计划，一次
  自动返工就把来源改成 attribution，之后的版本再也不会回到审批（thread
  ``task-001`` 的 v3/v4 就是这样绕过去的）。
* ``retry_exhausted_interrupt`` 曾经只认 ``retry_more``，其余动作一律
  ``force_stop``：人工明确写 "直接产出 v6 计划" 也被当成终止。
* 规划预算耗尽曾经静默 ``execute``：人工的 ``revise_partial`` 被翻译成"照旧跑"。
* ``human_comment`` 在归因修订模式下被清空且不留痕：跨版本有效的约束消失。

另外覆盖推理模型的 token 预算兜底：``finish_reason=length`` 且正文为空时，
错误信息必须点明"调大 max_tokens 或设 reasoning_effort"，否则线上只能看到
一个没有上下文的 502。
"""

from unittest.mock import patch

import pytest
from langgraph.types import Command
from langgraph.checkpoint.memory import InMemorySaver

import graph as graph_module
from fakes import FakeModels
from graph import (
    build_graph,
    make_gemini_plan_node,
    make_gpt_refine_node,
    make_plan_budget_interrupt_node,
    make_retry_exhausted_interrupt_node,
    make_route_after_approval,
    retry_exhausted_interrupt_node,
    route_after_exhausted,
    route_after_plan,
    route_after_plan_budget,
    _extra_body,
    _normalize_plan_budget,
)
from schemas import (
    ExecutionReport,
    FixReport,
    Plan,
    PlanStep,
    RevisedPlan,
    Review,
)
from structured import message_diagnostics


CFG = {"configurable": {"thread_id": "recover-t"}}


def _plan(version: int = 1) -> Plan:
    return Plan(
        version=version,
        goal="实现配额账本",
        approach="集中式 Ledger + 租约",
        steps=[PlanStep(step_id="S1", step="实现 reserve", detail="加锁与幂等")],
        acceptance=["不超卖"],
        risks=[],
    )


def _review(scope: str = "none", approved: bool = True) -> Review:
    return Review(approved=approved, revision_scope=scope, issues=[], summary="审核")


def _fail(error_type: str, route_to: str, reason: str = "核心问题") -> RevisedPlan:
    return RevisedPlan(
        feedback="模型分析",
        patches=[],
        acceptance=["x"],
        status="FAIL",
        route_to=route_to,
        error_type=error_type,
        reason=reason,
    )


def mock_interrupt(resume_values):
    """把 ``graph.interrupt`` 换成按序返回脚本值的替身。"""
    return patch.object(
        graph_module, "interrupt", side_effect=lambda _payload: next(resume_values)
    )


# ------------------------------------------------------- plan_origin 保护


def test_refine_keeps_user_revise_when_human_has_not_approved():
    """人工要求改计划但未放行时，复核失败不得把来源改回 attribution。

    这是 ``task-001`` 的现场：人工提了 6 条意见选 ``revise_partial``，一次自动
    返工把 ``plan_origin`` 改成 attribution，``route_after_plan`` 随即跳过审核与
    审批，v3/v4 两版计划再没回到过人工。
    """
    model = FakeModels(gpt={RevisedPlan: [_fail("EXECUTION_ERROR", "DEEPSEEK")]}).gpt
    node = make_gpt_refine_node(model)
    out = node(
        {
            "plan": _plan(),
            "execution": ExecutionReport(artifact="A", logs="L", errors="boom"),
            "plan_origin": "user_revise",
            "human_approved": False,
            "review_rounds": 0,
        }
    )
    assert out["plan_origin"] == "user_revise"
    # 保留来源的直接效果：下一版计划仍要走审核 + 审批。
    assert route_after_plan({"plan_origin": out["plan_origin"]}) == "review"


def test_refine_returns_to_attribution_after_human_approved():
    """人工已放行的计划，执行层返工属于自动循环，不该反复打断人工。"""
    model = FakeModels(gpt={RevisedPlan: [_fail("EXECUTION_ERROR", "DEEPSEEK")]}).gpt
    node = make_gpt_refine_node(model)
    out = node(
        {
            "plan": _plan(),
            "execution": ExecutionReport(artifact="A", logs="L", errors="boom"),
            "plan_origin": "user_revise",
            "human_approved": True,
            "review_rounds": 0,
        }
    )
    assert out["plan_origin"] == "attribution"
    assert route_after_plan({"plan_origin": out["plan_origin"]}) == "execute"


def test_refine_marks_attribution_for_unreviewed_plan():
    """首轮计划（initial）判失败照旧标记 attribution，这是原有行为。"""
    model = FakeModels(gpt={RevisedPlan: [_fail("EXECUTION_ERROR", "DEEPSEEK")]}).gpt
    node = make_gpt_refine_node(model)
    out = node(
        {
            "plan": _plan(),
            "execution": ExecutionReport(artifact="A", logs="L", errors="boom"),
            "plan_origin": "initial",
            "review_rounds": 0,
        }
    )
    assert out["plan_origin"] == "attribution"


# ------------------------------------------------- 规划预算耗尽的人工决策


def test_route_after_approval_budget_boundary_requires_extra_budget():
    """预算到点的判定：只有追加过预算才放行回规划。"""
    router = make_route_after_approval(max_plan_iterations=2)
    assert router({"human_action": "revise_partial", "plan_iterations": 1}) == "revise_partial"
    assert router({"human_action": "revise_partial", "plan_iterations": 2}) == "plan_exhausted"
    assert (
        router({"human_action": "revise_partial", "plan_iterations": 2, "extra_plan_budget": 1})
        == "revise_partial"
    )


def test_normalize_plan_budget_accepts_both_approval_spellings():
    """断点里的决策词要能吃下审批枚举里的同义词。"""
    assert _normalize_plan_budget("execute") == "execute"
    assert _normalize_plan_budget("approve") == "execute"
    assert _normalize_plan_budget("replan") == "replan"
    assert _normalize_plan_budget("revise_partial") == "replan"
    assert _normalize_plan_budget("stop") == "stop"
    assert _normalize_plan_budget("rejected") == "stop"
    # 认不出来的词不能静默执行，退回"再给一次规划机会"。
    assert _normalize_plan_budget("whatever") == "replan"
    assert _normalize_plan_budget(None) == "replan"


def test_plan_budget_node_execute_passes_current_plan():
    """选 execute：按当前计划放行，不追加预算。"""
    node = make_plan_budget_interrupt_node()
    with mock_interrupt(iter([{"action": "execute"}])):
        out = node({"plan": _plan(3), "plan_iterations": 3, "human_action": "replan_full"})
    assert out["human_action"] == "approve"
    assert out["human_approved"] is True
    assert "extra_plan_budget" not in out


def test_plan_budget_node_replan_adds_one_round_and_keeps_intent():
    """选 replan：追加一轮预算，并保留人工原本的修改意图。

    节点只返回增量字段，``human_action`` 不重写——它保持审批阶段就已经写下的
    值（``revise_partial``），由 LangGraph 的 state 合并保留下来。这里断言"没被
    覆盖"，而不是断言它出现在返回值里。
    """
    node = make_plan_budget_interrupt_node()
    with mock_interrupt(iter([{"action": "replan"}])):
        out = node(
            {
                "plan": _plan(3),
                "plan_iterations": 3,
                "human_action": "revise_partial",
                "extra_plan_budget": 1,
            }
        )
    assert out["extra_plan_budget"] == 2
    assert out["plan_origin"] == "user_revise"
    assert out["plan_mode"] == "partial"
    assert "human_action" not in out
    assert "force_stop" not in out


def test_plan_budget_node_stop_terminates():
    node = make_plan_budget_interrupt_node()
    with mock_interrupt(iter([{"action": "stop"}])):
        assert node({"plan": _plan(), "plan_iterations": 3})["force_stop"] is True


def test_route_after_plan_budget_maps_three_outcomes():
    assert route_after_plan_budget({"force_stop": True}) == "stop"
    assert route_after_plan_budget({"human_action": "approve"}) == "execute"
    assert route_after_plan_budget({"human_action": "revise_partial"}) == "replan"


# --------------------------------------------- 修复预算耗尽断点的动作分支


def test_retry_exhausted_revise_partial_returns_to_planner():
    """人工在超限断点要求改计划：必须回到规划层，而不是终止。

    旧实现只认 ``retry_more``，这里 ``revise_partial`` 会被判 ``force_stop``，
    人工"直接产出 v6"的要求等于没说过。
    """
    node = retry_exhausted_interrupt_node
    with mock_interrupt(
        iter([{"action": "revise_partial", "comment": "把 COMMITTED 改成永久占额"}])
    ):
        out = node(
            {
                "plan": _plan(5),
                "iterations": 3,
                "revised_plan": _fail("EXECUTION_ERROR", "DEEPSEEK"),
                "extra_plan_budget": 0,
            }
        )
    assert out["force_stop"] is False
    assert out["human_action"] == "revise_partial"
    assert out["plan_mode"] == "partial"
    assert out["plan_origin"] == "user_revise"
    # 追加规划预算，否则新计划一出又被闸门拦下。
    assert out["extra_plan_budget"] == 1
    assert "把 COMMITTED 改成永久占额" in out["human_comment"]
    assert "[修复预算耗尽断点]" in out["human_comment_audit"]
    assert route_after_exhausted(out) == "replan"


def test_retry_exhausted_replan_full_and_alias_both_work():
    """``replan_full`` 与 ``replan`` 都归一成方向重构。"""
    for raw in ("replan_full", "replan"):
        with mock_interrupt(iter([{"action": raw}])):
            out = retry_exhausted_interrupt_node(
                {"plan": _plan(), "iterations": 2, "extra_plan_budget": 0}
            )
        assert out["human_action"] == "replan_full"
        assert out["plan_mode"] == "full"
        assert out["force_stop"] is False


def test_retry_exhausted_retry_more_still_extends_fix_budget():
    """原有行为不能丢：``retry_more`` 追加修复轮次。"""
    with mock_interrupt(iter([{"action": "retry_more", "extra_retries": 2}])):
        out = retry_exhausted_interrupt_node(
            {"plan": _plan(), "iterations": 3, "extra_retries": 1}
        )
    assert out == {"extra_retries": 3}


def test_retry_more_clears_stale_preflight_tracking():
    """追加修复轮次时，上一版撞过的结构预检计数与快照要一起清掉。

    不清的话，下一轮再命中同一个结构错误码，停滞计数会接着旧链条往上加，
    把新一轮的第一次命中直接判成空转。
    """
    with mock_interrupt(iter([{"action": "retry_more", "extra_retries": 2}])):
        out = retry_exhausted_interrupt_node(
            {
                "plan": _plan(),
                "iterations": 3,
                "extra_retries": 1,
                "preflight_code": "flat_package",
                "preflight_stall": 2,
                "preflight_fail_streak": 3,
                "last_preflight_codes": ["flat_package"],
                "last_artifact_files": ["pkg/__init__.py"],
            }
        )
    assert out["extra_retries"] == 3
    assert out["preflight_code"] == ""
    assert out["preflight_stall"] == 0
    assert out["preflight_fail_streak"] == 0
    assert out["last_preflight_codes"] == []
    assert out["last_artifact_files"] == []


def test_retry_more_clean_state_does_not_write_extra_keys():
    """没有旧预检记录的干净路径，输出形状必须保持不变。"""
    with mock_interrupt(iter([{"action": "retry_more", "extra_retries": 1}])):
        out = retry_exhausted_interrupt_node({"plan": _plan(), "extra_retries": 0})
    assert out == {"extra_retries": 1}


def test_retry_more_reset_gives_same_preflight_code_a_fresh_round():
    """重置后的第一次同码命中只算一轮停滞，不该立刻升级人工。"""
    from preflight import CODE_FLAT_PACKAGE

    with mock_interrupt(iter([{"action": "retry_more", "extra_retries": 1}])):
        reset = retry_exhausted_interrupt_node(
            {
                "plan": _plan(),
                "iterations": 3,
                "extra_retries": 0,
                "preflight_code": CODE_FLAT_PACKAGE,
                "preflight_stall": 1,
            }
        )
    models = FakeModels(gpt={})  # 空队列：真被调用就会抛 AssertionError
    node = make_gpt_refine_node(models.gpt, preflight_stall_limit=2)
    state = {
        "plan": _plan(),
        "messages": [{"role": "user", "content": "实现配额账本"}],
        "iterations": 1,
        "execution": ExecutionReport(artifact="A", logs="LOG", errors="pytest 失败"),
        "sandbox_meta": {
            "ok": False,
            "skipped": True,
            "files": [],
            "collected_files": [],
            "preflight_code": CODE_FLAT_PACKAGE,
            "preflight_summary": "结构预检未通过",
        },
        "preflight_code": reset["preflight_code"],
        "preflight_stall": reset["preflight_stall"],
    }

    out = node(state)

    assert out["preflight_stall"] == 1
    assert out["revised_plan"].route_to == "DEEPSEEK"
    assert out["preflight_code"] == CODE_FLAT_PACKAGE


def test_retry_more_raises_total_round_cap_but_never_lowers_it():
    """retry_more 追加全局总轮次额度：不够时抬高，够用时一个字段都不多写。

    修复预算（extra_retries）只管单版方案的修复次数；总轮次闸门看的是
    ``max_total_rounds + extra_total_rounds``。少了后者，人工在超限断点里加的
    修复轮次会被总轮次闸门立刻拦回同一个断点。
    """
    node = make_retry_exhausted_interrupt_node(max_iterations=3, max_total_rounds=2)
    with mock_interrupt(iter([{"action": "retry_more", "extra_retries": 2}])):
        out = node({"plan": _plan(), "iterations": 1, "review_rounds": 2, "extra_retries": 0})
    assert out["extra_retries"] == 2
    # 上限须不低于 review_rounds + extra = 2 + 2 = 4，当前上限 2 → 补 2 轮。
    assert out["extra_total_rounds"] == 2

    with mock_interrupt(iter([{"action": "retry_more", "extra_retries": 1}])):
        already = node(
            {
                "plan": _plan(),
                "iterations": 1,
                "review_rounds": 2,
                "extra_retries": 0,
                "extra_total_rounds": 5,
            }
        )
    # 上限已经足够（7 >= 3）：不得写回一个更小的值（只增不减）。
    assert "extra_total_rounds" not in already


async def test_retry_more_after_total_round_cap_really_runs_extra_rounds():
    """达到 ``max_total_rounds`` 后 retry_more，必须真的跑满 extra_retries 轮。

    没有 ``extra_total_rounds`` 时，人工加的修复轮次会被总轮次闸门当场拦回
    同一个断点（review_rounds 仍 >= max_total_rounds）；这条用例钉住"加完预算
    还能真的走完并收敛"。
    """
    models = FakeModels(
        gemini=[_plan()],
        gpt={
            Review: [_review("none")],
            RevisedPlan: [
                _fail("EXECUTION_ERROR", "DEEPSEEK"),
                _fail("EXECUTION_ERROR", "DEEPSEEK"),
                _fail("EXECUTION_ERROR", "DEEPSEEK"),
                RevisedPlan(feedback="已达标", patches=[], acceptance=["x"]),
            ],
        },
        deepseek={
            ExecutionReport: [
                ExecutionReport(artifact="A1", logs="L", errors="E1"),
                ExecutionReport(artifact="A3", logs="L", errors="E2"),
            ],
            FixReport: [
                FixReport(
                    final_artifact="A2",
                    changelog="未修好",
                    remaining_errors="E",
                    verification_passed=False,
                ),
                FixReport(
                    final_artifact="A4",
                    changelog="修好了",
                    remaining_errors="",
                    verification_passed=True,
                ),
            ],
        },
    )
    graph = build_graph(
        *models.as_tuple(),
        checkpointer=InMemorySaver(),
        cfg={
            "workflow": {
                "max_iterations": 1,
                "max_local_retries": 0,
                "max_total_rounds": 2,
                "max_plan_iterations": 4,
            },
            "prompts": {},
        },
    )
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)
    await graph.ainvoke(Command(resume={"action": "approve"}), CFG)

    # 第 2 轮复核后触及总轮次闸门（review_rounds == max_total_rounds == 2）。
    snapshot = await graph.aget_state(CFG)
    assert snapshot.next == ("retry_exhausted_interrupt",)
    assert snapshot.values["review_rounds"] == 2

    final = await graph.ainvoke(
        Command(resume={"action": "retry_more", "extra_retries": 2}), CFG
    )
    assert "__interrupt__" not in final
    # 追加的两轮确实跑完了：第 3 轮执行+修复，第 4 轮复核达标收尾。
    assert final["review_rounds"] == 4
    assert final["extra_retries"] == 2
    assert final["extra_total_rounds"] == 2
    assert final["execution"].errors == ""
    assert len(models.deepseek.calls_for(ExecutionReport)) == 2
    assert len(models.deepseek.calls_for(FixReport)) == 2


def test_retry_exhausted_retry_more_audits_comment():
    """``retry_more`` 带意见时同样要留痕，别只在"回到规划层"那条路上写。

    这条意见和往回规划的意见性质一样：都是人工给的要求，都会在下一轮归因
    修订里被 ``human_comment`` 的覆盖清掉。
    """
    with mock_interrupt(
        iter([{"action": "retry_more", "extra_retries": 2, "comment": "只改边界判定"}])
    ):
        out = retry_exhausted_interrupt_node(
            {"plan": _plan(), "iterations": 3, "extra_retries": 1,
             "human_comment_audit": "[规划预算耗尽断点] 早前的意见"}
        )
    assert out["extra_retries"] == 3
    assert out["human_comment"] == "只改边界判定"
    audit = out["human_comment_audit"]
    # 追加而非覆盖：早先那条流水还在，新的一条接在后面。
    assert audit.index("[规划预算耗尽断点] 早前的意见") < audit.index("只改边界判定")
    assert "[修复预算耗尽断点·追加轮次]" in audit


def test_retry_exhausted_stop_terminates():
    for raw in ({"action": "stop"}, "stop", None, {}):
        with mock_interrupt(iter([raw])):
            out = retry_exhausted_interrupt_node({"plan": _plan(), "iterations": 3})
        assert out["force_stop"] is True


def test_retry_exhausted_unknown_action_does_not_silently_stop_forever():
    """未识别动作仍然终止，但要能被看见——不能只是一句无上下文的中止。"""
    with mock_interrupt(iter([{"action": "lgtm"}])):
        out = retry_exhausted_interrupt_node({"plan": _plan(), "iterations": 3})
    assert out["force_stop"] is True


def test_retry_exhausted_accepts_bare_string_payload():
    """恢复载荷可能是裸字符串（HTTP /approve 传 action 的旧路径）。"""
    with mock_interrupt(iter(["revise_partial"])):
        out = retry_exhausted_interrupt_node(
            {"plan": _plan(), "iterations": 2, "extra_plan_budget": 0}
        )
    assert out["human_action"] == "revise_partial"
    assert out["force_stop"] is False


# ----------------------------------------------------- human_comment 审计


def test_attribution_plan_mode_audits_human_comment_before_clearing():
    """归因修订清空 ``human_comment`` 前必须留痕。

    跨版本有效的约束（例如"COMMITTED 永久占额"）会随清空消失，没有任何地方
    还记得人工说过这句话。
    """
    model = FakeModels(gemini=[_plan(version=3)]).gemini
    node = make_gemini_plan_node(model)
    out = node(
        {
            "messages": [{"role": "user", "content": "需求"}],
            "plan": _plan(version=2),
            "plan_origin": "attribution",
            "human_comment": "COMMITTED 永久占额，release/renew 要抛 InvalidLeaseError",
        }
    )
    assert out["human_comment"] == ""
    audit = out["human_comment_audit"]
    assert "COMMITTED 永久占额" in audit
    assert "v2（被归因修订清空前）" in audit


def test_attribution_audit_appends_instead_of_overwriting():
    """多次清空要按顺序累积，不能只剩最后一次。"""
    model = FakeModels(gemini=[_plan(version=4)]).gemini
    node = make_gemini_plan_node(model)
    out = node(
        {
            "messages": [{"role": "user", "content": "需求"}],
            "plan": _plan(version=3),
            "plan_origin": "attribution",
            "human_comment": "第二条意见",
            "human_comment_audit": "[v1（被归因修订清空前）] 第一条意见",
        }
    )
    audit = out["human_comment_audit"]
    assert "第一条意见" in audit
    assert "第二条意见" in audit
    assert audit.index("第一条意见") < audit.index("第二条意见")


def test_no_audit_entry_when_comment_is_empty():
    """没意见可丢时不该凭空造一条审计记录（也不该重写已有流水）。"""
    model = FakeModels(gemini=[_plan(version=2)]).gemini
    node = make_gemini_plan_node(model)
    out = node(
        {
            "messages": [{"role": "user", "content": "需求"}],
            "plan": _plan(version=1),
            "plan_origin": "attribution",
            "human_comment": "",
            "human_comment_audit": "已有流水",
        }
    )
    assert "human_comment_audit" not in out


def test_plan_budget_node_replan_writes_comment_audit():
    """规划预算耗尽断点选 replan 时，人工意见同样要进审计流水。

    这里曾与 ``retry_exhausted_interrupt`` 不对称：那个断点写
    ``human_comment_audit``，这个断点只写 ``human_comment``。后果是人工在
    规划预算断点写下的约束，会在下一次归因修订清空 ``human_comment`` 时
    无声消失——两个断点问的都是"还要不要继续改"，留痕口径必须一致。
    """
    node = make_plan_budget_interrupt_node()
    with mock_interrupt(iter([{"action": "replan", "comment": "两条硬性条件不得缩减"}])):
        out = node(
            {
                "plan": _plan(5),
                "plan_iterations": 5,
                "human_action": "revise_partial",
                "extra_plan_budget": 1,
            }
        )
    assert out["human_comment"] == "两条硬性条件不得缩减"
    assert "[规划预算耗尽断点] 两条硬性条件不得缩减" in out["human_comment_audit"]


def test_plan_budget_audit_appends_to_existing_history():
    """审计是追加不是覆盖：更早的断点留下的流水要保住。"""
    node = make_plan_budget_interrupt_node()
    with mock_interrupt(iter([{"action": "replan", "comment": "第二条意见"}])):
        out = node(
            {
                "plan": _plan(3),
                "plan_iterations": 3,
                "human_action": "revise_partial",
                "human_comment_audit": "[修复预算耗尽断点] 第一条意见",
            }
        )
    audit = out["human_comment_audit"]
    assert "第一条意见" in audit
    assert "第二条意见" in audit
    assert audit.index("第一条意见") < audit.index("第二条意见")


def test_plan_budget_replan_without_comment_keeps_audit_untouched():
    """没写意见时不该凭空造审计记录，也不该重写已有流水。"""
    node = make_plan_budget_interrupt_node()
    with mock_interrupt(iter([{"action": "replan"}])):
        out = node(
            {
                "plan": _plan(3),
                "plan_iterations": 3,
                "human_action": "revise_partial",
                "human_comment_audit": "已有流水",
            }
        )
    assert "human_comment_audit" not in out


def test_plan_budget_audit_survives_the_next_attribution_clear():
    """断点留痕要能穿过后续的归因清空，最终仍留在 state 里。

    这是 P2 真正要防的场景：人工在规划预算断点写下约束 → 计划被打回归因修订
    → ``human_comment`` 被清空。审计流水若没写，这句话就再也找不回来了。
    """
    budget_node = make_plan_budget_interrupt_node()
    with mock_interrupt(iter([{"action": "replan", "comment": "不得引入后台线程"}])):
        budget_out = budget_node(
            {"plan": _plan(4), "plan_iterations": 4, "human_action": "revise_partial"}
        )

    # 模拟 LangGraph 的 state 合并：节点只返回增量字段。
    state = {
        "messages": [{"role": "user", "content": "需求"}],
        "plan": _plan(4),
        "plan_origin": "attribution",
        "human_comment": budget_out["human_comment"],
        "human_comment_audit": budget_out["human_comment_audit"],
    }
    planner = make_gemini_plan_node(FakeModels(gemini=[_plan(version=5)]).gemini)
    plan_out = planner(state)

    assert plan_out["human_comment"] == ""
    assert "不得引入后台线程" in plan_out["human_comment_audit"]
    assert "[规划预算耗尽断点]" in plan_out["human_comment_audit"]


# ------------------------------------------------- 推理预算与空正文兜底


def test_extra_body_supports_reasoning_effort():
    """``reasoning_effort`` 要能透传给 OpenAI 兼容网关。"""
    assert _extra_body({"reasoning_effort": "low"})["reasoning_effort"] == "low"
    # 没配置时不能凭空塞字段。
    assert "reasoning_effort" not in _extra_body({})
    # 与既有 extra_body 并存，且不覆盖调用方显式给的值。
    merged = _extra_body(
        {"reasoning_effort": "low", "extra_body": {"reasoning_effort": "high"}}
    )
    assert merged["reasoning_effort"] == "high"


class _FakeMessage:
    """最小可用的消息替身：只带结构化输出兜底要读的两个字段。"""

    def __init__(self, finish_reason, output_tokens, reasoning):
        self.content = ""
        self.response_metadata = {"finish_reason": finish_reason}
        self.usage_metadata = {
            "output_tokens": output_tokens,
            "output_token_details": {"reasoning": reasoning},
        }


def test_diagnostics_point_at_reasoning_budget_when_length_reached():
    """正文为空且 finish_reason=length：必须点明是思考吃满了预算。"""
    text = message_diagnostics(_FakeMessage("length", 32768, 32768))
    assert "32768" in text
    assert "max_tokens" in text
    # 两条可行修法都要写出来，否则线上只能瞎猜。
    assert "reasoning_effort" in text


def test_diagnostics_mention_truncation_without_reasoning():
    """没有 reasoning 字段但被截断：提示调大 max_tokens。"""
    text = message_diagnostics(_FakeMessage("length", 512, 0))
    assert "截断" in text
    assert "max_tokens" in text


def test_diagnostics_have_no_budget_hint_on_clean_stop():
    """正常结束时只报事实，不给任何"调大预算"的建议。

    ``message_diagnostics`` 本身在拿到元数据时总会输出一段统计（这是设计如此：
    空正文排查时需要这些数），所以这里断言的是"不含误导性建议"而不是空串。
    """
    text = message_diagnostics(_FakeMessage("stop", 100, 10))
    assert "finish_reason=stop" in text
    assert "max_tokens" not in text
    assert "reasoning_effort" not in text
    assert "截断" not in text


# --------------------------------------------------------- 图级串起来跑


async def test_graph_revise_at_plan_budget_reaches_human_decision():
    """图级：预算耗尽时人工的 revise 不再静默执行，而是挂起等人定夺。

    这条覆盖完整的真实路径：挂起点位、后续 execute 放行、以及"没有再弹一次
    审批"三件事。
    """
    models = FakeModels(
        gemini=[_plan(version=1)],
        gpt={
            Review: [_review("none")],
            RevisedPlan: [RevisedPlan(feedback="ok", patches=[], acceptance=["x"])],
        },
        deepseek=[ExecutionReport(artifact="ART", logs="L", errors="")],
    )
    graph = build_graph(
        *models.as_tuple(),
        checkpointer=InMemorySaver(),
        cfg={"workflow": {"max_plan_iterations": 1}, "prompts": {}},
    )
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)

    suspended = await graph.ainvoke(
        Command(resume={"action": "revise_partial", "comment": "改一下"}), CFG
    )
    assert "__interrupt__" in suspended
    assert suspended["__interrupt__"][0].value["stage"] == "human_approval"
    snapshot = await graph.aget_state(CFG)
    assert snapshot.next == ("plan_budget_interrupt",)

    final = await graph.ainvoke(Command(resume={"action": "execute"}), CFG)
    assert "__interrupt__" not in final
    assert final["execution"].artifact == "ART"
