"""图级端到端测试：用假模型跑完整条链路，验证 interrupt / resume / 回环 / 收敛。

这些用例驱动真实的 LangGraph 运行时（含 checkpointer 序列化与中断恢复），
只是把三个 LLM 换成脚本化的假模型，因此不需要任何 API 密钥。
"""

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from fakes import FakeModels
from graph import (
    _plan_signature,
    auto_converge_node,
    build_graph,
    make_route_after_review,
)
from schemas import (
    ExecutionReport,
    FixReport,
    Issue,
    Patch,
    Plan,
    PlanStep,
    RevisedPlan,
    Review,
)


def _plan(version: int = 1) -> Plan:
    return Plan(
        version=version,
        goal="实现高并发订单扣减",
        approach="分布式锁 + 幂等表",
        steps=[PlanStep(step_id="S1", step="实现扣减", detail="加锁与幂等")],
        acceptance=["无超卖"],
        risks=[],
    )


def _plan_variant(version: int = 2) -> Plan:
    """内容上确有改动的一版计划（用于验证"有进展才继续收敛"）。"""
    return Plan(
        version=version,
        goal="实现高并发订单扣减",
        approach="分布式锁 + 幂等表 + 锁超时兜底",
        steps=[PlanStep(step_id="S1", step="实现扣减", detail="加锁、幂等与超时回滚")],
        acceptance=["无超卖"],
        risks=[],
    )


def _blocker_issue() -> Issue:
    return Issue(
        severity="blocker",
        scope="direction",
        target_step_id=None,
        problem="核心契约不可行",
        suggestion="重选技术路径",
    )


def _review(
    scope: str = "none",
    approved: bool = True,
    issues: list[Issue] | None = None,
) -> Review:
    return Review(
        approved=approved, revision_scope=scope, issues=list(issues or []), summary="审核结论"
    )


CFG = {"configurable": {"thread_id": "t"}}


async def test_full_chain_interrupts_then_completes_without_fix():
    """规划→审核→审批中断→放行→执行→复核即达标→done（无修复轮）。"""
    models = FakeModels(
        gemini=[_plan()],
        gpt=[_review("none"), RevisedPlan(feedback="已达标", patches=[], acceptance=["通过"])],
        deepseek=[ExecutionReport(artifact="ART_V1", logs="ALL_TESTS_PASSED", errors="")],
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())

    result = await graph.ainvoke({"messages": [{"role": "user", "content": "实现扣减"}]}, CFG)
    assert "__interrupt__" in result
    intr = result["__interrupt__"][0]
    assert intr.value["stage"] == "human_approval"
    assert intr.value["recommended_action"] == "approve"
    assert intr.value["plan"]["goal"] == "实现高并发订单扣减"

    # 审批节点上确实挂着断点
    snapshot = await graph.aget_state(CFG)
    assert snapshot.next == ("human_approval",)

    final = await graph.ainvoke(Command(resume={"action": "approve"}), CFG)
    assert final["execution"].artifact == "ART_V1"
    # 未进入修复轮
    assert final.get("iterations") is None or final.get("iterations") == 0
    assert "__interrupt__" not in final
    # 图已跑完
    snapshot = await graph.aget_state(CFG)
    assert snapshot.next == ()
    assert models.deepseek.remaining == 0


async def test_partial_revision_loops_back_to_planner_and_keeps_approach():
    """revise_partial 应回到 gemini_plan，且版本递增、不执行未获批计划。"""
    models = FakeModels(
        gemini=[_plan(version=1), _plan(version=2)],
        gpt=[_review("none"), _review("none"), RevisedPlan(feedback="ok", patches=[], acceptance=["x"])],
        deepseek=[ExecutionReport(artifact="ART", logs="L", errors="")],
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)

    result = await graph.ainvoke(
        Command(resume={"action": "revise_partial", "comment": "补充锁超时"}), CFG
    )
    # 回环后再次停在审批
    assert "__interrupt__" in result
    assert result["__interrupt__"][0].value["plan"]["version"] == 2

    # 回环期间执行节点不应被调用
    assert models.deepseek.remaining == 1

    snapshot = await graph.aget_state(CFG)
    assert snapshot.values["plan_iterations"] == 2
    assert snapshot.values["human_action"] == "revise_partial"


async def test_full_replan_loops_back_and_increments_version():
    models = FakeModels(
        gemini=[_plan(version=1), _plan(version=2)],
        gpt=[_review("full", approved=False), _review("none"), RevisedPlan(feedback="ok", patches=[], acceptance=["x"])],
        deepseek=[ExecutionReport(artifact="ART", logs="L", errors="")],
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)

    result = await graph.ainvoke(
        Command(resume={"action": "replan_full", "comment": "改走队列"}), CFG
    )
    assert "__interrupt__" in result
    assert result["__interrupt__"][0].value["plan"]["version"] == 2
    assert models.deepseek.remaining == 1


async def test_plan_budget_exhausted_asks_human_instead_of_force_executing():
    """规划次数达上限后再选重构，不再静默执行，而是挂到显式决策断点。

    旧行为是"没额度了就直接 execute"——人工那次 replan_full 被悄悄改写成
    "照当前计划跑"，审批意见等于没说过。现在改为进 ``plan_budget_interrupt``，
    由人明确选 execute（按现状执行）/ replan（追加预算）/ stop（终止）。

    这里显式把 ``max_plan_iterations`` 钉成 3，测的是"闸门本身"而不是
    "默认值是多少"：默认值随配置调整时这条用例不该跟着改。
    """
    models = FakeModels(
        gemini=[_plan(version=1), _plan(version=2), _plan(version=3)],
        gpt=[
            _review("full", approved=False),
            _review("full", approved=False),
            _review("full", approved=False),
            RevisedPlan(feedback="ok", patches=[], acceptance=["x"]),
        ],
        deepseek=[ExecutionReport(artifact="ART", logs="L", errors="")],
    )
    graph = build_graph(
        *models.as_tuple(),
        checkpointer=InMemorySaver(),
        cfg={"workflow": {"max_plan_iterations": 3}, "prompts": {}},
    )
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)

    await graph.ainvoke(Command(resume={"action": "replan_full"}), CFG)
    await graph.ainvoke(Command(resume={"action": "replan_full"}), CFG)
    # 第三次 plan_iterations 已是 3：不再直接执行，而是挂起等人工定夺。
    suspended = await graph.ainvoke(Command(resume={"action": "replan_full"}), CFG)
    assert "__interrupt__" in suspended
    payload = suspended["__interrupt__"][0].value
    assert payload["stage"] == "human_approval"
    assert payload["requested_action"] == "replan_full"
    assert payload["plan_iterations"] == 3
    snapshot = await graph.aget_state(CFG)
    assert snapshot.next == ("plan_budget_interrupt",)

    # 人工选 execute：按当前计划放行，且不再追加规划预算。
    final = await graph.ainvoke(Command(resume={"action": "execute"}), CFG)
    assert "__interrupt__" not in final
    assert final["execution"].artifact == "ART"


async def test_plan_budget_exhausted_replan_adds_budget_and_loops():
    """预算耗尽断点选 replan：追加一轮规划预算，回到规划层继续改。"""
    models = FakeModels(
        gemini=[_plan(version=1), _plan(version=2), _plan(version=3), _plan(version=4)],
        gpt=[
            _review("full", approved=False),
            _review("full", approved=False),
            _review("full", approved=False),
            _review("none"),
            RevisedPlan(feedback="ok", patches=[], acceptance=["x"]),
        ],
        deepseek=[ExecutionReport(artifact="ART", logs="L", errors="")],
    )
    graph = build_graph(
        *models.as_tuple(),
        checkpointer=InMemorySaver(),
        cfg={"workflow": {"max_plan_iterations": 3}, "prompts": {}},
    )
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)
    await graph.ainvoke(Command(resume={"action": "replan_full"}), CFG)
    await graph.ainvoke(Command(resume={"action": "replan_full"}), CFG)
    await graph.ainvoke(Command(resume={"action": "replan_full"}), CFG)

    # 选 replan：预算 +1，重新回到 gemini_plan 并再走一次审核与审批。
    replanned = await graph.ainvoke(Command(resume={"action": "replan"}), CFG)
    assert "__interrupt__" in replanned
    assert replanned["__interrupt__"][0].value["stage"] == "human_approval"
    snapshot = await graph.aget_state(CFG)
    assert snapshot.values["extra_plan_budget"] == 1
    assert snapshot.values["plan_origin"] == "user_revise"
    assert models.gemini.call_count == 4

    final = await graph.ainvoke(Command(resume={"action": "approve"}), CFG)
    assert "__interrupt__" not in final
    assert final["execution"].artifact == "ART"


async def test_fix_loop_runs_then_converges():
    """执行有报错 → 复核给补丁 → 修复清干净 → 复核空补丁 → done。"""
    models = FakeModels(
        gemini=[_plan()],
        gpt=[
            _review("none"),
            RevisedPlan(feedback="有报错需修", patches=[Patch(target="S1", action="fix lock")], acceptance=["x"]),
            RevisedPlan(feedback="已达标", patches=[], acceptance=["x"]),
        ],
        deepseek=[
            ExecutionReport(artifact="ART_V1", logs="EXEC_LOG", errors="TimeoutError"),
            FixReport(final_artifact="ART_V2", changelog="修复锁", remaining_errors="", verification_passed=True),
        ],
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)

    final = await graph.ainvoke(Command(resume={"action": "approve"}), CFG)
    assert final["execution"].artifact == "ART_V2"
    assert final["iterations"] == 1
    # 关键：原始执行日志未被修复说明污染
    assert final["execution"].logs == "EXEC_LOG"
    assert final["execution"].errors == ""
    assert models.gpt.remaining == 0


async def test_blocked_by_errors_until_exhausted_then_human_stops():
    """模型每轮都给空补丁但报错一直在 → 兜底拦截到上限 → 二次中断 → stop。

    这里刻意让模型永远返回 ``patches=[]``（即主观宣称"已达标"），
    同时让修复报告 ``verification_passed=False``：这正是指南要求用
    客观报错状态压制模型误判的场景。
    """
    models = FakeModels(
        gemini=[_plan()],
        gpt={
            Review: [_review("none")],
            RevisedPlan: [RevisedPlan(feedback="假装达标", patches=[], acceptance=["x"])],
        },
        deepseek={
            ExecutionReport: [ExecutionReport(artifact="ART_V1", logs="L", errors="PERSISTENT_ERROR")],
            # 修复也宣告无残留文字，但校验未通过 → 仍算有报错
            FixReport: [FixReport(final_artifact="ART_V2", changelog="未真正修好", verification_passed=False)],
        },
        gpt_defaults={RevisedPlan: RevisedPlan(feedback="假装达标", patches=[], acceptance=["x"])},
        deepseek_defaults={
            FixReport: FixReport(final_artifact="ART_V3", changelog="仍未修好", verification_passed=False)
        },
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)

    result = await graph.ainvoke(Command(resume={"action": "approve"}), CFG)
    # max_iterations=3 用尽后进入二次中断
    assert "__interrupt__" in result
    payload = result["__interrupt__"][0].value
    assert payload["stage"] == "gpt_refine"
    assert payload["iterations"] == 3
    assert payload["error"] == "fix.verification_passed is False"

    final = await graph.ainvoke(Command(resume={"action": "stop"}), CFG)
    assert final["force_stop"] is True
    assert "__interrupt__" not in final


async def test_exhausted_retry_more_extends_budget_and_can_converge():
    """二次中断选 retry_more → extra_retries 累加 → 再跑一轮后收敛。"""
    dirty = dict(changelog="c", remaining_errors="E", verification_passed=False)
    models = FakeModels(
        gemini=[_plan()],
        gpt={
            Review: [_review("none")],
            RevisedPlan: [],
        },
        deepseek={
            ExecutionReport: [ExecutionReport(artifact="A1", logs="L", errors="E1")],
            FixReport: [
                FixReport(final_artifact="A2", **dirty),
                FixReport(final_artifact="A3", **dirty),
                FixReport(final_artifact="A4", **dirty),
                FixReport(final_artifact="A5", changelog="修好了", remaining_errors="", verification_passed=True),
            ],
        },
        # 模型永远声称"无补丁"，靠 objective 报错状态把回环撑住，直到最后一轮真修干净
        gpt_defaults={RevisedPlan: RevisedPlan(feedback="继续", patches=[], acceptance=["x"])},
        # retry_more 按归因改从 deepseek_execute 重来（旧行为是回 gpt_refine 空转），
        # 因此执行节点会再要一份执行报告。
        deepseek_defaults={
            ExecutionReport: ExecutionReport(artifact="A4", logs="L", errors="E1")
        },
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)

    result = await graph.ainvoke(Command(resume={"action": "approve"}), CFG)
    assert "__interrupt__" in result
    assert result["__interrupt__"][0].value["iterations"] == 3

    final = await graph.ainvoke(Command(resume={"action": "retry_more", "extra_retries": 2}), CFG)
    assert final["extra_retries"] == 2
    assert final["execution"].artifact == "A5"
    assert final["execution"].errors == ""
    assert final["execution"].logs == "L"
    # retry_more 现在从执行重来而不是回复核空转：执行节点确实又被调了一次。
    assert len(models.deepseek.calls_for(ExecutionReport)) == 2


async def test_resume_with_bare_string_payload_is_tolerated():
    """恢复载荷是裸字符串时，合法动作应被采纳而不是崩掉。"""
    models = FakeModels(
        gemini=[_plan()],
        gpt={
            Review: [_review("none")],
            RevisedPlan: [RevisedPlan(feedback="ok", patches=[], acceptance=["x"])],
        },
        deepseek={ExecutionReport: [ExecutionReport(artifact="ART", logs="L", errors="")]},
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)

    result = await graph.ainvoke(Command(resume="approve"), CFG)
    assert "__interrupt__" not in result
    snapshot = await graph.aget_state(CFG)
    assert snapshot.values["human_action"] == "approve"
    assert snapshot.values["human_approved"] is True


async def test_unknown_action_string_falls_back_to_review_scope():
    """未知动作词不得被当成放行：按 review.revision_scope 回退重规划。"""
    models = FakeModels(
        gemini=[_plan()],
        gpt={
            Review: [_review("full", approved=False)],
            RevisedPlan: [],
        },
        deepseek={ExecutionReport: []},
        # 回环回到规划节点时会再要一个 Plan，再次审核也会再要一个 Review
        gemini_defaults={Plan: _plan(version=2)},
        gpt_defaults={Review: _review("full", approved=False)},
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)

    result = await graph.ainvoke(Command(resume="随便什么"), CFG)
    # 回退为 replan_full → 回到规划节点，再次停在审批
    assert "__interrupt__" in result
    snapshot = await graph.aget_state(CFG)
    assert snapshot.values["human_action"] == "replan_full"


async def test_state_persists_across_saver_reload(tmp_path):
    """换一个 saver 实例重新读同一 thread，断点仍在（模拟服务重启）。"""
    import aiosqlite
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    from server import SCHEMAS_ALLOWLIST

    dbfile = str(tmp_path / "restart.db")

    models = FakeModels(
        gemini=[_plan()],
        gpt={Review: [_review("none")]},
        deepseek={},
    )
    serde = JsonPlusSerializer(allowed_msgpack_modules=SCHEMAS_ALLOWLIST)
    conn = await aiosqlite.connect(dbfile)
    try:
        saver = AsyncSqliteSaver(conn, serde=serde)
        await saver.setup()
        graph = build_graph(*models.as_tuple(), checkpointer=saver)
        await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)
    finally:
        await conn.close()

    # 全新连接 + 全新 saver 实例
    conn2 = await aiosqlite.connect(dbfile)
    try:
        saver2 = AsyncSqliteSaver(conn2, serde=JsonPlusSerializer(allowed_msgpack_modules=SCHEMAS_ALLOWLIST))
        await saver2.setup()
        models2 = FakeModels(
            gpt={
                Review: [_review("none")],
                RevisedPlan: [RevisedPlan(feedback="ok", patches=[], acceptance=["x"])],
            },
            deepseek={ExecutionReport: [ExecutionReport(artifact="ART", logs="L", errors="")]},
        )
        graph2 = build_graph(*models2.as_tuple(), checkpointer=saver2)
        snapshot = await graph2.aget_state(CFG)
        assert snapshot.next == ("human_approval",)
        # 模型对象跨进程重建后仍是 Pydantic 实例
        assert type(snapshot.values["plan"]).__name__ == "Plan"

        final = await graph2.ainvoke(Command(resume={"action": "approve"}), CFG)
        assert final["execution"].artifact == "ART"
    finally:
        await conn2.close()


# ------------------------------------------------------------ 自动收敛（条件边）


def test_route_after_review_converges_on_partial_without_blocker():
    """partial 且无 blocker、预算够、有进展 → 走自动收敛。"""
    router = make_route_after_review(max_plan_iterations=4, auto_converge_rounds=1)
    state = {
        "review": _review("partial", approved=False),
        "plan": _plan(version=1),
        "plan_iterations": 1,
        "auto_converge": 0,
    }
    assert router(state) == "auto_converge"


def test_route_after_review_stops_when_blocker_present():
    """有 blocker 就必须交人：阻塞级问题不能自动消化。"""
    router = make_route_after_review(max_plan_iterations=4, auto_converge_rounds=1)
    state = {
        "review": _review("partial", approved=False, issues=[_blocker_issue()]),
        "plan": _plan(version=1),
        "plan_iterations": 1,
        "auto_converge": 0,
    }
    assert router(state) == "human"


def test_route_after_review_stops_on_full_scope():
    """方向级问题（full）必须由人定，不自动收敛。"""
    router = make_route_after_review(max_plan_iterations=4, auto_converge_rounds=1)
    state = {
        "review": _review("full", approved=False),
        "plan": _plan(version=1),
        "plan_iterations": 1,
        "auto_converge": 0,
    }
    assert router(state) == "human"


def test_route_after_review_respects_round_cap_and_budget():
    """次数封顶与规划预算耗尽都必须交人，避免自动收敛烧光预算。"""
    router = make_route_after_review(max_plan_iterations=2, auto_converge_rounds=1)
    base = {"review": _review("partial", approved=False), "plan": _plan(version=1)}
    # 已经收敛过 1 轮 → 第 2 次审核交人
    assert router({**base, "plan_iterations": 1, "auto_converge": 1}) == "human"
    # 规划预算顶到上限 → 交人
    assert router({**base, "plan_iterations": 2, "auto_converge": 0}) == "human"
    # 人工追加过预算时可以再收敛
    assert (
        router({**base, "plan_iterations": 2, "auto_converge": 0, "extra_plan_budget": 1})
        == "auto_converge"
    )


def test_route_after_review_stops_when_plan_unchanged():
    """规划层没实质改动（内容指纹相同）→ 再收敛也是原地重审，交人。"""
    router = make_route_after_review(max_plan_iterations=4, auto_converge_rounds=2)
    plan = _plan(version=2)
    state = {
        "review": _review("partial", approved=False),
        "plan": plan,
        "plan_iterations": 2,
        "auto_converge": 1,
        "auto_converge_signature": _plan_signature(plan),
    }
    assert router(state) == "human"


def test_route_after_review_disabled_degrades_to_old_behaviour():
    """auto_converge_rounds=0 时完全退化为旧的"每轮必停审批"。"""
    router = make_route_after_review(max_plan_iterations=4, auto_converge_rounds=0)
    state = {
        "review": _review("partial", approved=False),
        "plan": _plan(version=1),
        "plan_iterations": 1,
        "auto_converge": 0,
    }
    assert router(state) == "human"


def test_auto_converge_node_only_writes_intent_fields():
    """收敛节点不调模型、不改计划，只写返工意图。"""
    plan = _plan(version=3)
    out = auto_converge_node(
        {
            "review": _review("partial", approved=False),
            "plan": plan,
            "auto_converge": 0,
            "human_action": "approve",
            "human_approved": True,
        }
    )
    assert out["plan_mode"] == "partial"
    assert out["auto_converge"] == 1
    assert out["human_action"] == ""
    assert out["human_approved"] is False
    assert out["approval_state"] == "auto_converging"
    assert "plan" not in out
    assert out["auto_converge_signature"] == _plan_signature(plan)


async def test_partial_review_auto_converges_once_then_asks_human():
    """端到端：第一轮 partial 自动收敛，第二轮审核后落到人工审批。

    全程不需要任何人工 resume，证明条件边确实在两次 review 之间生效；
    但同时必须停在 human_approval，证明"最终人工审批保留"没有被改掉。
    """
    models = FakeModels(
        gemini=[_plan(version=1), _plan_variant(version=2)],
        gpt={
            Review: [_review("partial", approved=False), _review("partial", approved=False)],
            RevisedPlan: [RevisedPlan(feedback="ok", patches=[], acceptance=["x"])],
        },
        deepseek={ExecutionReport: [ExecutionReport(artifact="ART", logs="L", errors="")]},
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())

    result = await graph.ainvoke({"messages": [{"role": "user", "content": "实现扣减"}]}, CFG)
    assert "__interrupt__" in result
    assert result["__interrupt__"][0].value["stage"] == "human_approval"

    snapshot = await graph.aget_state(CFG)
    assert snapshot.next == ("human_approval",)
    # InMemorySaver 直接存 Pydantic 对象（不经 JSON 序列化），故按属性取值。
    assert snapshot.values["plan"].version == 2
    assert snapshot.values["auto_converge"] == 1
    assert snapshot.values["approval_state"] == "pending"


async def test_blocker_review_skips_auto_converge_entirely():
    """有 blocker 的第一轮直接停人工，不发生任何自动收敛。"""
    models = FakeModels(
        gemini=[_plan()],
        gpt={Review: [_review("partial", approved=False, issues=[_blocker_issue()])]},
        deepseek={},
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())

    result = await graph.ainvoke({"messages": [{"role": "user", "content": "实现扣减"}]}, CFG)
    assert "__interrupt__" in result
    snapshot = await graph.aget_state(CFG)
    assert snapshot.next == ("human_approval",)
    assert snapshot.values.get("auto_converge", 0) == 0
    # 只规划了一次：没有走第二轮 gemini_plan
    assert models.gemini.call_count == 1
