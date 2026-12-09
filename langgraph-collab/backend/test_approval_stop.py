"""审批断点上的 stop：决策必须原样生效，不被改写成"再改一版计划"。

缺陷现场：线程停在 ``human_approval``，人工提交 ``action="stop"``。恢复载荷进
``human_approval_node`` 后被 ``_normalize_action`` 兜底成 ``revise_partial``
（或 ``replan_full``）——因为 ``stop`` 不在 ``VALID_ACTIONS`` 里，落在最后的
``return fallback`` 上。于是"停止"变成了"回去再改一版"：计划版本又加一、
规划层又被调用一轮，而调用方拿到的是 ``status="done"``，完全看不出这是违心执行。

这里锁四件事：
1. ``stop`` 直接置 ``force_stop``，路由走 ``END``，不再有第二次模型调用；
2. 计划版本与内容不被改写，也不触发任何返工模型调用；
3. 既有 ``active_gates`` 一条不少；
4. 终态响应是 ``stopped`` 而不是 ``done``，并把终止原因回显出来。
"""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import server
from fakes import FakeModels
from graph import (
    _normalize_action,
    _requested_action,
    build_graph,
    human_approval_node,
    make_route_after_approval,
)
from schemas import ExecutionReport, Plan, PlanStep, Review
from test_attribution_routing import mock_interrupt as _raw_mock_interrupt
from test_server_api import _plan, _review, app_client


def mock_interrupt(values):
    """按序返回脚本值；传 list 或 iter 都行（共享夹具只接受迭代器）。"""
    return _raw_mock_interrupt(iter(values))


CFG = {"configurable": {"thread_id": "approval-stop"}}


# ---------------------------------------------------------------- 归一化


def test_normalize_action_still_falls_back_for_stop():
    """锁住缺陷成因：归一化函数本来就不该认识 stop，兜底才是它的职责。"""
    review = _review("none")
    assert _normalize_action("stop", review) == "revise_partial"
    assert _normalize_action("stop", _review("full")) == "replan_full"


def test_requested_action_reads_raw_word_before_normalization():
    """终止判定必须看原始词：归一化之后的词已经被兜底改写过了。"""
    assert _requested_action({"action": "stop"}) == "stop"
    assert _requested_action({"action": "  STOP  "}) == "stop"
    assert _requested_action("stop") == "stop"
    assert _requested_action({"decision": "stop"}) == "stop"
    # 布尔式载荷仍走 approve/空
    assert _requested_action({"approved": True}) == "approve"
    assert _requested_action({"approved": False}) == ""
    assert _requested_action({}) == ""
    assert _requested_action(None) == ""


# ---------------------------------------------------------------- 节点级


def _gates() -> str:
    return "- 必须支持 Python 3.13\n- 不得引入新的第三方依赖"


def test_stop_sets_force_stop_and_leaves_plan_untouched():
    plan = _plan(version=3)
    with mock_interrupt([{"action": "stop"}]):
        out = human_approval_node(
            {"review": _review("none"), "plan": plan, "active_gates": _gates()}
        )
    assert out["force_stop"] is True
    assert out["stop_reason"]
    # 终止不是三个合法动作之一：写进 human_action 会让下游拿到越界枚举值
    assert out["human_action"] == ""
    assert out["human_approved"] is False
    # 计划本体没有任何返工指令：不带 plan_mode、不改版本、不提审核
    assert "plan_mode" not in out
    assert "plan" not in out
    assert "review" not in out
    # 门禁原样透传
    assert out["active_gates"] == _gates()


def test_stop_keeps_gates_and_does_not_promote_comment():
    """终止时的人工备注不进门禁（那只是终止理由），但旧门禁不能被清掉。"""
    with mock_interrupt([{"action": "stop", "comment": "方向不对，先停"}]):
        out = human_approval_node(
            {"review": _review("full", approved=False), "plan": _plan(), "active_gates": _gates()}
        )
    assert out["force_stop"] is True
    assert out["human_comment"] == "方向不对，先停"
    assert out["active_gates"] == _gates()
    assert "方向不对" not in out["active_gates"]


def test_stop_from_bare_string_payload():
    """恢复载荷也可能是裸字符串（旧的 HTTP 传参方式）。"""
    with mock_interrupt(["stop"]):
        out = human_approval_node({"review": _review("none"), "plan": _plan()})
    assert out["force_stop"] is True


def test_route_after_approval_sends_force_stop_to_end():
    router = make_route_after_approval(4)
    # 终止优先于任何 human_action：即便状态里残留着 revise_partial 也不许回规划
    assert router({"force_stop": True, "human_action": "revise_partial"}) == "stop"
    assert router({"force_stop": True, "human_action": "approve"}) == "stop"
    # 没有 force_stop 时既有语义不变
    assert router({"human_action": "approve", "plan_iterations": 1}) == "execute"
    assert router({"human_action": "revise_partial", "plan_iterations": 1}) == "revise_partial"


# ---------------------------------------------------------------- 图级


def _models() -> FakeModels:
    """只有一轮规划 + 一轮审核：若 stop 被改写成返工，FakeModel 会因脚本耗尽而炸。"""
    return FakeModels(
        gemini=[_plan()],
        gpt={Review: [_review("none")]},
        deepseek={ExecutionReport: []},
    )


async def test_graph_stop_at_approval_ends_without_second_model_call():
    models = _models()
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)
    calls_before = models.gemini.call_count + models.gpt.call_count + models.deepseek.call_count

    final = await graph.ainvoke(Command(resume={"action": "stop"}), CFG)

    assert "__interrupt__" not in final
    assert final["force_stop"] is True
    # 关键断言：没有第二次规划/审核调用。被改写成 revise_partial 时这里必然 >0
    calls_after = models.gemini.call_count + models.gpt.call_count + models.deepseek.call_count
    assert calls_after == calls_before, "stop 不许触发任何返工模型调用"
    # 计划版本仍是 1，没有被"再改一版"
    snapshot = await graph.aget_state(CFG)
    assert snapshot.values["plan"].version == 1
    assert snapshot.next == ()


async def test_graph_stop_at_approval_preserves_active_gates():
    """带上已批准的活动门禁走完整图：停止后门禁必须还在。"""
    from graph import _merge_active_gates

    models = FakeModels(
        gemini=[_plan()],
        gpt={Review: [_review("none")]},
        deepseek={ExecutionReport: []},
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, CFG)
    await graph.aupdate_state(CFG, {"active_gates": _merge_active_gates("", "必须支持 Python 3.13")})

    final = await graph.ainvoke(Command(resume={"action": "stop"}), CFG)
    assert final["force_stop"] is True
    assert final["active_gates"] == "- 必须支持 Python 3.13"


# ---------------------------------------------------------------- HTTP 层


async def test_approve_endpoint_reports_stopped_not_done(tmp_path, monkeypatch):
    """终态响应必须与正常交付可区分：status=stopped + 原因。"""
    async with app_client(_models(), tmp_path, monkeypatch) as c:
        await c.post("/submit", json={"thread_id": "stop-http", "message": "需求"})

        r = await c.post("/approve", json={"thread_id": "stop-http", "action": "stop"})
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "stopped", body
        assert body["force_stop"] is True
        assert "human_approval" in body["stop_reason"]

        state = (await c.get("/state/stop-http")).json()
        assert state["next"] == []
        assert state["values"]["plan"]["version"] == 1
        assert state["values"]["force_stop"] is True


async def test_approve_endpoint_stop_does_not_return_revision_requested(tmp_path, monkeypatch):
    """停止后的阶段不能报成"等人改完再审"。"""
    async with app_client(_models(), tmp_path, monkeypatch) as c:
        await c.post("/submit", json={"thread_id": "stop-stage", "message": "需求"})
        await c.post("/approve", json={"thread_id": "stop-stage", "action": "stop"})

        state = (await c.get("/state/stop-stage")).json()
        assert state["approval_stage"] == "stopped"
        assert state["pending_approval"] is False


async def test_approve_endpoint_normal_approve_still_done(tmp_path, monkeypatch):
    """回归：正常放行仍是 done，没有被新状态字带偏。"""
    from schemas import RevisedPlan

    models = FakeModels(
        gemini=[_plan()],
        gpt={
            Review: [_review("none")],
            RevisedPlan: [RevisedPlan(feedback="达标", patches=[], acceptance=["x"])],
        },
        deepseek={ExecutionReport: [ExecutionReport(artifact="ART", logs="LOG", errors="")]},
    )
    async with app_client(models, tmp_path, monkeypatch) as c:
        await c.post("/submit", json={"thread_id": "ok-done", "message": "需求"})
        r = await c.post("/approve", json={"thread_id": "ok-done", "action": "approve"})
        body = r.json()
        assert body["status"] == "done"
        assert "force_stop" not in body


def test_stopped_status_is_in_reported_statuses():
    """``stopped`` 是新的终态字，别只改一半：响应/插件都要能读它。"""
    assert server._format_done_response({"force_stop": True, "stop_reason": "r"})["status"] == "stopped"
    assert server._format_done_response({})["status"] == "done"


async def test_stream_done_event_marks_stopped_runs(tmp_path):
    """SSE 的 done 事件同样要能区分终止与跑完。"""
    from langgraph.checkpoint.memory import InMemorySaver
    from graph import build_graph

    models = _models()
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "sse-stop"}}
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, cfg)

    frames = []
    async for frame in server.stream_graph_events(graph, Command(resume={"action": "stop"}), "sse-stop"):
        frames.append(frame)

    done = next(f for f in frames if f.startswith("event: done"))
    payload = json.loads(done.split("data: ", 1)[1])
    assert payload["status"] == "stopped"
    assert "human_approval" in payload["stop_reason"]
