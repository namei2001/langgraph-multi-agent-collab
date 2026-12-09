"""控制面 ``/stop``：与上游模型调用彻底解耦。

这个文件回答一个问题：**上游超时的时候，停止指令还能不能送到？**

改造前的现场是：停在 ``retry_exhausted_interrupt`` 的线程，人工下 stop 走的是
``/approve``，恢复后图要先把该节点剩余逻辑跑完、再按路由分流；如果那之前排着
一次模型调用，而它正卡在 ``502 OpenAITimeoutError`` 上，停止就永远等不到返回。
所以这里的断言不是"返回体好看"，而是**一次 ``ainvoke`` 都不许发生**。
"""

import time

import httpx
import pytest

import server
from fakes import FakeModels
from schemas import ExecutionReport, RevisedPlan, Review
from test_server_api import _escalation_models, _plan, _review, app_client


@pytest.fixture
async def client(tmp_path, monkeypatch):
    """本文件默认的"停在 human_approval"客户端（夹具在模块间不共享引用）。"""
    models = FakeModels(
        gemini=[_plan()],
        gpt={Review: [_review("none")]},
        deepseek={ExecutionReport: []},
    )
    async with app_client(models, tmp_path, monkeypatch) as c:
        yield c, models


class _NoInvokeGraph:
    """把 ``ainvoke`` 换成"一调就炸"的代理，其余方法原样转发。

    用它替换 ``app.state.graph`` 后，只要 ``/stop`` 还敢 resume 图，
    测试就会立刻失败——这比"看耗时短不短"可靠得多。
    """

    def __init__(self, inner):
        self._inner = inner
        self.ainvoke_calls = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    async def ainvoke(self, *args, **kwargs):  # pragma: no cover - 触达即失败
        self.ainvoke_calls += 1
        raise AssertionError("/stop 不允许恢复图执行：停止路径必须与模型调用解耦")

    async def astream(self, *args, **kwargs):  # pragma: no cover - 触达即失败
        self.ainvoke_calls += 1
        raise AssertionError("/stop 不允许触发流式执行")


async def _submitted(tmp_path, monkeypatch, *, models=None, thread_id="stop-1"):
    """提交一条停在 ``human_approval`` 的线程，返回 (client, models)。"""
    models = models or FakeModels(
        gemini=[_plan()],
        gpt={Review: [_review("none")]},
        deepseek={},
    )
    ctx = app_client(models, tmp_path, monkeypatch)
    client = await ctx.__aenter__()
    await client.post("/submit", json={"thread_id": thread_id, "message": "需求"})
    return ctx, client, models


def _model_call_total(models: FakeModels) -> int:
    return models.gemini.call_count + models.gpt.call_count + models.deepseek.call_count


# ---------------------------------------------------------------- 基本语义


async def test_stop_on_pending_thread_clears_next_without_any_model_call(tmp_path, monkeypatch):
    ctx, c, models = await _submitted(tmp_path, monkeypatch)
    try:
        before = (await c.get("/state/stop-1")).json()
        assert before["next"] == ["human_approval"]
        calls_before = _model_call_total(models)

        r = await c.post("/stop", json={"thread_id": "stop-1", "reason": "方向不对"})

        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "stopped"
        assert body["already_stopped"] is False
        assert body["released_from"] == ["human_approval"]
        assert body["next"] == [], "写入后不应再有待执行节点"
        assert body["force_stop"] is True
        assert body["model_calls"] == 0
        assert _model_call_total(models) == calls_before, "停止路径不许碰任何模型"
    finally:
        await ctx.__aexit__(None, None, None)


async def test_stop_survives_upstream_timeout_because_it_never_resumes(tmp_path, monkeypatch):
    """上游超时场景：图一 resume 就会炸，``/stop`` 仍须成功置位。"""
    ctx, c, models = await _submitted(tmp_path, monkeypatch, thread_id="stop-timeout")
    try:
        proxy = _NoInvokeGraph(server.app.state.graph)
        monkeypatch.setattr(server.app.state, "graph", proxy, raising=False)

        started = time.monotonic()
        r = await c.post("/stop", json={"thread_id": "stop-timeout", "reason": "上游 502"})
        elapsed = time.monotonic() - started

        assert r.status_code == 200
        assert r.json()["force_stop"] is True
        assert proxy.ainvoke_calls == 0
        # 纯状态写入，不该出现"等一次模型超时"量级的耗时
        assert elapsed < 2.0

        state = (await c.get("/state/stop-timeout")).json()
        assert state["next"] == []
        assert state["values"]["force_stop"] is True
        assert state["values"]["stop_reason"] == "上游 502"
    finally:
        await ctx.__aexit__(None, None, None)


async def test_stop_is_idempotent(tmp_path, monkeypatch):
    """重复 stop 不报错、也不重复写入，如实回显已停。"""
    ctx, c, _ = await _submitted(tmp_path, monkeypatch, thread_id="stop-twice")
    try:
        first = (await c.post("/stop", json={"thread_id": "stop-twice"})).json()
        assert first["already_stopped"] is False

        second = (await c.post("/stop", json={"thread_id": "stop-twice"})).json()
        assert second["status"] == "stopped"
        assert second["already_stopped"] is True
        assert second["next"] == []
    finally:
        await ctx.__aexit__(None, None, None)


async def test_stop_releases_escalation_thread(tmp_path, monkeypatch):
    """挂在 ``human_escalation`` 的线程同样能被控制面终止。"""
    async with app_client(_escalation_models(), tmp_path, monkeypatch) as c:
        await c.post("/submit", json={"thread_id": "stop-esc", "message": "需求"})
        await c.post("/approve", json={"thread_id": "stop-esc", "action": "approve"})

        state = (await c.get("/state/stop-esc")).json()
        assert state["next"] == ["human_escalation"]

        body = (await c.post("/stop", json={"thread_id": "stop-esc"})).json()
        assert body["released_from"] == ["human_escalation"]
        assert body["next"] == []
        # 人工确实 approve 过（human_action=approve），所以阶段是 approved；
        # 关键是它不再报"还在等人工"，否则控制台会显示一个永远转不完的等待态。
        assert body["approval_stage"] != "awaiting_human"


async def test_stop_on_unknown_thread_returns_404(client):
    """没有这条线程就如实说没有，不伪造一次"已停止"。"""
    c, _ = client
    r = await c.post("/stop", json={"thread_id": "ghost-stop"})
    assert r.status_code == 404
    assert "不存在" in r.json()["detail"]


async def test_stop_requires_thread_id(client):
    c, _ = client
    r = await c.post("/stop", json={"reason": "没有 thread_id"})
    assert r.status_code == 422


async def test_stop_after_thread_finished_still_records_force_stop(tmp_path, monkeypatch):
    """线程已跑到终态时没有挂起点：写入 plain force_stop，不伪造节点产出。"""
    models = FakeModels(
        gemini=[_plan()],
        gpt={
            Review: [_review("none")],
            RevisedPlan: [RevisedPlan(feedback="达标", patches=[], acceptance=["x"])],
        },
        deepseek={ExecutionReport: [ExecutionReport(artifact="ART", logs="LOG", errors="")]},
    )
    async with app_client(models, tmp_path, monkeypatch) as c:
        await c.post("/submit", json={"thread_id": "stop-done", "message": "需求"})
        done = (await c.post("/approve", json={"thread_id": "stop-done", "action": "approve"})).json()
        assert done["status"] == "done", done

        body = (await c.post("/stop", json={"thread_id": "stop-done"})).json()
        assert body["status"] == "stopped"
        assert body["force_stop"] is True
        assert body["next"] == []
        assert body["released_from"] == []


async def test_stop_returns_502_when_state_write_fails(tmp_path, monkeypatch):
    """写入本身失败时必须报出来，不能假装停成功。"""
    ctx, c, _ = await _submitted(tmp_path, monkeypatch, thread_id="stop-broken")
    try:
        inner = server.app.state.graph

        class _BrokenWrite:
            """只让 ``aupdate_state`` 失败，读状态仍走真实实现。"""

            def __getattr__(self, name):
                return getattr(inner, name)

            async def aupdate_state(self, *args, **kwargs):
                raise RuntimeError("checkpointer 只读")

        monkeypatch.setattr(server.app.state, "graph", _BrokenWrite(), raising=False)

        r = await c.post("/stop", json={"thread_id": "stop-broken"})
        assert r.status_code == 502
        assert "checkpointer 只读" in r.json()["detail"]

        # 失败的写入不能留下"已停止"的假象
        state = (await c.get("/state/stop-broken")).json()
        assert state["next"] == ["human_approval"]
        assert not state["values"].get("force_stop")
    finally:
        await ctx.__aexit__(None, None, None)


async def test_stop_does_not_advance_the_graph(tmp_path, monkeypatch):
    """停止后线程仍停在原节点上，只是被标了 force_stop——不推进、不伪造进展。"""
    ctx, c, models = await _submitted(tmp_path, monkeypatch, thread_id="stop-frozen")
    try:
        calls_before = _model_call_total(models)
        await c.post("/stop", json={"thread_id": "stop-frozen"})
        state = (await c.get("/state/stop-frozen")).json()
        # 人工节点已被消费掉（next 清空），但方案本身没被改写
        assert state["next"] == []
        assert state["values"]["plan"]["version"] == 1
        assert state["values"]["force_stop"] is True
        assert _model_call_total(models) == calls_before
    finally:
        await ctx.__aexit__(None, None, None)


async def test_approve_on_stopped_thread_is_conflict(tmp_path, monkeypatch):
    """停过的线程没有挂起点，后续 approve 应得到 409 而不是又一次推进。"""
    ctx, c, _ = await _submitted(tmp_path, monkeypatch, thread_id="stop-conflict")
    try:
        await c.post("/stop", json={"thread_id": "stop-conflict"})
        r = await c.post("/approve", json={"thread_id": "stop-conflict", "action": "approve"})
        assert r.status_code == 409
    finally:
        await ctx.__aexit__(None, None, None)
