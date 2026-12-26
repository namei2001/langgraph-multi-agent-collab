"""Phase 1b：in-flight /stop 契约测试（v1.3.0）。

覆盖：

- slow active node 期间 ``/stop`` 立即 200（``in_flight``/``force_stop``/
  ``stop_status=requested``/``model_calls=0``），``/state`` 报 ``requested`` +
  ``running=true``；
- 节点让出后由唯一执行权持有者在释放锁之前补写 ``force_stop``，``/state`` 转
  ``stopped``，且 ``next`` 保留为未被启动的下一节点（不被 as_node 推进/清空）；
- ``/stream-workflow`` SSE 路径同样生效，收尾在补写之后才发 ``done`` 帧；
- deferred 补写失败：``/state`` 报 ``persistence_failed`` + 脱敏 ``stop_error``，
  并打印结构化错误日志；SSE 推 error 帧而不是假报 stopped；
- outer 取消（客户端断连）不提前释放执行权：inner 继续跑到下一断点，期间他人
  无法抢占执行权；
- ``_reset_thread_state`` 清空全部新增 registry；``_run_graph_protected`` 建 task
  失败时归还 token。
"""

import asyncio
import json
import threading
from contextlib import asynccontextmanager

import httpx
import pytest

import graph as graph_mod
import server
from fakes import FakeModels
from schemas import Plan, PlanStep, Review


def _plan(version: int = 1) -> Plan:
    return Plan(
        version=version,
        goal="实现订单扣减",
        approach="分布式锁",
        steps=[PlanStep(step_id="S1", step="实现", detail="加锁")],
        acceptance=["无超卖"],
        risks=[],
    )


def _review(scope: str = "none", approved: bool = True) -> Review:
    return Review(approved=approved, revision_scope=scope, issues=[], summary="审核")


def _models() -> FakeModels:
    return FakeModels(
        gemini=[_plan()],
        gpt={Review: [_review("none")]},
        deepseek={},
    )


@asynccontextmanager
async def app_client(models: FakeModels, tmp_path, monkeypatch, sandbox=None):
    """与 test_server_api.app_client 同构：真实 lifespan + sqlite 临时文件。"""
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "api.db"))
    monkeypatch.setenv("CHECKPOINTER_BACKEND", "sqlite")
    monkeypatch.setattr(server, "build_sandbox", lambda _cfg: sandbox)

    server.app.state.model_factory = lambda _cfg: models.as_tuple()
    server._reset_thread_state()
    try:
        async with server.app.router.lifespan_context(server.app):
            transport = httpx.ASGITransport(app=server.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
                yield c
    finally:
        try:
            delattr(server.app.state, "model_factory")
        except (AttributeError, KeyError):
            pass
        server.app.state.model_errors = {}
        server.app.state.models_error = None
        server._reset_thread_state()


def _parse_sse(text: str) -> list[dict]:
    events = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        event, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: "):
                data = line[len("data: "):]
        if event:
            events.append({"event": event, "data": json.loads(data) if data else None})
    return events


def _slow_structured(real, entered: threading.Event, release: threading.Event, schema_cls):
    """让第一次 schema_cls 的结构化调用阻塞在 threading.Event 上。

    节点函数是同步的、由 LangGraph 在工作线程里执行，因此这里阻塞的是工作
    线程，不阻塞事件循环——测试主流程照样能发 /stop。
    """

    def slow(model, schema, messages, *args, **kwargs):
        if schema is schema_cls and not entered.is_set():
            entered.set()
            release.wait(15)
        return real(model, schema, messages, *args, **kwargs)

    return slow


async def _wait_thread_idle(thread_id: str, timeout: float = 15.0) -> None:
    """等 inner task 收尾、执行权释放（只读轮询，带超时）。"""
    deadline = asyncio.get_event_loop().time() + timeout
    while server.thread_busy(thread_id):
        if asyncio.get_event_loop().time() > deadline:
            raise AssertionError(f"thread {thread_id} 在 {timeout}s 内没有释放执行权")
        await asyncio.sleep(0.02)


# ---------------------------------------------------------------- 同步 /submit


async def test_stop_while_node_active_is_requested_then_persists(tmp_path, monkeypatch):
    models = _models()
    entered = threading.Event()
    release = threading.Event()
    real = graph_mod.invoke_structured
    monkeypatch.setattr(
        graph_mod, "invoke_structured", _slow_structured(real, entered, release, Plan)
    )

    async with app_client(models, tmp_path, monkeypatch) as c:
        submit = asyncio.create_task(
            c.post("/submit", json={"thread_id": "inflight-1", "message": "实现订单扣减"})
        )
        try:
            assert await asyncio.to_thread(entered.wait, 10), "gemini_plan 没进到模型调用"
            # 节点仍在跑：此时 /stop 必须立即 200 并登记请求，而不是碰 checkpoint。
            stop = await c.post("/stop", json={"thread_id": "inflight-1", "reason": "operator stop"})
            assert stop.status_code == 200
            body = stop.json()
            assert body["in_flight"] is True
            assert body["force_stop"] is True
            assert body["stop_status"] == "requested"
            assert body["model_calls"] == 0

            state_during = (await c.get("/state/inflight-1")).json()
            assert state_during["stop_status"] == "requested"
            assert state_during["running"] is True

            release.set()
            resp = await asyncio.wait_for(submit, 20)
            assert resp.status_code == 200
            done = resp.json()
            assert done["status"] == "stopped"
            assert done["force_stop"] is True
            assert done["stop_reason"] == "operator stop"

            state_after = (await c.get("/state/inflight-1")).json()
            assert state_after["running"] is False
            assert state_after["stop_status"] == "stopped"
            assert state_after["values"]["force_stop"] is True
            assert state_after["values"]["approval_state"] == "stopped"
            assert state_after["values"]["stop_reason"] == "operator stop"
            # drain 停在节点边界：已完成 gemini_plan，next 保留为未启动的 gpt_review。
            assert state_after["next"] == ["gpt_review"]
            # 后续节点不应被启动：GPT 审核队列仍在，没被消费。
            assert models.gpt.call_count == 0
            assert "inflight-1" not in server.ACTIVE_TASKS
            assert "inflight-1" not in server.STOP_REQUESTED
        finally:
            release.set()
            if not submit.done():
                submit.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await submit


# ---------------------------------------------------------------- SSE 路径


async def test_stream_workflow_inflight_stop_emits_stopped_done(tmp_path, monkeypatch):
    models = _models()
    entered = threading.Event()
    release = threading.Event()
    real = graph_mod.invoke_structured
    monkeypatch.setattr(
        graph_mod, "invoke_structured", _slow_structured(real, entered, release, Plan)
    )

    async with app_client(models, tmp_path, monkeypatch) as c:
        stream_task = asyncio.create_task(
            c.post("/stream-workflow", json={"thread_id": "stream-1", "message": "实现订单扣减"})
        )
        try:
            assert await asyncio.to_thread(entered.wait, 10), "gemini_plan 没进到模型调用"
            stop = await c.post("/stop", json={"thread_id": "stream-1", "reason": "sse stop"})
            assert stop.status_code == 200
            assert stop.json()["stop_status"] == "requested"
            assert stop.json()["in_flight"] is True

            release.set()
            resp = await asyncio.wait_for(stream_task, 20)
            events = _parse_sse(resp.text)
            done = [e for e in events if e["event"] == "done"]
            assert done, f"缺少 done 帧：{events!r}"
            assert done[-1]["data"]["status"] == "stopped"
            assert done[-1]["data"]["stop_reason"] == "sse stop"
            # 补写失败时不应有 stopped 的 done；正常路径下也不该出现 error 帧。
            assert not [e for e in events if e["event"] == "error"]

            state = (await c.get("/state/stream-1")).json()
            assert state["stop_status"] == "stopped"
            assert state["values"]["force_stop"] is True
            assert state["next"] == ["gpt_review"]
        finally:
            release.set()
            if not stream_task.done():
                stream_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await stream_task


# ---------------------------------------------------------------- 补写失败


async def test_deferred_stop_persistence_failure_is_observable(tmp_path, monkeypatch, capsys):
    models = _models()
    entered = threading.Event()
    release = threading.Event()
    real = graph_mod.invoke_structured
    monkeypatch.setattr(
        graph_mod, "invoke_structured", _slow_structured(real, entered, release, Plan)
    )

    async with app_client(models, tmp_path, monkeypatch) as c:
        graph = server.app.state.graph

        async def broken_aupdate(config, values=None, **kwargs):
            raise RuntimeError("stop 写盘失败：模拟 checkpointer 只读")

        monkeypatch.setattr(graph, "aupdate_state", broken_aupdate)

        submit = asyncio.create_task(
            c.post("/submit", json={"thread_id": "fail-1", "message": "实现订单扣减"})
        )
        try:
            assert await asyncio.to_thread(entered.wait, 10)
            stop = await c.post("/stop", json={"thread_id": "fail-1", "reason": "will fail"})
            assert stop.status_code == 200
            assert stop.json()["stop_status"] == "requested"

            release.set()
            resp = await asyncio.wait_for(submit, 20)
            # 补写失败不能假报 stopped：进行中的 submit 响应只反映本轮 drain 后的真实快照。
            assert resp.json().get("status") != "stopped" or resp.json().get("stop_reason") != "will fail"
            await _wait_thread_idle("fail-1")

            state = (await c.get("/state/fail-1")).json()
            assert state["stop_status"] == "persistence_failed"
            err = state["stop_error"]
            assert err["type"] == "RuntimeError"
            assert "stop 写盘失败" in err["summary"]
            assert err["at"]

            out = capsys.readouterr().out
            assert "stop_persistence_failed" in out
            assert "deferred_stop_persistence" in out
            assert "fail-1" in out
        finally:
            release.set()
            if not submit.done():
                submit.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await submit


# ---------------------------------------------------------------- outer 取消


async def test_outer_cancel_does_not_release_lock_before_inner_finishes(tmp_path, monkeypatch):
    models = _models()
    entered = threading.Event()
    release = threading.Event()
    real = graph_mod.invoke_structured
    monkeypatch.setattr(
        graph_mod, "invoke_structured", _slow_structured(real, entered, release, Plan)
    )

    async with app_client(models, tmp_path, monkeypatch) as c:
        submit = asyncio.create_task(
            c.post("/submit", json={"thread_id": "cancel-1", "message": "实现订单扣减"})
        )
        try:
            assert await asyncio.to_thread(entered.wait, 10)
            submit.cancel()
            with pytest.raises(asyncio.CancelledError):
                await submit

            # outer 已取消，inner 仍在跑：执行权必须还锁着。
            assert server.thread_busy("cancel-1") is True
            state_running = (await c.get("/state/cancel-1")).json()
            assert state_running["running"] is True

            busy = await c.post(
                "/submit", json={"thread_id": "cancel-1", "message": "重复提交"}
            )
            assert busy.status_code == 409

            release.set()
            await _wait_thread_idle("cancel-1")

            state_after = (await c.get("/state/cancel-1")).json()
            assert state_after["running"] is False
            # inner 没被取消打断：图跑到下一个断点（gpt_review → human_approval）。
            assert state_after["next"] == ["human_approval"]
            assert models.gpt.call_count == 1
        finally:
            release.set()
            if not submit.done():
                submit.cancel()


# ---------------------------------------------------------------- 清理与建 task 失败


async def test_reset_thread_state_clears_new_registries():
    control = object()
    server.STOP_REQUESTED["t-1"] = "why"
    server.ACTIVE_TASKS["t-1"] = object()
    server._ACTIVE_CONTROLS["t-1"] = control
    server.STOP_ERRORS["t-1"] = {"type": "E", "summary": "s", "at": "2026-01-01T00:00:00+00:00"}
    server._reset_thread_state()
    assert server.STOP_REQUESTED == {}
    assert server.ACTIVE_TASKS == {}
    assert server._ACTIVE_CONTROLS == {}
    assert server.STOP_ERRORS == {}


async def test_run_graph_protected_returns_token_when_inner_task_creation_fails(monkeypatch):
    token = await server._hold_thread("create-fail-1")
    assert token is not None
    assert server.ACTIVE_THREADS == {"create-fail-1"}

    def boom(*_args, **_kwargs):
        raise RuntimeError("无法创建 inner task")

    monkeypatch.setattr(asyncio, "ensure_future", boom)
    with pytest.raises(RuntimeError):
        await server._run_graph_protected(
            "create-fail-1", object(), {"configurable": {"thread_id": "create-fail-1"}},
            lambda _control: None, token=token,
        )
    # 建 task 失败：token 必须归还，不能把线程卡成永远 busy。
    assert server.thread_busy("create-fail-1") is False
    server._reset_thread_state()
