"""线程执行权（per-thread 锁）与非中断节点恢复语义。

三件事在这里钉住：

1. **执行权互斥**：同一条 ``thread_id`` 上同时只能有一条请求在驱动图，
   第二条立即 409 ``thread_busy``（不排队、不等待）；``/stop`` 不进执行锁，
   线程 running 时也必须能写 ``force_stop``。
2. **非中断节点不是断点**：上一轮调用中途结束的线程，``next`` 指向
   ``gpt_review`` 这类工作节点，``/approve`` 与 ``/resume-workflow`` 必须
   拒绝（resume 值无处消费），恢复入口是 ``POST /retry``。
3. **配置写入互斥与字段对齐**：``PATCH /config/models`` 支持新三字段
   （reasoning_effort / disable_thinking / request_timeout）。
"""

import asyncio

import httpx
import pytest

import server
from fakes import FakeModels
from schemas import ExecutionReport, Plan, PlanStep, Review, RevisedPlan
from test_server_api import _plan, _review, app_client


def _planning_models(gpt_review=None, **extra) -> FakeModels:
    """规划一轮后停在 gpt_review：Review 队列可脚本化。

    deepseek 默认给足 ``ExecutionReport``、gpt 给足 ``RevisedPlan``，这样
    放行后能一路跑到终态而不是半路撞上"脚本响应已耗尽"。
    """
    return FakeModels(
        gemini=[_plan()],
        gpt={
            Review: list(gpt_review or [_review("none")]),
            RevisedPlan: [RevisedPlan(feedback="达标", patches=[], acceptance=["x"])],
        },
        deepseek=extra.get(
            "deepseek",
            {ExecutionReport: [ExecutionReport(artifact="ART", logs="LOG", errors="")]},
        ),
    )


@pytest.fixture
async def client(tmp_path, monkeypatch):
    models = _planning_models()
    async with app_client(models, tmp_path, monkeypatch) as c:
        yield c, models


# ------------------------------------------------- 非中断节点：拒绝 approve/resume


async def test_approve_on_non_interrupt_node_is_refused(tmp_path, monkeypatch):
    """停在 gpt_review 的线程不能拿 approve 去 resume，要指向 /retry。"""
    models = _planning_models(gpt_review=[RuntimeError("模型 502")])
    async with app_client(models, tmp_path, monkeypatch) as c:
        failed = await c.post("/submit", json={"thread_id": "half-1", "message": "需求"})
        assert failed.status_code == 502

        state = (await c.get("/state/half-1")).json()
        assert state["next"] == ["gpt_review"]
        assert state["pending_approval"] is False, "工作节点不是审批断点"
        assert state["approval_stage"] == "unknown"

        refused = await c.post("/approve", json={"thread_id": "half-1", "action": "approve"})
        assert refused.status_code == 409
        body = refused.json()
        assert body["code"] == "not_an_interrupt"
        assert body["next"] == ["gpt_review"]
        assert "/retry" in body["detail"]

        # 拒绝不得推进图：断点原样还在
        assert (await c.get("/state/half-1")).json()["next"] == ["gpt_review"]


async def test_resume_workflow_on_non_interrupt_node_is_refused(tmp_path, monkeypatch):
    models = _planning_models(gpt_review=[RuntimeError("模型 502")])
    async with app_client(models, tmp_path, monkeypatch) as c:
        await c.post("/submit", json={"thread_id": "half-2", "message": "需求"})
        refused = await c.post(
            "/resume-workflow",
            json={"thread_id": "half-2", "resume": {"action": "approve", "approved": True}},
        )
        assert refused.status_code == 409
        assert refused.json()["code"] == "not_an_interrupt"


async def test_submit_and_stream_on_non_interrupt_node_are_refused(tmp_path, monkeypatch):
    models = _planning_models(gpt_review=[RuntimeError("模型 502")])
    async with app_client(models, tmp_path, monkeypatch) as c:
        await c.post("/submit", json={"thread_id": "half-3", "message": "需求"})

        again = await c.post("/submit", json={"thread_id": "half-3", "message": "新需求"})
        assert again.status_code == 409
        assert again.json()["code"] == "not_an_interrupt"

        stream = await c.post("/stream-workflow", json={"thread_id": "half-3", "message": "新需求"})
        assert stream.status_code == 409
        assert stream.json()["code"] == "not_an_interrupt"


# ----------------------------------------------------------- /retry 恢复重跑


async def test_retry_resumes_from_non_interrupt_node(tmp_path, monkeypatch):
    """上一轮 gpt_review 抛错后，/retry 从断点重跑并把流程推到下一断点。"""
    models = _planning_models(gpt_review=[RuntimeError("模型 502"), _review("none")])
    async with app_client(models, tmp_path, monkeypatch) as c:
        await c.post("/submit", json={"thread_id": "retry-1", "message": "需求"})
        assert (await c.get("/state/retry-1")).json()["next"] == ["gpt_review"]

        r = await c.post("/retry", json={"thread_id": "retry-1"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == "pending_approval"
        assert body["stage"] == "human_approval"

        state = (await c.get("/state/retry-1")).json()
        assert state["next"] == ["human_approval"]
        assert state["pending_approval"] is True


async def test_retry_on_unknown_thread_is_404(client):
    c, _ = client
    r = await c.post("/retry", json={"thread_id": "retry-unknown"})
    assert r.status_code == 404


async def test_retry_on_finished_thread_is_409(tmp_path, monkeypatch):
    models = _planning_models()
    async with app_client(models, tmp_path, monkeypatch) as c:
        await c.post("/submit", json={"thread_id": "retry-done", "message": "需求"})
        done = await c.post("/approve", json={"thread_id": "retry-done", "action": "approve"})
        assert done.json()["status"] == "done"

        r = await c.post("/retry", json={"thread_id": "retry-done"})
        assert r.status_code == 409
        assert r.json()["next"] == []


async def test_retry_on_human_interrupt_is_refused(client):
    """停在人工断点上不能拿 /retry 绕过审批。"""
    c, _ = client
    await c.post("/submit", json={"thread_id": "retry-human", "message": "需求"})
    r = await c.post("/retry", json={"thread_id": "retry-human"})
    assert r.status_code == 409
    assert r.json()["code"] == "awaiting_human"
    assert r.json()["next"] == ["human_approval"]


# --------------------------------------------------------------- per-thread 锁


async def test_submit_while_thread_busy_returns_409(client):
    c, _ = client
    token = await server._hold_thread("busy-1")
    assert token is not None
    try:
        r = await c.post("/submit", json={"thread_id": "busy-1", "message": "需求"})
        assert r.status_code == 409
        body = r.json()
        assert body["code"] == "thread_busy"
        assert "busy-1" in body["detail"]
        assert "/stop" in body["detail"]
    finally:
        server._release_thread("busy-1", token)


async def test_approve_and_stream_workflow_while_thread_busy_return_409(client):
    c, _ = client
    await c.post("/submit", json={"thread_id": "busy-2", "message": "需求"})

    token = await server._hold_thread("busy-2")
    assert token is not None
    try:
        approve = await c.post("/approve", json={"thread_id": "busy-2", "action": "approve"})
        assert approve.status_code == 409
        assert approve.json()["code"] == "thread_busy"

        resume = await c.post(
            "/resume-workflow",
            json={"thread_id": "busy-2", "resume": {"action": "approve", "approved": True}},
        )
        assert resume.status_code == 409
        assert resume.json()["code"] == "thread_busy"

        stream = await c.post("/stream-workflow", json={"thread_id": "busy-2", "message": "需求"})
        # busy-2 停在人工断点上：断点拒绝对 thread_busy 有优先级（先看有没有
        # 待恢复的断点，再看执行权），这里钉的正是这个顺序。
        assert stream.status_code == 409
        assert stream.json()["code"] == "awaiting_human"
    finally:
        server._release_thread("busy-2", token)

    # 锁放开后同一条线程照常可用
    ok = await c.post("/approve", json={"thread_id": "busy-2", "action": "approve"})
    assert ok.status_code == 200, ok.text
    assert ok.json()["status"] == "done"


async def test_stream_workflow_while_thread_busy_returns_409(client):
    """没有任何断点的线程被占用时，/stream-workflow 一样立即 409。"""
    c, _ = client
    token = await server._hold_thread("busy-2b")
    assert token is not None
    try:
        stream = await c.post("/stream-workflow", json={"thread_id": "busy-2b", "message": "需求"})
        assert stream.status_code == 409
        assert stream.json()["code"] == "thread_busy"
    finally:
        server._release_thread("busy-2b", token)


async def test_stop_is_not_blocked_by_execution_lock(client, monkeypatch):
    """``/stop`` 不进执行锁：线程 running 时也必须能写 force_stop。"""
    c, _ = client
    await c.post("/submit", json={"thread_id": "busy-3", "message": "需求"})

    token = await server._hold_thread("busy-3")
    assert token is not None
    try:
        r = await c.post("/stop", json={"thread_id": "busy-3", "reason": "不做了"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == "stopped"
        assert body["force_stop"] is True
        assert body["model_calls"] == 0
    finally:
        server._release_thread("busy-3", token)


async def test_state_reports_running_flag(client):
    c, _ = client
    token = await server._hold_thread("busy-4")
    assert token is not None
    try:
        r = await c.get("/state/busy-4")
        assert r.json()["running"] is True
    finally:
        server._release_thread("busy-4", token)
    assert (await c.get("/state/busy-4")).json()["running"] is False


async def test_execution_lock_is_released_after_request(client):
    """一次正常请求结束后执行权归零，不能把线程锁死。"""
    c, _ = client
    await c.post("/submit", json={"thread_id": "busy-5", "message": "需求"})
    assert server.thread_busy("busy-5") is False
    await c.post("/approve", json={"thread_id": "busy-5", "action": "approve"})
    assert server.thread_busy("busy-5") is False


async def test_reset_thread_state_clears_locks(client):
    c, _ = client
    token = await server._hold_thread("busy-6")
    assert token is not None
    assert "busy-6" in server.ACTIVE_THREADS

    server._reset_thread_state()

    assert "busy-6" not in server.ACTIVE_THREADS
    assert "busy-6" not in server._THREAD_LOCKS
    r = await c.post("/submit", json={"thread_id": "busy-6", "message": "需求"})
    assert r.status_code == 200, r.text
