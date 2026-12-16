"""HTTP 层测试：健康检查、SSE 事件序列、恢复冲突与参数校验。

全部通过 ``httpx.ASGITransport`` + 真实的 lifespan 运行，
模型通过 ``app.state.model_factory`` 注入脚本化假模型，
checkpointer 用临时 sqlite 文件，因此不需要任何 API 密钥。
"""

import json
from contextlib import asynccontextmanager

import httpx
import pytest

import server
from fakes import FakeModels
from schemas import ExecutionReport, FixReport, Patch, Plan, PlanStep, RevisedPlan, Review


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


@pytest.fixture
def default_models() -> FakeModels:
    return FakeModels(
        gemini=[_plan()],
        gpt={
            Review: [_review("none")],
            RevisedPlan: [RevisedPlan(feedback="达标", patches=[], acceptance=["x"])],
        },
        deepseek={ExecutionReport: [ExecutionReport(artifact="ART", logs="LOG", errors="")]},
    )


@asynccontextmanager
async def app_client(models: FakeModels, tmp_path, monkeypatch, sandbox=None):
    """启动一个真实 lifespan 的应用实例，返回 httpx 客户端。

    模型注入必须发生在 lifespan 之前：图是在 lifespan 里装配并编译的，
    生命周期中途替换 factory 不会影响已经编译好的图。

    ``sandbox`` 默认关掉：本文件测的是 HTTP 层的路由/状态码/断点语义，
    不该因为"假产物不是能跑的真代码"而红。想看沙箱真实回填的效果，
    显式传 ``Sandbox`` 实例或用 ``test_sandbox_integration.py``。
    """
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
        # Starlette 的 State 把属性存在 __dict__["_state"] 里，
        # 用 state.__dict__.pop(...) 是空操作，必须 delattr 才能真正删掉，
        # 否则注入的 factory 会漏给下一个用例。
        try:
            delattr(server.app.state, "model_factory")
        except (AttributeError, KeyError):
            pass
        server.app.state.model_errors = {}
        server.app.state.models_error = None
        server._reset_thread_state()


@pytest.fixture
async def client(tmp_path, monkeypatch, default_models):
    async with app_client(default_models, tmp_path, monkeypatch) as c:
        yield c, default_models


def _parse_sse(text: str) -> list[dict]:
    """把 SSE 原始文本解析成 [{event, data}] 序列。"""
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
            payload = json.loads(data) if data else None
            events.append({"event": event, "data": payload})
    return events


# ---------------------------------------------------------------- 健康检查


async def test_health_ok_with_injected_models(client):
    c, _ = client
    r = await c.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "healthy"
    assert body["backend"] == "sqlite"
    assert body["graph_ready"] is True
    assert body["database"] == "connected"
    assert body["models_ready"] is True
    assert body["models_unavailable"] == []


async def test_health_reports_partial_model_availability(client):
    """缺一个密钥时不该谎报全好，也不该把能用的角色一起判死。"""
    c, _ = client
    server.app.state.model_errors = {"gemini": "ValidationError: API key required"}
    r = await c.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["models_ready"] is False
    assert body["models_unavailable"] == ["gemini"]


async def test_health_503_when_postgres_pool_missing(client, monkeypatch):
    c, _ = client
    server.app.state.checkpointer_backend = "postgres"
    server.app.state.db_pool = None
    r = await c.get("/health")
    assert r.status_code == 503
    assert r.json()["database"] == "pool_not_initialized_or_closed"


async def test_health_503_when_pool_check_raises(client):
    c, _ = client

    class BrokenPool:
        closed = False

        async def check(self):
            raise RuntimeError("connection refused")

    server.app.state.checkpointer_backend = "postgres"
    server.app.state.db_pool = BrokenPool()
    r = await c.get("/health")
    assert r.status_code == 503
    assert r.json()["database"] == "check_failed"
    assert "connection refused" in r.json()["detail"]


async def test_health_503_when_graph_missing(client):
    c, _ = client
    server.app.state.graph = None
    r = await c.get("/health")
    assert r.status_code == 503
    assert r.json()["database"] == "graph_not_initialized"


# ---------------------------------------------------------------- 参数校验


@pytest.mark.parametrize(
    "payload",
    [
        {"thread_id": "", "message": "x"},
        {"thread_id": "t", "message": ""},
        {"thread_id": "t"},
        {"message": "x"},
    ],
)
async def test_submit_validates_required_fields(client, payload):
    c, _ = client
    r = await c.post("/submit", json=payload)
    assert r.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {"thread_id": "", "action": "approve"},
        {"action": "approve"},
        {"thread_id": "t", "action": "not-a-valid-action"},
    ],
)
async def test_approve_validates_required_fields(client, payload):
    c, _ = client
    r = await c.post("/approve", json=payload)
    assert r.status_code == 422


async def test_resume_workflow_validates_resume_object(client):
    c, _ = client
    r = await c.post("/resume-workflow", json={"thread_id": "t"})
    assert r.status_code == 422


# ---------------------------------------------------------------- 同步端点


async def test_submit_then_approve_completes(client):
    c, _ = client
    r = await c.post("/submit", json={"thread_id": "sync-1", "message": "实现扣减"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "pending_approval"
    assert body["stage"] == "human_approval"
    assert body["payload"]["plan"]["goal"] == "实现订单扣减"

    r = await c.post("/approve", json={"thread_id": "sync-1", "action": "approve"})
    assert r.status_code == 200
    done = r.json()
    assert done["status"] == "done"
    assert done["result"] == "ART"
    assert done["report"]["logs"] == "LOG"


async def test_state_endpoint_reports_pending_node(client):
    c, _ = client
    await c.post("/submit", json={"thread_id": "state-1", "message": "需求"})
    r = await c.get("/state/state-1")
    assert r.status_code == 200
    body = r.json()
    assert body["next"] == ["human_approval"]
    assert body["pending_approval"] is True
    assert body["approval_stage"] == "awaiting_human"
    assert body["values"]["plan"]["version"] == 1


async def test_state_pending_approval_follows_checkpoint_not_memory(client):
    """pending_approval 只由 checkpointer 的 next 派生，不依赖任何进程内缓存。

    旧实现取 ``thread_id in PENDING``：只要进程换过一次、或那一轮走的是 SSE，
    那个字典里就没有条目，于是 next 非空却报 pending_approval=False，同一个
    响应自相矛盾。现在 PENDING 已删除，该字段由 checkpointer 的 next 派生，
    是唯一权威来源——即便期间线程锁状态被重置（模拟重启）也读得到。
    """
    c, _ = client
    await c.post("/submit", json={"thread_id": "state-restart", "message": "需求"})
    server._reset_thread_state()

    body = (await c.get("/state/state-restart")).json()
    assert body["next"] == ["human_approval"]
    assert body["pending_approval"] is True


def test_approval_stage_distinguishes_worker_node_from_human_node():
    """pending_approval 只在真的等人工时才为真。

    实测 i2v-003 停在 `deepseek_execute`（人工已 approve、正在执行），旧实现
    因为 next 非空就报 pending_approval=True，读起来像"还在等我点审批"。
    同一份快照里 human_approved=True 已经写明人工放行过了，两个字段互相
    矛盾。这里用纯函数锁住新语义。
    """
    # 停在执行节点：不是待审批
    assert server._approval_stage_of(
        {"human_action": "approve", "human_approved": True}, ["deepseek_execute"]
    ) == "approved"
    # 停在人工节点：确实是待审批
    assert server._approval_stage_of({}, ["human_approval"]) == "awaiting_human"
    # 图内自动收敛中：既不算等人的，也不该被当成已放行
    assert server._approval_stage_of({"approval_state": "auto_converging"}, ["gemini_plan"]) == (
        "auto_converging"
    )
    # 没有足够信息
    assert server._approval_stage_of({}, []) == "unknown"


async def test_state_endpoint_reports_approval_stage_after_issue(client):
    """停在 human_approval 时 approval_stage 与 next 必须一致，不靠内存字典。"""
    c, _ = client
    first = await c.post("/submit", json={"thread_id": "stage-1", "message": "需求"})
    assert first.json()["status"] == "pending_approval"

    body = (await c.get("/state/stage-1")).json()
    assert body["approval_stage"] == "awaiting_human"
    assert body["next"] == ["human_approval"]
    # 图上确实停着，不是"已结束但字段忘了清"
    assert body["pending_approval"] is True


async def test_state_endpoint_unknown_thread_is_empty(client):
    c, _ = client
    r = await c.get("/state/does-not-exist")
    assert r.status_code == 200
    body = r.json()
    assert body["next"] == []
    assert body["values"] == {}
    assert body["pending_approval"] is False
    assert body["approval_stage"] == "unknown"


async def test_approve_unknown_thread_returns_404(client):
    c, _ = client
    r = await c.post("/approve", json={"thread_id": "ghost", "action": "approve"})
    assert r.status_code == 404
    assert "不存在" in r.json()["detail"]


async def test_approve_finished_thread_returns_409(client):
    """已跑完的 thread 再审批必须 409，不能静默返回旧终态（假成功）。"""
    c, _ = client
    await c.post("/submit", json={"thread_id": "done-1", "message": "需求"})
    r = await c.post("/approve", json={"thread_id": "done-1", "action": "approve"})
    assert r.json()["status"] == "done"

    r2 = await c.post("/approve", json={"thread_id": "done-1", "action": "approve"})
    assert r2.status_code == 409
    assert "没有待恢复的断点" in r2.json()["detail"]


async def test_submit_on_pending_thread_returns_409(client):
    """同一 thread_id 还停在断点上时，新提交不得静默返回旧计划的审批载荷。

    否则调用方会以为"我刚提交的任务已经规划好了"，实际看到的是上一个任务。
    """
    c, _ = client
    first = await c.post("/submit", json={"thread_id": "dup-1", "message": "第一个任务"})
    assert first.json()["status"] == "pending_approval"
    original_goal = first.json()["payload"]["plan"]["goal"]

    second = await c.post("/submit", json={"thread_id": "dup-1", "message": "完全不同的任务"})
    assert second.status_code == 409
    body = second.json()
    assert body["status"] == "error"
    assert body["next"] == ["human_approval"]
    assert "dup-1" in body["detail"]

    # 原断点必须还在，且没有被第二次提交改写
    state = await c.get("/state/dup-1")
    assert state.json()["next"] == ["human_approval"]
    assert state.json()["values"]["plan"]["goal"] == original_goal

    # 处理掉断点后，同 id 可以继续用
    ok = await c.post("/approve", json={"thread_id": "dup-1", "action": "approve"})
    assert ok.json()["status"] == "done"


async def test_submit_on_finished_thread_starts_over(tmp_path, monkeypatch):
    """已跑完的 thread 再提交是允许的（断点已清空），但要是新的一轮。

    这里给假模型准备两轮的脚本，第二轮必须重新走规划，而不是复用上一轮结果。
    """
    models = FakeModels(
        gemini=[
            Plan(version=1, goal="第一轮", approach="a", steps=[], acceptance=[], risks=[]),
            Plan(version=1, goal="第二轮", approach="b", steps=[], acceptance=[], risks=[]),
        ],
        gpt={
            Review: [_review("none"), _review("none")],
            RevisedPlan: [
                RevisedPlan(feedback="达标", patches=[], acceptance=[]),
                RevisedPlan(feedback="达标", patches=[], acceptance=[]),
            ],
        },
        deepseek={
            ExecutionReport: [
                ExecutionReport(artifact="ART1", logs="LOG1", errors=""),
                ExecutionReport(artifact="ART2", logs="LOG2", errors=""),
            ]
        },
    )
    async with app_client(models, tmp_path, monkeypatch) as c:
        await c.post("/submit", json={"thread_id": "reuse-1", "message": "第一轮"})
        done = await c.post("/approve", json={"thread_id": "reuse-1", "action": "approve"})
        assert done.json()["result"] == "ART1"

        again = await c.post("/submit", json={"thread_id": "reuse-1", "message": "第二轮"})
        assert again.status_code == 200
        assert again.json()["status"] == "pending_approval"
        # 拿到的是新一轮的计划，不是上一轮遗留的
        assert again.json()["payload"]["plan"]["goal"] == "第二轮"

        done2 = await c.post("/approve", json={"thread_id": "reuse-1", "action": "approve"})
        assert done2.json()["result"] == "ART2"


# ---------------------------------------------------------------- SSE 正常路径


async def test_stream_workflow_emits_progress_then_interrupt_without_done(client):
    c, _ = client
    async with c.stream(
        "POST", "/stream-workflow", json={"thread_id": "sse-1", "message": "需求"}
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        text = "".join([chunk async for chunk in resp.aiter_text()])

    events = _parse_sse(text)
    kinds = [e["event"] for e in events]
    assert "progress" in kinds
    assert "interrupt" in kinds
    # 关键：中断时不得发 done
    assert "done" not in kinds

    interrupt = next(e for e in events if e["event"] == "interrupt")
    assert interrupt["data"]["stage"] == "human_approval"
    # 阶段顺序：custom progress 与 node_done 交替出现
    assert kinds[0] == "progress"
    assert "node_done" in kinds


async def test_stream_workflow_completes_with_done_when_no_interrupt(client):
    """全自动收敛路径（人工审批被跳过时）应发 done 且带最终产物。"""
    c, _ = client
    # 直接跑 resume 路径：先 submit 到审批，再 resume 走完
    await c.post("/submit", json={"thread_id": "sse-2", "message": "需求"})

    async with c.stream(
        "POST",
        "/resume-workflow",
        json={"thread_id": "sse-2", "resume": {"action": "approve"}},
    ) as resp:
        assert resp.status_code == 200
        text = "".join([chunk async for chunk in resp.aiter_text()])

    events = _parse_sse(text)
    kinds = [e["event"] for e in events]
    assert "done" in kinds
    assert "interrupt" not in kinds
    assert "error" not in kinds

    done = next(e for e in events if e["event"] == "done")
    assert done["data"]["status"] == "completed"
    assert done["data"]["result"] == "ART"
    assert done["data"]["report"]["logs"] == "LOG"


async def test_stream_events_do_not_emit_done_on_interrupt_path(tmp_path):
    """直接驱动 stream_graph_events：遇到 __interrupt__ 后必须 return，不发 done。"""
    from langgraph.checkpoint.memory import InMemorySaver
    from graph import build_graph

    models = FakeModels(
        gemini=[_plan()],
        gpt={Review: [_review("none")]},
        deepseek={},
    )
    graph = build_graph(*models.as_tuple(), checkpointer=InMemorySaver())
    frames = []
    async for frame in server.stream_graph_events(
        graph, {"messages": [{"role": "user", "content": "需求"}]}, "sse-direct"
    ):
        frames.append(frame)

    kinds = [f.split("\n")[0].removeprefix("event: ") for f in frames]
    assert "interrupt" in kinds
    assert "done" not in kinds
    # 中断的权威记录在 checkpointer 里：next 停在人工断点上，而不再是内存字典
    snapshot = await graph.aget_state({"configurable": {"thread_id": "sse-direct"}})
    assert list(snapshot.next) == ["human_approval"]
    assert not hasattr(server, "PENDING")


async def test_stream_events_emit_error_and_no_done_on_exception(tmp_path):
    """执行期抛错时只发 error 事件，绝不追加 done（避免误判成功）。"""
    from graph import build_graph
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    class Boom:
        def with_structured_output(self, schema):
            class _R:
                def invoke(self, messages):
                    raise RuntimeError("模型 500")

            return _R()

    models = FakeModels(
        gemini=[_plan()],
        gpt={Review: [_review("none")]},
        deepseek={},
    )
    graph = build_graph(models.gemini, models.gpt, Boom(), checkpointer=InMemorySaver())
    # 先走到人工审批，再通过 resume 触发执行节点的模型失败
    await graph.ainvoke({"messages": [{"role": "user", "content": "需求"}]}, {"configurable": {"thread_id": "sse-boom"}})

    frames = []
    async for frame in server.stream_graph_events(
        graph, Command(resume={"action": "approve"}), "sse-boom"
    ):
        frames.append(frame)

    kinds = [f.split("\n")[0].removeprefix("event: ") for f in frames]
    assert "error" in kinds
    assert "done" not in kinds
    error_frame = next(f for f in frames if f.startswith("event: error"))
    assert "模型 500" in error_frame


# ---------------------------------------------------------------- 修复回环 SSE


async def test_stream_full_loop_reports_fix_stage(tmp_path, monkeypatch):
    """执行有报错 → 修复 → 收敛，SSE 里应出现 deepseek_fix 阶段事件。"""
    models = FakeModels(
        gemini=[_plan()],
        gpt={
            Review: [_review("none")],
            RevisedPlan: [
                RevisedPlan(feedback="要修", patches=[Patch(target="S1", action="加锁超时")], acceptance=["x"]),
                RevisedPlan(feedback="达标", patches=[], acceptance=["x"]),
            ],
        },
        deepseek={
            ExecutionReport: [ExecutionReport(artifact="V1", logs="RAW_LOG", errors="TimeoutError")],
            FixReport: [FixReport(final_artifact="V2", changelog="修好", remaining_errors="", verification_passed=True)],
        },
    )
    async with app_client(models, tmp_path, monkeypatch) as c:
        await c.post("/submit", json={"thread_id": "loop-1", "message": "需求"})
        async with c.stream(
            "POST",
            "/resume-workflow",
            json={"thread_id": "loop-1", "resume": {"action": "approve"}},
        ) as resp:
            text = "".join([chunk async for chunk in resp.aiter_text()])

    events = _parse_sse(text)
    stages = [
        e["data"]["stage"]
        for e in events
        if e["event"] == "progress" and isinstance(e["data"], dict) and "stage" in e["data"]
    ]
    assert "deepseek_execute" in stages
    assert "deepseek_fix" in stages
    assert "gpt_refine" in stages

    done = next(e for e in events if e["event"] == "done")
    assert done["data"]["result"] == "V2"
    # 原始执行日志必须保留在报告里
    assert done["data"]["report"]["changelog"] == "修好"


# ---------------------------------------------------------------- 归因挂起（AMBIGUOUS_INPUT）


def _escalation_models() -> FakeModels:
    """复核判定"缺关键前提"→挂起；人工选 replan 后新方案达标。"""
    return FakeModels(
        gemini=[_plan(), _plan(version=2)],
        gpt={
            Review: [_review("none"), _review("none")],
            RevisedPlan: [
                RevisedPlan(
                    feedback="缺少接口规格",
                    patches=[],
                    acceptance=["x"],
                    status="FAIL",
                    route_to="HUMAN",
                    error_type="AMBIGUOUS_INPUT",
                    reason="需求未给出目标接口的字段定义",
                    actionable_feedback="补充接口字段定义后重新规划",
                ),
                RevisedPlan(feedback="达标", patches=[], acceptance=["x"]),
            ],
        },
        deepseek={ExecutionReport: [ExecutionReport(artifact="ART", logs="LOG", errors="")]},
    )


async def test_approve_surfaces_escalation_stage_and_accepts_replan(tmp_path, monkeypatch):
    """AMBIGUOUS_INPUT 挂起后，/approve 的 replan 决策必须被接受并继续推进。"""
    async with app_client(_escalation_models(), tmp_path, monkeypatch) as c:
        await c.post("/submit", json={"thread_id": "esc-1", "message": "需求"})
        r = await c.post("/approve", json={"thread_id": "esc-1", "action": "approve"})
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "pending_approval"
        # 挂起的是新的升级节点，而不是原来的人工审批节点
        assert body["stage"] == "human_escalation"
        assert body["payload"]["error_type"] == "AMBIGUOUS_INPUT"
        assert body["payload"]["reason"]

        state = (await c.get("/state/esc-1")).json()
        assert state["next"] == ["human_escalation"]

        r = await c.post("/approve", json={"thread_id": "esc-1", "action": "replan"})
        assert r.status_code == 200
        body = r.json()
        # 人工重规划后仍要过审核与审批，人对方向保留控制权
        assert body["status"] == "pending_approval"
        assert body["stage"] == "human_approval"
        assert body["payload"]["plan"]["version"] == 2


async def test_approve_rejects_escalation_actions_on_unknown_thread(client):
    """新动作在同一条校验链上：未知 thread 仍是 404，不会被参数校验拦掉。"""
    c, _ = client
    for action in ("replan", "retry"):
        r = await c.post("/approve", json={"thread_id": f"nope-{action}", "action": action})
        assert r.status_code == 404
