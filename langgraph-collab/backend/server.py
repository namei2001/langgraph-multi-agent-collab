"""协作链路的 HTTP 服务：同步端点 + SSE 流式端点。

设计要点（均为实测运行行为约束，非推测）：

1. **中断不抛异常**。本环境 LangGraph 把 ``interrupt()`` 的挂起点放进
   ``ainvoke`` 返回值的 ``__interrupt__`` 键（list[Interrupt]），
   ``astream`` 下则以 ``updates`` 事件里 ``__interrupt__`` 键出现。
   代码同时兼容"返回键"与"抛出 GraphInterrupt"两种形态。
2. **恢复前校验断点**。对已跑完的 thread 再发 ``Command(resume=...)``
   不会报错，而是静默返回旧的终态；因此恢复类端点先用 ``aget_state``
   确认 ``next`` 非空，否则返回 409，避免"假成功"。
3. **checkpointer 类型白名单**。状态里的 Pydantic 模型经 msgpack 反序列化，
   未注册类型在严格模式下会被拒绝；这里显式把 ``schemas`` 模块的模型加入
   ``allowed_msgpack_modules``。
"""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from typing import Any, Literal, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphInterrupt
from langgraph.types import Command
from pydantic import BaseModel, Field

from graph import (
    DEFAULT_MODEL_NAMES,
    MODEL_ROLES,
    ROLE_DEFAULT_KEY_ENV,
    ROLE_DEFAULT_PROVIDER,
    build_graph,
    build_models_lenient,
    load_config,
)
from config_store import ConfigPatchError, apply_model_patch, config_path
from sandbox import build_sandbox
from schemas import ExecutionReport, FixReport

# 状态里会被持久化的 Pydantic 模型必须登记，否则严格模式下反序列化被拒。
SCHEMAS_ALLOWLIST = [
    ("schemas", "Plan"),
    ("schemas", "PlanStep"),
    ("schemas", "Review"),
    ("schemas", "Issue"),
    ("schemas", "ExecutionReport"),
    ("schemas", "RevisedPlan"),
    ("schemas", "Patch"),
    ("schemas", "FixReport"),
]

# 待审批载荷：thread_id -> interrupt payload。仅用于同步端点回显上下文。
PENDING: dict[str, dict] = {}


# ---------------------------------------------------------------- 请求模型


class SubmitRequest(BaseModel):
    thread_id: str = Field(min_length=1, description="任务唯一标识，用于恢复/续跑")
    message: str = Field(min_length=1, description="任务需求描述")


class ApproveRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    action: Optional[
        Literal[
            "approve",
            "revise_partial",
            "replan_full",
            # 修复次数耗尽后的二次中断决策
            "retry_more",
            "stop",
            # AMBIGUOUS_INPUT 挂起（human_escalation）后的三种决策
            "replan",
            "retry",
            # 规划预算耗尽挂起（plan_budget_interrupt）的"按现状执行"
            "execute",
        ]
    ] = None
    approved: Optional[bool] = None  # 兼容布尔字段：True 等价于 approve
    comment: Optional[str] = None
    extra_retries: Optional[int] = Field(default=None, ge=1, description="retry_more 时追加的修复轮数")
    plan_mode: Optional[Literal["partial", "full"]] = Field(
        default=None,
        description="replan / revise_partial 时要求规划层走局部修订还是方向重构；缺省按动作推断",
    )
    # ---- 活动门禁的条目级操作 ----
    gate_action: Optional[Literal["add", "remove", "clear"]] = Field(
        default=None,
        description=(
            "门禁动作：add（缺省，只增不减）/ remove（按稳定键或文本撤销指定条目）/ "
            "clear（清空全部，必须同时给 confirm_clear=true）"
        ),
    )
    new_gates: Optional[list[str]] = Field(
        default=None,
        description="要并入活动门禁的约束，逐条给出；与 approve 时的 comment 并存",
    )
    remove_gates: Optional[list[str]] = Field(
        default=None,
        description=(
            "要撤销的门禁目标，逐条给出；可写稳定键（[gate:xxx] 或 gate:xxx）"
            "或门禁原文。未命中的目标不会被静默丢弃，会在响应里回显"
        ),
    )
    confirm_clear: Optional[bool] = Field(
        default=False,
        description="gate_action=clear 的显式确认；缺省或 False 时门禁原样保留",
    )


class StartRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    message: str = Field(min_length=1)


class ResumeRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    resume: dict[str, Any]


class StopRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    reason: Optional[str] = Field(
        default=None,
        max_length=500,
        description="终止原因，仅用于日志与状态回显，不进入提示词",
    )


class ModelPatchRequest(BaseModel):
    """按角色局部更新模型配置；只覆盖显式给出的字段。

    ``base_url`` / ``api_key_env`` 传空字符串表示"删掉这行，回落默认值"：
    与"没传"（保持原样）区分开，否则没法把某角色改回客户端默认地址。
    """

    role: Literal["gemini", "gpt", "deepseek"]
    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    provider: Optional[Literal["google", "openai", "deepseek"]] = None
    base_url: Optional[str] = Field(default=None, max_length=500)
    api_key_env: Optional[str] = Field(default=None, max_length=100)
    temperature: Optional[float] = Field(default=None, ge=0, le=2)
    max_tokens: Optional[int] = Field(default=None, ge=1, le=1_000_000)


# ---------------------------------------------------------------- 序列化


def _serialize_value(value: Any) -> Any:
    """把任意状态值转成可 JSON 化的结构（递归处理 Pydantic 模型/容器）。"""
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, dict):
        return {k: _serialize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_serialize_value(v) for v in value]
    return value


def _json_default(value: Any) -> Any:
    """``json.dumps`` 的兜底钩子：模型走 model_dump，其余退化为 str。"""
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


def _interrupts_from_exception(exc: BaseException) -> list:
    """从 ``GraphInterrupt`` 里取出中断对象列表。

    实测该类没有 ``.interrupts`` 属性，中断序列放在 ``args[0]`` 里，
    因此这里按位置取值，并对其他实现形态做兜底。
    """
    candidate = getattr(exc, "interrupts", None)
    if candidate:
        return list(candidate)
    if exc.args:
        first = exc.args[0]
        if isinstance(first, (list, tuple)):
            return list(first)
        return [first]
    return []


def _extract_interrupt_payloads(result: Any) -> list[dict]:
    """从图执行返回值里取出所有中断载荷（已序列化为纯 dict）。

    兼容三种形态：v1 的 ``{'__interrupt__': (Interrupt, ...)}``、
    v2 的 ``GraphOutput(interrupts=...)``、以及直接是无中断的普通 dict。
    """
    interrupts = ()
    if isinstance(result, dict):
        interrupts = result.get("__interrupt__") or ()
    else:
        interrupts = getattr(result, "interrupts", None) or ()

    payloads = []
    for intr in interrupts:
        # Interrupt 有 .value；兼容直接给裸 dict 的实现。
        payload = getattr(intr, "value", intr)
        payloads.append(_serialize_value(payload))
    return payloads


_GATE_ECHO_KEYS = (
    "gate_action",
    "gate_added",
    "removed_gates",
    "unmatched_gates",
    "remaining_gates",
    "gate_cleared",
    "gate_miss",
    "gate_feedback",
)


def _gate_echo(values) -> dict:
    """把门禁操作的回显从状态里摘出来，供接口响应直接透出。

    只有"这一轮真的碰过门禁"才返回内容。图节点每轮都会写入门禁字段，所以不能
    只看字段在不在——一次不带门禁字段的普通 ``approve`` 也会让 ``gate_action``
    出现在状态里，那样每个响应都会多出一段「add / 什么都没撤」的叙事，读者会误
    以为这次调用顺手核对过门禁。判据取"有实际动作"：动作不是默认的 add，或有过
    新增/撤销/清空/未命中。
    """
    if not isinstance(values, dict):
        return {}
    echo = {key: values[key] for key in _GATE_ECHO_KEYS if key in values}
    interesting = (
        echo.get("gate_action", "add") != "add"
        or bool(echo.get("gate_added"))
        or bool(echo.get("removed_gates"))
        or bool(echo.get("unmatched_gates"))
        or bool(echo.get("gate_cleared"))
        or bool(echo.get("gate_miss"))
    )
    return echo if interesting else {}


def _format_done_response(result: dict) -> dict:
    """终态响应：优先 fix.final_artifact，回退 execution.artifact。

    ``force_stop`` 为真的终态不是"跑完了"，而是"被终止了"。早先这里无条件报
    ``status="done"``，于是审批断点上的 stop 决策回到调用方时长得和正常交付
    一模一样：既没有产物、也没有报错，读的人只能猜这条链到底怎么了。终止是
    一种独立的终态，得有自己的状态字和原因回显。
    """
    fix = result.get("fix")
    execution = result.get("execution")
    final_output = (
        fix.final_artifact if fix else (execution.artifact if execution else None)
    )
    stopped = bool(result.get("force_stop"))
    body = {
        "status": "stopped" if stopped else "done",
        "result": final_output,
        "report": _serialize_value(fix if fix else execution),
    }
    if stopped:
        # 原因可能来自 /stop 的 reason，也可能来自审批断点的 stop 决策；
        # 两条路都写 stop_reason，这里照原样透出，不编造。
        body["stop_reason"] = str(result.get("stop_reason") or "")
        body["force_stop"] = True
    gates = _gate_echo(result)
    if gates:
        body["gates"] = gates
    return body


def _pending_response(thread_id: str, payloads: list[dict], gates: dict | None = None) -> dict:
    """中断态响应，并把载荷登记到 PENDING 便于后续查询上下文。"""
    payload = payloads[0] if payloads else {}
    PENDING[thread_id] = payload
    body = {
        "status": "pending_approval",
        "thread_id": thread_id,
        "stage": payload.get("stage"),
        "payload": payload,
        "payloads": payloads,
    }
    # 新一轮审批又挂起时，调用方最想知道的是"我刚才那次门禁撤销到底生效没有"。
    # 撤错了却只看到 pending_approval，人只能再点一次——所以这里把上一轮节点的
    # 门禁回显一起带上（没有做过门禁操作时不出现）。
    if gates:
        body["gates"] = gates
    return body


def _consume_task_exception(task: asyncio.Task) -> None:
    """把后台任务里没人 await 的异常取出来打成日志。

    不消费的话 asyncio 会在任务被回收时打印 "Task exception was never
    retrieved"，而且日志里看不到到底是哪个节点出错——比不打印更糟。
    """
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        print(
            f"[server] 后台图执行失败（客户端已断连，该异常不再回传给调用方）："
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )


async def _run_graph_protected(awaitable):
    """在独立 task 里跑图，并用 ``shield`` 挡住"客户端断连"引发的外层取消。

    为什么需要：同步端点（``/submit``、``/approve``）一次要跑完一整个节点，
    上游模型调用可能长达数分钟。调用方（插件的 HTTP 请求）一旦先超时放弃，
    FastAPI 会取消这个请求对应的 task，取消会一路传播到 ``graph.ainvoke``，
    于是服务端**中途撒手**：线程既没产出也没报错，停在节点边界上，随后的
    ``/state`` 只能看到一个 next 非空的半截态，日志里也只有调用方的
    "fetch failed"。这正是"服务端其实还在算，客户端却说连接失败"的成因。

    ``shield`` 把内层 task 从取消中摘出来：请求被取消时外层立刻抛出
    ``CancelledError``（连接确实断了，如实告知），但图继续跑到下一个中断点
    或终态，checkpoint 因此总是落在一致的地方。之后调用方用 ``/state``
    就能查到真实进展，而不是面对一个悬空的线程。
    """
    task = asyncio.ensure_future(awaitable)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        task.add_done_callback(_consume_task_exception)
        raise


# ---------------------------------------------------------------- 应用装配


def _build_sqlite_checkpointer(conn_string: str):
    """构造带类型白名单的 AsyncSqliteSaver，返回 (saver, aclose 回调)。

    不用 ``from_conn_string`` 是因为它不接受自定义 serde；这里自己建连接，
    并返回关闭连接的清理函数供 lifespan 收尾。
    """
    import aiosqlite
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    async def _create():
        conn = await aiosqlite.connect(conn_string)
        serde = JsonPlusSerializer(allowed_msgpack_modules=SCHEMAS_ALLOWLIST)
        saver = AsyncSqliteSaver(conn, serde=serde)
        await saver.setup()

        async def _close():
            await conn.close()

        return saver, _close

    return _create


def _build_postgres_checkpointer():
    """构造 Postgres saver（惰性导入，未安装驱动时不会影响 sqlite 部署）。"""
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    dsn = os.getenv(
        "POSTGRES_DSN",
        "postgresql://postgres:postgres@localhost:5432/langgraph",
    )

    async def _create():
        pool = AsyncConnectionPool(
            conninfo=dsn,
            max_size=int(os.getenv("DB_POOL_MAX_SIZE", "10")),
            kwargs={"autocommit": True, "row_factory": dict_row},
            open=False,
        )
        await pool.open()
        await pool.wait()
        saver = AsyncPostgresSaver(pool)
        await saver.setup()

        async def _close():
            await pool.close()

        return saver, _close, pool

    return _create


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时装配配置、模型与 checkpointer，并把编译好的图挂到 app.state。"""
    cfg = load_config()
    app.state.config = cfg
    app.state.graph = None
    app.state.db_pool = None
    app.state.checkpointer_backend = os.getenv("CHECKPOINTER_BACKEND", "sqlite").lower()

    # 没有密钥时构造模型会抛错；此处不让健康检查/测试因此整体启动失败，
    # 只记录错误，端点访问时再给出明确提示。
    # 测试可通过预置 app.state.model_factory 注入假模型，其余装配流程保持一致。
    app.state.models_error = None
    app.state.model_errors = {}
    model_factory = getattr(app.state, "model_factory", None)
    if model_factory is not None:
        gemini, gpt, deepseek = model_factory(cfg)
    else:
        (gemini, gpt, deepseek), app.state.model_errors = build_models_lenient(cfg)
        if app.state.model_errors:
            # 兼容旧字段：只要有一个角色不可用就记一条汇总信息
            app.state.models_error = "; ".join(
                f"{role}: {msg}" for role, msg in app.state.model_errors.items()
            )

    sandbox = build_sandbox(cfg)
    app.state.sandbox = sandbox
    builder = build_graph(
        gemini, gpt, deepseek, checkpointer=None, cfg=cfg, sandbox=sandbox
    )
    if app.state.checkpointer_backend == "postgres":
        create = _build_postgres_checkpointer()
        saver, close, pool = await create()
        app.state.db_pool = pool
        app.state.graph = builder.compile(checkpointer=saver)
        try:
            yield
        finally:
            await close()
    else:
        sqlite_path = os.getenv("SQLITE_PATH", "./checkpoints.db")
        ensure_parent_dir(sqlite_path)
        create = _build_sqlite_checkpointer(sqlite_path)
        saver, close = await create()
        app.state.graph = builder.compile(checkpointer=saver)
        try:
            yield
        finally:
            await close()


def ensure_parent_dir(path: str) -> None:
    """为 sqlite 文件预建父目录（``:memory:`` 等特殊值直接跳过）。"""
    if not path or path == ":memory:" or path.startswith("file:"):
        return
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)


app = FastAPI(title="LangGraph Multi-Model Collaboration", lifespan=lifespan)


# ---------------------------------------------------------------- 内部工具


def _get_graph(request: Request):
    return getattr(request.app.state, "graph", None)


def _graph_unavailable_response(request: Request) -> JSONResponse:
    message = getattr(request.app.state, "models_error", None)
    detail = "图未初始化：lifespan 未执行或 checkpointer 装配失败"
    if message:
        detail = f"{detail}（模型构造失败：{message}）"
    return JSONResponse(
        status_code=503,
        content={"status": "unavailable", "detail": detail},
    )


async def _pending_state(request: Request, thread_id: str):
    """读取断点信息。

    返回 ``(snapshot, error_response)``：``snapshot.next`` 非空表示确实停在
    某个待恢复节点上；为空说明该 thread 已结束或根本不存在。
    """
    graph = _get_graph(request)
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    return snapshot


def _resume_conflict_response(thread_id: str, snapshot) -> JSONResponse:
    """区分"thread 不存在"与"thread 已结束"，两者都不能 resume。"""
    values = getattr(snapshot, "values", None) or {}
    if not values:
        return JSONResponse(
            status_code=404,
            content={
                "status": "error",
                "detail": f"thread_id={thread_id} 不存在，请先调用 /submit 或 /stream-workflow",
            },
        )
    return JSONResponse(
        status_code=409,
        content={
            "status": "error",
            "detail": f"thread_id={thread_id} 当前没有待恢复的断点（流程已结束或无需审批）",
            "next": list(getattr(snapshot, "next", ()) or ()),
        },
    )


# ---------------------------------------------------------------- 端点


def _models_health(request: Request) -> dict:
    """如实上报三个角色的配置状态。

    ``models_ready`` 表示三者全可用（保持旧字段语义）；
    部分可用时由 ``models_unavailable`` 指出具体缺哪个。
    """
    errors = getattr(request.app.state, "model_errors", None) or {}
    return {
        "models_ready": not errors,
        "models_unavailable": sorted(errors),
    }


def _sandbox_health(request: Request) -> dict:
    """上报受控执行沙箱的状态。

    沙箱关掉时 ``enabled=False``：链路退化为"模型自报"，功能仍可用，
    但收敛判断失去客观依据——调用方应当知道这个差别。
    """
    box = getattr(request.app.state, "sandbox", None)
    if box is None:
        return {"enabled": False}
    return {
        "enabled": True,
        "base_dir": str(box.base_dir),
        "timeout_seconds": box.timeout_seconds,
        "max_files": box.max_files,
        "max_bytes": box.max_bytes,
    }


@app.get("/health")
async def health_check(request: Request):
    """健康检查：主动探活数据库，而不是只读计数器。"""
    backend = getattr(request.app.state, "checkpointer_backend", "sqlite")
    graph = _get_graph(request)
    models_health = _models_health(request)

    if backend == "postgres":
        pool = getattr(request.app.state, "db_pool", None)
        if pool is None or getattr(pool, "closed", False):
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unhealthy",
                    "database": "pool_not_initialized_or_closed",
                },
            )
        try:
            await pool.check()
            stats = pool.get_stats()
            size = stats.get("pool_size", 0)
            available = stats.get("pool_available", 0)
            return {
                "status": "healthy",
                "backend": backend,
                "graph_ready": graph is not None,
                "database": "connected",
                "pool": {
                    "size": size,
                    "available": available,
                    "in_use": max(0, size - available),
                    "min_size": stats.get("pool_min", pool.min_size),
                    "max_size": stats.get("pool_max", pool.max_size),
                    "requests_waiting": stats.get("requests_waiting", 0),
                },
                **models_health,
                "sandbox": _sandbox_health(request),
            }
        except Exception as exc:  # noqa: BLE001 - 探针失败即 503
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unhealthy",
                    "database": "check_failed",
                    "detail": str(exc),
                },
            )

    # sqlite：图必须已编译，且底层连接能做一次真实查询。
    if graph is None:
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "database": "graph_not_initialized"},
        )

    checkpointer = getattr(graph, "checkpointer", None)
    conn = getattr(checkpointer, "conn", None)
    if conn is None:
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "database": "checkpointer_missing"},
        )
    try:
        cursor = await conn.execute("SELECT 1")
        await cursor.fetchone()
        await cursor.close()
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "database": "check_failed", "detail": str(exc)},
        )

    return {
        "status": "healthy",
        "backend": backend,
        "graph_ready": True,
        "database": "connected",
        **models_health,
        "sandbox": _sandbox_health(request),
    }


# ---------------------------------------------------------------- 模型配置


def describe_models(cfg: dict) -> dict:
    """把配置快照成对外可读的模型描述。

    安全红线：只暴露"密钥该从哪个环境变量取"以及"当前有没有取到"，
    绝不返回密钥内容——连前缀/后几位这种"脱敏"也不给，因为脱敏串一旦进了
    日志或对话记录，就等于把密钥的一部分交了出去，而排障并不需要它。
    """
    models_cfg = (cfg or {}).get("models") or {}
    workflow_cfg = (cfg or {}).get("workflow") or {}
    roles = {}
    for role in MODEL_ROLES:
        conf = models_cfg.get(role) or {}
        # 与 graph._api_key 的取值顺序保持一致：显式 api_key_env 优先，
        # 否则回落角色默认变量。否则会出现"这里说没配、实际能跑"的矛盾。
        env_name = conf.get("api_key_env") or ROLE_DEFAULT_KEY_ENV[role]
        roles[role] = {
            "provider": str(conf.get("provider") or ROLE_DEFAULT_PROVIDER[role]).lower(),
            "name": conf.get("name") or DEFAULT_MODEL_NAMES[role],
            "base_url": conf.get("base_url"),
            "api_key_env": env_name,
            "key_configured": bool((os.environ.get(env_name) or "").strip()),
            "temperature": conf.get("temperature", 0.2),
            "max_tokens": conf.get("max_tokens"),
            "extra_body": conf.get("extra_body"),
            "disable_thinking": bool(conf.get("disable_thinking", False)),
            # 推理模型的思考量压缩开关；不禁用思考、只让它少想一点。
            "reasoning_effort": conf.get("reasoning_effort"),
        }
    return {
        "config_path": str(config_path()),
        "workflow": {
            "max_plan_iterations": workflow_cfg.get("max_plan_iterations", 4),
            "max_iterations": workflow_cfg.get("max_iterations", 3),
            # 归因分流的三个上限：连续执行层返工升级阈值、复核总轮次硬上限、
            # 打回时注入的失败摘要长度。暴露出来才好判断"为什么停在这里"。
            "max_local_retries": workflow_cfg.get("max_local_retries", 3),
            "max_total_rounds": workflow_cfg.get("max_total_rounds", 12),
            "max_feedback_chars": workflow_cfg.get("max_feedback_chars", 1200),
            # 首轮需求摘要上限（注入执行/复核/修复三处提示词）。
            "max_requirement_chars": workflow_cfg.get("max_requirement_chars", 4000),
            # 审核后不打断人工、图内自动收敛的最大轮次（0 = 关闭，退化为每轮必停）。
            # 暴露出来才能解释"这次为什么没停"和"这次为什么停了"。
            "auto_converge_rounds": workflow_cfg.get("auto_converge_rounds", 1),
            # 落盘前结构预检的防空转阈值：同一错误码连续这么多轮就交人工。
            # 暴露出来才能解释"为什么这轮没调模型就停了"。
            "preflight_stall_limit": workflow_cfg.get("preflight_stall_limit", 2),
            # 跨错误码的全局防空转阈值：连续这么多轮阻断且错误码集合没缩小、
            # 产出文件集合没变，就判定"换个缺陷接着撞"并交人工。
            # 与上面那个按码计数是两条独立闸门，暴露出来才能分辨"是哪一条停的"。
            "preflight_global_stall_limit": workflow_cfg.get(
                "preflight_global_stall_limit", 3
            ),
        },
        "roles": roles,
    }


def _patch_changes(req: "ModelPatchRequest") -> dict:
    """把请求体翻译成"要对 YAML 做的改动"。

    ``base_url`` / ``api_key_env`` 的空串 → ``None``（删掉该行，回落默认）。
    """
    changes: dict[str, Any] = {}
    if req.name is not None:
        changes["name"] = req.name
    if req.provider is not None:
        changes["provider"] = req.provider
    if req.base_url is not None:
        changes["base_url"] = req.base_url.strip() or None
    if req.api_key_env is not None:
        changes["api_key_env"] = req.api_key_env.strip() or None
    if req.temperature is not None:
        changes["temperature"] = req.temperature
    if req.max_tokens is not None:
        changes["max_tokens"] = req.max_tokens
    return changes


def _remount_graph(request: Request) -> None:
    """用新配置重建模型与图，复用已有 checkpointer。

    复用 checkpointer 是必须的：断点都存在里面，换了 saver 等于把在跑的流程
    全丢掉。重建后 ``app.state.graph`` 指向新编译的图，后续 /submit 立即生效，
    无需重启进程。
    """
    cfg = request.app.state.config
    factory = getattr(request.app.state, "model_factory", None)
    if factory is not None:
        # 与 lifespan 保持一致：应用若通过 factory 决定如何造模型，重建时
        # 也必须走同一条路，否则热更新会把注入的模型换成真实客户端。
        gemini, gpt, deepseek = factory(cfg)
    else:
        (gemini, gpt, deepseek), errors = build_models_lenient(cfg)
        request.app.state.model_errors = errors
        request.app.state.models_error = (
            "; ".join(f"{role}: {msg}" for role, msg in errors.items()) if errors else None
        )
    sandbox = getattr(request.app.state, "sandbox", None)
    builder = build_graph(
        gemini, gpt, deepseek, checkpointer=None, cfg=cfg, sandbox=sandbox
    )
    # 编译只需 checkpointer 对象本身，与原先持有它的是哪次编译无关。
    request.app.state.graph = builder.compile(
        checkpointer=_get_graph(request).checkpointer
    )


@app.get("/config/models")
async def get_models(request: Request):
    """查看当前三个角色分别用哪个模型、密钥是否就绪。不含任何密钥内容。"""
    return describe_models(request.app.state.config)


@app.patch("/config/models")
async def patch_models(req: ModelPatchRequest, request: Request):
    """按角色切换模型并热生效（写回 config.yaml，无需重启进程）。"""
    changes = _patch_changes(req)
    if not changes:
        return JSONResponse(
            status_code=422,
            content={
                "status": "error",
                "detail": "至少需要提供一个要修改的字段（name/provider/base_url/api_key_env/temperature/max_tokens）",
            },
        )

    if _get_graph(request) is None:
        return _graph_unavailable_response(request)

    try:
        cfg = apply_model_patch(config_path(), req.role, changes)
    except ConfigPatchError as exc:
        return JSONResponse(status_code=500, content={"status": "error", "detail": str(exc)})

    request.app.state.config = cfg
    try:
        _remount_graph(request)
    except Exception as exc:  # noqa: BLE001 - 重建失败要如实上报且不掩盖
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "detail": f"配置已写入，但重建图失败：{type(exc).__name__}: {exc}",
                "models": describe_models(cfg),
            },
        )

    snapshot = describe_models(cfg)
    role_view = snapshot["roles"][req.role]
    warnings = []
    if not role_view["key_configured"]:
        warnings.append(
            f"角色 {req.role} 的密钥未就绪：环境变量 {role_view['api_key_env']} 为空，"
            "该角色调用时会报「模型未配置」，其余角色不受影响"
        )
    # 推理模型的思考段落与正文共用输出预算：实测有单次思考吃掉 4093 tokens、
    # 正文为空并抛 LengthFinishReasonError 的情况，所以给低位预算必须提示。
    max_tokens = role_view["max_tokens"]
    if isinstance(max_tokens, int) and max_tokens < 4096:
        warnings.append(
            f"max_tokens={max_tokens} 偏低：推理模型（reasoning tokens 与正文共用额度）"
            "可能把预算全花在思考上、正文为空并抛 LengthFinishReasonError，建议 ≥ 8192；"
            "推理模型更推荐 ≥ 32768，或在 config.yaml 里给该角色设 reasoning_effort: low"
            "（不禁用思考，只压缩思考量）"
        )
    elif isinstance(max_tokens, int) and max_tokens < 32768 and not role_view.get("reasoning_effort"):
        # 不拦，只提示：8192 这种量级能跑通简单任务，但实测复杂任务上
        # 思考段落会吃满 8192 导致正文为空，排查时很难联想到 token 预算。
        warnings.append(
            f"max_tokens={max_tokens} 对推理模型偏紧：实测复杂任务上思考段落可能吃满额度、"
            "正文为空并报「响应为空」。可调大到 32768，或设 reasoning_effort: low 压制思考量"
        )
    return {
        "status": "updated",
        "role": req.role,
        "applied": True,
        "hot_reloaded": True,
        "changed_fields": sorted(changes),
        "models": snapshot,
        "warnings": warnings,
    }


@app.post("/submit")
async def submit(req: SubmitRequest, request: Request):
    """发起协作任务；停在人工审批时返回 pending_approval。"""
    graph = _get_graph(request)
    if graph is None:
        return _graph_unavailable_response(request)

    # 同一个 thread_id 已经停在断点上时，新任务会被 LangGraph 并入旧状态并
    # 原样返回上一次的审批载荷——调用方会误以为自己提交的任务已经规划好了。
    # 这里直接拒绝，让调用方先处理或换一个 thread_id。
    snapshot = await _pending_state(request, req.thread_id)
    if getattr(snapshot, "next", None):
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "detail": (
                    f"thread_id={req.thread_id} 已停在待恢复的断点上"
                    f"（next={list(snapshot.next)}），请先用 /approve 处理该断点"
                    "，或换一个 thread_id 提交新任务"
                ),
                "next": list(snapshot.next),
            },
        )

    config = {"configurable": {"thread_id": req.thread_id}}
    try:
        result = await _run_graph_protected(
            graph.ainvoke({"messages": [HumanMessage(content=req.message)]}, config)
        )
    except GraphInterrupt as exc:  # 兼容抛异常的旧行为
        return _pending_response(req.thread_id, _extract_interrupt_payloads({"__interrupt__": _interrupts_from_exception(exc)}))
    except Exception as exc:  # noqa: BLE001 - 模型/网络错误要让调用方看见原因
        return JSONResponse(
            status_code=502,
            content={"status": "error", "detail": f"{type(exc).__name__}: {exc}"},
        )

    payloads = _extract_interrupt_payloads(result)
    if payloads:
        return _pending_response(req.thread_id, payloads)

    PENDING.pop(req.thread_id, None)
    return _format_done_response(result)


@app.post("/approve")
async def approve(req: ApproveRequest, request: Request):
    """恢复人工审批：approve 放行 / revise_partial 局部微调 / replan_full 方向重构。"""
    graph = _get_graph(request)
    if graph is None:
        return _graph_unavailable_response(request)

    snapshot = await _pending_state(request, req.thread_id)
    if not (getattr(snapshot, "next", None) or ()):
        return _resume_conflict_response(req.thread_id, snapshot)

    action = req.action
    if action is None:
        action = "approve" if req.approved else None
    resume_payload = {
        "action": action,
        "approved": req.approved,
        "comment": req.comment or "",
    }
    if req.extra_retries is not None:
        resume_payload["extra_retries"] = req.extra_retries
    if req.plan_mode is not None:
        resume_payload["plan_mode"] = req.plan_mode
    # 门禁相关字段只在调用方显式给出时透传：缺省不出现，节点侧就按"只增不减"
    # 的默认动作处理，不会因为控制面没提这件事而多删一条。
    if req.gate_action is not None:
        resume_payload["gate_action"] = req.gate_action
    if req.new_gates:
        resume_payload["new_gates"] = list(req.new_gates)
    if req.remove_gates:
        resume_payload["remove_gates"] = list(req.remove_gates)
    if req.confirm_clear:
        resume_payload["confirm_clear"] = True

    config = {"configurable": {"thread_id": req.thread_id}}
    try:
        result = await _run_graph_protected(
            graph.ainvoke(Command(resume=resume_payload), config)
        )
    except GraphInterrupt as exc:
        return _pending_response(
            req.thread_id,
            _extract_interrupt_payloads({"__interrupt__": _interrupts_from_exception(exc)}),
        )
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(
            status_code=502,
            content={"status": "error", "detail": f"{type(exc).__name__}: {exc}"},
        )

    payloads = _extract_interrupt_payloads(result)
    if payloads:
        return _pending_response(req.thread_id, payloads, _gate_echo(result))

    PENDING.pop(req.thread_id, None)
    return _format_done_response(result)


@app.post("/stop")
async def stop(req: StopRequest, request: Request):
    """终止一条协作线程：**不经过任何上游模型调用**，只做状态写入。

    为什么单开一条路径，而不是复用 ``/approve`` + ``action="stop"``：

    ``/approve`` 的语义是"恢复被挂起的图"，恢复后图要跑完当前节点的剩余逻辑、
    再按路由分流。落在 ``retry_exhausted_interrupt`` 这类节点上时，恢复会先把
    该节点剩余的分支判断做完；如果那之前还排着一次模型调用（重规划、复核），
    停止就得等那次调用返回——上游超时 502 的时候，恰恰是它等不到的时候。

    实测过的现场：上游返回 ``502 OpenAITimeoutError``，此时调 ``/approve`` 去
    stop，请求自己也会卡在同一条超时链路上，停止指令等于没送到。

    这里改成纯控制面写入：
    1. ``aupdate_state`` 把 ``force_stop=True`` 写进挂起节点，``as_node`` 取当前
       挂起的节点名，于是写入后 ``next`` 直接清空（不再有待执行的节点）；
    2. 不调 ``ainvoke``、不 resume，因此不会触碰任何模型。

    若线程没有挂起点（已经跑完或在跑），退化为只写 ``force_stop``：图内所有
    路由函数都把 ``force_stop`` 放在首判，正在跑的链路会在下一个节点边界收尾。
    """
    graph = _get_graph(request)
    if graph is None:
        return _graph_unavailable_response(request)

    config = {"configurable": {"thread_id": req.thread_id}}
    snapshot = await _pending_state(request, req.thread_id)
    values = getattr(snapshot, "values", None) or {}
    next_nodes = list(getattr(snapshot, "next", ()) or ())

    if not values:
        return JSONResponse(
            status_code=404,
            content={
                "status": "error",
                "detail": f"thread_id={req.thread_id} 不存在，无从终止",
            },
        )

    if values.get("force_stop"):
        # 幂等：已经停过的线程再停一次不报错，如实回显即可。
        PENDING.pop(req.thread_id, None)
        return {
            "thread_id": req.thread_id,
            "status": "stopped",
            "already_stopped": True,
            "next": next_nodes,
            "approval_stage": _approval_stage_of(values, next_nodes),
        }

    payload: dict[str, Any] = {"force_stop": True}
    if req.reason:
        payload["stop_reason"] = req.reason

    try:
        if next_nodes:
            # 有挂起点：写到"那个挂起的节点"名下。as_node 让这次写入被当作该
            # 节点的产出，因此写完后 next 被清空——线程就此收尾，不再有待办。
            await graph.aupdate_state(config, payload, as_node=next_nodes[0])
        else:
            # 没有挂起点：线程已结束或在跑。写入仍然有效（图内路由首判
            # force_stop），但不指定 as_node，避免伪造一个不存在的节点产出。
            await graph.aupdate_state(config, payload)
    except Exception as exc:  # noqa: BLE001 - 写入失败要让调用方看见原因
        return JSONResponse(
            status_code=502,
            content={"status": "error", "detail": f"{type(exc).__name__}: {exc}"},
        )

    PENDING.pop(req.thread_id, None)
    after = await _pending_state(request, req.thread_id)
    after_next = list(getattr(after, "next", ()) or ())
    after_values = getattr(after, "values", None) or {}
    return {
        "thread_id": req.thread_id,
        "status": "stopped",
        "already_stopped": False,
        "released_from": next_nodes,
        "next": after_next,
        "force_stop": bool(after_values.get("force_stop")),
        "approval_stage": _approval_stage_of(after_values, after_next),
        "model_calls": 0,
    }


@app.get("/state/{thread_id}")
async def get_state(thread_id: str, request: Request):
    """查看断点与当前状态快照（用于排查卡在哪个节点）。"""
    graph = _get_graph(request)
    if graph is None:
        return _graph_unavailable_response(request)

    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    values = _serialize_value(getattr(snapshot, "values", None) or {})
    next_nodes = list(getattr(snapshot, "next", ()) or ())
    # 以 checkpoint 里的 next 为准，而不是内存里的 PENDING 字典。
    #
    # PENDING 只在"同步端点亲手发起的这一轮"里被写入，一旦后端重启、或那次
    # 调用走的是 SSE 端点、或线程是更早的进程留下的，字典里就没有对应条目，
    # 于是 next 明明非空、pending_approval 却报 False。同一个响应里两个字段
    # 互相矛盾，读状态的人只能猜。next 来自 checkpointer，是唯一权威来源。
    approval_stage = _approval_stage_of(values, next_nodes)
    return {
        "thread_id": thread_id,
        "next": next_nodes,
        # 语义收窄：pending_approval 只表示"正在等人工决策"，不再等同于
        # "next 非空"。线程被中途挂起在 deepseek_execute 之类的工作节点上时，
        # 恢复后是继续干活而不是等人拍板，把它报成 pending_approval 会让调用方
        # 去点一个并不存在的审批。想判断"还有没有未完成的活"，看 next 即可。
        "pending_approval": approval_stage == "awaiting_human",
        "approval_stage": approval_stage,
        "values": values,
    }


def _approval_stage_of(values: dict, next_nodes: list[str]) -> str:
    """把"停在哪个节点"与状态里的审批字段合成一个当前阶段描述。

    字段各说各话的问题在实测快照里真实出现过：人工已 approve（
    ``human_approved=True``），而 ``review.approved`` 仍是 False —— 后者是
    GPT 在审核那一刻的意见，属于历史证据，不该被改写；前者是人工的裁决。
    两者都为真并不矛盾，但放在一起读不出"现在到底处于什么阶段"。所以这里
    额外给一个单一结论，规则是：**图停在哪个节点优先，其次才看状态字段**。

    取值：
    - ``awaiting_human``：停在 human_approval / plan_budget_interrupt 等人工节点；
    - ``auto_converging``：处于图内自动收敛（审批字段此刻不可信）；
    - ``approved``：人工放行后已进入执行或已收尾；
    - ``revision_requested``：人工要求返工，尚未执行；
    - ``stopped``：人工在审批断点选择终止（``human_action`` 刻意留空，
      所以必须靠 ``approval_state`` 显式带出这个值，不能被下面的
      ``human_action`` 判据误读成返工）；
    - ``unknown``：没有足够信息（例如空线程）。
    """
    human_nodes = {"human_approval", "plan_budget_interrupt", "human_escalation"}
    if any(node in human_nodes for node in next_nodes):
        return "awaiting_human"
    state_flag = str(values.get("approval_state") or "").strip()
    if state_flag:
        return state_flag
    if values.get("human_approved"):
        return "approved"
    if str(values.get("human_action") or "").strip():
        return "revision_requested"
    return "unknown"


# ---------------------------------------------------------------- SSE


async def stream_graph_events(graph, graph_input: Any, thread_id: str):
    """把一次 astream 的 chunk 序列化为 SSE 帧。

    ``/stream-workflow`` 传初始输入，``/resume-workflow`` 传 ``Command(resume=...)``，
    共用同一套 ``custom`` / ``updates`` / ``interrupt`` 处理逻辑。
    中断时只发 ``interrupt``、不发 ``done``，否则客户端会误判任务已结束。
    """
    config = {"configurable": {"thread_id": thread_id}}
    interrupted = False
    final_values: dict = {}
    try:
        async for chunk in graph.astream(
            graph_input,
            config=config,
            stream_mode=["updates", "custom"],
            version="v2",
        ):
            event_type = chunk.get("type") if isinstance(chunk, dict) else None
            data = chunk.get("data") if isinstance(chunk, dict) else None

            if event_type == "custom":
                yield (
                    "event: progress\n"
                    f"data: {json.dumps(data, ensure_ascii=False, default=_json_default)}\n\n"
                )

            elif event_type == "updates":
                if not isinstance(data, dict):
                    continue

                if "__interrupt__" in data:
                    interrupted = True
                    for intr in data["__interrupt__"]:
                        payload = getattr(intr, "value", intr)
                        payload = _serialize_value(payload)
                        PENDING[thread_id] = payload
                        yield (
                            "event: interrupt\n"
                            f"data: {json.dumps(payload, ensure_ascii=False, default=_json_default)}\n\n"
                        )
                    continue

                for node_name, state_delta in data.items():
                    yield (
                        "event: node_done\n"
                        f"data: {json.dumps({'node': node_name, 'delta': _serialize_value(state_delta)}, ensure_ascii=False, default=_json_default)}\n\n"
                    )

    except GraphInterrupt as exc:  # 兼容抛异常的旧行为
        interrupted = True
        for intr in _interrupts_from_exception(exc):
            payload = _serialize_value(getattr(intr, "value", intr))
            PENDING[thread_id] = payload
            yield (
                "event: interrupt\n"
                f"data: {json.dumps(payload, ensure_ascii=False, default=_json_default)}\n\n"
            )
        return

    except Exception as exc:  # noqa: BLE001 - 错误要作为事件推给客户端
        yield (
            "event: error\n"
            f"data: {json.dumps({'message': str(exc), 'type': type(exc).__name__}, ensure_ascii=False)}\n\n"
        )
        return

    if interrupted:
        return

    # 终态：把最终状态快照一并带出，客户端不必再额外查询。
    try:
        snapshot = await graph.aget_state(config)
        final_values = _serialize_value(getattr(snapshot, "values", None) or {})
    except Exception:  # noqa: BLE001 - 快照失败不影响 done 事件本身
        final_values = {}

    PENDING.pop(thread_id, None)
    # 终止与"跑完"在 SSE 里也必须能分开：下游读 done 事件的人拿到的若是
    # `completed`，会把一次人工终止当成正常交付。
    stopped = bool((final_values or {}).get("force_stop"))
    done_payload = {"status": "stopped" if stopped else "completed"}
    if final_values:
        fix = final_values.get("fix")
        execution = final_values.get("execution")
        done_payload["result"] = (fix or {}).get("final_artifact") or (execution or {}).get("artifact")
        done_payload["report"] = fix or execution
    if stopped:
        done_payload["stop_reason"] = final_values.get("stop_reason") or ""
    yield (
        "event: done\n"
        f"data: {json.dumps(done_payload, ensure_ascii=False, default=_json_default)}\n\n"
    )


@app.post("/stream-workflow")
async def stream_workflow(req: StartRequest, request: Request):
    """SSE：发起任务并持续推送阶段流转，遇人工审批发 interrupt 后结束本轮。"""
    graph = _get_graph(request)
    if graph is None:
        return _graph_unavailable_response(request)

    initial_input = {"messages": [HumanMessage(content=req.message)]}
    return StreamingResponse(
        stream_graph_events(graph, initial_input, req.thread_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/resume-workflow")
async def resume_workflow(req: ResumeRequest, request: Request):
    """SSE：从断点恢复（放行 / 微调 / 重构），后续节点事件照常推送。"""
    graph = _get_graph(request)
    if graph is None:
        return _graph_unavailable_response(request)

    snapshot = await _pending_state(request, req.thread_id)
    if not (getattr(snapshot, "next", None) or ()):
        return _resume_conflict_response(req.thread_id, snapshot)

    return StreamingResponse(
        stream_graph_events(graph, Command(resume=req.resume), req.thread_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn

    from env_file import load_env_file

    # 直接 python server.py 启动时也能从 .env 取到密钥；uvicorn 命令行启动
    # 走 run-backend.cmd，那条路径由脚本自己加载。
    load_env_file()
    uvicorn.run(
        "server:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
    )
