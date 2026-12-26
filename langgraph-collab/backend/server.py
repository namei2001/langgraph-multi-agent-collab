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
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphDrained, GraphInterrupt
from langgraph.runtime import RunControl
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
import usage_reporter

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

# 人工断点集合：图停在这些节点上时，`next` 非空代表"等人拍板"，`/approve` 与
# `/resume-workflow` 才允许 resume。不在这个集合里的节点（例如 `gpt_review`、
# `deepseek_execute`）停在 `next` 里说明上一轮调用中途结束了，那是"恢复重跑"
# 而不是"审批"，两件事不能互相假装。
HUMAN_INTERRUPT_NODES = frozenset(
    {
        "human_approval",
        "plan_budget_interrupt",
        "human_escalation",
        "retry_exhausted_interrupt",
    }
)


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


class RetryRequest(BaseModel):
    """``/retry`` 的请求体：``message`` 不参与执行，仅作为可选排查备注。"""

    thread_id: str = Field(min_length=1, description="要恢复重跑的线程标识")
    message: str = Field(
        default="", description="可选的排查备注，不参与执行，也不写进图状态"
    )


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
    # 推理模型的两条思考控制开关：``reasoning_effort`` 压缩思考量（不禁用思考），
    # ``disable_thinking`` 彻底关掉思考（只在需要走 tool_choice 的回退路径时才该开）。
    # 两者都经 graph._extra_body 透传进请求体，见该函数的说明。
    # 空串表示"清除该字段、回落默认"（与 base_url/api_key_env 的清除语义一致）。
    reasoning_effort: Optional[Literal["low", "medium", "high", ""]] = None
    disable_thinking: Optional[bool] = None
    # 单次请求的超时（秒）。长正文输出的角色（例如规划）需要单独放宽；
    # 不设则按 graph.DEFAULT_REQUEST_TIMEOUT。
    request_timeout: Optional[float] = Field(default=None, gt=0, le=3600)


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
    """中断态响应。

    载荷只在这个响应里回显；"这条线程还在等人工"的权威来源是 checkpointer 里
    的 ``next``（见 ``/state``），不在这里另存一份内存副本——进程重启或那一轮
    走的是 SSE，内存副本就和 checkpoint 对不上了。
    """
    payload = payloads[0] if payloads else {}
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


async def _drained_response(graph, thread_id: str) -> dict:
    """本轮在节点边界被 drain 后的响应：以持久化后的真实快照为准。

    drain 之后本轮 invocation 在下一节点启动前结束，deferred stop 补写已由
    inner task 在释放执行权之前完成。这里重读快照，让调用方看到的是落盘后的
    ``force_stop`` 与已有产物，而不是一份执行前缓存。
    """
    try:
        snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        values = getattr(snapshot, "values", None) or {}
    except Exception:  # noqa: BLE001 - 快照读失败不影响已完成的终止
        values = {}
    if values:
        return _format_done_response(values)
    return {
        "status": "stopped",
        "thread_id": thread_id,
        "force_stop": True,
        "model_calls": 0,
    }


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


# ---------------------------------------------------------------- 停止信号
#
# 以下是**进程内**状态：进程崩溃/重启后丢失，本版本 /stop 不是 durable 命令。

#: thread_id -> stop_reason。in-flight 停止请求的进程内权威登记：只有
#: ``thread_id in ACTIVE_TASKS`` 时才写入，由该轮 inner task 的收尾消费。
STOP_REQUESTED: dict[str, str] = {}
#: thread_id -> 真实 inner graph task（ainvoke / astream 所在的 task）。
ACTIVE_TASKS: dict[str, asyncio.Task] = {}
#: thread_id -> 本轮 inner task 使用的 RunControl。请求 drain 用。
_ACTIVE_CONTROLS: dict[str, RunControl] = {}
#: thread_id -> {"type","summary","at"}：deferred stop 补写失败的可观察记录。
#: 成功补写后不保留成功记录——/state 从持久化 force_stop 推导 stopped。
STOP_ERRORS: dict[str, dict[str, str]] = {}


def _error_summary(exc: BaseException) -> str:
    """脱敏错误摘要：单行截断，不含 state dump。"""
    return " ".join(str(exc).split())[:200]


def _record_stop_error(thread_id: str, exc: BaseException) -> None:
    record = {
        "type": type(exc).__name__,
        "summary": _error_summary(exc),
        "at": datetime.now(timezone.utc).isoformat(),
    }
    STOP_ERRORS[thread_id] = record
    print(
        json.dumps(
            {
                "event": "stop_persistence_failed",
                "operation": "deferred_stop_persistence",
                "thread_id": thread_id,
                **record,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


async def _persist_deferred_stop(thread_id: str, graph, config: dict, reason: str) -> None:
    """inner invocation 让出控制后，补写 stop 状态（无 as_node 的 plain update）。

    本仓库锁定的 LangGraph 版本里，传 as_node 会按该节点的 writers 重算 next，
    把待执行节点推进或清空；只有无 as_node 的写入经探针验证能原样保留 next。
    写入前重新 aget_state，用执行结束后的真实 checkpoint 判断是否已停过。
    """
    try:
        snapshot = await graph.aget_state(config)
        values = getattr(snapshot, "values", None) or {}
        if values.get("force_stop"):
            return
        await graph.aupdate_state(
            config,
            {
                "force_stop": True,
                "approval_state": "stopped",
                "stop_reason": reason,
            },
        )
    except Exception as exc:  # noqa: BLE001 - 补写失败登记为可观察状态，不静默
        _record_stop_error(thread_id, exc)


async def _finalize_invocation(thread_id: str, graph, config: dict, token: object) -> str:
    """inner task 收尾：仍持有执行锁时完成 deferred stop 补写，然后清理并释放。

    清理顺序固定：task -> control -> stop 状态 -> 释放执行权；整个过程幂等。
    补写与清理都不让出给别的请求：执行锁要到最后一步才释放。

    返回本轮的停止收尾结果：``"none"``（没有停止请求）、``"persisted"``（补写
    成功或已无需补写）、``"failed"``（补写失败，已登记在 ``STOP_ERRORS``）。
    """
    cancelled = False
    outcome = "none"
    try:
        reason = STOP_REQUESTED.get(thread_id)
        if reason is not None:
            persist = asyncio.ensure_future(
                _persist_deferred_stop(thread_id, graph, config, reason)
            )
            try:
                await asyncio.shield(persist)
            except asyncio.CancelledError:
                # inner task 被取消也不能让补写半途丢掉；等它落定后再向上抛取消。
                cancelled = True
                await persist
            outcome = "failed" if thread_id in STOP_ERRORS else "persisted"
    finally:
        ACTIVE_TASKS.pop(thread_id, None)
        _ACTIVE_CONTROLS.pop(thread_id, None)
        STOP_REQUESTED.pop(thread_id, None)
        _release_thread(thread_id, token)
    if cancelled:
        raise asyncio.CancelledError()
    return outcome


async def _drive_invocation(
    thread_id: str, graph, config: dict, invoke, control: RunControl, token: object
):
    try:
        return await invoke(control)
    finally:
        await _finalize_invocation(thread_id, graph, config, token)


async def _run_graph_protected(
    thread_id: str, graph, config: dict, invoke, *, token: object
):
    """在独立 inner task 里跑图：执行权由 inner task 持有、收尾后释放。

    ``invoke(control)`` 返回本轮 graph 调用（``graph.ainvoke(..., control=control)``）。
    与旧版用 ``awaitable`` 的关键差别在所有权：进入本函数即接管 ``token``
    （来自调用方的 ``_hold_thread``），交给 inner task 在收尾时释放；外层请求被
    取消时，inner 仍照常跑到收尾并释放，外层只登记异常观察，绝不提前
    ``_release_thread``。调用方在调用本函数后不得再自行释放该 ``token``。

    ``shield`` 把内层 task 从外层取消中摘出来：请求被取消时外层立刻抛出
    ``CancelledError``（连接确实断了，如实告知），但图继续跑到下一个中断点
    或终态，checkpoint 因此总是落在一致的地方。之后调用方用 ``/state``
    就能查到真实进展，而不是面对一个悬空的线程。
    """
    control = RunControl()
    coro = _drive_invocation(thread_id, graph, config, invoke, control, token)
    try:
        inner = asyncio.ensure_future(coro)
    except BaseException:
        # 连 inner task 都没建起来：执行权还在本函数手里，必须还回去。
        coro.close()
        _release_thread(thread_id, token)
        raise
    ACTIVE_TASKS[thread_id] = inner
    _ACTIVE_CONTROLS[thread_id] = control
    STOP_ERRORS.pop(thread_id, None)
    try:
        return await asyncio.shield(inner)
    except asyncio.CancelledError:
        # 外层被取消（客户端断连）或 inner 自身被取消：inner 仍负责它的收尾。
        inner.add_done_callback(_consume_task_exception)
        raise


# ---------------------------------------------------------------- 线程执行锁
#
# 为什么需要 per-thread 锁：一个 thread_id 的 checkpoint 是共享的，两条请求
# 同时对同一线程跑图（例如客户端超时重发 approve、或 approve 还没返回又来了
# 一次 submit）会各自从同一 checkpoint 出发，互相覆盖对方的状态写入。
# 这里按 thread_id 串行化"真正驱动图执行"的端点：/submit、/approve、
# /stream-workflow、/resume-workflow。
#
# /stop 刻意不在这把锁里：它只做一次 aupdate_state 控制面写入，不驱动图。
# 若把 /stop 也挡在锁外拿不到锁就 409，上游超时链路下"停不下来"的问题会复现
# ——那正是这条路径要解决的事。

_THREAD_LOCKS: dict[str, asyncio.Lock] = {}
#: 当前正在驱动图执行的 thread_id 集合。锁对象本身能判 locked()，但流式端点
#: 在生成器里持锁，用集合能让 /stop 与 /state 只读地判断"这条线程还在跑"。
ACTIVE_THREADS: set[str] = set()
#: thread_id -> 本次持有者的令牌。释放时核对令牌，避免"重复释放把下一位持有者
#: 的锁放掉"（生成器的 finally 与异常路径可能各跑一次）。
_THREAD_OWNERS: dict[str, object] = {}


class ThreadBusy(RuntimeError):
    """该 thread_id 正在被另一条请求驱动执行（持锁中）。"""


#: 串行化 ``PATCH /config/models`` 的"写回 config.yaml + 重建图"。它不按
#: thread_id 分，因为配置只有一份：两条 PATCH 同时进来会互相踩文件与
#: ``app.state.graph``。
_CONFIG_PATCH_LOCK = asyncio.Lock()


def _thread_lock(thread_id: str) -> asyncio.Lock:
    lock = _THREAD_LOCKS.get(thread_id)
    if lock is None:
        lock = asyncio.Lock()
        _THREAD_LOCKS[thread_id] = lock
    return lock


def thread_busy(thread_id: str) -> bool:
    """该线程是否正在执行（只读判断，供 /stop 与 /state 报告用）。"""
    if thread_id in ACTIVE_THREADS:
        return True
    lock = _THREAD_LOCKS.get(thread_id)
    return bool(lock is not None and lock.locked())


async def _hold_thread(thread_id: str) -> object | None:
    """尝试独占一条线程的执行权；已被占用返回 None（不做任何等待）。

    "立即 409"是硬要求：调用方等一把被别人持有的锁，等于让一次重复请求
    挂在上游调用后面排队，而那正是要避免的重复执行。

    锁未被占用时 ``await lock.acquire()`` 直接返回、不让出事件循环，所以
    "检查—占用"之间没有别的请求能插进来。
    """
    lock = _thread_lock(thread_id)
    if lock.locked() or thread_id in ACTIVE_THREADS:
        return None
    await lock.acquire()
    token = object()
    _THREAD_OWNERS[thread_id] = token
    ACTIVE_THREADS.add(thread_id)
    return token


def _release_thread(thread_id: str, token: object | None = None) -> None:
    """释放执行权。给了 ``token`` 时只在它仍是当前持有者时才放。"""
    if token is not None and _THREAD_OWNERS.get(thread_id) is not token:
        return
    _THREAD_OWNERS.pop(thread_id, None)
    ACTIVE_THREADS.discard(thread_id)
    lock = _THREAD_LOCKS.pop(thread_id, None)
    if lock is not None and lock.locked():
        lock.release()


@asynccontextmanager
async def _thread_execution(thread_id: str):
    """独占一条线程的执行权；被占用时抛 :class:`ThreadBusy`。

    图执行端点不再使用它：执行权要由 inner graph task 持有到收尾（含 deferred
    stop 补写）完成才释放，所以那些端点自己 ``_hold_thread`` 并把 token 交给
    inner task。这里保留给"不驱动图、只需要独占"的调用方。
    """
    token = await _hold_thread(thread_id)
    if token is None:
        raise ThreadBusy(thread_id)
    try:
        yield
    finally:
        _release_thread(thread_id, token)


def _reset_thread_state() -> None:
    """把线程执行锁状态清空（仅供测试隔离用）。

    锁表是模块级全局的：上一条用例若在异常路径上漏了释放，下一条用例的
    ``/submit`` 会莫名其妙收到 409，排查起来完全不指向真实原因。整表清空
    而不是逐个 release，是因为表里可能残留未释放的持有者记录。

    同一理由一并清掉停止信号与 deferred stop 记录：它们也是进程内全局状态。
    """
    _THREAD_LOCKS.clear()
    ACTIVE_THREADS.clear()
    _THREAD_OWNERS.clear()
    STOP_REQUESTED.clear()
    ACTIVE_TASKS.clear()
    _ACTIVE_CONTROLS.clear()
    STOP_ERRORS.clear()


_STREAM_END = object()


def _sse_error_frame(payload: dict) -> str:
    return f"event: error\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _stopped_done_frame(graph, config: dict) -> str:
    """deferred stop 补写成功之后才发的 done 帧（status=stopped）。"""
    reason = ""
    result = None
    report = None
    try:
        snapshot = await graph.aget_state(config)
        values = _serialize_value(getattr(snapshot, "values", None) or {})
        reason = values.get("stop_reason") or ""
        fix = values.get("fix")
        execution = values.get("execution")
        report = fix or execution
        result = (fix or {}).get("final_artifact") or (execution or {}).get("artifact")
    except Exception:  # noqa: BLE001 - 快照失败不影响 stopped 这一事实
        pass
    payload: dict[str, Any] = {"status": "stopped", "stop_reason": reason}
    if result is not None:
        payload["result"] = result
    if report is not None:
        payload["report"] = report
    return f"event: done\ndata: {json.dumps(payload, ensure_ascii=False, default=_json_default)}\n\n"


async def _pump_stream(
    thread_id: str,
    graph,
    config: dict,
    frames_factory,
    control: RunControl,
    token: object,
    queue: asyncio.Queue,
) -> None:
    """inner SSE 驱动 task：自己的帧放进队列，并承担收尾与释放执行权。

    外层生成器只负责转发队列里的帧。客户端断开时外层生成器被关闭，inner task
    不受影响：它继续跑到本轮结束，在 finally 里完成 deferred stop 补写后释放锁。

   """
    try:
        try:
            async for frame in frames_factory(control):
                await queue.put(frame)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - 构造/驱动阶段的兜底错误帧
            await queue.put(
                _sse_error_frame({"message": str(exc), "type": type(exc).__name__})
            )
    finally:
        outcome = "none"
        try:
            outcome = await _finalize_invocation(thread_id, graph, config, token)
        finally:
            # 停止收尾的终帧必须在补写之后才发：补写失败时不能声称 stopped，
            # 只能推一个可见的 error 帧（/state 同时会报 persistence_failed）。
            if outcome == "persisted":
                await queue.put(await _stopped_done_frame(graph, config))
            elif outcome == "failed":
                await queue.put(
                    _sse_error_frame(
                        {
                            "message": "执行结束后补写 stop 状态失败，详情见 /state",
                            "type": "StopPersistenceError",
                            "code": "stop_persistence_failed",
                        }
                    )
                )
            await queue.put(_STREAM_END)


async def _guarded_stream(
    thread_id: str, graph, config: dict, frames_factory, *, recheck=None
):
    """持执行权转发 SSE 帧；执行权归 inner task，连接断开也不会提前释放。

    锁在生成器真正开始迭代时才取：``StreamingResponse`` 可能还没被消费就结束，
    在端点里先取锁会让那条路径把锁带走。

    ``recheck`` 是取得执行权之后、开始驱动图之前的权威复核（见
    ``_stream_start_recheck`` / ``_stream_resume_recheck``）。端点里的预检发生在
    锁外，只能用来在极常见的情形下省一次取锁；真正决定"能不能驱动图"的是这里的
    复核。复核不通过时推一个携带 ``code`` 的 error 帧后直接结束——响应头早已随
    第一次迭代发出，改不了状态码，但绝不能照样驱动图。

    ``frames_factory(control)`` 返回本轮 SSE 帧生成器；RunControl 由这里创建并
    交给 inner task，``/stop`` 通过它请求 drain。

    **残余标签歧义**：预检与取锁之间如果发生了别的请求，预检看到的
    ``awaiting_human``/``thread_busy`` 标签可能已经不是最新事实。它只影响已返回的
    SSE 响应里 error 帧的文案，不会让被拒绝的请求执行任何节点。
    """
    token = await _hold_thread(thread_id)
    if token is None:
        # 端点已做过一次"是否被占用"的预检，这里只剩极窄的竞争窗口；
        # 如实推一个 error 帧，而不是静默让两条执行并存。
        yield _sse_error_frame(
            {
                "message": f"thread_id={thread_id} 正在执行中，已拒绝重复驱动",
                "type": "ThreadBusy",
                "code": "thread_busy",
            }
        )
        return
    handed_off = False
    try:
        if recheck is not None:
            problem = await recheck()
            if problem is not None:
                yield _sse_error_frame(problem)
                return
        control = RunControl()
        queue: asyncio.Queue = asyncio.Queue()
        inner = asyncio.ensure_future(
            _pump_stream(thread_id, graph, config, frames_factory, control, token, queue)
        )
        ACTIVE_TASKS[thread_id] = inner
        _ACTIVE_CONTROLS[thread_id] = control
        STOP_ERRORS.pop(thread_id, None)
        handed_off = True
        while True:
            item = await queue.get()
            if item is _STREAM_END:
                break
            yield item
    finally:
        if not handed_off:
            _release_thread(thread_id, token)


async def _awaiting_human_response(thread_id: str, next_nodes: list[str], hint: str) -> JSONResponse:
    """线程停在人工断点上时 start 端点的统一拒绝响应。"""
    return JSONResponse(
        status_code=409,
        content={
            "status": "error",
            "code": "awaiting_human",
            "detail": (
                f"thread_id={thread_id} 已停在待恢复的断点上"
                f"（next={next_nodes}），请先用 {hint} 处理该断点"
                "，或换一个 thread_id 发起新任务"
            ),
            "next": next_nodes,
        },
    )


async def _start_conflict(request: Request, thread_id: str, *, hint: str) -> JSONResponse | None:
    """start 端点（/submit、/stream-workflow）的锁外预检：返回 None 才能继续。

    顺序：**先看执行权，再看断点**。真正正在执行的线程立即 409 ``thread_busy``；
    没有任何请求在驱动它时，才去读 checkpoint 区分"停在人工断点"（409
    ``awaiting_human``）与"停在非中断工作节点"（409 ``not_an_interrupt``）。

    为什么先看执行权：执行中的 checkpoint 正在变化（``/approve`` 刚启动、
    ``next`` 还没从 ``human_approval`` 改写成下一个节点），拿它去套
    ``not_an_interrupt`` 的判据会把"正在跑"误报成"断点损坏"，那是个假错误。
    busy-2 契约（停在人工断点、被占用的线程上 ``/stream-workflow`` 仍回
    ``awaiting_human``）在这里由第二次快照读满足：只有确认**没有真实执行**
    时才读快照，故标签不来自变化中的 checkpoint。

    这里读到的一切都只用于生成错误响应，**绝不授权执行**——真正决定能否驱动图
    的是拿到执行锁之后的锁内复核（``_lock_scoped_conflict``）。
    """
    if thread_busy(thread_id):
        next_nodes = await _next_nodes_safe(request, thread_id)
        if next_nodes is not None and any(n in HUMAN_INTERRUPT_NODES for n in next_nodes):
            return await _awaiting_human_response(thread_id, next_nodes, hint)
        return _thread_busy_response(thread_id)
    return await _snapshot_conflict(request, thread_id, hint=hint)


async def _next_nodes_safe(request: Request, thread_id: str) -> list[str] | None:
    """只用于错误响应分支产文的快照读：读不到就返回 None。"""
    try:
        snapshot = await _pending_state(request, thread_id)
    except Exception:  # noqa: BLE001 - 读不到快照就按 thread_busy 报，绝不误报 not_an_interrupt
        return None
    return list(getattr(snapshot, "next", ()) or ())


async def _snapshot_conflict(request: Request, thread_id: str, *, hint: str) -> JSONResponse | None:
    """线程未被占用时，按 checkpoint 的 next 拒绝重复启动。"""
    snapshot = await _pending_state(request, thread_id)
    next_nodes = list(getattr(snapshot, "next", ()) or ())
    if any(node in HUMAN_INTERRUPT_NODES for node in next_nodes):
        return await _awaiting_human_response(thread_id, next_nodes, hint)
    if next_nodes:
        return _non_interrupt_node_response(thread_id, next_nodes)
    return None


async def _lock_scoped_conflict(
    request: Request, thread_id: str, *, hint: str
) -> JSONResponse | None:
    """持锁后的权威复核：决定能不能驱动图，必须用锁内读到的快照。"""
    return await _snapshot_conflict(request, thread_id, hint=hint)


async def _retry_conflict(request: Request, thread_id: str) -> JSONResponse | None:
    """``/retry`` 的冲突校验：返回 None 才能恢复重跑。

    仅用于判断"这条线程能不能用 retry 恢复"：不存在（404）、已无待执行节点
    （409）、停在人工断点上（409 awaiting_human，不能拿 retry 绕过审批）。
    锁外预检与锁内复核走同一份判据，后者才是权威。
    """
    snapshot = await _pending_state(request, thread_id)
    next_nodes = list(getattr(snapshot, "next", ()) or ())
    values = getattr(snapshot, "values", None) or {}
    if not values:
        return JSONResponse(
            status_code=404,
            content={
                "status": "error",
                "detail": f"thread_id={thread_id} 不存在，请先调用 /submit 或 /stream-workflow",
            },
        )
    if not next_nodes:
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "detail": (
                    f"thread_id={thread_id} 已经没有待执行的节点（流程已结束），"
                    "没有可恢复重跑的部分；要开新任务请用 /submit"
                ),
                "next": [],
            },
        )
    if any(node in HUMAN_INTERRUPT_NODES for node in next_nodes):
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "code": "awaiting_human",
                "detail": (
                    f"thread_id={thread_id} 停在人工断点上（next={next_nodes}），"
                    "请用 /approve 处理该断点，/retry 不会替人做决定"
                ),
                "next": next_nodes,
            },
        )
    return None


async def _stream_start_recheck(request: Request, thread_id: str) -> dict | None:
    """``/stream-workflow`` 取得执行权后的复核（推 error 帧，不驱动图）。"""
    problem = await _snapshot_conflict(request, thread_id, hint="/resume-workflow")
    if problem is None:
        return None
    status = problem.status_code
    body = json.loads(problem.body.decode("utf-8"))
    return {
        "message": body.get("detail", ""),
        "type": "ThreadBusy",
        "code": body.get("code") or ("thread_busy" if status == 409 else "conflict"),
        "thread_id": thread_id,
    }


async def _stream_resume_recheck(request: Request, thread_id: str) -> dict | None:
    """``/resume-workflow`` 取得执行权后的复核（推 error 帧，不驱动图）。"""
    snapshot = await _pending_state(request, thread_id)
    problem = _interrupt_gate(snapshot, thread_id)
    if problem is None:
        return None
    body = json.loads(problem.body.decode("utf-8"))
    return {
        "message": body.get("detail", ""),
        "type": "ThreadBusy",
        "code": body.get("code") or "conflict",
        "thread_id": thread_id,
    }


def _thread_busy_response(thread_id: str) -> JSONResponse:
    """线程正在执行时统一的 409 响应。"""
    return JSONResponse(
        status_code=409,
        content={
            "status": "error",
            "code": "thread_busy",
            "thread_id": thread_id,
            "detail": (
                f"thread_id={thread_id} 正在执行中（上一轮请求还在驱动图，或客户端已超时"
                "但服务端仍在跑）。请先用 GET /state/{thread_id} 查看进展；"
                "要终止请调用 POST /stop（它不排队、不触达模型）"
            ),
        },
    )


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
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        pool = AsyncConnectionPool(
            conninfo=dsn,
            max_size=int(os.getenv("DB_POOL_MAX_SIZE", "10")),
            kwargs={"autocommit": True, "row_factory": dict_row},
            open=False,
        )
        await pool.open()
        await pool.wait()
        # 与 sqlite 分支一致的类型白名单：状态里的 Pydantic 模型经 msgpack
        # 反序列化，不登记在严格模式下会被拒（见模块 docstring 第 3 条）。
        serde = JsonPlusSerializer(allowed_msgpack_modules=SCHEMAS_ALLOWLIST)
        saver = AsyncPostgresSaver(pool, serde=serde)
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
            _shutdown_usage_reporter()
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
            _shutdown_usage_reporter()
            await close()


def _shutdown_usage_reporter(timeout: float = 2.0) -> None:
    """退出前尽力把待投递用量排空，然后停掉发送线程。

    为什么要在 lifespan 收尾做：outbox 里的记录只有投递成功才会删除，
    发送线程是 daemon——进程一退，队列里那些还没投递成功的记录要等下次启动
    才被重投。这里先同步冲一轮（有 endpoint 时通常一轮就清空），再停线程，
    把"进程正常退出"这一种情况从"要等下次启动"里摘出来。

    任何异常都吞掉：退出路径上记账失败不该让进程以异常状态收场。
    """
    reporter = usage_reporter.peek_reporter()
    if reporter is None:
        return
    try:
        reporter.flush(rounds=1)
    except Exception:  # noqa: BLE001
        pass
    try:
        if reporter.sender is not None:
            reporter.sender.stop(timeout)
    except Exception:  # noqa: BLE001
        pass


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


def _non_interrupt_node_response(thread_id: str, next_nodes: list[str]) -> JSONResponse:
    """线程停在**非中断节点**上时，/approve 与 /resume-workflow 的统一拒绝响应。

    为什么不能用 approve 去 resume 这种线程：线程停在 ``gpt_review`` /
    ``deepseek_execute`` 这类工作节点上，说明上一轮调用是**中途结束**的
    （例如上游 502 让节点抛错），并没有 interrupt() 在等人拍板。此时
    ``Command(resume=...)`` 里的 resume 值不会被任何挂起的 interrupt 消费，
    节点只是被重新执行一遍——调用方以为自己的 approve / comment / 门禁决策
    生效了，实际那些字段全部丢失。正确出口是恢复重跑：``POST /retry``。
    """
    return JSONResponse(
        status_code=409,
        content={
            "status": "error",
            "code": "not_an_interrupt",
            "thread_id": thread_id,
            "next": list(next_nodes),
            "detail": (
                f"thread_id={thread_id} 停在非中断节点（next={list(next_nodes)}），"
                "这里不是在等人拍板，而是在上一轮调用中途结束了。"
                "/approve 不会对非中断节点做 resume；请改用 POST /retry "
                f"（body: {{\"thread_id\": \"{thread_id}\"}}）从当前断点恢复重跑，"
                "或用 POST /stop 终止"
            ),
        },
    )


def _interrupt_gate(snapshot, thread_id: str) -> JSONResponse | None:
    """校验"能不能 resume"：只有停在人工断点集合上才允许。

    返回 ``None`` 表示放行；否则返回该直接回给调用方的错误响应：
    - 没有断点（已结束或不存在）→ 原样沿用 404/409 的既有语义；
    - 停在非中断节点 → 409 并指向 ``POST /retry``。
    """
    next_nodes = list(getattr(snapshot, "next", ()) or ())
    if not next_nodes:
        return _resume_conflict_response(thread_id, snapshot)
    if not any(node in HUMAN_INTERRUPT_NODES for node in next_nodes):
        return _non_interrupt_node_response(thread_id, next_nodes)
    return None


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
            # 单次上游请求超时（秒）；缺省 None 表示用 graph.DEFAULT_REQUEST_TIMEOUT。
            "request_timeout": conf.get("request_timeout"),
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

    ``base_url`` / ``api_key_env`` / ``reasoning_effort`` 的空串 → ``None``（删掉该行，回落默认）。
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
    if req.reasoning_effort is not None:
        changes["reasoning_effort"] = req.reasoning_effort.strip() or None
    if req.disable_thinking is not None:
        changes["disable_thinking"] = req.disable_thinking
    if req.request_timeout is not None:
        changes["request_timeout"] = req.request_timeout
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
                "detail": (
                    "至少需要提供一个要修改的字段（name/provider/base_url/api_key_env/"
                    "temperature/max_tokens/reasoning_effort/disable_thinking/request_timeout）"
                ),
            },
        )

    if _get_graph(request) is None:
        return _graph_unavailable_response(request)

    # 串行化"写回 config.yaml + 重建图"：两条 PATCH 同时进来时，后一条的
    # apply_model_patch 会读到前一条写了一半的文件，_remount_graph 也会
    # 交错着替换 app.state.graph，两个响应各自看到的 models 快照对不上。
    async with _CONFIG_PATCH_LOCK:
        try:
            cfg = apply_model_patch(config_path(), req.role, changes)
        except ConfigPatchError as exc:
            return JSONResponse(
                status_code=500, content={"status": "error", "detail": str(exc)}
            )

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
    """发起协作任务；停在人工审批时返回 pending_approval。

    并发语义分两层：锁外预检只负责"早拒绝"（省一次取锁）；真正决定能不能驱动
    图的是取得执行锁之后的锁内复核（``_lock_scoped_conflict``）。两者都读
    checkpoint，但只有后者在"没有别的请求在驱动这条线程"的前提下读取，因此不会
    把执行中变化中的 checkpoint 当成断点判据。
    """
    graph = _get_graph(request)
    if graph is None:
        return _graph_unavailable_response(request)

    precheck = await _start_conflict(request, req.thread_id, hint="/approve")
    if precheck is not None:
        return precheck

    token = await _hold_thread(req.thread_id)
    if token is None:
        return await _start_busy_response(request, req.thread_id)
    handed = False
    try:
        in_lock = await _lock_scoped_conflict(request, req.thread_id, hint="/approve")
        if in_lock is not None:
            return in_lock
        config = {"configurable": {"thread_id": req.thread_id}}
        try:
            handed = True
            result = await _run_graph_protected(
                req.thread_id,
                graph,
                config,
                lambda control: graph.ainvoke(
                    {"messages": [HumanMessage(content=req.message)]},
                    config,
                    control=control,
                ),
                token=token,
            )
        except GraphDrained:
            return await _drained_response(graph, req.thread_id)
        except GraphInterrupt as exc:  # 兼容抛异常的旧行为
            return _pending_response(
                req.thread_id,
                _extract_interrupt_payloads(
                    {"__interrupt__": _interrupts_from_exception(exc)}
                ),
            )
        except Exception as exc:  # noqa: BLE001 - 模型/网络错误要让调用方看见原因
            return JSONResponse(
                status_code=502,
                content={"status": "error", "detail": f"{type(exc).__name__}: {exc}"},
            )
    finally:
        if not handed:
            _release_thread(req.thread_id, token)

    payloads = _extract_interrupt_payloads(result)
    if payloads:
        return _pending_response(req.thread_id, payloads)
    return _format_done_response(result)


async def _start_busy_response(request: Request, thread_id: str) -> JSONResponse:
    """start 端点在取锁失败时的响应：人工断点仍报 awaiting_human，其余报 busy。"""
    next_nodes = await _next_nodes_safe(request, thread_id)
    if next_nodes is not None and any(n in HUMAN_INTERRUPT_NODES for n in next_nodes):
        return await _awaiting_human_response(thread_id, next_nodes, "/approve")
    return _thread_busy_response(thread_id)


@app.post("/approve")
async def approve(req: ApproveRequest, request: Request):
    """恢复人工审批：approve 放行 / revise_partial 局部微调 / replan_full 方向重构。

    resume/control 端点的并发顺序与 start 端点相反：**先判执行权**。真正正在
    执行的线程立即 409 ``thread_busy``，且在判 busy 之前不读可能正在变化的
    checkpoint、不调用 ``_non_interrupt_node_response``——否则会把"正在跑"误报
    成 ``not_an_interrupt``。
    """
    graph = _get_graph(request)
    if graph is None:
        return _graph_unavailable_response(request)

    if thread_busy(req.thread_id):
        return _thread_busy_response(req.thread_id)

    snapshot = await _pending_state(request, req.thread_id)
    rejection = _interrupt_gate(snapshot, req.thread_id)
    if rejection is not None:
        return rejection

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

    token = await _hold_thread(req.thread_id)
    if token is None:
        return _thread_busy_response(req.thread_id)
    handed = False
    try:
        # 锁内重读：锁外读到的 snapshot 只用于早拒绝，不能授权状态变更。
        in_lock = await _pending_state(request, req.thread_id)
        rejection = _interrupt_gate(in_lock, req.thread_id)
        if rejection is not None:
            return rejection
        config = {"configurable": {"thread_id": req.thread_id}}
        try:
            handed = True
            result = await _run_graph_protected(
                req.thread_id,
                graph,
                config,
                lambda control: graph.ainvoke(
                    Command(resume=resume_payload), config, control=control
                ),
                token=token,
            )
        except GraphDrained:
            return await _drained_response(graph, req.thread_id)
        except GraphInterrupt as exc:
            return _pending_response(
                req.thread_id,
                _extract_interrupt_payloads(
                    {"__interrupt__": _interrupts_from_exception(exc)}
                ),
            )
        except Exception as exc:  # noqa: BLE001
            return JSONResponse(
                status_code=502,
                content={"status": "error", "detail": f"{type(exc).__name__}: {exc}"},
            )
    finally:
        if not handed:
            _release_thread(req.thread_id, token)

    payloads = _extract_interrupt_payloads(result)
    if payloads:
        return _pending_response(req.thread_id, payloads, _gate_echo(result))
    return _format_done_response(result)


@app.post("/retry")
async def retry(req: RetryRequest, request: Request):
    """从非中断节点恢复重跑（上一轮调用中途结束的线程）。

    为什么需要单独的入口：线程停在 ``gpt_review`` / ``deepseek_execute`` 这类
    工作节点上时，``next`` 非空但**没有任何 interrupt**在等人——上一轮调用于是
    中途抛错/超时结束了。这种线程不能走 ``/approve``（resume 值无处消费，见
    ``_non_interrupt_node_response``），也不能再 ``/submit``（会把新需求混进
    半截状态）。恢复的正确调用是 ``ainvoke(None, config)``：不喂新输入、不喂
    resume，让 checkpoint 里 ``next`` 指到的节点重新执行。

    请求体用 :class:`RetryRequest`：``thread_id`` 必填，``message`` 只是可选排查
    备注、不参与执行，避免调用方为了凑字段而编一个无意义的需求。
    """
    graph = _get_graph(request)
    if graph is None:
        return _graph_unavailable_response(request)

    # resume/control 端点统一先判执行权：真正在执行中的线程立即 409 thread_busy，
    # 判 busy 之前不去读可能正在变化的 checkpoint。
    if thread_busy(req.thread_id):
        return _thread_busy_response(req.thread_id)

    precheck = await _retry_conflict(request, req.thread_id)
    if precheck is not None:
        return precheck

    token = await _hold_thread(req.thread_id)
    if token is None:
        return _thread_busy_response(req.thread_id)
    handed = False
    try:
        # 锁内重读并重新校验：锁外预检不能授权状态变更。
        in_lock = await _retry_conflict(request, req.thread_id)
        if in_lock is not None:
            return in_lock
        config = {"configurable": {"thread_id": req.thread_id}}
        try:
            handed = True
            result = await _run_graph_protected(
                req.thread_id,
                graph,
                config,
                lambda control: graph.ainvoke(None, config, control=control),
                token=token,
            )
        except GraphDrained:
            return await _drained_response(graph, req.thread_id)
        except GraphInterrupt as exc:
            return _pending_response(
                req.thread_id,
                _extract_interrupt_payloads(
                    {"__interrupt__": _interrupts_from_exception(exc)}
                ),
            )
        except Exception as exc:  # noqa: BLE001
            return JSONResponse(
                status_code=502,
                content={"status": "error", "detail": f"{type(exc).__name__}: {exc}"},
            )
    finally:
        if not handed:
            _release_thread(req.thread_id, token)

    payloads = _extract_interrupt_payloads(result)
    if payloads:
        return _pending_response(req.thread_id, payloads)
    return _format_done_response(result)


@app.post("/stop")
async def stop(req: StopRequest, request: Request):
    """终止一条协作线程：**不经过任何上游模型调用**。

    为什么单开一条路径，而不是复用 ``/approve`` + ``action="stop"``：

    ``/approve`` 的语义是"恢复被挂起的图"，恢复后图要跑完当前节点的剩余逻辑、
    再按路由分流。落在 ``retry_exhausted_interrupt`` 这类节点上时，恢复会先把
    该节点剩余的分支判断做完；如果那之前还排着一次模型调用（重规划、复核），
    停止就得等那次调用返回——上游超时 502 的时候，恰恰是它等不到的时候。

    实测过的现场：上游返回 ``502 OpenAITimeoutError``，此时调 ``/approve`` 去
    stop，请求自己也会卡在同一条超时链路上，停止指令等于没送到。

    两条路径，按是否真有 inner graph task 区分：

    1. **in-flight**（``thread_id in ACTIVE_TASKS``）：登记进程内
       ``STOP_REQUESTED`` 并通过本轮 ``RunControl`` 请求 drain，立即返回 200。
       当前节点可以跑完，但下一节点不再启动；本轮结束后由 inner task 在仍持有
       执行权时补写 ``force_stop``/``approval_state``/``stop_reason``。返回里的
       ``force_stop: true`` 只表示"停止请求已登记"，不等于已持久化或线程已停。
       这是**进程内**信号：进程崩溃/重启会丢失，不是 durable 命令。
    2. **同步/idle**（没有真实 inner task，包括仅被占锁但没有图在跑的线程）：
       纯控制面写入——有挂起点时 ``as_node`` 取挂起节点名以清空 ``next``，
       没有挂起点时只写 ``force_stop``；写失败返回 502，不假报 stopped。
       不调 ``ainvoke``、不 resume，因此不会触碰任何模型。
    """
    graph = _get_graph(request)
    if graph is None:
        return _graph_unavailable_response(request)

    if req.thread_id in ACTIVE_TASKS:
        # 真实 inner graph task 在跑：只登记停止请求并请求 drain，不碰 checkpoint。
        STOP_REQUESTED[req.thread_id] = req.reason or "stop requested via /stop"
        control = _ACTIVE_CONTROLS.get(req.thread_id)
        if control is not None:
            control.request_drain("stop")
        return {
            "thread_id": req.thread_id,
            "status": "stop_requested",
            "stop_status": "requested",
            "in_flight": True,
            "force_stop": True,
            "model_calls": 0,
        }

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

    after = await _pending_state(request, req.thread_id)
    after_next = list(getattr(after, "next", ()) or ())
    after_values = getattr(after, "values", None) or {}
    return {
        "thread_id": req.thread_id,
        "status": "stopped",
        "stop_status": "stopped",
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
    # 一切以 checkpoint 里的 next 为准：它来自 checkpointer，跨重启/跨端点
    # 都是同一份事实。曾经的进程内 PENDING 字典只在同步端点亲手发起的那一轮
    # 里才有条目，后端一重启、或那一轮走的是 SSE、或线程是更早的进程留下的，
    # next 非空而 pending_approval 报 False，同一个响应里两个字段互相矛盾。
    # 现在 pending_approval 的判据收窄为"next 落在人工断点上"，由
    # _approval_stage_of 统一给出。
    approval_stage = _approval_stage_of(values, next_nodes)
    stop_status = _stop_status_of(thread_id, values)
    body: dict[str, Any] = {
        "thread_id": thread_id,
        "next": next_nodes,
        # 该线程此刻是否正被某条请求驱动执行。读状态的人据此区分
        # "停在断点等人"和"还在跑、先别重复驱动"。
        "running": thread_busy(thread_id),
        # 语义收窄：pending_approval 只表示"正在等人工决策"，不再等同于
        # "next 非空"。线程被中途挂起在 deepseek_execute 之类的工作节点上时，
        # 恢复后是继续干活而不是等人拍板，把它报成 pending_approval 会让调用方
        # 去点一个并不存在的审批。想判断"还有没有未完成的活"，看 next 即可。
        "pending_approval": approval_stage == "awaiting_human",
        "approval_stage": approval_stage,
        # 停止请求的当前状态（requested / stopped / persistence_failed / 无）。
        # 值来自进程内登记与持久化记录，见 _stop_status_of 的优先级说明。
        "stop_status": stop_status,
        "values": values,
    }
    if stop_status == "persistence_failed":
        # 脱敏摘要（类型/单行摘要/时间），不含 state dump 或密钥。
        error = STOP_ERRORS.get(thread_id) or {}
        body["stop_error"] = dict(error)
    return body


def _stop_status_of(thread_id: str, values: dict) -> str | None:
    """导出停止状态，优先级固定（高→低）：

    1. ``STOP_ERRORS`` 有记录 → ``persistence_failed``（含脱敏摘要由调用方从
       ``STOP_ERRORS`` 读取，这里只给状态名）；
    2. ``thread_id in ACTIVE_TASKS`` 且已登记停止请求 → ``requested``（仍在跑，
       这是"停止已送达、等节点边界"的诚实回答）；
    3. 没有 pending/error registry 项且持久化 ``values.force_stop`` 为真 → ``stopped``；
    4. 否则 ``None``（没有停止语义，例如正常待审批/运行中）。

    成功补写后不保留成功记录：stopped 直接从持久化的 ``force_stop`` 推导，
    这样进程重启后依然成立。
    """
    if thread_id in STOP_ERRORS:
        return "persistence_failed"
    if thread_id in ACTIVE_TASKS and thread_id in STOP_REQUESTED:
        return "requested"
    if values.get("force_stop"):
        return "stopped"
    return None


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
    if any(node in HUMAN_INTERRUPT_NODES for node in next_nodes):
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


async def stream_graph_events(
    graph, graph_input: Any, thread_id: str, control: RunControl | None = None
):
    """把一次 astream 的 chunk 序列化为 SSE 帧。

    ``/stream-workflow`` 传初始输入，``/resume-workflow`` 传 ``Command(resume=...)``，
    共用同一套 ``custom`` / ``updates`` / ``interrupt`` 处理逻辑。
    中断时只发 ``interrupt``、不发 ``done``，否则客户端会误判任务已结束。

    ``control`` 是本轮 RunControl；``/stop`` 通过它请求 drain 时，本次 invocation
    会在节点边界结束并抛 ``GraphDrained``。drain 后的终态帧不在这里发：补写
    stop 状态发生在 inner task 收尾、本生成器返回之后，由 ``_pump_stream`` 在补写
    成功后才推 ``event: done``（status=stopped）或失败 error 帧。
    """
    config = {"configurable": {"thread_id": thread_id}}
    interrupted = False
    drained = False
    final_values: dict = {}
    try:
        async for chunk in graph.astream(
            graph_input,
            config=config,
            stream_mode=["updates", "custom"],
            version="v2",
            control=control,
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

    except GraphDrained:
        # drain：当前节点已跑完、下一节点未启动；stop 补写由 inner task 收尾负责。
        drained = True

    except GraphInterrupt as exc:  # 兼容抛异常的旧行为
        interrupted = True
        for intr in _interrupts_from_exception(exc):
            payload = _serialize_value(getattr(intr, "value", intr))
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

    if interrupted or drained:
        return

    # 终态：把最终状态快照一并带出，客户端不必再额外查询。
    try:
        snapshot = await graph.aget_state(config)
        final_values = _serialize_value(getattr(snapshot, "values", None) or {})
    except Exception:  # noqa: BLE001 - 快照失败不影响 done 事件本身
        final_values = {}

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

    precheck = await _start_conflict(request, req.thread_id, hint="/resume-workflow")
    if precheck is not None:
        return precheck

    initial_input = {"messages": [HumanMessage(content=req.message)]}

    async def _recheck():
        return await _stream_start_recheck(request, req.thread_id)

    return StreamingResponse(
        _guarded_stream(
            req.thread_id,
            graph,
            {"configurable": {"thread_id": req.thread_id}},
            lambda control: stream_graph_events(
                graph, initial_input, req.thread_id, control
            ),
            recheck=_recheck,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/resume-workflow")
async def resume_workflow(req: ResumeRequest, request: Request):
    """SSE：从断点恢复（放行 / 微调 / 重构），后续节点事件照常推送。

    resume/control 端点先判执行权：线程正在执行时立即 409 ``thread_busy``，
    不去读可能正在变化的 checkpoint（否则会把"正在跑"误报成
    ``not_an_interrupt``）。真正的权限判定在取得执行锁之后（``_stream_resume_recheck``）。
    """
    graph = _get_graph(request)
    if graph is None:
        return _graph_unavailable_response(request)

    if thread_busy(req.thread_id):
        return _thread_busy_response(req.thread_id)

    snapshot = await _pending_state(request, req.thread_id)
    rejection = _interrupt_gate(snapshot, req.thread_id)
    if rejection is not None:
        return rejection

    async def _recheck():
        return await _stream_resume_recheck(request, req.thread_id)

    return StreamingResponse(
        _guarded_stream(
            req.thread_id,
            graph,
            {"configurable": {"thread_id": req.thread_id}},
            lambda control: stream_graph_events(
                graph, Command(resume=req.resume), req.thread_id, control
            ),
            recheck=_recheck,
        ),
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
