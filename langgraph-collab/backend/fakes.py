"""可脚本化的假模型，用于在不消耗真实 API 的前提下驱动全链路。

为什么不用"一个按位置消费的列表"：GPT 这一个角色同时服务于
``gpt_review``（要 ``Review``）与 ``gpt_refine``（要 ``RevisedPlan``），
按位置排队的写法稍有回环就会错位。所以这里按 **schema** 分队列：

    FakeModels(
        gemini=[Plan(...)],                     # 单个 schema 时可直接给列表
        gpt={Review: [...], RevisedPlan: [...]},# 多 schema 角色用 dict
        deepseek={ExecutionReport: [...], FixReport: [...]},
    )

某 schema 的队列耗尽后，若有 ``defaults`` 则重复返回该默认值，
否则抛 AssertionError——"模型被多调了一次"应当被发现，而不是静默通过。
队列元素可以放异常实例，用来模拟模型调用失败。

两个入口：

- ``with_structured_output(schema)`` → ``_Runner``，模拟 tool_choice 路径；
- ``invoke(messages)`` → 模拟普通文本路径。它从提示词里读
  ``【目标 Schema】<类名>`` 标记来挑队列（该标记由 ``structured.schema_instructions``
  写入），因此顺带验证了"Schema 说明确实进了提示词"。队列元素是 ``str`` 时
  原样当作模型正文返回，用来构造畸形 JSON 之类的解析失败场景。
"""

from __future__ import annotations

import json
import re
import threading
from typing import Any

from langchain_core.messages import AIMessage

from schemas import ExecutionReport, FixReport, Plan, Review, RevisedPlan

_KNOWN_SCHEMAS = {
    cls.__name__: cls
    for cls in (Plan, Review, ExecutionReport, RevisedPlan, FixReport)
}

# structured.schema_instructions 写进提示词的标记
_SCHEMA_MARKER_RE = re.compile(r"【目标 Schema】\s*([A-Za-z_][A-Za-z0-9_]*)")


class _Runner:
    """``with_structured_output(schema)`` 的返回值，负责按 schema 吐响应。"""

    def __init__(self, owner: "FakeRole", schema: type):
        self._owner = owner
        self._schema = schema

    def invoke(self, messages, config=None, **_kwargs) -> Any:
        return self._owner.run(self._schema, messages)

    async def ainvoke(self, messages, config=None, **_kwargs) -> Any:
        return self._owner.run(self._schema, messages)


def _normalize_queues(spec) -> dict[type, list]:
    """把"列表"或"{schema: 列表}"统一成 schema 到剩余响应队列的映射。"""
    if spec is None:
        return {}
    if isinstance(spec, dict):
        return {schema: list(items or []) for schema, items in spec.items()}
    return {None: list(spec)}


class FakeRole:
    """单个模型角色的脚本队列（线程安全：节点在 ainvoke 下跑在线程池里）。"""

    def __init__(self, name: str, spec=None, defaults: dict | None = None):
        self.name = name
        self._queues = _normalize_queues(spec)
        self._defaults = dict(defaults or {})
        self._lock = threading.Lock()
        self.calls: list[dict] = []

    def with_structured_output(self, schema, **_kwargs):
        return _Runner(self, schema)

    # --- 内部：取一条脚本响应 -------------------------------------------

    def _next_response(self, schema: type | None) -> Any:
        # 明确按 schema 登记的队列优先
        queue = self._queues.get(schema)
        if queue:
            return queue.pop(0)
        # 其次是"未分 schema"的通配队列
        wildcard = self._queues.get(None)
        if wildcard:
            return wildcard.pop(0)
        if schema in self._defaults:
            return self._defaults[schema]
        if None in self._defaults:
            return self._defaults[None]
        name = getattr(schema, "__name__", "任意 schema")
        raise AssertionError(f"{self.name} 的脚本响应已耗尽，但节点又请求了 {name}")

    @staticmethod
    def _schema_from_messages(messages) -> type | None:
        """从提示词里的 ``【目标 Schema】`` 标记反查 schema 类。"""
        for message in reversed(list(messages or [])):
            text = getattr(message, "content", "")
            if not isinstance(text, str):
                continue
            match = _SCHEMA_MARKER_RE.search(text)
            if match:
                return _KNOWN_SCHEMAS.get(match.group(1))
        return None

    def run_raw(self, schema: type | None, messages) -> Any:
        with self._lock:
            self.calls.append(
                {"schema": getattr(schema, "__name__", "None"), "messages": messages}
            )
            return self._next_response(schema)

    def run(self, schema: type, messages) -> Any:
        response = self.run_raw(schema, messages)
        if isinstance(response, BaseException):
            raise response
        # 通配队列允许放任意 schema，此时仍校验类型以便尽早暴露写错的脚本
        if not isinstance(response, schema):
            raise AssertionError(
                f"{self.name} 期望返回 {schema.__name__}，实际拿到 {type(response).__name__}"
            )
        return response

    # --- 文本路径 -------------------------------------------------------

    def invoke(self, messages, config=None, **_kwargs) -> AIMessage:
        """模拟"模型按提示词输出 JSON 正文"的普通调用。

        返回的 ``AIMessage.content`` 是 JSON 文本；队列元素为 ``str`` 时原样返回，
        便于构造畸形 JSON / 缺字段等解析失败场景。
        """
        schema = self._schema_from_messages(messages)
        response = self.run_raw(schema, messages)

        if isinstance(response, BaseException):
            raise response
        if isinstance(response, str):
            return AIMessage(content=response)
        if isinstance(response, schema or object):
            payload = response.model_dump()
            return AIMessage(content=json.dumps(payload, ensure_ascii=False))
        raise AssertionError(
            f"{self.name} 收到无法序列化的脚本响应：{type(response).__name__}"
        )

    # --- 断言辅助 -------------------------------------------------------

    @property
    def remaining(self) -> int:
        """所有队列里剩余响应的总数（不含 defaults，因为 defaults 可无限复用）。"""
        with self._lock:
            return sum(len(q) for q in self._queues.values())

    @property
    def call_count(self) -> int:
        with self._lock:
            return len(self.calls)

    def calls_for(self, schema: type) -> list[dict]:
        with self._lock:
            return [c for c in self.calls if c["schema"] == schema.__name__]

    def last_prompt(self) -> str:
        with self._lock:
            if not self.calls:
                raise AssertionError(f"{self.name} 尚未被调用")
            messages = self.calls[-1]["messages"]
        return messages[-1].content if messages else ""


class FakeModels:
    """三个角色的集合，便于一次性交给 ``build_graph``。"""

    def __init__(
        self,
        gemini=None,
        gpt=None,
        deepseek=None,
        gemini_defaults: dict | None = None,
        gpt_defaults: dict | None = None,
        deepseek_defaults: dict | None = None,
    ):
        self.gemini = FakeRole("gemini", gemini, gemini_defaults)
        self.gpt = FakeRole("gpt", gpt, gpt_defaults)
        self.deepseek = FakeRole("deepseek", deepseek, deepseek_defaults)

    def as_tuple(self):
        return self.gemini, self.gpt, self.deepseek


__all__ = [
    "FakeModels",
    "FakeRole",
    "ExecutionReport",
    "FixReport",
    "Plan",
    "Review",
    "RevisedPlan",
]
