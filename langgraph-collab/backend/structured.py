"""把"结构化输出"从 ``tool_choice`` 硬依赖里解耦出来。

为什么不直接用 ``with_structured_output``：DeepSeek 官方模型默认开启思考模式，
而思考模式不支持 ``tool_choice``；``with_structured_output`` 的默认路径正是
用 ``tool_choice`` 取结构化结果，于是稳定报 400
``Thinking mode does not support this tool_choice``。注入
``{"thinking": {"type": "disabled"}}`` 能绕过去，代价是放弃思考能力。

这里的做法是换一条与思考模式兼容的路：把目标 Schema 写进提示词，让模型以
纯文本产出 JSON，再由本模块剥离推理内容、去掉代码围栏、定位第一个平衡的
JSON 对象，最后交给 Pydantic 做严格校验。

失败一律抛 :class:`StructuredOutputError`（带原始响应片段），由上游显式处理，
不静默吞错、不做"猜字段"式修补——猜出来的对象比报错更难查。
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from langchain_core.messages import HumanMessage
from pydantic import ValidationError

import usage_reporter

try:  # pydantic v2 一定在，这里只是让类型注解在静态检查下更精确
    from pydantic import BaseModel
except ImportError:  # pragma: no cover
    BaseModel = object  # type: ignore[assignment]


# 模型自带的推理段落标签（不同提供方写法不一，统一剥掉）
_REASONING_TAGS = ("reasoning", "thinking", "thought", "analysis")

# 顶层 markdown 围栏：``​```json\n{...}\n```​``
_FENCE_RE = re.compile(r"```[A-Za-z0-9_+.-]*[ \t]*\r?\n(.*?)\r?\n?```", re.S)
# 整段围栏：开启围栏在行首、闭合围栏独占最后一行，中间不再夹别的文字。
# ``match`` 与 ``fullmatch`` 的区别在这里是承重的：``match`` 只要开头像围栏就
# 算命中，会把"围栏 + 尾随说明"整段换掉、或把一个围栏误判成整段包住。
_FULL_FENCE_RE = re.compile(
    r"```[A-Za-z0-9_+.-]*[ \t]*\r?\n(?P<body>.*?)\r?\n?```",
    re.S,
)

# body 里独占一行的围栏：说明这段文本里其实有多个围栏（或围栏被提前闭合），
# 此时"整段一个围栏"的前提不成立，``strip_fences`` 必须原样返回。
_INNER_FENCE_LINE_RE = re.compile(r"^[ \t]*```[ \t]*$", re.M)


class StructuredOutputError(RuntimeError):
    """模型响应无法解析成目标 Schema。

    保留 ``schema_name`` / ``raw_text`` / ``reason`` 三个属性，方便调用方按需
    记录或裁剪后再上报；``str(exc)`` 里带原始响应片段（截断到 500 字符），
    否则排查时只能看到"解析失败"四个字。
    """

    def __init__(self, schema: Any, raw_text: str, reason: str):
        self.schema_name = getattr(schema, "__name__", str(schema))
        self.raw_text = raw_text or ""
        self.reason = reason
        preview = self.raw_text.strip()
        if len(preview) > 500:
            preview = preview[:500] + "…(截断)"
        super().__init__(
            f"结构化输出解析失败（{self.schema_name}）：{reason}\n"
            f"原始响应片段：{preview or '<空>'}"
        )


def schema_instructions(schema: Any) -> str:
    """生成"按此 Schema 输出 JSON"的提示词片段。

    显式写出 ``【目标 Schema】<类名>``：一是让人在日志里一眼看出期望是什么，
    二是脚本化假模型（``fakes.FakeRole``）靠这个标记选择对应的响应队列。
    """
    try:
        json_schema = json.dumps(schema.model_json_schema(), ensure_ascii=False, indent=2)
    except Exception:  # noqa: BLE001 - 非 Pydantic 类型时退化为空 schema
        json_schema = "{}"

    return (
        "【输出格式要求】\n"
        f"【目标 Schema】{getattr(schema, '__name__', schema)}\n"
        "推理过程可以写在 JSON 之前，但最终必须给出且只给出一个 JSON 对象；"
        "该 JSON 对象必须是响应里最后一段内容。\n"
        "不要用 markdown 代码围栏包裹 JSON，不要输出 JSON 之外的额外说明或结尾语。\n"
        "字段名、类型、枚举值必须严格照做；可选字段可以省略，但不要自创字段。\n"
        "特别地：不要用项目符号、编号列表或自然语言描述“我打算怎么做/我做了什么”；"
        "这些内容只能作为 JSON 字段的值出现在 JSON 里面。\n"
        "JSON Schema 如下：\n"
        f"{json_schema}\n"
    )


def strip_reasoning(text: str) -> str:
    """剥掉 ``<reasoning>...</reasoning>`` / ``<thinking>`` 这类推理段落。"""
    if not text:
        return ""
    for tag in _REASONING_TAGS:
        text = re.sub(rf"<{tag}\b[^>]*>.*?</{tag}>", "", text, flags=re.S | re.I)
        # 只有开标签没有闭标签时（模型被截断），从开标签一直删到结尾
        text = re.sub(rf"<{tag}\b[^>]*>.*\Z", "", text, flags=re.S | re.I)
    return text


def strip_fences(text: str) -> str:
    """若整段被**一个** markdown 围栏包住，取出围栏内容；否则原样返回。

    "整段"是 ``fullmatch`` 判出来的：围栏必须从文本开头（忽略前导空白）一直
    覆盖到文本结尾。只有"整段就这一个围栏"时才剥——响应里混了多份内容（多个
    围栏），或围栏前后还夹着正文说明时都不剥，交给后续的 JSON 扫描去挑第一个
    平衡对象更稳妥，也不会把"围栏 + 尾随说明"里的说明整段丢掉。
    """
    if not text:
        return ""
    stripped = text.strip()
    match = _FULL_FENCE_RE.fullmatch(stripped)
    if match:
        body = match.group("body")
        # 非贪婪的 body 会把"第一个围栏到最后一个围栏"整段吃进来，于是两个相邻
        # 围栏也能通过 ``fullmatch``。真正的"整段只有一个围栏"要求 body 里没有
        # 独占一行的闭合围栏——有就说明响应里混了多份内容，原样返回。
        if not _INNER_FENCE_LINE_RE.search(body):
            return body
    return text


def extract_json_object(text: str) -> str:
    """从任意文本里取出第一个**括号平衡**的 JSON 对象字面量。

    用括号配对扫描而非贪婪正则：``{"a": "}"}`` 这种带花括号的字符串值、
    以及嵌套对象，正则都会切错。扫描时跟踪字符串状态与转义符。

    第一个 ``{`` 一直扫到文本末尾都没闭合时**直接报错**，不再退而求其次去取
    内层对象：那正是响应被截断（或流式没收完）的典型形态，此时内层片段可能
    本身就是一段合法 JSON，返回它等于把"半截产物"伪装成"完整对象"。
    """
    candidates = balanced_objects(text)
    if not candidates:
        raise ValueError("响应为空，找不到任何 JSON 对象")
    return candidates[0]


def balanced_objects(text: str, *, skip_unclosed: bool = False) -> list[str]:
    """按出现顺序列出文本里所有**顶层**平衡对象（不进入已匹配对象的内部）。

    模型正文里常出现 ``输出格式 {json} 如下`` 这类说明——``{json}`` 本身括号
    平衡，会被当成"第一个对象"取走，后面真正的结果反而取不到。所以这里返回
    全部候选，让调用方在"取到的那个解析不了"时还能退到下一个。

    ``skip_unclosed=False``（默认、严格）：从某个 ``{`` 起一直扫到结尾都没
    闭合，**直接报错**——那是响应被截断的形态，把内层片段当结果等于接受半截
    产物。注意正文里混一个落单的 ``{`` 也会触发它：深度永远归不了零，看起来
    和"被截断"一模一样，严格路径分不出这两者，所以宁可报错。

    ``skip_unclosed=True``：落单的 ``{`` 跳过、继续往后找。这条口子只在"模型
    已正常结束（不是被 max_tokens 截断）"时用，此时"未闭合"只可能是正文里的
    说明性花括号，跳过它是安全的。
    """
    if not text:
        return []

    found: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        start = text.find("{", index)
        if start == -1:
            break
        depth = 0
        in_string = False
        escaped = False
        end = -1
        for cursor in range(start, length):
            char = text[cursor]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = cursor
                    break
        if end == -1:
            if not skip_unclosed:
                raise ValueError("响应里的 JSON 对象未闭合（可能被截断或流式未收完）")
            index = start + 1
            continue
        found.append(text[start : end + 1])
        index = end + 1
    return found


def message_text(message: Any) -> str:
    """从模型响应里取出正文，跳过推理块。

    ``AIMessage.content`` 既可能是字符串，也可能是 content blocks 列表
    （部分提供方把 reasoning 作为独立 block 混在里面）。
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
                continue
            if not isinstance(block, dict):
                continue
            block_type = str(block.get("type") or "").lower()
            if block_type in ("thinking", "reasoning", "thought"):
                continue
            text = block.get("text")
            if text is None:
                text = block.get("content")
            if isinstance(text, str):
                parts.append(text)
        return "\n".join(parts)
    return str(content)


# 模型正常结束的 finish_reason 取值（各家写法不同，统一收在这里）。
# 出现这些值说明响应没有被 max_tokens 截断，此时"括号不闭合"只可能是正文里
# 混进了说明性的花括号，可以退一步去取内层对象。
_COMPLETE_FINISH_REASONS = frozenset({"stop", "end_turn", "eos", "stop_sequence"})


def message_finish_reason(message: Any) -> str:
    """取出 ``finish_reason``（没有就返回空串）。"""
    meta = getattr(message, "response_metadata", None) or {}
    return str(meta.get("finish_reason") or meta.get("stop_reason") or "")


def message_diagnostics(message: Any) -> str:
    """把"为什么没有正文"的线索摘出来，附在解析失败信息后面。

    最典型的空响应是推理模型把 ``max_tokens`` 全花在思考上（``finish_reason=length``
    且 ``reasoning_tokens`` 等于上限），此时只看"响应为空"根本定位不到原因。
    """
    meta = getattr(message, "response_metadata", None) or {}
    usage = getattr(message, "usage_metadata", None) or {}
    finish = meta.get("finish_reason") or meta.get("stop_reason") or ""
    details = usage.get("output_token_details") or {}
    reasoning = details.get("reasoning")
    out_tokens = usage.get("output_tokens")

    bits: list[str] = []
    if finish:
        bits.append(f"finish_reason={finish}")
    if out_tokens is not None:
        bits.append(f"output_tokens={out_tokens}")
    if reasoning:
        bits.append(f"reasoning_tokens={reasoning}")
    if not bits:
        return ""
    hint = ""
    if finish == "length" and reasoning:
        # 给出可直接照做的两个动作：加预算，或者让它少想。
        # 只说"请调大 max_tokens"在有硬上限的账号上会让人卡住。
        hint = (
            "；推理吃满了 max_tokens，没有剩余额度写正文："
            "调大该角色 max_tokens（推理模型建议 ≥ 32768），"
            "或在 config.yaml 里给该角色设 reasoning_effort: low 压缩思考量"
        )
    elif finish == "length":
        hint = "；响应被 max_tokens 截断，请调大该角色 max_tokens"
    return "（" + "，".join(bits) + hint + "）"


def parse_structured(
    text: str, schema: Any, *, diagnostics: str = "", allow_inner: bool = False
) -> Any:
    """把模型正文解析成 ``schema`` 实例，失败抛 :class:`StructuredOutputError`。

    ``allow_inner`` 为真时，第一个候选对象校验不过会按顺序试下一个。这条口子
    只给"模型正常结束、但正文里夹了 ``格式 {json}`` 这类说明"用——实测确实会
    这样写，而说明里的 ``{json}`` 本身括号平衡，会把真正的结果挡在后面。
    传递前请先确认 ``finish_reason`` 不是被截断的那个值。
    """
    cleaned = strip_fences(strip_reasoning(text or ""))
    suffix = f"\n{diagnostics}" if diagnostics else ""
    try:
        candidates = balanced_objects(cleaned, skip_unclosed=allow_inner)
    except ValueError as exc:
        raise StructuredOutputError(schema, text, f"{exc}{suffix}") from exc

    if not candidates:
        hint = ""
        if cleaned.strip():
            # 正文有内容却一个 JSON 对象都没有：这是"退化成自然语言"的形态，
            # 与被 max_tokens 截断（diagnostics 里会写 length）是两回事。
            # 提示必须分开给，否则排查时会去调 max_tokens 而实际问题在提示词。
            hint = (
                "；正文有内容但没有 JSON 对象，"
                "通常是退化成自然语言描述（步骤清单/说明文字）。"
                "请检查该节点的 system 提示词是否明确要求按 Schema 输出 JSON"
            )
        raise StructuredOutputError(
            schema, text, f"响应为空，找不到任何 JSON 对象{suffix}{hint}"
        )

    if not allow_inner:
        candidates = candidates[:1]

    first_error: Exception | None = None
    for raw_json in candidates:
        try:
            # model_validate_json 对严格字段与枚举的校验比 model_validate(dict) 更早失败
            return schema.model_validate_json(raw_json)
        except ValidationError as exc:
            if first_error is None:
                first_error = StructuredOutputError(
                    schema, text, f"Pydantic 校验失败：{exc}{suffix}"
                )
        except Exception as exc:  # noqa: BLE001 - JSON 合法但类型完全不对
            if first_error is None:
                first_error = StructuredOutputError(
                    schema, text, f"{type(exc).__name__}: {exc}{suffix}"
                )

    assert first_error is not None
    raise first_error


def _augment(messages: Sequence[Any], schema: Any) -> list[Any]:
    """把 Schema 说明拼到最后一条 Human 消息末尾，其余消息原样保留。"""
    if not messages:
        return [HumanMessage(content=schema_instructions(schema))]

    last = messages[-1]
    last_content = getattr(last, "content", str(last))
    if not isinstance(last_content, str):
        last_content = message_text(last)
    merged = f"{last_content}\n\n{schema_instructions(schema)}"
    return list(messages[:-1]) + [HumanMessage(content=merged)]


def _new_call_id() -> str:
    return usage_reporter.new_call_id()


def _now_ms() -> int:
    return usage_reporter.now_ms()


def _report_usage(
    *,
    model: Any,
    call_id: str,
    started_ms: int,
    message: Any = None,
    error: BaseException | None = None,
    session: str | None = None,
) -> None:
    """把一次调用的用量交给上报器（只写本地队列，不阻塞、不抛异常）。

    解析失败但响应确实带回了用量时，``message`` 仍然非空，用量会被如实记录；
    连接超时这类根本没有响应的失败，用量记为 ``unknown``——不是 0，因为 0 会
    在费用页显示成"这次没花钱"。

    ``session`` 是发起这次调用的 thread_id。它由调用方在真正知道线程身份的地方
    传进来，这里不做任何推断：拿不到就保持 None（落盘为 null），而不是用时间
    顺序或进程状态猜一个看起来像真的值。
    """
    try:
        usage_reporter.get_reporter().report(
            model=model,
            call_id=call_id,
            started_ms=started_ms,
            message=message,
            error=error,
            session=session,
        )
    except Exception:
        # 记账是旁路：它坏了不能影响模型调用的结果。
        pass


def _repair_prompt(schema: Any, exc: "StructuredOutputError") -> str:
    """解析失败后追加给模型的纠正指令。

    只描述"哪里不对 + 现在要什么"，不重述原始任务：重述会让上下文变长，
    而这里要修的是**格式**，不是内容。失败原因截断到 400 字符，避免把一大段
    Pydantic 校验细节整块塞回去。
    """
    reason = (exc.reason or "").strip()
    if len(reason) > 400:
        reason = reason[:400] + "…(截断)"
    return (
        "【上一次输出没有通过解析】\n"
        f"原因：{reason or '响应里找不到合法的 JSON 对象'}\n\n"
        "请重新输出一遍完整结果：只输出一个 JSON 对象，字段严格符合上面给出的 "
        f"{getattr(schema, '__name__', schema)} Schema。\n"
        "不要重复解释、不要输出步骤清单或自然语言总结；"
        "需要写进报告的内容请放进对应字段的值里。"
    )


def invoke_structured(
    model: Any,
    schema: Any,
    messages: Sequence[Any],
    thread_id: str | None = None,
    repair_attempts: int = 0,
) -> Any:
    """让模型产出 ``schema`` 实例。

    优先走"纯文本 + 提示词约束 + 本地解析"这条路（与思考模式兼容）。
    只有模型对象不提供普通 ``invoke``（例如既有测试里的极简假模型）时，
    才回退到 ``with_structured_output``——那条路依赖 tool_choice，对开启了
    思考模式的 DeepSeek 官方模型不可用，所以不能作为主路径。

    这里是全后端唯一的模型调用汇聚点，所以用量采集也放在这里：call_id 在真正
    发起调用**之前**分配，正常返回、解析失败、抛异常共用同一个出口和同一个
    call_id——一次逻辑调用只会记一条账。上报本身不发起网络请求（只写本地
    outbox），也不会因为记账失败而影响返回值。

    ``thread_id`` 只用于账本的 ``session`` 归属，可选且必须显式传入：图节点知道
    自己在哪个线程里跑，本函数不知道。缺省为 None 时记为 null——这比猜一个值
    诚实，也保证既有调用方与测试不受影响。

    ``repair_attempts`` 是"格式没对上时再要一次"的次数，默认 0（不重试），
    因此既有调用方行为不变。只对 :class:`StructuredOutputError` 生效——模型
    已经把话说完但没给 JSON、或 JSON 字段不合 Schema，重问一次有可能救回来；
    而网络错误、超时、鉴权失败重问一遍只是把同样的失败再花一次钱，所以那些
    异常直接抛出，不进重试。每次重试都是**真实的第二次请求**，因此各自分配
    call_id、各自记一条账，不会被合并成一次。
    """
    plain_invoke = getattr(model, "invoke", None)
    if callable(plain_invoke):
        attempts = 1 + max(0, int(repair_attempts))
        prompt = _augment(messages, schema)
        last_error: StructuredOutputError | None = None
        for attempt in range(attempts):
            call_id = _new_call_id()
            started_ms = _now_ms()
            response = None
            failure: BaseException | None = None
            try:
                response = plain_invoke(prompt)
                finish = message_finish_reason(response)
                # 只有确认"没被 max_tokens 截断"才允许去内层找对象，否则半截响应
                # 里的内层片段会被当成完整结果，比直接报错更危险。
                complete = finish.lower() in _COMPLETE_FINISH_REASONS
                return parse_structured(
                    message_text(response),
                    schema,
                    diagnostics=message_diagnostics(response),
                    allow_inner=complete,
                )
            except StructuredOutputError as exc:
                failure = exc
                last_error = exc
                if attempt + 1 >= attempts:
                    raise
                # 下一轮在已有提示词后面追加纠正指令，保留原有的 Schema 说明。
                prompt = list(prompt) + [HumanMessage(content=_repair_prompt(schema, exc))]
            except BaseException as exc:  # 记录后再原样抛出，绝不吞掉
                failure = exc
                raise
            finally:
                _report_usage(
                    model=model,
                    call_id=call_id,
                    started_ms=started_ms,
                    message=response,
                    error=failure,
                    session=thread_id,
                )
        # 循环正常结束只有一种可能：尝试次数用尽且最后一次没有进入 except。
        assert last_error is not None
        raise last_error

    structured = getattr(model, "with_structured_output", None)
    if not callable(structured):
        raise TypeError(
            f"{type(model).__name__} 既不支持 invoke() 也不支持 with_structured_output()，"
            "无法产出结构化结果"
        )
    # 回退路径同样是一次真实的模型调用，必须记一条账：否则支持 invoke() 的模型
    # 会被真实计费，而只能走 with_structured_output() 的模型调用在追踪器里查不到。
    call_id = _new_call_id()
    started_ms = _now_ms()
    response = None
    failure: BaseException | None = None
    try:
        response = structured(schema).invoke(messages)
        return response
    except BaseException as exc:  # 记录后再原样抛出，绝不吞掉
        failure = exc
        raise
    finally:
        _report_usage(
            model=model,
            call_id=call_id,
            started_ms=started_ms,
            message=response,
            error=failure,
            session=thread_id,
        )


__all__ = [
    "StructuredOutputError",
    "balanced_objects",
    "extract_json_object",
    "invoke_structured",
    "message_diagnostics",
    "message_finish_reason",
    "message_text",
    "parse_structured",
    "schema_instructions",
    "strip_fences",
    "strip_reasoning",
]
