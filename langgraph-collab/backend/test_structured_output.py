"""把结构化的测试钉在新链路上：提示词注入 Schema、正文解析、失败可诊断。

这些用例不需要真实 API：``structured.invoke_structured`` 只依赖模型对象
有 ``invoke`` 方法，返回一个 ``AIMessage``。
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

import structured
from structured import (
    StructuredOutputError,
    balanced_objects,
    extract_json_object,
    invoke_structured,
    message_diagnostics,
    message_finish_reason,
    message_text,
    parse_structured,
    schema_instructions,
    strip_fences,
    strip_reasoning,
)
from schemas import ExecutionReport, FixReport, Plan, PlanStep, Review


class Tiny(BaseModel):
    name: str = Field(description="名字")
    count: int = Field(description="数量")


# ---------------------------------------------------------------- 提示词注入


def test_schema_instructions_carry_marker_and_json_schema():
    text = schema_instructions(Tiny)
    assert "【目标 Schema】Tiny" in text
    assert '"name"' in text and '"count"' in text
    # 明确要求"只给一个 JSON 对象"，且禁止代码围栏
    assert "只给出一个 JSON 对象" in text
    assert "代码围栏" in text


def test_augment_appends_instructions_and_keeps_system_message():
    seen = {}

    class Echo:
        def invoke(self, messages):
            seen["messages"] = messages
            return AIMessage(content='{"name": "a", "count": 1}')

    result = invoke_structured(Echo(), Tiny, [SystemMessage(content="SYS"), HumanMessage(content="原始要求")])
    assert result.name == "a" and result.count == 1

    messages = seen["messages"]
    assert isinstance(messages[0], SystemMessage)
    assert messages[0].content == "SYS"
    # 原始要求与 Schema 说明拼在同一条 Human 消息里，顺序不能颠倒
    assert messages[-1].content.startswith("原始要求")
    assert "【目标 Schema】Tiny" in messages[-1].content


# ---------------------------------------------------------------- 正文清洗


def test_strip_reasoning_removes_tagged_blocks():
    text = "<thinking>先想一下</thinking>正文<reasoning>再想想</reasoning>"
    assert strip_reasoning(text).strip() == "正文"


def test_strip_reasoning_removes_unclosed_tail():
    """思考段落被截断（只有开标签）时，从开标签一直删到结尾。"""
    assert strip_reasoning('前言<thinking>没写完').strip() == "前言"


def test_strip_fences_unwraps_single_fence():
    text = '```json\n{"a": 1}\n```'
    assert strip_fences(text).strip() == '{"a": 1}'


def test_strip_fences_keeps_multi_fence_text():
    """多个围栏说明响应里混了多份内容，交给 JSON 扫描挑第一个平衡对象。"""
    text = "```json\n{\"a\": 1}\n```\n```json\n{\"b\": 2}\n```"
    assert strip_fences(text) == text


# ---------------------------------------------------------------- JSON 提取


def test_extract_json_object_handles_noise_and_nesting():
    text = '好的，结果如下：\n{"a": {"b": [1, 2]}, "c": "x"}\n希望有帮助'
    assert extract_json_object(text) == '{"a": {"b": [1, 2]}, "c": "x"}'


def test_extract_json_object_survives_braces_inside_strings():
    """字符串值里出现花括号和转义引号时，括号配对不能被带偏。"""
    text = '{"note": "a } b { c", "q": "say \\"hi\\""}'
    assert extract_json_object(text) == text


def test_extract_json_object_raises_on_truncated_payload():
    """整体未闭合必须报错，不能退而取内层片段当完整对象。"""
    with pytest.raises(ValueError) as excinfo:
        extract_json_object('{"a": {"b": 1}')
    assert "未闭合" in str(excinfo.value)


# 实测模型会在正文里写 "格式 {json}" 这种说明，把扫描带偏到那个孤立的 { 上。
_PROSE_THEN_OBJECT = (
    "说明：输出格式 {json} 应包含三个字段。\n\n"
    '{"name": "real", "count": 5}'
)


def test_balanced_objects_lists_every_top_level_candidate():
    assert balanced_objects(_PROSE_THEN_OBJECT) == ["{json}", '{"name": "real", "count": 5}']


def test_balanced_objects_skips_nested_candidates():
    """已匹配对象的内部不再切分，否则一个大对象会被拆成一堆碎片。"""
    assert balanced_objects('{"a": {"b": 1}}') == ['{"a": {"b": 1}}']


def test_parse_structured_recovers_from_stray_brace_when_allowed():
    parsed = parse_structured(_PROSE_THEN_OBJECT, Tiny, allow_inner=True)
    assert parsed.name == "real" and parsed.count == 5


def test_stray_brace_still_fails_without_allow_inner():
    """默认严格：只认第一个候选，宁可报错也不猜哪一段才是真结果。"""
    with pytest.raises(StructuredOutputError) as excinfo:
        parse_structured(_PROSE_THEN_OBJECT, Tiny)
    assert "Pydantic 校验失败" in str(excinfo.value)


def test_parse_structured_keeps_first_error_when_all_candidates_fail():
    """所有候选都不合法时，报错要保留第一个失败原因，别被后面的覆盖掉。"""
    with pytest.raises(StructuredOutputError) as excinfo:
        parse_structured("先 {a} 再 {b}", Tiny, allow_inner=True)
    assert "Pydantic 校验失败" in str(excinfo.value)


def test_invoke_structured_only_recovers_when_finish_reason_is_complete():
    """被 max_tokens 截断（finish_reason=length）时不许退到下一个候选，否则等于接受半截产物。"""

    class Truncated:
        def invoke(self, messages):
            return AIMessage(
                content=_PROSE_THEN_OBJECT,
                response_metadata={"finish_reason": "length"},
            )

    with pytest.raises(StructuredOutputError):
        invoke_structured(Truncated(), Tiny, [HumanMessage(content="x")])

    class Finished:
        def invoke(self, messages):
            return AIMessage(
                content=_PROSE_THEN_OBJECT,
                response_metadata={"finish_reason": "stop"},
            )

    assert invoke_structured(Finished(), Tiny, [HumanMessage(content="x")]).name == "real"


def test_message_finish_reason_reads_both_field_names():
    assert message_finish_reason(AIMessage(content="x", response_metadata={"finish_reason": "stop"})) == "stop"
    assert message_finish_reason(AIMessage(content="x", response_metadata={"stop_reason": "end_turn"})) == "end_turn"
    assert message_finish_reason(AIMessage(content="x")) == ""


def test_message_text_skips_reasoning_blocks():
    message = AIMessage(
        content=[
            {"type": "thinking", "text": "内部推理"},
            {"type": "text", "text": '{"name": "x", "count": 2}'},
        ]
    )
    assert "内部推理" not in message_text(message)
    assert '{"name": "x", "count": 2}' in message_text(message)


# ---------------------------------------------------------------- 解析与报错


def test_parse_structured_handles_reasoning_and_fence_together():
    raw = (
        "<thinking>我要输出一个 Plan</thinking>\n"
        "好的：\n"
        "```json\n"
        '{"goal": "g", "approach": "a", "steps": [{"step_id": "S1", "step": "s", "detail": "d"}], '
        '"acceptance": ["x"], "risks": []}\n'
        "```\n"
        "以上。"
    )
    plan = parse_structured(raw, Plan)
    assert isinstance(plan, Plan)
    assert plan.version == 1  # 默认值生效
    assert plan.steps[0].step_id == "S1"


def test_parse_structured_reports_schema_name_and_raw_preview():
    with pytest.raises(StructuredOutputError) as excinfo:
        parse_structured("完全没有 JSON 的一段话", FixReport)
    exc = excinfo.value
    assert exc.schema_name == "FixReport"
    assert "完全没有 JSON" in str(exc)
    assert "结构化输出解析失败" in str(exc)


def test_parse_structured_reports_pydantic_violation():
    """字段类型不符要报校验失败，而不是塞个默认值蒙混过去。"""
    with pytest.raises(StructuredOutputError) as excinfo:
        parse_structured('{"name": "a", "count": "不是数字"}', Tiny)
    assert "Pydantic 校验失败" in str(excinfo.value)


def test_parse_structured_reports_missing_required_field():
    with pytest.raises(StructuredOutputError) as excinfo:
        parse_structured('{"name": "a"}', Tiny)
    assert "count" in str(excinfo.value)


# ---------------------------------------------------------------- 调用入口


def test_invoke_structured_falls_back_to_with_structured_output():
    """只有 with_structured_output 的极简假模型走回退路径（旧测试依赖这点）。"""

    class OnlyStructured:
        def with_structured_output(self, schema):
            class _Runner:
                def invoke(self, messages):
                    return schema(name="fallback", count=7)

            return _Runner()

    result = invoke_structured(OnlyStructured(), Tiny, [HumanMessage(content="x")])
    assert result.name == "fallback" and result.count == 7


def test_invoke_structured_rejects_object_without_any_entrypoint():
    with pytest.raises(TypeError) as excinfo:
        invoke_structured(object(), Tiny, [HumanMessage(content="x")])
    assert "with_structured_output" in str(excinfo.value)


def test_message_diagnostics_explains_reasoning_exhaustion():
    """推理吃满 max_tokens 导致空正文时，报错要能直接指到原因。"""
    message = AIMessage(
        content="",
        response_metadata={"finish_reason": "length"},
        usage_metadata={
            "input_tokens": 75,
            "output_tokens": 8192,
            "total_tokens": 8267,
            "output_token_details": {"reasoning": 8192},
        },
    )
    text = message_diagnostics(message)
    assert "finish_reason=length" in text
    assert "reasoning_tokens=8192" in text
    assert "max_tokens" in text


def test_message_diagnostics_is_empty_without_metadata():
    assert message_diagnostics(AIMessage(content="ok")) == ""


def test_invoke_structured_attaches_diagnostics_to_empty_response():
    class Empty:
        def invoke(self, messages):
            return AIMessage(
                content="",
                response_metadata={"finish_reason": "length"},
                usage_metadata={
                    "input_tokens": 1,
                    "output_tokens": 8192,
                    "total_tokens": 8193,
                    "output_token_details": {"reasoning": 8192},
                },
            )

    with pytest.raises(StructuredOutputError) as excinfo:
        invoke_structured(Empty(), Tiny, [HumanMessage(content="x")])
    assert "响应为空" in str(excinfo.value)
    assert "reasoning_tokens=8192" in str(excinfo.value)


def test_invoke_structured_prefers_text_path_over_tool_choice():
    """同时具备两条路径时必须走文本路径：DeepSeek 开思考后 tool_choice 会 400。"""
    calls = []

    class Both:
        def invoke(self, messages):
            calls.append("text")
            return AIMessage(content='{"name": "text", "count": 3}')

        def with_structured_output(self, schema):
            raise AssertionError("不该走 tool_choice 路径")

    result = invoke_structured(Both(), Tiny, [HumanMessage(content="x")])
    assert result.name == "text"
    assert calls == ["text"]


def test_invoke_structured_reports_the_thread_id_as_the_session(monkeypatch):
    """thread_id 必须被带到记账出口，且与 call_id 共用同一次调用。

    用真实的 usage_reporter 而不是替身：这条链路的价值就在于"节点知道的线程身份"
    能一路走到 outbox 里，中间任何一环断了都应该在这里失败。
    """
    import usage_reporter

    seen = []

    class Recorder:
        def report(self, **kwargs):
            seen.append(kwargs)
            return True

    monkeypatch.setattr(usage_reporter, "get_reporter", lambda: Recorder())

    class Echo:
        def invoke(self, messages):
            return AIMessage(content='{"name": "a", "count": 1}')

    invoke_structured(Echo(), Tiny, [HumanMessage(content="x")], thread_id="lg-accept-901")

    assert len(seen) == 1
    assert seen[0]["session"] == "lg-accept-901"
    assert seen[0]["call_id"]


@pytest.mark.parametrize("blank", [None, ""])
def test_a_missing_thread_id_reports_a_null_session(monkeypatch, blank):
    """没传线程身份就记 null——不猜、不借用上一次的 thread_id。"""
    import usage_reporter

    seen = []

    class Recorder:
        def report(self, **kwargs):
            seen.append(kwargs)
            return True

    monkeypatch.setattr(usage_reporter, "get_reporter", lambda: Recorder())

    class Echo:
        def invoke(self, messages):
            return AIMessage(content='{"name": "a", "count": 1}')

    invoke_structured(Echo(), Tiny, [HumanMessage(content="x")], thread_id=blank)

    assert len(seen) == 1
    assert seen[0]["session"] == blank


def test_one_logical_call_shares_one_call_id_across_a_parse_failure(monkeypatch):
    """解析失败也必须只记一条、且报告为 error——否则一次调用会被记两次。"""
    import usage_reporter

    seen = []

    class Recorder:
        def report(self, **kwargs):
            seen.append(kwargs)
            return True

    monkeypatch.setattr(usage_reporter, "get_reporter", lambda: Recorder())

    class Garbage:
        def invoke(self, messages):
            return AIMessage(content="完全不是 JSON")

    with pytest.raises(StructuredOutputError):
        invoke_structured(Garbage(), Tiny, [HumanMessage(content="x")], thread_id="lg-accept-902")

    assert len(seen) == 1
    assert seen[0]["session"] == "lg-accept-902"
    assert seen[0]["error"] is not None
    # 响应本身带回来了，所以用量仍然是 known，不是 unknown
    assert seen[0]["message"] is not None


def test_invoke_structured_works_for_real_schema_roundtrip():
    """走一遍完整 Schema 的 JSON 往返，确认枚举/可选字段都能被 model_validate_json 接住。"""

    class Emit:
        def invoke(self, messages):
            return AIMessage(
                content=(
                    '{"approved": false, "revision_scope": "partial", '
                    '"issues": [{"severity": "major", "scope": "step", "problem": "缺边界", '
                    '"suggestion": "补上"}], "summary": "需微调"}'
                )
            )

    review = invoke_structured(Emit(), Review, [HumanMessage(content="x")])
    assert review.revision_scope == "partial"
    assert review.issues[0].target_step_id is None


def test_execution_report_schema_accepts_clean_payload():
    class Emit:
        def invoke(self, messages):
            return AIMessage(content='{"artifact": "code", "logs": "ok", "errors": ""}')

    report = invoke_structured(Emit(), ExecutionReport, [HumanMessage(content="x")])
    assert report.artifact == "code"
    assert report.errors == ""


def test_plan_steps_roundtrip_through_text_path():
    class Emit:
        def invoke(self, messages):
            return AIMessage(
                content=(
                    '{"version": 2, "goal": "g", "approach": "a", '
                    '"steps": [{"step_id": "S1", "step": "s", "detail": "d"}, '
                    '{"step_id": "S2", "step": "s2", "detail": "d2"}], '
                    '"acceptance": ["x"], "risks": ["r"], "revision_notes": "只改 S2"}'
                )
            )

    plan = invoke_structured(Emit(), Plan, [HumanMessage(content="x")])
    assert plan.version == 2
    assert [s.step_id for s in plan.steps] == ["S1", "S2"]
    assert plan.revision_notes == "只改 S2"


# ------------------------------------------------- 自然语言退化（deepseek_execute 实测）


# 复现这次真实故障的正文形态：finish_reason=stop、有正文、但通篇是自然语言
# 步骤清单，一个 JSON 对象都没有。它不是被 max_tokens 截断，也不是空响应。
_NATURAL_LANGUAGE_EXECUTION = (
    "我会先检查工作目录当前状态，然后在 `.sandbox` 中创建这两个文件，"
    "并从项目根目录使用指定命令运行测试。\n\n"
    "- 检查 `.sandbox` 是否存在以及 pytest 是否可用。\n"
    "- 创建 `mathx.py` 和 `test_mathx.py`。\n\n"
    "【执行步骤】\n"
    "1. 定位项目根目录与 `.sandbox` 状态。\n"
    "2. 写入 `mathx.py`（仅 `add(a, b)`）。\n"
)


def test_natural_language_response_reports_the_real_cause():
    """正常结束但没有 JSON，报错要说"退化成自然语言"，别只甩一句"响应为空"。"""

    class Chatty:
        def invoke(self, messages):
            return AIMessage(
                content=_NATURAL_LANGUAGE_EXECUTION,
                response_metadata={"finish_reason": "stop"},
                usage_metadata={
                    "input_tokens": 900,
                    "output_tokens": 814,
                    "total_tokens": 1714,
                },
            )

    with pytest.raises(StructuredOutputError) as excinfo:
        invoke_structured(Chatty(), ExecutionReport, [HumanMessage(content="x")])

    message = str(excinfo.value)
    assert "响应为空，找不到任何 JSON 对象" in message
    assert "finish_reason=stop" in message
    assert "output_tokens=814" in message
    # 关键：指出这是"退化成自然语言"，而不是让人去调 max_tokens
    assert "自然语言" in message
    # 截断提示不该出现在这里——它会把排查引向错误方向
    assert "调大该角色 max_tokens" not in message


def test_a_truncated_response_still_blames_the_token_budget():
    """反向断言：finish_reason=length 时提示必须仍然指向预算，不能被上面的改动冲掉。"""

    class Cut:
        def invoke(self, messages):
            return AIMessage(
                content='{"artifact": "code", "logs": "ok"',
                response_metadata={"finish_reason": "length"},
                usage_metadata={
                    "input_tokens": 900,
                    "output_tokens": 32768,
                    "total_tokens": 33668,
                    "output_token_details": {"reasoning": 12000},
                },
            )

    with pytest.raises(StructuredOutputError) as excinfo:
        invoke_structured(Cut(), ExecutionReport, [HumanMessage(content="x")])
    message = str(excinfo.value)
    assert "调大该角色 max_tokens" in message
    assert "自然语言" not in message


def test_repair_attempt_asks_once_more_and_succeeds():
    """repair_attempts=1：第一次退化成自然语言，第二次给了 JSON 就应当成功。"""

    class Recovers:
        def __init__(self):
            self.calls = 0
            self.prompts = []

        def invoke(self, messages):
            self.calls += 1
            self.prompts.append(messages)
            if self.calls == 1:
                return AIMessage(
                    content=_NATURAL_LANGUAGE_EXECUTION,
                    response_metadata={"finish_reason": "stop"},
                )
            return AIMessage(
                content='{"artifact": "code", "logs": "ok", "errors": ""}',
                response_metadata={"finish_reason": "stop"},
            )

    model = Recovers()
    report = invoke_structured(
        model,
        ExecutionReport,
        [HumanMessage(content="x")],
        repair_attempts=1,
    )
    assert report.artifact == "code"
    assert model.calls == 2
    # 第二次请求必须带上纠正指令，且首轮提示词原样保留（Schema 说明不能丢）
    second = model.prompts[1]
    assert "【上一次输出没有通过解析】" in second[-1].content
    assert "ExecutionReport Schema" in second[-1].content
    assert "【目标 Schema】ExecutionReport" in second[0].content


def test_repair_attempts_default_to_no_retry():
    """缺省 repair_attempts=0：不重问，既有调用方一次也不多花。"""

    class Chatty:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            return AIMessage(content=_NATURAL_LANGUAGE_EXECUTION)

    model = Chatty()
    with pytest.raises(StructuredOutputError):
        invoke_structured(model, ExecutionReport, [HumanMessage(content="x")])
    assert model.calls == 1


def test_repair_attempts_exhausted_reraises_the_last_error():
    """重问次数用尽后抛最后一次的错误，且每次尝试都真实发生。"""

    class AlwaysChatty:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            return AIMessage(content=_NATURAL_LANGUAGE_EXECUTION)

    model = AlwaysChatty()
    with pytest.raises(StructuredOutputError) as excinfo:
        invoke_structured(
            model,
            ExecutionReport,
            [HumanMessage(content="x")],
            repair_attempts=2,
        )
    assert model.calls == 3  # 1 + 2 repair attempts
    assert "自然语言" in str(excinfo.value)


def test_repair_never_triggers_on_transport_errors():
    """网络/超时类异常不重试：重问一遍只是把同样的失败再花一次钱。"""

    class Offline:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            raise TimeoutError("read timed out")

    model = Offline()
    with pytest.raises(TimeoutError):
        invoke_structured(
            model,
            ExecutionReport,
            [HumanMessage(content="x")],
            repair_attempts=2,
        )
    assert model.calls == 1


def test_each_repair_attempt_is_reported_as_its_own_call():
    """每次真实请求各记一条账：不能把两次请求合并成一条。"""

    reported = []

    class Recovers:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(content=_NATURAL_LANGUAGE_EXECUTION)
            return AIMessage(content='{"artifact": "a", "logs": "", "errors": ""}')

    class FakeReporter:
        def report(self, **kwargs):
            reported.append(kwargs)

    model = Recovers()
    original = structured.usage_reporter.get_reporter
    structured.usage_reporter.get_reporter = lambda: FakeReporter()
    try:
        invoke_structured(
            model,
            ExecutionReport,
            [HumanMessage(content="x")],
            repair_attempts=1,
        )
    finally:
        structured.usage_reporter.get_reporter = original

    assert len(reported) == 2
    first, second = reported
    assert first["call_id"] != second["call_id"]
    assert first["error"] is not None  # 失败那次要带 error
    assert second["error"] is None  # 成功那次不带


def test_fenced_json_is_still_accepted_with_repair_enabled():
    """围栏 JSON 本来就该被剥掉；加上重问逻辑后不能反而解析失败。"""

    class Fenced:
        def invoke(self, messages):
            return AIMessage(
                content='```json\n{"artifact": "a", "logs": "l", "errors": ""}\n```',
                response_metadata={"finish_reason": "stop"},
            )

    report = invoke_structured(
        Fenced(), ExecutionReport, [HumanMessage(content="x")], repair_attempts=1
    )
    assert report.artifact == "a"


def test_module_exports_are_complete():
    for name in ("invoke_structured", "parse_structured", "StructuredOutputError"):
        assert name in structured.__all__
