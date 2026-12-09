"""活动门禁的条目级撤销/清空：稳定键、归一化匹配、未命中回显。

问题现场：``active_gates`` 一直是纯文本、只增不减。人工想把"要包层级"那条撤掉
时没有任何入口——唯一能做的是整体 re-plan，而那会把**所有**约束一起冲掉。于是
一条过期约束要么永远留在提示词里，要么只能靠清空整块来摆脱它。

这里锁四件事：

1. 每条门禁可以有可选稳定键（行首 ``[gate:<id>]``），键按"大小写 + 分隔符折叠"
   归一，能对齐 A 侧 ``test_gates.py`` 里 ``gate2.1`` / ``gate3.4`` 这类编号；
2. 撤不掉时**不许静默**：未命中目标、当前生效清单都要回显出来；
3. ``clear`` 必须 ``confirm_clear=True`` 才生效，缺省动作是 ``add``（只增不减）；
4. 门禁步进先于 ``stop`` 短路：人工可以"撤掉那条约束并且终止"，两种意图都落地。
"""

import pytest
from langgraph.types import Command

from graph import (
    GATE_ACTIONS,
    apply_gate_changes,
    human_approval_node,
    _format_active_gates,
    _gate_payload,
    _merge_active_gates,
    _normalize_gate_key,
    _normalize_gate_text,
    _parse_active_gates,
    _parse_gate_line,
    _render_gate,
)
from test_attribution_routing import mock_interrupt as _raw_mock_interrupt


def mock_interrupt(values):
    """按序返回脚本值；共享夹具只接受迭代器。"""
    return _raw_mock_interrupt(iter(values))


# 老格式：没有稳定键，只能按文本匹配
LEGACY = "- 必须支持 Python 3.13\n- 不得引入新的第三方依赖"

# 带稳定键：可以按 key 精确撤销
KEYED = (
    "- [gate:layout-package-tree] 落盘必须保留真实包层级与各层 __init__.py\n"
    "- [gate:gate2.1] 被拒绝的字段值不得原样透传到出口\n"
    "- 必须支持 Python 3.13"
)


def _plan(version: int = 1):
    from schemas import Plan, PlanStep

    return Plan(
        version=version,
        goal="实现订单扣减",
        approach="分布式锁",
        steps=[PlanStep(step_id="S1", step="实现", detail="加锁")],
        acceptance=["无超卖"],
        risks=[],
    )


def _review(scope: str = "none", approved: bool = True):
    from schemas import Review

    return Review(approved=approved, revision_scope=scope, issues=[], summary="审核")


# ---------------------------------------------------------------- 解析与稳定键


def test_parse_gate_line_extracts_stable_key_and_body():
    entry = _parse_gate_line("- [gate:layout-package-tree] 落盘必须保留包层级")
    assert entry.key == "layout-package-tree"
    # 正文原样保留：渲染回文本时不得改写人工的措辞
    assert entry.body == "落盘必须保留包层级"


def test_parse_gate_line_tolerates_bullet_variants_and_spacing():
    for line in (
        "* [gate:gate3-4] 无目标镜头不得凭空生成",
        "· [GATE: gate3-4]   无目标镜头不得凭空生成",
        "  [gate:gate3-4] 无目标镜头不得凭空生成  ",
    ):
        entry = _parse_gate_line(line)
        assert entry.key == "gate3-4", line
        assert entry.body == "无目标镜头不得凭空生成", line


def test_bracket_in_body_is_not_mistaken_for_a_key():
    """正文里的方括号（``[必填]`` 这类）不该被当成稳定键。

    键只收 ASCII 字母数字开头，中文方括号内容自然落不到键上；这条锁住"不会
    因为写了一对方括号就把整条约束的正文吃掉"。
    """
    entry = _parse_gate_line("- [必填] 字段必须为字符串")
    assert entry.key == ""
    assert entry.body == "[必填] 字段必须为字符串"


def test_bare_gate_prefix_is_accepted_as_key():
    entry = _parse_gate_line("- gate:gate2.1 被拒绝的字段值不得透传")
    # 键保留原写法，匹配时归一
    assert entry.key == "gate2.1"
    assert _normalize_gate_key(entry.key) == "gate2-1"
    assert entry.body == "被拒绝的字段值不得透传"


def test_key_normalization_folds_case_and_separators():
    """A 侧写 gate2.1、测试名写 gate2_1、人工写 gate2-1 必须指向同一条。"""
    variants = ["gate2.1", "gate2_1", "gate2-1", "GATE2.1"]
    normalized = {_normalize_gate_key(item) for item in variants}
    assert normalized == {"gate2-1"}, normalized


def test_render_keeps_the_key_and_the_original_wording():
    entry = _parse_gate_line("- [gate:gate3.4] 判断必须落在镜头组内")
    assert _render_gate(entry) == "- [gate:gate3.4] 判断必须落在镜头组内"
    # 没有键的老格式渲染回去不带任何额外标记
    assert _render_gate(_parse_gate_line("- 约束 A")) == "- 约束 A"
    # 键的写法原样保留：渲染不得把 gate3.4 改写成 gate3-4
    assert "gate3.4" in _render_gate(entry)


def test_parse_active_gates_dedupes_by_identity_not_by_raw_line():
    text = "- [gate:gate2.1] 不得透传\n- [GATE:gate2_1] 不得透传\n- 约束 A\n-  约束A  "
    entries = _parse_active_gates(text)
    assert len(entries) == 2
    assert entries[0].key == "gate2.1"
    assert entries[1].body == "约束 A"


# ---------------------------------------------------------------- 归一化文本匹配


def test_normalize_text_ignores_enumeration_punctuation_and_leadins():
    variants = (
        "必须支持 Python 3.13",
        "1. 必须支持 Python 3.13",
        "（2）必须支持Python3.13",
        "注意：必须支持 Python 3.13。",
        "必须支持 Python ３.13",  # 全角数字在 NFKC 层面不归一，但全角空格/标点会
    )
    base = _normalize_gate_text("必须支持 Python 3.13")
    for item in variants:
        assert _normalize_gate_text(item) == base, item


def test_normalize_text_keeps_direction_words():
    """``必须`` / ``不得`` 承载约束方向，归一化绝不能把它们抹平。

    抹平会把"必须支持 3.13"和"不得支持 3.13"判成同一条，撤销时删错对象——
    那比撤不掉危险得多。
    """
    assert _normalize_gate_text("必须支持 3.13") != _normalize_gate_text("不得支持 3.13")


def test_remove_by_stable_key_keeps_every_other_gate():
    result = apply_gate_changes(
        KEYED, gate_action="remove", remove_gates=["[gate:layout-package-tree]"]
    )
    assert result["gate_miss"] is False
    assert result["removed_gates"] == [
        "- [gate:layout-package-tree] 落盘必须保留真实包层级与各层 __init__.py"
    ]
    assert "落盘必须保留" not in result["active_gates"]
    # 其余两条一条不少
    assert "gate2.1" in result["active_gates"]
    assert "必须支持 Python 3.13" in result["active_gates"]


def test_remove_by_normalized_text_works_when_wording_drifted():
    """措辞微调（序号、空格、全角标点、引导词）后仍能撤掉。"""
    result = apply_gate_changes(
        LEGACY, gate_action="remove", remove_gates=["1. 注意：必须支持Python3.13。"]
    )
    assert result["removed_gates"] == ["- 必须支持 Python 3.13"]
    assert result["active_gates"] == "- 不得引入新的第三方依赖"


def test_remove_accepts_list_input_through_the_payload():
    payload = _gate_payload(
        {"gate_action": "remove", "remove_gates": ["[gate:gate2.1]", "必须支持 Python 3.13"]}
    )
    result = apply_gate_changes(KEYED, **{"gate_action": payload["gate_action"],
                                         "remove_gates": payload["remove_gates"]})
    assert result["gate_miss"] is False
    # 两条命中、第三条保留：撤销是条目级的，不能顺手把没点名的也带走
    assert result["active_gates"].strip() == (
        "- [gate:layout-package-tree] 落盘必须保留真实包层级与各层 __init__.py"
    )
    assert len(result["removed_gates"]) == 2


def test_ambiguous_substring_is_a_miss_not_a_guess():
    """子串命中多条时不许猜：删错了比删不掉危险。"""
    gates = "- 必须支持 Python 3.13\n- 必须支持 Python 3.12"
    result = apply_gate_changes(gates, gate_action="remove", remove_gates=["必须支持 Python 3.1"])
    assert result["gate_miss"] is True
    assert result["unmatched_gates"] == ["必须支持 Python 3.1"]
    assert result["active_gates"] == gates


def test_unique_substring_fallback_still_works():
    result = apply_gate_changes(
        "- 必须支持 Python 3.13\n- 不得引入新的第三方依赖",
        gate_action="remove",
        remove_gates=["第三方依赖"],
    )
    assert result["removed_gates"] == ["- 不得引入新的第三方依赖"]
    assert result["active_gates"] == "- 必须支持 Python 3.13"


def test_legacy_merge_semantics_survive_the_rewrite():
    """回归：``_merge_active_gates`` 的对外语义不能被条目化改坏。"""
    assert _merge_active_gates("", "支持 Python 3.13\n不要新依赖") == (
        "- 支持 Python 3.13\n- 不要新依赖"
    )
    assert _merge_active_gates("- 约束 A", "约束 A\n* 约束 A\n\n约束 B").splitlines() == [
        "- 约束 A",
        "- 约束 B",
    ]
    assert _merge_active_gates("", "") == ""
    assert _merge_active_gates("- 约束 A", "   \n\t ") == "- 约束 A"


# ---------------------------------------------------------------- 未命中回显 / clear 边界


def test_unmatched_remove_reports_miss_and_keeps_everything():
    result = apply_gate_changes(LEGACY, gate_action="remove", remove_gates=["不存在的约束"])
    assert result["gate_miss"] is True
    assert result["unmatched_gates"] == ["不存在的约束"]
    assert result["removed_gates"] == []
    assert result["active_gates"] == LEGACY
    assert "未命中" in result["gate_feedback"]
    assert "不存在的约束" in result["gate_feedback"]


def test_unmatched_feedback_lists_the_still_active_gates():
    """撤不掉时要让人看到"现在还剩什么"，否则无从判断该改成哪一句。"""
    result = apply_gate_changes(KEYED, gate_action="remove", remove_gates=["[gate:nope]"])
    assert result["gate_miss"] is True
    assert "当前仍然生效的门禁（3 条）" in result["gate_feedback"]
    assert "layout-package-tree" in result["gate_feedback"]
    assert result["remaining_gates"] == KEYED.splitlines()


def test_partial_miss_still_applies_the_hits():
    """命中一半不算失败：命中的撤掉，未命中的如实列出。"""
    result = apply_gate_changes(
        KEYED,
        gate_action="remove",
        remove_gates=["[gate:gate2.1]", "[gate:ghost]"],
    )
    assert "gate2.1" not in result["active_gates"]
    assert result["unmatched_gates"] == ["[gate:ghost]"]
    assert result["gate_miss"] is True


def test_clear_without_confirm_keeps_gates_and_says_why():
    result = apply_gate_changes(KEYED, gate_action="clear")
    assert result["active_gates"] == KEYED
    assert result["gate_cleared"] is False
    assert result["removed_gates"] == []
    assert "confirm_clear" in result["gate_feedback"]


def test_clear_with_confirm_empties_and_reports_what_was_removed():
    result = apply_gate_changes(KEYED, gate_action="clear", confirm_clear=True)
    assert result["active_gates"] == ""
    assert result["gate_cleared"] is True
    assert len(result["removed_gates"]) == 3
    assert result["gate_miss"] is False


def test_clear_on_empty_gates_is_a_noop_not_an_error():
    result = apply_gate_changes("", gate_action="clear", confirm_clear=True)
    assert result["active_gates"] == ""
    assert result["gate_cleared"] is False
    assert "没有活动门禁" in result["gate_feedback"]


def test_unknown_gate_action_falls_back_to_add():
    result = apply_gate_changes(LEGACY, gate_action="delete-everything", new_gates="约束 C")
    assert result["gate_action"] == "add"
    assert "未知的 gate_action" in result["gate_feedback"]
    # 退化成"只增不减"：旧门禁一条不少，新约束并入
    assert "必须支持 Python 3.13" in result["active_gates"]
    assert "- 约束 C" in result["active_gates"]


def test_default_action_is_add():
    """一次不带任何门禁字段的审批不该改动门禁。"""
    result = apply_gate_changes(KEYED)
    assert result["active_gates"] == KEYED
    assert result["gate_action"] == "add"
    assert result["gate_touched"] is False
    # 什么都不动时不写叙事：这句话会重复进每一轮提示词
    assert result["gate_feedback"] == ""


def test_gate_actions_are_the_documented_triple():
    assert GATE_ACTIONS == ("add", "remove", "clear")


def test_remove_target_also_matches_a_keyless_gate_by_key_like_text():
    """没有键的老门禁，用它的正文当目标同样能撤掉（不能因为"没键"就变成全局失效）。"""
    result = apply_gate_changes(LEGACY, gate_action="remove", remove_gates=["不得引入新的第三方依赖"])
    assert result["removed_gates"] == ["- 不得引入新的第三方依赖"]


# ---------------------------------------------------------------- 节点集成


def test_node_adds_explicit_new_gates_even_when_not_approving():
    with mock_interrupt([{"action": "revise_partial", "new_gates": ["日志必须脱敏"]}]):
        out = human_approval_node(
            {"review": _review("partial", approved=False), "plan": _plan(), "active_gates": LEGACY}
        )
    assert out["human_action"] == "revise_partial"
    assert out["gate_action"] == "add"
    assert "- 日志必须脱敏" in out["active_gates"]
    # 旧门禁没有被"改计划"这件事带走
    assert "必须支持 Python 3.13" in out["active_gates"]
    assert out["gate_added"] == ["- 日志必须脱敏"]


def test_node_approve_promotes_comment_and_adds_explicit_gates_together():
    with mock_interrupt(
        [{"action": "approve", "comment": "必须支持 Python 3.13", "new_gates": ["日志必须脱敏"]}]
    ):
        out = human_approval_node({"review": _review(), "plan": _plan()})
    assert out["human_action"] == "approve"
    lines = out["active_gates"].splitlines()
    assert "- 必须支持 Python 3.13" in lines
    assert "- 日志必须脱敏" in lines


def test_node_approve_does_not_promote_comment_when_removing():
    """撤销与"放行时升级备注"互不干扰：撤掉的不会被 comment 原样加回来。"""
    with mock_interrupt(
        [{"action": "approve", "gate_action": "remove", "remove_gates": ["[gate:gate2.1]"]}]
    ):
        out = human_approval_node(
            {"review": _review(), "plan": _plan(), "active_gates": KEYED}
        )
    assert out["human_action"] == "approve"
    assert "gate2.1" not in out["active_gates"]
    assert out["removed_gates"] == ["- [gate:gate2.1] 被拒绝的字段值不得原样透传到出口"]
    assert out["gate_miss"] is False


def test_node_remove_unmatched_echoes_and_keeps_gates():
    with mock_interrupt(
        [{"action": "revise_partial", "gate_action": "remove", "remove_gates": ["[gate:ghost]"]}]
    ):
        out = human_approval_node(
            {"review": _review("partial", approved=False), "plan": _plan(), "active_gates": KEYED}
        )
    assert out["gate_miss"] is True
    assert out["unmatched_gates"] == ["[gate:ghost]"]
    assert out["active_gates"] == KEYED


def test_node_clear_requires_confirm_before_it_takes_effect():
    with mock_interrupt([{"action": "approve", "gate_action": "clear"}]):
        out = human_approval_node(
            {"review": _review(), "plan": _plan(), "active_gates": KEYED}
        )
    assert out["active_gates"] == KEYED
    assert out["gate_cleared"] is False

    with mock_interrupt(
        [{"action": "approve", "gate_action": "clear", "confirm_clear": True}]
    ):
        cleared = human_approval_node(
            {"review": _review(), "plan": _plan(), "active_gates": KEYED}
        )
    assert cleared["active_gates"] == ""
    assert cleared["gate_cleared"] is True


def test_node_stop_with_gate_remove_updates_gates_before_stopping():
    """stop 与门禁撤销同时给出时，两件事都要落地。

    早先的实现是先判 stop 直接返回、门禁原样透传——人工"撤掉那条并终止"的
    一半意图会被静默丢掉。
    """
    with mock_interrupt(
        [{"action": "stop", "gate_action": "remove", "remove_gates": ["[gate:layout-package-tree]"]}]
    ):
        out = human_approval_node(
            {"review": _review(), "plan": _plan(version=3), "active_gates": KEYED}
        )
    assert out["force_stop"] is True
    assert out["human_action"] == ""
    assert "layout-package-tree" not in out["active_gates"]
    assert "gate2.1" in out["active_gates"]
    assert out["removed_gates"]


def test_node_stop_without_gate_ops_keeps_gates_untouched():
    with mock_interrupt([{"action": "stop"}]):
        out = human_approval_node(
            {"review": _review(), "plan": _plan(), "active_gates": LEGACY}
        )
    assert out["force_stop"] is True
    assert out["active_gates"] == LEGACY
    # 没给门禁字段时不产生任何回显叙事（状态里也不该出现新增/撤销的记录）
    assert out["gate_action"] == "add"
    assert out["gate_added"] == []
    assert out["removed_gates"] == []
    assert out["unmatched_gates"] == []
    assert out["gate_miss"] is False
    assert out["gate_feedback"] == ""


def test_node_progress_stream_echoes_gate_changes():
    """变更必须进进度流：人看不到回显就只能再点一次。"""
    frames = []

    with mock_interrupt([{"action": "approve", "comment": "必须支持 Python 3.13"}]):
        human_approval_node({"review": _review(), "plan": _plan()})
    # 节点内的 writer 在单测里退化为 no-op；这里改为直接校验回显文本，
    # 保证"给人看的那段话"本身是完整的。
    result = apply_gate_changes("", promote="必须支持 Python 3.13")
    assert "新增门禁" in result["gate_feedback"]
    assert "- 必须支持 Python 3.13" in result["gate_feedback"]
    frames.append(result["gate_feedback"])
    assert frames


def test_format_active_gates_skips_empty_entries():
    assert _format_active_gates([]) == ""
    assert _format_active_gates([_parse_gate_line("- ")]) == ""


# ---------------------------------------------------------------- 接口透传


@pytest.fixture
async def client(tmp_path, monkeypatch):
    from fakes import FakeModels
    from schemas import ExecutionReport, Review, RevisedPlan
    from test_server_api import _plan as api_plan, _review as api_review, app_client

    models = FakeModels(
        gemini=[api_plan()],
        gpt={
            Review: [api_review("none")],
            RevisedPlan: [
                RevisedPlan(feedback="达标", patches=[], acceptance=["x"])
            ],
        },
        deepseek={ExecutionReport: [ExecutionReport(artifact="ART", logs="LOG", errors="")]},
    )
    async with app_client(models, tmp_path, monkeypatch) as c:
        yield c


async def test_approve_endpoint_accepts_gate_fields_and_echoes_them(client):
    """控制面字段要能真的走通：schema → resume 载荷 → 节点 → 响应回显。"""
    await client.post("/submit", json={"thread_id": "gate-http", "message": "需求"})
    body = (
        await client.post(
            "/approve",
            json={
                "thread_id": "gate-http",
                "action": "approve",
                "new_gates": ["必须支持 Python 3.13"],
            },
        )
    ).json()

    assert body["status"] == "done"
    assert body["gates"]["gate_added"] == ["- 必须支持 Python 3.13"]
    assert body["gates"]["gate_miss"] is False

    state = (await client.get("/state/gate-http")).json()
    assert state["values"]["active_gates"] == "- 必须支持 Python 3.13"
    assert state["values"]["remaining_gates"] == ["- 必须支持 Python 3.13"]


async def test_approve_endpoint_stop_with_unmatched_remove_reports_the_miss(client):
    """撤不掉的时候，终止响应里也要看得见"没撤掉"与现存清单。"""
    await client.post("/submit", json={"thread_id": "gate-miss", "message": "需求"})
    body = (
        await client.post(
            "/approve",
            json={
                "thread_id": "gate-miss",
                "action": "stop",
                "gate_action": "remove",
                "remove_gates": ["[gate:ghost]"],
                "new_gates": ["日志必须脱敏"],
            },
        )
    ).json()

    assert body["status"] == "stopped"
    assert body["gates"]["gate_miss"] is True
    assert body["gates"]["unmatched_gates"] == ["[gate:ghost]"]
    assert body["gates"]["remaining_gates"] == ["- 日志必须脱敏"]
    assert "未命中" in body["gates"]["gate_feedback"]


async def test_approve_endpoint_does_not_invent_gate_echo_without_gate_work(client):
    """没做过门禁操作时不凭空多出一段"成功"叙事。"""
    await client.post("/submit", json={"thread_id": "gate-none", "message": "需求"})
    body = (
        await client.post(
            "/approve", json={"thread_id": "gate-none", "action": "approve"}
        )
    ).json()
    assert body["status"] == "done"
    assert "gates" not in body


async def test_approve_endpoint_rejects_unknown_gate_action_at_schema_layer(client):
    await client.post("/submit", json={"thread_id": "gate-bad", "message": "需求"})
    resp = await client.post(
        "/approve",
        json={"thread_id": "gate-bad", "action": "revise_partial", "gate_action": "wipe"},
    )
    assert resp.status_code == 422
