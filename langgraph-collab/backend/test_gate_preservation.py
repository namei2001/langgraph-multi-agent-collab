"""活动门禁跨版本保留：人工批准过的约束不许被自动流程静默清空。

问题现场：人工在审批时写下"必须支持 Python 3.13""不得引入新依赖"，这些约束
被放行后进入 ``active_gates``。之后执行层返工失败，复核判 ``PLAN_DEFECT``，
``gemini_plan`` 以**归因修订**模式重出方案——这条路不经过人工审批，旧实现顺手
把 ``human_comment`` 清空，约束就再也没出现在任何提示词里。用户看到的是
"我只是同意过一次，下一版方案就把我的要求忘了"。

这里锁四件事：
1. 只有 **approve** 才把意见升级为门禁（改计划的要求不该跨版复述）；
2. 归因修订**保留**门禁，并在进度流里显式回显"保留了几条"；
3. 三种规划模式下门禁都进提示词（局部微调、方向重构同样受约束）；
4. 合并是"只增不减 + 整行去重"，不会因重复写入把约束冲掉或翻倍。
"""

import pytest

import graph as graph_module
from fakes import FakeModels
from graph import (
    _gates_note,
    _merge_active_gates,
    human_approval_node,
    make_gemini_plan_node,
    make_human_escalation_node,
)
from schemas import ExecutionReport, Patch, Plan, PlanStep, RevisedPlan, Review
from test_attribution_routing import mock_interrupt as _raw_mock_interrupt


def mock_interrupt(values):
    """按序返回脚本值；传 list 或 iter 都行（共享夹具只接受迭代器）。"""
    return _raw_mock_interrupt(iter(values))


GATES = "- 必须支持 Python 3.13\n- 不得引入新的第三方依赖"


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


def _messages(text: str = "原始需求文本"):
    return [type("M", (), {"content": text})()]


# ---------------------------------------------------------------- 合并语义


def test_merge_keeps_every_line_and_prefixes_uniformly():
    merged = _merge_active_gates("", "支持 Python 3.13\n不要新依赖")
    assert merged == "- 支持 Python 3.13\n- 不要新依赖"


def test_merge_is_additive_across_rounds():
    """第二轮追加不得覆盖第一轮：跨版约束要能累积成时间线。"""
    first = _merge_active_gates("", "约束 A")
    second = _merge_active_gates(first, "约束 B")
    assert second.splitlines() == ["- 约束 A", "- 约束 B"]


def test_merge_dedupes_whole_lines_regardless_of_bullet_style():
    """人工重复写同一句时不该占两行（重复会稀释真正新增的那条）。"""
    merged = _merge_active_gates("- 约束 A", "约束 A\n* 约束 A\n\n约束 B")
    assert merged.splitlines() == ["- 约束 A", "- 约束 B"]


def test_merge_ignores_blank_input():
    assert _merge_active_gates("", "") == ""
    assert _merge_active_gates("- 约束 A", "   \n\t ") == "- 约束 A"


def test_gates_note_is_empty_without_gates():
    """没有门禁时片段必须是空串，否则提示词里会多出一段空标题。"""
    assert _gates_note({}) == ""
    assert _gates_note({"active_gates": "   "}) == ""


def test_gates_note_states_the_cross_version_contract():
    note = _gates_note({"active_gates": GATES})
    assert "【活动门禁" in note
    assert "必须全部满足" in note
    assert "跨版本保留" in note
    assert "不得违反或遗漏" in note
    # 冲突必须显式说出来，不能被静默忽略
    assert "revision_notes" in note


# ---------------------------------------------------------------- 审批侧


def test_approve_promotes_comment_into_active_gates():
    with mock_interrupt([{"action": "approve", "comment": "必须支持 Python 3.13"}]):
        out = human_approval_node({"review": _review(), "plan": _plan()})
    assert out["human_action"] == "approve"
    assert out["active_gates"] == "- 必须支持 Python 3.13"


def test_approve_appends_to_existing_gates_without_dropping_them():
    with mock_interrupt([{"action": "approve", "comment": "再加一条：日志脱敏"}]):
        out = human_approval_node(
            {"review": _review(), "plan": _plan(), "active_gates": GATES}
        )
    lines = out["active_gates"].splitlines()
    assert "- 必须支持 Python 3.13" in lines
    assert "- 不得引入新的第三方依赖" in lines
    assert "- 再加一条：日志脱敏" in lines


def test_revise_partial_does_not_promote_comment_into_gates():
    """要求改计划时，那句意见只是本轮修改指令，不能变成跨版硬约束。"""
    with mock_interrupt([{"action": "revise_partial", "comment": "换个方案再想"}]):
        out = human_approval_node(
            {"review": _review("partial", approved=False), "plan": _plan(), "active_gates": GATES}
        )
    assert out["human_action"] == "revise_partial"
    assert out["active_gates"] == GATES


def test_revise_partial_keeps_gates_untouched_when_none_exist():
    with mock_interrupt([{"action": "replan_full", "comment": "重来"}]):
        out = human_approval_node({"review": _review("full", approved=False), "plan": _plan()})
    assert out.get("active_gates", "") == ""


# ---------------------------------------------------------------- 归因修订保门禁


def _attribution_state(**extra) -> dict:
    state = {
        "messages": _messages(),
        "plan": _plan(version=1),
        "plan_origin": "attribution",
        "revised_plan": RevisedPlan(
            feedback="未达标",
            patches=[Patch(target="S1", action="补 try/except")],
            acceptance=["通过"],
            status="FAIL",
            route_to="GEMINI",
            error_type="PLAN_DEFECT",
            reason="方案前提不成立",
        ),
        "execution": ExecutionReport(artifact="A", logs="L", errors="E"),
        "human_action": "approve",
        "human_approved": True,
        "human_comment": "上一轮人工意见",
        "active_gates": GATES,
    }
    state.update(extra)
    return state


def test_attribution_replan_keeps_gates_and_reports_it():
    """归因修订：human_comment 清空（有审计），但门禁一条不少。"""
    models = FakeModels(gemini=[_plan(version=2)])
    node = make_gemini_plan_node(models.gemini)

    out = node(_attribution_state())

    assert out["human_comment"] == "", "归因回环是自动流程，旧的修改指令不该继续参与提示词"
    assert out["active_gates"] == GATES, "已批准的门禁必须跨版保留"
    assert out["plan_origin"] == "attribution"
    # 清空的那句必须留档，否则事后无从追溯
    assert "上一轮人工意见" in out["human_comment_audit"]


def test_attribution_replan_prompt_contains_the_gates():
    """光把状态留住不够：约束必须真的进提示词，模型才看得见。"""
    models = FakeModels(gemini=[_plan(version=2)])
    node = make_gemini_plan_node(models.gemini)

    node(_attribution_state())

    prompt = models.gemini.last_prompt()
    assert "【活动门禁" in prompt
    assert "必须支持 Python 3.13" in prompt
    assert "不得引入新的第三方依赖" in prompt


def test_attribution_replan_omits_gate_block_when_there_are_none():
    models = FakeModels(gemini=[_plan(version=2)])
    node = make_gemini_plan_node(models.gemini)

    node(_attribution_state(active_gates=""))

    prompt = models.gemini.last_prompt()
    assert "【活动门禁" not in prompt


def test_partial_revision_prompt_contains_the_gates():
    """局部微调（含自动收敛那一轮）同样要带上已批准约束。"""
    models = FakeModels(gemini=[_plan(version=3)])
    node = make_gemini_plan_node(models.gemini)
    state = {
        "messages": _messages(),
        "plan": _plan(version=2),
        "plan_origin": "user_revise",
        "plan_mode": "partial",
        "review": _review("partial", approved=False),
        "human_comment": "把锁粒度调小",
        "active_gates": GATES,
    }

    node(state)

    prompt = models.gemini.last_prompt()
    assert "【局部微调模式" in prompt
    assert "必须支持 Python 3.13" in prompt


def test_full_replan_prompt_contains_the_gates():
    """方向重构可以推翻方案，但不能推翻人工批准过的约束。"""
    models = FakeModels(gemini=[_plan(version=3)])
    node = make_gemini_plan_node(models.gemini)
    state = {
        "messages": _messages(),
        "plan": _plan(version=2),
        "plan_origin": "user_revise",
        "plan_mode": "full",
        "review": _review("full", approved=False),
        "human_comment": "换个技术路线",
        "active_gates": GATES,
    }

    node(state)

    prompt = models.gemini.last_prompt()
    assert "【方向重构模式" in prompt
    assert "必须支持 Python 3.13" in prompt
    assert "不得引入新的第三方依赖" in prompt


def test_initial_plan_prompt_has_no_gate_block():
    """第一版还没有任何人工约束，不该凭空出现"活动门禁"。"""
    models = FakeModels(gemini=[_plan()])
    node = make_gemini_plan_node(models.gemini)

    node({"messages": _messages()})

    prompt = models.gemini.last_prompt()
    assert "【活动门禁" not in prompt


def test_repeated_attribution_rounds_do_not_accumulate_duplicate_gates():
    """连续多轮归因修订：门禁原样透传，不会因为每轮追加而重复膨胀。"""
    models = FakeModels(gemini=[_plan(version=2), _plan(version=3)])
    node = make_gemini_plan_node(models.gemini)

    first = node(_attribution_state())
    second = node(_attribution_state(plan=_plan(version=2), active_gates=first["active_gates"]))

    assert second["active_gates"] == GATES
    assert len(second["active_gates"].splitlines()) == 2


# ---------------------------------------------------------------- 升级路径


def test_human_escalation_keeps_gates_when_human_adds_a_requirement():
    """人工在升级节点补了一句新约束 → 并入现有门禁，而不是替换掉旧的。"""
    node = make_human_escalation_node(max_total_rounds=4)
    state = {
        "review": _review(),
        "plan": _plan(),
        "revised_plan": RevisedPlan(
            feedback="缺接口定义",
            patches=[],
            acceptance=["x"],
            status="FAIL",
            route_to="HUMAN",
            error_type="AMBIGUOUS_INPUT",
            reason="需求未给出字段定义",
        ),
        "execution": ExecutionReport(artifact="A", logs="L", errors=""),
        "active_gates": GATES,
    }

    with mock_interrupt([{"action": "replan", "comment": "另外必须兼容旧版客户端"}]):
        out = node(state)

    lines = (out.get("active_gates") or "").splitlines()
    assert "- 必须支持 Python 3.13" in lines
    assert "- 另外必须兼容旧版客户端" in lines
