"""跨错误码的全局防空转：码间摆动、文件不变时尽早交人工。

问题现场：``preflight_stall`` 按错误码计数，换个码就归零。实测最常见的空转
恰恰是**换着码转**——``flat_package`` → ``missing_module`` → ``flat_package``，
每轮都换码，按码计数永远够不到阈值，于是每轮都白烧一次模型调用，产物文件
一个字节没变。

这里锁六件事：
1. 码间摆动 + 文件集合不变 → 触发全局兜底，且**一次模型调用都不发**；
2. 错误码集合真子集缩小（病种变少）→ 属有效收敛，放行继续修；
3. 错误码没变但产出文件集合变了（模型确实在调整）→ 放行；
4. 中间穿插一轮预检通过 → 连续计数归零，之后按新一轮重新数；
5. 非阻断结论（``no_python``）不计入失败轮次；
6. 触发时既有活动门禁保留，且文件集合比对不受缓存/临时残件干扰。
"""

import pytest

from fakes import FakeModels
from graph import (
    _artifact_files_of,
    _global_stall_feedback,
    _normalize_set,
    _preflight_codes_of,
    _preflight_global_stall,
    _preflight_streak_fields,
    make_gpt_refine_node,
)
from preflight import (
    CODE_FLAT_PACKAGE,
    CODE_MISSING_MODULE,
    CODE_NO_PYTHON,
)
from schemas import ExecutionReport, Plan, PlanStep, RevisedPlan


GATES = "- 必须支持 Python 3.13\n- 不得引入新的第三方依赖"

FLAT_SUMMARY = "结构预检未通过：[flat_package] pkg/ 会被压平；建议：去掉 pkg/ 前缀"
MISSING_SUMMARY = (
    "结构预检未通过：[missing_module] test_mod.py 引用了 pkg.add，但规划出的文件里没有该模块"
)


def _plan(version: int = 1) -> Plan:
    return Plan(
        version=version,
        goal="实现加法",
        approach="直接相加",
        steps=[PlanStep(step_id="S1", step="写 calc.py", detail="add 函数")],
        acceptance=["add(1,2)==3"],
        risks=[],
    )


def _blocked(
    *,
    codes=None,
    files=None,
    summary: str = FLAT_SUMMARY,
    **extra,
) -> dict:
    """构造"本轮被结构预检阻断"的状态。

    ``codes`` 是**本轮全部**阻断错误码（写进 ``sandbox_meta.preflight_codes``），
    ``files`` 是预检算出的"本来要落哪些文件"（``preflight_files``）。
    真实沙箱被拦下时 ``files`` 为空，所以产出文件集合只能从预检清单里取。
    """
    code_list = list(codes or [CODE_FLAT_PACKAGE])
    file_list = list(
        files if files is not None else ["pkg/__init__.py", "pkg/mod.py", "test_mod.py"]
    )
    state = {
        "messages": [{"role": "user", "content": "实现加法"}],
        "plan": _plan(),
        "plan_iterations": 1,
        "iterations": 1,
        "extra_retries": 0,
        "execution": ExecutionReport(artifact="A", logs="LOG", errors="pytest 失败"),
        "sandbox_meta": {
            "ok": False,
            "skipped": True,
            "files": [],
            "collected_files": [],
            "preflight_code": code_list[0],
            "preflight_codes": code_list,
            # 逐字取自 issue 的稳定结论，不含随机哈希：快照比对要靠它稳定。
            "preflight_files": file_list,
            "preflight_summary": summary,
        },
        # 默认"上一轮没有历史码、按码计数从零开始"，保证**按码闸门**在本文件里
        # 永远不先触发：这里要单独检验不分码的那条全局闸门。需要按码行为的用例
        # 自己传 ``preflight_code`` / ``preflight_stall``。
        "preflight_code": "",
        "preflight_stall": 0,
    }
    state.update(extra)
    return state


def _passed(**extra) -> dict:
    """构造"本轮预检通过"的状态。"""
    state = {
        "messages": [{"role": "user", "content": "实现加法"}],
        "plan": _plan(),
        "plan_iterations": 1,
        "iterations": 1,
        "extra_retries": 0,
        "execution": ExecutionReport(artifact="A", logs="LOG", errors=""),
        "sandbox_meta": {"ok": True, "files": ["calc.py"], "preflight_code": ""},
    }
    state.update(extra)
    return state


def _pass_verdict() -> RevisedPlan:
    return RevisedPlan(
        feedback="达标", patches=[], acceptance=["x"], status="PASS", route_to="NONE"
    )


# ---------------------------------------------------------------- 判据本身


def test_codes_swinging_with_same_files_triggers_global_stall():
    """典型现场：flat_package → missing_module → flat_package，文件集合一模一样。

    按码计数在这里每轮都归零（换码了），只有不分码的那条能兜住。
    """
    state = _blocked(
        preflight_fail_streak=2,
        last_preflight_codes=[CODE_FLAT_PACKAGE],
        last_artifact_files=["pkg/__init__.py", "pkg/mod.py", "test_mod.py"],
    )

    stall = _preflight_global_stall(state, 3, [CODE_MISSING_MODULE], state["sandbox_meta"]["preflight_files"])

    assert stall["triggered"] is True
    assert stall["streak"] == 3
    assert stall["narrowed"] is False
    assert stall["files_changed"] is False


def test_narrowed_code_set_is_treated_as_progress():
    """错误码集合真子集缩小：病种变少了，属有效收敛，绝不该判死。"""
    state = _blocked(
        preflight_fail_streak=2,
        last_preflight_codes=[CODE_FLAT_PACKAGE, CODE_MISSING_MODULE],
        last_artifact_files=["pkg/__init__.py", "pkg/mod.py", "test_mod.py"],
    )

    stall = _preflight_global_stall(
        state, 3, [CODE_MISSING_MODULE], state["sandbox_meta"]["preflight_files"]
    )

    assert stall["narrowed"] is True
    assert stall["triggered"] is False


def test_changed_file_set_is_treated_as_progress():
    """同码但产出文件集合变了：模型确实在调整结构，哪怕还是错也再给一轮。"""
    state = _blocked(
        preflight_fail_streak=2,
        last_preflight_codes=[CODE_FLAT_PACKAGE],
        last_artifact_files=["pkg/mod.py", "test_mod.py"],
    )

    stall = _preflight_global_stall(
        state, 3, [CODE_FLAT_PACKAGE], state["sandbox_meta"]["preflight_files"]
    )

    assert stall["files_changed"] is True
    assert stall["triggered"] is False


def test_below_streak_limit_never_triggers():
    """轮数没到阈值：哪怕码和文件都没变，也还不到判死的时候。"""
    state = _blocked(
        preflight_fail_streak=0,
        last_preflight_codes=[CODE_FLAT_PACKAGE],
        last_artifact_files=["pkg/__init__.py", "pkg/mod.py", "test_mod.py"],
    )

    stall = _preflight_global_stall(
        state, 3, [CODE_FLAT_PACKAGE], state["sandbox_meta"]["preflight_files"]
    )

    assert stall["streak"] == 1
    assert stall["triggered"] is False


def test_limit_zero_disables_the_guard():
    """阈值 0 = 关闭该兜底（按码计数那条仍然生效）。"""
    state = _blocked(
        preflight_fail_streak=9,
        last_preflight_codes=[CODE_FLAT_PACKAGE],
        last_artifact_files=["pkg/__init__.py", "pkg/mod.py", "test_mod.py"],
    )

    stall = _preflight_global_stall(
        state, 0, [CODE_FLAT_PACKAGE], state["sandbox_meta"]["preflight_files"]
    )

    assert stall["triggered"] is False


def test_only_blocking_codes_count_as_failure():
    """``no_python`` 是"本次没有代码可跑"，不是结构错误，不能进失败码集合。"""
    state = {
        "sandbox_meta": {
            "preflight_code": CODE_NO_PYTHON,
            "preflight_codes": [CODE_NO_PYTHON],
            "preflight_files": ["notes.md"],
        }
    }

    assert _preflight_codes_of(state) == []


def test_cache_entries_are_excluded_from_the_file_set():
    """缓存与临时残件必须剔除：否则"文件集合有变化"永远为真，兜底永不触发。"""
    files = _normalize_set(
        [
            "./pkg/mod.py",
            "pkg\\__init__.py",
            "pkg/__pycache__/mod.cpython-313.pyc",
            ".pytest_cache/v/cache/lastfailed",
            ".mypy_cache/3.13/pkg/mod.meta.json",
            "tmp_probe_1.py",
            "mod.pyo",
            "",
        ]
    )

    assert files == ["pkg/__init__.py", "pkg/mod.py"]


def test_streak_resets_and_snapshots_clear_on_a_clean_round():
    """本轮不被阻断时归零并清空快照，避免下一轮接着陈旧链条往上加。"""
    fields = _preflight_streak_fields({"preflight_fail_streak": 5}, [], [])

    assert fields == {
        "preflight_fail_streak": 0,
        "last_preflight_codes": [],
        "last_artifact_files": [],
    }


def test_feedback_spells_out_codes_files_and_gates():
    """回显必须够人接手：轮数、阈值、码集合、未变化的文件、门禁原文都要在。"""
    stall = {
        "triggered": True,
        "streak": 3,
        "limit": 3,
        "codes": [CODE_FLAT_PACKAGE, CODE_MISSING_MODULE],
        "files": ["pkg/__init__.py", "pkg/mod.py"],
        "narrowed": False,
        "files_changed": False,
    }

    text = _global_stall_feedback(stall, GATES)

    assert "全局防空转兜底" in text
    assert "连续 3 轮" in text
    assert CODE_FLAT_PACKAGE in text and CODE_MISSING_MODULE in text
    assert "pkg/mod.py" in text
    assert "必须支持 Python 3.13" in text
    assert "package_tree" in text  # 建议方向：核对落盘模式


# ---------------------------------------------------------------- 节点内生效


def test_swinging_codes_hit_the_guard_without_calling_the_model():
    """端到端：连续三轮换码空转，第三轮直接交人工，第三轮模型调用一次都不发。"""
    rp = RevisedPlan(feedback="继续修", patches=[], acceptance=["x"])
    models = FakeModels(gpt={RevisedPlan: [rp, rp]})  # 只够前两轮用
    node = make_gpt_refine_node(models.gpt, preflight_stall_limit=2, preflight_global_stall_limit=3)

    first = node(_blocked(preflight_fail_streak=0))
    second = node(
        _blocked(
            codes=[CODE_MISSING_MODULE],
            summary=MISSING_SUMMARY,
            preflight_fail_streak=first["preflight_fail_streak"],
            last_preflight_codes=first["last_preflight_codes"],
            last_artifact_files=first["last_artifact_files"],
        )
    )
    calls_before = models.gpt.call_count
    third = node(
        _blocked(
            codes=[CODE_FLAT_PACKAGE],
            preflight_fail_streak=second["preflight_fail_streak"],
            last_preflight_codes=second["last_preflight_codes"],
            last_artifact_files=second["last_artifact_files"],
        )
    )

    assert models.gpt.call_count == calls_before, "全局兜底判定明确时不该再问模型"
    assert third["preflight_fail_streak"] == 3
    revised = third["revised_plan"]
    assert revised.status == "FAIL"
    assert revised.route_to == "HUMAN"
    assert revised.error_type == "AMBIGUOUS_INPUT"
    assert "全局防空转" in revised.reason
    assert "全局防空转" in third["global_stall_reason"]
    # 结构问题不是执行层连续失败，升级路径不能被污染
    assert third["consecutive_execution_errors"] == 0


def test_narrowed_codes_keep_the_repair_loop_alive():
    """真子集缩小：全局闸门放行，正常跑一次模型复核。"""
    models = FakeModels(
        gpt={RevisedPlan: [RevisedPlan(feedback="继续改 import", patches=[], acceptance=["x"])]}
    )
    node = make_gpt_refine_node(models.gpt, preflight_stall_limit=2, preflight_global_stall_limit=3)

    out = node(
        _blocked(
            codes=[CODE_MISSING_MODULE],
            summary=MISSING_SUMMARY,
            preflight_fail_streak=2,
            last_preflight_codes=[CODE_FLAT_PACKAGE, CODE_MISSING_MODULE],
            last_artifact_files=["pkg/__init__.py", "pkg/mod.py", "test_mod.py"],
        )
    )

    assert models.gpt.call_count == 1
    assert out["revised_plan"].route_to == "DEEPSEEK"
    # 按码闸门仍然接管：本轮被预检判结构问题
    assert "结构预检" in out["revised_plan"].reason


def test_changed_files_keep_the_repair_loop_alive():
    """同码但文件集合变了：模型在动产物结构，再给一轮。"""
    models = FakeModels(
        gpt={RevisedPlan: [RevisedPlan(feedback="补 __init__.py", patches=[], acceptance=["x"])]}
    )
    node = make_gpt_refine_node(models.gpt, preflight_stall_limit=2, preflight_global_stall_limit=3)

    out = node(
        _blocked(
            codes=[CODE_FLAT_PACKAGE],
            files=["pkg/__init__.py", "pkg/mod.py", "test_mod.py", "pkg/util.py"],
            preflight_fail_streak=2,
            last_preflight_codes=[CODE_FLAT_PACKAGE],
            last_artifact_files=["pkg/mod.py", "test_mod.py"],
        )
    )

    assert models.gpt.call_count == 1
    assert out["revised_plan"].route_to == "DEEPSEEK"


def test_a_passing_round_resets_the_streak():
    """前两轮失败、第三轮通过、第四轮再失败：第四轮从 1 重新数。"""
    models = FakeModels(
        gpt={
            RevisedPlan: [
                RevisedPlan(feedback="继续修", patches=[], acceptance=["x"]),
                RevisedPlan(feedback="还在改结构", patches=[], acceptance=["x"]),
                _pass_verdict(),
                RevisedPlan(feedback="又不行了", patches=[], acceptance=["x"]),
            ]
        }
    )
    node = make_gpt_refine_node(models.gpt, preflight_stall_limit=2, preflight_global_stall_limit=3)

    first = node(_blocked(preflight_fail_streak=0))
    second = node(
        _blocked(
            codes=[CODE_MISSING_MODULE],
            summary=MISSING_SUMMARY,
            preflight_fail_streak=first["preflight_fail_streak"],
            last_preflight_codes=first["last_preflight_codes"],
            last_artifact_files=first["last_artifact_files"],
        )
    )
    third = node(_passed(preflight_fail_streak=second["preflight_fail_streak"]))
    fourth = node(
        _blocked(
            preflight_fail_streak=third["preflight_fail_streak"],
            last_preflight_codes=third["last_preflight_codes"],
            last_artifact_files=third["last_artifact_files"],
        )
    )

    assert first["preflight_fail_streak"] == 1
    assert second["preflight_fail_streak"] == 2
    assert third["preflight_fail_streak"] == 0, "通过的那轮必须把连续计数清零"
    assert third["last_preflight_codes"] == []
    assert fourth["preflight_fail_streak"] == 1, "重新失败要从第一轮数起"
    # 四轮都走了常规复核（预检未达按码阈值、全局闸门也没触发），所以四次调用
    assert models.gpt.call_count == 4


def test_no_python_artifact_does_not_advance_the_streak():
    """纯文本产物：不计失败轮次，也不许把线程推进 HUMAN。"""
    models = FakeModels(gpt={RevisedPlan: [_pass_verdict()]})
    node = make_gpt_refine_node(models.gpt, preflight_stall_limit=2, preflight_global_stall_limit=2)

    state = _passed(
        sandbox_meta={
            "ok": True,
            "skipped": True,
            "not_applicable": True,
            "files": [],
            "collected_files": [],
            "preflight_code": "",
            "preflight_codes": [CODE_NO_PYTHON],
            "preflight_files": ["notes.md"],
            "preflight_summary": "本次产物是纯文本，没有可执行的 Python 代码",
        },
        preflight_fail_streak=1,
    )
    out = node(state)

    assert models.gpt.call_count == 1
    assert out["preflight_fail_streak"] == 0
    assert out["revised_plan"].route_to != "HUMAN"


def test_global_stall_keeps_active_gates_and_ignores_cache_noise():
    """触发兜底时：门禁一条不少，文件集合比对不受缓存/临时残件干扰。"""
    noisy_files = [
        "pkg/__init__.py",
        "pkg/mod.py",
        "test_mod.py",
        "pkg/__pycache__/mod.cpython-313.pyc",
        ".pytest_cache/v/cache/lastfailed",
        ".pytest_cache/v/cache/nodeids",
    ]
    models = FakeModels(gpt={})
    node = make_gpt_refine_node(models.gpt, preflight_stall_limit=2, preflight_global_stall_limit=3)

    out = node(
        _blocked(
            files=noisy_files,
            preflight_fail_streak=2,
            last_preflight_codes=[CODE_FLAT_PACKAGE],
            # 上一轮的文件清单只差缓存残件：规范化后两者必须相等
            last_artifact_files=[
                "pkg/__init__.py",
                "pkg/mod.py",
                "test_mod.py",
                "pkg/__pycache__/mod.cpython-312.pyc",
            ],
            active_gates=GATES,
        )
    )

    assert models.gpt.call_count == 0
    assert out["revised_plan"].route_to == "HUMAN"
    # 门禁跨版保留：中断后接手的人必须还看得见人工写下的约束
    assert out["active_gates"] == GATES
    feedback = out["global_stall_reason"]
    assert "必须支持 Python 3.13" in feedback
    assert "不得引入新的第三方依赖" in feedback
    # 缓存残件不该出现在给人工的文件清单里
    assert "__pycache__" not in feedback
    assert ".pytest_cache" not in feedback


def test_global_stall_without_gates_omits_the_gate_block():
    """没有门禁时不该凭空写出"活动门禁（0 条）"。"""
    models = FakeModels(gpt={})
    node = make_gpt_refine_node(models.gpt, preflight_stall_limit=2, preflight_global_stall_limit=3)

    out = node(
        _blocked(
            preflight_fail_streak=2,
            last_preflight_codes=[CODE_FLAT_PACKAGE],
            last_artifact_files=["pkg/__init__.py", "pkg/mod.py", "test_mod.py"],
        )
    )

    assert "既有活动门禁" not in out["global_stall_reason"]
    assert out["revised_plan"].route_to == "HUMAN"


def test_artifact_files_prefers_sandbox_files_then_preflight_list():
    """产出文件集合的取值顺序：先沙箱实际落盘，再预检清单，都没有就是空。"""
    assert _artifact_files_of({"sandbox_meta": {"files": ["a.py"], "preflight_files": ["b.py"]}}) == ["a.py"]
    assert _artifact_files_of({"sandbox_meta": {"files": [], "preflight_files": ["b.py"]}}) == ["b.py"]
    assert _artifact_files_of({"sandbox_meta": {}}) == []


@pytest.mark.parametrize(
    "codes, expected",
    [
        ([CODE_FLAT_PACKAGE, CODE_MISSING_MODULE], [CODE_FLAT_PACKAGE, CODE_MISSING_MODULE]),
        ([CODE_MISSING_MODULE, CODE_MISSING_MODULE], [CODE_MISSING_MODULE]),
        ([CODE_NO_PYTHON], []),
    ],
)
def test_preflight_codes_of_dedupes_and_drops_non_blocking(codes, expected):
    assert _preflight_codes_of({"sandbox_meta": {"preflight_codes": codes}}) == expected
