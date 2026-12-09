"""落盘前结构预检：判据、拦截、以及"不再空转"的收敛阈值。

这个文件的三层各管一件事，分清楚才不会重复劳动：

1. ``run_preflight`` 的判据本身（纯函数，不落盘、不跑 pytest）；
2. ``Sandbox.run`` 在**清理目录之前**拦住结构问题，且不动已有工作目录；
3. ``gpt_refine`` 拿到预检结论后的两个动作——本轮改判为结构修正条件，
   同一错误码连续 ``preflight_stall_limit`` 轮则**不调模型**直接交人工。

第 3 层是这次改造的目的：结构缺陷修不动就是修不动，模型看不到沙箱目录，
再让它自评一遍只会得到"我认为包结构没问题"，白烧一轮调用。
"""

import pytest

from artifact_files import LAYOUT_PACKAGE_TREE
from fakes import FakeModels
from graph import (
    make_gpt_refine_node,
    _preflight_feedback,
    _preflight_gate,
    _preflight_stall_update,
    _sandbox_meta,
)
from preflight import (
    BLOCKING_CODES,
    CODE_EMPTY_TREE,
    CODE_FLAT_PACKAGE,
    CODE_MISSING_MODULE,
    CODE_NO_PYTHON,
    CODE_OK,
    PreflightResult,
    run_preflight,
)
from sandbox import Sandbox
from schemas import ExecutionReport, Patch, Plan, PlanStep, RevisedPlan, Review


# ---------------------------------------------------------------- 产物样本

# 声明了包内路径（``pkg/mod.py``），但落盘会把它压平成 ``mod.py``，
# 于是 ``from pkg import add`` 在沙箱里必然 ModuleNotFoundError。
FLAT = """```python
# path: pkg/mod.py
def add(a, b):
    return a + b
```
```python
# path: pkg/__init__.py
from .mod import add
```
```python
# path: test_mod.py
from pkg import add


def test_add():
    assert add(1, 2) == 3
```"""

# 平铺目录下的模块：结构完全正常，不该被拦。
FLAT_OK = """```python
# path: calc.py
def add(a, b):
    return a + b
```
```python
# path: test_calc.py
from calc import add


def test_add():
    assert add(1, 2) == 3
```"""

# import 了一个本地模块，但产物里没有对应文件。
MISSING = """```python
# path: calc.py
from helpers import util


def add(a, b):
    return util(a, b)
```
```python
# path: test_calc.py
from calc import add


def test_add():
    assert add(1, 2) == 3
```"""

PROSE = "这个需求不适合直接给代码，先把接口约定补齐再说。"


def _plan(version: int = 1) -> Plan:
    return Plan(
        version=version,
        goal="实现加法",
        approach="直接相加",
        steps=[PlanStep(step_id="S1", step="写 calc.py", detail="add 函数")],
        acceptance=["add(1,2)==3"],
        risks=[],
    )


def _state(**extra) -> dict:
    base = {
        "messages": [{"role": "user", "content": "实现加法"}],
        "plan": _plan(),
        "plan_iterations": 1,
        "iterations": 1,
        "extra_retries": 0,
        # gpt_refine 一开始就读 execution，早退路径也在它之后。
        "execution": ExecutionReport(artifact=FLAT, logs="LOG", errors="pytest 失败"),
    }
    base.update(extra)
    return base


# ---------------------------------------------------------------- 判据本身


def test_flat_package_is_blocking_and_names_the_cause():
    """包目录会被压平：必须拦，且理由要说清"哪个包、哪些成员"。"""
    verdict = run_preflight(FLAT)
    assert verdict.blocking is True
    assert verdict.code == CODE_FLAT_PACKAGE
    text = verdict.summary()
    assert "pkg/" in text
    assert "__init__.py" in text
    # 给出的是结构修法，不是"检查你的 import 写错了"
    assert "前缀" in text or "平铺" in text


def test_flat_package_detected_even_without_declared_init():
    """没有 ``__init__.py``、但按 ``pkg.mod`` 引用自己时同样是压平问题。"""
    artifact = """```python
# path: pkg/mod.py
def add(a, b):
    return a + b
```
```python
# path: main.py
from pkg.mod import add


def test_add():
    assert add(1, 2) == 3
```"""
    verdict = run_preflight(artifact)
    assert verdict.blocking is True
    assert verdict.code == CODE_FLAT_PACKAGE


def test_missing_local_module_is_blocking():
    verdict = run_preflight(MISSING)
    assert verdict.blocking is True
    assert verdict.code == CODE_MISSING_MODULE
    assert "helpers" in verdict.summary()


def test_stdlib_and_pytest_imports_are_not_reported_missing():
    """``import sys`` 不该被当成"缺 sys.py"——白名单只放确定到位的东西。"""
    artifact = """```python
# path: calc.py
import sys
import pytest


def add(a, b):
    return a + b
```"""
    verdict = run_preflight(artifact)
    assert verdict.blocking is False
    assert verdict.code == CODE_OK


def test_future_imports_do_not_block_a_compliant_package_tree():
    """``from __future__ import annotations`` 不该被判成"缺 __future__.py"。

    真实事故：A 侧 ``i2v-orchestrator`` 的每个模块都写了这一行，于是整份完全
    合规的包结构在落盘前被拦下，``preflight_code=missing_module``。``__future__``
    是解释器自带的标准库成员，不是产物该提供、能提供的文件。
    """
    artifact = """```python
# path: contracts/__init__.py
from __future__ import annotations
```
```python
# path: contracts/schemas.py
from __future__ import annotations

import typing
from dataclasses import dataclass


@dataclass(frozen=True)
class Shot:
    size: str
```"""
    verdict = run_preflight(artifact, layout=LAYOUT_PACKAGE_TREE)
    assert verdict.code == CODE_OK, verdict.summary()
    assert verdict.blocking is False


def test_known_external_covers_stdlib_from_the_interpreter():
    """白名单的主体来自 ``sys.stdlib_module_names``：不靠手写枚举追上标准库。"""
    import sys as _sys

    stdlib = getattr(_sys, "stdlib_module_names", None)
    if stdlib is None:  # 个别精简发行版没有这个属性
        pytest.skip("当前解释器没有 sys.stdlib_module_names")
    expected = {"__future__", "pathlib", "typing", "dataclasses", "subprocess"}
    missing = sorted(name for name in expected if name not in stdlib)
    assert not missing, f"这些名字不属于当前解释器的标准库，断言前提已变：{missing}"
    for name in expected:
        artifact = f"```python\n# path: mod.py\nimport {name}\n```"
        verdict = run_preflight(artifact)
        assert verdict.code == CODE_OK, f"{name}: {verdict.summary()}"


def test_third_party_imports_still_reported_missing():
    """不把第三方库塞进白名单：没装就是没装，不能悄悄放行。"""
    verdict = run_preflight("```python\n# path: mod.py\nimport numpy\n```")
    assert verdict.code == CODE_MISSING_MODULE


def test_flat_layout_passes_without_issues():
    verdict = run_preflight(FLAT_OK)
    assert verdict.ok is True
    assert verdict.blocking is False
    assert verdict.code == CODE_OK
    assert verdict.summary().startswith("结构预检通过")
    assert "calc.py" in verdict.files


def test_prose_only_artifact_is_not_a_structure_error():
    """纯文字产物若被推断成合成文件，也不该算结构缺陷。

    ``plan_files`` 对"只有文字、没有代码块"的产物会兜底成一个 ``solution.py``，
    只有它明确抛 ``NoCodeArtifact`` 时才走 ``no_python``。两种走向都不该阻塞：
    这里锁的是"非结构问题不许被预检拦下"这条边界，而不是具体落到哪个码上。
    """
    verdict = run_preflight(PROSE)
    assert verdict.blocking is False
    assert verdict.code not in BLOCKING_CODES
    assert verdict.code in (CODE_OK, CODE_NO_PYTHON)


def test_no_python_block_reports_no_python():
    """只有非 Python 代码块时给 ``no_python``：语义是"无代码可跑"，不是结构错误。"""
    verdict = run_preflight("```bash\necho hi\n```")
    assert verdict.code == CODE_NO_PYTHON
    assert verdict.blocking is False


def test_empty_file_list_reports_empty_tree():
    verdict = run_preflight(FLAT_OK, expected_files=[])
    assert verdict.ok is False
    assert verdict.code == CODE_EMPTY_TREE
    assert verdict.blocking is True


def test_signature_is_stable_and_code_shaped():
    """同一份结构问题要给同一个指纹，供"连续多轮无变化"的计数比对。"""
    first = run_preflight(FLAT)
    second = run_preflight(FLAT)
    assert first.signature() == second.signature()
    assert CODE_FLAT_PACKAGE in first.signature()
    assert run_preflight(FLAT_OK).signature() == CODE_OK


def test_all_reported_codes_are_in_blocking_table_or_explicitly_benign():
    """``blocking`` 只认 BLOCKING_CODES；``ok``/``no_python`` 必须不在里面。"""
    assert CODE_FLAT_PACKAGE in BLOCKING_CODES
    assert CODE_MISSING_MODULE in BLOCKING_CODES
    assert CODE_EMPTY_TREE in BLOCKING_CODES
    assert CODE_OK not in BLOCKING_CODES
    assert CODE_NO_PYTHON not in BLOCKING_CODES


def test_preflight_result_default_has_no_issues():
    """空构造不该自己长出一条 issue（否则 blocking 会凭空空真）。"""
    verdict = PreflightResult(ok=True)
    assert verdict.issues == []
    assert verdict.blocking is False


# ---------------------------------------------------------------- 沙箱拦截


@pytest.fixture
def box(tmp_path) -> Sandbox:
    return Sandbox(base_dir=tmp_path / "sbx", timeout_seconds=60)


def test_sandbox_refuses_flat_package_before_writing_anything(box):
    """结构不成立时根本不落盘：返回 skipped，且没有跑过 pytest。"""
    result = box.run(FLAT, thread_id="pf-refuse", round_index=0)
    assert result.ok is False
    assert result.skipped is True
    assert result.preflight_code == CODE_FLAT_PACKAGE
    assert "结构预检未通过" in result.preflight_summary
    # 没跑 pytest，所以既没有 stdout 也没有"1 passed"这种假证据
    assert result.stdout == ""
    assert result.files == []
    assert result.collected_files == []


def test_sandbox_preserves_previous_round_evidence_when_blocked(box):
    """被拦下的这一轮不许动工作目录：上一轮的真实证据要留着给人看。"""
    workdir = box.workdir_for("pf-keep", 0)
    workdir.mkdir(parents=True)
    marker = workdir / "round0_evidence.txt"
    marker.write_text("上一轮的证据", encoding="utf-8")

    result = box.run(FLAT, thread_id="pf-keep", round_index=0)

    assert result.preflight_code == CODE_FLAT_PACKAGE
    assert marker.exists(), "预检拦截发生在 _reset_workdir 之前，旧证据必须保留"
    assert marker.read_text(encoding="utf-8") == "上一轮的证据"


def test_sandbox_runs_normally_when_layout_is_sound(box):
    """预检通过时行为不变：真的落盘、真的跑 pytest。"""
    result = box.run(FLAT_OK, thread_id="pf-ok", round_index=0)
    assert result.ok is True
    assert result.preflight_code == ""
    assert "1 passed" in result.stdout
    assert sorted(result.files) == ["calc.py", "test_calc.py"]


def test_sandbox_keeps_no_code_semantics_for_prose(box):
    result = box.run(PROSE, thread_id="pf-prose", round_index=0)
    assert result.ok is True
    assert result.not_applicable is True
    assert result.preflight_code == ""


def test_sandbox_meta_carries_preflight_fields(box):
    """状态里那 12 个键要带上预检结论，复核节点才判得出"这是结构问题"。"""
    blocked = box.run(FLAT, thread_id="pf-meta", round_index=0)
    meta = _sandbox_meta(blocked)
    assert meta["preflight_code"] == CODE_FLAT_PACKAGE
    assert "结构预检未通过" in meta["preflight_summary"]
    assert meta["skipped"] is True

    passed = box.run(FLAT_OK, thread_id="pf-meta-2", round_index=0)
    meta = _sandbox_meta(passed)
    assert meta["preflight_code"] == ""
    assert meta["preflight_summary"] == ""


# ---------------------------------------------------------------- 停滞计数


def test_stall_count_advances_only_for_the_same_code():
    """同一码连续才累加；换了码说明产物结构动过（哪怕还不对），重新计。"""
    assert _preflight_stall_update({"preflight_code": CODE_FLAT_PACKAGE, "preflight_stall": 1}, CODE_FLAT_PACKAGE) == 2
    assert _preflight_stall_update({"preflight_code": CODE_FLAT_PACKAGE, "preflight_stall": 2}, CODE_FLAT_PACKAGE) == 3
    # 错误码变了 → 重新计为 1，不能把上一处缺陷的轮次累到新缺陷头上
    assert _preflight_stall_update({"preflight_code": CODE_MISSING_MODULE, "preflight_stall": 5}, CODE_FLAT_PACKAGE) == 1
    # 首次出现
    assert _preflight_stall_update({}, CODE_FLAT_PACKAGE) == 1


def test_stall_count_resets_when_preflight_passes():
    """本轮通过预检（空码）必须清零，否则旧记录会拖累下一次执行。"""
    assert _preflight_stall_update({"preflight_code": CODE_FLAT_PACKAGE, "preflight_stall": 3}, "") == 0


def test_preflight_gate_returns_none_when_no_code():
    assert _preflight_gate({}, 2) is None
    assert _preflight_gate({"sandbox_meta": {"preflight_code": ""}}, 2) is None


def test_preflight_gate_marks_exhausted_at_limit():
    state = {
        "sandbox_meta": {"preflight_code": CODE_FLAT_PACKAGE, "preflight_summary": "结构预检未通过：pkg/ 被压平"},
        "preflight_code": CODE_FLAT_PACKAGE,
        "preflight_stall": 1,
    }
    gate = _preflight_gate(state, 2)
    assert gate is not None
    assert gate["stall"] == 2
    assert gate["exhausted"] is True
    assert gate["code"] == CODE_FLAT_PACKAGE
    assert "pkg/ 被压平" in gate["summary"]


def test_preflight_gate_reports_not_exhausted_on_first_hit():
    state = {"sandbox_meta": {"preflight_code": CODE_FLAT_PACKAGE}}
    gate = _preflight_gate(state, 2)
    assert gate is not None
    assert gate["stall"] == 1
    assert gate["exhausted"] is False


def test_preflight_feedback_tells_structure_not_code():
    """给修复层的措辞必须点明"不是代码逻辑问题"，否则它只会继续改 import。"""
    gate = {"code": CODE_FLAT_PACKAGE, "stall": 1, "exhausted": False, "summary": "结构预检未通过：..."}
    text = _preflight_feedback(gate)
    assert "不是代码逻辑问题" in text
    assert CODE_FLAT_PACKAGE in text

    exhausted = _preflight_feedback({**gate, "exhausted": True, "stall": 3})
    assert "需要人工确认" in exhausted


# ---------------------------------------------------------------- 复核收敛


def _blocked_state(*, stall: int, code: str = CODE_FLAT_PACKAGE, previous_code: str | None = None, **extra) -> dict:
    """构造"沙箱被预检拦下"的状态。

    ``code`` 是**本轮**预检报出的码（写在 ``sandbox_meta`` 里），
    ``previous_code`` 是**上一轮**记在状态顶层的历史码。两者分开传，
    才能构造"换了错误码"这类场景——合并成一个参数的话，
    ``_preflight_stall_update`` 永远看到同一个码，判定就恒为"原地空转"。
    """
    history = code if previous_code is None else previous_code
    return _state(
        sandbox_meta={
            "ok": False,
            "skipped": True,
            "files": [],
            "collected_files": [],
            "preflight_code": code,
            "preflight_summary": "结构预检未通过：[flat_package] pkg/ 会被压平；建议：去掉 pkg/ 前缀",
        },
        preflight_code=history,
        preflight_stall=stall,
        **extra,
    )


def test_first_preflight_hit_overrides_model_pass_verdict():
    """模型自评 PASS 也压不住结构预检：本轮必须改判 FAIL 并给结构修法。"""
    models = FakeModels(gpt={RevisedPlan: [RevisedPlan(feedback="我觉得没问题", patches=[], acceptance=["x"])]})
    node = make_gpt_refine_node(models.gpt, preflight_stall_limit=2)

    out = node(_blocked_state(stall=0))

    assert models.gpt.call_count == 1, "未达阈值时仍要跑一次模型复核"
    revised = out["revised_plan"]
    assert revised.status == "FAIL"
    assert revised.route_to == "DEEPSEEK"
    assert revised.error_type == "EXECUTION_ERROR"
    assert revised.patches and revised.patches[0].target == "package-layout"
    assert CODE_FLAT_PACKAGE in revised.feedback
    assert "结构预检" in revised.reason
    # 记下本轮结论，供下一轮判断"是不是同一个缺陷又转了一圈"
    assert out["preflight_code"] == CODE_FLAT_PACKAGE
    assert out["preflight_stall"] == 1


def test_repeated_same_code_stops_calling_the_model():
    """同一错误码到阈值：直接交人工，一次模型调用都不许发。"""
    models = FakeModels(gpt={})  # 空队列：真被调用就会抛 AssertionError
    node = make_gpt_refine_node(models.gpt, preflight_stall_limit=2)

    out = node(_blocked_state(stall=1))  # previous_stall=1 → 本轮 2 → 达到阈值

    assert models.gpt.call_count == 0, "结构缺陷判定明确时不该再问模型"
    revised = out["revised_plan"]
    assert revised.status == "FAIL"
    assert revised.route_to == "HUMAN"
    assert revised.error_type == "AMBIGUOUS_INPUT"
    assert "需要人工确认" in revised.actionable_feedback
    assert out["preflight_stall"] == 2


def test_exhausted_path_does_not_touch_execution_error_counter():
    """结构问题不是"执行层连续失败"：升级路径不能被它污染。"""
    models = FakeModels(gpt={})
    node = make_gpt_refine_node(models.gpt, preflight_stall_limit=2)
    out = node(_blocked_state(stall=1, consecutive_execution_errors=2))
    assert out["consecutive_execution_errors"] == 2


def test_changed_error_code_gets_another_chance():
    """换了错误码说明产物的结构真的动过，重新给一轮修正机会。"""
    models = FakeModels(gpt={RevisedPlan: [RevisedPlan(feedback="", patches=[], acceptance=["x"])]})
    node = make_gpt_refine_node(models.gpt, preflight_stall_limit=2)

    out = node(_blocked_state(stall=3, code=CODE_MISSING_MODULE, previous_code=CODE_FLAT_PACKAGE))

    assert models.gpt.call_count == 1
    assert out["preflight_stall"] == 1
    assert out["revised_plan"].route_to == "DEEPSEEK"
    assert out["preflight_code"] == CODE_MISSING_MODULE


def test_preflight_pass_keeps_model_verdict_and_clears_stall():
    """预检通过时不许改判，且停滞计数清零。"""
    models = FakeModels(
        gpt={RevisedPlan: [RevisedPlan(feedback="达标", patches=[], acceptance=["x"], status="PASS", route_to="NONE")]}
    )
    node = make_gpt_refine_node(models.gpt, preflight_stall_limit=2)

    out = node(_state(sandbox_meta={"ok": True, "files": ["calc.py"], "preflight_code": ""}))

    assert out["revised_plan"].status == "PASS"
    assert out["preflight_code"] == ""
    assert out["preflight_stall"] == 0


def test_two_rounds_of_same_structure_defect_escalate_without_spinning():
    """端到端："同一结构缺陷"最多空转 1 轮，第 2 轮必须交人工。

    这正是改造前的问题现场：``gpt_refine`` → ``deepseek_fix`` 反复原地打转，
    每一轮都发一次模型调用却没有任何新产出。
    """
    models = FakeModels(gpt={RevisedPlan: [RevisedPlan(feedback="我改了 import", patches=[], acceptance=["x"])]})
    node = make_gpt_refine_node(models.gpt, preflight_stall_limit=2)

    first = node(_blocked_state(stall=0))
    assert first["revised_plan"].route_to == "DEEPSEEK"
    assert models.gpt.call_count == 1

    # 第二轮：执行层"改过了"，沙箱复跑仍是同一个错误码
    second_state = _blocked_state(stall=first["preflight_stall"])
    second = node(second_state)

    assert models.gpt.call_count == 1, "第二轮不该再有模型调用"
    assert second["revised_plan"].route_to == "HUMAN"
    assert second["revised_plan"].error_type == "AMBIGUOUS_INPUT"


def test_review_dataclass_is_unaffected_by_preflight_fields():
    """预检只加状态键，不动 Review 契约（序列化白名单保持不变）。"""
    review = Review(approved=False, revision_scope="partial", issues=[], summary="审核")
    assert review.has_blocker is False
    assert set(review.model_dump()) == {"approved", "revision_scope", "issues", "summary"}


def test_patch_target_used_for_structure_is_not_one_of_the_plan_steps():
    """结构补丁的 target 用固定标识，不冒充原计划的步骤 id。"""
    models = FakeModels(gpt={})
    node = make_gpt_refine_node(models.gpt, preflight_stall_limit=2)
    out = node(_blocked_state(stall=1))
    patches: list[Patch] = out["revised_plan"].patches
    assert [p.target for p in patches] == ["package-layout"]
