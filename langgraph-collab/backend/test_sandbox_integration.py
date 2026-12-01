"""节点级集成：沙箱回填如何改变收敛判断。

这里驱动真实节点函数（也跑一遍真实图），用一个"故意写错"的产物，
验证三件事：
1. 执行阶段把**真实** pytest 输出写进 ``ExecutionReport.logs``；
2. 模型自报"我修好了"但复跑仍失败时，收敛判断依据的是沙箱结果；
3. 复跑通过后 ``verification_passed=True`` 且 ``remaining_errors`` 被清空。

这不是"给模块写个单测"——整套架构的前提就是"模型自报不算数"，
所以必须用真执行来证明这条链是通的。
"""

import pytest

from graph import (
    CollaborationState,
    make_deepseek_execute_node,
    make_deepseek_fix_node,
    make_gpt_refine_node,
    make_route_after_refine,
    _get_current_errors,
)
from sandbox import Sandbox
from schemas import ExecutionReport, FixReport, Patch, Plan, PlanStep, RevisedPlan

BROKEN = """```python
# path: calc.py
def add(a, b):
    return a - b
```
```python
# path: test_calc.py
from calc import add


def test_add():
    assert add(1, 2) == 3
```"""

FIXED = """```python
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

PLAN = Plan(
    version=1,
    goal="实现加法",
    approach="直接相加",
    steps=[PlanStep(step_id="S1", step="写 calc.py", detail="add 函数")],
    acceptance=["add(1,2)==3"],
    risks=[],
)


@pytest.fixture
def box(tmp_path) -> Sandbox:
    return Sandbox(base_dir=tmp_path / "sbx", timeout_seconds=60)


class Scripted:
    """只实现 ``invoke`` 的最小模型桩，按调用顺序吐脚本。"""

    def __init__(self, *payloads):
        self._payloads = list(payloads)
        self.calls = 0

    def invoke(self, messages, config=None, **_kwargs):
        from langchain_core.messages import AIMessage

        self.calls += 1
        if not self._payloads:
            raise AssertionError("脚本已耗尽")
        item = self._payloads.pop(0)
        if isinstance(item, str):
            return AIMessage(content=item)
        return AIMessage(content=item.model_dump_json())


def _state(**extra) -> CollaborationState:
    base: CollaborationState = {
        "messages": [],
        "plan": PLAN,
        "plan_iterations": 1,
        "iterations": 0,
        "extra_retries": 0,
    }
    base.update(extra)
    return base


# ---------------------------------------------------------------- 执行阶段回填


def test_execute_node_writes_real_pytest_output_into_logs(box):
    """模型给的 logs 是文字描述，必须被真实 pytest 输出覆盖。"""
    model = Scripted(ExecutionReport(artifact=BROKEN, logs="我猜应该能过", errors=""))
    node = make_deepseek_execute_node(model, sandbox=box)
    out = node(_state(), config={"configurable": {"thread_id": "it-exec-1"}})

    execution = out["execution"]
    assert execution.artifact == BROKEN  # 产物原文不动
    assert "我猜应该能过" not in execution.logs
    assert "1 failed" in execution.logs
    assert "test_calc.py" in execution.errors
    assert "pytest 失败" in execution.errors


def test_execute_node_clears_errors_on_real_pass(box):
    model = Scripted(ExecutionReport(artifact=FIXED, logs="", errors="我担心的报错"))
    node = make_deepseek_execute_node(model, sandbox=box)
    out = node(_state(), config={"configurable": {"thread_id": "it-exec-2"}})

    assert out["execution"].errors == ""
    assert "1 passed" in out["execution"].logs


def test_execute_node_without_sandbox_keeps_model_self_report(box):
    """不配沙箱时保持老行为，便于无执行环境的部署与既有测试。"""
    model = Scripted(ExecutionReport(artifact=BROKEN, logs="自报日志", errors="自报错误"))
    node = make_deepseek_execute_node(model, sandbox=None)
    out = node(_state())

    assert out["execution"].logs == "自报日志"
    assert out["execution"].errors == "自报错误"


# ---------------------------------------------------------------- 修复阶段回填


def test_fix_node_overrides_optimistic_model_claim(box):
    """模型说"修好了/verification_passed=True"，但复跑失败 → 必须翻成 False。"""
    optimistic = FixReport(
        final_artifact=BROKEN,
        changelog="我把减号改成加号了",
        remaining_errors="",
        verification_passed=True,
    )
    model = Scripted(optimistic)
    node = make_deepseek_fix_node(model, sandbox=box)
    prior = ExecutionReport(artifact=BROKEN, logs="EXEC_RAW_LOG", errors="pytest 失败")

    out = node(
        _state(
            execution=prior,
            revised_plan=RevisedPlan(
                feedback="修 add", patches=[Patch(target="calc.py", action="改成相加")], acceptance=["x"]
            ),
        ),
        config={"configurable": {"thread_id": "it-fix-1"}},
    )

    fix = out["fix"]
    assert fix.verification_passed is False
    assert "pytest 失败" in fix.remaining_errors
    assert fix.changelog == "我把减号改成加号了"  # 变更说明仍是模型的
    assert "1 failed" in fix.verification_logs

    # 执行期原始日志口径不许被复跑输出覆盖
    assert out["execution"].logs == "EXEC_RAW_LOG"
    assert out["execution"].errors == fix.remaining_errors


def test_fix_node_marks_verified_after_real_pass(box):
    """修复后复跑通过 → verification_passed=True 且报错清空，收敛条件成立。"""
    model = Scripted(
        FixReport(
            final_artifact=FIXED,
            changelog="修正符号",
            remaining_errors="模型以为还有错",
            verification_passed=False,
        )
    )
    node = make_deepseek_fix_node(model, sandbox=box)
    prior = ExecutionReport(artifact=BROKEN, logs="RAW", errors="pytest 失败（1 failed）")

    out = node(
        _state(execution=prior, revised_plan=RevisedPlan(feedback="f", patches=[], acceptance=["x"])),
        config={"configurable": {"thread_id": "it-fix-2"}},
    )

    assert out["fix"].verification_passed is True
    assert out["fix"].remaining_errors == ""
    assert out["execution"].errors == ""
    assert "1 passed" in out["fix"].verification_logs


# ------------------------------------------------------------ 修复后的状态清理


def test_fix_node_clears_done_patches_after_real_pass(box):
    """修复干净后必须清空已完成的 patches，否则收敛条件永远不成立。

    ``route_after_refine`` 的收敛条件是"patches 为空且无客观报错"。修复成功了
    patches 还留着，下一轮就会把同一批补丁再执行一遍——纯空转。
    """
    model = Scripted(
        FixReport(final_artifact=FIXED, changelog="修正符号", remaining_errors="", verification_passed=True)
    )
    node = make_deepseek_fix_node(model, sandbox=box)
    pending = RevisedPlan(
        feedback="修 add",
        patches=[Patch(target="calc.py", action="改成相加")],
        acceptance=["x"],
        status="FAIL",
        route_to="DEEPSEEK",
        error_type="EXECUTION_ERROR",
        reason="实现写错",
        actionable_feedback="把减号改成加号",
    )

    out = node(
        _state(
            execution=ExecutionReport(artifact=BROKEN, logs="RAW", errors="pytest 失败（1 failed）"),
            revised_plan=pending,
        ),
        config={"configurable": {"thread_id": "it-clean-1"}},
    )

    assert out["has_runtime_error"] is False
    assert out["revised_plan"].patches == []
    # 只清补丁，归因结论原样保留，断点载荷与日志还能看到"这一轮为什么修"
    assert out["revised_plan"].error_type == "EXECUTION_ERROR"
    assert out["revised_plan"].actionable_feedback == "把减号改成加号"

    # 收敛前提"patches 为空且无客观报错"到这里第一次同时成立。
    # 注意路由不会在修复节点之后立刻被问一次——deepseek_fix 的出口固定是
    # gpt_refine，由下一轮复核把 status 判成 PASS 才收尾。这里用同一份状态
    # 模拟那次复核已经判 PASS，验证清空补丁确实让流程可以收敛。
    merged = {**_state(), **out}
    assert _get_current_errors(merged) == ""
    reviewed = dict(merged)
    reviewed["revised_plan"] = merged["revised_plan"].model_copy(
        update={"status": "PASS", "route_to": "NONE", "error_type": "NONE"}
    )
    assert make_route_after_refine(3)(reviewed) == "done"


def test_fix_node_keeps_patches_when_errors_remain(box):
    """还有残余报错时不许清 patch：补丁仍是没做完的任务。"""
    model = Scripted(
        FixReport(final_artifact=BROKEN, changelog="还没修好", remaining_errors="", verification_passed=True)
    )
    node = make_deepseek_fix_node(model, sandbox=box)
    pending = RevisedPlan(
        feedback="修 add",
        patches=[Patch(target="calc.py", action="改成相加")],
        acceptance=["x"],
    )

    out = node(
        _state(
            execution=ExecutionReport(artifact=BROKEN, logs="RAW", errors="pytest 失败"),
            revised_plan=pending,
        ),
        config={"configurable": {"thread_id": "it-clean-2"}},
    )

    assert out["has_runtime_error"] is True
    # 没修干净时节点不碰 revised_plan，补丁原样留在状态里等着继续做
    assert "revised_plan" not in out
    assert make_route_after_refine(3)({**_state(), **out, "revised_plan": pending}) == "fix"


# ---------------------------------------------------------------- 收敛联动


def test_convergence_uses_sandbox_verdict_not_model_claim(box):
    """走完整条"执行失败 → 修复仍失败 → 路由不得放行"的判断链。"""
    execute = make_deepseek_execute_node(
        Scripted(ExecutionReport(artifact=BROKEN, logs="", errors="")), sandbox=box
    )
    exec_out = execute(_state(), config={"configurable": {"thread_id": "it-conv-1"}})

    fix = make_deepseek_fix_node(
        Scripted(FixReport(final_artifact=BROKEN, changelog="", remaining_errors="", verification_passed=True)),
        sandbox=box,
    )
    fix_out = fix(
        _state(
            execution=exec_out["execution"],
            revised_plan=RevisedPlan(feedback="f", patches=[], acceptance=["x"]),
            iterations=1,
        ),
        config={"configurable": {"thread_id": "it-conv-1"}},
    )

    merged = {**_state(), **exec_out, **fix_out}
    # 模型声称验收通过，但沙箱说还错着 → 必须有报错，路由不能判 done
    assert _get_current_errors(merged) != ""
    assert make_route_after_refine(3)(merged) == "fix"


def test_convergence_reaches_done_after_real_pass(box):
    execute = make_deepseek_execute_node(
        Scripted(ExecutionReport(artifact=FIXED, logs="", errors="")), sandbox=box
    )
    exec_out = execute(_state(), config={"configurable": {"thread_id": "it-conv-2"}})

    refine = make_gpt_refine_node(Scripted(RevisedPlan(feedback="达标", patches=[], acceptance=["x"])))
    refine_out = refine({**_state(), **exec_out})
    merged = {**_state(), **exec_out, **refine_out}

    assert _get_current_errors(merged) == ""
    assert make_route_after_refine(3)(merged) == "done"


# ---------------------------------------------------------------- 真实图


def test_full_graph_runs_sandbox_and_converges(tmp_path):
    """整图跑一遍：假模型全绿，沙箱真执行，末态应带真实测试日志。"""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    from fakes import FakeModels
    from graph import build_graph
    from schemas import Review

    models = FakeModels(
        gemini=[PLAN],
        gpt={
            Review: [Review(approved=True, revision_scope="none", issues=[], summary="可以")],
            RevisedPlan: [RevisedPlan(feedback="达标", patches=[], acceptance=["x"])],
        },
        deepseek={ExecutionReport: [ExecutionReport(artifact=FIXED, logs="模型自报", errors="")]},
    )
    box = Sandbox(base_dir=tmp_path / "sbx", timeout_seconds=60)
    graph = build_graph(models.gemini, models.gpt, models.deepseek, cfg={}, sandbox=box)
    compiled = graph.compile(checkpointer=InMemorySaver())

    compiled.invoke(
        {"messages": [("user", "实现加法")]},
        config={"configurable": {"thread_id": "it-graph-1"}},
    )
    state = compiled.get_state({"configurable": {"thread_id": "it-graph-1"}}).values

    # 停在人工审批断点，尚未执行
    assert state["plan"].goal == "实现加法"
    assert "execution" not in state

    compiled.invoke(Command(resume={"action": "approve"}), config={"configurable": {"thread_id": "it-graph-1"}})
    state = compiled.get_state({"configurable": {"thread_id": "it-graph-1"}}).values

    execution = state["execution"]
    assert execution.artifact == FIXED
    assert "模型自报" not in execution.logs
    assert "1 passed" in execution.logs
    assert execution.errors == ""
