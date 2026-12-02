"""D1/D2/D3 回归：沙箱残留清理、需求摘要注入、验收文件硬校验。

这三条都来自同一轮实测（thread ``attr-e2e-20261128-003``）暴露出的问题：
沙箱 round 目录被跨方案版本复用，上一版的 ``test_acceptance.py`` 混进新版
执行并跑绿；执行/复核/修复三个节点的提示词里根本没有原始需求，模型只能凭
计划里一句"把验收代码原样写入"去猜；于是一路判 PASS 的其实是旧文件。

所以这里不测"函数返回了什么类型"，而是钉住那三件必须成立的事：
1. 同一 round 目录复跑时，上一轮的文件不能留到这一轮；
2. 首轮需求摘要要带着内联验收契约进到下游三处提示词里；
3. 需求指定了验收文件而它本轮没被收集时，代码要直接改判 FAIL。
"""

import pytest
from langchain_core.messages import AIMessage

import graph as graph_module
from fakes import FakeModels
from graph import (
    _acceptance_gate,
    _acceptance_name,
    _expected_acceptance_files,
    _requirement_brief,
    _requirement_text,
    _sandbox_meta,
    build_graph,
    make_deepseek_execute_node,
    make_deepseek_fix_node,
    make_gpt_refine_node,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from sandbox import Sandbox
from schemas import ExecutionReport, FixReport, Patch, Plan, PlanStep, RevisedPlan, Review

ACCEPTANCE_FILE = "test_acceptance.py"

ACCEPTANCE_CODE = """```python
# path: test_acceptance.py
from ttl_cache import TTLCache


def test_expired_boundary_is_inclusive():
    now = [0.0]
    cache = TTLCache(capacity=2, clock=lambda: now[0])
    cache.set("a", 1, ttl=1)
    now[0] = 1.0
    assert cache.get("a") is None
```"""

REQUIREMENT = f"""请实现一个 TTL 键值缓存 ttl_cache.py。

接口：TTLCache(capacity, clock=None)，支持 set/get/delete/stats。
过期判定统一为 now >= expires_at。

【验收测试（必须原样落盘，不许改写成等价测试）】
{ACCEPTANCE_CODE}
"""


def _plan(version: int = 1) -> Plan:
    return Plan(
        version=version,
        goal="实现 TTL 缓存",
        approach="dict + 过期时间戳",
        steps=[PlanStep(step_id="S1", step="写 ttl_cache.py", detail="实现四个方法")],
        acceptance=["过期边界含等于"],
        risks=[],
    )


class Scripted:
    """只实现 ``invoke`` 的最小模型桩。"""

    def __init__(self, *payloads):
        self._payloads = list(payloads)
        self.prompts: list[str] = []

    def invoke(self, messages, config=None, **_kwargs):
        self.prompts.append(messages[-1].content)
        if not self._payloads:
            raise AssertionError("脚本已耗尽")
        item = self._payloads.pop(0)
        if isinstance(item, str):
            return AIMessage(content=item)
        return AIMessage(content=item.model_dump_json())


def _state(**extra):
    base = {
        "messages": [AIMessage(content=REQUIREMENT)],
        "plan": _plan(),
        "plan_iterations": 1,
        "iterations": 0,
        "extra_retries": 0,
    }
    base.update(extra)
    return base


# ------------------------------------------------------- 需求摘要（D2）


def test_brief_keeps_inline_acceptance_code_when_over_budget():
    """超长需求被裁剪时，验收测试代码块必须原样留下。"""
    long_req = REQUIREMENT + ("\n" + "填充说明" * 3000)
    brief = _requirement_brief(long_req, 1200)

    assert len(brief) < len(long_req)
    assert "def test_expired_boundary_is_inclusive" in brief
    assert "# path: test_acceptance.py" in brief
    # 正文接口约定不能被代码块挤掉
    assert "now >= expires_at" in brief


def test_brief_is_noop_when_within_budget():
    assert _requirement_brief(REQUIREMENT, 100000) == REQUIREMENT.strip()


def test_brief_handles_empty_and_zero_limit():
    assert _requirement_brief("", 100) == ""
    # limit<=0 视为不限长度，不是"裁到空"
    assert _requirement_brief("abc", 0) == "abc"


def test_requirement_text_prefers_state_brief():
    """状态里已有摘要时不再从消息重裁（否则代码一轮比一轮短）。"""
    state = _state(requirement_brief="已裁剪的摘要")
    assert _requirement_text(state) == "已裁剪的摘要"


def test_requirement_text_falls_back_to_messages():
    assert _requirement_text(_state()) == REQUIREMENT.strip()


def test_requirement_text_empty_without_messages():
    assert _requirement_text({"messages": []}) == ""


def test_execute_prompt_carries_requirement_brief():
    brief = _requirement_brief(REQUIREMENT, 4000)
    model = Scripted(ExecutionReport(artifact="a", logs="l", errors=""))
    node = make_deepseek_execute_node(model)
    node(_state(requirement_brief=brief))

    prompt = model.prompts[-1]
    assert "【原始需求与验收契约】" in prompt
    assert "def test_expired_boundary_is_inclusive" in prompt
    assert "now >= expires_at" in prompt


def test_fix_prompt_carries_requirement_brief():
    brief = _requirement_brief(REQUIREMENT, 4000)
    model = Scripted(FixReport(final_artifact="a2", changelog="c", remaining_errors="", verification_passed=True))
    node = make_deepseek_fix_node(model)
    node(
        _state(
            requirement_brief=brief,
            revised_plan=RevisedPlan(
                feedback="f", patches=[Patch(target="S1", action="fix")], acceptance=["x"]
            ),
            execution=ExecutionReport(artifact="a", logs="l", errors="e"),
        )
    )

    prompt = model.prompts[-1]
    assert "【原始需求与验收契约】" in prompt
    assert "def test_expired_boundary_is_inclusive" in prompt


def test_refine_prompt_carries_requirement_brief():
    brief = _requirement_brief(REQUIREMENT, 4000)
    model = Scripted(
        RevisedPlan(
            feedback="ok",
            patches=[],
            acceptance=["x"],
            status="PASS",
            route_to="NONE",
            error_type="NONE",
            reason="全部通过",
        )
    )
    node = make_gpt_refine_node(model)
    node(
        _state(
            requirement_brief=brief,
            execution=ExecutionReport(artifact="a", logs="l", errors=""),
        )
    )

    prompt = model.prompts[-1]
    assert "【原始需求与验收契约】" in prompt
    assert "def test_expired_boundary_is_inclusive" in prompt


def test_prompts_skip_requirement_block_when_absent():
    """没有摘要也不硬塞空块——既有直调节点的用例靠这条保持原样。"""
    model = Scripted(ExecutionReport(artifact="a", logs="l", errors=""))
    node = make_deepseek_execute_node(model)
    node({"messages": [], "plan": _plan()})

    assert "【原始需求与验收契约】" not in model.prompts[-1]


# ------------------------------------------------- 验收文件硬校验（D3）


def test_expected_files_recognises_path_declaration():
    assert _expected_acceptance_files(REQUIREMENT) == [ACCEPTANCE_FILE]


def test_expected_files_ignores_non_test_and_absent_declarations():
    assert _expected_acceptance_files("```python\n# path: ttl_cache.py\nx = 1\n```") == []
    assert _expected_acceptance_files("没有任何文件声明") == []


def test_gate_passes_when_acceptance_file_was_collected():
    state = _state(
        requirement_brief=REQUIREMENT,
        sandbox_meta={
            "ok": True,
            "not_applicable": False,
            "files": ["ttl_cache.py", ACCEPTANCE_FILE],
            "collected_files": [ACCEPTANCE_FILE],
            "collect_error": "",
        },
    )
    assert _acceptance_gate(state) is None


def test_acceptance_name_strips_directory_prefix_and_node_id():
    """``pytest --collect-only`` 给的是相对 rootdir 的路径，要归一成文件名。"""
    assert _acceptance_name(ACCEPTANCE_FILE) == ACCEPTANCE_FILE
    assert (
        _acceptance_name(".sandbox/bench-attr-20261201-01/round-2/test_lease_ledger.py")
        == "test_lease_ledger.py"
    )
    # 节点 id 还带 ``::用例名``
    assert (
        _acceptance_name(".sandbox/t/round-0/test_x.py::test_a") == "test_x.py"
    )
    # Windows 分隔符与空白
    assert _acceptance_name("  .sandbox\\t\\round-0\\test_x.py  ") == "test_x.py"
    assert _acceptance_name("") == ""


def test_gate_passes_when_collected_files_carry_sandbox_round_prefix():
    """实测死锁回归：沙箱 round 目录前缀曾被当成"缺文件"，导致 gate 恒 FAIL。

    thread ``bench-attr-20261201-01`` 上 gate 连判 29 次 FAIL，把三个预算全部
    耗尽也没能收敛——根因就是 ``expected`` 是裸名、``collected`` 带
    ``.sandbox/<thread>/round-N/`` 前缀，直接字符串相等永远不成立。
    """
    state = _state(
        requirement_brief=REQUIREMENT,
        sandbox_meta={
            "ok": True,
            "not_applicable": False,
            "files": ["ttl_cache.py", ACCEPTANCE_FILE],
            "collected_files": [
                f".sandbox/bench-attr-20261201-01/round-2/{ACCEPTANCE_FILE}"
            ],
            "collect_error": "",
        },
    )
    assert _acceptance_gate(state) is None


def test_gate_still_fails_when_only_other_files_carry_the_prefix():
    """归一化不能把"真的缺文件"一起放过。"""
    state = _state(
        requirement_brief=REQUIREMENT,
        sandbox_meta={
            "ok": True,
            "not_applicable": False,
            "files": ["ttl_cache.py", "test_ttl_cache.py"],
            "collected_files": [".sandbox/t/round-0/test_ttl_cache.py"],
            "collect_error": "",
        },
    )
    gate = _acceptance_gate(state)
    assert gate is not None
    assert gate["missing"] == [ACCEPTANCE_FILE]


def test_gate_fails_when_acceptance_file_missing_from_collection():
    state = _state(
        requirement_brief=REQUIREMENT,
        sandbox_meta={
            "ok": True,
            "not_applicable": False,
            "files": ["ttl_cache.py", "test_ttl_cache.py"],
            "collected_files": ["test_ttl_cache.py"],
            "collect_error": "",
        },
    )
    gate = _acceptance_gate(state)
    assert gate is not None
    assert gate["missing"] == [ACCEPTANCE_FILE]
    assert ACCEPTANCE_FILE in gate["reason"]
    assert "原文" in gate["actionable"]


def test_gate_fails_when_sandbox_says_no_codes():
    state = _state(
        requirement_brief=REQUIREMENT,
        sandbox_meta={"ok": True, "not_applicable": True, "files": [], "collected_files": []},
    )
    gate = _acceptance_gate(state)
    assert gate is not None
    assert gate["missing"] == [ACCEPTANCE_FILE]


def test_gate_fails_when_collection_itself_errored():
    """收集阶段报错 = 文件没被成功收集，不能拿写入清单充数。"""
    state = _state(
        requirement_brief=REQUIREMENT,
        sandbox_meta={
            "ok": False,
            "collected_files": [],
            "files": [ACCEPTANCE_FILE],
            "collect_error": "SyntaxError: invalid character",
        },
    )
    gate = _acceptance_gate(state)
    assert gate is not None


def test_gate_is_silent_without_evidence():
    """没有摘要或没有沙箱元数据时不下结论（不能凭空判 FAIL）。"""
    assert _acceptance_gate(_state()) is None
    assert _acceptance_gate({"requirement_brief": REQUIREMENT}) is None


def test_sandbox_meta_keeps_collection_evidence():
    class Fake:
        ok = True
        returncode = 0
        skipped = False
        not_applicable = False
        timed_out = False
        files = ["ttl_cache.py", ACCEPTANCE_FILE]
        cleared = ["stale.py"]
        collected_files = [ACCEPTANCE_FILE]
        collect_error = ""

    meta = _sandbox_meta(Fake())
    assert meta["collected_files"] == [ACCEPTANCE_FILE]
    assert meta["cleared"] == ["stale.py"]
    assert meta["ok"] is True


def test_refine_overrides_model_pass_when_acceptance_file_missing():
    """模型判 PASS、沙箱也绿，但验收文件没被收集 → 代码改判 FAIL/DEEPSEEK。"""
    model = Scripted(
        RevisedPlan(
            feedback="我认为达标",
            patches=[],
            acceptance=["x"],
            status="PASS",
            route_to="NONE",
            error_type="NONE",
            reason="沙箱全绿",
        )
    )
    node = make_gpt_refine_node(model)
    out = node(
        _state(
            requirement_brief=REQUIREMENT,
            execution=ExecutionReport(artifact="a", logs="l", errors=""),
            sandbox_meta={
                "ok": True,
                "not_applicable": False,
                "files": ["ttl_cache.py", "test_ttl_cache.py"],
                "collected_files": ["test_ttl_cache.py"],
                "collect_error": "",
            },
        )
    )

    revised = out["revised_plan"]
    assert revised.status == "FAIL"
    assert revised.error_type == "EXECUTION_ERROR"
    assert revised.route_to == "DEEPSEEK"
    assert ACCEPTANCE_FILE in revised.reason
    # 必须给出可执行的补丁，否则修复节点无事可做
    assert revised.patches and ACCEPTANCE_FILE in revised.patches[0].target
    # feedback 与 reason 必须讲同一件事：只改 reason 会让状态里出现
    # "feedback 说代码有问题、reason 说缺文件"的自相矛盾
    assert ACCEPTANCE_FILE in revised.feedback
    assert "模型自评已被硬校验改判" in revised.feedback
    assert "我认为达标" in revised.feedback
    assert out["consecutive_execution_errors"] == 1
    assert out["plan_origin"] == "attribution"


def test_refine_keeps_model_verdict_when_gate_satisfied():
    model = Scripted(
        RevisedPlan(
            feedback="ok",
            patches=[],
            acceptance=["x"],
            status="PASS",
            route_to="NONE",
            error_type="NONE",
            reason="验收文件已跑过且全绿",
        )
    )
    node = make_gpt_refine_node(model)
    out = node(
        _state(
            requirement_brief=REQUIREMENT,
            execution=ExecutionReport(artifact="a", logs="l", errors=""),
            sandbox_meta={
                "ok": True,
                "not_applicable": False,
                "files": [ACCEPTANCE_FILE],
                "collected_files": [ACCEPTANCE_FILE],
                "collect_error": "",
            },
        )
    )
    assert out["revised_plan"].status == "PASS"


# --------------------------------------------- 沙箱残留清理（D1，端到端）


def test_same_round_dir_does_not_carry_previous_files(tmp_path):
    """复用同一 round 目录时，上一版残留文件不得混进这一轮的收集。"""
    box = Sandbox(base_dir=tmp_path / "sbx", timeout_seconds=60)

    stale = "```python\n# path: test_acceptance.py\ndef test_stale():\n    assert True\n```"
    first = box.run(stale, thread_id="d1", round_index=0)
    assert sorted(first.files) == ["test_acceptance.py"]

    current = "```python\n# path: ttl_cache.py\nVALUE = 1\n```"
    second = box.run(current, thread_id="d1", round_index=0, expected_files=["test_acceptance.py"])

    assert ACCEPTANCE_FILE in second.cleared
    assert sorted(second.files) == ["ttl_cache.py"]
    # 旧文件被清掉后，这一轮不会再收集到它
    assert ACCEPTANCE_FILE not in second.collected_files


def test_execute_records_sandbox_meta_and_cleared_files(tmp_path):
    box = Sandbox(base_dir=tmp_path / "sbx", timeout_seconds=60)
    box.run(
        "```python\n# path: test_acceptance.py\ndef test_stale():\n    assert True\n```",
        thread_id="d1b",
        round_index=0,
    )

    model = Scripted(
        ExecutionReport(
            artifact="```python\n# path: ttl_cache.py\nVALUE = 1\n```",
            logs="",
            errors="",
        )
    )
    node = make_deepseek_execute_node(model, sandbox=box)
    out = node(
        _state(requirement_brief=REQUIREMENT),
        config={"configurable": {"thread_id": "d1b"}},
    )

    meta = out["sandbox_meta"]
    # .pytest_cache 之类的运行残留也会被清掉并计入 cleared，这里只关心验收文件
    assert ACCEPTANCE_FILE in meta["cleared"]
    assert meta["files"] == ["ttl_cache.py"]
    assert ACCEPTANCE_FILE not in meta["collected_files"]


def test_graph_fails_run_when_acceptance_file_never_produced(tmp_path):
    """整图跑一遍：产物从没写过验收文件 → 复核必须判 FAIL 而不是收尾。"""
    box = Sandbox(base_dir=tmp_path / "sbx", timeout_seconds=90)

    models = FakeModels(
        gemini=[_plan()],
        gpt=[
            Review(approved=True, revision_scope="none", issues=[], summary="看着行"),
            RevisedPlan(
                feedback="我认为达标",
                patches=[],
                acceptance=["x"],
                status="PASS",
                route_to="NONE",
                error_type="NONE",
                reason="沙箱全绿",
            ),
        ],
        # 第二轮复核模型仍然判 PASS：真正拦住它的只能是代码里的硬校验
        gpt_defaults={
            RevisedPlan: RevisedPlan(
                feedback="仍然认为达标",
                patches=[],
                acceptance=["x"],
                status="PASS",
                route_to="NONE",
                error_type="NONE",
                reason="沙箱全绿",
            )
        },
        deepseek=[
            ExecutionReport(
                artifact="```python\n# path: ttl_cache.py\nVALUE = 1\n```",
                logs="",
                errors="",
            ),
            FixReport(
                final_artifact="```python\n# path: ttl_cache.py\nVALUE = 1\n```",
                changelog="加了点东西",
                remaining_errors="",
                verification_passed=True,
            ),
        ],
    )
    graph = build_graph(
        *models.as_tuple(),
        checkpointer=InMemorySaver(),
        sandbox=box,
        cfg={"workflow": {"max_iterations": 1}, "prompts": {}},
    )
    cfg = {"configurable": {"thread_id": "d3-graph"}}

    first = graph.invoke({"messages": [AIMessage(content=REQUIREMENT)]}, cfg)
    assert "__interrupt__" in first

    stopped = graph.invoke(Command(resume={"action": "approve"}), cfg)

    # 验收文件缺失，复核改判 FAIL → 不收尾，而是走完修复预算后交人工
    assert stopped["revised_plan"].status == "FAIL"
    assert stopped["revised_plan"].error_type == "EXECUTION_ERROR"
    assert "__interrupt__" in stopped
    # 关键：即使模型自己判 PASS，也绝不能变成"完成"
    assert stopped["revised_plan"].patches or "__interrupt__" in stopped


def test_graph_converges_when_acceptance_file_is_really_collected(tmp_path):
    """整图回归：验收文件真的被收集到（节点 id 带 round 前缀）时必须能收尾。

    这是上面那条用例的对照组，也是实测死锁的直接回归——同一套图、同一份
    需求，产物里写足了 ``test_acceptance.py`` 之后，gate 必须放行、跑完收尾，
    而不是继续判"缺文件"把预算耗光。

    这里刻意在沙箱目录**上方**放一个 ``pytest.ini``：pytest 的 rootdir 会落到
    那个 ini 所在的目录，于是 ``--collect-only`` 给的节点 id 带上
    ``.sandbox/<thread>/round-N/`` 前缀 —— 生产环境正是这个形态（backend 目录
    里有 ``pytest.ini``）。不放 ini 时 node id 是裸名，测不出这个缺陷。
    """
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    box = Sandbox(base_dir=tmp_path / "sbx", timeout_seconds=90)

    artifact = (
        "```python\n# path: ttl_cache.py\n"
        "class TTLCache:\n"
        "    def __init__(self, capacity, clock=None):\n"
        "        self.capacity = capacity\n"
        "```\n"
        "```python\n# path: test_acceptance.py\n"
        "from ttl_cache import TTLCache\n"
        "\n"
        "\n"
        "def test_expired_boundary_is_inclusive():\n"
        "    assert TTLCache(2) is not None\n"
        "```"
    )

    models = FakeModels(
        gemini=[_plan()],
        gpt=[
            Review(approved=True, revision_scope="none", issues=[], summary="看着行"),
            RevisedPlan(
                feedback="沙箱全绿且验收文件在",
                patches=[],
                acceptance=["x"],
                status="PASS",
                route_to="NONE",
                error_type="NONE",
                reason="验收文件已跑过",
            ),
        ],
        deepseek=[
            ExecutionReport(artifact=artifact, logs="", errors=""),
        ],
    )
    graph = build_graph(
        *models.as_tuple(),
        checkpointer=InMemorySaver(),
        sandbox=box,
        cfg={"workflow": {"max_iterations": 1}, "prompts": {}},
    )
    cfg = {"configurable": {"thread_id": "d3-converge"}}

    first = graph.invoke({"messages": [AIMessage(content=REQUIREMENT)]}, cfg)
    assert "__interrupt__" in first

    done = graph.invoke(Command(resume={"action": "approve"}), cfg)

    # 沙箱确实跑了验收测试，且收集到的是带 round 前缀的节点 id
    meta = done["sandbox_meta"]
    assert meta["collected_files"], meta
    assert all(
        name.endswith(ACCEPTANCE_FILE) for name in meta["collected_files"]
    ), meta["collected_files"]
    # 这条断言把"前缀真的存在"钉住，否则本用例会退化成裸名场景、测不出缺陷
    assert any("/" in name for name in meta["collected_files"]), meta["collected_files"]
    # gate 放行 → 模型判 PASS 就是真的收尾，不再有二次中断
    assert done["revised_plan"].status == "PASS"
    assert "__interrupt__" not in done
