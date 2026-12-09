"""独立标签行 + 围栏代码块：路径继承与状态机隔离。

这个文件锁住 ``extract_blocks`` 的一条真实缺陷：模型写

    configs/pipeline_config.json:
    ```json
    {"stage": "build"}
    ```

这种"标签行在前、围栏在后"的形态时，围栏分支只取围栏本体，**围栏外那行标签被
整行丢掉**，数据文件于是退化成 ``module_1.json``——内容对、名字对不上，下游按
路径读配置的测试全部失败。

同时锁住"别把这件事做过火"的另一半：说明性冒号句（``注意以下事项：``）不能被
当成路径，一个标签最多只能被紧邻的下一个围栏消费一次，中间隔了普通文本就不再
继承，越界的标签必须报错而不是静默改写。

七个场景与 m10656 的验收清单一一对应，见各用例名的 ``case N`` 标记。
"""

import json

import pytest

import artifact_files
from artifact_files import (
    LAYOUT_FLAT,
    LAYOUT_PACKAGE_TREE,
    ArtifactError,
    extract_blocks,
    hint_name,
    plan_files,
)
from sandbox import Sandbox

F = "```"
T = "~~~"


def _paths(blocks):
    return [hint_name(code) for _lang, code in blocks]


def _bodies(blocks):
    return [code for _lang, code in blocks]


# ------------------------------------------------------------ case 1：正常继承


def test_label_line_feeds_json_fence():
    """case 1：``configs/pipeline_config.json:`` + json 围栏，路径要继承下来。"""
    text = f"""configs/pipeline_config.json:
{F}json
{{"stage": "build"}}
{F}
"""
    blocks = extract_blocks(text)
    assert len(blocks) == 1
    lang, code = blocks[0]
    assert lang == "json"
    assert _paths(blocks) == ["configs/pipeline_config.json"]
    # 继承来的路径以块内声明形式存在（与文件名标签行那条入口同一套约定），
    # 由下游 plan_files 在非 Python 文件上摘掉——见下一个用例
    assert code.splitlines()[0] == "# path: configs/pipeline_config.json"


def test_labeled_json_does_not_degrade_to_module_n():
    """case 1：不退化成 ``module_1.json``——这是缺陷的原始症状。"""
    text = f"""configs/pipeline_config.json:
{F}json
{{"stage": "build"}}
{F}
"""
    files = plan_files(text, allow_non_python=True, layout=LAYOUT_PACKAGE_TREE)
    assert list(files) == ["configs/pipeline_config.json"]
    assert not [name for name in files if name.startswith("module_")]
    # 布局契约照旧：package_tree 保层级
    assert files["configs/pipeline_config.json"].strip() == '{"stage": "build"}'


def test_labeled_json_survives_sandbox_round_trip(tree_sandbox):
    """case 1（端到端）：真的落盘，且内容是合法 JSON。"""
    text = f"""tools/helper.py:
{F}python
def add(a, b):
    return a + b
{F}
tests/test_helper.py:
{F}python
from tools.helper import add


def test_add():
    assert add(1, 2) == 3
{F}
configs/pipeline_config.json:
{F}json
{{"stage": "build"}}
{F}
"""
    result = tree_sandbox.run(text, thread_id="label-json", round_index=0)
    workdir = tree_sandbox.workdir_for(thread_id="label-json", round_index=0)
    payload = workdir / "configs" / "pipeline_config.json"
    assert payload.is_file(), result.output
    assert json.loads(payload.read_text(encoding="utf-8")) == {"stage": "build"}
    assert "1 passed" in result.stdout
    assert not list(workdir.glob("module_*"))


@pytest.fixture
def tree_sandbox(tmp_path) -> Sandbox:
    return Sandbox(base_dir=tmp_path / "sbx", timeout_seconds=90, layout=LAYOUT_PACKAGE_TREE)


# --------------------------------------------- case 2：包裹符与全/半角冒号


@pytest.mark.parametrize(
    "label",
    [
        "`src/pkg/helper.py`:",
        '"src/pkg/helper.py":',
        "src/pkg/helper.py：",
        "  src/pkg/helper.py  :  ",
        "src/pkg/helper.py:",
    ],
)
def test_label_wrappers_and_both_colons(label):
    """case 2：反引号/引号包裹、全角与半角冒号、多余空白都要认。"""
    text = f"""{label}
{F}python
def helper():
    return 1
{F}
"""
    blocks = extract_blocks(text)
    assert _paths(blocks) == ["src/pkg/helper.py"]


def test_dotfile_label_is_recognised_then_rejected_by_landing_rules():
    """点开头文件（``.env``）：能被认成路径，但落盘白名单不收它。

    ``Path('.env').suffix`` 是空串，所以末尾那道"无目录时必须有扩展名"的检查
    必须再按整名比一次白名单，否则 ``.env:`` 会被当成"不是标签"静默跳过、内容
    改叫 ``module_1.sh`` 落盘。认出来之后交给 ``safe_relative_path``：
    ``_SAFE_NAME_RE`` 要求首字符是字母/数字/下划线，点开头的名字被明确拒绝——
    报错比静默改名诚实。
    """
    text = f""".env:
{F}bash
A=1
{F}
"""
    assert artifact_files._path_label(".env:") == ".env"
    with pytest.raises(ArtifactError) as excinfo:
        extract_blocks(text)
    assert "非法字符" in str(excinfo.value)


def test_label_tilde_fence_also_inherits():
    """``~~~`` 围栏与 ``` 等价（同一套状态机）。"""
    text = f"""configs/a.yaml:
{T}yaml
stage: build
{T}
"""
    blocks = extract_blocks(text)
    assert blocks[0][0] == "yaml"
    assert _paths(blocks) == ["configs/a.yaml"]


# ------------------------------------------------- case 3：围栏内声明优先


def test_inner_path_decl_overrides_label_and_consumes_it():
    """case 3：围栏内 ``# path:`` 覆盖标签行，且标签已被消费。"""
    text = f"""a/wrong.py:
{F}python
# path: b/right.py
x = 1
{F}
"""
    blocks = extract_blocks(text)
    assert len(blocks) == 1
    assert _paths(blocks) == ["b/right.py"]
    # 标签没有被"叠"进块首：块内只有模型自己写的那一行声明
    assert _bodies(blocks)[0].count("# path:") == 1


def test_labels_only_consumed_once():
    """case 3 的反向确认：同一个标签不会同时喂给下一个围栏。"""
    text = f"""a/wrong.py:
{F}python
# path: b/right.py
x = 1
{F}
{F}python
y = 2
{F}
"""
    blocks = extract_blocks(text)
    assert _paths(blocks) == ["b/right.py", ""]


# ----------------------------------------------------- case 4：单次消费


def test_label_consumed_by_one_fence_only():
    """case 4：围栏 1 继承标签，紧跟着的围栏 2 不误继承。"""
    text = f"""configs/a.json:
{F}json
{{"a": 1}}
{F}
{F}python
x = 1
{F}
"""
    blocks = extract_blocks(text)
    assert len(blocks) == 2
    assert _paths(blocks) == ["configs/a.json", ""]
    assert "path:" not in _bodies(blocks)[1]


def test_second_label_applies_to_second_fence():
    """两个标签各喂各的围栏：隔离不是"只认第一个"。"""
    text = f"""configs/a.json:
{F}json
{{"a": 1}}
{F}
configs/b.json:
{F}json
{{"b": 2}}
{F}
"""
    assert _paths(extract_blocks(text)) == ["configs/a.json", "configs/b.json"]


# ------------------------------------------- case 5：中间文本打断继承


def test_plain_text_between_label_and_fence_blocks_inheritance():
    """case 5：标签与围栏之间夹了普通说明文本，不得跨段继承。"""
    text = f"""configs/a.json:
下面这段是流水线配置，请按需修改。
{F}json
{{"a": 1}}
{F}
"""
    blocks = extract_blocks(text)
    assert _paths(blocks) == [""]
    files = plan_files(text, allow_non_python=True, layout=LAYOUT_PACKAGE_TREE)
    assert "configs/a.json" not in files
    assert list(files) == ["module_1.json"]


def test_one_blank_line_still_counts_as_adjacent():
    """允许 1 个纯空行（markdown 常见写法），两个就属于上一段了。"""
    one = f"""configs/a.json:

{F}json
{{"a": 1}}
{F}
"""
    two = f"""configs/a.json:


{F}json
{{"a": 1}}
{F}
"""
    assert _paths(extract_blocks(one)) == ["configs/a.json"]
    assert _paths(extract_blocks(two)) == [""]


# ------------------------------------------------- case 6：非法标签拦截


@pytest.mark.parametrize(
    "label",
    [
        "../../outside.json",
        "/etc/passwd",
        "C:/Windows/evil.py",
        "a/../../outside.json",
    ],
)
def test_illegal_label_path_is_rejected(label):
    """case 6：越界标签必须报错——不能静默改写成合法文件名落盘。"""
    text = f"""{label}:
{F}json
{{"a": 1}}
{F}
"""
    with pytest.raises(ArtifactError):
        extract_blocks(text)


@pytest.mark.parametrize("label", ["../../outside.json", "/etc/passwd"])
def test_illegal_label_writes_nothing(tmp_path, label):
    """case 6：拒绝发生在写盘之前，沙箱里不留任何文件。

    沙箱把 ``ArtifactError`` 收敛成 ``ok=False, skipped=True`` 的结果（节点不该
    因为产物不合规而崩），所以这里断言的是"没写成"，而不是"抛了异常"。
    """
    box = Sandbox(base_dir=tmp_path / "sbx", timeout_seconds=30, layout=LAYOUT_PACKAGE_TREE)
    text = f"""{label}:
{F}json
{{"a": 1}}
{F}
"""
    result = box.run(text, thread_id="evil", round_index=0)
    assert result.ok is False
    assert result.skipped is True
    assert "路径" in result.summary or "ArtifactError" in result.summary
    workdir = box.workdir_for(thread_id="evil", round_index=0)
    assert not list(workdir.rglob("*")) if workdir.exists() else True
    # 而且确实没写到沙箱外面
    assert not (tmp_path / "outside.json").exists()


# --------------------------------------- case 7：自然语言冒号句不误判


@pytest.mark.parametrize(
    "sentence",
    [
        "注意以下事项：",
        "说明：如下：",
        "实现思路:",
        "具体要求：请保证幂等",
        "LeaseState.RESERVED:",
    ],
)
def test_natural_language_colon_line_is_not_a_path(sentence):
    """case 7：说明性冒号句、枚举成员都不能被认成文件路径。"""
    text = f"""{sentence}
{F}python
x = 1
{F}
"""
    blocks = extract_blocks(text)
    assert _paths(blocks) == [""]
    assert "path:" not in _bodies(blocks)[0]


def test_unrecognised_label_falls_back_to_default_naming():
    """case 7：不认标签时仍走原有默认命名，产物不会因为多一行文字而丢块。"""
    text = f"""注意以下事项：
{F}python
def solve():
    return 42
{F}
"""
    files = plan_files(text)
    assert list(files) == ["solution.py"]
    assert files["solution.py"].startswith("def solve():")


# ------------------------------------------------------- 与布局/预检的协同


def test_label_path_respects_flat_layout():
    """flat 模式照旧压平：继承来的层级不能绕过布局契约。"""
    text = f"""configs/pipeline_config.json:
{F}json
{{"a": 1}}
{F}
"""
    files = plan_files(text, allow_non_python=True, layout=LAYOUT_FLAT)
    assert list(files) == ["pipeline_config.json"]


def test_label_path_seen_by_preflight():
    """预检与落盘看同一批文件：继承来的数据文件必须出现在两侧。"""
    from preflight import CODE_OK, run_preflight

    text = f"""configs/pipeline_config.json:
{F}json
{{"stage": "build"}}
{F}
{F}python
x = 1
{F}
"""
    files = plan_files(text, allow_non_python=True, layout=LAYOUT_PACKAGE_TREE)
    verdict = run_preflight(text, expected_files=files, layout=LAYOUT_PACKAGE_TREE)
    assert verdict.code == CODE_OK
    assert "configs/pipeline_config.json" in verdict.files


def test_helper_symbols_are_private_but_importable():
    """``_path_label`` / ``_label_before`` 不进 ``__all__``，但是模块内单点。"""
    assert "_path_label" not in artifact_files.__all__
    assert "_label_before" not in artifact_files.__all__
    assert artifact_files._path_label("a/b.py:") == "a/b.py"
