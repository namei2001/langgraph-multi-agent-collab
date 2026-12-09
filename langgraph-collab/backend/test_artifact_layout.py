"""落盘模式契约（``flat`` / ``package_tree``）与路径安全校验。

这个文件锁住三件事，对应三类真实事故：

1. **落盘语义**：同一个产物在两种模式下必须落成不同的文件集合。``flat`` 只留
   最后一段（历史口径），``package_tree`` 保留声明层级；
2. **路径安全**：``package_tree`` 不再压平，于是"带目录的名字"第一次真正进到
   ``open()``，必须逐段校验、拒绝绝对路径与 ``..``，否则沙箱边界形同虚设；
3. **同名隔离**：两个子包各有 ``test_x.py`` 时，``flat`` 会把它们撞成一个
   （第二个拿到 ``_dup2``），``package_tree`` 必须让两份都留在各自目录里，
   并且补上 ``__init__.py`` —— 缺了它，pytest 默认的 prepend 导入模式仍会
   ``import file mismatch`` 中断收集。
"""

import sys
from pathlib import Path

import pytest

import artifact_files
from artifact_files import (
    LAYOUT_FLAT,
    LAYOUT_PACKAGE_TREE,
    ArtifactError,
    normalize_layout,
    plan_files,
    safe_relative_path,
)
from preflight import (
    CODE_FLAT_PACKAGE,
    CODE_OK,
    BLOCKING_CODES,
    run_preflight,
)
from sandbox import Sandbox, build_sandbox


# ---------------------------------------------------------------- 产物样本

# 一个真实的三层包：``pkg/`` 下有 ``__init__.py``、``mod.py`` 与 ``sub/inner.py``，
# 测试从包顶层按标准路径 import。
PACKAGE = """```python
# path: shop/__init__.py
from .pricing import total
```
```python
# path: shop/pricing.py
def total(items):
    return sum(items)
```
```python
# path: shop/utils/__init__.py
from .fmt import money
```
```python
# path: shop/utils/fmt.py
def money(value):
    return f"{value:.2f}"
```
```python
# path: tests/test_pricing.py
from shop import total


def test_total():
    assert total([1, 2]) == 3
```
```python
# path: tests/test_fmt.py
from shop.utils import money


def test_money():
    assert money(1.5) == "1.50"
```"""

# 两个子包各有一个 ``test_x.py``：平铺就会互相覆盖/撞名。
TWIN_TESTS = """```python
# path: pkg_a/__init__.py
VALUE = 1
```
```python
# path: pkg_b/__init__.py
VALUE = 2
```
```python
# path: pkg_a/test_x.py
from pkg_a import VALUE


def test_value():
    assert VALUE == 1
```
```python
# path: pkg_b/test_x.py
from pkg_b import VALUE


def test_value():
    assert VALUE == 2
```"""

# 不写 ``__init__.py`` 的版本：用来验证"自动补齐"确实解决了收集中断。
TWIN_IMPLICIT_INIT = """```python
# path: pkg_a/test_x.py
def test_a():
    assert True
```
```python
# path: pkg_b/test_x.py
def test_b():
    assert True
```"""


# ---------------------------------------------------------------- 模式归一


def test_normalize_layout_defaults_to_flat():
    assert normalize_layout(None) == LAYOUT_FLAT
    assert normalize_layout("") == LAYOUT_FLAT
    assert normalize_layout("  ") == LAYOUT_FLAT


def test_normalize_layout_accepts_both_modes_case_insensitively():
    assert normalize_layout("flat") == LAYOUT_FLAT
    assert normalize_layout("PACKAGE_TREE") == LAYOUT_PACKAGE_TREE
    assert normalize_layout(" Package_Tree ") == LAYOUT_PACKAGE_TREE


def test_normalize_layout_rejects_unknown_value():
    """写错的模式不能静默退回 flat：那会让人以为包层级生效了。"""
    with pytest.raises(ArtifactError) as excinfo:
        normalize_layout("package-tree")
    assert "未知的落盘模式" in str(excinfo.value)


# ---------------------------------------------------------------- 落盘语义


def test_flat_mode_flattens_declared_paths():
    files = plan_files(PACKAGE, layout=LAYOUT_FLAT)
    # 目录层级被压掉，同名不同目录会撞成 _dup
    assert "pricing.py" in files
    assert "fmt.py" in files
    assert "shop/pricing.py" not in files


def test_package_tree_mode_keeps_declared_paths():
    files = plan_files(PACKAGE, layout=LAYOUT_PACKAGE_TREE)
    assert "shop/pricing.py" in files
    assert "shop/utils/fmt.py" in files
    assert "tests/test_pricing.py" in files
    # 压平模式下的裸名不该再出现
    assert "pricing.py" not in files


def test_package_tree_mode_fills_missing_init_files():
    files = plan_files(TWIN_IMPLICIT_INIT, layout=LAYOUT_PACKAGE_TREE)
    assert files["pkg_a/__init__.py"] == ""
    assert files["pkg_b/__init__.py"] == ""


def test_package_tree_mode_keeps_model_written_init():
    """模型自己写了 ``__init__.py`` 就以它为准，补空的会盖掉真实导出。"""
    files = plan_files(PACKAGE, layout=LAYOUT_PACKAGE_TREE)
    assert "from .pricing import total" in files["shop/__init__.py"]


def test_default_layout_stays_flat():
    """不传 layout 时的行为必须与改造前完全一致（老调用方不受影响）。"""
    assert plan_files(PACKAGE) == plan_files(PACKAGE, layout=LAYOUT_FLAT)


# ---------------------------------------------------------------- 同名隔离


def test_flat_mode_collides_twin_test_names():
    files = plan_files(TWIN_TESTS, layout=LAYOUT_FLAT)
    names = set(files)
    # 两个 test_x.py 平铺后撞名，第二个被改名——这正是要避免的语义
    assert "test_x.py" in names
    assert "test_x_dup2.py" in names
    # 两个 __init__.py 撞得更狠：被改名的那份不再是 __init__.py，
    # 包身份直接消失，`from pkg_a import VALUE` 在沙箱里必然失败。
    assert "__init__.py" in names
    assert "__init___dup2.py" in names


def test_package_tree_mode_keeps_twin_test_names_apart():
    files = plan_files(TWIN_TESTS, layout=LAYOUT_PACKAGE_TREE)
    assert "pkg_a/test_x.py" in files
    assert "pkg_b/test_x.py" in files
    # 同名文件都保住了，不该出现任何 _dup 改名
    assert not [name for name in files if "_dup" in name]


def test_package_tree_duplicate_inside_same_dir_still_renames():
    """同一目录里真的重名时仍然要改名，不能静默覆盖。"""
    text = (
        "```python\n# path: pkg/a.py\nx = 1\n```\n"
        "```python\n# path: pkg/a.py\ny = 2\n```\n"
    )
    files = plan_files(text, layout=LAYOUT_PACKAGE_TREE)
    assert "pkg/a.py" in files
    assert "pkg/a_dup2.py" in files


# ---------------------------------------------------------------- 路径安全


def test_safe_relative_path_keeps_hierarchy():
    assert safe_relative_path("pkg/mod.py") == "pkg/mod.py"
    assert safe_relative_path("a/b/c.py") == "a/b/c.py"
    assert safe_relative_path("pkg\\mod.py") == "pkg/mod.py"


def test_safe_relative_path_strips_quotes_and_dot_segments():
    assert safe_relative_path('" pkg/mod.py "') == "pkg/mod.py"
    assert safe_relative_path("./pkg//mod.py") == "pkg/mod.py"


@pytest.mark.parametrize(
    "bad",
    [
        "../evil.py",
        "a/../../b.py",
        "pkg/../evil.py",
        "..",
        "",
        "/etc/passwd",
        "C:/Windows/system32/x.py",
        "c:x.py",
        "pkg/../../outside.py",
    ],
)
def test_safe_relative_path_rejects_traversal_and_absolute(bad):
    with pytest.raises(ArtifactError):
        safe_relative_path(bad)


def test_safe_relative_path_rejects_bad_characters():
    with pytest.raises(ArtifactError) as excinfo:
        safe_relative_path("pkg/na me.py")
    assert "非法字符" in str(excinfo.value)


# ---------------------------------------------------------------- 预检分流


def test_preflight_blocks_flat_package_artifact_in_flat_mode():
    verdict = run_preflight(PACKAGE, layout=LAYOUT_FLAT)
    assert verdict.code == CODE_FLAT_PACKAGE
    assert verdict.blocking is True


def test_preflight_passes_package_artifact_in_package_tree_mode():
    """同样的产物，切到 package_tree 就该放行——目录层级真的会被保留。"""
    files = plan_files(PACKAGE, layout=LAYOUT_PACKAGE_TREE)
    verdict = run_preflight(PACKAGE, expected_files=files, layout=LAYOUT_PACKAGE_TREE)
    assert verdict.code == CODE_OK
    assert verdict.blocking is False


def test_preflight_flat_package_code_stays_blocking():
    assert CODE_FLAT_PACKAGE in BLOCKING_CODES


# ---------------------------------------------------------------- 真实执行


@pytest.fixture
def tree_sandbox(tmp_path) -> Sandbox:
    return Sandbox(base_dir=tmp_path / "sbx", timeout_seconds=90, layout=LAYOUT_PACKAGE_TREE)


@pytest.fixture
def flat_sandbox(tmp_path) -> Sandbox:
    return Sandbox(base_dir=tmp_path / "sbx", timeout_seconds=90)


def test_sandbox_rejects_unknown_layout_at_construction(tmp_path):
    with pytest.raises(ArtifactError):
        Sandbox(base_dir=tmp_path / "x", layout="nope")


def test_package_tree_sandbox_writes_nested_directories(tree_sandbox):
    result = tree_sandbox.run(PACKAGE, thread_id="pkg-1", round_index=0)
    workdir = Path(result.workdir)
    assert (workdir / "shop" / "pricing.py").is_file()
    assert (workdir / "shop" / "utils" / "fmt.py").is_file()
    assert (workdir / "tests" / "test_pricing.py").is_file()
    # 压平后的裸名不该落盘
    assert not (workdir / "pricing.py").exists()
    assert sorted(result.files) == sorted(plan_files(PACKAGE, layout=LAYOUT_PACKAGE_TREE))


def test_package_tree_sandbox_runs_standard_imports(tree_sandbox):
    """标准 import + 无需加载器：pytest 自己就能收集并通过。"""
    result = tree_sandbox.run(PACKAGE, thread_id="pkg-2", round_index=0)
    assert result.ok is True, result.output
    assert "2 passed" in result.stdout


def test_package_tree_sandbox_isolates_twin_test_names(tree_sandbox):
    """两个包各有一个 test_x.py：必须都留下、都跑过。"""
    result = tree_sandbox.run(TWIN_TESTS, thread_id="twin-1", round_index=0)
    assert result.ok is True, result.output
    assert "2 passed" in result.stdout
    workdir = Path(result.workdir)
    assert (workdir / "pkg_a" / "test_x.py").is_file()
    assert (workdir / "pkg_b" / "test_x.py").is_file()


def test_package_tree_sandbox_autofills_init_and_collects(tree_sandbox):
    """不写 ``__init__.py`` 的同名测试：自动补齐后仍能正常收集运行。"""
    result = tree_sandbox.run(TWIN_IMPLICIT_INIT, thread_id="twin-2", round_index=0)
    assert result.ok is True, result.output
    assert "2 passed" in result.stdout


def test_flat_sandbox_still_rejects_flat_package(flat_sandbox):
    """flat 模式下同一份包产物要被预检拦下，且**不写盘**。"""
    result = flat_sandbox.run(PACKAGE, thread_id="pkg-flat", round_index=0)
    assert result.ok is False
    assert result.skipped is True
    assert result.preflight_code == CODE_FLAT_PACKAGE
    assert not Path(result.workdir).exists()


# ---------------------------------------------------------------- 配置接线


def test_build_sandbox_defaults_to_flat(tmp_path):
    box = build_sandbox({"sandbox": {"enabled": True, "base_dir": str(tmp_path / "s")}})
    assert box is not None
    assert box.layout == LAYOUT_FLAT


def test_build_sandbox_reads_layout(tmp_path):
    box = build_sandbox(
        {
            "sandbox": {
                "enabled": True,
                "base_dir": str(tmp_path / "s"),
                "layout": "package_tree",
            }
        }
    )
    assert box is not None
    assert box.layout == LAYOUT_PACKAGE_TREE


def test_build_sandbox_rejects_typo_layout(tmp_path):
    with pytest.raises(ArtifactError):
        build_sandbox({"sandbox": {"enabled": True, "base_dir": str(tmp_path / "s"), "layout": "pakage_tree"}})


def test_layout_constants_are_exported():
    for name in ("LAYOUT_FLAT", "LAYOUT_PACKAGE_TREE", "LAYOUTS", "normalize_layout", "safe_relative_path"):
        assert name in artifact_files.__all__


def test_sandbox_uses_venv_interpreter_by_default(tmp_path):
    box = Sandbox(base_dir=tmp_path / "s")
    assert box.python == sys.executable


# ---------------------------------------------------------------- 数据文件与预检口径
#
# 下面几组用例来自 A 侧 ``i2v-orchestrator`` 的隔离联调：真实产物里除了 .py，还有
# 测试要读的 ``configs/pipeline_config.json``。三处缺口都是实测踩到的，不是设想：
# 沙箱只收 .py（文件没落盘）、``# path:`` 行被写进 JSON（内容不再合法）、
# 预检与落盘看不同的文件清单（下结论的依据与实际写盘不符）。

# 同时含 .py 与数据文件的产物：``tools/`` 只有 .py，``configs/`` 只有 JSON。
MIXED_TREE = """```python
# path: tools/helper.py
def add(a, b):
    return a + b
```
```python
# path: tests/test_helper.py
from tools.helper import add


def test_add():
    assert add(1, 2) == 3
```
```json
# path: configs/pipeline_config.json
{"stage": "build"}
```"""


def test_package_tree_keeps_non_python_blocks():
    files = plan_files(MIXED_TREE, allow_non_python=True, layout=LAYOUT_PACKAGE_TREE)
    assert "configs/pipeline_config.json" in files


def test_flat_mode_drops_non_python_blocks_by_default():
    """默认口径不变：非 Python 块不进文件表，否则 pytest 收集会撞上它。"""
    files = plan_files(
        """```json
# path: cfg.json
{"a": 1}
```"""
        + "```python\nx = 1\n```",
        layout=LAYOUT_PACKAGE_TREE,
    )
    assert not [name for name in files if name.endswith(".json")]


def test_non_python_file_loses_path_decl_line():
    """``# path:`` 对 JSON 是语法垃圾，落盘前必须摘掉，否则 json.loads 失败。"""
    import json

    files = plan_files(MIXED_TREE, allow_non_python=True, layout=LAYOUT_PACKAGE_TREE)
    body = files["configs/pipeline_config.json"]
    assert "path:" not in body
    assert json.loads(body) == {"stage": "build"}


def test_python_file_keeps_path_decl_line():
    """Python 里那行是无害注释，保留——不必要地改写源码会让行号漂移。"""
    files = plan_files(MIXED_TREE, allow_non_python=True, layout=LAYOUT_PACKAGE_TREE)
    assert files["tools/helper.py"].lstrip().startswith("# path: tools/helper.py")


def test_strip_path_decl_leaves_other_lines_alone():
    from artifact_files import _strip_path_decl

    code = "# path: a.json\n{\n  \"keep\": true\n}\n"
    assert _strip_path_decl(code, "a.json") == "{\n  \"keep\": true\n}\n"
    # 名字对不上就不动：宁可留着也不误删正文
    assert _strip_path_decl(code, "b.json") == code


def test_no_init_added_for_data_only_directory():
    """纯数据目录不该被补 ``__init__.py``：那会凭空多出一层包。"""
    files = plan_files(MIXED_TREE, allow_non_python=True, layout=LAYOUT_PACKAGE_TREE)
    assert "tools/__init__.py" in files
    assert "configs/__init__.py" not in files
    assert "tests/__init__.py" in files


def test_preflight_sees_data_files_in_package_tree():
    """预检算 hash 时也要带上数据文件，否则它校验的是另一批文件。"""
    files = plan_files(MIXED_TREE, allow_non_python=True, layout=LAYOUT_PACKAGE_TREE)
    verdict = run_preflight(MIXED_TREE, expected_files=files, layout=LAYOUT_PACKAGE_TREE)
    assert verdict.code == CODE_OK
    assert "configs/pipeline_config.json" in verdict.files


def test_run_preflight_infers_non_python_from_layout():
    """不传 ``include_non_python`` 时按 layout 推断，与 ``Sandbox.run`` 同口径。"""
    tree = run_preflight(MIXED_TREE, layout=LAYOUT_PACKAGE_TREE).files
    flat = run_preflight(MIXED_TREE, layout=LAYOUT_FLAT).files
    assert "configs/pipeline_config.json" in tree
    assert not [name for name in flat if name.endswith(".json")]


def test_package_tree_sandbox_materializes_data_file(tree_sandbox):
    """端到端：数据文件真的落盘，且内容是合法 JSON。"""
    import json

    result = tree_sandbox.run(MIXED_TREE, thread_id="mixed-1", round_index=0)
    workdir = Path(result.workdir)
    payload = workdir / "configs" / "pipeline_config.json"
    assert payload.is_file()
    assert json.loads(payload.read_text(encoding="utf-8")) == {"stage": "build"}
    assert (workdir / "tools" / "__init__.py").is_file()
    assert not (workdir / "configs" / "__init__.py").exists()


# ---------------------------------------------------------------- 落盘前最后一道闸
#
# ``plan_files`` 产出的键名已经校验过，但 ``_materialize`` 收的是**字典**：一旦上游
# 有人手工拼字典（测试夹具、回放、第三方调用），压平/保留的差异就会变成绕过路径
# 校验的缝。这两条用例锁住"闸门与模式无关"。


def test_materialize_rejects_directory_name_in_flat_mode(tmp_path):
    box = Sandbox(base_dir=tmp_path / "s")
    with pytest.raises(ArtifactError) as excinfo:
        box._materialize(tmp_path / "w", {"pkg/mod.py": "x = 1"})
    assert "flat 模式下不允许带目录的文件名" in str(excinfo.value)


@pytest.mark.parametrize("name", ["../evil.py", "/etc/passwd", "C:/Windows/x.py"])
def test_materialize_rejects_escaping_names_in_package_tree(tmp_path, name):
    box = Sandbox(base_dir=tmp_path / "s", layout=LAYOUT_PACKAGE_TREE)
    workdir = tmp_path / "w"
    with pytest.raises(ArtifactError):
        box._materialize(workdir, {name: "x = 1"})
    # 拒绝发生在写盘之前：工作目录里不该留下任何文件
    assert not list(workdir.rglob("*.py")) if workdir.exists() else True
