"""沙箱执行器与产物还原的单测：真实跑 pytest，不打桩。

这里刻意**不** mock ``subprocess``：沙箱的全部价值就在于"真的执行了"，
用假进程验证等于验证了个寂寞。用例都跑在 tmp_path 下，秒级完成。
"""

import sys
from pathlib import Path

import pytest

import artifact_files
from artifact_files import ArtifactError, NoCodeArtifact, extract_blocks, plan_files, safe_filename
import sandbox as sandbox_module
from sandbox import (
    Sandbox,
    SandboxResult,
    apply_to_execution,
    apply_to_fix,
    build_sandbox,
    safe_thread_id,
)
from schemas import ExecutionReport, FixReport

GOOD = """```python
# path: calc.py
def add(a, b):
    return a + b
```
```python
# path: test_calc.py
from calc import add

def test_add():
    assert add(1, 2) == 3
```
"""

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
```
"""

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
```
"""


@pytest.fixture
def sandbox(tmp_path) -> Sandbox:
    return Sandbox(base_dir=tmp_path / "sbx", timeout_seconds=60)


# ---------------------------------------------------------------- 产物还原


def test_plan_files_prefers_explicit_path_hint():
    files = plan_files(GOOD)
    assert set(files) == {"calc.py", "test_calc.py"}
    assert "return a + b" in files["calc.py"]


def test_plan_files_infers_module_name_from_test_import():
    """没有显式路径时，测试块的 ``from X import`` 决定源码块叫什么。"""
    text = (
        "```python\n"
        "def chunk(items, size):\n    return [items[i:i + size] for i in range(0, len(items), size)]\n"
        "```\n"
        "```python\n"
        "from chunk_utils import chunk\n\n"
        "def test_chunk():\n    assert chunk([1, 2], 1) == [[1], [2]]\n"
        "```\n"
    )
    files = plan_files(text)
    assert set(files) == {"chunk_utils.py", "test_chunk_utils.py"}


def test_plan_files_treats_bare_source_as_single_file():
    """裸源码（没有围栏）按单文件处理——实测修复节点会这么给。"""
    files = plan_files("def add(a, b):\n    return a + b\n")
    assert files == {"solution.py": "def add(a, b):\n    return a + b\n"}


def test_plan_files_skips_non_python_blocks():
    text = "```sql\nSELECT 1;\n```\n```python\nx = 1\n```\n"
    files = plan_files(text)
    assert list(files) == ["solution.py"]


def test_plan_files_allows_non_python_when_asked():
    text = "```sql\nSELECT 1;\n```\n"
    files = plan_files(text, allow_non_python=True)
    assert set(files) == {"module_1.sql"}
    assert files["module_1.sql"].strip() == "SELECT 1;"


def test_plan_files_rejects_empty_artifact():
    with pytest.raises(ArtifactError):
        plan_files("   \n  ")


def test_plan_files_rejects_non_python_only():
    with pytest.raises(ArtifactError):
        plan_files("```sql\nSELECT 1;\n```\n")


def test_safe_filename_blocks_path_traversal():
    for bad in ("../evil.py", "a/../../b.py", "..", ""):
        with pytest.raises(ArtifactError):
            safe_filename(bad)


def test_safe_filename_strips_directory_prefix():
    assert safe_filename("pkg/mod.py") == "mod.py"
    assert safe_filename('" quoted.py "') == "quoted.py"


def test_extract_blocks_reads_multiple_fences():
    blocks = extract_blocks(GOOD)
    assert len(blocks) == 2
    assert all(lang == "python" for lang, _ in blocks)


# 实测 DeepSeek 在"给多个文件"的提示下不写 markdown 围栏，而是用
# ``文件名:`` 单独一行分段，这里锁住该格式的识别。
LABELLED = """safe_divide.py:
def safe_divide(a, b):
    return a / b

test_safe_divide.py:
from safe_divide import safe_divide


def test_normal():
    assert safe_divide(6, 3) == 2
"""


def test_extract_blocks_splits_filename_labels():
    blocks = extract_blocks(LABELLED)
    assert len(blocks) == 2
    assert blocks[0][1].startswith("# path: safe_divide.py")
    assert blocks[1][1].startswith("# path: test_safe_divide.py")


def test_plan_files_uses_filename_labels():
    files = plan_files(LABELLED)
    assert set(files) == {"safe_divide.py", "test_safe_divide.py"}
    assert "def safe_divide" in files["safe_divide.py"]
    assert "test_normal" in files["test_safe_divide.py"]


def test_single_label_falls_back_to_bare_source():
    """只有一个标签行时更可能是裸源码里的偶然一行，不该被切开。"""
    text = "notes.py:\nx = 1\ny = 2\n"
    blocks = extract_blocks(text)
    assert len(blocks) == 1
    assert blocks[0][1] == text


def test_fences_win_over_filename_labels():
    """同时出现围栏时以围栏为准，避免把围栏里的代码再切一遍。"""
    text = "```python\n# path: a.py\nx = 1\n```\n\nb.py:\nprint(b)\n"
    blocks = extract_blocks(text)
    assert len(blocks) == 1
    assert "x = 1" in blocks[0][1]


def test_labelled_block_language_follows_suffix():
    # 语言标记取的是 ``_LANGUAGE_SUFFIX`` 里的规范名（.sh → bash），
    # 只要它能映射回同一个后缀即可，具体别名不重要。
    text = "run.sh:\necho hi\n\ndata.json:\n{}\n"
    blocks = extract_blocks(text)
    assert [lang for lang, _ in blocks] == ["bash", "json"]


def test_labels_with_prose_prefix_and_full_width_colon():
    """实测模型会写"已创建 x.py："，前缀是人话、冒号是全角。"""
    text = (
        "已创建 safe_divide.py：\n\n"
        "def safe_divide(a, b):\n    return a / b\n\n"
        "已创建 test_safe_divide.py：\n\n"
        "from safe_divide import safe_divide\n"
    )
    files = plan_files(text)
    assert set(files) == {"safe_divide.py", "test_safe_divide.py"}


def test_code_lines_are_not_mistaken_for_labels():
    """``x = d['a.py']:`` 这种带代码符号的行不能被当成标签。"""
    text = "a.py:\nx = 1\n\ny = d['a.py']:\nz = 2\n"
    blocks = extract_blocks(text)
    # 只有开头一个真标签 → 不认定标签格式，整段按裸源码处理
    assert len(blocks) == 1
    assert "# path:" not in blocks[0][1]


# 实测 thread bench-attr-20261201-01 的产物：枚举成员被当成文件名标签，
# 源码从中间被切开，pytest 报 ``'Ledger' object has no attribute 'commit'``。
ENUM_CONFUSION = """lease_ledger.py:
import threading


class LeaseState:
    RESERVED = "reserved"
    COMMITTED = "committed"


class Ledger:
    def __init__(self):
        self._lock = threading.Lock()
        self._leases = {}

    def commit(self, token):
        with self._lock:
            lease = self._leases[token]
            if lease.state is LeaseState.RESERVED:
                lease.state = LeaseState.COMMITTED
            return lease


test_lease_ledger.py:
from lease_ledger import Ledger, LeaseState


def test_commit_blocks_release():
    ledger = Ledger()
    assert ledger is not None
"""


def test_enum_members_are_not_mistaken_for_filenames():
    """``if lease.state is LeaseState.RESERVED:`` 曾被判成文件名标签。

    前缀 ``if lease.state is `` 里没有任何代码符号，文件名位置又恰好是
    ``LeaseState.RESERVED`` 这种 ``X.Y`` 形态，旧规则会认成标签，于是源码
    被腰斩、还多出 ``LeaseState.RESERVED`` / ``LeaseState_dup3.RESERVED``
    两个垃圾文件。
    """
    for line in (
        "            if lease.state is LeaseState.RESERVED:",
        "            case LeaseState.RESERVED:",
        "    LeaseState.RESERVED:",
    ):
        assert artifact_files._label_name(line) == ""
        assert artifact_files._banner_name(line) == ""
        assert artifact_files._labelled_name(line) == ""
        assert artifact_files._path_decl_name(line) == ""


def test_artifact_with_enum_members_stays_two_files():
    """整份产物只该落两个文件，且 ``commit`` 必须还在源码里。"""
    files = plan_files(ENUM_CONFUSION)
    assert set(files) == {"lease_ledger.py", "test_lease_ledger.py"}
    assert "def commit" in files["lease_ledger.py"]
    assert "LeaseState.RESERVED" in files["lease_ledger.py"]
    assert "test_commit_blocks_release" in files["test_lease_ledger.py"]


def test_path_declaration_splits_bare_multifile_artifact():
    """``# path:`` 以前只用来给单块取名，不参与切块；实测模型就用它分隔多文件。

    thread bench-attr-20261201-01 的最终产物没有任何 markdown 围栏，全靠两行
    ``# path:`` 分段；不切块会把测试代码并进 ``lease_ledger.py``。
    """
    text = (
        "# path: lease_ledger.py\n"
        "class Ledger:\n"
        "    pass\n"
        "\n"
        "# path: test_lease_ledger.py\n"
        "from lease_ledger import Ledger\n"
        "\n"
        "\n"
        "def test_ok():\n"
        "    assert Ledger()\n"
    )
    blocks = extract_blocks(text)
    assert len(blocks) == 2
    files = plan_files(text)
    assert set(files) == {"lease_ledger.py", "test_lease_ledger.py"}
    assert "class Ledger" in files["lease_ledger.py"]
    assert "test_ok" in files["test_lease_ledger.py"]


def test_path_declaration_inside_string_is_not_a_separator():
    """代码里的 ``x = "# path: a.py"`` 不是独占一行的声明，不能切块。"""
    text = (
        "# path: m.py\n"
        "x = 1\n"
        'y = "# path: fake.py"\n'
        "# path: test_m.py\n"
        "def test_x():\n"
        "    assert 1\n"
    )
    files = plan_files(text)
    assert set(files) == {"m.py", "test_m.py"}
    assert "fake.py" not in files


# 实测 DeepSeek 另一种分隔写法：注释横幅，两边等号夹住文件名。
BANNER = """# === intervals_merge.py ===
from __future__ import annotations


def merge_intervals(intervals):
    return intervals

# === test_intervals_merge.py ===
from intervals_merge import merge_intervals


def test_empty():
    assert merge_intervals([]) == []
"""


def test_extract_blocks_splits_comment_banners():
    blocks = extract_blocks(BANNER)
    assert len(blocks) == 2
    assert blocks[0][1].startswith("# path: intervals_merge.py")
    assert blocks[1][1].startswith("# path: test_intervals_merge.py")


def test_plan_files_uses_comment_banners():
    files = plan_files(BANNER)
    assert set(files) == {"intervals_merge.py", "test_intervals_merge.py"}


def test_plain_comment_mentioning_a_file_is_not_a_banner():
    """只有一侧装饰符的普通注释不算分隔符。"""
    text = "# 见 intervals_merge.py\nx = 1\n# === y.py\ny = 2\n"
    blocks = extract_blocks(text)
    assert len(blocks) == 1


# 第三种实测写法：文件名单独一行，下一行整行下划线（RST 标题风格）。
UNDERLINED = """intervals_merge.py
------------------
from __future__ import annotations


def merge_intervals(intervals):
    return intervals

test_intervals_merge.py
-----------------------
from intervals_merge import merge_intervals


def test_empty():
    assert merge_intervals([]) == []
"""


def test_extract_blocks_splits_rst_underlined_titles():
    blocks = extract_blocks(UNDERLINED)
    assert len(blocks) == 2
    assert blocks[0][1].startswith("# path: intervals_merge.py")
    assert blocks[1][1].startswith("# path: test_intervals_merge.py")


def test_plan_files_uses_rst_underlined_titles():
    files = plan_files(UNDERLINED)
    assert set(files) == {"intervals_merge.py", "test_intervals_merge.py"}
    # 标题行与下划线必须被吃掉，不能写进文件里
    assert not any(line.startswith("-----") for line in files["intervals_merge.py"].splitlines())


def test_underline_without_a_filename_above_is_ignored():
    text = "说明\n----------\nx = 1\n\ny.py\n-----\ny = 2\n"
    # 只有第二处是真文件名 → 不足两个标签，整段按裸源码处理
    blocks = extract_blocks(text)
    assert len(blocks) == 1


def test_stdlib_imports_do_not_name_the_test_file():
    """``from __future__ import annotations`` 里的 __future__ 不是被测模块。

    实测踩过：测试文件被命名成 ``test___future__.py``，pytest 直接收集失败。
    """
    text = (
        "```python\n# path: intervals.py\nx = 1\n```\n"
        "```python\nfrom __future__ import annotations\n\n\ndef test_a():\n    assert 1\n```\n"
    )
    files = plan_files(text)
    assert "test___future__.py" not in files
    assert set(files) == {"intervals.py", "test_intervals.py"}


def test_bare_banner_without_comment_prefix_is_a_separator():
    """实测 dsh-final-002 首轮产物用**不带 # 的裸横幅**分隔文件。

    这种写法旧逻辑认不出，两个文件粘成一个，pytest 第 1 行就 SyntaxError。
    """
    text = (
        "=== word_freq.py ===\n"
        "def word_freq(text):\n"
        "    return {}\n"
        "\n"
        "=== test_word_freq.py ===\n"
        "from word_freq import word_freq\n"
        "\n"
        "\n"
        "def test_ok():\n"
        "    assert word_freq('') == {}\n"
    )
    files = plan_files(text)
    assert set(files) == {"word_freq.py", "test_word_freq.py"}
    assert not files["word_freq.py"].startswith("===")
    assert not files["test_word_freq.py"].startswith("===")


def test_bare_banner_needs_decoration_on_both_sides():
    """``a = b === c`` 这种没有两侧装饰符的代码行不算横幅。"""
    text = "=== a.py ===\nx = 1\n=== b.py ===\ny = 2\n\nz = 'left === right'\n"
    files = plan_files(text)
    assert set(files) == {"a.py", "b.py"}
    assert "z = 'left === right'" in files["b.py"]


def test_prose_section_after_code_is_trimmed():
    """代码后面附的「=== 运行方式 ===」说明不是代码，必须截掉。

    实测 dsh-final-002 的 round-0 产物末尾就带这段，留下会让 pytest
    SyntaxError（第 151 行 ``=== 运行方式 ===``）。
    """
    text = (
        "=== word_freq.py ===\n"
        "def word_freq(text):\n"
        "    return {}\n"
        "\n"
        "=== test_word_freq.py ===\n"
        "from word_freq import word_freq\n"
        "\n"
        "\n"
        "def test_ok():\n"
        "    assert word_freq('') == {}\n"
        "\n"
        "=== 运行方式 ===\n"
        "把两段代码分别存盘，然后执行：\n"
        "    pytest -v test_word_freq.py\n"
    )
    files = plan_files(text)
    assert set(files) == {"word_freq.py", "test_word_freq.py"}
    test_code = files["test_word_freq.py"]
    assert "运行方式" not in test_code
    assert "pytest -v test_word_freq.py" not in test_code
    # 代码本体必须完整保留
    assert "def test_ok():" in test_code


def test_filename_banner_is_not_mistaken_for_prose_section():
    """带扩展名的横幅是文件名，不能被当成说明小节截断。"""
    text = "=== a.py ===\nx = 1\n\n=== b.py ===\ny = 2\n"
    files = plan_files(text)
    assert set(files) == {"a.py", "b.py"}
    assert "y = 2" in files["b.py"]


def test_banner_with_file_label_prefix_is_a_separator():
    """实测 dsh-final-003 首轮产物用 ``===== FILE: word_count.py =====``。

    装饰符中间多了 ``FILE:`` 标签词，旧规则不认，两个文件粘成一个，
    pytest 第 1 行 ``===== FILE: ...`` 直接 SyntaxError。
    """
    text = (
        "===== FILE: word_count.py =====\n"
        "def top_words(text, n=3):\n"
        "    return []\n"
        "\n"
        "===== FILE: test_word_count.py =====\n"
        "from word_count import top_words\n"
        "\n"
        "\n"
        "def test_ok():\n"
        "    assert top_words('') == []\n"
    )
    files = plan_files(text)
    assert set(files) == {"word_count.py", "test_word_count.py"}
    assert not files["word_count.py"].startswith("=")
    assert not files["test_word_count.py"].startswith("=")


def test_banner_label_prefix_accepts_other_spellings():
    """``# === FILENAME: a.py ===`` / ``--- Path: b.py ---`` 都算横幅。"""
    text = (
        "# === FILENAME: a.py ===\n"
        "x = 1\n"
        "\n"
        "--- Path: b.py ---\n"
        "y = 2\n"
    )
    files = plan_files(text)
    assert set(files) == {"a.py", "b.py"}


def test_prefixed_label_name_is_a_separator():
    """实测 dsh-final-007 首轮产物用 ``文件：x.py``（冒号在文件名前面）。

    这种写法没有行末冒号、也没有横幅装饰。漏认会把散文和代码粘进一个文件，
    pytest 收集时第 1 行就是中文散文，报 SyntaxError。
    """
    text = (
        "最终文本：幂等设计指同一请求执行一次或多次。\n"
        "\n"
        "文件：idempotency_text.py\n"
        "TEXT = '幂等设计指同一请求执行一次或多次。'\n"
        "\n"
        "文件：test_idempotency_text.py\n"
        "from idempotency_text import TEXT\n"
        "\n"
        "\n"
        "def test_it():\n"
        "    assert TEXT\n"
    )
    files = plan_files(text)
    assert set(files) == {"idempotency_text.py", "test_idempotency_text.py"}
    # 标签行本身要吃掉，不能留在代码里
    assert not files["idempotency_text.py"].startswith("文件")
    assert files["idempotency_text.py"].splitlines()[1] == "TEXT = '幂等设计指同一请求执行一次或多次。'"


def test_prefixed_label_accepts_ascii_spellings():
    text = "File: a.py\nx = 1\n\nfilename: b.py\ny = 2\n"
    files = plan_files(text)
    assert set(files) == {"a.py", "b.py"}


def test_duplicate_filenames_do_not_silently_overwrite():
    text = (
        "```python\n# path: a.py\nx = 1\n```\n"
        "```python\n# path: a.py\ny = 2\n```\n"
    )
    files = plan_files(text)
    assert len(files) == 2
    assert "y = 2" in files["a_dup2.py"]


# ---------------------------------------------------------------- 目录安全


def test_safe_thread_id_strips_separators_and_dots():
    assert safe_thread_id("..") == "anonymous"
    assert safe_thread_id("") == "anonymous"
    assert safe_thread_id("a/b\\c") == "a_b_c"
    assert safe_thread_id("dsh-e2e-002") == "dsh-e2e-002"


def test_workdir_is_bucketed_per_thread_and_round(sandbox):
    first = sandbox.workdir_for("task-a", 0)
    second = sandbox.workdir_for("task-a", 1)
    other = sandbox.workdir_for("task-b", 0)
    assert first != second != other
    assert first.parent == second.parent
    assert first.name == "round-0"


# ---------------------------------------------------------------- 真实执行


def test_sandbox_passes_on_good_artifact(sandbox):
    result = sandbox.run(GOOD, thread_id="ok-1", round_index=0)
    assert result.ok is True
    assert result.returncode == 0
    assert "1 passed" in result.stdout
    assert result.errors == ""
    assert sorted(result.files) == ["calc.py", "test_calc.py"]
    # 文件真的落到磁盘上了
    workdir = Path(result.workdir)
    assert (workdir / "calc.py").exists()


def test_sandbox_reports_real_failure_output(sandbox):
    result = sandbox.run(BROKEN, thread_id="bad-1", round_index=0)
    assert result.ok is False
    assert result.returncode != 0
    assert "1 failed" in result.output
    # 失败摘要要点出具体用例，而不是一句"失败了"
    assert "test_calc.py" in result.errors
    assert "pytest 失败" in result.errors


def test_sandbox_rerun_in_same_dir_picks_up_fix(sandbox):
    """修复阶段的复跑是"覆盖同一轮次目录"，因此改过的代码必须生效。"""
    first = sandbox.run(BROKEN, thread_id="loop-1", round_index=1)
    assert first.ok is False

    second = sandbox.run(FIXED, thread_id="loop-1", round_index=2)
    assert second.ok is True
    assert second.workdir != first.workdir


def test_sandbox_reports_skipped_when_artifact_unparsable(sandbox):
    # 空产物是真·无法还原，和"没有 Python 代码"不是一回事，仍算失败
    result = sandbox.run("   \n\n", thread_id="skip-1")
    assert result.ok is False
    assert result.skipped is True
    assert result.not_applicable is False
    assert "沙箱未能执行" in result.summary


def test_plan_files_raises_no_code_for_prose_only_artifact():
    """纯文字产物不是"还原失败"，要能与空产物/非法文件名区分开。"""
    with pytest.raises(NoCodeArtifact) as excinfo:
        plan_files("```text\n幂等设计指的是：同一个请求重复执行多次，结果保持一致。\n```\n")
    assert "没有可执行的 Python 代码块" in str(excinfo.value)
    # NoCodeArtifact 仍是 ArtifactError 的子类，老调用方的 except 分支不会漏
    assert isinstance(excinfo.value, ArtifactError)


def test_sandbox_treats_artifact_without_tests_as_not_applicable(sandbox):
    """只有散文、没有测试文件时，pytest 退出码 5（no tests ran）不该算失败。"""
    prose = "幂等设计指的是：同一个请求重复执行多次，结果保持一致。\n\n关键点：不产生副作用。"
    result = sandbox.run(prose, thread_id="prose-1")
    assert result.not_applicable is True
    assert result.ok is True
    assert result.skipped is True
    assert result.returncode == 0
    assert result.errors == ""  # 没得验 == 没有错误
    assert "跳过沙箱校验" in result.summary
    assert "没有测试文件" in result.summary


def test_apply_to_execution_records_not_applicable_without_errors(sandbox):
    prose = "这是一段说明文字，没有代码。"
    result = sandbox.run(prose, thread_id="prose-2")
    report = ExecutionReport(artifact=prose, logs="模型自报日志", errors="")
    patched = apply_to_execution(report, result)
    assert patched.errors == ""
    assert patched.logs != "模型自报日志"
    assert "跳过沙箱校验" in patched.logs


def test_apply_to_fix_marks_not_applicable_as_passed(sandbox):
    prose = "修复说明：把边界条件从 <= 改成 < 。（此处只有文字，没有代码）"
    result = sandbox.run(prose, thread_id="prose-3")
    fix = FixReport(
        final_artifact=prose,
        changelog="调整边界条件",
        remaining_errors="模型声称还有问题",
        verification_passed=False,
    )
    patched, _ = apply_to_fix(fix, result, baseline_logs="")
    assert patched.verification_passed is True
    assert patched.remaining_errors == ""
    assert "跳过沙箱校验" in patched.verification_logs


def test_sandbox_still_fails_when_test_file_is_broken(sandbox):
    """写坏了的测试文件仍然算失败——别把"没测试"和"测试报错"混成一类。"""
    text = "```python\n# path: test_broken.py\ndef test_x(:\n    pass\n```\n"
    result = sandbox.run(text, thread_id="broken-1")
    assert result.ok is False
    assert result.not_applicable is False
    assert result.errors != ""


def test_sandbox_honours_file_count_limit(tmp_path):
    box = Sandbox(base_dir=tmp_path / "sbx", max_files=1)
    text = "```python\n# path: a.py\nx = 1\n```\n```python\n# path: b.py\ny = 2\n```\n"
    result = box.run(text, thread_id="limit-1")
    assert result.skipped is True
    assert "超过上限" in result.summary


def test_sandbox_does_not_leak_api_keys_into_child_process(sandbox, monkeypatch):
    """产物代码在子进程里跑，绝不能继承后端进程的密钥。"""
    monkeypatch.setenv("MODELGO_API_KEY", "mgk-should-not-leak")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-should-not-leak")

    text = (
        "```python\n# path: test_env.py\n"
        "import os\n\n"
        "def test_no_keys():\n"
        "    assert 'MODELGO_API_KEY' not in os.environ\n"
        "    assert 'DEEPSEEK_API_KEY' not in os.environ\n"
        "```\n"
    )
    result = sandbox.run(text, thread_id="env-1")
    assert result.ok is True, result.output


def test_sandbox_timeout_is_reported(tmp_path):
    box = Sandbox(base_dir=tmp_path / "sbx", timeout_seconds=0.5)
    text = (
        "```python\n# path: test_slow.py\n"
        "import time\n\n"
        "def test_slow():\n"
        "    time.sleep(30)\n"
        "```\n"
    )
    result = box.run(text, thread_id="slow-1")
    assert result.timed_out is True
    assert result.ok is False
    assert "超时" in result.summary


# ---------------------------------------------------------------- 回填


def test_apply_to_execution_replaces_logs_and_errors():
    report = ExecutionReport(artifact="ART", logs="模型自报日志", errors="模型自报报错")
    result = SandboxResult(ok=False, returncode=1, stdout="REAL_STDOUT", stderr="REAL_STDERR", summary="pytest 失败")
    patched = apply_to_execution(report, result)
    assert patched.artifact == "ART"  # 产物文本不动
    assert "REAL_STDOUT" in patched.logs
    assert "REAL_STDERR" in patched.logs
    assert patched.errors == "pytest 失败"


def test_apply_to_execution_clears_errors_when_passing():
    report = ExecutionReport(artifact="ART", logs="旧日志", errors="旧报错")
    result = SandboxResult(ok=True, returncode=0, stdout="1 passed", summary="pytest 通过（1 passed）")
    patched = apply_to_execution(report, result)
    assert patched.errors == ""
    assert "1 passed" in patched.logs


def test_apply_to_execution_keeps_model_logs_when_sandbox_produced_nothing():
    """沙箱跳过且无输出时，不能把模型给的日志抹成空串。"""
    report = ExecutionReport(artifact="ART", logs="模型日志", errors="e")
    result = SandboxResult(ok=False, returncode=-1, summary="沙箱未能执行：xxx", skipped=True)
    patched = apply_to_execution(report, result)
    assert patched.logs == "模型日志"


def test_apply_to_fix_overrides_model_self_assessment():
    """模型说"修好了"，但沙箱跑失败 → verification_passed 必须为 False。"""
    fix = FixReport(
        final_artifact="FIXED_ART",
        changelog="我修好了",
        remaining_errors="",
        verification_passed=True,
    )
    result = SandboxResult(
        ok=False, returncode=1, stdout="1 failed", summary="pytest 失败（1 failed）：FAILED test_x.py::test_a"
    )
    patched_fix, synced = apply_to_fix(fix, result, baseline_logs="EXEC_RAW_LOG")

    assert patched_fix.verification_passed is False
    assert "pytest 失败" in patched_fix.remaining_errors
    assert patched_fix.changelog == "我修好了"  # 变更说明仍是模型的
    assert "1 failed" in patched_fix.verification_logs

    # execution.logs 保持执行期原始口径，不许被复跑输出覆盖
    assert synced.logs == "EXEC_RAW_LOG"
    assert synced.artifact == "FIXED_ART"
    assert synced.errors == patched_fix.remaining_errors


def test_apply_to_fix_marks_passed_and_clears_errors():
    fix = FixReport(final_artifact="A2", changelog="c", remaining_errors="还有错", verification_passed=False)
    result = SandboxResult(ok=True, returncode=0, stdout="2 passed", summary="pytest 通过（2 passed）")
    patched_fix, synced = apply_to_fix(fix, result, baseline_logs="RAW")

    assert patched_fix.verification_passed is True
    assert patched_fix.remaining_errors == ""
    assert synced.errors == ""
    assert synced.logs == "RAW"


# ---------------------------------------------------------------- 配置


def test_build_sandbox_returns_none_when_disabled():
    assert build_sandbox({}) is None
    assert build_sandbox({"sandbox": {"enabled": False}}) is None


def test_build_sandbox_reads_config(tmp_path):
    box = build_sandbox(
        {
            "sandbox": {
                "enabled": True,
                "base_dir": str(tmp_path / "s"),
                "timeout_seconds": 5,
                "max_files": 3,
                "max_bytes": 100,
            }
        }
    )
    assert box is not None
    assert box.timeout_seconds == 5
    assert box.max_files == 3
    assert box.max_bytes == 100
    assert box.python == sys.executable


def test_module_exports_are_complete():
    for name in ("Sandbox", "apply_to_execution", "apply_to_fix", "build_sandbox"):
        assert name in sandbox_module.__all__
    for name in ("plan_files", "safe_filename"):
        assert name in artifact_files.__all__
