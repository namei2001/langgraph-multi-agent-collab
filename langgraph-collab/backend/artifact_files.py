"""把模型返回的产物文本还原成"可落盘、可执行"的文件集合。

模型给代码的方式并不统一，实测见过三种：带 markdown 围栏的多文件块、
裸源码（没有任何围栏）、以及只给一个测试文件。沙箱要跑 pytest 就得先把
文本变成磁盘上的真实文件，且文件名必须对得上——``test_chunk_utils.py``
里的 ``from chunk_utils import chunk`` 决定了被测模块必须叫 ``chunk_utils.py``。

命名优先级：
1. 块内显式声明，如 ``# path: utils.py`` / ``# filename: x.py``；
2. 按 import 关系推断：测试块 ``from X import ...`` 里的 ``X`` 就是源码块的文件名；
3. 兜底 ``solution.py`` / ``test_solution.py``。

所有文件名都经过白名单字符校验与路径穿越拦截，绝不把模型给的字符串
直接 ``open(os.path.join(...))``。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Iterable

# ```python\n...\n``` ：语言标记可为空，也允许 py / python3 等写法
_FENCE_RE = re.compile(r"```([A-Za-z0-9_+.-]*)[ \t]*\r?\n(.*?)\r?\n?[ \t]*```", re.S)

# 单独一行的文件名标签：``safe_divide.py:`` / ``tests/test_x.py：``（允许中文冒号）；
# 也允许前面带一句说明（``已创建 safe_divide.py:``），前缀由 `_label_name` 过滤。
_FILENAME_LABEL_RE = re.compile(
    r"^[ \t]*`?([^:\n]{0,20}?[ \t]*)?([A-Za-z0-9_][A-Za-z0-9_.\-/]*\.[A-Za-z0-9]{1,8})`?[ \t]*[:：][ \t]*$"
)

# 横幅里文件名前面可能还带一个标签词：``===== FILE: word_count.py =====``。
# 实测 DeepSeek 用过这种写法；不认出来就会把两个文件粘成一个。
_BANNER_LABEL = r"(?:(?:file|filename|path|文件|文件名)[ \t]*[:：][ \t]*)?"
_BANNER_NAME = r"([A-Za-z0-9_][A-Za-z0-9_.\-/]*\.[A-Za-z0-9]{1,8})"

# 注释里的横幅式文件名：``# === intervals_merge.py ===`` / ``// --- app.js ---``
_FILENAME_BANNER_RE = re.compile(
    r"^[ \t]*(?:#|//|--|;)[ \t]*[=\-*_]{2,}[ \t]*" + _BANNER_LABEL + _BANNER_NAME
    + r"[ \t]*[=\-*_]{2,}[ \t]*$",
    re.I,
)

# 不带注释前缀的裸横幅：``=== word_freq.py ===`` / ``===== FILE: word_count.py =====``。
# 实测 DeepSeek 在首轮产物里就这么写（修复轮才补上 ``#``），只认带注释的那条
# 会把两个文件粘成一个，pytest 第 1 行就 SyntaxError。等号要求至少 3 个、
# 两侧都要有，普通代码里不会出现独占一行的 ``===x===``。
_BARE_BANNER_RE = re.compile(
    r"^[ \t]*[=\-*_]{3,}[ \t]*" + _BANNER_LABEL + _BANNER_NAME
    + r"[ \t]*[=\-*_]{3,}[ \t]*$",
    re.I,
)

# 标签词在前、文件名在后：``文件：idempotency_text.py`` / ``File: x.py``。
# 实测 DeepSeek 交付文字类任务时这么写——冒号在文件名**前面**，行末没有冒号，
# 也没有任何装饰横幅，只认前两种标签会把整份产物粘成一个文件。
_LABELLED_NAME_RE = re.compile(
    r"^[ \t]*(?:file|filename|path|文件|文件名)[ \t]*[:：][ \t]*" + _BANNER_NAME + r"[ \t]*$",
    re.I,
)

# 块内的路径声明：``# path: utils.py`` / ``# file = a/b.py`` / ``// filename: x.js``
_PATH_HINT_RE = re.compile(
    r"^[ \t]*(?:#|//|--|;)[ \t]*(?:path|file|filename|name)[ \t]*[:=][ \t]*(\S+)[ \t]*$",
    re.I | re.M,
)

# 测试块里出现的 import 语句
_FROM_IMPORT_RE = re.compile(r"^[ \t]*from[ \t]+([A-Za-z_][\w.]*)[ \t]+import\b", re.M)
_PLAIN_IMPORT_RE = re.compile(r"^[ \t]*import[ \t]+([A-Za-z_][\w.]*)", re.M)

# 这些模块名是标准库/测试框架，不可能对应"被测模块"
_NON_MODULE_NAMES = frozenset(
    {
        "pytest",
        "unittest",
        "os",
        "sys",
        "re",
        "json",
        "math",
        "time",
        "datetime",
        "typing",
        "collections",
        "dataclasses",
        "functools",
        "itertools",
        "random",
        "string",
        "threading",
        "asyncio",
        "pathlib",
        "abc",
        "enum",
        "heapq",
        "bisect",
        "copy",
        "io",
        "contextlib",
        "traceback",
        "warnings",
        "uuid",
        "logging",
        "subprocess",
        "tempfile",
        "shutil",
        "textwrap",
        "operator",
        "statistics",
        "decimal",
        "fractions",
        "queue",
        "socket",
        "struct",
        "hashlib",
        "base64",
        "argparse",
    }
    # 标准库模块名直接并进来：``from __future__ import annotations`` 曾经被当成
    # "被测模块"，于是测试文件被命名成 ``test___future__.py``，pytest 收集必失败。
    | set(getattr(sys, "stdlib_module_names", frozenset()))
)

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")

_LANGUAGE_SUFFIX = {
    "python": ".py",
    "python3": ".py",
    "py": ".py",
    "javascript": ".js",
    "js": ".js",
    "typescript": ".ts",
    "ts": ".ts",
    "sql": ".sql",
    "bash": ".sh",
    "sh": ".sh",
    "shell": ".sh",
    "json": ".json",
    "yaml": ".yaml",
    "yml": ".yml",
    "text": ".txt",
    "txt": ".txt",
}

# 只有 Python 产物能被 pytest 直接执行；其他语言落盘但不参与执行
PYTHON_SUFFIXES = (".py",)


class ArtifactError(ValueError):
    """产物无法还原成文件（例如空产物、文件名非法）。"""


class NoCodeArtifact(ArtifactError):
    """产物里没有任何 Python 代码块——不是"还原失败"，而是"没代码可验"。

    纯文字类任务（写说明、写文档）会走到这里。沙箱据此跳过执行并把结论
    标成"不适用"，而不是当成校验失败把它推进修复回环——否则文字任务永远
    满足不了"pytest 全绿"，只会把修复轮次耗尽。
    """


def extract_blocks(text: str) -> list[tuple[str, str]]:
    """把产物拆成 ``[(language, code)]``。

    实测见过三种产物形态，按优先级识别：

    1. **markdown 围栏**——`` ```python ... ``` ``，多块即多文件；
    2. **文件名标签行**——``safe_divide.py:`` 单独一行，下一段代码属于它。
       DeepSeek 在提示词要求"给出多个文件"时就是这种格式，没有围栏也没有
       ``# path:``，只按裸源码处理会把两个文件粘成一个，pytest 必然报错；
       具体认哪几种写法见 ``_split_by_filename_labels``；
    3. **裸源码**——整段作为一个 Python 文件。
    """
    if not text or not text.strip():
        raise ArtifactError("产物为空，无法还原为文件")

    blocks = [(lang.lower(), code) for lang, code in _FENCE_RE.findall(text)]
    if blocks:
        return blocks

    labelled = _split_by_filename_labels(text)
    if labelled:
        return labelled
    return [("python", text)]


def _split_by_filename_labels(text: str) -> list[tuple[str, str]]:
    """按文件名标签行切块；识别不到两个以上标签就当没这格式。

    要求至少两个标签才认定是该格式：只有一个的话，更可能是裸源码里恰好有
    一行形似文件名的语句，误切会把代码拆坏。

    实测模型用过四种等价写法，统一处理：

    1. ``safe_divide.py:``（冒号标签）；
    2. ``# === safe_divide.py ===``（注释横幅）；
    3. ``intervals_merge.py`` 下面跟一整行 ``-----``（RST 式下划线标题）——
       这种既没有冒号也不在注释里，只按前两种识别会把两个文件粘成一个；
    4. ``文件：safe_divide.py``（标签词前置，冒号在文件名前面）；
    5. ``# path: safe_divide.py``（独占一行的路径声明）。
    """
    lines = text.splitlines()
    marks: list[tuple[int, str, int]] = []  # (标签行号, 文件名, 标签占几行)
    prose_starts: list[int] = []  # 纯说明小节的起始行（不是文件名）
    for index, line in enumerate(lines):
        name = (
            _label_name(line)
            or _banner_name(line)
            or _labelled_name(line)
            or _path_decl_name(line)
        )
        if name:
            marks.append((index, name, 1))
            continue
        underlined = _underlined_name(lines, index)
        if underlined:
            marks.append((index, underlined, 2))
            continue
        if _section_name(line):
            prose_starts.append(index)

    if len(marks) < 2:
        return []

    blocks: list[tuple[str, str]] = []
    for order, (line_no, name, span) in enumerate(marks):
        end = marks[order + 1][0] if order + 1 < len(marks) else len(lines)
        # 文件代码后面常跟一段「=== 运行方式 ===」之类的说明，那不是代码，
        # 留下来会让 pytest 直接 SyntaxError。在第一个说明小节处截断。
        for start in prose_starts:
            if line_no < start < end:
                end = start
                break
        code = "\n".join(lines[line_no + span : end]).strip("\n")
        if not code.strip():
            continue
        suffix = Path(name).suffix.lower()
        lang = next((k for k, v in _LANGUAGE_SUFFIX.items() if v == suffix), "python")
        # 把文件名当成显式路径声明塞回去，后面 _hint_name 才能取到准名字
        blocks.append((lang, f"# path: {name}\n{code}"))
    return blocks


# 标签行前面常带一句人话（"已创建 "、"下面是 "），但不会带这些代码符号。
_CODE_PUNCT = set("=(){}[]\"'`")

# 代码语句里必然出现的词。实测踩过：``if lease.state is LeaseState.RESERVED:``
# 被当成文件标签，源码被腰斩、还多出 ``LeaseState.RESERVED`` 这种垃圾文件。
# 前缀里出现这些词就判定"这是代码，不是标签"。
_CODE_KEYWORDS = (
    " is ",
    " not ",
    " and ",
    " or ",
    " in ",
    " if ",
    " elif ",
    " else",
    " for ",
    " while ",
    " return",
    " assert ",
    " except",
    " raise ",
    " with ",
    " lambda ",
    " case ",
    " pass",
    " break",
    " continue",
    " yield ",
    " del ",
    " global ",
    " None",
    " True",
    " False",
    "==",
    "!=",
    ">=",
    "<=",
    ":=",
)


def _plausible_filename(name: str) -> bool:
    """判断 ``name`` 长得像文件名（而不是 ``LeaseState.RESERVED`` 这类代码片段）。

    真正的后缀是小写字母（``py`` / ``json`` / ``yml`` / ``rs``）；枚举成员、
    常量名是整段大写的，靠这条就能挡掉。大写但确实常见的后缀（``MD``）
    走白名单放行，避免误伤。
    """
    candidate = (name or "").strip()
    if not candidate or "." not in candidate:
        return False
    stem, _dot, suffix = candidate.rpartition(".")
    if not stem or not suffix:
        return False
    if not suffix.isalpha() or len(suffix) > 8:
        return False
    if suffix.islower():
        return True
    known = {value.lstrip(".") for value in _LANGUAGE_SUFFIX.values()} | {"md"}
    return suffix.lower() in known


def _looks_like_code(line: str) -> bool:
    """粗判这一行是 Python 语句而不是"文件名标签行"。

    宁可漏判一个畸形标签（退回裸源码处理，最多被切成一个文件），也不要误判
    一行代码（会把源码腰斩，还凭空造出 ``LeaseState.RESERVED`` 这种文件）。
    """
    if any(ch in _CODE_PUNCT for ch in line):
        return True
    padded = f" {line.strip()} "
    return any(word in padded for word in _CODE_KEYWORDS)

# RST 式下划线标题：``intervals_merge.py`` 单独一行，下一行整行 ``-----``
_UNDERLINED_TITLE_RE = re.compile(r"^[ \t]*`?([A-Za-z0-9_][A-Za-z0-9_.\-/]*\.[A-Za-z0-9]{1,8})`?[ \t]*$")
_UNDERLINE_RE = re.compile(r"^[ \t]*([=\-~^_*])\1{2,}[ \t]*$")

# 非文件名的说明性小节标题：``=== 运行方式 ===`` / ``--- 依赖 ---``。
# 中间要求至少一个字符，且不能含空白、句点或任何装饰符——否则纯下划线
# ``------`` 也会被当成小节标题，把 RST 式标题下面的代码整块截掉。
_SECTION_TITLE_RE = re.compile(
    r"^[ \t]*[=\-*_]{3,}[ \t]*([^\s=*\-.~^_][^\s=*\-.~^_]{0,30})[ \t]*[=\-*_]{3,}[ \t]*$"
)


def _label_name(line: str) -> str:
    """判断一行是不是"文件名标签行"，是则返回文件名。

    实测两种写法都存在：``safe_divide.py:`` 独占一行，或
    ``已创建 safe_divide.py：``（中文冒号 + 前缀说明）。前缀里一旦出现
    ``=`` ``(`` 引号之类的代码符号，就认为它是代码而不是标签。

    实测还踩过更隐蔽的一种：``if lease.state is LeaseState.RESERVED:``
    前缀里没有任何符号，文件名位置又是一个合法的 ``X.Y`` 形态，于是整行被
    当成标签，源码从中间被切开、多出 ``LeaseState.RESERVED`` 这种垃圾文件。
    所以这里叠三道检查：代码符号、代码关键字、后缀必须像真扩展名。
    """
    match = _FILENAME_LABEL_RE.match(line)
    if not match:
        return ""
    prefix = match.group(1).strip()
    name = match.group(2)
    if any(ch in _CODE_PUNCT for ch in prefix):
        return ""
    if _looks_like_code(prefix):
        return ""
    if not _plausible_filename(name):
        return ""
    return name


def _banner_name(line: str) -> str:
    """横幅式的文件名：``# === intervals_merge.py ===`` 或裸写的 ``=== x.py ===``。

    和标签行一样是"一个文件一段"的分隔符，只是外面裹了一层装饰符。裸横幅
    不带注释符，实测模型首轮产物就这么写；两条规则都只认**独占一行**且两侧
    都有装饰符的写法，避免把普通代码/注释里的文件名误判成分隔。
    """
    for pattern in (_FILENAME_BANNER_RE, _BARE_BANNER_RE):
        match = pattern.match(line)
        if match:
            return match.group(1) if _plausible_filename(match.group(1)) else ""
    return ""


def _path_decl_name(line: str) -> str:
    """``# path: a.py`` 这种块内路径声明，也当成文件分隔符。

    这条以前只被 ``_hint_name`` 用来"给单个块取名"，不参与切块。实测模型
    交付多文件时就用它分隔（``_deliver.txt`` 里两个 ``# path:`` 各起一个文件），
    不参与切块会把源码和测试粘成一个文件，pytest 收集必失败。

    只认**独占一行**的注释式声明；``x = "# path: a.py"`` 这类字符串不算。
    """
    match = _PATH_HINT_RE.match(line)
    if not match:
        return ""
    name = match.group(1).strip().strip("\"'`")
    return name if _plausible_filename(name) else ""


def _underlined_name(lines: list[str], index: int) -> str:
    """RST 式下划线标题：``intervals_merge.py`` 下面跟一整行 ``-----``。

    这种写法既没有冒号也不在注释里，实测 DeepSeek 也用过，只按前两种识别会
    把两个文件粘成一个。要求**下一行整行都是同一个装饰符且至少 3 个**，
    普通代码里很难出现这种行。
    """
    if index + 1 >= len(lines):
        return ""
    if not _UNDERLINE_RE.match(lines[index + 1]):
        return ""
    match = _UNDERLINED_TITLE_RE.match(lines[index])
    if not match:
        return ""
    return match.group(1) if _plausible_filename(match.group(1)) else ""


def _labelled_name(line: str) -> str:
    """标签词前置的写法：``文件：idempotency_text.py`` / ``File: x.py``。

    和 ``x.py:`` 的区别在于冒号的位置——这里的冒号在文件名**前面**，行末没有
    冒号，也没有任何横幅装饰。实测 DeepSeek 交付文字类任务（散文里夹代码）时
    就这么写，漏认会把两个文件粘成一个，pytest 收集直接 UnicodeEncode 型
    SyntaxError（第 1 行是中文散文）。
    """
    match = _LABELLED_NAME_RE.match(line)
    if not match:
        return ""
    return match.group(1) if _plausible_filename(match.group(1)) else ""


def _section_name(line: str) -> bool:
    """判断一行是不是**非文件名的说明性小节标题**，如 ``=== 运行方式 ===``。

    模型交完代码经常再附一段说明（怎么跑、依赖什么），用横幅式的小标题隔开。
    它没有扩展名，所以不会进 ``marks``；但若不截掉，这段说明就会留在上一个
    文件的代码里，pytest 收集时直接 SyntaxError。

    判据是"整行被同一个装饰符包住，且中间不像文件名"——装饰符至少 3 个、
    两侧都有，中间不含空白与代码符号（``运行方式`` 可以，``x.py`` 不行）。
    """
    match = _SECTION_TITLE_RE.match(line)
    return bool(match)


def _hint_name(code: str) -> str:
    match = _PATH_HINT_RE.search(code)
    return match.group(1).strip() if match else ""

def safe_filename(name: str) -> str:
    """校验并归一文件名，拒绝空名、路径分隔符与 ``..`` 穿越。

    允许 ``pkg/mod.py`` 这类带目录的写法（模型常带包名），但只保留最后一段：
    所有文件都平铺在沙箱工作目录里。形如 ``../x.py`` 的**穿越尝试**直接拒绝，
    不做"悄悄抹平"处理——真出现这种名字，说明产物不可信，应该报错而不是猜。
    """
    candidate = (name or "").strip()
    # 引号包裹的名字很常见（``# path: "utils.py"``），剥干净再看
    while candidate and candidate[0] in "\"'`":
        candidate = candidate[1:].lstrip()
    while candidate and candidate[-1] in "\"'`":
        candidate = candidate[:-1].rstrip()
    if not candidate:
        raise ArtifactError("文件名为空")

    parts = [part for part in candidate.replace("\\", "/").split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise ArtifactError(f"非法文件名（疑似路径穿越）：{name!r}")

    candidate = parts[-1]
    if candidate in (".", "..") or ".." in candidate:
        raise ArtifactError(f"非法文件名（疑似路径穿越）：{name!r}")
    if not _SAFE_NAME_RE.match(candidate):
        raise ArtifactError(f"文件名含非法字符：{name!r}")
    return candidate


def _is_test_code(code: str) -> bool:
    return "def test_" in code or "import pytest" in code or "from pytest" in code


def _imported_modules(code: str) -> list[str]:
    names = [m.split(".")[0] for m in _FROM_IMPORT_RE.findall(code)]
    names += [m.split(".")[0] for m in _PLAIN_IMPORT_RE.findall(code)]
    seen: list[str] = []
    for name in names:
        if name and name not in _NON_MODULE_NAMES and name not in seen:
            seen.append(name)
    return seen


def plan_files(text: str, *, allow_non_python: bool = False) -> dict[str, str]:
    """把产物规划成 ``{文件名: 源码}``。

    ``allow_non_python=False``（默认）时，非 Python 块会被跳过：pytest 跑不了
    它们，混进去只会让"文件写进去了但测试没跑"看起来像成功。
    """
    blocks = extract_blocks(text)
    if not allow_non_python:
        blocks = [
            (lang, code)
            for lang, code in blocks
            if lang in ("", "python", "python3", "py") or _is_test_code(code)
        ]
    if not blocks:
        raise NoCodeArtifact("产物里没有可执行的 Python 代码块")

    test_blocks: list[tuple[int, str, str, str]] = []  # (序号, 语言, 代码, 显式名)
    source_blocks: list[tuple[int, str, str, str]] = []
    for index, (lang, code) in enumerate(blocks):
        hint = _hint_name(code)
        if _is_test_code(code):
            test_blocks.append((index, lang, code, hint))
        else:
            source_blocks.append((index, lang, code, hint))

    files: dict[str, str] = {}

    def _claim(name: str, code: str, order: int) -> None:
        """占一个文件名；已被占则加 ``_dupN`` 后缀，绝不静默覆盖。"""
        if name in files:
            stem, dot, suffix = name.rpartition(".")
            base = f"{stem}_dup{order + 1}" if dot else f"{name}_dup{order + 1}"
            name = f"{base}.{suffix}" if dot else base
        files[name] = code

    # 1) 源码块：显式名优先，其次用测试块 import 到的模块名
    imported: list[str] = []
    for _i, _lang, code, _hint in test_blocks:
        for module in _imported_modules(code):
            if module not in imported:
                imported.append(module)

    source_names: list[str] = []
    for order, (_index, lang, code, hint) in enumerate(source_blocks):
        suffix = _LANGUAGE_SUFFIX.get(lang, ".py")
        if hint:
            name = safe_filename(hint)
        elif len(source_blocks) == 1 and imported:
            name = safe_filename(f"{imported[0]}{suffix}")
        elif len(source_blocks) == 1 and suffix == ".py":
            name = "solution.py"
        else:
            name = safe_filename(f"module_{order + 1}{suffix}")
        source_names.append(name)
        _claim(name, code, order)

    # 2) 测试块：显式名优先，否则 test_<被测模块>.py；被测模块推不出来时
    #    退回 test_<源码文件名>.py——原名 ``test_solution.py`` 会和源码的
    #    ``solution.py`` 不相干，看着像"跑的是另一个模块"。
    for order, (_index, lang, code, hint) in enumerate(test_blocks):
        if hint:
            name = safe_filename(hint)
        elif imported and order < len(imported):
            name = safe_filename(f"test_{imported[order]}.py")
        elif imported:
            name = safe_filename(f"test_{imported[0]}_{order + 1}.py")
        elif source_names:
            stem = Path(source_names[0]).stem
            suffix = "" if order == 0 else f"_{order + 1}"
            name = safe_filename(f"test_{stem}{suffix}.py")
        else:
            name = safe_filename(f"test_solution{'' if order == 0 else f'_{order + 1}'}.py")
        _claim(name, code, order)

    if not files:
        raise ArtifactError("产物里没有任何可落盘的文件")
    return files


def iter_python_files(files: Iterable[str]) -> list[str]:
    return [name for name in files if name.endswith(PYTHON_SUFFIXES)]


# 行首的 Python 结构关键字。裸文本散文几乎不会出现在第 0 列写 ``def `` 的情况，
# 而真实源码基本都会。用来区分"产物是代码"与"产物是说明文字"。
_PYTHON_STRUCTURE_RE = re.compile(
    r"^(?:async[ \t]+def|def|class|import|from[ \t]+\w+[ \t]+import"
    r"|@\w|if[ \t]+__name__[ \t]*==)",
    re.M,
)


def looks_like_python(text: str) -> bool:
    """粗判一段文本是不是 Python 代码（而不是散文/说明）。"""
    return bool(_PYTHON_STRUCTURE_RE.search(text or ""))


def has_test_files(files: Iterable[str]) -> bool:
    """判断规划出来的文件里有没有 pytest 能收集的测试文件。"""
    for name in files:
        stem = Path(name).stem.lower()
        if stem.startswith("test_") or stem.endswith("_test"):
            return True
    return False


__all__ = [
    "ArtifactError",
    "NoCodeArtifact",
    "extract_blocks",
    "has_test_files",
    "iter_python_files",
    "looks_like_python",
    "plan_files",
    "safe_filename",
]
