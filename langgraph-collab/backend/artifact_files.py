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

落盘模式（``layout``）决定了"声明路径里的目录层级"怎么处理，两种语义都由本模块
的 :func:`plan_files` 决定，落盘阶段只照着键名写文件：

* ``flat``：只保留最后一段（``pkg/mod.py`` → ``mod.py``），所有文件平铺在同一
  工作目录里。这是历史口径；
* ``package_tree``：保留声明的相对路径（``pkg/mod.py`` → ``pkg/mod.py``），逐段
  校验后按目录落盘，并给每个含 Python 文件的目录补齐 ``__init__.py``。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path, PurePosixPath
from typing import Iterable

# ```python\n...\n``` ：语言标记可为空，也允许 py / python3 等写法。
# 收尾围栏必须与开启围栏同字符（``` 或 ~~~），否则一个正文里出现 ``` 的
# ~~~ 块会被提前截断。
#
# 两条围栏都锚在**行首**（``re.M`` 下 ``^`` 才按行生效）：开启行前面只能是空白，
# 闭合行必须独占一行。不锚的话，字符串字面量里那行 ``s = "```"`` 会被当成闭合
# 围栏提前切分，源码从中间断成两块。
_FENCE_RE = re.compile(
    r"^[ \t]*(?P<fence>```|~~~)(?P<lang>[A-Za-z0-9_+.-]*)[ \t]*\r?\n"
    r"(?P<body>.*?)\r?\n?[ \t]*(?P=fence)[ \t]*$",
    re.S | re.M,
)

# 粘连围栏：闭合围栏后面**紧跟**下一个开启围栏（`` ``` ```python `` 写成一行）。
# 行首锚定后这种写法不再能被识别，所以在切块前先把它拆成两行——只加一个换行，
# 不动任何内容，行的语义也没变。
_JAMMED_FENCE_RE = re.compile(r"(?P<fence>```|~~~)(?=(?:```|~~~))")


def _normalize_jammed_fences(text: str) -> str:
    """把粘连在同一行的两个围栏拆成两行，返回新文本。

    行首锚定要求闭合围栏独占一行；实测（既有用例）里存在 `` ```json ... ``` ```python ... `` `` 这种
    闭合与开启写在同一行的产物，不拆就会把两个围栏并成一个、把后一段代码吞进前一段。
    拆分只影响围栏，不再被识别为围栏的普通文本原样保留。
    """
    if not text:
        return text
    return _JAMMED_FENCE_RE.sub(lambda m: m.group("fence") + "\n", text)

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

PYTHON_LANGS = frozenset({"python", "python3", "py"})
# 向后兼容的私有别名（模块内部旧引用）
_PYTHON_LANGS = PYTHON_LANGS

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

    块内路径的优先级：**围栏内显式 ``# path:`` > 紧邻标签行继承 > 默认命名**。
    第 1 步以前只取围栏本体，围栏外那行 ``configs/pipeline_config.json:`` 被整行
    丢掉，数据文件于是退化成 ``module_1.json``——内容对、名字对不上。现在由
    :func:`_fence_blocks` 把那行继承进块首。
    """
    if not text or not text.strip():
        raise ArtifactError("产物为空，无法还原为文件")

    blocks = _fence_blocks(text)
    if blocks and not any(_is_python_like(lang, code) for lang, code in blocks):
        # 围栏块里既没有 Python / 测试代码，也没有路径标签——这种"全是别的语言的
        # 围栏"的产物，说明模型把命令或配置放进了围栏、把真正的 Python 代码写在
        # 围栏外。直接返回围栏块会把围栏外的代码整段丢掉，把 bash 命令当成产物
        # 内容。这里先把这些非 Python 围栏剥掉，再按无围栏文本重新分流。
        remainder = _strip_non_python_fences(text)
        if remainder.strip():
            labelled = _split_by_filename_labels(remainder)
            if labelled:
                return labelled
            if looks_like_python(remainder):
                return [("python", remainder)]
        # 剥完什么都不剩（纯 bash 产物）：原样返回围栏块，让上层按"无代码可跑"
        # 处理，而不是凭空造出一个 solution.py。
        return blocks
    if blocks:
        return blocks

    labelled = _split_by_filename_labels(text)
    if labelled:
        return labelled
    return [("python", text)]


def _is_python_like(lang: str, code: str) -> bool:
    """这个围栏块是不是"Python 侧"的内容：Python 语言、测试代码或带路径标签。

    带路径标签的也归进来：``configs/pipeline_config.json`` 这种数据块的路径声明
    必须被继承到块首（见 :func:`_fence_blocks`），剥掉围栏就等于丢掉路径。
    """
    if lang in PYTHON_LANGS or lang == "":
        return True
    if is_test_code(code):
        return True
    return bool(hint_name(code))


def _strip_non_python_fences(text: str) -> str:
    """把"Python 侧"之外的围栏整段删掉，其余文本原样保留。

    只删围栏块本身（连同它的语言行与闭合行）。用途只有一个：全是非 Python
    围栏的产物回落到无围栏文本解析前，先把这些围栏去掉，避免它们被
    :func:`_split_by_filename_labels` 或裸源码兜底当成代码吞进去。
    """
    normalized = _normalize_jammed_fences(text)
    spans: list[tuple[int, int]] = []
    for match in _FENCE_RE.finditer(normalized):
        if _is_python_like(match.group("lang").lower(), match.group("body")):
            continue
        spans.append((match.start(), match.end()))
    if not spans:
        return normalized
    pieces: list[str] = []
    cursor = 0
    for start, end in spans:
        pieces.append(normalized[cursor:start])
        cursor = end
    pieces.append(normalized[cursor:])
    return "".join(pieces)


def _fence_blocks(text: str) -> list[tuple[str, str]]:
    """按 ``_FENCE_RE`` 切围栏块，并把紧邻标签行继承成块内路径声明。

    继承下来的路径以 ``# path: <name>`` 放在块首，和
    :func:`_split_by_filename_labels` 的做法一致——下游 ``_hint_name`` 只认这种
    块内声明，两条入口因此共用同一套取名逻辑。

    用 ``finditer`` 而不是 ``findall`` 是为了拿到 ``match.start()``：只有知道围栏
    开启行在原文里的位置，才能回看它前面那一行。``findall`` 在命名组下返回的是
    按组名排序的 tuple，既拿不到位置，元素个数也和原来的 2 元组不同。

    单次消费是天然的：回看窗口只取围栏前最后一个非空行，下一个围栏的前缀重新
    计算，前一个标签不会漏到后面的围栏里；中间夹一行普通文本时
    :func:`_label_before` 认不出标签，自然不继承。

    围栏内**已有** ``# path:`` 时不做继承——显式声明优先，覆盖标签行。
    越界标签由 :func:`_label_before` 里的 ``safe_relative_path`` 抛错，不静默落盘。
    """
    blocks: list[tuple[str, str]] = []
    normalized = _normalize_jammed_fences(text)
    for match in _FENCE_RE.finditer(normalized):
        lang = match.group("lang").lower()
        body = match.group("body")
        if not _hint_name(body):
            label = _label_before(normalized[: match.start()])
            if label:
                body = f"# path: {label}\n{body}"
        blocks.append((lang, body))
    return blocks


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


# 标签行候选只允许这些字符：路径、文件名与目录分隔符。
# 用"只认 ASCII 路径字符"这一条就能把 ``注意以下事项：`` 这类自然语言挡在外面，
# 比事后过滤"像不像句子"可靠——中文句子几乎不可能整行都是这些字符。
_PATHISH_RE = re.compile(r"^[A-Za-z0-9_.\-/\\]+$")

# 盘符开头的绝对路径（``C:/x.py``）含冒号，过不了上面那条字符白名单。
# 单独认一下：让这种标签**被认成路径**再交给 ``safe_relative_path`` 报错，
# 而不是因为"看起来不像路径"被静默跳过——跳过等于把越界声明当成没有声明。
_DRIVE_PATH_RE = re.compile(r"^[A-Za-z]:[\\/]")

# 不带目录的单文件名，必须落在这个白名单扩展名里才算标签；
# 否则 ``LeaseState.RESERVED:`` 这种枚举成员（后缀是个大写词）也会被认进来。
_LABEL_EXTENSIONS = frozenset(
    {
        ".py", ".pyw", ".pyi",
        ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".env",
        ".txt", ".md", ".rst", ".sh", ".bash", ".zsh", ".ps1", ".bat",
        ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".vue", ".svelte",
        ".sql", ".rs", ".go", ".java", ".kt", ".c", ".h", ".cc", ".hpp", ".cpp",
        ".cs", ".rb", ".php", ".swift", ".scala", ".lua", ".r",
        ".html", ".css", ".scss", ".xml", ".csv", ".tsv", ".lock", ".gitignore",
    }
)


def _path_label(line: str) -> str:
    """把"独立标签行"读成声明路径；读不出干净路径就返回空串。

    ``configs/pipeline_config.json:`` / ``src/pkg/helper.py：`` /
    ``\\`src/pkg/helper.py\\`:`` 都是要认的写法：剥掉首尾空白与可选包裹符
    （反引号、引号）后，行尾必须是**单个**半角 ``:`` 或全角 ``：``。

    三道收敛条件，都是为了不把说明性冒号句当成路径：

    * 左侧再出现冒号就丢弃——``说明：如下：`` 只看行尾也满足"以冒号结尾"；
    * 左侧必须是纯 ASCII 路径字符——``注意以下事项：`` 一句话就被挡掉；
    * 不带目录时后缀必须在 :data:`_LABEL_EXTENSIONS` 里。

    这里**不做**路径安全判决，只判"像不像路径"：合法的穿越/绝对路径要交给
    :func:`safe_relative_path` 抛错，而不是在这里被悄悄当成"不是标签"跳过——
    跳过等于把模型的越界声明静默改写成合法文件名落盘。
    """
    text = (line or "").strip()
    # 包裹符可能在冒号外面（``\\`a.py\\`:``）也可能在冒号里面（``"a.py":``），两头都剥
    while text and text[0] in "`\"'":
        text = text[1:].strip()
    if not text or text[-1] not in ":：":
        return ""
    stem = text[:-1].strip()
    while stem and stem[-1] in "`\"'":
        stem = stem[:-1].strip()
    if not stem:
        return ""
    if _DRIVE_PATH_RE.match(stem):
        # 盘符路径原样返回，交给 ``safe_relative_path`` 报"禁止绝对路径"
        return stem
    if ":" in stem or "：" in stem:
        return ""
    if not _PATHISH_RE.match(stem):
        return ""
    if "/" not in stem and "\\" not in stem:
        # 无目录时必须有"像配置/代码"的后缀。``.env`` / ``.gitignore`` 这类点开头
        # 的文件 ``Path.suffix`` 取不到（返回空串），所以再按整名比一次。
        if Path(stem).suffix.lower() not in _LABEL_EXTENSIONS and stem.lower() not in _LABEL_EXTENSIONS:
            return ""
    return stem


def _label_before(prefix: str) -> str:
    """取围栏**前面紧邻**的标签行路径；没有就返回空串。

    ``prefix`` 是围栏开启行之前的全部文本。只回看最后一个非空行，且中间最多
    允许 1 个纯空行——这是"紧邻"的定义。两条空行以上说明标签行已经属于上一段
    叙述，不再是这个围栏的标题，宁可漏认也不跨段继承。

    认出来的路径立刻过 :func:`safe_relative_path`：越界就抛 ``ArtifactError``，
    不静默落成合法文件。
    """
    lines = prefix.splitlines()
    index = len(lines) - 1
    blanks = 0
    while index >= 0 and not lines[index].strip():
        blanks += 1
        index -= 1
    if index < 0 or blanks > 1:
        return ""
    name = _path_label(lines[index])
    if not name:
        return ""
    return safe_relative_path(name)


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


def safe_relative_path(name: str) -> str:
    """校验并归一"相对路径"，保留目录层级（``package_tree`` 模式专用）。

    与 :func:`safe_filename` 的区别只在**是否丢掉目录**：这里逐段校验后原样
    拼回 ``a/b/c.py``，让落盘阶段能按声明层级建目录。安全性要求不降级：

    * 任何一段是 ``..``／空段／``.`` 之外的异常写法都拒绝；
    * 绝对路径（以 ``/`` 开头，或 Windows 的 ``C:``／``\\\\server`` 形式）拒绝，
      否则拼到工作目录上会整段脱离沙箱；
    * 每段仍然过 ``_SAFE_NAME_RE`` 白名单。

    只做"校验 + 归一"，不创建任何目录——建目录是落盘阶段的职责。
    """
    candidate = (name or "").strip()
    while candidate and candidate[0] in "\"'`":
        candidate = candidate[1:].lstrip()
    while candidate and candidate[-1] in "\"'`":
        candidate = candidate[:-1].rstrip()
    if not candidate:
        raise ArtifactError("文件名为空")

    normalized = candidate.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise ArtifactError(f"禁止绝对路径落盘：{name!r}")

    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts:
        raise ArtifactError(f"非法文件名（疑似路径穿越）：{name!r}")
    if any(part == ".." for part in parts):
        raise ArtifactError(f"非法文件名（疑似路径穿越）：{name!r}")

    for part in parts:
        if part in (".", "..") or ".." in part:
            raise ArtifactError(f"非法文件名（疑似路径穿越）：{name!r}")
        if not _SAFE_NAME_RE.match(part):
            raise ArtifactError(f"文件名含非法字符：{name!r}")
    return "/".join(parts)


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


LAYOUT_FLAT = "flat"
LAYOUT_PACKAGE_TREE = "package_tree"
LAYOUTS = (LAYOUT_FLAT, LAYOUT_PACKAGE_TREE)


def normalize_layout(layout: str | None) -> str:
    """把配置里的落盘模式归一成 ``flat``／``package_tree``。

    认不出来的值不是"静默退回 flat"——那会让配置写错的人以为包层级生效了，
    实际仍在压平，最终在 pytest 收集阶段才炸。这里直接报错。
    """
    text = (layout or "").strip().lower()
    if not text:
        return LAYOUT_FLAT
    if text not in LAYOUTS:
        raise ArtifactError(f"未知的落盘模式：{layout!r}（可选 {', '.join(LAYOUTS)}）")
    return text


def _strip_path_decl(code: str, hint: str) -> str:
    """把块内那行路径声明从**非 Python** 代码里删掉。

    ``# path: x.json`` 对 Python 是无害注释（保留原样，行号也不动）；但对 JSON
    就是非法字符——沙箱把这个块原样写成 ``configs/pipeline_config.json`` 后，
    下游 ``json.loads`` 立刻 ``Expecting value``。实测在 A 侧
    ``i2v-orchestrator`` 的隔离联调里就是这样：文件落对了，内容却不再是合法 JSON。

    只删"认出来的那一行"，其余内容一字不动。
    """
    if not hint:
        return code
    lines = code.splitlines(keepends=True)
    pattern = re.compile(
        r"^[ \t]*(?:#|//|--|;)[ \t]*(?:path|file|filename|name)[ \t]*[:=][ \t]*(\S+)[ \t]*$",
        re.I,
    )
    kept = []
    removed = False
    for line in lines:
        match = pattern.match(line.rstrip("\r\n"))
        if match and not removed and match.group(1).strip().strip("\"'`") == hint.strip().strip("\"'`"):
            removed = True
            continue
        kept.append(line)
    return "".join(kept) if removed else code


def plan_files(
    text: str,
    *,
    allow_non_python: bool = False,
    layout: str = LAYOUT_FLAT,
) -> dict[str, str]:
    """把产物规划成 ``{相对路径: 源码}``。

    ``allow_non_python=False``（默认）时，非 Python 块会被跳过：pytest 跑不了
    它们，混进去只会让"文件写进去了但测试没跑"看起来像成功。

    ``layout`` 决定声明路径里的目录层级怎么处理（这是**语义契约**，两种模式
    对同一个产物会给出不同的键名集合）：

    * ``flat``：只留最后一段，全部平铺到一个工作目录——历史口径；
    * ``package_tree``：保留层级，按声明路径逐级落盘；含 Python 文件的目录
      自动补 ``__init__.py``（pytest 默认的 prepend 导入模式下，两个不同目录下
      的同名测试文件会 ``import file mismatch`` 直接中断收集，补齐包层级是让
      "同名文件互不覆盖"真正成立的必要条件）。
    """
    mode = normalize_layout(layout)
    validator = safe_relative_path if mode == LAYOUT_PACKAGE_TREE else safe_filename

    blocks = extract_blocks(text)
    if allow_non_python:
        # 只放行**认得出来**的非 Python 语言。``_LANGUAGE_SUFFIX`` 里没有的语言
        # 会走 ``get(lang, ".py")`` 兜底成 ``.py``——把一段 Rust/JSX 写进
        # ``module_1.py``，pytest 收集阶段会立刻 SyntaxError，错误指向的还是
        # 一个模型从没写过的文件名。这种情况按"不可执行语言"跳过，不猜后缀。
        blocks = [
            (lang, code)
            for lang, code in blocks
            if lang == "" or lang in _PYTHON_LANGS or lang in _LANGUAGE_SUFFIX or _is_test_code(code)
        ]
    else:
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
        """占一个相对路径；已被占则加 ``_dupN`` 后缀，绝不静默覆盖。"""
        if name in files:
            parent, _, base = name.rpartition("/")
            stem, dot, suffix = base.rpartition(".")
            renamed = f"{stem}_dup{order + 1}" if dot else f"{base}_dup{order + 1}"
            renamed = f"{renamed}.{suffix}" if dot else renamed
            name = f"{parent}/{renamed}" if parent else renamed
        if not name.endswith(PYTHON_SUFFIXES):
            # 非 Python 文件里的 ``# path:`` 不是注释而是语法垃圾，落盘前摘掉
            code = _strip_path_decl(code, hint_name(code))
        files[name] = code

    # 1) 源码块：显式名优先，其次用测试块 import 到的模块名
    imported: list[str] = []
    for _i, _lang, code, _hint in test_blocks:
        for module in _imported_modules(code):
            if module not in imported:
                imported.append(module)

    source_names: list[str] = []
    # "只有一个源码模块"的推断只看 **Python** 源码块：数据文件（``.json`` / ``.sql``）
    # 混进产物时，它的存在不该改变 Python 模块的命名——否则一份
    # "solution.py + configs/cfg.json" 的产物会从 ``solution.py`` 退化
    # 成 ``module_1.py``，而那份 json 本来只是数据。
    python_source_count = sum(
        1 for _i, lang, _code, _hint in source_blocks if lang in _PYTHON_LANGS or lang == ""
    )
    for order, (_index, lang, code, hint) in enumerate(source_blocks):
        suffix = _LANGUAGE_SUFFIX.get(lang, ".py")
        sole_python_source = python_source_count == 1 and suffix == ".py"
        if hint:
            name = validator(hint)
        elif sole_python_source and imported:
            name = validator(f"{imported[0]}{suffix}")
        elif sole_python_source:
            name = "solution.py"
        else:
            name = validator(f"module_{order + 1}{suffix}")
        source_names.append(name)
        _claim(name, code, order)

    # 2) 测试块：显式名优先，否则 test_<被测模块>.py；被测模块推不出来时
    #    退回 test_<源码文件名>.py——原名 ``test_solution.py`` 会和源码的
    #    ``solution.py`` 不相干，看着像"跑的是另一个模块"。
    #
    #    自动命名只在源码名**没有目录层级**时沿用整名；带层级时取最后一段，
    #    因为 ``test_pkg/mod.py`` 不是合法模块名。
    for order, (_index, lang, code, hint) in enumerate(test_blocks):
        if hint:
            name = validator(hint)
        elif imported and order < len(imported):
            name = validator(f"test_{imported[order]}.py")
        elif imported:
            name = validator(f"test_{imported[0]}_{order + 1}.py")
        elif source_names:
            stem = PurePosixPath(source_names[0]).stem
            suffix = "" if order == 0 else f"_{order + 1}"
            name = validator(f"test_{stem}{suffix}.py")
        else:
            name = validator(f"test_solution{'' if order == 0 else f'_{order + 1}'}.py")
        _claim(name, code, order)

    if not files:
        raise ArtifactError("产物里没有任何可落盘的文件")

    if mode == LAYOUT_PACKAGE_TREE:
        _add_package_inits(files)
    return files


def _add_package_inits(files: dict[str, str]) -> None:
    """给每个"直接含 ``.py`` 文件"的目录补 ``__init__.py``（只补不覆盖）。

    只补"直接含 .py"的那一层，不补它的祖先：``a/b/mod.py`` 需要 ``a/b/__init__.py``，
    但 ``a/`` 若不含 .py 就不需要——pytest 的 prepend 模式只要求 `basename` 相同的
    测试文件处在各自的包里，多余的中间层 ``__init__.py`` 反而会把
    ``a`` 整体变成包、改变已经跑通的导入路径。
    """
    package_dirs: set[str] = set()
    for name in files:
        # 只看 .py：``configs/pipeline_config.json`` 这类数据目录补了 ``__init__.py``
        # 只会把纯数据目录变成包，导入路径凭空多一层，与 docstring 的契约也不符。
        if not name.endswith(PYTHON_SUFFIXES):
            continue
        parent = PurePosixPath(name).parent
        if str(parent) in ("", "."):
            continue
        package_dirs.add(str(parent))

    for directory in sorted(package_dirs):
        init = f"{directory}/__init__.py"
        # 模型自己写了 __init__.py 就以它为准，补一个空的会盖掉真实导出
        if init not in files:
            files[init] = ""


def iter_python_files(files: Iterable[str]) -> list[str]:
    return [name for name in files if name.endswith(PYTHON_SUFFIXES)]


# ---------------------------------------------------------------- 对外别名
#
# ``preflight`` 模块要在落盘前做结构分析，需要这几个原有的私有工具。这里给它们
# 正式的名字而不是让调用方去 import 下划线开头的函数：下划线命名表达的是
# "模块内部实现"，而预检确实要复用同一套解析口径——两边各写一份，解析规则
# 迟早分叉，预检就会放过落盘阶段真正会发生的事。


def hint_name(code: str) -> str:
    """取代码块里声明的文件名（``# path: pkg/mod.py`` 这类），读不到返回空串。"""
    return _hint_name(code)


def imported_modules(code: str) -> list[str]:
    """取代码块 import 到的第三方/本地模块名（标准库与测试框架已排除）。"""
    return _imported_modules(code)


def is_test_code(code: str) -> bool:
    """粗判一段代码是不是 pytest 测试代码。"""
    return _is_test_code(code)


def has_directory_part(name: str) -> bool:
    """判断一个声明名是否带目录层级（``pkg/mod.py``）。"""
    text = (name or "").strip().strip("\"'`")
    parts = [part for part in text.replace("\\", "/").split("/") if part not in ("", ".")]
    return len(parts) > 1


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
    "LAYOUT_FLAT",
    "LAYOUT_PACKAGE_TREE",
    "LAYOUTS",
    "NoCodeArtifact",
    "extract_blocks",
    "has_test_files",
    "iter_python_files",
    "looks_like_python",
    "normalize_layout",
    "plan_files",
    "safe_filename",
    "safe_relative_path",
]
