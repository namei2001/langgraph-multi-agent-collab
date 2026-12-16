"""落盘前的结构预检：在沙箱写文件之前判掉"这版产物结构上跑不起来"。

**为什么要在落盘前拦**：``Sandbox.run`` 原本是"先清目录、写文件、再 pytest"。
而 ``artifact_files.plan_files`` 落盘时会把 ``pkg/mod.py`` 压平成 ``mod.py``
（``safe_filename`` 只保留最后一段），写盘时一声不响；等到 pytest 抛
``ModuleNotFoundError: No module named 'pkg'`` 才暴露。此时 ``gpt_refine``
只看到一段报错文字，很容易把"目录结构没落下来"当成"代码写错了"，继续派补丁，
形成一轮轮没有新产出的空转。

预检的目标不是替模型生成结构化产物，而是在图推进之前给出一条**确定的结构结论**：
能落盘就放行；不能落盘就直接给出可操作的错误码与理由，让复核层据此调头，
而不是把同一处结构问题重新塞回修复回环里反复试。

**判据只覆盖落盘阶段真的会发生的事**（与 ``plan_files`` 共用同一套解析口径，
避免两处规则分叉）：

1. ``flat_package``：产物把模块声明成包内路径（``pkg/mod.py``、``pkg/__init__.py``），
   而落盘会把目录压平 —— 以 ``pkg`` 为顶层的 import 在沙箱里必然失败；
2. ``missing_module``：产物 import 了一个本地模块名，可规划出的文件里没有对应模块；
3. ``empty_tree``：产物里没有任何可落盘的 Python 文件。

``flat_package`` 只在 **flat 落盘模式**下成立：``package_tree`` 模式按声明路径
逐级落盘并补 ``__init__.py``，包内 import 本来就能跑通，再报这个码就是误拦。
所以判据要跟着 ``layout`` 走，而不是写死"目录一定被压平"。

预检**不判业务对错**：它不猜"这个方案能不能实现"，只看文件与 import 的结构能否自洽。
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Iterable, Sequence

from artifact_files import (
    LAYOUT_FLAT,
    LAYOUT_PACKAGE_TREE,
    ArtifactError,
    NoCodeArtifact,
    extract_blocks,
    has_test_files,
    hint_name,
    is_test_code,
    normalize_layout,
    plan_files,
)

# 预检结论码。复核层按码分流；"同一错误码连续出现"的收敛阈值也按码计数。
CODE_OK = "ok"
CODE_NO_PYTHON = "no_python"
CODE_FLAT_PACKAGE = "flat_package"
CODE_MISSING_MODULE = "missing_module"
CODE_EMPTY_TREE = "empty_tree"

# 只有这些码会拦住落盘。``no_python``（纯文字产物）走既有 NoCodeArtifact 语义，
# 属于"本次没有代码可跑"，不是结构错误。
BLOCKING_CODES = frozenset({CODE_FLAT_PACKAGE, CODE_MISSING_MODULE, CODE_EMPTY_TREE})


@dataclass(frozen=True)
class PreflightIssue:
    """一条可操作的结构结论：码 + 人读的理由 + 修法建议。"""

    code: str
    detail: str
    suggestion: str = ""

    def as_text(self) -> str:
        suffix = f"；建议：{self.suggestion}" if self.suggestion else ""
        return f"[{self.code}] {self.detail}{suffix}"


@dataclass
class PreflightResult:
    """预检结论。``blocking`` 为真时调用方应直接拦下落盘。"""

    ok: bool
    code: str = CODE_OK
    detail: str = ""
    packages: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    issues: list[PreflightIssue] = field(default_factory=list)

    @property
    def blocking(self) -> bool:
        return any(issue.code in BLOCKING_CODES for issue in self.issues)

    @property
    def blocking_codes(self) -> list[str]:
        """本轮**全部**阻断错误码（去重、排序）。

        为什么不能只回 ``code``：``code`` 是"主码"，用于单码分流与按码计数；
        而判断"这轮的病种有没有变少"必须看整个集合——只比主码的话，
        ``{flat_package, missing_module}`` 退化成 ``{flat_package}`` 会被
        当成"没缩小"，白白触发全局兜底。
        """
        return sorted({issue.code for issue in self.issues if issue.code in BLOCKING_CODES})

    def signature(self) -> str:
        """同一份结构问题的稳定指纹，供"连续多轮无新产出"的收敛阈值比对。"""
        if not self.issues:
            return CODE_OK
        return "\x1f".join(sorted({issue.code for issue in self.issues}))

    def summary(self) -> str:
        """一行可塞进 ``SandboxResult.summary`` / 复核反馈的文本。"""
        if self.ok:
            return f"结构预检通过（{len(self.files)} 个文件）"
        reasons = "；".join(issue.as_text() for issue in self.issues) or self.detail
        return f"结构预检未通过：{reasons}"


# 语言标记为空、或这几个别名，都按 Python 源码处理（与 ``plan_files`` 同口径）。
_PYTHON_BLOCK_LANGS = frozenset({"", "python", "python3", "py"})


def _declared_paths(artifact: str) -> list[str]:
    """产物里每个代码块**自带**的文件名声明（``# path: pkg/mod.py`` 这类）。

    口径与 ``plan_files`` 完全一致：都走 ``extract_blocks`` 取块、再用
    ``hint_name`` 读块内声明。刻意不解析块外的文件名标题行——``plan_files``
    不认它们，预检若单独认一套，就会对着不同的文件清单下结论。
    """
    paths: list[str] = []
    try:
        blocks = extract_blocks(artifact or "")
    except ArtifactError:
        return paths
    for _lang, code in blocks:
        name = hint_name(code)
        if name:
            paths.append(name)
    return paths


def _python_sources(artifact: str) -> list[tuple[str, str]]:
    """取出产物里的 Python 代码块：``[(声明路径, 源码), ...]``。

    只对 Python 块做 import 分析：`` ```bash ` `` / ```` ```sql ```` 这类围栏里的
    ``import`` 是别的语言的语法（甚至只是一行命令），按 Python 解读会凭空
    报出"缺本地模块"，把一份结构没问题的产物在落盘前拦下。

    声明路径取块内 ``# path:``，与 ``plan_files`` 同一口径——相对导入要按它
    解析到具体包，拿不到声明就只能跳过（不猜）。
    """
    try:
        blocks = extract_blocks(artifact or "")
    except ArtifactError:
        return []
    sources: list[tuple[str, str]] = []
    for lang, code in blocks:
        if lang not in _PYTHON_BLOCK_LANGS and not is_test_code(code):
            continue
        sources.append((hint_name(code), code))
    return sources


def _ast_imports(code: str) -> tuple[list[str], list[tuple[int, str]]]:
    """AST 解析一段 Python 源码，返回 ``(绝对导入名, 相对导入[(层级, 模块)])``。

    用 AST 而不是正则：正则会把注释、字符串字面量里的 ``import`` 也算进来
    （实测 ``python -c "import x"`` 这种文本会被误判成缺包）。语法错误时返回
    空——语法问题由沙箱里真实的 pytest 收集如实报出，预检不替它猜。
    """
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return [], []
    absolute: list[str] = []
    relative: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = str(alias.name or "").strip()
                if name and name not in absolute:
                    absolute.append(name)
        elif isinstance(node, ast.ImportFrom):
            level = int(node.level or 0)
            module = str(node.module or "").strip()
            if level > 0:
                relative.append((level, module))
            elif module and module not in absolute:
                absolute.append(module)
    return absolute, relative


def _collect_imports(artifact: str) -> tuple[list[str], list[tuple[str, int, str]]]:
    """收集产物里的两类 import：``(绝对导入名列表, [(声明路径, 层级, 模块)])``。

    绝对导入**保留点号**（``pkg.mod``）——带点说明产物在按包引用自己，这类
    引用在 ``flat`` 落盘模式下归 ``flat_package`` 判据管。
    """
    absolute: list[str] = []
    relative: list[tuple[str, int, str]] = []
    for declared, code in _python_sources(artifact):
        abs_names, rel_names = _ast_imports(code)
        for name in abs_names:
            if name not in absolute:
                absolute.append(name)
        for level, module in rel_names:
            relative.append((declared, level, module))
    return absolute, relative


def _dotted_imports(artifact: str) -> list[str]:
    """产物里所有被 import 的绝对模块名（**保留点号**，去重、保序）。

    保留 ``pkg.helper`` 的点号是有意的：带点的 import 说明产物在按包引用
    自己的模块，这种情况归 ``flat_package`` 判据管，不该再报一次缺模块。
    """
    names, _relative = _collect_imports(artifact)
    return names


def _top_level(name: str) -> str:
    return str(name or "").split(".")[0].strip()


def _resolve_relative(declared_path: str, level: int, module: str) -> str:
    """把相对导入按文件声明的包路径解析成绝对模块名；解析不了返回空串。

    ``level == 1`` 指向当前文件所在的包：``pkg/__init__.py`` 与 ``pkg/mod.py``
    的 level 1 都是 ``pkg``，``level == 2`` 再往上一层。声明路径缺失、或层级
    超出可解析深度（如 ``from ...x import y``）时返回空串——**不猜**，也就不报。
    """
    if level < 1:
        return ""
    parts = [
        part
        for part in str(declared_path or "").replace("\\", "/").split("/")
        if part not in ("", ".")
    ]
    if not parts:
        return ""
    # 文件名本身不是包的一部分：__init__.py 的所在目录就是包，普通模块要摘掉自己
    package_parts = parts[:-1]
    up = level - 1
    if up > len(package_parts):
        return ""
    base = package_parts[: len(package_parts) - up] if up else package_parts
    if not base:
        return ""
    return ".".join(base + ([module] if module else []))


def _local_module_names(files: Sequence[str]) -> set[str]:
    """从规划出的文件清单推出本地模块的点号名：``pkg/mod.py`` → ``pkg.mod``。

    ``pkg/__init__.py`` 记作包名 ``pkg`` 本身（它也能被 ``import pkg``）。
    只收 Python 文件——数据文件不是可导入模块。
    """
    names: set[str] = set()
    for name in files:
        parts = [
            part
            for part in str(name).replace("\\", "/").split("/")
            if part not in ("", ".")
        ]
        if not parts or not parts[-1].endswith((".py", ".pyw")):
            continue
        if parts[-1] == "__init__.py":
            module_parts = parts[:-1]
        else:
            module_parts = parts[:-1] + [PurePosixPath(parts[-1]).stem]
        if module_parts:
            names.add(".".join(module_parts))
    return names


def _module_available(name: str) -> bool:
    """当前解释器能否找到这个名字的模块（环境感知）。

    只用 ``importlib.util.find_spec`` 做查找、**不导入模块本体**；查找本身
    可能抛异常（相对名、父包不是真包、路径钩子故障），一律按"找不到"处理——
    预检不该因为环境查找失败而崩，也不该替环境故障下"缺模块"以外的结论。
    """
    if not name or "." in name:
        return False
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:  # noqa: BLE001 - find_spec 的失败形态不止 ImportError
        return False


def _declared_packages(artifact: str) -> dict[str, list[str]]:
    """把带目录的声明路径归成 ``{包目录: [文件名, ...]}``。

    只收**带目录层级**的路径；平铺的 ``mod.py`` 与它无关。
    """
    packages: dict[str, list[str]] = {}
    for raw in _declared_paths(artifact):
        parts = [
            part
            for part in str(raw or "").strip().strip("\"'`").replace("\\", "/").split("/")
            if part not in ("", ".")
        ]
        if len(parts) < 2:
            continue
        packages.setdefault(parts[0], []).append(parts[-1])
    return packages


def run_preflight(
    artifact: str,
    *,
    expected_files: Sequence[str] | None = None,
    layout: str = LAYOUT_FLAT,
    include_non_python: bool | None = None,
) -> PreflightResult:
    """对一份产物做落盘前结构检查。

    ``expected_files``（可选）是调用方已经算好的落盘文件名列表，通常就是
    ``plan_files(artifact, layout=layout)`` 的结果。传了就复用它，不传这里自己
    算一遍，保证校验对象与真正要写盘的对象是同一批文件。

    ``layout`` 必须与真正落盘时的模式一致：``package_tree`` 下目录层级会保留，
    ``flat_package`` 判据随之失效（见模块 docstring），否则预检会拦掉一份本来
    能正常跑起来的包结构产物。

    ``include_non_python`` 也要与落盘口径一致：给 ``None`` 时按 ``layout`` 推断
    （``package_tree`` 收、``flat`` 不收），与 ``Sandbox.run`` 的默认取值相同。
    两边不一致的话，预检会对着一份"少了数据文件"的文件清单下结论，而落盘写的
    是另一批文件。
    """
    mode = normalize_layout(layout)
    allow_extra = (mode == LAYOUT_PACKAGE_TREE) if include_non_python is None else include_non_python
    if expected_files is None:
        try:
            files = sorted(plan_files(artifact, allow_non_python=allow_extra, layout=mode))
        except NoCodeArtifact as exc:
            # 纯文字产物：不是结构错误，交给调用方按既有"无代码可跑"语义处理。
            return PreflightResult(ok=True, code=CODE_NO_PYTHON, detail=str(exc))
        except ArtifactError as exc:
            return PreflightResult(
                ok=False,
                code=CODE_EMPTY_TREE,
                detail=str(exc),
                issues=[
                    PreflightIssue(CODE_EMPTY_TREE, str(exc), "产物里至少要有一个可落盘的 .py 文件")
                ],
            )
    else:
        files = sorted({str(name) for name in expected_files})

    issues: list[PreflightIssue] = []
    imports, relative_imports = _collect_imports(artifact)
    packages = _declared_packages(artifact)

    # --- empty_tree：规划出的文件里没有任何 Python 文件 -------------------
    if not files:
        issues.append(
            PreflightIssue(
                CODE_EMPTY_TREE,
                "规划出的文件列表为空",
                "产物里至少要有一个可落盘的 .py 文件",
            )
        )
    elif not any(name.endswith((".py", ".pyw")) for name in files) and not has_test_files(files):
        issues.append(
            PreflightIssue(
                CODE_EMPTY_TREE,
                f"规划出的 {len(files)} 个文件里没有 Python 文件",
                "至少提交一个 .py 源文件或 test_*.py 测试文件",
            )
        )

    # --- flat_package：声明了包内路径，但落盘会把目录压平 -----------------
    # 只在 flat 模式成立；package_tree 保留层级，包内 import 本就能跑。
    if mode == LAYOUT_FLAT:
        for package, members in sorted(packages.items()):
            imported_as_package = any(_top_level(name) == package and "." in name for name in imports)
            has_init = "__init__.py" in members
            if not imported_as_package and not has_init:
                # 只是个带目录的子目录写法，压平后不影响 import：不拦。
                continue
            listed = "、".join(sorted(set(members)))
            issues.append(
                PreflightIssue(
                    CODE_FLAT_PACKAGE,
                    f"产物把 {listed} 声明在包目录 {package}/ 下，"
                    f"但当前落盘模式会压平目录层级，包内 import 在沙箱里必然失败",
                    f"要么去掉 {package}/ 前缀、改成平铺文件名，"
                    f"要么把落盘模式切到 package_tree（或把 {package} 内的模块合成一个平铺模块）",
                )
            )

    # --- missing_module：import 了本地模块，但产物里没有对应文件 ----------
    # package_tree 下 ``pkg/mod.py`` 满足 ``import pkg`` 与 ``from pkg.mod import x``：
    # 顶层的包目录名也要算作"已有"，否则带着 __init__.py 的合规包结构会被误判缺模块。
    available = {PurePosixPath(name).stem for name in files}
    available |= set(packages)
    if mode == LAYOUT_PACKAGE_TREE:
        available |= {
            str(PurePosixPath(name).parent)
            for name in files
            if str(PurePosixPath(name).parent) not in ("", ".")
        }
    # 本地可按点号路径解析的模块名：``package_tree`` 下 ``from pkg.mod import x``
    # 由包层级直接满足，不能因为文件表里只有 ``pkg/mod.py`` 就报缺模块。
    local_dotted = _local_module_names(files)

    reported: set[str] = set()

    def _report_missing(name: str) -> None:
        if not name or name in reported:
            return
        reported.add(name)
        suggestion = (
            f"补写 {name}.py，或从产物里去掉对它的依赖"
            if "." not in name
            else f"补写 {name.replace('.', '/')}.py，或从产物里去掉对它的依赖"
        )
        issues.append(
            PreflightIssue(
                CODE_MISSING_MODULE,
                f"产物 import 了 {name}，但规划出的文件里没有对应模块",
                suggestion,
            )
        )

    def _check_import(name: str) -> None:
        module = str(name or "").strip()
        if not module or module in reported:
            return
        if "." in module:
            if module in local_dotted:
                return
            top = _top_level(module)
            if mode == LAYOUT_FLAT and top in packages:
                # 顶层就在声明的包目录里：这类 import 已经由 ``flat_package``
                # 判据报过，再报一次"缺模块"只是同一处结构缺陷的重复记账。
                return
            if top in _KNOWN_EXTERNAL or _module_available(top):
                return
            _report_missing(module)
            return
        if module in available or module in _KNOWN_EXTERNAL or _module_available(module):
            return
        _report_missing(module)

    for module in imports:
        _check_import(module)
    for declared, level, module in relative_imports:
        # 相对导入按文件声明路径解析成绝对名；解析不了就跳过——不猜，也不报。
        resolved = _resolve_relative(declared, level, module)
        if resolved:
            _check_import(resolved)

    if not issues:
        return PreflightResult(ok=True, code=CODE_OK, files=files, packages=sorted(packages))

    blocking = [issue for issue in issues if issue.code in BLOCKING_CODES]
    primary = (blocking or issues)[0]
    return PreflightResult(
        ok=not blocking,
        code=primary.code,
        detail=primary.detail,
        packages=sorted(packages),
        files=files,
        issues=issues,
    )


# 标准库与 pytest 生态：预检不为这些名字下"缺模块"的结论。
#
# 主体来自 ``sys.stdlib_module_names``——由解释器自己给出"当前这版 Python 带了
# 哪些标准库模块"，是确定事实，不属于"猜环境"。手写清单则一定会滞后：实测漏过
# ``__future__``，于是每个带 ``from __future__ import annotations`` 的文件都会
# 把一份完全合规的包结构判成 "missing_module"，在落盘前被拦下。
#
# 手写部分只放**确定与 pytest 一起到位**的几个名字（``_pytest`` 是内部包，
# 不在 stdlib 集合里）。第三方库刻意不列：环境里装了什么不是产物能决定的，
# 把它写进白名单就是把"没装"悄悄当成"装了"。
_EXTRA_EXTERNAL = frozenset({"_pytest", "pluggy", "py", "pytest"})

# 解释器自带的标准库名 + 上面那份保守补充。``stdlib_module_names`` 在个别
# 精简发行版上可能不存在，此时仅靠手写集合兜底（覆盖 pytest 相关名字）。
_KNOWN_EXTERNAL = frozenset(getattr(sys, "stdlib_module_names", ())) | _EXTRA_EXTERNAL


def iter_python_names(files: Iterable[str]) -> list[str]:
    """从文件名列表里挑出 Python 文件（与 ``run_preflight`` 用同一判据）。"""
    return [name for name in files if name.endswith((".py", ".pyw"))]


__all__ = [
    "BLOCKING_CODES",
    "CODE_EMPTY_TREE",
    "CODE_FLAT_PACKAGE",
    "CODE_MISSING_MODULE",
    "CODE_NO_PYTHON",
    "CODE_OK",
    "PreflightIssue",
    "PreflightResult",
    "iter_python_names",
    "run_preflight",
]
