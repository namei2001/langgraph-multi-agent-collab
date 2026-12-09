"""受控本地沙箱：把模型产出的代码落到隔离目录里，真实跑一遍 pytest。

**为什么需要它**：修复环节的模型自己没有执行环境，却反复索要"真实 pytest
原始输出"作为验收证据，导致修复轮次被无意义地耗尽。把执行权交回后端——
写文件、跑测试、拿真实的 returncode / stdout / stderr——``verification_passed``
才是一个可核验的事实，而不是模型的自我声称。

**安全边界**（都是刻意收窄的，别随手放宽）：

1. 只跑 ``python -m pytest``，不执行模型在产物里写下的任何其他命令；
2. 子进程环境变量走白名单重建，``*_API_KEY`` 之类一律不继承——模型生成的
   代码是在后端进程里跑起来的，继承环境就等于把密钥交给它；
3. 每个任务一个独立目录 ``<base>/<thread_id>/round-<n>``，thread_id 先过
   字符合法化，杜绝 ``..`` 穿越；
4. 文件数量与总字节数设上限，超时用 ``subprocess`` 的 timeout 强杀；
5. 默认关闭，必须配置 ``sandbox.enabled: true`` 才会真正执行。

这个沙箱不是安全沙箱，它隔离的是"误伤"（脏文件、超时、残留进程），
不是恶意代码。跑不可信模型产出时应另加容器级隔离。
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from artifact_files import (
    LAYOUT_FLAT,
    LAYOUT_PACKAGE_TREE,
    ArtifactError,
    NoCodeArtifact,
    has_test_files,
    normalize_layout,
    plan_files,
    safe_relative_path,
)
from preflight import CODE_NO_PYTHON, CODE_OK, run_preflight
from schemas import ExecutionReport, FixReport

# 允许继承给子进程的环境变量（Windows 起进程必需的那几个）
_ENV_ALLOWLIST = (
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "TEMP",
    "TMP",
    "COMSPEC",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
)

_SAFE_THREAD_RE = re.compile(r"[^A-Za-z0-9._-]+")

# pytest 汇总行的几个关键字，用来生成一句人话摘要
_SUMMARY_PATTERNS = (
    re.compile(r"(\d+) passed"),
    re.compile(r"(\d+) failed"),
    re.compile(r"(\d+) error"),
)


class SandboxUnavailable(RuntimeError):
    """沙箱被要求执行但装配不完整（缺解释器、目录不可写等）。"""


@dataclass
class SandboxResult:
    """一次沙箱执行的结果。``ok`` 只看 pytest 的 returncode。"""

    ok: bool
    returncode: int
    stdout: str = ""
    stderr: str = ""
    summary: str = ""
    workdir: str = ""
    timed_out: bool = False
    skipped: bool = False
    not_applicable: bool = False
    # 本轮写进工作目录、真正参与验收的文件（不含被清理掉的残留）
    files: list[str] = field(default_factory=list)
    # 本轮执行前从工作目录里清掉的上一轮/上一版残留文件
    cleared: list[str] = field(default_factory=list)
    # ``pytest --collect-only`` 实际收集到的用例节点 id（形如 ``test_x.py::test_a``）
    collected: list[str] = field(default_factory=list)
    # 上面节点 id 里出现过的文件名（去重、保持收集顺序）
    collected_files: list[str] = field(default_factory=list)
    # 收集阶段的错误文本（解析失败、语法错误等）；正常时为空
    collect_error: str = ""
    # 落盘前结构预检的结论码（``preflight.CODE_*``）；没跑预检或预检通过时为空/``ok``。
    # 上游用它判断"这一轮是被结构问题挡住的"，而不是被 pytest 判失败。
    preflight_code: str = ""
    # 本轮预检报出的**全部**阻断错误码（去重排序）。``preflight_code`` 只有主码，
    # 判断"病种是否缩小"需要整个集合，否则多码退化会被误当成没缩小。
    preflight_codes: list[str] = field(default_factory=list)
    # 本轮预检算出的落盘文件清单。阻断时沙箱没有真正写盘，``files`` 是空的，
    # 上游要判断"产出文件集合有没有变"只能看这份"本来要写什么"。
    preflight_files: list[str] = field(default_factory=list)
    # 预检给出的完整说明（含修法建议）；预检通过时为空。
    preflight_summary: str = ""

    @property
    def acceptance_files(self) -> list[str]:
        """本轮真正被 pytest 收集到的验收文件（按文件名）。"""
        return list(self.collected_files)

    @property
    def output(self) -> str:
        """合并后的输出，供 ExecutionReport.logs 使用。"""
        parts = []
        if self.stdout.strip():
            parts.append(self.stdout.rstrip())
        if self.stderr.strip():
            parts.append("[stderr]\n" + self.stderr.rstrip())
        return "\n".join(parts)

    @property
    def errors(self) -> str:
        """失败摘要；通过时为空字符串。

        产物里根本没有代码（纯文字任务）属于"没得验"，不是"验不过"：
        ``not_applicable`` 时这里返回空串，免得把文字任务推去修代码。
        """
        if self.ok or self.not_applicable:
            return ""
        return self.summary or "沙箱执行失败"


def safe_thread_id(thread_id: str) -> str:
    """把 thread_id 变成安全的目录名。空值兜底为 ``anonymous``。"""
    cleaned = _SAFE_THREAD_RE.sub("_", str(thread_id or "")).strip("._")
    return cleaned[:64] or "anonymous"


def _clean_env() -> dict[str, str]:
    env = {key: os.environ[key] for key in _ENV_ALLOWLIST if key in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _summarize(stdout: str, stderr: str, returncode: int) -> str:
    """从 pytest 输出里提取一句可读摘要，失败时优先点出失败的用例名。"""
    blob = f"{stdout}\n{stderr}"
    failed_lines = [line.strip() for line in blob.splitlines() if line.startswith(("FAILED ", "ERROR "))]
    counters = []
    for pattern in _SUMMARY_PATTERNS:
        match = pattern.search(blob)
        if match:
            counters.append(match.group(0).strip())

    if returncode == 0:
        return "pytest 通过" + (f"（{', '.join(counters)}）" if counters else "")

    head = "pytest 失败" + (f"（{', '.join(counters)}）" if counters else f"（returncode={returncode}）")
    if failed_lines:
        # 只留前 5 条，避免把整个失败清单塞进状态里
        return head + "：" + "；".join(failed_lines[:5])
    tail = [line.strip() for line in blob.splitlines() if line.strip()]
    return head + ("：" + tail[-1] if tail else "")


class Sandbox:
    """受控执行器。构造后通过 :meth:`run` 执行一份产物文本。"""

    def __init__(
        self,
        *,
        base_dir: str | Path,
        timeout_seconds: float = 120.0,
        max_files: int = 50,
        max_bytes: int = 2_000_000,
        python: str | None = None,
        layout: str = LAYOUT_FLAT,
    ):
        self.base_dir = Path(base_dir)
        self.timeout_seconds = float(timeout_seconds)
        self.max_files = int(max_files)
        self.max_bytes = int(max_bytes)
        self.python = python or sys.executable
        # 落盘模式在这里就归一化，构造期报错优于等到落盘那一行才炸
        self.layout = normalize_layout(layout)

    # --- 目录与文件 ---------------------------------------------------

    def workdir_for(self, thread_id: str, round_index: int) -> Path:
        return self.base_dir / safe_thread_id(thread_id) / f"round-{int(round_index)}"

    def _reset_workdir(self, workdir: Path) -> list[str]:
        """清空工作目录里的旧文件，返回被清掉的文件名。

        **为什么必须清**：图上"换一版方案"会把 ``iterations`` 归零，
        而 ``round_index`` 取自 ``iterations``，于是新一版的执行会落回同一个
        ``round-0``。只写不清的话，上一版留下的 ``test_acceptance.py``
        会被这一轮的 pytest 一起收集——交付物明明是新版，验收却混进了旧文件，
        复核据此得出的 PASS 是假的。
        """
        if not workdir.exists():
            return []
        cleared: list[str] = []
        for entry in sorted(workdir.iterdir(), key=lambda p: p.name):
            try:
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
            except OSError:
                # 清不掉就留着；下一轮 write_text 仍会覆盖同名文件，
                # 这里不因为一个删不掉的文件把整次执行判失败。
                continue
            cleared.append(entry.name)
        return cleared

    def _materialize(self, workdir: Path, files: dict[str, str]) -> list[str]:
        if len(files) > self.max_files:
            raise ArtifactError(
                f"产物文件数 {len(files)} 超过上限 {self.max_files}，拒绝落盘"
            )
        total = sum(len(code.encode("utf-8")) for code in files.values())
        if total > self.max_bytes:
            raise ArtifactError(
                f"产物总大小 {total} 字节超过上限 {self.max_bytes}，拒绝落盘"
            )

        root = workdir.resolve()
        workdir.mkdir(parents=True, exist_ok=True)
        written = []
        for name, code in files.items():
            # plan_files 已按落盘模式校验过：flat 下名字不含分隔符，package_tree
            # 下是 safe_relative_path 归一出的 "a/b/c.py"。这里再兜一次，且**与
            # 模式无关**——否则一旦上游传进来的字典不是 plan_files 产的，压平/
            # 保留的差异就会变成一条绕过路径校验的缝。
            relative = name if self.layout == LAYOUT_FLAT else safe_relative_path(name)
            if self.layout == LAYOUT_FLAT and "/" in relative:
                raise ArtifactError(f"flat 模式下不允许带目录的文件名：{name!r}")
            target = workdir / relative
            # 目标必须仍在 workdir 内（resolve 之后比较，符号链接也骗不过去）
            resolved = target.resolve()
            if root not in resolved.parents and resolved != root and resolved.parent != root:
                raise ArtifactError(f"文件 {name!r} 解析到了工作目录之外，已拒绝")
            # package_tree 要按声明层级建目录；flat 下 relative 无分隔符，
            # parents 为空，这一步是空操作。
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(code, encoding="utf-8", newline="\n")
            written.append(relative)
        return written

    def _collect(self, workdir: Path) -> tuple[list[str], list[str], str]:
        """跑一遍 ``pytest --collect-only``，返回 (节点 id 列表, 文件名列表, 错误文本)。

        **为什么要单独收集一遍**：只看 ``1 passed`` 这类汇总行，无法回答
        "某个验收文件到底有没有被本轮执行到"。实测里正是这一点让复核误判：
        旧版残留的 ``test_acceptance.py`` 被顺手收集、跑绿，而这一版产物压根
        没写它。``--collect-only -q`` 的每个用例占一行 ``文件::用例``，是最直接
        的证据来源。
        """
        try:
            completed = subprocess.run(
                [self.python, "-m", "pytest", "--collect-only", "-q", "--no-header", "-p", "no:cacheprovider"],
                cwd=str(workdir),
                env=_clean_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            return [], [], f"{type(exc).__name__}: {exc}"

        blob = f"{completed.stdout or ''}\n{completed.stderr or ''}"
        nodes: list[str] = []
        for line in (completed.stdout or "").splitlines():
            line = line.strip()
            # 只要 "文件::用例" 形态的行；"1 test collected in 0.00s" 这类汇总行跳过
            if "::" not in line or line.startswith(("=", "_", "[", "!")):
                continue
            if line.startswith(("FAILED ", "ERROR ", "PASSED ")):
                continue
            nodes.append(line)

        files: list[str] = []
        for node in nodes:
            name = node.split("::", 1)[0].strip()
            if name and name not in files:
                files.append(name)

        error = ""
        if completed.returncode != 0:
            hits = [ln.strip() for ln in blob.splitlines() if ln.startswith(("ERROR ", "E   "))]
            error = "；".join(hits[:5]) or f"pytest --collect-only 退出码 {completed.returncode}"
        return nodes, files, error

    # --- 执行 ---------------------------------------------------------

    def run(
        self,
        artifact: str,
        *,
        thread_id: str = "",
        round_index: int = 0,
        expected_files: Sequence[str] | None = None,
    ) -> SandboxResult:
        """把 ``artifact`` 落盘并跑 pytest。

        任何"没法执行"的原因（产物抽不出文件、文件超限）都返回
        ``skipped=True`` 的结果而不是抛异常：节点不该因为沙箱挑食而崩掉，
        但错误信息必须带上，让上游知道"这次没验"。

        ``expected_files`` 非空时额外跑一遍 ``--collect-only``，把"本轮真正
        收集到的验收文件"记进结果，供复核阶段做硬校验。留空则不收集，
        避免给不需要该证据的调用方平白多付一次解释器启动。
        """
        workdir = self.workdir_for(thread_id, round_index)
        # package_tree 要多收一份非 Python 文件：真实包结构里 ``configs/x.json``
        # 这类数据文件是测试的输入，只落 .py 会让本来就合规的仓在沙箱里报
        # "文件不存在"——那不是代码错，是沙箱少写了一个文件。
        allow_extra = self.layout == LAYOUT_PACKAGE_TREE
        try:
            files = plan_files(artifact, allow_non_python=allow_extra, layout=self.layout)
        except NoCodeArtifact as exc:
            # 纯文字产物：没代码可跑。这不是失败，别让上游推进修复回环。
            return SandboxResult(
                ok=True,
                returncode=0,
                summary=f"无可执行代码，跳过沙箱校验：{exc}",
                workdir=str(workdir),
                skipped=True,
                not_applicable=True,
            )
        except (ArtifactError, OSError) as exc:
            return SandboxResult(
                ok=False,
                returncode=-1,
                summary=f"沙箱未能执行：{type(exc).__name__}: {exc}",
                workdir=str(workdir),
                skipped=True,
            )

        # 落盘前的结构预检：包层级压平、本地模块缺失这类问题一旦写进工作目录，
        # pytest 只会回一句 ModuleNotFoundError，上游复核无法据此判断"是结构没
        # 落下来"还是"代码写错了"，于是继续派补丁，形成没有新产出的修复空转。
        # 这里在清理目录之前就给出确定的结构结论，且不动工作目录（上一轮的证据
        # 原样保留），让调用方按 ``preflight_code`` 直接调头。
        # 交给预检的是**本轮全部落盘文件**（``plan_files`` 的结果），不是上面那个
        # ``expected_files``——后者是"需求要求被收集到的验收文件"子集，拿它当文件
        # 清单会让产物里真实的同目录模块（``ttl_cache.py``）被判成缺失。
        verdict = run_preflight(
            artifact, expected_files=files, layout=self.layout, include_non_python=allow_extra
        )
        if verdict.blocking:
            return SandboxResult(
                ok=False,
                returncode=-1,
                summary=verdict.summary(),
                workdir=str(workdir),
                skipped=True,
                preflight_code=verdict.code,
                preflight_codes=verdict.blocking_codes,
                preflight_files=list(files),
                preflight_summary=verdict.summary(),
            )

        # 先清旧文件再落盘：同一个 round 目录会被"换一版方案"复用（iterations 归零），
        # 不清就会让上一版的文件混进这一轮的验收。
        try:
            cleared = self._reset_workdir(workdir)
            written = self._materialize(workdir, files)
        except (ArtifactError, OSError) as exc:
            return SandboxResult(
                ok=False,
                returncode=-1,
                summary=f"沙箱未能执行：{type(exc).__name__}: {exc}",
                workdir=str(workdir),
                skipped=True,
            )

        collected: list[str] = []
        collected_files: list[str] = []
        collect_error = ""
        if expected_files:
            collected, collected_files, collect_error = self._collect(workdir)

        try:
            completed = subprocess.run(
                [self.python, "-m", "pytest", "-q", "--no-header"],
                cwd=str(workdir),
                env=_clean_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            return SandboxResult(
                ok=False,
                returncode=-1,
                stdout=_to_text(exc.stdout),
                stderr=_to_text(exc.stderr),
                summary=f"沙箱执行超时（>{self.timeout_seconds:g}s）",
                workdir=str(workdir),
                timed_out=True,
                files=written,
                cleared=cleared,
                collected=collected,
                collected_files=collected_files,
                collect_error=collect_error,
            )
        except OSError as exc:
            return SandboxResult(
                ok=False,
                returncode=-1,
                summary=f"沙箱无法启动解释器：{type(exc).__name__}: {exc}",
                workdir=str(workdir),
                skipped=True,
                files=written,
            )

        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        returncode = completed.returncode
        summary = _summarize(stdout, stderr, returncode)

        # pytest 的退出码 5 = "没有收集到任何测试"。那不是代码错，是这次产物
        # 压根没有可跑的测试（纯文字任务、只给了源码没给测试）。当成失败会把
        # 它推进修复回环，而模型再怎么写也变不出"测试全绿"。
        if returncode == 5 and "no tests ran" in f"{stdout}\n{stderr}".lower():
            reason = (
                "产物里没有测试文件"
                if not has_test_files(written)
                else "测试文件存在但没有可收集的用例"
            )
            # 刻意不把 _summarize 的"pytest 失败"塞进来：上游 gpt_refine 读的是这段
            # 文字，写"失败"会让它继续要求修复，而这轮本来就没有可失败的测试。
            return SandboxResult(
                ok=True,
                returncode=0,
                stdout=stdout,
                stderr=stderr,
                summary=f"没有可执行的测试（{reason}），跳过沙箱校验",
                workdir=str(workdir),
                skipped=True,
                not_applicable=True,
                files=written,
                cleared=cleared,
                collected=collected,
                collected_files=collected_files,
                collect_error=collect_error,
            )

        return SandboxResult(
            ok=returncode == 0,
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
            summary=summary,
            workdir=str(workdir),
            files=written,
            cleared=cleared,
            collected=collected,
            collected_files=collected_files,
            collect_error=collect_error,
        )


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


# ------------------------------------------------------------------ 回填


def _reported_output(result: SandboxResult) -> str:
    """回填日志时用的文本。

    ``not_applicable``（没测试可跑）时，pytest 仍会吐出 ``no tests ran`` 和一堆
    警告——光看那段输出会让人以为是执行失败。所以把"跳过校验"的结论放在前面，
    原始输出接在后面备查。

    末尾再补一行"本轮验收文件"，把这次到底跑了哪些文件写死在日志里：
    日志是留档证据，事后要回答"这一版的 PASS 验的是哪几个文件"，只能靠它。
    没有文件（纯文字产物、落盘失败）时不追加，免得给旧用例塞进无意义的一行。
    """
    if result.not_applicable:
        parts = [result.summary] if result.summary else []
        if result.output.strip():
            parts.append(result.output.rstrip())
        text = "\n".join(parts)
    else:
        text = result.output

    if result.files:
        text = f"{text}\n[验收文件] {', '.join(result.files)}".lstrip("\n")
    return text


def apply_to_execution(report: ExecutionReport, result: SandboxResult) -> ExecutionReport:
    """把初始执行阶段的沙箱结果回填进 ``ExecutionReport``。

    ``logs`` 用真实测试输出（这就是"执行期原始日志"应有的样子），
    ``errors`` 用失败摘要；通过时 ``errors`` 为空串，符合既有字段口径。
    """
    return ExecutionReport(
        artifact=report.artifact,
        # 没测试可跑时沙箱没有真正的执行输出，把"跳过校验"的结论写进日志
        logs=_reported_output(result) or report.logs,
        errors=result.errors,
    )


def apply_to_fix(
    fix: FixReport, result: SandboxResult, *, baseline_logs: str
) -> tuple[FixReport, ExecutionReport]:
    """把修复阶段的复跑结果回填进 ``FixReport`` 与同步后的 ``ExecutionReport``。

    约定（与 schemas 里的口径一致）：
    - ``FixReport.remaining_errors`` / ``verification_passed`` 由沙箱结论覆盖，
      不再取模型的自我声称；
    - ``FixReport.verification_logs`` 存复跑原始输出，便于事后审计；
    - ``ExecutionReport.logs`` **保持执行期原始日志**（``baseline_logs``），
      只有 ``errors`` 跟着最新产物状态走。
    """
    remaining = "" if result.ok else (result.summary or "沙箱校验未通过")
    patched_fix = FixReport(
        final_artifact=fix.final_artifact,
        changelog=fix.changelog,
        remaining_errors=remaining,
        verification_passed=bool(result.ok),
        verification_logs=_reported_output(result),
    )
    synced_execution = ExecutionReport(
        artifact=fix.final_artifact,
        logs=baseline_logs,
        errors=remaining,
    )
    return patched_fix, synced_execution


def build_sandbox(cfg: dict | None = None) -> Sandbox | None:
    """按 ``config.yaml`` 的 ``sandbox`` 段构造执行器；未启用时返回 ``None``。"""
    conf = (cfg or {}).get("sandbox") or {}
    if not conf.get("enabled"):
        return None

    base_dir = conf.get("base_dir") or ".sandbox"
    if not os.path.isabs(str(base_dir)):
        base_dir = Path(__file__).parent / str(base_dir)

    return Sandbox(
        base_dir=base_dir,
        timeout_seconds=conf.get("timeout_seconds", 120),
        max_files=conf.get("max_files", 50),
        max_bytes=conf.get("max_bytes", 2_000_000),
        python=conf.get("python") or None,
        layout=conf.get("layout") or LAYOUT_FLAT,
    )


__all__ = [
    "Sandbox",
    "SandboxResult",
    "SandboxUnavailable",
    "apply_to_execution",
    "apply_to_fix",
    "build_sandbox",
    "safe_thread_id",
    "NoCodeArtifact",
]
