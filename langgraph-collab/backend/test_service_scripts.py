"""service/ 下自启动脚本的约束测试。

这些脚本的实际运行依赖 Windows 任务计划程序，pytest 里没法真去注册任务；
但把它们必须满足的硬约束（编码、不硬编码路径、不含密钥、参数默认值）固化
成断言，可以防止后续改动悄悄破坏「克隆到任意目录就能用」这个前提。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

SERVICE_DIR = Path(__file__).parent / "service"

CMD_FILES = ("run-backend.cmd", "setup-autostart.cmd", "remove-autostart.cmd",
             "setup-watchdog.cmd", "remove-watchdog.cmd")
PS1_FILES = ("setup-autostart.ps1", "remove-autostart.ps1", "status-backend.ps1",
             "watchdog-backend.ps1", "setup-watchdog.ps1", "remove-watchdog.ps1")
VBS_FILES = ("run-hidden.vbs",)

UTF8_BOM = b"\xef\xbb\xbf"


def _all_scripts():
    return [SERVICE_DIR / name for name in CMD_FILES + PS1_FILES + VBS_FILES]


def test_service_scripts_exist():
    for path in _all_scripts():
        assert path.is_file(), f"缺少脚本：{path.name}"


@pytest.mark.parametrize("name", CMD_FILES)
def test_cmd_scripts_are_pure_ascii(name):
    """cmd.exe 用 OEM 代码页解析 .cmd。

    一旦出现非 ASCII 字节（比如中文注释），在 GBK/CP437 下会变成乱码，甚至把
    命令行拆断报 "xx is not recognized"。所以 .cmd 必须保持纯 ASCII。
    """
    raw = (SERVICE_DIR / name).read_bytes()
    offenders = [(i, b) for i, b in enumerate(raw) if b > 127]
    assert not offenders, f"{name} 含非 ASCII 字节（首个位置 {offenders[0][0]}）"


@pytest.mark.parametrize("name", VBS_FILES)
def test_vbs_host_is_pure_ascii(name):
    """cscript/wscript 也按 ANSI 读 .vbs，非 ASCII 会用错代码页。

    这个文件是纯启动逻辑，没有任何理由出现非 ASCII；保持 ASCII 还让它能被
    git diff 正常显示。
    """
    raw = (SERVICE_DIR / name).read_bytes()
    offenders = [(i, b) for i, b in enumerate(raw) if b > 127]
    assert not offenders, f"{name} 含非 ASCII 字节（首个位置 {offenders[0][0]}）"
    assert not raw.startswith(UTF8_BOM), f"{name} 不该有 UTF-8 BOM"


@pytest.mark.parametrize("name", CMD_FILES)
def test_cmd_scripts_use_crlf(name):
    """cmd.exe 必须用 CRLF 换行，否则 `call :label` 会在长文件里失配。

    实测（2026-12-04）：同一份 run-backend.cmd，LF-only 时报
    "The system cannot find the batch label specified - rotate"，转成 CRLF 后
    立刻正常；叠加较长命令行/较大文件体积时必现。裸 LF 是必要前提，因此这是
    一个必须钉死的编码约束，不是风格偏好。
    """
    raw = (SERVICE_DIR / name).read_bytes()
    assert b"\r\n" in raw, f"{name} 完全没有 CRLF"
    bare_lf = raw.count(b"\n") - raw.count(b"\r\n")
    assert bare_lf == 0, f"{name} 有 {bare_lf} 个裸 LF（cmd.exe 会读错标签偏移）"


@pytest.mark.parametrize("name", PS1_FILES)
def test_ps1_scripts_have_utf8_bom(name):
    """Windows PowerShell 5.1 会把无 BOM 的文件按 ANSI 读。

    脚本里有中文时，那会导致解析失败（报"意外的标记 }"）。BOM 是让 PS 5.1
    正确识别 UTF-8 的唯一可靠信号，必须保留。
    """
    raw = (SERVICE_DIR / name).read_bytes()
    assert raw.startswith(UTF8_BOM), f"{name} 缺少 UTF-8 BOM"


@pytest.mark.parametrize("name", CMD_FILES + PS1_FILES)
def test_scripts_do_not_hardcode_machine_paths(name):
    """脚本必须靠 %~dp0 / $PSScriptRoot 推导路径，不能写死本机目录。

    否则别人克隆到别的盘符下就直接报错——这正是要做成可复用方案的初衷。
    """
    text = (SERVICE_DIR / name).read_text(encoding="utf-8-sig")
    # 盘符路径（D:\... 之类）一律不该出现；注释里的示例路径也不行，
    # 因为一旦有人照着改就成了硬编码。
    assert not re.search(r"[A-Za-z]:\\", text), f"{name} 里出现了盘符路径"
    # 也不该出现具体的用户名目录。
    assert "Users\\" not in text and "Users/" not in text, f"{name} 里出现了用户目录"


@pytest.mark.parametrize("name", CMD_FILES + PS1_FILES)
def test_scripts_do_not_contain_secrets(name):
    text = (SERVICE_DIR / name).read_text(encoding="utf-8-sig")
    assert "mgk_live_aPr" not in text, f"{name} 里出现了真实 ModelGo 密钥"
    assert "sk-ded7f3" not in text, f"{name} 里出现了真实 DeepSeek 密钥"


def test_run_backend_cmd_takes_port_argument():
    """启动器要能接受端口参数，否则没法在隔离端口上验证而不碰生产实例。"""
    text = (SERVICE_DIR / "run-backend.cmd").read_text(encoding="ascii")
    assert "%~1" in text, "run-backend.cmd 没有读取第一个参数"
    assert 'start.py %PORT_NUM%' in text, "run-backend.cmd 没把解析后的端口传给 start.py"
    # 端口必须落到变量里而不是直接拼 %~1，否则非法输入不会被拦在 start.py 之前。
    assert "set /a PORT_NUM=PORT_ARG" in text


def test_launcher_prefers_pythonw_over_python():
    """后端必须用 pythonw.exe 起，否则会附着到 cmd 的控制台。

    python.exe 是 WINDOWS_CUI，与 run-backend.cmd 共享控制台；控制台被回收时
    Windows 向整张进程表发 CTRL_CLOSE_EVENT，后端以 0xC000013A 退出（本机
    2026-12-04 09:02:29 的 LastTaskResult 就是这个码）。pythonw.exe 是
    WINDOWS_GUI，不加入父控制台，因此不受牵连。
    """
    text = (SERVICE_DIR / "run-backend.cmd").read_text(encoding="ascii")
    assert r".venv\Scripts\pythonw.exe" in text, "启动器没有使用 pythonw.exe"
    # 默认赋值必须是 pythonw；python.exe 只允许出现在回退分支里。
    assert 'set "PY_EXE=.venv\\Scripts\\pythonw.exe"' in text, "PY_EXE 默认值不是 pythonw.exe"
    assert 'if not exist "%PY_EXE%" set "PY_EXE=.venv\\Scripts\\python.exe"' in text, (
        "缺少 pythonw 回退到 python 的分支：老 venv 里没有 pythonw 时要能继续跑"
    )
    # 真正执行的命令行必须走 %PY_EXE%，不能再写死 python.exe。
    assert '"%PY_EXE%" start.py %PORT_NUM%' in text, "启动命令没有使用 %PY_EXE%"
    assert '".venv\\Scripts\\python.exe" start.py' not in text, "启动命令仍写死 python.exe"


def test_launcher_sets_unbuffered_output():
    """GUI 子系统进程被重定向时仍会块缓冲，不加这个日志要等到退出才出现。"""
    text = (SERVICE_DIR / "run-backend.cmd").read_text(encoding="ascii")
    assert 'set "PYTHONUNBUFFERED=1"' in text, "缺少 PYTHONUNBUFFERED=1，日志会滞后"
    # 重定向方式必须保持不变：cmd 的 1>>/2>> 对 GUI 子进程同样生效。
    assert 'start.py %PORT_NUM% 1>>"%OUT_LOG%" 2>>"%ERR_LOG%"' in text


def test_launcher_passes_a_pid_file_to_the_backend():
    """没有控制台以后，status/stop 只能靠 pid 文件精确认出真正跑 uvicorn 的进程。"""
    text = (SERVICE_DIR / "run-backend.cmd").read_text(encoding="ascii")
    assert 'set "BACKEND_PID_FILE=' in text, "启动器没有设置 BACKEND_PID_FILE"
    assert "backend.pid" in text, "pid 文件名不是 backend.pid"


def test_start_py_writes_pid_file_without_blocking_startup():
    """写 pid 文件失败不能阻止后端启动：可观测性缺了不等于服务该起不来。"""
    text = (Path(__file__).parent / "start.py").read_text(encoding="utf-8")
    assert "BACKEND_PID_FILE" in text, "start.py 没有读取 BACKEND_PID_FILE"
    assert "os.getpid()" in text, "start.py 没有写入自己的 PID"
    # 写入必须包在 except OSError 里，且失败只打印警告。
    assert "except OSError as exc:" in text, "写 pid 文件没有捕获 OSError"
    assert "无法写入 pid 文件" in text, "写 pid 文件失败时没有给出警告"
    # 删除只在内容仍是本进程 PID 时发生，避免旧实例退出抹掉新实例的 pid 文件。
    assert "recorded == str(os.getpid())" in text, "删除 pid 文件前没有校验归属"


def test_setup_script_defaults_match_documented_values():
    """默认任务名与延迟要和文档、README 保持一致。"""
    text = (SERVICE_DIR / "setup-autostart.ps1").read_text(encoding="utf-8-sig")
    assert "$TaskName = 'LangGraphCollabBackend'" in text
    assert "$Port = 8000" in text
    assert "$DelaySeconds = 30" in text


def test_setup_script_derives_paths_from_pscriptroot():
    text = (SERVICE_DIR / "setup-autostart.ps1").read_text(encoding="utf-8-sig")
    assert "$PSScriptRoot" in text


def test_setup_script_disables_execution_time_limit():
    """默认 3 天的执行时限会把长期运行的服务杀掉。"""
    text = (SERVICE_DIR / "setup-autostart.ps1").read_text(encoding="utf-8-sig")
    assert "[TimeSpan]::Zero" in text


def test_setup_script_is_not_interactive_elevated():
    """非管理员账号也要能注册，所以只能用 Limited。"""
    text = (SERVICE_DIR / "setup-autostart.ps1").read_text(encoding="utf-8-sig")
    assert "-RunLevel Limited" in text
    assert "-RunLevel Highest" not in text


def test_remove_script_supports_stop_process():
    """卸载默认只删任务，-StopProcess 才停进程：避免误杀正在跑的服务。"""
    text = (SERVICE_DIR / "remove-autostart.ps1").read_text(encoding="utf-8-sig")
    assert "[switch]$StopProcess" in text


def test_readme_documents_utf8_log_reading():
    """日志是 UTF-8 写的，用默认编码读会乱码，文档必须提醒。"""
    text = (SERVICE_DIR / "README.md").read_text(encoding="utf-8")
    assert "-Encoding UTF8" in text


def test_readme_documents_the_console_detachment_trade_off():
    """脱离控制台是本项目最容易被后人"优化"掉的设计，必须写明代价。

    没有控制台就没有 Ctrl+C / 优雅关闭，停止只能硬停。这条代价连同原因一起
    写进文档，否则下次有人看到 pythonw 会当成笔误改回 python.exe。
    """
    text = (SERVICE_DIR / "README.md").read_text(encoding="utf-8")
    assert "pythonw.exe" in text, "README 没有说明为什么用 pythonw.exe"
    assert "0xC000013A" in text, "README 没有记下被控制台回收终止的退出码"
    assert "-StopProcess" in text, "README 没有说明硬停路径"
    assert "PYTHONUNBUFFERED" in text, "README 没有说明日志为什么要 unbuffered"
    # 脱离控制台后 Stop-ScheduledTask 不再连坐后端，这是实测行为变化，
    # 不写下来就会被当成"任务停了但服务还在，是不是有幽灵进程"。
    assert "Stop-ScheduledTask" in text, "README 没有说明 Stop-ScheduledTask 的新行为"


# ---------------------------------------------------------------------------
# 自愈与可观测性（B1 生命周期日志 / C1 触发器 / C2 看门狗）
# ---------------------------------------------------------------------------


def test_launcher_writes_a_lifecycle_log():
    """生命周期日志把"谁在什么时候拉起/退出"变成可机读的一行一条。

    三份文本日志各自的代码页不同（cmd 是 OEM，uvicorn 是 UTF-8），跨文件
    对时间既费劲又不可靠；生命周期日志必须是纯 ASCII 单行 JSON，才能被下游
    直接按流解析。
    """
    text = (SERVICE_DIR / "run-backend.cmd").read_text(encoding="ascii")
    assert 'set "LIFECYCLE_LOG=logs\\lifecycle.jsonl"' in text, "启动器没有定义 lifecycle.jsonl"
    assert 'call :lifecycle launch' in text, "启动器没有记录 launch 事件"
    assert 'call :lifecycle exit' in text, "启动器没有记录 exit 事件"
    assert 'call :lifecycle skip' in text, "启动器没有记录 skip 事件"
    assert '"source":"launcher"' in text, "生命周期行缺少 source 标记"
    # 时间戳必须来自 PowerShell 的往返格式，而不是 %DATE%/%TIME%（随区域设置变化）。
    assert "ToString('yyyy-MM-ddTHH:mm:sszzz')" in text, "生命周期时间戳不是 ISO 往返格式"
    # 生命周期日志也要轮转，否则它会长成唯一的无限增长文件。
    assert 'call :rotate "%LIFECYCLE_LOG%"' in text, "生命周期日志没有纳入轮转"


def test_launcher_exports_the_lifecycle_path_to_python():
    """start.py 需要同一个路径才能把 boot/shutdown 追加进同一份文件。"""
    text = (SERVICE_DIR / "run-backend.cmd").read_text(encoding="ascii")
    assert 'set "BACKEND_LIFECYCLE_LOG=%CD%\\logs\\lifecycle.jsonl"' in text, (
        "启动器没有把 BACKEND_LIFECYCLE_LOG 传给 start.py"
    )


def test_start_py_records_lifecycle_events_without_failing_startup():
    """写生命周期失败不能让后端起不来；崩溃也要留下一条。"""
    text = (Path(__file__).parent / "start.py").read_text(encoding="utf-8")
    assert "BACKEND_LIFECYCLE_LOG" in text, "start.py 没有读取 BACKEND_LIFECYCLE_LOG"
    assert '"source": "start"' in text, "生命周期行缺少 source 标记"
    assert '_write_lifecycle("boot"' in text, "没有记录 boot 事件"
    assert '_write_lifecycle("crash"' in text, "没有记录 crash 事件"
    assert '_write_lifecycle("shutdown"' in text, "没有记录 shutdown 事件"
    # 只捕获 OSError：任何写日志的问题都只应少一条记录。
    assert "except OSError:" in text, "写生命周期没有只捕获 OSError"
    # 崩溃路径必须用 BaseException，否则 KeyboardInterrupt/SystemExit 不留痕。
    assert "except BaseException as exc:" in text, "崩溃路径没有覆盖 BaseException"


def test_watchdog_has_the_three_reentry_guards():
    """看门狗必须同时有锁、冷却退避、熔断，否则它会变成重启风暴。

    这三条各自防的是不同的失败：锁防并发重叠，冷却防"起来就死"的紧循环，
    熔断防"永远起不来"时把配额和日志刷爆。
    """
    text = (SERVICE_DIR / "watchdog-backend.ps1").read_text(encoding="utf-8-sig")
    # 1) 独占锁：FileShare None 是唯一真正互斥的打开方式。
    assert "[System.IO.FileShare]::None" in text, "看门狗没有用独占锁防重入"
    assert "watchdog.lock" in text, "锁文件不是 watchdog.lock"
    # 2) 冷却 + 退避阶梯
    assert "[int]$CooldownMinutes = 3" in text, "缺少冷却期默认值"
    assert "$BackoffLadder" in text, "缺少退避阶梯"
    assert "restart_suppressed_backoff" in text, "缺少退避抑制事件"
    # 3) 熔断
    assert "[int]$FailureThreshold = 5" in text, "缺少熔断阈值默认值"
    assert "suspended" in text, "缺少熔断状态"
    assert "restart_suppressed_suspended" in text, "缺少熔断抑制事件"
    # 健康探测必须同时看端口与 /health：只连端口会把半死的进程当成活着。
    assert "Test-PortListening" in text and "Test-Health" in text, "缺少端口/健康两种探测"
    assert "/health" in text, "没有请求 /health"
    # 端口被占但不健康时不许杀进程：那是运维判断，不是脚本判断。
    # 只看可执行代码 —— 帮助注释里写着 "manual Stop-Process" 是在解释它要补哪种
    # 窗口。注释形态有两种（行注释 # / 块注释 <# #>），都要先剥掉。
    code = re.sub(r"<#.*?#>", "", text, flags=re.DOTALL)
    code = re.sub(r"(?m)^\s*#.*$", "", code)
    assert "Stop-Process" not in code, "看门狗不该杀进程（只报告不处置）"
    # 状态文件必须原子替换，否则一次崩溃会留下半截 JSON。
    assert "Move-Item -LiteralPath $tmp -Destination $StatePath" in text, "状态文件不是原子替换"


def test_watchdog_does_not_hardcode_a_path_or_wait_forever():
    """看门狗要能从任意克隆目录跑，且单轮必须有上界。"""
    text = (SERVICE_DIR / "watchdog-backend.ps1").read_text(encoding="utf-8-sig")
    assert "$PSScriptRoot" in text, "看门狗没有用 $PSScriptRoot 推导路径"
    assert "[int]$StartWaitSeconds = 60" in text, "拉起后的健康等待没有上界"


def test_setup_watchdog_uses_a_bounded_repeating_trigger():
    """分钟级重复触发器必须无限重复，且单轮执行时间有上限。

    触发器如果没有 EndBoundary，注册后看起来一样但会在某个日期后静默停止；
    执行时限如果沿用 PT0S，一次卡住的探测会因为 IgnoreNew 永久压制后续探测。
    """
    text = (SERVICE_DIR / "setup-watchdog.ps1").read_text(encoding="utf-8-sig")
    code = _code_only(text)
    assert "-RepetitionInterval (New-TimeSpan -Minutes $IntervalMinutes)" in code, "缺少重复间隔"
    assert "$trigger.Repetition.StopAtDurationEnd = $false" in code, "重复会在时限后停止"
    assert "-MultipleInstances IgnoreNew" in code, "看门狗任务没有防并发"
    assert "-ExecutionTimeLimit (New-TimeSpan -Minutes 2)" in code, "看门狗单轮没有执行时限"
    assert "[string]$TaskName = 'LangGraphCollabWatchdog'" in code, "默认任务名不一致"
    # 动作必须显式指定 powershell 与 -File（Restricted 执行策略下 .ps1 关联会失败），
    # 并且必须经 run-hidden.vbs 宿主启动：powershell.exe 自己是 CUI 进程，直接作为
    # 任务动作时 Windows 会给它新分配一个可见控制台，实测每次 3 个窗口。
    assert "-ExecutionPolicy Bypass -File" in code, "没有显式指定执行策略"
    assert "-NonInteractive" in code, "缺少 -NonInteractive，残留提示会让任务永远 Running"
    assert "run-hidden.vbs" in code, "看门狗任务动作没有经过无窗口宿主"
    assert "wscript.exe" in code, "看门狗任务动作没有用 wscript 宿主"
    assert "WindowStyle Hidden" not in code, (
        "-WindowStyle Hidden 对消除窗口无效（实测仍弹 3 个窗口），不要退回去用它"
    )


def _code_only(text: str) -> str:
    """剥掉 PowerShell 注释，只留可执行代码。

    这些脚本的注释里刻意记录了"为什么不用 -WindowStyle Hidden / cmd.exe 直连"
    的实测依据（那是这个决定唯一的存档），所以断言必须只看代码，否则注释本身
    会把断言判红。
    """
    code = re.sub(r"<#.*?#>", "", text, flags=re.DOTALL)
    return re.sub(r"(?m)^\s*#.*$", "", code)


def test_backend_task_action_goes_through_the_hidden_host():
    """主任务动作必须经 run-hidden.vbs，否则每次启动闪一个 cmd 黑框。

    实测三种动作的可见窗口数（同一 payload）：
      cmd.exe /c ...                                  -> 3
      powershell -WindowStyle Hidden -Command ...     -> 3（标题是 powershell.exe）
      wscript //nologo run-hidden.vbs ...             -> 0，且 LastTaskResult 正确透传
    因此这里锁死 wscript 方案，并禁止回退到 cmd.exe 直连。
    """
    text = (SERVICE_DIR / "setup-autostart.ps1").read_text(encoding="utf-8-sig")
    code = _code_only(text)
    assert "run-hidden.vbs" in code, "主任务动作没有经过无窗口宿主"
    assert "$env:SystemRoot\\System32\\wscript.exe" in code, "主任务动作没有用 wscript 宿主"
    assert "-Execute \"$env:SystemRoot\\System32\\cmd.exe\"" not in code, (
        "主任务动作仍在直连 cmd.exe，每次启动都会闪黑框"
    )
    assert "WindowStyle Hidden" not in code, (
        "-WindowStyle Hidden 对消除窗口无效（实测仍弹 3 个窗口），不要退回去用它"
    )
    # 宿主文件必须被显式校验存在，否则注册出来的任务会在运行时静默失败。
    assert "找不到无窗口宿主" in code, "没有校验 run-hidden.vbs 是否存在"


def test_watchdog_launches_through_the_hidden_host():
    """看门狗自己拉起后端时也必须走同一宿主，否则恢复时也会闪窗。"""
    text = (SERVICE_DIR / "watchdog-backend.ps1").read_text(encoding="utf-8-sig")
    code = _code_only(text)
    assert "run-hidden.vbs" in code, "看门狗拉起后端没有经过无窗口宿主"
    assert "$HiddenHost" in code, "看门狗没有引用宿主路径变量"
    assert "-FilePath (Join-Path $env:SystemRoot 'System32\\cmd.exe')" not in code, (
        "看门狗仍在直连 cmd.exe 拉起后端"
    )


def test_hidden_host_returns_the_child_exit_code():
    """宿主必须原样透传退出码，否则后端启动失败在任务里看不出来。

    早期 run-backend.cmd 的 `set "CODE=%ERRORLEVEL%"` 曾经被并进重定向目标，
    导致 launcher.log 里 code 永远是空 —— 那类"失败被吞掉"的问题不能再由宿主
    重复一次：WScript.Quit 必须拿到 shell.Run 的返回值。
    """
    text = (SERVICE_DIR / "run-hidden.vbs").read_text(encoding="ascii")
    assert "WScript.Shell" in text, "宿主没有用 WScript.Shell"
    assert "shell.Run(command, 0, True)" in text, (
        "宿主没有以隐藏窗口+同步等待方式启动子进程"
    )
    assert "WScript.Quit exitCode" in text, "宿主没有把子进程退出码透传出去"
    assert "Chr(34)" in text, "宿主没有给每个参数单独加引号（含空格的路径会断）"


def test_hidden_host_callers_pass_the_batch_flag():
    """每个调用方都必须带 //B，否则 WSH 的模态错误框会把任务永久挂住。

    实测：目标文件不存在时，`wscript //nologo ...` 会让 Windows Script Host 弹出
    `#32770 Windows Script Host` 模态框并一直等待 —— 进程不退出，任务状态永远
    Running，而且这种挂起不会被 IgnoreNew 之外的任何设置清理掉。同一命令加 //B
    后立即退出（缺目标时 exit 2），正常路径的退出码仍然原样透传（实测 exit /b 7
    -> 7）。因此 //B 是三个调用方的硬性要求，不是可选修饰。
    """
    callers = (
        ("setup-autostart.ps1", "utf-8-sig"),
        ("setup-watchdog.ps1", "utf-8-sig"),
        ("watchdog-backend.ps1", "utf-8-sig"),
    )
    for name, encoding in callers:
        code = _code_only((SERVICE_DIR / name).read_text(encoding=encoding))
        arguments = [line for line in code.splitlines() if "//nologo" in line]
        assert arguments, f"{name} 没有引用无窗口宿主"
        for line in arguments:
            assert "//B" in line, (
                f"{name} 的宿主调用缺少 //B；WSH 报错时会弹模态框并挂住任务：{line.strip()}"
            )


def test_setup_script_adds_resume_and_unlock_triggers():
    """只有登录触发器时，休眠唤醒或手动 kill 之后没人再拉起来。

    默认触发器必须能在【非管理员】账户下注册成功，这是硬约束：本机实测
    -AtStartup 在 Limited principal 下报 Access is denied (0x80070005)，
    而 logon / unlock / event 三种触发器都能注册。所以默认用事件订阅而不是
    startup 触发器，boot 触发器保留为需要提权的可选项。
    """
    text = (SERVICE_DIR / "setup-autostart.ps1").read_text(encoding="utf-8-sig")
    assert "MSFT_TaskEventTrigger" in text, "缺少唤醒事件触发器"
    assert "Microsoft-Windows-Power-Troubleshooter" in text, "唤醒事件订阅的不是电源事件源"
    assert "MSFT_TaskSessionStateChangeTrigger" in text, "缺少解锁触发器"
    assert "StateChange = [uint32]8" in text, "解锁触发器的 StateChange 值不对"
    assert "$triggers += $resume" in text, "唤醒触发器没有加入触发器列表"
    assert "$triggers += $unlock" in text, "解锁触发器没有加入触发器列表"
    # 默认路径绝不能包含 AtStartup：那会让非管理员注册直接失败。
    assert "$triggers += $boot" in text.split("if ($IncludeBootTrigger)")[1], (
        "startup 触发器必须在 -IncludeBootTrigger 分支里"
    )
    assert text.index("if ($IncludeBootTrigger)") < text.index("$triggers += $boot"), (
        "startup 触发器没有被开关保护"
    )
    # 必须仍然只用 Limited：非管理员账号注册 Highest 会直接失败。
    assert "-RunLevel Highest" not in text
    # 触发器变多后仍然要抑制重复告警行为：用 -Trigger $triggers 注册。
    assert "-Trigger $triggers" in text, "注册时没有使用触发器列表"


def test_watchdog_setup_and_removal_are_separate_from_the_backend():
    """看门狗必须能独立装卸：撤掉安全网不该顺手把服务切了。"""
    remove = (SERVICE_DIR / "remove-watchdog.ps1").read_text(encoding="utf-8-sig")
    assert "Unregister-ScheduledTask" in remove, "卸载脚本没有删除任务"
    assert "Stop-Process" not in remove, "卸载看门狗不该杀后端进程"
    assert "remove-autostart.ps1" in remove, "没有在提示里指路正确的手动停机命令"


def test_readme_documents_lifecycle_and_watchdog():
    """自愈机制是"看不见的行为"，不写清楚就会被当成幽灵进程。"""
    text = (SERVICE_DIR / "README.md").read_text(encoding="utf-8")
    assert "lifecycle.jsonl" in text, "README 没有说明生命周期日志"
    assert "watchdog" in text.lower(), "README 没有说明看门狗"
    assert "熔断" in text or "suspended" in text, "README 没有说明熔断"
    assert "TaskScheduler/Operational" in text, "README 没有说明任务引擎日志通道"
