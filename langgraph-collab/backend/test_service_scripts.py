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

CMD_FILES = ("run-backend.cmd", "setup-autostart.cmd", "remove-autostart.cmd")
PS1_FILES = ("setup-autostart.ps1", "remove-autostart.ps1", "status-backend.ps1")

UTF8_BOM = b"\xef\xbb\xbf"


def _all_scripts():
    return [SERVICE_DIR / name for name in CMD_FILES + PS1_FILES]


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
