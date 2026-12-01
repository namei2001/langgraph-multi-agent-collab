"""``.env`` 载入的行为钉子。

关键约束只有一条：**进程环境变量优先于 .env**。反过来的话，
容器/CI 里用真实环境变量覆盖就失效了，而这恰恰是最常见的部署方式。
"""

import os

import env_file
from env_file import load_env_file, parse_env_text


def test_parse_env_text_handles_comments_quotes_and_export():
    text = """
# 注释行
MODELGO_API_KEY=mgk_live_abc

export DEEPSEEK_API_KEY="sk-123"
QUOTED='single'
SPACED = value with spaces
NO_EQUALS_LINE
=stray
"""
    env = parse_env_text(text)
    assert env["MODELGO_API_KEY"] == "mgk_live_abc"
    assert env["DEEPSEEK_API_KEY"] == "sk-123"
    assert env["QUOTED"] == "single"
    assert env["SPACED"] == "value with spaces"
    assert "NO_EQUALS_LINE" not in env


def test_load_env_file_is_noop_when_missing(tmp_path, monkeypatch):
    target = tmp_path / "nope.env"
    assert load_env_file(target) == {}
    assert not target.exists()


def test_load_env_file_sets_and_reports(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("A_KEY=1\nB_KEY=2\n", encoding="utf-8")
    monkeypatch.delenv("A_KEY", raising=False)
    monkeypatch.delenv("B_KEY", raising=False)

    applied = load_env_file(path)
    assert applied == {"A_KEY": "1", "B_KEY": "2"}
    assert os.environ["A_KEY"] == "1"


def test_process_env_wins_over_env_file(tmp_path, monkeypatch):
    """已存在的环境变量不被 .env 覆盖——这是部署时覆盖配置的正确语义。"""
    path = tmp_path / ".env"
    path.write_text("MODELGO_API_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("MODELGO_API_KEY", "from-process")

    applied = load_env_file(path)
    assert applied == {}
    assert os.environ["MODELGO_API_KEY"] == "from-process"


def test_override_flag_forces_file_values(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("MODELGO_API_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("MODELGO_API_KEY", "from-process")

    load_env_file(path, override=True)
    assert os.environ["MODELGO_API_KEY"] == "from-file"


def test_repository_env_example_has_no_real_secrets():
    """模板里必须是占位符，防止有人把真密钥提交进去。"""
    from pathlib import Path

    example = Path(env_file.__file__).parent / ".env.example"
    text = example.read_text(encoding="utf-8")
    assert "mgk_live_aPr" not in text
    assert "sk-ded7f3" not in text
    assert "MODELGO_API_KEY=" in text
    assert "DEEPSEEK_API_KEY=" in text


def test_launch_script_does_not_contain_secrets():
    """启动脚本不许硬编码密钥——第 4 项整改的硬要求。"""
    from pathlib import Path

    root = Path(env_file.__file__).parent
    for name in ("run-backend.cmd", "start.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert "mgk_live_aPr" not in text, f"{name} 里出现了真实 ModelGo 密钥"
        assert "sk-ded7f3" not in text, f"{name} 里出现了真实 DeepSeek 密钥"
