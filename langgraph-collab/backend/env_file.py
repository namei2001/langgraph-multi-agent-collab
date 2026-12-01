"""读 ``.env`` 的最小实现，避免为一个文件格式引入额外依赖。

只支持最常见的一种写法：``KEY=VALUE``，忽略空行与 ``#`` 注释，
允许值两端带引号，允许行首 ``export ``。不支持行内注释与多行值——
真要那些特性就该上 python-dotenv，这里的定位只是"把密钥从源码里搬出来"。

刻意**不**覆盖已存在的环境变量：进程环境优先于文件，这样容器/CI 里
用真实环境变量覆盖 .env 是自然生效的，不需要额外开关。
"""

from __future__ import annotations

import os
from pathlib import Path


def parse_env_text(text: str) -> dict[str, str]:
    """把 ``.env`` 内容解析成字典（不做任何环境写入，便于单测）。"""
    env: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        env[key] = value
    return env


def load_env_file(path: str | os.PathLike | None = None, *, override: bool = False) -> dict[str, str]:
    """读取 ``.env`` 并写入 ``os.environ``。

    返回**本次实际写入**的键值对；文件不存在时返回空字典（不是错误：
    用真实环境变量启动是完全合法的用法）。
    """
    if path is None:
        path = Path(__file__).parent / ".env"
    env_path = Path(path)
    if not env_path.exists():
        return {}

    applied: dict[str, str] = {}
    for key, value in parse_env_text(env_path.read_text(encoding="utf-8")).items():
        if not override and os.environ.get(key):
            continue
        os.environ[key] = value
        applied[key] = value
    return applied


__all__ = ["load_env_file", "parse_env_text"]
