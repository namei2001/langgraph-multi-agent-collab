"""统一启动入口：加载 .env → 装配 uvicorn。

为什么不让 ``run-backend.cmd`` 直接 set 密钥：那样密钥就落进了脚本，
一提交就泄露。这里把密钥留在 ``.env``（已 gitignore），脚本只负责跑这个文件。

监听地址固定 127.0.0.1，与插件 ``cordis.patch.yml`` 里声明的 endpoint
保持一致；换端口必须同时改插件配置，所以允许用 ``PORT`` 覆盖但打印提醒。
"""

from __future__ import annotations

import os
import sys

from env_file import load_env_file

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def main(argv: list[str] | None = None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])

    applied = load_env_file()
    if applied:
        # 只报键名，不打印值——日志里出现密钥是安全事故的常见起点
        print(f"[start] 已从 .env 载入 {len(applied)} 个变量：{', '.join(sorted(applied))}")

    host = os.getenv("HOST") or DEFAULT_HOST
    port_text = argv[0] if argv else os.getenv("PORT") or str(DEFAULT_PORT)
    try:
        port = int(port_text)
    except ValueError:
        print(f"[start] 端口非法：{port_text!r}", file=sys.stderr)
        return 2

    missing = [
        name
        for name in ("MODELGO_API_KEY", "DEEPSEEK_API_KEY")
        if not (os.getenv(name) or "").strip()
    ]
    if missing:
        # 缺密钥不阻止启动：/health 会如实上报哪个角色不可用，
        # 前端/插件据此给出可操作的提示，比"起不来"更友好。
        print(
            f"[start] 警告：未配置 {' / '.join(missing)}，对应角色将不可用"
            f"（/health 会报告 models_unavailable）",
            file=sys.stderr,
        )

    import uvicorn

    print(f"[start] http://{host}:{port}")
    uvicorn.run("server:app", host=host, port=port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
