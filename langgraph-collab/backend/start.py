"""统一启动入口：加载 .env → 装配 uvicorn。

为什么不让 ``run-backend.cmd`` 直接 set 密钥：那样密钥就落进了脚本，
一提交就泄露。这里把密钥留在 ``.env``（已 gitignore），脚本只负责跑这个文件。

监听地址固定 127.0.0.1，与插件 ``cordis.patch.yml`` 里声明的 endpoint
保持一致；换端口必须同时改插件配置，所以允许用 ``PORT`` 覆盖但打印提醒。
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime

from env_file import load_env_file

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def _write_lifecycle(event: str, *, port: int | None = None, code: int | None = None,
                     detail: str = "") -> None:
    """向 ``BACKEND_LIFECYCLE_LOG`` 追加一行 JSON 生命周期事件。

    为什么由 Python 也写一份：启动器只知道「我把进程拉起来了」，不知道
    uvicorn 是否真的完成了应用启动；而进程被硬终止时（没有控制台，收不到
    Ctrl+C）启动器连退出码都可能拿不到。这里在应用启动前后各写一条，能把
    「拉起来了但没启动完」和「启动完后又没了」区分开。

    任何写失败都只是少一条日志，绝不上升到异常：可观测性不能成为后端起不
    来的理由。字段与 ``run-backend.cmd`` / ``watchdog-backend.ps1`` 写出的
    行保持一致（ts/source/event/pid/port/code/detail），便于按流解析。
    """
    path = (os.getenv("BACKEND_LIFECYCLE_LOG") or "").strip()
    if not path:
        return
    entry = {
        "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": "start",
        "event": event,
        "pid": os.getpid(),
        "port": port,
        "code": code,
        "detail": detail,
    }
    try:
        with open(path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _write_pid_file() -> str | None:
    """把本进程 PID 写进 ``BACKEND_PID_FILE``，返回写入的路径。

    为什么需要：启动器现在用 pythonw.exe 起后端，进程没有控制台，也（通常）
    没有父进程可等待，``status-backend.ps1`` / ``remove-autostart.ps1`` 只能
    靠「谁在监听 8000」反查 PID。一旦端口被别的进程占用、或后端启动失败但
    端口另有监听者，这种反查就会指向错误的进程。pid 文件由进程自己写，指向
    的是真正跑 uvicorn 的那个 PID。

    任何写失败都只警告不阻止启动：缺少可观测性不能成为"后端起不来"的理由。
    """
    path = (os.getenv("BACKEND_PID_FILE") or "").strip()
    if not path:
        return None
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="ascii", newline="\n") as fh:
            fh.write(f"{os.getpid()}\n")
    except OSError as exc:
        print(f"[start] 警告：无法写入 pid 文件 {path}：{exc}", file=sys.stderr)
        return None
    return path


def _remove_pid_file(path: str | None) -> None:
    """正常退出时删掉自己写的 pid 文件。

    只在内容仍是本进程 PID 时才删：上一代实例的退出不能抹掉新一代的 pid 文件。
    """
    if not path:
        return
    try:
        with open(path, encoding="ascii") as fh:
            recorded = fh.read().strip()
        if recorded == str(os.getpid()):
            os.remove(path)
    except OSError:
        # 文件已被删/无权读写都无所谓，退出路径不该因此报错。
        pass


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
    pid_file = _write_pid_file()
    _write_lifecycle("boot", port=port, detail=f"python={sys.version.split()[0]}")
    try:
        uvicorn.run("server:app", host=host, port=port)
    except BaseException as exc:
        # BaseException, not Exception: uvicorn.run returns normally on a signal
        # in some paths and raises KeyboardInterrupt/SystemExit in others, and a
        # lifecycle line only on the happy path would not answer "did it crash?".
        _write_lifecycle("crash", port=port, detail=f"{type(exc).__name__}: {exc}")
        raise
    else:
        _write_lifecycle("shutdown", port=port, code=0)
    finally:
        _remove_pid_file(pid_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
