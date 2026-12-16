"""把 LangGraph 侧真实发生的模型调用用量，可靠地送进 @dsh-api-usage-tracker。

为什么需要这一层：LangGraph 的模型调用走的是它自己的 Python 客户端，不经过
DSH 的 ``llm/stream`` 钩子，所以追踪器根本看不到这些调用。这里在唯一的调用
汇聚点（``structured.invoke_structured``）采集用量，再投递给追踪器新增的受控
本机路由。

四条投递边界，每条都针对一个具体的失败模式：

1. **出口零网络等待**：模型调用出口只做序列化 + 本地原子落盘，HTTP 全交给
   独立的后台发送线程。追踪器没启动、端口不通、响应很慢，都不会拖慢模型调用。

2. **可恢复投递**：一条记录先写成 outbox 目录里的独立文件（临时文件写入、
   flush、fsync，再 ``os.replace`` 换名），发送成功才删除。进程崩溃后重启，
   残留文件会被重新投递。一条记录永远复用同一个 call_id，接收端据此幂等。

3. **队首不阻塞**：接收端返回 4xx（格式不合法、体积超限）时，该条记录移入
   ``outbox/dead/`` 并继续处理后面的记录——一条坏记录不能把整条链路堵死。
   5xx/超时按指数退避重试，次数达到上限同样移入 ``dead/``。401 单独处理：
   先重读共享密钥文件（密钥可能刚生成或刚轮换），重试若干次仍 401 才判定为
   配置故障。

4. **时间窗**：调用时间与投递时间分开看。接收端只拒绝"未来"的时间戳，不拒绝
   历史时间戳——否则一次长时间离线积压会让所有记录永久无法入账。

明确声明的不可恢复窗口：进程在"模型调用返回后、outbox 文件 fsync 完成前"
被强杀，或本地写盘失败，则该次调用丢失。这是本机进程内采集的固有边界，
不假装能补回。
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Iterable

# 追踪器数据目录。与插件侧一致：``DSH_PROFILE_DIR`` 优先，其次 ``~/.deepseek-harness``。
DEFAULT_DATA_DIR = Path.home() / ".deepseek-harness" / "api-usage-tracker"

#: 只有发往这个网关的调用才被当作 ModelGo 计价口径上报。别的网关即使模型同名
#: 也不能套用 ModelGo 的价目表，那会把别人的流量按别家的费率报价。
MODELGO_HOST = "api.modelgo.ai"

#: 接收端路由（插件注册在本机 DSH webServer 上）。
INGEST_PATH = "/api-usage-tracker/external"

#: 单次投放的 HTTP 超时。故意取小值：出口不等待网络，发送线程等太久只会
#: 拖长队列，而失败重投是安全的（幂等）。
SEND_TIMEOUT_SECONDS = 3.0

#: 退避序列（秒）。用尽后转死信，不再无限重试。
BACKOFF_SECONDS = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)

#: 单条记录的最大重试次数（不含 401 的密钥刷新重试）。
MAX_ATTEMPTS = 8

#: 401 时重读密钥文件后额外重试次数。
MAX_AUTH_REFRESH = 3

VALID_ROLES = ("gemini", "gpt", "deepseek")


def data_dir() -> Path:
    """追踪器数据目录。

    解析顺序：``DSH_USAGE_DIR``（测试隔离用的绝对覆盖）→ ``DSH_PROFILE_DIR``
    （DSH 配置目录，本机部署可能不是默认位置）→ 默认 ``~/.deepseek-harness``。
    三者都落在 ``api-usage-tracker`` 子目录下，与插件侧写端保持一致。
    """
    override = os.environ.get("DSH_USAGE_DIR")
    if override:
        return Path(override)
    profile = os.environ.get("DSH_PROFILE_DIR")
    if profile:
        return Path(profile) / "api-usage-tracker"
    return DEFAULT_DATA_DIR


def ingest_url() -> str | None:
    """解析接收端点地址。

    优先 ``DSH_INGEST_URL``（部署时显式指定），否则读插件写下的
    ``ingest-endpoint.json``。插件是本机唯一知道真实监听端口的一方（DSH web
    端口是动态的），所以由它交付地址，避免在两边各写一份端口配置而漂移。
    """
    explicit = os.environ.get("DSH_INGEST_URL")
    if explicit:
        return explicit
    try:
        payload = json.loads((data_dir() / "ingest-endpoint.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    origin = payload.get("origin")
    path = payload.get("path") or INGEST_PATH
    if not isinstance(origin, str) or not origin:
        return None
    only_loopback = payload.get("loopbackOnly")
    if only_loopback is False:
        # 只接受本机端点：插件声明不是 loopback 时宁可不投，也不把用量发出去。
        return None
    return origin.rstrip("/") + path


def ingest_token() -> str | None:
    """读共享密钥。文件不存在返回 None（此时不投递，等插件先生成）。"""
    try:
        value = (data_dir() / "ingest-token").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value or None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def normalize_usage(message: Any) -> dict:
    """把 LangChain 消息上的用量规整成追踪器的三量口径。

    实测依据（改这里之前先重新核对）：

    * ``langchain_openai/chat_models/base.py`` 的 ``_create_usage_metadata``：
      ``input_tokens`` 直接取 ``prompt_tokens``，**包含**缓存命中部分，并且不做
      减除；``input_token_details["cache_read"]`` 单独取 ``cached_tokens``。
    * ``langchain_deepseek/chat_models.py``：DeepSeek 把缓存命中放在顶层
      ``prompt_cache_hit_tokens``，该库把它写进 ``input_token_details.cache_read``，
      而 ``prompt_tokens`` 本身就是 ``hit + miss``。

    所以缓存命中是 input 的子集，上报时必须减掉，否则会把缓存部分按全价重复计费。
    ``output_tokens`` 已经包含推理 token（``output_token_details.reasoning`` 是它的
    子集），所以推理不再单独计价。

    任何一项缺失或不是整数，就整体判 ``unknown``——不拿 0 冒充"用量为零"，
    因为 0 会让费用显示成"这次没花钱"。
    """
    usage = getattr(message, "usage_metadata", None) or {}
    if not isinstance(usage, dict):
        return {"status": "unknown", "input": None, "output": None, "cacheRead": None}

    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    if not _is_int(input_tokens) or not _is_int(output_tokens):
        return {"status": "unknown", "input": None, "output": None, "cacheRead": None}

    details = usage.get("input_token_details") or {}
    cache_read = 0
    if isinstance(details, dict):
        raw = details.get("cache_read")
        if raw is not None:
            if not _is_int(raw):
                return {"status": "unknown", "input": None, "output": None, "cacheRead": None}
            cache_read = raw

    if cache_read < 0 or cache_read > input_tokens or input_tokens < 0 or output_tokens < 0:
        # 自相矛盾的用量：宁可判 unknown，也不报一个会让总账对不上的数。
        return {"status": "unknown", "input": None, "output": None, "cacheRead": None}

    return {
        "status": "known",
        "input": input_tokens - cache_read,
        "output": output_tokens,
        "cacheRead": cache_read,
    }


def attribution(model: Any) -> dict | None:
    """从模型实例上取归属信息。

    必须绑到实例而不是查全局 role→host 映射：同一角色可以被重建成不同实例
    （换 provider、并行实例、回退），模块级映射无法证明查到的 host 属于本次
    真正执行的那个实例。取不到归属就返回 None，调用方不上报。
    """
    role = getattr(model, "_dslg_role", None)
    host = getattr(model, "_dslg_host", None)
    if not isinstance(role, str) or role not in VALID_ROLES:
        return None
    if not isinstance(host, str) or not host:
        return None
    if host.lower() != MODELGO_HOST:
        return None
    name = getattr(model, "_dslg_model", None)
    return {"role": role, "host": host.lower(), "model": name if isinstance(name, str) else None}


def build_entry(
    *,
    model: Any,
    call_id: str,
    started_ms: int,
    message: Any = None,
    error: BaseException | None = None,
    session: str | None = None,
) -> dict | None:
    """组装一条待投递记录；不需要上报时返回 None。"""
    who = attribution(model)
    if who is None:
        return None
    usage = normalize_usage(message) if message is not None else {
        "status": "unknown",
        "input": None,
        "output": None,
        "cacheRead": None,
    }
    model_name = who["model"]
    if not model_name and message is not None:
        meta = getattr(message, "response_metadata", None) or {}
        if isinstance(meta, dict) and isinstance(meta.get("model_name"), str):
            model_name = meta["model_name"]
    if not model_name:
        # 连模型名都不知道就无法计价，上报只会产生一行"未配置单价"的噪音。
        return None
    return {
        "callId": call_id,
        "role": who["role"],
        "host": who["host"],
        "model": model_name,
        "ts": started_ms,
        "usageStatus": usage["status"],
        "input": usage["input"],
        "output": usage["output"],
        "cacheRead": usage["cacheRead"],
        "finish": "error" if error is not None else "stop",
        # session 缺失就写 null 并说明是缺失值，绝不编造一个看起来像真的会话标识。
        "session": session if isinstance(session, str) and session else None,
    }


class Outbox:
    """一条记录一个文件的持久待发队列。

    一条一个文件而不是追加进单个 JSONL：删除文件就是"这条已送达"的原子标记，
    不需要游标，也不存在"尾行写了一半、下一条拼到残行后面"的问题。
    文件名以毫秒时间戳零填充开头，按名排序即按时间排序。
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.dir = root / "outbox"
        self.dead = self.dir / "dead"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dead.mkdir(parents=True, exist_ok=True)
        self._recover_tail()

    def _recover_tail(self) -> None:
        """把上次中断留下的未完成文件移出待发队列。

        原子换名保证正常写入不会留下半截文件，但进程被强杀在
        ``os.replace`` 之前会留下 ``.tmp``；这些不能当成合法记录投递。
        """
        for path in self.dir.glob("*.tmp"):
            try:
                path.replace(self.dead / (path.name + ".incomplete"))
            except OSError:
                pass
        for path in self.dir.glob("*.json"):
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                try:
                    path.replace(self.dead / (path.name + ".corrupt"))
                except OSError:
                    pass

    def put(self, entry: dict) -> Path:
        """原子落盘一条记录。返回其文件路径。"""
        name = f"{int(entry['ts']):013d}-{entry['callId']}.json"
        final = self.dir / name
        tmp = self.dir / (name + ".tmp")
        body = json.dumps(entry, ensure_ascii=False, sort_keys=True)
        # 先写临时文件并确保真的落盘（flush + fsync），再换名。换名在同一个
        # 目录内是原子的，所以读者永远看不到半截文件。
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, final)
        return final

    def pending(self) -> list[Path]:
        return sorted(self.dir.glob("*.json"), key=lambda p: p.name)

    def done(self, path: Path) -> None:
        try:
            path.unlink()
        except OSError:
            pass

    def bury(self, path: Path, reason: str) -> None:
        try:
            path.replace(self.dead / (path.name + f".{reason}"))
        except OSError:
            pass


class Sender:
    """有界后台发送线程。

    HTTP 全部发生在这里，模型调用出口不等它。这样"出口 2 秒内返回"不依赖
    网络状况，也不会因为 socket 超时不是整体时限而出现"捕获了异常但仍然等了
    很久"。
    """

    def __init__(self, outbox: Outbox, *, url_provider=ingest_url, token_provider=ingest_token) -> None:
        self.outbox = outbox
        self._url_provider = url_provider
        self._token_provider = token_provider
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        # 交付轮次串行化：见 drain() 的说明。
        self._drain_lock = threading.Lock()
        self.stats = {
            "sent": 0,
            "retried": 0,
            "buried": 0,
            "authRefreshed": 0,
            "lastError": None,
            "lastSentAt": None,
        }

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="usage-reporter", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        self._wake.set()
        thread = self._thread
        if thread:
            thread.join(timeout)

    def kick(self) -> None:
        self._wake.set()

    def queue_depth(self) -> int:
        try:
            return len(self.outbox.pending())
        except OSError:
            return -1

    # -- delivery ----------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(2.0)
            self._wake.clear()
            if self._stop.is_set():
                break
            self.drain()

    def drain(self, *, max_items: int = 50) -> int:
        """尽力投递一轮，返回本轮成功条数。永远不抛异常。

        用非阻塞锁串行化，因为背景线程和 ``Reporter.flush()`` 会同时调用它。
        没有这把锁时，两个 drain 会拿到同一份 ``pending()`` 快照并各自投递同一个
        文件——接收端去重是"先查后写"，再重叠一次就变成两条记录（实测出现过：
        同一 callId 在 records.jsonl 里写了两遍，等于重复计费）。抢不到锁说明
        另一轮正在投递，直接返回 0 即可，那些记录本来就会被那轮处理。
        """
        if not self._drain_lock.acquire(blocking=False):
            return 0
        try:
            sent = 0
            for path in self.outbox.pending()[:max_items]:
                if self._stop.is_set():
                    break
                try:
                    outcome = self._deliver(path)
                except Exception as exc:  # 发送线程绝不能因为一条记录而死掉
                    self._note_error(exc)
                    continue
                if outcome == "sent":
                    sent += 1
            return sent
        finally:
            self._drain_lock.release()

    def _deliver(self, path: Path) -> str:
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.outbox.bury(path, "unreadable")
            self.stats["buried"] += 1
            return "buried"

        attempts = 0
        auth_refreshes = 0
        while attempts < MAX_ATTEMPTS:
            if self._stop.is_set():
                return "stopped"
            url = self._url_provider()
            token = self._token_provider()
            if not url or not token:
                # 插件还没生成端点/密钥，不是这条记录的错：留在队列里等。
                self.stats["lastError"] = "endpoint-or-token-unavailable"
                return "waiting"

            status, body = self._post(url, token, entry)
            if status == 200:
                self.outbox.done(path)
                self.stats["sent"] += 1
                self.stats["lastSentAt"] = int(time.time() * 1000)
                return "sent"
            if status == 202:
                # 接收端只做了入队，未确认持久化：不算送达，稍后重投（幂等）。
                self.stats["retried"] += 1
                return "accepted"
            if status == 401:
                # 密钥可能刚生成或轮换：重读文件再试，而不是立刻放弃。
                if auth_refreshes < MAX_AUTH_REFRESH:
                    auth_refreshes += 1
                    self.stats["authRefreshed"] += 1
                    attempts += 1
                    time.sleep(0.5)
                    continue
                self.outbox.bury(path, "auth-failed")
                self.stats["buried"] += 1
                self.stats["lastError"] = "auth-failed"
                return "buried"
            if status in (400, 413, 422):
                # 这一条本身不合法：隔离掉，让后面的记录继续走。
                self.outbox.bury(path, f"rejected-{status}")
                self.stats["buried"] += 1
                self.stats["lastError"] = f"rejected-{status}:{body[:120] if body else ''}"
                return "buried"

            # 5xx、超时、连接失败：退避后重试同一条。
            delay = BACKOFF_SECONDS[min(attempts, len(BACKOFF_SECONDS) - 1)]
            attempts += 1
            self.stats["retried"] += 1
            if attempts >= MAX_ATTEMPTS:
                self.outbox.bury(path, f"failed-{status or 'neterr'}")
                self.stats["buried"] += 1
                return "buried"
            self._stop.wait(min(delay, 5.0))
        return "gaveup"

    def _post(self, url: str, token: str, entry: dict) -> tuple[int | None, str]:
        payload = json.dumps(entry, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=payload,
            method="POST",
            headers={
                "content-type": "application/json",
                "x-ingest-token": token,
                # 固定 UA，方便接收端识别这是受控本机投递而不是浏览器请求。
                "user-agent": "dsh-langgraph-usage-reporter/1",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=SEND_TIMEOUT_SECONDS) as response:
                body = response.read(2048).decode("utf-8", "replace")
                return response.status, body
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read(512).decode("utf-8", "replace")
            except Exception:
                body = ""
            return exc.code, body
        except Exception as exc:
            self._note_error(exc)
            return None, ""

    def _note_error(self, exc: BaseException) -> None:
        text = f"{type(exc).__name__}: {exc}"
        self.stats["lastError"] = text[:200]


class Reporter:
    """对外唯一入口：``report()`` 永不影响模型调用结果。"""

    def __init__(self, *, enabled: bool | None = None, root: Path | None = None) -> None:
        if enabled is None:
            enabled = os.environ.get("DSLG_USAGE_REPORT", "1") != "0"
        self.enabled = enabled
        self.outbox: Outbox | None = None
        self.sender: Sender | None = None
        self._start_error: str | None = None
        if not enabled:
            return
        try:
            self.outbox = Outbox(root or data_dir())
            self.sender = Sender(self.outbox)
            self.sender.start()
        except Exception as exc:  # 落盘不可用也不能让后端起不来
            self._start_error = f"{type(exc).__name__}: {exc}"
            self.outbox = None
            self.sender = None

    def report(
        self,
        *,
        model: Any,
        call_id: str,
        started_ms: int,
        message: Any = None,
        error: BaseException | None = None,
        session: str | None = None,
    ) -> bool:
        """落盘一条记录并唤醒发送线程。返回是否真的写进了 outbox。"""
        if not self.enabled or self.outbox is None:
            return False
        try:
            entry = build_entry(
                model=model,
                call_id=call_id,
                started_ms=started_ms,
                message=message,
                error=error,
                session=session,
            )
            if entry is None:
                return False
            self.outbox.put(entry)
        except Exception:
            # 采集侧任何异常都不得冒泡到模型调用：宁可丢这一条（已声明的
            # 不可恢复窗口），也不能让一次成功的模型调用因为记账失败而报错。
            return False
        if self.sender is not None:
            self.sender.kick()
        return True

    def status(self) -> dict:
        return {
            "enabled": self.enabled,
            "startError": self._start_error,
            "queueDepth": self.sender.queue_depth() if self.sender else -1,
            "outbox": str(self.outbox.dir) if self.outbox else None,
            "endpoint": ingest_url(),
            "tokenPresent": ingest_token() is not None,
            "stats": dict(self.sender.stats) if self.sender else {},
        }

    def flush(self, *, rounds: int = 3) -> int:
        """同步投递几轮（供测试与退出时使用）。"""
        if self.sender is None:
            return 0
        total = 0
        for _ in range(rounds):
            total += self.sender.drain()
        return total


_REPORTER: Reporter | None = None
_REPORTER_LOCK = threading.Lock()


def get_reporter() -> Reporter:
    """进程级单例。"""
    global _REPORTER
    with _REPORTER_LOCK:
        if _REPORTER is None:
            _REPORTER = Reporter()
        return _REPORTER


def peek_reporter() -> Reporter | None:
    """已创建的单例；没创建过返回 ``None``（不会顺手造一个出来）。

    退出路径要用这个：进程正常退出时若还没有 reporter，不该为了"排空"去
    新建一个 outbox 目录 + 发送线程——那既没有意义，又会在只跑测试、从不
    调模型的进程里留下副作用。
    """
    global _REPORTER
    with _REPORTER_LOCK:
        return _REPORTER


def reset_reporter(reporter: Reporter | None = None) -> Reporter | None:
    """替换单例（测试用）。返回旧实例。"""
    global _REPORTER
    with _REPORTER_LOCK:
        previous = _REPORTER
        if previous is not None and previous.sender is not None:
            previous.sender.stop()
        _REPORTER = reporter
        return previous


def new_call_id() -> str:
    return str(uuid.uuid4())


def now_ms() -> int:
    return int(time.time() * 1000)


__all__ = [
    "BACKOFF_SECONDS",
    "DEFAULT_DATA_DIR",
    "INGEST_PATH",
    "MAX_ATTEMPTS",
    "MODELGO_HOST",
    "Outbox",
    "Reporter",
    "Sender",
    "VALID_ROLES",
    "attribution",
    "build_entry",
    "data_dir",
    "get_reporter",
    "ingest_token",
    "ingest_url",
    "new_call_id",
    "normalize_usage",
    "now_ms",
    "peek_reporter",
    "reset_reporter",
]
