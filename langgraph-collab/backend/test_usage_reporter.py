"""``usage_reporter`` 的行为钉子。

这里每一条都对着一个具体的、真实会发生的失败模式：缓存重复计费、用量缺失被
当成 0、角色查表代替实例归属、离线积压被丢弃、一条坏记录堵死队列、清空后旧
记录复活。断言写成"必须这样"，因为这些都是评审反复指出的边界。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

import usage_reporter as ur
from usage_reporter import (
    INGEST_PATH,
    MODELGO_HOST,
    Outbox,
    Reporter,
    Sender,
    attribution,
    build_entry,
    ingest_token,
    ingest_url,
    normalize_usage,
)


# --------------------------------------------------------------------------- #
# 测试替身：LangChain 的 AIMessage 只需要属性，不必真的构造它
# --------------------------------------------------------------------------- #


class FakeMessage:
    def __init__(self, usage_metadata=None, response_metadata=None):
        self.usage_metadata = usage_metadata
        self.response_metadata = response_metadata or {}


class FakeModel:
    """带归属标记的模型实例（真实代码由 ``_stamp_attribution`` 写入这些属性）。"""

    def __init__(self, role="gemini", host=MODELGO_HOST, name="gemini-4-neon"):
        if role is not None:
            self._dslg_role = role
        if host is not None:
            self._dslg_host = host
        if name is not None:
            self._dslg_model = name


@pytest.fixture()
def isolate(monkeypatch, tmp_path):
    """把数据目录与网络全部收进临时目录。"""
    monkeypatch.setenv("DSH_USAGE_DIR", str(tmp_path))
    monkeypatch.delenv("DSH_INGEST_URL", raising=False)
    monkeypatch.delenv("DSLG_USAGE_REPORT", raising=False)
    return tmp_path


# --------------------------------------------------------------------------- #
# 用量口径
# --------------------------------------------------------------------------- #


def test_cached_tokens_are_subtracted_from_input():
    """缓存命中是 input 的子集，不减掉就会按全价重复计费。

    依据：langchain_openai 的 ``_create_usage_metadata`` 让
    ``input_tokens = prompt_tokens``（含缓存），缓存另存于
    ``input_token_details.cache_read``。
    """
    usage = normalize_usage(
        FakeMessage(
            {
                "input_tokens": 100,
                "output_tokens": 40,
                "input_token_details": {"cache_read": 30},
                "output_token_details": {"reasoning": 10},
            }
        )
    )
    assert usage == {"status": "known", "input": 70, "output": 40, "cacheRead": 30}


def test_reasoning_is_not_charged_twice():
    """推理 token 已包含在 output_tokens 里，不能再报一遍。"""
    without = normalize_usage(FakeMessage({"input_tokens": 10, "output_tokens": 20}))
    with_reasoning = normalize_usage(
        FakeMessage(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "output_token_details": {"reasoning": 15},
            }
        )
    )
    assert without == with_reasoning
    assert with_reasoning["output"] == 20


@pytest.mark.parametrize(
    "message",
    [
        None,
        FakeMessage(None),
        FakeMessage({}),
        FakeMessage({"input_tokens": 10}),
        FakeMessage({"output_tokens": 10}),
        FakeMessage({"input_tokens": "10", "output_tokens": 5}),
        FakeMessage({"input_tokens": 10.5, "output_tokens": 5}),
        FakeMessage({"input_tokens": True, "output_tokens": 5}),
        FakeMessage({"input_tokens": -1, "output_tokens": 5}),
        # 缓存大于输入：自相矛盾，不能报一个让总账对不上的数
        FakeMessage({"input_tokens": 10, "output_tokens": 5, "input_token_details": {"cache_read": 50}}),
        FakeMessage({"input_tokens": 10, "output_tokens": 5, "input_token_details": {"cache_read": "3"}}),
    ],
    ids=[
        "none",
        "no-metadata",
        "empty",
        "missing-output",
        "missing-input",
        "string-tokens",
        "float-tokens",
        "bool-tokens",
        "negative-input",
        "cache-exceeds-input",
        "string-cache",
    ],
)
def test_anything_not_fully_reported_is_unknown_not_zero(message):
    """缺一项就整体判 unknown：拿 0 冒充"用量为零"会让费用显示成"没花钱"。"""
    assert normalize_usage(message) == {
        "status": "unknown",
        "input": None,
        "output": None,
        "cacheRead": None,
    }


def test_absent_cache_details_mean_no_cache():
    """没有 cache 明细就是没有缓存，而不是"用量不明"。"""
    usage = normalize_usage(FakeMessage({"input_tokens": 12, "output_tokens": 3}))
    assert usage == {"status": "known", "input": 12, "output": 3, "cacheRead": 0}


# --------------------------------------------------------------------------- #
# 归属：必须绑在实例上
# --------------------------------------------------------------------------- #


def test_attribution_reads_the_instance():
    assert attribution(FakeModel()) == {
        "role": "gemini",
        "host": MODELGO_HOST,
        "model": "gemini-4-neon",
    }


@pytest.mark.parametrize(
    "model",
    [
        FakeModel(host="api.deepseek.com"),
        FakeModel(host=""),
        FakeModel(host=None),
        FakeModel(role=None),
        FakeModel(role="claude"),
        object(),
    ],
    ids=["other-gateway", "empty-host", "no-host", "no-role", "bad-role", "bare-object"],
)
def test_attribution_refuses_anything_it_cannot_prove(model):
    """证明不了归属就不上报——猜一个 host 会把别家流量记到 ModelGo 账上。"""
    assert attribution(model) is None


def test_attribution_is_bound_per_instance_not_looked_up_by_role():
    """同一角色可以有两个实例，各自指向不同网关，必须各认各的。"""
    modelgo = FakeModel(role="gpt", host=MODELGO_HOST, name="gpt-6.2-sol")
    other = FakeModel(role="gpt", host="api.openai.com", name="gpt-6.2-sol")
    assert attribution(modelgo)["host"] == MODELGO_HOST
    assert attribution(other) is None


# --------------------------------------------------------------------------- #
# 记录组装
# --------------------------------------------------------------------------- #


def _entry(model=None, message=None, **kwargs):
    return build_entry(
        model=model or FakeModel(),
        call_id="3f2504e0-4f89-41d3-9a0c-0305e82c3301",
        started_ms=1_700_000_000_000,
        message=message,
        **kwargs,
    )


def test_build_entry_reports_a_known_usage_call():
    entry = _entry(message=FakeMessage({"input_tokens": 100, "output_tokens": 40,
                                        "input_token_details": {"cache_read": 30}}))
    assert entry["callId"] == "3f2504e0-4f89-41d3-9a0c-0305e82c3301"
    assert entry["role"] == "gemini"
    assert entry["host"] == MODELGO_HOST
    assert entry["model"] == "gemini-4-neon"
    assert entry["ts"] == 1_700_000_000_000
    assert entry["usageStatus"] == "known"
    assert (entry["input"], entry["output"], entry["cacheRead"]) == (70, 40, 30)
    assert entry["finish"] == "stop"


def test_build_entry_keeps_unknown_usage_as_nulls():
    entry = _entry(message=None)
    assert entry["usageStatus"] == "unknown"
    assert entry["input"] is None and entry["output"] is None and entry["cacheRead"] is None


def test_build_entry_marks_failures():
    entry = _entry(message=None, error=RuntimeError("boom"))
    assert entry["finish"] == "error"


def test_build_entry_falls_back_to_response_metadata_for_the_model_name():
    model = FakeModel(name=None)
    entry = _entry(model=model, message=FakeMessage({"input_tokens": 1, "output_tokens": 1},
                                                    {"model_name": "gemini-4-neon"}))
    assert entry["model"] == "gemini-4-neon"


def test_build_entry_refuses_when_the_model_name_is_unknown():
    """没有模型名就无法计价，上报只会产生一行"未配置单价"的噪音。"""
    assert _entry(model=FakeModel(name=None), message=FakeMessage({"input_tokens": 1, "output_tokens": 1})) is None


def test_build_entry_refuses_when_attribution_is_missing():
    assert _entry(model=FakeModel(host="api.deepseek.com")) is None


def test_session_is_null_when_missing_and_never_invented():
    assert _entry(message=None)["session"] is None
    assert _entry(message=None, session="thread-abc")["session"] == "thread-abc"
    assert _entry(message=None, session="")["session"] is None


def test_session_carries_the_thread_id_through_the_outbox(isolate, monkeypatch):
    """thread_id 必须原样穿过 outbox 落成 session，而不是停在内存里。"""
    monkeypatch.setattr(Sender, "start", lambda self: None)
    reporter = Reporter(enabled=True, root=isolate)
    try:
        assert reporter.report(
            model=FakeModel(),
            call_id="3f2504e0-4f89-41d3-9a0c-0305e82c3301",
            started_ms=1_700_000_000_000,
            message=FakeMessage({"input_tokens": 10, "output_tokens": 2}),
            session="lg-accept-900",
        ) is True
        files = list(reporter.outbox.dir.glob("*.json"))
        assert len(files) == 1
        entry = json.loads(files[0].read_text(encoding="utf-8"))
        assert entry["session"] == "lg-accept-900"
        # 归属与去重字段不受影响
        assert entry["callId"] == "3f2504e0-4f89-41d3-9a0c-0305e82c3301"
        assert entry["role"] == "gemini"
        assert entry["usageStatus"] == "known"
    finally:
        reporter.sender.stop()


@pytest.mark.parametrize("blank", [None, ""])
def test_a_missing_session_never_blocks_the_report(isolate, monkeypatch, blank):
    """缺线程身份只影响归属，不影响这条账是否要记。"""
    monkeypatch.setattr(Sender, "start", lambda self: None)
    reporter = Reporter(enabled=True, root=isolate)
    try:
        assert reporter.report(
            model=FakeModel(),
            call_id="3f2504e0-4f89-41d3-9a0c-0305e82c3302",
            started_ms=1_700_000_000_000,
            message=FakeMessage({"input_tokens": 10, "output_tokens": 2}),
            session=blank,
        ) is True
        files = list(reporter.outbox.dir.glob("*.json"))
        assert len(files) == 1
        entry = json.loads(files[0].read_text(encoding="utf-8"))
        assert entry["session"] is None
        assert entry["usageStatus"] == "known"
    finally:
        reporter.sender.stop()


# --------------------------------------------------------------------------- #
# Outbox：一条记录一个文件
# --------------------------------------------------------------------------- #


def test_outbox_writes_atomically_and_leaves_no_tmp(tmp_path):
    outbox = Outbox(tmp_path)
    entry = {"callId": "a", "ts": 1_700_000_000_000}
    path = outbox.put(entry)
    assert path.exists()
    assert json.loads(path.read_text(encoding="utf-8")) == entry
    assert list(outbox.dir.glob("*.tmp")) == []


def test_outbox_pending_is_ordered_by_timestamp_prefix(tmp_path):
    outbox = Outbox(tmp_path)
    later = outbox.put({"callId": "b", "ts": 1_700_000_002_000})
    earlier = outbox.put({"callId": "a", "ts": 1_700_000_001_000})
    assert outbox.pending() == [earlier, later]


def test_outbox_recovers_tmp_and_corrupt_files_at_startup(tmp_path):
    """强杀会留下 .tmp；这些不能当成合法记录投递出去。"""
    outbox = Outbox(tmp_path)
    (outbox.dir / "1700000000000-x.json.tmp").write_text('{"callId":"x"', encoding="utf-8")
    (outbox.dir / "1700000000001-y.json").write_text("not json", encoding="utf-8")
    good = outbox.put({"callId": "z", "ts": 1_700_000_000_002})

    survivor = Outbox(tmp_path)  # 重新构造即触发 _recover_tail
    assert survivor.pending() == [good]
    names = sorted(p.name for p in survivor.dead.iterdir())
    assert any(n.endswith(".incomplete") for n in names)
    assert any(n.endswith(".corrupt") for n in names)


def test_outbox_done_and_bury_remove_from_pending(tmp_path):
    outbox = Outbox(tmp_path)
    a = outbox.put({"callId": "a", "ts": 1})
    b = outbox.put({"callId": "b", "ts": 2})
    outbox.done(a)
    outbox.bury(b, "rejected-400")
    assert outbox.pending() == []
    assert any(p.name.endswith(".rejected-400") for p in outbox.dead.iterdir())


# --------------------------------------------------------------------------- #
# Sender：投递语义
# --------------------------------------------------------------------------- #


@pytest.fixture()
def sender(tmp_path, monkeypatch):
    monkeypatch.setattr(ur, "BACKOFF_SECONDS", (0.0, 0.0, 0.0))
    outbox = Outbox(tmp_path)
    instance = Sender(outbox, url_provider=lambda: "http://127.0.0.1:1/x",
                      token_provider=lambda: "tok")
    return instance


def _queue(outbox, call_id="a", ts=None):
    return outbox.put({"callId": call_id, "ts": ts if ts is not None else int(time.time() * 1000)})


def test_sender_removes_the_file_only_after_a_200(sender, monkeypatch):
    path = _queue(sender.outbox)
    monkeypatch.setattr(sender, "_post", lambda url, token, entry: (200, "ok"))
    sent = sender.drain()
    assert sent == 1
    assert not path.exists()
    assert sender.stats["sent"] == 1


def test_sender_treats_202_as_not_delivered_and_keeps_the_file(sender, monkeypatch):
    """202 只代表入队成功，不代表落盘：删掉文件就会真的丢数据。"""
    path = _queue(sender.outbox)
    monkeypatch.setattr(sender, "_post", lambda url, token, entry: (202, "accepted"))
    assert sender.drain() == 0
    assert path.exists()
    assert sender.stats["retried"] == 1


def test_sender_retries_a_401_before_burying(sender, monkeypatch):
    """密钥可能刚生成：先重读再试，不要立刻把记录判死。"""
    path = _queue(sender.outbox)
    calls = {"n": 0}

    def post(url, token, entry):
        calls["n"] += 1
        return (401, "nope")

    monkeypatch.setattr(sender, "_post", post)
    sender.drain()
    assert calls["n"] == ur.MAX_AUTH_REFRESH + 1
    assert not path.exists()
    assert any(p.name.endswith(".auth-failed") for p in sender.outbox.dead.iterdir())
    assert sender.stats["authRefreshed"] == ur.MAX_AUTH_REFRESH


def test_sender_buries_a_rejected_record_instead_of_blocking_the_queue(sender, monkeypatch):
    """队首的一条坏记录不能堵死整条链路：4xx 直接隔离，后面的继续走。"""
    bad = _queue(sender.outbox, "a", ts=1_700_000_000_000)
    good = _queue(sender.outbox, "b", ts=1_700_000_000_001)

    def post(url, token, entry):
        return (200, "ok") if entry["callId"] == "b" else (400, "bad")

    monkeypatch.setattr(sender, "_post", post)
    assert sender.drain() == 1
    assert not bad.exists() and not good.exists()
    assert any(p.name.endswith(".rejected-400") for p in sender.outbox.dead.iterdir())
    assert sender.stats["sent"] == 1


def test_sender_waits_without_burning_the_record_when_the_endpoint_is_absent(sender, monkeypatch):
    """插件还没生成端点不是这条记录的错：留在队列里等，不要判死。"""
    path = _queue(sender.outbox)
    sender._url_provider = lambda: None
    monkeypatch.setattr(sender, "_post", lambda *a: pytest.fail("must not POST without an endpoint"))
    sender.drain()
    assert path.exists()
    assert sender.stats["lastError"] == "endpoint-or-token-unavailable"


def test_sender_buries_after_the_attempt_cap(sender, monkeypatch):
    path = _queue(sender.outbox)
    calls = {"n": 0}

    def post(url, token, entry):
        calls["n"] += 1
        return (502, "bad gateway")

    monkeypatch.setattr(sender, "_post", post)
    sender.drain()
    assert calls["n"] == ur.MAX_ATTEMPTS
    assert not path.exists()
    assert any(p.name.endswith(".failed-502") for p in sender.outbox.dead.iterdir())


def test_sender_buries_an_unreadable_file(sender):
    bad = sender.outbox.dir / "1700000000000-x.json"
    bad.write_text("{broken", encoding="utf-8")
    sender.drain()
    assert not bad.exists()
    assert sender.stats["buried"] == 1


def test_a_crashing_post_does_not_kill_the_drain_loop(sender, monkeypatch):
    _queue(sender.outbox, "a", ts=1_700_000_000_000)

    def post(url, token, entry):
        raise RuntimeError("socket exploded")

    monkeypatch.setattr(sender, "_post", post)
    # drain() 自己吞掉异常并记账，绝不冒泡到调用方
    assert sender.drain() == 0
    assert "socket exploded" in (sender.stats["lastError"] or "")


def test_concurrent_drains_never_deliver_the_same_file_twice(sender, monkeypatch):
    """背景线程与 flush() 会同时 drain；重叠投递同一文件就等于重复计费。

    实测触发过：同一 callId 在 records.jsonl 里写了两遍。接收端去重是"先查
    后写"，两次重叠投递都赶在写入之前看到"没见过"，于是都写了。
    """
    import threading as _threading

    _queue(sender.outbox, "a", ts=1_700_000_000_000)
    delivered = []
    gate = _threading.Event()

    def post(url, token, entry):
        # 故意放慢，让两个 drain 的重叠窗口足够宽。
        gate.wait(0.05)
        delivered.append(entry["callId"])
        return (200, "ok")

    monkeypatch.setattr(sender, "_post", post)

    started = _threading.Barrier(2)

    def worker():
        started.wait(2)
        sender.drain()

    threads = [_threading.Thread(target=worker), _threading.Thread(target=worker)]
    for t in threads:
        t.start()
    gate.set()
    for t in threads:
        t.join(5)

    assert delivered == ["a"], f"delivered {delivered}, expected exactly one"


# --------------------------------------------------------------------------- #
# 端点与密钥发现
# --------------------------------------------------------------------------- #


def test_ingest_url_prefers_the_explicit_env(isolate, monkeypatch):
    monkeypatch.setenv("DSH_INGEST_URL", "http://127.0.0.1:9/custom")
    assert ingest_url() == "http://127.0.0.1:9/custom"


def test_ingest_url_reads_the_endpoint_document(isolate):
    (isolate / "ingest-endpoint.json").write_text(
        json.dumps({"origin": "http://127.0.0.1:62973/", "path": INGEST_PATH, "loopbackOnly": True}),
        encoding="utf-8",
    )
    assert ingest_url() == "http://127.0.0.1:62973" + INGEST_PATH


def test_ingest_url_refuses_a_non_loopback_endpoint(isolate):
    """插件声明不是 loopback 时宁可不投，也不把用量发到外部。"""
    (isolate / "ingest-endpoint.json").write_text(
        json.dumps({"origin": "http://10.0.0.5:62973", "loopbackOnly": False}),
        encoding="utf-8",
    )
    assert ingest_url() is None


@pytest.mark.parametrize(
    "payload",
    [None, "", "not json", json.dumps({"path": INGEST_PATH}), json.dumps({"origin": ""})],
    ids=["missing", "empty", "garbage", "no-origin", "empty-origin"],
)
def test_ingest_url_returns_none_when_it_cannot_be_resolved(isolate, payload):
    if payload is not None:
        (isolate / "ingest-endpoint.json").write_text(payload, encoding="utf-8")
    assert ingest_url() is None


def test_ingest_token_reads_the_shared_secret(isolate):
    (isolate / "ingest-token").write_text("abc123\n", encoding="utf-8")
    assert ingest_token() == "abc123"


def test_ingest_token_is_none_when_absent_or_blank(isolate):
    assert ingest_token() is None
    (isolate / "ingest-token").write_text("   \n", encoding="utf-8")
    assert ingest_token() is None


# --------------------------------------------------------------------------- #
# Reporter：采集失败绝不能影响模型调用
# --------------------------------------------------------------------------- #


def test_reporter_can_be_disabled(isolate):
    reporter = Reporter(enabled=False)
    assert reporter.report(model=FakeModel(), call_id="c", started_ms=1) is False
    assert reporter.status()["enabled"] is False


def test_reporter_reports_a_stamped_model(isolate, monkeypatch):
    # No background thread: with it running, "queue depth is 1 right after
    # report()" is a race, and the point of this test is the enqueue+deliver
    # contract, not the thread's timing.
    monkeypatch.setattr(Sender, "start", lambda self: None)
    reporter = Reporter(enabled=True, root=isolate)
    reporter.sender._url_provider = lambda: "http://127.0.0.1:1/x"
    reporter.sender._token_provider = lambda: "tok"
    monkeypatch.setattr(reporter.sender, "_post", lambda url, token, entry: (200, "ok"))
    try:
        assert reporter.report(
            model=FakeModel(),
            call_id="3f2504e0-4f89-41d3-9a0c-0305e82c3301",
            started_ms=1_700_000_000_000,
            message=FakeMessage({"input_tokens": 10, "output_tokens": 2}),
        ) is True
        assert reporter.status()["queueDepth"] == 1
        assert reporter.flush(rounds=1) == 1
        assert reporter.status()["queueDepth"] == 0
    finally:
        reporter.sender.stop()


def test_reporter_does_not_enqueue_when_attribution_is_missing(isolate, monkeypatch):
    monkeypatch.setattr(Sender, "start", lambda self: None)
    reporter = Reporter(enabled=True, root=isolate)
    try:
        assert reporter.report(model=FakeModel(host="api.deepseek.com"), call_id="c", started_ms=1) is False
        assert reporter.status()["queueDepth"] == 0
    finally:
        reporter.sender.stop()


def test_reporter_swallows_every_collection_failure(isolate, monkeypatch):
    """一次成功的模型调用不能因为记账失败而报错。"""
    reporter = Reporter(enabled=True, root=isolate)

    def boom(entry):
        raise OSError("disk gone")

    monkeypatch.setattr(reporter.outbox, "put", boom)
    try:
        assert reporter.report(model=FakeModel(), call_id="c", started_ms=1) is False
    finally:
        reporter.sender.stop()


def test_reporter_degrades_when_the_data_dir_is_unusable(isolate, monkeypatch):
    """落盘不可用也不能让后端起不来。"""

    def boom(*args, **kwargs):
        raise OSError("no such directory")

    monkeypatch.setattr(ur, "Outbox", boom)
    reporter = Reporter(enabled=True, root=isolate)
    assert reporter.status()["startError"]
    assert reporter.report(model=FakeModel(), call_id="c", started_ms=1) is False


def test_reporter_status_never_leaks_the_token(isolate):
    reporter = Reporter(enabled=True, root=isolate)
    (isolate / "ingest-token").write_text("secret-token-value", encoding="utf-8")
    try:
        status = reporter.status()
        assert status["tokenPresent"] is True
        assert "secret-token-value" not in json.dumps(status)
    finally:
        reporter.sender.stop()
