"""多提供方装配：provider 路由、网关密钥共享、思考模式关闭。

`graph.py` 支持把任意角色指到 OpenAI 兼容网关（如 ModelGo），也支持把
DeepSeek 官方模型的思考模式关掉——后者不关，结构化输出会稳定 400。
这些行为决定了"配错一处就整条链路不可用"，所以单独用测试钉住。
"""

import pytest
from langchain_deepseek import ChatDeepSeek
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

import graph
from graph import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_MODEL_NAMES,
    DEFAULT_REQUEST_TIMEOUT,
    MODEL_BUILDERS,
    ROLE_DEFAULT_KEY_ENV,
    ROLE_DEFAULT_PROVIDER,
    _api_key,
    _extra_body,
    _build_role,
    _transport_kwargs,
    build_models_lenient,
)


def _cfg(**roles):
    """拼一份只含 models 段的配置，未给出的角色保持空配置。"""
    return {"models": dict(roles)}


def test_default_provider_and_key_env_cover_every_role():
    assert set(ROLE_DEFAULT_PROVIDER) == set(MODEL_BUILDERS)
    assert set(ROLE_DEFAULT_KEY_ENV) == set(MODEL_BUILDERS)
    assert set(DEFAULT_MODEL_NAMES) == set(MODEL_BUILDERS)


def test_openai_compatible_gateway_serves_two_roles(monkeypatch):
    """一个网关密钥分给 gemini 与 gpt，两角色都得到真实客户端。"""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("MODELGO_API_KEY", "mgk-test")

    cfg = _cfg(
        gemini={
            "provider": "openai",
            "name": "gemini-4-carbon",
            "base_url": "https://gateway.example/v1",
            "api_key_env": "MODELGO_API_KEY",
        },
        gpt={
            "provider": "openai",
            "name": "gpt-6.1-sol",
            "base_url": "https://gateway.example/v1",
            "api_key_env": "MODELGO_API_KEY",
        },
        deepseek={"provider": "deepseek", "name": "deepseek-flash", "disable_thinking": True},
    )
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")

    models, errors = build_models_lenient(cfg)
    assert errors == {}

    gemini, gpt, deepseek = models
    # 网关上的模型即便叫 gemini/gpt，也是走 OpenAI 兼容客户端
    assert isinstance(gemini, ChatOpenAI)
    assert isinstance(gpt, ChatOpenAI)
    assert isinstance(deepseek, ChatDeepSeek)

    assert gemini.model_name == "gemini-4-carbon"
    assert gpt.model_name == "gpt-6.1-sol"
    assert gemini.openai_api_base == "https://gateway.example/v1"


def test_api_key_env_overrides_role_default(monkeypatch):
    """显式 api_key_env 优先于角色专属变量，避免网关场景取错密钥。"""
    monkeypatch.setenv("GOOGLE_API_KEY", "role-specific")
    monkeypatch.setenv("MODELGO_API_KEY", "gateway")
    conf = {"api_key_env": "MODELGO_API_KEY"}
    assert _api_key("gemini", conf) == "gateway"


def test_api_key_falls_back_to_role_default(monkeypatch):
    monkeypatch.delenv("MODELGO_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "role-specific")
    assert _api_key("gemini", {"api_key_env": "MODELGO_API_KEY"}) == "role-specific"


def test_api_key_returns_empty_when_nothing_set(monkeypatch):
    monkeypatch.delenv("MODELGO_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert _api_key("gemini", {"api_key_env": "MODELGO_API_KEY"}) == ""


def test_disable_thinking_only_when_asked():
    """只有显式要求才改请求体，不替别的提供方隐式关闭思考。"""
    assert _extra_body({}) == {}
    assert _extra_body({"disable_thinking": False}) == {}
    assert _extra_body({"disable_thinking": True}) == {"thinking": {"type": "disabled"}}


def test_explicit_extra_body_not_overwritten():
    conf = {"disable_thinking": True, "extra_body": {"thinking": {"type": "enabled"}}}
    assert _extra_body(conf) == {"thinking": {"type": "enabled"}}


def test_deepseek_receives_thinking_disabled(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    model = _build_role("deepseek", _cfg(deepseek={"name": "deepseek-flash", "disable_thinking": True}))
    assert isinstance(model, ChatDeepSeek)
    assert model.extra_body == {"thinking": {"type": "disabled"}}


def test_google_provider_still_available(monkeypatch):
    """原生 google 提供方没被删掉，只是不再是 gemini 角色的默认值。"""
    monkeypatch.setenv("GOOGLE_API_KEY", "g-test")
    model = _build_role("gemini", _cfg(gemini={"provider": "google", "name": "gemini-2.5-flash"}))
    assert isinstance(model, ChatGoogleGenerativeAI)


def test_unknown_provider_raises_actionable_error():
    with pytest.raises(ValueError) as excinfo:
        _build_role("gpt", _cfg(gpt={"provider": "nope"}))
    message = str(excinfo.value)
    assert "nope" in message
    assert "gpt" in message


def test_max_tokens_applied_when_configured(monkeypatch):
    """gemini-4-carbon 这类推理模型给小 max_tokens 会只吐思考、正文为空。"""
    monkeypatch.setenv("MODELGO_API_KEY", "mgk-test")
    model = _build_role(
        "gemini",
        _cfg(gemini={
            "provider": "openai",
            "name": "gemini-4-carbon",
            "base_url": "https://gateway.example/v1",
            "api_key_env": "MODELGO_API_KEY",
            "max_tokens": 4096,
        }),
    )
    assert model.max_tokens == 4096


def test_missing_key_degrades_only_that_role(monkeypatch):
    """网关角色缺密钥时只降级自己，不连带拖垮有密钥的角色。"""
    monkeypatch.delenv("MODELGO_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    cfg = _cfg(
        gemini={
            "provider": "openai",
            "name": "gemini-4-carbon",
            "base_url": "https://gateway.example/v1",
            "api_key_env": "MODELGO_API_KEY",
        },
        deepseek={"name": "deepseek-flash"},
    )
    models, errors = build_models_lenient(cfg)
    assert "gemini" in errors
    assert "deepseek" not in errors
    assert isinstance(models[2], ChatDeepSeek)


# --------------------------------------------------------------- 超时与重试
#
# 这组测试钉住的是"客户端请求不会无限期挂住"。之前三个构造器都没传超时，
# 底层 OpenAI SDK 的 read 默认是 600 秒、重试默认 2 次，一次卡住的上游调用
# 可以让请求挂近半小时；调用方先放弃，服务端节点却还停在原地。


def test_transport_defaults_are_finite():
    """未配置时也必须给出有限超时与有限重试，不能回落成 SDK 的长默认值。"""
    kwargs = _transport_kwargs({})
    assert kwargs["request_timeout"] == DEFAULT_REQUEST_TIMEOUT
    assert kwargs["request_timeout"] <= 300
    assert kwargs["max_retries"] == DEFAULT_MAX_RETRIES
    assert kwargs["max_retries"] <= 2


def test_transport_can_be_overridden_per_role():
    kwargs = _transport_kwargs({"request_timeout": 300, "max_retries": 0})
    assert kwargs == {"request_timeout": 300.0, "max_retries": 0}


def test_transport_rejects_nonsense_values():
    """写错配置时回落默认值，而不是把超时变成"无限"或负数。"""
    assert _transport_kwargs({"request_timeout": "abc"})["request_timeout"] == DEFAULT_REQUEST_TIMEOUT
    assert _transport_kwargs({"request_timeout": 0})["request_timeout"] == DEFAULT_REQUEST_TIMEOUT
    assert _transport_kwargs({"request_timeout": -5})["request_timeout"] == DEFAULT_REQUEST_TIMEOUT
    assert _transport_kwargs({"max_retries": -2})["max_retries"] == DEFAULT_MAX_RETRIES
    assert _transport_kwargs({"max_retries": "many"})["max_retries"] == DEFAULT_MAX_RETRIES


def test_timeout_alias_accepted():
    """``timeout`` 只是别名，避免有人按直觉写法配了个"看起来生效"的值。"""
    assert _transport_kwargs({"timeout": 45})["request_timeout"] == 45.0
    # 显式 request_timeout 优先于别名
    assert _transport_kwargs({"timeout": 45, "request_timeout": 90})["request_timeout"] == 90.0


def test_openai_compatible_client_gets_timeout(monkeypatch):
    monkeypatch.setenv("MODELGO_API_KEY", "mgk-test")
    model = _build_role(
        "gemini",
        _cfg(gemini={
            "provider": "openai",
            "name": "gemini-4-neon",
            "base_url": "https://gateway.example/v1",
            "api_key_env": "MODELGO_API_KEY",
        }),
    )
    assert model.root_client.timeout == DEFAULT_REQUEST_TIMEOUT
    assert model.max_retries == DEFAULT_MAX_RETRIES


def test_deepseek_client_gets_timeout(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    model = _build_role("deepseek", _cfg(deepseek={"name": "deepseek-flash"}))
    assert model.root_client.timeout == DEFAULT_REQUEST_TIMEOUT
    assert model.max_retries == DEFAULT_MAX_RETRIES


def test_google_client_gets_timeout(monkeypatch):
    """google 客户端的字段名是 ``timeout``，不能跟着 OpenAI 用 request_timeout。"""
    monkeypatch.setenv("GOOGLE_API_KEY", "g-test")
    model = _build_role(
        "gemini",
        _cfg(gemini={"provider": "google", "name": "gemini-2.5-flash"}),
    )
    assert model.timeout == DEFAULT_REQUEST_TIMEOUT
    assert model.max_retries == DEFAULT_MAX_RETRIES
