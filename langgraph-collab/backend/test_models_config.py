"""模型装配与配置读取的容错行为。

三个角色用三把独立密钥，缺一个不该把另外两个一起拖下水；
但"缺了什么"必须如实上报，而不是静默降级。
"""

import graph
from graph import (
    MODEL_BUILDERS,
    MODEL_ROLES,
    UnconfiguredModel,
    build_models,
    build_models_lenient,
    load_config,
)


CFG = {
    "models": {
        "gemini": {"name": "gm", "temperature": 0.3},
        "gpt": {"name": "gp", "temperature": 0.2},
        "deepseek": {"name": "ds", "temperature": 0.1},
    },
    "workflow": {"max_plan_iterations": 3, "max_iterations": 3},
}


def _keys(monkeypatch, *, gemini=None, gpt=None, deepseek=None):
    for env, value in (
        ("GOOGLE_API_KEY", gemini),
        ("OPENAI_API_KEY", gpt),
        ("DEEPSEEK_API_KEY", deepseek),
    ):
        if value is None:
            monkeypatch.delenv(env, raising=False)
        else:
            monkeypatch.setenv(env, value)


def test_lenient_reports_every_missing_role(monkeypatch):
    _keys(monkeypatch)
    models, errors = build_models_lenient(CFG)
    assert set(errors) == {"gemini", "gpt", "deepseek"}
    assert all(isinstance(m, UnconfiguredModel) for m in models)


def test_lenient_keeps_configured_roles_usable(monkeypatch):
    _keys(monkeypatch, deepseek="sk-real")
    models, errors = build_models_lenient(CFG)
    gemini, gpt, deepseek = models
    assert isinstance(gemini, UnconfiguredModel)
    assert isinstance(gpt, UnconfiguredModel)
    # DeepSeek 有密钥就该是真客户端，而不是被一起降级
    assert not isinstance(deepseek, UnconfiguredModel)
    assert set(errors) == {"gemini", "gpt"}


def test_lenient_all_configured_has_no_errors(monkeypatch):
    _keys(monkeypatch, gemini="g", gpt="o", deepseek="d")
    models, errors = build_models_lenient(CFG)
    assert errors == {}
    assert not any(isinstance(m, UnconfiguredModel) for m in models)


def test_unconfigured_model_raises_actionable_message():
    m = UnconfiguredModel("gemini", "ValidationError: API key required")
    runner = m.with_structured_output(object)
    for call in (lambda: runner.invoke([]), lambda: runner.ainvoke([])):
        try:
            call()
        except RuntimeError as exc:
            text = str(exc)
            assert "gemini" in text
            assert "API key required" in text
            assert "API 密钥" in text
        else:  # pragma: no cover - 走到这里说明占位模型没拦住
            raise AssertionError("UnconfiguredModel 必须抛错")


def test_strict_build_models_still_fails_fast(monkeypatch):
    """build_models 保持严格语义：配置自检时应当立刻暴露问题。"""
    _keys(monkeypatch)
    try:
        build_models(CFG)
    except Exception as exc:  # noqa: BLE001 - 只要抛了就是预期行为
        assert "API key" in str(exc) or "credentials" in str(exc) or "DEEPSEEK" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("无密钥时 build_models 应当抛错")


def test_model_roles_and_builders_are_aligned():
    assert MODEL_ROLES == ("gemini", "gpt", "deepseek")
    assert set(MODEL_BUILDERS) == set(MODEL_ROLES)


def test_load_config_reads_repo_config():
    cfg = load_config()
    assert cfg["workflow"]["max_plan_iterations"] >= 1
    assert cfg["workflow"]["max_iterations"] >= 1
    for role in MODEL_ROLES:
        assert cfg["models"][role]["name"]
    for key in ("gemini_plan", "gpt_review", "deepseek_execute", "gpt_refine", "deepseek_fix"):
        assert cfg["prompts"][key]["system"].strip()


def test_load_config_missing_file_returns_empty(tmp_path):
    assert load_config(str(tmp_path / "nope.yaml")) == {}
