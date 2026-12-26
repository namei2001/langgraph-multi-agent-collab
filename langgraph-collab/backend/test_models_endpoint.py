"""``/config/models`` 查看与切换接口。

两个关键约束：

1. **不泄密**。响应里只能出现"密钥该从哪个环境变量取"和"当前是否取到"，
   不许出现密钥内容或它的任何片段——脱敏串一旦进了日志/对话就等同于泄露。
2. **写了就生效**。改写 ``config.yaml`` 之后必须立刻重建模型与图（复用原
   checkpointer），否则调用方会以为切换成功、实际还在跑旧配置。

所有用例都在临时配置文件上跑：既不能污染仓库里的真实 ``config.yaml``，
也顺带验证了"路径来自 ``WORKFLOW_CONFIG_PATH``"这条约定。
"""

import asyncio
import json
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
import yaml

import config_store
import server
from fakes import FakeModels
from schemas import ExecutionReport, Plan, PlanStep, RevisedPlan, Review

REPO_CONFIG = Path(__file__).parent / "config.yaml"

# 故意做成"一眼能认出来"的假密钥：任何位置出现它就说明发生了泄露。
SECRET = "sk-THIS-MUST-NEVER-APPEAR-1234567890"


def _plan() -> Plan:
    return Plan(
        version=1,
        goal="切换模型后仍能跑通",
        approach="沿用原链路",
        steps=[PlanStep(step_id="S1", step="执行", detail="跑一遍")],
        acceptance=["有产物"],
        risks=[],
    )


def _fakes() -> FakeModels:
    return FakeModels(
        gemini=[_plan()],
        gpt={
            Review: [Review(approved=True, revision_scope="none", issues=[], summary="通过")],
            RevisedPlan: [RevisedPlan(feedback="达标", patches=[], acceptance=["有产物"])],
        },
        deepseek={ExecutionReport: [ExecutionReport(artifact="ART", logs="LOG", errors="")]},
    )


@pytest.fixture
def config_file(tmp_path, monkeypatch) -> Path:
    """把仓库配置复制到临时目录，并让读、写两条路径都指向它。"""
    target = tmp_path / "config.yaml"
    shutil.copyfile(REPO_CONFIG, target)
    monkeypatch.setenv("WORKFLOW_CONFIG_PATH", str(target))
    return target


class _RecordingFactory:
    """注入用的模型工厂：记录每次被调用的配置，便于断言"确实重建过"。"""

    def __init__(self, models: FakeModels):
        self.models = models
        self.cfgs: list[dict] = []

    def __call__(self, cfg):
        self.cfgs.append(cfg)
        return self.models.as_tuple()


def _drop_state_attr(name: str) -> None:
    """删除 ``app.state`` 上的属性。

    Starlette 的 ``State`` 把属性存在 ``__dict__["_state"]`` 里，所以
    ``state.__dict__.pop("model_factory")`` 是空操作（键不在那一层），
    必须走 ``delattr`` 才会真正删掉，否则 fixture 之间的注入会漏到下个用例。
    """
    try:
        delattr(server.app.state, name)
    except (AttributeError, KeyError):
        pass


@asynccontextmanager
async def app_client(tmp_path, monkeypatch, factory=None):
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "config-api.db"))
    monkeypatch.setenv("CHECKPOINTER_BACKEND", "sqlite")
    monkeypatch.setattr(server, "build_sandbox", lambda _cfg: None)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("MODELGO_API_KEY", raising=False)

    if factory is not None:
        server.app.state.model_factory = factory
    server._reset_thread_state()
    try:
        async with server.app.router.lifespan_context(server.app):
            transport = httpx.ASGITransport(app=server.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
                yield c
    finally:
        _drop_state_attr("model_factory")
        server._reset_thread_state()


@pytest.fixture
async def client(config_file, tmp_path, monkeypatch):
    factory = _RecordingFactory(_fakes())
    async with app_client(tmp_path, monkeypatch, factory) as c:
        yield c, factory, config_file


def _disk_models(path: Path) -> dict:
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {})["models"]


# ---------------------------------------------------------------- GET


async def test_get_models_reports_every_role(client):
    c, _, config_file = client
    r = await c.get("/config/models")
    assert r.status_code == 200
    body = r.json()

    assert Path(body["config_path"]) == config_file
    assert body["workflow"] == {
        "max_plan_iterations": 4,
        "max_iterations": 3,
        "max_local_retries": 3,
        "max_total_rounds": 12,
        "max_feedback_chars": 3000,
        "max_requirement_chars": 4000,
        "auto_converge_rounds": 1,
        "preflight_stall_limit": 2,
        # 跨错误码的全局防空转阈值。这份临时配置没写该键，取端点默认值 3。
        "preflight_global_stall_limit": 3,
    }

    assert set(body["roles"]) == {"gemini", "gpt", "deepseek"}
    gemini = body["roles"]["gemini"]
    assert gemini["provider"] == "openai"
    assert gemini["name"] == "gemini-4-hydrogen"
    assert gemini["base_url"] == "https://api.modelgo.ai/v1"
    assert gemini["api_key_env"] == "MODELGO_API_KEY"
    assert gemini["temperature"] == pytest.approx(0.3)
    assert gemini["max_tokens"] == 32768
    assert gemini["key_configured"] is False

    # 结构完整性：调用方（插件）依赖这些字段名
    for role in ("gemini", "gpt", "deepseek"):
        view = body["roles"][role]
        for key in ("provider", "name", "api_key_env", "key_configured", "temperature"):
            assert key in view, key


async def test_get_models_never_leaks_key_material(client, monkeypatch):
    """密钥内容（含任何片段）都不许出现在响应里。"""
    c, _, _ = client
    monkeypatch.setenv("MODELGO_API_KEY", SECRET)
    monkeypatch.setenv("DEEPSEEK_API_KEY", SECRET + "-ds")

    r = await c.get("/config/models")
    assert r.status_code == 200
    text = r.text
    assert SECRET not in text
    # 连"前缀/后四位"这种脱敏切片也不允许
    assert SECRET[:8] not in text
    assert SECRET[-4:] not in text or SECRET[-4:] not in json.dumps({"k": SECRET})

    body = r.json()
    assert body["roles"]["gemini"]["key_configured"] is True
    assert body["roles"]["deepseek"]["key_configured"] is True
    assert body["roles"]["gpt"]["key_configured"] is True  # gpt 也用 MODELGO_API_KEY


async def test_get_models_key_configured_falls_back_to_role_default(client, monkeypatch):
    """没有显式 api_key_env 时按角色默认变量判断，不能谎报"未配置"。"""
    c, _, config_file = client
    cfg = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    cfg["models"]["gpt"].pop("api_key_env")
    config_file.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    server.app.state.config = cfg

    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    r = await c.get("/config/models")
    view = r.json()["roles"]["gpt"]
    assert view["api_key_env"] == "OPENAI_API_KEY"
    assert view["key_configured"] is True


# ---------------------------------------------------------------- PATCH


async def test_patch_updates_single_field_and_hot_reloads(client):
    c, factory, config_file = client
    calls_before = len(factory.cfgs)
    graph_before = server.app.state.graph
    checkpointer_before = graph_before.checkpointer

    r = await c.patch("/config/models", json={"role": "gpt", "name": "gpt-6.2-sol"})
    assert r.status_code == 200, r.text
    body = r.json()

    assert body["status"] == "updated"
    assert body["role"] == "gpt"
    assert body["hot_reloaded"] is True
    assert body["changed_fields"] == ["name"]
    assert body["models"]["roles"]["gpt"]["name"] == "gpt-6.2-sol"
    assert body["warnings"]

    # 落盘
    assert _disk_models(config_file)["gpt"]["name"] == "gpt-6.2-sol"

    # 热生效：模型按新配置重建过，图被换成新实例，但 checkpointer 沿用旧的
    assert len(factory.cfgs) == calls_before + 1
    assert factory.cfgs[-1]["models"]["gpt"]["name"] == "gpt-6.2-sol"
    assert server.app.state.graph is not graph_before
    assert server.app.state.graph.checkpointer is checkpointer_before


async def test_patch_preserves_comments_and_other_roles(client):
    """行级局部改写：字段上方的解释性注释不能被抹掉。"""
    c, _, config_file = client
    before = config_file.read_text(encoding="utf-8")
    marker = "# 该模型是推理模型"
    assert marker in before

    await c.patch("/config/models", json={"role": "gemini", "temperature": 0.7})

    after = config_file.read_text(encoding="utf-8")
    assert marker in after
    assert "# 协作链路运行时配置。" in after
    models = _disk_models(config_file)
    assert models["gemini"]["temperature"] == pytest.approx(0.7)
    # 跨角色隔离：别的角色一个字都没动
    assert models["gpt"] == (yaml.safe_load(before))["models"]["gpt"]
    assert models["deepseek"] == (yaml.safe_load(before))["models"]["deepseek"]


async def test_patch_takes_effect_for_next_submit(client):
    """切完模型之后新的 /submit 必须用新图跑通，而不是 500/挂起。"""
    c, _, _ = client
    await c.patch("/config/models", json={"role": "deepseek", "max_tokens": 16384})

    r = await c.post("/submit", json={"thread_id": "after-patch", "message": "跑一遍"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "pending_approval"

    r2 = await c.post("/approve", json={"thread_id": "after-patch", "action": "approve"})
    assert r2.status_code == 200, r2.text
    assert r2.json()["status"] == "done"


async def test_patch_can_clear_base_url_and_api_key_env(client):
    """空串表示"删掉这行、回落默认"，与"没传"（保持原样）区分开。"""
    c, _, config_file = client
    r = await c.patch("/config/models", json={"role": "gemini", "base_url": ""})
    assert r.status_code == 200, r.text
    assert "base_url" not in _disk_models(config_file)["gemini"]
    assert r.json()["models"]["roles"]["gemini"]["base_url"] is None

    # 没传的字段保持原样
    assert _disk_models(config_file)["gemini"]["name"] == "gemini-4-hydrogen"


async def test_patch_low_max_tokens_warns_about_reasoning_budget(client):
    c, _, _ = client
    r = await c.patch("/config/models", json={"role": "gemini", "max_tokens": 1024})
    assert r.status_code == 200, r.text
    warnings = " ".join(r.json()["warnings"])
    assert "max_tokens=1024" in warnings
    assert "推理" in warnings


async def test_patch_can_clear_reasoning_effort(client):
    """空串清除 reasoning_effort，回落默认思考配置；与"没传"（保持原样）区分开。"""
    c, _, config_file = client
    r = await c.patch("/config/models", json={"role": "gemini", "reasoning_effort": "low"})
    assert r.status_code == 200, r.text
    assert _disk_models(config_file)["gemini"]["reasoning_effort"] == "low"

    r2 = await c.patch("/config/models", json={"role": "gemini", "reasoning_effort": ""})
    assert r2.status_code == 200, r2.text
    assert "reasoning_effort" not in _disk_models(config_file)["gemini"]
    assert r2.json()["models"]["roles"]["gemini"]["reasoning_effort"] is None
    # 没传的字段保持原样
    assert _disk_models(config_file)["gemini"]["name"] == "gemini-4-hydrogen"


@pytest.mark.parametrize(
    "payload,field,expect",
    [
        ({"reasoning_effort": "medium"}, "reasoning_effort", "medium"),
        ({"disable_thinking": True}, "disable_thinking", True),
        ({"request_timeout": 180.5}, "request_timeout", 180.5),
    ],
)
async def test_patch_supports_thinking_and_timeout_fields(client, payload, field, expect):
    """思考控制与单次请求超时三个字段都要能改、落盘并回读。

    ``reasoning_effort`` / ``disable_thinking`` 经 ``graph._extra_body`` 透传进
    请求体，``request_timeout`` 单独放宽某个角色的慢调用（规划角色实测要 300 秒）。
    """
    c, _, config_file = client
    r = await c.patch("/config/models", json={"role": "gpt", **payload})
    assert r.status_code == 200, r.text
    assert r.json()["models"]["roles"]["gpt"][field] == expect
    assert _disk_models(config_file)["gpt"][field] == expect
    # 改完要对下一个任务生效，不能只是回了句话
    assert server.app.state.graph is not None


async def test_patch_rejects_out_of_range_request_timeout(client):
    c, factory, config_file = client
    before = config_file.read_text(encoding="utf-8")
    for value in (0, -1, 3601):
        r = await c.patch("/config/models", json={"role": "gpt", "request_timeout": value})
        assert r.status_code == 422, r.text
    assert config_file.read_text(encoding="utf-8") == before
    assert len(factory.cfgs) == 1


async def test_patch_rejects_unknown_reasoning_effort(client):
    c, _, _ = client
    r = await c.patch("/config/models", json={"role": "gpt", "reasoning_effort": "extreme"})
    assert r.status_code == 422


async def test_describe_models_exposes_request_timeout_and_thinking(client):
    """GET 必须回读这两个新字段，插件才能对齐显示。"""
    c, _, _ = client
    body = (await c.get("/config/models")).json()
    gemini = body["roles"]["gemini"]
    assert gemini["request_timeout"] == pytest.approx(300)
    assert gemini["reasoning_effort"] is None
    assert gemini["disable_thinking"] is False


async def test_patch_missing_key_env_degrades_only_that_role(config_file, tmp_path, monkeypatch):
    """新 api_key_env 指向空变量：只降级该角色，并如实标注缺哪个变量。

    这条走真实 ``build_models_lenient``（不注入 factory），才能验证降级逻辑。
    """
    monkeypatch.setenv("MODELGO_API_KEY", SECRET)
    monkeypatch.setenv("DEEPSEEK_API_KEY", SECRET + "-ds")
    async with app_client(tmp_path, monkeypatch) as c:
        # app_client 会清掉这几个变量（保证默认用例不依赖本机环境），
        # 所以密钥要在这里重新设一次；describe_models 是读时取环境变量的。
        monkeypatch.setenv("MODELGO_API_KEY", SECRET)
        monkeypatch.setenv("DEEPSEEK_API_KEY", SECRET + "-ds")
        r = await c.patch(
            "/config/models",
            json={"role": "gpt", "api_key_env": "SOME_UNSET_KEY_ENV"},
        )
        assert r.status_code == 200, r.text
        body = r.json()

        view = body["models"]["roles"]["gpt"]
        assert view["api_key_env"] == "SOME_UNSET_KEY_ENV"
        assert view["key_configured"] is False
        assert any("SOME_UNSET_KEY_ENV" in w for w in body["warnings"])

        # 其余角色仍有密钥，不该被一起判死
        assert body["models"]["roles"]["gemini"]["key_configured"] is True
        assert "gpt" in server.app.state.model_errors
        assert "gemini" not in server.app.state.model_errors
        assert "deepseek" not in server.app.state.model_errors

        health = (await c.get("/health")).json()
        assert health["models_unavailable"] == ["gpt"]


# ---------------------------------------------------------------- 参数校验


@pytest.mark.parametrize(
    "body",
    [
        {"role": "claude", "name": "x"},  # 非法角色
        {"role": "gpt", "provider": "anthropic"},  # 非法提供方
        {"role": "gpt", "temperature": 3},  # 越界温度
        {"role": "gpt", "temperature": -0.1},
        {"role": "gpt", "max_tokens": 0},
        {"role": "gpt", "name": ""},  # 空模型名
        {"role": "gpt"},  # 一个字段都没给
        {"name": "x"},  # 缺 role
    ],
)
async def test_patch_invalid_payload_is_422(client, body):
    c, factory, config_file = client
    before = config_file.read_text(encoding="utf-8")
    r = await c.patch("/config/models", json=body)
    assert r.status_code == 422, r.text
    # 非法请求不许落盘、也不许触发重建
    assert config_file.read_text(encoding="utf-8") == before
    assert len(factory.cfgs) == 1  # 只有 lifespan 那一次


async def test_patch_does_not_need_a_running_graph(config_file, tmp_path, monkeypatch):
    """lifespan 没跑（图未装配）时不能崩，应给出明确 503。"""
    monkeypatch.setattr(server, "build_sandbox", lambda _cfg: None)
    server.app.state.graph = None
    server.app.state.config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        r = await c.patch("/config/models", json={"role": "gpt", "name": "x"})
    assert r.status_code == 503


# ---------------------------------------------------------------- config_store 单测


def test_patch_text_roundtrip_matches_expected_dict(config_file):
    """行级改写的结果必须与"分析式合并"的预期完全一致。"""
    text = config_file.read_text(encoding="utf-8")
    original = yaml.safe_load(text)
    changes = {"temperature": 0.55, "max_tokens": 2048}
    new_text = config_store.patch_role_config_text(text, "deepseek", changes)
    assert yaml.safe_load(new_text) == config_store.merged_config(original, "deepseek", changes)


def test_patch_text_supports_nested_values(config_file):
    """嵌套结构要写成缩进块；写成单行会把 dict 变成字符串，静默改变语义。"""
    text = config_file.read_text(encoding="utf-8")
    changes = {"extra_body": {"thinking": {"type": "disabled"}}}
    new_text = config_store.patch_role_config_text(text, "deepseek", changes)
    reparsed = yaml.safe_load(new_text)["models"]["deepseek"]
    assert reparsed["extra_body"] == changes["extra_body"]
    assert isinstance(reparsed["extra_body"], dict)


def test_patch_text_tolerates_inline_comment_on_models_line():
    """``models:  # 注释`` 的行尾注释不算结构变化，改写后应原样保留。"""
    text = "models:  # 模型配置\n  gpt:\n    name: gpt-x\n"
    new_text = config_store.patch_role_config_text(text, "gpt", {"temperature": 0.5})
    assert "models:  # 模型配置" in new_text
    reparsed = yaml.safe_load(new_text)
    assert reparsed["models"]["gpt"] == {"name": "gpt-x", "temperature": 0.5}


def test_apply_model_patch_writes_file_and_returns_config(config_file):
    cfg = config_store.apply_model_patch(config_file, "gpt", {"name": "renamed"})
    assert cfg["models"]["gpt"]["name"] == "renamed"
    assert _disk_models(config_file)["gpt"]["name"] == "renamed"
    # 其余顶层段落原样保留
    assert "prompts" in cfg and cfg["prompts"]["gpt_review"]["system"].strip()


def test_apply_model_patch_rejects_file_without_models_section(tmp_path):
    broken = tmp_path / "broken.yaml"
    broken.write_text("workflow:\n  max_iterations: 3\n", encoding="utf-8")
    with pytest.raises(config_store.ConfigPatchError):
        config_store.apply_model_patch(broken, "gpt", {"name": "x"})


def test_apply_model_patch_leaves_file_untouched_on_verification_failure(
    config_file, monkeypatch
):
    """改写结果对不上预期时必须拒绝落盘——宁失败也不写坏配置。"""

    def _corrupt(text, role, changes):
        # 模拟"定位错块、改到了别处"的缺陷：改动被丢掉
        return text

    monkeypatch.setattr(config_store, "patch_role_config_text", _corrupt)
    before = config_file.read_text(encoding="utf-8")
    with pytest.raises(config_store.ConfigPatchError) as excinfo:
        config_store.apply_model_patch(config_file, "gpt", {"name": "should-not-write"})
    assert "预期" in str(excinfo.value)
    assert config_file.read_text(encoding="utf-8") == before


def test_write_config_atomic_leaves_no_temp_files(config_file, tmp_path):
    config_store.write_config_atomic(config_file, "workflow:\n  max_iterations: 1\n")
    assert config_file.read_text(encoding="utf-8") == "workflow:\n  max_iterations: 1\n"
    assert list(tmp_path.glob("config.yaml.*.tmp")) == []


def test_concurrent_patches_do_not_interleave(tmp_path, config_file, monkeypatch):
    """多次改写串行执行时结果可预期（并发安全由服务端单线程事件循环保证）。

    这条钉的是"每次改写都基于磁盘最新内容"：各自独立读原始文本再写，
    后一次会把前一次的结果覆盖掉，那才是真正的问题。
    """
    config_store.apply_model_patch(config_file, "gemini", {"temperature": 0.4})
    config_store.apply_model_patch(config_file, "gpt", {"temperature": 0.5})
    models = _disk_models(config_file)
    assert models["gemini"]["temperature"] == pytest.approx(0.4)
    assert models["gpt"]["temperature"] == pytest.approx(0.5)
