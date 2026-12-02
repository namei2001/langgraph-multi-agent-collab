"""多模型协作链路：Gemini 规划 → GPT 审核 → 人工审批 → DeepSeek 执行 → GPT 优化 → DeepSeek 修复。

控制流要点：
- ``human_approval`` 用 ``interrupt()`` 挂起，支持 approve / revise_partial / replan_full 分级回环；
- ``gpt_refine → deepseek_fix`` 为修复回环，出环条件采用「双条件客观兜底」：
  ``revised_plan.patches`` 为空 **且** 最新产物无报错才算 done；
- 修复次数耗尽后进入 ``retry_exhausted_interrupt`` 二次中断交还人工决策。

模型实例通过参数注入（``build_graph(gemini, gpt, deepseek, ...)``），
因此单测可用假模型驱动全链路，不需要真实 API 密钥。
"""

import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, TypedDict

import yaml
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_deepseek import ChatDeepSeek
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from sandbox import Sandbox, SandboxResult, apply_to_execution, apply_to_fix
from schemas import ExecutionReport, FixReport, Patch, Plan, Review, RevisedPlan
from structured import invoke_structured

from artifact_files import has_test_files
from config_store import load_config_file

# 需求摘要里要原样保留的代码块（用于挑出内联给出的验收测试）
_CODE_FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.S)
# 需求里"这个文件必须原样落盘"的常见写法：# path: test_x.py / filename: test_x.py
_PATH_DECL_RE = re.compile(
    r"(?:^|\n)\s*#?\s*(?:path|filename|file)\s*[:=]\s*([A-Za-z0-9_./-]+\.py)",
    re.I,
)


class CollaborationState(TypedDict, total=False):
    """图共享状态。``total=False`` 允许节点只返回自己负责的字段增量。"""

    messages: Annotated[list[AnyMessage], add_messages]
    plan: Plan
    plan_mode: Literal["full", "partial"]
    review: Review
    human_action: Literal["approve", "revise_partial", "replan_full"]
    human_approved: bool
    human_comment: str
    execution: ExecutionReport
    revised_plan: RevisedPlan
    fix: FixReport
    plan_iterations: int
    iterations: int
    extra_retries: int
    force_stop: bool
    # ---- 归因分流相关（新增，均有缺省语义，旧调用方不传也不会改变行为）----
    # 计划来源：initial=首轮；user_revise=人工要求重规划；attribution=按归因判定打回。
    # 归因打回的计划不再走 gpt_review + human_approval，避免每轮返工都打断人工。
    # 取值原为 "human"，更名为 "user_revise" 是为了与 route_to/error_type 里的
    # "HUMAN"（人工**介入**这一归因去向）区分开：前者描述"谁改了计划"，
    # 后者描述"失败该交给谁"，同名会让日志与断点载荷产生歧义。
    plan_origin: Literal["initial", "user_revise", "attribution"]
    # 复核累计轮次（只增不减），作为与局部预算叠加的最后一道防死循环闸门。
    review_rounds: int
    # 连续被判为"执行层问题"的复核次数；换方向/通过即清零。
    consecutive_execution_errors: int
    # 人工挂起节点恢复后的去向：replan / retry / stop。
    escalation_action: str
    # 首轮规划时从 messages[-1] 裁剪出的需求摘要（含内联验收契约）。
    #
    # 为什么需要它：执行/复核/修复三个节点的提示词原先只带 plan，模型因此
    # 看不到"需求里逐字给出的验收测试"。实测中模型只能凭 plan 里那句
    # "把验收代码原样写入"去猜，猜出来的等价测试与权威原文差 200 多行，
    # 复核只能报 AMBIGUOUS_INPUT。把需求带过去比让下游再读一遍全量消息更省，
    # 也避免历史消息无限增长。
    requirement_brief: str
    # 最近一次沙箱执行的结构化元数据（ok/returncode/files/collected_files/...），
    # 由执行与修复节点写入，供复核阶段做"验收文件是否真的跑过"的硬校验。
    sandbox_meta: dict
    # 最近一次修复结束时是否仍有客观报错，由 deepseek_fix 在写回 execution 时同步盖章。
    #
    # 这是 ``_get_current_errors(state) != ""`` 在"那一刻"的快照，供中断载荷与日志
    # 显示用。路由判断仍走 ``_get_current_errors`` 现算——盖章值会随之后的复核而
    # 过时（例如复核判 PASS 且补丁为空），拿它做路由会把流程拖回修复。
    has_runtime_error: bool
    # 仅在"没有 LangGraph config"的直接调用场景下作为沙箱目录分桶的兜底，
    # 正常运行由 RunnableConfig 的 configurable.thread_id 提供。
    thread_id: str
    # ---- 人工意见审计（新增）----
    # 归因修订模式会清空 human_comment 以免陈旧的审批备注干扰下一版计划，
    # 但人工写的约束往往跨多版都成立（实测里有 6 条收紧意见被一次清空后
    # 再没出现过）。所以清空前先在这里留一份流水，逐行累积、只追加不覆盖。
    human_comment_audit: str
    # ---- 规划预算的人工追加额度（新增）----
    # 规划预算耗尽后再让 gemini_plan 出方案，需要显式加额度：否则新方案
    # 一出就又被闸门判"预算耗尽"，白白烧一次 API 调用。由两个中断节点
    # 在人工明确要求"继续规划"时写入。
    extra_plan_budget: int


def _safe_stream_writer():
    """取流式 writer，取不到时退化为 no-op。

    ``get_stream_writer()`` 只能在图运行上下文里取到 writer；单测会直接调用
    节点函数（不经 LangGraph 运行时），此时它会抛 ``RuntimeError``。
    节点逻辑不应因为"没人订阅进度"而失败，故这里兜底成空函数。
    """

    try:
        return get_stream_writer()
    except RuntimeError:
        return lambda _payload: None


def load_config(path: str | None = None) -> dict:
    """读取运行时配置。默认取与本模块同目录的 config.yaml。

    路径解析与写回逻辑都在 :mod:`config_store` 里，读写共用同一套定位规则，
    避免"写进 A 文件、读的是 B 文件"这种静默错位。
    """
    return load_config_file(path)


MODEL_ROLES = ("gemini", "gpt", "deepseek")

# 每个角色默认走哪个提供方、默认从哪个环境变量取密钥。
# config.yaml 里可用 ``provider`` / ``api_key_env`` 覆盖，用于把同一把
# 网关密钥（如 ModelGo）分给多个角色，或把某角色指向自建兼容端点。
ROLE_DEFAULT_PROVIDER = {"gemini": "google", "gpt": "openai", "deepseek": "deepseek"}
ROLE_DEFAULT_KEY_ENV = {
    "gemini": "GOOGLE_API_KEY",
    "gpt": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
}

DEFAULT_MODEL_NAMES = {
    "gemini": "gemini-2.5-flash",
    "gpt": "gpt-4o-mini",
    "deepseek": "deepseek-chat",
}


def _role_config(cfg: dict, role: str) -> dict:
    return (cfg.get("models") or {}).get(role) or {}


def _api_key(role: str, conf: dict) -> str:
    """按 ``api_key_env`` → 角色默认环境变量的顺序取第一把非空密钥。

    显式声明的环境变量优先：ModelGo 这类网关是"一把密钥喂多个角色"，
    不能让 gemini 角色去读 GOOGLE_API_KEY 那种角色专属变量。
    """
    candidates = []
    explicit = conf.get("api_key_env")
    if explicit:
        candidates.append(str(explicit))
    candidates.append(ROLE_DEFAULT_KEY_ENV[role])
    for env in candidates:
        value = (os.environ.get(env) or "").strip()
        if value:
            return value
    return ""


def _common_kwargs(role: str, conf: dict) -> dict:
    """三个客户端共用的小参数：模型名、温度、输出上限。"""
    kwargs = {
        "model": conf.get("name") or DEFAULT_MODEL_NAMES[role],
        "temperature": conf.get("temperature", 0.2),
    }
    if conf.get("max_tokens"):
        kwargs["max_tokens"] = int(conf["max_tokens"])
    return kwargs


def _extra_body(conf: dict) -> dict:
    """合并配置里的 ``extra_body``，并按需关闭思考模式 / 压缩思考量。

    当前默认路径是"提示词约束 + 正文解析"（见 ``structured.py``），它不依赖
    ``tool_choice``，所以 DeepSeek 的思考模式可以正常开启。保留 ``disable_thinking``
    这个开关是给需要走 ``with_structured_output`` 回退路径的场景用的：那条路径依赖
    ``tool_choice``，而 DeepSeek 官方模型在 thinking 下会返回 400
    `Thinking mode does not support this tool_choice`。

    ``reasoning_effort`` 是另一条路：不禁用思考，只让它少想一点。实测同一份
    「写 CSV 解析器 + 测试」的任务，默认吃 14174 个 reasoning tokens，
    设 ``reasoning_effort: low`` 后降到 6691，正文反而更长。max_tokens 有硬上限
    的账号靠这个比一味加预算更实用。

    所有改动都只在配置显式要求时发生，不替别的提供方隐式改默认行为。
    """
    extra = dict(conf.get("extra_body") or {})
    if conf.get("disable_thinking") and "thinking" not in extra:
        extra["thinking"] = {"type": "disabled"}
    if conf.get("reasoning_effort") and "reasoning_effort" not in extra:
        extra["reasoning_effort"] = str(conf["reasoning_effort"])
    return extra


def _make_google(role: str, conf: dict):
    kwargs = _common_kwargs(role, conf)
    return ChatGoogleGenerativeAI(
        **kwargs,
        google_api_key=_api_key(role, conf),
        **({"base_url": conf["base_url"]} if conf.get("base_url") else {}),
    )


def _make_openai_compatible(role: str, conf: dict):
    """OpenAI 兼容端点（ModelGo 网关、各类自建代理都走这里）。"""
    kwargs = _common_kwargs(role, conf)
    extra = _extra_body(conf)
    return ChatOpenAI(
        **kwargs,
        api_key=_api_key(role, conf),
        **({"base_url": conf["base_url"]} if conf.get("base_url") else {}),
        **({"extra_body": extra} if extra else {}),
    )


def _make_deepseek(role: str, conf: dict):
    kwargs = _common_kwargs(role, conf)
    extra = _extra_body(conf)
    return ChatDeepSeek(
        **kwargs,
        api_key=_api_key(role, conf),
        **({"api_base": conf["base_url"]} if conf.get("base_url") else {}),
        **({"extra_body": extra} if extra else {}),
    )


PROVIDER_BUILDERS = {
    "google": _make_google,
    "openai": _make_openai_compatible,
    "deepseek": _make_deepseek,
}


def _build_role(role: str, cfg: dict):
    """按 ``models.<role>.provider`` 选择客户端，未声明时用角色默认值。"""
    conf = _role_config(cfg, role)
    provider = str(conf.get("provider") or ROLE_DEFAULT_PROVIDER[role]).lower()
    builder = PROVIDER_BUILDERS.get(provider)
    if builder is None:
        raise ValueError(
            f"角色 {role} 的 provider={provider!r} 不受支持，"
            f"可选：{', '.join(sorted(PROVIDER_BUILDERS))}"
        )
    return builder(role, conf)


MODEL_BUILDERS = {
    "gemini": lambda cfg: _build_role("gemini", cfg),
    "gpt": lambda cfg: _build_role("gpt", cfg),
    "deepseek": lambda cfg: _build_role("deepseek", cfg),
}


def build_models(cfg: dict | None = None):
    """按配置构造三个模型实例。密钥全部来自环境变量。

    任一角色构造失败（典型原因：缺少对应 API 密钥）都会直接抛出，
    便于配置自检时尽早暴露问题。若希望缺一个也能启动，用
    :func:`build_models_lenient`。
    """
    cfg = cfg or load_config()
    return tuple(MODEL_BUILDERS[role](cfg) for role in MODEL_ROLES)


def build_models_lenient(cfg: dict | None = None):
    """逐角色构造模型，允许部分角色缺配置。

    返回 ``(models, errors)``：``models`` 是 ``(gemini, gpt, deepseek)`` 三元组，
    构造失败的角色用 :class:`UnconfiguredModel` 顶替；``errors`` 是
    ``{role: "异常类型: 消息"}``，供健康检查如实上报哪些角色不可用。

    为什么按角色而非整体容错：三个角色用三把独立密钥，
    只缺一个密钥时另外两个仍应能正常工作，不该被一起拖下水。
    """
    cfg = cfg or load_config()
    built: dict[str, object] = {}
    errors: dict[str, str] = {}
    for role in MODEL_ROLES:
        try:
            built[role] = MODEL_BUILDERS[role](cfg)
        except Exception as exc:  # noqa: BLE001 - 缺密钥属于部署期配置问题
            errors[role] = f"{type(exc).__name__}: {exc}"
            built[role] = UnconfiguredModel(role, errors[role])
    return (built["gemini"], built["gpt"], built["deepseek"]), errors


def _build_messages(system_prompt: str, user_prompt: str) -> list:
    msgs = []
    if system_prompt and system_prompt.strip():
        msgs.append(SystemMessage(content=system_prompt.strip()))
    msgs.append(HumanMessage(content=user_prompt.strip()))
    return msgs


def _get_current_errors(state: CollaborationState) -> str:
    """获取与**当前最新产物**对齐的客观报错状态。

    优先级：``fix.remaining_errors`` → ``fix.verification_passed`` 为假时的
    固定串 → ``execution.errors``。修复一旦发生，以 fix 为准，避免过期的
    执行期报错把流程拖在返工循环里。
    """
    fix = state.get("fix")
    if fix is not None:
        residual = (fix.remaining_errors or "").strip()
        if residual:
            return residual
        if not fix.verification_passed:
            return "fix.verification_passed is False"
        return ""

    execution = state.get("execution")
    if execution is not None:
        return (execution.errors or "").strip()
    return ""


# --------------------------------------------------------------- 归因分流
#
# 执行后复核要回答两个问题：达标了吗（status），以及如果没达标，**该改谁**
# （route_to / error_type）。只看"有没有补丁、有没有报错"无法区分两种情况：
#   1. 方案是对的、执行层没按方案做 → 让同一个执行者再试一次就够了；
#   2. 方案本身不可行，执行层只是忠实执行了一遍 → 再修一百次也不会达标。
# 后一种若不回打规划节点，整条链路会在同一个前提上空转直到预算耗尽。

ATTRIBUTION_ROUTES = ("NONE", "DEEPSEEK", "GEMINI", "HUMAN")
ATTRIBUTION_ERROR_TYPES = ("NONE", "EXECUTION_ERROR", "PLAN_DEFECT", "AMBIGUOUS_INPUT")

# 归因 → 默认去向。模型只给了 error_type、没给 route_to 时按这张表补齐，
# 避免"归因写了但路由字段空着"导致分流失效。
_DEFAULT_ROUTE_BY_ERROR = {
    "EXECUTION_ERROR": "DEEPSEEK",
    "PLAN_DEFECT": "GEMINI",
    "AMBIGUOUS_INPUT": "HUMAN",
}

# 嵌进 gpt_refine **用户**提示词的审核规范。
#
# 为什么不只依赖 config.yaml 的 system prompt：system prompt 是可替换的配置项，
# 使用方改写成自己的措辞后，如果归因约定只存在于被替换掉的那段文本里，
# 路由拿到的字段就会退化成默认值。把规范同时钉在代码发出的提示词里，
# 无论配置怎么写，模型都能看到同一份约定。
ATTRIBUTION_RULES = (
    "【审核输出规范】除 feedback / patches / acceptance 外，必须填写：\n"
    "- status：PASS（达标可收尾）或 FAIL（仍需下一轮）\n"
    "- route_to：NONE（结束）/ DEEPSEEK（执行层返工）/ GEMINI（方案需修订）/ HUMAN（缺前提需人工）\n"
    "- error_type：NONE / EXECUTION_ERROR / PLAN_DEFECT / AMBIGUOUS_INPUT\n"
    "- reason：1-2 句话点出核心问题\n"
    "- actionable_feedback：给下一个节点的具体修改指令，要能直接照做\n\n"
    "【归因铁律】判定顺序固定：先问「这条路线的方案本身是否成立」，再问「执行有没有按方案做到」。\n"
    "1. EXECUTION_ERROR（route_to=DEEPSEEK）的硬性信号——原方案的路径、模块边界与接口契约基本可行，"
    "失败点落在实现层面：遗漏方案里的某个步骤、边界判断写错、类型/参数/导入/格式错误、"
    "单测或沙箱断言未对齐。\n"
    "2. PLAN_DEFECT（route_to=GEMINI）的硬性信号——执行已按原方案落地或已尽量贴合方案，"
    "但暴露出方案层的问题：接口契约或依赖选型不成立、边界条件或数据结构设计不可行、"
    "整体技术路径走不通，或必须调整模块拆分与方案步骤才能满足需求。\n"
    "3. AMBIGUOUS_INPUT（route_to=HUMAN）的硬性信号——需求本身缺少关键业务规则、"
    "输入输出约定或前置条件，不靠猜就无法定夺下一步。\n"
    "4. 边界裁决（拿不准时问这一句）：修好它**是否需要改动接口签名、模块拆分或数据结构**？"
    "需要 → PLAN_DEFECT；只在既有接口内改实现 → EXECUTION_ERROR。\n"
    "5. 严禁把执行层问题打回 GEMINI：参数缺失、单测断言不对齐、格式/导入/类型问题一律判 EXECUTION_ERROR。\n"
    "6. 严禁把方案层缺陷留在执行层：同一处连续多轮修不好时，先怀疑方案前提是否成立，"
    "不要让执行层继续猜。\n\n"
    "【actionable_feedback 指向要求】\n"
    "- 判 DEEPSEEK 时：写到文件/函数/分支级的修复点与验收方式，不写「再试一次」这类空话。\n"
    "- 判 GEMINI 时：写清哪一步的哪个假设不成立、方案应往哪个方向改，不写要求执行层多写代码。\n"
    "- 判 HUMAN 时：写清缺哪一条信息、拿到后能怎么继续。"
)


def _clip(text: str, limit: int) -> str:
    """把长文本压到 ``limit`` 字符以内，保留头尾各一半。

    头尾都留、只砍中间：报错栈的开头（异常类型与消息）和结尾（触发位置）
    都是定位用的关键信息，只截前面会把最有用的尾部丢掉。
    """
    text = text or ""
    if limit <= 0 or len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    removed = len(text) - limit
    return f"{text[:head]}\n…（中间省略 {removed} 字符）…\n{text[-tail:]}"


def _resolve_attribution(revised, current_errors: str) -> dict | None:
    """把模型的复核结论解析成可路由的归因；模型没给归因时返回 ``None``。

    返回 ``None`` 表示"本轮没有显式归因"，调用方应退回原来的双条件客观兜底，
    这样只填 feedback/patches 的旧调用方（含既有单测）行为完全不变。

    这里同时做两件纠偏：
    - **字段补齐**：只给 error_type 就按 ``_DEFAULT_ROUTE_BY_ERROR`` 推出 route_to。
    - **客观否决**：模型声称 PASS，但客观状态里还有报错或还有待修补丁时，
      不允许按 PASS 收尾——把结论改写成 FAIL 并保留一条说明。
    """
    if revised is None:
        return None

    status = str(getattr(revised, "status", "") or "").upper()
    route = str(getattr(revised, "route_to", "") or "").upper()
    error_type = str(getattr(revised, "error_type", "") or "").upper()
    reason = str(getattr(revised, "reason", "") or "").strip()
    actionable = str(getattr(revised, "actionable_feedback", "") or "").strip()

    # 判定"这一轮到底给没给归因"。
    #
    # 注意不能只看 status：schema 里 status 默认 PASS，所以"没填"与"明确判通过"
    # 在取值上无法区分。因此额外把 reason / actionable_feedback 非空也算作显式
    # 归因——旧调用方这两项留空，行为仍然不变；而填了归因理由却判 PASS 的，
    # 会走下面的客观否决逻辑，不会被乐观结论放过去。
    explicit = (
        route in ("DEEPSEEK", "GEMINI", "HUMAN")
        or error_type in _DEFAULT_ROUTE_BY_ERROR
        or status == "FAIL"
        or bool(reason)
        or bool(actionable)
    )
    if not explicit:
        return None

    notes: list[str] = []
    if route not in ("DEEPSEEK", "GEMINI", "HUMAN"):
        route = _DEFAULT_ROUTE_BY_ERROR.get(error_type, "DEEPSEEK")
    if error_type not in _DEFAULT_ROUTE_BY_ERROR:
        error_type = "NONE"
    if status not in ("PASS", "FAIL"):
        status = "FAIL"

    if status == "PASS" and current_errors:
        status = "FAIL"
        notes.append("模型判 PASS，但客观报错仍非空，已按 FAIL 处理")

    return {
        "status": status,
        "route_to": route,
        "error_type": error_type,
        "reason": reason,
        "actionable_feedback": actionable,
        "notes": notes,
    }


def _failure_digest(state: CollaborationState, limit: int) -> str:
    """为"打回重做"的场景生成最小失败摘要。

    只装三样东西：原始需求之外的最新方案由调用方拼装，这里负责的是
    【最近一次失败反馈】——复核结论（原因 + 可执行指令）与沙箱/执行报错。
    更早的历史废稿、已消化的旧报错一律不带，避免回灌的历史越长模型越容易被
    过期信息带偏，也避免提示词随着轮次线性膨胀。
    """
    revised = state.get("revised_plan")
    parts: list[str] = []
    if revised is not None:
        reason = str(getattr(revised, "reason", "") or "").strip()
        actionable = str(getattr(revised, "actionable_feedback", "") or "").strip()
        error_type = str(getattr(revised, "error_type", "") or "").strip()
        if error_type and error_type != "NONE":
            # 归因类型是规划层判断"该不该改方案"的前提，必须带过去：
            # 连续执行层失败被抬上来时 error_type 仍是 EXECUTION_ERROR，
            # 规划层看到它才知道这一轮是"怀疑方案"而不是"已确认方案有错"。
            consecutive = state.get("consecutive_execution_errors", 0)
            suffix = f"（已连续 {consecutive} 轮判为执行层问题）" if consecutive else ""
            parts.append(f"归因类型：{error_type}{suffix}")
        if reason:
            parts.append(f"归因原因：{reason}")
        if actionable:
            parts.append(f"可执行指令：{actionable}")
        if not reason and not actionable:
            parts.append(f"复核意见：{str(revised.feedback or '').strip() or '无'}")
        if revised.patches:
            targets = "；".join(
                f"{p.target} → {p.action}"[:200] for p in revised.patches[:5]
            )
            parts.append(f"待修目标：{targets}")

    current_errors = _get_current_errors(state)
    if current_errors:
        parts.append(f"最新报错：{current_errors}")

    digest = "\n".join(parts) if parts else "无"
    return _clip(digest, limit)


def _requirement_brief(text: str, limit: int = 4000) -> str:
    """把首轮的原始需求压成受控长度的摘要，供下游节点复用。

    需求里最容易被裁掉的恰恰是关键部分：**内联给出的验收测试**。执行层要照它
    写实现，复核层要照它判达标，一旦丢了，模型只能凭 plan 里的一句话去猜，
    猜出来的等价测试和权威原文差得远，复核只能报"缺前提"。

    所以裁剪策略是"保代码、压散文"：先挑出所有像测试的代码块（含 ``def test_``
    或 pytest 用法）原样保留，剩下的预算留给需求正文的头尾。
    """
    text = (text or "").strip()
    if not text:
        return ""
    if limit <= 0 or len(text) <= limit:
        return text

    keep_blocks: list[str] = []
    for match in _CODE_FENCE_RE.finditer(text):
        body = match.group(1)
        if "def test_" in body or "pytest.raises" in body:
            keep_blocks.append(match.group(0).strip())

    if not keep_blocks:
        return _clip(text, limit)

    blocks_text = "\n\n".join(keep_blocks)
    header = "\n\n【需求内联的验收契约（原文保留）】\n"
    # 代码最多占七成预算，剩下三成留给需求正文（接口约定、边界语义都在正文里）
    block_budget = int(limit * 0.7)
    if len(blocks_text) > block_budget:
        blocks_text = _clip(blocks_text, block_budget)
    prose_budget = max(limit - len(blocks_text) - len(header), 200)
    prose = text
    for block in keep_blocks:
        prose = prose.replace(block, "")
    return f"{_clip(prose.strip(), prose_budget)}{header}{blocks_text}"


def _expected_acceptance_files(brief: str) -> list[str]:
    """从需求摘要里认出"要求原样落盘的验收测试文件"。

    只认显式声明（``# path: xxx`` / ``filename: xxx`` / ``file = xxx``）给出的
    测试文件名。没有这种声明就返回空列表，表示"没有权威验收文件"——
    宁可放弃这层校验，也不要把模型自写的测试当成必须命中的目标。
    """
    names: list[str] = []
    for match in _PATH_DECL_RE.finditer(brief or ""):
        name = match.group(1).strip()
        if name and has_test_files([name]) and name not in names:
            names.append(name)
    return names


def _sandbox_meta(result: Any) -> dict:
    """把一次沙箱结果压成可进状态的小字典（不含 stdout，日志另有去处）。"""
    return {
        "ok": bool(getattr(result, "ok", False)),
        "returncode": int(getattr(result, "returncode", -1) or -1),
        "skipped": bool(getattr(result, "skipped", False)),
        "not_applicable": bool(getattr(result, "not_applicable", False)),
        "timed_out": bool(getattr(result, "timed_out", False)),
        "files": list(getattr(result, "files", []) or []),
        "cleared": list(getattr(result, "cleared", []) or []),
        "collected_files": list(getattr(result, "collected_files", []) or []),
        "collect_error": str(getattr(result, "collect_error", "") or ""),
    }


def _requirement_text(state: CollaborationState, limit: int = 4000) -> str:
    """取需求摘要：优先状态里的 ``requirement_brief``，否则从消息兜底裁剪。"""
    brief = str(state.get("requirement_brief") or "").strip()
    if brief:
        return brief
    messages = state.get("messages") or []
    if not messages:
        return ""
    last = messages[-1]
    return _requirement_brief(getattr(last, "content", str(last)), limit)


def _acceptance_name(name: str) -> str:
    """把"验收文件名"或"pytest 节点 id 里的路径"统一成裸文件名。

    ``pytest --collect-only`` 给的节点 id 是**相对 rootdir 的路径**，实测形如
    ``.sandbox/<thread>/round-2/test_x.py::test_a``：沙箱在 ``<backend>/.sandbox/
    <thread>/round-N`` 下起 pytest，rootdir 落到 backend，于是 node id 带上了一长
    串父目录前缀。而 ``_expected_acceptance_files`` 从需求里抠出来的是裸名。
    两头直接字符串相等，会把"明明收集到了"判成"没收集到"，复核因此恒判 FAIL ——
    这是个不可能收敛的死锁，不是模型的问题，所以在这里把两侧都归一成文件名。

    只取最后一段是安全的：沙箱落盘时所有文件都平铺在同一个工作目录里
    （``plan_files`` 已把 ``pkg/mod.py`` 压成 ``mod.py``），不存在同名不同目录。
    """
    text = str(name or "").strip().replace("\\", "/")
    # 节点 id 可能带 ``::用例名``，先切掉再取文件名
    text = text.split("::", 1)[0].strip()
    return text.rsplit("/", 1)[-1]


def _acceptance_gate(state: CollaborationState) -> dict | None:
    """验收文件硬校验：任务要求原样落盘的验收测试没被本轮收集到时，强制判 FAIL。

    为什么要在代码里兜：实测里出现过沙箱全绿、但绿的是上一版残留的文件，
    这一版产物根本没写验收文件。模型无法自证这一点（它看不到沙箱目录），
    交给模型判断只会得到一句"我认为达标"。所以这里用客观证据直接否决：
    ``collected_files`` 来自 ``pytest --collect-only``，是"真的被收集过"。
    """
    brief = str(state.get("requirement_brief") or "")
    expected = _expected_acceptance_files(brief)
    if not expected:
        return None

    meta = state.get("sandbox_meta") or {}
    if not meta:
        # 没开沙箱 / 本轮没跑过沙箱：没有证据，不下结论（不能凭空判 FAIL）
        return None
    if meta.get("not_applicable"):
        # 沙箱认为没测试可跑，但需求里明确要求了验收文件 → 属于漏做
        collected: list[str] = []
    elif str(meta.get("collect_error") or "").strip():
        # 收集阶段本身就报错了，等于"这些文件没被成功收集"，不能拿写入清单充数
        collected = []
    else:
        collected = [str(name) for name in (meta.get("collected_files") or [])]
        if not collected:
            # 老结果没有收集信息时，退回用本轮写入的文件名判断
            collected = [str(name) for name in (meta.get("files") or [])]

    # 两侧都归一成裸文件名再比：collected 可能是
    # ``.sandbox/<thread>/round-N/test_x.py``，expected 是 ``test_x.py``。
    collected_names = {_acceptance_name(name) for name in collected if _acceptance_name(name)}
    missing = [name for name in expected if _acceptance_name(name) not in collected_names]
    if not missing:
        return None

    listed = "、".join(expected)
    absent = "、".join(missing)
    reason = (
        f"需求要求原样落盘的验收测试 {listed} 未在本轮被 pytest 收集"
        f"（缺 {absent}），本轮沙箱结论不能作为达标证据。"
    )
    actionable = (
        f"在产物中按需求原文写入 {absent}（文件名与内容都要一致，不要改写成等价测试），"
        f"再执行一次让 pytest 收集并运行它。"
    )
    # feedback 与 reason 描述的是同一件事，只是读者不同：feedback 给人看
    # （要能一眼看懂"缺什么、下一步做什么"），reason 给下游节点看（要能
    # 被直接引用）。早先只覆盖 reason，导致状态里 feedback 讲代码问题、
    # reason 讲缺文件，排查时两句话互相打脸。这里由同一个来源派生，
    # 结构上保证两者不会分叉。
    feedback = f"{reason}\n下一步：{actionable}"
    return {
        "expected": expected,
        "missing": missing,
        "reason": reason,
        "actionable": actionable,
        "feedback": feedback,
    }


def make_gemini_plan_node(
    model,
    prompt_cfg: dict | None = None,
    max_feedback_chars: int = 1200,
    max_requirement_chars: int = 4000,
):
    """① Gemini：全量规划 / 局部修订 / 归因修订 三模式出计划。"""
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        "你是资深方案规划师，请拆解目标、核心路径、有序步骤、验收标准与风险点。",
    )

    def gemini_plan(state: CollaborationState) -> dict:
        writer = _safe_stream_writer()
        last = state["messages"][-1]
        raw_requirement = getattr(last, "content", str(last))
        # 已有的摘要优先：重规划时不该把"上一版裁剪后的摘要"再裁一遍，
        # 那样验收代码会一轮比一轮短。摘要只从首轮的原文生成一次。
        requirement = str(state.get("requirement_brief") or "").strip() or raw_requirement
        brief = _requirement_brief(raw_requirement, max_requirement_chars)

        prev_plan = state.get("plan")
        prev_review = state.get("review")
        human_comment = state.get("human_comment", "")
        plan_mode = state.get("plan_mode", "full")
        origin = state.get("plan_origin") or "initial"
        next_version = (prev_plan.version + 1) if prev_plan else 1

        # 归因打回：方案本身有缺陷，需要动 approach 或补关键分支，
        # 但它不是"推翻重来"（人工没这个要求），所以走"局部微调"的措辞、
        # 只带上最小失败摘要，而不是把全部历史审核意见灌回去。
        attribution_mode = bool(prev_plan) and origin == "attribution"
        if attribution_mode:
            mode_label = "归因修订"
        elif prev_plan and plan_mode == "partial":
            mode_label = "局部微调"
        else:
            mode_label = "全量规划"

        writer({"stage": "gemini_plan", "summary": f"正在执行{mode_label}（v{next_version}）..."})

        if not prev_plan:
            user_prompt = f"请为以下需求制定初始实施计划（version=1）：\n\n【原始需求】\n{requirement}"
        elif attribution_mode:
            # 上下文瘦身：只给【原始需求】+【最新一版 plan】+【最近一次失败反馈】。
            digest = _failure_digest(state, max_feedback_chars)
            revised = state.get("revised_plan")
            error_type = str(getattr(revised, "error_type", "") or "PLAN_DEFECT")
            # 升级路径有两种，措辞必须区分：直接判 PLAN_DEFECT 是"模型认为方案有问题"；
            # 连续多次判 EXECUTION_ERROR 才被抬上来的是"执行层反复修不好，怀疑方案"。
            # 后者仍报 EXECUTION_ERROR，若照搬"判定为方案缺陷"，模型会以为自己看错了。
            if error_type == "EXECUTION_ERROR":
                trigger = (
                    "同一处实现已连续多轮返工仍未通过，判定问题可能不在执行细节，"
                    "而在方案前提或路径本身（error_type 仍记录为 EXECUTION_ERROR）。"
                    "请重新核对 approach 与相关步骤的前提是否成立。"
                )
            else:
                trigger = (
                    f"上一轮执行基本符合方案，但目标仍未达成，判定为方案缺陷"
                    f"（error_type={error_type}）。"
                )
            user_prompt = (
                f"当前为【归因修订模式（version={next_version}）】。\n"
                f"{trigger}请修正方案的 approach 与相关步骤，"
                f"不要只是要求执行层再试一遍。\n\n"
                f"【原始需求】\n{requirement}\n\n"
                f"【最新一版计划（待修订）】\n{prev_plan.model_dump_json(indent=2)}\n\n"
                f"【最近一次失败反馈】\n{digest}"
            )
        elif plan_mode == "partial":
            review_text = prev_review.model_dump_json(indent=2) if prev_review else "无"
            user_prompt = (
                f"当前为【局部微调模式（version={next_version}）】。\n"
                f"请保留原计划的 approach 与未受影响步骤，仅针对审核问题与人工意见修改局部步骤，"
                f"并在 revision_notes 中写明修改摘要。\n\n"
                f"【原始需求】\n{requirement}\n\n"
                f"【原计划】\n{prev_plan.model_dump_json(indent=2)}\n\n"
                f"【GPT 审核意见】\n{review_text}\n\n"
                f"【人工修改意见】\n{human_comment or '无'}"
            )
        else:
            review_text = prev_review.model_dump_json(indent=2) if prev_review else "无"
            user_prompt = (
                f"当前为【方向重构模式（version={next_version}）】。\n"
                f"请推翻原路径并结合驳回原因与人工新方向重新制定完整计划。\n\n"
                f"【原始需求】\n{requirement}\n\n"
                f"【原计划参考】\n{prev_plan.model_dump_json(indent=2)}\n\n"
                f"【GPT 审核意见】\n{review_text}\n\n"
                f"【人工方向调整要求】\n{human_comment or '无'}"
            )

        plan: Plan = invoke_structured(model, Plan, _build_messages(system_prompt, user_prompt))
        plan.version = next_version
        writer({"stage": "gemini_plan", "summary": f"方案 v{plan.version}（{mode_label}）已生成"})
        out = {
            "plan": plan,
            "plan_iterations": state.get("plan_iterations", 0) + 1,
        }
        # 摘要只在首轮生成一次，后续重规划沿用：再裁一遍会让验收代码越裁越短。
        if not str(state.get("requirement_brief") or "").strip():
            out["requirement_brief"] = brief
        if attribution_mode or (prev_plan and plan_mode in ("partial", "full")):
            # 方案换了，上一版方案的执行/修复事实就全部作废。
            #
            # 不清理会出真问题：``_get_current_errors`` 以 ``fix`` 优先，
            # 旧 fix 的残余报错会盖住新方案执行后的真实状态，复核于是仍在
            # 报旧的错，路由继续判 FAIL——新方案连一次干净的验收机会都没有。
            # 同时把 ``iterations`` 归零：修复预算按"每版方案"计算，全局总量
            # 由 ``max_total_rounds`` 兜住，否则升级到新方案时会立刻耗尽预算。
            out["fix"] = None
            out["execution"] = None
            out["revised_plan"] = None
            out["iterations"] = 0
            out["consecutive_execution_errors"] = 0
        if attribution_mode:
            # 归因修订是自动回环，不是人工决策；清掉上一轮的人工动作标记，
            # 否则审批路由会把陈旧的 human_action 当成"本轮人工已放行"。
            #
            # 清空 human_comment 前先落一份审计流水：人工写的约束往往跨多版
            # 都成立（实测里 6 条收紧意见被一次清空后再没出现在任何提示词里）。
            # 这里只追加不覆盖，审计本身不参与路由，纯粹为了事后可追溯。
            dropped = str(state.get("human_comment") or "").strip()
            if dropped:
                stamp = f"v{next_version - 1}（被归因修订清空前）"
                out["human_comment_audit"] = (
                    f"{str(state.get('human_comment_audit') or '').rstrip()}\n"
                    f"[{stamp}] {dropped}"
                ).strip()
                writer({
                    "stage": "gemini_plan",
                    "summary": f"人工意见已转入审计流水（{len(dropped)} 字符），不再参与本轮提示词",
                })
            out["plan_origin"] = "attribution"
            out["human_action"] = ""
            out["human_approved"] = False
            out["human_comment"] = ""
        return out

    return gemini_plan


def make_gpt_review_node(model, prompt_cfg: dict | None = None):
    """② GPT：审核计划，给出 approved / revision_scope / issues。"""
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        "审核以下计划，评估整体方向与局部步骤，给出 approved、revision_scope 与问题列表。",
    )

    def gpt_review(state: CollaborationState) -> dict:
        writer = _safe_stream_writer()
        last = state["messages"][-1]
        requirement = getattr(last, "content", str(last))
        plan = state["plan"]
        writer({"stage": "gpt_review", "summary": f"正在审核方案 v{plan.version}..."})

        user_prompt = (
            f"请对照原始需求审核以下计划：\n\n"
            f"【原始需求】\n{requirement}\n\n"
            f"【待审计划（v{plan.version}）】\n{plan.model_dump_json(indent=2)}"
        )
        review: Review = invoke_structured(model, Review, _build_messages(system_prompt, user_prompt))
        writer({
            "stage": "gpt_review",
            "summary": f"审核完成：approved={review.approved}，revision_scope={review.revision_scope}",
        })
        return {"review": review}

    return gpt_review


VALID_ACTIONS = ("approve", "revise_partial", "replan_full")


def _normalize_action(raw, review) -> str:
    """把外部传入的审批决策归一为三个合法动作之一。

    ``raw`` 可能是 None、裸字符串或未知单词；只有在明确命中合法动作时才采用，
    否则按审核建议的 ``revision_scope`` 回退，避免未知输入被当成"放行"执行。
    """
    fallback = "replan_full" if review.revision_scope == "full" else "revise_partial"
    if not raw:
        return fallback
    text = str(raw).strip().lower()
    if text in VALID_ACTIONS:
        return text
    # 兼容既有调用方使用的布尔式表述
    if text in ("approved", "true", "yes", "ok", "y"):
        return "approve"
    if text in ("rejected", "false", "no", "n"):
        return fallback
    return fallback


def human_approval_node(state: CollaborationState) -> dict:
    """③ 人工审批卡点：interrupt 挂起，等待分级决策后按需回环重规划。"""
    writer = _safe_stream_writer()
    review = state["review"]
    plan = state["plan"]
    recommended = {
        "none": "approve",
        "partial": "revise_partial",
        "full": "replan_full",
    }.get(review.revision_scope, "revise_partial")

    writer({"stage": "human_approval", "summary": f"等待人工审批方案 v{plan.version}..."})

    decision = interrupt({
        "stage": "human_approval",
        "question": "请审批当前计划（approve 放行 / revise_partial 局部微调 / replan_full 方向重构）：",
        "recommended_action": recommended,
        "plan": plan.model_dump(),
        "review": review.model_dump(),
    })

    # 恢复载荷由调用方决定，既可能是 {"action": ...} 也可能是裸字符串，统一兜底。
    comment = ""
    requested_mode = ""
    if isinstance(decision, dict):
        if decision.get("action"):
            action = _normalize_action(decision["action"], review)
        elif "approved" in decision:
            action = "approve" if decision.get("approved") else _normalize_action(None, review)
        else:
            action = _normalize_action(None, review)
        comment = decision.get("comment") or decision.get("notes", "") or ""
        requested_mode = str(decision.get("plan_mode") or "").strip().lower()
    else:
        action = _normalize_action(decision, review)

    # 动作决定默认的返工尺度；调用方显式给了 plan_mode 时以它为准。
    if requested_mode in ("partial", "full"):
        plan_mode = requested_mode
    else:
        plan_mode = "partial" if action == "revise_partial" else "full"

    return {
        "human_action": action,
        "human_approved": action == "approve",
        "human_comment": comment,
        "plan_mode": plan_mode,
        # 人工参与过的计划标记来源为 user_revise：审批路由据此仍走"审核 + 审批"，
        # 避免上一轮归因回环残留的 attribution 标记让新计划绕过人工卡点。
        "plan_origin": "user_revise",
    }


def make_route_after_approval(max_plan_iterations: int = 4):
    """审批后路由：放行执行 / 局部微调 / 方向重构；规划预算耗尽则转人工决策。

    早先这里是"预算耗尽就 return execute"——一个人工要求微调的决策被静默
    改写成"照原样执行"，而且状态里还留着 human_action=revise_partial，事后
    完全看不出这次执行其实是违心的。实测 thread bench-attr-20261201-01 的
    第 4 次审批就是这么被吞掉的。

    现在改成：预算耗尽时走 ``plan_exhausted`` 出口，由专门的挂起节点把
    "要执行就明说、要改计划就加预算"这个选择摆到人面前。人工追加预算后
    ``extra_plan_budget`` 会计入上限，功能不会被堵死，只是不再背着人做决定。
    """

    def route_after_approval(state: CollaborationState) -> str:
        action = state.get("human_action", "replan_full")
        if action == "approve":
            return "execute"
        budget = max_plan_iterations + int(state.get("extra_plan_budget", 0) or 0)
        if max_plan_iterations > 0 and state.get("plan_iterations", 1) >= budget:
            return "plan_exhausted"
        return "revise_partial" if action == "revise_partial" else "replan_full"

    return route_after_approval


# 规划预算耗尽后的人工决策：执行当前计划 / 追加预算继续改 / 终止。
PLAN_BUDGET_ACTIONS = ("execute", "replan", "stop")


def _normalize_plan_budget(raw) -> str:
    """把恢复载荷归一为 execute / replan / stop。

    未知词回退到 ``replan``：人已经点进这个断点了，说明他对当前计划不满意，
    默认"追加一轮预算再改"比默认"照原样执行"更贴近他的意图。
    """
    candidate = raw
    if isinstance(raw, dict):
        candidate = raw.get("action") or raw.get("decision") or ""
    text = str(candidate or "").strip().lower()
    if text in PLAN_BUDGET_ACTIONS:
        return text
    for alias, action in (
        ("approve", "execute"),
        ("approved", "execute"),
        ("true", "execute"),
        ("yes", "execute"),
        ("revise_partial", "replan"),
        ("replan_full", "replan"),
        ("retry_more", "replan"),
        ("rejected", "stop"),
        ("false", "stop"),
        ("no", "stop"),
    ):
        if text == alias:
            return action
    return "replan"


def make_plan_budget_interrupt_node():
    """规划预算耗尽时的人工决策点。

    与 ``retry_exhausted_interrupt``（修复预算烧光）并列：那个问"要不要加钱
    继续修"，这个问"计划改不动了，你是要按现状执行、还是加预算继续改"。
    两个问题语义不同，混用一次的话人会分不清自己加的是哪种预算。
    """

    def plan_budget_interrupt(state: CollaborationState) -> dict:
        writer = _safe_stream_writer()
        plan = state.get("plan")
        plan_iterations = state.get("plan_iterations", 0)
        action = state.get("human_action", "")
        review = state.get("review")
        writer({
            "stage": "human_approval",
            "summary": f"规划次数已用满（{plan_iterations} 次），人工要求（{action}）需明确放行或追加预算",
        })

        decision = interrupt({
            "stage": "human_approval",
            "prompt": (
                f"规划预算已用满（{plan_iterations} 次），本次审批你选的是 {action}，"
                "但已经没有额度再改计划。请选择：execute=按当前计划执行；"
                "replan=追加一轮规划预算继续改；stop=终止。"
            ),
            "plan": plan.model_dump() if plan else None,
            "review": review.model_dump() if review else None,
            "plan_iterations": plan_iterations,
            "requested_action": action,
        })

        resolved = _normalize_plan_budget(decision)
        comment = ""
        if isinstance(decision, dict):
            comment = decision.get("comment") or decision.get("notes", "") or ""

        if resolved == "stop":
            writer({"stage": "human_approval", "summary": "人工选择终止（规划预算耗尽）"})
            return {"force_stop": True}

        if resolved == "execute":
            # 明确放行：把动作改成 approve，让审批路由直接进执行，
            # 不留改写成"看似人工批准"的痕迹。
            writer({"stage": "human_approval", "summary": "人工明确选择按当前计划执行"})
            return {
                "human_action": "approve",
                "human_approved": True,
                "human_comment": comment or state.get("human_comment", ""),
            }

        writer({"stage": "human_approval", "summary": "人工选择追加一轮规划预算"})
        out = {
            "extra_plan_budget": int(state.get("extra_plan_budget", 0) or 0) + 1,
            # 追加预算意味着"还要改计划"，按人工原来的要求继续走修订。
            "plan_origin": "user_revise",
        }
        if comment:
            out["human_comment"] = comment
            # 与修复预算耗尽断点保持同一套审计语义：人工在断点写下的约束
            # 往往跨多版都成立，而 human_comment 会在下一次归因修订清空前
            # 被更新或被覆盖，先追加一份只增不改的流水，事后才追溯得回来。
            out["human_comment_audit"] = (
                f"{str(state.get('human_comment_audit') or '').rstrip()}\n"
                f"[规划预算耗尽断点] {comment}"
            ).strip()
        if action == "replan_full":
            out["plan_mode"] = "full"
        elif action == "revise_partial":
            out["plan_mode"] = "partial"
        return out

    return plan_budget_interrupt


def route_after_plan_budget(state: CollaborationState) -> str:
    """规划预算挂起后的去向：执行 / 回规划 / 终止。

    ``force_stop`` 提到最前面判，与其它中断节点保持一致：终止是唯一一个
    不该被任何后续分支覆盖的决定。
    """
    if state.get("force_stop"):
        return "stop"
    if state.get("human_action") == "approve":
        return "execute"
    return "replan"


def _thread_id_of(state: CollaborationState, config: Optional[RunnableConfig]) -> str:
    """取当前任务标识，用于给沙箱目录分桶。

    LangGraph 调用节点时会把 ``config`` 注入进来（参数名 ``config`` 即触发），
    里面有 ``configurable.thread_id``；单元测试直接调用节点函数时没有 config，
    此时退回 state 里可选的 ``thread_id``，再兜底 ``anonymous``。
    """
    if isinstance(config, dict):
        configurable = config.get("configurable") or {}
        thread_id = configurable.get("thread_id")
        if thread_id:
            return str(thread_id)
    return str(state.get("thread_id") or "anonymous")


def _sandbox_round(state: CollaborationState) -> int:
    """沙箱目录的轮次号：执行阶段固定 0，修复阶段按 iterations 递增。"""
    return int(state.get("iterations", 0) or 0)


def make_deepseek_execute_node(model, prompt_cfg: dict | None = None, sandbox: Sandbox | None = None):
    """④ DeepSeek：按获批计划执行，产出 ExecutionReport。

    配置了 ``sandbox`` 时，产物会被落到隔离目录里真实跑一遍 pytest，
    ``logs`` 换成真实测试输出、``errors`` 换成真实失败摘要；否则沿用模型自报。
    """
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        "严格按计划执行，输出执行产物、执行期原始日志及报错/假设。",
    )

    def deepseek_execute(state: CollaborationState, config: Optional[RunnableConfig] = None) -> dict:
        writer = _safe_stream_writer()
        writer({"stage": "deepseek_execute", "summary": "正在执行已获批计划..."})
        human_note = (
            f"\n\n【人工审批补充要求】\n{state['human_comment']}"
            if state.get("human_comment")
            else ""
        )
        sandbox_note = ""
        if sandbox is not None:
            sandbox_note = (
                "\n\n【交付要求】请把代码写成可直接运行的 Python 文件，"
                "并同时给出 pytest 测试文件；后端会在沙箱里真实执行这些测试。"
            )
        requirement = _requirement_text(state)
        requirement_note = (
            f"\n\n【原始需求与验收契约】\n{requirement}" if requirement else ""
        )
        user_prompt = (
            f"请按以下已批准计划执行任务并输出执行报告：\n\n"
            f"【执行计划（v{state['plan'].version}）】\n{state['plan'].model_dump_json(indent=2)}"
            f"{requirement_note}{human_note}{sandbox_note}"
        )
        execution: ExecutionReport = invoke_structured(
            model, ExecutionReport, _build_messages(system_prompt, user_prompt)
        )

        meta: dict = {}
        if sandbox is not None:
            expected = _expected_acceptance_files(str(state.get("requirement_brief") or ""))
            result = sandbox.run(
                execution.artifact,
                thread_id=_thread_id_of(state, config),
                round_index=_sandbox_round(state),
                expected_files=expected or None,
            )
            execution = apply_to_execution(execution, result)
            meta = _sandbox_meta(result)
            writer({
                "stage": "deepseek_execute",
                "summary": f"沙箱执行完成：{result.summary}",
                "sandbox": {
                    "ok": result.ok,
                    "returncode": result.returncode,
                    "timed_out": result.timed_out,
                    "skipped": result.skipped,
                    "files": result.files,
                    "cleared": result.cleared,
                    "collected_files": result.collected_files,
                },
            })
        else:
            writer({
                "stage": "deepseek_execute",
                "summary": "执行完成" + ("（有报错）" if (execution.errors or "").strip() else "（无报错）"),
            })
        out = {"execution": execution}
        if meta:
            out["sandbox_meta"] = meta
        return out

    return deepseek_execute


def make_gpt_refine_node(
    model,
    prompt_cfg: dict | None = None,
    max_feedback_chars: int = 1200,
):
    """⑤ GPT：复核执行与修复状态，输出补丁计划 + 归因结论。

    局部返工阈值不在这里：它由 ``make_route_after_refine`` 消费，
    复核节点自身只负责把 ``consecutive_execution_errors`` 往前推一格。
    """
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        "复核执行结果与修复状态，输出补丁计划；仅当无报错且已达标时 patches 可为空列表 []。",
    )

    def gpt_refine(state: CollaborationState) -> dict:
        writer = _safe_stream_writer()
        iteration = state.get("iterations", 0)
        review_round = state.get("review_rounds", 0) + 1
        execution = state["execution"]
        prev_fix = state.get("fix")
        current_errors = _get_current_errors(state)
        writer({"stage": "gpt_refine", "summary": f"正在进行第 {iteration} 轮复核..."})

        error_status_line = (
            f"【客观报错状态】当前存在非空报错或未通过校验（不得返回空 patches）：\n{current_errors}"
            if current_errors
            else "【客观报错状态】当前无报错且校验通过"
        )

        fix_section = ""
        if prev_fix is not None:
            # 显式透传上一轮修复的校验结论，让 GPT 能直接判断是否真的修干净了。
            # 这两个字段由沙箱复跑回填，是客观事实，不能被模型的自我声称覆盖。
            # 修复说明（changelog）属于历史过程信息，这里只带已裁剪的摘要：
            # 复核要做的是"判当前状态"，不需要读完整轮次的过程叙述。
            fix_section = (
                f"\n\n【上一轮修复状态（已完成 {iteration} 轮修复）】\n"
                f"- verification_passed: {prev_fix.verification_passed}\n"
                f"- remaining_errors: {prev_fix.remaining_errors or '无'}\n"
                f"- changelog（摘要）: {_clip(prev_fix.changelog, 400)}\n"
                f"- 完整修复报告：\n{prev_fix.model_dump_json(indent=2)}"
            )

        requirement = _requirement_text(state)
        requirement_note = (
            f"\n\n【原始需求与验收契约】\n{requirement}" if requirement else ""
        )
        user_prompt = (
            f"当前处于第 {iteration} 轮复核（累计第 {review_round} 次复核）。"
            f"请结合原计划、执行反馈与上一轮修复状态判断是否达标，并按归因规范指出该由谁继续；"
            f"仅当无客观报错、校验通过且已达标时，patches 才可返回空列表 []、status 才可返回 PASS。\n\n"
            f"{ATTRIBUTION_RULES}\n\n"
            f"{error_status_line}\n\n"
            f"【原计划】\n{state['plan'].model_dump_json(indent=2)}"
            f"{requirement_note}\n\n"
            f"【执行反馈（logs 为执行期原始日志）】\n{execution.model_dump_json(indent=2)}"
            f"{fix_section}"
        )
        revised: RevisedPlan = invoke_structured(
            model, RevisedPlan, _build_messages(system_prompt, user_prompt)
        )

        # 验收文件硬校验：需求明确要求"原样落盘的验收测试"没被本轮收集到时，
        # 无论模型自评如何都改判 FAIL。理由见 ``_acceptance_gate``。
        gate = _acceptance_gate(state)
        if gate is not None:
            revised = RevisedPlan(
                # feedback 与 reason 同源于 gate，避免"feedback 说代码有问题、
                # reason 说缺文件"的自相矛盾。模型的原分析仍然保留，
                # 只是被标明为已被硬校验推翻，方便排查时对照两种判断。
                feedback=(
                    f"{gate['feedback']}\n"
                    f"（模型自评已被硬校验改判，仅供参考：{_clip(revised.feedback, 400)}）"
                ),
                patches=revised.patches
                or [
                    Patch(target=name, action=f"按需求原文补写 {name} 并让 pytest 收集到它")
                    for name in gate["missing"]
                ],
                acceptance=revised.acceptance,
                status="FAIL",
                route_to="DEEPSEEK",
                error_type="EXECUTION_ERROR",
                reason=gate["reason"],
                actionable_feedback=gate["actionable"],
            )
            writer({
                "stage": "gpt_refine",
                "summary": f"验收文件硬校验未通过：缺少 {', '.join(gate['missing'])}，已强制判 FAIL",
            })

        # 归因计数器在节点内推进（路由函数保持只读，便于单测直接断言路由）。
        # 连续判"执行层问题"才累加；判定方案缺陷或通过则清零——
        # 换过方案后再失败算新一轮，不该被上一轮的计数拖去直接升级。
        attribution = _resolve_attribution(revised, current_errors)
        consecutive = state.get("consecutive_execution_errors", 0)
        if attribution is None:
            consecutive_out = consecutive
        elif attribution["status"] == "PASS" or attribution["error_type"] == "PLAN_DEFECT":
            consecutive_out = 0
        elif attribution["route_to"] == "DEEPSEEK":
            consecutive_out = consecutive + 1
        else:
            consecutive_out = consecutive

        # 复核判失败时把计划来源标记为 attribution，好让下一轮 gemini_plan 走
        # "归因修订"模式、route_after_plan 也跳过审核与人工审批——自动返工不该
        # 每轮都打断人工。
        #
        # 但"人工要求修改、尚未放行"时必须豁免。``human_approval_node`` 无论选
        # approve 还是 revise_partial 都会把来源写成 user_revise，因此单看来源
        # 无法区分这两种意图，要配合 ``human_approved``：
        #
        # - 选 approve（human_approved=True）：人工已明确放行这版计划，之后执行层
        #   返工属于"按已批准的计划自动修"，改回 attribution 让流程自走，符合原意；
        # - 选 revise_partial / replan_full（human_approved=False）：人工刚刚要求
        #   改计划，此时把来源改回 attribution 等于顺手拆掉他刚设的卡点，改出来的
        #   新版本就再也不会回来问他——实测里 v3/v4 正是这样被静默绕过的。
        #
        # 保留最后一类 user_revise 的代价是"人工改过的方案必须再看一眼"，这正是
        # 想要的：他没放行，就不该被自动流程替他决策。
        plan_origin_out = state.get("plan_origin") or "initial"
        pending_human_change = plan_origin_out == "user_revise" and not state.get(
            "human_approved"
        )
        if attribution is not None and attribution["status"] == "FAIL":
            if not pending_human_change:
                plan_origin_out = "attribution"

        writer({
            "stage": "gpt_refine",
            "summary": (
                f"复核完成：{len(revised.patches)} 个待修补丁"
                + (
                    f"，归因 {attribution['error_type']} → {attribution['route_to']}"
                    if attribution
                    else ""
                )
            ),
        })
        return {
            "revised_plan": revised,
            "review_rounds": review_round,
            "consecutive_execution_errors": consecutive_out,
            "plan_origin": plan_origin_out,
        }

    return gpt_refine


def make_deepseek_fix_node(model, prompt_cfg: dict | None = None, sandbox: Sandbox | None = None):
    """⑥ DeepSeek：按修正计划修复，输出 FixReport 并同步最新报错快照。

    配置了 ``sandbox`` 时，修复产物会被重新落盘复跑一遍 pytest，
    ``remaining_errors`` / ``verification_passed`` 由真实结果覆盖——
    模型说"修好了"不算数，跑给你看才算。
    """
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        (
            "你是精准的问题修复工程师。按修正计划修复当前产物，输出 final_artifact、"
            'changelog、remaining_errors（无残余问题时置空字符串 ""）与 verification_passed。'
        ),
    )

    def deepseek_fix(state: CollaborationState, config: Optional[RunnableConfig] = None) -> dict:
        writer = _safe_stream_writer()
        next_iter = state.get("iterations", 0) + 1
        prev_fix = state.get("fix")
        execution = state["execution"]
        writer({"stage": "deepseek_fix", "summary": f"正在执行第 {next_iter} 轮修复..."})

        current_artifact = (
            prev_fix.final_artifact
            if prev_fix and prev_fix.final_artifact
            else execution.artifact
        )

        requirement = _requirement_text(state)
        requirement_note = (
            f"\n\n【原始需求与验收契约】\n{requirement}" if requirement else ""
        )
        user_prompt = (
            f"这是第 {next_iter} 轮修复。请按修正计划修复当前产物。\n"
            f'请如实填写 remaining_errors（无残余报错时置为空字符串 ""）与 verification_passed。\n\n'
            f"【修正计划】\n{state['revised_plan'].model_dump_json(indent=2)}"
            f"{requirement_note}\n\n"
            f"【当前产物】\n{current_artifact}\n\n"
            f"【历史参考（logs 为执行期原始日志）】\n日志：{execution.logs}\n历史报错：{execution.errors}"
        )

        fix: FixReport = invoke_structured(
            model, FixReport, _build_messages(system_prompt, user_prompt)
        )

        meta: dict = {}
        if sandbox is not None:
            # 修复产物复跑：verification_passed / remaining_errors 以真实结果为准，
            # execution.logs 仍保留初始执行期的原始日志。
            expected = _expected_acceptance_files(str(state.get("requirement_brief") or ""))
            result = sandbox.run(
                fix.final_artifact,
                thread_id=_thread_id_of(state, config),
                round_index=next_iter,
                expected_files=expected or None,
            )
            fix, refreshed_execution = apply_to_fix(fix, result, baseline_logs=execution.logs)
            synced_errors = refreshed_execution.errors
            meta = _sandbox_meta(result)
            writer({
                "stage": "deepseek_fix",
                "summary": f"第 {next_iter} 轮修复完成，沙箱复跑：{result.summary}",
                "sandbox": {
                    "ok": result.ok,
                    "returncode": result.returncode,
                    "timed_out": result.timed_out,
                    "skipped": result.skipped,
                    "files": result.files,
                    "cleared": result.cleared,
                    "collected_files": result.collected_files,
                },
            })
        else:
            # 把最新产物的报错快照回写到 execution.errors；execution.logs 保持执行期原始口径不变。
            residual = (fix.remaining_errors or "").strip()
            if residual:
                synced_errors = residual
            elif not fix.verification_passed:
                synced_errors = "fix.verification_passed is False"
            else:
                synced_errors = ""

            refreshed_execution = ExecutionReport(
                artifact=fix.final_artifact,
                logs=execution.logs,
                errors=synced_errors,
            )
            writer({
                "stage": "deepseek_fix",
                "summary": f"第 {next_iter} 轮修复完成"
                + (f"，仍有报错：{synced_errors[:80]}" if synced_errors else "，已无残余报错"),
            })

        out = {
            "fix": fix,
            "execution": refreshed_execution,
            "iterations": next_iter,
            # 盖章时刻的报错快照：供中断载荷与日志展示"这一轮修完到底干不干净"。
            # 路由仍用 _get_current_errors 现算，不用这个可能过时的值。
            "has_runtime_error": bool((synced_errors or "").strip()),
        }
        # 修干净时把修订计划里已执行完的 patches 清空。
        #
        # 为什么必须清：route_after_refine 的收敛条件是"patches 为空且无客观报错"。
        # 修复成功后 patches 还留在状态里，收敛条件就永远不成立，流程会被再拖进
        # 一轮 deepseek_fix 去执行同一批已经做完的补丁——纯空转。
        # 只在无残余报错时清：还有报错就说明这轮没修完，补丁仍是要继续做的任务。
        if not out["has_runtime_error"]:
            prev_revised = state.get("revised_plan")
            if prev_revised is not None and prev_revised.patches:
                out["revised_plan"] = RevisedPlan(
                    feedback=prev_revised.feedback,
                    patches=[],
                    acceptance=prev_revised.acceptance,
                    status=prev_revised.status,
                    route_to=prev_revised.route_to,
                    error_type=prev_revised.error_type,
                    reason=prev_revised.reason,
                    actionable_feedback=prev_revised.actionable_feedback,
                )
                writer({
                    "stage": "deepseek_fix",
                    "summary": f"第 {next_iter} 轮修复已无残余报错，清空 {len(prev_revised.patches)} 个已完成补丁",
                })
        if meta:
            out["sandbox_meta"] = meta
        return out

    return deepseek_fix


def make_route_after_refine(
    max_iterations: int = 3,
    max_local_retries: int = 3,
    max_total_rounds: int = 12,
    max_plan_iterations: int = 4,
):
    """复核后路由：按归因分流，并用四道闸门防死循环。

    闸门顺序是刻意排的——先判能不能收尾，再判是不是该刹车，最后才按归因分流：
    1. ``force_stop`` → ``done``
    2. 双条件收敛（``patches`` 为空且无客观报错）且（无归因 或 归因为 PASS）→ ``done``
    3. 全局累计轮次超限 → ``exhausted``（排在所有"继续跑"分支之前，含旧式输出）
    4. 按归因分流：``HUMAN`` → ``human``；``GEMINI`` → ``replan``；
       ``DEEPSEEK`` → ``fix``，连续超限则升级 ``replan``
    5. 仅剩"补丁非空但没给归因"这种旧式输出 → 按修复预算走 ``fix`` / ``exhausted``

    第 2 步把"收尾"提到最前面，是因为它同时是最常见的出口与最容易被乐观结论
    骗过的出口；第 3 步紧随其后，保证任何分流分支都无法突破总轮次硬上限。

    ``max_local_retries`` 的口径是"容忍几次连续执行层失败"：取 3 表示前两轮
    失败继续在实现层修（正常的两步修复不该被升级打断），第三轮仍失败才抬到
    gemini_plan——那时才足以说明问题不在实现细节上。

    打回 gemini_plan 同样受 ``max_plan_iterations`` 约束：规划预算耗尽后再
    打回也只是原地换措辞，不如交给既有的超限中断由人工决定。
    """

    def route_after_refine(state: CollaborationState) -> str:
        if state.get("force_stop"):
            return "done"

        revised = state.get("revised_plan")
        current_errors = _get_current_errors(state)
        has_patches = bool(revised and revised.patches)
        clean = (not has_patches) and (not current_errors)
        attribution = _resolve_attribution(revised, current_errors)

        # --- 1) 先判是否能收尾 ---
        # 只有 status=PASS 不够：模型可能乐观地判了通过，但补丁还在、报错还在，
        # 所以双条件必须同时成立。归因缺失（旧式输出）时同样适用双条件。
        if clean and (attribution is None or attribution["status"] == "PASS"):
            return "done"

        # --- 2) 再判全局轮次闸门：放在所有"继续跑"的分支之前 ---
        # 顺序很关键。若先判分流再判轮次，"PASS 但客观未收敛"这类分支会绕过
        # 闸门无限续命——模型每轮都说 PASS、每轮都有残留报错，流程就永远不结束。
        # 旧式输出（无归因字段）也必须在闸门之后判，否则它只受修复预算约束，
        # 而 max_total_rounds 被配成 0 时同样能无限绕。
        rounds = state.get("review_rounds", 0)
        if max_total_rounds > 0 and rounds >= max_total_rounds:
            return "exhausted"

        it = state.get("iterations", 0)
        fix_limit = max_iterations + state.get("extra_retries", 0)
        plans = state.get("plan_iterations", 0)
        plan_budget_left = not (max_plan_iterations > 0 and plans >= max_plan_iterations)

        # --- 3) 最后按归因分流 ---
        if attribution is None:
            # 旧式输出（没填归因字段）：沿用原来的修复预算判定。
            return "fix" if it < fix_limit else "exhausted"

        if attribution["status"] == "PASS":
            # PASS 但客观仍有补丁/报错：不允许收尾，按执行层返工处理。
            # 这里同时用修复预算兜底，即使 max_total_rounds 被配成 0 也不会死循环。
            return "fix" if it < fix_limit else "exhausted"

        route = attribution["route_to"]
        if route == "HUMAN":
            return "human"
        if route == "GEMINI":
            # 规划预算耗尽后继续打回只是换措辞重说一遍，交给人工更诚实。
            return "replan" if plan_budget_left else "exhausted"

        # route == DEEPSEEK：连续返工超限则升级重规划
        consecutive = state.get("consecutive_execution_errors", 0)
        if max_local_retries > 0 and consecutive >= max_local_retries:
            return "replan" if plan_budget_left else "exhausted"

        return "fix" if it < fix_limit else "exhausted"

    return route_after_refine


def retry_exhausted_interrupt_node(state: CollaborationState) -> dict:
    """修复次数耗尽：二次 interrupt 把决策权交还人工。

    支持的动作分三类，语义完全不同，不能合并成"非 retry_more 就终止"：

    * ``retry_more``：加修复预算，让执行层再试（原有行为）；
    * ``revise_partial`` / ``replan_full``（及 ``replan``）：人要改的是**计划**，
      不是让执行层再猜一遍。这类动作必须回到 ``gemini_plan``，因此顺带追加
      一轮规划预算——规划额度多半已经用满，不追加的话新计划会被闸门直接
      判"预算耗尽"，白烧一次 API 调用；
    * ``stop``：终止。

    早先的实现只认 ``retry_more``，其余一律 ``force_stop``：实测里人工在
    这个断点提交 ``revise_partial``（明确要求产出下一版计划），结果被当成
    "终止"，计划版本永远停在 5，人工那句话等于没说过。
    """
    writer = _safe_stream_writer()
    iterations = state.get("iterations", 0)
    writer({"stage": "gpt_refine", "summary": f"修复已达上限（{iterations} 次），等待人工决策..."})

    revised = state.get("revised_plan")
    patches = revised.patches if revised else []
    latest_error = _get_current_errors(state)

    human_cmd = interrupt({
        "stage": "gpt_refine",
        "prompt": (
            f"仍有 {len(patches)} 个待修补丁或未消化报错且修复次数已达上限。"
            "请选择：retry_more=追加修复轮次；revise_partial/replan_full=回到规划层改计划；stop=终止"
        ),
        "draft": state["plan"].model_dump(),
        "remaining_patches": [p.model_dump() for p in patches],
        "error": latest_error,
        "iterations": iterations,
        # 现场算出来的报错状态：让决策人能分清"修干净了但补丁没清"与"确实还错着"。
        "has_runtime_error": bool(latest_error),
    })

    raw_action = ""
    extra = 1
    comment = ""
    if isinstance(human_cmd, dict):
        raw_action = str(human_cmd.get("action") or "").strip().lower()
        comment = str(human_cmd.get("comment") or human_cmd.get("notes") or "")
        try:
            extra = int(human_cmd.get("extra_retries", 1))
        except (TypeError, ValueError):
            extra = 1
    elif human_cmd:
        raw_action = str(human_cmd).strip().lower()

    # 兼容审批语义里的同义词：这两种写法都表达"要改计划"。
    if raw_action in ("revise_partial", "replan_full", "replan"):
        # 归一成审批枚举里的两个合法值，别把 "replan" 这种别名写进 human_action。
        normalized = "replan_full" if raw_action in ("replan_full", "replan") else "revise_partial"
        plan_mode = "full" if normalized == "replan_full" else "partial"
        writer({
            "stage": "gpt_refine",
            "summary": f"人工要求回到规划层（{normalized}），追加一轮规划预算",
        })
        out = {
            # 追加规划预算，否则新计划一出又被"预算耗尽"闸门拦下。
            "extra_plan_budget": int(state.get("extra_plan_budget", 0) or 0) + 1,
            "plan_mode": plan_mode,
            "plan_origin": "user_revise",
            "human_action": normalized,
            "human_approved": False,
            "force_stop": False,
        }
        if comment:
            out["human_comment"] = comment
            # 人工在这里写的意见同样是跨版本有效的约束，先留一份流水。
            out["human_comment_audit"] = (
                f"{str(state.get('human_comment_audit') or '').rstrip()}\n"
                f"[修复预算耗尽断点] {comment}"
            ).strip()
        return out

    if raw_action == "retry_more":
        extra = max(1, extra)
        writer({"stage": "gpt_refine", "summary": f"人工选择追加 {extra} 轮修复"})
        out = {"extra_retries": state.get("extra_retries", 0) + extra}
        if comment:
            out["human_comment"] = comment
            # 同一类留痕：这条意见在后续归因修订里同样会被清掉。
            out["human_comment_audit"] = (
                f"{str(state.get('human_comment_audit') or '').rstrip()}\n"
                f"[修复预算耗尽断点·追加轮次] {comment}"
            ).strip()
        return out

    if raw_action and raw_action != "stop":
        # 未知动作不能静默当成终止——那正是这次要修的毛病。
        # 但仍然不执行，而是记进日志让人看见"你给的动作没被识别"。
        writer({
            "stage": "gpt_refine",
            "summary": f"未识别的决策 {raw_action!r}，按终止处理（可选：retry_more / revise_partial / replan_full / stop）",
        })
    else:
        writer({"stage": "gpt_refine", "summary": "人工选择终止交付"})
    return {"force_stop": True}


def route_after_exhausted(state: CollaborationState) -> str:
    """超限中断后的去向：人工追加预算时按最近一次归因决定重试起点。

    这里刻意不再固定回到 ``gpt_refine``。复核是"看状态"的节点，预算耗尽恰恰
    说明"再复核一遍"已经没有新信息可看——同一份产物、同一份报错，只会得出
    同一条结论，这就是空转。所以按最近一次归因换起点：

    * ``PLAN_DEFECT`` / ``route_to == GEMINI``：问题在方案层，重跑执行必然
      还是同一个结果，直接回 ``gemini_plan`` 改方案；
    * ``route_to == HUMAN``：缺关键前提，连方案都无从判断，交给人工挂起节点
      比让模型重跑一轮更诚实；
    * 其余（``EXECUTION_ERROR`` / 无归因 / 旧式输出）：问题在实现层，回
      ``deepseek_execute`` 从执行重来（也要重新产出产物，而不只是重判一次）。

    返回值是四个出口名（``stop`` / ``replan`` / ``human`` / ``execute``），
    由 ``build_graph`` 映射到具体节点。
    """
    if state.get("force_stop"):
        return "stop"

    # 人工在这个断点明确要求"改计划"时，必须尊重人工，不能被下面的归因分支
    # 覆盖成"从执行重来"——那等于把人的指令翻译成"再试一次同样的方案"。
    action = str(state.get("human_action") or "").strip().lower()
    if action in ("revise_partial", "replan_full", "replan"):
        return "replan"

    attribution = _resolve_attribution(
        state.get("revised_plan"), _get_current_errors(state)
    )
    if attribution is None:
        # 旧式输出：没有归因信息可用，只能从执行重来（回 gpt_refine 会空转）。
        return "execute"
    if attribution["route_to"] == "HUMAN":
        return "human"
    if attribution["route_to"] == "GEMINI" or attribution["error_type"] == "PLAN_DEFECT":
        return "replan"
    return "execute"


# 人工挂起节点恢复后的三种去向。
ESCALATION_ACTIONS = ("replan", "retry", "stop")


def _normalize_escalation(raw, revised) -> str:
    """把人工挂起后的恢复载荷归一为 replan / retry / stop。

    ``raw`` 可能是 ``{"action": "replan"}``、裸字符串或未知词。未知词一律回退到
    ``replan``：这是"模型说信息不足"的场景，默认把问题交回规划层重新审视，
    比默认继续 retry（在缺前提的情况下必然再失败）或默认 stop（直接放弃）更稳妥。
    """
    candidate = raw
    if isinstance(raw, dict):
        candidate = raw.get("action") or raw.get("decision") or ""
    text = str(candidate or "").strip().lower()
    if text in ESCALATION_ACTIONS:
        return text
    for alias, action in (
        ("approved", "replan"),
        ("approve", "replan"),
        ("true", "replan"),
        ("yes", "replan"),
        ("rejected", "stop"),
        ("false", "stop"),
        ("no", "stop"),
    ):
        if text == alias:
            return action
    return "replan"


def make_human_escalation_node(max_total_rounds: int = 12):
    """归因为"输入缺前提"时的挂起点：把问题原样抛给人工，而不是自己猜。

    这个节点与 ``retry_exhausted_interrupt`` 的区别在语义：后者是"预算烧光了，
    要不要加钱"，前者是"这条路缺一个我拿不到的前提，要不要换个方向"。
    两者都用 interrupt，但恢复动作不同——这里允许 replan（换方案再试）、
    retry（人工补信息后按原方案继续）、stop（终止）。
    """

    def human_escalation(state: CollaborationState) -> dict:
        writer = _safe_stream_writer()
        revised = state.get("revised_plan")
        reason = str(getattr(revised, "reason", "") or "").strip()
        actionable = str(getattr(revised, "actionable_feedback", "") or "").strip()
        plan = state.get("plan")

        writer({"stage": "human_escalation", "summary": "判定为缺少关键前提，交还人工处理..."})

        decision = interrupt({
            "stage": "human_escalation",
            "question": (
                "复核判定当前输入缺少继续推进所需的关键前提，请补充信息或选择处理方式"
                "（replan 换方向重规划 / retry 补充后按原方案继续 / stop 终止）："
            ),
            "reason": reason or "未给出具体原因",
            "actionable_feedback": actionable,
            "error_type": str(getattr(revised, "error_type", "") or "AMBIGUOUS_INPUT"),
            "plan": plan.model_dump() if plan is not None else None,
            "iterations": state.get("iterations", 0),
            "review_rounds": state.get("review_rounds", 0),
        })

        action = _normalize_escalation(decision, revised)
        comment = ""
        if isinstance(decision, dict):
            comment = str(decision.get("comment") or decision.get("notes") or "")

        writer({"stage": "human_escalation", "summary": f"人工选择 {action}"})
        out: dict = {"escalation_action": action, "human_comment": comment}
        if action == "stop":
            out["force_stop"] = True
        elif action == "replan":
            # 人工没要求推翻方向时走局部修订；显式要求 full 时才整体重构。
            requested_mode = ""
            if isinstance(decision, dict):
                requested_mode = str(decision.get("plan_mode") or "").lower()
            out["plan_mode"] = "full" if requested_mode == "full" else "partial"
            out["plan_origin"] = "user_revise"
        else:  # retry：按原方案继续，从执行开始（方案没变，不必再规划与审核）
            out["plan_origin"] = "user_revise"
            out["human_action"] = "approve"
            out["human_approved"] = True
        return out

    return human_escalation


def route_after_escalation(state: CollaborationState) -> str:
    """人工挂起后的路由；`force_stop` 优先于任何动作。"""
    if state.get("force_stop"):
        return "stop"
    return "replan" if state.get("escalation_action") == "replan" else "retry"


def route_after_plan(state: CollaborationState) -> str:
    """规划后的去向：人工要求重构走审核+审批，归因自动修订直接进执行。

    归因打回是"系统发现问题、自动返工"的闭环，不该每轮都停下来打断人；
    而人工参与过的计划仍要完整走一遍审核与审批，保持人对方向的最终控制权。
    """
    return "execute" if state.get("plan_origin") == "attribution" else "review"


class UnconfiguredModel:
    """缺密钥/配置时顶替真实模型的占位对象。

    这样图仍然可以装配并编译（健康检查、断点查询等功能照常可用），
    只有真正调用模型时才会拿到一条指向配置问题的明确报错，
    而不是在启动阶段因为 ``None.with_structured_output`` 直接崩掉。
    """

    def __init__(self, role: str, reason: str):
        self.role = role
        self.reason = reason

    def with_structured_output(self, schema, **_kwargs):
        def _raise(*_args, **_kw):
            raise RuntimeError(
                f"模型未配置（{self.role}）：{self.reason}。"
                f"请设置对应的 API 密钥环境变量后重启服务。"
            )

        class _Runner:
            invoke = staticmethod(_raise)
            ainvoke = staticmethod(_raise)

        return _Runner()


def build_graph(
    gemini,
    gpt,
    deepseek,
    checkpointer=None,
    cfg: dict | None = None,
    sandbox: Sandbox | None = None,
):
    """装配图。

    传入 checkpointer 时直接返回已编译图；不传则返回未编译的 StateGraph，
    由调用方（如 FastAPI lifespan 拿到 AsyncSaver 后）自行 ``.compile()``。

    ``sandbox`` 非空时，执行与修复节点的产物会被真实跑一遍 pytest，
    测试结果回填到 ``ExecutionReport`` / ``FixReport``。留空则保持
    "模型自报"的老行为，便于单测与无执行环境的部署。
    """
    cfg = cfg or load_config()
    prompts = cfg.get("prompts", {})
    workflow_cfg = cfg.get("workflow", {})
    max_plan_iterations = workflow_cfg.get("max_plan_iterations", 4)
    max_iterations = workflow_cfg.get("max_iterations", 3)
    # 连续被判"执行层问题"多少次后强制升级到重规划。设为 0 关闭该升级。
    # 取 3 = 允许两轮实现层返工（正常的两步修复不该被打断），第三轮仍失败才升级。
    max_local_retries = workflow_cfg.get("max_local_retries", 3)
    # 复核总轮次硬上限，兜住所有分流叠加后的最长路径（设为 0 表示不限）。
    max_total_rounds = workflow_cfg.get("max_total_rounds", 12)
    # 打回重做时注入的失败摘要长度，防止历史报错把提示词撑爆。
    max_feedback_chars = workflow_cfg.get("max_feedback_chars", 1200)
    # 首轮需求摘要的长度上限；摘要要随三处提示词下发，太长会让提示词线性膨胀。
    max_requirement_chars = workflow_cfg.get("max_requirement_chars", 4000)

    g = StateGraph(CollaborationState)

    g.add_node(
        "gemini_plan",
        make_gemini_plan_node(
            gemini, prompts.get("gemini_plan"), max_feedback_chars, max_requirement_chars
        ),
    )
    g.add_node("gpt_review", make_gpt_review_node(gpt, prompts.get("gpt_review")))
    g.add_node("human_approval", human_approval_node)
    g.add_node(
        "deepseek_execute",
        make_deepseek_execute_node(deepseek, prompts.get("deepseek_execute"), sandbox=sandbox),
    )
    g.add_node(
        "gpt_refine",
        make_gpt_refine_node(gpt, prompts.get("gpt_refine"), max_feedback_chars),
    )
    g.add_node(
        "deepseek_fix",
        make_deepseek_fix_node(deepseek, prompts.get("deepseek_fix"), sandbox=sandbox),
    )
    g.add_node("retry_exhausted_interrupt", retry_exhausted_interrupt_node)
    g.add_node("human_escalation", make_human_escalation_node(max_total_rounds))
    # 规划预算耗尽时的人工决策点（与修复预算耗尽分开，避免两种预算混为一谈）。
    g.add_node("plan_budget_interrupt", make_plan_budget_interrupt_node())

    g.add_edge(START, "gemini_plan")

    # 规划后按来源分流：人工参与过的计划仍要审核+审批；归因自动修订直接进执行。
    g.add_conditional_edges(
        "gemini_plan",
        route_after_plan,
        {
            "review": "gpt_review",
            "execute": "deepseek_execute",
        },
    )
    g.add_edge("gpt_review", "human_approval")

    g.add_conditional_edges(
        "human_approval",
        make_route_after_approval(max_plan_iterations),
        {
            "execute": "deepseek_execute",
            "revise_partial": "gemini_plan",
            "replan_full": "gemini_plan",
            # 预算耗尽时不再静默放行，改为把选择权交还人工。
            "plan_exhausted": "plan_budget_interrupt",
        },
    )

    g.add_conditional_edges(
        "plan_budget_interrupt",
        route_after_plan_budget,
        {
            "execute": "deepseek_execute",
            "replan": "gemini_plan",
            "stop": END,
        },
    )

    g.add_edge("deepseek_execute", "gpt_refine")

    g.add_conditional_edges(
        "gpt_refine",
        make_route_after_refine(
            max_iterations, max_local_retries, max_total_rounds, max_plan_iterations
        ),
        {
            "done": END,
            "fix": "deepseek_fix",
            "replan": "gemini_plan",
            "human": "human_escalation",
            "exhausted": "retry_exhausted_interrupt",
        },
    )
    g.add_edge("deepseek_fix", "gpt_refine")

    g.add_conditional_edges(
        "human_escalation",
        route_after_escalation,
        {
            "replan": "gemini_plan",
            "retry": "deepseek_execute",
            "stop": END,
        },
    )

    # 超限中断后的去向由最近一次归因决定，不再固定回 gpt_refine（见 route_after_exhausted）。
    g.add_conditional_edges(
        "retry_exhausted_interrupt",
        route_after_exhausted,
        {
            "stop": END,
            "replan": "gemini_plan",
            "human": "human_escalation",
            "execute": "deepseek_execute",
        },
    )

    return g.compile(checkpointer=checkpointer) if checkpointer is not None else g
