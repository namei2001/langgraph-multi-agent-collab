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
import unicodedata
from pathlib import Path
from urllib.parse import urlparse
from typing import Annotated, Any, Literal, NamedTuple, Optional, Sequence, TypedDict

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
from preflight import BLOCKING_CODES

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
    # ---- 全局复核轮次的追加额度（新增）----
    # ``max_total_rounds`` 是防死循环的最后一道硬上限，但人工在断点加了预算之后
    # 旧上限会立刻把流程再拦回同一个断点：改成"只增不减"的追加额度，
    # 路由判定用 ``max_total_rounds + extra_total_rounds`` 作为实际上限。
    # 由重规划/返工类决策写入（replan / revise_partial / replan_full / retry_more）。
    extra_total_rounds: int
    # ---- 审批阶段标记（新增）----
    # "当前这一版计划处于哪个审批阶段"，取值 pending / approved / revision_requested。
    #
    # 为什么需要它：``review`` 是 GPT 在 gpt_review 那一刻给出的**历史判决**，
    # 一旦人工放行，``review.approved`` 仍是 False（那确实是 GPT 当时的意见），
    # 于是快照里同时出现 human_approved=True 与 review.approved=False，两个字段
    # 各自为真、放在一起却互相打脸，读状态的人无法判断"这版计划到底批了没"。
    # 这里不改写 ``review``（改写等于篡改审核证据），而是新增一个描述**当前阶段**
    # 的字段，让"历史判决"与"当前阶段"各说各的事。
    approval_state: str
    # 本轮已执行的"图内自动收敛"次数。由 ``auto_converge_node`` 自增，
    # 由 ``route_after_review`` 读取，用来把自动收敛限制在配置的轮数内。
    auto_converge: int
    # 送去自动收敛的那一版计划的内容指纹（见 ``_plan_signature``）。
    # 审核后拿它和当前计划比一次：一致说明规划层没实质改动，再收敛只是原地重审。
    auto_converge_signature: str
    # ---- 活动门禁（新增）----
    # 人工在审批/中断断点写下并被放行的约束，一旦生效就**跨版保留**在这里。
    #
    # 为什么不复用 ``human_comment``：那个字段是"这一轮的审批备注"，归因修订
    # 必须清空它（陈旧备注会干扰下一版计划的措辞）。但人工写下的约束往往
    # 跨多版都成立（实测里 6 条收紧意见被一次清空后再没出现在任何提示词里）。
    # 两个需求互相冲突，所以拆成两个字段：``human_comment`` 仍按轮清空，
    # ``active_gates`` 只增不减，归因重规划时显式回显，不静默清空。
    active_gates: str
    # ---- 门禁条目级操作的回显（新增，均有缺省语义）----
    # 审批载荷可以按条目撤销/追加门禁（``gate_action``），也可以整体确认清空。
    # 这些字段只描述"上一次门禁操作做了什么"，供控制面与人工核对；不参与路由。
    # 单独留字段而不只写进 ``active_gates``：撤销失败时那张"现存清单"必须能被
    # 看到，否则调用方只能自己从整块文本里反推，反推错了就成了静默撤销失败。
    gate_action: str
    gate_added: list[str]
    removed_gates: list[str]
    unmatched_gates: list[str]
    remaining_gates: list[str]
    gate_cleared: bool
    gate_miss: bool
    gate_feedback: str
    # ---- 落盘前结构预检的结论码（新增）----
    # 取 ``preflight`` 模块的 ``CODE_*``；空串表示本轮没被预检拦下。
    preflight_code: str
    # 连续被**同一个**结构错误码拦下的轮次。同一错误码连续多轮没新产出时，
    # 再送回修复节点也只是原地重写同样的目录结构——那属于结构缺陷，不是
    # 代码缺陷，模型的 ``gpt_refine`` 修不了，必须尽早交人工。
    preflight_stall: int
    # ---- 跨错误码的全局防空转（新增）----
    # 连续多少轮结构预检失败（**不分错误码**）。``preflight_stall`` 只数"同一个码
    # 连了几轮"，而实测里最常见的空转是**换个码原地转**：``flat_package`` →
    # ``missing_module`` → ``flat_package``，每轮换一个码，按码计数每次都归零，
    # 于是永远够不到阈值。这里另外记一条不分码的连续计数。
    preflight_fail_streak: int
    # 上一轮阻断时的**错误码集合**与**产出文件集合**，作为本轮的比对基线。
    # 两个集合逐轮递进更新（不是和首轮比）：只要码集合在缩小、或文件集合在变，
    # 就说明模型确实在改东西，不该判成空转。
    last_preflight_codes: list[str]
    last_artifact_files: list[str]
    # 全局兜底触发时写给人工的完整说明（含错误码集合、未变化的文件集合、活动门禁
    # 原文与建议方向）。早退分支不再有模型输出，人只能靠这段文字接手，所以整段
    # 落状态而不是只留一句原因码。
    global_stall_reason: str
    # 控制面 ``/stop`` 写入的终止原因，仅用于回显与审计，不参与任何路由判断。
    stop_reason: str


# ---------------------------------------------------------------- 活动门禁

# 人工写下的约束在这里逐行累积。用换行分行的纯文本而不是列表，是为了让它
# 直接进提示词，不必再做序列化；追加时保持原顺序，读起来就是一份时间线。
#
# 但纯文本只在**读**的时候方便。一旦要在多版之间做条目级撤销（"撤掉包层级那条，
# 其它保留"），纯文本就没有可寻址的标识：按行号撤销，上一版多追加一行就全错位；
# 按整行比对撤销，措辞改一个字就撤不掉。所以这里给每条门禁一个**可选**稳定键，
# 写在行首 ``[gate:<id>]``；键可以对齐 A 侧 ``tests/test_gates.py`` 里 ``gate2.1``
# / ``gate3.4`` 这类既有验收编号。不带键的老数据原样保留，走归一化文本匹配与
# "唯一子串"回退。
_GATE_PREFIX = "- "

# 行首稳定键。键字符集刻意收窄到 ASCII 字母数字与 ``-_.:/@``：正文里的方括号
# （例如"``[必填]`` 字段"）不该被误认成键。
_GATE_KEY_RE = re.compile(
    r"^\[\s*(?:gate\s*[:：/]?\s*)?([A-Za-z0-9][A-Za-z0-9._:/@-]*)\s*\]",
    re.IGNORECASE,
)

# 不带方括号的显式键写法：``gate:xxx`` / ``gate/xxx``（键后面可以继续跟正文）。
# 只认带 ``gate`` 前缀的裸写法，否则一条恰好只有一个英文单词的门禁会被误当成键。
_GATE_BARE_KEY_RE = re.compile(
    r"^gate\s*[:：/]\s*([A-Za-z0-9][A-Za-z0-9._:/@-]*)(?:\s+(.*))?$",
    re.IGNORECASE,
)

# 行首序号：``1.`` / ``1)`` / ``1、`` / ``(1)`` / ``（1）``
_GATE_ENUM_RE = re.compile(r"^[\(（]?\d{1,2}[\.\)、）]\s*")

# 全角标点统一成半角再比对：同一个意思不该因为用了"。"还是"."被判成两条。
_GATE_PUNCT = str.maketrans({
    "，": ",", "。": ".", "；": ";", "：": ":", "！": "!", "？": "?",
    "（": "(", "）": ")", "、": ",", "／": "/", "\u3000": " ",
})

# 只剥与语义无关的引导词。``必须`` / ``不得`` 这类**承载约束方向**的词绝不能剥：
# 剥了会把"必须支持 3.13"与"不得支持 3.13"归一成同一条，那比匹配失败更危险。
_GATE_LEADINS = ("注意", "另外", "补充", "再者", "加一条", "再加一条")

_GATE_BULLETS = ("-", "*", "·", "•")


class GateEntry(NamedTuple):
    """一条活动门禁。

    ``key`` 是**原文写法**的稳定键（空串表示没有键、只能按文本匹配）；
    ``body`` 是去掉列表前缀与稳定键之后的正文，渲染回文本时原样使用。

    键刻意保留原样而不在这里归一：归一后的形式用于**匹配**，写回时若拿归一值
    渲染，人写的 ``gate2.1`` 会变成 ``gate2-1``——那就是在改写人工的文本。
    """

    key: str
    body: str


def _gate_key_id(entry: GateEntry) -> str:
    """匹配用的键身份（归一化）；没有键时返回空串。"""
    return _normalize_gate_key(entry.key) if entry.key else ""


def _strip_gate_bullet(text: str) -> str:
    """去掉行首的列表符号与空白，保留正文。"""
    out = str(text or "").strip()
    while out[:1] and out[0] in _GATE_BULLETS:
        out = out[1:].lstrip()
    return out


def _normalize_gate_key(value: str) -> str:
    """稳定键归一：大小写与 ``_``/``.``/``:``/``/``/空格一律折成 ``-``。

    这样 A 侧写 ``gate2.1``、测试函数名写 ``gate2_1``、人工写 ``gate2-1`` 指向
    同一条门禁，不必要求三处写法逐字一致。
    """
    text = _strip_gate_bullet(str(value or "")).strip("[]").strip()
    text = unicodedata.normalize("NFKC", text).lower().replace("_", "-").replace(".", "-")
    text = text.replace(" ", "-").replace(":", "-").replace("/", "-")
    return re.sub(r"-{2,}", "-", text).strip("-")


def _parse_gate_line(line: str) -> GateEntry:
    """把一行门禁解析成 (稳定键, 正文)；两者都空表示这一行没有内容。"""
    text = _strip_gate_bullet(line)
    match = _GATE_KEY_RE.match(text)
    if match:
        return GateEntry(match.group(1), text[match.end():].strip())
    match = _GATE_BARE_KEY_RE.match(text)
    if match:
        return GateEntry(match.group(1), (match.group(2) or "").strip())
    return GateEntry("", text)


def _normalize_gate_text(value: str) -> str:
    """门禁正文归一，供"措辞微调后仍能匹配"使用。

    只做不改变语义的归一：去列表前缀、去序号、全角转半角、去全部空白、去末尾
    标点、去无信息的引导词。不做同义词替换——无法验证的等价关系一律不猜。
    """
    text = _strip_gate_bullet(value)
    match = _GATE_KEY_RE.match(text)
    if match:
        text = text[match.end():]
    # NFKC 把全角数字/字母/标点折成半角（"３.13" 与 "3.13" 归一后才相等）；
    # 下面的 _GATE_PUNCT 再补 NFKC 不处理的几个中文标点。
    text = unicodedata.normalize("NFKC", text)
    text = _GATE_ENUM_RE.sub("", text.strip()).strip()
    text = text.translate(_GATE_PUNCT)
    text = re.sub(r"\s+", "", text)
    text = text.strip(",;:.")
    for lead in _GATE_LEADINS:
        if text.startswith(lead):
            text = text[len(lead):].lstrip(":,;")
            break
    return text.lower()


def _gate_identity(entry: GateEntry) -> str:
    """去重身份：有键按归一化键，没键按归一化正文。"""
    key_id = _gate_key_id(entry)
    if key_id:
        return f"key:{key_id}"
    return f"text:{_normalize_gate_text(entry.body)}"


def _render_gate(entry: GateEntry) -> str:
    """把一条门禁渲染回文本行（键保留人工的原写法）。"""
    body = entry.body.strip()
    if entry.key:
        return f"{_GATE_PREFIX}[gate:{entry.key}] {body}".rstrip()
    return f"{_GATE_PREFIX}{body}" if body else ""


def _parse_active_gates(text: str) -> list[GateEntry]:
    """解析整块门禁文本，按身份去重并保持原顺序（读起来就是一份时间线）。"""
    entries: list[GateEntry] = []
    seen: set[str] = set()
    for raw in str(text or "").splitlines():
        entry = _parse_gate_line(raw)
        if not entry.key and not entry.body:
            continue
        ident = _gate_identity(entry)
        if ident in seen:
            continue
        seen.add(ident)
        entries.append(entry)
    return entries


def _format_active_gates(entries: Sequence[GateEntry]) -> str:
    """把门禁条目渲染回整块文本，跳过空行。"""
    return "\n".join(line for line in (_render_gate(entry) for entry in entries) if line)


def _merge_active_gates(existing: str, incoming: str) -> str:
    """把新写的约束并入活动门禁，**只增不减**。

    去重按身份：同一句约束被人工重复写两次时，第二次不再占一行（提示词里重复
    的约束会稀释真正新增的那条）。
    """
    entries = _parse_active_gates(existing)
    seen = {_gate_identity(entry) for entry in entries}
    for raw in str(incoming or "").splitlines():
        entry = _parse_gate_line(raw)
        if not entry.key and not entry.body:
            continue
        ident = _gate_identity(entry)
        if ident in seen:
            continue
        seen.add(ident)
        entries.append(entry)
    return _format_active_gates(entries)


def _match_gate_indices(entries: Sequence[GateEntry], target: str) -> list[int]:
    """在现有门禁里定位一个撤销目标，返回命中下标（空表示没命中）。

    三级顺序，逐级放宽但**越往下越严格**：

    1. 稳定键精确匹配：最可靠，措辞随便改都能撤掉；
    2. 归一化正文完全相等：兼容没有键的老数据；
    3. 唯一子串回退：只在目标作为子串**恰好命中一条**时生效。命中多条时不猜，
       按"未命中"处理并把现存清单交回调用方——删错了比删不掉危险得多。
    """
    probe = _parse_gate_line(target)
    probe_key = _gate_key_id(probe)
    if probe_key:
        hits = [
            i for i, entry in enumerate(entries)
            if _gate_key_id(entry) == probe_key
        ]
        if hits:
            return hits
    wanted = _normalize_gate_text(probe.body or target)
    if not wanted:
        return []
    hits = [
        i for i, entry in enumerate(entries)
        if _normalize_gate_text(entry.body) == wanted
    ]
    if hits:
        return hits
    if len(wanted) < 4:
        return []
    hits = [
        i for i, entry in enumerate(entries)
        if wanted in _normalize_gate_text(entry.body)
    ]
    return hits if len(hits) == 1 else []


GATE_ACTIONS: tuple[str, ...] = ("add", "remove", "clear")


def _normalize_gate_action(raw) -> str:
    """门禁动作归一；缺省与未知值一律按 ``add``，绝不默认清空。"""
    text = str(raw or "").strip().lower()
    return text if text in GATE_ACTIONS else "add"


def _gate_payload(decision) -> dict:
    """从审批/升级载荷里取出与门禁有关的字段（缺失时给保守默认值）。"""
    if not isinstance(decision, dict):
        return {
            "gate_action": "add",
            "new_gates": "",
            "remove_gates": "",
            "confirm_clear": False,
        }

    def _lines(value) -> str:
        if value is None:
            return ""
        if isinstance(value, (list, tuple)):
            return "\n".join(str(item) for item in value if str(item).strip())
        return str(value)

    return {
        "gate_action": str(decision.get("gate_action") or "add").strip(),
        "new_gates": _lines(decision.get("new_gates")),
        "remove_gates": _lines(decision.get("remove_gates")),
        "confirm_clear": bool(decision.get("confirm_clear")),
    }


def _gate_state_fields(result: dict) -> dict:
    """把门禁操作结果铺成状态增量（字段名与 ``CollaborationState`` 一致）。"""
    return {
        "gate_action": result["gate_action"],
        "gate_added": result["gate_added"],
        "removed_gates": result["removed_gates"],
        "unmatched_gates": result["unmatched_gates"],
        "remaining_gates": result["remaining_gates"],
        "gate_cleared": result["gate_cleared"],
        "gate_miss": result["gate_miss"],
        "gate_feedback": result["gate_feedback"],
    }


def _gate_input_lines(value) -> list[str]:
    """门禁输入统一成"逐行文本"：既接受换行字符串，也接受列表。"""
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [line.strip() for line in str(value).splitlines() if line.strip()]


def apply_gate_changes(
    existing: str,
    *,
    gate_action: str = "add",
    new_gates: str = "",
    remove_gates: str = "",
    confirm_clear: bool = False,
    promote: str = "",
) -> dict:
    """按 ``gate_action`` 改活动门禁，并把"撤掉了什么、没撤掉什么"如实回显。

    ``promote`` 是"放行时人工写下的约束"：approve 把它升级成跨版硬约束，改计划
    时它只是本轮指令。是否传入由调用方按动作决定，这里只负责并入。

    三条硬约束：

    - ``add`` 只增不减，永远不清空（默认动作）；
    - ``clear`` 必须 ``confirm_clear=True`` 才生效，否则原样保留并说明原因；
    - ``remove`` 有未命中项时**不静默**：既不改动没命中的部分，也把未命中目标与
      当前生效清单一起回显，避免调用方以为"全撤掉了"。
    """
    action = _normalize_gate_action(gate_action)
    # 列表输入必须先摊成逐行文本：``str(["a"])`` 会得到带方括号和引号的 repr，
    # 那样目标永远匹配不上，撤销就会静默变成"全部未命中"。
    new_gates = "\n".join(_gate_input_lines(new_gates))
    remove_gates = "\n".join(_gate_input_lines(remove_gates))
    entries = _parse_active_gates(existing)
    removed: list[GateEntry] = []
    unmatched: list[str] = []
    notes: list[str] = []

    requested_action = str(gate_action or "").strip().lower()
    if requested_action and requested_action not in GATE_ACTIONS:
        notes.append(f"未知的 gate_action={requested_action!r}，已按 add（只增不减）处理")

    cleared = False
    if action == "clear":
        if not confirm_clear:
            notes.append(
                "gate_action=clear 需要同时给出 confirm_clear=true 才生效；"
                "本次未清空任何门禁"
            )
        elif not entries:
            notes.append("gate_action=clear：当前没有活动门禁，无需清空")
        else:
            removed = list(entries)
            entries = []
            cleared = True
            notes.append(f"已按确认清空 {len(removed)} 条活动门禁")
    elif action == "remove":
        targets = [line for line in remove_gates.splitlines() if line.strip()]
        if not targets:
            notes.append("gate_action=remove 但没有给出 remove_gates；门禁保持不变")
        drop: set[int] = set()
        for target in targets:
            hits = _match_gate_indices(entries, target)
            if not hits:
                unmatched.append(target.strip())
                continue
            drop.update(hits)
        if drop:
            removed = [entry for index, entry in enumerate(entries) if index in drop]
            entries = [entry for index, entry in enumerate(entries) if index not in drop]

    additions = [chunk for chunk in (new_gates, promote) if str(chunk or "").strip()]
    added: list[GateEntry] = []
    if additions:
        before = {_gate_identity(entry) for entry in entries}
        merged = _merge_active_gates(_format_active_gates(entries), "\n".join(additions))
        entries = _parse_active_gates(merged)
        added = [entry for entry in entries if _gate_identity(entry) not in before]

    lines: list[str] = []
    if added:
        lines.append("新增门禁：" + "；".join(_render_gate(entry) for entry in added))
    if removed:
        lines.append("已撤销门禁：" + "；".join(_render_gate(entry) for entry in removed))
    if unmatched:
        lines.append("以下撤销目标未命中任何现有门禁（未做任何删除）：" + "；".join(unmatched))
    if unmatched or notes:
        remaining = _format_active_gates(entries)
        lines.append(
            f"当前仍然生效的门禁（{len(entries)} 条）：\n{remaining}"
            if remaining
            else "当前没有活动门禁"
        )
    lines.extend(notes)
    if not lines:
        # 什么都没动就不写叙事：这句话会跟着状态走进每一轮提示词与每个响应，
        # 变成一句永远重复又永远正确的噪声。
        return {
            "active_gates": _format_active_gates(entries),
            "gate_action": action,
            "gate_added": [],
            "removed_gates": [],
            "unmatched_gates": [],
            "remaining_gates": [],
            "gate_cleared": False,
            "gate_miss": False,
            "gate_feedback": "",
            "gate_touched": False,
        }

    return {
        "active_gates": _format_active_gates(entries),
        "gate_action": action,
        "gate_added": [_render_gate(entry) for entry in added],
        "removed_gates": [_render_gate(entry) for entry in removed],
        "unmatched_gates": list(unmatched),
        "remaining_gates": [_render_gate(entry) for entry in entries],
        "gate_cleared": cleared,
        "gate_miss": bool(unmatched),
        "gate_feedback": "\n".join(lines),
        "gate_touched": bool(additions) or action != "add" or bool(unmatched),
    }


def _gates_note(state: CollaborationState) -> str:
    """把活动门禁渲染成提示词片段；没有门禁时返回空串。"""
    gates = str(state.get("active_gates") or "").strip()
    if not gates:
        return ""
    return (
        "\n\n【活动门禁（人工已批准并持续生效，必须全部满足）】\n"
        f"{gates}\n"
        "这些约束来自此前的人工审批，跨版本保留；修改方案时不得违反或遗漏，"
        "如与本次修订要求冲突，必须在 revision_notes 里明确指出冲突点。"
    )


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


# 单次 HTTP 请求的超时与重试预算。
#
# 为什么必须显式给：三个客户端库在未传参时的默认值不是"短超时"，而是把
# 超时交给底层 OpenAI SDK —— 实测 ``openai.DEFAULT_TIMEOUT`` 的 read 是
# 600 秒、``DEFAULT_MAX_RETRIES`` 是 2，也就是一次卡住的读最长可以挂
# 30 分钟才抛错。这直接解释了现象：上游一次不返回，调用方（插件的 HTTP
# 请求）先放弃并报 "fetch failed"，而服务端那个节点还挂在原地，线程就停在
# 节点边界上，既没产出也没报错。
#
# 取值依据：正常一轮规划/审核实测在十几秒到一两分钟内返回，120 秒足够容纳
# 长正文输出；重试只要 1 次，避免"已超时"的请求再叠乘出数分钟阻塞。
# 两者都可在 config.yaml 的 ``models.<role>`` 下用 ``request_timeout`` /
# ``max_retries`` 覆盖（例如某角色确需更长输出时单独放宽）。
DEFAULT_REQUEST_TIMEOUT = 120.0
DEFAULT_MAX_RETRIES = 1


def _transport_kwargs(conf: dict) -> dict:
    """超时/重试参数，按 ``request_timeout`` → ``timeout`` 的顺序取值。

    ``request_timeout`` 是 langchain 三个客户端共同认识的字段名，所以统一
    用它；``timeout`` 作为别名只为照顾直觉写法。非法值（非数字、<=0）直接
    忽略并回落默认值，不因为配置写错就把超时变成"无限"。
    """
    kwargs: dict = {}
    raw_timeout = conf.get("request_timeout", conf.get("timeout", None))
    if raw_timeout is not None:
        try:
            value = float(raw_timeout)
        except (TypeError, ValueError):
            value = 0.0
        if value > 0:
            kwargs["request_timeout"] = value
    if "request_timeout" not in kwargs:
        kwargs["request_timeout"] = DEFAULT_REQUEST_TIMEOUT

    raw_retries = conf.get("max_retries", None)
    retries = None
    if raw_retries is not None:
        try:
            candidate = int(raw_retries)
        except (TypeError, ValueError):
            candidate = -1
        if candidate >= 0:
            retries = candidate
    kwargs["max_retries"] = DEFAULT_MAX_RETRIES if retries is None else retries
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
    transport = _transport_kwargs(conf)
    # ChatGoogleGenerativeAI 的字段名是 ``timeout``（不是 ``request_timeout``），
    # 与下面两个 OpenAI 兼容客户端不同，所以这里做一次改名。
    return ChatGoogleGenerativeAI(
        **kwargs,
        google_api_key=_api_key(role, conf),
        timeout=transport["request_timeout"],
        max_retries=transport["max_retries"],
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
        **_transport_kwargs(conf),
    )


def _make_deepseek(role: str, conf: dict):
    kwargs = _common_kwargs(role, conf)
    extra = _extra_body(conf)
    return ChatDeepSeek(
        **kwargs,
        api_key=_api_key(role, conf),
        **({"api_base": conf["base_url"]} if conf.get("base_url") else {}),
        **({"extra_body": extra} if extra else {}),
        **_transport_kwargs(conf),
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
    model = builder(role, conf)
    _stamp_attribution(model, role, conf)
    return model


def _stamp_attribution(model, role: str, conf: dict) -> None:
    """把"这次调用究竟发往哪里"记在模型实例上。

    为什么绑实例而不是维护一张模块级 role→host 表：同一角色可以被重建成不同
    实例（换 provider、并行实例、回退重建），表里的 host 无法证明它属于本次真正
    执行的那个实例；而用量采集点在 ``invoke_structured`` 里只能拿到 ``model``
    对象本身。所以归属必须跟着实例走。

    取不到 host 时留空（而不是猜一个）：采集点据此判为"归属不明"并放弃上报，
    宁可不记，也不能把非 ModelGo 的调用按 ModelGo 的价目表报价。
    """
    host = ""
    base_url = conf.get("base_url")
    if isinstance(base_url, str) and base_url:
        try:
            host = urlparse(base_url).hostname or ""
        except ValueError:
            host = ""
    try:
        setattr(model, "_dslg_role", role)
        setattr(model, "_dslg_host", host)
        setattr(model, "_dslg_model", str(conf.get("name") or ""))
    except (AttributeError, TypeError):
        # 少数客户端用 __slots__ 拒绝挂属性。此时不冒险绕过（比如塞进
        # model_kwargs 会改变请求体），只是不上报——静默降级优先于改坏请求。
        pass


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


def _repair_attempts_of(prompt_cfg: dict | None) -> int:
    """读节点的 ``repair_attempts``（格式重问次数），缺省 0 表示不重问。

    放在 prompt_cfg 里而不是 workflow 块：它只影响"这个节点的输出格式要不要再要
    一次"，跟全局轮次预算无关，混进 workflow 会让人误以为它会改流程走向。
    """
    if not isinstance(prompt_cfg, dict):
        return 0
    raw = prompt_cfg.get("repair_attempts", 0)
    if isinstance(raw, bool) or not isinstance(raw, int):
        return 0
    return max(0, raw)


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


# ----------------------------------------------------------- 预算与重置口径
#
# 规划预算、总轮次预算、结构预检计数三者在多个路由与节点里各算一遍，口径一旦
# 分叉就会出现"同一份状态在两个地方判出不同结论"。这里收成三个 helper，
# 所有调用点统一走它们。


def _plan_budget_remaining(state: CollaborationState, max_plan_iterations: int) -> bool:
    """规划预算是否还有余额（``max_plan_iterations <= 0`` 表示不限）。

    上限 = ``max_plan_iterations`` + ``extra_plan_budget``（人工在断点追加的额度）。
    ``plan_iterations`` 缺失时按 0 次算：状态里没有记录就等于还没规划过。
    """
    if max_plan_iterations <= 0:
        return True
    budget = max_plan_iterations + int(state.get("extra_plan_budget", 0) or 0)
    return int(state.get("plan_iterations", 0) or 0) < budget


def _total_round_budget(state: CollaborationState, max_total_rounds: int) -> int:
    """复核轮次的实际上限；返回 0 表示不限。

    = ``max_total_rounds`` + ``extra_total_rounds``。后者是人工追加的**全局**额度，
    只增不减：不加它的话，人工在超限断点里加了修复轮次也没用——总轮次闸门会
    立刻把流程再拦回同一个断点。
    """
    if max_total_rounds <= 0:
        return 0
    return max_total_rounds + int(state.get("extra_total_rounds", 0) or 0)


def _extra_total_rounds_fields(state: CollaborationState, extra: int) -> dict:
    """把全局复核轮次上限抬高 ``extra`` 轮（至少 1 轮，只增不减）。"""
    step = max(1, int(extra or 0))
    return {"extra_total_rounds": int(state.get("extra_total_rounds", 0) or 0) + step}


def _retry_more_total_fields(state: CollaborationState, max_total_rounds: int, extra: int) -> dict:
    """``retry_more`` 追加的全局额度：保证上限不低于 ``review_rounds + extra``。

    只在旧上限不够用时才写字段——够用时保持原样，避免把无关的轮次预算一起抬高。
    """
    if max_total_rounds <= 0:
        return {}
    current = int(state.get("extra_total_rounds", 0) or 0)
    rounds = int(state.get("review_rounds", 0) or 0)
    needed = rounds + max(1, int(extra or 0)) - max_total_rounds
    if needed <= current:
        return {}
    return {"extra_total_rounds": needed}


def _preflight_reset_fields() -> dict:
    """重规划/重试前把结构预检的两条计数与比对快照归零。

    不归零的话，上一版计划连续撞同一结构错误码的记录会跟着新计划继续累加，
    新方案一出就被判"原地空转"直接交人工。
    """
    return {
        "preflight_code": "",
        "preflight_stall": 0,
        "preflight_fail_streak": 0,
        "last_preflight_codes": [],
        "last_artifact_files": [],
    }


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


def _preflight_stall_update(state: CollaborationState, code: str) -> int:
    """推进"同一结构错误码连续多少轮"的计数。

    只有**同一个** ``CODE_*`` 连续出现才累加：换了一个结构错误说明模型确实
    动了产物结构（哪怕还是不对），不能算原地空转。空码（本轮通过预检）
    直接清零，避免旧的停滞记录影响下一次执行。
    """
    if not code:
        return 0
    previous_code = str(state.get("preflight_code") or "")
    previous_stall = int(state.get("preflight_stall", 0) or 0)
    if previous_code and previous_code == code and previous_stall > 0:
        return previous_stall + 1
    return 1


def _preflight_gate(state: CollaborationState, stall_limit: int) -> dict | None:
    """结构预检失败时的硬校验：把"结构缺陷"从"代码缺陷"里摘出来。

    为什么必须在这里拦：``flat`` 落盘模式下 ``plan_files`` 会把 ``pkg/mod.py``
    压平成 ``mod.py``（只保留最后一段），于是"缺 ``__init__.py``"
    或"包目录被拍平"这类问题在沙箱里表现为 ``ModuleNotFoundError`` ——
    一个**看起来像代码问题**的报错。模型会一直以为是导入写错了，改 import、
    改名字、再试一遍，``gpt_refine`` → ``deepseek_fix`` 就这么原地打转。

    预检用的是落盘前的原始路径声明，能直接指出"这是结构问题"；
    连续 ``stall_limit`` 轮被同一个错误码拦下时直接交人工——结构缺陷改不动就是改不动，
    再多烧几轮模型调用也不会自己变对。

    注意 ``package_tree`` 模式不产生 ``flat_package`` 码（见 ``preflight`` 模块
    说明）：那边按声明路径真实建目录，包内 import 本就能跑通，预检不会再拦。
    """
    code = str((state.get("sandbox_meta") or {}).get("preflight_code") or "").strip()
    if not code:
        return None
    stall = _preflight_stall_update(state, code)
    summary = str((state.get("sandbox_meta") or {}).get("preflight_summary") or "").strip()
    exhausted = stall_limit > 0 and stall >= stall_limit
    return {
        "code": code,
        "stall": stall,
        "exhausted": exhausted,
        "summary": summary or f"结构预检未通过（{code}）",
    }


# 产出文件集合的比对口径：先规范化（统一分隔符、去掉 ``./`` 前缀），再剔除
# 缓存与临时残件。为什么要剔：``.pytest_cache`` / ``__pycache__`` 由解释器
# 自己写，跟模型这轮改了什么毫无关系；把它们算进集合会让"文件集合有变化"这个
# 判据永远为真（缓存文件名带哈希），全局兜底就再也触发不了。
_CACHE_SEGMENTS = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
_CACHE_SUFFIXES = (".pyc", ".pyo")
_TEMP_PREFIXES = (".tmp", "tmp_probe", "~")


def _normalize_set(names) -> list[str]:
    """把文件名列表规范成"可稳定比对"的集合（排序后的列表）。

    只保留规范化相对路径：统一 ``\\`` 为 ``/``、去掉前导 ``./``、丢掉空段。
    缓存目录/字节码文件/临时探针残件一律排除（见 ``_CACHE_SEGMENTS``）。
    """
    out: set[str] = set()
    for raw in names or []:
        text = str(raw).replace("\\", "/").strip()
        while text.startswith("./"):
            text = text[2:]
        if not text:
            continue
        parts = [p for p in text.split("/") if p and p != "."]
        if not parts:
            continue
        if any(part in _CACHE_SEGMENTS for part in parts):
            continue
        if text.endswith(_CACHE_SUFFIXES):
            continue
        base = parts[-1]
        if base.startswith(_TEMP_PREFIXES):
            continue
        out.add("/".join(parts))
    return sorted(out)


def _normalize_codes(codes) -> list[str]:
    """把错误码集合规范成"可稳定比对"的排序列表（去重、去空、去空白）。"""
    out: set[str] = set()
    for raw in codes or []:
        text = str(raw).strip()
        if text:
            out.add(text)
    return sorted(out)


def _preflight_codes_of(state: CollaborationState) -> list[str]:
    """本轮预检报出的**全部**阻断错误码（来自 ``sandbox_meta``）。

    与 ``_preflight_gate`` 只取"主码"不同：全局防空转看的是"错误码集合有没有
    缩小"，所以要把同一轮里的所有码都收进来，而不是只看第一个。

    只收 ``BLOCKING_CODES`` 里的码：``no_python``（纯文本产物）与 ``ok`` 都不拦
    落盘，把它们算进"失败码集合"会让纯文本任务被误判成结构空转。
    """
    meta = state.get("sandbox_meta") or {}
    codes = meta.get("preflight_codes")
    raw = list(codes) if isinstance(codes, list) and codes else []
    if not raw:
        primary = str(meta.get("preflight_code") or "").strip()
        raw = [primary] if primary else []
    return _normalize_codes(code for code in raw if code in BLOCKING_CODES)


def _artifact_files_of(state: CollaborationState) -> list[str]:
    """本轮产物的规范化文件集合（剔除缓存/临时残件）。

    预检阻断时沙箱没落盘，``files`` 为空，此时改用预检自己算出的文件清单
    （``sandbox_meta.preflight_files``）；两者都没有才算"无产出"。
    """
    meta = state.get("sandbox_meta") or {}
    names = meta.get("files") or meta.get("preflight_files") or []
    return _normalize_set(names)


def _preflight_global_stall(
    state: CollaborationState, limit: int, codes: list[str], files: list[str]
) -> dict:
    """跨错误码的全局防空转判定（纯函数，不改状态）。

    双条件收敛判据，两条同时满足才触发：

    1. **错误码集合没有缩小**：``not (set(codes) < set(prev_codes))``。
       真子集意味着这轮的病种变少了，属于有效收敛，继续修有意义；
       相等或只是换了个码（互不包含）都算"没缩小"。
    2. **产出文件集合没有变化**：``files == prev_files``。
       文件变了说明模型在调整产物结构，哪怕还是错，也不该判死。

    另外要求连续失败轮数 ``>= limit``。三条都不满足就直接放行。

    为什么必须和"按码计数"并存：按码计数管的是"同一个缺陷反复撞"，
    这里管的是"换个缺陷接着撞"。实测里后者更常见，且完全瞒过按码计数。
    """
    streak = int(state.get("preflight_fail_streak", 0) or 0) + 1
    prev_codes = _normalize_codes(state.get("last_preflight_codes") or [])
    prev_files = _normalize_set(state.get("last_artifact_files") or [])
    curr_codes = _normalize_codes(codes)
    curr_files = _normalize_set(files)

    reached = limit > 0 and streak >= limit
    narrowed = set(curr_codes) < set(prev_codes) if prev_codes else False
    files_same = curr_files == prev_files
    triggered = bool(reached and not narrowed and files_same)

    return {
        "triggered": triggered,
        "streak": streak,
        "limit": limit,
        "codes": curr_codes,
        "files": curr_files,
        "narrowed": narrowed,
        "files_changed": not files_same,
    }


def _global_stall_feedback(stall: dict, gates: str) -> str:
    """把全局兜底的判定写成给人工看的说明。

    刻意逐项列出"连续轮数 / 错误码集合 / 未变化的文件集合 / 建议方向"：
    触发早退时不再有模型输出，人工就是靠这段文字接手后续工作的，信息少了
    等于把问题原样扔回去。活动门禁有就附上，让接手的人知道哪些约束不能碰。
    """
    codes = "、".join(stall["codes"]) or "（无）"
    files = "、".join(stall["files"][:8]) or "（无）"
    more = f" 等 {len(stall['files'])} 个" if len(stall["files"]) > 8 else ""
    parts = [
        f"触发全局防空转兜底：连续 {stall['streak']} 轮结构预检阻断（阈值 {stall['limit']}），"
        "且错误码集合未缩小、产出文件集合未变化——继续发模型调用只会原地重写同一批文件。",
        f"当前错误码集合：{codes}",
        f"未变化的产出文件集合：{files}{more}",
    ]
    if stall["narrowed"]:
        parts.append("（注意：本轮错误码集合其实是上一轮的真子集，已按有效收敛放行。）")
    if gates.strip():
        parts.append(
            f"既有活动门禁（{len(gates.strip().splitlines())} 条，本次保留不清理）：\n{gates.strip()}"
        )
    parts.append(
        "建议人工：核对目标仓库的真实包层级与落盘模式（flat 会压平目录，"
        "需要保留子包时切 package_tree），把目录结构与 `__init__.py` 定下来后再重新出方案。"
    )
    return "\n".join(parts)


def _preflight_feedback(gate: dict) -> str:
    """把预检结论写成给修复节点看的最小修改条件。"""
    head = (
        f"落盘前结构预检直接失败（错误码 {gate['code']}，已连续 {gate['stall']} 轮），"
        f"沙箱没有执行任何测试：{gate['summary']}"
    )
    if gate["exhausted"]:
        return (
            f"{head}\n"
            "同一结构缺陷已连续多轮无变化，继续让执行层重写不会产生新结果，"
            "需要人工确认目录结构与包层级后重新出方案。"
        )
    return (
        f"{head}\n"
        "这不是代码逻辑问题：请按预检指出的结构问题修正产物的目录层级与 "
        "`__init__.py`（把 `pkg/mod.py` 写成真实的包路径，不要依赖扁平化落盘），"
        "再提交一次让预检通过。"
    )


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
        # 落盘前结构预检的结论码（``preflight.CODE_*``）：空串表示没被预检拦下。
        # 复核节点据此判断"这轮是结构问题还是代码问题"，避免把结构缺陷
        # 反复塞回修复回环。
        "preflight_code": str(getattr(result, "preflight_code", "") or ""),
        # 本轮**全部**阻断错误码。全局防空转的"码集合有没有缩小"判据要用它，
        # 只拿主码比对会把"多码退化成单码"看成没缩小。
        "preflight_codes": list(getattr(result, "preflight_codes", []) or []),
        # 预检算出的落盘文件清单（阻断时 ``files`` 为空，这里是"本来要写什么"）。
        # 全局兜底的"产出文件集合有没有变化"判据要用它。
        "preflight_files": list(getattr(result, "preflight_files", []) or []),
        # 预检的人读结论。复核节点把它写进给执行层的反馈里，让人看到的是
        # "哪个包目录被压平了"而不是只剩一个错误码；缺失时那边会回落成
        # "结构预检未通过（code）"，信息量差很多。
        "preflight_summary": str(getattr(result, "preflight_summary", "") or ""),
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

    归一成裸名本身有歧义（两个子包里各有一个 ``test_x.py`` 会撞成一个），所以
    真正判定是否命中由 :func:`_acceptance_matches` 负责——它优先按带目录的
    相对路径后缀比，只有在需求侧本来就是裸名时才退回裸名比较。
    """
    text = str(name or "").strip().replace("\\", "/")
    # 节点 id 可能带 ``::用例名``，先切掉再取文件名
    text = text.split("::", 1)[0].strip()
    return text.rsplit("/", 1)[-1]


def _acceptance_matches(expected: str, collected: str) -> bool:
    """判断"需求声明的验收文件"是否与"本轮收集到的某个文件"是同一个。

    ``package_tree`` 落盘模式下同一个裸名可以出现在多个子包里，光比裸名会把
    ``pkg_a/test_x.py`` 收集成功误当成 ``pkg_b/test_x.py`` 也到位了。所以：

    * 需求侧带目录（``pkg_b/test_x.py``）：收集侧必须以该相对路径结尾才算命中；
    * 需求侧是裸名（``test_x.py``）：沿用历史口径，比裸名即可——需求没指明
      目录，后端无权替它挑一个子包。
    """
    want = str(expected or "").strip().replace("\\", "/").split("::", 1)[0].strip()
    got = str(collected or "").strip().replace("\\", "/").split("::", 1)[0].strip()
    if not want or not got:
        return False
    if "/" in want.strip("/"):
        return got.rstrip("/").endswith("/" + want.strip("/"))
    return _acceptance_name(got) == _acceptance_name(want)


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

    # 两侧归一后再比：collected 可能是
    # ``.sandbox/<thread>/round-N/test_x.py``，expected 是 ``test_x.py``。
    # 需求侧带目录时按相对路径后缀比（package_tree 下不同子包可以有同名文件）。
    collected_names = [str(name) for name in collected if str(name).strip()]
    missing = [name for name in expected if not any(_acceptance_matches(name, got) for got in collected_names)]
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

    def gemini_plan(state: CollaborationState, config: Optional[RunnableConfig] = None) -> dict:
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
                # 活动门禁必须在归因修订时显式回显：这一路径不经过人工审批，
                # 只带"失败摘要"会让模型把此前已批准的门禁当成可以顺手改掉的东西。
                f"{_gates_note(state)}"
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
                f"{_gates_note(state)}"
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
                f"{_gates_note(state)}"
            )

        plan: Plan = invoke_structured(
            model, Plan, _build_messages(system_prompt, user_prompt), thread_id=_thread_id_of(state, config)
        )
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
            # 活动门禁跨版保留：这条路不经过人工审批，用户看不到"意见被清空"
            # 这件事，所以这里把它显式回显到进度流里，避免静默改变约束。
            kept_gates = str(state.get("active_gates") or "").strip()
            if kept_gates:
                writer({
                    "stage": "gemini_plan",
                    "summary": (
                        f"归因修订保留 {len(kept_gates.splitlines())} 条活动门禁"
                        f"（人工此前已批准，本次不清空）"
                    ),
                })
                out["active_gates"] = kept_gates
        return out

    return gemini_plan


def _gate_delta_for_interrupt(state: CollaborationState, decision, *, promote: str = "") -> tuple[dict, bool]:
    """断点恢复时把载荷里的门禁操作落地，返回 (状态增量, 是否改动了门禁)。

    只在"本次确实动了门禁"或"状态里本来就有门禁"时才写门禁字段：没有任何门禁
    相关内容的旧断点载荷不必凭空多出七八个空字段，已有状态形状保持不变。
    """
    payload = _gate_payload(decision)
    result = apply_gate_changes(
        state.get("active_gates", ""),
        gate_action=payload["gate_action"],
        new_gates=payload["new_gates"],
        remove_gates=payload["remove_gates"],
        confirm_clear=payload["confirm_clear"],
        promote=promote,
    )
    delta: dict = {}
    if result["gate_touched"] or str(state.get("active_gates") or "").strip():
        delta["active_gates"] = result["active_gates"]
        delta.update(_gate_state_fields(result))
    return delta, result["gate_touched"]


def make_gpt_review_node(model, prompt_cfg: dict | None = None):
    """② GPT：审核计划，给出 approved / revision_scope / issues。"""
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        "审核以下计划，评估整体方向与局部步骤，给出 approved、revision_scope 与问题列表。",
    )

    def gpt_review(state: CollaborationState, config: Optional[RunnableConfig] = None) -> dict:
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
        gates = _gates_note(state)
        if gates:
            user_prompt = f"{user_prompt}\n\n{gates}"
        review: Review = invoke_structured(
            model, Review, _build_messages(system_prompt, user_prompt), thread_id=_thread_id_of(state, config)
        )
        writer({
            "stage": "gpt_review",
            "summary": f"审核完成：approved={review.approved}，revision_scope={review.revision_scope}",
        })
        # 审核刚落地，这版计划还没被任何人放行：approval_state 复位成 pending。
        # 若上一版曾被人工放行过，不在这里复位就会把 approved 状态带到新版本上，
        # 让下游误以为"这版也已经批过了"。
        return {"review": review, "approval_state": "pending"}

    return gpt_review


VALID_ACTIONS = ("approve", "revise_partial", "replan_full")

# 审批断点上"终止交付"的独立动作。它不属于 ``VALID_ACTIONS``：那三个是
# **改不改计划**的尺度，而 stop 是"不改了、到此为止"，语义上不是一个维度。
# 混进去会让 ``_normalize_action`` 的兜底逻辑把它当普通取值循环一圈再丢掉。
STOP_ACTION = "stop"


def _requested_action(decision) -> str:
    """从审批恢复载荷里取出**未归一化**的原始动作词。

    ``_normalize_action`` 的职责是"把模糊输入收敛成三个合法动作之一"，任何
    它不认识的词都会走 fallback（回退成 ``revise_partial`` 或 ``replan_full``）。
    这个兜底对拼错的 approve 是合理的保守，但对 ``stop`` 是致命的：一个人明确
    要求停下来的指令会被改写成"回去再改一版计划"，图于是继续烧模型调用。

    所以终止判定必须发生在归一化**之前**，用原始词判断。返回值统一小写去空白，
    空串表示载荷里没有动作词。
    """
    if isinstance(decision, dict):
        for key in ("action", "decision"):
            raw = decision.get(key)
            if raw:
                return str(raw).strip().lower()
        if "approved" in decision:
            return "approve" if decision.get("approved") else ""
        return ""
    return str(decision or "").strip().lower()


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
        comment = decision.get("comment") or decision.get("notes", "") or ""
        requested_mode = str(decision.get("plan_mode") or "").strip().lower()
    raw_action = _requested_action(decision)
    gate_payload = _gate_payload(decision)

    # 终止必须在归一化之前判定：``_normalize_action`` 会把不认识的词兜底成
    # revise_partial / replan_full，stop 走进去就变成"再改一版"。实测里人工
    # 在审批断点要求终止，结果计划版本又加一、模型又被调了一轮。
    #
    # 这条分支只写终止语义，不碰计划本体：计划版本号、steps、review 全部原样
    # 留在快照里（人工事后要看得见他停在哪一版），active_gates 也原样透传，
    # 不因为停止而丢失已批准生效的约束。``human_action`` 留空是刻意的——它不是
    # 三个合法动作中的任何一个，写成 stop 会让下游任何按枚举做判断的地方拿到
    # 越界值；状态里的 ``force_stop`` + ``stop_reason`` 才是这条路的权威标记。
    if raw_action == STOP_ACTION:
        # 门禁变更先落地：人工可以"撤掉那条约束并且终止"，两种意图都是明确的，
        # 不能因为先判 stop 就把门禁操作整段丢掉。这里不传 promote——终止不是
        # 放行，本轮写的备注不该升级成跨版硬约束。
        gate_result = apply_gate_changes(
            state.get("active_gates", ""),
            gate_action=gate_payload["gate_action"],
            new_gates=gate_payload["new_gates"],
            remove_gates=gate_payload["remove_gates"],
            confirm_clear=gate_payload["confirm_clear"],
        )
        if gate_result["gate_touched"]:
            writer(
                {
                    "stage": "human_approval",
                    "summary": f"活动门禁变更：\n{gate_result['gate_feedback']}",
                }
            )
        writer({"stage": "human_approval", "summary": "人工选择终止交付，本轮不再规划也不执行"})
        out = {
            "force_stop": True,
            "stop_reason": "human_approval: 人工在审批断点选择终止",
            "human_action": "",
            "human_approved": False,
            "human_comment": comment,
            # 与 /stop 走同一条语义：这版计划既没被放行、也没有待执行的返工，
            # 报成 revision_requested 会让控制台显示"等人改完再审"，而实际是
            # 已经收尾了。approval_state 是描述当前阶段的字段，这里如实写 stopped。
            "approval_state": "stopped",
            "active_gates": gate_result["active_gates"],
        }
        out.update(_gate_state_fields(gate_result))
        return out

    if isinstance(decision, dict):
        if decision.get("action"):
            action = _normalize_action(decision["action"], review)
        elif "approved" in decision:
            action = "approve" if decision.get("approved") else _normalize_action(None, review)
        else:
            action = _normalize_action(None, review)
    else:
        action = _normalize_action(decision, review)

    # 动作决定默认的返工尺度；调用方显式给了 plan_mode 时以它为准。
    if requested_mode in ("partial", "full"):
        plan_mode = requested_mode
    else:
        plan_mode = "partial" if action == "revise_partial" else "full"

    # 门禁步进先于路由计算：无论这次是放行、局部微调还是方向重构，人工在
    # 同一次审批里给出的门禁变更都要落地，而不是被动作分支顺带吞掉。
    #
    # promote 只在 approve 时传入：放行意味着"这条约束从此生效"，于是它升级为
    # 跨版门禁；要求改计划时那句意见只是本轮修改指令，进门禁会让一个还没被
    # 执行的要求被后续每一版都当成硬约束复述一遍。
    gate_result = apply_gate_changes(
        state.get("active_gates", ""),
        gate_action=gate_payload["gate_action"],
        new_gates=gate_payload["new_gates"],
        remove_gates=gate_payload["remove_gates"],
        confirm_clear=gate_payload["confirm_clear"],
        promote=comment if action == "approve" else "",
    )
    if gate_result["gate_touched"]:
        writer(
            {
                "stage": "human_approval",
                "summary": f"活动门禁变更：\n{gate_result['gate_feedback']}",
            }
        )

    out = {
        "human_action": action,
        "human_approved": action == "approve",
        "human_comment": comment,
        "plan_mode": plan_mode,
        # 人工参与过的计划标记来源为 user_revise：审批路由据此仍走"审核 + 审批"，
        # 避免上一轮归因回环残留的 attribution 标记让新计划绕过人工卡点。
        "plan_origin": "user_revise",
        # 描述"当前阶段"而非"审核历史"：放行后 review.approved 仍可能是 False
        # （那是 GPT 当时的意见，不篡改），这个字段单独说明人工已经批过。
        "approval_state": "approved" if action == "approve" else "revision_requested",
        # 人工一旦介入，自动收敛额度重新计一次：人已经看过这一版，后续那一轮
        # 局部修订再自动消化一次是合理的；总量仍由规划预算兜住，不会无限收敛。
        "auto_converge": 0,
        "auto_converge_signature": "",
        # 门禁的增删结果统一由 ``apply_gate_changes`` 产出：它默认只增不减，
        # 撤销未命中时把现存清单一起回显，clear 未确认时不删任何一条。
        "active_gates": gate_result["active_gates"],
    }
    out.update(_gate_state_fields(gate_result))
    return out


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
        # 终止优先于任何动作：``/stop`` 是通过在挂起点写入 force_stop 来落地的
        # （见 server.py 的 /stop），恢复时若这里不先判，就会沿着 human_action
        # 继续去执行或重规划——那是"停不下来"，不是"停下来了"。
        if state.get("force_stop"):
            return "stop"
        action = state.get("human_action", "replan_full")
        if action == "approve":
            return "execute"
        if not _plan_budget_remaining(state, max_plan_iterations):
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


def make_plan_budget_interrupt_node(max_iterations: int = 3, max_total_rounds: int = 12):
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

        # 门禁变更与其它人工断点走同一套语义：只有明确放行（execute）时，
        # 本轮备注才升级成跨版门禁；终止与继续改计划都不 promote。
        gate_delta, gate_touched = _gate_delta_for_interrupt(
            state, decision, promote=comment if resolved == "execute" else ""
        )
        if gate_touched:
            writer(
                {
                    "stage": "human_approval",
                    "summary": f"活动门禁变更：\n{gate_delta.get('gate_feedback', '')}",
                }
            )

        if resolved == "stop":
            writer({"stage": "human_approval", "summary": "人工选择终止（规划预算耗尽）"})
            return {
                "force_stop": True,
                "stop_reason": "plan_budget_interrupt: 人工在规划预算耗尽断点选择终止",
                "approval_state": "stopped",
                **gate_delta,
            }

        if resolved == "execute":
            # 明确放行：把动作改成 approve，让审批路由直接进执行，
            # 不留改写成"看似人工批准"的痕迹。
            writer({"stage": "human_approval", "summary": "人工明确选择按当前计划执行"})
            return {
                "human_action": "approve",
                "human_approved": True,
                "human_comment": comment or state.get("human_comment", ""),
                "approval_state": "approved",
                **gate_delta,
            }

        writer({"stage": "human_approval", "summary": "人工选择追加一轮规划预算"})
        out = {
            "extra_plan_budget": int(state.get("extra_plan_budget", 0) or 0) + 1,
            # 追加预算意味着"还要改计划"，按人工原来的要求继续走修订。
            "plan_origin": "user_revise",
            "approval_state": "revision_requested",
            # 新计划重新获得完整修复预算：上一版追加的修复轮次不带进新计划。
            "extra_retries": 0,
            # 全局复核轮次上限同步抬高：只加规划预算不加它的话，总轮次闸门
            # 会把流程立刻再拦回同一个断点。
            **_extra_total_rounds_fields(state, max_iterations),
            # 新计划要重新走一遍结构预检，旧计数不能带过去。
            **_preflight_reset_fields(),
            **gate_delta,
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


def make_deepseek_execute_node(
    model,
    prompt_cfg: dict | None = None,
    sandbox: Sandbox | None = None,
    max_feedback_chars: int = 1200,
):
    """④ DeepSeek：按获批计划执行，产出 ExecutionReport。

    配置了 ``sandbox`` 时，产物会被落到隔离目录里真实跑一遍 pytest，
    ``logs`` 换成真实测试输出、``errors`` 换成真实失败摘要；否则沿用模型自报。

    重试时（状态里已有上一轮的修复/修订计划或报错快照）把失败摘要注入提示词，
    让新一次执行知道上一轮为什么没达标；成功执行会清掉上一轮遗留的修复状态，
    避免陈旧 fix 继续盖住本轮的真实结论。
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
            # 落盘模式要告诉模型：package_tree 下带目录的声明路径会按原样建目录，
            # 模型照着真实包结构写（每段都给 `# path: pkg/mod.py`）就能落成包；
            # 而 flat 下目录会被压平，带目录声明只是在给预检送拦截理由。
            if getattr(sandbox, "layout", "flat") == "package_tree":
                sandbox_note += (
                    "落盘模式为 package_tree：请在每个代码块首行用 "
                    "`# path: 相对路径` 声明完整路径（如 `# path: pkg/mod.py`），"
                    "后端会按该路径逐级建目录并自动补齐各层 `__init__.py`；"
                    "测试里的 import 用标准包路径（`from pkg.mod import x`），不要依赖扁平化加载。"
                )
            else:
                sandbox_note += (
                    "落盘模式为 flat：所有文件都会平铺到同一个目录，"
                    "请用裸文件名、不要带 `pkg/` 之类目录前缀，模块之间直接 `import mod`。"
                )
        requirement = _requirement_text(state)
        requirement_note = (
            f"\n\n【原始需求与验收契约】\n{requirement}" if requirement else ""
        )
        # 只在本轮确实是"重试"时注入失败摘要：首轮执行没有上一轮失败可带，
        # 硬塞一个"无"只会让提示词多一段无信息内容。
        retry_digest_note = ""
        if (
            state.get("fix") is not None
            or state.get("revised_plan") is not None
            or _get_current_errors(state)
        ):
            retry_digest_note = (
                "\n\n【上一轮失败摘要（本次执行为重试，请据此规避同样的问题）】\n"
                f"{_failure_digest(state, max_feedback_chars)}"
            )
        user_prompt = (
            f"请按以下已批准计划执行任务并输出执行报告：\n\n"
            f"【执行计划（v{state['plan'].version}）】\n{state['plan'].model_dump_json(indent=2)}"
            f"{requirement_note}{human_note}{sandbox_note}"
            f"{retry_digest_note}{_gates_note(state)}"
        )
        execution: ExecutionReport = invoke_structured(
            model,
            ExecutionReport,
            _build_messages(system_prompt, user_prompt),
            thread_id=_thread_id_of(state, config),
            repair_attempts=_repair_attempts_of(prompt_cfg),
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
        # 新一轮执行作废上一轮的修复/修订结论：不清理的话，旧 fix 的残余报错
        # 会被 _get_current_errors 优先采用，复核于是仍在报上一版方案的错。
        out = {
            "execution": execution,
            "fix": None,
            "revised_plan": None,
            "has_runtime_error": False,
        }
        if meta:
            out["sandbox_meta"] = meta
        return out

    return deepseek_execute


def _preflight_streak_fields(state: CollaborationState, codes: list[str], files: list[str]) -> dict:
    """推进"连续多少轮结构预检失败"（**不分错误码**）与逐轮比对快照。

    与 ``_preflight_stall_update`` 的分工：那个按"同一个码"计数，换码就归零；
    这里不看码是否相同，只要本轮仍被预检阻断就 +1。两条计数并存，前者管
    "同一个缺陷反复撞"，后者管"换个缺陷接着撞"。

    本轮通过预检（或产物是纯文本 ``no_python``、根本没有阻断码）时归零，
    并把快照清空：下一轮再失败要按"新一轮的第一轮"重新计数，而不是接着
    很久以前那条陈旧链继续加。
    """
    if not codes:
        return {
            "preflight_fail_streak": 0,
            "last_preflight_codes": [],
            "last_artifact_files": [],
        }
    return {
        "preflight_fail_streak": int(state.get("preflight_fail_streak", 0) or 0) + 1,
        "last_preflight_codes": _normalize_codes(codes),
        "last_artifact_files": _normalize_set(files),
    }


def make_gpt_refine_node(
    model,
    prompt_cfg: dict | None = None,
    max_feedback_chars: int = 1200,
    preflight_stall_limit: int = 2,
    preflight_global_stall_limit: int = 3,
):
    """⑤ GPT：复核执行与修复状态，输出补丁计划 + 归因结论。

    局部返工阈值不在这里：它由 ``make_route_after_refine`` 消费，
    复核节点自身只负责把 ``consecutive_execution_errors`` 往前推一格。

    两道结构预检闸门都在这里生效，且都**不发模型调用**：

    - ``preflight_stall_limit``：同一个错误码连续 N 轮 —— 管"同一个缺陷反复撞"；
    - ``preflight_global_stall_limit``：连续 N 轮阻断且错误码集合没缩小、产出
      文件集合没变 —— 管"换个缺陷接着撞"，也就是按码计数永远归零的那种空转。
    """
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        "复核执行结果与修复状态，输出补丁计划；仅当无报错且已达标时 patches 可为空列表 []。",
    )

    def gpt_refine(state: CollaborationState, config: Optional[RunnableConfig] = None) -> dict:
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

        # 本轮预检的"错误码集合"与"产出文件集合"，两个计数闸门共用这一份。
        preflight_codes = _preflight_codes_of(state)
        preflight_files = _artifact_files_of(state)
        streak_fields = _preflight_streak_fields(state, preflight_codes, preflight_files)

        # 全局防空转闸门先判：错误码集合没缩小、产出文件集合也没变，连续 N 轮
        # 都是这样。这类空转完全瞒得过按码计数（每轮都换码，计数每次归零），
        # 只能靠不分码的那条计数兜住。它比按码闸门更严（同时要求"没缩小"和
        # "文件集合没变"），所以两条都命中时以它为准。
        global_stall = _preflight_global_stall(
            state, preflight_global_stall_limit, preflight_codes, preflight_files
        )
        if global_stall["triggered"]:
            gates = str(state.get("active_gates") or "")
            feedback = _global_stall_feedback(global_stall, gates)
            revised = RevisedPlan(
                feedback=feedback,
                patches=[
                    Patch(
                        target="package-layout",
                        action=(
                            f"连续 {global_stall['streak']} 轮结构预检阻断且无收敛迹象"
                            f"（错误码 {'、'.join(global_stall['codes'])}），"
                            "需人工确认包层级与落盘模式后再出方案"
                        ),
                    )
                ],
                acceptance=[],
                status="FAIL",
                route_to="HUMAN",
                error_type="AMBIGUOUS_INPUT",
                reason=(
                    f"全局防空转兜底：连续 {global_stall['streak']} 轮结构预检阻断，"
                    "错误码集合未缩小且产出文件集合未变化"
                ),
                actionable_feedback=feedback,
            )
            writer({
                "stage": "gpt_refine",
                "summary": (
                    f"全局防空转兜底：连续 {global_stall['streak']} 轮结构预检阻断无收敛"
                    f"（错误码 {'、'.join(global_stall['codes'])}，"
                    f"产出文件集合未变化：{_clip('、'.join(global_stall['files'][:6]), 200)}），"
                    "跳过模型复核直接交人工；建议核对真实包层级与落盘模式后重新出方案"
                ),
            })
            out = {
                "revised_plan": revised,
                "review_rounds": review_round,
                # 同按码分支：结构缺陷不算执行层连续失败，别污染升级路径。
                "consecutive_execution_errors": state.get(
                    "consecutive_execution_errors", 0
                ),
                "plan_origin": state.get("plan_origin") or "initial",
                "preflight_code": (global_stall["codes"] or [""])[0],
                "preflight_stall": int(state.get("preflight_stall", 0) or 0),
                "global_stall_reason": feedback,
                **streak_fields,
            }
            # 早退时保留既有活动门禁：人工写下的约束跨版成立，中断后接手的人
            # 必须还看得见它们，不能因为"这轮没走正常复核"就丢失。
            if gates.strip():
                out["active_gates"] = _merge_active_gates(gates, "")
            return out

        # 结构预检一旦阻断，本轮结论就是确定的：沙箱根本没跑测试，模型看不到
        # 沙箱目录，再问它一次只会照着自己写过的 artifact 自评"包结构没问题"，
        # 白烧一次调用。所以**任何**阻断都直接按预检结论早退，一次模型调用都不发。
        # 是否耗尽只决定这一轮交谁：耗尽 → 人工；未耗尽 → 打回执行层修结构。
        preflight_early = _preflight_gate(state, preflight_stall_limit)
        if preflight_early is not None:
            exhausted = preflight_early["exhausted"]
            revised = RevisedPlan(
                feedback=_preflight_feedback(preflight_early),
                patches=[
                    Patch(
                        target="package-layout",
                        action=(
                            f"按预检错误码 {preflight_early['code']} 修正产物目录结构与 "
                            "`__init__.py`，使目标包可被真实 import"
                        ),
                    )
                ],
                acceptance=[],
                status="FAIL",
                route_to="HUMAN" if exhausted else "DEEPSEEK",
                error_type="AMBIGUOUS_INPUT" if exhausted else "EXECUTION_ERROR",
                reason=(
                    f"结构预检拦截（错误码 {preflight_early['code']}，连续 "
                    f"{preflight_early['stall']} 轮）：{preflight_early['summary']}"
                ),
                actionable_feedback=_preflight_feedback(preflight_early),
            )
            writer({
                "stage": "gpt_refine",
                "summary": (
                    f"结构预检拦截（错误码 {preflight_early['code']}，连续 "
                    f"{preflight_early['stall']} 轮），跳过模型复核："
                    + ("已升级人工" if exhausted else "打回执行层修正结构")
                ),
            })
            return {
                "revised_plan": revised,
                "review_rounds": review_round,
                # 结构缺陷不是"执行层连续失败"，不动这个计数器，
                # 否则升级路径会被结构问题污染。
                "consecutive_execution_errors": state.get(
                    "consecutive_execution_errors", 0
                ),
                "plan_origin": state.get("plan_origin") or "initial",
                "preflight_code": preflight_early["code"],
                "preflight_stall": preflight_early["stall"],
                # 两道计数器同步推进：不管这轮早退还是继续，跨轮的失败快照都要更新，
                # 否则人工放行后重新进入修复时基线是错的。
                **streak_fields,
                # 早退同样要保留既有活动门禁：人工写下的约束跨版成立，
                # 不能因为"这轮没走正常复核"就在中断载荷里丢掉。
                "active_gates": _merge_active_gates(
                    str(state.get("active_gates") or ""), ""
                ),
            }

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
            f"{fix_section}{_gates_note(state)}"
        )
        revised: RevisedPlan = invoke_structured(
            model,
            RevisedPlan,
            _build_messages(system_prompt, user_prompt),
            thread_id=_thread_id_of(state, config),
            repair_attempts=_repair_attempts_of(prompt_cfg),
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

        # 结构预检硬校验：与验收文件校验同层，但治的是另一类病——
        # 落盘前的目录/包层级不成立，沙箱根本没跑测试，模型却会把它当代码错去猜。
        # 这里直接改判并给出结构修改条件；同一错误码连续多轮无变化时升级为人工。
        preflight = _preflight_gate(state, preflight_stall_limit)
        if preflight is not None:
            revised = RevisedPlan(
                feedback=(
                    f"{_preflight_feedback(preflight)}\n"
                    f"（模型自评已被结构预检改判，仅供参考：{_clip(revised.feedback, 400)}）"
                ),
                patches=[
                    Patch(
                        target="package-layout",
                        action=(
                            f"按预检错误码 {preflight['code']} 修正产物目录结构与 "
                            "`__init__.py`，使目标包可被真实 import"
                        ),
                    )
                ],
                acceptance=revised.acceptance,
                status="FAIL",
                route_to="HUMAN" if preflight["exhausted"] else "DEEPSEEK",
                error_type="AMBIGUOUS_INPUT" if preflight["exhausted"] else "EXECUTION_ERROR",
                reason=preflight["summary"],
                actionable_feedback=_preflight_feedback(preflight),
            )
            writer({
                "stage": "gpt_refine",
                "summary": (
                    f"结构预检拦截（{preflight['code']}，连续 {preflight['stall']} 轮）："
                    + ("已升级人工" if preflight["exhausted"] else "打回执行层修正结构")
                ),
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
        out = {
            "revised_plan": revised,
            "review_rounds": review_round,
            "consecutive_execution_errors": consecutive_out,
            "plan_origin": plan_origin_out,
            # 记下本轮的结构预检结论码与停滞计数，下一轮 gpt_refine 据此判断
            # "是不是同一个结构缺陷又原地转了一圈"。空码表示本轮预检通过（或没开预检），
            # 停滞计数随之清零。
            "preflight_code": preflight["code"] if preflight else "",
            "preflight_stall": preflight["stall"] if preflight else 0,
            # 不分码的连续计数走常规路径时同样要落：本轮通过预检就归零，
            # 否则下一轮再失败会接着旧的链条往上加，等于凭空多算好几轮。
            **streak_fields,
        }
        # 活动门禁只增不减地透传下去：复核节点本身不改门禁，但要保证它与
        # 其它节点一样把人工已批准的约束带到下一轮的状态里。
        out["active_gates"] = _merge_active_gates(
            str(state.get("active_gates") or ""), ""
        )
        return out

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
            f"{_gates_note(state)}"
        )

        fix: FixReport = invoke_structured(
            model,
            FixReport,
            _build_messages(system_prompt, user_prompt),
            thread_id=_thread_id_of(state, config),
            repair_attempts=_repair_attempts_of(prompt_cfg),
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
        total_budget = _total_round_budget(state, max_total_rounds)
        if total_budget > 0 and rounds >= total_budget:
            return "exhausted"

        it = state.get("iterations", 0)
        fix_limit = max_iterations + state.get("extra_retries", 0)
        plan_budget_left = _plan_budget_remaining(state, max_plan_iterations)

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


def retry_exhausted_interrupt_node(
    state: CollaborationState,
    max_iterations: int = 3,
    max_total_rounds: int = 12,
) -> dict:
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

    三类动作都要抬高全局总轮次上限（``extra_total_rounds``）：修复预算与
    规划预算只能管各自动层，真正拦住"加了预算仍原地打转"的是总轮次闸门。
    回到规划层与标记重试的动作还要把结构预检计数归零，否则上一版方案撞
    同一结构缺陷的记录会被带进新方案，一出计划就被判原地空转。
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

    gate_delta, gate_touched = _gate_delta_for_interrupt(
        state, human_cmd, promote=comment if raw_action == "retry_more" else ""
    )
    if gate_touched:
        writer(
            {
                "stage": "gpt_refine",
                "summary": f"活动门禁变更：\n{gate_delta.get('gate_feedback', '')}",
            }
        )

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
            "approval_state": "revision_requested",
            # 新计划至少获得一整轮修复预算：上一版的 extra_retries 不该被带过去，
            # 但一次返工至少要能跑 max(1, max_iterations) 次执行+修复。
            "extra_retries": 0,
            **_extra_total_rounds_fields(state, max_iterations),
            **_preflight_reset_fields(),
            **gate_delta,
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
        # 只在上限确实不够时抬高总轮次上限：state 里没有 max_total_rounds
        # 调用口径（单测直接构造的旧 state）时返回空字典，保持输出形状不变。
        out.update(_retry_more_total_fields(state, max_total_rounds, extra))
        out.update(gate_delta)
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
    return {
        "force_stop": True,
        "stop_reason": "retry_exhausted_interrupt: 人工在修复预算耗尽断点选择终止",
        "approval_state": "stopped",
        **gate_delta,
    }


def make_retry_exhausted_interrupt_node(max_iterations: int = 3, max_total_rounds: int = 12):
    """把 ``retry_exhausted_interrupt_node`` 的配置参数绑定成图节点。

    直接注册模块级函数会把 ``max_iterations`` / ``max_total_rounds`` 暴露成
    LangGraph 的额外入参（图只会给节点传 state 与 config），因此这里用工厂
    包一层只吃 ``state`` 的函数；模块级函数本身仍保持单参数可调，供现有
    单测直接调用。
    """

    def retry_exhausted_interrupt(state: CollaborationState) -> dict:
        return retry_exhausted_interrupt_node(state, max_iterations, max_total_rounds)

    return retry_exhausted_interrupt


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


def make_human_escalation_node(max_total_rounds: int = 12, max_iterations: int = 3):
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
        # 人工在这个断点写下的约束同属"已生效的门禁"，跨版保留。
        # 与 ``human_comment`` 并行存在：后者按轮更新，前者只增不减。
        # 条目级增删与审批断点走同一套语义：这里也接受 gate_action / remove_gates
        # / confirm_clear，撤销未命中同样把现存清单回显出来。
        gate_delta, gate_touched = _gate_delta_for_interrupt(
            state, decision, promote=comment if action != "stop" else ""
        )
        if gate_touched:
            writer(
                {
                    "stage": "human_escalation",
                    "summary": f"活动门禁变更：\n{gate_delta.get('gate_feedback', '')}",
                }
            )

        out: dict = {"escalation_action": action, "human_comment": comment}
        out.update(gate_delta)
        if action == "stop":
            out["force_stop"] = True
            out["stop_reason"] = "human_escalation: 人工在信息不足挂起断点选择终止"
            out["approval_state"] = "stopped"
        elif action == "replan":
            # 人工没要求推翻方向时走局部修订；显式要求 full 时才整体重构。
            requested_mode = ""
            if isinstance(decision, dict):
                requested_mode = str(decision.get("plan_mode") or "").lower()
            out["plan_mode"] = "full" if requested_mode == "full" else "partial"
            out["plan_origin"] = "user_revise"
            out["approval_state"] = "revision_requested"
            # 换方案后预检计数与修复/复核轮次都该从新一轮起算：不归零的话
            # 上一版连续撞结构的记录会立刻把新方案判成原地空转。
            out["extra_retries"] = 0
            out.update(_preflight_reset_fields())
            out.update(_extra_total_rounds_fields(state, max_iterations))
        else:  # retry：按原方案继续，从执行开始（方案没变，不必再规划与审核）
            out["plan_origin"] = "user_revise"
            out["human_action"] = "approve"
            out["human_approved"] = True
            out["approval_state"] = "approved"
            # 重试同样要清预检计数：上一轮的"同一结构错误码停滞"不是新一次
            # 执行的结论，带过去会让首轮就把路堵死。
            out.update(_preflight_reset_fields())
            # 重试会再走一轮复核，总轮次闸门必须放行这一轮，否则重试刚
            # 进 gpt_refine 就被判回同一个断点。
            out.update(_extra_total_rounds_fields(state, 1))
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


def _plan_signature(plan) -> str:
    """给一版计划算一个"内容指纹"，用来判断自动收敛的一轮到底有没有改动。

    只取会实质影响执行的部分（approach + 步骤 id/描述/做法），不取 version：
    version 每轮必然 +1，带上它的话"两版计划一字未改"也会被判成有进展，
    自动收敛就会把同一版计划原地重审一遍。
    """
    if plan is None:
        return ""
    steps = getattr(plan, "steps", None) or []
    parts = [str(getattr(plan, "approach", "") or "")]
    for step in steps:
        parts.append(
            "|".join(
                str(getattr(step, field, "") or "")
                for field in ("step_id", "step", "detail")
            )
        )
    return "\x1f".join(parts)


def make_route_after_review(
    max_plan_iterations: int = 4,
    auto_converge_rounds: int = 1,
):
    """审核后的去向：受控自动收敛 ／ 交还人工审批。

    这里把原先"``gpt_review`` 恒连 ``human_approval``"的硬连线改成条件边。
    保留人工审批是硬约束，自动收敛只是**在人工放行之前**替人挡掉一次明显
    可自动消化的小改动：

    - 只有 ``revision_scope == "partial"`` 才收敛：方向级问题（full）必须由人定；
    - 只要有 ``blocker`` 就不收敛：阻塞级问题意味着前提或契约不成立，不能自己改；
    - 扣掉预算：``plan_iterations`` 已顶到 ``max_plan_iterations + extra_plan_budget``
      时直接交人，避免自动收敛把规划预算偷偷烧光；
    - 扣除"无进展"：上一轮自动收敛出的计划与当前这版内容指纹一致（说明规划层
      没有实质改动），再收敛一次也是同一版原地重审，直接交人；
    - 次数封顶：``auto_converge`` 已达 ``auto_converge_rounds`` 就交人，所以
      默认配置下最多收敛 1 轮，第 2 次审核一定落到 ``human_approval``。

    ``auto_converge_rounds <= 0`` 时完全退化为旧行为（每轮必停审批）。
    """

    def route_after_review(state: CollaborationState) -> str:
        review = state.get("review")
        if review is None:
            # 没有审核结论就无从判断收不收敛，交给人工看一眼最安全。
            return "human"
        if auto_converge_rounds <= 0:
            return "human"
        if getattr(review, "revision_scope", "none") != "partial":
            return "human"
        if getattr(review, "has_blocker", False):
            return "human"
        if int(state.get("auto_converge", 0) or 0) >= auto_converge_rounds:
            return "human"
        if not _plan_budget_remaining(state, max_plan_iterations):
            return "human"
        previous = state.get("auto_converge_signature")
        if previous and previous == _plan_signature(state.get("plan")):
            return "human"
        return "auto_converge"

    return route_after_review


def auto_converge_node(state: CollaborationState) -> dict:
    """图内受控自动收敛：把这一版计划送回规划层做一次局部修订。

    节点内部**不改计划、不调模型**，只写"该怎么返工"的意图字段，真正的
    修订仍由 ``gemini_plan`` 的既有局部微调模式完成（它的提示词本来就吃
    ``plan_mode="partial"`` + 上一版 ``review``）。这样自动收敛不需要复制
    一份规划逻辑，也不会在执行路径上多出任何一条模型调用。
    """
    writer = _safe_stream_writer()
    review = state.get("review")
    plan = state.get("plan")
    rounds = int(state.get("auto_converge", 0) or 0)
    writer({
        "stage": "auto_converge",
        "summary": (
            f"审核判定局部微调（{len(getattr(review, 'issues', []) or [])} 条意见、"
            f"无 blocker），自动收敛第 {rounds + 1} 轮，暂不打断人工"
        ),
    })
    return {
        # 归零人工动作：这一轮返工是图自己发起的，不能继承上一轮"人工已放行"
        # 的语义，否则审批路由会把陈旧的 human_action 当成"本轮已获批"。
        "human_action": "",
        "human_approved": False,
        "plan_mode": "partial",
        "auto_converge": rounds + 1,
        # 记下"送去收敛的那一版"，下一轮审核据此判断规划层有没有实质改动。
        "auto_converge_signature": _plan_signature(plan),
        "approval_state": "auto_converging",
    }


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
    # 图内受控自动收敛的轮数上限。0 = 关闭（退化为"每轮审核后必停人工审批"）。
    auto_converge_rounds = workflow_cfg.get("auto_converge_rounds", 1)
    # 同一个结构预检错误码连续出现多少次后不再重试、直接交人工。
    # 取 2 = 允许执行层按预检提示改一次结构，第二次还报同一码就认定改不动了。
    # 设为 0 关闭升级（仍会拦截并给出结构修改条件，但会一直留在修复回环里）。
    preflight_stall_limit = workflow_cfg.get("preflight_stall_limit", 2)
    # 不分错误码的连续预检失败上限：错误码集合没缩小、产出文件集合也没变，
    # 连续到这么多轮就判定"换个缺陷接着撞"的全局空转，直接交人工。
    # 取 3 的理由：两轮就判太早（模型常常是先补 `__init__.py` 再改 import 路径，
    # 两轮里还在动），四轮则已经白烧三次模型调用；三轮回本最划算。
    # 设为 0 关闭该兜底（按码计数那条仍然生效）。
    preflight_global_stall_limit = workflow_cfg.get("preflight_global_stall_limit", 3)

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
        make_deepseek_execute_node(
            deepseek,
            prompts.get("deepseek_execute"),
            sandbox=sandbox,
            max_feedback_chars=max_feedback_chars,
        ),
    )
    g.add_node(
        "gpt_refine",
        make_gpt_refine_node(
            gpt,
            prompts.get("gpt_refine"),
            max_feedback_chars,
            preflight_stall_limit,
            preflight_global_stall_limit,
        ),
    )
    g.add_node(
        "deepseek_fix",
        make_deepseek_fix_node(deepseek, prompts.get("deepseek_fix"), sandbox=sandbox),
    )
    g.add_node(
        "retry_exhausted_interrupt",
        make_retry_exhausted_interrupt_node(max_iterations, max_total_rounds),
    )
    g.add_node(
        "human_escalation",
        make_human_escalation_node(max_total_rounds, max_iterations),
    )
    # 规划预算耗尽时的人工决策点（与修复预算耗尽分开，避免两种预算混为一谈）。
    g.add_node(
        "plan_budget_interrupt",
        make_plan_budget_interrupt_node(max_iterations, max_total_rounds),
    )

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
    # 审核后不再是"硬连人工审批"，而是先看这一版能否自动收敛一轮：
    # 局部微调 + 无 blocker + 未顶预算 + 上轮确有进展才收敛，其余一律交人。
    g.add_node("auto_converge", auto_converge_node)
    g.add_conditional_edges(
        "gpt_review",
        make_route_after_review(max_plan_iterations, auto_converge_rounds),
        {
            # 保留最终人工审批：自动收敛只是把明显可自动消化的一轮挡在前面。
            "human": "human_approval",
            "auto_converge": "auto_converge",
        },
    )
    g.add_edge("auto_converge", "gemini_plan")

    g.add_conditional_edges(
        "human_approval",
        make_route_after_approval(max_plan_iterations),
        {
            "execute": "deepseek_execute",
            "revise_partial": "gemini_plan",
            "replan_full": "gemini_plan",
            # 预算耗尽时不再静默放行，改为把选择权交还人工。
            "plan_exhausted": "plan_budget_interrupt",
            # ``/stop`` 在挂起点写入 force_stop 后，恢复时从这里直接收尾。
            "stop": END,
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
