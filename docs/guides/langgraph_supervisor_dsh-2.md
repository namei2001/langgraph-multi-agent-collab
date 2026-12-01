# 多模型协作链路：LangGraph Supervisor + DSH 插件接入实现指南

> 目标链路：
> **Gemini 规划 → GPT 审核 → 人工审批（局部微调 / 方向重构分级回环） → DeepSeek 执行 → GPT 优化规划 → DeepSeek 修复**
> 带人工审批 `interrupt` 分级回环 + `Checkpointer` 状态持久化恢复 + `config.yaml` 动态模型与提示词配置 + 收敛判据客观兜底，最终封装为 DeepSeek Harness（DSH）插件 / 服务端点运行。

---

## 目录

1. [项目理解：LangGraph 是什么](#1-项目理解langgraph-是什么)
2. [链路架构设计](#2-链路架构设计)
3. [LangGraph 图编排实现（Python + YAML 配置解耦）](#3-langgraph-图编排实现python--yaml-配置解耦)
4. [人工审批 interrupt + Checkpointer 持久化](#4-人工审批-interrupt--checkpointer-持久化)
5. [封装为服务端点（FastAPI）](#5-封装为服务端点fastapi)
6. [流式事件推送：让 DSH 看到「流转」而非只等结果](#6-流式事件推送让-dsh-看到流转而非只等结果)
7. [接入 DSH 插件体系](#7-接入-dsh-插件体系)
8. [运行与验证](#8-运行与验证)
9. [依赖与密钥清单](#9-依赖与密钥清单)

---

## 1. 项目理解：LangGraph 是什么

LangGraph（[github.com/langchain-ai/langgraph](https://github.com/langchain-ai/langgraph)）是一个**低层级、有状态的 Agent 编排框架**，定位不是「又一个 Agent 封装」，而是为任意长期运行、有状态的工作流提供底层基础设施。核心能力：

| 能力 | 说明 | 对本项目的意义 |
|---|---|---|
| **Durable execution（持久执行）** | 图执行通过 `checkpointer` 持久化状态，失败/中断后从断点恢复 | 链路的「恢复」需求 |
| **Human-in-the-loop（人工介入）** | `interrupt()` 暂停执行，人工检查/修改状态后继续 | 链路的「人工审批」需求 |
| **Memory（记忆）** | 短期工作记忆 + 跨会话长期记忆（`store`） | 多轮协作上下文 |
| **Subgraphs（子图）** | 图可作为节点嵌套进另一个图 | 每个模型角色封装为独立子图 |
| **StateGraph** | 声明式节点 + 边，状态通过 `TypedDict` 显式定义 | 多模型角色编排 |

**核心编程模型**（StateGraph）：

- 用 `TypedDict` 定义共享状态 `State`；
- 每个节点是一个接收 `State` 返回部分状态补丁的函数（**reducer 决定字段如何合并**）；
- `add_node(name, fn)` 注册节点，`add_edge(src, dst)` 连边，`add_conditional_edges(src, router)` 做条件路由（即「回环」的依据）；
- `.compile(checkpointer=...)` 产出可执行图。

**Supervisor（监督者）模式**：LangGraph 官方多 Agent 设计模式之一。一个「监督者」LLM 作为中央路由节点，根据任务状态决定把控制权交给哪个子 Agent，子 Agent 完成后把结果交回监督者，形成 `supervisor → worker → supervisor` 的循环，直到监督者判定任务完成。本项目正是这一模式的变体——监督者不是单一路由器，而是「规划/审核/优化规划」三类审查角色轮流接管，由 DeepSeek 负责落地执行。

---

## 2. 链路架构设计

### 2.1 角色与职责

| 阶段 | 模型 | 角色 | 输入 → 输出 |
|---|---|---|---|
| ① 规划 | **Gemini** | 生成任务计划（支持「全量重构」与「局部修订」双模式） | 需求 + `plan_mode` + 历史反馈 → `plan` |
| ② 审核 | **GPT** | 审核计划并给出修订粒度建议（放行 / 局部微调 / 方向重构） | 需求 + `plan` → `review` |
| ③ 执行 | **DeepSeek** | 落地执行已获批计划 | 通过的 `plan` + 审批备注 → `execution` |
| ④ 优化规划 | **GPT** | 复核执行结果与历史修复记录，给出补丁计划 | `plan` + `execution` + 历史 `fix` → `revised_plan` |
| ⑤ 修复 | **DeepSeek** | 按补丁计划增量修复 | `revised_plan` + 当前产物 + 历史变更 → `fix` |

### 2.2 状态定义

```python
from typing import TypedDict, Annotated, Literal
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage


class CollaborationState(TypedDict, total=False):
    # 输入与消息（add_messages 是 LangGraph 内置消息合并 reducer）
    messages: Annotated[list[AnyMessage], add_messages]

    # ① Gemini 规划 —— Plan（结构化，含版本号与修订模式）
    plan: Plan                    # 见 2.3 节 Schema
    plan_mode: Literal["full", "partial"]  # full=全量重规划，partial=基于原计划局部修订

    # ② GPT 审核 —— Review（结构化，含修订粒度推荐）
    review: Review                # GPT 审核意见（含 approved / revision_scope / issues）

    # 人工审批 —— 分级决策（approve / revise_partial / replan_full）
    human_action: Literal["approve", "revise_partial", "replan_full"]
    human_approved: bool          # 兼容布尔语义（human_action == "approve" 时为 True）
    human_comment: str            # 人工审批备注 / 局部修改意见 / 方向调整要求

    # ③ DeepSeek 执行 —— ExecutionReport（结构化）
    execution: ExecutionReport    # 执行产物 + 日志 + 报错与假设

    # ④ GPT 优化规划 —— RevisedPlan（结构化）
    revised_plan: RevisedPlan     # 针对执行反馈调整后的新方案/补丁计划

    # ⑤ DeepSeek 修复 —— FixReport（结构化）
    fix: FixReport                # 修复后的产物 + 变更说明

    # 回环与控制计数，防止死循环
    plan_iterations: int          # 规划回环次数
    iterations: int               # 执行修复回环次数
    extra_retries: int            # 二次中断后人工追加的修复次数
    force_stop: bool              # 二次中断后人工选择终止的标记
```

### 2.3 结构化交接契约（JSON / Pydantic Schema）

每个模型阶段的输出都固化为一个 **Pydantic 模型**（既是类型约束，也是 JSON Schema），节点间交接的是**结构化对象**。为配合「局部修订 vs 方向重构」的精细化计划回环，对 `Plan` 和 `Review` 做了针对性升级：

```python
from pydantic import BaseModel, Field
from typing import Literal, Optional


# ① Gemini 规划输出
class PlanStep(BaseModel):
    step_id: str = Field(description="步骤编号，如 S1、S2，便于局部修订时精准引用")
    step: str = Field(description="单个执行步骤的描述")
    detail: str = Field(description="该步骤的具体做法与交付物")

class Plan(BaseModel):
    version: int = Field(default=1, description="计划版本号，每次修订或重规划递增")
    goal: str = Field(description="目标拆解：对需求的一句话目标定义")
    approach: str = Field(description="核心技术路径 / 文档分析框架（方向级设定）")
    steps: list[PlanStep] = Field(description="步骤清单：按执行顺序排列")
    acceptance: list[str] = Field(description="验收标准：可验证的完成判据")
    risks: list[str] = Field(description="风险点：潜在风险与需注意项")
    revision_notes: str = Field(default="", description="若为局部修订，说明保留了哪些部分、调整了哪些步骤")


# ② GPT 审核输出
class Issue(BaseModel):
    severity: Literal["blocker", "major", "minor"] = Field(
        description="严重级别：blocker=必须改才能继续，major=应改，minor=可忽略")
    scope: Literal["direction", "step", "detail"] = Field(
        description="影响范围：direction=整体技术路径/逻辑框架偏差，step=步骤缺失或顺序不当，detail=局部细节完善")
    target_step_id: Optional[str] = Field(
        default=None, description="涉及的具体步骤编号（如 S2），全局性问题则为 None")
    problem: str = Field(description="问题描述")
    suggestion: str = Field(description="修改建议")

class Review(BaseModel):
    approved: bool = Field(description="是否直接通过（无 blocker 且整体可执行时为 True）")
    revision_scope: Literal["none", "partial", "full"] = Field(
        description="建议处理方式：none=无需修改直接放行；partial=核心方向正确，仅局部步骤/细节微调；full=技术路径或逻辑框架错误，需推翻重规划")
    issues: list[Issue] = Field(description="问题列表（通过且无建议时为空）")
    summary: str = Field(description="审核结论一句话")


# ③ DeepSeek 执行输出
class ExecutionReport(BaseModel):
    artifact: str = Field(description="执行结果/产物（代码、文档、数据等）")
    logs: str = Field(description="日志或测试输出")
    errors: str = Field(description="遇到的报错与假设（无则空字符串）")


# ④ GPT 优化规划输出
class Patch(BaseModel):
    target: str = Field(description="需要修正的目标（文件/模块/段落）")
    action: str = Field(description="修正动作")

class RevisedPlan(BaseModel):
    feedback: str = Field(description="对执行反馈的分析")
    patches: list[Patch] = Field(description="新方案/补丁计划；仅在已达标且无客观报错时才可为空列表 []")
    acceptance: list[str] = Field(description="修正后的验收标准")


# ⑤ DeepSeek 修复输出
class FixReport(BaseModel):
    final_artifact: str = Field(description="修复后的最终产物")
    changelog: str = Field(description="变更说明：改了哪些、为什么")
    remaining_errors: str = Field(default="", description="修复并校验后是否仍有残留报错/未通过校验；已无报错则置为空字符串")
    verified_clean: bool = Field(default=False, description="修复产物是否已通过校验（remaining_errors 为空时为 True）")
```

**契约总览**：

| 阶段 | 模型 | Schema | 关键字段 |
|---|---|---|---|
| ① 规划 | Gemini | `Plan` | `version` / `goal` / `approach` / `steps[].step_id` / `acceptance` / `risks` / `revision_notes` |
| ② 审核 | GPT | `Review` | `approved` / `revision_scope` / `issues[].scope` / `issues[].severity` |
| ③ 执行 | DeepSeek | `ExecutionReport` | `artifact` / `logs` / `errors` |
| ④ 优化规划 | GPT | `RevisedPlan` | `feedback` / `patches` / `acceptance` |
| ⑤ 修复 | DeepSeek | `FixReport` | `final_artifact` / `changelog` / `remaining_errors` / `verified_clean` |

### 2.4 控制流（含分级计划回环与客观兜底的二次修正回环）

```text
START
  │
  ▼
[gemini_plan] ◄──────────────────────────────────────────┐
  │ （支持 full 全量规划 / partial 局部修订双模式）          │
  ▼                                                      │
[gpt_review]                                             │
  │ （输出 approved + revision_scope: none/partial/full） │
  ▼                                                      │
[human_approval] ──► revise_partial（保留主干，局部微调） ──┤
  │              ──► replan_full（推翻路径，全量重规划） ───┘
  │
  │ approve（放行执行）
  ▼
[deepseek_execute]
  │
  ▼
[gpt_refine]（优化规划） ◄───────────────┐
  │                                     │
  ├── patches 为空 且 errors 为空 ──► END │
  ├── （patches 非空 或 errors 非空）且未超上限 ──► [deepseek_fix] ──┘
  └── （patches 非空 或 errors 非空）且超上限 ──► [retry_exhausted_interrupt] ──► retry_more（回 gpt_refine）/ stop（END）
```

> **收敛判据升级（`patches` 为空 + 当前产物无残留报错 双条件真收敛）**：
> `revised_plan.patches` 为空表达模型认为无须再打补丁，「当前产物无残留报错」表达执行/修复侧没有未消化的报错。**只有当 `patches` 为空 且 当前产物报错也为空时才算真正收敛（`done`）**；若仍有残留报错（即使模型误判返回空 `patches`），仍视为未收敛，未超上限则进入 `deepseek_fix` 修复，超上限则进入 `retry_exhausted_interrupt` 交由人工决策。这样既保留了结构化补丁驱动的精细控制，又防止模型主观误判吞掉客观报错。
>
> **报错快照的时序对齐（防止过期遗留误判）**：`execution.errors` 本质是「当前工作产物最新一次校验出的报错快照」。`deepseek_fix` 每产出一版新产物，就必须把本轮修复后的残留报错（`fix.remaining_errors`）回写到 `execution.errors`，否则旧执行报错会变成「过期历史遗留」，让路由误以为还在报错而陷入无限返工。`gpt_refine` 与 `route_after_refine` 读取报错时优先看 `fix.remaining_errors`，与 `execution.errors` 语义一致（修复后已回写，二者相同）。

**两个回环点的精细化设计**：

1. **分级计划回环（不再「一刀切」推翻重写）**：
   - **局部微调（`revise_partial`）**：当核心技术路径/分析框架正确，仅个别步骤遗漏或细节不完善时，人工选择 `revise_partial`（或采纳 GPT 的 `revision_scope="partial"` 建议）。回环至 `gemini_plan` 时传入 `plan_mode="partial"` 与原 `plan`，Gemini **保留已认可的主体结构与未受影响步骤（`S1, S2...`），仅针对问题项做增量修订**；
   - **方向重构（`replan_full`）**：当技术选型、架构思路或分析逻辑存在根本偏差时，人工选择 `replan_full`。回环至 `gemini_plan` 时传入 `plan_mode="full"`，Gemini **推翻原技术路径，结合审核驳回原因与人工新方向重新规划**。
2. **二次修正回环**：`gpt_refine` 发现仍有待修补丁或客观报错 → 未达上限则进 `deepseek_fix` → 再回 `gpt_refine` 复检（自动携带轮次与上一轮 `FixReport` 变更记录）；若达到上限仍未收敛，则进入 `retry_exhausted_interrupt` 触发二次人工决策。

---

## 3. LangGraph 图编排实现（Python + YAML 配置解耦）

### 3.1 环境与依赖

```bash
pip install -U langgraph langchain langchain-core pyyaml
# 各家模型 SDK（按需）
pip install -U langchain-google-genai langchain-openai langchain-deepseek
```

### 3.2 外部配置文件（`backend/config.yaml`）

将模型名称、`temperature`、规划/修复双回环上限以及 5 个节点的 `system` 提示词全部抽离至 `config.yaml`，兼顾「文档撰写 / 深度分析」与「代码开发 / 架构改造」两类场景，后续调整模型版本或提示词方向无需改 Python 源码（API Key 仍通过环境变量注入）：

> **重要说明**：下方 `models.*.name` 中的 `gemini-4.0`、`gpt-6.2` 仅为**占位示例值**，实际部署前请务必替换为当前账号与 API 端点真实可用的模型 ID（例如 Gemini 对应的实际可用模型名、GPT 对应的实际可用模型名及 `deepseek-chat` / `deepseek-reasoner`），否则调用时会返回 `NOT_FOUND` 或模型不可用错误。

```yaml
# backend/config.yaml
workflow:
  max_plan_iterations: 3      # 计划局部微调/重规划最大回环次数
  max_iterations: 3           # 执行优化/修复最大回环次数

models:
  gemini:
    # 示例值，请替换为实际可用模型名
    name: "gemini-4.0"
    temperature: 0.3
  gpt:
    # 示例值，请替换为实际可用模型名
    name: "gpt-6.2"
    temperature: 0.2
  deepseek:
    # 示例值，请按实际可用 DeepSeek 模型名调整
    name: "deepseek-chat"
    temperature: 0.1

prompts:
  gemini_plan:
    system: |
      你是资深方案规划师，任务可能涉及文档撰写/深度分析，也可能涉及代码开发/架构改造。
      请先识别任务类型与核心目标，明确核心技术路径或分析框架（approach），再拆解为编号清晰（S1, S2...）的实施步骤、可验证的验收标准与风险点。
      若涉及文档/分析，重点明确结构逻辑、分析维度、论据来源与受众视角；
      若涉及代码/架构，重点明确模块边界、数据流/接口契约、兼容性与回滚兜底方案。
      【模式响应规则】：
      - 当处于「局部微调（partial）」模式时，必须保留原计划中已认可的 approach 与未受影响步骤，仅精准修改被指出的步骤或补充细节，并在 revision_notes 中说明改了哪几处；
      - 当处于「方向重构（full）」模式时，需吸取驳回教训，重新设计 approach 与整体步骤。
  gpt_review:
    system: |
      你是严格的技术与方案审核官。请对照原始需求审查计划的整体方向、步骤完整性、边界条件与风险控制。
      判定与分级规则：
      1. 若整体技术路径或分析逻辑存在根本性错误，将 revision_scope 设为 "full"，approved 设为 false；
      2. 若核心方向正确，仅部分步骤遗漏、顺序不当或细节不足，将 revision_scope 设为 "partial"，问题归类为 scope="step"/"detail" 并标注 target_step_id；
      3. 存在 blocker 级别问题时 approved 必须为 false；仅 minor 问题且不影响主流程时可酌情设为 approved=true、revision_scope="none"，同时在 issues 中给出参考建议。
  deepseek_execute:
    system: |
      你是严谨的落地执行工程师。严格按照已获批的计划推进任务，完整记录关键执行过程、产出物、测试/校验日志，以及遇到的真实报错或假设。
      严禁编造执行结果或掩盖报错。
  gpt_refine:
    system: |
      你是质量复核与方案优化专家。结合原计划、执行反馈与历史修复记录，判断是否已满足验收标准。
      硬性规则：
      1. 只要 execution.errors 非空，即存在未解决的客观报错，patches 不得为空列表 []，必须给出针对性补丁；
      2. 仅当 execution.errors 为空、产物已满足验收标准且无实质缺陷时，patches 才可返回空列表 []；
      3. 若仍有问题或报错，请给出最小化补丁计划（patches）与修正后的验收标准。
  deepseek_fix:
    system: |
      你是精准的问题修复工程师。围绕修正计划里的 patches 逐项修改当前产物，尽量保持无关部分稳定，并清晰说明改了哪里、为什么改、验证结果如何。
      修复完成后必须重新校验产物，并如实填写 remaining_errors：
      - 若已无残留报错、校验通过，remaining_errors 置为空字符串 "" 且 verified_clean 置为 true；
      - 若仍有残留报错或校验未通过，remaining_errors 写明具体报错，verified_clean 置为 false，不得谎报干净。
```

### 3.3 配置加载与模型构建

```python
import os
from pathlib import Path
import yaml
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_deepseek import ChatDeepSeek


def load_config(path: str | None = None) -> dict:
    cfg_path = Path(path or os.getenv("WORKFLOW_CONFIG_PATH", "config.yaml"))
    if not cfg_path.exists():
        return {}
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_models(cfg: dict | None = None):
    cfg = cfg or load_config()
    models_cfg = cfg.get("models", {})

    gemini_cfg = models_cfg.get("gemini", {})
    gpt_cfg = models_cfg.get("gpt", {})
    deepseek_cfg = models_cfg.get("deepseek", {})

    # 占位示例默认值，生产环境建议在 config.yaml 中显式配置实际可用模型名
    gemini = ChatGoogleGenerativeAI(
        model=gemini_cfg.get("name", "gemini-4.0"),
        temperature=gemini_cfg.get("temperature", 0.3),
        google_api_key=os.environ["GOOGLE_API_KEY"],
    )
    gpt = ChatOpenAI(
        model=gpt_cfg.get("name", "gpt-6.2"),
        temperature=gpt_cfg.get("temperature", 0.2),
        api_key=os.environ["OPENAI_API_KEY"],
    )
    deepseek = ChatDeepSeek(
        model=deepseek_cfg.get("name", "deepseek-chat"),
        temperature=deepseek_cfg.get("temperature", 0.1),
        api_key=os.environ["DEEPSEEK_API_KEY"],
    )
    return gemini, gpt, deepseek
```

> 注：`langchain-deepseek` 的 `ChatDeepSeek` 若在你的环境中不存在，可用 `ChatOpenAI` 配合 `base_url="https://api.deepseek.com"` 与 `api_key` 指向 DeepSeek，效果等价（DeepSeek 提供 OpenAI 兼容端点）。

### 3.4 节点实现（系统提示词注入 + 分级回环上下文 + 客观报错状态提炼）

关键设计：

1. **系统提示词可配置**：通过 `[SystemMessage, HumanMessage]` 注入 `config.yaml` 中对应节点的 `system` 提示词；
2. **`gemini_plan` 区分「局部微调」与「方向重构」**：
   - 若 `plan_mode == "partial"` 且存在旧 `plan`，把旧 `plan` 完整喂给 Gemini，要求其**保留核心 `approach` 与未受影响步骤，仅对 `review.issues` 与 `human_comment` 涉及的步骤做局部修改**，并递增 `version`；
   - 若 `plan_mode == "full"`，则明确指令**推翻原路径、基于驳回意见与新方向全量重规划**；
3. **`gpt_refine` 显式提炼客观报错状态**：将当前产物报错（优先 `fix.remaining_errors`，回退 `execution.errors`）单独提炼到提示词的「客观报错状态」区块中，避免长 JSON 淹没报错信息，并提醒模型报错非空时不得返回空 `patches`；
4. **执行与修复环节透传上下文**：`deepseek_execute` 接收审批补充备注 `human_comment`；`gpt_refine` 与 `deepseek_fix` 在二次修正回环中自动携带轮次 `iterations`、上一轮 `fix` 报告以及最新 `execution` 报错与产物；`deepseek_fix` 修复完成后把 `fix.remaining_errors` 回写到 `execution.errors`，保持报错快照与最新产物对齐。

```python
from langchain_core.messages import HumanMessage, SystemMessage


def _build_messages(system_prompt: str, user_prompt: str) -> list:
    msgs = []
    if system_prompt and system_prompt.strip():
        msgs.append(SystemMessage(content=system_prompt.strip()))
    msgs.append(HumanMessage(content=user_prompt.strip()))
    return msgs


def make_gemini_plan_node(model, prompt_cfg: dict | None = None):
    """① Gemini：支持首次规划、局部微调（partial）与方向重构（full）"""
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        "你是资深方案规划师。把需求拆成目标、核心路径、有序步骤、验收标准与风险点。",
    )
    structured = model.with_structured_output(Plan)

    def gemini_plan(state: CollaborationState) -> dict:
        last = state["messages"][-1]
        requirement = getattr(last, "content", str(last))

        prev_plan = state.get("plan")
        prev_review = state.get("review")
        human_comment = state.get("human_comment", "")
        plan_mode = state.get("plan_mode", "full")
        next_version = (prev_plan.version + 1) if prev_plan else 1

        if not prev_plan:
            user_prompt = (
                f"请为以下需求制定初始实施计划（version=1）：\n\n"
                f"【原始需求】\n{requirement}"
            )
        elif plan_mode == "partial":
            review_text = prev_review.model_dump_json(indent=2) if prev_review else "无"
            user_prompt = (
                f"当前为【局部微调模式（version={next_version}）】。\n"
                f"核心方向已获认可，请保留原计划的 approach 与未受影响步骤，"
                f"仅针对审核意见与人工备注指出的问题进行局部修订，并在 revision_notes 中写明修改摘要。\n\n"
                f"【原始需求】\n{requirement}\n\n"
                f"【原计划（待局部修订）】\n{prev_plan.model_dump_json(indent=2)}\n\n"
                f"【GPT 审核问题列表】\n{review_text}\n\n"
                f"【人工修改意见】\n{human_comment or '无'}"
            )
        else:  # plan_mode == "full"
            review_text = prev_review.model_dump_json(indent=2) if prev_review else "无"
            user_prompt = (
                f"当前为【方向重构模式（version={next_version}）】。\n"
                f"原计划的技术路径或整体逻辑未通过审批，请推翻原方案并结合以下驳回意见重新制定完整计划。\n\n"
                f"【原始需求】\n{requirement}\n\n"
                f"【原计划（已否决参考）】\n{prev_plan.model_dump_json(indent=2)}\n\n"
                f"【GPT 审核驳回原因】\n{review_text}\n\n"
                f"【人工方向调整要求】\n{human_comment or '无'}"
            )

        plan: Plan = structured.invoke(_build_messages(system_prompt, user_prompt))
        plan.version = next_version
        return {
            "plan": plan,
            "plan_iterations": state.get("plan_iterations", 0) + 1,
        }

    return gemini_plan


def make_gpt_review_node(model, prompt_cfg: dict | None = None):
    """② GPT：审核计划，输出结构化 Review（含 revision_scope: none / partial / full）"""
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        "审核以下计划，评估整体方向与局部步骤，给出 approved、revision_scope 与具体问题列表。",
    )
    structured = model.with_structured_output(Review)

    def gpt_review(state: CollaborationState) -> dict:
        last = state["messages"][-1]
        requirement = getattr(last, "content", str(last))

        user_prompt = (
            f"请对照原始需求审核以下计划，明确判断应直接放行（none）、局部微调（partial）还是推翻重规划（full）：\n\n"
            f"【原始需求】\n{requirement}\n\n"
            f"【待审计划（v{state['plan'].version}）】\n{state['plan'].model_dump_json(indent=2)}"
        )
        review: Review = structured.invoke(_build_messages(system_prompt, user_prompt))
        return {"review": review}

    return gpt_review


def make_deepseek_execute_node(model, prompt_cfg: dict | None = None):
    """③ DeepSeek：执行已批准的计划，输出 ExecutionReport"""
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        "严格按计划执行，输出执行产物、日志/测试输出、以及遇到的报错与假设。",
    )
    structured = model.with_structured_output(ExecutionReport)

    def deepseek_execute(state: CollaborationState) -> dict:
        human_note = (
            f"\n\n【人工审批补充要求】\n{state['human_comment']}"
            if state.get("human_comment")
            else ""
        )
        user_prompt = (
            f"请严格按以下已批准计划执行任务，输出执行报告：\n\n"
            f"【执行计划（v{state['plan'].version}）】\n{state['plan'].model_dump_json(indent=2)}"
            f"{human_note}"
        )
        execution: ExecutionReport = structured.invoke(_build_messages(system_prompt, user_prompt))
        return {"execution": execution}

    return deepseek_execute


def make_gpt_refine_node(model, prompt_cfg: dict | None = None):
    """④ GPT：复核执行结果（及历史修复记录），输出 RevisedPlan"""
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        "复核执行反馈，给出调整后的新方案/补丁计划与修正后的验收标准。若已达标且无报错，patches 返回空列表。",
    )
    structured = model.with_structured_output(RevisedPlan)

    def gpt_refine(state: CollaborationState) -> dict:
        iteration = state.get("iterations", 0)
        execution = state["execution"]
        # 最新产物状态：优先读最近一次修复的 remaining_errors（若已修复），
        # 否则回退到执行期的 execution.errors；两者一致后即「当前产物」的真实报错。
        latest_fix = state.get("fix")
        current_errors = (
            (latest_fix.remaining_errors or "").strip()
            if latest_fix is not None
            else (execution.errors or "").strip()
        )
        error_status_line = (
            f"【客观报错状态】当前存在非空报错（不得返回空 patches）：\n{current_errors}"
            if current_errors
            else "【客观报错状态】当前无报错（errors 为空）"
        )

        prev_fix = state.get("fix")
        fix_history = (
            f"\n\n【上一轮修复记录（已完成 {iteration} 轮修复）】\n{prev_fix.model_dump_json(indent=2)}"
            if prev_fix
            else ""
        )
        user_prompt = (
            f"当前处于第 {iteration} 轮复核。请结合原计划与执行反馈判断是否达标；"
            f"仅当无客观报错且已达标时，patches 才可返回空列表 []。\n\n"
            f"{error_status_line}\n\n"
            f"【原计划】\n{state['plan'].model_dump_json(indent=2)}\n\n"
            f"【执行反馈】\n{execution.model_dump_json(indent=2)}"
            f"{fix_history}"
        )
        revised: RevisedPlan = structured.invoke(_build_messages(system_prompt, user_prompt))
        return {"revised_plan": revised}

    return gpt_refine


def make_deepseek_fix_node(model, prompt_cfg: dict | None = None):
    """⑤ DeepSeek：按修正计划修复，输出 FixReport（最终产物 + 变更说明）"""
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        "按修正计划修复执行产物，输出修复后的最终产物和变更说明。",
    )
    structured = model.with_structured_output(FixReport)

    def deepseek_fix(state: CollaborationState) -> dict:
        next_iter = state.get("iterations", 0) + 1
        prev_fix = state.get("fix")
        current_artifact = (
            prev_fix.final_artifact
            if prev_fix and prev_fix.final_artifact
            else state["execution"].artifact
        )
        prev_changelog = (
            f"\n\n【上一轮变更说明】\n{prev_fix.changelog}"
            if prev_fix and prev_fix.changelog
            else ""
        )

        user_prompt = (
            f"这是第 {next_iter} 轮修复。请按修正计划修复当前产物，输出修复后的最终产物和变更说明。\n\n"
            f"【修正计划】\n{state['revised_plan'].model_dump_json(indent=2)}\n\n"
            f"【当前待修复产物】\n{current_artifact}\n\n"
            f"【执行日志与报错参考】\n日志：{state['execution'].logs}\n报错：{state['execution'].errors}"
            f"{prev_changelog}"
        )
        fix: FixReport = structured.invoke(_build_messages(system_prompt, user_prompt))

        # 关键：修复完成后，把「最新产物」的报错状态回写到 execution.errors，
        # 让 route_after_refine 读到的 errors 始终对齐当前产物，避免旧执行报错成为「过期历史遗留」导致误判未收敛而死磕回环。
        refreshed_execution = ExecutionReport(
            artifact=fix.final_artifact,
            logs=(state["execution"].logs if state.get("execution") else "") + "\n[fix] " + (fix.changelog or ""),
            errors=fix.remaining_errors,   # 修复后已无报错 → 空串；仍有残留 → 保留最新报错
        )
        return {"fix": fix, "execution": refreshed_execution, "iterations": next_iter}

    return deepseek_fix
```

### 3.5 组装图（分级计划回环 + 完整二次修正/二次中断回环）

主组装图把 `retry_exhausted_interrupt` 节点与 `route_after_exhausted` 条件边挂载完整，并由 `make_route_after_refine` 执行 `patches` 为空 + `execution.errors` 为空的双条件客观兜底：

```python
from langgraph.graph import StateGraph, START, END


def build_graph(gemini, gpt, deepseek, checkpointer=None, cfg: dict | None = None):
    cfg = cfg or load_config()
    prompts = cfg.get("prompts", {})
    workflow_cfg = cfg.get("workflow", {})
    max_plan_iterations = workflow_cfg.get("max_plan_iterations", 3)
    max_iterations = workflow_cfg.get("max_iterations", 3)

    g = StateGraph(CollaborationState)

    g.add_node("gemini_plan", make_gemini_plan_node(gemini, prompts.get("gemini_plan")))
    g.add_node("gpt_review", make_gpt_review_node(gpt, prompts.get("gpt_review")))
    g.add_node("human_approval", human_approval_node)               # 见第 4.2 节
    g.add_node("deepseek_execute", make_deepseek_execute_node(deepseek, prompts.get("deepseek_execute")))
    g.add_node("gpt_refine", make_gpt_refine_node(gpt, prompts.get("gpt_refine")))
    g.add_node("deepseek_fix", make_deepseek_fix_node(deepseek, prompts.get("deepseek_fix")))
    g.add_node("retry_exhausted_interrupt", retry_exhausted_interrupt_node)  # 见第 6.5 节

    g.add_edge(START, "gemini_plan")
    g.add_edge("gemini_plan", "gpt_review")
    g.add_edge("gpt_review", "human_approval")

    # 计划分级回环：
    # - approve        → 放行进入 DeepSeek 执行
    # - revise_partial → 保留核心路径，仅局部微调步骤后重审
    # - replan_full    → 技术路径/方向有误，推翻全量重规划
    g.add_conditional_edges(
        "human_approval",
        make_route_after_approval(max_plan_iterations),   # 见 4.2
        {
            "execute": "deepseek_execute",
            "revise_partial": "gemini_plan",
            "replan_full": "gemini_plan",
        },
    )

    g.add_edge("deepseek_execute", "gpt_refine")

    # 二次修正回环（patches 为空 且 execution.errors 为空 才算真收敛）：
    # - patches 为空 且 errors 为空 → 已达标 → END
    # - （patches 非空 或 errors 非空）且未超上限 → deepseek_fix
    # - （patches 非空 或 errors 非空）且超上限 → retry_exhausted_interrupt（二次人工中断）
    g.add_conditional_edges(
        "gpt_refine",
        make_route_after_refine(max_iterations),          # 见 4.3
        {
            "done": END,
            "fix": "deepseek_fix",
            "exhausted": "retry_exhausted_interrupt",
        },
    )
    g.add_edge("deepseek_fix", "gpt_refine")              # 修复后回 gpt_refine 复检

    # 二次中断后的决策路由：stop → END；retry_more → 回 gpt_refine 继续推进
    g.add_conditional_edges(
        "retry_exhausted_interrupt",
        route_after_exhausted,                            # 见 6.5
        {
            "stop": END,
            "retry": "gpt_refine",
        },
    )

    # 若外部在 lifespan 里统一 compile（见 4.1），可传 checkpointer=None 返回未编译 builder
    return g.compile(checkpointer=checkpointer) if checkpointer is not None else g
```

---

## 4. 人工审批 interrupt + Checkpointer 持久化

### 4.1 Checkpointer（状态持久化恢复）

LangGraph 通过 `checkpointer` 把每个节点执行后的状态快照落盘。恢复时传入相同的 `thread_id` 即可从上次中断点继续，无需重跑已完成节点。

**选型**：开发期用进程内 `MemorySaver`（重启即丢）；生产/需跨重启恢复用 SQLite 或 Postgres。**在 FastAPI 异步服务里，务必用异步版本**（`AsyncSqliteSaver` / `AsyncPostgresSaver`），否则同步 `SqliteSaver` 会在 async 事件循环里阻塞：

```python
from langgraph.checkpoint.memory import MemorySaver                        # 开发期：进程内
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver               # 本地/单机/轻量
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver           # 多 Worker / 生产

# 异步版本用 from_conn_string 构造（同步版才传 conn 对象）
# SQLite：本地文件，适合单进程服务 / 个人工作台
checkpointer = AsyncSqliteSaver.from_conn_string("./checkpoints.db")

# Postgres（单连接）：跨重启、多进程/多实例共享线程状态
checkpointer = AsyncPostgresSaver.from_conn_string(os.environ["DATABASE_URL"])
```

> **依赖与导入路径**：SQLite 需 `pip install langgraph-checkpoint-sqlite aiosqlite`，导入 `langgraph.checkpoint.sqlite.aio`；Postgres 需 `pip install langgraph-checkpoint-postgres "psycopg[binary]"`，导入 `langgraph.checkpoint.postgres.aio`。精确导入路径以所装 `langgraph-checkpoint-*` 版本为准。

**FastAPI 里必须在 lifespan 中初始化**：异步 checkpointer 是异步上下文管理器，连接生命周期绑定在 `lifespan` 内，因此加载 `config.yaml`、`await checkpointer.setup()`（建表）与 `builder.compile(checkpointer=...)` 必须在同一生命周期内完成，再把配置与编译后的图挂到 `app.state` 供请求复用：

```python
from contextlib import asynccontextmanager
import os


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    gemini, gpt, deepseek = build_models(cfg)

    backend = os.getenv("CHECKPOINTER_BACKEND", "sqlite").lower()
    builder = build_graph(gemini, gpt, deepseek, checkpointer=None, cfg=cfg)  # 只搭图，不 compile
    app.state.config = cfg

    if backend == "postgres":
        async with AsyncPostgresSaver.from_conn_string(os.environ["DATABASE_URL"]) as cp:
            await cp.setup()
            app.state.graph = builder.compile(checkpointer=cp)
            yield
    else:
        async with AsyncSqliteSaver.from_conn_string(
            os.getenv("SQLITE_PATH", "./checkpoints.db")
        ) as cp:
            await cp.setup()
            app.state.graph = builder.compile(checkpointer=cp)
            yield


app = FastAPI(lifespan=lifespan)
```

> 之后在端点里通过 `request.app.state.graph` 取图，而不是模块顶层全局变量。

**生产（高并发 / 多实例）用连接池**：单连接版 `from_conn_string` 在并发 SSE `astream` 请求下会争抢同一连接，生产应改用 `AsyncConnectionPool`，在 `lifespan` 里显式 `open()` / `wait()` 就绪、`close()` 优雅释放。`kwargs` 里的 `autocommit=True`（建表与并发写入 checkpoint 免事务未提交/DDL 锁冲突）和 `row_factory=dict_row`（与 `AsyncPostgresSaver` 内部行字段访问一致）是关键配置：

```python
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    gemini, gpt, deepseek = build_models(cfg)

    db_uri = os.environ["DATABASE_URL"]
    pool = AsyncConnectionPool(
        conninfo=db_uri,
        min_size=int(os.getenv("DB_POOL_MIN_SIZE", "2")),
        max_size=int(os.getenv("DB_POOL_MAX_SIZE", "10")),
        open=False,                       # 显式 open，避免隐式打开连不上库却延迟报错
        kwargs={"autocommit": True, "row_factory": dict_row},
    )

    await pool.open()
    await pool.wait()                     # 等待连接池就绪

    try:
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()

        builder = build_graph(gemini, gpt, deepseek, checkpointer=None, cfg=cfg)
        app.state.config = cfg
        app.state.db_pool = pool
        app.state.graph = builder.compile(checkpointer=checkpointer)
        yield
    finally:
        await pool.close()


app = FastAPI(lifespan=lifespan)
```

> **连接池调优要点**：
> - **池大小匹配并发流数**——每个运行中的 SSE `astream` 请求在读写 checkpoint 时都会向池借连接；`max_size` 应结合并发任务数与 Postgres 最大连接数设置，避免连接耗尽导致等待超时。
> - **`open=False` + 显式 `await pool.open()`**——避免 psycopg_pool 隐式打开带来的启动期连不上库却延迟报错的问题；`pool.wait()` 确保启动时池已就绪。
> - 用了连接池后，单次流式执行、`interrupt` 挂起、服务重启后 `/resume-workflow` 都复用同一个 `app.state.graph` + `thread_id`，行为一致。

### 4.2 interrupt 人工审批节点（支持分级决策）

LangGraph 的 `interrupt()` 让节点暂停并把待审载荷抛给外部。在这里，除了展示结构化的 `plan` 和 `review`，还会把 GPT 给出的 `recommended_action`（来自 `review.revision_scope`）一并呈现给人工，支持人工拍板三种动作：

- `"approve"`：放行进入 DeepSeek 执行；
- `"revise_partial"`：整体路径可行，仅局部步骤/细节需调整（回环设 `plan_mode="partial"`）；
- `"replan_full"`：技术路径或整体逻辑方向错误，推翻重规划（回环设 `plan_mode="full"`）。

```python
from langgraph.types import interrupt, Command


def human_approval_node(state: CollaborationState) -> dict:
    review = state["review"]
    recommended = {
        "none": "approve",
        "partial": "revise_partial",
        "full": "replan_full",
    }.get(review.revision_scope, "revise_partial")

    decision = interrupt({
        "stage": "human_approval",
        "question": "请审批当前计划（可选：approve 放行 / revise_partial 局部微调 / replan_full 方向重构）：",
        "recommended_action": recommended,
        "plan": state["plan"].model_dump(),          # 结构化 Plan（含 version / approach / steps）
        "review": review.model_dump(),               # 结构化 Review（含 revision_scope / issues）
    })

    action = decision.get("action")
    if not action:
        if decision.get("approved"):
            action = "approve"
        else:
            action = "replan_full" if review.revision_scope == "full" else "revise_partial"

    approved = action == "approve"
    next_plan_mode = "partial" if action == "revise_partial" else "full"

    return {
        "human_action": action,
        "human_approved": approved,
        "human_comment": decision.get("comment") or decision.get("notes", ""),
        "plan_mode": next_plan_mode,
    }


def make_route_after_approval(max_plan_iterations: int = 3):
    def route_after_approval(state: CollaborationState) -> str:
        action = state.get("human_action", "replan_full")
        if action == "approve":
            return "execute"
        if state.get("plan_iterations", 1) >= max_plan_iterations:
            return "execute"
        return "revise_partial" if action == "revise_partial" else "replan_full"
    return route_after_approval
```

**外部审批与恢复**（服务端视角）：

```python
# 运行到 human_approval 时，graph.invoke 会抛 GraphInterrupt
try:
    graph.invoke({"messages": [...]}, config)
except GraphInterrupt as e:
    pending = e.interrupts[0].value

# 1) 放行执行：
graph.invoke(Command(resume={"action": "approve", "comment": "路径清晰，按此执行"}), config)

# 2) 仅局部微调（保留主干，Gemini 仅改指定步骤）：
graph.invoke(Command(resume={"action": "revise_partial", "comment": "S2 补充幂等校验与超时时间"}), config)

# 3) 方向有误，推翻重规划：
graph.invoke(Command(resume={"action": "replan_full", "comment": "不要用轮询方案，改为事件驱动架构"}), config)
```

> 注意：`interrupt()` 需要 checkpointer 存在；没有 checkpointer 时 `invoke` 会因 `__interrupt__` 无持久化位置而失败。所以第 4.1 与 4.2 必须同时配置。

### 4.3 回环防死循环（`patches` 为空 + `execution.errors` 为空 客观兜底）

为了防止模型在产物仍有客观报错时误判「已达标」并返回空 `patches`（从而静默吞掉报错），`make_route_after_refine` 采用**双条件客观兜底**：

- 若 `force_stop` 为真 → 返回 `"done"`（进入 `END`）；
- **只有当 `revised_plan.patches` 为空 且 `execution.errors` 也为空时** → 才视为真正收敛，返回 `"done"`（进入 `END`）；
- 若存在待修补丁（`patches` 非空）**或**存在未消化报错（`execution.errors` 非空）：
  - 当前修复轮次 `iterations < limit`（`limit = max_iterations + extra_retries`）→ 返回 `"fix"`（进入 `deepseek_fix`）；
  - 当前修复轮次 `iterations >= limit` → 返回 `"exhausted"`（进入 `retry_exhausted_interrupt` 触发二次人工中断）。

```python
def make_route_after_refine(max_iterations: int = 3):
    def route_after_refine(state: CollaborationState) -> str:
        if state.get("force_stop"):
            return "done"

        revised = state.get("revised_plan")
        patches = revised.patches if revised else []

        # 最新产物报错：优先读最近修复的 remaining_errors（修复后已回写 execution.errors，二者一致），
        # 防御性地同时兜底 fallback 到 execution.errors。
        latest_fix = state.get("fix")
        execution = state.get("execution")
        errors = (
            (latest_fix.remaining_errors or "").strip()
            if latest_fix is not None
            else ((execution.errors or "").strip() if execution else "")
        )

        # 客观兜底：只有 patches 为空 且 当前产物无残留报错，才视为真正收敛
        if (not patches) and (not errors):
            return "done"

        it = state.get("iterations", 0)
        limit = max_iterations + state.get("extra_retries", 0)
        if it < limit:
            return "fix"
        return "exhausted"

    return route_after_refine
```

并在 `deepseek_fix` 里自增 `iterations`（`return {"fix": fix, "iterations": state.get("iterations", 0) + 1}`）。`max_plan_iterations` 与 `max_iterations` 均可在 `config.yaml` 的 `workflow` 下按需调整（建议 3–5）。

---

## 5. 封装为服务端点（FastAPI）

把上面编译好的图包成 HTTP 服务，DSH 插件通过 HTTP 调用它（也可以后续改成进程内直连，见第 6 节）。同步 `/approve` 端点同步支持 `action`（`approve` / `revise_partial` / `replan_full`）与兼容 `approved` 布尔入参；当人工选择微调或重规划时，图会回环到 `gemini_plan → gpt_review → human_approval` 并再次抛出 `GraphInterrupt` 返回新版本计划供二次确认。

```python
# server.py
from typing import Literal, Optional
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphInterrupt
from langgraph.types import Command

app = FastAPI()


class SubmitRequest(BaseModel):
    thread_id: str
    message: str


class ApproveRequest(BaseModel):
    thread_id: str
    action: Optional[Literal["approve", "revise_partial", "replan_full"]] = None
    approved: Optional[bool] = None   # 兼容布尔字段
    comment: Optional[str] = None


# 待审批队列：thread_id -> payload
PENDING = {}


def _format_done_response(result: dict) -> dict:
    fix = result.get("fix")
    execution = result.get("execution")
    final_output = (
        fix.final_artifact if fix else (execution.artifact if execution else None)
    )
    return {
        "status": "done",
        "result": final_output,
        "report": fix.model_dump() if fix else (execution.model_dump() if execution else None),
    }


@app.post("/submit")
async def submit(req: SubmitRequest, request: Request):
    graph = request.app.state.graph
    config = {"configurable": {"thread_id": req.thread_id}}
    try:
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content=req.message)]}, config
        )
        return _format_done_response(result)
    except GraphInterrupt as e:
        payload = e.interrupts[0].value
        PENDING[req.thread_id] = payload
        return {"status": "pending_approval", "payload": payload}


@app.post("/approve")
async def approve(req: ApproveRequest, request: Request):
    graph = request.app.state.graph
    config = {"configurable": {"thread_id": req.thread_id}}
    resume_payload = {
        "action": req.action,
        "approved": req.approved,
        "comment": req.comment or "",
    }
    try:
        result = await graph.ainvoke(Command(resume=resume_payload), config)
        PENDING.pop(req.thread_id, None)
        return _format_done_response(result)
    except GraphInterrupt as e:
        payload = e.interrupts[0].value
        PENDING[req.thread_id] = payload
        return {"status": "pending_approval", "payload": payload}


@app.get("/state/{thread_id}")
async def get_state(thread_id: str, request: Request):
    graph = request.app.state.graph
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    return {"next": snapshot.next, "values": snapshot.values}
```

**`/health` 健康检查端点**（配合连接池，见 4.1）：主动校验连接池连通性并暴露池统计，供容器编排/反向代理探针识别。注意 `pool.get_stats()` 只读计数器，必须叠加 `await pool.check()` 才能真正验证数据库可达并顺手剔除失效空闲连接：

```python
@app.get("/health")
async def health_check(request: Request):
    pool = getattr(request.app.state, "db_pool", None)
    if pool is None or getattr(pool, "closed", False):
        return JSONResponse(status_code=503, content={
            "status": "unhealthy", "database": "pool_not_initialized_or_closed"})

    try:
        await pool.check()          # 主动验证连接可用，剔除失效空闲连接
        stats = pool.get_stats()
        size = stats.get("pool_size", 0)
        available = stats.get("pool_available", 0)
        return {
            "status": "healthy",
            "database": "connected",
            "pool": {
                "size": size,
                "available": available,
                "in_use": max(0, size - available),
                "min_size": stats.get("pool_min", pool.min_size),
                "max_size": stats.get("pool_max", pool.max_size),
                "requests_waiting": stats.get("requests_waiting", 0),
            },
        }
    except Exception as exc:
        return JSONResponse(status_code=503, content={
            "status": "unhealthy", "database": "check_failed", "detail": str(exc)})
```

> 监控要点：`available` 长期为 0 且 `requests_waiting` 持续上升，说明连接池上限偏紧或单次节点阻塞过长——需调大 `DB_POOL_MAX_SIZE` 或优化节点耗时操作。生产对外只返回精简状态，详细异常只进日志。

**启动**：

```bash
pip install fastapi uvicorn
uvicorn server:app --host 127.0.0.1 --port 8000
```

> 若链路还需「二次修正回环」的人工介入，可在 `gpt_refine` 与 `deepseek_fix` 之间同样插入一个 `interrupt` 审批节点，逻辑复用 `human_approval_node`。

---

## 6. 流式事件推送：让 DSH 看到「流转」而非只等结果

第 5 节的 `/submit` 是**同步阻塞**接口——DSH 在跑完整个图之前只能干等，最后一次性拿到结果。这对短任务够用，但**看不到「Gemini 规划中 → GPT 审核中 → 局部微调中 → DeepSeek 执行中 → …」的流转过程**，人工审批卡点也无法在过程中弹出。要解决，核心是把 LangGraph 的 `astream` 事件流翻译成 SSE，DSH 边跑边收。

### 6.1 三层流转架构

```text
LangGraph 子图（astream: updates + custom + messages）
        │
        ▼
流式桥接 / 插件适配器（过滤噪音、统一事件协议、透传 SSE/WS）
        │
        ▼
DSH（更新阶段提示、展示中间产物、写文件/Diff、触发人工审批卡点）
```

- **LangGraph 层**：`astream(..., stream_mode=["updates", "custom", "messages"])` 产出三类事件——`updates`（节点完成的状态增量）、`custom`（节点用 `get_stream_writer()` 主动上报的阶段/摘要）、`messages`（逐 Token 流）。
- **适配层**：把原始 chunk 归一化成 DSH 易消费的事件（`progress` / `node_done` / `interrupt` / `done` / `error`）。
- **DSH 展示层**：主对话区显示当前阶段与关键摘要；工作区/编辑器查看落盘文件或 Diff；遇到 `interrupt` 弹出审批入口（预选 GPT 推荐的 `approve` / `revise_partial` / `replan_full`）。

### 6.2 节点内主动上报（`get_stream_writer`）

在节点里用 `get_stream_writer()` 推「阶段开始（含当前规划模式） / 阶段结束 + 关键摘要」，而不是把每个 Token 都往外推：

```python
from langgraph.config import get_stream_writer


def make_gemini_plan_node(model, prompt_cfg: dict | None = None):
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get("system", "你是资深方案规划师。")
    structured = model.with_structured_output(Plan)

    def gemini_plan_node(state: CollaborationState) -> dict:
        writer = get_stream_writer()
        mode = state.get("plan_mode", "full")
        mode_label = "局部微调" if (state.get("plan") and mode == "partial") else "全量规划"
        writer({"stage": "gemini_plan", "summary": f"正在执行{mode_label}并生成结构化方案..."})

        last = state["messages"][-1]
        plan: Plan = structured.invoke(
            _build_messages(system_prompt, f"需求：{getattr(last, 'content', str(last))}")
        )
        writer({
            "stage": "gemini_plan",
            "summary": f"方案 v{plan.version}（{mode_label}）已生成",
            "preview": plan.model_dump(),
        })
        return {"plan": plan}
    return gemini_plan_node
```

> 导入路径已核实：`get_stream_writer` 从 `langgraph.config` 导入（见 [reference.langchain.com/python/langgraph/config/get_stream_writer](https://reference.langchain.com/python/langgraph/config/get_stream_writer)）。`writer()` 只在 `stream_mode` 含 `"custom"` 时才产生输出，`invoke` 时是 no-op，因此不影响第 5 节的同步端点。

### 6.3 FastAPI SSE 端点：抽公共生成器 + `/resume-workflow`

把 `astream` 的 `updates` + `custom` 事件转成 SSE。关键是把「事件生成」抽成一个公共 helper（`stream_graph_events`），这样 `/stream-workflow`（首次启动）和 `/resume-workflow`（中断后恢复，无论是放行还是局部微调/方向重构后的再次中断）复用同一套 `updates` / `custom` / `interrupt` 检测逻辑：

```python
import json
from typing import Any
from fastapi import Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langgraph.types import Command


class StartRequest(BaseModel):
    thread_id: str
    message: str


class ResumeRequest(BaseModel):
    thread_id: str
    resume: dict[str, Any]  # 例如 {"action": "revise_partial", "comment": "..."}


async def stream_graph_events(graph, graph_input: Any, thread_id: str):
    """把一次 astream 的 chunk 序列化为 SSE 事件帧。

    /stream-workflow 传初始输入；/resume-workflow 传 Command(resume=...)
    复用同一生成器，从 checkpointer 的断点继续，剩余节点事件照常推送。
    """
    config = {"configurable": {"thread_id": thread_id}}
    interrupted = False
    try:
        async for chunk in graph.astream(
            graph_input,
            config=config,
            stream_mode=["updates", "custom"],
            version="v2",
        ):
            event_type = chunk["type"]
            data = chunk["data"]

            if event_type == "custom":
                yield f"event: progress\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

            elif event_type == "updates":
                if "__interrupt__" in data:
                    interrupted = True
                    for intr in data["__interrupt__"]:
                        payload = intr.value if hasattr(intr, "value") else intr
                        yield f"event: interrupt\ndata: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"
                    continue

                for node_name, state_delta in data.items():
                    yield (f"event: node_done\ndata: "
                           f"{json.dumps({'node': node_name, 'delta': state_delta}, ensure_ascii=False, default=str)}\n\n")

        if not interrupted:
            yield f"event: done\ndata: {json.dumps({'status': 'completed'})}\n\n"
    except Exception as exc:
        yield f"event: error\ndata: {json.dumps({'message': str(exc)})}\n\n"


@app.post("/stream-workflow")
async def stream_workflow(req: StartRequest, request: Request):
    initial_input = {"messages": [HumanMessage(content=req.message)]}
    return StreamingResponse(
        stream_graph_events(request.app.state.graph, initial_input, req.thread_id),
        media_type="text/event-stream",
    )


@app.post("/resume-workflow")
async def resume_workflow(req: ResumeRequest, request: Request):
    return StreamingResponse(
        stream_graph_events(request.app.state.graph, Command(resume=req.resume), req.thread_id),
        media_type="text/event-stream",
    )
```

> **`version="v2"` 与 chunk 结构**：v2 下每个 chunk 是 `{"type": ..., "data": ...}`，`type` 取 `custom`/`updates`/`messages`/`values` 之一，是当前文档化的流式输出格式（见 [Stream output format (v2)](https://docs.langchain.com/oss/python/langgraph/streaming)）。`messages` 模式会逐 Token 推，工程/状态流转场景优先用 `custom` + `updates`，避免刷屏。

> **恢复流程的两个关键点**：
> 1. **区分 interrupt 与正常 done**——节点调用 `interrupt()` 时，本轮流式应发 `event: interrupt` 且**不要提前发 `event: done`**，否则前端会误以为整个任务已结束。等 `/resume-workflow` 把后续节点跑完且不再触发新 interrupt，才发 `done`。
> 2. **thread_id 必须完全一致**——`Command(resume=...)` 依赖 checkpointer 按 `config["configurable"]["thread_id"]` 找回挂起时的图状态与待恢复节点；thread_id 传错会导致恢复失败或找不到状态。

### 6.4 人工审批的中断事件如何流式化

`interrupt()` 在 `astream` 下会以 `__interrupt__` 事件形式出现在 `updates` 里。落地做法（已体现在 6.3 的 `stream_graph_events`）：

- 在生成器里检测 `__interrupt__` 键，`yield` 一条 `event: interrupt`，把待审 `plan`、`review`（含 `revision_scope`）与 `recommended_action` 载荷带给前端；
- DSH 端收到 `interrupt` 后渲染分级审批卡片（默认高亮推荐动作：**放行执行** / **局部微调** / **方向重构**）；
- 用户拍板后 `POST /resume-workflow`（`{thread_id, resume: {action, comment}}`），服务端包成 `Command(resume=...)` 继续；若选了 `revise_partial` 或 `replan_full`，Gemini 修订并经 GPT 复审后会再次发 `event: interrupt`，形成自然的多轮断点恢复闭环。

### 6.5 二次修正回环的「二次中断」（修复次数耗尽或仍有未消化报错）

当「GPT 优化规划 → DeepSeek 修复」回环把修复次数耗尽仍未收敛（即 `patches` 非空 **或** `execution.errors` 非空，且 `iterations >= limit`）时，应触发**第二次 interrupt** 把决策权交还人工，而非静默结束或死循环。该节点与路由已挂载进第 3.5 节的 `build_graph` 中：

1. **客观兜底收敛**：仅当 `revised_plan.patches` 为空 **且** 最新产物报错为空时，视为已达标直接路由到 `"done"`（`END`）；
2. **未超上限继续修复**：当 `patches` 非空 **或** 最新产物报错非空，且 `iterations < limit` 时，路由到 `"fix"`（`deepseek_fix` → `gpt_refine`）；
3. **达上限触发二次 interrupt**：当 `patches` 非空 **或** 最新产物报错非空，且 `iterations >= limit` 时，路由到 `"exhausted"`（`retry_exhausted_interrupt`）触发 `interrupt`，把当前方案、补丁数、最新 `errors` 与已尝试次数交还人工决定 `action: "retry_more"`（调大上限再试）或 `action: "stop"`（终止交付）。

```python
from langgraph.types import interrupt


def retry_exhausted_interrupt_node(state: CollaborationState) -> dict:
    writer = get_stream_writer()
    writer({"stage": "gpt_refine", "summary": f"修复已达上限（{state.get('iterations', 0)} 次），等待人工决策..."})

    revised = state.get("revised_plan")
    patches_count = len(revised.patches) if revised else 0
    # 最新产物报错：优先 fix.remaining_errors，回退 execution.errors（修复后二者一致）
    latest_fix = state.get("fix")
    latest_error = (
        (latest_fix.remaining_errors or "")
        if latest_fix is not None
        else (state["execution"].errors if state.get("execution") else "")
    )

    human_cmd = interrupt({
        "stage": "gpt_refine",
        "prompt": f"仍有 {patches_count} 个待修补丁或未消化报错且修复次数已达上限，请选择继续追加一轮修复或终止任务",
        "draft": state["plan"].model_dump(),
        "remaining_patches": [p.model_dump() for p in (revised.patches if revised else [])],
        "error": latest_error,
        "iterations": state.get("iterations", 0),
    })

    if str(human_cmd.get("action", "stop")).lower() == "retry_more":
        return {"extra_retries": state.get("extra_retries", 0) + int(human_cmd.get("extra_retries", 1))}
    return {"force_stop": True}


def route_after_exhausted(state: CollaborationState) -> str:
    return "stop" if state.get("force_stop") else "retry"
```

> **计数器语义**：`iterations` 只在进入 `deepseek_fix` 时递增；耗尽后人工选择「再试一轮」时只累加 `extra_retries`（不直接改 `iterations`），随后回到 `gpt_refine` 若仍未收敛则再次进入 `deepseek_fix` 时 `iterations` 才自然 +1，计数语义保持一致。
>
> **二次中断由真实补丁/客观报错触发，而非硬编码模拟**：生产里 `revised_plan.patches` 与最新产物报错（`fix.remaining_errors` / 已回写的 `execution.errors`）应由真实的模型复核与执行结果决定，不要在节点里硬编码 `still_failing` 来凑中断。

### 6.6 推送粒度与断线重连

- **粒度**：只推「节点切换 + 关键结论/报错 + 文件路径 + 最终产物」；长文本细节落盘或折叠，不推逐字 Token。
- **持久化**：生产用 `AsyncSqliteSaver`/`AsyncPostgresSaver`（在 lifespan 里 `setup()` 并 compile，见 4.1），每次运行分配独立 `thread_id`；SSE 断开后凭 `thread_id` 从最新 checkpoint 续查状态或恢复执行。

### 6.7 TypeScript 客户端消费 SSE（DSH 插件 `client.js`）

DSH 插件客户端读 SSE 时，用 `fetch` + `ReadableStream` 解析比原生 `EventSource` 更灵活（原生 `EventSource` 只支持 GET，且无法方便地在 interrupt 时携带 `threadId` 发 POST 恢复）。这里同步更新 `InterruptPayload` 与 `HarnessAdapter` 以支持分级审批动作（`approve` / `revise_partial` / `replan_full` / `retry_more` / `stop`）：

```ts
export type HarnessStage =
  | "gemini_plan" | "gpt_review" | "human_approval"
  | "deepseek_execute" | "gpt_refine" | "deepseek_fix";

export type HumanDecisionAction =
  | "approve"
  | "revise_partial"
  | "replan_full"
  | "retry_more"
  | "stop";

export interface InterruptPayload {
  stage: HarnessStage;
  question?: string;
  prompt?: string;
  recommended_action?: HumanDecisionAction;
  plan?: unknown;
  review?: unknown;
  draft?: unknown;
  remaining_patches?: unknown[];
  error?: string;
  iterations?: number;
}

export interface HarnessAdapter {
  setStage(stage: HarnessStage, summary: string): void;   // 驱动顶栏/进度条
  upsertArtifact(key: string, content: unknown): void;    // 驱动工作区/结果卡片（原地更新）
  onError(message: string): void;
  onComplete(): void;
  requestHumanInput(threadId: string, payload: InterruptPayload):
    Promise<{ action: HumanDecisionAction; comment?: string; notes?: string; extra_retries?: number }>;
}

async function consumeSseStream(
  response: Response,
  threadId: string,
  adapter: HarnessAdapter,
  onInterrupt: (payload: InterruptPayload) => Promise<void>,
) {
  if (!response.ok || !response.body) {
    throw new Error(`Stream request failed with status ${response.status}`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let currentEvent = "message";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";   // 保留不完整的最后一行

    for (const rawLine of lines) {
      const line = rawLine.trimEnd();
      if (line === "") { currentEvent = "message"; continue; }  // 空行 = 帧结束
      if (line.startsWith("event:")) { currentEvent = line.slice(6).trim(); continue; }
      if (!line.startsWith("data:")) continue;

      const data = JSON.parse(line.slice(5).trim());
      if (currentEvent === "progress") {
        adapter.setStage(data.stage, data.summary ?? "");
      } else if (currentEvent === "node_done") {
        adapter.upsertArtifact(data.node, data.delta ?? {});
      } else if (currentEvent === "interrupt") {
        await onInterrupt(data as InterruptPayload);
      } else if (currentEvent === "error") {
        adapter.onError(data.message ?? "Unknown workflow error");
        return;
      } else if (currentEvent === "done") {
        adapter.onComplete();
        return;
      }
    }
  }
}

export async function runHarnessWorkflow(
  baseUrl: string, threadId: string, task: string, adapter: HarnessAdapter,
) {
  // 中断恢复是「递归续读流」，不是重开新任务（支持多轮局部微调/重规划/二次中断）
  const handleInterrupt = async (payload: InterruptPayload) => {
    adapter.setStage(payload.stage ?? "human_approval", "等待人工分级确认...");
    const decision = await adapter.requestHumanInput(threadId, payload);
    const resumeResp = await fetch(`${baseUrl}/resume-workflow`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ thread_id: threadId, resume: decision }),
    });
    await consumeSseStream(resumeResp, threadId, adapter, handleInterrupt);
  };

  const startResp = await fetch(`${baseUrl}/stream-workflow`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ thread_id: threadId, message: task }),
  });
  await consumeSseStream(startResp, threadId, adapter, handleInterrupt);
}
```

> **两个关键消费细节**：
> 1. **中断恢复是递归续读，不是重开新任务**——收到 `interrupt` 后暂停当前流，拿到人工反馈后 `POST /resume-workflow` 带同一 `threadId`，LangGraph 从 checkpoint 恢复并继续吐剩余 SSE（若选了 `revise_partial` / `replan_full` 再次命中审批点，或修复耗尽触发二次中断，递归调用 `handleInterrupt` 即可）。
> 2. **「流转状态」与「产物」分槽展示**——`setStage` 驱动顶栏/进度条；`upsertArtifact` 驱动工作区面板/Diff/结果卡片（`plan` 版本升级时原地更新）。

> **DSH 侧的渲染约束**：`HarnessAdapter` 的 `setStage`/`upsertArtifact` 落到 DSH 具体 slot 时，要按 DSH 的 `ctx.slots.inject` / `ctx.uiConversation` 机制实现，**不能用裸 DOM / iframe**，样式用 `--dsw-alias-*` token——这是 DSH 插件规范（`references/practices.md`）的硬约束，见第 7 节。

---

## 7. 接入 DSH 插件体系

DSH（DeepSeek Harness）插件是一个 **bundle**：普通 npm 包，`package.json` 里声明 `dsh.bundle.patch`，通过 YAML patch（`cordis.patch.yml`）把插件条目插入到 Cordis 插件体系。插件 `index.js` 导出 `apply(ctx, config)` 函数（或默认导出一个 Service 类）。

### 7.1 两种接入方式选择

| 方式 | 适用场景 | 优点 | 代价 |
|---|---|---|---|
| **A. HTTP 端点桥接** | 快速接入、Python 服务独立部署 | 改动最小，Python 生态完整 | 多一跳网络，需另起 Python 进程 |
| **B. 进程内直连（Node 子进程）** | 无独立 Python 服务 | 单进程管理 | 需在插件里 spawn Python 子进程 |

**推荐先做 A**：把第 5 节的 FastAPI 服务作为「能力后端」，DSH 插件只做「工具封装 + 会话/审批 UI」。后续可平滑迁移到 B（把 `server.py` 作为子进程由插件拉起）。

### 7.2 插件目录结构

```text
dslg-plugin/
├── package.json
├── cordis.patch.yml
├── index.js              # Host 端：注册 Agent 工具
├── client.js             # Client 端：分级审批 UI（可选）
├── locale/
│   ├── en.json
│   └── zh.json
├── icon.svg
└── docs/
    └── DETAIL.md
```

### 7.3 `package.json`

```json
{
  "name": "@local/langgraph-collab",
  "version": "1.0.0",
  "private": true,
  "type": "module",
  "exports": {
    ".": "./index.js",
    "./client": "./client.js",
    "./locale/*.json": "./locale/*.json",
    "./icon": "./icon.svg"
  },
  "files": ["index.js", "client.js", "cordis.patch.yml", "locale/*.json", "docs", "icon.svg"],
  "dsh": {
    "bundle": { "patch": "./cordis.patch.yml" },
    "client": {
      "platform": "web",
      "immediately": true,
      "inject": ["@deepseek-ai/dsh-client-ui-conversation"]
    }
  }
}
```

### 7.4 `cordis.patch.yml`

```yaml
- insert:
    - id: langgraph-collab
      name: '@local/langgraph-collab'
      config:
        endpoint: 'http://127.0.0.1:8000'
```

### 7.5 `index.js`：把链路封装为 Agent 可调工具

同步升级 `langgraph_collab_approve` 工具参数，支持传入分级动作 `action`（`approve` 放行 / `revise_partial` 局部微调 / `replan_full` 方向重构）：

```js
/** Host 端：把 LangGraph 协作链路暴露为 Agent 工具，并在审批时暂停等待分级决策。 */
export function apply(ctx, config) {
  const endpoint = config?.endpoint ?? 'http://127.0.0.1:8000'

  // 1) 注册「发起协作任务」工具
  ctx.tools.register({
    name: 'langgraph_collab_submit',
    description: '把任务交给 Gemini→GPT→DeepSeek 多模型协作链路执行',
    parameters: {
      type: 'object',
      properties: {
        thread_id: { type: 'string', description: '任务唯一标识，用于恢复/续跑' },
        message: { type: 'string', description: '任务需求描述' },
      },
      required: ['thread_id', 'message'],
    },
    async execute(args) {
      const res = await fetch(`${endpoint}/submit`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(args),
      })
      return res.json()
    },
  })

  // 2) 注册「人工分级审批」工具
  ctx.tools.register({
    name: 'langgraph_collab_approve',
    description: '对协作链路中断的计划进行人工审批：支持放行（approve）、局部微调（revise_partial）或推翻方向重构（replan_full）',
    parameters: {
      type: 'object',
      properties: {
        thread_id: { type: 'string', description: '待审批任务的 thread_id' },
        action: {
          type: 'string',
          enum: ['approve', 'revise_partial', 'replan_full'],
          description: '审批决策：approve=放行执行；revise_partial=主干正确仅局部微调步骤；replan_full=技术路径或逻辑有误需全量重规划',
        },
        comment: { type: 'string', description: '审批意见、局部修改点或重构方向要求' },
      },
      required: ['thread_id', 'action'],
    },
    async execute(args) {
      const res = await fetch(`${endpoint}/approve`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(args),
      })
      return res.json()
    },
  })
}
```

> **DSH 工具注册方式以运行时的 `cordis_inspect_query`（`Tools` Service）为准**。上面的 `ctx.tools.register({ name, description, parameters, execute })` 是工具定义的通用形态；不同 DSH 版本的精确签名（是否 `schema` 字段、是否 `async` 返回 `{ content }`）需在安装后通过运行时检查确认。

### 7.6 审批中断如何「回传」给 DSH 会话

DSH 的工具执行是「Agent 调用 → 工具返回」。当 `submit` 返回 `{status: "pending_approval", payload}` 时：

1. Agent 拿到 `pending_approval` 状态，把 `payload` 里的计划内容（含 `approach`、`steps`）、GPT 审核问题及推荐动作 `recommended_action` 呈现给用户（或由插件 Client 端 `client.js` 渲染分级审批卡片）；
2. 用户选择**放行**、**局部微调**或**方向重构**并填写意见后，Agent 调用 `langgraph_collab_approve`，插件 `POST /approve`；
3. 若选 `revise_partial` 或 `replan_full`，后端重新修订计划并复审后再次返回 `pending_approval` 供确认；若选 `approve`，则从断点继续执行完整条链路并返回最终产物。

### 7.7 安装

```bash
# 在插件目录外，用 plugin_manager 安装本地目录
# （DSH 桌面端：Plugins → Add plugin → 选择 dslg-plugin 目录）
```

按 DSH 规范，安装走 `plugin_manager` 的 `action: install_bundle`，`target` 为插件目录绝对路径；不要手写 profile 的 `package.json` 或 `cordis.patch.yml`。安装后检查 `application: applied` 与 `warnings`，确认新工具行生效。

---

## 8. 运行与验证

### 8.1 完整启动顺序

```bash
# 1) 将 backend/config.yaml 中的模型占位名替换为实际可用模型名，并按需调整 temperature、回环上限与 system 提示词

# 2) 启动 Python 协作后端（第 5 节）
uvicorn server:app --host 127.0.0.1 --port 8000

# 3) 安装并启用 DSH 插件（第 7 节）

# 4) 在 DSH 会话中测试：
#    - 让 Agent 调用 langgraph_collab_submit 发起任务
#    - 确认返回 pending_approval 并呈现计划与推荐动作
#    - 人工选择 approve / revise_partial / replan_full 后调用 langgraph_collab_approve 续跑

# 5) 想看阶段流转时，走 /stream-workflow SSE 端点（第 6 节）
```

### 8.2 验证清单

- [ ] `backend/config.yaml` 中已替换为实际可用模型名，`temperature` 与 `prompts.*.system` 能正常生效；
- [ ] `gemini_plan` 产出合法 `Plan`（含 `version`、`goal`、`approach`、`steps[].step_id`、`acceptance`、`risks`、`revision_notes`），Pydantic 校验通过；
- [ ] `gpt_review` 产出合法 `Review`，`approved` 与 `revision_scope`（`none` / `partial` / `full`）符合预期；
- [ ] `human_approval` 处 `GraphInterrupt` 正常抛出，payload 携带序列化后的 `plan`、`review` 与 `recommended_action`；`/state/{thread_id}` 能看到 `next` 停在审批节点；
- [ ] 分级计划回环生效：`revise_partial` 保留主干与未受影响步骤并递增 `version`，`replan_full` 推翻方向重规划，且均**不重跑**已完成的执行节点；
- [ ] 放行后 `deepseek_execute` 产出合法 `ExecutionReport`（含 `artifact`、`logs`、`errors`）并接收 `human_comment`；
- [ ] `gpt_refine` 产出合法 `RevisedPlan`，并携带上一轮修复上下文；仅当 `patches` 为空 **且** 最新产物报错（`fix.remaining_errors` / 已回写的 `execution.errors`）也为空时才路由到 `END`；
- [ ] 当 `gpt_refine` 误返回空 `patches` 但最新产物仍有报错时，`make_route_after_refine` 能客观兜底拦截并继续走修复或二次中断，不会静默 `END`；
- [ ] `deepseek_fix` 产出合法 `FixReport`（含 `final_artifact`、`changelog`、`remaining_errors`、`verified_clean`），修复完成后把 `remaining_errors` 回写 `execution.errors`（已修复则置空），`iterations` 达到上限时路由到 `retry_exhausted_interrupt` 触发二次中断；
- [ ] 二次中断后，`action: "retry_more"` 能累加 `extra_retries` 再试一轮，`action: "stop"` 能终止交付；
- [ ] 服务重启后，用同一 `thread_id` 能恢复未完成链路（SQLite/Postgres checkpointer）；
- [ ] `/stream-workflow` SSE 端能按 `progress`/`node_done` 顺序推出各阶段，DSH 端能看到阶段流转而非只等结果；
- [ ] `interrupt` 时发 `event: interrupt` 且不发 `event: done`；`/resume-workflow` 用同一 `thread_id` 续跑且不重跑前面节点；
- [ ] `/health` 返回 200 且连接池统计正确；断开数据库后返回 503；
- [ ] DSH 侧工具注册成功，分级审批过程记录在会话日志中，可 fork/replay。

### 8.3 常见坑

1. **`interrupt` 必须配 checkpointer**，否则报错；
2. **`resume` 必须用同一个 `thread_id`**，否则会新开一次执行；
3. **回环必须有出口**（`max_plan_iterations` / `max_iterations` + `extra_retries` 上限，或 `patches` 为空且最新产物报错为空的终态），否则无限循环；
4. **别把收敛终态完全交给模型主观 `patches=[]`**——叠加 `not patches and not current_errors` 客观兜底并在 `gpt_refine` 系统提示词与节点提示词中明确「报错非空时不得返回空 `patches`」，防止报错被静默吞掉；
5. **配置里的模型名是示例值**——`gemini-4.0`、`gpt-6.2` 为占位示例，部署前务必替换为实际可用模型 ID，否则会报 `NOT_FOUND`；
6. **`with_structured_output` 依赖模型的 function-calling / structured-output 能力**——若某模型不支持，会退化为自由文本并抛 schema 校验错误，需配置容错处理策略；
7. **`get_stream_writer` 只在 `stream_mode` 含 `"custom"` 时才有输出**——`invoke` 时是 no-op，所以想看到流转必须走 `astream`；
8. **`messages` 流式模式逐 Token 推，容易刷屏**——工程/状态流转场景优先 `updates` + `custom`；
9. **DeepSeek 接入**用 OpenAI 兼容端点时，`base_url` 要指向 `https://api.deepseek.com`；
10. **密钥不要写进插件 config 或提交到仓库的 `config.yaml`**——用环境变量或 DSH 的 `ctx.credentials.modifyRecord()` 存 Secret；
11. **interrupt 时不要提前发 `done`**——否则前端误判任务已结束，不再等 `/resume-workflow`；
12. **恢复必须用同一 `thread_id` 且 `Command(resume=...)`**——thread_id 传错会找不到断点状态，重新 `invoke` 初始输入会重跑整个图；
13. **二次中断要由真实补丁/客观报错触发**——不要在节点里硬编码 `still_failing` 模拟失败来凑中断；
14. **`iterations` 只在进 `deepseek_fix` 时递增**——耗尽后「再试一轮」只累加 `extra_retries`，别在 interrupt 节点里直接改 `iterations`，否则计数语义错乱；
15. **FastAPI 异步服务别用同步 `SqliteSaver`/`PostgresSaver`**——会阻塞 async 事件循环；用 `AsyncSqliteSaver`/`AsyncPostgresSaver`，并在 `lifespan` 里 `await checkpointer.setup()` + `compile`，挂到 `app.state`；
16. **异步 checkpointer 必须用 `from_conn_string` 且 `async with` 管理生命周期**——`setup()` 建表只能在连接存活期内调用一次，图编译也必须在同一 `lifespan` 上下文内完成；
17. **生产并发别用单连接 Postgres saver**——改用 `AsyncConnectionPool`，务必 `open=False` + 显式 `await pool.open()/wait()`，`kwargs` 配 `autocommit=True` + `row_factory=dict_row`，`max_size` 匹配并发流数，否则连接争抢/耗尽；
18. **`/health` 别只读 `get_stats()`**——计数器不能证明数据库可达；叠加 `await pool.check()` 才能真实验证连通并剔除失效空闲连接，异常时返回 503 让探针摘流量。
19. **修复后务必回写报错快照**——`deepseek_fix` 产出新产物后，若不把 `fix.remaining_errors` 回写到 `execution.errors`（已修复则置空），旧执行报错会变成「过期历史遗留」，让 `route_after_refine` 误判未收敛而无限返工；`gpt_refine`/`route_after_refine` 读报错时优先 `fix.remaining_errors`，与 `execution.errors` 语义保持一致。

### 8.4 端到端冒烟测试（httpx 异步）

下面脚本验证 `/health` → `/stream-workflow` 首次 interrupt → 分级审批（支持 `revise_partial` / `replan_full` / `approve`） → `/resume-workflow` 恢复直到 `done`（或二次 interrupt 再停止）的全链路，每次用独立 `thread_id` 避免与历史 checkpoint 混淆：

```python
# test_workflow_e2e.py
import asyncio
import json
import uuid
import httpx

BASE_URL = "http://127.0.0.1:8000"


async def read_sse_until_pause_or_end(client, method, path, payload):
    """发起 SSE 请求并收集事件，遇到 interrupt/done/error 后返回。"""
    events = []
    current_event = "message"
    data_lines = []

    async with client.stream(method, f"{BASE_URL}{path}", json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if line == "":
                if data_lines:
                    parsed = json.loads("\n".join(data_lines))
                    events.append({"event": current_event, "data": parsed})
                    print(f"[{current_event}] {parsed}")
                    if current_event in {"interrupt", "done", "error"}:
                        break
                current_event = "message"
                data_lines = []
                continue
            if line.startswith("event:"):
                current_event = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:"):].strip())
    return events


async def main():
    thread_id = f"e2e-{uuid.uuid4().hex[:8]}"
    async with httpx.AsyncClient(timeout=30.0) as client:
        # 1. 健康检查
        health = await client.get(f"{BASE_URL}/health")
        print("Health:", health.status_code, health.json())
        health.raise_for_status()

        # 2. 启动工作流，期待首次 interrupt（计划审批）
        start = await read_sse_until_pause_or_end(
            client, "POST", "/stream-workflow",
            {"thread_id": thread_id,
             "message": "实现高并发订单扣减并补充单元测试"})
        assert any(e["event"] == "interrupt" for e in start), "未收到 interrupt"

        # 3. 先做一次局部微调（revise_partial），验证回环后会再次停在审批节点
        partial = await read_sse_until_pause_or_end(
            client, "POST", "/resume-workflow",
            {"thread_id": thread_id,
             "resume": {"action": "revise_partial", "comment": "S2 补充分布式锁超时与幂等键"}})
        assert any(e["event"] == "interrupt" for e in partial), "局部微调后应再次进入人工审批"

        # 4. 审批放行（approve），继续执行与复核/修复
        resume = await read_sse_until_pause_or_end(
            client, "POST", "/resume-workflow",
            {"thread_id": thread_id,
             "resume": {"action": "approve", "comment": "微调后方案通过，放行执行"}})

        # 5. 若触发二次 interrupt（修复耗尽或仍存报错），发停止指令收尾
        if any(e["event"] == "interrupt" for e in resume):
            final = await read_sse_until_pause_or_end(
                client, "POST", "/resume-workflow",
                {"thread_id": thread_id,
                 "resume": {"action": "stop", "comment": "冒烟验证结束"}})
            assert any(e["event"] == "done" for e in final), "二次恢复后应 done"
        else:
            assert any(e["event"] == "done" for e in resume), "恢复后应 done"
        print("端到端验证通过！")


if __name__ == "__main__":
    asyncio.run(main())
```

### 8.5 pytest 进程内测试（ASGITransport + lifespan）

使用 `httpx.ASGITransport(app=app)` 在内存里测试 FastAPI 应用，并在 fixture 中进入 `async with app.router.lifespan_context(app)` 确保配置加载、连接池/建表与图编译完整执行：

```python
# test_workflow_api.py
import json
import uuid
import httpx
import pytest

from server import app


async def collect_sse_until_pause_or_end(client, method, path, payload):
    events, current_event, data_lines = [], "message", []
    async with client.stream(method, path, json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if line == "":
                if data_lines:
                    parsed = json.loads("\n".join(data_lines))
                    events.append({"event": current_event, "data": parsed})
                    if current_event in {"interrupt", "done", "error"}:
                        break
                current_event, data_lines = "message", []
                continue
            if line.startswith("event:"):
                current_event = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:"):].strip())
    return events


@pytest.fixture
async def api_client():
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver", timeout=30.0
        ) as client:
            yield client


@pytest.mark.asyncio
async def test_health_endpoint(api_client):
    resp = await api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["database"] == "connected"
    assert body["pool"]["size"] >= 1


@pytest.mark.asyncio
async def test_workflow_partial_revision_and_approve(api_client):
    thread_id = f"pytest-{uuid.uuid4().hex[:8]}"
    start = await collect_sse_until_pause_or_end(
        api_client, "POST", "/stream-workflow",
        {"thread_id": thread_id, "message": "实现高并发订单扣减并补充单元测试"})
    interrupts = [e for e in start if e["event"] == "interrupt"]
    assert len(interrupts) == 1
    assert interrupts[0]["data"]["stage"] == "human_approval"

    partial = await collect_sse_until_pause_or_end(
        api_client, "POST", "/resume-workflow",
        {"thread_id": thread_id,
         "resume": {"action": "revise_partial", "comment": "补充并发锁超时与幂等键"}})
    assert any(e["event"] == "interrupt" for e in partial)

    resume = await collect_sse_until_pause_or_end(
        api_client, "POST", "/resume-workflow",
        {"thread_id": thread_id,
         "resume": {"action": "approve", "comment": "放行执行"}})
    if any(e["event"] == "interrupt" for e in resume):
        final = await collect_sse_until_pause_or_end(
            api_client, "POST", "/resume-workflow",
            {"thread_id": thread_id, "resume": {"action": "stop", "comment": "测试结束"}})
        assert any(e["event"] == "done" for e in final)
    else:
        assert any(e["event"] == "done" for e in resume)


@pytest.mark.asyncio
async def test_workflow_full_replan_then_stop(api_client):
    thread_id = f"pytest-replan-{uuid.uuid4().hex[:8]}"
    start = await collect_sse_until_pause_or_end(
        api_client, "POST", "/stream-workflow",
        {"thread_id": thread_id, "message": "重构支付回调处理逻辑"})
    assert any(e["event"] == "interrupt" for e in start)

    replan = await collect_sse_until_pause_or_end(
        api_client, "POST", "/resume-workflow",
        {"thread_id": thread_id,
         "resume": {"action": "replan_full", "comment": "改为异步消息队列削峰与幂等对账"}})
    assert any(e["event"] == "interrupt" for e in replan)
```

### 8.6 模型依赖注入与客观兜底单测（不烧真实 API）

通过依赖注入协议与假模型对象测试「局部微调/方向重构」以及「`patches=[]` 但 `execution.errors` 非空时的客观兜底拦截」：

```python
# adapters.py
from dataclasses import dataclass
from typing import Protocol


class PlannerAdapter(Protocol):
    async def plan(self, task: str, mode: str, feedback: str) -> dict: ...


class ReviewerAdapter(Protocol):
    async def review_plan(self, task: str, plan: dict) -> dict: ...
    async def refine_plan(self, task: str, plan: dict, execution: dict, fix: dict | None) -> dict: ...


class ExecutorAdapter(Protocol):
    async def execute(self, plan: dict, comment: str) -> dict: ...
    async def fix(self, plan: dict, revised_plan: dict, current_artifact: str, execution: dict) -> dict: ...


@dataclass
class ModelAdapters:
    planner: PlannerAdapter
    reviewer: ReviewerAdapter
    executor: ExecutorAdapter
```

```python
# test_convergence_fallback.py
from schemas import ExecutionReport, FixReport, Patch, Plan, PlanStep, RevisedPlan
from graph import make_route_after_refine


def test_route_after_refine_blocks_false_empty_patches_when_errors_exist():
    """即使 revised_plan.patches 为空，只要 execution.errors 非空，也不能提前结束（done）。"""
    router = make_route_after_refine(max_iterations=3)
    state = {
        "plan": Plan(
            version=1,
            goal="测试客观兜底",
            approach="分步验证",
            steps=[PlanStep(step_id="S1", step="执行校验", detail="运行测试")],
            acceptance=["无报错"],
            risks=[],
        ),
        "execution": ExecutionReport(
            artifact="draft_v1",
            logs="pytest failed",
            errors="AssertionError: 订单扣减并发测试未通过",
        ),
        "revised_plan": RevisedPlan(
            feedback="模型误判为已达标",
            patches=[],
            acceptance=["无报错"],
        ),
        "iterations": 1,
        "extra_retries": 0,
        "force_stop": False,
    }

    assert router(state) == "fix"


def test_route_after_refine_completes_only_when_patches_and_errors_both_empty():
    """只有 patches 为空 且 最新产物报错也为空，才返回 done。"""
    router = make_route_after_refine(max_iterations=3)
    state = {
        "execution": ExecutionReport(
            artifact="final_v1",
            logs="all tests passed",
            errors="",
        ),
        "revised_plan": RevisedPlan(
            feedback="全部达标",
            patches=[],
            acceptance=["通过"],
        ),
        "iterations": 1,
        "extra_retries": 0,
        "force_stop": False,
    }

    assert router(state) == "done"


def test_route_after_refine_uses_latest_fix_remaining_errors():
    """修复后 remaining_errors 已回写，路由应读最新产物报错而非过期 execution.errors。"""
    router = make_route_after_refine(max_iterations=3)
    state = {
        # 旧执行期报错仍残留（模拟历史遗留），但最近一次修复已声明无残留
        "execution": ExecutionReport(
            artifact="draft_v1",
            logs="pytest failed (旧)",
            errors="TimeoutError: 旧执行期锁等待超时",
        ),
        "fix": FixReport(
            final_artifact="fixed_v2",
            changelog="修复锁等待，补充幂等键",
            remaining_errors="",          # 修复后已无残留报错
            verified_clean=True,
        ),
        "revised_plan": RevisedPlan(
            feedback="修复后校验通过",
            patches=[],
            acceptance=["通过"],
        ),
        "iterations": 1,
        "extra_retries": 0,
        "force_stop": False,
    }

    assert router(state) == "done"       # 关键：不能因旧 execution.errors 误判为 fix
```

---

## 9. 依赖与密钥清单

| 项 | 值 | 存放位置 |
|---|---|---|
| Python 依赖 | `langgraph`、`langchain-core`、`pyyaml`、`langchain-google-genai`、`langchain-openai`、`langchain-deepseek`、`fastapi`、`uvicorn`、`langgraph-checkpoint-sqlite`+`aiosqlite`（或 `langgraph-checkpoint-postgres`+`psycopg[binary]`+`psycopg-pool`）、`httpx`、`pytest`+`pytest-asyncio` | 后端 venv |
| 配置文件 | `backend/config.yaml`（模型名示例值需替换为实际可用模型 ID、`temperature`、双回环上限、`prompts.*.system`） | 后端工作目录 |
| Checkpointer | `AsyncSqliteSaver` / `AsyncPostgresSaver`（生产，FastAPI 异步）、`MemorySaver`（开发） | 后端 |
| `GOOGLE_API_KEY` | Gemini 密钥 | 后端环境变量 |
| `OPENAI_API_KEY` | GPT 密钥 | 后端环境变量 |
| `DEEPSEEK_API_KEY` | DeepSeek 密钥 | 后端环境变量 |
| 插件依赖 | 无（Host-only bundle 零依赖） | — |

---

## 附：可执行的最小骨架文件清单

| 文件 | 作用 |
|---|---|
| `backend/config.yaml` | 模型占位名（需替换为实际可用模型 ID）、`temperature`、回环上限、5 个节点 `system` 提示词配置 |
| `backend/schemas.py` | 第 2.3 节的 Pydantic 契约（含 `Plan.version`/`approach`/`steps[].step_id`、`Review.revision_scope`/`issues[].scope`、`ExecutionReport`/`RevisedPlan`/`FixReport`（含 `remaining_errors`/`verified_clean`）） |
| `backend/adapters.py` | 第 8.6 节的 `ModelAdapters` 协议 + 默认模型适配器实现 |
| `backend/graph.py` | 第 3 节的状态、配置加载、节点、分级回环与客观兜底路由、完整图组装 |
| `backend/server.py` | 第 5 节同步端点（含分级审批 `/approve`）+ `/health` + 第 6 节 SSE 流式端点 + lifespan 初始化异步 checkpointer |
| `backend/requirements.txt` | 后端依赖（含 `pyyaml`、`httpx`、`pytest`、`pytest-asyncio`） |
| `backend/test_workflow_e2e.py` | 第 8.4 节异步端到端冒烟测试 |
| `backend/test_workflow_api.py` | 第 8.5 节 pytest 进程内测试（ASGITransport + lifespan） |
| `backend/test_convergence_fallback.py` | 第 8.6 节收敛判据客观兜底 + 报错快照时序对齐单测 |
| `dslg-plugin/package.json` | 插件 manifest |
| `dslg-plugin/cordis.patch.yml` | 插件 patch |
| `dslg-plugin/index.js` | Host 工具注册（含分级审批 `action` 参数） |
| `dslg-plugin/client.js` | 分级审批 UI + 阶段流转面板 + SSE 消费器（第 6.7 节） |
| `dslg-plugin/locale/{en,zh}.json` | 标题/描述元数据 |
| `dslg-plugin/icon.svg` | 图标 |
| `dslg-plugin/docs/DETAIL.md` | 详情页 |