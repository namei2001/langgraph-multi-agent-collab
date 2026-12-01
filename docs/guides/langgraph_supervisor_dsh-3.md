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
    fix: FixReport                # 修复后的产物 + 变更说明 + 残余报错/校验状态

    # 回环与控制计数，防止死循环
    plan_iterations: int          # 规划回环次数
    iterations: int               # 执行修复回环次数
    extra_retries: int            # 二次中断后人工追加的修复次数
    force_stop: bool              # 二次中断后人工选择终止的标记
```

### 2.3 结构化交接契约（JSON / Pydantic Schema）

每个模型阶段的输出都固化为一个 **Pydantic 模型**（既是类型约束，也是 JSON Schema），节点间交接的是**结构化对象**。为配合「局部修订 vs 方向重构」的精细化计划回环以及修复后客观校验状态对齐，对 `Plan`、`Review` 与 `FixReport` 做了针对性升级：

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
    logs: str = Field(description="执行期原始日志或测试输出")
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
    remaining_errors: str = Field(
        default="",
        description="修复后仍存在的报错或未通过校验项；若已无残余问题则为空字符串",
    )
    verification_passed: bool = Field(
        default=True,
        description="修复后的产物是否已通过当前阶段的校验/复核",
    )
```

**契约总览**：

| 阶段 | 模型 | Schema | 关键字段 |
|---|---|---|---|
| ① 规划 | Gemini | `Plan` | `version` / `goal` / `approach` / `steps[].step_id` / `acceptance` / `risks` / `revision_notes` |
| ② 审核 | GPT | `Review` | `approved` / `revision_scope` / `issues[].scope` / `issues[].severity` |
| ③ 执行 | DeepSeek | `ExecutionReport` | `artifact` / `logs` / `errors` |
| ④ 优化规划 | GPT | `RevisedPlan` | `feedback` / `patches` / `acceptance` |
| ⑤ 修复 | DeepSeek | `FixReport` | `final_artifact` / `changelog` / `remaining_errors` / `verification_passed` |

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
  ├── patches 为空 且 当前无报错 ──► END │
  ├── （patches 非空 或 当前有报错）且未超上限 ──► [deepseek_fix] ──┘
  └── （patches 非空 或 当前有报错）且超上限 ──► [retry_exhausted_interrupt] ──► retry_more（回 gpt_refine）/ stop（END）
```

> **收敛判据升级（`patches` 为空 + 当前产物无报错 双条件真收敛）**：
> `revised_plan.patches` 为空表达模型认为无须再打补丁，「当前无报错」表达最新产物没有未消化的报错或校验失败。**只有当 `patches` 为空 且 当前产物无报错时才算真正收敛（`done`）**；若仍有报错（即使模型误判返回空 `patches`），仍视为未收敛，未超上限则进入 `deepseek_fix` 修复，超上限则进入 `retry_exhausted_interrupt` 交由人工决策。
>
> **报错快照的时序对齐与日志口径**：`deepseek_fix` 产出一版新产物后，将 `fix.remaining_errors` 同步回写到 `execution.errors`（已修复且通过校验时清空为 `""`），同时保持 `execution.logs` 严格反映执行期原始日志，不掺入修复说明。

---

## 3. LangGraph 图编排实现（Python + YAML 配置解耦）

### 3.1 环境与依赖

```bash
pip install -U langgraph langchain langchain-core pyyaml
# 各家模型 SDK（按需）
pip install -U langchain-google-genai langchain-openai langchain-deepseek
```

### 3.2 外部配置文件（`backend/config.yaml`）

> **重要说明**：下方 `models.*.name` 中的 `gemini-4.0`、`gpt-6.2` 仅为**占位示例值**，实际部署前请务必替换为当前账号与 API 端点真实可用的模型 ID，否则调用时会返回 `NOT_FOUND` 或模型不可用错误。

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
      1. 只要当前存在未解决的客观报错或校验失败，patches 不得为空列表 []，必须给出针对性补丁；
      2. 仅当当前无报错、产物已满足验收标准且无实质缺陷时，patches 才可返回空列表 []；
      3. 若仍有问题或报错，请给出最小化补丁计划（patches）与修正后的验收标准。
  deepseek_fix:
    system: |
      你是精准的问题修复工程师。请严格按修正计划修复当前产物，输出最终产物、变更说明，
      并明确填写 remaining_errors（无残余报错时为空字符串 ""）与 verification_passed（是否通过当前阶段校验）。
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

### 3.4 节点实现（系统提示词注入 + 分级回环上下文 + 客观报错状态同步）

```python
from langchain_core.messages import HumanMessage, SystemMessage


def _build_messages(system_prompt: str, user_prompt: str) -> list:
    msgs = []
    if system_prompt and system_prompt.strip():
        msgs.append(SystemMessage(content=system_prompt.strip()))
    msgs.append(HumanMessage(content=user_prompt.strip()))
    return msgs


def _get_current_errors(state: CollaborationState) -> str:
    """获取与当前最新产物对齐的报错信息"""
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
        else:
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
    """② GPT：审核计划，输出结构化 Review"""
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
        current_errors = _get_current_errors(state)
        error_status_line = (
            f"【客观报错状态】当前存在非空报错或校验失败（不得返回空 patches）：\n{current_errors}"
            if current_errors
            else "【客观报错状态】当前无报错且校验通过"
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
    """⑤ DeepSeek：按修正计划修复，输出 FixReport 并同步最新报错状态（保留原始执行日志口径）"""
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        (
            "你是精准的问题修复工程师。请严格按修正计划修复当前产物，"
            "输出最终产物、变更说明，并明确填写 remaining_errors（无残余报错时为空字符串）"
            "与 verification_passed（是否通过校验）。"
        ),
    )
    structured = model.with_structured_output(FixReport)

    def deepseek_fix(state: CollaborationState) -> dict:
        next_iter = state.get("iterations", 0) + 1
        prev_fix = state.get("fix")
        execution = state["execution"]

        current_artifact = (
            prev_fix.final_artifact
            if prev_fix and prev_fix.final_artifact
            else execution.artifact
        )

        user_prompt = (
            f"这是第 {next_iter} 轮修复。请根据修正计划对当前产物进行针对性修复。\n"
            f"请如实填写 remaining_errors（若已修复干净请留空 \"\"）和 verification_passed。\n\n"
            f"【修正计划】\n{state['revised_plan'].model_dump_json(indent=2)}\n\n"
            f"【当前产物】\n{current_artifact}\n\n"
            f"【历史执行日志与报错参考】\n日志：{execution.logs}\n报错：{execution.errors}"
        )

        fix: FixReport = structured.invoke(_build_messages(system_prompt, user_prompt))

        # 同步 execution 的报错状态与最新产物对齐，同时保留 logs 严格反映执行期原始日志
        updated_execution = execution.model_copy(deep=True)
        residual = (fix.remaining_errors or "").strip()
        if not residual and fix.verification_passed:
            updated_execution.errors = ""
        elif residual:
            updated_execution.errors = residual
        elif not fix.verification_passed:
            updated_execution.errors = "fix.verification_passed is False"

        return {
            "fix": fix,
            "execution": updated_execution,
            "iterations": next_iter,
        }

    return deepseek_fix
```

### 3.5 组装图（分级计划回环 + 完整二次修正/二次中断回环）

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
    g.add_node("human_approval", human_approval_node)
    g.add_node("deepseek_execute", make_deepseek_execute_node(deepseek, prompts.get("deepseek_execute")))
    g.add_node("gpt_refine", make_gpt_refine_node(gpt, prompts.get("gpt_refine")))
    g.add_node("deepseek_fix", make_deepseek_fix_node(deepseek, prompts.get("deepseek_fix")))
    g.add_node("retry_exhausted_interrupt", retry_exhausted_interrupt_node)

    g.add_edge(START, "gemini_plan")
    g.add_edge("gemini_plan", "gpt_review")
    g.add_edge("gpt_review", "human_approval")

    g.add_conditional_edges(
        "human_approval",
        make_route_after_approval(max_plan_iterations),
        {
            "execute": "deepseek_execute",
            "revise_partial": "gemini_plan",
            "replan_full": "gemini_plan",
        },
    )

    g.add_edge("deepseek_execute", "gpt_refine")

    g.add_conditional_edges(
        "gpt_refine",
        make_route_after_refine(max_iterations),
        {
            "done": END,
            "fix": "deepseek_fix",
            "exhausted": "retry_exhausted_interrupt",
        },
    )
    g.add_edge("deepseek_fix", "gpt_refine")

    g.add_conditional_edges(
        "retry_exhausted_interrupt",
        route_after_exhausted,
        {
            "stop": END,
            "retry": "gpt_refine",
        },
    )

    return g.compile(checkpointer=checkpointer) if checkpointer is not None else g
```

---

## 4. 人工审批 interrupt + Checkpointer 持久化

### 4.1 Checkpointer（状态持久化恢复）

```python
from contextlib import asynccontextmanager
import os
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    gemini, gpt, deepseek = build_models(cfg)
    app.state.config = cfg

    backend = os.getenv("CHECKPOINTER_BACKEND", "sqlite").lower()
    builder = build_graph(gemini, gpt, deepseek, checkpointer=None, cfg=cfg)

    if backend == "postgres":
        db_uri = os.environ["DATABASE_URL"]
        pool = AsyncConnectionPool(
            conninfo=db_uri,
            min_size=int(os.getenv("DB_POOL_MIN_SIZE", "2")),
            max_size=int(os.getenv("DB_POOL_MAX_SIZE", "10")),
            open=False,
            kwargs={"autocommit": True, "row_factory": dict_row},
        )
        await pool.open()
        await pool.wait()
        try:
            checkpointer = AsyncPostgresSaver(pool)
            await checkpointer.setup()
            app.state.db_pool = pool
            app.state.graph = builder.compile(checkpointer=checkpointer)
            yield
        finally:
            await pool.close()
    else:
        async with AsyncSqliteSaver.from_conn_string(
            os.getenv("SQLITE_PATH", "./checkpoints.db")
        ) as cp:
            await cp.setup()
            app.state.graph = builder.compile(checkpointer=cp)
            yield


app = FastAPI(lifespan=lifespan)
```

### 4.2 interrupt 人工审批节点（支持分级决策）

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
        "plan": state["plan"].model_dump(),
        "review": review.model_dump(),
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

### 4.3 回环防死循环（双条件收敛 + 迭代上限防死循环）

```python
def make_route_after_refine(max_iterations: int = 3):
    """复核后路由：patches 为空且当前无报错才算真正收敛；超上限则触发二次中断"""
    def route_after_refine(state: CollaborationState) -> str:
        if state.get("force_stop"):
            return "done"

        revised = state.get("revised_plan")
        has_patches = bool(revised and revised.patches)
        current_errors = _get_current_errors(state)

        # 双条件客观兜底：无待修补丁 且 当前最新产物无报错/未通过校验
        if (not has_patches) and (not current_errors):
            return "done"

        it = state.get("iterations", 0)
        limit = max_iterations + state.get("extra_retries", 0)
        if it < limit:
            return "fix"
        return "exhausted"

    return route_after_refine
```

---

## 5. 封装为服务端点（FastAPI）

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
    approved: Optional[bool] = None
    comment: Optional[str] = None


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


@app.get("/health")
async def health_check(request: Request):
    pool = getattr(request.app.state, "db_pool", None)
    if pool is None or getattr(pool, "closed", False):
        return JSONResponse(status_code=503, content={
            "status": "unhealthy", "database": "pool_not_initialized_or_closed"})

    try:
        await pool.check()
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

---

## 6. 流式事件推送：让 DSH 看到「流转」而非只等结果

### 6.1 节点内主动上报（`get_stream_writer`）

```python
from langgraph.config import get_stream_writer


def make_progress_plan_node(model, prompt_cfg: dict | None = None):
    base_node = make_gemini_plan_node(model, prompt_cfg)

    def progress_plan_node(state: CollaborationState) -> dict:
        writer = get_stream_writer()
        mode = state.get("plan_mode", "full")
        mode_label = "局部微调" if (state.get("plan") and mode == "partial") else "全量规划"
        writer({"stage": "gemini_plan", "summary": f"正在执行{mode_label}并生成结构化方案..."})
        out = base_node(state)
        plan: Plan = out["plan"]
        writer({
            "stage": "gemini_plan",
            "summary": f"方案 v{plan.version}（{mode_label}）已生成",
            "preview": plan.model_dump(),
        })
        return out

    return progress_plan_node
```

### 6.2 FastAPI SSE 端点与二次中断节点

```python
import json
from typing import Any
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langgraph.types import interrupt


class StartRequest(BaseModel):
    thread_id: str
    message: str


class ResumeRequest(BaseModel):
    thread_id: str
    resume: dict[str, Any]


def retry_exhausted_interrupt_node(state: CollaborationState) -> dict:
    writer = get_stream_writer()
    writer({"stage": "gpt_refine", "summary": f"修复已达上限（{state.get('iterations', 0)} 次），等待人工决策..."})

    revised = state.get("revised_plan")
    patches_count = len(revised.patches) if revised else 0
    latest_error = _get_current_errors(state)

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


async def stream_graph_events(graph, graph_input: Any, thread_id: str):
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
                yield f"event: progress\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"
            elif event_type == "updates":
                if "__interrupt__" in data:
                    interrupted = True
                    for intr in data["__interrupt__"]:
                        payload = intr.value if hasattr(intr, "value") else intr
                        yield f"event: interrupt\ndata: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"
                    continue
                for node_name, state_delta in data.items():
                    yield (
                        f"event: node_done\ndata: "
                        f"{json.dumps({'node': node_name, 'delta': state_delta}, ensure_ascii=False, default=str)}\n\n"
                    )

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

---

## 7. 接入 DSH 插件体系

### 7.1 `cordis.patch.yml`

```yaml
- insert:
    - id: langgraph-collab
      name: '@local/langgraph-collab'
      config:
        endpoint: 'http://127.0.0.1:8000'
```

### 7.2 `index.js`（Host 端工具注册）

```js
export function apply(ctx, config) {
  const endpoint = config?.endpoint ?? 'http://127.0.0.1:8000'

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

---

## 8. 运行与验证

### 8.1 关键验证点

- [ ] `FixReport` 包含 `remaining_errors` 与 `verification_passed`，修复无残余问题时 `remaining_errors=""`、`verification_passed=True`；
- [ ] `deepseek_fix` 将 `fix.remaining_errors` 回写至 `execution.errors`（对齐最新产物状态），且保持 `execution.logs` 严格反映执行期原始日志、不掺入修复说明；
- [ ] `route_after_refine` 同时检查 `patches` 为空与最新产物无报错才视为真收敛，报错非空时即便 `patches=[]` 也不会提前 `END`；
- [ ] 当达到 `max_iterations + extra_retries` 仍未收敛时，稳定进入 `retry_exhausted_interrupt` 触发二次人工中断。

### 8.2 收敛与报错同步单测（`test_convergence_sync.py`）

```python
from schemas import ExecutionReport, FixReport, Plan, PlanStep, RevisedPlan
from graph import make_deepseek_fix_node, make_route_after_refine


def test_deepseek_fix_syncs_errors_and_preserves_original_logs():
    class FakeModel:
        def with_structured_output(self, schema):
            class _Runner:
                def invoke(self, messages):
                    return FixReport(
                        final_artifact="fixed_code_v1",
                        changelog="修复并发锁超时并补充幂等键",
                        remaining_errors="",
                        verification_passed=True,
                    )
            return _Runner()

    fix_node = make_deepseek_fix_node(FakeModel())
    state = {
        "plan": Plan(
            version=1,
            goal="高并发扣减",
            approach="分布式锁 + 幂等表",
            steps=[PlanStep(step_id="S1", step="实现扣减", detail="加锁与幂等")],
            acceptance=["无超卖"],
            risks=[],
        ),
        "execution": ExecutionReport(
            artifact="raw_code_v0",
            logs="[exec] raw test log line 1\n[exec] raw test log line 2",
            errors="TimeoutError: lock timeout",
        ),
        "revised_plan": RevisedPlan(
            feedback="需处理锁超时",
            patches=[],
            acceptance=["无超卖"],
        ),
        "iterations": 0,
    }

    out = fix_node(state)
    assert out["iterations"] == 1
    assert out["fix"].verification_passed is True
    assert out["fix"].remaining_errors == ""
    assert out["execution"].errors == ""
    assert out["execution"].logs == "[exec] raw test log line 1\n[exec] raw test log line 2"


def test_route_after_refine_requires_both_no_patches_and_no_current_errors():
    router = make_route_after_refine(max_iterations=3)
    state = {
        "execution": ExecutionReport(
            artifact="fixed_code_v1",
            logs="[exec] raw log",
            errors="RuntimeError: still failing",
        ),
        "revised_plan": RevisedPlan(
            feedback="误判无补丁",
            patches=[],
            acceptance=["通过"],
        ),
        "iterations": 1,
        "extra_retries": 0,
        "force_stop": False,
    }

    assert router(state) == "fix"
```

---

## 9. 依赖与密钥清单

| 项 | 值 | 存放位置 |
|---|---|---|
| Python 依赖 | `langgraph`、`langchain-core`、`pyyaml`、`langchain-google-genai`、`langchain-openai`、`langchain-deepseek`、`fastapi`、`uvicorn`、`langgraph-checkpoint-sqlite`+`aiosqlite`（或 `langgraph-checkpoint-postgres`+`psycopg[binary]`+`psycopg-pool`）、`httpx`、`pytest`+`pytest-asyncio` | 后端 venv |
| 配置文件 | `backend/config.yaml`（模型占位名需替换为实际可用模型 ID、`temperature`、双回环上限、`prompts.*.system`） | 后端工作目录 |
| Checkpointer | `AsyncSqliteSaver` / `AsyncPostgresSaver`（生产，FastAPI 异步）、`MemorySaver`（开发） | 后端 |
| `GOOGLE_API_KEY` / `OPENAI_API_KEY` / `DEEPSEEK_API_KEY` | 各模型 API 密钥 | 后端环境变量 |