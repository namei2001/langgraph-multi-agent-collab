# 多模型协作链路：LangGraph Supervisor + DSH 插件接入实现指南

> 目标链路：
> **Gemini 规划 → GPT 审核 → 人工审批（局部微调 / 方向重构分级回环） → DeepSeek 执行 → GPT 优化规划 → DeepSeek 修复**
> 带人工审批 `interrupt` 分级回环 + `Checkpointer` 状态持久化恢复 + `config.yaml` 动态模型与提示词配置 + 双条件客观兜底收敛，最终封装为 DeepSeek Harness（DSH）插件 / 服务端点运行。

---

## 字段统一性检查结论

在整合进入最终版 `schemas.py` 与 `graph.py` 之前，先统一消除此前多轮迭代中出现的字段名与默认值歧义：

1. **`FixReport` 校验字段名统一为 `remaining_errors` 与 `verification_passed`**：
   - 此前不同版本中曾出现 `verification_passed` 与 `verified_clean` 混用，且默认布尔值存在 `True` / `False` 差异。
   - **最终统一口径**：`FixReport` 统一使用 `remaining_errors: str = ""`（无残余报错时为空字符串）与 `verification_passed: bool = True`（修复后是否通过当前阶段校验；未构造 `fix` 时默认视为通过校验，不误阻断未走修复的流程）。
2. **`execution.logs` 严格保留执行期原始日志口径**：
   - `deepseek_fix` 回写最新状态时，仅对齐产物与报错快照（`final_artifact` 与 `remaining_errors`），**绝不把修复变更说明拼接进 `execution.logs`**，防止原始执行日志与修复记录串味。
3. **`gpt_refine` 提示词显式透传 `fix.remaining_errors` 与 `fix.verification_passed`**：
   - 让 GPT 在复核时直接看到上一轮修复是否真正清除了报错与通过校验，同时在系统与用户提示词中硬性约束“存在残余报错或校验未通过时不得返回空 `patches`”。
4. **单测与外部展示层对齐**：
   - 构造 `FixReport` 测试对象时显式或按统一默认值传参；服务端/DSH 展示层透传 `report` 时兼容新增字段，避免严格白名单校验报错。

---

## 目录

1. [项目理解：LangGraph 是什么](#1-项目理解langgraph-是什么)
2. [链路架构设计](#2-链路架构设计)
3. [最终版 `schemas.py` 与 `graph.py` 实现](#3-最终版-schemaspy-与-graphpy-实现)
4. [人工审批 interrupt + Checkpointer 持久化](#4-人工审批-interrupt--checkpointer-持久化)
5. [封装为服务端点（FastAPI）](#5-封装为服务端点fastapi)
6. [流式事件推送：让 DSH 看到「流转」而非只等结果](#6-流式事件推送让-dsh-看到流转而非只等结果)
7. [接入 DSH 插件体系](#7-接入-dsh-插件体系)
8. [运行与验证（含配套单测）](#8-运行与验证含配套单测)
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

---

## 2. 链路架构设计

### 2.1 角色与职责

| 阶段 | 模型 | 角色 | 输入 → 输出 |
|---|---|---|---|
| ① 规划 | **Gemini** | 生成任务计划（支持「全量重构」与「局部修订」双模式） | 需求 + `plan_mode` + 历史反馈 → `plan` |
| ② 审核 | **GPT** | 审核计划并给出修订粒度建议（放行 / 局部微调 / 方向重构） | 需求 + `plan` → `review` |
| ③ 执行 | **DeepSeek** | 落地执行已获批计划 | 通过的 `plan` + 审批备注 → `execution` |
| ④ 优化规划 | **GPT** | 复核执行结果、残余报错与历史修复记录，给出补丁计划 | `plan` + `execution` + `fix` → `revised_plan` |
| ⑤ 修复 | **DeepSeek** | 按补丁计划增量修复，输出残余报错与校验状态 | `revised_plan` + 当前产物 + 历史变更 → `fix` |

### 2.2 控制流总览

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

---

## 3. 最终版 `schemas.py` 与 `graph.py` 实现

### 3.1 `backend/config.yaml`（模型示例值需替换为实际可用模型名）

```yaml
workflow:
  max_plan_iterations: 3
  max_iterations: 3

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
      请明确目标、核心路径或分析框架（approach）、编号步骤（S1, S2...）、验收标准与风险点。
      - 局部微调（partial）：保留已认可的 approach 与未受影响步骤，仅修改问题步骤并在 revision_notes 说明改动。
      - 方向重构（full）：重新设计 approach 与整体步骤。
  gpt_review:
    system: |
      你是严格的技术与方案审核官。评估计划的整体方向、步骤完整性、边界条件与风险控制，
      输出 approved、revision_scope（none/partial/full）与具体问题列表。
  deepseek_execute:
    system: |
      你是严谨的落地执行工程师。严格按已获批计划执行，如实输出产物、执行期原始日志及报错/假设。
  gpt_refine:
    system: |
      你是质量复核与方案优化专家。结合原计划、执行反馈与上一轮修复的 remaining_errors / verification_passed 判断是否达标。
      硬性规则：
      1. 若当前存在非空报错（remaining_errors 非空或 verification_passed 为 False），patches 不得为空列表 []；
      2. 仅当当前无报错、校验通过且满足验收标准时，patches 才可为空列表 []。
  deepseek_fix:
    system: |
      你是精准的问题修复工程师。按修正计划修复当前产物，输出 final_artifact、changelog、
      remaining_errors（无残余问题时置空字符串 ""）与 verification_passed（是否通过校验）。
```

### 3.2 `backend/schemas.py`（最终版）

```python
from typing import Literal, Optional
from pydantic import BaseModel, Field


class PlanStep(BaseModel):
    step_id: str = Field(description="步骤编号，如 S1、S2，便于局部修订时精准引用")
    step: str = Field(description="单个执行步骤的描述")
    detail: str = Field(description="该步骤的具体做法与交付物")


class Plan(BaseModel):
    version: int = Field(default=1, description="计划版本号，每次修订或重规划递增")
    goal: str = Field(description="目标拆解：对需求的一句话目标定义")
    approach: str = Field(description="核心技术路径 / 文档分析框架")
    steps: list[PlanStep] = Field(description="步骤清单：按执行顺序排列")
    acceptance: list[str] = Field(description="验收标准：可验证的完成判据")
    risks: list[str] = Field(description="风险点：潜在风险与需注意项")
    revision_notes: str = Field(default="", description="局部修订说明：保留了哪些部分、调整了哪些步骤")


class Issue(BaseModel):
    severity: Literal["blocker", "major", "minor"] = Field(
        description="严重级别：blocker=必须改才能继续，major=应改，minor=可忽略"
    )
    scope: Literal["direction", "step", "detail"] = Field(
        description="影响范围：direction=整体技术路径/逻辑偏差，step=步骤问题，detail=局部细节"
    )
    target_step_id: Optional[str] = Field(
        default=None, description="涉及的步骤编号（如 S2），全局问题为 None"
    )
    problem: str = Field(description="问题描述")
    suggestion: str = Field(description="修改建议")


class Review(BaseModel):
    approved: bool = Field(description="是否通过审核")
    revision_scope: Literal["none", "partial", "full"] = Field(
        description="建议处理方式：none=直接放行；partial=局部微调；full=方向重构"
    )
    issues: list[Issue] = Field(description="问题列表")
    summary: str = Field(description="审核结论一句话")


class ExecutionReport(BaseModel):
    artifact: str = Field(description="执行结果/产物")
    logs: str = Field(description="执行期原始日志或测试输出（保持执行期口径，不掺入修复记录）")
    errors: str = Field(description="当前对齐的报错信息（无则为空字符串）")


class Patch(BaseModel):
    target: str = Field(description="需要修正的目标（文件/模块/段落）")
    action: str = Field(description="修正动作")


class RevisedPlan(BaseModel):
    feedback: str = Field(description="对执行反馈与修复状态的分析")
    patches: list[Patch] = Field(description="补丁计划；仅在无报错且已达标时可为空列表 []")
    acceptance: list[str] = Field(description="修正后的验收标准")


class FixReport(BaseModel):
    final_artifact: str = Field(description="修复后的最终产物")
    changelog: str = Field(description="变更说明：改了哪些、为什么")
    remaining_errors: str = Field(
        default="",
        description="修复后仍存在的报错或未通过校验项；无残余问题时为空字符串",
    )
    verification_passed: bool = Field(
        default=True,
        description="修复后的产物是否已通过当前阶段校验",
    )
```

### 3.3 `backend/graph.py`（最终版）

```python
import os
from pathlib import Path
from typing import Annotated, Literal, TypedDict
import yaml
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_deepseek import ChatDeepSeek
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from schemas import (
    ExecutionReport,
    FixReport,
    Plan,
    Review,
    RevisedPlan,
)


class CollaborationState(TypedDict, total=False):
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


def _build_messages(system_prompt: str, user_prompt: str) -> list:
    msgs = []
    if system_prompt and system_prompt.strip():
        msgs.append(SystemMessage(content=system_prompt.strip()))
    msgs.append(HumanMessage(content=user_prompt.strip()))
    return msgs


def _get_current_errors(state: CollaborationState) -> str:
    """获取与当前最新产物对齐的客观报错状态（统一使用 remaining_errors 与 verification_passed）"""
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
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        "你是资深方案规划师，请拆解目标、核心路径、有序步骤、验收标准与风险点。",
    )
    structured = model.with_structured_output(Plan)

    def gemini_plan(state: CollaborationState) -> dict:
        writer = get_stream_writer()
        last = state["messages"][-1]
        requirement = getattr(last, "content", str(last))

        prev_plan = state.get("plan")
        prev_review = state.get("review")
        human_comment = state.get("human_comment", "")
        plan_mode = state.get("plan_mode", "full")
        next_version = (prev_plan.version + 1) if prev_plan else 1
        mode_label = "局部微调" if (prev_plan and plan_mode == "partial") else "全量规划"

        writer({"stage": "gemini_plan", "summary": f"正在执行{mode_label}（v{next_version}）..."})

        if not prev_plan:
            user_prompt = f"请为以下需求制定初始实施计划（version=1）：\n\n【原始需求】\n{requirement}"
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

        plan: Plan = structured.invoke(_build_messages(system_prompt, user_prompt))
        plan.version = next_version
        writer({"stage": "gemini_plan", "summary": f"方案 v{plan.version}（{mode_label}）已生成"})
        return {
            "plan": plan,
            "plan_iterations": state.get("plan_iterations", 0) + 1,
        }

    return gemini_plan


def make_gpt_review_node(model, prompt_cfg: dict | None = None):
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        "审核以下计划，评估整体方向与局部步骤，给出 approved、revision_scope 与问题列表。",
    )
    structured = model.with_structured_output(Review)

    def gpt_review(state: CollaborationState) -> dict:
        last = state["messages"][-1]
        requirement = getattr(last, "content", str(last))
        user_prompt = (
            f"请对照原始需求审核以下计划：\n\n"
            f"【原始需求】\n{requirement}\n\n"
            f"【待审计划（v{state['plan'].version}）】\n{state['plan'].model_dump_json(indent=2)}"
        )
        review: Review = structured.invoke(_build_messages(system_prompt, user_prompt))
        return {"review": review}

    return gpt_review


def human_approval_node(state: CollaborationState) -> dict:
    review = state["review"]
    recommended = {
        "none": "approve",
        "partial": "revise_partial",
        "full": "replan_full",
    }.get(review.revision_scope, "revise_partial")

    decision = interrupt({
        "stage": "human_approval",
        "question": "请审批当前计划（approve 放行 / revise_partial 局部微调 / replan_full 方向重构）：",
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

    return {
        "human_action": action,
        "human_approved": action == "approve",
        "human_comment": decision.get("comment") or decision.get("notes", ""),
        "plan_mode": "partial" if action == "revise_partial" else "full",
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


def make_deepseek_execute_node(model, prompt_cfg: dict | None = None):
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        "严格按计划执行，输出执行产物、执行期原始日志及报错/假设。",
    )
    structured = model.with_structured_output(ExecutionReport)

    def deepseek_execute(state: CollaborationState) -> dict:
        human_note = (
            f"\n\n【人工审批补充要求】\n{state['human_comment']}"
            if state.get("human_comment")
            else ""
        )
        user_prompt = (
            f"请按以下已批准计划执行任务并输出执行报告：\n\n"
            f"【执行计划（v{state['plan'].version}）】\n{state['plan'].model_dump_json(indent=2)}"
            f"{human_note}"
        )
        execution: ExecutionReport = structured.invoke(_build_messages(system_prompt, user_prompt))
        return {"execution": execution}

    return deepseek_execute


def make_gpt_refine_node(model, prompt_cfg: dict | None = None):
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        "复核执行结果与修复状态，输出补丁计划；仅当无报错且已达标时 patches 可为空列表 []。",
    )
    structured = model.with_structured_output(RevisedPlan)

    def gpt_refine(state: CollaborationState) -> dict:
        iteration = state.get("iterations", 0)
        execution = state["execution"]
        prev_fix = state.get("fix")
        current_errors = _get_current_errors(state)

        error_status_line = (
            f"【客观报错状态】当前存在非空报错或未通过校验（不得返回空 patches）：\n{current_errors}"
            if current_errors
            else "【客观报错状态】当前无报错且校验通过"
        )

        fix_section = ""
        if prev_fix is not None:
            fix_section = (
                f"\n\n【上一轮修复状态（已完成 {iteration} 轮修复）】\n"
                f"- verification_passed: {prev_fix.verification_passed}\n"
                f"- remaining_errors: {prev_fix.remaining_errors or '无'}\n"
                f"- changelog: {prev_fix.changelog}\n"
                f"- 完整修复报告：\n{prev_fix.model_dump_json(indent=2)}"
            )

        user_prompt = (
            f"当前处于第 {iteration} 轮复核。请结合原计划、执行反馈与上一轮修复状态判断是否达标；"
            f"仅当无客观报错、校验通过且已达标时，patches 才可返回空列表 []。\n\n"
            f"{error_status_line}\n\n"
            f"【原计划】\n{state['plan'].model_dump_json(indent=2)}\n\n"
            f"【执行反馈（logs 为执行期原始日志）】\n{execution.model_dump_json(indent=2)}"
            f"{fix_section}"
        )
        revised: RevisedPlan = structured.invoke(_build_messages(system_prompt, user_prompt))
        return {"revised_plan": revised}

    return gpt_refine


def make_deepseek_fix_node(model, prompt_cfg: dict | None = None):
    """⑤ DeepSeek：按修正计划修复，输出 FixReport 并同步最新报错（保留原始执行期 logs）"""
    prompt_cfg = prompt_cfg or {}
    system_prompt = prompt_cfg.get(
        "system",
        (
            "你是精准的问题修复工程师。按修正计划修复当前产物，输出 final_artifact、"
            "changelog、remaining_errors（无残余问题时置空字符串 \"\"）与 verification_passed。"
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
            f"这是第 {next_iter} 轮修复。请按修正计划修复当前产物。\n"
            f"请如实填写 remaining_errors（无残余报错时置为空字符串 \"\"）与 verification_passed。\n\n"
            f"【修正计划】\n{state['revised_plan'].model_dump_json(indent=2)}\n\n"
            f"【当前产物】\n{current_artifact}\n\n"
            f"【历史参考（logs 为执行期原始日志）】\n日志：{execution.logs}\n历史报错：{execution.errors}"
        )

        fix: FixReport = structured.invoke(_build_messages(system_prompt, user_prompt))

        # 统一字段语义：sync execution.errors 与最新产物状态对齐，但严格保留 execution.logs 原始执行日志
        residual = (fix.remaining_errors or "").strip()
        if residual:
            synced_errors = residual
        elif not fix.verification_passed:
            synced_errors = "fix.verification_passed is False"
        else:
            synced_errors = ""

        refreshed_execution = ExecutionReport(
            artifact=fix.final_artifact,
            logs=execution.logs,   # 严格保留执行期原始日志，不掺入修复变更说明
            errors=synced_errors,
        )

        return {
            "fix": fix,
            "execution": refreshed_execution,
            "iterations": next_iter,
        }

    return deepseek_fix


def make_route_after_refine(max_iterations: int = 3):
    """双条件客观兜底收敛：patches 为空 且 当前最新产物无报错，才视为真正收敛"""
    def route_after_refine(state: CollaborationState) -> str:
        if state.get("force_stop"):
            return "done"

        revised = state.get("revised_plan")
        has_patches = bool(revised and revised.patches)
        current_errors = _get_current_errors(state)

        if (not has_patches) and (not current_errors):
            return "done"

        it = state.get("iterations", 0)
        limit = max_iterations + state.get("extra_retries", 0)
        if it < limit:
            return "fix"
        return "exhausted"

    return route_after_refine


def retry_exhausted_interrupt_node(state: CollaborationState) -> dict:
    writer = get_stream_writer()
    writer({"stage": "gpt_refine", "summary": f"修复已达上限（{state.get('iterations', 0)} 次），等待人工决策..."})

    revised = state.get("revised_plan")
    patches = revised.patches if revised else []
    latest_error = _get_current_errors(state)

    human_cmd = interrupt({
        "stage": "gpt_refine",
        "prompt": f"仍有 {len(patches)} 个待修补丁或未消化报错且修复次数已达上限，请选择追加修复或终止",
        "draft": state["plan"].model_dump(),
        "remaining_patches": [p.model_dump() for p in patches],
        "error": latest_error,
        "iterations": state.get("iterations", 0),
    })

    if str(human_cmd.get("action", "stop")).lower() == "retry_more":
        return {"extra_retries": state.get("extra_retries", 0) + int(human_cmd.get("extra_retries", 1))}
    return {"force_stop": True}


def route_after_exhausted(state: CollaborationState) -> str:
    return "stop" if state.get("force_stop") else "retry"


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

生产/异步 FastAPI 服务应使用 `AsyncSqliteSaver` 或 `AsyncPostgresSaver`（高并发建议 `AsyncConnectionPool`），在 `lifespan` 中统一完成 `load_config()`、`build_models()`、`await checkpointer.setup()` 与 `builder.compile(...)`，并挂载到 `app.state.graph`。

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    gemini, gpt, deepseek = build_models(cfg)
    builder = build_graph(gemini, gpt, deepseek, checkpointer=None, cfg=cfg)
    app.state.config = cfg

    async with AsyncSqliteSaver.from_conn_string(
        os.getenv("SQLITE_PATH", "./checkpoints.db")
    ) as cp:
        await cp.setup()
        app.state.graph = builder.compile(checkpointer=cp)
        yield


app = FastAPI(lifespan=lifespan)
```

---

## 5. 封装为服务端点（FastAPI）

服务端 `/submit`、`/approve` 与 SSE 流式端点 `/stream-workflow`、`/resume-workflow` 在返回终态时将 `FixReport` 序列化为 `report` 字段（含 `remaining_errors` 与 `verification_passed`）。前端或 DSH 插件渲染 `report` 时，应允许展示新增字段并避免对未知扩展字段做硬性拒绝。

```python
from typing import Any, Literal, Optional
from fastapi import Request
from fastapi.responses import StreamingResponse
from langgraph.errors import GraphInterrupt
from langgraph.types import Command
from pydantic import BaseModel
import json


class ApproveRequest(BaseModel):
    thread_id: str
    action: Optional[Literal["approve", "revise_partial", "replan_full"]] = None
    approved: Optional[bool] = None
    comment: Optional[str] = None


class ResumeStreamRequest(BaseModel):
    thread_id: str
    resume: dict[str, Any]
```

---

## 6. 流式事件推送：让 DSH 看到「流转」而非只等结果

- 流式模式优先使用 `["updates", "custom"]`（`version="v2"`），避免 `messages` 逐 Token 刷屏。
- 遇到 `event: interrupt` 时不要提前发送 `event: done`，由客户端拿到 `thread_id` 与载荷后递归调用 `POST /resume-workflow` 继续读取后续事件。

---

## 7. 接入 DSH 插件体系

通过 `cordis.patch.yml` 注册插件并将 `langgraph_collab_submit` 与 `langgraph_collab_approve` 暴露为 Agent 工具；`langgraph_collab_approve` 支持 `approve`、`revise_partial` 与 `replan_full` 三种分级动作，审批历史与后续恢复均纳入 DSH 会话日志。

---

## 8. 运行与验证（含配套单测）

### 8.1 配套单测（`backend/test_final_alignment.py`）

覆盖字段统一、原始执行日志保留、报错回写同步与双条件兜底收敛：

```python
from graph import make_deepseek_fix_node, make_gpt_refine_node, make_route_after_refine
from schemas import ExecutionReport, FixReport, Plan, PlanStep, RevisedPlan


def test_fix_syncs_errors_keeps_original_logs_and_feeds_refine_prompt():
    captured_refine_prompts = []

    class FakeFixModel:
        def with_structured_output(self, schema):
            class _Runner:
                def invoke(self, messages):
                    return FixReport(
                        final_artifact="fixed_artifact_v1",
                        changelog="修复锁超时并补充幂等键",
                        remaining_errors="",
                        verification_passed=True,
                    )
            return _Runner()

    class FakeRefineModel:
        def with_structured_output(self, schema):
            class _Runner:
                def invoke(self, messages):
                    captured_refine_prompts.append(messages[-1].content)
                    return RevisedPlan(
                        feedback="已无报错且达标",
                        patches=[],
                        acceptance=["通过"],
                    )
            return _Runner()

    base_plan = Plan(
        version=1,
        goal="高并发订单扣减",
        approach="分布式锁 + 幂等表",
        steps=[PlanStep(step_id="S1", step="实现扣减", detail="加锁与幂等")],
        acceptance=["无超卖"],
        risks=[],
    )
    raw_exec = ExecutionReport(
        artifact="raw_artifact_v0",
        logs="EXEC_RAW_LOG_LINE_1\nEXEC_RAW_LOG_LINE_2",
        errors="TimeoutError: lock timeout",
    )
    revised = RevisedPlan(
        feedback="需修复锁超时",
        patches=[],
        acceptance=["无超卖"],
    )

    fix_node = make_deepseek_fix_node(FakeFixModel())
    fix_out = fix_node({
        "plan": base_plan,
        "execution": raw_exec,
        "revised_plan": revised,
        "iterations": 0,
    })

    # 1) 校验 FixReport 统一字段与默认值语义
    assert fix_out["fix"].remaining_errors == ""
    assert fix_out["fix"].verification_passed is True
    # 2) 校验 execution.errors 已同步清零，且 execution.logs 严格保留原始日志、未掺入变更说明
    assert fix_out["execution"].errors == ""
    assert fix_out["execution"].logs == "EXEC_RAW_LOG_LINE_1\nEXEC_RAW_LOG_LINE_2"
    assert "修复锁超时并补充幂等键" not in fix_out["execution"].logs

    # 3) 校验 gpt_refine 提示词包含 remaining_errors 与 verification_passed
    refine_node = make_gpt_refine_node(FakeRefineModel())
    refine_node({
        "plan": base_plan,
        "execution": fix_out["execution"],
        "fix": fix_out["fix"],
        "iterations": fix_out["iterations"],
    })
    assert "verification_passed: True" in captured_refine_prompts[-1]
    assert "remaining_errors: 无" in captured_refine_prompts[-1]

    # 4) 校验双条件收敛路由通过
    router = make_route_after_refine(max_iterations=3)
    assert router({
        "execution": fix_out["execution"],
        "fix": fix_out["fix"],
        "revised_plan": revised,
        "iterations": fix_out["iterations"],
        "extra_retries": 0,
        "force_stop": False,
    }) == "done"


def test_default_fix_report_fields_are_consistent():
    report = FixReport(final_artifact="art", changelog="chg")
    assert report.remaining_errors == ""
    assert report.verification_passed is True
```

---

## 9. 依赖与密钥清单

| 项 | 值 | 存放位置 |
|---|---|---|
| Python 依赖 | `langgraph`、`langchain-core`、`pyyaml`、`langchain-google-genai`、`langchain-openai`、`langchain-deepseek`、`fastapi`、`uvicorn`、`langgraph-checkpoint-sqlite`+`aiosqlite`（或 `langgraph-checkpoint-postgres`+`psycopg[binary]`+`psycopg-pool`）、`httpx`、`pytest`+`pytest-asyncio` | 后端 venv |
| 配置文件 | `backend/config.yaml`（模型示例值需替换为实际可用模型 ID、`temperature`、回环上限、`prompts.*.system`） | 后端工作目录 |
| Checkpointer | `AsyncSqliteSaver` / `AsyncPostgresSaver`（生产，FastAPI 异步）、`MemorySaver`（开发） | 后端 |
| `GOOGLE_API_KEY` / `OPENAI_API_KEY` / `DEEPSEEK_API_KEY` | 各模型 API 密钥 | 后端环境变量 |