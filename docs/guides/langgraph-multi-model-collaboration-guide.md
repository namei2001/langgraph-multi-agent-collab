# 多模型协作链路：LangGraph Supervisor + DSH 插件接入实现指南

> 目标链路：
> **Gemini 规划 → GPT 审核 → DeepSeek 执行 → GPT 优化规划 → DeepSeek 修复**
> 带人工审批 `interrupt` 回环 + `Checkpointer` 状态持久化恢复，最终封装为 DeepSeek Harness（DSH）插件 / 服务端点运行。

---

## 目录

1. [项目理解：LangGraph 是什么](#1-项目理解langgraph-是什么)
2. [链路架构设计](#2-链路架构设计)
3. [LangGraph 图编排实现（Python）](#3-langgraph-图编排实现python)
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
| ① 规划 | **Gemini** | 生成任务计划 | 用户需求 → `plan`（步骤列表） |
| ② 审核 | **GPT** | 审核计划 | `plan` → `review`（通过/修改意见） |
| ③ 执行 | **DeepSeek** | 落地执行 | 通过的 `plan` → `result`（执行产物） |
| ④ 优化规划 | **GPT** | 复核执行结果，给出修正计划 | `result` → `revised_plan` |
| ⑤ 修复 | **DeepSeek** | 按修正计划修复 | `revised_plan` → `final_result` |

### 2.2 状态定义

```python
from typing import TypedDict, Annotated, Literal
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage


class CollaborationState(TypedDict, total=False):
    # 输入与消息（add_messages 是 LangGraph 内置消息合并 reducer）
    messages: Annotated[list[AnyMessage], add_messages]

    # ① Gemini 规划 —— Plan（结构化）
    plan: Plan                    # 见 2.4 节 Schema

    # ② GPT 审核 —— Review（结构化）
    review: Review                # GPT 审核意见（含 approved / issues / severity / suggestions）

    # 人工审批 —— 复用 Review 的 approved 语义 + 额外 human 字段
    human_approved: bool          # 人工审批结果
    human_comment: str            # 人工审批备注

    # ③ DeepSeek 执行 —— ExecutionReport（结构化）
    execution: ExecutionReport    # 执行产物 + 日志 + 报错与假设

    # ④ GPT 优化规划 —— RevisedPlan（结构化）
    revised_plan: RevisedPlan     # 针对执行反馈调整后的新方案/补丁计划

    # ⑤ DeepSeek 修复 —— FixReport（结构化）
    fix: FixReport                # 修复后的产物 + 变更说明

    # 回环计数，防止死循环
    iterations: int
```

### 2.3 结构化交接契约（JSON / Pydantic Schema）

每个模型阶段的输出都固化为一个 **Pydantic 模型**（既是类型约束，也是 JSON Schema），节点间交接的是**结构化对象**，而不是自由文本。这让下游路由（`approved` 字段）、人工审批中断（`issues` / `severity` 的呈现）和 Checkpointer 恢复（`revised_plan` 前传）都变成确定性的字段读取，而非脆弱的字符串解析。

```python
from pydantic import BaseModel, Field
from typing import Literal, Optional


# ① Gemini 规划输出
class PlanStep(BaseModel):
    step: str = Field(description="单个执行步骤的描述")
    detail: str = Field(description="该步骤的具体做法")

class Plan(BaseModel):
    goal: str = Field(description="目标拆解：对需求的一句话目标定义")
    steps: list[PlanStep] = Field(description="步骤清单：按执行顺序排列")
    acceptance: list[str] = Field(description="验收标准：可验证的完成判据")
    risks: list[str] = Field(description="风险点：潜在风险与需注意项")


# ② GPT 审核输出
class Issue(BaseModel):
    severity: Literal["blocker", "major", "minor"] = Field(
        description="严重级别：blocker=必须改才能继续，major=应改，minor=可忽略")
    problem: str = Field(description="问题描述")
    suggestion: str = Field(description="修改建议")

class Review(BaseModel):
    approved: bool = Field(description="是否通过")
    issues: list[Issue] = Field(description="问题列表（通过时为空）")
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
    patches: list[Patch] = Field(description="新方案/补丁计划")
    acceptance: list[str] = Field(description="修正后的验收标准")


# ⑤ DeepSeek 修复输出
class FixReport(BaseModel):
    final_artifact: str = Field(description="修复后的最终产物")
    changelog: str = Field(description="变更说明：改了哪些、为什么")
```

**契约总览**：

| 阶段 | 模型 | Schema | 关键字段 |
|---|---|---|---|
| ① 规划 | Gemini | `Plan` | `goal` / `steps` / `acceptance` / `risks` |
| ② 审核 | GPT | `Review` | `approved` / `issues[].severity` / `suggestions` |
| ③ 执行 | DeepSeek | `ExecutionReport` | `artifact` / `logs` / `errors` |
| ④ 优化规划 | GPT | `RevisedPlan` | `feedback` / `patches` / `acceptance` |
| ⑤ 修复 | DeepSeek | `FixReport` | `final_artifact` / `changelog` |

### 2.4 控制流（含回环）

```
START
  │
  ▼
[gemini_plan]  ──► [gpt_review] ──► [human_approval]  ◄── 不通过回环
                          │                              │
                    review 不通过                        │
                          │                              │
                    plan 通过 ──► [deepseek_execute]      │
                                       │                 │
                                       ▼                 │
                              [gpt_refine]（优化规划）     │
                                       │                 │
                                       ▼                 │
                              [deepseek_fix]（修复）       │
                                       │                 │
                          gpt 复检不通过 ─────────────────┘
                                       │
                                    通过
                                       ▼
                                     END
```

**两个回环点**：

1. **计划回环**：`gpt_review` 发现计划问题 → 回到 `gemini_plan` 重新规划（或直接带意见返回）；
2. **二次修正回环**：`gpt_refine` 发现执行产物不达标 → 生成 `revised_plan` → `deepseek_fix` → 再回 `gpt_refine` 复检，直至通过或达到 `max_iterations`。

---

## 3. LangGraph 图编排实现（Python）

### 3.1 环境与依赖

```bash
pip install -U langgraph langchain langchain-core
# 各家模型 SDK（按需）
pip install -U langchain-google-genai langchain-openai langchain-deepseek
```

三个模型都通过 LangChain 的 `Chat*` 类接入，统一成 `BaseChatModel`，便于在节点里互换：

```python
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_deepseek import ChatDeepSeek


def build_models():
    gemini = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",          # 或 gemini-1.5-pro
        google_api_key=os.environ["GOOGLE_API_KEY"],
    )
    gpt = ChatOpenAI(
        model="gpt-4o",
        api_key=os.environ["OPENAI_API_KEY"],
    )
    deepseek = ChatDeepSeek(
        model="deepseek-chat",
        api_key=os.environ["DEEPSEEK_API_KEY"],
    )
    return gemini, gpt, deepseek
```

> 注：`langchain-deepseek` 的 `ChatDeepSeek` 若在你的环境中不存在，可用 `ChatOpenAI` 配合 `base_url="https://api.deepseek.com"` 与 `api_key` 指向 DeepSeek，效果等价（DeepSeek 提供 OpenAI 兼容端点）。

### 3.2 节点实现

关键点：每个模型都先 `.with_structured_output(Schema)` 绑定输出结构，节点里 `invoke` 返回的就是**已经校验过的 Pydantic 对象**，直接按字段写回状态。

```python
def make_gemini_plan_node(model):
    """① Gemini：根据需求生成结构化计划"""
    structured = model.with_structured_output(Plan)

    def gemini_plan(state: CollaborationState) -> dict:
        last = state["messages"][-1]
        plan: Plan = structured.invoke(
            f"你是规划者。把下面的需求拆成目标、步骤清单、验收标准、风险点。\n\n需求：{last.content}"
        )
        return {"plan": plan}
    return gemini_plan


def make_gpt_review_node(model):
    """② GPT：审核计划，输出结构化 Review（approved / issues / severity / suggestions）"""
    structured = model.with_structured_output(Review)

    def gpt_review(state: CollaborationState) -> dict:
        review: Review = structured.invoke(
            f"审核以下计划。不完整、有风险或不清晰时给出问题列表、严重级别和修改建议。\n\n"
            f"计划：{state['plan'].model_dump_json()}"
        )
        return {"review": review}
    return gpt_review


def make_deepseek_execute_node(model):
    """③ DeepSeek：执行已批准的计划，输出 ExecutionReport"""
    structured = model.with_structured_output(ExecutionReport)

    def deepseek_execute(state: CollaborationState) -> dict:
        execution: ExecutionReport = structured.invoke(
            f"严格按计划执行，输出执行产物、日志/测试输出、以及遇到的报错与假设。\n\n"
            f"计划：{state['plan'].model_dump_json()}"
        )
        return {"execution": execution}
    return deepseek_execute


def make_gpt_refine_node(model):
    """④ GPT：复核执行结果，输出 RevisedPlan（优化规划 / 补丁计划）"""
    structured = model.with_structured_output(RevisedPlan)

    def gpt_refine(state: CollaborationState) -> dict:
        revised: RevisedPlan = structured.invoke(
            f"复核执行反馈，给出调整后的新方案/补丁计划与修正后的验收标准。"
            f"若执行已达标，patches 返回空列表。\n\n执行反馈：{state['execution'].model_dump_json()}"
        )
        return {"revised_plan": revised}
    return gpt_refine


def make_deepseek_fix_node(model):
    """⑤ DeepSeek：按修正计划修复，输出 FixReport（最终产物 + 变更说明）"""
    structured = model.with_structured_output(FixReport)

    def deepseek_fix(state: CollaborationState) -> dict:
        fix: FixReport = structured.invoke(
            f"按修正计划修复执行产物，输出修复后的最终产物和变更说明。\n\n"
            f"修正计划：{state['revised_plan'].model_dump_json()}\n\n"
            f"当前产物：{state['execution'].artifact}"
        )
        return {"fix": fix}
    return deepseek_fix
```

> **达标判定**：`gpt_refine` 用 `revised_plan.patches` 是否为空作为「执行已达标」的信号；路由据此决定是进入 `deepseek_fix` 还是 `END`（见 3.3）。

### 3.3 组装图

```python
from langgraph.graph import StateGraph, START, END

def build_graph(gemini, gpt, deepseek, checkpointer):
    g = StateGraph(CollaborationState)

    g.add_node("gemini_plan", make_gemini_plan_node(gemini))
    g.add_node("gpt_review", make_gpt_review_node(gpt))
    g.add_node("human_approval", human_approval_node)   # 见第 4 节
    g.add_node("deepseek_execute", make_deepseek_execute_node(deepseek))
    g.add_node("gpt_refine", make_gpt_refine_node(gpt))
    g.add_node("deepseek_fix", make_deepseek_fix_node(deepseek))

    g.add_edge(START, "gemini_plan")
    g.add_edge("gemini_plan", "gpt_review")
    g.add_edge("gpt_review", "human_approval")

    # 计划回环：人工不通过 → 重新规划；通过 → 执行
    g.add_conditional_edges(
        "human_approval",
        route_after_approval,          # 见 4.2
        {"replan": "gemini_plan", "execute": "deepseek_execute"},
    )

    g.add_edge("deepseek_execute", "gpt_refine")

    # 二次修正回环：修订计划非空 → 修复 → 复检；patches 为空（已达标）→ 结束
    g.add_conditional_edges(
        "gpt_refine",
        route_after_refine,            # 见 4.3
        {"fix": "deepseek_fix", "done": END},
    )
    g.add_edge("deepseek_fix", "gpt_refine")   # 修复后回 gpt_refine 复检

    return g.compile(checkpointer=checkpointer)
```

> 路由函数 `route_after_refine` 以 `state["revised_plan"].patches` 是否为空判定达标，并叠加 `iterations` 上限，见 4.3。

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

**FastAPI 里必须在 lifespan 中初始化**：异步 checkpointer 是异步上下文管理器，连接生命周期绑定在 `lifespan` 内，因此 `await checkpointer.setup()`（建表）与 `builder.compile(checkpointer=...)` 必须在同一生命周期内完成，再把编译后的图挂到 `app.state.graph` 供请求复用：

```python
from contextlib import asynccontextmanager
import os


@asynccontextmanager
async def lifespan(app: FastAPI):
    backend = os.getenv("CHECKPOINTER_BACKEND", "sqlite").lower()
    builder = build_graph(gemini, gpt, deepseek)   # 只搭图，不 compile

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

        builder = build_graph(gemini, gpt, deepseek)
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

**调用与恢复**：

```python
graph = build_graph(gemini, gpt, deepseek, checkpointer)

config = {"configurable": {"thread_id": "task-001"}}

# 首次运行：会在 human_approval 处中断
result = graph.invoke({"messages": [HumanMessage(content="...")]}, config)

# 之后（可能是另一个进程 / 重启后）用同一 thread_id 恢复：
# 1. 查看当前状态快照
snapshot = graph.get_state(config)
# 2. 携带人工决定，用 None 作为新输入继续（从断点恢复，不重复已跑节点）
graph.invoke(None, config)   # 配合 Command(resume=...) 见 4.2
```

> **关键点**：
> 1. `thread_id` 是恢复的钥匙。把它和「审批待办」一起存到业务侧（数据库/队列），人工审批后按 `thread_id` 回填并 `resume`。
> 2. **必须调用 `await checkpointer.setup()`**——首次使用 SQLite/Postgres 会自动创建 checkpoint 数据表与索引，lifespan 启动阶段执行一次即可。
> 3. **重启后恢复挂起线程**——只要 `checkpoints.db` 文件或 Postgres 库还在，客户端直接对原挂起时的 `thread_id` 发 `resume`，LangGraph 自动从数据库读最新 checkpoint 继续执行，无需任何额外重放。

### 4.2 interrupt 人工审批节点

LangGraph 的 `interrupt()` 让节点暂停并把一个值「抛」给外部，外部拿到人工决定后用 `Command(resume=...)` 恢复。

```python
from langgraph.types import interrupt, Command


def human_approval_node(state: CollaborationState) -> dict:
    # 暂停，等待人工审批。传给外部的 payload 携带结构化的 plan 与 review。
    decision = interrupt({
        "question": "请审批以下计划是否放行执行：",
        "plan": state["plan"].model_dump(),          # 结构化 Plan → dict
        "review": state["review"].model_dump(),      # 结构化 Review（含 issues/severity）
    })
    # 人工返回的 decision（例如 {"approved": True, "comment": "..."}）
    approved = decision.get("approved", False)
    return {"human_approved": approved,
            "human_comment": decision.get("comment", "")}


def route_after_approval(state: CollaborationState) -> str:
    # GPT 已批准 + 人工已放行，才进入执行；否则回规划
    gpt_ok = state["review"].approved
    if gpt_ok and state["human_approved"]:
        return "execute"
    return "replan"
```

**外部审批与恢复**（服务端视角）：

```python
# 运行到 human_approval 时，graph.invoke 会抛 GraphInterrupt
try:
    graph.invoke({"messages": [...]}, config)
except GraphInterrupt as e:
    # e.interrupts[0].value 就是上面传给外部的 payload
    pending = e.interrupts[0].value
    # 把 pending 连同 thread_id 存入待审批队列，返回给前端等待

# 人工审批完成后，用 Command(resume=...) 从断点继续：
from langgraph.types import Command

graph.invoke(
    Command(resume={"approved": True, "comment": "OK"}),
    config,   # 同一个 thread_id
)
```

> 注意：`interrupt()` 需要 checkpointer 存在；没有 checkpointer 时 `invoke` 会因 `__interrupt__` 无持久化位置而失败。所以第 4.1 与 4.2 必须同时配置。

### 4.3 回环防死循环

在 `gpt_refine` 路由里，以「修订计划是否为空」判定达标，并叠加迭代上限：

```python
MAX_ITERATIONS = 3

def route_after_refine(state: CollaborationState) -> str:
    it = state.get("iterations", 0)
    # revised_plan.patches 为空 → 执行已达标 → 结束
    done = (not state["revised_plan"].patches) or (it >= MAX_ITERATIONS)
    return "done" if done else "fix"
```

并在 `deepseek_fix` 里自增 `iterations`（`return {"fix": fix, "iterations": state.get("iterations", 0) + 1}`）。`MAX_ITERATIONS` 建议 3–5。

---

## 5. 封装为服务端点（FastAPI）

把上面编译好的图包成 HTTP 服务，DSH 插件通过 HTTP 调用它（也可以后续改成进程内直连，见第 6 节）。

```python
# server.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional

app = FastAPI()

class SubmitRequest(BaseModel):
    thread_id: str
    message: str

class ApproveRequest(BaseModel):
    thread_id: str
    approved: bool
    comment: Optional[str] = None

# 待审批队列：thread_id -> payload
PENDING = {}

@app.post("/submit")
async def submit(req: SubmitRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    try:
        result = graph.invoke(
            {"messages": [HumanMessage(content=req.message)]}, config
        )
        # 结构化字段序列化为 dict 返回
        fix = result.get("fix")
        return {"status": "done",
                "result": fix.final_artifact if fix else None,
                "report": fix.model_dump() if fix else None}
    except GraphInterrupt as e:
        payload = e.interrupts[0].value
        PENDING[req.thread_id] = payload
        return {"status": "pending_approval", "payload": payload}

@app.post("/approve")
async def approve(req: ApproveRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    # 从断点恢复（同一 thread_id + checkpointer）
    result = graph.invoke(
        Command(resume={"approved": req.approved, "comment": req.comment}),
        config,
    )
    PENDING.pop(req.thread_id, None)
    fix = result.get("fix")
    return {"status": "done",
            "result": fix.final_artifact if fix else None,
            "report": fix.model_dump() if fix else None}

@app.get("/state/{thread_id}")
async def get_state(thread_id: str):
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    return {"next": snapshot.next, "values": snapshot.values}
```

**`/health` 健康检查端点**（配合连接池，见 4.1）：主动校验连接池连通性并暴露池统计，供容器编排/反向代理探针识别。注意 `pool.get_stats()` 只读计数器，必须叠加 `await pool.check()` 才能真正验证数据库可达并顺手剔除失效空闲连接：

```python
from fastapi.responses import JSONResponse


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

第 5 节的 `/submit` 是**同步阻塞**接口——DSH 在 `invoke` 跑完整个图之前只能干等，最后一次性拿到 `FixReport`。这对短任务够用，但**看不到「Gemini 规划中 → GPT 审核中 → DeepSeek 执行中 → …」的流转过程**，人工审批卡点也无法在过程中弹出。要解决，核心是把 LangGraph 的 `astream` 事件流翻译成 SSE，DSH 边跑边收。

### 6.1 三层流转架构

```
LangGraph 子图（astream: updates + custom + messages）
        │
        ▼
流式桥接 / 插件适配器（过滤噪音、统一事件协议、透传 SSE/WS）
        │
        ▼
DSH（更新阶段提示、展示中间产物、写文件/Diff、触发人工审批卡点）
```

- **LangGraph 层**：`astream(..., stream_mode=["updates", "custom", "messages"])` 产出三类事件——`updates`（节点完成的状态增量）、`custom`（节点用 `get_stream_writer()` 主动上报的阶段/摘要）、`messages`（逐 Token 流）。
- **适配层**：把原始 chunk 归一化成 DSH 易消费的事件（`stage_start` / `node_done` / `artifact` / `interrupt` / `done` / `error`）。
- **DSH 展示层**：主对话区显示当前阶段与关键摘要；工作区/编辑器查看落盘文件或 Diff；遇到 `interrupt` 弹出审批入口。

### 6.2 节点内主动上报（`get_stream_writer`）

在节点里用 `get_stream_writer()` 推「阶段开始 / 阶段结束 + 关键摘要」，而不是把每个 Token 都往外推：

```python
from langgraph.config import get_stream_writer


def gemini_plan_node(state: CollaborationState) -> dict:
    writer = get_stream_writer()
    writer({"stage": "gemini_plan", "summary": "正在拆解任务并生成初始方案..."})
    plan: Plan = structured_gemini.invoke(f"需求：{state['messages'][-1].content}")
    writer({"stage": "gemini_plan", "summary": "方案已生成",
            "preview": plan.model_dump()})
    return {"plan": plan}
```

> 导入路径已核实：`get_stream_writer` 从 `langgraph.config` 导入（见 [reference.langchain.com/python/langgraph/config/get_stream_writer](https://reference.langchain.com/python/langgraph/config/get_stream_writer)）。`writer()` 只在 `stream_mode` 含 `"custom"` 时才产生输出，`invoke` 时是 no-op，因此不影响第 5 节的同步端点。

### 6.3 FastAPI SSE 端点：抽公共生成器 + `/resume-workflow`

把 `astream` 的 `updates` + `custom` 事件转成 SSE。关键是把「事件生成」抽成一个公共 helper（`stream_graph_events`），这样 `/stream-workflow`（首次启动）和 `/resume-workflow`（中断后恢复）复用同一套 `updates` / `custom` / `interrupt` 检测逻辑，避免两处重复：

```python
import json
from typing import Any
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langgraph.types import Command


class StartRequest(BaseModel):
    thread_id: str
    message: str


class ResumeRequest(BaseModel):
    thread_id: str
    resume: dict[str, Any]  # 例如 {"approved": true, "comment": "..."}


async def stream_graph_events(graph_input: Any, thread_id: str):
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
                # 节点主动发出的阶段进度 / 中间摘要
                yield f"event: progress\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

            elif event_type == "updates":
                # interrupt 触发时，updates 里出现 "__interrupt__" 键
                if "__interrupt__" in data:
                    interrupted = True
                    for intr in data["__interrupt__"]:
                        payload = intr.value if hasattr(intr, "value") else intr
                        yield f"event: interrupt\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    continue  # 这一帧只有中断载荷，不再当作 node_done

                # 每个节点执行完提交的状态增量
                for node_name, state_delta in data.items():
                    yield (f"event: node_done\ndata: "
                           f"{json.dumps({'node': node_name, 'delta': state_delta}, ensure_ascii=False)}\n\n")

        # 只有「没有触发 interrupt」时才算真正结束；触发过则等 /resume-workflow 继续
        if not interrupted:
            yield f"event: done\ndata: {json.dumps({'status': 'completed'})}\n\n"
    except Exception as exc:
        # 生产环境记录完整堆栈，仅返回安全摘要
        yield f"event: error\ndata: {json.dumps({'message': str(exc)})}\n\n"


@app.post("/stream-workflow")
async def stream_workflow(req: StartRequest):
    initial_input = {"messages": [HumanMessage(content=req.message)]}
    return StreamingResponse(
        stream_graph_events(initial_input, req.thread_id),
        media_type="text/event-stream",
    )


@app.post("/resume-workflow")
async def resume_workflow(req: ResumeRequest):
    # 同一 thread_id + Command(resume=...) → 从挂起节点继续，不重跑前面的节点
    return StreamingResponse(
        stream_graph_events(Command(resume=req.resume), req.thread_id),
        media_type="text/event-stream",
    )
```

> **`version="v2"` 与 chunk 结构**：v2 下每个 chunk 是 `{"type": ..., "data": ...}`，`type` 取 `custom`/`updates`/`messages`/`values` 之一，是当前文档化的流式输出格式（见 [Stream output format (v2)](https://docs.langchain.com/oss/python/langgraph/streaming)）。`messages` 模式会逐 Token 推，工程/状态流转场景优先用 `custom` + `updates`，避免刷屏。

> **恢复流程的两个关键点**：
> 1. **区分 interrupt 与正常 done**——节点调用 `interrupt()` 时，本轮流式应发 `event: interrupt` 且**不要提前发 `event: done`**，否则前端会误以为整个任务已结束。等 `/resume-workflow` 把后续节点跑完且不再触发新 interrupt，才发 `done`。
> 2. **thread_id 必须完全一致**——`Command(resume=...)` 依赖 checkpointer 按 `config["configurable"]["thread_id"]` 找回挂起时的图状态与待恢复节点；thread_id 传错会导致恢复失败或找不到状态。

### 6.4 人工审批的中断事件如何流式化

`interrupt()` 在 `astream` 下会以 `__interrupt__` 事件形式出现在 `updates` 里。落地做法（已体现在 6.3 的 `stream_graph_events`）：

- 在生成器里检测 `__interrupt__` 键，`yield` 一条 `event: interrupt`，把待审 `plan`/`review` 载荷原样带给前端；
- DSH 端收到 `interrupt` 后渲染审批卡片；
- 用户拍板后 `POST /resume-workflow`（`{thread_id, resume}`），服务端包成 `Command(resume=...)` 继续，剩余节点事件由**同一条续读流**推送。

连续多次 interrupt 无需改前端协议：恢复后又走到下一个需人工确认的节点时，服务端再次发 `event: interrupt`，前端递归调用 `/resume-workflow`，形成天然的多轮断点恢复闭环。

### 6.5 二次修正回环的「二次中断」（修复次数耗尽）

当「GPT 优化规划 → DeepSeek 修复」回环把修复次数耗尽仍未收敛时，应触发**第二次 interrupt** 把决策权交还人工，而非静默结束或死循环。关键控制逻辑：

1. **执行/修复失败进回环**：`deepseek_execute`/`deepseek_fix` 产出非空 `errors` 且 `iterations < MAX_ITERATIONS` 时，路由到 `gpt_refine`；
2. **修复后重新校验**：`deepseek_fix` 完成后经 `route_after_refine` 检查 `patches` 是否为空；为空则 `END`，非空且未超上限继续 `gpt_refine`；
3. **达上限触发二次 interrupt**：`errors` 非空且 `iterations >= MAX_ITERATIONS` 时，路由到 `retry_exhausted_interrupt` 节点触发 `interrupt`，把当前方案、最新报错、已尝试次数交还人工决定 `action: "retry_more"`（调大上限再试）或 `action: "stop"`（终止交付）。

```python
def retry_exhausted_interrupt_node(state: CollaborationState) -> dict:
    writer = get_stream_writer()
    writer({"stage": "gpt_refine", "summary": f"修复已达上限（{state['iterations']} 次），等待人工决策..."})

    human_cmd = interrupt({
        "stage": "gpt_refine",
        "prompt": "修复次数已达上限，请选择继续追加一轮修复或终止任务",
        "draft": state["plan"].model_dump(),
        "error": state["execution"].errors,
        "iterations": state["iterations"],
    })

    if str(human_cmd.get("action", "stop")).lower() == "retry_more":
        return {"extra_retries": int(human_cmd.get("extra_retries", 1))}
    return {"force_stop": True}


def route_after_refine(state: CollaborationState) -> str:
    if state.get("force_stop"):
        return END
    if not state["execution"].errors:           # 无错 → 收敛
        return END
    if state["iterations"] < MAX_ITERATIONS:    # 未超上限 → 继续修复
        return "gpt_refine"
    return "retry_exhausted_interrupt"          # 超上限 → 二次 interrupt


def route_after_exhausted(state: CollaborationState) -> str:
    return END if state.get("force_stop") else "gpt_refine"
```

> **计数器语义**：`iterations` 只在进入 `gpt_refine` 节点时递增；耗尽后人工选择「再试一轮」时只调大 `MAX_ITERATIONS`（不直接改 `iterations`），随后流转到 `gpt_refine` 时 `iterations` 才自然 +1，计数语义保持一致。
>
> **二次中断由真实错误触发，而非硬编码模拟**：上面的示例演示了控制流；生产里 `errors` 非空应由真实的执行/校验结果决定（`execution.errors` 来自 DeepSeek 执行或修复节点的真实报错），不要像最小演示那样在节点里写死 `still_failing` 来凑中断。

### 6.6 推送粒度与断线重连

- **粒度**：只推「节点切换 + 关键结论/报错 + 文件路径 + 最终产物」；长文本细节落盘或折叠，不推逐字 Token。
- **持久化**：生产用 `AsyncSqliteSaver`/`AsyncPostgresSaver`（在 lifespan 里 `setup()` 并 compile，见 4.1），每次运行分配独立 `thread_id`；SSE 断开后凭 `thread_id` 从最新 checkpoint 续查状态或恢复执行。

### 6.7 TypeScript 客户端消费 SSE（DSH 插件 `client.js`）

DSH 插件客户端读 SSE 时，用 `fetch` + `ReadableStream` 解析比原生 `EventSource` 更灵活（原生 `EventSource` 只支持 GET，且无法方便地在 interrupt 时携带 `threadId` 发 POST 恢复）。关键点：**按空行切帧**（而非按单行），用 `event:` 累积当前事件名、`data:` 取载荷，`TextDecoder(stream: true)` 处理跨 chunk 截断：

```ts
export type HarnessStage =
  | "gemini_plan" | "gpt_review" | "deepseek_execute"
  | "gpt_refine" | "deepseek_fix";

export interface InterruptPayload {
  stage: HarnessStage;
  prompt: string;
  draft?: unknown;
  error?: string;
  iterations?: number;
}

export interface HarnessAdapter {
  setStage(stage: HarnessStage, summary: string): void;   // 驱动顶栏/进度条
  upsertArtifact(key: string, content: unknown): void;    // 驱动工作区/结果卡片（原地更新）
  onError(message: string): void;
  onComplete(): void;
  requestHumanInput(threadId: string, payload: InterruptPayload):
    Promise<{ approved?: boolean; action?: string; notes: string }>;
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
  // 中断恢复是「递归续读流」，不是重开新任务
  const handleInterrupt = async (payload: InterruptPayload) => {
    adapter.setStage(payload.stage, "等待人工确认...");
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
> 1. **中断恢复是递归续读，不是重开新任务**——收到 `interrupt` 后暂停当前流，拿到人工/订阅端反馈后 `POST /resume-workflow` 带同一 `threadId`，LangGraph 从 checkpoint 恢复并继续吐剩余 SSE，客户端用同一个 `consumeSseStream` 接下去即可。
> 2. **「流转状态」与「产物」分槽展示**——`setStage` 驱动顶栏/进度条（当前在 `gpt_review` 还是 `deepseek_fix`）；`upsertArtifact` 驱动工作区面板/Diff/结果卡片。多轮修复时产物原地更新，不刷满聊天框。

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

```
dslg-plugin/
├── package.json
├── cordis.patch.yml
├── index.js              # Host 端：注册 Agent 工具
├── client.js             # Client 端：审批 UI（可选）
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

```js
/** Host 端：把 LangGraph 协作链路暴露为 Agent 工具，并在审批时暂停等待。 */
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

  // 2) 注册「人工审批」工具
  ctx.tools.register({
    name: 'langgraph_collab_approve',
    description: '对协作链路中断的计划进行人工审批',
    parameters: {
      type: 'object',
      properties: {
        thread_id: { type: 'string', description: '待审批任务的 thread_id' },
        approved: { type: 'boolean', description: '是否放行' },
        comment: { type: 'string', description: '审批意见' },
      },
      required: ['thread_id', 'approved'],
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

> **DSH 工具注册方式以运行时的 `cordis_inspect_query`（`Tools` Service）为准**。上面的 `ctx.tools.register({ name, description, parameters, execute })` 是工具定义的通用形态；不同 DSH 版本的精确签名（是否 `schema` 字段、是否 `async` 返回 `{ content }`）需在安装后通过运行时检查确认。若本会话提供 `cordis_inspect_list`/`cordis_inspect_query`，应先查询 `Tools` 服务的 `register`/`define` 实际签名再落地。工具定义遵循「描述行为而非实现」「参数规则写在参数上」的原则。

### 7.6 审批中断如何「回传」给 DSH 会话

DSH 的工具执行是「Agent 调用 → 工具返回」。当 `submit` 返回 `{status: "pending_approval", payload}` 时：

1. Agent 拿到 `pending_approval` 状态，把 `payload` 里的计划内容呈现给用户（或由插件 Client 端 `client.js` 渲染审批卡片）；
2. 用户批准后，Agent 调用 `langgraph_collab_approve`，插件 `POST /approve`，Python 侧 `Command(resume=...)` 从断点继续跑完剩余链路；
3. 最终结果随 `/approve` 的响应返回给 Agent。

这种「工具返回待审批 → Agent 转述 → 用户拍板 → 再调工具恢复」的模式，天然复用了 DSH 的**会话日志（唯一事实源）**机制：审批过程被记录为会话事件，可 fork/resume/replay。

> **流式与工具两种消费方式的取舍**：工具调用（`submit`/`approve`）适合「Agent 驱动、结果结构化回传」的场景；第 6 节的 SSE（`/stream-workflow`）适合「让用户在 DSH 面板里实时看阶段流转」的场景。二者可并存——工具负责推进链路，SSE 负责把 `progress`/`node_done` 事件渲染到面板/卡片。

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
# 1) 启动 Python 协作后端（第 5 节）
uvicorn server:app --host 127.0.0.1 --port 8000

# 2) 安装并启用 DSH 插件（第 7 节）

# 3) 在 DSH 会话中测试：
#    - 让 Agent 调用 langgraph_collab_submit 发起任务
#    - 确认返回 pending_approval 并呈现计划
#    - 人工批准后调用 langgraph_collab_approve 续跑
# 4) 想看阶段流转时，走 /stream-workflow SSE 端点（第 6 节）
```

### 8.2 验证清单

- [ ] `gemini_plan` 产出合法 `Plan`（含 `goal`/`steps`/`acceptance`/`risks`），Pydantic 校验通过；
- [ ] `gpt_review` 产出合法 `Review`，`approved` 字段正确反映问题列表是否为空；
- [ ] `gpt_review` 判定不通过（`approved=False`）时走计划回环；
- [ ] `human_approval` 处 `GraphInterrupt` 正常抛出，payload 携带序列化后的 `plan`/`review`；`/state/{thread_id}` 能看到 `next` 停在审批节点；
- [ ] 审批后 `Command(resume=...)` 从断点继续，**不重跑** Gemini/GPT 审核；
- [ ] `deepseek_execute` 产出合法 `ExecutionReport`（含 `artifact`/`logs`/`errors`）；
- [ ] `gpt_refine` 产出合法 `RevisedPlan`；`patches` 非空时进入 `deepseek_fix` 并回环，为空时 `END`；
- [ ] `deepseek_fix` 产出合法 `FixReport`（含 `final_artifact`/`changelog`）；
- [ ] `iterations` 上限触发后能正常结束而非死循环；
- [ ] 修复次数耗尽时触发二次 `interrupt`，`action: "retry_more"` 能再试一轮、`action: "stop"` 能终止交付；
- [ ] 服务重启后，用同一 `thread_id` 能恢复未完成链路（SQLite/Postgres checkpointer）；
- [ ] `/stream-workflow` SSE 端能按 `progress`/`node_done` 顺序推出各阶段，DSH 端能看到阶段流转而非只等结果；
- [ ] `interrupt` 时发 `event: interrupt` 且不发 `event: done`；`/resume-workflow` 用同一 `thread_id` 续跑且不重跑前面节点；
- [ ] `/health` 返回 200 且连接池统计正确；断开数据库后返回 503；
- [ ] DSH 侧工具注册成功，审批过程记录在会话日志中，可 fork/replay。

### 8.3 常见坑

1. **`interrupt` 必须配 checkpointer**，否则报错；2. **`resume` 必须用同一个 `thread_id`**，否则会新开一次执行；
3. **回环必须有出口**（`iterations` 上限 / `patches` 为空的终态），否则无限循环；
4. **`with_structured_output` 依赖模型的 function-calling 能力**——Gemini/GPT/DeepSeek 均支持，但若某模型不支持，会退化为自由文本并抛 schema 校验错误，需配 `Error handling` 策略（见 LangChain structured-output 文档）；
5. **`get_stream_writer` 只在 `stream_mode` 含 `"custom"` 时才有输出**——`invoke` 时是 no-op，所以想看到流转必须走 `astream`；
6. **`messages` 流式模式逐 Token 推，容易刷屏**——工程/状态流转场景优先 `updates` + `custom`；
7. **DeepSeek 接入**用 OpenAI 兼容端点时，`base_url` 要指向 `https://api.deepseek.com`；
8. **密钥不要写进插件 config**，用 DSH 的 `ctx.credentials.modifyRecord()` 存 Secret（见 `references/configuration.md`），或由 Python 后端从环境变量读取；
9. **interrupt 时不要提前发 `done`**——否则前端误判任务已结束，不再等 `/resume-workflow`；
10. **恢复必须用同一 `thread_id` 且 `Command(resume=...)`**——thread_id 传错会找不到断点状态，重新 `invoke` 初始输入会重跑整个图；
11. **二次中断要由真实 `errors` 触发**——不要在节点里硬编码 `still_failing` 模拟失败来凑中断；演示用，生产以实际执行/校验结果为准；
12. **`retry_count`/`iterations` 只在进 `gpt_refine` 时递增**——耗尽后「再试一轮」只调大上限，别在 interrupt 节点里直接改计数，否则计数语义错乱；
13. **FastAPI 异步服务别用同步 `SqliteSaver`/`PostgresSaver`**——会阻塞 async 事件循环；用 `AsyncSqliteSaver`/`AsyncPostgresSaver`，并在 `lifespan` 里 `await checkpointer.setup()` + `compile`，挂到 `app.state`；
14. **异步 checkpointer 必须用 `from_conn_string` 且 `async with` 管理生命周期**——`setup()` 建表只能在连接存活期内调用一次，图编译也必须在同一 `lifespan` 上下文内完成；
15. **生产并发别用单连接 Postgres saver**——改用 `AsyncConnectionPool`，务必 `open=False` + 显式 `await pool.open()/wait()`，`kwargs` 配 `autocommit=True` + `row_factory=dict_row`，`max_size` 匹配并发流数，否则连接争抢/耗尽；
16. **`/health` 别只读 `get_stats()`**——计数器不能证明数据库可达；叠加 `await pool.check()` 才能真实验证连通并剔除失效空闲连接，异常时返回 503 让探针摘流量。

### 8.4 端到端冒烟测试（httpx 异步）

下面脚本验证 `/health` → `/stream-workflow` 首次 interrupt → `/resume-workflow` 恢复直到 `done`（或二次 interrupt 再停止）的全链路，每次用独立 `thread_id` 避免与历史 checkpoint 混淆：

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

        # 2. 启动工作流，期待首次 interrupt（审核）
        start = await read_sse_until_pause_or_end(
            client, "POST", "/stream-workflow",
            {"thread_id": thread_id,
             "task": "实现高并发订单扣减并补充单元测试",
             "max_retries": 1})
        assert any(e["event"] == "interrupt" for e in start), "未收到 interrupt"

        # 3. 恢复（审核通过）
        resume = await read_sse_until_pause_or_end(
            client, "POST", "/resume-workflow",
            {"thread_id": thread_id,
             "resume": {"approved": True, "notes": "注意幂等性与锁超时"}})

        # 4. 若触发二次 interrupt（修复耗尽），发停止指令收尾
        if any(e["event"] == "interrupt" for e in resume):
            final = await read_sse_until_pause_or_end(
                client, "POST", "/resume-workflow",
                {"thread_id": thread_id,
                 "resume": {"action": "stop", "notes": "冒烟验证结束"}})
            assert any(e["event"] == "done" for e in final), "二次恢复后应 done"
        else:
            assert any(e["event"] == "done" for e in resume), "恢复后应 done"
        print("端到端验证通过！")


if __name__ == "__main__":
    asyncio.run(main())
```

> 运行：先 `uvicorn server:app --host 127.0.0.1 --port 8000`，再 `python test_workflow_e2e.py`。脚本兼容多行 `data:`（空行前用 `"\n".join` 合并再 `json.loads`），覆盖健康检查 200、启动后 interrupt、同一 `thread_id` 恢复、最终 `done` 四项断言。

### 8.5 pytest 进程内测试（ASGITransport + lifespan）

上面的 e2e 脚本需要先起 uvicorn 进程。若想在 pytest 里**不启动外部进程**直接测 FastAPI，用 `httpx.ASGITransport(app=app)` 在内存里调 ASGI 应用。**关键：必须手动进入 `async with app.router.lifespan_context(app)`**，否则 `request.app.state` 不会跑 lifespan 启动逻辑（连接池/建表/`compile` 都不执行）：

```python
# test_workflow_api.py
import json
import uuid
import httpx
import pytest

from app import app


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
    # 手动进入 lifespan，确保连接池/建表/compile 都执行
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
async def test_workflow_interrupt_and_resume_stop(api_client):
    thread_id = f"pytest-{uuid.uuid4().hex[:8]}"
    start = await collect_sse_until_pause_or_end(
        api_client, "POST", "/stream-workflow",
        {"thread_id": thread_id, "task": "实现高并发订单扣减并补充单元测试", "max_retries": 1})
    interrupts = [e for e in start if e["event"] == "interrupt"]
    assert len(interrupts) == 1
    assert interrupts[0]["data"]["stage"] == "gpt_review"

    resume = await collect_sse_until_pause_or_end(
        api_client, "POST", "/resume-workflow",
        {"thread_id": thread_id,
         "resume": {"approved": True, "notes": "补充并发锁超时与幂等键"}})
    if any(e["event"] == "interrupt" for e in resume):
        final = await collect_sse_until_pause_or_end(
            api_client, "POST", "/resume-workflow",
            {"thread_id": thread_id, "resume": {"action": "stop", "notes": "测试结束"}})
        assert any(e["event"] == "done" for e in final)
    else:
        assert any(e["event"] == "done" for e in resume)


@pytest.mark.asyncio
async def test_workflow_rejected_review_ends_cleanly(api_client):
    thread_id = f"pytest-reject-{uuid.uuid4().hex[:8]}"
    start = await collect_sse_until_pause_or_end(
        api_client, "POST", "/stream-workflow",
        {"thread_id": thread_id, "task": "重构支付回调处理逻辑", "max_retries": 1})
    assert any(e["event"] == "interrupt" for e in start)
    resume = await collect_sse_until_pause_or_end(
        api_client, "POST", "/resume-workflow",
        {"thread_id": thread_id, "resume": {"approved": False, "notes": "方案缺少对账补偿步骤"}})
    assert any(e["event"] == "done" for e in resume)
```

> 运行：`pytest -v`（需 `pytest-asyncio`）。`api_client` fixture 在每个用例前后进入/退出 lifespan，连接池开闭干净无跨用例残留；`uuid4` 隔离 `thread_id` 避免历史 checkpoint 干扰断言。

### 8.6 模型依赖注入（让测试确定性，不烧真实 API）

上面对接真实 Gemini/GPT/DeepSeek 的用例会烧钱且不稳定。**把 5 个模型动作抽成可替换的 `ModelAdapters` 协议**，构建图时注入，测试时换成可编程假对象——这是让链路可测的骨架设计：

```python
# adapters.py
from dataclasses import dataclass
from typing import Protocol


class PlannerAdapter(Protocol):
    async def plan(self, task: str) -> str: ...


class ReviewerAdapter(Protocol):
    async def review_plan(self, task: str, plan: str) -> tuple[bool, str]: ...
    async def refine_plan(self, task, plan, error, notes, retry_count) -> str: ...


class ExecutorAdapter(Protocol):
    async def execute(self, plan: str, notes: str) -> tuple[str, str]: ...
    async def fix(self, plan, notes, prev_output, error, retry_count) -> tuple[str, str]: ...


@dataclass
class ModelAdapters:
    planner: PlannerAdapter
    reviewer: ReviewerAdapter
    executor: ExecutorAdapter
```

节点函数从 `config["configurable"]["adapters"]`（或闭包）读取对应 adapter，这样单请求与多并发测试互不污染全局状态。测试侧用假对象精确控制「执行首次报错 → 优化第 1 轮 → 修复第 1 轮成功收敛」：

```python
# test_model_adapters.py（片段）
class FakeGeminiPlanner:
    def __init__(self, plan_text="[Mock Plan] 分步实现并验证"):
        self.plan_text, self.calls = plan_text, []
    async def plan(self, task):
        self.calls.append(task)
        return f"{self.plan_text} -> {task}"


class FakeGptReviewer:
    def __init__(self, review_result=(True, "注意幂等键"), refined_prefix="[Refined Plan]"):
        self.review_result, self.refined_prefix = review_result, refined_prefix
        self.review_calls, self.refine_calls = [], []
    async def review_plan(self, task, plan):
        self.review_calls.append((task, plan)); return self.review_result
    async def refine_plan(self, task, plan, error, notes, retry_count):
        self.refine_calls.append(retry_count)
        return f"{self.refined_prefix} #{retry_count}: 修复 {error}"


class FakeDeepSeekExecutor:
    def __init__(self, fail_first_fix=False):
        self.fail_first_fix, self.exec_calls, self.fix_calls = fail_first_fix, 0, 0
    async def execute(self, plan, notes):
        self.exec_calls += 1
        return ("首次执行已落盘", "TimeoutError: 锁等待超时")
    async def fix(self, plan, notes, prev_output, error, retry_count):
        self.fix_calls += 1
        if self.fail_first_fix and retry_count == 1:
            return ("修复尝试 #1 仍失败", "AssertionError: 仍未通过断言")
        return (f"修复成功（第 {retry_count} 轮）", "")
```

**注入与断言**（关键：在 `lifespan_context` 内把假对象挂到 `app.state`，让图的 `configurable.adapters` 指向它们，再断言调用顺序）：

```python
@pytest.mark.asyncio
async def test_plan_review_execute_refine_fix_converges():
    planner, reviewer, executor = FakeGeminiPlanner(), FakeGptReviewer(), FakeDeepSeekExecutor()
    async with app.router.lifespan_context(app):
        app.state.test_adapters = {"planner": planner, "reviewer": reviewer, "executor": executor}
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=30.0) as client:
            thread_id = f"di-{uuid.uuid4().hex[:8]}"
            events = await read_sse_events(client, "/stream-workflow",
                {"thread_id": thread_id, "task": "优化库存扣减接口", "max_retries": 2})
            if any(e["event"] == "interrupt" for e in events):
                events = await read_sse_events(client, "/resume-workflow",
                    {"thread_id": thread_id, "resume": {"approved": True, "notes": "放行执行"}})
            assert any(e["event"] == "done" for e in events)
            assert len(planner.calls) == 1            # 规划一次
            assert executor.exec_calls == 1           # 执行一次
            assert len(reviewer.refine_calls) == 1    # 优化一次
            assert executor.fix_calls == 1            # 修复一次
```

**monkeypatch 替代法**（验证「审核驳回就不该执行」这类负向分支）：

```python
@pytest.mark.asyncio
async def test_monkeypatch_blocks_execution_when_review_rejected(monkeypatch):
    exec_called = False
    async def fake_review(self, task, plan): return (False, "缺少回滚方案，驳回")
    async def fake_execute(self, plan, notes):
        nonlocal exec_called; exec_called = True; return ("不应执行", "")
    import app as app_module
    monkeypatch.setattr(app_module.DefaultReviewer, "review_plan", fake_review)
    monkeypatch.setattr(app_module.DefaultExecutor, "execute", fake_execute)
    # ... 走 /stream-workflow + resume(approved=False)，断言 done 且 exec_called is False
```

> **选型与避坑**：① 优先依赖注入、少用全局 monkeypatch——注入把模型客户端与图解耦，参数化多轮失败/超时/格式异常时只需换假对象，无跨用例补丁残留；② 明确区分「节点内自动调审核/优化」与「`interrupt()` 暂停等外部输入」——测纯自动流转让假适配器直接返回结果，测人机协作则保留 `interrupt()` 走 `/resume-workflow` 传模拟人工响应；③ 让假对象记录 `calls`/`retry_count` 历史，直接断言「执行→报错→优化→修复→收敛/达上限」的顺序完全符合预期。

---

## 9. 依赖与密钥清单

| 项 | 值 | 存放位置 |
|---|---|---|
| Python 依赖 | `langgraph`、`langchain-core`、`langchain-google-genai`、`langchain-openai`、`langchain-deepseek`、`fastapi`、`uvicorn`、`langgraph-checkpoint-sqlite`+`aiosqlite`（或 `langgraph-checkpoint-postgres`+`psycopg[binary]`+`psycopg-pool`）、`httpx`（e2e/进程内测试）、`pytest`+`pytest-asyncio`（单元测试） | 后端 venv |
| Checkpointer | `AsyncSqliteSaver` / `AsyncPostgresSaver`（生产，FastAPI 异步）、`MemorySaver`（开发） | 后端 |
| `GOOGLE_API_KEY` | Gemini 密钥 | 后端环境变量 |
| `OPENAI_API_KEY` | GPT 密钥 | 后端环境变量 |
| `DEEPSEEK_API_KEY` | DeepSeek 密钥 | 后端环境变量 |
| 插件依赖 | 无（Host-only bundle 零依赖） | — |

---

## 附：可执行的最小骨架文件清单

| 文件 | 作用 |
|---|---|
| `backend/schemas.py` | 第 2.3 节的 Pydantic 契约（`Plan`/`Review`/`ExecutionReport`/`RevisedPlan`/`FixReport`） |
| `backend/adapters.py` | 第 8.6 节的 `ModelAdapters` 协议 + 默认模型适配器实现 |
| `backend/graph.py` | 第 3 节的状态、节点、图组装（`build_graph` 只搭图不 compile，接受 `ModelAdapters` 注入） |
| `backend/server.py` | 第 5 节同步端点 + `/health` + 第 6 节 SSE 流式端点（含 `/stream-workflow`、`/resume-workflow`、公共 `stream_graph_events`）+ lifespan 初始化异步 checkpointer（Postgres 生产用 `AsyncConnectionPool`） |
| `backend/requirements.txt` | 后端依赖（含 `httpx`、`pytest`、`pytest-asyncio` 用于测试） |
| `backend/test_workflow_e2e.py` | 第 8.4 节异步端到端冒烟测试 |
| `backend/test_workflow_api.py` | 第 8.5 节 pytest 进程内测试（ASGITransport + lifespan） |
| `backend/test_model_adapters.py` | 第 8.6 节模型依赖注入/确定性 mock 测试 |
| `dslg-plugin/package.json` | 插件 manifest |
| `dslg-plugin/cordis.patch.yml` | 插件 patch |
| `dslg-plugin/index.js` | Host 工具注册 |
| `dslg-plugin/client.js` | 审批 UI + 阶段流转面板 + SSE 消费器（第 6.7 节 `consumeSseStream`/`runHarnessWorkflow`） |
| `dslg-plugin/locale/{en,zh}.json` | 标题/描述元数据 |
| `dslg-plugin/icon.svg` | 图标 |
| `dslg-plugin/docs/DETAIL.md` | 详情页 |
