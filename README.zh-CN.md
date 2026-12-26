# LangGraph 多模型协作

[English](README.md) | [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/python-3.13%20tested-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-731%20passed-brightgreen.svg)](#验证)
[![Release](https://img.shields.io/badge/release-v1.3.0-blue.svg)](https://github.com/namei2001/langgraph-multi-agent-collab/releases/tag/v1.3.0)

**三个模型分工规划、审核、落地，全程有人工监督——而且不落到沙箱里真跑通 `pytest`，就不算做完。**

让一个模型自己写、自己评、自己说"通过了"，等于什么都没验证。这个项目把活拆给三个互相制衡的
模型角色，逼每一份产物进隔离沙箱真实执行，并在真正需要人拍板的地方停下来。

交付形态是两件东西：一个长期运行的 FastAPI 后端跑 LangGraph 工作流，以及一个 DSH（DeepSeek
Harness）插件，把整条链路包装成会话里的七个 Agent 工具。

---

## 核心亮点

- **角色分离，不是角色扮演。** 规划、审核、执行分属不同模型、不同 provider。审核者可以把活
  打回去，执行者永远不给自己打分。分歧是机制本身，不是故障。
- **归因驱动的容错恢复。** 复核失败不只说"要改什么"，还说"这是谁的锅"。执行层的问题回到写
  代码的人；方案层的缺陷回到规划者并**跳过审核**——自动返工不该每轮都打断人；前提不全则停下
  来要信息。
- **客观收敛。** 一次运行只有在两个独立事实同时成立时才结束：待修补丁为空，**且**沙箱报告干净。
  模型自评可以把"通过"改判成"失败"，但反过来不行。
- **分级人工断点 + 预算闸门。** 审批、挂起、以及两种预算耗尽断点，各自只暴露当下真正可用的动作。
  预算用完时工作流会**问**，而不是默默往前冲。
- **模型热切换，密钥零暴露。** 在会话里就能查、能改任意角色背后用哪个模型。配置改动是行级
  局部替换（注释原样保留）、原子生效，读接口永远不返回密钥内容——连前缀都不给。

---

## 架构

```mermaid
flowchart TD
    START([START]) --> plan["gemini_plan<br/>方案规划"]
    plan -- "plan_origin = attribution<br/>（系统自动返工，跳过审核与审批）" --> exec["deepseek_execute<br/>写代码 + 沙箱真实跑 pytest"]
    plan -- "initial / user_revise" --> review["gpt_review<br/>审核方案"]

    review --> approval{"human_approval<br/>人工审批断点"}
    approval -- approve --> exec
    approval -- "revise_partial / replan_full" --> plan
    approval -- "规划预算耗尽" --> budget{"plan_budget_interrupt<br/>停下来问，而不是继续跑"}

    budget -- execute --> exec
    budget -- replan --> plan
    budget -- stop --> DONE

    exec --> refine{"gpt_refine<br/>复核 + 归因"}

    refine -- "PASS 且客观状态干净" --> DONE([END])
    refine -- "EXECUTION_ERROR<br/>route_to=DEEPSEEK" --> fix["deepseek_fix<br/>修代码 + 沙箱复跑"]
    fix --> refine
    refine -- "PLAN_DEFECT<br/>route_to=GEMINI" --> plan
    refine -- "AMBIGUOUS_INPUT<br/>route_to=HUMAN" --> esc{"human_escalation<br/>缺前提"}
    refine -- "复核总轮次达 max_total_rounds" --> exhausted{"retry_exhausted_interrupt<br/>修复预算耗尽"}

    esc -- replan --> plan
    esc -- retry --> exec
    esc -- stop --> DONE

    exhausted -- replan --> plan
    exhausted -- human --> esc
    exhausted -- "execute（按最近归因换起点）" --> exec
    exhausted -- stop --> DONE
```

九个节点、八个 HTTP 端点，以及一条压过一切的规则：

> **待修补丁为空，且沙箱报告无报错，两条同时成立才算收敛。** 任一条件不满足就继续跑，
> 不看模型怎么说。

| 复核判定 | 去向 |
| --- | --- |
| `PASS` 且沙箱干净 | `END` |
| 复核总轮次达 `max_total_rounds`（默认 12） | `retry_exhausted_interrupt` |
| `AMBIGUOUS_INPUT`（`route_to=HUMAN`） | `human_escalation`，等缺失的前提 |
| `PLAN_DEFECT`（`route_to=GEMINI`） | 回到 `gemini_plan`，跳过审核与审批 |
| `EXECUTION_ERROR`（`route_to=DEEPSEEK`） | `deepseek_fix`；连续失败达 `max_local_retries` 后升级到 `gemini_plan` |
| 修复预算耗尽 | 挂起；`retry_more` 按最近一次归因换起点续跑 |

### 截图 / 演示

> **占位区块。** 把一次真实运行的截图或动图放进来——"审批断点 + 沙箱结论"同框是最有说服力的一帧。
>
> 1. 文件放到 `docs/assets/run-demo.gif`（或 `.png`）。
> 2. 把下面的注释换成：
>    `![一次运行到达审批断点](docs/assets/run-demo.gif)`
> 3. 控制在 5 MB 以内；GitHub 会内联渲染 GIF，超过这个体积容易失败。

<!-- ![TODO: 替换为 docs/assets/run-demo.gif —— 审批断点 + 沙箱结论] -->

---

## 快速开始

### 1. 装依赖

```bash
cd langgraph-collab/backend
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> **`pytest` 是生产依赖，不只是测试依赖。** 沙箱每一轮执行都会 `python -m pytest` 子进程，
> 缺了它整条验收路径在运行时就断了。

### 2. 配密钥

```bash
cp .env.example .env     # 再按各角色的 api_key_env 填对应变量
```

`.env.example` 里的变量名是**一份可用的样例**，不是约定。某个角色到底读哪个变量，由
`config.yaml` 里它的 `api_key_env` 决定——一把网关密钥喂两个角色，或者每个角色各用一把，都行。

| 环境变量 | 在示例配置里的用途 |
| --- | --- |
| `MODELGO_API_KEY` | `gemini` 与 `gpt` 两个角色共用（同一网关） |
| `DEEPSEEK_API_KEY` | `deepseek` 角色的官方密钥 |
| `GOOGLE_API_KEY` / `OPENAI_API_KEY` | 仅当角色 `provider` 改成 `google` / `openai` 且没显式配 `api_key_env` 时才用 |

`.env` 已进 `.gitignore`。模型名、端点、token 预算都在
`langgraph-collab/backend/config.yaml`，每个角色显式声明
`provider` / `name` / `base_url` / `api_key_env` / `temperature` / `max_tokens`。

### 3. 启动

```bash
# 任意平台，默认 127.0.0.1:8000
python start.py
python start.py 8010        # 或指定端口

# Windows 便捷脚本
run-backend.cmd

# 确认起来了
curl http://127.0.0.1:8000/health
```

`start.py` 先加载 `.env`（只打印变量名，从不打印值），再对缺失的密钥发出警告但**不拒绝启动**
——让 `/health` 如实上报，而不是进程悄悄死掉。

> **请只跑单个 worker。** 线程锁与在途停止请求都保存在进程内存里，uvicorn 要用单 worker
> （`--workers 1`，默认值）。节点运行期间发出的停止请求要等该节点结束后才落盘，重启会丢掉
> 尚未落盘的停止请求。

### 4. 登录自启（Windows，可选）

```powershell
cd langgraph-collab\backend

# 注册任务并立即启动，等到 /health 就绪
powershell -NoProfile -ExecutionPolicy Bypass -File service\setup-autostart.ps1 -StartNow

# 一屏看完：任务状态 / 端口 / health / 日志尾部
powershell -NoProfile -ExecutionPolicy Bypass -File service\status-backend.ps1

# 卸载（加 -StopProcess 顺带停服务）
powershell -NoProfile -ExecutionPolicy Bypass -File service\remove-autostart.ps1 -StopProcess
```

任务名默认 `LangGraphCollabBackend`（`-TaskName` 可改），端口默认 8000（`-Port` 可改），
登录后 30 秒触发（`-DelaySeconds` 可改）。启动器会先检查端口，避免和已有实例打架；失败会自动
重试。脚本里没有任何写死的盘符或用户名——路径全部由 `$PSScriptRoot` / `%~dp0` 推导，克隆到
任何目录都能跑。细节见 [service/README.md](langgraph-collab/backend/service/README.md)。

### 5. 装 DSH 插件

在 DSH 会话里让 Agent 执行 `plugin_manager install_bundle`，target 填本仓库的 `dslg-plugin`
目录。装好后七个工具立即可用。

---

## DSH 工具

| 工具 | 作用 |
| --- | --- |
| `langgraph_collab_submit` | 提交任务（`thread_id` + `message`）。跑到断点后返回计划、审核意见与推荐动作。 |
| `langgraph_collab_approve` | 在断点做决策，支持下面八种动作。 |
| `langgraph_collab_retry` | 从**非中断节点**恢复重跑（上一轮调用中途结束的线程），例如停在 `gpt_review` 或 `deepseek_execute`。不处理人工断点。 |
| `langgraph_collab_stop` | 经控制面终止一次运行：停在挂起断点时写入 `force_stop` 并释放断点、**不恢复图执行**、不触发模型调用；请求正在执行时登记为进程内停止请求（`stop_status: requested`），等当前节点结束再持久化，持久化失败如实报 `persistence_failed`。 |
| `langgraph_collab_state` | 只读查看一个线程的当前状态：`next`、`running`、`pending_approval`、`approval_stage`、`stop_status` 及计划/审核值。不发模型调用，也不改动线程。 |
| `langgraph_collab_get_models` | 查看各角色的 provider / 模型 / 端点 / token 预算 / 密钥是否就绪（**绝不含密钥内容**）。 |
| `langgraph_collab_set_model` | 改某个角色的模型字段（`name`、`provider`、`base_url`、`api_key_env`、`temperature`、`max_tokens`、`reasoning_effort`、`disable_thinking`、`request_timeout`）；`reasoning_effort: ""` 删除该键、回落 provider 默认值。原子写回并重建图；下次提交立即生效。 |

### 八种审批动作

| `action` | 含义 | 适用断点 | 参数 |
| --- | --- | --- | --- |
| `approve` | 放行，按当前计划执行 | `human_approval` | 可选 `comment` |
| `revise_partial` | 方向认可，让规划层微调步骤（版本 + 1） | `human_approval` | `comment`，可选 `plan_mode` |
| `replan_full` | 方向不认可，推翻原路径重做 | `human_approval` | `comment`，可选 `plan_mode` |
| `replan` | 补充前提后重做方案 | `human_escalation`、`retry_exhausted_interrupt`、`plan_budget_interrupt` | `comment`，可选 `plan_mode`（`partial` / `full`） |
| `retry` | 判定问题在执行层，绕过规划再执行一次 | `human_escalation` | 可选 `comment` |
| `retry_more` | 修复耗尽后追加轮次 | `retry_exhausted_interrupt` | `extra_retries`（默认 1） |
| `execute` | 按当前计划执行，不再追加规划预算 | `plan_budget_interrupt` | 可选 `comment` |
| `stop` | 终止 | 任意断点 | — |

各动作的字段级用法与自然语言话术见 [dslg-plugin/USAGE.md](dslg-plugin/USAGE.md)。

---

## 验证

```bash
cd langgraph-collab/backend
pytest -v          # 731 passed
```

全部使用假模型客户端（`fakes.py`）加真实 `pytest` 子进程——不联网、不需要 API 密钥、不花钱。
26 个文件覆盖路由、沙箱行为、结构化输出解析、HTTP 层、模型配置端点、自启动脚本，以及每个断点
背后的恢复路径。

插件侧校验不需要后端在线：

```powershell
cd dslg-plugin

# schema 合法性：用 DSH 自己的 assertSupportedJsonSchema
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_schema_check.mjs"

# 工具单元测试：替身 fetch（58 项断言）
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_model_tools.mjs"

# 三类断点的展示文案（18 项断言）
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_pending_labels.mjs"

# 有界 /state 复读：三次上限与每种提前退出（23 项断言）
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_bounded_poll.mjs"

# stop 状态标签与在途停止的如实上报（10 项断言）
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_stopped_status.mjs"

# 恢复路径、门禁回显与传输失败的如实上报（30 项断言）
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_recovery_and_truth.mjs"

# 审批/重规划的门禁回显（7 项断言）
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_gate_echo.mjs"
```

需要真后端的端到端脚本：`_e2e.mjs`（33 项断言，配 `backend/_plugin_e2e_server.py`）与
`_e2e_escalation.mjs`（20 项断言）。打真实 API、会产生费用的脚本放在 `backend/`
（`_live_check.py`、`_demo_fix_loop.py`、`_acceptance.py`、`_edge_cases.py`、
`_verify_thread.py`），刻意不放进 pytest。

---

## 文档导航

| 文档 | 面向谁 | 内容 |
| --- | --- | --- |
| [dslg-plugin/USAGE.md](dslg-plugin/USAGE.md) | **终端用户** | 首次配置、日常四步流程、动作话术、常见报错速查 |
| [dslg-plugin/README.md](dslg-plugin/README.md) | 插件开发者 | 工具声明、接入地址配置、安装与自测命令 |
| [langgraph-collab/backend/README.md](langgraph-collab/backend/README.md) | 后端开发者 | 端点、节点、配置项、结构化输出、沙箱执行、收敛语义 |
| [langgraph-collab/backend/service/README.md](langgraph-collab/backend/service/README.md) | 运维人员 | 自启动参数表、计划任务配置、日志位置、排查步骤 |
| [docs/architecture-and-lessons.md](docs/architecture-and-lessons.md) | **维护者** | 设计决策、边界条件与实测约束——改路由、沙箱或模型配置之前先读这份 |
| [docs/guides/README.md](docs/guides/README.md) | 想追设计过程的人 | 六份设计文档的版本关系；**只读 `-4`** |
| [README.md](README.md) | 英文读者 | 切换到英文版项目主页（English README） |

---

## License

[MIT](LICENSE)
