# LangGraph 多模型协作 + DSH 插件

把「Gemini 规划 → GPT 审核 → 人工审批 → DeepSeek 执行 → GPT 复核并归因分流」这条多模型
协作链路做成一个可长期运行的后端服务，再包装成 DeepSeek Harness（DSH）会话里的 4 个
Agent 工具。

它解决的是一个具体的痛点：**单模型写代码时，"自己写、自己评、自己说通过了"没有意义。**
这里让三个角色互相制衡——规划、审核、执行分属不同模型，产物必须落到隔离沙箱里真实跑通
`pytest` 才算过关，模型自称"修好了"不作数；关键节点停下来等人拍板。

## 核心架构：归因路由

```mermaid
flowchart TD
    START([START]) --> plan["gemini_plan<br/>方案规划"]
    plan -- "plan_origin = attribution<br/>(系统自动返工，跳过审核与审批)" --> exec["deepseek_execute<br/>写代码 + 沙箱真实跑 pytest"]
    plan -- "initial / user_revise" --> review["gpt_review<br/>审核方案"]

    review --> approval{"human_approval<br/>人工审批（interrupt 断点）"}
    approval -- approve --> exec
    approval -- "revise_partial / replan_full" --> plan

    exec --> refine{"gpt_refine<br/>复核 + 归因"}

    refine -- "PASS 且客观状态干净" --> DONE([END])
    refine -- "EXECUTION_ERROR<br/>route_to=DEEPSEEK" --> fix["deepseek_fix<br/>修代码 + 沙箱复跑"]
    fix --> refine
    refine -- "PLAN_DEFECT<br/>route_to=GEMINI" --> plan
    refine -- "AMBIGUOUS_INPUT<br/>route_to=HUMAN" --> esc{"human_escalation<br/>人工挂起"}
    refine -- "复核总轮次达 max_total_rounds" --> exhausted{"retry_exhausted_interrupt<br/>超限中断"}

    esc -- replan --> plan
    esc -- retry --> exec
    esc -- stop --> DONE

    exhausted -- replan --> plan
    exhausted -- human --> esc
    exhausted -- "execute（按最近归因）" --> exec
    exhausted -- stop --> DONE
```

上图的 `gpt_refine` 出边就是「归因路由」：**它不只说还要改什么，还说问题出在谁身上**。

| 复核判定 | 去向 |
| --- | --- |
| `PASS` + 客观状态干净 | `END` |
| 复核总轮次达 `max_total_rounds`（默认 12） | 超限中断 `retry_exhausted_interrupt` |
| `AMBIGUOUS_INPUT`（`route_to=HUMAN`） | `human_escalation` 挂起，等人补前提 |
| `PLAN_DEFECT`（`route_to=GEMINI`） | 打回 `gemini_plan` 重做方案，**跳过审核与审批**（自动返工不该每轮打断人） |
| `EXECUTION_ERROR`（`route_to=DEEPSEEK`） | `deepseek_fix`；连续达 `max_local_retries`（默认 3）升级到 `gemini_plan` |
| 修复预算耗尽 | 超限中断，`retry_more` 按最近一次归因换起点重试 |

**收敛条件是两个客观事实同时成立**：`patches` 为空 **且** 沙箱回填的
`remaining_errors` 为空 / `verification_passed` 为 `True` / `execution.errors` 为空。
任一不满足就继续修，不看模型自评。

## 仓库结构

```
DSH-LG/
├── README.md                      # 本文档：总览、安装、架构、文档导航
├── LICENSE                        # MIT
├── .gitignore
├── langgraph-collab/
│   └── backend/                   # 协作服务：LangGraph 图 + FastAPI + SSE
│       ├── graph.py               #   8 节点 + 归因路由（约 1600 行，核心）
│       ├── server.py              #   8 个端点 + SSE
│       ├── schemas.py             #   Plan / Review / ExecutionReport / FixReport 等
│       ├── structured.py          #   提示词约束 + 正文解析 + Pydantic 严格校验
│       ├── sandbox.py             #   隔离目录 + 子进程 pytest + 结果回填
│       ├── artifact_files.py      #   把模型输出还原成文件（8 种写法都认）
│       ├── config_store.py        #   行级改写 config.yaml（保留注释）
│       ├── env_file.py            #   轻量 .env 解析（不引第三方依赖）
│       ├── config.yaml            #   每角色模型配置 + workflow 阈值 + 提示词
│       ├── start.py               #   统一入口：加载 .env → 起 uvicorn
│       ├── run-backend.cmd        #   Windows 手动启动
│       ├── .env.example           #   密钥占位符（复制成 .env 使用）
│       ├── test_*.py              #   15 个测试文件，350 例
│       ├── _acceptance.py         #   端点验收（9 项）
│       ├── _edge_cases.py         #   边界探测（7 项）
│       ├── _live_check.py         #   真实 API：思考模式下的结构化输出
│       ├── _demo_fix_loop.py      #   真实 API：注入缺陷 → 修复 → 复跑通过
│       ├── _plugin_e2e_server.py  #   e2e 用的脚本化假模型后端
│       ├── _verify_thread.py      #   拉 /state 并复跑产物
│       └── service/               # Windows 登录自启动（7 个脚本 + 文档）
│           ├── setup-autostart.ps1      # 注册任务（-Port/-TaskName/-StartNow/-Force）
│           ├── remove-autostart.ps1     # 卸载（-StopProcess 顺带停服务）
│           ├── status-backend.ps1       # 任务/端口/health/日志一屏看完
│           ├── run-backend.cmd          # 计划任务调用的启动器（端口守卫 + 日志轮转）
│           ├── setup-autostart.cmd      # ASCII 包装（绕执行策略）
│           ├── remove-autostart.cmd
│           └── README.md
├── dslg-plugin/                   # DSH 插件：把服务包装成 4 个 Agent 工具
│   ├── index.js                   #   工具注册（约 18KB）
│   ├── cordis.patch.yml           #   endpoint 配置
│   ├── package.json               #   dsh.bundle.patch 指向 cordis.patch.yml
│   ├── icon.svg
│   ├── locale/{zh,en}.json
│   ├── README.md                  #   工程说明 + 自测命令
│   ├── USAGE.md                   #   面向终端用户的操作指南
│   ├── _schema_check.mjs          #   用 DSH 自己的校验函数验证 schema
│   ├── _test_model_tools.mjs      #   替身 fetch 钉住两个模型工具（32 断言）
│   ├── _test_pending_labels.mjs   #   三类断点的展示文案与可选动作（16 断言）
│   ├── _e2e.mjs                   #   插件 → HTTP 全链路（33 断言）
│   └── _e2e_escalation.mjs        #   归因挂起 → replan → 收敛（20 断言）
└── docs/guides/                   # 设计文档归档（6 份迭代版本，见其 README）
```

## 安装与启动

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

> 沙箱执行器会在运行时调用 `pytest`，所以 **pytest 也是生产依赖**，不只是测试依赖。

### 2. 配密钥

```bash
cp .env.example .env    # 然后按 config.yaml 里各角色的 api_key_env 填入对应变量
```

> `.env.example` 里的 `MODELGO_API_KEY` / `DEEPSEEK_API_KEY` 只是**默认样例**：
> 各角色实际读取哪个环境变量，由 `config.yaml` 里对应角色的 `api_key_env` 决定。
> 你自己的网关叫什么、一把密钥喂几个角色、用几个不同变量，都以 `config.yaml` 为准。

三个角色按各自的 `api_key_env` 读取密钥，缺哪个哪个角色降级（由 `/health` 上报），
其余照常工作（当前样例里 gemini / gpt 共用一把网关密钥，deepseek 单独一把）：

| 环境变量 | 用途 |
| --- | --- |
| `MODELGO_API_KEY` | 默认样例里 gemini / gpt 两个角色共用这一把网关密钥 |
| `DEEPSEEK_API_KEY` | 默认样例里 DeepSeek 官方密钥 |
| `GOOGLE_API_KEY` / `OPENAI_API_KEY` | 只有把角色 `provider` 改成 `google` / `openai` 且未显式配 `api_key_env` 时才用到 |

`.env` 已进 `.gitignore`，不会入库。模型名、端点、token 预算都在
`langgraph-collab/backend/config.yaml` 里改，每个角色显式声明
`provider` / `name` / `base_url` / `api_key_env` / `temperature` / `max_tokens`。

### 3. 手动启动

```bash
# 任意平台
python start.py            # 默认 127.0.0.1:8000，可传端口：python start.py 8010

# Windows 便捷脚本
run-backend.cmd

# 确认起来了
curl http://127.0.0.1:8000/health
```

`start.py` 先加载 `.env`（只打印键名、不打印值），再检查密钥——缺了只警告、照样启动，
让 `/health` 如实上报，避免"配错了还以为是代码问题"。

### 4. 一次配好开机自启（Windows）

不想每次手动敲命令：

```powershell
cd langgraph-collab\backend

# 注册 + 立即启动（会等 /health 就绪）
powershell -NoProfile -ExecutionPolicy Bypass -File service\setup-autostart.ps1 -StartNow

# 一屏看完：任务状态 / 端口监听 / health / 日志尾部
powershell -NoProfile -ExecutionPolicy Bypass -File service\status-backend.ps1

# 卸载（默认只删任务；加 -StopProcess 顺带停服务）
powershell -NoProfile -ExecutionPolicy Bypass -File service\remove-autostart.ps1 -StopProcess
```

任务名默认 `LangGraphCollabBackend`（`-TaskName` 可改），端口默认 8000（`-Port` 可改），
登录后 30 秒触发（`-DelaySeconds` 可改），带端口占用守卫（避免重复拉起）和失败自动重试。
脚本里没有任何写死的盘符或用户名——路径全部由 `$PSScriptRoot` / `%~dp0` 推导，
克隆到任何目录都能用。细节与排查见 [service/README.md](langgraph-collab/backend/service/README.md)。

### 5. 装 DSH 插件

在 DSH 会话里让 Agent 执行 `plugin_manager install_bundle`，target 填本仓库的
`dslg-plugin` 目录。装好后会话里就有下面 4 个工具了。

## 4 个 DSH 工具

| 工具 | 作用 |
| --- | --- |
| `langgraph_collab_submit` | 提交任务（`thread_id` + `message`），跑到人工审批断点后返回计划、审核意见与推荐动作 |
| `langgraph_collab_approve` | 对断点做分级审批，支持下面 8 种动作 |
| `langgraph_collab_get_models` | 查看三个角色当前的 provider / 模型名 / 端点 / token 预算 / 密钥是否就绪（**不含密钥内容**） |
| `langgraph_collab_set_model` | 按角色热切换模型字段，原子写回 `config.yaml` 并重建图，后续提交立即生效 |

### 8 种审批动作

| action | 含义 | 适用挂起阶段 | 需要的参数 |
| --- | --- | --- | --- |
| `approve` | 放行，按当前计划执行 | `human_approval` | 可选 `comment` |
| `revise_partial` | 方向认可，只让 Gemini 微调步骤（版本 +1） | `human_approval` | `comment`（建议必填），可选 `plan_mode` |
| `replan_full` | 方向不认可，推翻原路径重规划 | `human_approval` | `comment`（建议必填），可选 `plan_mode` |
| `replan` | 补充前提后让规划层重做方案 | `human_escalation`、`retry_exhausted_interrupt`、`plan_budget_interrupt` | `comment`，可选 `plan_mode`（`partial`/`full`） |
| `retry` | 判定问题在执行层，绕过规划再执行一次 | `human_escalation` | 可选 `comment` |
| `retry_more` | 修复耗尽后追加轮次 | `retry_exhausted_interrupt` | `extra_retries`（默认 1） |
| `execute` | 按当前计划执行，不再追加规划预算 | `plan_budget_interrupt` | 可选 `comment` |
| `stop` | 终止，按 `force_stop` 结束 | 三个阶段均可用 | — |

各动作的适用阶段与自然语言话术见 [dslg-plugin/USAGE.md](dslg-plugin/USAGE.md#第-3-步分级审批)。

## 文档导航

| 文档 | 面向谁 | 内容 |
| --- | --- | --- |
| [dslg-plugin/USAGE.md](dslg-plugin/USAGE.md) | **终端用户** | 首次配置、日常四步流程、8 种审批动作话术、常见报错速查 |
| [dslg-plugin/README.md](dslg-plugin/README.md) | 插件开发者 | 工具声明、endpoint 配置、安装与自测命令 |
| [langgraph-collab/backend/README.md](langgraph-collab/backend/README.md) | 后端开发者 | 8 个端点、8 个节点、配置项、结构化输出、沙箱执行、收敛语义、350 例测试清单 |
| [langgraph-collab/backend/service/README.md](langgraph-collab/backend/service/README.md) | 运维 | 自启动参数表、任务配置、日志位置、排查表 |
| [docs/guides/README.md](docs/guides/README.md) | 想追设计过程的人 | 6 份设计文档的版本关系；**建议只读最终版 `-4`** |

## 测试

```bash
cd langgraph-collab/backend
pytest -v                     # 350 passed
```

全部使用假模型（`fakes.py`）与真实子进程 pytest，不联网、不需要 API 密钥。

| 文件 | 用例 | 覆盖 |
| --- | --- | --- |
| `test_attribution_routing.py` | 52 | 归因分流：字段补齐与纠偏、五分支路由、连续执行层返工升级、两类误判的边界防护、规划预算闸门、全局轮次闸门、旧三分支兼容、`human_escalation` 三种决策、上下文瘦身 |
| `test_sandbox.py` | 59 | 产物还原 8 种形态、文件名安全、真实 pytest 通过/失败/超时/跳过、无测试可跑时的"不适用"语义、回填口径、每轮清目录、`--collect-only` 证据、枚举成员不被误当文件名、`# path:` 多文件切块 |
| `test_structured_output.py` | 31 | 提示词注入、推理段落/围栏剥离、多候选 JSON 提取与截断检测、空响应 token 诊断 |
| `test_server_api.py` | 27 | 6 个核心端点（404/409/422/503、SSE 事件序列、断点续跑、重复 submit 守卫、`human_escalation` 后 `replan` 续跑） |
| `test_requirement_brief.py` | 27 | 需求摘要裁剪、三处下游提示词注入、验收文件硬校验（含 `--collect-only` 节点 id 前缀归一化）、沙箱元数据进状态、整图收敛/不收敛对照 |
| `test_service_scripts.py` | 26 | `.cmd` 纯 ASCII、`.ps1` 带 BOM、无写死盘符/用户名、无密钥、参数默认值、`Limited` 与不限时限 |
| `test_models_endpoint.py` | 25 | `GET`/`PATCH /config/models`：快照结构与"绝不含密钥"、单字段热更新、注释保留、跨角色隔离、非法参数 422、行级改写安全网 |
| `test_recovery_paths.py` | 28 | 人工卡点保护（未放行的 `user_revise` 不被归因改写覆盖）、规划预算断点三分支与决策词归一、修复预算耗尽断点接受 `revise_partial`/`replan_full`、两个预算断点对称的 `human_comment` 审计留痕（含"穿过后一轮归因清空仍保留"）、`reasoning_effort` 透传与空正文诊断 |
| `test_final_alignment.py` | 14 | 字段口径、修复回写保留原始执行日志、提示词透传、审批路由（含规划预算耗尽转人工决策） |
| `test_convergence_fallback.py` | 13 | 双条件客观收敛的优先级、过期报错不拖回 fix、`force_stop` 短路、超限后按归因选重试起点 |
| `test_provider_routing.py` | 12 | provider 路由、网关密钥跨角色复用、思考模式开关 |
| `test_graph_flow.py` | 11 | 真实 LangGraph 运行时：全链路、分级回环、二次中断、规划预算挂着等人工定夺、跨 saver 恢复 |
| `test_sandbox_integration.py` | 10 | 沙箱接进执行与修复节点后的真实回填、模型虚报被翻转、收敛联动、修干净后清空已完成补丁 |
| `test_models_config.py` | 8 | 三个模型角色按缺失密钥独立降级 |
| `test_env_file.py` | 7 | `.env` 解析、进程环境优先、启动脚本与示例不含真实密钥 |

插件侧的非侵入式校验（不需要后端在线）：

```powershell
cd dslg-plugin

# schema 合法性：用 DSH 自己的 assertSupportedJsonSchema 校验 4 个工具声明
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_schema_check.mjs"

# 工具单元测试：替身 fetch，钉住 URL/方法/请求体/摘要/错误透传（32 项）
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_model_tools.mjs"

# 断点文案测试：三类断点的 stage/字段组合，钉住标签与可选动作提示（16 项）
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_pending_labels.mjs"
```

需要真后端的端到端脚本：`_e2e.mjs`（33 断言，配 `backend/_plugin_e2e_server.py`
的脚本化假模型，`E2E_SCENARIO` 选场景）、`_e2e_escalation.mjs`（20 断言，
后端以 `E2E_SCENARIO=escalation` 启动）。

打真实 API 的验收脚本（不在 pytest 里，会花钱会慢）：

| 脚本 | 作用 |
| --- | --- |
| `_live_check.py` | 验证 DeepSeek 在思考模式下产出合法 `ExecutionReport` / `FixReport`，并跑一次沙箱 |
| `_demo_fix_loop.py` | 注入带 bug 的产物，验证"失败回填 → 进入修复 → 复跑通过"整条闭环 |
| `_acceptance.py` | 6 个核心端点的 9 项验收（每次用唯一 `thread_id`） |
| `_edge_cases.py` | 7 项边界：断点 409、非法 action 422、未知 thread 语义等 |
| `_verify_thread.py` | 拉某个 thread 的 `/state` 并把产物落盘复跑 pytest |

## 与指南的差异（已实测修正）

`docs/guides/` 里的设计文档部分基于对框架行为的假设，实测后做了这些调整：

1. **interrupt 不抛 `GraphInterrupt`** —— `ainvoke` 正常返回 `{'__interrupt__': [...]}`。异常分支保留但兼容 `exc.args[0]`。
2. **`astream` 必须显式 `version="v2"`** 才是 dict chunk，否则是 `(mode, data)` 元组；解析代码对两种形态都兜底。
3. **`get_stream_writer()` 在图外抛 `RuntimeError`** —— 单测直接调节点函数时用 `_safe_stream_writer()` 兜底成 no-op。
4. **`AsyncSqliteSaver.from_conn_string` 不接受 `serde`** —— 要消除 `Deserializing unregistered type` 弃用警告，需自己 `aiosqlite.connect()` 再传 `JsonPlusSerializer(allowed_msgpack_modules=...)`。
5. **模型客户端不能空密钥构造** —— `UnconfiguredModel` 顶替缺密钥的角色，图仍可编译，`/health` 照常可用。
6. **按角色独立容错** —— 三个角色三把独立密钥，缺一个不再让另外两个一起变 Unconfigured。
7. **审批动作归一化** —— 未知字符串不得被当成"放行执行"，一律回退到审核建议的动作。
8. **模型接入要走 provider 路由** —— 指南里的三个 builder 把地址写死，且默认读角色专属密钥。实测要接 ModelGo 这类网关（一把密钥喂两个角色）与 DeepSeek 官方端点，必须让每个角色可配 `provider` / `base_url` / `api_key_env`。
9. **DeepSeek 官方模型不要靠关思考来换结构化输出** —— 默认 thinking 不支持 `tool_choice`，`with_structured_output` 会稳定 400 `Thinking mode does not support this tool_choice`。改成"提示词约束 + 剥离推理 + Pydantic 校验"（`backend/structured.py`）后，思考模式可以一直开着。
10. **推理模型要给足 `max_tokens`** —— `gemini-4-carbon` 实测出现过推理吃掉 4093 tokens、正文为空并抛 `LengthFinishReasonError`（被包成 502）；`deepseek-flash` 更凶，同一道「写 CSV 解析器 + 测试」的题思考吃掉 14174 tokens 才动笔，配 8192 时正好吃满。两者上下文都很大，统一给 32768。
11. **同一 thread_id 停在断点上时 `/submit` 要 409** —— 否则 LangGraph 会把新输入并进旧状态、原样返回上一轮的审批载荷，调用方会误以为新任务已规划好。
12. **模型会索要它给不出的证据** —— 执行/修复节点没有运行环境，却反复要求"真实 pytest 原始输出"，导致修复轮次耗尽。**这条已由沙箱执行器解决**：产物落盘后真实跑 pytest，把结果回填 `ExecutionReport.logs/errors` 与 `FixReport.verification_passed/remaining_errors`，`gpt_refine` 与收敛路由只看客观值。
13. **模型不只写 markdown 围栏** —— 实测 DeepSeek 最常用的是 `safe_divide.py:` 这种「文件名标签行」，甚至带「已创建 」前缀与全角冒号；另外还遇到 `# === x.py ===` 注释横幅、`=== x.py ===` 裸横幅（修复轮才补 `#`）、`===== FILE: x.py =====` 带标签词的横幅、`文件：x.py` 这种**标签词前置**（冒号在文件名前面、行末无条件冒号）的写法，以及 `x.py` 下面跟一整行 `-----` 的 RST 标题写法。只按围栏/裸源码解析会把多个文件粘成一个，pytest 收集必然报错。`artifact_files.py` 现在这些形态都认，且推断测试文件归属时排除标准库模块名（否则 `from __future__ import annotations` 会把测试文件命名成 `test___future__.py`）。还有一条容易漏的：模型常在代码后附「`=== 运行方式 ===`」这类说明小节，它不是文件名，但若留在文件里 pytest 第 N 行就 SyntaxError，所以要在此处截断。
14. **产物修复是"整体重写"而非增量** —— `FixReport.final_artifact` 是完整代码，所以要按与初始执行相同的方式重新还原文件再复跑；`ExecutionReport.logs` 不能跟着被覆盖，否则"第一次跑成什么样"就查不到了。
15. **正文里的一句 `输出格式 {json}` 就能带偏 JSON 提取** —— `{json}` 括号平衡，会被当成第一个对象取走；正文里若有落单的 `{`，括号深度归不了零，形态和被截断一模一样。所以 `structured.py` 返回全部顶层候选并逐个校验，再靠 `finish_reason` 区分"正常结束时的说明性花括号"（可以跳过）与"被 max_tokens 截断"（必须报错）。
16. **"没有测试可跑"不等于"测试失败"** —— 纯文字任务（写说明、写文档）的产物没有测试文件，pytest 以退出码 5（`no tests ran`）结束。若按失败处理，它会被推进修复回环，而模型再怎么写文字也变不出"测试全绿"，只能把轮次耗尽停在中断。`artifact_files.py` 用 `NoCodeArtifact` 区分"还原失败"与"没代码可验"，沙箱据此返回 `not_applicable=True`（`ok=True`、`errors=''`），日志里保留原始 pytest 输出备查。写坏的测试文件仍然算失败。

## 模型配置接口

后端有一对端点，插件把它们暴露成两个工具，让"当前用哪个模型"可查、可改：

| 端点 | 作用 |
| --- | --- |
| `GET /config/models` | 三个角色各自的 provider / 模型名 / 端点 / token 预算 / `temperature`，以及密钥是否就绪 |
| `PATCH /config/models` | 按角色改字段，原子写回 `config.yaml` 并重建图，后续 `/submit` 立即生效 |

几条刻意的设计：

1. **响应里绝不含密钥**——连前缀/末几位都不给，只有环境变量名和布尔状态。排障不需要密钥内容，而任何形式的密钥片段一旦进了日志或对话记录就不再可控。
2. **改写 `config.yaml` 走行级局部替换，不是 `yaml.safe_load` → `safe_dump` 整份重写**。那个文件承担文档职责（解释为什么 `max_tokens` 给 32768、为什么不关 thinking），整份重写会把它们全抹掉。改完还要过一道安全网：结果必须能被 YAML 解析，且解析出的字典必须与"预期字典"完全相等，否则抛 `ConfigPatchError` 不落盘（`backend/config_store.py`）。
3. **重建图复用原 checkpointer**——换 saver 等于把在跑的流程断点全丢掉。
4. **密钥缺失只降级一个角色**——三把独立密钥，缺哪个哪个报"模型未配置"，其余照常。
5. **`max_tokens < 4096` 会带警告**——推理模型的思考与正文共用输出预算（见上面第 10 条）。

## 失败归因分流

复核节点 `gpt_refine` 不只说"还要改什么"，还要说"问题出在谁身上"：
`status`（PASS/FAIL）、`route_to`（NONE/DEEPSEEK/GEMINI/HUMAN）、`error_type`
（NONE/EXECUTION_ERROR/PLAN_DEFECT/AMBIGUOUS_INPUT）、`reason`、`actionable_feedback`。

### 超限中断不再固定回 `gpt_refine`

`retry_exhausted_interrupt` 原来只有两个出口：`retry_more` → `gpt_refine`，`stop` → `END`。
但复核是"看状态"的节点，预算耗尽恰恰说明再复核一遍拿不到新信息——同一份产物、同一份报错，
只会得出同一条结论，`retry_more` 因此常常只是原地转一圈又撞回同一个上限。

现在 `retry_more` 按最近一次归因换起点（`route_after_exhausted`）：

| 最近一次归因 | `retry_more` 的去向 | 理由 |
| --- | --- | --- |
| `PLAN_DEFECT` / `route_to == GEMINI` | `gemini_plan` | 问题在方案层，重跑执行必然同一个结果 |
| `route_to == HUMAN` | `human_escalation` | 缺关键前提，连方案都无从判断 |
| 其余（`EXECUTION_ERROR` / 旧式输出） | `deepseek_execute` | 问题在实现层，要重新产出产物而不只是重判一次 |

三个新出口名 `replan` / `human` / `execute` 与既有 `stop` 一起由 `build_graph` 映射到具体节点，
`extra_retries` 仍然照常追加修复预算。

### 复核路由的闸门顺序

`route_after_refine` 按固定顺序判三件事，顺序本身就是设计：

1. **先判能不能收尾**——`force_stop`，以及"`patches` 为空且无客观报错且（无归因或归因 PASS）"。
2. **再判是不是该刹车**——`review_rounds >= max_total_rounds` → 超限中断。这一步必须排在所有"继续跑"分支之前，含旧式输出分支：旧实现里"没有归因字段"的调用方会在闸门之前就 return，配成 `max_total_rounds: 0` 时可无限绕。
3. **最后按归因分流**——`HUMAN` → 人工挂起；`GEMINI` → 打回规划（受规划预算约束）；`DEEPSEEK` 且连续超限 → 升级规划；否则进 `deepseek_fix`。

### `plan_origin` 的三种来源

`plan_origin` 从 `initial | human | attribution` 收敛为 `initial | user_revise | attribution`。
改名理由是消歧：`user_revise` 描述"谁改了计划"（人工要求重规划/审批），而 `route_to` /
`error_type` 里的 `HUMAN` 描述"失败该交给谁"，两者同名会让日志与断点载荷读起来互相干扰。

只有 `attribution` 跳过 `gpt_review` + `human_approval`——那是系统发现问题的自动返工；
`initial` 与 `user_revise` 都要完整走审核与审批，人对方向保留最终控制权。

三条刻意的设计：

1. **归因字段全部带默认值**，只填旧三字段（`feedback`/`patches`/`acceptance`）的调用方行为完全不变，走原来的 done/fix/exhausted 三分支——既有测试因此一字未改就通过。这是兼容性的硬要求。
2. **轮次闸门排在所有"继续跑"分支之前**。若先判分流，"模型自称 PASS 但状态没干净"会一直续命，硬上限形同虚设。同理 `status=="PASS"` 但客观报错非空时会被改判 FAIL（模型判断不能覆盖客观事实）。
3. **打回规划层必须清空上一版方案的执行/修复事实**。`_get_current_errors` 以 `fix` 为最高优先级，旧方案的残余报错会盖住新方案执行后的真实状态，让新方案即使跑得很干净也永远被判 FAIL——实测出现过"换方案也救不回来、把规划队列耗尽"的死循环。`iterations` 一并归零，因为修复预算按每版方案计，全局总量由 `max_total_rounds` 兜住。
4. **修复干净后要清空已完成的 `patches`**。收敛条件是"`patches` 为空且无客观报错"，修好了补丁还留着，下一轮就会把同一批补丁再执行一遍——纯空转。`deepseek_fix` 在 `has_runtime_error` 盖章为 `False` 时同步清空 `revised_plan.patches`（只清补丁，归因结论与 `actionable_feedback` 原样保留）。

`max_local_retries` 的口径是"**容忍几次连续执行层失败**"，不是"第几次失败就升级"。
取 3 表示前两轮继续在实现层修（正常的两步修复不该被升级打断），第三轮仍失败才抬到
`gemini_plan`——那时才足以说明问题不在实现细节上。规划层打回同样受 `max_plan_iterations`
约束，预算耗尽后再打回只是原地换措辞，不如交给人工。

配置在 `config.yaml` 的 `workflow` 段：`max_plan_iterations: 4`（规划上限，实测"首轮方案 →
归因打回补前提 → 执行失败再打回"很常见，3 会让第三次真正需要的修订被拦下）、
`max_iterations: 3`（修复回环）、`max_local_retries: 3`（设 0 关闭自动升级）、
`max_total_rounds: 12`（设 0 表示不限）、`max_feedback_chars: 1200`（打回时注入的失败摘要长度）、
`max_requirement_chars: 4000`（首轮需求摘要上限）。

## 沙箱隔离、需求摘要与验收硬校验

这三处改动来自真机跑出的两个缺陷，都是"图的结论看起来对、实际没验到"：

1. **沙箱跨版本残留**。换方案时 `iterations` 归零，`_sandbox_round` 又把新一轮算回 `round-0`，而 `_materialize` 只写不清——上一版留下的 `test_acceptance.py` 被这一轮顺手收集、跑绿，结论是假的。现在 `Sandbox.run` 落盘前先清空工作目录，清理清单进 `SandboxResult.cleared`，本轮实际写入的文件写进 `execution.logs` 的 `[验收文件]` 行留档。
2. **下游节点拿不到原始需求**。执行/修复/复核的提示词原本只带 plan，模型于是自己"重建"验收测试（实测与权威原文差 214 行、还改了类名）。现在首轮规划把需求裁剪进 `state["requirement_brief"]`（含内联验收代码，原样保留），三处提示词都注入它。
3. **验收文件必须真的被收集**。需求里显式声明的 `# path: test_xxx.py` 若本轮没被 `--collect-only` 收集到，复核节点直接改判 `FAIL` / `EXECUTION_ERROR` 并补一条 patch 指向缺失文件——这道闸门在代码里，不看模型自评。实测模型两次自认"沙箱全绿"，其实一次都没跑过权威验收。

## License

[MIT](LICENSE)
