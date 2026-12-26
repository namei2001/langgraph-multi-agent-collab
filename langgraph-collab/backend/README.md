# LangGraph 多模型协作后端

Gemini 规划 → GPT 审核 → 人工审批 → DeepSeek 执行 → GPT 复核并归因分流 的闭环服务：
执行层偏差走 DeepSeek 修复、方案层缺陷打回重规划（跳过审核+审批自动返工）、前提缺失人工挂起，
收敛或超限/挂起时交还人工决策。

## 安装

```bash
cd backend
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## 配置

`backend/config.yaml` 里每个角色是一个独立的小节，可分别指定提供方：

| 配置键 | 含义 |
| --- | --- |
| `provider` | `google`（原生 Gemini SDK）/ `openai`（任意 OpenAI 兼容端点）/ `deepseek`。不填则用角色默认值 |
| `name` | 模型 ID，必须是账号下真实可用的名字，写错会返回 NOT_FOUND |
| `base_url` | 兼容端点地址，如 `https://api.modelgo.ai/v1`；不填则用该客户端的默认地址 |
| `api_key_env` | 密钥所在环境变量名；不填则用角色默认变量 |
| `max_tokens` | 输出上限。**推理模型务必给 ≥ 32768**，见下方 token 预算 |
| `extra_body` | 直接并入请求体的额外字段 |
| `disable_thinking` | 仅回退路径需要：关掉思考模式以兼容 `tool_choice`，见下方说明 |

三个角色都显式声明 `provider` / `name` / `base_url` / `api_key_env` / `temperature` /
`max_tokens`，一眼能看出每个角色走哪条链路。`provider: openai` 是"把任意网关当成
OpenAI 用"的通道，因此同一把网关密钥可以同时喂给多个角色（`api_key_env` 指同一个
变量），角色的名字和模型 ID 互不影响。

密钥通过环境变量注入，不要写进配置文件。本地开发把 `.env.example` 复制成 `.env`
填好即可（`.env` 已在 `.gitignore` 里）：

```bash
cp .env.example .env
```

| 环境变量 | 用途 |
| --- | --- |
| `MODELGO_API_KEY` | ModelGo 网关密钥（当前 gemini / gpt 两个角色共用） |
| `GOOGLE_API_KEY` | 原生 Gemini SDK 的密钥（`provider: google` 时使用） |
| `OPENAI_API_KEY` | `provider: openai` 且未配 `api_key_env` 时使用 |
| `DEEPSEEK_API_KEY` | DeepSeek 官方密钥 |
| `HOST` / `PORT` | 监听地址，默认 `127.0.0.1:8000` |
| `SQLITE_PATH` | SQLite 检查点路径，默认 `./checkpoints.db` |
| `CHECKPOINTER_BACKEND` | `sqlite`（默认）或 `postgres` |
| `POSTGRES_DSN` | 仅 postgres 后端需要 |

`.env` 里的进程环境变量优先级低于已存在的同名环境变量，只有显式 `override` 才会覆盖。

### 结构化输出：为什么不用 `with_structured_output`

DeepSeek 官方模型默认开启思考模式，而思考模式不支持 `tool_choice`；`with_structured_output`
的默认路径正是用 `tool_choice` 取结构化结果，于是稳定报 400
`Thinking mode does not support this tool_choice`。

所以 `structured.py` 走另一条与思考模式兼容的路：把目标 Schema 写进提示词，让模型以
纯文本产出 JSON，再剥离推理段落（`<thinking>` 等）、去掉代码围栏、用括号配对扫描定位
JSON 对象，最后交给 `Schema.model_validate_json()` 严格校验。解析失败一律
抛 `StructuredOutputError`（带原始响应片段与 token 诊断），不静默吞错、不做猜字段修补。

模型正文里常先来一段说明，例如「输出格式 `{json}`，包含三个字段」——`{json}` 本身括号
平衡，会被当成第一个对象取走。所以扫描返回**全部顶层候选**，按顺序校验，取第一个能通过
Pydantic 校验的；一个都不行就报**第一个**失败原因，不然后面的错误会把真正的原因盖住。

正文里出现落单 `{`（深度归不了零）和响应被 `max_tokens` 截断，扫描看到的形态一模一样。
区分靠 `finish_reason`：只有 `stop` / `end_turn` 这类正常结束才允许跳过落单花括号继续往后
找；`length` 说明是真被截断，此时**宁可报错**也不把后半段片段当成完整结果。

好处是思考模式可以一直开着；`disable_thinking: true` 只为"必须走 `tool_choice`"的回退
路径保留（模型对象没有普通 `invoke` 时才会用到）。

### DeepSeek 的模型名

官方接口的模型名只有 `deepseek-flash` 和 `deepseek-v4-pro`。`deepseek-flash` 对应的就是
DeepSeek-V4.1-Flash-1017；传 `deepseek-v4.1-flash` 会 400。

### 推理模型的 token 预算

推理模型的思考Token和正文共用 `max_tokens` 额度，给小了就会"思考吃满、正文为空"：

- gemini 角色（`config.yaml` 现配 `gemini-4-hydrogen`）：实测 reasoning 常 500~700，
  但也出现过单次吃掉 4093 的情况——那批数据取自同系列的 `gemini-4-carbon`，两者同属推理模型。
- `deepseek-flash`：更凶。同一道「写 CSV 解析器 + 测试」的题，思考吃掉 14174 tokens
  才肯动笔；配 8192 时 reasoning 正好吃满上限、正文为空，表现为
  `结构化输出解析失败：响应为空`。

两者上下文都很大（gemini 1M / deepseek 128K+），所以统一给 32768。真出现空响应时，
报错信息里会带 `finish_reason=length，reasoning_tokens=N` 和"请调大 max_tokens"的提示。

### 一键启动

```bash
# Windows
run-backend.cmd          # 可传端口，如 run-backend.cmd 8010
# 任意平台
python start.py [port]
```

`start.py` 会先加载 `.env`（只打印键名、不打印值），再检查两个密钥——缺了只警告、
照样启动，让 `/health` 如实上报，对应角色由 `UnconfiguredModel` 顶替。这样便于先验证
端点和前端联调，真正调用到缺失角色时才报错。

### 登录自启动

日常使用不需要手动敲上面的命令。`service\setup-autostart.ps1` 注册一个「用户登录后
30 秒触发」的任务计划程序任务 `LangGraphCollabBackend`，由 `service\run-backend.cmd`
在后台拉起服务，日志写进 `logs\`，带端口占用守卫。

脚本里没有任何写死的盘符或用户名：路径都由脚本自身位置推导（`$PSScriptRoot` /
`%~dp0`），克隆到任何目录都能用。

```powershell
cd <仓库>\langgraph-collab\backend

# 注册并立即启动（会等 /health 就绪）
powershell -NoProfile -ExecutionPolicy Bypass -File service\setup-autostart.ps1 -StartNow

# 一屏看完：任务状态 / 端口监听 / health / 日志尾部
powershell -NoProfile -ExecutionPolicy Bypass -File service\status-backend.ps1

# 卸载（默认只删任务；加 -StopProcess 顺带停服务）
powershell -NoProfile -ExecutionPolicy Bypass -File service\remove-autostart.ps1 -StopProcess
```

可调参数：`-Port`（默认 8000）、`-TaskName`（默认 `LangGraphCollabBackend`）、
`-DelaySeconds`（默认 30）、`-StartNow`。也可以直接用 `service\setup-autostart.cmd`
与 `service\remove-autostart.cmd` 这两个 ASCII 包装。详见 [service/README.md](service/README.md)。

## 沙箱执行

配置了 `sandbox.enabled: true` 后，执行与修复阶段的产物会被真正落盘并跑一遍 pytest：

```yaml
sandbox:
  enabled: true
  base_dir: ".sandbox"     # 每个 thread / 轮次一个子目录
  timeout_seconds: 120
  max_files: 50
  max_bytes: 2000000
  layout: "flat"           # flat（默认）| package_tree，见下文"落盘模式"
```

- **产物还原**：`artifact_files.py` 识别这些形态——markdown 围栏（``` 与 ~~~，收尾围栏
  必须与开启围栏同字符）、`文件名:` 标签行
  （模型实际最常用的写法，含「已创建 x.py：」这种带说明的前缀）、`# === x.py ===`
  注释横幅、`=== x.py ===` 裸横幅（实测首轮产物就这么写，修复轮才补 `#`）、
  `===== FILE: x.py =====` 带标签词的横幅、`文件：x.py` 这种**标签词前置**（冒号在
  文件名前面，行末没有冒号，也没有横幅装饰；实测文字类任务常这么写）、
  `x.py` + 下一行整行 `-----` 的 RST 标题、`# path: x.py` 独占一行的路径声明
  （模型最"规范"的写法，早期只用来给单块取名、没参与切块，导致用它交付时多个文件
  必被粘成一个）、以及裸源码。文件名做了白名单校验并拒绝
  `..` 穿越；推断测试文件归属时会排除标准库模块名（否则
  `from __future__ import annotations` 会把测试文件命名成 `test___future__.py`）。
  另外代码后面常跟「`=== 运行方式 ===`」这类说明小节，它不是文件名但会污染代码，
  因此在该处截断。
- **标签行 → 围栏的路径继承**：围栏自己不带文件名时，向前回看**紧邻**的非空行
  （中间允许 1 个纯空行），若该行是"独立标签行"（剥掉首尾空白与可选的反引号/引号
  包裹后，行尾是**单个**半角 `:` 或全角 `：`，且左侧像相对路径）就把路径继承进块首。
  三条收敛条件防止把说明性冒号句当路径：左侧再出现冒号即丢弃（`说明：如下：`）、
  左侧必须是纯 ASCII 路径字符（`注意以下事项：` 挡掉）、不带目录时后缀须在白名单
  扩展名里（`LeaseState.RESERVED:` 挡掉）。块内路径优先级是
  **围栏内显式 `# path:` > 紧邻标签行继承 > 默认命名**；标签行**只被紧邻的下一个
  围栏消费一次**，中间夹一行普通文本、或隔两个以上空行都不再继承。继承来的路径同样
  过 `safe_relative_path`，越界（`../../x.json:`、`/etc/passwd:`、`C:/x.py`）直接报错，
  不会因为"看着不像路径"被静默跳过、改写成合法文件名落盘。
- **回填口径**：执行阶段把真实 pytest 输出写进 `ExecutionReport.logs`、失败摘要写
  `ExecutionReport.errors`；修复阶段把复跑结果回填 `FixReport.verification_passed` /
  `remaining_errors` / `verification_logs`，并同步 `ExecutionReport.errors`，而
  `ExecutionReport.logs` 始终保留最初那次执行的原始日志。
- **收敛联动**：`gpt_refine` 与 `make_route_after_refine` 只看回填后的客观值。模型说
  "我修好了"不算数，沙箱复跑通过才算。
- **"没有测试可跑"不算失败**：纯文字任务（写说明、写文档）的产物没有测试文件，pytest
  会以退出码 5（`no tests ran`）结束。这属于"没得验"，不是"验不过"——`plan_files` 抛
  `NoCodeArtifact`（`ArtifactError` 的子类，便于老调用方兼容），沙箱据此返回
  `not_applicable=True` 且 `ok=True`、`errors=''`，`summary` 写明跳过原因，原始 pytest
  输出仍留在日志尾部备查。若把它当失败，文字任务会被推进修复回环，而模型写再多文字也
  变不出"测试全绿"，只能耗尽轮次停在中断上。注意：写坏的测试文件仍算失败。
- **落盘模式**：`sandbox.layout` 决定声明路径里的目录层级怎么落盘，两种模式是**语义契约**，
  对同一份产物给出不同的文件集合：
  - `flat`（默认，历史口径）：只留最后一段，全部平铺。`pkg/mod.py` 落成 `mod.py`，
    不同目录的同名文件退化成 `_dupN`；
  - `package_tree`：按声明路径逐级建目录、保留子包层级，含 `.py` 的目录自动补
    `__init__.py`（模型自己写了就以它为准，不覆盖）。不同子包下的同名 `test_x.py`
    不会互相覆盖，pytest 也不需要额外加载器或 `sys.path` 注入。
  
  `package_tree` 下会一并收下认得出来的非 Python 数据文件（如
  `configs/pipeline_config.json`），否则 `tests/` 里读配置的用例必然失败；写盘前会
  摘掉那行 `# path:` 声明——它对 Python 是无害注释，对 JSON 就是非法字符。纯数据
  目录不补 `__init__.py`。模式写错（如 `package-tree`）在 `Sandbox` 构造期就抛错，
  不会静默退回 `flat` 让人误以为包层级生效了。
  
  进入 `open()` 的路径一律过 `safe_relative_path`：逐段白名单校验、拒绝绝对路径与
  `..` 穿越，写盘前再校验一次解析后仍在工作目录内。`flat` 下遇到带 `/` 的声明名直接
  报错，不做静默压平兜底。
- **落盘前结构预检**：`Sandbox.run` 在落盘前先调 `preflight.run_preflight`，检查产物的
  包层级能否自洽——声明的 `pkg/__init__.py` / `pkg/mod.py` 与实际落盘形状是否一致
  （`flat` 下 `plan_files` 会把 `pkg/mod.py` 压平成 `mod.py`）、本地模块 import 是否都有
  对应文件。预检与落盘必须看同一批文件：`run_preflight` 的 `layout` 与
  `include_non_python` 要和 `Sandbox.run` 一致（不传 `include_non_python` 时按 `layout`
  推断，`package_tree` 收、`flat` 不收）。
  三个拦截码：`flat_package`（声明了包目录但落盘会压平，仅 `flat` 模式成立）、
  `missing_module`（import 了不存在的本地模块）、`empty_tree`（没有任何可落盘的
  Python 文件）。命中时返回
  `skipped=True` + `preflight_code` + `preflight_summary`，**不动工作目录**，让调用方
  直接调头去改结构。`no_python`（纯文字产物）不算结构错误，走既有 `NoCodeArtifact` 语义。
  预检不判业务对错，只看文件与 import 的结构能否自洽。
  import 白名单取自解释器自报的 `sys.stdlib_module_names`（另加 `pytest`/`_pytest`
  等测试框架内部名），手写清单不再维护——早期漏掉 `__future__`，把所有
  `from __future__ import annotations` 的文件都判成"缺本地模块"，合规包结构被直接拦下。
- **防空转阈值**：`gpt_refine` 按预检错误码计数（`preflight_stall`），**同一码连续
  `workflow.preflight_stall_limit` 轮**（默认 2，0 关闭）就认定"结构缺陷改不动"，
  不再调模型、直接交人工并写明改法；换错误码则重新计数。
- **跨错误码的全局防空转**：按码计数有个盲区——换着码转的空转（`flat_package` →
  `missing_module` → `flat_package`）每轮都换码，计数永远归零，于是每轮白烧一次模型
  调用而产物一个字节没变。`gpt_refine` 另外维护一条**不分码**的连续计数
  `preflight_fail_streak`（本轮被阻断 +1，通过或无阻断码归零），并在同时满足三条时
  直接交人工：①`preflight_fail_streak >= workflow.preflight_global_stall_limit`
  （默认 3，0 关闭）②错误码集合没缩小（本轮不是上一轮的真子集）③产出文件集合没变
  （`last_artifact_files` 逐轮递进比对，不与首轮比）。两个集合都先过
  `_normalize_set`：统一分隔符、去 `./` 前缀，并剔除 `__pycache__` / `.pytest_cache`
  / `.mypy_cache` / `.ruff_cache` 与 `.pyc` / `.pyo` / 临时探针残件——缓存文件名带哈希，
  算进集合会让"文件集合没变"永远不成立。只有 `BLOCKING_CODES` 计入失败码集合，
  `no_python`（纯文本产物）不算。早退时把轮数、阈值、码集合、未变化的文件集合、
  既有 `active_gates` 原文与建议方向写进 `revised_plan.actionable_feedback` 与状态
  字段 `global_stall_reason`，**不清空活动门禁**。
- **隔离**：子进程环境变量走白名单（只留 `PATH`/`SYSTEMROOT` 等系统项），API 密钥不会
  漏进被测代码。

`/health` 的 `sandbox` 字段会如实报告是否启用及各项限额。

## 运行

```bash
python start.py          # 推荐，自动加载 .env
# 或手动
uvicorn server:app --host 127.0.0.1 --port 8000
```

## 端点

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查；postgres 分支会真正探活连接池，异常返回 503 |
| POST | `/submit` | 发起任务，跑到人工审批断点，返回 `pending_approval` 载荷 |
| POST | `/approve` | 对断点做分级审批：`approve` / `revise_partial` / `replan_full` / `retry_more` / `stop` / `replan` / `retry` / `execute` |
| POST | `/retry` | 从非中断节点恢复重跑（上一轮调用中途结束的线程）；拒绝人工/预算断点 |
| POST | `/stop` | 控制面终止：停在挂起断点时置 `force_stop` 并释放断点、**不恢复图执行**、不触发模型调用；请求正在执行时登记进程内停止请求（`stop_status: requested`），在节点边界落盘，落盘失败报 `persistence_failed` |
| GET | `/state/{thread_id}` | 查看当前状态、待执行节点（`next`）与 `stop_status`（`idle` / `requested` / `stopped` / `persistence_failed`，后两者可带 `stop_error`） |
| POST | `/stream-workflow` | SSE 推送各阶段流转 |
| POST | `/resume-workflow` | SSE 从断点续跑 |
| GET | `/config/models` | 查看三个角色当前模型配置与密钥就绪状态（不含密钥内容） |
| PATCH | `/config/models` | 按角色切换模型，原子写回 `config.yaml` 并热重建图 |

`/approve` 与 `/resume-workflow` 在续跑前会检查断点是否真的存在：
thread 不存在返回 404，已跑完返回 409，避免 `Command(resume=...)` 重放上一轮造成"假成功"。

**审批断点上的 `action="stop"`** 是独立的终止动作，不属于
`approve` / `revise_partial` / `replan_full` 那一组"改不改计划"的尺度：

- 它在 `human_approval_node` 里于动作归一化**之前**被识别，直接置 `force_stop=True`，
  路由走 `END`，不再发起规划或执行。不会被兜底成 `revise_partial` / `replan_full`——
  那样会把"停下来"变成"再改一版"，计划版本又加一、模型又被调一轮。
- 计划本体（`version` / `steps` / `review`）与 `active_gates` 原样保留，人工事后能看见
  自己停在哪一版、当时有哪些门禁生效。
- 终态响应的 `status` 是 `stopped`（附 `stop_reason`），不是 `done`；`/state` 的
  `approval_stage` 也如实报 `stopped` 而不是 `revision_requested`。
- 与 `POST /stop` 的区别：`/stop` 是控制面写入、**不恢复图**，任何阶段都能用；
  `action="stop"` 走正常恢复路径，适用于停在审批断点、恢复本身不会卡在上游调用上的场景。

**`POST /stop` 的完整语义**：

- 线程有挂起断点时：写 `force_stop` 并释放断点，`next` 清空，响应 `released_from`、`model_calls: 0`；
- 线程正有请求在跑时：登记进程内停止请求并立即返回 `{force_stop: true, in_flight: true, stop_status: "requested", model_calls: 0}`；由持有执行锁的请求在当前节点结束后把 `force_stop` 落盘，再按正常路由收尾（不会打断正在进行的模型调用）；
- 落盘失败：如实记录并返回错误摘要，`/state` 的 `stop_status` 报 `persistence_failed`；
- **线程锁与在途停止请求都是进程内状态**：后端须以单 worker 运行（`--workers 1`，默认），重启会丢掉尚未落盘的停止请求。

`/retry` 与 `/approve` 共享执行互斥（线程正有请求在跑时返回 409 `code: thread_busy`），并互相拒绝对方的场景：`/approve` 撞到非中断节点时提示改用 `/retry`，`/retry` 撞到人工/预算断点时返回 409 并提示改用 `/approve`。

`/submit` 遇到**同一 thread_id 还停在断点上**时返回 409：否则 LangGraph 会把新输入
并进旧状态、原样返回上一轮的审批载荷，调用方会误以为"新任务已经规划好了"。
断点处理完之后同一个 thread_id 可以继续复用（新的一轮）。

`/state/{thread_id}` 对不存在的 thread 返回 200 + 空 `values`，用 `next` 是否为空来判断，
不返回 404——它同时承担"看状态"和"探活 thread"两种用途。

### SSE 事件

- `event: progress`：`{stage, ...}`，节点开始流转
- `event: node_done`：节点完成
- `event: interrupt`：停在断点，`data.stage` 指出断点阶段
- `event: error`：出错，**不会**再追加 `done`
- `event: done`：终态，`{status, result, report}`；`status` 为 `completed`（正常跑完）
  或 `stopped`（被终止，额外带 `stop_reason`）

遇到 `interrupt` 时不要提前发 `done`，客户端拿同一个 `thread_id` 递归调用 `/resume-workflow` 续读。

## 模型配置：查看与切换

`GET /config/models` 返回每个角色的 provider、模型名、`base_url`、`api_key_env`、
`temperature`、`max_tokens`，以及 `key_configured`（对应环境变量是否非空）。

**它不返回任何密钥内容**——连前缀/后几位这种"脱敏串"也不给。脱敏串一旦进了日志或
对话记录就等于交出了一部分密钥，而排障只需要知道"该从哪个变量取、现在取到了没有"。

`PATCH /config/models` 按角色改字段：

```json
{"role": "gpt", "name": "gpt-6.2-sol", "max_tokens": 16384}
```

- 只覆盖请求里显式给出的字段；`base_url` / `api_key_env` / `reasoning_effort` 传空串表示删掉该行回落 provider 默认值（与是否显式传 `null` 区分）。
- 可改字段：`name`、`provider`、`base_url`、`api_key_env`、`temperature`、`max_tokens`、
  `reasoning_effort`、`disable_thinking`、`request_timeout`。
- 写盘走**行级局部替换**（`config_store.py`），不整份 `safe_dump`，所以 `config.yaml` 里的
  注释与说明得以保留；改完还要过安全网（可被 YAML 解析 + 解析结果与预期字典完全相等），
  不满足就抛错且不落盘。
- 写盘后重建模型与图并**复用原 checkpointer**，后续 `/submit` 立即用新配置，无需重启。
- 新 `api_key_env` 缺环境变量时只降级该角色（调用时报"模型未配置"），其余角色不受影响。
- `max_tokens < 4096` 会在响应的 `warnings` 里提示推理模型 token 风险（见上文 token 预算一节）。

## 测试

```bash
cd backend && pytest -v
```

测试全部使用假模型（`fakes.py`）与真实子进程 pytest，不联网、不需要 API 密钥（共 731 例）：

- `test_structured_output.py`（43）— 提示词注入、推理段落/围栏剥离、多候选 JSON 提取与截断检测、Pydantic 校验报错、空响应诊断
- `test_sandbox.py`（59）— 产物还原（围栏/文件名标签/注释横幅/裸横幅/带 FILE 标签的横幅/标签词前置的 `文件：x.py`/RST 标题/`# path:` 路径声明/裸源码）、说明小节截断、枚举成员不被误当文件名、`# path:` 多文件切块、文件名安全、沙箱真实跑 pytest 的通过/失败/超时/跳过、无测试可跑时的"不适用"语义、回填口径、每轮落盘前清理同目录残留、`--collect-only` 证据
- `test_sandbox_integration.py`（10）— 执行与修复节点接沙箱后的真实回填、模型虚报被翻转、与收敛路由联动、修干净后清空已完成 `patches` 并盖 `has_runtime_error`
- `test_artifact_layout.py`（50）— 落盘模式契约与路径安全：`flat` 压平 vs `package_tree` 保层级、双胞胎 `test_x.py` 在两种模式下的隔离与 `_dupN` 改名边界、模型自写 `__init__.py` 不被覆盖、纯数据目录不补 `__init__.py`、`safe_relative_path` 拒绝九种穿越/绝对路径与非法字符、预检按 `layout` 分流 `flat_package`、预检与落盘同口径收非 Python 数据文件、`# path:` 声明从 JSON 里剥离、落盘前最后那道闸与模式无关（`flat` 拒绝带目录名、`package_tree` 拒绝穿透名且不写盘）、三种真实沙箱落盘执行（含数据文件内容可解析）、`build_sandbox` 读 `layout` 且拒绝拼错的模式名
- `test_extract_blocks_label_path.py`（31）— 标签行 → 围栏的路径继承：JSON 围栏继承 `configs/pipeline_config.json`（不退化为 `module_1.json`，端到端落盘且 `json.loads` 通过）、反引号/引号包裹与全半角冒号、围栏内 `# path:` 覆盖标签且只消费一次、单次消费不污染后续围栏、中间夹说明文本或两个以上空行不继承、四个越界标签（`../../`、`/etc/passwd`、`C:/`、`a/../..`）在写盘前被拒且沙箱不留文件、五类自然语言冒号句与枚举成员不被误判、点开头的 `.env` 被认成路径但由落盘白名单拒绝、继承路径在 `flat` 下照旧压平、预检与落盘同口径看见继承来的数据文件
- `test_preflight.py`（33）— 落盘前结构预检：包层级压平/本地模块缺失/空树三种拦截码、纯文字产物不误判为结构错误、同一码连续 `preflight_stall_limit` 轮触发早退（不调模型直接交人工）、换错误码重新计数、标准库白名单取自解释器（`__future__` 等不再误判为缺本地模块、第三方库仍如实报告）
- `test_preflight_global_stall.py`（20）— 跨错误码的全局防空转：码间摆动 + 文件不变触发早退、码集合真子集缩小视为有效收敛、同码但文件集合变化放行、通过一轮后连续计数归零并从 1 重数、`no_python` 不计失败轮次、触发时活动门禁保留且缓存/临时残件不干扰文件集合比对、阈值 0 关闭该兜底、`_normalize_set` 的缓存剔除与回显文案要素
- `test_requirement_brief.py`（27）— 需求摘要裁剪（内联验收代码原样保留/正文与代码配额）、三处下游提示词注入、验收文件硬校验（`_expected_acceptance_files` 只认显式 `# path:` 声明、`_acceptance_name` 归一化 `--collect-only` 的节点 id 前缀、`_acceptance_gate` 在未收集/收集报错/不适用时判缺、复核改判 FAIL 且补 patches 与一致的 feedback）、沙箱元数据落进状态、整图收敛与不收敛的对照
- `test_env_file.py`（7）— `.env` 解析、进程环境优先、启动脚本与 `.env.example` 不含真实密钥
- `test_attribution_routing.py`（52）— 归因分流：`_resolve_attribution` 的字段补齐与"判 PASS 但客观报错非空"纠偏、五分支路由、连续执行层返工升级（默认容忍 2 轮，第 3 轮升级）、两类误判的边界防护、规划预算闸门、全局轮次闸门、旧式三分支兼容、`human_escalation` 挂起的 replan/retry/stop、上下文瘦身（`_clip` / `_failure_digest` 带 `error_type`）
- `test_gate_preservation.py`（18）— 活动门禁跨版本保留：只有 `approve` 才把人工意见升级为门禁、合并只增不减且整行去重、归因修订保留门禁并在进度流回显条数、三种规划模式（归因/局部微调/方向重构）的提示词都带上门禁、无门禁时片段为空串、升级路径追加约束不替换旧约束
- `test_gate_entry_ops.py`（38）— 门禁条目级撤销与清理：`[gate:<id>]` 稳定键提取与 `gate2.1`/`gate2_1`/`gate2-1` 归一、NFKC 全角折半角与序号/前缀/引号归一、键精确→文本归一→唯一子串三级匹配、子串命中多条按未命中不猜、未命中强回显（`gate_miss` + `unmatched_gates` + 仍生效清单）、部分命中只删命中项、`clear` 缺 `confirm_clear` 不生效、列表输入经 `_gate_payload` 透传、`stop` 与门禁变更同给时先改门禁再短路、`/approve` 响应只在真碰过门禁时带 `gates`
- `test_approval_stop.py`（13）— `human_approval` 断点 `action="stop"`：不再被 `_normalize_action` 兜底改写成 `revise_partial`、`force_stop` 置真且不触发返工模型调用、计划版本与内容不动、`active_gates` 保留、`/stop` 与 `/approve` 两条停机路径语义一致
- `test_control_plane.py`（10）— `/stop` 纯控制面隔离：停止路径一旦触碰 `ainvoke`/`astream` 就断言失败（证明不与模型调用耦合）、幂等 `already_stopped`、404/422、`human_escalation` 可停、写入失败返 502 且不留"已停止"假象、停止不推进图、停后 `approve` 返 409
- `test_thread_execution_lock.py`（18）— per-thread 执行互斥：`/submit`、`/approve`、`/retry`、`/stream-workflow`、`/resume-workflow` 持锁期间返回 409 `code: thread_busy`、`/stop` 不进锁、锁归属在 outer 取消时随 shield 任务保留、收尾后释放
- `test_stop_inflight.py`（6）— 在途停止：运行中登记 `STOP_REQUESTED` 并立即返回 `stop_status: requested`、节点结束后由持有者落盘 `force_stop`、落盘失败报 `persistence_failed`、`/state` 如实回显各状态
- `test_final_alignment.py`（14）— 字段口径、修复回写保留原始日志、提示词透传、审批路由（含规划预算耗尽转人工决策）
- `test_convergence_fallback.py`（13）— 双条件客观收敛的优先级与兜底、超限后按最近归因选重试起点
- `test_graph_flow.py`（20）— 真实 LangGraph 运行时的全链路、分级回环、二次中断、规划预算挂着等人工定夺、跨进程恢复
- `test_recovery_paths.py`（33）— 人工卡点保护（`plan_origin` 的 `user_revise` 在人工未放行时不被归因改写覆盖）、规划预算断点的 execute/replan/stop 三分支与决策词归一、修复预算耗尽断点支持 `revise_partial`/`replan_full`/`replan`/`retry_more`、两个预算断点对称的 `human_comment` 审计留痕（含"穿过后一轮归因清空仍保留"）、`reasoning_effort` 透传与空正文诊断
- `test_server_api.py`（30）— 7 个核心端点（另有 2 个模型配置端点由 `test_models_endpoint.py` 覆盖），含 `/stop`、404/409/422/503 与 SSE 事件序列，含 `human_escalation` 挂起后的 `replan` 续跑
- `test_models_config.py`（8）— 三个模型角色按缺失密钥独立降级（缺一个不拖死另外两个）
- `test_models_endpoint.py`（33）— `GET`/`PATCH /config/models`：快照结构与"绝不含密钥"、单字段热更新、注释保留、跨角色隔离、非法参数 422、缺密钥单角色降级、行级改写安全网、`reasoning_effort` 空串删除该键
- `test_provider_routing.py`（19）— provider 路由、网关密钥跨角色复用、思考模式开关和 `extra_body`
- `test_service_scripts.py`（65）— 自启动脚本的硬约束：`.cmd` 纯 ASCII、`.ps1` 带 UTF-8 BOM、路径全部由脚本自身位置推导（无写死盘符/用户名）、不含密钥、参数默认值、`RunLevel Limited` 与不限执行时限
- `test_usage_reporter.py`（61）— token 用量统计的口径与落盘

打真实 API 的验收脚本不在 pytest 里（会花钱、会慢）：

| 脚本 | 作用 |
| --- | --- |
| `_live_check.py` | 验证 DeepSeek 在思考模式下产出合法 `ExecutionReport` / `FixReport`，并跑一次沙箱 |
| `_demo_fix_loop.py` | 注入一份带 bug 的产物，验证"失败回填 → 进入修复 → 复跑通过"整条闭环 |

## 收敛语义

只有**同时满足**下面两条才进 `END`：

1. `RevisedPlan.patches` 为空（模型认为无需再改）
2. 最新产物无报错 — `FixReport.remaining_errors` 为空、`verification_passed` 为 `True`、
   且回写后的 `execution.errors` 为空

任一条不满足就继续修复；修复次数到 `workflow.max_iterations` 时触发二次 interrupt，
等待人工选择 `retry_more`（累加 `extra_retries` 再试）、`revise_partial` / `replan_full`
（各追加一轮规划预算、带着意见回到规划层）、或 `stop`（终止交付）。

`retry_more` 不再固定回复核节点，而是按最近一次归因换起点（`route_after_exhausted`）：

| 最近一次归因 | `retry_more` 去向 | 理由 |
| --- | --- | --- |
| `PLAN_DEFECT` / `route_to=GEMINI` | `gemini_plan` | 问题在方案层，重跑执行必然同一个结果 |
| `route_to=HUMAN` | `human_escalation` | 缺关键前提，先补信息再谈执行 |
| 其余（`EXECUTION_ERROR` / 旧式输出） | `deepseek_execute` | 问题在实现层，要重新产出产物 |

复核是"看状态"的节点，预算耗尽说明再复核一遍拿不到新信息——同一份产物、同一份报错只会
得出同一条结论，那就是空转。

修复干净后 `deepseek_fix` 会清空 `revised_plan.patches` 并把 `has_runtime_error` 盖成
`False`（只清补丁，归因结论保留）。不清的话收敛条件"`patches` 为空"永远不成立，
下一轮会把同一批做完的补丁再执行一遍。`has_runtime_error` 只是那一刻的快照，供中断载荷
与日志展示用；路由仍用 `_get_current_errors` 现算。

还有一道**代码侧的前置闸门**：需求里写明了权威验收文件（`# path: test_xxx.py`），
而这一轮沙箱没有真正收集到它时，复核结论会被强制改判为 `FAIL`
（`error_type=EXECUTION_ERROR`），无论模型怎么自评。见下文"验收硬校验"。

## 失败归因分流

复核节点（`gpt_refine`）除了 `feedback` / `patches` / `acceptance`，还要给出归因结论：
`status`（PASS/FAIL）、`route_to`（NONE/DEEPSEEK/GEMINI/HUMAN）、`error_type`
（NONE/EXECUTION_ERROR/PLAN_DEFECT/AMBIGUOUS_INPUT）、`reason`、`actionable_feedback`。

这五个字段都带默认值，因此**只填旧三字段的调用方行为完全不变**（走原来的
done/fix/exhausted 三分支）——这也是既有测试能一字不改通过的原因。

路由按归因分流（顺序有意设计，闸门在前）：

| 判定 | 去向 |
| --- | --- |
| `PASS` 且客观状态干净 | `END` |
| 复核总轮次达到 `max_total_rounds` | `retry_exhausted_interrupt`（既有超限中断） |
| `AMBIGUOUS_INPUT` / `route_to=HUMAN` | `human_escalation` 挂起，人工选 replan/retry/stop |
| `PLAN_DEFECT` / `route_to=GEMINI` | `gemini_plan` 重做方案（跳过审核与审批，因为是自动返工）；规划预算耗尽时改走超限中断 |
| `EXECUTION_ERROR` / `route_to=DEEPSEEK` | `deepseek_fix`；连续达 `max_local_retries` 次则升级到 `gemini_plan`（同样受规划预算约束） |
| 修复预算（`max_iterations + extra_retries`）耗尽 | `retry_exhausted_interrupt` |

轮次闸门排在所有"继续跑"分支之前：否则"判 PASS 但状态没干净"会一直续命，绕过硬上限。
顺序固定为**先判能不能收尾 → 再判是不是该刹车 → 最后按归因分流**；旧式输出（只填三字段）
也不再能绕过 `max_total_rounds`。

`plan_origin` 的三种取值是 `initial` / `user_revise` / `attribution`（`user_revise` 原名
`human`，改名是为了跟 `route_to`/`error_type` 里的 `HUMAN` 区分：前者说"谁改了计划"，
后者说"失败该交给谁"）。只有 `attribution` 跳过审核与审批；`initial` 与 `user_revise`
都要完整走 `gpt_review` + `human_approval`。

`user_revise` 的保护带一个条件：`human_approval_node` 无论选 `approve` 还是 `revise_partial`
都会写 `plan_origin="user_revise"`，所以复核判 FAIL 改写来源时要看 `human_approved`——
**选中 `revise_partial`/`replan_full`（`human_approved=False`）说明人工刚要求改、还没放行，
此时不得改成 `attribution`**；选中 `approve`（`human_approved=True`）说明人工已放行，
之后执行层返工属于自动流程，可以照常改成 `attribution` 走自动返工。
不加这个区分的话，人工每一次微调指令都会被下一轮复核静默旁路。

规划次数用到 `max_plan_iterations` 时，人工再选 `revise_partial`/`replan_full` 不会被
静默改成"直接执行"：`route_after_approval` 返回 `plan_exhausted`，流程挂到
`plan_budget_interrupt` 断点，由人明确选择 `execute`（按现状执行）、`replan`（追加一轮
规划预算继续改，写 `extra_plan_budget`）或 `stop`。两个预算断点的语义是分开的：
`retry_exhausted_interrupt` 问"要不要加钱继续修"，`plan_budget_interrupt` 问"计划改不动了，
按现状执行还是加预算继续改"。

两个断点写 `human_comment_audit` 的口径必须一致：人工在这两处（以及修复预算断点的
`retry_more`）写下的意见都会先追加一条 `[修复预算耗尽断点] …` / `[修复预算耗尽断点·追加轮次] …` /
`[规划预算耗尽断点] …` 的流水。原因是 `human_comment` 会被后续的归因修订清空，
而人工的约束往往跨多版都成立，只存一份会被覆盖掉。审计流水只增不改，也不参与任何路由判断。

`max_local_retries` 的口径是"**容忍几次连续执行层失败**"，不是"第几次失败就升级"。
取 3 表示前两轮继续在实现层修（正常的两步修复不该被升级打断），第三轮仍失败才抬到
`gemini_plan`——那时才足以说明问题不在实现细节上。设 0 关闭这层升级，只靠修复预算兜底。

修好它是否需要改动**接口签名、模块拆分或数据结构**，是"方案层 vs 执行层"的边界裁决句：
需要 → `PLAN_DEFECT`；只在既有接口内改实现 → `EXECUTION_ERROR`。

打回规划层时会**清空上一版方案的执行/修复事实**（`fix`/`execution`/`revised_plan`
置 None、`iterations` 与 `consecutive_execution_errors` 归零）。必须清：`_get_current_errors`
以 `fix` 为最高优先级，旧方案的残余报错会盖住新方案执行后的真实状态，让新方案
即使执行干净也永远被判 FAIL，形成"换方案也救不回来"的死循环。

**活动门禁跨版本保留。** 人工 `approve` 时写下的 `comment` 会被 `_merge_active_gates`
升级成"活动门禁"存进 `state["active_gates"]`，三种规划模式的提示词都带上它。
归因自动升版那条路不经过人工审批，用户看不到"意见被清空"这件事，因此它**不清空**
门禁：`human_comment` 照旧置空（旧意见进 `human_comment_audit`），但 `active_gates`
原样保留，并在进度流里回显"归因修订保留 N 条活动门禁（人工此前已批准，本次不清空）"。
合并口径是**只增不减**且按整行去重：后续人工意见只能追加约束，不能隐式抹掉旧约束；
升级路径（`human_escalation` 收到非 stop 决策）同理，追加而不替换。

**门禁的条目级撤销与清理。** 只有"只增不减"时，一条过期约束的唯一出口是整块
re-plan，而那会把**所有**门禁一起冲掉。`/approve` 现在接受 `gate_action`
（`add` 缺省 / `remove` / `clear`）、`new_gates`、`remove_gates`、`confirm_clear`，
由 `apply_gate_changes` 统一处理：

- **稳定键。** 每条门禁可以带 `[gate:<id>]` 前缀（`gate2.1`、`gate3.4` 这类编号也能
  直接写在行首），键按"大小写 + `_`/`.`/`:`/`/`/空格一律折成 `-`"归一，所以 A 侧
  写 `gate2.1`、测试函数名写 `gate2_1` 指向同一条。
- **三级匹配。** 显式稳定键精确匹配 → 归一化文本匹配（NFKC 折全角、去列表前缀与
  序号、去空白、去无信息引导词）→ 唯一子串回退；同一个目标命中多条时**不猜**，按
  未命中处理。
- **未命中不许静默。** 撤不掉的目标写进 `unmatched_gates` 并置 `gate_miss=True`，
  回显里同时列出未命中项与仍在生效的清单——"以为撤掉了、其实那条约束还在提示词里"
  是最容易误导后续轮次的状态。响应里只有**真的碰过门禁**时才带 `gates` 块。
- **`clear` 必须显式确认。** 缺 `confirm_clear=True` 时原样保留并说明原因，默认动作
  永远是 `add`。
- **先改门禁再停机。** `action="stop"` 与门禁变更同时给出时，先做门禁步进与回显，
  再置 `force_stop=True` 短路退出，两种意图都落地；计划版本与内容不动，`active_gates`
  保留。

上下文瘦身：打回时只带【原始需求】+【最新一版计划】+【最近一次失败摘要】
（`_failure_digest` 只装归因类型、归因原因、可执行指令、最多 5 条待修目标、最新报错，并用
`_clip` 裁到 `max_feedback_chars`）。`error_type` 必须带上——连续执行层失败被抬上来时
它仍是 `EXECUTION_ERROR`，规划层要靠它区分"怀疑方案"与"已确认方案有错"，否则会被
一句"判定为方案缺陷"误导。`execution.logs` 仍严格保持执行期的原始日志口径，
沙箱回填不受影响。

## 沙箱每轮隔离、需求摘要与验收硬校验

这三处改动来自一次真实链路实测：run 里图的结论是 `PASS`，但那份 `PASS` 验的是
**上一版方案遗留在同一目录里的验收文件**，而且执行/复核/修复节点从来没拿到过原始需求。

**每轮隔离。** `Sandbox.run` 在落盘前先清空本轮工作目录（`_reset_workdir`，返回被清
文件名存进 `SandboxResult.cleared`）。必须清：换方案时 `iterations` 归零，`_sandbox_round`
会把新一轮又算回 `round-0`，不清就会复用上一版的目录——上一版的 `test_acceptance.py`
被这一轮顺手收集、跑绿，结论是假的。

**参与验收的文件留档。** `_reported_output` 在有本轮文件时追加一行
`[验收文件] a.py, b.py`，让 `execution.logs` 能回答"这一版 PASS 验的是哪几个文件"。
`files` 的语义仍是"本轮实际写入的文件"，`collected` / `collected_files` /
`collect_error` 单独存，互不混用。

**需求摘要 `requirement_brief`。** `gemini_plan` 首轮把 `messages[-1]` 裁剪后写入
`state["requirement_brief"]`（上限 `workflow.max_requirement_chars`，默认 4000），
`deepseek_execute` / `deepseek_fix` / `gpt_refine` 的提示词都注入它。裁剪时优先原样保留
含 `def test_` / `pytest.raises` 的代码块（最多占七成预算），正文至少留三成——验收代码
被改写就等于换了验收标准。摘要只在首轮生成，重规划沿用，避免越裁越短。

**验收文件硬校验。** `_expected_acceptance_files` 只从需求里显式写明的
`# path: test_xxx.py` 声明取目标（不猜模型自写的测试）；`_acceptance_gate` 比对
`--collect-only` 的 `collected_files`，缺文件时复核节点**直接改判**
`status=FAIL` / `error_type=EXECUTION_ERROR` / `route_to=DEEPSEEK`，并补一条
`patch` 指到缺失文件名。这道闸门在代码里，不看模型自评——实测中模型两次自认
"沙箱全绿"却根本没跑过权威验收，靠提示词是拦不住的。无沙箱证据
（`not_applicable` 或收集报错）时按缺文件处理，宁可判红也不默认通过。
