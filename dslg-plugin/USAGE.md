# DSH 插件操作与使用指南

> 面向终端用户：本文只讲「怎么用」，不讲内部实现。照着做、照着复制即可。
>
> 本插件把一套多模型协作服务包装成 DSH 会话里的 5 个工具。**首轮**流程是
> Gemini 规划 → GPT 审核 → 人工审批，**停在人工审批点等你拍板**；批准后才进入 DeepSeek 执行。
> 执行结果由 GPT 复核并**按问题归因自动分流**：执行层偏差 → DeepSeek 修复（连续超限自动升级重规划）、
> 方案层缺陷 → 直接重规划（**跳过审核与审批**，自动返工不打断人）、需求前提缺失 → 人工挂起等你补充。
> 收敛后交付产物和校验报告；也可能停在「人工挂起」或「超限中断」等你追加预算 / 终止。

---

## 一、快速开始（首次使用前准备）

### 1. 配置密钥（`.env`）

后端通过环境变量读取密钥，密钥**不进仓库、不进配置、不进对话**。

1. 进入后端目录 `langgraph-collab/backend`；
2. 复制模板：把 `.env.example` 复制为 `.env`；
3. 打开 `.env`，按你实际的模型提供方填入密钥。

> 下面只是**示例**——每个角色的密钥来自哪个环境变量，由 `config.yaml` 里对应角色的
> `api_key_env` 字段决定，不是写死的。你自己的网关/提供方叫什么、一把密钥喂几个角色、
> 用几个不同变量，都以你的 `config.yaml` 为准，`.env.example` 只是给出一份可运行样例：

   ```ini
   # 示例：ModelGo 网关，gemini / gpt 两个角色共用这一把
   MODELGO_API_KEY=mgk_live_xxxxxxxxxxxxxxxxxxxxxxxxxxxx
   # 示例：DeepSeek 官方（deepseek-flash）
   DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
   ```

   核心规则只有一条：**`config.yaml` 里每个角色的 `api_key_env` 指向哪个变量名，你就在
   `.env` 里给那个变量名填上密钥**。例如你把 gemini 的 `api_key_env` 改成 `MY_GEMINI_KEY`，
   那 `.env` 里就填 `MY_GEMINI_KEY=...`，而不是照抄 `MODELGO_API_KEY`。

> ⚠️ **切勿把真实密钥提交到仓库**。`.env` 已被 `.gitignore` 忽略，只在你本机生效；
> 也不要把它粘进对话、`config.yaml` 或任何脚本里。

### 2. 启动后端服务（必选前提）

插件本身**不含后端**，它通过 HTTP 调用同仓库的 Python 服务。**后端不运行，插件就调不通。**

#### 方式 A：一键配置登录自启 + 后台常驻（推荐）

注册一个 Windows 计划任务，让后端在**用户登录后自动**监听 `http://127.0.0.1:8000`，关掉终端也照跑。

```powershell
cd langgraph-collab\backend    # 替换为你的实际克隆路径

# 注册并立即启动（会自动等待 /health 就绪）
powershell -NoProfile -ExecutionPolicy Bypass -File service\setup-autostart.ps1 -StartNow
```

> 若 PowerShell 执行策略受限（本机常见 `Restricted` / `Undefined`），两种等价做法：
>
> - 用上面带 `-ExecutionPolicy Bypass` 的完整命令；
> - 或直接双击 `service\setup-autostart.cmd -StartNow`（ASCII 包装，内部已带 Bypass）。

注册后的默认行为：

| 项 | 值 |
|---|---|
| 任务名 | `LangGraphCollabBackend`（`-TaskName` 可改） |
| 监听 | `http://127.0.0.1:8000`（`-Port` 可改） |
| 触发 | 用户登录后延迟 **30 秒**启动 |
| 单实例守卫 | 端口已被占用时自动跳过，不重复拉起 |
| 运行方式 | 无窗口后台运行（计划任务托管，不占终端） |

查看状态 / 卸载：

```powershell
cd langgraph-collab\backend    # 替换为你的实际克隆路径

# 状态一屏（任务 / 端口 / /health / 日志尾部）
powershell -NoProfile -ExecutionPolicy Bypass -File service\status-backend.ps1

# 只删任务，服务继续跑
powershell -NoProfile -ExecutionPolicy Bypass -File service\remove-autostart.ps1

# 删任务并停掉服务（释放端口）
powershell -NoProfile -ExecutionPolicy Bypass -File service\remove-autostart.ps1 -StopProcess
```

日志路径（读时必须加 `-Encoding UTF8`，否则中文乱码）：

```powershell
Get-Content logs\launcher.log      -Encoding UTF8 -Tail 20   # 启动器判断（跳过/启动/退出码）
Get-Content logs\backend.out.log   -Encoding UTF8 -Tail 40   # uvicorn 访问日志 + 启动横幅
Get-Content logs\backend.err.log   -Encoding UTF8 -Tail 40   # 错误流
```

#### 方式 B：手动启动（临时调试用）

```cmd
cd langgraph-collab\backend    # 替换为你的实际克隆路径
service\run-backend.cmd
```

等价于 `.venv\Scripts\python.exe start.py 8000`，默认监听 `http://127.0.0.1:8000`。

> ⚠️ 手动启动的服务挂在终端上，**关闭终端进程就退出**。想长期用，请用方式 A。

### 3. 插件安装与热重载检查

确认当前 DSH Profile 已安装并启用插件：

- 插件的 **entryId** 为 `include:langgraph-collab`，包名 `@local/langgraph-collab`；
- 安装后 Profile 里会出现指向 `dslg-plugin` 目录的本地 bundle。

核对 `dslg-plugin/cordis.patch.yml` 里的 `endpoint` 与后端端口一致（默认都是 `http://127.0.0.1:8000`）。
如果后端改了端口，这里也要同步改。

改插件源码后，用 **disable → enable** 一轮热重载即可让运行中的进程重新加载，不必重启 DSH。

---

## 二、日常使用完整流程

会话里用自然语言即可驱动这七个工具，下面每个步骤都给了**可直接复制的对话话术**。

### 第 1 步：查看或切换模型配置

**查看**（`langgraph_collab_get_models`，无参数）：

> 帮我看看当前协作链路的模型配置。

会返回三个角色（gemini / gpt / deepseek）各自的 `provider`、模型名、`base_url`、`api_key_env`、
`temperature`、`max_tokens`、`extra_body`，以及可选的 `reasoning_effort` / `disable_thinking` /
`request_timeout` 和每个角色的密钥是否就绪，外加 workflow 默认上限
（`max_plan_iterations=4`、`max_iterations=3`、`max_local_retries=3`、`max_total_rounds=12`）。

**切换**（`langgraph_collab_set_model`）：指定角色 + 至少一个要改的字段，后端原子写回 `config.yaml`
并**立即热生效**，后续提交无需重启。可改字段：`name`、`provider`、`base_url`、`api_key_env`、
`temperature`、`max_tokens`、`reasoning_effort`、`disable_thinking`、`request_timeout`。

> 把 gpt 角色换成 gpt-6.2-sol。

或更精确：

> 把 deepseek 角色的 max_tokens 调到 32768。

> 把 gemini 角色的 `reasoning_effort` 调成 low（正文为空时先压缩思考量）。

> 把 gemini 角色的 `reasoning_effort` 清空（传空串即删掉该键，回落 provider 默认值）。

> ⚠️ **推理模型建议保持 `max_tokens ≥ 32768`**（思考段落与正文共用额度，实测有思考吃掉 1.4 万 token
> 导致正文为空的情况）；后端会在 `max_tokens < 4096` 时返回风险警告。切推理模型前务必留足额度。

### 第 2 步：发起协作任务（`langgraph_collab_submit`）

**`thread_id` 是任务的唯一「工单号」**：

- 首次发起时由你自己起名（如 `task-001`）；
- 后续审批、追问都要**复用同一个 thread_id**；
- 每次**新任务必须换一个未占用**的新 ID，否则会撞上旧任务的断点（返回 409）。

话术示例一（代码开发任务）：

> 用 thread_id `task-001` 提交任务：实现一个线程安全的 TTL 缓存模块，带过期时间、容量上限淘汰
> 和并发边界校验，并附带完整的 pytest 单元测试。

话术示例二（纯文本/方案任务）：

> 用 thread_id `task-002` 提交任务：写一份 500 字的技术方案，说明「幂等设计」在订单扣减场景下的
> 实现要点与回滚兜底。

提交后会先停在**人工审批断点（human_approval）**：返回计划版本/目标/方案/步骤/验收、GPT 审核
结论与逐条问题、以及推荐动作。**此时不会执行任何代码**，等你决策。

### 第 3 步：审批计划、处理归因挂起与超限中断（`langgraph_collab_approve`）

后端有「智能归因」机制：执行失败时自动区分三类问题并分流——

- **执行层偏差**：打回 `deepseek_fix` 修复，连续 3 次未果自动升级为重新规划；
- **方案层缺陷**：打回 `gemini_plan` 重新规划，并**跳过重复审核与审批**（自动返工不打断人）；
- **需求前提缺失**：触发 `human_escalation` 人工挂起，等你补充前提。

`langgraph_collab_approve` 支持 **8 种审批动作**，各自适用于不同的挂起阶段：

| action | 含义 | 适用挂起阶段 | 需要的参数 |
|---|---|---|---|
| `approve` | 放行，按当前计划执行 | `human_approval` | 可选 `comment` |
| `revise_partial` | 方向认可，只让 Gemini 微调步骤（版本 +1） | `human_approval` | **`comment`（建议必填）**，可选 `plan_mode` |
| `replan_full` | 方向不认可，推翻原路径重规划 | `human_approval` | **`comment`（建议必填）**，可选 `plan_mode` |
| `replan` | 补充前提后让规划层重做方案 | `human_escalation`、`retry_exhausted_interrupt`、`plan_budget_interrupt` | `comment`，可选 `plan_mode`（`partial`/`full`） |
| `retry` | 判定问题在执行层，绕过规划再执行一次 | `human_escalation` | 可选 `comment` |
| `retry_more` | 修复耗尽后追加轮次 | `retry_exhausted_interrupt` | `extra_retries`（默认 1） |
| `execute` | 按当前计划执行，不再追加规划预算 | `plan_budget_interrupt` | 可选 `comment` |
| `stop` | 终止，按 `force_stop` 结束；终态报 `stopped`（非 `done`），计划与门禁保留 | 三个阶段均可用 | — |

`plan_mode` 取值 `partial`（局部调整）/ `full`（推翻技术路径），缺省按动作推断。

对应自然语言示例：

> 审批 `task-001`：approve，按当前计划执行。

> 审批 `task-001`：revise_partial，方向对但 S2 要补幂等校验与锁超时时间。

> 审批 `task-001`：replan_full，不要用轮询方案，改成事件驱动架构。

> `task-002` 现在挂在 human_escalation，replan，补充前提：验收测试的权威原文我贴在这里……

> `task-001` 修复耗尽了，retry_more，再给 2 轮。

> 把 `task-001` 停掉。

这里有两种"停"，别混用：

| 情况 | 用什么 |
| --- | --- |
| 后端正常响应，只是想结束这条线程 | `langgraph_collab_approve` 的 `action=stop` |
| 上游模型超时 / 网关 502，或审批请求本身 `fetch failed` | **`langgraph_collab_stop`**（只读、不恢复图） |

`langgraph_collab_stop` 的行为分两种情形：

- **停在挂起断点**：它把 `force_stop` 推进线程并释放断点，**不恢复图执行**，不触发任何模型
  调用，也不受模型超时影响。重复调用是幂等的，摘要会回 `already_stopped`、释放掉的节点
  （`released_from`）和 `model_calls: 0`。
- **请求仍在执行**：节点正在跑时，它只能登记**进程内**停止请求并立即返回
  `stop_status: "requested"`、`in_flight: true`，等当前节点结束才把 `force_stop` 落盘；
  落盘成功后 `stop_status` 变为 `stopped`，失败则如实报 `persistence_failed`（带错误摘要）。

> ⚠️ **线程锁与在途停止请求都在进程内存里**：后端必须单 worker 运行（`--workers 1`），
> 重启会丢掉尚未落盘的停止请求；节点执行期间发出的停止不会打断该节点，只在节点边界生效。

### 上一轮调用中途结束、停在非中断节点：`langgraph_collab_retry`

如果线程停在一个非中断工作节点（如 `gpt_review`、`deepseek_execute`、`deepseek_fix`），
比如调用中途被中断，用 `langgraph_collab_retry` 从该节点重跑：

> 用 `langgraph_collab_retry` 恢复 `task-003`，接着跑完。

参数：`thread_id`，可选 `message`。断在人工/预算断点上的线程不能用它——那要用 `approve`
做决策；已结束的线程返回 409。线程正有请求在跑时同样返回 409（`code: thread_busy`）。

### 不确定线程停在哪一步时：`langgraph_collab_state`

`langgraph_collab_state` 是**只读**的：不发模型调用，也不恢复图执行。参数只有 `thread_id`。

返回 `next`（待执行节点，空即流程已结束）、`running`（是否还有请求在驱动这张图）、
`pending_approval`（是否停在人工断点）、`approval_stage`（`awaiting_human` / `approved` /
`revision_requested` / `unknown`）、`stop_status`（`idle` / `requested` / `stopped` /
`persistence_failed`，后两者可带 `stop_error`）与 `values`（计划、审核意见、次数等原始状态）。

典型用法：`approve` 超时、连接中断或返回 409 时，先读它确认线程到底还在跑还是已经停在断点，
再决定重试、终止还是放着不管——**不要在没核实前重复提交**。

> 帮我看看 `task-001` 现在停在哪一步。

另外，`revise_partial` / `replan_full` / `replan` 提交后，插件会做**有界短轮询**：
最多只读 `/state` **3 次**（首次立即、之后间隔 800ms），一旦到达人工审批断点、
产出新计划版本、或离开 `gemini_plan` 就立刻停，并如实写明"查了几次、因为什么停"。
查满 3 次还没出新结果时，摘要会报 `pending_approval`（尚未出结果），
不会被读成"已完成"；如果 `/state` 读不通，只试 1 次就停并报"无法核实"，
**不会重试提交**。

### 第 4 步：自动执行、沙箱验证与交付

批准或触发执行后，后端会自动：

1. DeepSeek 执行产物；
2. 在**隔离沙箱**里真实跑 `pytest` 验证；
3. GPT 复核，按归因自动分流修复（执行层返工 / 方案层重规划 / 前提缺失挂起）；
4. 循环直到收敛，最终返回**交付产物（`result`）**与**校验报告（`report`**，含 `verification_passed`、
   `remaining_errors`）。

收敛判定只看沙箱回填的客观结果——模型自称「修好了」不作数，必须真实跑通。

---

## 三、常见报错与排查速查表

| 现象 | 原因 | 一步解决 |
|---|---|---|
| 请求失败、提示「请确认后端已在运行」 | 后端进程未启动，或端口不一致 | 跑 `status-backend.ps1` 看端口；用方式 A/B 启动后端，并核对 `cordis.patch.yml` 的 `endpoint` |
| 返回 `404`，thread_id 不存在 | 用了没提交过的 thread_id | 先 `langgraph_collab_submit` 建任务，再审批 |
| 返回 `409` | ① 该 thread_id 仍停在断点却重复 submit；② 当前阶段不支持该动作 / 无断点可恢复；③ 该线程正有请求在跑（`code: thread_busy`） | ① 先 `approve` 处理断点，或换新 thread_id；② 看摘要里写明的挂起阶段，改用对应动作；③ 先 `langgraph_collab_state` 看它停在哪，别重复提交 |
| 返回 `422` | 参数枚举不合法、修改参数为空、或角色配置不合法 | 检查 `action`/`role` 枚举拼写；`set_model` 至少要给一个修改字段 |
| 返回 `502` | 模型密钥缺失、模型名错误、或推理模型 `max_tokens` 不足 | 用 `get_models` 看密钥就绪与模型名；缺密钥补 `.env`，推理模型调大 `max_tokens` |

---

## 四、最佳实践与注意事项

1. **每次新任务使用唯一 thread_id**——复用旧 ID 会撞断点（409），起名如 `task-2026-12-01-a`。
2. **局部微调、方向重构或归因挂起时，附带具体 `comment`/`plan_mode`**——这决定规划层能不能改对地方，
   别只发一个 `action`。
3. **切换推理模型时留足 `max_tokens`（建议 ≥ 32768）**——思考与正文共用额度，扣太紧正文会为空。
4. **切勿在对话或配置文件中暴露明文 API Key**——密钥只放 `backend\.env`，任何工具都不会回显密钥内容。
5. **改动插件源码后 disable → enable 热重载**，不必重启 DSH；改后端端口记得同步 `cordis.patch.yml`。
6. **审批请求超时或 409 时先读 `state`**——它只读不发模型调用，能告诉你线程是还在跑、停在断点，
   还是已经结束，避免盲目重复提交。
