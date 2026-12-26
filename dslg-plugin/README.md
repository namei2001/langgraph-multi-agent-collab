# LangGraph 多模型协作（DSH 插件）

把 Gemini→GPT→DeepSeek 协作服务包装成七个 Agent 工具：先规划、再审核、停在人工审批，
决策之后才真正执行代码；执行结果由 GPT 复核并按归因自动分流（执行层偏差 → DeepSeek 修复、
方案层缺陷 → 重规划跳过审核+审批自动返工、前提缺失 → 人工挂起），收敛后交付；
此外还能查看与在线切换三个角色各自使用的模型、只读查看某个线程当前停在哪一步，以及
经控制面直接终止一次运行。

插件本身不含后端，它通过 HTTP 调用同仓库的 Python 服务（`../langgraph-collab/backend`）。

> **面向终端用户的操作指南见 [USAGE.md](USAGE.md)**：从首次配置（密钥、后端自启、插件安装）
> 到日常四步流程（查模型 → 发起任务 → 审批/归因挂起 → 交付），以及常见报错速查表，都给了
> 可直接复制的话术。本文档侧重内部实现与自测，二者互补。

## 前提

1. 启动后端（在 `langgraph-collab/backend` 目录）：
   ```bash
   ./run-backend.cmd          # Windows，默认 127.0.0.1:8000
   # 或
   python start.py 8000
   ```
   `start.py` 会自动加载同目录的 `.env`（从 `.env.example` 复制一份填入密钥，`.env` 不入库）。
   三个角色的模型与提供方在 `backend/config.yaml` 里配置，密钥只走环境变量：
   `MODELGO_API_KEY`（gemini / gpt 共用网关）、`DEEPSEEK_API_KEY`（官方）。
   缺密钥时 `/health` 返回 `models_ready: false` 并列出缺哪个，提交任务会返回 502。
2. 后端默认监听 `http://127.0.0.1:8000`；如果改了地址，改 `cordis.patch.yml` 里的 `endpoint`。
3. 后端需要 `.venv` 里有 `pytest`——沙箱执行器会真实调用它跑模型产物。

## 沙箱执行

后端 `config.yaml` 的 `sandbox.enabled: true` 时，DeepSeek 的产物会被写进
`backend/.sandbox/<thread_id>/round-N/` 并真实跑一遍 pytest：

- 执行阶段：真实输出写 `ExecutionReport.logs`，失败摘要写 `ExecutionReport.errors`；
- 修复阶段：复跑结果回填 `FixReport.verification_passed` / `remaining_errors`，
  而 `ExecutionReport.logs` 仍保留第一次执行的原始日志；
- GPT 复核与收敛判断只看这些客观值——模型说"修好了"不作数。

`/health` 的 `sandbox` 字段会报告是否启用与限额。

## 工具

### `langgraph_collab_submit`

参数：`thread_id`（任务唯一 id，后续审批要复用它）、`message`（任务目标）。

返回三种结局：

- `pending_approval` —— 流程停在人工审批，摘要里带计划版本/目标/方案/步骤/验收、
  GPT 审核结论与逐条问题、以及推荐动作。
- `done` —— 链路已跑完，`data.result` 是最终产物，`data.report` 是修复报告
  （`verification_passed`、`remaining_errors`）。
- `stopped` —— 被 `action=stop` / `langgraph_collab_stop` 终止，**不是交付**：
  `data.stop_reason` 说明为什么停，`data.result` 只可能是终止前已有的半成品。
  摘要会明确写"已终止（未交付产物）"，要重新交付请另起 `thread_id`。

### `langgraph_collab_approve`

参数：`thread_id`、`action`，可选 `comment`、`extra_retries`、`plan_mode`。

| action | 含义 |
| --- | --- |
| `approve` | 放行，按当前计划执行 |
| `revise_partial` | 方向认可，只让 Gemini 微调步骤（计划版本 +1） |
| `replan_full` | 方向不认可，推翻原路径重新规划 |
| `retry_more` | 修复轮次耗尽后追加轮次，轮数由 `extra_retries` 指定（默认 1） |
| `stop` | 终止，按 `force_stop` 结束流程；计划版本与 `active_gates` 原样保留，终态报 `stopped` |
| `replan` | `human_escalation` / `retry_exhausted_interrupt` / `plan_budget_interrupt` 挂起时回到规划层重做方案 |
| `retry` | **仅用于 `human_escalation` 挂起**：判定问题确实在执行层，绕过规划直接再执行一次 |
| `execute` | **仅用于 `plan_budget_interrupt` 挂起**：按当前计划执行，不再追加规划预算 |

`revise_partial` / `replan_full` / `replan` 的 `comment` 会作为修改意见传给规划模型，建议必填。
`plan_mode`（`partial` / `full`）用来指定规划层走局部调整还是推翻技术路径，
缺省按动作推断（`revise_partial` → `partial`，其余 → `full`）。

这三个动作提交后会做一次**有界短轮询**：`revise_partial` 提交前先读一次 `/state`
拿到基线计划指纹（这次基线预读不计入上限），之后**最多 3 次**只读 `GET /state`
（第 1 次立即读，其后间隔 800ms）。任何一条成立就立刻停：

| 停止原因 | 触发条件 |
| --- | --- |
| `awaiting_human` | 已到达人工审批断点 |
| `new_plan` | 计划指纹与基线不同，已产出新版本 |
| `left_gemini_plan` | 既未停在人工断点、`next` 里也没有 `gemini_plan`，说明已离开规划阶段 |
| `exhausted` | 查满 3 次仍停在 `gemini_plan`，如实报"还没出结果"，不回填成完成 |
| `state_read_failed` | 读状态本身失败：只试这 1 次就放弃，如实报"无法核实"，不重试也不重新提交 |

摘要里会写明"只读核查 `/state` N 次（上限 3 次）"、停止原因、当前待执行节点/阶段/
计划版本，以及每次读到的阶段与指纹轨迹。审批请求失败（如客户端 `fetch failed`）时
这句话会额外说明"未做任何重试提交"——核查是通过只读通道做真实状态确认，不是重试。

`approve` 与 `retry*` / `execute` / `stop` 不轮询：它们的结果由后端响应本身给出。

三种挂起的语义要分清，别把动作混用：

- `human_escalation` —— "问题出在输入，再返工也没用"，只能补前提（`replan`）或放弃（`stop`）。
- `retry_exhausted_interrupt` —— "修不动了，要不要加预算"。既可以只加修复轮次（`retry_more`），
  也可以带着意见回规划层改计划（`revise_partial` / `replan_full`，会自动追加一轮规划预算），
  还可以 `stop`。
- `plan_budget_interrupt` —— "计划改不动了"，按现状执行（`execute`）、追加一轮规划预算（`replan`）
  或 `stop`。

> 后端这两种预算断点的载荷 `stage` 分别是 `gpt_refine`（沿用它所在节点的阶段名）和
> `human_approval`（另带 `requested_action` 字段）。插件按这两个特征把它们翻译成
> 上面的语义标签，工具摘要会写明是哪一种。

### `langgraph_collab_retry`

参数：`thread_id`，可选 `message`（追加说明）。用于上一轮调用中途结束、断在**非中断节点**
（如 `gpt_review`、`deepseek_execute`、`deepseek_fix`）的线程：从该节点重跑。
断在人工断点或预算断点上的线程不能用它——那需要 `approve` 做决策；已结束的线程返回 409。

`/retry` 与 `/approve` 共享执行互斥：线程正有请求在跑时返回 409（`code: thread_busy`）；
两个端点互相拒绝对方的场景（`/approve` 撞到非中断节点时提示改用 `/retry`，反之亦然）。

### `langgraph_collab_stop`

参数：`thread_id`，可选 `reason`（只写进状态供审计，不会发给任何模型）。

**控制面终止**，分两种情形：

| 情形 | 行为 |
| --- | --- |
| 停在挂起断点 | 写入 `force_stop` 并释放断点，**不恢复图执行**，不触发任何上游模型调用。响应 `status: stopped`、`released_from`、`model_calls: 0` |
| 请求正在执行（节点在跑） | 登记进程内停止请求，立即返回 `{force_stop: true, in_flight: true, stop_status: "requested", model_calls: 0}`；当前节点结束后由持有线程锁的一方把 `force_stop` 落盘，再按正常路由收尾 |

落盘失败时如实报 `persistence_failed`（错误摘要经 `/state` 返回，不永久保留）；`already_stopped: true`
表示幂等命中已停止的线程。

> **限制**：线程锁与在途停止请求都是**进程内状态**。后端要用单个 worker 运行（`--workers 1`），
> 重启会丢掉尚未落盘的停止请求；节点执行期间发出的停止不会中断该节点，只在节点边界生效。

### `langgraph_collab_state`

参数：`thread_id`。返回该线程当前的状态快照：

| 字段 | 含义 |
| --- | --- |
| `next` | 待执行节点；为空表示流程已结束（要开新任务得用 `submit`） |
| `running` | 是否还有请求正在驱动这张图。为 `true` 时 `next` 只是此刻的接缝，读不出结论 |
| `pending_approval` | 是否停在人工断点等决策 |
| `approval_stage` | 后端算出的阶段：`awaiting_human` / `approved` / `revision_requested` / `unknown` |
| `stop_status` | `idle` / `requested` / `stopped` / `persistence_failed`；在途停止为 `requested`，落盘成功为 `stopped`，落盘失败带 `stop_error` 摘要 |
| `values` | 计划、审核意见、规划与执行次数等原始状态 |

**只读**：不发任何模型调用，也不恢复图执行。当 `approve` 超时或连接中断时，先读它，
再决定要不要重试、终止或放着不管。

### `langgraph_collab_get_models`

无参数。返回三个角色当前使用的 provider、模型名、端点、`max_tokens`、`temperature`，
以及可选的 `reasoning_effort` / `disable_thinking` / `request_timeout`，和密钥是否就绪。

**它不会返回任何密钥内容**——连前缀或末几位都没有，只有环境变量名和"已就绪 / 未就绪"。
排障也不需要密钥本身。

### `langgraph_collab_set_model`

参数：`role`（`gemini` / `gpt` / `deepseek`），以及至少一个要改的字段：
`name`、`provider`（`google` / `openai` / `deepseek`）、`base_url`、`api_key_env`、
`temperature`（0~2）、`max_tokens`（正整数）、`reasoning_effort`（`low` / `medium` / `high`，传空串删掉该行回落 provider 默认）、
`disable_thinking`（布尔）、`request_timeout`（秒，大于 0 且不超过 3600）。

| 要点 | 说明 |
| --- | --- |
| 只传 `role` | 插件侧就拒绝，不发请求 |
| `base_url` / `api_key_env` 传空串 | 删掉该行，回落到角色默认值 |
| 生效方式 | 后端原子写回 `config.yaml` 并重建图，**后续 `/submit` 立即使用新配置**，无需重启 |
| 新密钥变量未设置 | 只降级这一个角色（调用时报"模型未配置"），其余角色不受影响 |
| `max_tokens < 4096` | 响应里带警告：推理模型的思考与正文共用额度，实测有思考吃掉 4093 tokens 导致正文为空的情况，建议 ≥ 8192 |
| `reasoning_effort` | 压缩思考量而不是关掉思考；响应正文为空时先试 `low`；传空串删掉该键，回落 provider 默认 |
| `disable_thinking` | 彻底关掉思考，只在迫不得已要走 `tool_choice` 的回退路径时才该开 |
| `request_timeout` | 该角色单次请求的超时秒数；过小会在长思考时把请求掐断 |

改动会落盘，所以是持久的；想还原就再用一次 `set_model` 把值改回去。

## 错误语义

HTTP 层失败不会抛出，而是返回 `ok: false` 加原文：

- 后端没启动 → 提示确认 `uvicorn server:app` 已运行；
- 404 → `thread_id` 不存在，先 `/submit`；
- 409 → 两种含义：该 `thread_id` 没有待恢复的断点（已结束），**或**它还停在断点上
  而你重复 `/submit` 了；**还有第三种**：该线程正有请求在跑（`code: thread_busy`），
  此时先读 `langgraph_collab_state` 看它停在哪，不要重复提交；
- 422 → 参数不合法（例如 `action` 不在枚举内）；
- 502 → 模型侧调用失败，`detail` 里是原始异常（如推理模型 token 用尽）。

## 配置

`cordis.patch.yml` 只暴露一个设置：

```yaml
- insert:
    - id: langgraph-collab
      name: '@local/langgraph-collab'
      config:
        endpoint: 'http://127.0.0.1:8000'
```

## 安装

本插件以本地 bundle 形式装入 profile（`dsh.bundle.patch` 指向自带的 `cordis.patch.yml`）：

```bash
# 在 DSH 会话里让 Agent 执行（target 填本仓库 dslg-plugin 目录的绝对路径）：
#   plugin_manager install_bundle  target = <你的克隆路径>\dslg-plugin
```

安装后 profile 的 `package.json` 会增加 `"@local/langgraph-collab": "link:<你的克隆路径>/dslg-plugin"`，
`node_modules/@local/langgraph-collab` 是指向本目录的 Junction。改动源码后无需重装，重启会话即可生效。

装好后在会话里直接让 Agent 调用 `langgraph_collab_submit` 即可。

## 自测

```bash
# 1) schema 合法性：用 DSH 自己的 assertSupportedJsonSchema 校验七个工具
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_schema_check.mjs"

# 2) 工具单元测试：替身 fetch，钉住 URL/方法/请求体/摘要/错误透传（58 项断言）
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_model_tools.mjs"

# 3) 断点文案测试：三类断点的 stage/字段组合，钉住标签与可选动作提示（18 项断言）
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_pending_labels.mjs"

# 3b) 有界短轮询测试：脚本化 /state 序列，钉住三次上限、每种提前退出与假报错核查（23 项断言）
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_bounded_poll.mjs"

# 3c) stop 状态标签与在途停止的如实上报（10 项断言）
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_stopped_status.mjs"

# 3d) 恢复路径、门禁回显与传输失败的如实上报（30 项断言）
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_recovery_and_truth.mjs"

# 3e) 审批/重规划的门禁回显（7 项断言）
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_gate_echo.mjs"

# 4) 端到端：需要后台起着 backend/_plugin_e2e_server.py（脚本化假模型）
$env:ENDPOINT="http://127.0.0.1:8031"
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_e2e.mjs"

# 5) 归因挂起的端到端：后端要以 E2E_SCENARIO=escalation 启动
$env:ENDPOINT="http://127.0.0.1:8043"
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_e2e_escalation.mjs"
```

`_e2e.mjs` 会真的调一次 `set_model` 再改回去；`_plugin_e2e_server.py` 启动时把
`config.yaml` 复制成 `_plugin_e2e_config.yaml` 并用 `WORKFLOW_CONFIG_PATH` 指过去，
所以仓库里的真实配置不会被 e2e 改动。

两个 e2e 脚本开头都会 `POST /__e2e/reset`。假模型的脚本队列是进程内一次性的，
不重置的话同一个后端进程只能跑一遍（第二遍会撞上已耗尽的队列，流程直接跑到 done）。
