# 变更记录 / Release Notes

本文件按 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 组织，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

> 仓库目前还没有打过任何 tag。若要把当前状态作为首个发布，
> 建议版本号 `v1.1.0`（打 tag 命令见文末，需人工确认后再执行）。

## [Unreleased]

（暂无。）

## [1.1.0] - 2026-12-09

本轮把「产物落盘」与「修复回路失控」两件事收口：落盘支持按包层级落，
预检多了一条跨错误码的全局防空转判据，人工门禁支持条目级撤销，
审批断点的 `stop` 不再被静默改写成局部返工。

### 新增

**P0 · 产物落盘支持 `package_tree` 模式与路径安全校验**

此前 `plan_files()` 把所有产物压平成一层文件名（`"pkg/sub/mod.py"` →
`pkg_sub_mod.py`），落盘后只剩扁平模块，`import pkg.sub.mod` 与
`pytest` 的包收集都走不通，只能靠扁平合成加载器绕路。现在多一种落盘模式：

- `langgraph-collab/backend/artifact_files.py`：新增 `LAYOUT_FLAT = "flat"` /
  `LAYOUT_PACKAGE_TREE = "package_tree"` / `LAYOUTS` / `normalize_layout()`，
  `plan_files(text, *, allow_non_python=False, layout=LAYOUT_FLAT)` 多一个 `layout`。
  `package_tree` 下按声明相对路径逐级建目录、保留子包层级与各层 `__init__.py`；
  `flat` 保持原有压平行为，二者都不改 `### path:` 标注与文件切分口径。
- `safe_relative_path()`：拒绝绝对路径、盘符、UNC、`..` 上跳与空段，
  非 `package_tree` 模式下遇 `/` 直接报 `ArtifactError`（不再静默压平）。
- 子目录同名隔离：`_claim()` 按「保留父目录 + 末段加 `_dupN`」分配文件名，
  不同子包下的同名文件（如两个 `test_x.py`）不再互相覆盖。
- `_add_package_inits()`：只给「直接含 `.py` 的目录」补空 `__init__.py`，
  且不覆盖模型自己写的那份（模型写的可能带 `__all__`）。
- `langgraph-collab/backend/sandbox.py`：`Sandbox.__init__(..., layout=LAYOUT_FLAT)`
  构造期归一化，`_materialize()` 对每个文件先过 `safe_relative_path()` 再用
  `workdir.resolve()` 做工作区边界断言，最后逐级 `mkdir(parents=True)`。
- `config.yaml` 的 `sandbox:` 段新增 `layout: "flat"`（默认不开包层级，与旧行为一致）。
- `preflight.run_preflight(..., layout=...)`：`flat_package` 判据只在 `flat` 生效；
  `missing_module` 在 `package_tree` 下把父目录名也算作可用模块。

**P1 · 结构预检的跨错误码全局防空转兜底**

按错误码计数（`preflight_stall_limit`）只能数「同一个码连了几轮」，而实测中最常见的
空转恰恰是换着码转：`flat_package` → `missing_module` → `flat_package`，每轮都换码，
按码计数永远够不到阈值。新增一条不看码、只看有没有收敛迹象的判据：

- 状态字段：`preflight_fail_streak`、`last_preflight_codes`、`last_artifact_files`
  （`langgraph-collab/backend/graph.py`，三者都参与 checkpoint）。
- `_preflight_global_stall()`（`graph.py`）：触发条件为三条同时成立——
  连续阻断轮数 `>= preflight_global_stall_limit`、错误码集合未真子集缩小
  （`not (curr_codes < prev_codes)`）、产出文件集合未变化（`curr_files == prev_files`）。
  逐轮与上一轮比对，不是与首轮死板对比；本轮通过或非阻断时 `streak` 归零并清空快照。
- `_global_stall_feedback()`：早退时在中断原因里回显触发依据（连续轮数、当前错误码集合、
  未变化的文件集合、建议的人工修改方向），并保留既有 `active_gates`。
- `config.yaml` 的 `workflow:` 段新增 `preflight_global_stall_limit: 3`，
  并随 `/config/models` 的 `workflow` 段暴露（`0` 表示关闭该兜底，按码计数仍然生效）。
- 统计产出文件集合时只看规范化相对路径，排除 `.pytest_cache` / `__pycache__`
  与临时探针残件；`no_python` / `ok` 这类非阻断状态不计入失败轮次。

**P3 · `active_gates` 条目级撤销、稳定键匹配与未命中回显**

此前门禁只能整体新增（并入现有文本），人工要把某条约束撤掉只能整段重写，
写错一条就静默失效。现在支持条目级操作：

- `graph.py` 新增门禁条目解析与多级匹配：显式稳定键（`[gate:<id>]`，也接受裸 `gate:<id>`）
  精确匹配 → 归一化文本匹配（NFKC 归一全角/半角、去列表前缀、去常见引导词、
  去 `，。；、` 与多余空白）→ 唯一子串回退（仅单条命中时生效，命中多条按歧义丢弃）。
- `apply_gate_changes()` 支持 `gate_action="add"|"remove"|"clear"` + `new_gates` /
  `remove_gates` / `confirm_clear`。`add` 仍只合并保留；`remove` 只删点名条目，
  未点名的一律保留；`clear` 必须 `confirm_clear=True` 才清空，否则保留现状并回显提示。
- 未命中不假装成功：返回 `removed_gates` / `unmatched_gates` / `remaining_gates` /
  `gate_miss` 与可读 `gate_feedback`，明确列出没命中的目标与当前生效门禁。
- 接线顺序：`human_approval_node` 先走门禁状态步进，再处理 `raw_action == "stop"`
  短路或常规 `approve` / `revise_partial` / `replan_full` 路由，因此
  「`stop` + 撤销某条门禁」会先更新门禁并回显，再停机。
- `server.py`：`ApproveRequest` 增 `gate_action` / `new_gates` / `remove_gates` /
  `confirm_clear`；`_gate_echo()` 只在「这一轮真碰过门禁」时把门禁结果透出到
  `pending_approval` 与 `done` 响应体，纯文本动作不夹带噪声。
- `dslg-plugin/index.js`：`langgraph_collab_approve` 工具 schema 增上述四字段，
  `describeGates()` 把 `gate_feedback` / 未命中告警拼进摘要。

**模型用量回传与进程生命周期留痕（历史未提交变更，随本轮一并入库）**

- `langgraph-collab/backend/usage_reporter.py`（新）：把 LangGraph 侧真实发生的
  模型调用用量回传给 `@dsh-api-usage-tracker`。走独立后台发送线程 + 本地 outbox
  （临时文件写入 → flush → fsync → `os.replace` 落定），成功才删除；进程崩溃重启后
  残留文件重新投递，同一 `call_id` 幂等；4xx 进 `outbox/dead/` 不堵后续记录，
  5xx/超时按指数退避，401 先重读共享密钥文件再判配置故障。
- `structured.py`：`invoke_structured()` 统一结构化调用出口，并接上用量回传
  （`_new_call_id` / `_now_ms` / `_report_usage`）与 `_repair_prompt()` 自修复重试。
- `start.py`：`_write_lifecycle()` / `_write_pid_file()` / `_remove_pid_file()`
  记录启动/退出事件与 pid，便于 watchdog 与人工排查。
- `schemas.py`：`ReviewReport.blockers` / `has_blocker` —— 阻塞级问题的单一事实源，
  供 `route_after_review` 与审计输出共用，不再各处重写 `severity == "blocker"`。
- `service/`：新增计划任务 watchdog 托管（`setup-watchdog.cmd|ps1`、
  `remove-watchdog.cmd|ps1`、`watchdog-backend.ps1`、`run-hidden.vbs`、`task-xml/`）。

### 修复

**`human_approval` 断点收到 `action="stop"` 被静默改写成 `revise_partial`**

`_normalize_action()` 的合法集合只有 `approve` / `revise_partial` / `replan_full`，
`stop` 落进兜底分支被改写成局部返工：计划版本号被推进、门禁被带着重排，
用户以为停了，实际是又跑了一轮。

- `human_approval_node` 在 `_normalize_action()` **之前**显式识别 `action == "stop"`，
  返回 `force_stop=True` 与停止回显，不改计划版本、不返工、保留 `active_gates`。
- 与之配套：`/stop` 控制面端点仍是纯状态写入，不额外触发模型调用。

**预检把 `__future__` 等标准库误判为缺失模块**

`preflight._KNOWN_EXTERNAL` 白名单漏了 `__future__`，产物里任何
`from __future__ import annotations` 都会被报成「规划出的文件里没有对应模块」。

- 补齐 `__future__` 等常用标准库名，避免把合法导入判成结构缺陷。

**P1 · DSH 插件把「修复预算耗尽」断点显示成普通优化阶段，并藏掉了可用动作**

后端 `retry_exhausted_interrupt_node` 发的 `interrupt({...})` 沿用所在节点的阶段名
（`stage="gpt_refine"`），并不发 `stage="retry_exhausted_interrupt"`。插件原先按
`STAGE_LABELS[stage]` 直接取名，于是该键永远不命中，标签回退成裸 `gpt_refine`，
落进普通进度阶段的分支，只提示「`retry_more` 或 `stop`」。

后果不是措辞问题：后端这个断点实际支持 `revise_partial` / `replan_full` / `replan`
（带意见回规划层，并自动追加一轮规划预算），但插件文案把这几个通路全藏起来了，
用户只能看到「硬修到底」或「放弃」。

- 新增 `INTERRUPT_STAGE_ALIASES = { gpt_refine: 'retry_exhausted_interrupt' }`，
  `describePending` 先把载荷里的 `stage` 归一到语义键，再取标签与分支
  （`dslg-plugin/index.js`）。
- 只在该函数内生效，因此不影响 progress 流里正常的 `gpt_refine` 事件——
  普通 `gpt_refine` 不会出现在 `pending_approval` 载荷里。
- 该分支文案补齐：修复上限次数、最新报错、待修补丁数，并完整列出
  `retry_more` / `revise_partial` / `replan_full`（注明 `replan` 是别名）/ `stop`，
  另加一句说明前两者会自动追加一轮规划预算。
- `langgraph_collab_approve` 的工具描述里「fix attempts exhausted」那句同步改成三条路。

**P2 · 规划预算断点丢失人工约束（审计留痕不对称）**

`plan_budget_interrupt` 处理追加预算时只写 `human_comment`，没写
`human_comment_audit`。而 `human_comment` 会在下一次归因修订清空前被覆盖，
于是人工在规划预算断点写下的约束传不到下一版计划，事后也追溯不出来。

- `make_plan_budget_interrupt_node` 的追加预算分支在写 `human_comment` 的同时
  追加一条 `[规划预算耗尽断点] <comment>` 流水（`langgraph-collab/backend/graph.py`）。
- 顺带修同一类不对称：`retry_exhausted_interrupt_node` 的 `retry_more` 分支原来
  也只有 `human_comment`，补写 `[修复预算耗尽断点·追加轮次] <comment>`。
- 核查确认 `gemini_plan` 的归因清理只清 `human_action` / `human_approved` /
  `human_comment`，本来就不碰 `human_comment_audit`，因此流水能穿过后续清空。

### 测试

- `langgraph-collab/backend/test_artifact_layout.py`（新，50 例）：模式归一、
  `flat` 压平 vs `package_tree` 保层级、子目录同名文件隔离、`safe_relative_path`
  九种穿越/绝对路径拒绝、预检分模式分流、三种真实沙箱落盘执行、`build_sandbox` 读 `layout`。
- `langgraph-collab/backend/test_preflight.py`（33 例）+ `test_preflight_global_stall.py`（新，20 例）：
  覆盖码间摆动 + 文件不变触发早退、真子集缩小不触发、同码但文件变化不触发、
  中间穿插一轮通过后重新计数、`no_python`/`ok` 不计数、早退时 `active_gates` 保留
  且文件集合比对不受缓存干扰。
- `test_approval_stop.py`（新，13 例）：`human_approval` 断点 `stop` 置 `force_stop=True`、
  不改计划版本、不返工、保留门禁。
- `test_gate_entry_ops.py`（新，38 例）：稳定键解析与精准移除、措辞微调后归一化匹配、
  未命中强回显、未确认 `clear` 不误删、`add`/`remove`/`clear` 节点级行为、
  `stop` + `remove` 先更新门禁再停机。
- 插件侧：`_test_bounded_poll.mjs` 17 项（有界短轮询）、`_test_gate_echo.mjs` 7 项
  （门禁回显拼接）、`_test_stopped_status.mjs` 10 项（停止态渲染）、
  `_test_pending_labels.mjs` 16 项、`_test_model_tools.mjs` 33 项。
- 后端全量：**694 passed**（本轮起点 350）。
- 包层级真实联调：用 A 侧 `i2v-orchestrator` 的 18 个 `.py` 包结构做隔离副本落盘，
  `import` 与 `pytest` 收集运行均通过（沙箱内 **57 passed**，与其基线一致），
  不依赖任何扁平合成加载器。

### 文档

- `langgraph-collab/backend/README.md`：补 `layout` 配置、包层级落盘口径、
  `preflight_global_stall_limit`、门禁条目级操作与 `gate_action` 语义、测试计数。
- `dslg-plugin/README.md` / `USAGE.md`：`langgraph_collab_approve` 增
  `gate_action` / `new_gates` / `remove_gates` / `confirm_clear` 说明，
  审批动作表与断点语义对照同步（`execute` 行、三种挂起、`replan` 适用阶段）。
- `langgraph-collab/backend/service/README.md`：watchdog 托管、日志代码页差异、
  pid/生命周期留痕的排查入口。

### 兼容性与运维注意

- **接口只增不改**：`/approve` 新增四个可选字段，缺省时行为与旧版完全一致
  （`gate_action` 默认 `add`，即只合并保留）；`/openapi.json` 与 `/config/models`
  各多出若干字段，旧调用方不受影响。
- **默认落盘模式仍是 `flat`**：要启用包层级落盘需显式把 `sandbox.layout`
  设为 `"package_tree"`。改动只影响新任务，不回溯已落盘产物。
- **后端需重启生效**：`graph.py` / `server.py` / `config.yaml` 的改动只有在进程
  重启后才加载。运行中的实例仍是旧代码，重启方式：
  ```powershell
  Stop-ScheduledTask  -TaskName LangGraphCollabBackend
  Start-ScheduledTask -TaskName LangGraphCollabBackend
  ```
  或直接手动跑 `langgraph-collab/backend/start.py 8000`。
- **插件需重载会话生效**：`index.js` 改动要重启 DSH 会话才会重新注册工具，
  否则工具 schema 里看不到 `gate_action` 等新字段。
- **`preflight_global_stall_limit: 3` 的取舍**：留出两轮「补 `__init__.py`、
  改 import 路径」的调整余地，第三轮仍无收敛迹象就交人工。设 `0` 关闭该兜底，
  此时只剩按错误码计数（`preflight_stall_limit`）。
- **stage 别名是显式耦合**：插件的语义标签依赖后端「修复预算耗尽复用 `gpt_refine`
  阶段名」这一现状。若将来后端改成发原生 `stage="retry_exhausted_interrupt"`，
  `_test_pending_labels.mjs` 会先红，届时删掉 `INTERRUPT_STAGE_ALIASES` 即可。
  这是刻意的失败提示，不要让它悄悄过期。
- **`human_comment_audit` 只增不改，且没有长度上限**：它按断点次数累加，并随 state
  一起进 checkpoint。当前所有实测样本都在几百字符内，但长会话理论上会单调增长。
  若将来需要收敛，应在写入处统一套 `_clip()`，不要改成覆盖语义
  （覆盖就失去「事后可完整追溯」这个目的）。
- **`_schema_check.mjs` 需要在 DSH 运行时内执行**：它 `import` 的是 app.asar 归档里的
  `dsh-tools`，用独立 Node 直接跑会 `ERR_MODULE_NOT_FOUND`（与本轮改动无关）。

### 本轮一并入库的历史未提交变更

仓库此前有一个跨多日的未提交工作区，随本轮统一入库，便于远端历史与代码对齐：

- `6ffc4fe` 首次提交：多模型 LangGraph 协作链路 + DSH 插件
- `cd6a6e8` 修正验收文件硬校验的路径比对与产物切分误判
- `c69fdd3` 修复人工审批被静默旁路与预算耗尽后无法继续规划
- `15212e2` / `2947841` / `19a3fc9` 等文档与双语门面重构

### 建议的打 tag 命令（未执行，待确认）

```powershell
cd <repo-dir>
git tag -a v1.1.0 -m "v1.1.0: 包层级落盘、预检全局防空转、门禁条目级撤销、审批 stop 修复"
git push origin v1.1.0
```
