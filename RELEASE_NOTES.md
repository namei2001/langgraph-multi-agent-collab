# 变更记录 / Release Notes

本文件按 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 组织，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

> 仓库目前还没有打过任何 tag。若要把当前状态作为首个发布，
> 建议版本号 `v1.0.0`（打 tag 命令见文末，需人工确认后再执行）。

## [Unreleased]

### 修复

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

- 新增 `dslg-plugin/_test_pending_labels.mjs`（16 项断言）：用替身 `fetch` 喂三类断点
  载荷（修复预算耗尽 / 规划预算耗尽 / 普通审批 / `human_escalation`），断言
  `describePending` 生成的摘要。这是第一次有脚本钉住断点文案——
  此前 `STAGE_LABELS` 与 `describePending` 无任何断言覆盖。
- `langgraph-collab/backend/test_recovery_paths.py` 23 → 28 例：规划预算断点的
  audit 写入、追加而非覆盖、无 comment 时不写键、**穿过后一轮归因清空仍保留**，
  以及 `retry_more` 的 audit 留痕。
- 后端全量：**350 passed**。
- 插件侧：`_schema_check.mjs` 全部通过（含 `approve.action` 枚举与后端
  `ApproveRequest` 的 `Literal` 双向一致断言）、`_test_model_tools.mjs` 32/32、
  `_test_pending_labels.mjs` 16/16。

### 文档

- `dslg-plugin/README.md`：审批动作表补 `execute`（7 → 8 行），`replan` 的适用阶段
  扩到三种断点；原「两种挂起」扩写成三种挂起的语义对照；补充说明后端两种预算断点的
  载荷 `stage` 分别是 `gpt_refine` 与 `human_approval`（另带 `requested_action`）；
  自测命令补第 3 条。
- `langgraph-collab/backend/README.md`：测试总数 345 → 350、
  `test_recovery_paths.py`（23 → 28）；「失败归因分流」新增一段说明两个预算断点
  写 `human_comment_audit` 的口径必须一致、三个戳记分别是什么、只增不改且不参与路由。
- `README.md`：测试计数同步为 350、`test_recovery_paths.py` 23 → 28、
  目录树补 `_test_pending_labels.mjs`、插件校验命令块补该脚本。

### 兼容性与运维注意

- **接口零变更**：没有改任何 HTTP 端点、请求/响应字段、审批动作枚举（`execute` 是
  上一个提交加的）或配置键，因此插件与后端的旧调用方式不受影响。
- **后端需重启生效**：`graph.py` 的改动只有在进程重启后才加载。运行中的实例
  仍是旧代码，重启方式：
  ```powershell
  Stop-ScheduledTask  -TaskName LangGraphCollabBackend
  Start-ScheduledTask -TaskName LangGraphCollabBackend
  ```
  或直接手动跑 `langgraph-collab/backend/start.py 8000`。
- **插件需重载会话生效**：`index.js` 改动要重启 DSH 会话才会重新注册工具。
- **stage 别名是显式耦合**：插件的语义标签依赖后端「修复预算耗尽复用 `gpt_refine`
  阶段名」这一现状。若将来后端改成发原生 `stage="retry_exhausted_interrupt"`，
  `_test_pending_labels.mjs` 会先红，届时删掉 `INTERRUPT_STAGE_ALIASES` 即可。
  这是刻意的失败提示，不要让它悄悄过期。
- **`human_comment_audit` 只增不改，且没有长度上限**：它按断点次数累加，并随 state
  一起进 checkpoint。当前所有实测样本都在几百字符内，但长会话理论上会单调增长。
  若将来需要收敛，应在写入处统一套 `_clip()`，不要改成覆盖语义
  （覆盖就失去「事后可完整追溯」这个目的）。

### 首个发布将包含的历史提交

仓库尚无 tag。若发布 `v1.0.0`，除本次变更外还会包含：

- `c69fdd3` 修复人工审批被静默旁路与预算耗尽后无法继续规划
  （`plan_origin` 的 `user_revise` 保护、规划预算耗尽改走人工决策、
  `retry_exhausted_interrupt` 支持 `revise_partial` / `replan_full`、插件补 `execute`）
- `cd6a6e8` 修正验收文件硬校验的路径比对与产物切分误判
  （`_acceptance_gate` 路径归一化、代码行不被误认成文件名标签、`# path:` 参与切块）
- `6ffc4fe` 首次提交：多模型 LangGraph 协作链路 + DSH 插件

### 建议的打 tag 命令（未执行，待确认）

```powershell
cd D:\DSH-LG
git tag -a v1.0.0 -m "v1.0.0: 多模型协作链路 + DSH 插件首次发布"
git push origin v1.0.0
```
