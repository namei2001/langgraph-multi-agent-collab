# 设计指南归档

这里放的是本项目在**实现之前/实现过程中**写的设计文档。它们是过程记录，
不是使用手册——上手请先看仓库根目录的 [`README.md`](../../README.md) 与各子目录的 README。

## 文件与版本关系

六份文档按时间顺序迭代，标题都叫「多模型协作链路：LangGraph Supervisor + DSH 插件接入实现指南」：

| 文件 | 行数 | 写作时间 | 说明 |
| --- | --- | --- | --- |
| [`langgraph-multi-model-collaboration-guide.md`](langgraph-multi-model-collaboration-guide.md) | 1441 | 11-26 11:34 | 最早一版。只有纯 Python 实现，模型与提示词还写在代码里 |
| [`langgraph_supervisor_dsh.md`](langgraph_supervisor_dsh.md) | 1711 | 11-26 14:37 | 引入 `config.yaml` 解耦模型/提示词配置 |
| [`langgraph_supervisor_dsh-1.md`](langgraph_supervisor_dsh-1.md) | 1751 | 11-26 14:46 | 在上一版基础上补充端点与 SSE 细节 |
| [`langgraph_supervisor_dsh-2.md`](langgraph_supervisor_dsh-2.md) | 1849 | 11-26 15:11 | 篇幅最大的一版，含完整骨架文件清单 |
| [`langgraph_supervisor_dsh-3.md`](langgraph_supervisor_dsh-3.md) | 1157 | 11-26 15:17 | 精简重写，删掉冗余示例 |
| [`langgraph_supervisor_dsh-4.md`](langgraph_supervisor_dsh-4.md) | 862 | 11-26 15:23 | **最终版**，多出「字段统一性检查结论」章节与「最终版 `schemas.py` 与 `graph.py` 实现」 |

**推荐只读 `-4`。** 前面几版保留下来是为了看清设计是怎么一步步收敛的，
其中不少代码基于对框架行为的假设，实测后被修正（16 条差异清单见
[`docs/architecture-and-lessons.md`](../architecture-and-lessons.md) 第 4 节的
「LangGraph runtime constraints」）。

## 与当前实现的差距

这些指南描述的是**当时的计划**，当前代码已经超出它们很多：

- 归因分流（`route_to` / `error_type`）、人工挂起 `human_escalation`、全局轮次闸门
  `max_total_rounds` —— 指南里没有。
- 结构化输出改为「提示词约束 + 正文解析 + Pydantic 校验」（`backend/structured.py`），
  不再用 `with_structured_output`。
- 沙箱执行器（`backend/sandbox.py`）、产物还原（`backend/artifact_files.py`）、
  需求摘要与验收硬校验 —— 指南里没有。
- 模型配置接口 `GET/PATCH /config/models` 与对应的两个插件工具 —— 指南里没有。

以代码与 `langgraph-collab/backend/README.md` 为准。
