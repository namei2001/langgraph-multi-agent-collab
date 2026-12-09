"""多模型协作链路的数据契约（Pydantic 模型）。

字段口径与设计意图：

- ``FixReport.remaining_errors`` 为空字符串表示"修复后无残余报错"；
  ``verification_passed`` 默认 ``True`` 表示"未构造 fix 时视为通过校验"，
  避免尚未进入修复阶段的流程被误判为未达标。
- ``FixReport.verification_logs`` 存修复后**复跑**的原始输出（沙箱产生）。
  与 ``ExecutionReport.logs`` 分开是刻意为之：后者是执行期原始日志，
  修复回写时不允许被覆盖，否则"初始执行到底跑出了什么"这条线索就断了。
- 启用沙箱后，``remaining_errors`` 与 ``verification_passed`` 由真实
  pytest 结果覆盖，不再采信模型的自我声称；未启用沙箱时仍是模型自评。
- ``ExecutionReport.logs`` 保持执行期原始日志口径。``deepseek_fix`` 回写
  ``execution`` 时只同步 ``artifact`` 与 ``errors``，不把修复变更说明拼进 ``logs``。
"""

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
    revision_notes: str = Field(
        default="", description="局部修订说明：保留了哪些部分、调整了哪些步骤"
    )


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

    @property
    def blockers(self) -> list[Issue]:
        """所有 ``severity == "blocker"`` 的问题。

        只读派生，不参与序列化，也不改变任何既有字段的口径：它存在的目的是
        让"哪些问题是真的阻塞"有一个**单一事实源**，供图内裁决（``route_after_review``）
        与审计输出共用，避免每个消费方各自写一遍 ``i.severity == "blocker"``。
        """
        return [issue for issue in self.issues if issue.severity == "blocker"]

    @property
    def has_blocker(self) -> bool:
        """是否存在阻塞级问题。"""
        return bool(self.blockers)


class ExecutionReport(BaseModel):
    artifact: str = Field(description="执行结果/产物")
    logs: str = Field(description="执行期原始日志或测试输出（保持执行期口径，不掺入修复记录）")
    errors: str = Field(description="当前对齐的报错信息（无则为空字符串）")


class Patch(BaseModel):
    target: str = Field(description="需要修正的目标（文件/模块/段落）")
    action: str = Field(description="修正动作")


class RevisedPlan(BaseModel):
    """执行后复核结论：既给"要不要继续修"，也给"该修谁"。

    补充的归因字段（status / route_to / error_type / reason / actionable_feedback）
    用来把"执行层做错了"与"方案本身有问题"分开。没有它们时上游只能靠补丁数量
    或有没有报错来猜，一旦方案前提不成立，执行层会在同样的错误上空转。
    五个字段都带默认值，因此旧调用方（只填 feedback / patches / acceptance）
    的行为保持不变。
    """

    feedback: str = Field(description="对执行反馈与修复状态的分析")
    patches: list[Patch] = Field(description="补丁计划；仅在无报错且已达标时可为空列表 []")
    acceptance: list[str] = Field(description="修正后的验收标准")
    status: Literal["PASS", "FAIL"] = Field(
        default="PASS",
        description="复核结论：PASS=当前产物达标可收尾；FAIL=仍需下一轮处理",
    )
    route_to: Literal["NONE", "DEEPSEEK", "GEMINI", "HUMAN"] = Field(
        default="NONE",
        description=(
            "下一轮交给谁：NONE=结束；DEEPSEEK=执行层返工；"
            "GEMINI=方案有缺陷需重规划；HUMAN=输入信息不足需人工补充"
        ),
    )
    error_type: Literal["NONE", "EXECUTION_ERROR", "PLAN_DEFECT", "AMBIGUOUS_INPUT"] = Field(
        default="NONE",
        description=(
            "问题归因：EXECUTION_ERROR=执行与方案不一致（漏做/做错/格式或沙箱偏差）；"
            "PLAN_DEFECT=执行符合方案但目标仍达不成（前提不成立/漏分支/路径不可行）；"
            "AMBIGUOUS_INPUT=原始输入缺关键前提"
        ),
    )
    reason: str = Field(default="", description="核心问题的一句话归因（1-2 句）")
    actionable_feedback: str = Field(
        default="", description="给下一个节点的具体修改指令（可直接照做的那种）"
    )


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
    verification_logs: str = Field(
        default="",
        description="修复后复跑的原始输出（沙箱产生）；未启用沙箱时为空字符串",
    )
