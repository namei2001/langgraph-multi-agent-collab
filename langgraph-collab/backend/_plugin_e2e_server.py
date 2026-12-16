"""用脚本化假模型起一个真实 HTTP 服务，供插件端到端验证使用。

真实模型需要三把外部密钥，插件验证关心的是"HTTP 契约 + 工具行为"，
所以这里把 ``app.state.model_factory`` 换成 ``fakes.FakeModels``，
再照常走 server.lifespan（真实 sqlite checkpointer、真实图编译）。
"""

from __future__ import annotations

import os
import shutil
import sys

import uvicorn
from fastapi import Request

import server
from fakes import FakeModels
from schemas import (
    ExecutionReport,
    FixReport,
    Issue,
    Patch,
    Plan,
    PlanStep,
    Review,
    RevisedPlan,
)


def _plan(version: int, note: str = "") -> Plan:
    return Plan(
        version=version,
        goal="把 CSV 清洗脚本改成可复用模块",
        approach="抽出纯函数 + 参数化输入输出",
        steps=[
            PlanStep(step_id="s1", step="抽函数", detail="把读/洗/写拆成三个函数"),
            PlanStep(step_id="s2", step="补参数", detail="输入输出路径参数化"),
        ],
        acceptance=["空文件不崩", "输出列稳定"],
        risks=["编码不一致"],
        revision_notes=note,
    )


def build_models(_cfg) -> tuple:
    """按 schema 分队列脚本化三个角色，覆盖审批 → 执行 → 修复 → 收敛。

    首轮执行故意带报错，且首轮复核给出非空补丁，这样流程会真的走一遍
    ``gpt_refine → deepseek_fix → gpt_refine``；第二轮补丁为空、报错已清，
    才由双条件兜底判定 done。若首轮就"干净"，修复回环根本不会发生，
    e2e 也就验证不到那段路径。
    """

    gemini_defaults = {Plan: _plan(2, "人工要求拆分得更细")}
    gpt = {
        RevisedPlan: [
            RevisedPlan(
                feedback="有报错，按补丁修",
                patches=[Patch(target="clean_csv", action="补 try/except 并记录日志")],
                acceptance=["空文件不崩", "输出列稳定"],
            ),
        ],
    }
    gpt_defaults = {
        Review: Review(
            approved=False,
            revision_scope="partial",
            issues=[
                Issue(
                    severity="major",
                    scope="step",
                    target_step_id="s2",
                    problem="缺少失败处理",
                    suggestion="补 try/except 并记录日志",
                )
            ],
            summary="方向可行，步骤需细化",
        ),
        # 第二轮复核：补丁为空 + 报错已清 → 双条件兜底判定收敛
        RevisedPlan: RevisedPlan(
            feedback="收敛",
            patches=[],
            acceptance=["空文件不崩", "输出列稳定"],
        ),
    }
    deepseek_defaults = {
        ExecutionReport: ExecutionReport(
            artifact="def clean_csv(src, dst):\n    return None\n",
            logs="EXEC_LOG_LINE",
            errors="首轮执行缺 try/except，空文件会抛异常",
        ),
        FixReport: FixReport(
            final_artifact="def clean_csv(src, dst):\n    # v2\n    return None\n",
            changelog="补 try/except",
            remaining_errors="",
            verification_passed=True,
        ),
    }
    models = FakeModels(
        gemini=None,
        gpt=gpt,
        deepseek=None,
        gemini_defaults=gemini_defaults,
        gpt_defaults=gpt_defaults,
        deepseek_defaults=deepseek_defaults,
    )
    return models.as_tuple()


def build_escalation_models(_cfg) -> tuple:
    """AMBIGUOUS_INPUT 场景：复核判定缺关键前提 → 挂起 → 人工 replan 后收敛。

    这是归因分流里唯一会打断人的分支，插件必须能正确展示它并接受 ``replan``。
    首轮复核给出 AMBIGUOUS_INPUT；人工 replan 后新方案（v2）执行干净、复核通过。
    """

    gemini_defaults = {Plan: _plan(2, "补齐接口字段定义后重做")}
    gpt = {
        RevisedPlan: [
            RevisedPlan(
                feedback="缺少目标接口的字段定义，无法判断清洗后的列是否完整",
                patches=[],
                acceptance=["空文件不崩", "输出列稳定"],
                status="FAIL",
                route_to="HUMAN",
                error_type="AMBIGUOUS_INPUT",
                reason="需求没有给出输出列的字段定义",
                actionable_feedback="补充输出列字段定义后重新规划",
            ),
        ],
    }
    gpt_defaults = {
        Review: Review(approved=True, revision_scope="none", issues=[], summary="方向可行"),
        RevisedPlan: RevisedPlan(
            feedback="收敛",
            patches=[],
            acceptance=["空文件不崩", "输出列稳定"],
            status="PASS",
            route_to="NONE",
            error_type="NONE",
            reason="全部验收通过",
        ),
    }
    deepseek_defaults = {
        ExecutionReport: ExecutionReport(
            artifact="def clean_csv(src, dst, columns):\n    # v2\n    return None\n",
            logs="EXEC_LOG_LINE",
            errors="",
        ),
    }
    models = FakeModels(
        gemini=None,
        gpt=gpt,
        deepseek=None,
        gemini_defaults=gemini_defaults,
        gpt_defaults=gpt_defaults,
        deepseek_defaults=deepseek_defaults,
    )
    return models.as_tuple()


SCENARIOS = {"loop": build_models, "escalation": build_escalation_models}
SCENARIO = os.getenv("E2E_SCENARIO", "loop")


def model_factory(cfg) -> tuple:
    """每次都返回全新的脚本队列。

    假模型的脚本响应是"一次性的"：同一个进程里跑第二遍 e2e，队列已经被第一遍
    消费完，场景脚本就走不到预期分支。所以每次取模型都重建一份，配合下面的
    ``/__e2e/reset`` 让脚本可以反复执行。
    """
    return SCENARIOS[SCENARIO](cfg)


server.app.state.model_factory = model_factory


@server.app.post("/__e2e/reset")
async def _e2e_reset(request: Request):
    """仅测试进程暴露：重建一套全新假模型，让 e2e 脚本可重复运行。"""
    server._remount_graph(request)
    server._reset_thread_state()
    return {"status": "reset", "scenario": SCENARIO}

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    os.environ.setdefault("SQLITE_PATH", os.path.join(os.path.dirname(__file__), "_plugin_e2e.db"))
    # 插件验证会调 PATCH /config/models，那是真的写 config.yaml。
    # 为了不把仓库里的配置文件改成 e2e 的试验场，这里先复制一份到旁路文件，
    # 用 WORKFLOW_CONFIG_PATH 把读写都指过去（config_store 两个方向都认这个变量）。
    if not os.getenv("WORKFLOW_CONFIG_PATH"):
        here = os.path.dirname(os.path.abspath(__file__))
        sandbox_config = os.path.join(here, "_plugin_e2e_config.yaml")
        shutil.copyfile(os.path.join(here, "config.yaml"), sandbox_config)
        os.environ["WORKFLOW_CONFIG_PATH"] = sandbox_config
    uvicorn.run(server.app, host="127.0.0.1", port=port, log_level="warning")
    sys.exit(0)
