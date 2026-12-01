// 插件端到端验证（归因挂起分支）：AMBIGUOUS_INPUT → 人工挂起 → replan → 收敛。
//
// 需要先起一个"复核判 PLAN/输入缺陷"的假模型后端：
//   cd backend
//   $env:E2E_SCENARIO="escalation"; $env:PORT="8042"; .\.venv\Scripts\python.exe _plugin_e2e_server.py
// 再跑本脚本：
//   cd dslg-plugin
//   $env:ELECTRON_RUN_AS_NODE="1"; $env:ENDPOINT="http://127.0.0.1:8042"; & $env:DSH_NODE_EXECUTABLE "_e2e_escalation.mjs"
//
// 这条路径是归因分流里唯一会打断人的分支：执行没问题，但输入缺关键前提，
// 继续返工执行层只会反复失败，必须把决策权交回人工。插件要能把它讲清楚，
// 并让 agent 用 replan 继续。
import { apply } from './index.js'

const ENDPOINT = process.env.ENDPOINT ?? 'http://127.0.0.1:8042'

// 后端 checkpointer 持久化 thread：固定 id 会撞上一轮留下的断点预算。
const RUN = process.env.RUN_ID ?? new Date().toISOString().replace(/[-:.TZ]/g, '').slice(0, 14)
const T1 = `escalation-1-${RUN}`

const registered = new Map()
apply(
  {
    tools: {
      register(def) {
        registered.set(def.name, def)
        return () => registered.delete(def.name)
      },
    },
  },
  { endpoint: ENDPOINT },
)

const results = []
const check = (name, ok, detail) => {
  results.push({ name, ok, detail })
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${detail ? `  — ${detail}` : ''}`)
}

const submit = registered.get('langgraph_collab_submit')
const approve = registered.get('langgraph_collab_approve')

// 假模型的脚本队列是进程内的、一次性的：重跑脚本前先让后端换一套新场景，
// 否则第二遍会撞上已耗尽的队列（表现为流程直接跑到 done）。
const reset = await fetch(`${ENDPOINT}/__e2e/reset`, { method: 'POST' })
check('scenario reset', reset.ok, String(reset.status))

// --- 1. 归因挂起的工具参数必须包含 replan/retry ----------------------------
const actionEnum = approve.parameters.properties.action.enum
check(
  'approve exposes escalation actions',
  actionEnum.includes('replan') && actionEnum.includes('retry'),
  actionEnum.join(','),
)
check(
  'approve accepts plan_mode',
  JSON.stringify(approve.parameters.properties.plan_mode?.enum) === '["partial","full"]',
  JSON.stringify(approve.parameters.properties.plan_mode?.enum),
)

// --- 2. submit → 审批（首轮仍需人工放行才执行）----------------------------
const r1 = await submit.execute({ thread_id: T1, message: '把 CSV 清洗脚本改成可复用模块' }, {})
check('submit pending approval', r1.ok === true && r1.status === 'pending_approval', r1.status)
check('first stop is human_approval', r1.data?.payload?.stage === 'human_approval', r1.data?.payload?.stage)

// --- 3. 放行后复核判定「输入缺前提」→ 挂起人工 ----------------------------
const r2 = await approve.execute({ thread_id: T1, action: 'approve' }, {})
check('escalation suspends run', r2.ok === true && r2.status === 'pending_approval', r2.status)
check('escalation stage surfaced', r2.data?.stage === 'human_escalation', r2.data?.stage)
check('escalation error_type surfaced', r2.data?.payload?.error_type === 'AMBIGUOUS_INPUT', r2.data?.payload?.error_type)

const summary = r2.summary ?? ''
check('summary explains it is an input problem', summary.includes('输入'), '')
check('summary shows the core reason', summary.includes(r2.data?.payload?.reason ?? 'MISSING'), '')
check('summary shows the suggested instruction', summary.includes('补充输出列字段定义'), '')
check('summary tells how to continue', summary.includes('replan'), '')
// 归因挂起不该被讲成"修复次数用尽"
check('summary is not the exhausted wording', !summary.includes('修复已达上限'), '')

// --- 4. 人工 replan → 回到规划并重新走人工审批 ----------------------------
const r3 = await approve.execute({ thread_id: T1, action: 'replan' }, {})
check('replan resumes the run', r3.ok === true, r3.summary?.split('\n')[0])
check('replan lands on human_approval', r3.data?.stage === 'human_approval', r3.data?.stage)
check('replanned plan is v2', r3.data?.payload?.plan?.version === 2, String(r3.data?.payload?.plan?.version))

// --- 5. 放行 v2 → 收敛 ----------------------------------------------------
const r4 = await approve.execute({ thread_id: T1, action: 'approve' }, {})
check('run converges after replan', r4.ok === true && r4.status === 'done', r4.status)
check('final artifact delivered', typeof r4.data?.result === 'string' && r4.data.result.length > 0, '')
check('done summary shows artifact', (r4.summary ?? '').includes('产物'), '')

// --- 6. 已结束的 thread 再决策应报 409 ------------------------------------
const r5 = await approve.execute({ thread_id: T1, action: 'replan' }, {})
check('finished thread rejected', r5.ok === false && r5.summary.includes('409'), r5.summary)

const failed = results.filter((r) => !r.ok)
console.log(`\n${results.length - failed.length}/${results.length} passed`)
process.exit(failed.length === 0 ? 0 : 1)
