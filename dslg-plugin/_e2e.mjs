// 插件端到端验证：用真实 HTTP 后端驱动 index.js 注册的两个工具。
//
// 这不是单元测试替身——apply() 拿到的是真实的 ctx.tools.register，
// 工具 execute 走真实 fetch 到真实 FastAPI 服务。
import { apply } from './index.js'

const ENDPOINT = process.env.ENDPOINT ?? 'http://127.0.0.1:8010'

// 后端 checkpointer 会持久化 thread 状态：固定 thread_id 会让下一次运行直接
// 撞上上一次留下的断点与 plan_iterations 预算（表现为 revise_partial 被
// 上限挡下、直接收敛成 done）。每次运行用独立后缀，脚本才可重复执行。
const RUN = process.env.RUN_ID ?? new Date().toISOString().replace(/[-:.TZ]/g, '').slice(0, 14)
const T1 = `plugin-e2e-1-${RUN}`
const T5 = `plugin-e2e-5-${RUN}`

const registered = new Map()
const ctx = {
  tools: {
    register(def) {
      registered.set(def.name, def)
      return () => registered.delete(def.name)
    },
  },
}

apply(ctx, { endpoint: ENDPOINT })

const results = []
const check = (name, ok, detail) => {
  results.push({ name, ok, detail })
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${detail ? ` — ${detail}` : ''}`)
}

const submit = registered.get('langgraph_collab_submit')
const approve = registered.get('langgraph_collab_approve')
const getModels = registered.get('langgraph_collab_get_models')
const setModel = registered.get('langgraph_collab_set_model')
check(
  'seven tools registered',
  registered.size === 7 &&
    ['langgraph_collab_retry', 'langgraph_collab_stop', 'langgraph_collab_state'].every((name) =>
      registered.has(name),
    ),
  [...registered.keys()].join(','),
)

// 假模型的脚本队列是进程内的、一次性的：重跑脚本前先让后端换一套新场景，
// 否则第二遍会撞上已耗尽的队列（表现为流程直接跑到 done）。
const reset = await fetch(`${ENDPOINT}/__e2e/reset`, { method: 'POST' }).catch(() => null)
check('scenario reset', reset?.ok === true, String(reset?.status))

// --- 1. 提交后应停在人工审批 ------------------------------------------------
const r1 = await submit.execute(
  { thread_id: T1, message: '把清洗脚本改成可复用模块' },
  {},
)
check('submit ok', r1.ok === true, r1.summary?.split('\n')[0])
check('submit pending_approval', r1.status === 'pending_approval', r1.status)
check('summary shows plan steps', r1.summary.includes('s1: 抽函数'), '')
check('summary shows review issues', r1.summary.includes('缺少失败处理'), '')
check('summary shows recommended action', /推荐动作/.test(r1.summary), '')
check('data keeps raw payload', typeof r1.data?.payload?.stage === 'string', r1.data?.payload?.stage)

// render 必须产出合法内容块
const blocks = submit.output.render({}, r1)
check('render returns text block', blocks.length === 1 && blocks[0].type === 'text', blocks[0]?.text?.slice(0, 40))

// --- 2. 审批后应真的走一遍修复回环再收敛 --------------------------------
const r2 = await approve.execute({ thread_id: T1, action: 'approve' }, {})
check('approve resumes to done', r2.ok === true && r2.status === 'done', r2.status)
check('done summary shows fixed artifact', r2.summary.includes('# v2'), '')
check('data.result is fixed artifact', typeof r2.data?.result === 'string' && r2.data.result.includes('# v2'), '')
check('data.report.verification_passed', r2.data?.report?.verification_passed === true, String(r2.data?.report?.verification_passed))

// --- 3. 已结束的 thread 再审批应报 409 --------------------------------------
const r3 = await approve.execute({ thread_id: T1, action: 'approve' }, {})
check('finished thread rejected', r3.ok === false && r3.summary.includes('409'), r3.summary)

// --- 4. 未知 thread 应报 404 ----------------------------------------------
const r4 = await approve.execute({ thread_id: 'nope-never-seen', action: 'approve' }, {})
check('unknown thread rejected', r4.ok === false && r4.summary.includes('404'), r4.summary)

// --- 5. replan_full / revise_partial 回环 ---------------------------------
const r5 = await submit.execute({ thread_id: T5, message: '再来一次' }, {})
check('second submit pending', r5.status === 'pending_approval', r5.status)
const r6 = await approve.execute(
  { thread_id: T5, action: 'revise_partial', comment: '步骤再细一点' },
  {},
)
check('revise_partial loops back to approval', r6.status === 'pending_approval', r6.status)
const versionBefore = Number(/计划 v(\d+)/.exec(r5.summary)?.[1] ?? NaN)
const versionAfter = Number(/计划 v(\d+)/.exec(r6.summary)?.[1] ?? NaN)
check(
  'revised plan version bumped',
  Number.isFinite(versionBefore) && Number.isFinite(versionAfter) && versionAfter > versionBefore,
  `v${versionBefore} -> v${versionAfter}`,
)

// --- 6. 非法 action 被后端拦截 --------------------------------------------
const r7 = await approve.execute({ thread_id: T5, action: 'bogus' }, {})
check('invalid action rejected by backend', r7.ok === false && r7.summary.includes('422'), r7.summary)

// --- 7. 模型配置：查看 → 切换 → 回读 -------------------------------
const r9 = await getModels.execute({}, {})
check('get_models ok', r9.ok === true && r9.status === 'models', r9.status)
check('get_models lists three roles', ['gemini', 'gpt', 'deepseek'].every((r) => r9.summary.includes(`${r}:`)), '')
check('get_models shows deepseek model', r9.summary.includes(r9.data?.roles?.deepseek?.name ?? 'MISSING'), r9.data?.roles?.deepseek?.name)
check('get_models never leaks a key', !/sk-[A-Za-z0-9]/.test(JSON.stringify(r9)), '')

const before = r9.data?.roles?.gpt?.name
const beforeTokens = r9.data?.roles?.gpt?.max_tokens
const r10 = await setModel.execute({ role: 'gpt', name: 'e2e-probe-model', max_tokens: 16384 }, {})
check('set_model ok', r10.ok === true && r10.status === 'updated', r10.status)
check('set_model reports hot reload', r10.summary.includes('热生效'), '')
check('set_model echoes new name', r10.data?.models?.roles?.gpt?.name === 'e2e-probe-model', r10.data?.models?.roles?.gpt?.name)
check('set_model lists changed fields', JSON.stringify(r10.data?.changed_fields) === '["max_tokens","name"]', JSON.stringify(r10.data?.changed_fields))

const r11 = await getModels.execute({}, {})
check('switch is persisted on disk', r11.data?.roles?.gpt?.name === 'e2e-probe-model', r11.data?.roles?.gpt?.name)
check('switch did not touch other roles', r11.data?.roles?.gemini?.name === r9.data?.roles?.gemini?.name, r11.data?.roles?.gemini?.name)

// 只给 role 不发请求：插件侧就拦住了
const r12 = await setModel.execute({ role: 'gpt' }, {})
check('role-only set_model refused locally', r12.ok === false && r12.summary.includes('至少需要一个'), r12.summary.slice(0, 40))

// 非法角色被后端 422 拦下
const r13 = await setModel.execute({ role: 'claude', name: 'x' }, {})
check('invalid role rejected by backend', r13.ok === false && r13.summary.includes('422'), r13.summary.slice(0, 70))

// 复原，避免污染下一次运行的预期
const r14 = await setModel.execute({ role: 'gpt', name: before, max_tokens: beforeTokens }, {})
check('restore original model', r14.ok === true && r14.data?.models?.roles?.gpt?.name === before, r14.data?.models?.roles?.gpt?.name)

// --- 8. 后端不可达时的提示 ------------------------------------------------
const deadCtx = []
apply(
  { tools: { register: (d) => { deadCtx.push(d); return () => {} } } },
  { endpoint: 'http://127.0.0.1:59999' },
)
const deadSubmit = deadCtx.find((d) => d.name === 'langgraph_collab_submit')
const r8 = await deadSubmit.execute({ thread_id: 'x', message: 'y' }, {})
check(
  'offline backend gives actionable error',
  r8.ok === true && r8.status === 'rechecked' && r8.summary.includes('uvicorn server:app'),
  r8.summary.slice(0, 80),
)

const failed = results.filter((r) => !r.ok)
console.log(`\n${results.length - failed.length}/${results.length} passed`)
process.exit(failed.length === 0 ? 0 : 1)
