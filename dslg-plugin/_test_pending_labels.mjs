// 断点展示文案的离线测试：替身 fetch 喂各种 interrupt 载荷，断言 summary 措辞。
//
// 这里只钉住插件这一侧的翻译契约 —— 载荷长什么样由后端决定，本文件按后端
// 真实发出的 stage/字段组合构造样本，依据是 graph.py 里两个断点节点的 interrupt 载荷：
//
// - 规划预算耗尽（`make_plan_budget_interrupt_node`）：stage="human_approval"
//   + 独有字段 requested_action
// - 修复预算耗尽（`retry_exhausted_interrupt_node`）：stage="gpt_refine"
//   （复用所在节点的阶段名，后端不发 retry_exhausted_interrupt 这个 stage）
// - 归因挂起（`make_human_escalation_node`）：stage="human_escalation"
//
// 后端若改成发原生 stage，本文件会先红，提醒同步删掉 index.js 里的别名映射。
import { apply } from './index.js'

const ENDPOINT = 'http://backend.test'

function collect(config = { endpoint: ENDPOINT }) {
  const registered = new Map()
  apply(
    { tools: { register: (def) => { registered.set(def.name, def); return () => registered.delete(def.name) } } },
    config,
  )
  return registered
}

/** 用脚本化的 fetch 跑一次 approve，返回它生成的 summary。 */
async function summaryFor(payload, extra = {}) {
  const tool = collect().get('langgraph_collab_approve')
  const original = globalThis.fetch
  globalThis.fetch = async () => ({
    ok: true,
    status: 200,
    async text() {
      return JSON.stringify({ status: 'pending_approval', thread_id: 'T', payload, ...extra })
    },
  })
  try {
    const result = await tool.execute({ thread_id: 'T', action: 'approve' }, {})
    return result.summary ?? ''
  } finally {
    globalThis.fetch = original
  }
}

const results = []
const check = (name, ok, detail) => {
  results.push({ name, ok, detail })
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${detail ? ` — ${detail}` : ''}`)
}

// ---------------------------------------------- 修复预算耗尽（stage=gpt_refine）
{
  const summary = await summaryFor({
    stage: 'gpt_refine',
    prompt: '仍有 2 个待修补丁或未消化报错且修复次数已达上限。',
    draft: { version: 4, goal: '配额账本' },
    remaining_patches: [{ target: 'lease_ledger.py', action: '补 commit' }],
    error: 'pytest 失败（1 failed）：FAILED test_x.py::test_b - assert 3 == 0',
    iterations: 2,
    has_runtime_error: true,
  })
  check(
    'retry_exhausted 断点不再显示成普通优化阶段',
    summary.includes('人工介入（修复预算耗尽）'),
    summary.split('\n')[0],
  )
  check('retry_exhausted 断点回显次数与报错', summary.includes('2 次') && summary.includes('assert 3 == 0'), '')
  check('retry_exhausted 断点列出待修补丁数', summary.includes('待修补丁 1 个'), '')
  // 关键回归：非 retry_more 通路的动作必须出现在文案里，否则人只会看到"硬修或放弃"。
  for (const action of ['retry_more', 'revise_partial', 'replan_full', 'stop']) {
    check(`retry_exhausted 断点提示包含 ${action}`, summary.includes(action), '')
  }
  check('retry_exhausted 断点说明 replan 是别名', summary.includes('replan 是它的别名'), '')
  check(
    'retry_exhausted 断点说明会自动追加规划预算',
    summary.includes('自动追加一轮规划预算'),
    '',
  )
}

// --------------------------------------------- 规划预算耗尽（human_approval + requested_action）
{
  const summary = await summaryFor(
    {
      stage: 'human_approval',
      requested_action: 'revise_partial',
      plan_iterations: 6,
      plan: { version: 6, goal: 'UNSAT 治理计划' },
      review: { approved: false, revision_scope: 'partial', issues: [] },
    },
  )
  check('plan_budget 断点显示规划预算已用满', summary.includes('规划预算已用满（6 次）'), summary.split('\n')[1])
  check('plan_budget 断点回显本轮审批动作', summary.includes('revise_partial'), '')
  check('plan_budget 断点列出 execute/replan/stop', ['execute', 'replan', 'stop'].every((a) => summary.includes(a)), '')
  // 这一档的可选动作是 execute/replan/stop，approve 在预算耗尽时不会被放行，
  // 所以摘要不能打「推荐动作」把人引向那边。
  check('plan_budget 断点不显示推荐动作', !summary.includes('推荐动作'), '')
}

// --------------------------------------------------------------- 普通审批
{
  const summary = await summaryFor({
    stage: 'human_approval',
    plan: { version: 1, goal: '清洗脚本模块化', approach: '抽函数', steps: [{ step_id: 'S1', step: '抽函数' }], acceptance: ['a'] },
    review: { approved: false, revision_scope: 'partial', issues: [{ severity: 'major', scope: 'step', problem: '缺少失败处理', suggestion: '加 try' }] },
    recommended_action: 'revise_partial',
  })
  check('普通审批仍显示计划与审核', summary.includes('人工审批') && summary.includes('清洗脚本模块化'), '')
  check('普通审批仍显示推荐动作', summary.includes('推荐动作：revise_partial'), '')
}

// --------------------------------------------------------- 归因挂起不回归
{
  const summary = await summaryFor({
    stage: 'human_escalation',
    error_type: 'AMBIGUOUS_INPUT',
    reason: '需求本身不可满足',
    actionable_feedback: '补充前提',
    review_rounds: 5,
    iterations: 1,
  })
  check('human_escalation 仍显示归因与 replan', summary.includes('AMBIGUOUS_INPUT') && summary.includes('replan'), '')
  // 三个可选动作都要出现在文案里：只写 replan/stop 会把"补充前提后照原方案继续"
  // 这条最省事的路藏起来，而它正是后端 retry 分支真实做的事。
  check('human_escalation 提示包含 retry', summary.includes('retry'), '')
  check(
    'human_escalation 提示包含 stop',
    summary.includes('stop'),
    '',
  )
}

const failed = results.filter((r) => !r.ok)
console.log(`\n${results.length - failed.length}/${results.length} passed`)
process.exit(failed.length === 0 ? 0 : 1)
