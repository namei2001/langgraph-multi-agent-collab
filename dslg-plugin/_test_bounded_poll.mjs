// 有界短轮询（bounded poll）的离线测试：替身 fetch 喂 /approve 与 /state 的
// 各种返回组合，断言"最多读 3 次、命中提前退出条件立刻停、失败不重试"。
//
// 依据是 index.js 里 pollStateBounded 的契约：
//   - BOUNDED_POLL = { maxAttempts: 3, intervalMs: 800 }
//   - 第一次 GET 立即发出，后续每次先等 intervalMs
//   - 提前退出：awaiting_human / new_plan / left_gemini_plan / state_read_failed
//   - 读满仍停在 gemini_plan → stopReason = exhausted
//   - 会重新规划的动作（revise_partial / replan_full / replan）才有提交前基线预读；
//     这次预读发生在提交**之前**，不计入提交后的轮询上限。
//
// 后端真实行为不在本文件覆盖范围内：这里只钉住插件这一侧的次数上限与
// 停止原因映射，避免哪天顺手把上限调大或漏掉某个退出分支。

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

/**
 * 用脚本化的 fetch 跑一次 approve。
 *
 * `routes` 按调用顺序给出响应计划，每项可以是：
 *   { json: {...}, status: 200 }     正常返回
 *   { throw: 'fetch failed' }        传输层失败（连接被掐断）
 */
async function runApprove({ action = 'revise_partial', routes }) {
  const tool = collect().get('langgraph_collab_approve')
  const original = globalThis.fetch
  const calls = []
  let cursor = 0

  globalThis.fetch = async (url, init = {}) => {
    const method = init.method ?? 'GET'
    calls.push({ method, url })
    const plan = routes[cursor]
    cursor += 1
    if (!plan) throw new Error(`fetch 被调用了 ${cursor} 次，测试只准备了 ${routes.length} 个响应`)
    if (plan.throw) throw new Error(plan.throw)
    const status = plan.status ?? 200
    const body = JSON.stringify(plan.json ?? {})
    return {
      ok: status >= 200 && status < 300,
      status,
      async text() {
        return body
      },
    }
  }

  try {
    const result = await tool.execute({ thread_id: 'T', action }, {})
    return { result, calls }
  } finally {
    globalThis.fetch = original
  }
}

/**
 * 一次 /state 返回：控制在 gemini_plan 或人工断点，并给出计划版本。
 *
 * `running` 对应后端 `/state` 的 `thread_busy` 视图：为 true 时说明还有请求在
 * 驱动这张图，此刻的 `next` 只是接缝，不能当作"已经离开规划阶段"。
 */
function stateJson({ stage = 'running', next = ['gemini_plan'], version = 2, summary = '', running = false } = {}) {
  return {
    status: 'ok',
    values: {
      plan: { version, goal: '实现订单扣减', approach: '分布式锁', steps: [] },
      review: { summary },
      plan_iterations: 1,
    },
    next,
    approval_stage: stage,
    running,
  }
}

function approveJson(status = 'pending_approval') {
  return { status, thread_id: 'T' }
}

const results = []
const check = (name, ok, detail) => {
  results.push({ name, ok, detail })
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${detail ? `  — ${detail}` : ''}`)
}

// ---------------------------------------------------------------------------
// 场景 1：第 1 次轮询就到达人工断点 → 只读 1 次
// ---------------------------------------------------------------------------
{
  const { result, calls } = await runApprove({
    routes: [
      { json: stateJson({ version: 2 }) },                       // 提交前基线预读
      { json: approveJson() },                                    // POST /approve
      { json: stateJson({ stage: 'awaiting_human', next: ['human_approval'], version: 3 }) },
    ],
  })
  const gets = calls.filter((c) => c.method === 'GET').length
  check(
    '第 1 次轮询到达 human_approval 即停',
    gets === 2 && result.ok === true,
    `GET=${gets}（含 1 次基线预读）, status=${result.status}`,
  )
  check(
    '停止原因映射为「已到达人工审批断点」',
    String(result.summary).includes('已到达人工审批断点'),
    String(result.summary).split('\n').find((l) => l.includes('停止原因')),
  )
  check(
    '回显实际读取次数与上限',
    String(result.summary).includes('只读核查 /state 1 次（上限 3 次）'),
    String(result.summary).split('\n').find((l) => l.includes('只读核查 /state')),
  )
}

// ---------------------------------------------------------------------------
// 场景 2：第 1 次仍在 gemini_plan，第 2 次到达人工断点 → 读 2 次即停
// ---------------------------------------------------------------------------
{
  const { result, calls } = await runApprove({
    routes: [
      { json: stateJson({ version: 2 }) },
      { json: approveJson() },
      { json: stateJson({ next: ['gemini_plan'], version: 2 }) },
      { json: stateJson({ stage: 'awaiting_human', next: ['human_approval'], version: 3 }) },
    ],
  })
  const pollGets = calls.filter((c) => c.method === 'GET').length - 1
  check(
    '第 2 次轮询才离开 gemini_plan',
    pollGets === 2,
    `提交后 GET=${pollGets}, status=${result.status}`,
  )
  check(
    '轮询轨迹记录两次读数',
    /核查轨迹：#1 .* → #2 .*/.test(String(result.summary)),
    String(result.summary).split('\n').find((l) => l.includes('核查轨迹')),
  )
}

// ---------------------------------------------------------------------------
// 场景 3：三次全停在 gemini_plan → 查满 3 次后停，绝不多读
// ---------------------------------------------------------------------------
{
  const { result, calls } = await runApprove({
    routes: [
      { json: stateJson({ version: 2 }) },
      { json: approveJson() },
      { json: stateJson({ next: ['gemini_plan'], version: 2 }) },
      { json: stateJson({ next: ['gemini_plan'], version: 2 }) },
      { json: stateJson({ next: ['gemini_plan'], version: 2 }) },
      // 故意不准备第 6 个响应：多读一次就会抛错暴露上限被突破
    ],
  })
  const pollGets = calls.filter((c) => c.method === 'GET').length - 1
  check(
    '查满 3 次即停止，不多读一次',
    pollGets === 3,
    `提交后 GET=${pollGets}（严格上限 3）`,
  )
  check(
    '停止原因如实报「查满 3 次仍停在 gemini_plan」',
    String(result.summary).includes('已查满 3 次仍停在 gemini_plan'),
    String(result.summary).split('\n').find((l) => l.includes('停止原因')),
  )
  check(
    '查满时状态降级为 pending_approval，不被读成已完成',
    result.status === 'pending_approval',
    `status=${result.status}`,
  )
}

// ---------------------------------------------------------------------------
// 场景 4：第 1 次就读到新计划版本 → 立即停（new_plan）
// ---------------------------------------------------------------------------
{
  const { result, calls } = await runApprove({
    routes: [
      { json: stateJson({ version: 2, next: ['gemini_plan'] }) },
      { json: approveJson() },
      { json: stateJson({ version: 3, next: ['gemini_plan'] }) },
    ],
  })
  const pollGets = calls.filter((c) => c.method === 'GET').length - 1
  check(
    '检出计划版本变化即停',
    pollGets === 1 && String(result.summary).includes('已产出新的计划版本'),
    `提交后 GET=${pollGets}`,
  )
}

// ---------------------------------------------------------------------------
// 场景 5：已离开 gemini_plan 且未到人工断点 → 立即停（left_gemini_plan）
// ---------------------------------------------------------------------------
{
  const { result, calls } = await runApprove({
    routes: [
      { json: stateJson({ version: 2 }) },
      { json: approveJson() },
      { json: stateJson({ next: ['deepseek_execute'], version: 2 }) },
    ],
  })
  const pollGets = calls.filter((c) => c.method === 'GET').length - 1
  check(
    '离开规划阶段即停',
    pollGets === 1 && String(result.summary).includes('已离开 gemini_plan 阶段'),
    `提交后 GET=${pollGets}`,
  )
}

// ---------------------------------------------------------------------------
// 场景 6：/approve 传输层失败（fetch failed）→ 只读核查一次真实状态即可
// ---------------------------------------------------------------------------
{
  const { result, calls } = await runApprove({
    routes: [
      { json: stateJson({ version: 2 }) },
      { throw: 'fetch failed' },
      { json: stateJson({ stage: 'awaiting_human', next: ['human_approval'], version: 3 }) },
    ],
  })
  const pollGets = calls.filter((c) => c.method === 'GET').length - 1
  check(
    'fetch failed 后仍能核实真实状态',
    result.ok === true && result.status === 'rechecked',
    `status=${result.status}`,
  )
  check(
    '明确交代本轮没有重试提交',
    String(result.summary).includes('未做任何重试提交'),
    String(result.summary).split('\n')[1],
  )
  check(
    '假报错后读出人工断点，读 1 次即停',
    pollGets === 1 && String(result.summary).includes('已到达人工审批断点'),
    `提交后 GET=${pollGets}`,
  )
}

// ---------------------------------------------------------------------------
// 场景 7：/approve 与 /state 双双不可读 → 报「无法核实」，绝不重试加码
// ---------------------------------------------------------------------------
{
  const { result, calls } = await runApprove({
    routes: [
      { json: stateJson({ version: 2 }) },
      { throw: 'fetch failed' },
      { throw: 'fetch failed' },
      // 不准备更多响应：读状态失败必须立刻放弃
    ],
  })
  const pollGets = calls.filter((c) => c.method === 'GET').length - 1
  check(
    '读状态失败只尝试 1 次即放弃',
    pollGets === 1,
    `提交后 GET=${pollGets}`,
  )
  check(
    '如实报告无法核实，而不是假装完成',
    String(result.summary).includes('读取状态失败，无法核实'),
    String(result.summary).split('\n').find((l) => l.includes('停止原因')),
  )
}

// ---------------------------------------------------------------------------
// 场景 8：非重规划动作（approve）完全不轮询
// ---------------------------------------------------------------------------
{
  const { result, calls } = await runApprove({
    action: 'approve',
    routes: [{ json: approveJson() }],
  })
  check(
    'approve 不触发任何 /state 读取',
    calls.length === 1 && calls[0].method === 'POST',
    `calls=${calls.map((c) => c.method).join(',')}, status=${result.status}`,
  )
}

// ---------------------------------------------------------------------------
// 场景 9：后台 500 不是传输层失败 → 不轮询，原样报错
// ---------------------------------------------------------------------------
{
  const { result, calls } = await runApprove({
    action: 'approve',
    routes: [{ json: { detail: 'boom' }, status: 500 }],
  })
  check(
    '明确的 HTTP 错误不触发核查',
    calls.length === 1 && result.ok === false && String(result.summary).includes('后端返回 500'),
    `calls=${calls.length}, status=${result.status}`,
  )
}

// ---------------------------------------------------------------------------
// 场景 10：分阶段恢复 —— 读到的接缝落在 gpt_review 且还在 running
// ---------------------------------------------------------------------------
// 这正是 approve 超时后最容易被误报的情形：重新规划会让图从 gemini_plan 走到
// gpt_review / human_approval，如果把这些中间接缝读成"已经离开规划阶段"，就会
// 在计划其实正在成形时报一句"已离开 gemini_plan"。
{
  const { result, calls } = await runApprove({
    routes: [
      { json: stateJson({ version: 2 }) },
      { json: approveJson() },
      { json: stateJson({ stage: 'unknown', next: ['gpt_review'], version: 2, running: true }) },
      { json: stateJson({ stage: 'awaiting_human', next: ['human_approval'], version: 3 }) },
    ],
  })
  const pollGets = calls.filter((c) => c.method === 'GET').length - 1
  check(
    'running 且在规划链上时不误判为离开规划阶段',
    pollGets === 2 && String(result.summary).includes('已到达人工审批断点'),
    `提交后 GET=${pollGets}, 停止原因=${String(result.summary).split('\n').find((l) => l.includes('停止原因'))}`,
  )
  check(
    '分阶段恢复仍受同一个上限约束',
    String(result.summary).includes('只读核查 /state 2 次（上限 3 次）'),
    String(result.summary).split('\n').find((l) => l.includes('只读核查 /state')),
  )
}

// ---------------------------------------------------------------------------
// 场景 11：停在规划链的其它节点（无请求在跑）也不算离开
// ---------------------------------------------------------------------------
{
  const { result, calls } = await runApprove({
    routes: [
      { json: stateJson({ version: 2 }) },
      { json: approveJson() },
      { json: stateJson({ stage: 'unknown', next: ['gpt_review'], version: 2 }) },
      { json: stateJson({ stage: 'unknown', next: ['deepseek_execute'], version: 2 }) },
    ],
  })
  const pollGets = calls.filter((c) => c.method === 'GET').length - 1
  check(
    '停在 gpt_review 继续读，走到 deepseek_execute 才停',
    pollGets === 2 && String(result.summary).includes('已离开 gemini_plan 阶段'),
    `提交后 GET=${pollGets}`,
  )
}

// ---------------------------------------------------------------------------
// 场景 12：查满时如实说"仍停留在规划阶段"，不谎称还在 gemini_plan
// ---------------------------------------------------------------------------
{
  const { result, calls } = await runApprove({
    routes: [
      { json: stateJson({ version: 2 }) },
      { json: approveJson() },
      { json: stateJson({ stage: 'unknown', next: ['gpt_review'], version: 2, running: true }) },
      { json: stateJson({ stage: 'unknown', next: ['gpt_review'], version: 2, running: true }) },
      { json: stateJson({ stage: 'unknown', next: ['gpt_review'], version: 2, running: true }) },
    ],
  })
  const pollGets = calls.filter((c) => c.method === 'GET').length - 1
  check(
    '查满 3 次严格停下',
    pollGets === 3,
    `提交后 GET=${pollGets}`,
  )
  check(
    '查满文案与实际快照一致（规划阶段，不是 gemini_plan）',
    String(result.summary).includes('已查满 3 次仍停留在规划阶段') &&
      !String(result.summary).includes('仍停在 gemini_plan'),
    String(result.summary).split('\n').find((l) => l.includes('停止原因')),
  )
  check(
    '查满仍降级为 pending_approval',
    result.status === 'pending_approval',
    `status=${result.status}`,
  )
}

// ---------------------------------------------------------------------------

const failed = results.filter((r) => !r.ok)
console.log('')
console.log(`${results.length - failed.length} passed, ${failed.length} failed`)
if (failed.length) {
  for (const f of failed) console.log(`  FAILED: ${f.name} — ${f.detail ?? ''}`)
  process.exitCode = 1
}
