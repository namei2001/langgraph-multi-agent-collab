// Phase 2 的传输失败恢复与"如实结果"测试：
//   - /submit 传输失败后只读一次状态、绝不自动重发 /submit
//   - `langgraph_collab_retry` 注册、参数、409 透传、传输失败走 execute 轮询
//   - approve 传输失败按 execute 阶段判断（不把执行误标成规划停滞）
//   - /stop 的 requested / stopped / persistence_failed 三态文案
//   - describeState 区分 unknown / 已完成 / 已终止
//
// 全部用替身 fetch，不依赖后端进程。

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

async function callTool(name, args, routes) {
  const tool = collect().get(name)
  const original = globalThis.fetch
  const calls = []
  let cursor = 0
  globalThis.fetch = async (url, init = {}) => {
    const method = init.method ?? 'GET'
    calls.push({ method, url, body: init.body })
    const plan = routes[cursor]
    cursor += 1
    if (!plan) throw new Error(`fetch 被调用了 ${cursor} 次，测试只准备了 ${routes.length} 个响应`)
    if (plan.throw) throw new Error(plan.throw)
    const status = plan.status ?? 200
    const body = JSON.stringify(plan.json ?? {})
    return { ok: status >= 200 && status < 300, status, async text() { return body } }
  }
  try {
    const result = await tool.execute(args, {})
    return { result, calls }
  } finally {
    globalThis.fetch = original
  }
}

function stateJson({ stage = 'running', next = ['gemini_plan'], version = 2, running = false, stopStatus = '', stopError } = {}) {
  const body = {
    status: 'ok',
    thread_id: 'T',
    values: { plan: { version, goal: '实现订单扣减', approach: '分布式锁', steps: [] }, plan_iterations: 1 },
    next,
    approval_stage: stage,
    running,
    pending_approval: stage === 'awaiting_human',
  }
  if (stopStatus) body.stop_status = stopStatus
  if (stopError) body.stop_error = stopError
  return body
}

const results = []
const check = (name, ok, detail) => {
  results.push({ name, ok, detail })
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${detail ? `  — ${detail}` : ''}`)
}

// ---------------------------------------------------------------- submit
{
  const { result, calls } = await callTool(
    'langgraph_collab_submit',
    { thread_id: 'T', message: '做点事' },
    [{ json: { status: 'pending_approval', thread_id: 'T', stage: 'awaiting_human' } }],
  )
  check('submit 成功不读 /state', calls.length === 1 && calls[0].method === 'POST', `calls=${calls.map((c) => c.method).join(',')}`)
  check('submit 成功保持 ok', result.ok === true, result.status)
}

{
  const { result, calls } = await callTool(
    'langgraph_collab_submit',
    { thread_id: 'T', message: '做点事' },
    [
      { throw: 'fetch failed' },
      { json: stateJson({ stage: 'unknown', next: [], running: false }) },
    ],
  )
  check('submit 传输失败只读一次状态且不重发提交', calls[0].method === 'POST' && calls[1].method === 'GET' && calls.length === 2, `calls=${calls.map((c) => c.method).join(',')}`)
  check('submit 传输失败走 rechecked 形态', result.ok === true && result.status === 'rechecked', result.status)
  check('submit 传输失败对未初始化线程如实报 unknown', String(result.summary).includes('无记录或尚未初始化（可用 langgraph_collab_submit 发起新任务）'), String(result.summary))
  check('submit 传输失败说明未重试提交', String(result.summary).includes('未做任何重试提交'), String(result.summary))
}

{
  const { result } = await callTool(
    'langgraph_collab_submit',
    { thread_id: 'T', message: '做点事' },
    [
      { throw: 'fetch failed' },
      { json: stateJson({ stage: 'approved', next: [], running: false }) },
    ],
  )
  check('submit 传输失败对已完成线程如实报终态', result.ok === true && String(result.summary).includes('流程已到达终态'), String(result.summary))
}

{
  const { result, calls } = await callTool(
    'langgraph_collab_submit',
    { thread_id: 'T', message: '做点事' },
    [
      { throw: 'fetch failed' },
      { json: stateJson({ stage: 'unknown', next: ['gemini_plan'], running: true }) },
      { json: stateJson({ stage: 'awaiting_human', next: ['human_approval'], running: false }) },
    ],
  )
  check('submit 传输失败后 running 继续读到人工断点即停', calls.filter((c) => c.method === 'GET').length === 2 && String(result.summary).includes('已到达人工审批断点'), String(result.summary))
}

{
  const { result } = await callTool(
    'langgraph_collab_submit',
    { thread_id: 'T', message: '做点事' },
    [{ json: { status: 'error', detail: 'bad input' }, status: 422 }],
  )
  check('submit 明确 HTTP 错误原样透传且不读状态', result.ok === false && String(result.summary).includes('422'), String(result.summary))
}

// ---------------------------------------------------------------- retry
{
  const { result, calls } = await callTool(
    'langgraph_collab_retry',
    { thread_id: 'T', message: '断在 gpt_review' },
    [{ json: { status: 'pending_approval', thread_id: 'T', stage: 'awaiting_human' } }],
  )
  check('retry 命中 POST /retry', calls.length === 1 && calls[0].method === 'POST' && calls[0].url === `${ENDPOINT}/retry`, `${calls[0]?.method} ${calls[0]?.url}`)
  const sent = JSON.parse(calls[0]?.body ?? '{}')
  check('retry 发送 thread_id 与可选 message', sent.thread_id === 'T' && sent.message === '断在 gpt_review', JSON.stringify(sent))
  check('retry 成功不轮询', result.ok === true, result.status)
}

{
  const { result, calls } = await callTool(
    'langgraph_collab_retry',
    { thread_id: 'T' },
    [{ json: { status: 'error', code: 'awaiting_human', detail: 'thread_id=T 停在人工断点上（next=[human_approval]），请用 /approve 处理该断点，/retry 不会替人做决定' }, status: 409 }],
  )
  check('retry 的 409 awaiting_human 不触发轮询', calls.length === 1, `calls=${calls.length}`)
  check('retry 保留后端状态码与 detail', result.ok === false && String(result.summary).includes('409') && String(result.summary).includes('不会替人做决定'), String(result.summary))
}

{
  const { result, calls } = await callTool(
    'langgraph_collab_retry',
    { thread_id: 'T' },
    [
      { throw: 'fetch failed' },
      { json: stateJson({ stage: 'unknown', next: ['gpt_execute'], running: true }) },
      { json: stateJson({ stage: 'unknown', next: ['deepseek_fix'], running: false }) },
    ],
  )
  check('retry 传输失败走 execute 轮询', calls.filter((c) => c.method === 'GET').length === 2 && calls[0].method === 'POST', `calls=${calls.map((c) => c.method).join(',')}`)
  check('retry 传输失败报 rechecked', result.ok === true && result.status === 'rechecked', result.status)
  check('retry 传输失败不误标规划阶段', !String(result.summary).includes('规划'), String(result.summary))
}

// ---------------------------------------------------------------- approve execute polling
{
  const { result, calls } = await callTool(
    'langgraph_collab_approve',
    { thread_id: 'T', action: 'approve' },
    [
      { throw: 'fetch failed' },
      { json: stateJson({ stage: 'unknown', next: ['deepseek_execute'], running: true }) },
      { json: stateJson({ stage: 'unknown', next: [], running: false }) },
    ],
  )
  check('approve 传输失败走 execute 轮询且不标规划', result.ok === true && result.status === 'rechecked' && calls.filter((c) => c.method === 'GET').length === 2, `calls=${calls.map((c) => c.method).join(',')}`)
  check('approve 传输失败读到终态文案', String(result.summary).includes('流程已到达终态') && !String(result.summary).includes('规划'), String(result.summary))
}

{
  const { result, calls } = await callTool(
    'langgraph_collab_approve',
    { thread_id: 'T', action: 'approve' },
    [{ json: { detail: 'boom' }, status: 500 }],
  )
  check('approve 带 body 的 500 仍不轮询', calls.length === 1 && result.ok === false && String(result.summary).includes('500'), String(result.summary))
}

{
  // execute 轮询：running 一直为真、找不到终态 → 查满 3 次如实报后台仍在执行
  const { result, calls } = await callTool(
    'langgraph_collab_approve',
    { thread_id: 'T', action: 'retry_more' },
    [
      { throw: 'fetch failed' },
      { json: stateJson({ stage: 'unknown', next: ['deepseek_execute'], running: true }) },
      { json: stateJson({ stage: 'unknown', next: ['deepseek_execute'], running: true }) },
      { json: stateJson({ stage: 'unknown', next: ['deepseek_execute'], running: true }) },
    ],
  )
  check('execute 轮询上限仍是 3 次', calls.filter((c) => c.method === 'GET').length === 3, `GET=${calls.filter((c) => c.method === 'GET').length}`)
  check('execute 查满文案如实报后台仍在执行', String(result.summary).includes('已查满 3 次，后端仍在后台执行工作节点（可用 langgraph_collab_state 查看进展）'), String(result.summary))
  check('execute 查满不误标规划阶段', !String(result.summary).includes('规划阶段') && !String(result.summary).includes('gemini_plan'), String(result.summary))
}

// ---------------------------------------------------------------- stop 三态
{
  const { result } = await callTool(
    'langgraph_collab_stop',
    { thread_id: 'T' },
    [{ json: { thread_id: 'T', status: 'stopped', force_stop: true, in_flight: true, stop_status: 'requested', model_calls: 0 } }],
  )
  check('stop requested 不报已终止', result.ok === true && String(result.summary).includes('已登记终止请求') && String(result.summary).includes('尚未确认停止'), String(result.summary))
}

{
  const { result } = await callTool(
    'langgraph_collab_stop',
    { thread_id: 'T' },
    [{ json: { thread_id: 'T', status: 'stopped', force_stop: true, stop_status: 'stopped', model_calls: 0 } }],
  )
  check('stop stopped 报确认持久化', result.ok === true && String(result.summary).includes('确认') && String(result.summary).includes('持久化'), String(result.summary))
}

{
  const { result } = await callTool(
    'langgraph_collab_stop',
    { thread_id: 'T' },
    [{ json: { thread_id: 'T', status: 'stopped', force_stop: true, stop_status: 'persistence_failed', stop_error: { type: 'RuntimeError', summary: 'checkpointer 只读' }, model_calls: 0 } }],
  )
  check('stop persistence_failed 不报成功', result.ok === true && String(result.summary).includes('停止状态补写失败') && String(result.summary).includes('不能视为已停止') && !String(result.summary).includes('已终止线程'), String(result.summary))
  check('stop persistence_failed 带错误摘要', String(result.summary).includes('RuntimeError: checkpointer 只读'), String(result.summary))
}

// ---------------------------------------------------------------- state 区分
{
  const { result } = await callTool(
    'langgraph_collab_state',
    { thread_id: 'T' },
    [{ json: stateJson({ stage: 'unknown', next: [], running: false }) }],
  )
  check('state 空 next + unknown 报未初始化而不是已结束', String(result.summary).includes('无记录或尚未初始化（可用 langgraph_collab_submit 发起新任务）') && !String(result.summary).includes('流程已结束'), String(result.summary))
}

{
  const { result } = await callTool(
    'langgraph_collab_state',
    { thread_id: 'T' },
    [{ json: stateJson({ stage: 'unknown', next: [], running: false, stopStatus: 'persistence_failed', stopError: { type: 'RuntimeError', summary: 'boom' } }) }],
  )
  check('state 报 persistence_failed 与错误摘要', String(result.summary).includes('persistence_failed') && String(result.summary).includes('RuntimeError: boom'), String(result.summary))
}

{
  const { result } = await callTool(
    'langgraph_collab_state',
    { thread_id: 'T' },
    [{ json: stateJson({ stage: 'awaiting_human', next: ['human_approval'], running: false }) }],
  )
  check('state awaiting_human 明确区分', String(result.summary).includes('等待人工决策：是') && String(result.summary).includes('awaiting_human'), String(result.summary))
}

// ----------------------------------------------------------------
const failed = results.filter((r) => !r.ok)
console.log('')
console.log(`${results.length - failed.length} passed, ${failed.length} failed`)
if (failed.length) {
  for (const f of failed) console.log(`  FAILED: ${f.name} — ${f.detail ?? ''}`)
  process.exitCode = 1
}
