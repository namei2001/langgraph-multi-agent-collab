// 模型配置两个工具的离线测试：用替身 fetch 断言"请求发对了、响应被正确翻译"。
//
// 这里不碰真实后端 —— HTTP 语义（状态码、SSE）由 backend 的 pytest 负责，
// 本文件只钉住插件这一侧的契约：URL/方法/请求体、摘要措辞、错误透传。
import { apply } from './index.js'

const ENDPOINT = 'http://backend.test'

/** 收集注册出来的工具，并按名称取用。 */
function collect(config = { endpoint: ENDPOINT }) {
  const registered = new Map()
  apply(
    { tools: { register: (def) => { registered.set(def.name, def); return () => registered.delete(def.name) } } },
    config,
  )
  return registered
}

/**
 * 用一个脚本化的 fetch 跑一次工具调用。
 *
 * @param {(url: string, init: object) => any} handler 返回 {status, body} 或抛错
 */
async function callWith(tool, args, handler) {
  const calls = []
  const original = globalThis.fetch
  globalThis.fetch = async (url, init) => {
    calls.push({ url, method: init?.method, body: init?.body })
    const reply = await handler(url, init)
    const status = reply?.status ?? 200
    const text = typeof reply?.body === 'string' ? reply.body : JSON.stringify(reply?.body ?? {})
    return {
      ok: status >= 200 && status < 300,
      status,
      async text() { return text },
    }
  }
  try {
    const result = await tool.execute(args, {})
    return { result, calls }
  } finally {
    globalThis.fetch = original
  }
}

const results = []
const check = (name, ok, detail) => {
  results.push({ name, ok, detail })
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${detail ? ` — ${detail}` : ''}`)
}

const SNAPSHOT = {
  config_path: 'D:/DSH-LG/langgraph-collab/backend/config.yaml',
  workflow: { max_plan_iterations: 3, max_iterations: 3 },
  roles: {
    gemini: {
      provider: 'openai',
      name: 'gemini-4-hydrogen',
      base_url: 'https://api.modelgo.ai/v1',
      api_key_env: 'MODELGO_API_KEY',
      key_configured: true,
      temperature: 0.3,
      max_tokens: 32768,
      reasoning_effort: 'low',
      request_timeout: 180,
    },
    gpt: {
      provider: 'openai',
      name: 'gpt-6.2-sol',
      base_url: 'https://api.modelgo.ai/v1',
      api_key_env: 'MODELGO_API_KEY',
      key_configured: true,
      temperature: 0.2,
      max_tokens: 8192,
      disable_thinking: false,
    },
    deepseek: {
      provider: 'deepseek',
      name: 'deepseek-flash',
      api_key_env: 'DEEPSEEK_API_KEY',
      key_configured: false,
      temperature: 0.1,
      max_tokens: 32768,
    },
  },
}

// ---------------------------------------------------------------- 注册
{
  const tools = collect()
  // 新增 `langgraph_collab_stop` / `langgraph_collab_state` / `langgraph_collab_retry`
  // 后注册数是 7；
  // 这里断言确切名字而不只数个数，
  // 免得下次增删工具时仅改一个数字就过。
  check('registers seven tools', tools.size === 7, [...tools.keys()].join(','))
  check(
    'retry tool registered',
    tools.has('langgraph_collab_retry'),
    [...tools.keys()].join(','),
  )
  check(
    'stop tool registered',
    tools.has('langgraph_collab_stop'),
    [...tools.keys()].join(','),
  )
  check(
    'state tool registered',
    tools.has('langgraph_collab_state'),
    [...tools.keys()].join(','),
  )
  check(
    'model tools registered',
    tools.has('langgraph_collab_get_models') && tools.has('langgraph_collab_set_model'),
  )
}

const tools = collect()
const getModels = tools.get('langgraph_collab_get_models')
const setModel = tools.get('langgraph_collab_set_model')

// ---------------------------------------------------------------- 正常查看
{
  const { result, calls } = await callWith(getModels, {}, () => ({ status: 200, body: SNAPSHOT }))
  check('get_models hits GET /config/models', calls.length === 1 && calls[0].method === 'GET' && calls[0].url === `${ENDPOINT}/config/models`, calls[0]?.url)
  check('get_models sends no body', calls[0]?.body === undefined, String(calls[0]?.body))
  check('get_models ok', result.ok === true && result.status === 'models', result.status)
  check('summary lists all three roles', ['gemini', 'gpt', 'deepseek'].every((r) => result.summary.includes(`${r}:`)))
  check('summary shows model name', result.summary.includes('gemini-4-hydrogen'))
  check('summary shows endpoint', result.summary.includes('https://api.modelgo.ai/v1'))
  check('summary shows token budget', result.summary.includes('32768'))
  check('summary shows reasoning_effort', result.summary.includes('reasoning_effort：low'))
  check('summary shows request_timeout', result.summary.includes('request_timeout：180 秒'))
  check('summary flags missing key', result.summary.includes('deepseek-flash') && result.summary.includes('DEEPSEEK_API_KEY') && result.summary.includes('未就绪'))
  check('summary marks ready keys', /gemini: [\s\S]*密钥：已就绪/.test(result.summary))
  check('data keeps raw snapshot', result.data?.roles?.gpt?.name === 'gpt-6.2-sol', result.data?.roles?.gpt?.name)
  check('no key material leaked', !JSON.stringify(result).includes('sk-'))
  const blocks = getModels.output.render({}, result)
  check('get_models render returns text', blocks.length === 1 && blocks[0].type === 'text' && blocks[0].text.includes('当前模型配置'))
}

// ---------------------------------------------------------------- 切换成功
{
  const updated = {
    status: 'updated',
    role: 'gpt',
    applied: true,
    hot_reloaded: true,
    changed_fields: ['name', 'max_tokens'],
    models: { ...SNAPSHOT, roles: { ...SNAPSHOT.roles, gpt: { ...SNAPSHOT.roles.gpt, name: 'gpt-6.1-air', max_tokens: 16384 } } },
    warnings: ['max_tokens=1024 偏低：推理模型可能把预算全花在思考上……'],
  }
  const { result, calls } = await callWith(setModel, { role: 'gpt', name: 'gpt-6.1-air', max_tokens: 16384 }, () => ({ status: 200, body: updated }))
  check('set_model hits PATCH /config/models', calls[0]?.method === 'PATCH' && calls[0]?.url === `${ENDPOINT}/config/models`, calls[0]?.method)
  const sent = JSON.parse(calls[0]?.body ?? '{}')
  check('set_model sends role and changed fields', sent.role === 'gpt' && sent.name === 'gpt-6.1-air' && sent.max_tokens === 16384, JSON.stringify(sent))
  check('set_model omits untouched fields', !('base_url' in sent) && !('temperature' in sent) && !('api_key_env' in sent), JSON.stringify(sent))
  check('set_model ok', result.ok === true && result.status === 'updated', result.status)
  check('summary names the role', result.summary.includes('gpt'))
  check('summary reports hot reload', result.summary.includes('热生效'))
  check('summary repeats backend warnings', result.summary.includes('max_tokens=1024 偏低'))
  check('summary shows new model name', result.summary.includes('gpt-6.1-air'), result.summary.split('\n').slice(0, 3).join(' / '))
}

// ---------------------------------------------------------------- 清除字段的语义
{
  const { calls } = await callWith(setModel, { role: 'gemini', base_url: '' }, () => ({ status: 200, body: { status: 'updated', role: 'gemini', models: SNAPSHOT, changed_fields: ['base_url'] } }))
  const sent = JSON.parse(calls[0]?.body ?? '{}')
  check('empty string is forwarded (backend deletes the line)', sent.base_url === '', JSON.stringify(sent))
}

// ---------------------------------------------------------------- 三个新字段
{
  const { result, calls } = await callWith(
    setModel,
    { role: 'gemini', reasoning_effort: 'low', disable_thinking: true, request_timeout: 300 },
    () => ({ status: 200, body: { status: 'updated', role: 'gemini', models: SNAPSHOT, changed_fields: ['reasoning_effort', 'disable_thinking', 'request_timeout'], hot_reloaded: true } }),
  )
  const sent = JSON.parse(calls[0]?.body ?? '{}')
  check(
    'set_model forwards reasoning_effort',
    sent.reasoning_effort === 'low',
    JSON.stringify(sent),
  )
  check('set_model forwards disable_thinking (false is a value, not a skip)', sent.disable_thinking === true, JSON.stringify(sent))
  check('set_model forwards request_timeout', sent.request_timeout === 300, JSON.stringify(sent))
  const cleared = await callWith(
    setModel,
    { role: 'gemini', reasoning_effort: '' },
    () => ({ status: 200, body: { status: 'updated', role: 'gemini', models: SNAPSHOT, changed_fields: ['reasoning_effort'], hot_reloaded: true } }),
  )
  const clearedSent = JSON.parse(cleared.calls[0]?.body ?? '{}')
  check(
    'set_model forwards reasoning_effort="" (backend removes the key)',
    clearedSent.reasoning_effort === '' && cleared.result.ok === true,
    JSON.stringify(clearedSent),
  )
  check('set_model ok with new fields', result.ok === true && result.status === 'updated', result.status)
  // 只给三个新字段之一也算"有要改的字段"，不能落进 role-only 的拒绝分支。
  const only = await callWith(setModel, { role: 'gpt', disable_thinking: false }, () => ({ status: 200, body: { status: 'updated', role: 'gpt', models: SNAPSHOT, changed_fields: ['disable_thinking'] } }))
  const onlySent = JSON.parse(only.calls[0]?.body ?? '{}')
  check(
    'disable_thinking=false alone is a real change',
    only.result.ok === true && onlySent.disable_thinking === false,
    JSON.stringify(onlySent),
  )
}

// ---------------------------------------------------------------- 读状态工具
{
  const state = tools.get('langgraph_collab_state')
  const STATE = {
    thread_id: 't-state',
    next: ['human_approval'],
    running: false,
    pending_approval: true,
    approval_stage: 'awaiting_human',
    values: {
      plan: { version: 2, goal: '把导出改成流式', steps: [] },
      review: { approved: true, summary: '方案可行' },
      plan_iterations: 2,
      iterations: 1,
    },
  }
  const { result, calls } = await callWith(state, { thread_id: 't-state' }, () => ({ status: 200, body: STATE }))
  check('state hits GET /state/{thread_id}', calls.length === 1 && calls[0].method === 'GET' && calls[0].url === `${ENDPOINT}/state/t-state`, calls[0]?.url)
  check('state sends no body', calls[0]?.body === undefined, String(calls[0]?.body))
  check('state ok carries the raw body', result.ok === true && result.data?.running === false && result.data?.pending_approval === true)
  check('state status falls back to ok', result.status === 'ok', result.status)
  check('summary states the stage', result.summary.includes('awaiting_human'), result.summary)
  check('summary names the next node', result.summary.includes('human_approval'), result.summary)
  check('summary spells out running=no', result.summary.includes('运行中：否'), result.summary)
  check('summary spells out pending approval', result.summary.includes('等待人工决策：是'), result.summary)
  check('summary states the plan version', result.summary.includes('计划 v2'), result.summary)
  check('summary carries the review verdict', result.summary.includes('方案可行'), result.summary)

  const busy = await callWith(
    state,
    { thread_id: 't-state' },
    () => ({ status: 200, body: { ...STATE, next: ['gpt_review'], running: true, pending_approval: false, approval_stage: 'unknown' } }),
  )
  check('running=true is spelled out', busy.result.summary.includes('运行中：是'), busy.result.summary)
  check('pending_approval=false is spelled out', busy.result.summary.includes('等待人工决策：否'), busy.result.summary)

  const ended = await callWith(
    state,
    { thread_id: 't-state' },
    () => ({ status: 200, body: { ...STATE, next: [], pending_approval: false, approval_stage: 'approved', values: { ...STATE.values, force_stop: true } } }),
  )
  check('empty next says the run finished', ended.result.summary.includes('无'), ended.result.summary)
  check('force_stop is surfaced', ended.result.summary.includes('已被终止'), ended.result.summary)

  const missing = await callWith(state, { thread_id: 'nope' }, () => ({ status: 404, body: { detail: 'thread not found' } }))
  check('state 404 surfaces as error', missing.result.ok === false && missing.result.summary.includes('404'), missing.result.summary)
}

// ---------------------------------------------------------------- 参数校验
{
  const { result, calls } = await callWith(setModel, { role: 'gpt' }, () => ({ status: 200, body: {} }))
  check('role-only call rejected without request', result.ok === false && calls.length === 0, `${result.summary?.slice(0, 40)} / calls=${calls.length}`)
  check('role-only message names the fields', result.summary.includes('name') && result.summary.includes('max_tokens'), result.summary.slice(0, 60))
}

// ---------------------------------------------------------------- 后端异常透传
{
  const { result } = await callWith(setModel, { role: 'gpt', name: 'x' }, () => ({ status: 422, body: { status: 'error', detail: '至少需要提供一个要修改的字段' } }))
  check('backend 422 surfaces as error', result.ok === false && result.status === 'error', result.status)
  check('backend detail is forwarded', result.summary.includes('422') && result.summary.includes('至少需要提供一个要修改的字段'), result.summary)
  check('error keeps data', result.data?.detail === '至少需要提供一个要修改的字段')
}

{
  const { result } = await callWith(getModels, {}, () => ({ status: 500, body: { detail: '配置读取失败' } }))
  check('get_models 500 surfaces as error', result.ok === false && result.summary.includes('500') && result.summary.includes('配置读取失败'), result.summary)
}

{
  const { result } = await callWith(getModels, {}, () => { throw new Error('ECONNREFUSED') })
  check('network failure is actionable', result.ok === false && result.summary.includes('ECONNREFUSED') && result.summary.includes('uvicorn server:app'), result.summary.slice(0, 80))
}

{
  const { result } = await callWith(getModels, {}, () => ({ status: 200, body: 'not-json' }))
  check('non-JSON body does not crash', result.ok === true && result.data?.raw === 'not-json', JSON.stringify(result.data))
}

// ---------------------------------------------------------------- 自定义端点
{
  const custom = collect({ endpoint: 'http://127.0.0.1:9999/' })
  const { calls } = await callWith(custom.get('langgraph_collab_get_models'), {}, () => ({ status: 200, body: SNAPSHOT }))
  check('trailing slash in endpoint is normalized', calls[0]?.url === 'http://127.0.0.1:9999/config/models', calls[0]?.url)
}

const failed = results.filter((r) => !r.ok)
console.log(`\n${results.length - failed.length}/${results.length} passed`)
process.exit(failed.length === 0 ? 0 : 1)
