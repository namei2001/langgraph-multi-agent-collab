// Offline check for the `stopped` terminal status on the plugin side.
//
// The backend now answers a stop decision with `status: "stopped"` instead of
// `done` (see backend/server.py::_format_done_response). Before that change the
// plugin rendered every terminal response through describeDone(), so a stopped
// run read as "协作链路已完成" with no artifact — indistinguishable from a real
// delivery. This file pins the new rendering and keeps `done` untouched.
import { apply } from './index.js'

const ENDPOINT = 'http://backend.test'

function collect(config = { endpoint: ENDPOINT }) {
  const registered = new Map()
  apply(
    {
      tools: {
        register: (def) => {
          registered.set(def.name, def)
          return () => registered.delete(def.name)
        },
      },
    },
    config,
  )
  return registered
}

const results = []
function check(label, ok, detail) {
  results.push({ label, ok })
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${ok || !detail ? '' : `  <- ${detail}`}`)
}

/** Drive the approve tool once with a scripted backend response. */
async function summaryForBackend(body, args = { thread_id: 'T', action: 'stop' }) {
  const tool = collect().get('langgraph_collab_approve')
  const original = globalThis.fetch
  globalThis.fetch = async () => ({
    ok: true,
    status: 200,
    async text() {
      return JSON.stringify(body)
    },
  })
  try {
    const result = await tool.execute(args, {})
    return result
  } finally {
    globalThis.fetch = original
  }
}

// ------------------------------------------------------------ stopped 终态
{
  const result = await summaryForBackend({
    status: 'stopped',
    result: null,
    report: null,
    stop_reason: 'human_approval: 人工在审批断点选择终止',
    force_stop: true,
  })
  const summary = result.summary ?? ''
  check('stopped 回显为已终止而非已完成', summary.includes('已终止') && !summary.includes('已完成'), summary)
  check('stopped 透出终止原因', summary.includes('人工在审批断点选择终止'), summary)
  check('stopped 提示这不是跑完', summary.includes('不是流程跑完'), summary)
  check('stopped 状态字原样保留', result.status === 'stopped', String(result.status))
  // stop 不触发有界短轮询：动作不改计划版本，多读几次也读不出新结论
  check('stopped 不进入轮询路径', !summary.includes('核查轨迹'), summary)
}

// 终止前已有半成品时如实带出
{
  const result = await summaryForBackend(
    { status: 'stopped', result: 'PARTIAL', stop_reason: 'r' },
  )
  const summary = result.summary ?? ''
  check('stopped 带出终止时已有产物', summary.includes('PARTIAL'), summary)
}

// ------------------------------------------------------------ done 不受影响
{
  const result = await summaryForBackend({
    status: 'done',
    result: 'ART_V1',
    report: { logs: 'LOG', verification_passed: true, remaining_errors: '' },
  })
  const summary = result.summary ?? ''
  check('done 仍是已完成', summary.includes('协作链路已完成'), summary)
  check('done 不出现终止文案', !summary.includes('已终止'), summary)
  check('done 状态字不变', result.status === 'done', String(result.status))
}

// ------------------------------------------------- stopped 出现在状态枚举说明里
{
  const tool = collect().get('langgraph_collab_approve')
  // 输出 schema 上的枚举说明必须与后端实际返回值一致，否则读文档的人会以为
  // 终止也是一个 `done`。
  const described = JSON.stringify(tool?.output?.schema ?? {})
  check('status 说明包含 stopped', described.includes('stopped'), described.slice(0, 200))
}

const failed = results.filter((r) => !r.ok)
console.log(`\n${results.length - failed.length}/${results.length} passed`)
process.exit(failed.length === 0 ? 0 : 1)
