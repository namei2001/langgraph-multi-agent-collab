// 用 DSH 自己的校验函数验证插件声明的 schema，避免"装上才发现 schema 不合法"。
//
// 这里 import 的是安装目录里真实的 dsh-tools 构建产物（不是替身），
// 所以 assertSupportedJsonSchema 的判断与运行时一致。
// 注意：源码 src/*.ts 不能直接 import（node 拒绝 node_modules 下的类型剥离），
// 必须走 package 的 lib 产物。
//
// 关于 defineTool：它是宿主给"作者友好写法"用的入口，parameters 收的是
// value-schema DSL（`{ 字段: { type, required: true } }`），不是 JSON Schema；
// 而 tools.register 收的是 JSON Schema，本插件按 register 的形态写，所以
// defineTool 这条路必然报 `parameters.type must be a value schema object`。
// 那是写法差异，不是缺陷 —— 因此这里只做信息性提示，不计入失败。
import path from 'node:path'
import { readFile } from 'node:fs/promises'
import { pathToFileURL } from 'node:url'

const installDir = process.env.DSH_INSTALL_DIR
if (!installDir) {
  console.error('缺少 DSH_INSTALL_DIR 环境变量')
  process.exit(2)
}
const toolsLib = path.join(installDir, '..', 'dsh-tools', 'lib', 'index.js')
const { assertSupportedJsonSchema } = await import(pathToFileURL(toolsLib).href)

const { apply } = await import('./index.js')

const defs = []
apply({ tools: { register: (d) => { defs.push(d); return () => {} } } }, { endpoint: 'http://127.0.0.1:8010' })

let failures = 0
const check = async (name, fn) => {
  try {
    await fn()
    console.log(`PASS ${name}`)
  } catch (error) {
    failures += 1
    console.log(`FAIL ${name} — ${error?.message ?? error}`)
  }
}

console.log(`注册了 ${defs.length} 个工具`)
for (const def of defs) {
  await check(`${def.name}: output.schema 合法`, () => assertSupportedJsonSchema(def.output.schema))
  await check(`${def.name}: parameters 合法`, () => assertSupportedJsonSchema(def.parameters))
  await check(`${def.name}: output.render 是函数`, () => {
    if (typeof def.output.render !== 'function') throw new Error('缺少 render')
  })
  await check(`${def.name}: execute 是函数`, () => {
    if (typeof def.execute !== 'function') throw new Error('缺少 execute')
  })
  await check(`${def.name}: 有 description`, () => {
    if (typeof def.description !== 'string' || !def.description.trim()) throw new Error('缺少 description')
  })
  // 必填项必须和 properties 对齐，否则模型传参会被运行时拒绝。
  await check(`${def.name}: required 都在 properties 里`, () => {
    const props = def.parameters?.properties ?? {}
    for (const key of def.parameters?.required ?? []) {
      if (!(key in props)) throw new Error(`required 里的 ${key} 不在 properties 中`)
    }
  })
  // defineTool 走的是另一套 DSL，这里只确认它"确实拒绝 JSON Schema 形态"，
  // 以免将来某次升级把两条路悄悄合并而我们没察觉。
  try {
    const { defineTool } = await import(pathToFileURL(toolsLib).href)
    defineTool({ name: def.name, description: def.description, parameters: def.parameters, output: def.output, execute: def.execute })
    console.log(`INFO ${def.name}: defineTool 也接受了 JSON Schema 形态（DSH 可能已合并两套 DSL）`)
  } catch (error) {
    console.log(`INFO ${def.name}: defineTool 走 value-schema DSL，必然拒绝 JSON Schema 形态（预期）`)
  }
}

// 插件的 action 枚举必须与后端 ApproveRequest.action 的 Literal 完全一致。
// 两边各自演进时最容易漏改一处：后端加了值、插件没加，模型就会被 JSON Schema
// 挡在门外（表现为"这个动作明明支持却发不出去"）。这里直接读源码对齐。
await check('approve.action 枚举与 backend Literal 一致', async () => {
  const serverPath = path.join(import.meta.dirname, '..', 'langgraph-collab', 'backend', 'server.py')
  const source = await readFile(serverPath, 'utf8')
  const classAt = source.indexOf('class ApproveRequest')
  if (classAt < 0) throw new Error('server.py 里找不到 ApproveRequest')
  const literalAt = source.indexOf('Literal[', classAt)
  const closeAt = source.indexOf(']', literalAt)
  if (literalAt < 0 || closeAt < 0) throw new Error('ApproveRequest 里找不到 action 的 Literal')
  const backend = [...source.slice(literalAt, closeAt).matchAll(/"([a-z_]+)"/g)].map((m) => m[1])
  const approve = defs.find((d) => d.name === 'langgraph_collab_approve')
  const plugin = approve?.parameters?.properties?.action?.enum ?? []
  const onlyBackend = backend.filter((v) => !plugin.includes(v))
  const onlyPlugin = plugin.filter((v) => !backend.includes(v))
  if (backend.length === 0) throw new Error('没有从 backend 解析出任何 action 值')
  if (onlyBackend.length || onlyPlugin.length) {
    throw new Error(`backend 有而插件缺 [${onlyBackend}]；插件有而 backend 缺 [${onlyPlugin}]`)
  }
})

// 后端 ModelPatchRequest 声明的字段必须与插件 set_model 暴露的字段完全一致：
// 两边各自演进时漏一个字段，模型就会传不出去或被后端 422 拒绝。
// 这里直接解析 server.py 的类定义取字段名（`name: Optional[...]` 形式的行开头），
// 而不是维护第二份手工清单。
await check('set_model 字段与 backend ModelPatchRequest 一致', async () => {
  const serverPath = path.join(import.meta.dirname, '..', 'langgraph-collab', 'backend', 'server.py')
  const source = await readFile(serverPath, 'utf8')
  const classAt = source.indexOf('class ModelPatchRequest')
  if (classAt < 0) throw new Error('server.py 里找不到 ModelPatchRequest')
  const bodyStart = source.indexOf('\n', classAt)
  // 类体到下一个顶层 class/def 之前（缩进的字段定义都属于这个类）。
  const rest = source.slice(bodyStart)
  const nextTop = rest.search(/\n(?:class |def |async def )/)
  const body = nextTop >= 0 ? rest.slice(0, nextTop) : rest
  const fields = [...body.matchAll(/^    ([a-z_][a-z0-9_]*)\s*:/gm)].map((m) => m[1])
  if (fields.length === 0) throw new Error('没有从 ModelPatchRequest 解析出任何字段')
  const setModel = defs.find((d) => d.name === 'langgraph_collab_set_model')
  const plugin = Object.keys(setModel?.parameters?.properties ?? {})
  const onlyBackend = fields.filter((v) => !plugin.includes(v))
  const onlyPlugin = plugin.filter((v) => !fields.includes(v))
  if (onlyBackend.length || onlyPlugin.length) {
    throw new Error(`backend 有而插件缺 [${onlyBackend}]；插件有而 backend 缺 [${onlyPlugin}]`)
  }
  const effort = setModel?.parameters?.properties?.reasoning_effort?.enum ?? []
  if (!effort.includes('')) throw new Error('set_model reasoning_effort 枚举缺少空串（清除语义）')
})

// langgraph_collab_retry：注册、参数、端点与输出 schema 都要真实可用。
await check('retry 工具已注册且参数/端点正确', async () => {
  const retry = defs.find((d) => d.name === 'langgraph_collab_retry')
  if (!retry) throw new Error('未注册 langgraph_collab_retry')
  const props = retry.parameters?.properties ?? {}
  const required = retry.parameters?.required ?? []
  if (!props.thread_id) throw new Error('retry 缺少 thread_id 参数')
  if (!required.includes('thread_id')) throw new Error('retry 的 thread_id 必须是必填')
  if (!props.message) throw new Error('retry 缺少可选 message 参数')
  if (required.includes('message')) throw new Error('retry 的 message 必须是可选')
  await assertSupportedJsonSchema(retry.parameters)
  await assertSupportedJsonSchema(retry.output.schema)
  // 端点与请求方法：替身 fetch 跑一次 execute，断言 POST /retry 与请求体。
  const original = globalThis.fetch
  const calls = []
  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url, method: init.method ?? 'GET', body: init.body })
    return {
      ok: true,
      status: 200,
      async text() {
        return JSON.stringify({ status: 'pending_approval', thread_id: 'T' })
      },
    }
  }
  try {
    await retry.execute({ thread_id: 'T' }, {})
  } finally {
    globalThis.fetch = original
  }
  if (calls.length !== 1) throw new Error(`retry 应只发 1 次请求，实际 ${calls.length}`)
  if (calls[0].method !== 'POST' || !calls[0].url.endsWith('/retry')) {
    throw new Error(`retry 端点应为 POST /retry，实际 ${calls[0].method} ${calls[0].url}`)
  }
  const sent = JSON.parse(calls[0].body ?? '{}')
  if (sent.thread_id !== 'T' || 'message' in sent) {
    throw new Error(`retry 请求体应按传入字段发送，实际 ${calls[0].body}`)
  }
})

console.log(failures === 0 ? '\n全部通过' : `\n${failures} 项失败`)
process.exit(failures === 0 ? 0 : 1)
