/**
 * Host half of the LangGraph collaboration bundle.
 *
 * Exposes the Python FastAPI service (Gemini plan → GPT review → human approval →
 * DeepSeek execute → GPT refine → DeepSeek fix) as seven Agent tools:
 *
 * - `langgraph_collab_submit` starts a run and returns either the finished
 *   artifact or the approval payload that the run stopped on.
 * - `langgraph_collab_approve` resumes that run with a staged decision.
 * - `langgraph_collab_retry` resumes a thread left mid-call on a non-interrupt
 *   work node (no human decision pending).
 * - `langgraph_collab_stop` terminates a run without touching any model.
 * - `langgraph_collab_state` reports where a thread currently stands.
 * - `langgraph_collab_get_models` reports which model each role currently uses.
 * - `langgraph_collab_set_model` switches one role's model and hot-reloads it.
 *
 * All tools talk to the backend over HTTP so this bundle needs no dependency on
 * DSH packages and no child process of its own.
 */

/** Which HTTP endpoints the tools call. */
const ENDPOINTS = {
  submit: '/submit',
  approve: '/approve',
  retry: '/retry',
  stop: '/stop',
  state: '/state',
  models: '/config/models',
}

/**
 * Bounded re-read of `/state` after a `revise_partial` decision.
 *
 * Why bounded: the approve request itself already blocks on the graph, so a
 * re-read is only needed to learn what the backend actually did when the
 * request came back ambiguous (a client-side `fetch failed` while the server
 * kept running, a gateway 502, or a slow planner). Unbounded polling would
 * turn one slow re-plan into a long block, which is exactly the failure mode
 * these three constants exist to prevent.
 *
 * `maxAttempts: 3` means at most three GETs, never more, whatever happens.
 * The first attempt is immediate; later ones wait `intervalMs`.
 */
const BOUNDED_POLL = { maxAttempts: 3, intervalMs: 800 }

/** Resolve after `ms`, rejecting early if the caller aborts. */
function sleep(ms, signal) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(resolve, ms)
    if (signal && typeof signal.addEventListener === 'function') {
      signal.addEventListener(
        'abort',
        () => {
          clearTimeout(timer)
          reject(new Error('aborted'))
        },
        { once: true },
      )
    }
  })
}

/** Human-readable stage names; unknown stages fall back to the raw id. */
const STAGE_LABELS = {
  gemini_plan: 'Gemini 规划',
  gpt_review: 'GPT 审核',
  human_approval: '人工审批',
  deepseek_execute: 'DeepSeek 执行',
  gpt_refine: 'GPT 优化',
  deepseek_fix: 'DeepSeek 修复',
  human_escalation: '人工介入（归因挂起）',
  retry_exhausted_interrupt: '人工介入（修复预算耗尽）',
  plan_budget_interrupt: '人工介入（规划预算耗尽）',
}

/**
 * 断点载荷里的 `stage` → 语义标签键的别名表。
 *
 * 后端有两类断点复用了别的节点的 stage，靠载荷里的独有字段区分：
 *
 * - 规划预算耗尽（`make_plan_budget_interrupt_node`）发 `stage="human_approval"`
 *   外加独有字段 `requested_action`；
 * - 修复预算耗尽（`retry_exhausted_interrupt_node`）发 `stage="gpt_refine"`
 *   （该节点本体的 interrupt 原样沿用上级阶段名），载荷里没有专属标记。
 *
 * 这里的映射只在 `describePending` 里用（即只在"真的停下了、等人工决策"时
 * 生效），所以 `gpt_refine` 作为断点阶段不会和普通进度事件混淆：普通
 * `gpt_refine` 只会出现在 progress 流里，不会出现在 pending_approval 里。
 */
const INTERRUPT_STAGE_ALIASES = {
  gpt_refine: 'retry_exhausted_interrupt',
}

/**
 * Canonical output for both tools: a small envelope plus the backend payload.
 *
 * `data` carries the untouched response body so the Agent can read fields the
 * summary does not mention (plan steps, review issues, the final artifact).
 */
const RESULT_SCHEMA = {
  type: 'object',
  properties: {
    ok: { type: 'boolean', description: 'Whether the backend accepted the request.' },
    status: {
      type: 'string',
      description:
        'done, stopped, pending_approval, models, updated, rechecked, or error. `models` is a configuration snapshot, `updated` is a finished model switch, `stopped` is a run terminated by a stop decision (no delivery), `rechecked` is a read-only state re-read after an ambiguous approve, and a state query reports `ok` with the fields the backend returns.',
    },
    summary: { type: 'string', description: 'One-paragraph human-readable outcome.' },
    data: { type: 'object', description: 'Verbatim JSON body returned by the backend.' },
  },
  required: ['ok', 'status', 'summary'],
  additionalProperties: false,
}

/** Render the canonical envelope as the text the model reads. */
function renderResult(_args, value) {
  const summary = typeof value?.summary === 'string' ? value.summary : ''
  const status = typeof value?.status === 'string' ? value.status : 'unknown'
  return [{ type: 'text', text: `[${status}] ${summary}`.trim() }]
}

/** Join the configured base URL with one endpoint path. */
function endpointUrl(config, path) {
  const base = String(config?.endpoint ?? 'http://127.0.0.1:8000').replace(/\/+$/, '')
  return base + path
}

/** Render a plan step list into one line per step. */
function describeSteps(plan) {
  const steps = Array.isArray(plan?.steps) ? plan.steps : []
  return steps.map((step) => {
    const id = step?.step_id ?? '?'
    const text = step?.step ?? ''
    return `  - ${id}: ${text}`
  })
}

/** Turn one interrupt payload into the text the user must decide on. */
function describePending(payload) {
  const rawStage = payload?.stage
  // 复用别的节点 stage 的断点，先归一到语义键再取标签与分支，
  // 否则会落进普通进度阶段的分支里（修复预算耗尽就吃过这个亏）。
  const stage = INTERRUPT_STAGE_ALIASES[rawStage] ?? rawStage
  const label = STAGE_LABELS[stage] ?? rawStage ?? '未知阶段'
  const lines = [`流程停在「${label}」，需要人工决策。`]

  if (stage === 'human_approval' && payload?.requested_action) {
    // 规划预算耗尽断点：后端复用 human_approval 的 stage 标签，但语义是
    // "计划改不动了，按现状执行还是追加规划预算"。载荷里独有 requested_action，
    // 用它区分，避免这里误显示成普通审批的「推荐动作：approve」。
    lines.push(`规划预算已用满（${payload.plan_iterations ?? '?'} 次），本轮的审批动作是 ${payload.requested_action}。`)
    const plan = payload.plan ?? {}
    if (plan.version) lines.push(`当前计划 v${plan.version}：${plan.goal ?? ''}`)
    lines.push('可选动作：execute（按当前计划执行）、replan（追加一轮规划预算继续改）、stop（终止交付）。')
  } else if (stage === 'human_approval') {
    const plan = payload.plan ?? {}
    const review = payload.review ?? {}
    lines.push(`计划 v${plan.version ?? '?'}：${plan.goal ?? ''}`)
    if (plan.approach) lines.push(`方案：${plan.approach}`)
    const steps = describeSteps(plan)
    if (steps.length) lines.push('步骤：', ...steps)
    const acceptance = Array.isArray(plan.acceptance) ? plan.acceptance : []
    if (acceptance.length) lines.push(`验收：${acceptance.join('；')}`)
    lines.push(
      `GPT 审核：${review.approved ? '通过' : '未通过'}（revision_scope=${review.revision_scope ?? '?'}）${review.summary ? ` — ${review.summary}` : ''}`,
    )
    const issues = Array.isArray(review.issues) ? review.issues : []
    for (const issue of issues) {
      lines.push(
        `  · [${issue?.severity ?? '?'}/${issue?.scope ?? '?'}] ${issue?.problem ?? ''} → ${issue?.suggestion ?? ''}`,
      )
    }
    lines.push(`推荐动作：${payload.recommended_action ?? 'approve'}`)
  } else if (stage === 'human_escalation') {
    // 复核判定「原始输入缺关键前提」：自动返工救不回来，只能人来补前提或改方向。
    lines.push('复核判定问题出在输入而不是执行：自动返工救不回来，需要人工决策。')
    if (payload.error_type) lines.push(`归因：${payload.error_type}`)
    if (payload.reason) lines.push(`核心问题：${payload.reason}`)
    if (payload.actionable_feedback) lines.push(`建议指令：${payload.actionable_feedback}`)
    lines.push(`已复核 ${payload.review_rounds ?? '?'} 轮，执行返工 ${payload.iterations ?? '?'} 次。`)
    lines.push(
      '可选动作：replan（补充前提后由规划层重做方案，可传 plan_mode）、retry（补充后按原方案继续执行，不再重新规划与审核）或 stop（终止交付）。',
    )
  } else if (stage === 'retry_exhausted_interrupt') {
    // 修复预算耗尽：后端既能加修复轮次，也能带着意见回规划层再改计划。
    // 只列 retry_more/stop 会把人引向"要么硬修要么放弃"，实测有效的中途
    // 改计划通路就被文案藏掉了。
    lines.push(`修复已达上限（${payload.iterations ?? '?'} 次），仍有未消化的报错。`)
    if (payload.error) lines.push(`最新报错：${payload.error}`)
    const patches = Array.isArray(payload.remaining_patches) ? payload.remaining_patches : []
    if (patches.length) lines.push(`待修补丁 ${patches.length} 个。`)
    lines.push(
      '可选动作：retry_more（追加修复轮次）、revise_partial（保留方向、回到规划层微调计划）、replan_full（回到规划层重做技术路径；replan 是它的别名）、stop（终止交付）。',
    )
    lines.push('其中 revise_partial / replan_full 会自动追加一轮规划预算，不需要另行申请。')
  }

  lines.push('确认后用 langgraph_collab_approve 提交决策。')
  return lines.join('\n')
}

/** Compose a readable summary for a finished run. */
function describeDone(body) {
  const report = body?.report ?? {}
  const lines = ['协作链路已完成。']
  const artifact = typeof body?.result === 'string' ? body.result : ''
  if (artifact) {
    const preview = artifact.length > 1200 ? `${artifact.slice(0, 1200)}\n…（已截断，完整产物见 data.result）` : artifact
    lines.push('产物：', preview)
  }
  if (report.verification_passed === false) lines.push('注意：修复自检未通过。')
  if (typeof report.remaining_errors === 'string' && report.remaining_errors.trim()) {
    lines.push(`残留报错：${report.remaining_errors}`)
  }
  return lines.join('\n')
}

/** Human-readable provider names; unknown providers fall back to the raw id. */
const PROVIDER_LABELS = {
  google: 'Google',
  openai: 'OpenAI 兼容',
  deepseek: 'DeepSeek',
}

/** Render one role's configuration on one line plus an indented detail block. */
function describeRole(role, view) {
  const provider = PROVIDER_LABELS[view?.provider] ?? view?.provider ?? '?'
  const name = view?.name ?? '?'
  const lines = [`- ${role}: ${name}（${provider}）`]
  if (view?.base_url) lines.push(`    端点：${view.base_url}`)
  if (view?.max_tokens != null) lines.push(`    max_tokens：${view.max_tokens}，temperature：${view.temperature ?? '?'}`)
  if (view?.reasoning_effort) lines.push(`    reasoning_effort：${view.reasoning_effort}`)
  if (view?.disable_thinking === true) lines.push('    disable_thinking：已开启（该角色不输出思考内容）')
  if (view?.request_timeout != null) lines.push(`    request_timeout：${view.request_timeout} 秒`)
  const envName = view?.api_key_env ?? '?'
  lines.push(
    view?.key_configured
      ? `    密钥：已就绪（${envName}）`
      : `    密钥：未就绪（缺环境变量 ${envName}，该角色调用会报「模型未配置」）`,
  )
  return lines
}

/** Compose a readable summary of the whole model configuration. */
function describeModels(snapshot) {
  const workflow = snapshot?.workflow ?? {}
  const roles = snapshot?.roles ?? {}
  const lines = ['当前模型配置：']
  for (const role of ['gemini', 'gpt', 'deepseek']) {
    if (roles[role]) lines.push(...describeRole(role, roles[role]))
  }
  lines.push(
    `规划上限 ${workflow.max_plan_iterations ?? '?'} 次、修复上限 ${workflow.max_iterations ?? '?'} 次。`,
  )
  if (snapshot?.config_path) lines.push(`配置文件：${snapshot.config_path}`)
  const missing = Object.entries(roles)
    .filter(([, view]) => view && view.key_configured === false)
    .map(([role, view]) => `${role}(${view.api_key_env})`)
  if (missing.length) lines.push(`未就绪的角色：${missing.join('、')}`)
  lines.push('切换用 langgraph_collab_set_model，改完立即生效，无需重启服务。')
  return lines.join('\n')
}

/** Compose a readable summary of one successful model switch. */
function describeModelUpdate(body) {
  const role = body?.role ?? '?'
  const changed = Array.isArray(body?.changed_fields) ? body.changed_fields : []
  const view = body?.models?.roles?.[role] ?? {}
  const lines = [`已切换角色 ${role} 的模型。`]
  if (changed.length) lines.push(`改动字段：${changed.join('、')}`)
  lines.push(...describeRole(role, view))
  lines.push(
    body?.hot_reloaded
      ? '已热生效：后续新提交的 /submit 立即使用新配置（无需重启）。'
      : '配置已写入，但热生效状态未知，请检查后端日志。',
  )
  const warnings = Array.isArray(body?.warnings) ? body.warnings : []
  for (const warning of warnings) lines.push(`注意：${warning}`)
  return lines.join('\n')
}

/**
 * POST one JSON body and normalize the response into the canonical envelope.
 *
 * Backend failures are reported as data rather than thrown away, so the Agent can
 * see the status code and the backend's own message (for example which API key is
 * missing) instead of only "request failed".
 */
async function requestJson(method, url, body, signal, fallbackStatus = 'done') {
  const init = { method, headers: { 'content-type': 'application/json' }, signal }
  if (body !== undefined) init.body = JSON.stringify(body)
  let response
  try {
    response = await fetch(url, init)
  } catch (error) {
    return {
      ok: false,
      status: 'error',
      summary: `请求 ${url} 失败：${error?.message ?? String(error)}。请确认协作后端已在运行（uvicorn server:app）。`,
      data: {},
    }
  }

  const text = await response.text()
  let parsed
  try {
    parsed = text ? JSON.parse(text) : {}
  } catch {
    parsed = { raw: text }
  }
  const data = parsed && typeof parsed === 'object' ? parsed : { value: parsed }

  if (!response.ok) {
    const detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data)
    return {
      ok: false,
      status: 'error',
      summary: `后端返回 ${response.status}：${detail}`,
      data,
    }
  }
  return { ok: true, status: typeof data.status === 'string' ? data.status : fallbackStatus, data }
}

/**
 * Compose a readable summary of one stop result.
 *
 * The three states a caller must not confuse: `requested` (the stop was
 * registered in-process, the current step is still running and the stop is not
 * yet persisted), `stopped` (the backend confirmed and persisted it), and
 * `persistence_failed` (the persistence failed — never report success).
 */
function describeStop(body) {
  const lines = []
  const stopStatus = typeof body?.stop_status === 'string' ? body.stop_status : ''
  if (body?.in_flight === true || stopStatus === 'requested') {
    lines.push(`已登记终止请求（线程 ${body?.thread_id ?? '?'}），当前步骤仍在执行，尚未确认停止。`)
    lines.push('此时 force_stop=true 只表示请求已受理，不是已持久化的终止状态。')
    lines.push('本轮会在下一个节点边界收尾并补写停止状态；可用 langgraph_collab_state 查看 stop_status 是否变为 stopped。')
    lines.push('本次终止没有触发任何上游模型调用。')
    return lines.join('\n')
  }
  if (stopStatus === 'persistence_failed') {
    lines.push(`线程 ${body?.thread_id ?? '?'} 的停止状态补写失败（persistence_failed），不能视为已停止。`)
    lines.push('请用 langgraph_collab_state 查看 stop_error 详情后处理。')
    const error = body?.stop_error && typeof body.stop_error === 'object' ? body.stop_error : {}
    const detail = [error.type, error.summary]
      .filter((part) => typeof part === 'string' && part)
      .join(': ')
    if (detail) lines.push(`补写错误摘要：${detail}`)
    return lines.join('\n')
  }
  if (body?.already_stopped) {
    lines.push(`线程 ${body?.thread_id} 此前已终止，本次为幂等重入。`)
  } else {
    lines.push(`已终止线程 ${body?.thread_id ?? '?'}。`)
  }
  if (stopStatus === 'stopped') lines.push('后端已确认停止并持久化。')
  const released = Array.isArray(body?.released_from) ? body.released_from : []
  if (released.length) lines.push(`释放的断点：${released.join('、')}`)
  const next = Array.isArray(body?.next) ? body.next : []
  lines.push(
    next.length
      ? `注意：线程仍有待执行节点（${next.join('、')}），force_stop 会在下一个节点边界收尾。`
      : '线程已无待执行节点（停止已完全落地）。',
  )
  lines.push('本次终止没有触发任何上游模型调用。')
  return lines.join('\n')
}

/**
 * Single-word classification of a `/state` snapshot.
 *
 * `next` empty + `approval_stage: "unknown"` is a thread that has no record or
 * was never initialized — not a finished workflow. A thread only counts as
 * completed when it has real state and no pending nodes.
 */
function classifyState(body) {
  const next = Array.isArray(body?.next) ? body.next : []
  const stage = typeof body?.approval_stage === 'string' ? body.approval_stage : 'unknown'
  const running = body?.running === true
  if (next.length === 0 && stage === 'unknown') return 'unknown'
  if (running) return 'running'
  if (stage === 'awaiting_human' || body?.pending_approval === true) return 'awaiting_human'
  if (next.length === 0) return stage === 'stopped' ? 'stopped' : 'completed'
  if (stage === 'stopped') return 'stopped'
  return 'idle'
}

/**
 * Compose a readable summary of one `/state` snapshot.
 *
 * The three fields a caller usually needs to tell apart are spelled out in words
 * rather than left as booleans: whether a request is still driving the graph
 * (`running`), whether the thread is parked on a human breakpoint
 * (`pending_approval`), and which node it would continue at (`next`).
 */
function describeState(body) {
  const stage = typeof body?.approval_stage === 'string' ? body.approval_stage : 'unknown'
  const next = Array.isArray(body?.next) ? body.next : []
  const state = classifyState(body)
  const lines = [`线程 ${body?.thread_id ?? '?'} 当前阶段：${stage}。`]
  const stateLabels = {
    unknown: '无记录或尚未初始化',
    running: '运行中（有请求正在驱动图）',
    awaiting_human: '等待人工决策（用 langgraph_collab_approve 提交决策）',
    completed: '已完成（流程已到达终态）',
    stopped: '已终止（force_stop 已生效）',
    idle: '空闲（停在非人工节点，没有请求在驱动图）',
  }
  lines.push(`线程状态：${stateLabels[state] ?? state}`)
  lines.push(
    next.length
      ? `待执行节点：${next.join('、')}（${STAGE_LABELS[next[0]] ?? next[0]} 起）`
      : state === 'unknown'
        ? '待执行节点：无 — 无记录或尚未初始化（可用 langgraph_collab_submit 发起新任务）'
        : '待执行节点：无（流程已结束，要开新任务请用 langgraph_collab_submit）',
  )
  lines.push(
    body?.running === true
      ? '运行中：是（有请求正在驱动图，此时不要重复提交或重复审批）'
      : '运行中：否',
  )
  lines.push(
    body?.pending_approval === true
      ? '等待人工决策：是（用 langgraph_collab_approve 提交决策）'
      : '等待人工决策：否',
  )
  const stopStatus = typeof body?.stop_status === 'string' ? body.stop_status : ''
  if (stopStatus === 'requested') {
    lines.push('停止请求：已登记，当前步骤仍在执行，尚未确认停止。')
  } else if (stopStatus === 'stopped') {
    lines.push('停止请求：后端已确认停止并持久化。')
  } else if (stopStatus === 'persistence_failed') {
    lines.push('停止请求：停止状态补写失败（persistence_failed），不能视为已停止。')
    const error = body?.stop_error && typeof body.stop_error === 'object' ? body.stop_error : {}
    const detail = [error.type, error.summary]
      .filter((part) => typeof part === 'string' && part)
      .join(': ')
    if (detail) lines.push(`补写错误摘要：${detail}`)
  }

  const values = body?.values && typeof body.values === 'object' ? body.values : {}
  const plan = values.plan
  if (plan && typeof plan === 'object') {
    lines.push(`计划 v${plan.version ?? '?'}：${plan.goal ?? ''}`)
  }
  const review = values.review
  if (review && typeof review === 'object') {
    lines.push(
      `最近审核：${review.approved ? '通过' : '未通过'}${review.summary ? ` — ${review.summary}` : ''}`,
    )
  }
  if (typeof values.plan_iterations === 'number') {
    lines.push(`规划已用 ${values.plan_iterations} 次` + (typeof values.iterations === 'number' ? `，执行返工 ${values.iterations} 次。` : '。'))
  }
  if (typeof values.force_stop === 'boolean' && values.force_stop) {
    lines.push('该线程已被终止（force_stop=True），不会继续交付。')
  }
  return lines.join('\n')
}

/** POST one JSON body (kept as a thin alias so existing calls read naturally). */
function postJson(url, body, signal) {
  return requestJson('POST', url, body, signal)
}

/** Read one thread's state snapshot. */
function getJson(url, signal, fallbackStatus = 'done') {
  return requestJson('GET', url, undefined, signal, fallbackStatus)
}

/** The `plan.version|plan_iterations` pair a re-read is compared against. */
function planSignature(values) {
  const plan = values?.plan
  const version = plan && typeof plan.version === 'number' ? plan.version : null
  const iterations = typeof values?.plan_iterations === 'number' ? values.plan_iterations : null
  return `${version ?? '-'}|${iterations ?? '-'}`
}

/** One GET of `/state`, reduced to the few fields a re-read needs. */
function readSnapshot(data) {
  const values = data?.values && typeof data.values === 'object' ? data.values : {}
  return {
    next: Array.isArray(data?.next) ? data.next : [],
    approvalStage: typeof data?.approval_stage === 'string' ? data.approval_stage : 'unknown',
    stopStatus: typeof data?.stop_status === 'string' ? data.stop_status : '',
    // `running` comes straight from the backend's ``thread_busy`` view: while it is
    // true some request is still driving the graph, so `next` is a moving target and
    // must not be read as "the run has left the planning stage".
    running: data?.running === true,
    planSignature: planSignature(values),
    planVersion:
      values?.plan && typeof values.plan.version === 'number' ? values.plan.version : null,
    reviewSummary: typeof values?.review?.summary === 'string' ? values.review.summary : '',
  }
}

/**
 * Nodes that still belong to the planning phase.
 *
 * `approve` with a re-planning action re-enters this chain, so a snapshot sitting
 * on one of these is not evidence that the run left `gemini_plan` — it may simply
 * be one hop later in the same plan/review cycle.
 */
const PLANNING_NODES = ['gemini_plan', 'gpt_review', 'human_approval']

/**
 * Whether a snapshot still describes the planning phase, so a re-read should go on.
 *
 * Two independent signals keep this honest:
 * - `running`: the backend says a request is still driving this graph, so `next`
 *   is only the seam of the moment (a re-planning run passes through gpt_review
 *   and human_approval before it produces a new plan version);
 * - `next` listing a planning node: even after the run settles, sitting on the
 *   planning chain is not "left the planning stage".
 */
function stillInPlanning(snapshot) {
  if (!snapshot) return false
  if (snapshot.running) return true
  return snapshot.next.some((node) => PLANNING_NODES.includes(node))
}

/**
 * Bounded re-read of `/state` after an ambiguous request.
 *
 * Why bounded: the request that triggered this read already waits on the graph,
 * so a re-read exists only to learn what the backend really did when the
 * request came back ambiguous — a client-side `fetch failed` while the server
 * kept running, or a slow request. Unbounded polling would turn one slow call
 * into a long block, which is precisely what these limits exist to prevent.
 *
 * Hard cap: `maxAttempts` GETs, never more. The first read is immediate; later
 * ones wait `intervalMs`. Every exit is recorded with its reason so the caller
 * can report "查了 N 次，因为 X 停" instead of guessing.
 *
 * Phases:
 * - `replan` (revise_partial / replan_full / replan): the run re-enters the
 *   planning chain; exits on awaiting_human / new plan version / leaving the
 *   planning nodes.
 * - `execute` (approve / retry_more / execute / retry after a transport
 *   failure): exits on awaiting_human / terminal (`next` empty and not
 *   running), keeps reading while the backend reports `running`, and never
 *   labels execution as a planning stall.
 * - `submit` (submit after a transport failure): same terminal/running view as
 *   `execute`, plus an `unknown` exit for a thread that has no state yet.
 *
 * The legacy 4th-argument `baseline` string signature is kept working through
 * an explicit adapter: a string/null baseline means `phase: 'replan'`.
 */
async function pollStateBounded(url, threadId, signal, options) {
  const opts =
    options && typeof options === 'object'
      ? { phase: options.phase ?? 'replan', baseline: options.baseline ?? null }
      : { phase: 'replan', baseline: options ?? null }
  const phase = opts.phase
  const baseline = opts.baseline
  const reads = []
  let snapshot = null
  let stopReason = 'exhausted'

  for (let attempt = 1; attempt <= BOUNDED_POLL.maxAttempts; attempt += 1) {
    if (attempt > 1) {
      await sleep(BOUNDED_POLL.intervalMs, signal)
    }
    const result = await getJson(`${url}/${encodeURIComponent(threadId)}`, signal)
    if (!result.ok) {
      // 读状态本身失败：不重试，如实报"无法核实"，绝不在读不通时继续加码。
      reads.push({ attempt, error: result.summary, stopReason: 'state_read_failed' })
      stopReason = 'state_read_failed'
      break
    }
    snapshot = readSnapshot(result.data)
    reads.push({ attempt, ...snapshot })

    if (snapshot.approvalStage === 'awaiting_human') {
      stopReason = 'awaiting_human'
      break
    }
    if (phase === 'replan') {
      if (baseline && snapshot.planSignature !== baseline) {
        stopReason = 'new_plan'
        break
      }
      if (stillInPlanning(snapshot)) {
        // 阶段判定只看"是否还在规划链上"：后端 running=true 说明这一轮还在跑图，
        // next 只是此刻的接缝；而重新规划会让图从 gemini_plan 走到 gpt_review /
        // human_approval，停在那些节点同样属于规划阶段。两种情况都继续读，
        // 不能读成"已经离开规划阶段"——那正是 approve 超时后最容易被误报的一句。
        continue
      }
      // 既没停在人工断点、也不在规划链上、还没有请求在驱动它：说明它已经离开
      // 规划阶段（走到执行、收尾或自动收敛），再读也读不出新结论。
      stopReason = 'left_gemini_plan'
      break
    }
    // execute / submit：执行阶段没有"规划是否还在跑"的概念，只关心它停在哪、
    // 是否还在驱动、以及是否到达终态。
    if (snapshot.stopStatus === 'stopped' || snapshot.approvalStage === 'stopped') {
      stopReason = 'stopped'
      break
    }
    if (!snapshot.running && snapshot.next.length === 0) {
      // execute 阶段按契约只认"不再运行且无待执行节点"即终态；submit 阶段还要
      // 区分"线程从未初始化"（unknown）和"已完成"。
      stopReason = phase === 'submit' && snapshot.approvalStage === 'unknown' ? 'unknown' : 'completed'
      break
    }
    if (snapshot.running) {
      continue
    }
    // 没在跑、也有待执行节点、又不是人工断点：线程停在某个工作节点上，
    // 再读下去状态不会自己变化。
    stopReason = 'idle'
    break
  }

  return { attempts: reads.length, reads, snapshot, stopReason }
}

/** Render the bounded re-read outcome, including the exact read count. */
function describeRecheck(poll, approveFailure, phase = 'replan') {
  const lines = []
  const cap = BOUNDED_POLL.maxAttempts
  if (approveFailure) {
    const label = phase === 'submit' ? '提交请求' : '审批请求'
    lines.push(`${label}未拿到确定结果：${approveFailure}`)
    lines.push(`随后只读核查 /state ${poll.attempts} 次（上限 ${cap} 次），未做任何重试提交。`)
  } else {
    lines.push(`只读核查 /state ${poll.attempts} 次（上限 ${cap} 次）。`)
  }

  const reasons =
    phase === 'replan'
      ? {
          awaiting_human: '已到达人工审批断点',
          new_plan: '已产出新的计划版本',
          left_gemini_plan: '已离开 gemini_plan 阶段',
          // 查满时的措辞跟着快照走：`next` 仍在 planning 链表头时照旧说 gemini_plan，
          // 停在规划链的其它节点（或仍在 running）时说"规划阶段"，不把人在 gpt_review
          // 的情况说成还在 gemini_plan。
          exhausted:
            poll.snapshot?.next?.includes('gemini_plan') ?? false
              ? `已查满 ${cap} 次仍停在 gemini_plan`
              : `已查满 ${cap} 次仍停留在规划阶段`,
          state_read_failed: '读取状态失败，无法核实',
        }
      : {
          awaiting_human: '已到达人工审批断点',
          completed: '流程已到达终态',
          stopped: '线程已被终止',
          idle: '线程未在运行，停在非人工工作节点（没有请求在驱动它）',
          unknown: '无记录或尚未初始化（可用 langgraph_collab_submit 发起新任务）',
          exhausted: `已查满 ${cap} 次，后端仍在后台执行工作节点（可用 langgraph_collab_state 查看进展）`,
          state_read_failed: '读取状态失败，无法核实',
        }
  lines.push(`停止原因：${reasons[poll.stopReason] ?? poll.stopReason}`)

  const snapshot = poll.snapshot
  if (snapshot) {
    const where = snapshot.next.length ? snapshot.next.join('、') : '无待执行节点'
    lines.push(`当前待执行节点：${where}`)
    lines.push(`当前阶段：${snapshot.approvalStage}`)
    if (snapshot.planVersion !== null) lines.push(`当前计划版本：v${snapshot.planVersion}`)
    if (snapshot.reviewSummary) lines.push(`最新评审结论：${snapshot.reviewSummary}`)
  } else {
    lines.push('未读到可用状态快照，请用 langgraph_collab_state 复查该线程。')
  }
  const trail = poll.reads
    .map((read) =>
      read.error
        ? `#${read.attempt} 读取失败`
        : `#${read.attempt} ${read.approvalStage}/${read.planSignature}`,
    )
    .join(' → ')
  if (trail) lines.push(`核查轨迹：${trail}`)
  return lines.join('\n')
}

/** Describe a terminal run that ended because a stop decision was honoured. */
function describeStopped(body) {
  const lines = ['协作链路已终止（未交付产物）。']
  const reason = typeof body?.stop_reason === 'string' ? body.stop_reason.trim() : ''
  if (reason) lines.push(`终止原因：${reason}`)
  const artifact = typeof body?.result === 'string' ? body.result : ''
  // 终止前若已经跑出过产物，如实带出来：那可能是半成品，但也可能是唯一线索。
  if (artifact) {
    const preview = artifact.length > 1200 ? `${artifact.slice(0, 1200)}\n…（已截断，完整内容见 data.result）` : artifact
    lines.push('终止时的产物：', preview)
  }
  lines.push('这是人工或控制面的终止决策，不是流程跑完。要重新交付请另起一个 thread_id。')
  return lines.join('\n')
}

/** Decide what to say about one successful backend response. */
function summarizeSuccess(status, data) {
  let text
  if (status === 'pending_approval') {
    const payload = data?.payload ?? (Array.isArray(data?.payloads) ? data.payloads[0] : undefined) ?? {}
    text = describePending(payload)
  } else if (status === 'done') text = describeDone(data)
  else if (status === 'stopped') text = describeStopped(data)
  else text = JSON.stringify(data)
  return `${text}${describeGates(data)}`
}

/**
 * 门禁回显：后端只在"这次调用真的碰过门禁"时才带 ``gates``。
 *
 * 撤销未命中必须显式提醒——"以为撤掉了、其实那条约束还在提示词里"是最容易在
 * 后续轮次里误导人的状态，沉默比报错更贵。
 */
function describeGates(data) {
  const gates = data?.gates
  if (!gates || typeof gates !== 'object') return ''
  const lines = []
  if (gates.gate_miss) {
    const missed = Array.isArray(gates.unmatched_gates) ? gates.unmatched_gates : []
    lines.push(`⚠ 有门禁撤销目标未命中，这些约束仍然生效：${missed.join('；')}`)
  }
  if (gates.gate_feedback) lines.push(`门禁：${gates.gate_feedback}`)
  else if (Array.isArray(gates.removed_gates) && gates.removed_gates.length) {
    lines.push(`门禁：已撤销 ${gates.removed_gates.length} 条`)
  }
  return lines.length ? `\n${lines.join('\n')}` : ''
}

export const inject = ['tools']

// 供离线自检使用（打包器忽略具名导出之外的符号）
export { describeGates }

export function apply(ctx, config) {
  ctx.tools.register({
    name: 'langgraph_collab_submit',
    description:
      'Hand a task to the Gemini→GPT→DeepSeek collaboration chain. The run prepares a plan, has it reviewed, then stops for human approval; the returned summary shows the plan, the review issues and the recommended decision. Approve it with langgraph_collab_approve.',
    parameters: {
      type: 'object',
      properties: {
        thread_id: {
          type: 'string',
          description: 'Unique id for this task; reuse it when approving or resuming later.',
        },
        message: { type: 'string', description: 'What the task should accomplish.' },
      },
      required: ['thread_id', 'message'],
      additionalProperties: false,
    },
    output: { schema: RESULT_SCHEMA, render: renderResult },
    async execute(args, exec) {
      const result = await postJson(
        endpointUrl(config, ENDPOINTS.submit),
        { thread_id: args.thread_id, message: args.message },
        exec?.signal,
      )
      // 传输层失败（fetch failed / 连接中途断开）不能证明提交没生效：后端可能
      // 仍在跑这把线程。只读核查一次状态，绝不自动重复 /submit。
      const transportFailure = !result.ok && Object.keys(result.data ?? {}).length === 0
      if (transportFailure) {
        const poll = await pollStateBounded(
          endpointUrl(config, ENDPOINTS.state),
          args.thread_id,
          exec?.signal,
          { phase: 'submit' },
        )
        return {
          ok: true,
          status: 'rechecked',
          data: { thread_id: args.thread_id, submitted: false, poll },
          summary: describeRecheck(poll, result.summary, 'submit'),
        }
      }
      if (!result.ok) return result
      return { ...result, summary: summarizeSuccess(result.status, result.data) }
    },
  })

  ctx.tools.register({
    name: 'langgraph_collab_approve',
    description:
      'Resume a collaboration run that is waiting for a decision. Use approve to execute the plan as-is, revise_partial when the direction is right but steps need adjustment, replan_full when the technical path is wrong. When the run stops on stage human_escalation (the reviewer attributed the failure to the input rather than the execution), answer with replan to have the planner redo the approach, retry to re-run the current plan unchanged, or stop to end the run. When it reports that fix attempts are exhausted, either add fix rounds with retry_more, send it back to planning with revise_partial or replan_full (both add one planning round automatically), or stop. When it reports that the planning budget is used up, use execute to run the current plan as-is, replan for one more planning round, or stop.',
    parameters: {
      type: 'object',
      properties: {
        thread_id: { type: 'string', description: 'The thread_id returned by langgraph_collab_submit.' },
        action: {
          type: 'string',
          enum: ['approve', 'revise_partial', 'replan_full', 'retry_more', 'stop', 'replan', 'retry', 'execute'],
          description:
            'approve runs the plan; revise_partial keeps the direction and adjusts steps; replan_full discards the direction and replans; retry_more adds fix rounds after the limit; stop ends the run; replan (human_escalation only) redoes the plan after you supply the missing input; retry (human_escalation only) re-runs the current plan without replanning; execute (plan_budget_interrupt only) runs the current plan as-is after the planning budget is used up.',
        },
        comment: {
          type: 'string',
          description:
            'Why this decision was made and what to change. revise_partial and replan_full require it. For retry_more, a number of extra rounds is read from extra_retries.',
        },
        extra_retries: {
          type: 'number',
          description: 'With retry_more, how many extra fix rounds to allow. Defaults to 1.',
        },
        plan_mode: {
          type: 'string',
          enum: ['partial', 'full'],
          description:
            'With replan on a human_escalation stop: partial adjusts the existing approach, full discards it and reworks the technical path. Defaults to partial.',
        },
        gate_action: {
          type: 'string',
          enum: ['add', 'remove', 'clear'],
          description:
            'What to do with the run\u2019s active gates (the approved constraints every later step must obey). Default add = merge new_gates in and keep everything else. remove drops only the named gates and reports anything it could not match. clear wipes all of them and is refused unless confirm_clear is true.',
        },
        new_gates: {
          type: 'array',
          items: { type: 'string' },
          description:
            'Gates to add. A gate may carry a stable key as `[gate:<id>]` (aligns with the A-side gate ids such as gate2.1) so it can later be removed by key instead of by wording.',
        },
        remove_gates: {
          type: 'array',
          items: { type: 'string' },
          description:
            'Gates to remove, by stable key (`gate2.1`, `[gate:gate2.1]`) or by wording. Matching is key-exact, then normalized text, then a unique-substring fallback; anything unmatched is echoed back instead of silently ignored.',
        },
        confirm_clear: {
          type: 'boolean',
          description: 'Required with gate_action=clear. Without it the gates are left untouched and the response says why.',
        },
      },
      required: ['thread_id', 'action'],
      additionalProperties: false,
    },
    output: { schema: RESULT_SCHEMA, render: renderResult },
    async execute(args, exec) {
      const body = { thread_id: args.thread_id, action: args.action, comment: args.comment ?? '' }
      if (typeof args.extra_retries === 'number') body.extra_retries = args.extra_retries
      if (typeof args.plan_mode === 'string') body.plan_mode = args.plan_mode
      // 只在真的给出门禁意图时才带这些字段：不带即"这次审批不碰门禁"，
      // 后端默认的 add 会原样保留现有约束。
      if (typeof args.gate_action === 'string') body.gate_action = args.gate_action
      if (Array.isArray(args.new_gates) && args.new_gates.length) body.new_gates = args.new_gates
      if (Array.isArray(args.remove_gates) && args.remove_gates.length) {
        body.remove_gates = args.remove_gates
      }
      if (args.confirm_clear === true) body.confirm_clear = true

      // 会触发重新规划的动作：提交后规划层要再跑一轮，审批请求本身可能拿不到
      // 确定结果。这几个动作才值得做有界短轮询；approve/stop/retry_more 不改计划
      // 版本，多读几次也读不出新结论。
      const replans = args.action === 'revise_partial' || args.action === 'replan_full' || args.action === 'replan'
      const stateUrl = endpointUrl(config, ENDPOINTS.state)

      // 基线只读一次，用来分辨"这版计划到底有没有变"——因为 plan.version 由
      // 规划层自己递增，只有拿到提交前的值才知道提交后是不是真的产出了新版本。
      // 这一次是**提交前**的预读，不计入提交后的轮询上限。
      let baseline = null
      if (replans) {
        const before = await getJson(`${stateUrl}/${encodeURIComponent(args.thread_id)}`, exec?.signal)
        if (before.ok) baseline = readSnapshot(before.data)
      }

      const result = await postJson(endpointUrl(config, ENDPOINTS.approve), body, exec?.signal)

      // 传输层失败（fetch failed / 连接被掐断）时后端可能仍在跑图，此时的
      // "报错"并不能证明决策没生效，唯一可靠的判断来自只读 /state。
      // 带 response body 的 HTTP 错误（如 500）是确定结果，不轮询。
      const transportFailure = !result.ok && Object.keys(result.data ?? {}).length === 0

      if (!result.ok && !transportFailure) return result

      if (!replans && !transportFailure) {
        return { ...result, summary: summarizeSuccess(result.status, result.data) }
      }

      const phase = replans ? 'replan' : 'execute'
      const poll = await pollStateBounded(
        stateUrl,
        args.thread_id,
        exec?.signal,
        { phase, baseline: replans ? (baseline?.planSignature ?? null) : null },
      )

      if (transportFailure) {
        return {
          ok: true,
          status: 'rechecked',
          data: { thread_id: args.thread_id, approved: false, poll },
          summary: describeRecheck(poll, result.summary, phase),
        }
      }

      // 审批本身成功：把后端给的原话与短轮询结论并排展示，避免"审批成功了但
      // 计划其实还没生成"被读成已完成。
      const head = summarizeSuccess(result.status, result.data)
      return {
        ...result,
        status: poll.stopReason === 'exhausted' ? 'pending_approval' : result.status,
        summary: `${head}\n\n${describeRecheck(poll, null, phase)}`,
      }
    },
  })

  ctx.tools.register({
    name: 'langgraph_collab_retry',
    description:
      'Resume a thread whose previous run was interrupted on a NON-INTERRUPT work node (for example gpt_review or deepseek_execute) — use it when langgraph_collab_state shows next on such a node with no pending approval, or when /approve returned 409 not_an_interrupt. Never use it when the thread is waiting at a human breakpoint (awaiting_human): those decisions belong to langgraph_collab_approve. The backend re-runs the pending graph node from the checkpoint (no new task input is merged). Only a genuine transport failure triggers a bounded read-only state check; a definitive backend error keeps its status code and detail.',
    parameters: {
      type: 'object',
      properties: {
        thread_id: { type: 'string', description: 'The thread_id of the run to resume.' },
        message: {
          type: 'string',
          description: 'Optional diagnostic note. Recorded for audit only; it does not steer execution.',
        },
      },
      required: ['thread_id'],
      additionalProperties: false,
    },
    output: { schema: RESULT_SCHEMA, render: renderResult },
    async execute(args, exec) {
      const body = { thread_id: args.thread_id }
      if (typeof args.message === 'string') body.message = args.message
      const result = await postJson(endpointUrl(config, ENDPOINTS.retry), body, exec?.signal)
      const transportFailure = !result.ok && Object.keys(result.data ?? {}).length === 0
      if (transportFailure) {
        const poll = await pollStateBounded(
          endpointUrl(config, ENDPOINTS.state),
          args.thread_id,
          exec?.signal,
          { phase: 'execute' },
        )
        return {
          ok: true,
          status: 'rechecked',
          data: { thread_id: args.thread_id, retried: false, poll },
          summary: describeRecheck(poll, result.summary, 'execute'),
        }
      }
      if (!result.ok) return result
      return { ...result, summary: summarizeSuccess(result.status, result.data) }
    },
  })

  ctx.tools.register({
    name: 'langgraph_collab_stop',
    description:
      'Terminate a collaboration run without calling any model. The backend checks whether a request is currently driving the thread: when it is not, the stop is recorded immediately and reported as stop_status=stopped; when one is in flight, it registers the stop request (in_flight: true, stop_status: requested) and the run finishes its current step at the next node boundary before persisting the stop. That in-memory stop is not durable across a backend restart. Idempotent: stopping an already-stopped thread reports already_stopped instead of failing.',
    parameters: {
      type: 'object',
      properties: {
        thread_id: { type: 'string', description: 'The thread_id of the run to terminate.' },
        reason: {
          type: 'string',
          description: 'Why the run is being terminated. Recorded for audit only; never sent to a model.',
        },
      },
      required: ['thread_id'],
      additionalProperties: false,
    },
    output: { schema: RESULT_SCHEMA, render: renderResult },
    async execute(args, exec) {
      const body = { thread_id: args.thread_id }
      if (typeof args.reason === 'string') body.reason = args.reason
      const result = await postJson(endpointUrl(config, ENDPOINTS.stop), body, exec?.signal)
      if (!result.ok) return result
      return { ...result, summary: describeStop(result.data) }
    },
  })

  ctx.tools.register({
    name: 'langgraph_collab_state',
    description:
      'Read one thread\'s current state WITHOUT resuming it: which node it would continue at (next), whether a request is still driving the graph (running), whether it is parked on a human breakpoint (pending_approval) and the three values usually needed to judge progress. Use this to check a thread whose approve call timed out or failed before deciding whether to retry, stop, or leave it alone. Read-only: it never calls a model and never changes the thread.',
    parameters: {
      type: 'object',
      properties: {
        thread_id: { type: 'string', description: 'The thread_id to inspect.' },
      },
      required: ['thread_id'],
      additionalProperties: false,
    },
    output: { schema: RESULT_SCHEMA, render: renderResult },
    async execute(args, exec) {
      const url = `${endpointUrl(config, ENDPOINTS.state)}/${encodeURIComponent(args.thread_id)}`
      const result = await getJson(url, exec?.signal, 'ok')
      if (!result.ok) return result
      return { ...result, summary: describeState(result.data) }
    },
  })

  ctx.tools.register({
    name: 'langgraph_collab_get_models',
    description:
      'Show which model each role of the collaboration chain currently uses (provider, model name, endpoint, token budget) and whether its API key is available. Never returns key material, only the environment variable name and whether it is set.',
    parameters: {
      type: 'object',
      properties: {},
      required: [],
      additionalProperties: false,
    },
    output: { schema: RESULT_SCHEMA, render: renderResult },
    async execute(_args, exec) {
      const result = await requestJson(
        'GET',
        endpointUrl(config, ENDPOINTS.models),
        undefined,
        exec?.signal,
        'models',
      )
      if (!result.ok) return result
      return { ...result, summary: describeModels(result.data) }
    },
  })

  ctx.tools.register({
    name: 'langgraph_collab_set_model',
    description:
      'Switch one role of the collaboration chain to a different model. The backend writes the change into config.yaml and hot-reloads the graph, so later submissions use it without restarting the service. Provide at least one field to change.',
    parameters: {
      type: 'object',
      properties: {
        role: {
          type: 'string',
          enum: ['gemini', 'gpt', 'deepseek'],
          description: 'Which role to switch: gemini plans, gpt reviews/refines, deepseek executes/fixes.',
        },
        name: {
          type: 'string',
          description: 'Model id understood by the provider, for example gemini-4-hydrogen or deepseek-flash.',
        },
        provider: {
          type: 'string',
          enum: ['google', 'openai', 'deepseek'],
          description: 'Transport to use. `openai` covers any OpenAI-compatible gateway via base_url.',
        },
        base_url: {
          type: 'string',
          description: 'API base URL for OpenAI-compatible gateways. Empty string removes it and falls back to the default.',
        },
        api_key_env: {
          type: 'string',
          description:
            'Environment variable holding this role\'s API key. Empty string removes it and falls back to the role default.',
        },
        temperature: {
          type: 'number',
          description: 'Sampling temperature between 0 and 2.',
        },
        max_tokens: {
          type: 'integer',
          description:
            'Output token budget. Reasoning models share it with their thinking, so keep it at 32768 or higher (below 4096 the backend returns a risk warning).',
        },
        reasoning_effort: {
          type: 'string',
          enum: ['low', 'medium', 'high', ''],
          description:
            'How much thinking a reasoning model does (`low` is the usual fix for an empty response body). Empty string clears the setting and restores the provider default.',
        },
        disable_thinking: {
          type: 'boolean',
          description:
            'Turn thinking off entirely for this role. Only appropriate on a fallback path that must use tool_choice.',
        },
        request_timeout: {
          type: 'number',
          description: 'Per-request timeout for this role in seconds, greater than 0 and at most 3600.',
        },
      },
      required: ['role'],
      additionalProperties: false,
    },
    output: { schema: RESULT_SCHEMA, render: renderResult },
    async execute(args, exec) {
      const body = { role: args.role }
      for (const field of ['name', 'provider', 'base_url', 'api_key_env']) {
        if (typeof args[field] === 'string') body[field] = args[field]
      }
      for (const field of ['temperature', 'max_tokens', 'request_timeout']) {
        if (typeof args[field] === 'number') body[field] = args[field]
      }
      if (typeof args.reasoning_effort === 'string') body.reasoning_effort = args.reasoning_effort
      if (typeof args.disable_thinking === 'boolean') body.disable_thinking = args.disable_thinking
      if (Object.keys(body).length === 1) {
        return {
          ok: false,
          status: 'error',
          summary:
            '至少需要一个要修改的字段（name/provider/base_url/api_key_env/temperature/max_tokens/reasoning_effort/disable_thinking/request_timeout）。只给 role 不会改动任何配置。',
          data: {},
        }
      }
      const result = await requestJson(
        'PATCH',
        endpointUrl(config, ENDPOINTS.models),
        body,
        exec?.signal,
        'updated',
      )
      if (!result.ok) return result
      return { ...result, summary: describeModelUpdate(result.data) }
    },
  })
}
