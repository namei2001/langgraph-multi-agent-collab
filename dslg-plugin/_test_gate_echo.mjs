import { describeGates } from './index.js'

const cases = []
const check = (name, actual, expected) => {
  cases.push({ name, ok: actual === expected, actual, expected })
}

// 1. 没碰门禁：后端不带 gates，插件不该凭空多出一段叙事
check('无 gates 字段', describeGates({ status: 'done' }), '')
check('gates 为空对象', describeGates({ gates: {} }), '')

// 2. 撤销未命中：必须显式提醒，且列出仍生效的目标
const miss = describeGates({
  gates: {
    gate_action: 'remove',
    removed_gates: [],
    unmatched_gates: ['gate9.9'],
    remaining_gates: ['- [gate:gate2.1] 字段值不得透传'],
    gate_miss: true,
    gate_feedback: '以下撤销目标未命中任何现有门禁（未做任何删除）：gate9.9',
  },
})
check('未命中告警行', miss.includes('⚠ 有门禁撤销目标未命中'), true)
check('未命中列出目标', miss.includes('gate9.9'), true)
check('未命中带 feedback', miss.includes('门禁：以下撤销目标未命中'), true)

// 3. 有撤销但无 feedback：退化成条数播报
const removed = describeGates({ gates: { gate_action: 'remove', removed_gates: ['a', 'b'] } })
check('撤销条数', removed, '\n门禁：已撤销 2 条')

// 4. 只有 gate_miss=false 的空回显：不出声
check('空动作不出声', describeGates({ gates: { gate_action: 'add', removed_gates: [] } }), '')

const failed = cases.filter((c) => !c.ok)
for (const c of cases) {
  console.log(`${c.ok ? 'PASS' : 'FAIL'}  ${c.name}${c.ok ? '' : `  actual=${JSON.stringify(c.actual)}`}`)
}
console.log(`@@DSH_RESULT@@${JSON.stringify({ total: cases.length, passed: cases.length - failed.length, failed: failed.length })}`)
process.exit(failed.length ? 1 : 0)
