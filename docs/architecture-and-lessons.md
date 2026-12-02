# Architecture and Lessons

[English](../README.md) | [简体中文](../README.zh-CN.md)

Long-lived design decisions, boundary conditions, and framework constraints for
`langgraph-collab/backend`. Read this before changing routing, the sandbox, or model
configuration.

The rule for this document: **every claim here is either enforced by code you can point at,
or backed by an observed failure.** Speculation about framework internals does not belong
here — if a behaviour was not verified, it is not documented as fact.

---

## Contents

1. [Collaboration model and objective convergence](#1-collaboration-model-and-objective-convergence)
2. [Sandbox isolation and artifact parsing](#2-sandbox-isolation-and-artifact-parsing)
3. [Model access, reasoning budget, and config hot-reload](#3-model-access-reasoning-budget-and-config-hot-reload)
4. [LangGraph runtime constraints](#4-langgraph-runtime-constraints)
5. [Test layering and the acceptance matrix](#5-test-layering-and-the-acceptance-matrix)

---

## 1. Collaboration model and objective convergence

### 1.1 Attribution: separating "what to change" from "whose problem it is"

`gpt_refine` returns more than patches. It returns four extra fields:

| Field | Values | Meaning |
| --- | --- | --- |
| `status` | `PASS` / `FAIL` | Whether the artifact is acceptable |
| `route_to` | `NONE` / `DEEPSEEK` / `GEMINI` / `HUMAN` | Who should act next |
| `error_type` | `NONE` / `EXECUTION_ERROR` / `PLAN_DEFECT` / `AMBIGUOUS_INPUT` | What class of problem it is |
| `reason` / `actionable_feedback` | free text | Why, and what to do at file/function level |

The dividing line between plan defects and execution defects is **"does fixing this require
changing a signature, a module split, or a data structure?"** If yes → `PLAN_DEFECT` /
`GEMINI`. If it can be fixed inside existing interfaces → `EXECUTION_ERROR` / `DEEPSEEK`.
Missing parameters, misaligned test assertions, and format/import/type errors are always
execution errors.

**Design constraint:** all attribution fields carry defaults. A caller that only supplies the
original three fields (`feedback` / `patches` / `acceptance`) behaves exactly as before and
takes the legacy done/fix/exhausted three-way branch. This is a hard compatibility
requirement, and it is why the pre-existing test suite needed no edits when attribution was
introduced.

### 1.2 `route_after_refine`: the gate order is the design

The router evaluates three things in a fixed order. Changing the order changes behaviour;
it is not cosmetic.

1. **Can we stop?** `force_stop`, or "patches empty **and** no objective errors **and** (no
   attribution or attribution is `PASS`)".
2. **Should we hit the brake?** `review_rounds >= max_total_rounds` → `retry_exhausted_interrupt`.
   This check must precede *every* "keep going" branch, including the legacy-output branch.
   An earlier implementation returned early for callers that omitted attribution fields,
   which meant `max_total_rounds: 0` could loop forever.
3. **Route by attribution.** `HUMAN` → escalate; `GEMINI` → replan (subject to the planning
   budget); `DEEPSEEK` with consecutive failures over the limit → escalate to planning;
   otherwise → `deepseek_fix`.

Two corollaries that are easy to get wrong:

- **A model's `PASS` cannot override objective facts.** If `status == "PASS"` but the sandbox
  reports errors, the verdict is flipped to `FAIL`. Model judgement is advisory; the sandbox
  is authoritative.
- **The round gate must come before attribution routing.** If attribution routing ran first,
  "model claims PASS but state is dirty" would keep extending the run and the hard limit would
  be decorative.

### 1.3 `plan_origin`: three sources and one protected boundary

`plan_origin` values are `initial | user_revise | attribution`.

Only `attribution` skips `gpt_review` + `human_approval` — it represents the system's own
automatic rework after it diagnosed a failure. Both `initial` and `user_revise` take the full
review-and-approval path, because a human retains final control over direction.

The historical name was `human`; it was renamed to `user_revise` to disambiguate. `user_revise`
describes *who changed the plan*; `HUMAN` inside `route_to` / `error_type` describes *who the
failure should be handed to*. When both were called `human`, logs and checkpoint payloads were
unreadable.

**The protected boundary — read this before touching `gpt_refine`.**

`human_approval_node` sets `plan_origin = "user_revise"` for **both** `approve` and
`revise_partial` / `replan_full`. Consequently, "never overwrite `user_revise`" is the wrong
rule: it would also block automatic rework *after* a human already released the plan.

The correct condition pairs `plan_origin` with `human_approved`:

```python
plan_origin_out = state.get("plan_origin") or "initial"
pending_human_change = (
    plan_origin_out == "user_revise" and not state.get("human_approved")
)
if attribution is not None and attribution["status"] == "FAIL":
    if not pending_human_change:
        plan_origin_out = "attribution"
```

| Human action | `human_approved` | Interpretation | May rework become `attribution`? |
| --- | --- | --- | --- |
| `approve` | `True` | Human released it; execution-layer rework is automatic | Yes |
| `revise_partial` / `replan_full` | `False` | Human just asked for a change, not yet released | **No** |

Without this distinction, every human tweak is silently bypassed by the next failed review —
the human's instruction reaches the planner, the planner revises, execution fails, the reviewer
flips the origin to `attribution`, and the next plan skips review and approval entirely.

### 1.4 `human_comment_audit`: append-only, never overwritten

`human_comment` is ephemeral by design. In attribution mode, `gemini_plan` clears
`human_action` / `human_approved` / `human_comment` before producing the next plan, because
those fields describe the *previous* round's human interaction and would otherwise leak into
the automatic rework.

That is correct behaviour — and it is also how a human's written constraints get lost. So
before clearing, the value is appended to `human_comment_audit`, a separate append-only
channel. There are four write points, each with its own tag:

| Write point | Tag |
| --- | --- |
| `gemini_plan`, before attribution-mode clearing | `[v{n}（被归因修订清空前）]` |
| `plan_budget_interrupt`, on appended planning budget | `[规划预算耗尽断点]` |
| `retry_exhausted_interrupt`, on `revise_partial` / `replan_full` | `[修复预算耗尽断点]` |
| `retry_exhausted_interrupt`, on `retry_more` | `[修复预算耗尽断点·追加轮次]` |

Rules:

- **Append, never assign.** Each write concatenates onto the existing text; overwriting
  destroys the trail that makes the field useful.
- **Clearing code must not touch it.** `gemini_plan`'s cleanup lists
  `fix` / `execution` / `revised_plan` / `iterations` / `consecutive_execution_errors`, plus
  (in attribution mode) `human_action` / `human_approved` / `human_comment`. It must not list
  `human_comment_audit`. A test asserts the audit survives the next attribution clear.
- **It does not participate in routing.** Nothing reads it to decide a branch; it exists for
  humans and for post-mortems only.
- **No length cap today.** It accumulates once per checkpoint and rides along in the
  checkpoint state. Observed samples are a few hundred characters. If it ever needs bounding,
  apply `_clip()` at the *write* sites — never switch to overwrite semantics, which would
  defeat the entire purpose.

### 1.5 Budget-exhaustion checkpoints

There are two distinct budgets, and conflating them produces confusing UX.

| Checkpoint | Question it asks | Actions |
| --- | --- | --- |
| `plan_budget_interrupt` | "The plan has been revised `max_plan_iterations + extra_plan_budget` times and still isn't accepted. Run it as-is, or buy one more planning round?" | `execute` / `replan` / `stop` |
| `retry_exhausted_interrupt` | "Fix attempts are spent. Add fix rounds, go back to planning, or quit?" | `retry_more` / `revise_partial` / `replan_full` (`replan` is an alias) / `stop` |

**`plan_budget_interrupt` exists because silence is worse than a question.** The earlier
behaviour was: once `plan_iterations >= max_plan_iterations`, return `"execute"` regardless of
what the human asked for. A human choosing `revise_partial` for the fourth time would get their
instruction discarded and the stale plan executed. `route_after_approval` now returns
`plan_exhausted`, which routes into the interrupt. The budget is
`max_plan_iterations + extra_plan_budget`, so an appended round genuinely buys one round.

**`retry_exhausted_interrupt` must accept more than `retry_more`.** The earlier node treated
any action other than `retry_more` as `force_stop`, which silently converted a human's
"go back and rethink this" into "abandon the run". Non-`retry_more` branches now write back
`extra_plan_budget += 1`, `plan_origin = "user_revise"`, `force_stop = False`, and the
normalised action — and they audit the comment as described in §1.4.

Action aliases are normalised before they reach state: `replan` becomes `replan_full` in
`human_action`, so downstream code never has to handle two spellings.

**`retry_more` does not resume at a fixed point.** Resuming at `gpt_refine` was near-useless:
refine is a state-reading node, and an exhausted budget means re-reading produces the same
verdict. `route_after_exhausted` picks the restart point from the last attribution:

| Last attribution | Restart at | Why |
| --- | --- | --- |
| `PLAN_DEFECT` / `route_to == GEMINI` | `gemini_plan` | The problem is in the plan; re-running execution repeats it |
| `route_to == HUMAN` | `human_escalation` | Missing premise; the plan can't even be judged |
| Otherwise (`EXECUTION_ERROR` / legacy output) | `deepseek_execute` | The problem is in implementation; re-produce, don't re-judge |

### 1.6 Replanning must clear the previous plan's execution facts

`_get_current_errors` prioritises `fix` above everything else. If a plan is sent back to the
planner without clearing the old plan's `execution` / `fix` / `revised_plan` / `iterations` /
`consecutive_execution_errors`, the stale errors mask the new plan's real state — the new plan
can execute perfectly and still be judged `FAIL` forever. This produced a genuine dead loop
that consumed the entire planning budget without ever changing anything.

`iterations` resets with it, because the fix budget is per-plan-version; the global ceiling is
`max_total_rounds`.

### 1.7 Clean fixes must clear completed patches

Convergence requires "patches empty **and** no objective errors". If a fix succeeds but the
patches remain, the next round re-applies the same patches — pure spinning.
`deepseek_fix` clears `revised_plan.patches` when `has_runtime_error` is stamped `False`,
keeping the attribution verdict and `actionable_feedback` intact.

### 1.8 The `max_local_retries` semantics

It means **"how many consecutive execution-layer failures to tolerate"**, not "escalate on the
first failure". At 3, the first two rounds keep fixing in the execution layer (a normal
two-step fix should not be interrupted by escalation), and only a third consecutive failure
justifies suspecting the plan. `0` disables escalation entirely.

---

## 2. Sandbox isolation and artifact parsing

### 2.1 Per-round directory clearing

`_sandbox_round` derives the round directory from `iterations`. When a plan is replanned,
`iterations` resets to 0, so the new version computes `round-0` again — the same directory the
previous plan used.

`_materialize` originally wrote files without clearing, so a stale `test_acceptance.py` from
the previous plan was collected and passed by the new round. **The verdict was fabricated while
looking completely legitimate.** `Sandbox.run` now clears the work directory before writing;
the cleared list lands in `SandboxResult.cleared`, and the files actually written this round
are recorded in `ExecutionReport.logs` on a `[验收文件] <names>` line.

### 2.2 Requirement brief injection

Execution, fix, and refine originally received only the plan. Models therefore "reconstructed"
the acceptance test — one observed reconstruction differed from the authoritative source by
214 lines and renamed the class.

`gemini_plan` now clips the requirement into `state["requirement_brief"]` (inlined acceptance
code preserved verbatim, not squeezed by the character budget), and all three downstream
prompts inject it. `max_requirement_chars: 4000` bounds the brief, because it rides along in
*every* round's prompt and would otherwise grow linearly.

### 2.3 Acceptance-file hard gate

When the requirement declares `# path: test_xxx.py`, that file must actually be *collected* by
pytest this round. If it isn't, `gpt_refine` overrides the model's verdict to
`FAIL` / `EXECUTION_ERROR` and adds a patch targeting the missing file. This gate lives in code
and does not consult the model.

**The node-ID prefix normalization is essential.** `pytest --collect-only -q` reports paths
relative to its **rootdir**. The sandbox runs pytest with `cwd = <backend>/.sandbox/<thread>/round-N`,
and because `backend/pytest.ini` exists, rootdir resolves to `backend` — so node IDs arrive as
`.sandbox/<thread>/round-N/test_lease_ledger.py::test_a`, not as `test_lease_ledger.py`.

Comparing the bare filename from the requirement against that path with `in` is always `False`,
so the gate rejects every round. `_acceptance_name()` normalizes both sides: strip the `::test_*`
suffix, unify separators, take the final path segment. Since `plan_files` flattens all artifacts
into one directory, the last segment is unambiguous.

> **Testing trap.** A gate test written against a bare `tmp_path` passes vacuously: with no
> `pytest.ini` above it, rootdir is the temp directory itself and node IDs come back bare. To
> reproduce the production shape, write a `pytest.ini` above the sandbox directory — and assert
> that at least one collected name actually contains `/`, so the precondition cannot silently
> disappear.

When the gate fires, `reason` and `feedback` must carry the same message. Previously only
`reason` was overwritten, so `feedback` described the code problem while `reason` described the
missing file — two contradictory explanations in one report. `_acceptance_gate` now derives both
from the same source, and the model's own assessment is appended as clearly-labelled advisory
text.

### 2.4 Artifact splitting: eight accepted shapes

Models do not reliably wrap output in Markdown fences. Every accepted shape below corresponds
to a real observed artifact:

| # | Shape | Example |
| --- | --- | --- |
| 1 | Markdown fence | ` ```python ` … ` ``` ` |
| 2 | Colon label line | `safe_divide.py:` (also full-width `：`, and prose prefixes like `已创建 safe_divide.py：`) |
| 3 | Comment banner | `# === intervals_merge.py ===` |
| 4 | Bare banner | `=== word_freq.py ===` (no comment prefix) |
| 5 | Labelled banner | `===== FILE: word_count.py =====` |
| 6 | Prefix label | `文件：idempotency_text.py` (colon *before* the filename, nothing at line end) |
| 7 | RST underlined title | `intervals_merge.py` on one line, `------------------` on the next |
| 8 | Bare source | no separator at all → one `solution.py` |

Precedence is: fenced blocks first, then separator shapes, then bare source as a fallback.

**Anti-misjudgement rules.** Three guards prevent ordinary code from being read as a separator:

- **Code punctuation.** A prefix containing `= ( ) { } [ ] " ' \`` is code, not prose.
- **Code keywords.** `is`, `not`, `in`, `if`, `return`, `assert`, `case`, `==`, `!=`, `>=`,
  `<=`, `:=` and similar, checked word-boundary style on the padded line.
- **Filename plausibility.** Must contain a dot, must have non-empty stem and suffix, suffix must
  be alphabetic and ≤ 8 characters. Lowercase suffixes pass; uppercase suffixes must appear in
  the known-language table.

Without these, `            if lease.state is LeaseState.RESERVED:` is read as a file named
`LeaseState.RESERVED`. The source file is then cut in half at that line, the `commit` method
lands in the discarded fragment, and the sandbox reports
`AttributeError: 'Ledger' object has no attribute 'commit'` — a symptom that looks exactly like
a model bug.

**Two additional rules, both learned the hard way:**

- **Exclude standard-library module names when inferring a test file's target.** Otherwise
  `from __future__ import annotations` names the test file `test___future__.py`. The exclusion
  list is the manual table plus `sys.stdlib_module_names`.
- **Truncate trailing prose sections.** Models append sections like `=== 运行方式 ===` (no
  extension) after the code. It is not a filename separator, but leaving it inside the file
  makes pytest fail with `SyntaxError` at that line. A section-title pattern detects it and ends
  the preceding block there.

`# path: x.py` deserves a note: it was originally only a *naming hint* for single-block output
and did not participate in splitting. When models used repeated `# path:` lines to separate
multiple files, the whole deliverable collapsed into one file with the tests embedded in it.

### 2.5 "No tests to run" is not "tests failed"

A prose-only deliverable (a document, an explanation) contains no test file. pytest exits with
code **5** (`no tests ran`). Treating that as failure sends the run into the fix loop, where no
amount of rewriting prose can produce a green test run — the budget drains and the run stops at
an interrupt.

`artifact_files.py` distinguishes *unparsable* from *nothing to verify* via `NoCodeArtifact`,
and the sandbox maps exit code 5 to `not_applicable=True` with `ok=True`, `returncode=0`, and
`errors=''`. The summary text deliberately omits the generic "pytest failed" phrasing, because
`gpt_refine` reads that summary and would otherwise keep demanding fixes.

Recorded logs include both the explanation and the raw pytest output, so a human reading the
trace is not misled into thinking execution crashed.

**A genuinely broken test file still counts as failure.** The distinction is "nothing to
verify", not "verification did not go my way".

### 2.6 Sandbox result fields and their meaning

| Field | Meaning |
| --- | --- |
| `ok` | The run is acceptable for convergence purposes (`True` when `not_applicable`) |
| `returncode` | pytest's exit code (`-1` when not applicable) |
| `skipped` | Nothing was executed |
| `not_applicable` | No code to verify — distinct from a failure |
| `timed_out` | Exceeded `timeout_seconds` |
| `files` | Files written this round |
| `cleared` | Files removed by the per-round reset |
| `collected_files` | Node IDs from `--collect-only`, **with rootdir-relative prefixes** |
| `collect_error` | Non-empty when collection itself failed |
| `summary` / `output` | Human-readable verdict and raw combined stdout/stderr |

`ExecutionReport.logs` keeps the **original** execution output and is never overwritten by fix
rounds; the post-fix re-run goes into `FixReport.verification_logs`. Otherwise "what did the
first run actually say" becomes unrecoverable.

---

## 3. Model access, reasoning budget, and config hot-reload

### 3.1 Provider routing instead of hard-coded clients

Each role declares `provider` (`google` / `openai` / `deepseek`), `name`, `base_url`,
`api_key_env`, `temperature`, and `max_tokens`. Two consequences matter:

- **Gateway key reuse.** An OpenAI-compatible gateway can serve both the `gemini` and `gpt`
  roles from one key (`api_key_env: MODELGO_API_KEY` for both), while `deepseek` uses the
  official endpoint with its own key. Hard-coding a client per role made this impossible.
- **`api_key_env` wins, role defaults are the fallback.** If a role sets `api_key_env`, that
  variable is read first; otherwise the role's conventional variable (`GOOGLE_API_KEY`,
  `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`) applies.

**Missing keys degrade one role, not the whole graph.** `UnconfiguredModel` stands in for a role
without credentials, the graph still compiles, and `/health` reports which roles are
unavailable. Previously one absent key made all three roles unconfigured.

**Empty-key construction is not allowed by the clients.** `ChatOpenAI(api_key='')` raises
`Missing credentials`; `ChatDeepSeek(api_key='')` raises a pydantic `ValidationError`. That is
why the substitution object exists rather than a null-client.

### 3.2 Thinking mode and structured output

DeepSeek's official models enable thinking by default. Thinking mode does not support
`tool_choice`, and `with_structured_output` defaults to `tool_choice` — so it fails with
`400 Thinking mode does not support this tool_choice`. `method="json_mode"` is not a way out
either: it demands the prompt contain the literal word "json".

The project therefore does **not** disable thinking. It uses prompt-constrained structured
output instead (`backend/structured.py`):

1. `schema_instructions()` appends a `【目标 Schema】<ClassName>` marker plus the JSON Schema,
   and instructs the model to emit exactly one JSON object with no code fences.
2. `strip_reasoning()` removes `<reasoning>` / `<thinking>` / `<thought>` / `<analysis>` blocks,
   including truncated cases where only an opening tag arrived.
3. `strip_fences()` unwraps a lone code fence.
4. `extract_json_object()` / `balanced_objects()` scan for brace-balanced top-level objects,
   tracking string literals and escapes.
5. `parse_structured()` validates each candidate with `Schema.model_validate_json()`, keeping
   the **first** failure message so the report is about the real object, not a later candidate.

**Why candidates, not just the first match.** A model writing `输出格式 {json}` in its prose
produces a perfectly balanced `{json}` that would be taken as "the object". Worse, a stray `{`
leaves the depth non-zero, which is indistinguishable from a truncated response. So the
extractor returns every top-level candidate and validates in order.

**`finish_reason` decides whether recovery is legitimate.** If `finish_reason` is a completed
value (`stop` / `end_turn` / `eos` / `stop_sequence`), skipping an unclosed brace is fine — it
was prose. If it is `length`, the response was truncated by `max_tokens`, and falling through to
a later candidate amounts to accepting a half-written artifact. In that case it must error.

`invoke_structured()` also supports models that only implement `with_structured_output`; it
falls back to that path when no `invoke` method exists.

### 3.3 Output token budget

Reasoning tokens and visible output share the same budget. Both configured reasoning models can
exhaust it:

| Model | Config | Reasoning tokens | Visible content | Outcome |
| --- | --- | --- | --- | --- |
| `gemini-4-carbon` | `max_tokens: 4096` | ~4093 | empty | `LengthFinishReasonError` → HTTP 502 |
| `deepseek-flash` | `max_tokens: 8192` | 8192 (capped) | empty | Parse failure, "response empty" |
| `deepseek-flash` | `max_tokens: 32768` | 14174 | 13351 | Normal |
| `deepseek-flash` | `max_tokens: 32768` + `reasoning_effort: low` | 6691 | 37413 | Normal, more content |

Guidance:

- **Give reasoning models ≥ 32768.** Both have very large context windows; squeezing the output
  budget buys nothing and costs reliability.
- **`budget_tokens` is not a workaround.** Setting
  `{"thinking": {"type": "enabled", "budget_tokens": 4096}}` still consumed 14883 reasoning
  tokens in testing; omitting `type` is rejected with `422 thinking: missing field 'type'`.
- **If the account caps `max_tokens` below 32768, use `reasoning_effort: low`** — it compresses
  thinking without disabling it (14174 → 6691 in testing, with longer visible output).
- **Diagnostics must say this.** `message_diagnostics()` reports `finish_reason`, output tokens,
  and reasoning tokens, and when `finish_reason == "length"` with reasoning activity it states
  plainly that reasoning consumed the budget and suggests raising `max_tokens` or setting
  `reasoning_effort`. Without this, the symptom reads as "the model can't produce JSON".

`config.yaml` carries the same numbers inline as comments, because that file doubles as
documentation. `PATCH /config/models` warns when `max_tokens < 4096`, and separately when it is
below 32768 with no `reasoning_effort` set.

### 3.4 Config hot-reload: line-level rewrite plus a safety net

`PATCH /config/models` and `langgraph_collab_set_model` change one role's fields at runtime.
Four deliberate constraints:

1. **The response never contains key material** — not a prefix, not the last four characters.
   Only the environment variable name and a boolean "configured" state. Troubleshooting does not
   require the value, and once any fragment reaches a log or a transcript it is out of your
   control.
2. **The file is rewritten line-by-line, not `yaml.safe_load` → `safe_dump`.** `config.yaml`
   explains *why* `max_tokens` is 32768 or *why* thinking is not disabled; a full re-dump erases
   all of that.
3. **A safety net gates the write.** The result must parse as YAML, and the parsed dictionary
   must equal the expected dictionary exactly; otherwise `ConfigPatchError` is raised and nothing
   is written (`backend/config_store.py`).
4. **Rebuilding the graph reuses the existing checkpointer.** A new saver would drop every
   in-flight checkpoint.

---

## 4. LangGraph runtime constraints

These began as assumptions in the design documents under `docs/guides/` and were corrected by
measurement. Each is a load-bearing constraint.

1. **`interrupt()` does not raise `GraphInterrupt`.** `ainvoke` returns normally with
   `{'__interrupt__': [...]}` in the result. The exception branch is retained for compatibility
   and also handles `exc.args[0]`.
2. **`astream` needs an explicit `version="v2"`** to yield dict chunks. Without it you get
   `(mode, data)` tuples. The parsing code tolerates both shapes.
3. **`get_stream_writer()` raises outside a graph run.** Unit tests that call node functions
   directly need `_safe_stream_writer()`, which degrades to a no-op.
4. **`AsyncSqliteSaver.from_conn_string` does not accept `serde`.** To silence
   `Deserializing unregistered type` warnings and to register the Pydantic schema allowlist, the
   checkpointer is built by opening `aiosqlite.connect()` directly and passing
   `JsonPlusSerializer(allowed_msgpack_modules=SCHEMAS_ALLOWLIST)`. **Any new schema stored in
   state must be added to that allowlist**, or deserialization is rejected under strict mode.
5. **Model clients cannot be constructed with empty keys** (see §3.1); `UnconfiguredModel`
   substitutes, the graph compiles, and `/health` stays available.
6. **Per-role fault tolerance.** Three independent keys; one missing no longer drags the other
   two into `Unconfigured`.
7. **Unknown approval actions must never be treated as "go ahead".** `_normalize_action` falls
   back to the review's recommended action; an unrecognised string cannot silently release a
   plan for execution.
8. **Model access goes through provider routing.** Hard-coded clients cannot express "one
   gateway key serving two roles" plus "official endpoint for the third".
9. **Do not disable thinking to obtain structured output** — see §3.2. The prompt-and-parse
   path keeps thinking enabled permanently.
10. **Reasoning models need adequate `max_tokens`** — see §3.3.
11. **`/submit` must return 409 when the thread is parked at a checkpoint.** LangGraph merges
    new input into the existing state and returns the previous approval payload verbatim, so a
    caller that ignores the checkpoint believes the new task was planned. The guard inspects the
    pending snapshot's `next` and returns 409 with an explanatory message.
12. **Models demand evidence they cannot produce.** Execution and fix nodes have no runtime,
    yet repeatedly requested "the real pytest output", exhausting the fix budget. This is
    resolved by the sandbox: artifacts are materialised and really run, and results back-fill
    `ExecutionReport.logs/errors` and `FixReport.verification_passed/remaining_errors`. Refine
    and the convergence router read only objective values.
13. **Models do not write only Markdown fences** — see §2.4 for all eight shapes.
14. **Fixes are whole-file rewrites, not increments.** `FixReport.final_artifact` is complete
    code, so it must be restored by the same splitting path used for initial execution — and
    `ExecutionReport.logs` must not be overwritten in the process.
15. **A single `输出格式 {json}` in prose derails JSON extraction** — see §3.2 for the candidate
    strategy and the `finish_reason` distinction.
16. **"No tests to run" is not "tests failed"** — see §2.5.

---

## 5. Test layering and the acceptance matrix

350 backend tests plus four plugin scripts, layered by what they can actually prove.

### 5.1 Backend unit and integration (`pytest`, no network)

| File | Cases | Proves |
| --- | ---: | --- |
| `test_attribution_routing.py` | 52 | Attribution fields and correction, five routing branches, consecutive-failure escalation, both misjudgement guards, planning and global round gates, legacy three-branch compatibility, escalation decisions, context trimming |
| `test_sandbox.py` | 59 | All eight artifact shapes, filename safety, real pass/fail/timeout/skip, the "not applicable" semantics, back-fill semantics, per-round clearing, `--collect-only` evidence, enum members not mistaken for filenames, `# path:` splitting |
| `test_structured_output.py` | 31 | Prompt injection, reasoning/fence stripping, multi-candidate extraction and truncation detection, empty-response token diagnostics |
| `test_recovery_paths.py` | 28 | Human-checkpoint protection (unreleased `user_revise` not overwritten), three planning-budget branches and decision-word normalisation, fix-budget exhaustion accepting `revise_partial`/`replan_full`, symmetric `human_comment_audit` at both budget checkpoints (including survival across the next attribution clear), `reasoning_effort` passthrough |
| `test_requirement_brief.py` | 27 | Brief clipping, injection into three downstream prompts, acceptance-file gate (including `--collect-only` prefix normalisation), sandbox metadata in state, whole-graph convergence and non-convergence |
| `test_server_api.py` | 27 | Core endpoints (404/409/422/503), SSE event ordering, resuming from a checkpoint, duplicate-submit guard, `replan` after `human_escalation` |
| `test_service_scripts.py` | 26 | `.cmd` pure ASCII, `.ps1` with BOM, no hard-coded drives or usernames, no secrets, parameter defaults, `Limited` run level, no execution time limit |
| `test_models_endpoint.py` | 25 | `GET`/`PATCH /config/models`: snapshot shape and "never contains keys", single-field hot update, comment preservation, cross-role isolation, 422 on invalid input, the line-rewrite safety net |
| `test_final_alignment.py` | 14 | Field contracts, fix back-fill preserving original logs, prompt passthrough, approval routing including budget exhaustion to human decision |
| `test_convergence_fallback.py` | 13 | Two-condition convergence priority, stale errors not dragging the run back to fix, `force_stop` short-circuit, attribution-based restart point |
| `test_provider_routing.py` | 12 | Provider routing, gateway key reuse across roles, thinking-mode switch |
| `test_graph_flow.py` | 11 | Real LangGraph runtime: full path, tiered loops, second interrupt, planning budget parking for a human decision, cross-saver recovery |
| `test_sandbox_integration.py` | 10 | Sandbox wired into execute and fix: real back-fill, model over-claims flipped, convergence linkage, completed patches cleared |
| `test_models_config.py` | 8 | Each role degrades independently on a missing key |
| `test_env_file.py` | 7 | `.env` parsing, process environment precedence, launch scripts and examples carry no real keys |

### 5.2 Plugin checks (no backend required)

| Script | Assertions | Proves |
| --- | ---: | --- |
| `_schema_check.mjs` | 24 + consistency check | Every tool declares a schema DSH accepts; **`approve.action` enum matches the backend's `Literal` bidirectionally**, read from source rather than a hard-coded list |
| `_test_model_tools.mjs` | 32 | Stubbed `fetch`: URL, method, request body, summary rendering, error passthrough |
| `_test_pending_labels.mjs` | 16 | All three interrupt types: stage alias resolution, label text, and available actions; the planning-budget checkpoint must **not** show a "recommended action" |

### 5.3 Scripted end-to-end (needs a backend, no real API cost)

| Script | Assertions | Scenario |
| --- | ---: | --- |
| `_e2e.mjs` | 33 | Plugin → HTTP → scripted fake models via `backend/_plugin_e2e_server.py`; `E2E_SCENARIO` selects the path |
| `_e2e_escalation.mjs` | 20 | Attribution escalation → `replan` → convergence |

### 5.4 Live API scripts (deliberately outside pytest)

These cost money and take minutes, so they are run manually when changing prompt- or
provider-level behaviour.

| Script | Purpose |
| --- | --- |
| `_live_check.py` | Confirms DeepSeek produces valid `ExecutionReport` / `FixReport` with thinking enabled, and runs one sandbox pass |
| `_demo_fix_loop.py` | Injects a deliberately broken artifact to verify "failure back-fill → fix → re-run passes" — using a planted bug, because a model writing both code and tests usually self-agrees on the first attempt |
| `_acceptance.py` | Nine checks across six core endpoints, each run with a unique `thread_id` |
| `_edge_cases.py` | Seven boundary behaviours: 409 at a checkpoint, 422 on an invalid action, unknown-thread semantics |
| `_verify_thread.py` | Pulls `/state` for a thread and re-runs the delivered artifacts |

### 5.5 What is not covered

Known gaps, stated so nobody assumes broader coverage than exists:

- `human_escalation`'s `retry` branch has unit coverage but no live-run sample.
- `plan_budget_interrupt`'s `execute` and `stop` branches write no `human_comment_audit` — correct
  by design, since neither carries a revision instruction.
- The plugin infers interrupt type from `stage` aliases. If the backend ever emits a native
  `stage="retry_exhausted_interrupt"`, `_test_pending_labels.mjs` fails first; delete the alias
  then. This coupling is intentional and test-guarded rather than silent.

---

## License

[MIT](../LICENSE)
