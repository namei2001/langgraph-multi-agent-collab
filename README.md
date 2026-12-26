# LangGraph Multi-Agent Collab

[English](README.md) | [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/python-3.13%20tested-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-731%20passed-brightgreen.svg)](#verification)
[![Release](https://img.shields.io/badge/release-v1.3.0-blue.svg)](https://github.com/namei2001/langgraph-multi-agent-collab/releases/tag/v1.3.0)

**Three models plan, review, and build under human supervision — and nothing is "done"
until `pytest` actually passes inside a sandbox.**

A single model grading its own homework tells you nothing. Ask it to write code, then ask
it whether the code works, and you get an opinion — not a result. This project splits the
job across three model roles that check each other, forces every artifact through a real
`pytest` run, and stops at the points where a human actually needs to decide.

It ships as two pieces: a long-running FastAPI backend that runs the LangGraph workflow,
and a DeepSeek Harness (DSH) plugin that exposes the workflow as seven agent tools inside a
chat session.

---

## Highlights

- **Role separation, not role-play.** Planning, review, and execution belong to different
  models with different providers. The reviewer can send work back; the executor never
  grades itself. Disagreement is the mechanism, not a failure mode.
- **Attribution-driven recovery.** A failed review does not just say *what* to change — it
  says *whose problem it is*. Execution defects come back to the coder; plan defects go
  back to the planner and skip review entirely, because automatic rework should not interrupt
  a human every round; ambiguous input stops and asks for missing context.
- **Objective convergence.** A run only ends when two independent facts hold: no outstanding
  patches **and** a clean sandbox report. Model self-assessment can flip a pass to a fail,
  never the other way around.
- **Tiered human checkpoints with budget gates.** Approval, escalation, and two budget-exhaustion
  interrupts each expose only the actions that make sense at that point. When a budget runs
  out, the workflow asks instead of silently proceeding.
- **Hot-swappable models, zero key exposure.** Inspect and change the model behind any role
  from inside the chat. Config edits are line-level (comments survive), applied atomically,
  and the read path never returns key material — not even a prefix.

---

## Architecture

```mermaid
flowchart TD
    START([START]) --> plan["gemini_plan<br/>plan the approach"]
    plan -- "plan_origin = attribution<br/>(automatic rework — skips review & approval)" --> exec["deepseek_execute<br/>write code + real pytest in sandbox"]
    plan -- "initial / user_revise" --> review["gpt_review<br/>review the plan"]

    review --> approval{"human_approval<br/>interrupt checkpoint"}
    approval -- approve --> exec
    approval -- "revise_partial / replan_full" --> plan
    approval -- "planning budget exhausted" --> budget{"plan_budget_interrupt<br/>asking, not proceeding"}

    budget -- execute --> exec
    budget -- replan --> plan
    budget -- stop --> DONE

    exec --> refine{"gpt_refine<br/>verify + attribute"}

    refine -- "PASS and objectively clean" --> DONE([END])
    refine -- "EXECUTION_ERROR<br/>route_to=DEEPSEEK" --> fix["deepseek_fix<br/>fix + re-run in sandbox"]
    fix --> refine
    refine -- "PLAN_DEFECT<br/>route_to=GEMINI" --> plan
    refine -- "AMBIGUOUS_INPUT<br/>route_to=HUMAN" --> esc{"human_escalation<br/>needs context"}
    refine -- "max_total_rounds reached" --> exhausted{"retry_exhausted_interrupt<br/>fix budget spent"}

    esc -- replan --> plan
    esc -- retry --> exec
    esc -- stop --> DONE

    exhausted -- replan --> plan
    exhausted -- human --> esc
    exhausted -- "execute (resume from last attribution)" --> exec
    exhausted -- stop --> DONE
```

Nine nodes, eight HTTP endpoints, one rule that overrides everything else:

> **A run converges only when outstanding patches are empty AND the sandbox reports no
> errors.** Any single unmet condition keeps the loop going, regardless of what the model
> claims.

| Review verdict | Where it goes |
| --- | --- |
| `PASS` with a clean sandbox | `END` |
| `max_total_rounds` reached (default 12) | `retry_exhausted_interrupt` |
| `AMBIGUOUS_INPUT` (`route_to=HUMAN`) | `human_escalation` — waits for the missing premise |
| `PLAN_DEFECT` (`route_to=GEMINI`) | back to `gemini_plan`, skipping review and approval |
| `EXECUTION_ERROR` (`route_to=DEEPSEEK`) | `deepseek_fix`; after `max_local_retries` consecutive failures, escalates to `gemini_plan` |
| Fix budget spent | interrupt; `retry_more` resumes from the point the last attribution pointed at |

### Screenshots

> **Placeholder.** Drop a screenshot or animated GIF of a live run here — the approval
> checkpoint plus the sandbox verdict is the most convincing single frame.
>
> 1. Save it as `docs/assets/run-demo.gif` (or `.png`).
> 2. Replace the comment below with:
>    `![A workflow run reaching the approval checkpoint](docs/assets/run-demo.gif)`
> 3. Keep it under ~5 MB; GitHub renders GIFs inline but stops at that size.

<!-- ![TODO: replace with docs/assets/run-demo.gif — approval checkpoint + sandbox verdict] -->

---

## Quick start

### 1. Install

```bash
cd langgraph-collab/backend
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> `pytest` is a **production dependency**, not just a dev one. The sandbox shells out to
> `python -m pytest` on every execution round, so a missing pytest breaks the verification
> path at runtime.

### 2. Configure keys

```bash
cp .env.example .env     # then fill in the variables named by each role's api_key_env
```

The names in `.env.example` are a worked example, not a contract. Which variable a role
reads is decided by that role's `api_key_env` in `config.yaml` — one gateway key can serve
two roles, or each role can have its own.

| Variable | Purpose in the shipped example |
| --- | --- |
| `MODELGO_API_KEY` | shared by the `gemini` and `gpt` roles (same gateway) |
| `DEEPSEEK_API_KEY` | DeepSeek official key for the `deepseek` role |
| `GOOGLE_API_KEY` / `OPENAI_API_KEY` | only used if a role's `provider` is switched to `google` / `openai` without an explicit `api_key_env` |

`.env` is git-ignored. Model names, endpoints, and token budgets all live in
`langgraph-collab/backend/config.yaml`, where every role declares
`provider` / `name` / `base_url` / `api_key_env` / `temperature` / `max_tokens`.

### 3. Run it

```bash
# any platform — defaults to 127.0.0.1:8000
python start.py
python start.py 8010        # or pick a port

# Windows convenience wrapper
run-backend.cmd

# confirm
curl http://127.0.0.1:8000/health
```

`start.py` loads `.env` first (printing variable *names*, never values), then warns about
any missing key without refusing to start — so `/health` reports the truth instead of the
process dying quietly.

> **Run one worker only.** Thread locks and in-flight stop requests live in process memory,
> so start uvicorn with a single worker (`--workers 1`, the default). A stop requested while
> a node is running is not persisted until that node finishes, and a restart drops any
> pending stop request.

### 4. Start on login (Windows, optional)

```powershell
cd langgraph-collab\backend

# register the task and start it now, waiting for /health
powershell -NoProfile -ExecutionPolicy Bypass -File service\setup-autostart.ps1 -StartNow

# task state, port, health, and log tail in one screen
powershell -NoProfile -ExecutionPolicy Bypass -File service\status-backend.ps1

# uninstall (add -StopProcess to also stop the service)
powershell -NoProfile -ExecutionPolicy Bypass -File service\remove-autostart.ps1 -StopProcess
```

Task name defaults to `LangGraphCollabBackend` (`-TaskName`), port to 8000 (`-Port`), and
the trigger fires 30 s after login (`-DelaySeconds`). The launcher checks the port before
starting, so a stray instance cannot fight it, and the task retries on failure. No drive
letters or usernames are hard-coded — everything derives from `$PSScriptRoot` / `%~dp0`,
so a clone works from any directory. Details in
[service/README.md](langgraph-collab/backend/service/README.md).

### 5. Install the DSH plugin

From a DSH session, ask the agent to run `plugin_manager install_bundle` with this repo's
`dslg-plugin` directory as the target. The seven tools below become available immediately.

---

## DSH tools

| Tool | What it does |
| --- | --- |
| `langgraph_collab_submit` | Submit a task (`thread_id` + `message`). Runs until a checkpoint and returns the plan, the review, and a recommended action. |
| `langgraph_collab_approve` | Decide at a checkpoint. Supports the eight actions below. |
| `langgraph_collab_retry` | Resume a thread left mid-call on a non-interrupt work node (for example `gpt_review` or `deepseek_execute`) by re-running the pending node from the checkpoint. Not for human breakpoints. |
| `langgraph_collab_stop` | Terminate a run through the control plane. At a pending interrupt it sets `force_stop` and releases the checkpoint without resuming the graph, so it triggers no model call. While a request is in flight the stop is registered in-process (`stop_status: requested`) and persisted at the next node boundary; a failed deferred write is reported as `persistence_failed`. |
| `langgraph_collab_state` | Read one thread's state without resuming it: `next`, `running`, `pending_approval`, `approval_stage`, `stop_status` and the plan/review values. Read-only — useful for checking a thread whose `approve` call failed. |
| `langgraph_collab_get_models` | Show each role's provider, model, endpoint, token budget, and whether its key is configured (**never the key itself**). |
| `langgraph_collab_set_model` | Change one role's model fields (`name`, `provider`, `base_url`, `api_key_env`, `temperature`, `max_tokens`, `reasoning_effort`, `disable_thinking`, `request_timeout`). `reasoning_effort: ""` clears the key and restores the provider default. Writes back atomically and rebuilds the graph; the next submission picks it up. |

### Eight approval actions

| `action` | Meaning | Checkpoint | Arguments |
| --- | --- | --- | --- |
| `approve` | Proceed with the current plan | `human_approval` | optional `comment` |
| `revise_partial` | Direction is fine; let the planner adjust steps (version + 1) | `human_approval` | `comment`, optional `plan_mode` |
| `replan_full` | Direction is wrong; redo the approach | `human_approval` | `comment`, optional `plan_mode` |
| `replan` | Supply missing context and replan | `human_escalation`, `retry_exhausted_interrupt`, `plan_budget_interrupt` | `comment`, optional `plan_mode` (`partial` / `full`) |
| `retry` | The problem is in execution; re-run without replanning | `human_escalation` | optional `comment` |
| `retry_more` | Add fix rounds after exhaustion | `retry_exhausted_interrupt` | `extra_retries` (default 1) |
| `execute` | Run the current plan as-is, no extra planning budget | `plan_budget_interrupt` | optional `comment` |
| `stop` | Terminate | any checkpoint | — |

Field-by-field usage and phrasing for each checkpoint are in
[dslg-plugin/USAGE.md](dslg-plugin/USAGE.md).

---

## Verification

```bash
cd langgraph-collab/backend
pytest -v          # 731 passed
```

The suite uses fake model clients (`fakes.py`) plus real `pytest` subprocesses — no network,
no API keys, no cost. 26 files cover routing, sandbox behaviour, structured-output parsing,
the HTTP layer, the model-config endpoint, the autostart scripts, and the recovery paths
behind every checkpoint.

Plugin checks run without a backend:

```powershell
cd dslg-plugin

# schema validity, using DSH's own assertSupportedJsonSchema
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_schema_check.mjs"

# tool unit tests with a stubbed fetch (58 assertions)
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_model_tools.mjs"

# checkpoint copy for all three interrupt types (18 assertions)
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_pending_labels.mjs"

# bounded /state re-read: the three-read cap and every early exit (23 assertions)
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_bounded_poll.mjs"

# stop status labels and in-flight/deferred truthfulness (10 assertions)
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_stopped_status.mjs"

# recovery paths, state-gate echo and transport-failure reporting (30 assertions)
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_recovery_and_truth.mjs"

# gate echo on approve/replan (7 assertions)
$env:ELECTRON_RUN_AS_NODE="1"; & $env:DSH_NODE_EXECUTABLE "_test_gate_echo.mjs"
```

End-to-end scripts that need a real backend: `_e2e.mjs` (33 assertions, pairs with
`backend/_plugin_e2e_server.py`) and `_e2e_escalation.mjs` (20 assertions). Scripts that hit
live APIs and cost money live in `backend/` (`_live_check.py`, `_demo_fix_loop.py`,
`_acceptance.py`, `_edge_cases.py`, `_verify_thread.py`) and are deliberately outside pytest.

---

## Documentation

| Document | For | Contents |
| --- | --- | --- |
| [dslg-plugin/USAGE.md](dslg-plugin/USAGE.md) | **End users** | First-time setup, the day-to-day four-step loop, action phrasing, troubleshooting |
| [dslg-plugin/README.md](dslg-plugin/README.md) | Plugin developers | Tool declarations, endpoint config, install and self-test commands |
| [langgraph-collab/backend/README.md](langgraph-collab/backend/README.md) | Backend developers | Endpoints, nodes, config keys, structured output, sandbox execution, convergence semantics |
| [langgraph-collab/backend/service/README.md](langgraph-collab/backend/service/README.md) | Operators | Autostart parameters, task configuration, log locations, troubleshooting |
| [docs/architecture-and-lessons.md](docs/architecture-and-lessons.md) | **Maintainers** | Design decisions, boundary conditions, and hard-won constraints — read this before changing routing, sandbox, or model config |
| [docs/guides/README.md](docs/guides/README.md) | Anyone curious about the history | Six design-document revisions; read `-4` only |
| [README.zh-CN.md](README.zh-CN.md) | Chinese readers | Simplified Chinese documentation |

---

## License

[MIT](LICENSE)
