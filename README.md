# AgentOps: Full Production Lifecycle - Build, Deploy, Scale & Monitor

A hands-on workshop on running a multi-agent system the way it is run in production:
tracing, prompt versioning, user feedback, evaluation, online scoring, dashboards,
alerting and a quality gate.

The running example is the **Vaccine Operations Assistant**: a **LangGraph** supervisor
routing between shipment, storage and deviation specialists over a mock vaccine-logistics
world, fully instrumented with **Langfuse** and evaluated with **DeepEval**.

> All data in this repo is synthetic and for teaching only. It is not operational,
> storage or medical guidance.

Everything runs locally in VS Code or Cursor, on macOS or Windows.

## Getting started

1. **Clone and open** the repo in VS Code or Cursor.
2. **Run the setup command** from the repo folder, with Python 3.11 or newer:

   macOS / Linux: `python3 tests/check_setup.py`   ·   Windows: `py tests\check_setup.py`

   It creates the virtual environment (`.venv`), installs the packages, creates `.env` from
   `.env.example`, then checks everything: Python, the environment and pip, the packages, your
   keys, one model call, Langfuse, and the local ports the scaling demo uses. Every failed
   line says what to do. It is safe to run again at any time; `--no-install` only checks.
3. **Add your keys** in `.env`, then run the setup command again until every line says `OK`.
   - `OPENAI_API_KEY` — your LLM hub key, or a plain OpenAI key (`sk-…`)
   - `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` — from your
     [Langfuse Cloud](https://cloud.langfuse.com) project (Settings → API Keys)
4. **Activate the environment** in your terminal: `source .venv/bin/activate` (macOS / Linux) or
   `.venv\Scripts\activate.bat` (Windows — use **Command Prompt**, not PowerShell; company
   laptops often block PowerShell scripts).
5. **Open** `workshop/00_setup_and_agent.ipynb`, pick `.venv` as the kernel, run top to bottom.

<details><summary>Doing the setup by hand instead</summary>

```bash
python3 -m venv .venv && source .venv/bin/activate      # Windows: py -m venv .venv   then   .venv\Scripts\activate.bat
pip install -r requirements.txt
```

Then copy `.env.example` to `.env`, fill it in, and run `python tests/check_setup.py`.
</details>

### Which model endpoint is used

| Your key | Where calls go |
| --- | --- |
| an LLM hub key | the Pfizer LLM hub (`llm_hub_base_url` in `config.yaml`) — the default |
| a plain OpenAI key (`sk-…`) | `api.openai.com` |
| any key, with `OPENAI_BASE_URL` set in `.env` | that URL — an explicit setting always wins |

The agent and judge models are set in `config.yaml` (`agent_model`, `judge_model`).
HTTPS uses the operating system's certificate store, so it works behind a corporate proxy.

## Notebooks

Run them in order — 03 must run before 04 and 05 (it seeds the dataset and ships v2).

| Notebook | What happens |
| --- | --- |
| `00_setup_and_agent` | keys and connection check; the mock world, the specialists' tools, v1 prompts, the graph; first traces; PII masking |
| `01_prompt_versioning` | labels, staging → promote → rollback, fallbacks |
| `02_tracing_and_feedback` | trace anatomy, sessions, timeout/retry demo, tags; user feedback as scores |
| `03_evaluation` | golden dataset (frozen), baseline run, rule evaluators, hand-built judges and bias checks, DeepEval, managed evaluator, annotation, ship v2 and prove it |
| `04_production_online_eval` | simulated production traffic, online scoring (trace / observation / session level), promote failures, dashboards and Metrics API |
| `05_incident_alerting_ci` | baseline → v3 incident → alert → rollback; the quality gate, passing and blocking |

## Repo layout

| Path | What |
| --- | --- |
| `workshop/` | The six module notebooks |
| `app/` | The reusable package the notebooks import (agent, tools, prompts, evaluators, trace reader, …) |
| `data/` | Mock world, storage-rules knowledge base, golden test items |
| `config.yaml` | Models, endpoints and names (no secrets) |
| `app/router.py`, `app/server.py`, `app/chat_page.html` | The scaling demo: router + chat page, and the app server it starts twice |
| `tests/check_setup.py` | One command that checks this laptop is ready |
| `tests/run_evals.py` | The quality gate (thresholds in `tests/quality_threshold.json`) |
| `.github/workflows/eval-gate.yml` | The same gate as a pull-request check, via `langfuse/experiment-action` |

## Two apps, one conversation (scaling)

Two copies of the assistant run side by side on your laptop and share one database, so a
conversation started on one continues on the other. One command starts everything:

```bash
python -m app.router
```

(Windows without an activated environment: `.venv\Scripts\python -m app.router`.)
It prints the three addresses and opens the chat page:

| What | Address |
| --- | --- |
| Chat page and router | `http://127.0.0.1:8100` |
| App copy `app-1` | `http://127.0.0.1:8101` |
| App copy `app-2` | `http://127.0.0.1:8102` |

On the page, each new message goes to the other copy than the one before (or pin one copy),
you can stop and start a copy, and you see which copy answered each message, the request log
and every saved checkpoint. Press `Ctrl+C` in the terminal to stop everything.

- **A port is already in use?** Change it under `scale_demo` in `config.yaml` and start again.
- **Start fresh?** Delete `data/ops_state.sqlite*` (the shared database) while nothing is running.
- **Run the pieces yourself:** `python -m app.router --no-spawn`, and in two more terminals
  `python -m app.server --name app-1` and `python -m app.server --name app-2`.

## The quality gate

The gate re-runs the frozen golden dataset (`vaxops-golden-v1`, 22 items) against the agent
and compares run-level scores to the bar in `tests/quality_threshold.json`.

```bash
python tests/run_evals.py                      # exit code 0 = pass, 1 = blocked
SABOTAGE_BREVITY=1 python tests/run_evals.py   # shows the gate blocking a regression (macOS / Linux)
```

On Windows Command Prompt: `set SABOTAGE_BREVITY=1` then `python tests\run_evals.py`
(and `set SABOTAGE_BREVITY=` afterwards). Notebook 05 runs both for you.

Prerequisite: notebooks 00 and 03 have run against your Langfuse project (prompts and
dataset exist, v2 is in production).

In CI the same file runs on every pull request: add `OPENAI_API_KEY`,
`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` as GitHub Actions secrets and `LANGFUSE_HOST`
as a variable; a regression fails the check and the score table is posted as a comment.

### Where an LLM hub key does not work

The hub is only reachable from inside the company network. Anything where **your laptop**
makes the model call works with a hub key (the agent, the notebooks, the judges, DeepEval,
the gate run locally). Anything where **someone else's server** makes the call does not:

| Where | Why | What to do |
| --- | --- | --- |
| Langfuse Cloud features that call a model for you — managed LLM-as-a-judge evaluators, the Playground, prompt experiments started from the UI | Langfuse's servers cannot reach the hub (and you should not hand them the hub key) | use a plain OpenAI key for the LLM connection, or run the same judge from your laptop (notebooks 03 and 04 do this) |
| The gate on GitHub-hosted runners | the runner is outside the network | use a plain OpenAI key as the `OPENAI_API_KEY` secret, or a self-hosted runner inside the network |

Tracing, prompts, datasets, scores, dashboards, monitors and annotation are unaffected —
they never call a model from Langfuse's side.
