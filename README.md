<p align="center">
  <img src="docs/cover.svg" width="100%" alt="midrunswap: Your agent is waiting for an answer. You just renamed the step it waits at.">
</p>

<p align="center">
  <a href="https://github.com/chiragdhunna/midrunswap/actions/workflows/ci.yml"><img src="https://github.com/chiragdhunna/midrunswap/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB" alt="Python 3.11 or newer">
  <img src="https://img.shields.io/badge/cost-free%2C%20runs%20locally-2e7d32" alt="Free, runs locally">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-444" alt="MIT license"></a>
</p>

<p align="center"><a href="#results">Results</a> &nbsp;·&nbsp; <a href="#quick-start">Quick start</a> &nbsp;·&nbsp; <a href="#move-your-own-agent">Your agent</a> &nbsp;·&nbsp; <a href="#how-it-works">How it works</a> &nbsp;·&nbsp; <a href="#limits">Limits</a></p>

A refund agent pauses for a manager's approval. Meanwhile you deploy a new version, where the step `approve` is now called `manager_approval`. The manager says yes, LangGraph reports success, and **the refund is never paid**. There is no error, because the saved run points to a step that no longer exists.

**midrunswap moves paused runs to the new code.** It finds the runs that would break, moves a few first, checks them, then moves the rest. It can put them all back.

## Results

360 real LangGraph runs, paused at four different steps, then upgraded:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.svg">
  <img src="docs/results-light.svg" width="100%" alt="Out of 360 paused runs, 150 finished correctly after just deploying, 120 after starting over and all 360 with midrunswap.">
</picture>

- **Just deploying** silently lost an action in 90 runs and crashed 120.
- **Starting over** repeated an action, such as holding the money twice, in 240 runs.

Correct runs for each kind of upgrade, out of 60:

| Change | Just deploy | Start over | midrunswap |
| --- | --- | --- | --- |
| A fraud check is added before the payment | 60 | 15 | **60** |
| approve becomes manager_approval | 45 | 15 | **60** |
| hold is no longer needed | 45 | 45 | **60** |
| amount becomes total | 0 | 15 | **60** |
| currency is now required | 0 | 15 | **60** |
| Every step gets a new name | 0 | 15 | **60** |

Measured with LangGraph 1.3.6 and its SQLite checkpointer. The agent's steps are simple functions, not model calls. Full data: [`results/bench.json`](results/bench.json).

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Everything runs on your computer, with no account and no API key.

```sh
git clone https://github.com/chiragdhunna/midrunswap.git
cd midrunswap
uv sync
uv run python examples/old_agent.py
```

That leaves 20 refunds waiting for approval. See what the new version would do to them:

```sh
uv run midrunswap scan --db threads.db --old examples/old_agent.py:build --new examples/new_agent.py:build
```

```text
20 threads: 20 blocked
     20  paused at approve: state key 'amount' is gone
     20  paused at approve: state key 'currency' is new and has no default
     20  paused at approve: state key 'total' is new and has no default
     20  paused at approve: node 'approve' is gone; did it become 'manager_approval'?
```

Now move them with a plan that explains the changes:

```sh
uv run midrunswap run --db threads.db --old examples/old_agent.py:build --new examples/new_agent.py:build --plan examples/plan.toml --rehearse true
```

## Move your own agent

`--old` and `--new` point to functions that return your graph **before** `compile()`. Keep the old version around until the move is done. Then describe what names alone cannot tell:

```toml
name = "v2"

[nodes]            # old step = new step, or "__end__" to finish the run
approve = "manager_approval"

[keys]             # old state key = new state key
amount = "total"

[defaults]         # values for state keys that are new
currency = "INR"
```

1. Stop the workers, so that nothing resumes during the move.
2. `scan` shows every problem and changes nothing. It exits with 1 while any run is blocked, so it also works as a check in CI.
3. `run` copies the database first, then moves five runs as a canary, then the rest. If anything fails, it puts all of them back.
4. Start the new version. `rollback` returns every run that has not continued yet.

### Do outside actions once

LangGraph starts a paused step from its first line when it resumes, so an action before the pause can happen twice. Wrap payments, emails and similar actions:

```python
from midrunswap.ledger import Ledger

ledger = Ledger("actions.db")
ledger.once(f"pay:{order}", lambda: payments.refund(order))
```

If the process dies in the middle of an action, the ledger refuses to guess and asks a person to settle it.

`--rehearse true` resumes the canary runs on a copy of the database and gives `true` to every question. Ledger actions are held back there. **Anything not wrapped in a ledger really happens,** so use it only once your actions are wrapped.

## How it works

```mermaid
flowchart LR
    A[Paused run] --> B{Do its step and<br>state still exist?}
    B -->|yes| C[Nothing to do]
    B -->|no, plan covers it| D[Add a checkpoint on top<br>with new names]
    B -->|no plan| E[Blocked,<br>nothing changes]
    D --> F{Canary fine?}
    F -->|yes| G[Move the rest]
    F -->|no| H[Put all back]
```

- **No agent code runs during a move.** A temporary helper node tells LangGraph what to schedule next, and is never saved in your graph.
- **History stays.** The old checkpoint is still below the new one, and that is what a rollback restores.
- **Lists are not doubled.** Values with a reducer are replaced, not appended.

## Limits

- The command line supports the SQLite checkpointer. The Python class takes any LangGraph checkpointer, but only SQLite and in-memory were tested.
- Runs paused inside a subgraph, a `Send` fan-out or a half-finished parallel step are reported as blocked.
- It moves names and values. If a key keeps its name but changes its meaning, such as rupees to paise, it cannot tell.
- It does not judge whether a new prompt or model behaves well.

## Development

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

CI runs these checks on Linux and Windows with Python 3.11 and 3.13, then builds the package and runs it in a clean environment. Pushing a `v*` tag publishes a GitHub release.

## License

[MIT](LICENSE) © 2026 Chirag Dhunna
