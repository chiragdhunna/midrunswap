"""Upgrade a refund agent while many of its runs are paused, in three ways.

Everything here is real LangGraph with a real SQLite checkpointer. Only the outside world
is a list that records what the agent did.
"""

from __future__ import annotations

import operator
import sqlite3
import tempfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from midrunswap.migrate import Migrator, Plan

PAUSES = ("hold", "approve", "pay", "notify")
World = list[tuple[str, str]]


class Old(TypedDict):
    order: str
    amount: int
    log: Annotated[list[str], operator.add]


class RenamedKey(TypedDict):
    order: str
    total: int
    log: Annotated[list[str], operator.add]


class NewKey(TypedDict):
    order: str
    amount: int
    currency: str
    log: Annotated[list[str], operator.add]


def agent(world: World, schema: type = Old, steps: dict[str, str] | None = None) -> StateGraph:
    """``steps`` maps each node name to what it does, in order."""
    steps = steps or {n: n for n in ("intake", *PAUSES)}
    money = "total" if schema is RenamedKey else "amount"

    def node(name: str, job: str) -> Callable:
        def run(state: dict) -> dict:
            if job == "approve":
                interrupt(f"Refund {state[money]}?")
            elif job in ("hold", "pay", "notify"):
                note = f"{state[money]} {state['currency'] if schema is NewKey else 'INR'}"
                world.append((state["order"], f"{job} {note}"))
            return {"log": [name]}

        return run

    graph = StateGraph(schema)
    names = list(steps)
    for name in names:
        graph.add_node(name, node(name, steps[name]))
    for a, b in zip([START, *names], [*names, END], strict=True):
        graph.add_edge(a, b)
    return graph


def _steps(**changes: str | None) -> dict[str, str]:
    """The old steps with some renamed, or removed with None."""
    named = {n: changes.get(n, n) for n in ("intake", *PAUSES)}
    return {new: old for old, new in named.items() if new}


UPGRADES: dict[str, tuple[str, type, dict[str, str], Plan]] = {
    "extra step": (
        "A fraud check is added before the payment",
        Old,
        {"intake": "intake", "hold": "hold", "approve": "approve", "fraud": "fraud"}
        | {"pay": "pay", "notify": "notify"},
        Plan(),
    ),
    "renamed node": (
        "approve becomes manager_approval",
        Old,
        _steps(approve="manager_approval"),
        Plan(nodes={"approve": "manager_approval"}),
    ),
    "removed node": (
        "hold is no longer needed",
        Old,
        _steps(hold=None),
        Plan(nodes={"hold": "approve"}),
    ),
    "renamed state key": (
        "amount becomes total",
        RenamedKey,
        _steps(),
        Plan(keys={"amount": "total"}),
    ),
    "new state key": (
        "currency is now required",
        NewKey,
        _steps(),
        Plan(defaults={"currency": "INR"}),
    ),
    "all nodes renamed": (
        "Every step gets a new name",
        Old,
        {
            "start_case": "intake",
            "hold_funds": "hold",
            "ask_manager": "approve",
            "send_money": "pay",
            "send_mail": "notify",
        },
        Plan(
            nodes={"hold": "hold_funds", "approve": "ask_manager"}
            | {"pay": "send_money", "notify": "send_mail"}
        ),
    ),
}


def drive(graph: Any, config: dict) -> bool:
    """Resume until the run ends. True if LangGraph says that it finished."""
    for _ in range(12):
        if not graph.get_state(config).next:
            return True
        graph.invoke(Command(resume=True), config)
    return False


def expected(upgrade: str, pause: str) -> Counter:
    jobs = Counter({"hold": 1, "pay": 1, "notify": 1})
    if upgrade == "removed node" and pause == "hold":
        jobs["hold"] = 0
    return +jobs


def judge(world: World, order: str, want: Counter, finished: bool) -> str:
    did = Counter(action.split()[0] for o, action in world if o == order)
    if any(did[j] > want[j] for j in did):
        return "repeated an action"
    if did != want:
        return "lost an action" if finished else "crashed"
    return "correct" if finished else "crashed"


def one_upgrade(name: str, way: str, per_pause: int) -> Counter:
    _, schema, steps, plan = UPGRADES[name]
    world: World = []
    results: Counter = Counter()

    def old() -> StateGraph:
        return agent(world)

    def new() -> StateGraph:
        return agent(world, schema, steps)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        db = sqlite3.connect(Path(folder) / "threads.db", check_same_thread=False)
        saver = SqliteSaver(db)
        paused = [(f"{p}-{i}", p) for p in PAUSES for i in range(per_pause)]
        for order, pause in paused:
            stop = [] if pause == "approve" else [pause]
            graph = old().compile(checkpointer=saver, interrupt_before=stop)
            config = {"configurable": {"thread_id": order}}
            graph.invoke({"order": order, "amount": 500, "log": []}, config)
            while graph.get_state(config).next != (pause,):
                graph.invoke(Command(resume=True), config)
        if way == "midrunswap":
            Migrator(old, new, saver, plan).run()
        graph = new().compile(checkpointer=saver)
        for order, pause in paused:
            config = {"configurable": {"thread_id": order}}
            finished = False
            try:
                if way == "start over":
                    config = {"configurable": {"thread_id": f"{order}-again"}}
                    first = {"order": order, "log": []}
                    first["total" if schema is RenamedKey else "amount"] = 500
                    if schema is NewKey:
                        first["currency"] = "INR"
                    graph.invoke(first, config)
                finished = drive(graph, config)
            except Exception:  # what a user of the old thread would run into
                finished = False
            results[judge(world, order, expected(name, pause), finished)] += 1
        db.close()
    return results


WAYS = ("just deploy", "start over", "midrunswap")


def run_bench(per_pause: int = 25) -> dict:
    out: dict = {"paused_runs_per_upgrade": per_pause * len(PAUSES), "upgrades": {}}
    for name, (what, *_) in UPGRADES.items():
        out["upgrades"][name] = {
            "what": what,
            **{way: dict(one_upgrade(name, way, per_pause)) for way in WAYS},
        }
    return out
