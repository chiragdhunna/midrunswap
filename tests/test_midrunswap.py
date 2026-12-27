import operator
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Annotated, NotRequired, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from midrunswap.bench import PAUSES, UPGRADES, one_upgrade
from midrunswap.ledger import Ledger, Unsure, rehearsal
from midrunswap.migrate import MigrationError, Migrator, Plan
from midrunswap.rehearse import rehearse

EXAMPLES = Path(__file__).parents[1] / "examples"


class A(TypedDict):
    x: int
    log: Annotated[list, operator.add]


class B(TypedDict):
    y: int
    log: Annotated[list, operator.add]


class C(TypedDict):
    x: int
    log: Annotated[list, operator.add]
    note: NotRequired[str]


def graph(schema=A, first="ask", after="act"):
    def ask(state):
        return {"log": [f"answer {interrupt('?')}"]}

    def build():
        g = StateGraph(schema)
        g.add_node(first, ask)
        g.add_node(after, lambda s: {"log": [after]})
        g.add_edge(START, first)
        g.add_edge(first, after)
        g.add_edge(after, END)
        return g

    return build


def cfg(thread="t"):
    return {"configurable": {"thread_id": thread}}


@pytest.fixture
def saver():
    s = InMemorySaver()
    app = graph()().compile(checkpointer=s)
    for i in range(6):
        app.invoke({"x": i, "log": ["start"]}, cfg(f"t{i}"))
    return s


def test_the_problem_is_real(saver):
    """LangGraph reports success and runs nothing after a rename."""
    app = graph(first="review")().compile(checkpointer=saver)
    result = app.invoke(Command(resume="yes"), cfg("t0"))
    assert result == {"x": 0, "log": ["start"]}
    assert app.get_state(cfg("t0")).next == ()


def test_renamed_node(saver):
    m = Migrator(graph(), graph(first="review"), saver, Plan(nodes={"ask": "review"}))
    assert {t.status for t in m.scan()} == {"migrate"}
    assert m.migrate("t0").status == "migrated"
    result = m.new.invoke(Command(resume="yes"), cfg("t0"))
    assert result["log"] == ["start", "answer yes", "act"]


def test_renamed_key_keeps_its_value_and_lists_are_not_doubled(saver):
    m = Migrator(graph(), graph(B), saver, Plan(keys={"x": "y"}))
    m.run()
    for i in range(6):
        assert m.new.get_state(cfg(f"t{i}")).values == {"y": i, "log": ["start"]}


def test_no_node_runs_during_a_migration(saver):
    ran = []

    def new():
        g = graph(first="review")()
        g.add_node("spy", lambda s: ran.append(1))
        g.add_edge("review", "spy")
        return g

    Migrator(graph(), new, saver, Plan(nodes={"ask": "review"})).run()
    assert ran == []


def test_unmapped_changes_block_and_change_nothing(saver):
    m = Migrator(graph(), graph(B, first="ask_user"), saver)
    before = [c.checkpoint["id"] for c in saver.list(None)]
    found = m.scan()[0]
    assert found.status == "blocked"
    text = " ".join(found.problems)
    assert "did it become 'ask_user'?" in text
    assert "'x' is gone" in text
    assert "'y' is new and has no default" in text
    with pytest.raises(MigrationError, match="nothing was changed"):
        m.run()
    assert [c.checkpoint["id"] for c in saver.list(None)] == before


def test_optional_keys_and_safe_changes_need_no_plan(saver):
    m = Migrator(graph(), graph(C), saver)
    assert {t.status for t in m.scan()} == {"ready"}


def test_rollback(saver):
    m = Migrator(graph(), graph(first="review"), saver, Plan(nodes={"ask": "review"}))
    m.run()
    assert all(m.rollback(f"t{i}") for i in range(6))
    assert not m.rollback("t0")  # only once
    result = m.old.invoke(Command(resume="no"), cfg("t0"))
    assert result["log"] == ["start", "answer no", "act"]
    assert {t.status for t in m.scan()} == {"finished", "migrate"}


def test_a_thread_that_moved_on_is_not_rolled_back(saver):
    m = Migrator(graph(), graph(first="review"), saver, Plan(nodes={"ask": "review"}))
    m.run()
    m.new.invoke(Command(resume="yes"), cfg("t0"))
    assert not m.rollback("t0")
    assert m.new.get_state(cfg("t0")).values["log"][-1] == "act"


def test_running_twice_is_harmless(saver):
    m = Migrator(graph(), graph(first="review"), saver, Plan(nodes={"ask": "review"}))
    assert len(m.run()["migrated"]) == 6
    assert m.run()["migrated"] == []


def test_failed_canary_undoes_everything(saver):
    m = Migrator(graph(), graph(first="review"), saver, Plan(nodes={"ask": "review"}))
    with pytest.raises(MigrationError, match="canary t0 failed: bad"):
        m.run(canary=2, check=lambda t: "bad")
    assert {t.status for t in m.scan()} == {"migrate"}
    assert m.old.get_state(cfg("t0")).next == ("ask",)


def test_a_node_can_be_mapped_to_the_end(saver):
    m = Migrator(graph(), graph(first="review"), saver, Plan(nodes={"ask": END}))
    m.migrate("t0")
    assert m.new.get_state(cfg("t0")).next == ()
    assert m.new.get_state(cfg("t0")).values["log"] == ["start"]


def test_parallel_nodes():
    def build(names):
        def make():
            g = StateGraph(A)
            for n in names:
                g.add_node(n, lambda s, n=n: {"log": [n]})
                g.add_edge(START, n)
                g.add_edge(n, END)
            return g

        return make

    s = InMemorySaver()
    app = build(["a", "b"])().compile(checkpointer=s, interrupt_before=["a", "b"])
    app.invoke({"x": 1, "log": []}, cfg())
    m = Migrator(build(["a", "b"]), build(["c", "d"]), s, Plan(nodes={"a": "c", "b": "d"}))
    assert set(m.migrate("t").goes_to) == {"c", "d"}
    assert sorted(m.new.invoke(None, cfg())["log"]) == ["c", "d"]


def test_half_finished_parallel_step_is_blocked():
    def build():
        g = StateGraph(A)
        g.add_node("quick", lambda s: {"log": ["quick"]})
        g.add_node("slow", lambda s: {"log": [interrupt("?")]})
        for n in ("quick", "slow"):
            g.add_edge(START, n)
            g.add_edge(n, END)
        return g

    s = InMemorySaver()
    build().compile(checkpointer=s).invoke({"x": 1, "log": []}, cfg())
    m = Migrator(build, build, s)
    assert m.look("t").problems == ("a parallel step is half finished",)


@pytest.mark.parametrize(
    "plan", [Plan(nodes={"nope": "act"}), Plan(nodes={"ask": "nope"}), Plan(keys={"x": "nope"})]
)
def test_typos_in_the_plan(saver, plan):
    with pytest.raises(MigrationError, match="nope"):
        Migrator(graph(), graph(), saver, plan)


@pytest.mark.parametrize("name", UPGRADES)
def test_every_upgrade_is_exact(name):
    assert one_upgrade(name, "midrunswap", 1) == {"correct": len(PAUSES)}


def test_ledger(tmp_path):
    ledger, calls = Ledger(tmp_path / "l.db"), []

    def act():
        calls.append(1)
        return {"id": 7}

    assert ledger.once("pay:1", act) == ledger.once("pay:1", act) == {"id": 7}
    assert calls == [1]
    with rehearsal() as planned:
        assert ledger.once("pay:2", act, rehearsal_result="fake") == "fake"
        assert ledger.once("pay:1", act) == {"id": 7}
    assert planned == ["pay:2"]
    assert calls == [1]
    with pytest.raises(ZeroDivisionError):
        ledger.once("pay:3", lambda: 1 / 0)
    with pytest.raises(Unsure):
        ledger.once("pay:3", act)
    ledger.settle("pay:3", happened=False)
    ledger.once("pay:3", act)
    assert calls == [1, 1]
    ledger.close()


def test_rehearsal_uses_a_copy(tmp_path):
    path = tmp_path / "t.db"
    db = sqlite3.connect(path, check_same_thread=False)
    app = graph()().compile(checkpointer=SqliteSaver(db))
    app.invoke({"x": 1, "log": []}, cfg())
    assert rehearse(path, graph(), "t") is None
    assert rehearse(path, graph(first="review"), "t") == "there is nothing to resume"
    assert app.get_state(cfg()).next == ("ask",)
    db.close()


def test_example_end_to_end(tmp_path):
    def call(*args):
        return subprocess.run(
            [sys.executable, *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )

    assert call(str(EXAMPLES / "old_agent.py")).returncode == 0
    files = ["--db", "threads.db", "--old", f"{EXAMPLES / 'old_agent.py'}:build"]
    files += ["--new", f"{EXAMPLES / 'new_agent.py'}:build"]
    swap = ["-m", "midrunswap"]
    scan = call(*swap, "scan", *files)
    assert scan.returncode == 1
    assert "20 blocked" in scan.stdout
    files += ["--plan", str(EXAMPLES / "plan.toml")]
    assert "20 migrate" in call(*swap, "scan", *files).stdout
    done = call(*swap, "run", *files, "--rehearse", "true")
    assert done.returncode == 0, done.stderr
    assert "moved 20 threads (5 first as a canary)" in done.stdout
    assert "PAID" not in done.stdout
    assert (tmp_path / "threads.db.before-v2").exists()
    assert "put 20 threads back" in call(*swap, "rollback", *files).stdout
    assert call(*swap, "scan", "--db", "nope.db", *files[2:]).returncode == 2
