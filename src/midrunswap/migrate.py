"""Move paused LangGraph threads from one version of a graph to another.

A paused thread remembers the name of the node it should run next and the values of its
state. When either no longer exists in the new code, LangGraph does not complain: it finds
nothing to run and reports success. This module finds those threads first, and rewrites
their latest checkpoint so that they continue at the right place.

Nothing is overwritten. A migration adds a checkpoint on top of the old one, so a rollback
only has to put the old one back on top.
"""

from __future__ import annotations

import difflib
import typing
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from langgraph.channels.binop import BinaryOperatorAggregate
from langgraph.channels.last_value import LastValue
from langgraph.graph import END, StateGraph
from langgraph.types import Overwrite

HELPER = "midrunswap_helper"
MARK = "midrunswap"


@dataclass(frozen=True)
class Plan:
    """What changed between the versions, as far as names cannot tell."""

    nodes: dict[str, str] = field(default_factory=dict)  # old node -> new node, or __end__
    keys: dict[str, str] = field(default_factory=dict)  # old state key -> new state key
    defaults: dict[str, Any] = field(default_factory=dict)  # values for keys that are new
    drop: frozenset[str] = frozenset()  # state keys that may be forgotten


@dataclass(frozen=True)
class Thread:
    id: str
    status: str  # finished, ready, migrate, blocked or migrated
    paused_at: tuple[str, ...] = ()
    goes_to: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()


class MigrationError(Exception):
    pass


def _config(thread: str, **metadata: str) -> dict:
    config: dict = {"configurable": {"thread_id": thread}}
    if metadata:
        config["metadata"] = metadata
    return config


def _guess(name: str, options: Iterable[str]) -> str:
    close = difflib.get_close_matches(name, list(options), n=1, cutoff=0.4)
    return f"; did it become {close[0]!r}?" if close else ""


class Migrator:
    def __init__(
        self,
        old: Callable[[], StateGraph],
        new: Callable[[], StateGraph],
        checkpointer: Any,
        plan: Plan = Plan(),  # noqa: B008 - frozen
        name: str = "v2",
    ) -> None:
        """``old`` and ``new`` build a fresh, uncompiled graph each time they are called."""
        self.build_new, self.plan, self.name = new, plan, name
        self.saver = checkpointer
        old_builder, new_builder = old(), new()
        self.old = old_builder.compile(checkpointer=checkpointer)
        self.new = new_builder.compile(checkpointer=checkpointer)
        self.old_nodes, self.new_nodes = set(old_builder.nodes), set(new_builder.nodes)
        self.old_keys = set(typing.get_type_hints(old_builder.state_schema))
        self.new_keys = set(typing.get_type_hints(new_builder.state_schema))
        self.optional = set(getattr(new_builder.state_schema, "__optional_keys__", ()))
        self._check_plan()

    def _check_plan(self) -> None:
        p = self.plan
        for what, names, known in (
            ("old node", p.nodes, self.old_nodes),
            ("new node", p.nodes.values(), self.new_nodes | {END}),
            ("old state key", [*p.keys, *p.drop], self.old_keys),
            ("new state key", [*p.keys.values(), *p.defaults], self.new_keys),
        ):
            if unknown := set(names) - known:
                raise MigrationError(f"unknown {what} in the plan: {', '.join(sorted(unknown))}")

    def schema_problems(self) -> list[str]:
        """Changes to the state that no thread can survive without a decision."""
        p, found = self.plan, []
        renamed = {p.keys.get(k, k) for k in self.old_keys - p.drop}
        for key in sorted(renamed - self.new_keys):
            hint = _guess(key, self.new_keys - self.old_keys)
            found.append(f"state key {key!r} is gone{hint}")
        for key in sorted(self.new_keys - renamed - set(p.defaults) - self.optional):
            found.append(f"state key {key!r} is new and has no default")
        for key in sorted(self.new_keys):
            if type(self.new.channels.get(key)) not in (LastValue, BinaryOperatorAggregate):
                found.append(f"state key {key!r} uses a channel type that is not supported")
        return found

    def threads(self) -> list[str]:
        seen: dict[str, None] = {}
        for item in self.saver.list(None):
            configurable = item.config["configurable"]
            if not configurable.get("checkpoint_ns"):
                seen.setdefault(configurable["thread_id"])
        return sorted(seen)

    def look(self, thread: str) -> Thread:
        """Decide what one thread needs. Changes nothing."""
        state = self.old.get_state(_config(thread))
        if (state.metadata or {}).get(MARK) == self.name:
            return Thread(thread, "migrated", goes_to=self.new.get_state(_config(thread)).next)
        tasks = state.tasks
        paused = tuple(dict.fromkeys(t.name for t in tasks))
        if not tasks:
            raw = self.saver.get_tuple(_config(thread))
            waiting = [
                k.removeprefix("branch:to:")
                for k in (raw.checkpoint["channel_values"] if raw else {})
                if k.startswith("branch:to:")
            ]
            if waiting:  # saved by some other version of the graph
                text = f"waits for {', '.join(waiting)}, which the old graph does not have"
                return Thread(thread, "blocked", tuple(waiting), problems=(text,))
            return Thread(thread, "finished")
        problems = self.schema_problems()
        if any(t.path and str(t.path[0]) == "__pregel_push" for t in tasks):
            problems.append("it is paused inside a Send fan-out")
        if any(getattr(t, "state", None) for t in tasks):
            problems.append("it is paused inside a subgraph")
        if len(tasks) > 1 and any(t.result is not None for t in tasks):
            problems.append("a parallel step is half finished")
        goes_to = []
        for node in paused:
            target = self.plan.nodes.get(node, node)
            if target != END and target not in self.new_nodes:
                hint = _guess(node, self.new_nodes - self.old_nodes)
                problems.append(f"node {node!r} is gone{hint}")
            goes_to.append(target)
        if problems:
            return Thread(thread, "blocked", paused, problems=tuple(problems))
        p = self.plan
        same = tuple(goes_to) == paused and not (p.keys or p.defaults or p.drop)
        return Thread(thread, "ready" if same else "migrate", paused, tuple(goes_to))

    def scan(self) -> list[Thread]:
        return [self.look(t) for t in self.threads()]

    def _values(self, values: dict[str, Any]) -> dict[str, Any]:
        p = self.plan
        moved = {p.keys.get(k, k): v for k, v in values.items() if k not in p.drop}
        return {**p.defaults, **moved}

    def migrate(self, thread: str) -> Thread:
        """Add a checkpoint that continues at the right node with the renamed state."""
        before = self.look(thread)
        if before.status == "blocked":
            raise MigrationError(f"{thread}: {'; '.join(before.problems)}")
        if before.status != "migrate":
            return before
        want = self._values(self.old.get_state(_config(thread)).values)
        # A helper node that leads to exactly the nodes we want. Writing the state "as" that
        # node makes LangGraph schedule them, and runs no code at all.
        builder = self.build_new()
        builder.add_node(HELPER, lambda state: {})
        for node in before.goes_to:
            builder.add_edge(HELPER, node)
        helper = builder.compile(checkpointer=self.saver)
        update = {
            k: Overwrite(v) if isinstance(self.new.channels[k], BinaryOperatorAggregate) else v
            for k, v in want.items()
        }
        helper.update_state(_config(thread, **{MARK: self.name}), update, as_node=HELPER)
        after = self.new.get_state(_config(thread))
        expected = {n for n in before.goes_to if n != END}
        got = {k: v for k, v in after.values.items() if k in want}
        if set(after.next) != expected or got != want:
            self.rollback(thread)
            raise MigrationError(f"{thread}: the result was not as planned, so it was put back")
        return Thread(thread, "migrated", before.paused_at, before.goes_to)

    def rollback(self, thread: str) -> bool:
        """Put the checkpoint from before the migration back on top."""
        state = self.new.get_state(_config(thread))
        if (state.metadata or {}).get(MARK) != self.name:
            return False  # never migrated, or it has already moved on with the new code
        self.old.update_state(state.parent_config, None, as_node="__copy__")
        return True

    def run(
        self,
        canary: int = 5,
        check: Callable[[str], str | None] | None = None,
        skip_blocked: bool = False,
    ) -> dict[str, list[str]]:
        """Migrate a few threads, check them, then the rest. Undo everything on a failure.

        ``check`` gets a migrated thread id and returns a problem, or None if it is fine.
        """
        found = self.scan()
        blocked = [t for t in found if t.status == "blocked"]
        if blocked and not skip_blocked:
            first = blocked[0]
            raise MigrationError(
                f"{len(blocked)} threads are blocked, so nothing was changed. "
                f"First: {first.id}: {'; '.join(first.problems)}"
            )
        todo = [t.id for t in found if t.status == "migrate"]
        # Spread the canary over the different places where threads are paused.
        groups: dict[tuple[str, ...], list[str]] = {}
        for t in found:
            if t.status == "migrate":
                groups.setdefault(t.paused_at, []).append(t.id)
        first_wave: list[str] = []
        while len(first_wave) < min(canary, len(todo)):
            for ids in groups.values():
                if ids and len(first_wave) < canary:
                    first_wave.append(ids.pop(0))
        done: list[str] = []
        try:
            for wave in (first_wave, [t for t in todo if t not in set(first_wave)]):
                for thread in wave:
                    self.migrate(thread)
                    done.append(thread)
                if check and wave is first_wave:
                    for thread in wave:
                        if problem := check(thread):
                            raise MigrationError(f"canary {thread} failed: {problem}")
        except Exception:
            for thread in done:
                self.rollback(thread)
            raise
        return {
            "migrated": done,
            "canary": first_wave,
            "ready": [t.id for t in found if t.status == "ready"],
            "blocked": [t.id for t in blocked],
        }
