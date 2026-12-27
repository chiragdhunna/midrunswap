"""Resume a migrated thread on a copy of the database, without outside effects."""

from __future__ import annotations

import sqlite3
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph
from langgraph.types import Command

from midrunswap.ledger import rehearsal


def rehearse(
    database: str | Path, build: Callable[[], StateGraph], thread: str, answer: Any = True
) -> str | None:
    """Return what went wrong, or None. ``answer`` is given to any interrupt.

    Only actions wrapped in ``Ledger.once`` are held back. Anything else in your nodes
    really runs, so do not use this if they act on the world directly.
    """
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        source = sqlite3.connect(database)
        copy = sqlite3.connect(Path(folder) / "copy.db", check_same_thread=False)
        try:
            source.backup(copy)
            graph = build().compile(checkpointer=SqliteSaver(copy))
            config: dict = {"configurable": {"thread_id": thread}}
            before = graph.get_state(config)
            if not before.next:
                return "there is nothing to resume"
            with rehearsal():
                try:
                    graph.invoke(Command(resume=answer), config)
                except Exception as error:
                    return f"{type(error).__name__}: {error}"
            after = graph.get_state(config)
            if after.next == before.next and after.values == before.values:
                return "it did not move"
            return None
        finally:
            source.close()
            copy.close()
