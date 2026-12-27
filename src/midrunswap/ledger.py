"""Do each outside action once, even if a node runs twice.

LangGraph starts an interrupted node from the top when it resumes, and a rehearsal runs
nodes on a copy. Both would repeat a payment. Wrap such actions in ``Ledger.once``.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

_rehearsing: ContextVar[list[str] | None] = ContextVar("rehearsing", default=None)


class Unsure(Exception):
    """An action was started and never confirmed. Only a person can tell if it happened."""


class Ledger:
    def __init__(self, path: str | Path) -> None:
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock, self.db:
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS actions (key TEXT PRIMARY KEY, done INTEGER, result TEXT)"
            )

    def close(self) -> None:
        self.db.close()

    def once(self, key: str, action: Callable[[], Any], rehearsal_result: Any = None) -> Any:
        """Run ``action`` unless ``key`` is already done. The result must fit in JSON."""
        planned = _rehearsing.get()
        with self.lock, self.db:
            row = self.db.execute(
                "SELECT done, result FROM actions WHERE key = ?", (key,)
            ).fetchone()
            if row and row[0]:
                return json.loads(row[1])
            if planned is not None:
                planned.append(key)
                return rehearsal_result
            if row:
                raise Unsure(f"{key} was started before and never confirmed")
            self.db.execute("INSERT INTO actions VALUES (?, 0, NULL)", (key,))
        result = action()
        with self.lock, self.db:
            self.db.execute(
                "UPDATE actions SET done = 1, result = ? WHERE key = ?", (json.dumps(result), key)
            )
        return result

    def settle(self, key: str, happened: bool, result: Any = None) -> None:
        """Record what a person found out about an unsure action."""
        with self.lock, self.db:
            if happened:
                self.db.execute(
                    "UPDATE actions SET done = 1, result = ? WHERE key = ?",
                    (json.dumps(result), key),
                )
            else:
                self.db.execute("DELETE FROM actions WHERE key = ? AND done = 0", (key,))


@contextmanager
def rehearsal() -> Iterator[list[str]]:
    """Inside this block no ledger action runs. Yields the keys that would have run."""
    planned: list[str] = []
    token = _rehearsing.set(planned)
    try:
        yield planned
    finally:
        _rehearsing.reset(token)
