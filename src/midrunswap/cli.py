from __future__ import annotations

import argparse
import importlib.util
import json
import sqlite3
import sys
import tomllib
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from midrunswap import __version__
from midrunswap.bench import WAYS, run_bench
from midrunswap.migrate import MigrationError, Migrator, Plan
from midrunswap.rehearse import rehearse


def _function(spec: str) -> Callable:
    file, _, name = spec.rpartition(":")
    path = Path(file)
    if not file or not path.is_file():
        raise ValueError(f"{spec!r} should look like path/to/file.py:function")
    module_spec = importlib.util.spec_from_file_location(f"midrunswap_{path.stem}", path)
    module = importlib.util.module_from_spec(module_spec)
    sys.path.insert(0, str(path.resolve().parent))
    try:
        module_spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    if not callable(getattr(module, name, None)):
        raise ValueError(f"{file} has no function {name}")
    return getattr(module, name)


def _plan(path: str | None) -> tuple[Plan, str]:
    if not path:
        return Plan(), "v2"
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    if unknown := set(data) - {"name", "nodes", "keys", "defaults", "drop"}:
        raise ValueError(f"unknown setting in {path}: {', '.join(sorted(unknown))}")
    plan = Plan(
        data.get("nodes", {}),
        data.get("keys", {}),
        data.get("defaults", {}),
        frozenset(data.get("drop", [])),
    )
    return plan, data.get("name", Path(path).stem)


def _with_migrator(args, work: Callable[[Migrator], int]) -> int:
    if not Path(args.db).is_file():
        raise ValueError(f"no database at {args.db}")
    plan, name = _plan(args.plan)
    db = sqlite3.connect(args.db, check_same_thread=False)
    try:
        return work(Migrator(_function(args.old), _function(args.new), SqliteSaver(db), plan, name))
    finally:
        db.close()


def _scan(args) -> int:
    def work(m: Migrator) -> int:
        found = m.scan()
        counts = Counter(t.status for t in found)
        print(f"{len(found)} threads: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
        reasons = Counter((t.paused_at, p) for t in found for p in t.problems)
        for (paused, problem), n in reasons.most_common(10):
            print(f"  {n:>5}  paused at {', '.join(paused)}: {problem}")
        return 1 if counts["blocked"] else 0

    return _with_migrator(args, work)


def _run(args) -> int:
    def work(m: Migrator) -> int:
        check = None
        if args.rehearse is not None:
            answer = json.loads(args.rehearse)

            def check(thread: str) -> str | None:
                return rehearse(args.db, m.build_new, thread, answer)

        backup = Path(f"{args.db}.before-{m.name}")
        if not backup.exists():
            with closing(sqlite3.connect(args.db)) as a, closing(sqlite3.connect(backup)) as b:
                a.backup(b)
        result = m.run(args.canary, check, args.skip_blocked)
        print(f"backup: {backup}")
        print(
            f"moved {len(result['migrated'])} threads ({len(result['canary'])} first as a canary), "
            f"{len(result['ready'])} needed nothing, {len(result['blocked'])} blocked"
        )
        return 1 if result["blocked"] else 0

    return _with_migrator(args, work)


def _rollback(args) -> int:
    def work(m: Migrator) -> int:
        back = sum(m.rollback(t) for t in m.threads())
        print(f"put {back} threads back; threads that already moved on were left alone")
        return 0

    return _with_migrator(args, work)


def _bench(args) -> int:
    result = run_bench(args.threads)
    totals = {way: Counter() for way in WAYS}
    for upgrade in result["upgrades"].values():
        print(f"\n{upgrade['what']}")
        for way in WAYS:
            totals[way].update(upgrade[way])
            print(f"  {way:<12} " + ", ".join(f"{v} {k}" for k, v in upgrade[way].items()))
    result["totals"] = {way: dict(t) for way, t in totals.items()}
    print("\nTotal")
    for way in WAYS:
        print(f"  {way:<12} " + ", ".join(f"{v} {k}" for k, v in totals[way].items()))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0 if set(totals["midrunswap"]) == {"correct"} else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="midrunswap", description="Move paused LangGraph agents to new code"
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(required=True)
    for name, run, text in (
        ("scan", _scan, "show what would happen to each paused thread; changes nothing"),
        ("run", _run, "back up, migrate a canary, check it, then migrate the rest"),
        ("rollback", _rollback, "put migrated threads back"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--db", required=True, help="SQLite file of the LangGraph checkpointer")
        p.add_argument("--old", required=True, help="file.py:function that builds the old graph")
        p.add_argument("--new", required=True, help="file.py:function that builds the new graph")
        p.add_argument("--plan", help="TOML file with renamed nodes and state keys")
        p.set_defaults(run=run)
        if name == "run":
            p.add_argument("--canary", type=int, default=5)
            p.add_argument("--skip-blocked", action="store_true")
            p.add_argument("--rehearse", metavar="JSON", help="answer for interrupts; see README")
    p = sub.add_parser("bench", help="upgrade a refund agent in three ways")
    p.add_argument("--threads", type=int, default=25, help="paused runs per pause point")
    p.add_argument("--out")
    p.set_defaults(run=_bench)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (ValueError, OSError, MigrationError, sqlite3.Error) as error:
        print(f"midrunswap: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
