"""Score history: one row per run, kept in results/history.csv and committed with the repo.

The CI gate reads this file: if the latest run scores below the best earlier run,
the build fails, so a change that makes the bot worse cannot be merged quietly.
An experiment that loses can stay in the history only if it is explicitly marked
rejected (`rageval reject <run> --reason ...`); rejected runs are skipped by the gate.
"""

from __future__ import annotations

import csv
from pathlib import Path

FIELDS = [
    "run",
    "date",
    "settings",
    "change",
    "score",
    "total",
    "easy",
    "tricky",
    "unanswerable",
    "retrieval_recall",
    "citation_hit",
    "facts_avg",
    "top_failure",
    "llm_model",
    "status",
]


def read(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def upsert(path: Path, row: dict) -> list[dict]:
    """Add the run, or replace its row if the same run name was logged before (keeps its position)."""
    rows = read(path)
    row = {k: row.get(k, "") for k in FIELDS}
    for i, r in enumerate(rows):
        if r["run"] == row["run"]:
            row["status"] = row["status"] or r.get("status", "")
            rows[i] = row
            break
    else:
        rows.append(row)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write(path, rows)
    return rows


def write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: r.get(k, "") or "" for k in FIELDS} for r in rows)


def set_status(path: Path, run: str, status: str) -> None:
    rows = read(path)
    if not any(r["run"] == run for r in rows):
        raise KeyError(run)
    for r in rows:
        if r["run"] == run:
            r["status"] = status
    write(path, rows)


def active(rows: list[dict]) -> list[dict]:
    return [r for r in rows if not (r.get("status") or "").startswith("rejected")]


def gate(rows: list[dict], tolerance: int = 0) -> tuple[bool, str]:
    """Pass unless the latest non-rejected run scores more than `tolerance` below the best earlier one."""
    skipped = len(rows) - len(active(rows))
    rows = active(rows)
    if len(rows) < 2:
        return True, f"{len(rows)} run(s) logged: nothing to compare yet"
    latest = rows[-1]
    best = max(rows[:-1], key=lambda r: int(r["score"]))
    s, b = int(latest["score"]), int(best["score"])
    msg = f"latest {latest['run']} = {s}/{latest['total']}; best earlier {best['run']} = {b}/{best['total']}"
    if skipped:
        msg += f" ({skipped} rejected run(s) skipped)"
    if s < b - tolerance:
        return False, f"REGRESSION: {msg}. Fix it, or mark the run rejected: rageval reject {latest['run']} --reason ..."
    return True, f"OK: {msg}"
