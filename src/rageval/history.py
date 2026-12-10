"""Score history: one row per run, kept in results/history.csv and committed with the repo.

The CI gate reads this file: if the latest run scores below the best earlier run,
the build fails, so a change that makes the bot worse cannot be merged quietly.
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
            rows[i] = row
            break
    else:
        rows.append(row)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


def gate(rows: list[dict], tolerance: int = 0) -> tuple[bool, str]:
    """Pass unless the latest run scores more than `tolerance` below the best earlier run."""
    if len(rows) < 2:
        return True, f"{len(rows)} run(s) logged: nothing to compare yet"
    latest = rows[-1]
    best = max(rows[:-1], key=lambda r: int(r["score"]))
    s, b = int(latest["score"]), int(best["score"])
    msg = f"latest {latest['run']} = {s}/{latest['total']}; best earlier {best['run']} = {b}/{best['total']}"
    if s < b - tolerance:
        return False, f"REGRESSION: {msg}"
    return True, f"OK: {msg}"
