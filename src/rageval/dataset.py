"""The eval set: 50 questions with expected answers, key facts and the pages that hold the evidence."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

TYPES = ("easy", "tricky", "unanswerable")


@dataclass
class Item:
    id: str
    type: str
    question: str
    expected: str
    # Key facts for the deterministic check. Each fact is a list of accepted alternatives.
    must: list[list[str]] = field(default_factory=list)
    # Gold evidence: (pdf, page) pairs. Empty for unanswerable questions.
    evidence: list[tuple[str, int]] = field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"


def parse_must(s: str) -> list[list[str]]:
    return [[alt.strip() for alt in fact.split("|") if alt.strip()] for fact in s.split(";") if fact.strip()]


def parse_evidence(s: str) -> list[tuple[str, int]]:
    out = []
    for part in s.split(";"):
        if not part.strip():
            continue
        pdf, pages = part.rsplit("#", 1)
        out += [(pdf.strip(), int(p)) for p in pages.split("|") if p.strip()]
    return out


def load(path: Path) -> list[Item]:
    items = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["type"] not in TYPES:
                raise ValueError(f"{r['id']}: type must be one of {TYPES}, got {r['type']!r}")
            item = Item(r["id"], r["type"], r["question"], r["expected"], parse_must(r["must"]), parse_evidence(r["evidence"]))
            if item.answerable and not (item.must and item.evidence):
                raise ValueError(f"{item.id}: answerable questions need key facts and evidence pages")
            items.append(item)
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids")
    return items
