"""Deterministic checks and the final verdict for one answer.

Each answer gets:
  facts      share of the key facts found in the answer (normalised contains-match)
  cited      the answer cites at least one gold (pdf, page)
  retrieved  a gold (pdf, page) was among the retrieved passages, even if not cited
  judge      the LLM judge's verdict: correct / partial / incorrect (answered, answerable questions only)

Pass rules:
  unanswerable  the bot abstains ("Not in my PDFs.")
  answerable    the judge says correct AND a gold page is cited
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .dataset import Item

NOT_FOUND = "not in my pdfs"


def normalise(text: str) -> str:
    t = text.lower()
    t = t.replace("−", "-").replace("–", "-").replace("—", "-").replace(" ", " ")
    t = re.sub(r"\bper\s?cent\b", "%", t)
    t = re.sub(r"(?<=\d)[ ,](?=\d{3}\b)", "", t)  # 35 000 000 / 5,863 -> 35000000 / 5863
    t = re.sub(r"(?<=\d)[ ,](?=\d{3}\b)", "", t)  # second pass for 7 500 000
    t = re.sub(r"(?<=\d)\s+%", "%", t)  # 7 % -> 7%
    t = re.sub(r"\beur\b\s?", "", t).replace("€", "")
    return re.sub(r"\s+", " ", t).strip()


def fact_score(answer: str, must: list[list[str]]) -> float:
    if not must:
        return 1.0
    a = normalise(answer)
    found = sum(any(normalise(alt) in a for alt in fact) for fact in must)
    return round(found / len(must), 3)


def abstained(answer: str) -> bool:
    return normalise(answer).startswith(NOT_FOUND)


_CIT = re.compile(r"^(?P<pdf>.+?) · p\.(?P<page>\d+)")


def parse_citation(c: str) -> tuple[str, int] | None:
    m = _CIT.match(c.strip())
    return (m.group("pdf"), int(m.group("page"))) if m else None


def hits_gold(pages: list[tuple[str, int]], gold: list[tuple[str, int]]) -> bool:
    g = {(p.lower(), n) for p, n in gold}
    return any((p.lower(), n) in g for p, n in pages)


@dataclass
class Scored:
    id: str
    type: str
    answer: str
    abstained: bool
    facts: float
    cited: bool
    retrieved: bool
    judge: str = ""  # correct | partial | incorrect | "" (not judged)
    judge_reason: str = ""
    passed: bool = False
    failure: str = ""  # failure group, empty when passed
    cited_pages: list = field(default_factory=list)


FAILURES = {
    "hallucinated": "answered a question the PDFs cannot answer",
    "retrieval_miss_abstain": "evidence not retrieved, so the bot abstained",
    "false_abstain": "evidence retrieved, but the bot still abstained",
    "wrong_chunk": "evidence not retrieved; answered from the wrong passages",
    "wrong_answer": "evidence retrieved, but the answer is wrong",
    "incomplete": "evidence retrieved, but the answer misses part of it",
    "wrong_page": "answer correct, but cites the wrong page",
}


def classify(item: Item, ans: Scored) -> tuple[bool, str]:
    if not item.answerable:
        return (True, "") if ans.abstained else (False, "hallucinated")
    if ans.abstained:
        return False, "false_abstain" if ans.retrieved else "retrieval_miss_abstain"
    if ans.judge == "correct":
        return (True, "") if ans.cited else (False, "wrong_page")
    if not ans.retrieved:
        return False, "wrong_chunk"
    return False, "incomplete" if ans.judge == "partial" else "wrong_answer"


def score(item: Item, answer: str, cited_pages: list[tuple[str, int]], retrieved_pages: list[tuple[str, int]]) -> Scored:
    s = Scored(
        id=item.id,
        type=item.type,
        answer=answer,
        abstained=abstained(answer),
        facts=fact_score(answer, item.must) if item.answerable else 0.0,
        cited=hits_gold(cited_pages, item.evidence),
        retrieved=hits_gold(retrieved_pages, item.evidence),
        cited_pages=[f"{p} p.{n}" for p, n in cited_pages],
    )
    return s


def finalise(item: Item, s: Scored) -> Scored:
    s.passed, s.failure = classify(item, s)
    return s
