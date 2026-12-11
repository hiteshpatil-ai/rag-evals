import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from rageval import history, report
from rageval.dataset import Item, load, parse_evidence, parse_must
from rageval.judge import Judge, parse_verdict, strip_sources
from rageval.llm import Paced, QuotaExhausted
from rageval.runner import collect_answers, score_all, summarise, write_scored
from rageval.scoring import abstained, classify, fact_score, normalise, parse_citation, score

DATA = Path(__file__).parent.parent / "data" / "evals.csv"


def test_eval_set_shape():
    items = load(DATA)
    assert len(items) == 50
    assert [sum(i.type == t for i in items) for t in ("easy", "tricky", "unanswerable")] == [30, 10, 10]
    assert all(i.must and i.evidence for i in items if i.answerable)
    assert all(not i.evidence for i in items if not i.answerable)


def test_parsers():
    assert parse_must("35;7%|7 %") == [["35"], ["7%", "7 %"]]
    assert parse_evidence("a.pdf#51|52;b.pdf#3") == [("a.pdf", 51), ("a.pdf", 52), ("b.pdf", 3)]
    assert parse_citation("OJ_L.pdf · p.115 · line 9") == ("OJ_L.pdf", 115)
    assert parse_citation("garbage") is None


def test_normalise_numbers_and_units():
    assert "35000000" in normalise("EUR 35 000 000")
    assert "5863" in normalise("5,863 images")
    assert "7%" in normalise("7 per cent") and "7%" in normalise("7 %")
    assert "-0.22" in normalise("–0.22")
    assert "europe" in normalise("Europe")  # the EUR strip must not eat words


def test_fact_score_and_abstain():
    must = [["35"], ["7%"]]
    assert fact_score("Up to EUR 35 million or 7 % of turnover [1].", must) == 1.0
    assert fact_score("Up to EUR 35 million [1].", must) == 0.5
    assert abstained("Not in my PDFs.") and not abstained("The fine is 35m [1].")


def _item(t="easy"):
    return Item("x", t, "q?", "ref", [["35"]], [("a.pdf", 5)] if t != "unanswerable" else [])


@pytest.mark.parametrize(
    "t, answer, cited, retrieved, judge, expected",
    [
        ("unanswerable", "Not in my PDFs.", [], [], "", (True, "")),
        ("unanswerable", "Canberra [1].", [], [], "", (False, "hallucinated")),
        ("easy", "Not in my PDFs.", [], [], "", (False, "retrieval_miss_abstain")),
        ("easy", "Not in my PDFs.", [], [("a.pdf", 5)], "", (False, "false_abstain")),
        ("easy", "35 [1]", [("a.pdf", 5)], [("a.pdf", 5)], "correct", (True, "")),
        ("easy", "35 [1]", [("a.pdf", 9)], [("a.pdf", 5)], "correct", (False, "wrong_page")),
        ("easy", "12 [1]", [("a.pdf", 9)], [("a.pdf", 9)], "incorrect", (False, "wrong_chunk")),
        ("easy", "12 [1]", [("a.pdf", 5)], [("a.pdf", 5)], "incorrect", (False, "wrong_answer")),
        ("easy", "35 [1]", [("a.pdf", 5)], [("a.pdf", 5)], "partial", (False, "incomplete")),
    ],
)
def test_classify(t, answer, cited, retrieved, judge, expected):
    item = _item(t)
    s = score(item, answer, cited, retrieved)
    s.judge = judge
    assert classify(item, s) == expected


def test_parse_verdict():
    assert parse_verdict('```json\n{"verdict": "Partial", "reason": "misses 7%"}\n```') == ("partial", "misses 7%")
    assert parse_verdict("The answer is incorrect.")[0] == "incorrect"
    assert parse_verdict("correct")[0] == "correct"
    assert parse_verdict("???")[0] == "incorrect"
    assert strip_sources("Fine is 35m [1].\n\nSources:\n[1] a.pdf · p.1 · line 2") == "Fine is 35m ."


@dataclass
class R:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class ScriptedLLM:
    name = "fake-judge"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def chat(self, system, user, **kw):
        self.calls += 1
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return R(r)


def test_judge_cache(tmp_path):
    llm = ScriptedLLM(['{"verdict": "correct", "reason": "ok"}'])
    j = Judge(llm, tmp_path / "cache.jsonl")
    assert j.grade("q", "ref", "ans [1]") == ("correct", "ok")
    # Same answer (citations differ only): cached, no second call; and the cache survives a restart
    assert Judge(ScriptedLLM([]), tmp_path / "cache.jsonl").grade("q", "ref", "ans [2]") == ("correct", "ok")
    assert llm.calls == 1


def test_paced_waits_on_minute_limit_and_stops_on_daily():
    slept = []
    minute = RuntimeError("429 RESOURCE_EXHAUSTED ... per minute ... Please retry in 3.2s.")
    llm = ScriptedLLM([minute, "ok"])
    p = Paced(llm, rpm=0, sleep=slept.append)
    assert p.chat("s", "u").text == "ok"
    assert slept == [pytest.approx(4.2)]

    daily = RuntimeError("429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    p = Paced(ScriptedLLM([daily, "never"]), rpm=0, sleep=slept.append)
    with pytest.raises(QuotaExhausted):
        p.chat("s", "u")
    with pytest.raises(QuotaExhausted):  # fails fast afterwards, even when a caller swallowed the first error
        p.chat("s", "u")


def test_paced_does_not_retry_other_errors():
    p = Paced(ScriptedLLM([ValueError("bad request")]), rpm=0, sleep=lambda s: None)
    with pytest.raises(ValueError):
        p.chat("s", "u")


@dataclass
class Src:
    pdf: str
    page: int


@dataclass
class FakeAnswer:
    text: str
    sources: list = field(default_factory=list)
    abstained: bool = False
    usage: dict = field(default_factory=dict)

    def render(self):
        return self.text


class FakePipe:
    """Answers from a script; raises QuotaExhausted after `budget` questions."""

    def __init__(self, script, budget=99):
        self.script, self.budget = script, budget

    def ask(self, q):
        if self.budget == 0:
            raise QuotaExhausted("per day")
        self.budget -= 1
        return self.script(q)


def test_end_to_end_with_resume(tmp_path):
    items = [
        Item("a1", "easy", "fine?", "EUR 35 million or 7%", [["35"], ["7%"]], [("oj.pdf", 115)]),
        Item("a2", "tricky", "date?", "2 August 2026", [["2 august 2026"]], [("oj.pdf", 123)]),
        Item("u1", "unanswerable", "capital of Australia?", "Not in the PDFs.", [], []),
    ]

    def script(q):
        hit = {"retrieved": [{"citation": "oj.pdf · p.115 · line 3"}], "input_tokens": 10, "output_tokens": 5}
        if q == "fine?":
            return FakeAnswer("Up to EUR 35 000 000 or 7 % [1].", [Src("oj.pdf", 115)], usage=hit)
        if q == "date?":
            return FakeAnswer("Not in my PDFs.", abstained=True, usage=hit)
        return FakeAnswer("Not in my PDFs.", abstained=True)

    path = tmp_path / "run" / "answers.jsonl"
    answers, done = collect_answers(items, FakePipe(script, budget=1), path)
    assert not done and len(answers) == 1  # quota stop after one answer, saved
    answers, done = collect_answers(items, FakePipe(script), path)
    assert done and len(answers) == 3 and len(path.read_text().splitlines()) == 3

    judge = Judge(ScriptedLLM(['{"verdict": "correct", "reason": "matches"}']), tmp_path / "cache.jsonl")
    scored, ok = score_all(items, answers, judge)
    assert ok
    s = summarise(items, scored, answers)
    assert s["score"] == 2 and s["by_type"] == {"easy": "1/1", "tricky": "0/1", "unanswerable": "1/1"}
    assert s["failures"] == {"retrieval_miss_abstain": 1}
    assert s["retrieval_recall"] == 0.5 and s["facts_avg"] == 0.5

    write_scored(tmp_path / "run", scored, s, {"settings": {"TOP_K": "3"}})
    hist = tmp_path / "history.csv"
    history.upsert(
        hist, {"run": "run", "date": "d", "change": "c", "score": s["score"], "total": 3, "retrieval_recall": 0.5, **s["by_type"]}
    )
    (tmp_path / "runs").mkdir()
    (tmp_path / "run").rename(tmp_path / "runs" / "run")
    md = report.build(history.read(hist), tmp_path, {i.id: i for i in items})
    assert "**2/3**" in md and "retrieval_miss_abstain" in md


def test_history_upsert_and_gate(tmp_path):
    h = tmp_path / "h.csv"
    history.upsert(h, {"run": "v1", "score": 30, "total": 50})
    assert history.gate(history.read(h))[0]
    history.upsert(h, {"run": "v2", "score": 38, "total": 50})
    assert history.gate(history.read(h))[0]
    history.upsert(h, {"run": "v3", "score": 35, "total": 50})
    ok, msg = history.gate(history.read(h))
    assert not ok and "REGRESSION" in msg
    assert history.gate(history.read(h), tolerance=3)[0]
    history.upsert(h, {"run": "v3", "score": 40, "total": 50})  # re-run replaces the row in place
    rows = history.read(h)
    assert [r["run"] for r in rows] == ["v1", "v2", "v3"] and rows[-1]["score"] == "40"
    assert history.gate(rows)[0]


def test_human_agreement(tmp_path):
    p = tmp_path / "labels.csv"
    p.write_text("run,id,judge,agree,note\nv1,e01,correct,y,\nv1,e02,partial,n,actually correct\n")
    h = report.human_agreement(p)
    assert h["agreement"] == 0.5 and h["by_verdict"] == {"correct": "1/1", "partial": "0/1"}
    assert json.dumps(h)


def test_rejected_runs_are_skipped_by_the_gate(tmp_path):
    h = tmp_path / "h.csv"
    for run, sc in [("v1", 30), ("v2", 46), ("v3", 44)]:
        history.upsert(h, {"run": run, "score": sc, "total": 50})
    assert not history.gate(history.read(h))[0]
    history.set_status(h, "v3", "rejected: slower, no gain")
    ok, msg = history.gate(history.read(h))
    assert ok and "1 rejected" in msg
    history.upsert(h, {"run": "v3", "score": 44, "total": 50})  # re-logging keeps the status
    assert history.read(h)[-1]["status"].startswith("rejected")
    with pytest.raises(KeyError):
        history.set_status(h, "nope", "rejected: x")


def test_rescore_never_calls_the_judge(tmp_path):
    from rageval.cli import _CacheOnly

    j = Judge(_CacheOnly("m"), tmp_path / "cache.jsonl")
    with pytest.raises(RuntimeError, match="missing from the judge cache"):
        j.grade("q", "ref", "an answer never judged")
