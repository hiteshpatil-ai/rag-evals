"""Run the bot on every question, judge the answers, score, and log the run.

Answers are appended to results/runs/<run>/answers.jsonl as they arrive and judge
verdicts are cached, so a run stopped by a quota limit (or Ctrl-C) resumes where
it stopped when the same command is run again.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from .dataset import Item
from .judge import Judge
from .llm import Paced, QuotaExhausted
from .scoring import Scored, finalise, parse_citation, score


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_pipeline(rag_dir: Path, env: dict[str, str], rpm: float):
    """Build ragbot's pipeline with this run's settings and a paced, retrying LLM."""
    rag_dir = rag_dir.resolve()
    os.chdir(rag_dir)  # ragbot reads its .env and index from its own folder
    try:
        from dotenv import load_dotenv

        load_dotenv(rag_dir / ".env", override=False)
    except ImportError:  # pragma: no cover
        pass
    os.environ.update(env)  # the run's settings win over the .env

    from ragbot.config import get_settings
    from ragbot.llm import get_chat_model
    from ragbot.pipeline import RAGPipeline

    settings = replace(get_settings(), index_dir=rag_dir / "index")
    pipe = RAGPipeline(settings)
    if not pipe.index.chunks:
        raise SystemExit(f"The RAG index in {rag_dir}/index is empty: run `ragbot ingest data/pdfs` there first.")
    paced = Paced(pipe.llm, rpm=rpm)
    pipe.llm = paced
    pipe.retriever.llm = paced

    jp, jm = os.getenv("JUDGE_PROVIDER", ""), os.getenv("JUDGE_MODEL", "")
    if (jp or settings.llm_provider) == settings.llm_provider and (jm or settings.llm_model) == settings.llm_model:
        judge_llm = paced  # same model: share one pacer so both stay under the same per-minute limit
    else:
        judge_llm = Paced(get_chat_model(replace(settings, llm_provider=jp or settings.llm_provider, llm_model=jm)), rpm=rpm)
    return pipe, judge_llm, settings


def answer_record(item: Item, ans, seconds: float) -> dict:
    retrieved = [p for p in (parse_citation(r["citation"]) for r in ans.usage.get("retrieved", [])) if p]
    return {
        "id": item.id,
        "answer": ans.render(),
        "abstained": ans.abstained,
        "abstain_reason": ans.usage.get("abstain_reason", ""),
        "cited": [[s.pdf, s.page] for s in ans.sources],
        "retrieved": [[p, n] for p, n in retrieved],
        "tokens": ans.usage.get("input_tokens", 0) + ans.usage.get("output_tokens", 0),
        "latency_ms": round(seconds * 1000),
    }


def collect_answers(items: list[Item], pipe, path: Path, limit: int = 0) -> tuple[dict[str, dict], bool]:
    """Ask every question not yet answered. Returns (answers by id, finished?)."""
    done = {r["id"]: r for r in load_jsonl(path)}
    todo = [i for i in items if i.id not in done]
    if limit:
        todo = todo[:limit]
    if done:
        print(f"resuming: {len(done)} answers already saved, {len(todo)} to go", file=sys.stderr)
    path.parent.mkdir(parents=True, exist_ok=True)
    for item in todo:
        t0 = time.perf_counter()
        try:
            ans = pipe.ask(item.question)
        except QuotaExhausted as exc:
            print(f"\nStopped: API quota reached ({exc}).\nRun the same command again later; answered questions are kept.", file=sys.stderr)
            return done, False
        rec = answer_record(item, ans, time.perf_counter() - t0)
        done[item.id] = rec
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        mark = "abstained" if rec["abstained"] else f"cited {', '.join(f'{p} p.{n}' for p, n in rec['cited'][:2])}"
        print(f"  [{len(done):>2}/{len(items)}] {item.id} {mark}", file=sys.stderr)
    return done, all(i.id in done for i in items)


def score_all(items: list[Item], answers: dict[str, dict], judge: Judge | None) -> tuple[list[Scored], bool]:
    """Score every answer; judge the answered, answerable ones. Returns (scored, finished?)."""
    out = []
    for item in items:
        a = answers[item.id]
        s = score(
            item,
            a["answer"],
            [tuple(x) for x in a["cited"]],
            [tuple(x) for x in a["retrieved"]],
        )
        if item.answerable and not s.abstained:
            if judge is None:
                return out, False
            try:
                s.judge, s.judge_reason = judge.grade(item.question, item.expected, a["answer"])
            except QuotaExhausted as exc:
                print(f"\nStopped while judging: API quota reached ({exc}).\nRun the same command again later.", file=sys.stderr)
                return out, False
        out.append(finalise(item, s))
    return out, True


def summarise(items: list[Item], scored: list[Scored], answers: dict[str, dict]) -> dict:
    by_id = {i.id: i for i in items}
    ans_items = [s for s in scored if by_id[s.id].answerable]
    una_items = [s for s in scored if not by_id[s.id].answerable]
    judged = [s for s in ans_items if s.judge]

    def rate(xs):
        return round(sum(xs) / len(xs), 3) if xs else 0.0

    lat = [answers[s.id]["latency_ms"] for s in scored]
    return {
        "score": sum(s.passed for s in scored),
        "total": len(scored),
        "by_type": {
            t: f"{sum(s.passed for s in scored if s.type == t)}/{sum(s.type == t for s in scored)}"
            for t in ("easy", "tricky", "unanswerable")
        },
        "answerable_pass": rate([s.passed for s in ans_items]),
        "abstain_correct": rate([s.passed for s in una_items]),
        "retrieval_recall": rate([s.retrieved for s in ans_items]),
        "citation_hit": rate([s.cited for s in ans_items if not s.abstained]),
        "facts_avg": round(statistics.mean([s.facts for s in ans_items]), 3) if ans_items else 0.0,
        "judge": dict(Counter(s.judge for s in judged)),
        "judge_vs_facts_agreement": rate([(s.judge == "correct") == (s.facts == 1.0) for s in judged]),
        "failures": dict(Counter(s.failure for s in scored if s.failure).most_common()),
        "tokens": sum(answers[s.id]["tokens"] for s in scored),
        "latency_ms_p50": round(statistics.median(lat)) if lat else 0,
    }


def write_scored(run_dir: Path, scored: list[Scored], summary: dict, meta: dict) -> None:
    (run_dir / "scored.json").write_text(
        json.dumps({"meta": meta, "summary": summary, "items": [asdict(s) for s in scored]}, indent=1, ensure_ascii=False),
        encoding="utf-8",
    )
