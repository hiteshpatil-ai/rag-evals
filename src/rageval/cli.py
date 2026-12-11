"""rageval: a 50-question eval suite for the RAG PDF chatbot.

rageval check                       validate the eval set against the RAG index (no API calls)
rageval run --config v1-baseline    answer, judge, score and log one run (resumable)
rageval label                       hand-check 10 judge verdicts
rageval report                      results/report.md + docs/score_history.png
rageval gate                        fail if the latest run scores below the best earlier run (CI)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import date
from pathlib import Path

from . import history, report
from .dataset import load
from .scoring import normalise


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _paths(args) -> dict[str, Path]:
    root = Path.cwd()
    res = (root / args.results).resolve()
    return {
        "root": root,
        "data": (root / args.data).resolve(),
        "configs": (root / "configs.json").resolve(),
        "results": res,
        "history": res / "history.csv",
        "rag_dir": Path(args.rag_dir or _env("RAG_DIR", "../rag-pdf-chatbot")).expanduser().resolve(),
    }


def load_configs(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_configs(args) -> None:
    for name, c in load_configs(_paths(args)["configs"]).items():
        print(f"{name:<18} {c['change']}\n{'':<18} {c['env']}")


def cmd_check(args) -> None:
    p = _paths(args)
    items = load(p["data"])
    n = {t: sum(i.type == t for i in items) for t in ("easy", "tricky", "unanswerable")}
    print(f"eval set OK: {len(items)} questions {n}")
    index = p["rag_dir"] / "index"
    if not (index / "chunks.jsonl").exists():
        print(f"no index at {index}: skipped the index checks (run `ragbot ingest data/pdfs` in the RAG project)")
        return
    pages: dict[tuple[str, int], str] = {}
    with open(index / "chunks.jsonl", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            key = (c["pdf"].lower(), c["page"])
            pages[key] = pages.get(key, "") + " " + c["text"]
    indexed = {k[0] for k in pages}
    needed = {pdf.lower() for i in items for pdf, _ in i.evidence}
    missing = sorted(needed - indexed)
    if missing:
        print(f"MISSING from the index: {missing}\n  copy these PDFs into the RAG project's data/pdfs and run `ragbot ingest data/pdfs`")
    problems = 0
    for i in items:
        if not i.answerable or any(pdf.lower() in missing for pdf, _ in i.evidence):
            continue
        text = normalise(" ".join(pages.get((pdf.lower(), pg), "") for pdf, pg in i.evidence))
        for fact in i.must:
            if not any(normalise(a) in text for a in fact):
                problems += 1
                print(f"  {i.id}: key fact {fact} not found in the indexed text of its gold pages")
    print(f"index check: {len(indexed)} PDFs indexed; {problems} key-fact problems")
    if missing or problems:
        sys.exit(1)


def cmd_run(args) -> None:
    from .judge import Judge
    from .runner import collect_answers, make_pipeline, score_all

    p = _paths(args)
    items = load(p["data"])
    configs = load_configs(p["configs"])
    if args.config not in configs:
        raise SystemExit(f"unknown config {args.config!r}; choose from {list(configs)} (see `rageval configs`)")
    cfg = configs[args.config]
    env = dict(cfg["env"])
    for kv in args.set or []:
        k, v = kv.split("=", 1)
        env[k.strip()] = v.strip()
    name = args.name or args.config + "".join(
        f"-{k.lower()}{v}" for k, v in sorted(env.items()) if k not in cfg["env"] or cfg["env"][k] != v
    )
    run_dir = p["results"] / "runs" / name
    if args.fresh and run_dir.exists():
        for f in run_dir.glob("*"):
            f.unlink()

    pipe, judge_llm, settings = make_pipeline(p["rag_dir"], env, args.rpm)
    os.chdir(p["root"])
    model = getattr(pipe.llm, "name", "?")
    print(f"run {name}: {len(items)} questions, model {model}, settings {env}", file=sys.stderr)

    answers, finished = collect_answers(items, pipe, run_dir / "answers.jsonl", args.limit)
    if not finished:
        sys.exit(2 if not args.limit else 0)
    judge = Judge(judge_llm, p["results"] / "judge_cache.jsonl")
    scored, finished = score_all(items, answers, judge)
    if not finished:
        sys.exit(2)

    meta = {"run": name, "config": args.config, "settings": env, "llm_model": model, "judge_model": judge.model, "date": str(date.today())}
    summary = log_run(p, items, scored, answers, meta, args.change or cfg["change"])
    print(f"\n{name}: {summary['score']}/{summary['total']}  {summary['by_type']}")
    print(
        f"retrieval recall {summary['retrieval_recall']:.0%} · citation hit {summary['citation_hit']:.0%} · key facts {summary['facts_avg']:.0%}"
    )
    print(f"judge {summary['judge']} · judge calls this run: {judge.calls}")
    print("failures:", summary["failures"] or "none")
    print(f"\nlogged to {p['history']}; details in {run_dir / 'scored.json'}")


def log_run(p, items, scored, answers, meta: dict, change: str) -> dict:
    from .runner import summarise, write_scored

    summary = summarise(items, scored, answers)
    write_scored(p["results"] / "runs" / meta["run"], scored, summary, meta)
    top = next(iter(summary["failures"]), "")
    history.upsert(
        p["history"],
        {
            "run": meta["run"],
            "date": meta["date"],
            "settings": " ".join(f"{k}={v}" for k, v in meta["settings"].items()),
            "change": change,
            "score": summary["score"],
            "total": summary["total"],
            **summary["by_type"],
            "retrieval_recall": summary["retrieval_recall"],
            "citation_hit": summary["citation_hit"],
            "facts_avg": summary["facts_avg"],
            "top_failure": f"{top} ({summary['failures'][top]})" if top else "",
            "llm_model": meta["llm_model"],
        },
    )
    return summary


class _CacheOnly:
    """Stands in for the judge model during a rescore: every verdict must already be cached."""

    def __init__(self, name: str):
        self.name = name

    def chat(self, *a, **kw):
        raise RuntimeError("a verdict is missing from the judge cache; re-run this config with `rageval run` instead")


def cmd_rescore(args) -> None:
    """Re-score every logged run from its saved answers and cached verdicts (after an eval-set fix). No API calls."""
    from .judge import Judge
    from .runner import load_jsonl, score_all

    p = _paths(args)
    items = load(p["data"])
    for row in history.read(p["history"]):
        run_dir = p["results"] / "runs" / row["run"]
        meta = json.loads((run_dir / "scored.json").read_text(encoding="utf-8"))["meta"]
        answers = {r["id"]: r for r in load_jsonl(run_dir / "answers.jsonl")}
        judge = Judge(_CacheOnly(meta["judge_model"]), p["results"] / "judge_cache.jsonl")
        scored, _ = score_all(items, answers, judge)
        before = row["score"]
        meta["date"] = row["date"]  # keep the date the run was made
        s = log_run(p, items, scored, answers, meta, row["change"])
        print(f"{row['run']:<20} {before:>3} -> {s['score']}/{s['total']}")


def cmd_reject(args) -> None:
    p = _paths(args)
    try:
        history.set_status(p["history"], args.run, f"rejected: {args.reason}")
    except KeyError:
        raise SystemExit(f"no run named {args.run!r} in {p['history']}") from None
    print(f"marked {args.run} rejected; the gate now skips it")


def cmd_label(args) -> None:
    import csv

    p = _paths(args)
    rows = history.read(p["history"])
    run = args.run or (rows[-1]["run"] if rows else None)
    if not run:
        raise SystemExit("no runs logged yet")
    data = json.loads((p["results"] / "runs" / run / "scored.json").read_text(encoding="utf-8"))
    items = {i.id: i for i in load(p["data"])}
    judged = [x for x in data["items"] if x["judge"]]
    labels_path = p["results"] / "human_labels.csv"
    seen = set()
    if labels_path.exists():
        with open(labels_path, newline="", encoding="utf-8") as f:
            seen = {(r["run"], r["id"]) for r in csv.DictReader(f)}
    pool = [x for x in judged if (run, x["id"]) not in seen]
    rng = random.Random(args.seed)
    # Every non-"correct" verdict first (they are rarer and matter most), then random "correct" ones
    pool.sort(key=lambda x: (x["judge"] == "correct", rng.random()))
    pick = pool[: args.n]
    if not pick:
        raise SystemExit("nothing left to label for this run")
    new = not labels_path.exists()
    with open(labels_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "id", "judge", "agree", "note"])
        if new:
            w.writeheader()
        for k, x in enumerate(pick, 1):
            it = items[x["id"]]
            print(
                f"\n[{k}/{len(pick)}] {x['id']}: {it.question}\n  Expected: {it.expected}\n  Bot:      {x['answer'].split(chr(10) + chr(10) + 'Sources:')[0]}"
            )
            print(f"  Judge:    {x['judge'].upper()} ({x['judge_reason']})")
            a = ""
            while a not in ("y", "n"):
                a = input("Do you agree with the judge? [y/n] ").strip().lower()
            note = input("  Note (optional, Enter to skip): ").strip() if a == "n" else ""
            w.writerow({"run": run, "id": x["id"], "judge": x["judge"], "agree": a, "note": note})
    h = report.human_agreement(labels_path)
    print(f"\njudge agreement so far: {h['agreement']:.0%} of {h['n']} hand-checked verdicts {h['by_verdict']}")


def cmd_report(args) -> None:
    p = _paths(args)
    rows = history.read(p["history"])
    items = {i.id: i for i in load(p["data"])}
    md = report.build(rows, p["results"], items)
    (p["results"] / "report.md").write_text(md, encoding="utf-8")
    print(md)
    if report.plot(rows, p["root"] / "docs" / "score_history.png"):
        print("wrote docs/score_history.png")


def cmd_gate(args) -> None:
    ok, msg = history.gate(history.read(_paths(args)["history"]), args.tolerance)
    print(msg)
    sys.exit(0 if ok else 1)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="rageval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/evals.csv")
    ap.add_argument("--results", default="results")
    ap.add_argument("--rag-dir", help="path to the rag-pdf-chatbot project (default: $RAG_DIR or ../rag-pdf-chatbot)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("configs", help="list the run presets").set_defaults(fn=cmd_configs)
    sub.add_parser("check", help="validate the eval set and the RAG index (no API calls)").set_defaults(fn=cmd_check)

    s = sub.add_parser("run", help="answer, judge, score and log one run")
    s.add_argument("--config", required=True)
    s.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a ragbot setting, e.g. --set TOP_K=8")
    s.add_argument("--change", help="what changed in this run, for the history table")
    s.add_argument("--name", help="run name (default: config name plus overrides)")
    s.add_argument("--rpm", type=float, default=12, help="max LLM requests per minute (Gemini free tier: 15)")
    s.add_argument("--limit", type=int, default=0, help="answer only N more questions (smoke test)")
    s.add_argument("--fresh", action="store_true", help="discard this run's saved answers and start over")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("label", help="hand-check judge verdicts")
    s.add_argument("--run")
    s.add_argument("--n", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_label)

    sub.add_parser("rescore", help="re-score all logged runs from saved answers (after an eval-set fix; no API calls)").set_defaults(
        fn=cmd_rescore
    )

    s = sub.add_parser("reject", help="mark a losing experiment as rejected (kept in the history, skipped by the gate)")
    s.add_argument("run")
    s.add_argument("--reason", required=True)
    s.set_defaults(fn=cmd_reject)

    sub.add_parser("report", help="write results/report.md and docs/score_history.png").set_defaults(fn=cmd_report)

    s = sub.add_parser("gate", help="exit 1 if the latest run regressed")
    s.add_argument("--tolerance", type=int, default=0)
    s.set_defaults(fn=cmd_gate)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
