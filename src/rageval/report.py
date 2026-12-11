"""Markdown report and score-history chart from the logged runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .history import active
from .scoring import FAILURES


def human_agreement(labels_path: Path) -> dict:
    if not labels_path.exists():
        return {}
    with open(labels_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    agree = [r["agree"] == "y" for r in rows]
    by_verdict: dict[str, list[bool]] = {}
    for r, a in zip(rows, agree):
        by_verdict.setdefault(r["judge"], []).append(a)
    return {
        "n": len(rows),
        "agreement": round(sum(agree) / len(agree), 3),
        "by_verdict": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_verdict.items())},
        "disagreements": [r for r, a in zip(rows, agree) if not a],
    }


def _short(text: str, n: int = 220) -> str:
    t = " ".join(text.split("\n\nSources:")[0].split())
    return t if len(t) <= n else t[: n - 1] + "…"


def build(history: list[dict], results: Path, items_by_id: dict) -> str:
    out = ["# Eval report", ""]
    out += ["## Score history", ""]
    out += [
        "| Run | Date | Change | Score | Easy | Tricky | Unanswerable | Retrieval recall | Top failure | Status |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in history:
        out.append(
            f"| {r['run']} | {r['date']} | {r['change']} | **{r['score']}/{r['total']}** | {r['easy']} | {r['tricky']} "
            f"| {r['unanswerable']} | {float(r['retrieval_recall']):.0%} | {r['top_failure']} | {r.get('status') or 'kept'} |"
        )
    if not active(history):
        return "\n".join(out + ["", "No runs yet."])

    latest = active(history)[-1]["run"]
    data = json.loads((results / "runs" / latest / "scored.json").read_text(encoding="utf-8"))
    s = data["summary"]
    out += ["", f"## Current configuration: {latest}", "", f"Settings: `{data['meta']['settings']}`", ""]
    out += [
        f"- Score: **{s['score']}/{s['total']}** (easy {s['by_type']['easy']}, tricky {s['by_type']['tricky']}, unanswerable {s['by_type']['unanswerable']})",
        f"- Retrieval recall (a gold page among retrieved passages): {s['retrieval_recall']:.0%}",
        f"- Citation hit (answered questions citing a gold page): {s['citation_hit']:.0%}",
        f"- Key-fact match (average share of key facts present): {s['facts_avg']:.0%}",
        f"- Judge verdicts: {s['judge']}; judge agrees with the key-fact check on {s['judge_vs_facts_agreement']:.0%} of answers",
        "",
        "### Failure groups",
        "",
        "| Group | Count | Meaning |",
        "|---|---|---|",
    ]
    for k, v in s["failures"].items():
        out.append(f"| {k} | {v} | {FAILURES[k]} |")

    fails = [i for i in data["items"] if not i["passed"]]
    if fails:
        out += ["", "### Failures", ""]
        for i in fails:
            it = items_by_id[i["id"]]
            out += [
                f"**{i['id']}** ({i['failure']}) {it.question}",
                f"- Expected: {_short(it.expected)}",
                f"- Got: {_short(i['answer'])}",
            ]
            if i["judge_reason"]:
                out.append(f"- Judge ({i['judge']}): {i['judge_reason']}")
            out.append("")

    h = human_agreement(results / "human_labels.csv")
    if h:
        out += [
            "## Judge spot-check",
            "",
            f"Hand-checked {h['n']} judge verdicts: agreed with {h['agreement']:.0%} ({h['by_verdict']}).",
            "",
        ]
        for r in h["disagreements"]:
            out.append(f"- {r['id']} ({r['run']}): judge said {r['judge']}; note: {r.get('note', '')}")
    return "\n".join(out) + "\n"


def plot(history: list[dict], out: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    if not history:
        return False
    runs = [r["run"] for r in history]
    scores = [int(r["score"]) for r in history]
    total = int(history[-1]["total"])
    kept = [not (r.get("status") or "").startswith("rejected") for r in history]
    fig, ax = plt.subplots(figsize=(7, 3.4), dpi=150)
    kx = [x for x, k in zip(runs, kept) if k]
    ky = [y for y, k in zip(scores, kept) if k]
    ax.plot(kx, ky, marker="o", color="#378ADD", linewidth=2, label="kept")
    rej = [(x, y) for x, y, k in zip(runs, scores, kept) if not k]
    if rej:
        ax.scatter([x for x, _ in rej], [y for _, y in rej], marker="x", s=60, color="#D85A30", zorder=3, label="tried and rejected")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    for x, y in zip(runs, scores):
        ax.annotate(f"{y}/{total}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_ylim(0, total + 4)
    ax.set_ylabel("questions passed")
    ax.set_title("Eval score per run", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=15, fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return True
