# RAG evals: 50 questions, every answer scored

An evaluation suite for my [RAG PDF chatbot](https://github.com/hiteshpatil-ai/rag-pdf-chatbot). One command runs the bot on 50 questions, scores every answer, sorts each failure into a group, and logs the run to a score history. CI fails the build if a change makes the score drop.

```
$ rageval run --config v2-topk6
v2-topk6: NN/50  {'easy': 'NN/30', 'tricky': 'NN/10', 'unanswerable': 'NN/10'}
retrieval recall NN% · citation hit NN% · key facts NN%
failures: {...}
```

<!-- results go here -->

## The eval set

[`data/evals.csv`](data/evals.csv) has 50 questions over the four PDFs the chatbot indexes: the EU AI Act (144 pages), a law firm's AI use policy, my MSc project report and my research paper.

| Type | n | What it tests |
|---|---|---|
| easy | 30 | one fact from one page, asked the way the document says it |
| tricky | 10 | rephrased questions ("could a company sort customers by religion from face scans?"), two facts from two documents, and two questions where the source contradicts itself |
| unanswerable | 10 | the right answer is "Not in my PDFs." Six are close to the documents (the paper lists F1 as a metric but never reports a value), four are off-topic |

Each answerable question carries a reference answer, key facts with accepted alternatives (`7500000|7.5 million`), and the gold pages that hold the evidence. `rageval check` verifies, without any API call, that every key fact actually appears in the indexed text of its gold pages, so a question can't silently become unanswerable after a re-ingest.

## How an answer is scored

| Check | How | Why |
|---|---|---|
| Abstention | answer starts with "Not in my PDFs." | the only correct answer to an unanswerable question |
| Key facts | normalised contains-match (`EUR 35 000 000` = `35000000`, `7 per cent` = `7%`) | cheap, deterministic, no judge needed |
| Citation hit | a cited (PDF, page) is a gold page | right answer from the wrong page is not a pass |
| Retrieval recall | a gold page was among the retrieved passages, cited or not | separates retrieval failures from generation failures |
| LLM judge | rubric below; JSON verdict correct / partial / incorrect | judges meaning where wording varies |

**Pass** = unanswerable and abstained; or answerable, judged *correct*, and citing a gold page.

### Judge rubric

> - **correct**: states every essential fact in the reference and contradicts none of it. Extra consistent detail is fine; numbers must match.
> - **partial**: some essential facts right, at least one missing, nothing wrong.
> - **incorrect**: any essential fact wrong, an answer to something else, or "not available" when the reference gives it.
> - If the reference says the source is inconsistent, a correct answer must mention both versions.

The judge sees the question, the reference and the answer, not the PDFs; it is only asked to compare. Verdicts are cached by (judge model, question, reference, answer): an unchanged answer is never re-judged, so re-runs are cheap and consistent.

### Trusting the judge

An LLM judge is a model too. Two checks:

1. **Hand spot-check.** `rageval label` shows 10 verdicts (all the non-*correct* ones first, then random *correct* ones) and asks whether I agree; the agreement rate goes into the report.
2. **Judge vs key facts.** The report shows how often "judge says correct" coincides with "all key facts present". Disagreements are where to look first.

### Failure groups

| Group | Meaning | Usual fix |
|---|---|---|
| `retrieval_miss_abstain` | gold page not retrieved, so the bot said "Not in my PDFs." | more context (top-k), query rewrites |
| `false_abstain` | gold page retrieved, bot still abstained | reranking (put the evidence first), prompt |
| `wrong_chunk` | gold page not retrieved, bot answered from other passages | retrieval |
| `wrong_answer` / `incomplete` | evidence retrieved, answer wrong or partial | prompt, context order |
| `wrong_page` | correct answer, wrong citation | citation prompt |
| `hallucinated` | answered an unanswerable question | abstention threshold, prompt |

## Runs

Each run is a preset of the chatbot's retrieval settings ([`configs.json`](configs.json)); `--set KEY=VALUE` tries anything else.

| Preset | Change |
|---|---|
| `v1-baseline` | top-3 hybrid retrieval, no query rewrites, no reranker |
| `v2-topk6` | top-6 passages |
| `v3-cross-encoder` | rerank candidates with a local cross-encoder |
| `v4-multi-query` | 2 LLM query rewrites per question (+1 LLM call each) |

Every run appends a row to [`results/history.csv`](results/history.csv) (date, settings, what changed, score, per-type scores, top failure group) and saves every answer and verdict in `results/runs/<run>/`.

## Quick start

Needs the [RAG chatbot](https://github.com/hiteshpatil-ai/rag-pdf-chatbot) next to this folder, with its `.env` (provider and API key) and an index built from the four PDFs.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,plot]"
pip install -e "../rag-pdf-chatbot[gemini,local]"

rageval check                          # eval set + index sanity check, no API calls
rageval run --config v1-baseline       # ~50 answer calls + ~35 judge calls
rageval run --config v2-topk6
rageval run --config v3-cross-encoder
rageval run --config v4-multi-query
rageval label                          # hand-check 10 judge verdicts
rageval report                         # results/report.md + docs/score_history.png
```

**Free-tier friendly.** Calls are paced to 12 per minute (`--rpm`). On a per-minute 429 the run waits as long as the API asks; on the daily quota it stops cleanly. Answers are saved as they arrive and verdicts are cached, so running the same command again carries on where it stopped.

To judge with a different model from the one answering (less self-grading bias), set `JUDGE_PROVIDER` / `JUDGE_MODEL`.

## CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs lint, the unit tests, `rageval check` and `rageval gate` on every push. The gate reads the committed score history and fails if the latest run scored below the best earlier run. Live runs need an API key and the indexed PDFs, so they run locally and their results are committed; CI guards the history.

## Project layout

```
data/evals.csv        50 questions: reference answer, key facts, gold pages
configs.json          run presets (retrieval settings)
src/rageval/
  dataset.py          load and validate the eval set
  scoring.py          normalisation, key facts, citation and retrieval hits, failure groups
  judge.py            rubric, JSON verdicts, verdict cache
  llm.py              pacing, 429 back-off, daily-quota stop
  runner.py           answer (resumable), judge, summarise
  history.py          score history and the regression gate
  report.py           markdown report, judge agreement, chart
tests/                offline tests (no API key)
```

## Limitations

- 50 questions is small: one question is 2 points, so differences of a few points between runs are within noise.
- By default the same model answers and judges, which can favour its own phrasing; the hand spot-check measures how much this matters.
- The judge grades against a reference written by me; a reference that is wrong makes the judge wrong.
