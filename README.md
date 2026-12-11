# RAG evals: 50 questions, every answer scored

An evaluation suite for my [RAG PDF chatbot](https://github.com/hiteshpatil-ai/rag-pdf-chatbot). One command runs the bot on 50 questions, scores every answer, sorts each failure into a group, and logs the run to a score history. CI fails the build if a change makes the score drop.

![score history](docs/score_history.png)

## Results

Four runs on **gemini-3.5-flash-lite** (answers and judge), each one changing a single retrieval setting after reading the previous run's failures:

| Run | What changed | Score | Easy | Tricky | Unanswerable | Retrieval recall | Biggest failure group |
|---|---|---|---|---|---|---|---|
| v1-baseline | top-3 hybrid retrieval | **30/50** | 19/30 | 1/10 | 10/10 | 65% | evidence not retrieved, bot abstained (8) |
| v2-topk6 | top-6 passages | **38/50** | 25/30 | 3/10 | 10/10 | 90% | evidence retrieved but bot still abstained (4) |
| v3-cross-encoder | local cross-encoder reranks the candidates | **46/50** | 28/30 | 8/10 | 10/10 | 100% | answer incomplete (3) |
| v4-multi-query | + 2 LLM query rewrites per question | 44/50 | 27/30 | 7/10 | 10/10 | 100% | answer incomplete (4) |

**v3 is the configuration kept.** v4 needs a second LLM call per question and scored 2 lower, so it is logged as rejected (`rageval reject`). The CI gate skips rejected runs; without that mark, the build failed on v4's regression, which is the gate doing its job. The bot never invented an answer to an out-of-scope question (10/10 in every run). Full report with every failure: [`results/report.md`](results/report.md).

### Three failures and how they were fixed

1. **v1: the evidence wasn't retrieved (8 questions).** With only 3 passages, the right page often missed the cut and the bot correctly said "Not in my PDFs." Raising top-k to 6 cut these from 8 to 2 and retrieval recall from 65% to 90%.
2. **v2: the evidence was retrieved but the bot still abstained (4 questions).** With 6 passages the right one was often buried below near-misses, and the answer prompt's grounding rule made the bot give up. A local cross-encoder reranking the candidates (no API cost) put the evidence first: false abstentions fell to 0 and the score rose to 46/50.
3. **The eval set itself was wrong on 3 questions.** Three answers were correct but flagged `wrong_page`: the bot had cited the AI Act's recitals (recital 179: "This Regulation should apply from 2 August 2026") and the policy's summary page, which say the same thing as the articles I had listed as the only gold pages. I widened the gold pages for those 3 questions and re-scored every run from its saved answers and cached verdicts (`rageval rescore`, no API calls). Every run moved up by 2 (28 to 30, 36 to 38, 44 to 46, 42 to 44), so the comparison between runs is unchanged.

**Still failing in v3 (4 questions):** three incomplete answers (lists 4 of the 5 permitted uses, gives 1 of the 3 dataset sizes, and gives the 10-day deadline for deaths instead of the general 15-day one), and the police facial-recognition question, where the bot lists safeguards instead of the three permitted purposes. These are answer-writing problems, not retrieval: retrieval recall is 100%. The next thing to try is the answer prompt (enumerate every item from the cited passage), not more retrieval.

### Can the judge be trusted?

- **Hand spot-check:** I re-graded 10 of the judge's verdicts on v4's answers (every non-*correct* one first) and agreed with **8**. In one disagreement the judge was too strict (marked a DPIA answer partial for omitting a detail the question did not ask for). In the other it was too lenient (passed a DI/SPD answer that omitted the report's conflicting earlier figure, which its own rubric requires).
- **Judge vs key facts:** on v3, "judge says correct" and "all key facts present" agree on 95% of answers.
- So the judge is good, not perfect: about 1 verdict in 10 is debatable, which is worth roughly ±2 points on a 50-question score.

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
rageval reject v4-multi-query --reason "..."   # keep a losing experiment in the history; the gate skips it
rageval rescore                        # after fixing the eval set: re-score all runs from saved answers, no API calls
rageval report                         # results/report.md + docs/score_history.png
```

**Free-tier friendly.** Calls are paced to 12 per minute (`--rpm`). On a per-minute 429 the run waits as long as the API asks; on the daily quota it stops cleanly. Answers are saved as they arrive and verdicts are cached, so running the same command again carries on where it stopped.

To judge with a different model from the one answering (less self-grading bias), set `JUDGE_PROVIDER` / `JUDGE_MODEL`.

## CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs lint, the unit tests, `rageval check` and `rageval gate` on every push. The gate reads the committed score history and fails if the latest run scored below the best earlier run. A losing experiment can only stay in the history if it is explicitly marked rejected, with a reason. Live runs need an API key and the indexed PDFs, so they run locally and their results are committed; CI guards the history.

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
