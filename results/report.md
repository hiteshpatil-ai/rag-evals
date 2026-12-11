# Eval report

## Score history

| Run | Date | Change | Score | Easy | Tricky | Unanswerable | Retrieval recall | Top failure | Status |
|---|---|---|---|---|---|---|---|---|---|
| v1-baseline | 2026-12-10 | baseline: top-3 hybrid retrieval, no query rewrites, no reranker | **30/50** | 19/30 | 1/10 | 10/10 | 65% | retrieval_miss_abstain (8) | kept |
| v2-topk6 | 2026-12-11 | more context: top-6 passages | **38/50** | 25/30 | 3/10 | 10/10 | 90% | false_abstain (4) | kept |
| v3-cross-encoder | 2026-12-11 | rerank candidates with a local cross-encoder before picking the top 6 | **46/50** | 28/30 | 8/10 | 10/10 | 100% | incomplete (3) | kept |
| v4-multi-query | 2026-12-11 | add 2 LLM query rewrites per question (one extra LLM call each) | **44/50** | 27/30 | 7/10 | 10/10 | 100% | incomplete (4) | rejected: scored 44 vs 46/50 for v3 while needing a second LLM call per question |

## Current configuration: v3-cross-encoder

Settings: `{'TOP_K': '6', 'MULTI_QUERY': '0', 'RERANKER': 'cross-encoder'}`

- Score: **46/50** (easy 28/30, tricky 8/10, unanswerable 10/10)
- Retrieval recall (a gold page among retrieved passages): 100%
- Citation hit (answered questions citing a gold page): 100%
- Key-fact match (average share of key facts present): 96%
- Judge verdicts: {'correct': 36, 'partial': 3, 'incorrect': 1}; judge agrees with the key-fact check on 95% of answers

### Failure groups

| Group | Count | Meaning |
|---|---|---|
| incomplete | 3 | evidence retrieved, but the answer misses part of it |
| wrong_answer | 1 | evidence retrieved, but the answer is wrong |

### Failures

**e14** (incomplete) Within how many days must a provider report a serious incident involving a high-risk AI system?
- Expected: Immediately after establishing a causal link, and in any event no later than 15 days after becoming aware of the serious incident.
- Got: In the event of the death of a person, the report must be provided no later than 10 days after the date on which the provider or deployer becomes aware of the serious incident, or as soon as a causal relationship is est…
- Judge (partial): The bot's answer is overly specific and mixes up timelines from different types of incidents, missing the general timeline provided in the reference.

**e22** (incomplete) Which uses of AI need no approval under the firm's policy?
- Expected: Grammar and spell-checking, summarising publicly available information for internal research, first drafts of internal communications or marketing copy, AI scheduling or calendar tools, and translation of non-confidenti…
- Got: Under the firm's policy, the permitted uses that require no approval are: * Grammar and spell-checking of documents [1]. * Summarising publicly available information for internal research [1]. * Generating first drafts …
- Judge (partial): The bot missed the translation of non-confidential material.

**t07** (wrong_answer) When may police use live facial recognition in public spaces?
- Expected: Only when strictly necessary for: a targeted search for victims of abduction, trafficking or sexual exploitation, or for missing persons; preventing a specific, substantial and imminent threat to life or a terrorist att…
- Got: Police (law enforcement authorities) may use 'real-time' remote biometric identification systems in publicly accessible spaces for law enforcement objectives only to confirm the identity of a specifically targeted indiv…
- Judge (incorrect): The bot missed the specific permitted purposes and requirements outlined in the reference answer.

**t09** (incomplete) Which chest X-ray datasets were compared in the research paper, and how large were they?
- Expected: Kaggle Chest X-ray Pneumonia (5,863 images), NIH ChestX-ray14 (112,120 images, 14 disease classes) and CheXpert (224,316 images, 14 disease classes).
- Got: The research paper compared the following chest X-ray datasets: * **Kaggle Chest X-ray Pneumonia dataset**: A small-scale benchmark comprising 5,863 images [4], [6]. * **NIH ChestX-ray14 dataset**: An extensive clinical…
- Judge (partial): The bot missed the sizes of the NIH ChestX-ray14 and CheXpert datasets.

## Judge spot-check

Hand-checked 10 judge verdicts: agreed with 80% ({'correct': '3/4', 'incorrect': '2/2', 'partial': '3/4'}).

- e26 (v4-multi-query): judge said partial; note: core question answered; DPC consultation is extra detail not asked
- t03 (v4-multi-query): judge said correct; note: rubric requires both versions; bot omitted the conflicting DI 15.0
