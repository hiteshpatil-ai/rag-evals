"""LLM-as-judge with a written rubric, a JSON verdict and a cache.

The judge sees the question, the reference answer and the bot's answer. It does not
see the PDFs: it grades agreement with the reference, and the citation check is
done separately and deterministically. Verdicts are cached by (judge model, question,
reference, answer), so re-running an unchanged answer costs no API call and always
gets the same verdict.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

RUBRIC = """You grade answers from a document question-answering bot against a reference answer.

Verdicts:
- "correct": the answer states every essential fact in the reference and contradicts none of it.
  Extra detail is fine if it is consistent with the reference. Wording, order and citation markers like [1] do not matter.
  Numbers must match (35 000 000 = 35 million = 35m).
- "partial": some essential facts are right, at least one is missing, and nothing stated is wrong.
- "incorrect": any essential fact is wrong or contradicted, the answer is about something else,
  or it says the information is not available when the reference gives it.

If the reference says the source is inconsistent, a correct answer must mention both versions.

Reply with JSON only: {"verdict": "correct" | "partial" | "incorrect", "reason": "<one short sentence>"}"""

VERDICTS = ("correct", "partial", "incorrect")
_CITES = re.compile(r"\[\d+\]")


def strip_sources(answer: str) -> str:
    """Drop the 'Sources:' block and [n] markers; the judge grades content only."""
    return _CITES.sub("", answer.split("\n\nSources:")[0]).strip()


def parse_verdict(raw: str) -> tuple[str, str]:
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            v = str(d.get("verdict", "")).strip().lower()
            if v in VERDICTS:
                return v, str(d.get("reason", ""))[:300]
        except json.JSONDecodeError:
            pass
    low = raw.lower()
    for v in ("incorrect", "partial", "correct"):  # "incorrect" contains "correct": check it first
        if re.search(rf"\b{v}\b", low):
            return v, "(parsed from free text)"
    return "incorrect", f"(unparseable judge output: {raw[:80]!r})"


def cache_key(model: str, question: str, reference: str, answer: str) -> str:
    return hashlib.sha256("\x1f".join([model, question, reference, strip_sources(answer)]).encode()).hexdigest()[:24]


class Judge:
    def __init__(self, llm, cache_path: Path):
        self.llm = llm
        self.model = getattr(llm, "name", "?")
        self.path = Path(cache_path)
        self.cache: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    self.cache[d["key"]] = d
        self.calls = 0

    def grade(self, question: str, reference: str, answer: str) -> tuple[str, str]:
        key = cache_key(self.model, question, reference, answer)
        if key in self.cache:
            d = self.cache[key]
            return d["verdict"], d["reason"]
        user = f"Question: {question}\n\nReference answer: {reference}\n\nBot answer: {strip_sources(answer)}"
        raw = self.llm.chat(RUBRIC, user, temperature=0.0, max_tokens=150).text
        self.calls += 1
        verdict, reason = parse_verdict(raw)
        d = {"key": key, "model": self.model, "verdict": verdict, "reason": reason}
        self.cache[key] = d
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
        return verdict, reason
