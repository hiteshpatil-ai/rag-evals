"""Rate-limit handling for free-tier APIs.

Wraps any chat model with the ragbot interface (`chat(system, user, **kw) -> LLMResult`):
  - paces calls to stay under a requests-per-minute limit,
  - on a per-minute 429, waits the time the API asks for and retries,
  - on a per-day quota error, raises QuotaExhausted so the run stops cleanly and can resume.
"""

from __future__ import annotations

import re
import sys
import time

_RETRY = re.compile(r"retry in ([0-9.]+)s|retrydelay['\"]?\s*:\s*['\"]?([0-9.]+)", re.I)


class QuotaExhausted(RuntimeError):
    pass


def is_rate_limit(msg: str) -> bool:
    m = msg.lower()
    return "429" in m or "resource_exhausted" in m or "rate limit" in m or "quota" in m


def is_daily(msg: str) -> bool:
    m = msg.lower().replace(" ", "")
    return "perday" in m or "requestsperday" in m or "daily" in m


def retry_after(msg: str, default: float = 30.0) -> float:
    m = _RETRY.search(msg)
    if not m:
        return default
    return float(m.group(1) or m.group(2))


class Paced:
    """Proxy that paces and retries every call to the wrapped model."""

    def __init__(self, inner, rpm: float = 12, max_wait_retries: int = 6, sleep=time.sleep, clock=time.monotonic):
        self.inner = inner
        self.name = getattr(inner, "name", "?")
        self.min_gap = 60.0 / rpm if rpm > 0 else 0.0
        self.max_wait_retries = max_wait_retries
        self.sleep, self.clock = sleep, clock
        self._last = -1e9
        self.calls = 0
        self.exhausted = ""

    def chat(self, system, user, **kw):
        # Callers such as query expansion swallow exceptions; once the daily quota is gone, every call fails fast.
        if self.exhausted:
            raise QuotaExhausted(self.exhausted)
        for attempt in range(self.max_wait_retries + 1):
            gap = self.clock() - self._last
            if gap < self.min_gap:
                self.sleep(self.min_gap - gap)
            self._last = self.clock()
            try:
                r = self.inner.chat(system, user, **kw)
                self.calls += 1
                return r
            except Exception as exc:
                msg = str(exc)
                if not is_rate_limit(msg):
                    raise
                if is_daily(msg) or attempt == self.max_wait_retries:
                    self.exhausted = msg[:300]
                    raise QuotaExhausted(self.exhausted) from exc
                wait = retry_after(msg) + 1
                print(f"    rate limited, waiting {wait:.0f}s ...", file=sys.stderr)
                self.sleep(wait)
        raise RuntimeError("unreachable")
