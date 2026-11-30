"""
Spending ledger shared by every script that calls a paid model API.

Every response's token usage (as reported by the API) is converted to US dollars and added to a
JSON ledger file. Scripts check the ledger before starting new work and stop once the cap is reached,
so one cap covers the simulation, the TDF assistant and the scorer together.

    from budget import Budget
    b = Budget("tdf_out/spend_ledger.json", cap_usd=30, model="openai/gpt-oss-120b")
    b.record(prompt_tokens, completion_tokens)   # after each call
    b.check()                                     # raises BudgetExceeded once the cap is reached

Prices are USD per 1M tokens (input, output), from Together's serverless catalog, Nov 2026.
Check https://docs.together.ai/docs/serverless/models before large runs; pass --price-in/--price-out
to override, or for any model not listed here.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import threading
from pathlib import Path

PRICES = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "deepseek-ai/DeepSeek-V4-Flash-0731": (0.14, 0.28),
    "deepseek-ai/DeepSeek-V4-Pro-0813": (1.32, 3.96),
    "gpt-4o-mini": (0.15, 0.60),
}


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    _lock = threading.Lock()

    def __init__(self, ledger: str | Path, cap_usd: float, model: str, price_in: float | None = None,
                 price_out: float | None = None, label: str = ""):
        self.path = Path(ledger)
        self.cap = float(cap_usd)
        self.model = model
        if price_in is None or price_out is None:
            if model not in PRICES:
                raise SystemExit(f"No price known for {model}: pass --price-in and --price-out (USD per 1M tokens).")
            price_in, price_out = PRICES[model]
        self.pin, self.pout = price_in / 1e6, price_out / 1e6
        self.label = label or "run"
        self.session_usd = 0.0
        self.session_tokens = [0, 0]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write({"cap_usd": self.cap, "total_usd": 0.0, "entries": []})
        self._session_index = None

    # ---------------------------------------------------------------- file
    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except (json.JSONDecodeError, FileNotFoundError):
            return {"cap_usd": self.cap, "total_usd": 0.0, "entries": []}

    def _write(self, d: dict):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1))
        os.replace(tmp, self.path)

    def total(self) -> float:
        return float(self._read().get("total_usd", 0.0))

    # ---------------------------------------------------------------- use
    def record(self, prompt_tokens: int, completion_tokens: int):
        cost = (prompt_tokens or 0) * self.pin + (completion_tokens or 0) * self.pout
        with self._lock:
            d = self._read()
            if self._session_index is None:
                d["entries"].append({"label": self.label, "model": self.model,
                                     "started": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                     "input_tokens": 0, "output_tokens": 0, "usd": 0.0})
                self._session_index = len(d["entries"]) - 1
            e = d["entries"][self._session_index]
            e["input_tokens"] += int(prompt_tokens or 0)
            e["output_tokens"] += int(completion_tokens or 0)
            e["usd"] = round(e["usd"] + cost, 6)
            d["total_usd"] = round(float(d.get("total_usd", 0.0)) + cost, 6)
            d["cap_usd"] = self.cap
            self._write(d)
            self.session_usd += cost
            self.session_tokens[0] += int(prompt_tokens or 0)
            self.session_tokens[1] += int(completion_tokens or 0)

    def remaining(self) -> float:
        return self.cap - self.total()

    def check(self, reserve_usd: float = 0.0):
        """Raise BudgetExceeded if the ledger total (+ an expected cost about to be spent) reaches the cap."""
        t = self.total()
        if t + reserve_usd >= self.cap:
            raise BudgetExceeded(f"BUDGET REACHED: ${t:.2f} spent of the ${self.cap:.2f} cap - stopping.")

    def report(self) -> str:
        return (f"this run ${self.session_usd:.2f} ({self.session_tokens[0]:,} in / {self.session_tokens[1]:,} out tokens); "
                f"total so far ${self.total():.2f} of ${self.cap:.2f} cap")


class TrackedTogetherClient:
    """Wraps together.Together so every chat completion's real usage goes into the ledger."""

    def __init__(self, api_key: str, budget: Budget):
        import together
        self._client = together.Together(api_key=api_key, max_retries=2)
        self.chat = self._Chat(self._client.chat, budget)

    class _Chat:
        def __init__(self, chat, budget):
            self.completions = TrackedTogetherClient._Completions(chat.completions, budget)

    class _Completions:
        def __init__(self, completions, budget):
            self._c, self._b = completions, budget

        def create(self, **kw):
            self._b.check()
            r = self._c.create(**kw)
            u = getattr(r, "usage", None)
            if u is not None:
                self._b.record(getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0))
            return r
