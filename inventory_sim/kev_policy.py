"""Strict System One HTTP adapter; the policy sees only public observations."""

from __future__ import annotations

import json
import math
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .env import LEAD_TIME, MAX_ORDER


KEV_RUN = "jaredpalmer/kev-4b@6cfce5c2fa4b4bd64026336ab649c5ca78857d52"
KEV_BASE = "Qwen/Qwen3.5-4B-Base"

INSTRUCTIONS = (
    "Choose today's integer order quantity to minimize expected total holding and "
    "lost-sales cost over the remaining episode. Each unit left at the end of a day "
    "costs 1; each unit of unmet demand costs 9. Today's order arrives at the start "
    "of the day two days from today. Inventory carries over; unmet demand is lost. "
    "There is no ordering cost and no additional terminal inventory charge. "
    "Orders are forbidden in the last two days. Future demand is unknown. "
    "The calendar's price_ratio_after_discount is the selling price divided by "
    "the regular price: 1.0 means no discount, 0.9 means 10 percent off. "
    "Use only the observed state and announced calendar. Select exactly one option."
)


def decision_request(observation: dict, model: str = "kev-latest") -> dict:
    """Whitelist the environment observation; never serialize a replay or diagnostics."""
    remaining = int(observation["days_remaining"].item())
    state = {
        "inventory_after_todays_arrival": int(observation["inventory"].item()),
        "arrival_tomorrow": int(observation["next_arrival"].item()),
        "days_remaining_including_today": remaining,
        "product_category_id": int(observation["category"].item()),
        "history_oldest_to_newest": [
            {"sales": int(sales), "ending_inventory": int(stock), "stockout": bool(out)}
            for sales, stock, out in observation["history"]
        ],
        "announced_calendar": [
            {"days_from_today": offset, "weekday_monday_zero": int(row[0]),
             "holiday": bool(row[1]), "price_ratio_after_discount": float(row[2]),
             "activity": bool(row[3])}
            for offset, row in enumerate(observation["calendar"][:min(3, remaining)])
        ],
        "lead_time_days": LEAD_TIME,
        "holding_cost_per_unit_per_day": 1,
        "lost_sales_cost_per_unit": 9,
    }
    return {
        "model": model,
        "state": state,
        "questions": {"order": {
            "type": "choice", "instructions": INSTRUCTIONS,
            "criteria": {f"order_{q}": f"Order {q} units today." for q in range(MAX_ORDER + 1)},
        }},
    }


class KevPolicy:
    """Deterministic argmax policy, with no silent baseline fallback on model errors."""

    def __init__(self, base_url: str = "http://127.0.0.1:18009", *,
                 model: str = "kev-latest", timeout: float = 120.0):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.decisions: list[dict] = []

    def verify_server(self) -> dict:
        """The alias alone does not identify weights; require the pinned 4B run."""
        with urlopen(f"{self.base_url}/v1/models", timeout=self.timeout) as response:
            metadata = json.load(response)
        candidates = [entry for entry in metadata["models"] if entry["name"] == self.model]
        if (len(candidates) != 1 or candidates[0].get("run") != KEV_RUN
                or candidates[0].get("base") != KEV_BASE):
            raise ValueError(f"Expected {KEV_RUN} on {KEV_BASE}; server identity does not match")
        return metadata

    def __call__(self, observation: dict) -> int:
        # Final costs still accrue in the environment, but there is no model decision.
        if not observation["order_allowed"]:
            return 0
        body = decision_request(observation, self.model)
        request = Request(
            f"{self.base_url}/v1/systemone", data=json.dumps(body, allow_nan=False).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        start = time.perf_counter()
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except (HTTPError, URLError, TimeoutError) as exc:
            raise RuntimeError(f"Kev decision request failed: {exc}") from exc
        latency = time.perf_counter() - start
        if result.get("model") != self.model:
            raise ValueError("Kev response model does not match the requested model alias")
        if result.get("truncated"):
            raise ValueError("Kev truncated the decision state")
        answer = result["answers"]["order"]
        probabilities = answer["probabilities"]
        expected = body["questions"]["order"]["criteria"]
        if set(probabilities) != set(expected):
            raise ValueError("Kev must return probabilities for all 41 order quantities")
        values = list(probabilities.values())
        if any(isinstance(p, bool) or not isinstance(p, (int, float))
               or not math.isfinite(p) or not 0 <= p <= 1 for p in values):
            raise ValueError("Kev returned invalid probabilities")
        if not math.isclose(sum(values), 1.0, abs_tol=1e-3):
            raise ValueError("Kev probabilities do not sum to one")
        choice = answer["choice"]
        if choice not in expected or probabilities[choice] != max(values):
            raise ValueError("Kev choice is not a valid highest-probability order")
        action = int(choice.removeprefix("order_"))
        self.decisions.append({
            "state": body["state"], "action": action, "probabilities": probabilities,
            "latency_seconds": latency, "server_latency_ms": result.get("latency_ms"),
        })
        return action
