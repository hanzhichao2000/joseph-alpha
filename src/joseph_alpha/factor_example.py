"""Offline cross-sectional factor example with a next-open rebalance."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from math import isfinite
from statistics import correlation, mean
from typing import cast

import pyarrow as pa  # type: ignore[import-untyped]

from joseph_alpha import Kernel, ReferenceExecutor, SimpleMovingAverageKernel, build_spot_targets


@dataclass(frozen=True)
class Period:
    rank_ic: float | None
    top_return: float
    bottom_return: float
    factor_return: float
    turnover: float
    weights: dict[str, float]


def _ranks(values: Mapping[str, float]) -> dict[str, float]:
    ordered = sorted(values, key=values.__getitem__)
    ranks = {}
    start = 0
    while start < len(ordered):
        stop = start + 1
        while stop < len(ordered) and values[ordered[stop]] == values[ordered[start]]:
            stop += 1
        for symbol in ordered[start:stop]:
            ranks[symbol] = (start + 1 + stop) / 2
        start = stop
    return ranks


def _weights(scores: Mapping[str, float]) -> dict[str, float]:
    ordered = sorted(scores, key=lambda s: (-scores[s], s))
    half = len(ordered) // 2
    return {symbol: 1 / half if i < half else 0.0 for i, symbol in enumerate(ordered)}


def evaluate(
    scores: Mapping[str, float],
    returns: Mapping[str, float],
    before: Mapping[str, float],
) -> Period:
    """Evaluate one balanced cross-section with a long-only upper-half portfolio."""
    if not scores or len(scores) % 2:
        raise ValueError("need a positive even number of symbols")
    if scores.keys() != returns.keys() or scores.keys() != before.keys():
        raise ValueError("align factor scores, forward returns and pre-trade weights by symbol")
    for name, values in (("score", scores), ("return", returns), ("weight", before)):
        for symbol, value in values.items():
            if not isfinite(value):
                raise ValueError(f"non-finite {name} for {symbol}")
    if min(before.values()) < 0 or sum(before.values()) > 1 + 1e-12:
        raise ValueError("pre-trade weights must be long-only and unlevered")
    if min(returns.values()) <= -1:
        raise ValueError("the example requires positive opening prices")

    weights = _weights(scores)
    ordered = list(weights)
    half = len(ordered) // 2
    top = mean(returns[symbol] for symbol in ordered[:half])
    bottom = mean(returns[symbol] for symbol in ordered[half:])
    cash_change = abs(1 - sum(before.values()))
    turnover = (cash_change + sum(abs(weights[s] - before[s]) for s in ordered)) / 2
    x, y = _ranks(scores), _ranks(returns)
    ic = None
    if len(set(x.values())) > 1 and len(set(y.values())) > 1:
        ic = correlation([x[s] for s in ordered], [y[s] for s in ordered])
    return Period(ic, top, bottom, top - bottom, turnover, weights)


# Seven synthetic sessions. Each pair is (open, close).
PRICES = {
    "A": [(100, 100), (101, 104), (100, 96), (103, 99), (105, 101), (100, 102), (104, 100)],
    "B": [(101, 100), (100, 102), (100, 101), (101, 106), (98, 100), (97, 101), (101, 102)],
    "C": [(101, 100), (102, 98), (100, 104), (99, 106), (101, 101), (103, 102), (102, 103)],
    "D": [(100, 100), (101, 96), (100, 104), (97, 101), (96, 99), (101, 99), (102, 100)],
}


def _score(series: Sequence[tuple[int, int]], ends: Sequence[datetime]) -> float:
    close = [p[1] for p in series]
    bars = pa.table({"end": ends, "close": pa.array(close, type=pa.float64())})
    # The executor only reads capability, which the built-in SMA exposes as frozen.
    sma = ReferenceExecutor().compute(bars, cast(Kernel, SimpleMovingAverageKernel(2)))["sma"]
    return float(close[-1] / sma[-1].as_py() - 1)


def example() -> dict[str, object]:
    """Build a synthetic report, retaining the observations behind each metric."""
    ends = [datetime(2025, 1, 6, 16) + timedelta(days=i) for i in range(7)]
    before = dict.fromkeys(PRICES, 0.0)
    nav = 1.0
    rows = []
    for i in range(1, len(ends) - 2):
        scores = {s: _score(p[: i + 1], ends[: i + 1]) for s, p in PRICES.items()}
        targets = build_spot_targets(
            ends[i], list(_weights(scores).items()), lambda _, w: w, {s: s for s in scores}
        )
        forward = {s: p[i + 2][0] / p[i + 1][0] - 1 for s, p in PRICES.items()}
        period = evaluate(scores, forward, before)
        strategy_return = sum(t.weight * forward[t.product] for t in targets)
        nav *= 1 + strategy_return
        rows.append(
            {
                "signal_at": ends[i].isoformat(),
                "rebalance_date": ends[i + 1].date().isoformat(),
                "mark_date": ends[i + 2].date().isoformat(),
                "scores": scores,
                "forward_returns": forward,
                "pre_trade": before,
                **asdict(period),
                "strategy_return": strategy_return,
                "nav": nav,
            }
        )
        before = {
            t.product: t.weight * (1 + forward[t.product]) / (1 + strategy_return) for t in targets
        }
    return {
        "example": "synthetic-sma2-v1",
        "calendar": "consecutive synthetic sessions",
        "coverage": {
            "sessions": len(ends),
            "assets": len(PRICES),
            "warmup": 1,
            "missing_forward_window": 2,
            "evaluated_dates": len(rows),
        },
        "assumptions": {
            "label": "open[t+2] / open[t+1] - 1",
            "signal": "close[t] / SMA(2)[t] - 1",
            "fees_bps": 0,
            "slippage_bps": 0,
            "fractional_weights": True,
        },
        "input_sha256": hashlib.sha256(json.dumps(PRICES, sort_keys=True).encode()).hexdigest(),
        "periods": rows,
    }


if __name__ == "__main__":
    print(json.dumps(example(), sort_keys=True, indent=2, allow_nan=False))
