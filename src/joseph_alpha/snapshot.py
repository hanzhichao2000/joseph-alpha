"""Point-in-time factor values shared by research and strategy selection."""

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from math import isfinite

from .components import Momentum, Volatility
from .composite import CompositeFactor
from .forecasts import ExternalForecast, _instant
from .portfolio import equal_weight, inverse_volatility_weight


def factor_snapshot(
    factors: Mapping[str, Momentum | Volatility | ExternalForecast | CompositeFactor],
    *,
    day: date,
    decision_at: datetime,
    entry_at: datetime,
    history: Mapping[str, Sequence[tuple[datetime, float]]],
) -> dict[str, dict[str, float]]:
    """Use actual availability times. History keys define product or physical symbol granularity."""
    cutoff = _instant(decision_at)
    if cutoff > _instant(entry_at) or not history:
        raise ValueError("invalid decision, entry or universe")
    closes: dict[str, list[float]] = {}
    for symbol, series in history.items():
        previous = None
        closes[symbol] = []
        for available, price in series:
            when = _instant(available)
            if when > cutoff:
                continue
            if previous is not None and when <= previous:
                raise ValueError("price observation times must strictly increase")
            if when >= _instant(entry_at):
                raise ValueError("prices at entry cannot affect a decision")
            closes[symbol].append(price)
            previous = when
    results: dict[str, dict[str, float]] = {}
    active: set[str] = set()

    def compute(key: str) -> None:
        if key in results:
            return
        if key in active or key not in factors:
            raise ValueError("cycle or missing factor")
        active.add(key)
        factor = factors[key]
        if isinstance(factor, CompositeFactor):
            for dependency in factor.weights:
                compute(dependency)
            results[key] = factor.compute(results)
        elif isinstance(factor, ExternalForecast):
            results[key] = {
                s: factor.at(day, s, entry_at, decision_at=decision_at).score for s in closes
            }
        else:
            results[key] = {
                s: factor.compute(values[-(factor.lookback + 1) :]) for s, values in closes.items()
            }
        active.remove(key)

    for key in factors:
        compute(key)
    return results


def long_short_weights(
    scores: Mapping[str, float], *, k: int, risk: Mapping[str, float] | None = None
) -> dict[str, float]:
    """Half gross per side. Ties use the caller's universe order."""
    if type(k) is not int or k < 1 or 2 * k > len(scores):
        raise ValueError("need two disjoint groups of k symbols")
    if any(type(x) not in (float, int) or not isfinite(x) for x in scores.values()):
        raise ValueError("expected finite scores")
    ranked = sorted(scores, key=scores.__getitem__, reverse=True)
    targets: dict[str, float] = {}
    for group, scale in ((ranked[:k], 0.5), (ranked[-k:], -0.5)):
        weights = equal_weight(group) if risk is None else inverse_volatility_weight(group, risk)
        targets.update((key, scale * v) for key, v in weights.items())
    return targets
