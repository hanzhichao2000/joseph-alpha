"""Small daily price factors on caller-admitted chronological observations."""

from collections.abc import Sequence
from itertools import pairwise
from math import isfinite
from statistics import stdev


def _closes(closes: Sequence[float], minimum: int) -> None:
    if len(closes) < minimum or any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not isfinite(value) or value <= 0 for value in closes
    ):
        raise ValueError(f"expected at least {minimum} positive finite closes")


def momentum(closes: Sequence[float]) -> float:
    """Simple endpoint return over the supplied window."""
    _closes(closes, 2)
    result = closes[-1] / closes[0] - 1.0
    if not isfinite(result):
        raise ValueError("non-finite momentum")
    return result


def volatility(closes: Sequence[float]) -> float:
    """Sample standard deviation of consecutive simple returns, per session."""
    _closes(closes, 3)
    returns = [current / previous - 1.0 for previous, current in pairwise(closes)]
    if not all(map(isfinite, returns)):
        raise ValueError("non-finite returns")
    result = stdev(returns)
    if not isfinite(result):
        raise ValueError("non-finite volatility")
    return result
