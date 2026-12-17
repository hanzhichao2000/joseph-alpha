"""Composable, data-access-free daily factor and portfolio plugins."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from math import isfinite

from .composite import CompositeFactor
from .factors import momentum, volatility
from .forecasts import ExternalForecast
from .identity import FuturesIdentity, align_selection_scores
from .portfolio import equal_weight, inverse_volatility_weight


def _positive_int(value: int, name: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")


def _factor_id(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("factor must be non-empty text")


class Momentum:
    def __init__(self, lookback: int) -> None:
        _positive_int(lookback, "lookback")
        self.lookback = lookback

    def compute(self, closes: Sequence[float]) -> float:
        if len(closes) != self.lookback + 1:
            raise ValueError("closes must contain lookback + 1 observations")
        return momentum(closes)


class Volatility:
    def __init__(self, lookback: int) -> None:
        _positive_int(lookback, "lookback", 2)
        self.lookback = lookback

    def compute(self, closes: Sequence[float]) -> float:
        if len(closes) != self.lookback + 1:
            raise ValueError("closes must contain lookback + 1 observations")
        return volatility(closes)


class TopK:
    def __init__(self, factor: str, k: int, threshold: float, rebalance_interval: int) -> None:
        _factor_id(factor)
        _positive_int(k, "k")
        _positive_int(rebalance_interval, "rebalance_interval")
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not isfinite(threshold)
        ):
            raise ValueError("threshold must be finite")
        self.factor = factor
        self.k = k
        self.threshold = threshold
        self.rebalance_interval = rebalance_interval

    def select(
        self, scores: Mapping[str, float], *, granularity: str | None = None,
        identities: Mapping[str, FuturesIdentity] | None = None, as_of: datetime | None = None,
    ) -> list[str]:
        if not isinstance(scores, Mapping):
            raise TypeError("scores must be a mapping")
        scores = align_selection_scores(scores, granularity=granularity,
                                        identities=identities, as_of=as_of)
        eligible = []
        for asset, score in scores.items():
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not isfinite(score)
            ):
                raise ValueError("scores must be finite")
            _factor_id(asset)
            if score > self.threshold:
                eligible.append((asset, score))
        return [asset for asset, _ in sorted(eligible, key=lambda pair: -pair[1])[: self.k]]


class EqualWeight:
    factor = None

    def allocate(self, selected: Sequence[str], vols: Mapping[str, float]) -> dict[str, float]:
        return equal_weight(selected)


class InverseVolatility:
    def __init__(self, factor: str) -> None:
        _factor_id(factor)
        self.factor = factor

    def allocate(self, selected: Sequence[str], vols: Mapping[str, float]) -> dict[str, float]:
        if not isinstance(vols, Mapping):
            raise TypeError("vols must be a mapping")
        return inverse_volatility_weight(selected, vols)


FACTORS = {
    "Momentum": Momentum,
    "Volatility": Volatility,
    "CompositeFactor": CompositeFactor,
    "ExternalForecast": ExternalForecast,
}
STRATEGIES = {"TopK": TopK}
PORTFOLIOS = {"EqualWeight": EqualWeight, "InverseVolatility": InverseVolatility}
