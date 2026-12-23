"""Composable, data-access-free daily factor and portfolio plugins."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from math import isfinite

from .composite import CompositeFactor
from .composition import ComposedPortfolio
from .exposure import FixedBudget
from .factor_evaluation import _WindowEvaluation
from .factor_to_weight import FactorToWeight
from .factors import momentum, volatility
from .forecasts import ExternalForecast
from .gem import GEM
from .identity import FuturesIdentity, align_selection_scores
from .multifactor import Carry, LongShort, MeanFactorRank, Skew
from .portfolio import equal_weight, inverse_volatility_weight
from .signals import (
    ReturnScore,
    SignalValue,
    StrategyIntent,
    StrategySnapshot,
    _time,
    eligible_order,
    topk_snapshot,
)


def _positive_int(value: int, name: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")


def _factor_id(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("factor must be non-empty text")




class Momentum(_WindowEvaluation):
    def __init__(self, lookback: int) -> None:
        _positive_int(lookback, "lookback")
        self.lookback = lookback

    def compute(self, closes: Sequence[float]) -> float:
        if len(closes) != self.lookback + 1:
            raise ValueError("closes must contain lookback + 1 observations")
        return momentum(closes)


class Volatility(_WindowEvaluation):
    def __init__(self, lookback: int) -> None:
        _positive_int(lookback, "lookback", 2)
        self.lookback = lookback

    def compute(self, closes: Sequence[float]) -> float:
        if len(closes) != self.lookback + 1:
            raise ValueError("closes must contain lookback + 1 observations")
        return volatility(closes)


class SelectAll:
    """Select eligible members in declared order, optionally requiring a score."""

    accepts_no_signal = True

    def __init__(self, factor: str | None = None, rebalance_interval: int = 1) -> None:
        if factor is not None:
            _factor_id(factor)
        _positive_int(rebalance_interval, "rebalance_interval")
        self.factor = factor
        self.rebalance_interval = rebalance_interval

    def publish(
        self, signal: SignalValue | None, *, universe: Sequence[str], strategy_id: str,
        granularity: str | None = None, identities: Mapping[str, FuturesIdentity] | None = None,
        as_of: datetime | None = None,
    ) -> StrategySnapshot:
        _factor_id(strategy_id)
        eligible_order(universe)
        if identities is not None:
            raise ValueError("SelectAll does not support futures identities")
        if granularity not in (None, "asset"):
            raise ValueError("SelectAll requires asset granularity")
        if self.factor is None:
            if signal is not None:
                raise ValueError("unexpected signal for signal-free strategy")
            _time(as_of)  # type: ignore[arg-type]
            assert as_of is not None
            selected = list(universe)
            when = as_of
        else:
            if not isinstance(signal, SignalValue):
                raise ValueError("required signal is missing")
            if signal.source != self.factor:
                raise ValueError("signal source must match strategy factor")
            if as_of is not None and as_of != signal.as_of:
                raise ValueError("signal time must match review time")
            when = signal.as_of
            selected = [asset for asset in universe if asset in signal.values]
        intents = tuple(StrategyIntent(strategy_id, asset, rank, 1, 1.0, when)
                        for rank, asset in enumerate(selected, 1))
        return StrategySnapshot(strategy_id, when, intents)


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
        universe: Sequence[str] | None = None,
    ) -> list[str]:
        """Rank by score; with a declared universe, rank inside it and break ties by its order."""
        if not isinstance(scores, Mapping):
            raise TypeError("scores must be a mapping")
        order = None if universe is None else eligible_order(universe)
        if order is not None:
            scores = {asset: score for asset, score in scores.items() if asset in order}
            if identities is not None:
                identities = {asset: item for asset, item in identities.items() if asset in scores}
        aligned = align_selection_scores(scores, granularity=granularity,
                                        identities=identities, as_of=as_of)
        eligible = []
        for asset, score in aligned.items():
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not isfinite(score)
            ):
                raise ValueError("scores must be finite")
            _factor_id(asset)
            if score > self.threshold:
                eligible.append((asset, score))
        if order is None:
            eligible.sort(key=lambda pair: -pair[1])
        else:
            position = order
            if identities is not None:
                position = {contract: min(order[asset] for asset, item in identities.items()
                                          if item.contract == contract) for contract in aligned}
            eligible.sort(key=lambda pair: (-pair[1], position[pair[0]]))
        return [asset for asset, _ in eligible[: self.k]]

    def publish(
        self, signal: SignalValue, *, universe: Sequence[str], strategy_id: str,
        granularity: str | None = None, identities: Mapping[str, FuturesIdentity] | None = None,
    ) -> StrategySnapshot:
        """Publish one complete ranked snapshot of this externally triggered review."""
        return topk_snapshot(self, signal, strategy_id=strategy_id, universe=universe,
                             granularity=granularity, identities=identities)


class EqualWeight(ComposedPortfolio):
    def __init__(self, *, gross: float = 1.0, conflict: str = "reject") -> None:
        super().__init__(gross=gross, conflict=conflict)

    def allocate(self, selected: Sequence[str], vols: Mapping[str, float]) -> dict[str, float]:
        return equal_weight(selected)


class InverseVolatility(ComposedPortfolio):
    def __init__(self, factor: str, *, gross: float = 1.0, conflict: str = "reject") -> None:
        super().__init__(gross=gross, conflict=conflict)
        _factor_id(factor)
        self.factor = factor

    def allocate(self, selected: Sequence[str], vols: Mapping[str, float]) -> dict[str, float]:
        if not isinstance(vols, Mapping):
            raise TypeError("vols must be a mapping")
        return inverse_volatility_weight(selected, vols)


FACTORS = {
    "Carry": Carry,
    "Skew": Skew,
    "Momentum": Momentum,
    "Volatility": Volatility,
    "CompositeFactor": CompositeFactor,
    "ExternalForecast": ExternalForecast,
}
SIGNAL_GENERATORS = {"ReturnScore": ReturnScore, "MeanFactorRank": MeanFactorRank}
STRATEGIES = {"TopK": TopK, "SelectAll": SelectAll, "GEM": GEM, "LongShort": LongShort,
              "FactorToWeight": FactorToWeight}
PORTFOLIOS = {"EqualWeight": EqualWeight, "InverseVolatility": InverseVolatility,
              "FixedBudget": FixedBudget}
