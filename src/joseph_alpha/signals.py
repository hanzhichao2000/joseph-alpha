"""Explicit score values and a small adapter for complete strategy snapshots."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from types import MappingProxyType
from typing import TYPE_CHECKING

from . import _signal_scope
from .forecasts import _instant
from .identity import FuturesIdentity, align_selection_scores

_text = _signal_scope._text
_time = _signal_scope._time
declared_order = _signal_scope.declared_order
eligible_order = _signal_scope.eligible_order
mapped_universe = _signal_scope.mapped_universe

if TYPE_CHECKING:
    from .components import TopK


@dataclass(frozen=True)
class SignalValue:
    values: Mapping[str, float]
    as_of: datetime
    source: str
    unit: str

    def __post_init__(self) -> None:
        _time(self.as_of)
        _text(self.source, "source")
        _text(self.unit, "unit")
        if not isinstance(self.values, Mapping):
            raise TypeError("values must be a mapping")
        values = dict(self.values)
        for asset, score in values.items():
            _text(asset, "asset")
            if (isinstance(score, bool) or not isinstance(score, (int, float))
                    or not isfinite(score)):
                raise ValueError("scores must be finite")
        object.__setattr__(self, "values", MappingProxyType(values))


class ReturnScore:
    def __init__(self, unit: str = "ratio") -> None:
        _text(unit, "unit")
        self.unit = unit

    def generate(self, values: Mapping[str, float], *, as_of: datetime, source: str) -> SignalValue:
        return SignalValue(values, as_of, source, self.unit)


@dataclass(frozen=True)
class StrategyIntent:
    source: str
    asset: str
    rank: int
    direction: int
    strength: float
    as_of: datetime

    def __post_init__(self) -> None:
        _text(self.source, "source")
        _text(self.asset, "asset")
        _time(self.as_of)
        if type(self.rank) is not int or self.rank < 1:
            raise ValueError("rank must be a positive integer")
        if type(self.direction) is not int or self.direction not in (-1, 1):
            raise ValueError("direction must be integer -1 or 1")
        if (isinstance(self.strength, bool) or not isinstance(self.strength, (int, float))
                or not isfinite(self.strength) or self.strength < 0):
            raise ValueError("strength must be finite and nonnegative")


@dataclass(frozen=True)
class StrategySnapshot:
    """One strategy's complete ordered publication: intents are ranked 1..n."""

    source: str
    as_of: datetime
    intents: tuple[StrategyIntent, ...]

    def __post_init__(self) -> None:
        _text(self.source, "source")
        _time(self.as_of)
        intents = tuple(self.intents)
        seen: set[str] = set()
        for rank, intent in enumerate(intents, 1):
            if type(intent) is not StrategyIntent:
                raise TypeError("intents must contain StrategyIntent values")
            if (intent.source != self.source or intent.rank != rank
                    or _instant(intent.as_of) != _instant(self.as_of) or intent.asset in seen):
                raise ValueError("intent source, rank, time or asset does not match snapshot")
            seen.add(intent.asset)
        object.__setattr__(self, "intents", intents)


def topk_snapshot(
    strategy: "TopK", signal: SignalValue, *, strategy_id: str, universe: Sequence[str],
    granularity: str | None = None, identities: Mapping[str, FuturesIdentity] | None = None,
) -> StrategySnapshot:
    """Adapt one externally triggered TopK review; scheduling remains with the caller."""
    _text(strategy_id, "strategy_id")
    if signal is None:
        raise ValueError("required signal is missing")
    if not isinstance(signal, SignalValue):
        raise TypeError("signal must be a SignalValue")
    if strategy.factor != signal.source:
        raise ValueError("signal source must match strategy factor")
    if strategy.threshold < 0:
        raise ValueError(
            "TopK threshold must be nonnegative: negative scores have no long direction"
        )
    order = eligible_order(universe)
    scoped = {asset: score for asset, score in signal.values.items() if asset in order}
    if identities is not None:
        identities = {asset: item for asset, item in identities.items() if asset in scoped}
    as_of = signal.as_of if identities is not None else None
    aligned = align_selection_scores(scoped, granularity=granularity,
                                     identities=identities, as_of=as_of)
    selected = strategy.select(signal.values, granularity=granularity, identities=identities,
                               as_of=as_of, universe=universe)
    intents = tuple(StrategyIntent(strategy_id, asset, rank, 1, aligned[asset], signal.as_of)
                    for rank, asset in enumerate(selected, 1))
    return StrategySnapshot(strategy_id, signal.as_of, intents)


class SnapshotBook:
    """Retain per-source snapshots without choosing a conflict policy."""

    def __init__(self) -> None:
        self._snapshots: dict[str, StrategySnapshot] = {}

    @property
    def snapshots(self) -> Mapping[str, StrategySnapshot]:
        return MappingProxyType(self._snapshots)

    def apply(self, snapshot: StrategySnapshot | None) -> None:
        if snapshot is None:
            return
        if type(snapshot) is not StrategySnapshot:
            raise TypeError("snapshot must be a StrategySnapshot")
        current = self._snapshots.get(snapshot.source)
        if current is not None:
            when, previous = _instant(snapshot.as_of), _instant(current.as_of)
            if when < previous:
                raise ValueError("snapshot is older than the current contribution")
            if when == previous:
                def content(item: StrategyIntent) -> tuple[str, int, float]:
                    return item.asset, item.direction, item.strength

                if tuple(map(content, snapshot.intents)) != tuple(map(content, current.intents)):
                    raise ValueError("different snapshot already published at this instant")
                return
        self._snapshots[snapshot.source] = snapshot
