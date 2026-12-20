"""Price factors and cross-sectional ranking over caller-admitted logical products."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from itertools import groupby, pairwise
from math import fsum, isfinite, sqrt

from .factor_evaluation import FactorObservation, _WindowEvaluation
from .factors import _closes
from .forecasts import _instant
from .identity import FuturesIdentity
from .signals import SignalValue, StrategyIntent, StrategySnapshot, _text, eligible_order


class Skew(_WindowEvaluation):
    """Adjusted Fisher-Pearson sample skewness of simple returns, with no inversion."""

    def __init__(self, lookback: int, output: str = "raw_skew") -> None:
        if type(lookback) is not int or lookback < 3 or output != "raw_skew":
            raise ValueError("raw_skew needs at least three returns")
        self.lookback = lookback

    def compute(self, closes: Sequence[float]) -> float:
        n = self.lookback
        if len(closes) != n + 1:
            raise ValueError("expected lookback + 1 closes")
        _closes(closes, n + 1)
        returns = [b / a - 1 for a, b in pairwise(closes)]
        if not all(map(isfinite, returns)):
            raise ValueError("non-finite returns")
        if min(returns) == max(returns):
            return 0.0
        mean = fsum(x / n for x in returns)
        deviations = [x - mean for x in returns]
        scale = max(map(abs, deviations))
        scaled = [x / scale for x in deviations]
        std = sqrt(fsum(x * x for x in scaled) / (n - 1))
        return n * fsum((x / std) ** 3 for x in scaled) / ((n - 1) * (n - 2))


class Carry:
    """Ratio of two physical closes at the same cutoff, independent of the roll rule."""

    def compute(self, pair: Sequence[float]) -> float:
        if len(pair) != 2:
            raise ValueError("expected near and far closes")
        _closes(pair, 2)
        value = pair[0] / pair[1] - 1
        if not isfinite(value):
            raise ValueError("non-finite carry")
        return value

    def stream(self) -> "_PairStream":
        return _PairStream(self)

    def incremental(
        self, observations: Sequence[tuple[datetime, Sequence[float] | None]],
    ) -> list[FactorObservation]:
        stream = self.stream()
        return [stream.update(when, pair) for when, pair in observations]

    batch = incremental


class _PairStream:
    def __init__(self, factor: Carry) -> None:
        self.factor = factor
        self.previous: datetime | None = None

    def update(self, when: datetime, pair: Sequence[float] | None) -> FactorObservation:
        instant = _instant(when)
        if self.previous is not None and instant <= self.previous:
            raise ValueError("source_order_violation:as_of")
        value = self.factor.compute(pair) if pair is not None else None
        self.previous = instant
        return FactorObservation(when, value, "missing_input" if pair is None else None)


class MeanFactorRank:
    """Average tie-adjusted ranks over the intersection of complete factor rows."""

    def __init__(self, invert: Sequence[str] = (), ties: str = "average",
                 complete_only: bool = True) -> None:
        if ties != "average" or complete_only is not True:
            raise ValueError("only complete rows and average ties are supported")
        if isinstance(invert, (bytes, str)) or len(set(invert)) != len(invert):
            raise ValueError("invert must name distinct factors")
        for name in invert:
            _text(name, "factor")
        self.invert = frozenset(invert)

    def generate(
        self, values: Mapping[str, Mapping[str, float | None]], *, as_of: datetime, source: str,
    ) -> SignalValue:
        if not values or not self.invert.issubset(values):
            raise ValueError("missing factor column")
        pool = tuple(next(iter(values.values())))
        eligible_order(pool)
        complete = set(pool)
        for name, column in values.items():
            _text(name, "factor")
            if set(column) != set(pool):
                raise ValueError("missing product evidence; use None only for known gaps")
            for key, value in column.items():
                if value is None:
                    complete.discard(key)
                elif isinstance(value, bool) or not isinstance(value, (float, int)) or not isfinite(value):
                    raise ValueError("factor values must be finite or explicitly missing")
        totals = dict.fromkeys((asset for asset in pool if asset in complete), 0.0)
        for name, column in values.items():
            pairs = [(x, asset) for asset, x in column.items() if asset in complete and x is not None]
            pairs.sort(reverse=name in self.invert)
            offset = 0
            for _, group in groupby(pairs, key=lambda pair: pair[0]):
                block = list(group)
                rank = offset + (len(block) + 1) / 2
                for _, asset in block:
                    totals[asset] += rank
                offset += len(block)
        scores = {asset: total / len(values) for asset, total in totals.items()}
        return SignalValue(scores, as_of, source, "mean_rank")


class LongShort:
    """Publish disjoint tails in score order, using declared product order for ties."""

    def __init__(self, min_valid: int, per_side: int, factor: str = "score") -> None:
        if (type(per_side) is not int or type(min_valid) is not int or per_side < 1
                or min_valid < 2 * per_side):
            raise ValueError("min_valid must cover two disjoint positive tails")
        _text(factor, "factor")
        self.factor = factor
        self.min_valid = min_valid
        self.per_side = per_side

    def publish(
        self, signal: SignalValue, *, universe: Sequence[str], strategy_id: str,
        as_of: datetime | None = None, granularity: str | None = None,
        identities: Mapping[str, FuturesIdentity] | None = None,
    ) -> StrategySnapshot:
        if identities is not None or granularity not in (None, "product", "asset"):
            raise ValueError("rank logical products before physical mapping")
        if not isinstance(signal, SignalValue) or signal.source != self.factor:
            raise ValueError("required signal is missing or mismatched")
        if as_of is not None and _instant(as_of) != _instant(signal.as_of):
            raise ValueError("signal is not current")
        order = eligible_order(universe)
        if not order.keys() >= signal.values.keys():
            raise ValueError("rank outside the eligible universe")
        ranked = [key for key in order if key in signal.values]
        if len(ranked) < self.min_valid:
            raise ValueError(f"need {self.min_valid} complete products, found {len(ranked)}")
        ranked.sort(key=signal.values.__getitem__, reverse=True)
        selected = ranked[:self.per_side] + ranked[-self.per_side:]
        intents = tuple(
            StrategyIntent(strategy_id, key, rank, 1 if rank <= self.per_side else -1,
                           abs(signal.values[key]), signal.as_of)
            for rank, key in enumerate(selected, 1)
        )
        return StrategySnapshot(strategy_id, signal.as_of, intents)
