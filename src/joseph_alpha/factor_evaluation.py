"""State-isolated bounded evaluation of registered price factors."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from math import isfinite

from .signals import _time


@dataclass(frozen=True)
class FactorObservation:
    as_of: datetime
    value: float | None
    reason: str | None


class _FactorStream:
    def __init__(self, factor: "_WindowEvaluation") -> None:
        self.factor = factor
        self.history: list[float] = []
        self.previous: datetime | None = None

    def update(self, when: datetime, close: float | None) -> FactorObservation:
        _time(when)
        if self.previous is not None and when <= self.previous:
            raise ValueError("source_order_violation:as_of")
        if close is not None and (isinstance(close, bool) or not isinstance(close, (int, float))
                                  or not isfinite(close) or close <= 0):
            raise ValueError("close must be positive and finite")
        self.previous = when
        if close is None:
            self.history.clear()
            return FactorObservation(when, None, "missing_input")
        self.history.append(close)
        self.history = self.history[-(self.factor.lookback + 1):]
        if len(self.history) < self.factor.lookback + 1:
            return FactorObservation(when, None, "warmup")
        return FactorObservation(when, self.factor.compute(self.history), None)


class _WindowEvaluation:
    """Recompute bounded windows; each stream owns its history."""

    lookback: int

    def compute(self, closes: Sequence[float]) -> float:
        raise NotImplementedError

    def stream(self) -> _FactorStream:
        return _FactorStream(self)

    def incremental(self, observations: Sequence[tuple[datetime, float | None]]) -> list[FactorObservation]:
        stream = self.stream()
        return [stream.update(when, close) for when, close in observations]

    def batch(self, observations: Sequence[tuple[datetime, float | None]]) -> list[FactorObservation]:
        return self.incremental(observations)
