"""Point-in-time cross sections supplied by the calling strategy."""

from collections.abc import Mapping
from math import fsum, isfinite
from statistics import fmean, pstdev


def _finite(value: float) -> float:
    if type(value) not in (float, int) or not isfinite(value):
        raise ValueError("expected a finite numeric input")
    return float(value)


class CompositeFactor:
    """Combine standardized scores on the intersection, preserving source ordering."""

    def __init__(self, weights: Mapping[str, float]) -> None:
        if (
            not isinstance(weights, Mapping)
            or not weights
            or any(not isinstance(k, str) or not k.strip() for k in weights)
        ):
            raise ValueError("expected named factor weights")
        self.weights = {k: _finite(v) for k, v in weights.items()}
        if not all(self.weights.values()):
            raise ValueError("omit zero-weight factors")
        self._norm = fsum(map(abs, self.weights.values()))

    def compute(self, inputs: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
        if not self.weights.keys() <= inputs.keys():
            raise ValueError("missing component factor")
        first = inputs[next(iter(self.weights))]
        symbols = [s for s in first if all(s in inputs[k] for k in self.weights)]
        if len(symbols) < 2:
            raise ValueError("insufficient common cross section")
        result = dict.fromkeys(symbols, 0.0)
        for factor, weight in self.weights.items():
            values = [_finite(inputs[factor][s]) for s in symbols]
            mean, scale = fmean(values), pstdev(values)
            if not scale:
                raise ValueError("constant component over common cross section")
            for symbol, x in zip(symbols, values, strict=True):
                result[symbol] += (weight / self._norm) * ((x - mean) / scale)
        return {s: _finite(v) for s, v in result.items()}
