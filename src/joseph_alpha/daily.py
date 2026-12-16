"""Daily factor windows, ordered from the raw observation to the outer calculation."""

import math
from collections.abc import Sequence
from itertools import pairwise

import pyarrow as pa  # type: ignore[import-untyped]

from joseph_alpha.kernel import Capability
from joseph_alpha.kernels.sma import SimpleMovingAverageKernel


def bounded_demand(capability: Capability) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Return source fields and the input width for a bounded kernel's latest output."""
    if capability.context_mode != "bounded" or capability.context_window is None:
        raise ValueError("daily history requires a bounded capability")
    return tuple(c.name for c in capability.source_columns), (capability.context_window.bars + 1,)


def mean_return_demand(window: int) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Each simple return consumes two consecutive closes before the moving average."""
    fields, widths = bounded_demand(SimpleMovingAverageKernel(window).capability)
    return fields, (2, *widths)


def mean_return(closes: Sequence[float], window: int) -> float:
    """Compute one mean of daily simple returns from an admitted chronological slice."""
    kernel = SimpleMovingAverageKernel(window)
    if len(closes) != window + 1:
        raise ValueError(f"expected exactly {window + 1} closes")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        for value in closes
    ):
        raise ValueError("expected positive finite closes")
    returns = [current / previous - 1.0 for previous, current in pairwise(closes)]
    if not all(map(math.isfinite, returns)):
        raise ValueError("expected finite returns")
    result = float(kernel.compute(pa.table({"close": returns}))["sma"][-1].as_py())
    if not math.isfinite(result):
        raise ValueError("expected a finite mean return")
    return result
