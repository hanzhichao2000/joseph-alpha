"""Test-only Arrow adapter; production registered factors stay independent of kernels."""

from datetime import UTC, datetime, timedelta
from math import isnan, sqrt

import pyarrow as pa
import pytest

from joseph_alpha.components import FACTORS
from joseph_alpha.kernel import Capability, ColumnSpec, ContextWindow, FactorOutputSpec
from joseph_alpha.reference import AlphaError, ReferenceExecutor


class WindowAdapter:
    def __init__(self, factor):
        self.factor = factor
        self.capability = Capability(
            factor_id="adapter", algorithm_version="1", kernel_id="test",
            parameters=(), source_columns=(ColumnSpec("close", "double", True),),
            outputs=(FactorOutputSpec("value", "double", False, float("nan")),
                     FactorOutputSpec("status", "int64", False, 0)),
            context_mode="bounded", context_window=ContextWindow(factor.lookback),
        )

    def compute(self, table):
        closes = table["close"].to_pylist()
        values, statuses = [], []
        for i, close in enumerate(closes):
            window = closes[max(0, i - self.factor.lookback):i + 1]
            if close is None:
                values.append(float("nan"))
                statuses.append(2)
            elif len(window) <= self.factor.lookback or None in window:
                values.append(float("nan"))
                statuses.append(1)
            else:
                values.append(self.factor.compute(window))
                statuses.append(0)
        return pa.table({"value": pa.array(values, type=pa.float64()),
                         "status": pa.array(statuses, type=pa.int64())})


@pytest.mark.parametrize("name, expected", [("Momentum", .1), ("Volatility", sqrt(.005))])
def test_reference_executor_against_registered_batch_and_stream(name, expected):
    factor = FACTORS[name](lookback=2)
    start = datetime(2024, 1, 1, tzinfo=UTC)
    times = [start + timedelta(days=i) for i in range(8)]
    closes = [100., 110., 110., None, 100., 110., 110., 120.]
    table = pa.table({"end": pa.array(times, type=pa.timestamp("us", tz="UTC")),
                      "close": pa.array(closes, type=pa.float64())})
    executor, kernel = ReferenceExecutor(strict_order=True), WindowAdapter(factor)
    batch = factor.batch(list(zip(times, closes, strict=True)))
    stream = factor.stream()
    events = [stream.update(t, c) for t, c in zip(times, closes, strict=True)]
    one_pass = executor.compute(table, kernel)
    incremental = executor.incremental(table, kernel)
    assert one_pass["end"].equals(incremental["end"])
    assert one_pass["status"].equals(incremental["status"])
    for first, second in zip(one_pass["value"].to_pylist(),
                             incremental["value"].to_pylist(), strict=True):
        assert (isnan(first) and isnan(second)) or first == second
    assert one_pass["end"].to_pylist() == times
    assert batch == events
    assert batch[2].value == pytest.approx(expected, abs=1e-15)
    reasons = {0: None, 1: "warmup", 2: "missing_input"}
    for i, observation in enumerate(batch):
        assert observation.as_of == times[i]
        assert observation.reason == reasons[one_pass["status"][i].as_py()]
        value = one_pass["value"][i].as_py()
        if observation.value is None:
            assert isnan(value)
        else:
            assert value == observation.value
    for i in range(len(times)):
        prefix = executor.compute(table.slice(0, i + 1), kernel)
        assert prefix["status"][-1].as_py() == one_pass["status"][i].as_py()
        actual, expected_value = prefix["value"][-1].as_py(), one_pass["value"][i].as_py()
        assert (isnan(actual) and isnan(expected_value)) or actual == expected_value
    shuffled = table.take(pa.array([1, 0], type=pa.int64()))
    with pytest.raises(AlphaError, match="source_order_violation"):
        executor.incremental(shuffled, kernel)
