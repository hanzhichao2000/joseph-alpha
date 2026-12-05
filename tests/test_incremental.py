from datetime import datetime

import numpy as np
import pyarrow as pa
import pytest
from test_reference import TestKernel, bars

from joseph_alpha import SimpleMovingAverageKernel
from joseph_alpha.reference import AlphaError, ReferenceExecutor


@pytest.mark.parametrize("kernel", [TestKernel("incremental_state"), SimpleMovingAverageKernel(3)])
def test_incremental_matches_one_pass_at_every_bar(kernel):
    source = bars((1.0, 2.0, 3.0, 5.0, 8.0))
    executor = ReferenceExecutor()
    expected = executor.compute(source, kernel)
    actual = executor.incremental(source, kernel)
    assert actual["end"].equals(expected["end"])
    np.testing.assert_equal(actual.column(1).to_pylist(), expected.column(1).to_pylist())


def test_incremental_validates_every_window_output():
    kernel = TestKernel("incremental_state", pa.table({"wrong": [1.0]}))
    with pytest.raises(AlphaError, match="output_schema_mismatch"):
        ReferenceExecutor().incremental(bars(), kernel)


def test_incremental_strict_order_checks_across_bounded_windows():
    source = bars().set_column(
        0, "end", pa.array([datetime(2024, 1, 1)] * 3, type=pa.timestamp("us"))
    )
    with pytest.raises(AlphaError, match="source_order_violation"):
        ReferenceExecutor(strict_order=True).incremental(source, TestKernel("bounded"))
