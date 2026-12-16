from dataclasses import replace

import numpy as np
import pytest
from test_isolation_scenarios import IDENTITY, SOURCE, executor, table

from joseph_alpha.errors import AlphaError
from joseph_alpha.isolated import KernelSource
from joseph_alpha.kernels.sma import SimpleMovingAverageKernel


def test_prefix_including_nan_positions():
    e = executor()
    full = e.compute(table(), KernelSource(SOURCE))
    prefix = e.compute(table().slice(0, 2), KernelSource(SOURCE))
    for name in full.column_names:
        full_array = full[name].combine_chunks().slice(0, 2)
        prefix_array = prefix[name].combine_chunks()
        assert (
            full_array.buffers()[1].to_pybytes()[: len(prefix_array.buffers()[1])]
            == prefix_array.buffers()[1].to_pybytes()
        )
        left = full[name].to_numpy()[:2]
        right = prefix[name].to_numpy()
        if name == "end":
            assert np.array_equal(left, right)
        else:
            assert np.isnan(left).any()
            assert np.array_equal(left, right, equal_nan=True)


def test_manifest_declaration_nan_and_mismatch():
    e = executor()
    output = SimpleMovingAverageKernel(2).capability.outputs[0]
    e.compute(
        table(),
        KernelSource(SOURCE),
        expected_identity=IDENTITY,
        expected_outputs=[replace(output, default=float("nan"))],
    )
    assert e.last_receipt["declaration_source"] == "manifest"
    with pytest.raises(AlphaError, match="output_schema_mismatch:sma"):
        e.compute(
            table(),
            KernelSource(SOURCE),
            expected_identity=IDENTITY,
            expected_outputs=[replace(output, default=42.0)],
        )
    e.compute(table(), KernelSource(SOURCE))
    assert e.last_receipt["declaration_source"] == "child"
    assert e.last_receipt["claimed_outputs"]


def test_malformed_child_protocol():
    source = "import os\nos.write(2, b'garbage')\nos.write(1, b'bad ipc')\nos._exit(0)\n"
    with pytest.raises(AlphaError, match="kernel_protocol_error"):
        executor().compute(table(), KernelSource(source))


def test_child_exits_without_status():
    with pytest.raises(AlphaError, match="kernel_failed"):
        executor().compute(table(), KernelSource("import os\nos._exit(17)\n"))
