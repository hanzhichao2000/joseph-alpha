from datetime import datetime

import pyarrow as pa
import pytest

from joseph_alpha.errors import AlphaError
from joseph_alpha.kernels.sma import SimpleMovingAverageKernel
from joseph_alpha.loader import load_kernel

SOURCE = "from joseph_alpha.kernels.sma import SimpleMovingAverageKernel\nkernel = SimpleMovingAverageKernel(2)\n"


def test_identity_mismatch_refuses_before_compute():
    with pytest.raises(AlphaError, match="kernel_identity_mismatch"):
        load_kernel(SOURCE, expected_identity=("bad", "1", "x"))


def test_matching_identity_loads():
    kernel = load_kernel(SOURCE, expected_identity=("sma", "1", "simple_moving_average"))
    assert kernel.capability.fingerprint == SimpleMovingAverageKernel(2).capability.fingerprint


def test_trusted_kernel_parity():
    from joseph_alpha.isolated import IsolatedExecutor, IsolationLevel, KernelSource, ResourceLimits
    from joseph_alpha.reference import ReferenceExecutor

    table = pa.table(
        {
            "end": pa.array([datetime(2024, 1, i) for i in (1, 2, 3)], type=pa.timestamp("us")),
            "close": [1.0, 2.0, 3.0],
        }
    )
    executor = IsolatedExecutor(
        ReferenceExecutor(),
        level=IsolationLevel.PROCESS,
        limits=ResourceLimits(5, 2**30, 2**20, 64),
        timeout_s=2,
    )
    actual = executor.compute(table, KernelSource(SOURCE))
    expected = ReferenceExecutor().compute(table, SimpleMovingAverageKernel(2))

    def serialize(value):
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, value.schema) as writer:
            writer.write_table(value)
        return sink.getvalue().to_pybytes()

    assert serialize(actual) == serialize(expected)
