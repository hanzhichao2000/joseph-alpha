import math
from datetime import datetime

import pyarrow as pa

from joseph_alpha.isolated import IsolatedExecutor, IsolationLevel, KernelSource, ResourceLimits
from joseph_alpha.loader import load_kernel

IDENTITY = ("sma", "1", "simple_moving_average")
KERNEL = "from joseph_alpha.kernels.sma import SimpleMovingAverageKernel\nkernel = SimpleMovingAverageKernel(2)\n"
RUNTIME_SOURCE = (
    'class AnnotationProbe:\n field: int\n assert __annotations__["field"] is int\n' + KERNEL
)
FUTURE_SOURCE = (
    'from __future__ import annotations\nclass AnnotationProbe:\n field: int\n assert __annotations__["field"] == "int"\n'
    + KERNEL
)


def test_loader_runtime_annotations():
    assert load_kernel(RUNTIME_SOURCE, expected_identity=IDENTITY).capability.factor_id == "sma"


def test_loader_explicit_future_annotations():
    assert load_kernel(FUTURE_SOURCE, expected_identity=IDENTITY).capability.factor_id == "sma"


def test_process_runtime_annotations():
    executor = IsolatedExecutor(
        level=IsolationLevel.PROCESS,
        limits=ResourceLimits(5, 2**30, 2**20, 64),
        timeout_s=2,
    )
    table = pa.table(
        {
            "end": pa.array([datetime(2024, 1, i) for i in (1, 2, 3)], type=pa.timestamp("us")),
            "close": [1.0, 2.0, 3.0],
        }
    )
    result = executor.compute(table, KernelSource(RUNTIME_SOURCE), expected_identity=IDENTITY)
    values = result.to_pydict()["sma"]
    assert math.isnan(values[0])
    assert values[1:] == [1.5, 2.5]
