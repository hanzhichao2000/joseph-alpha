import sys
from pathlib import Path

import pyarrow as pa
import pytest
from test_isolation_scenarios import IDENTITY, SOURCE, executor, table

from joseph_alpha.errors import AlphaError
from joseph_alpha.isolated import IsolationLevel, KernelSource
from joseph_alpha.kernels.sma import SimpleMovingAverageKernel
from joseph_alpha.loader import load_kernel
from joseph_alpha.reference import ReferenceExecutor

SMA_PATH = Path(__file__).resolve().parents[1] / "src/joseph_alpha/kernels/sma.py"


def serialize(value):
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, value.schema) as writer:
        writer.write_table(value)
    return sink.getvalue().to_pybytes()


def isolated(level):
    try:
        return executor(level)
    except AlphaError as exc:
        if level == IsolationLevel.RESTRICTED and exc.code == "isolation_unavailable:bwrap":
            pytest.skip("bubblewrap unavailable")
        raise


@pytest.mark.parametrize("as_path", [False, True])
def test_complete_sma_source_loads(as_path, tmp_path):
    text = SMA_PATH.read_text(encoding="utf-8")
    path = tmp_path / "sma.py"
    path.write_text(text, encoding="utf-8")
    loaded = load_kernel(path if as_path else text, params={"window": 2})
    expected = SimpleMovingAverageKernel(2)
    assert loaded.capability.fingerprint == expected.capability.fingerprint
    assert serialize(ReferenceExecutor().compute(table(), loaded)) == serialize(
        ReferenceExecutor().compute(table(), expected)
    )


@pytest.mark.parametrize("level", [IsolationLevel.PROCESS, IsolationLevel.RESTRICTED])
def test_complete_sma_source_isolated_parity(level):
    text = SMA_PATH.read_text(encoding="utf-8")
    actual = isolated(level).compute(
        table(), KernelSource(text, params={"window": 2}), expected_identity=IDENTITY
    )
    expected = ReferenceExecutor().compute(table(), SimpleMovingAverageKernel(2))
    assert serialize(actual) == serialize(expected)


@pytest.mark.parametrize("level", [IsolationLevel.PROCESS, IsolationLevel.RESTRICTED])
def test_empty_table_executor_parity(level):
    empty = table().slice(0, 0)
    expected = ReferenceExecutor().compute(empty, SimpleMovingAverageKernel(2))
    actual = isolated(level).compute(empty, KernelSource(SOURCE), expected_identity=IDENTITY)
    assert actual.num_rows == 0
    assert actual.schema == expected.schema
    assert serialize(actual) == serialize(expected)


def test_candidate_module_removed_after_success_and_failure():
    before = set(sys.modules)
    text = SMA_PATH.read_text(encoding="utf-8")
    load_kernel(text, params={"window": 2})
    with pytest.raises(RuntimeError, match="candidate failed"):
        load_kernel("raise RuntimeError('candidate failed')")
    assert not {name for name in set(sys.modules) - before if name.startswith("_candidate_kernel_")}


def test_future_annotations_dataclass_source_loads():
    text = "from __future__ import annotations\n" + SMA_PATH.read_text(encoding="utf-8")
    loaded = load_kernel(text, params={"window": 2})
    assert loaded.capability.fingerprint == SimpleMovingAverageKernel(2).capability.fingerprint
