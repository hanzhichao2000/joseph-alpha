from datetime import datetime

import pyarrow as pa
import pytest

from joseph_alpha.errors import AlphaError
from joseph_alpha.isolated import IsolatedExecutor, IsolationLevel, KernelSource, ResourceLimits
from joseph_alpha.reference import ReferenceExecutor

SOURCE = "from joseph_alpha.kernels.sma import SimpleMovingAverageKernel\nkernel = SimpleMovingAverageKernel(2)\n"
IDENTITY = ("sma", "1", "simple_moving_average")


def executor(level=IsolationLevel.PROCESS, **kwargs):
    return IsolatedExecutor(
        ReferenceExecutor(),
        level=level,
        limits=ResourceLimits(5, 2**30, 2**20, 64),
        timeout_s=2,
        **kwargs,
    )


def table():
    return pa.table(
        {
            "end": pa.array([datetime(2024, 1, i) for i in (1, 2, 3)], type=pa.timestamp("us")),
            "close": [1.0, 2.0, 3.0],
        }
    )


def test_process_receipt_and_prefix():
    e = executor()
    full = e.compute(table(), KernelSource(SOURCE), expected_identity=IDENTITY)
    prefix = e.compute(table().slice(0, 2), KernelSource(SOURCE), expected_identity=IDENTITY)
    assert full.slice(0, 2).to_pydict()["sma"][1] == prefix.to_pydict()["sma"][1]
    assert e.last_receipt["filesystem"] == "none"
    assert e.last_receipt["user"] == "same_uid"
    assert not e.last_receipt["source_readonly"]


def test_restricted_receipt():
    try:
        e = executor(IsolationLevel.RESTRICTED)
    except AlphaError as exc:
        if exc.code == "isolation_unavailable:bwrap":
            pytest.skip("bubblewrap unavailable")
        raise
    e.compute(table(), KernelSource(SOURCE), expected_identity=IDENTITY)
    assert e.last_receipt["filesystem"] == "restricted"
    assert e.last_receipt["network"] == "enforced"
    assert e.last_receipt["user"] == "namespace"


def test_required_restricted_unavailable(monkeypatch):
    monkeypatch.setattr("joseph_alpha._isolation_controls._probe", lambda _: False)
    with pytest.raises(AlphaError, match="isolation_unavailable:bwrap"):
        executor(IsolationLevel.RESTRICTED)


def test_required_network_unavailable(monkeypatch):
    monkeypatch.setattr("joseph_alpha._isolation_controls._probe", lambda _: False)
    with pytest.raises(AlphaError, match="isolation_unavailable:network"):
        executor(require_network=True)


@pytest.mark.parametrize("level", [IsolationLevel.PROCESS, IsolationLevel.RESTRICTED])
def test_secret_environment_invisible(monkeypatch, level):
    monkeypatch.setenv("PLANTED_SECRET_468", "private")
    source = "import os\nassert 'PLANTED_SECRET_468' not in os.environ\n" + SOURCE
    try:
        e = executor(level)
    except AlphaError as exc:
        if level == IsolationLevel.RESTRICTED and exc.code == "isolation_unavailable:bwrap":
            pytest.skip("bubblewrap unavailable")
        raise
    e.compute(table(), KernelSource(source), expected_identity=IDENTITY)


def test_timeout():
    source = "from joseph_alpha.kernels.sma import SimpleMovingAverageKernel\nclass Candidate(SimpleMovingAverageKernel):\n def compute(self, table):\n  __import__('time').sleep(10)\nkernel = Candidate(2)\n"
    e = executor()
    with pytest.raises(AlphaError, match="kernel_timeout:sma"):
        e.compute(table(), KernelSource(source), expected_identity=IDENTITY)


def test_wrong_row_count():
    source = "from joseph_alpha.kernels.sma import SimpleMovingAverageKernel\nclass Candidate(SimpleMovingAverageKernel):\n def compute(self, table):\n  return __import__('pyarrow').table({'sma': [1.0]})\nkernel = Candidate(2)\n"
    with pytest.raises(AlphaError, match="output_row_count_mismatch:sma"):
        executor().compute(table(), KernelSource(source), expected_identity=IDENTITY)


def test_input_not_a_path():
    source = (
        "import os, sys\nassert not any(x.endswith(('.arrow', '.feather')) for x in list(os.environ.values()) + sys.argv)\n"
        + SOURCE
    )
    executor().compute(table(), KernelSource(source), expected_identity=IDENTITY)


def test_restricted_source_is_readonly():
    try:
        e = executor(IsolationLevel.RESTRICTED)
    except AlphaError as exc:
        if exc.code == "isolation_unavailable:bwrap":
            pytest.skip("bubblewrap unavailable")
        raise
    with pytest.raises(AlphaError, match="kernel_execution_failed"):
        e.compute(
            table(), KernelSource("open(__file__, 'w')\n" + SOURCE), expected_identity=IDENTITY
        )
