import os
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pytest

from joseph_alpha.errors import AlphaError
from joseph_alpha.isolated import IsolatedExecutor, IsolationLevel, KernelSource, ResourceLimits
from joseph_alpha.reference import ReferenceExecutor

SOURCE = "from joseph_alpha.kernels.sma import SimpleMovingAverageKernel\nkernel = SimpleMovingAverageKernel(2)\n"


def test_restricted_home_and_network():
    try:
        e = IsolatedExecutor(
            ReferenceExecutor(),
            level=IsolationLevel.RESTRICTED,
            limits=ResourceLimits(5, 2**30, 2**20, 64),
            timeout_s=4,
        )
    except AlphaError as exc:
        if exc.code == "isolation_unavailable:bwrap":
            pytest.skip("bubblewrap unavailable")
        raise
    secret = Path.home() / f".isolation-probe-{os.getpid()}"
    secret.write_text("secret")
    try:
        source = (
            f"import os, socket\nassert not os.path.exists({str(secret)!r})\ns = socket.socket()\ns.settimeout(0.2)\nassert s.connect_ex(('1.1.1.1', 80)) != 0\ns.close()\n"
            + SOURCE
        )
        table = pa.table(
            {"end": pa.array([datetime(2024, 1, 1)], type=pa.timestamp("us")), "close": [1.0]}
        )
        e.compute(table, KernelSource(source))
        assert e.last_receipt["network"] == "enforced"
    finally:
        secret.unlink()
