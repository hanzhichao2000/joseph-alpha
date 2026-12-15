import tempfile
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
    home = Path.home()
    with tempfile.TemporaryDirectory(prefix="isolation-probe-", dir=home) as directory:
        secret = Path(directory) / "secret"
        secret.write_text("secret")
        paths = [Path(target) for _, target, _ in e.mounts]
        ancestors = {}
        for target in paths:
            if not target.is_relative_to(home):
                continue
            for parent in target.parents:
                if parent.is_relative_to(home) and parent not in paths:
                    ancestors.setdefault(str(parent), set()).add(
                        target.relative_to(parent).parts[0]
                    )
        expected = {key: sorted(value) for key, value in ancestors.items()}
        source = (
            "from pathlib import Path\nimport socket\n"
            f"expected = {expected!r}\n"
            f"home = Path({str(home)!r})\n"
            "assert set(p.name for p in home.iterdir()) <= set(expected.get(str(home), []))\n"
            "for parent, names in expected.items():\n"
            " assert set(p.name for p in Path(parent).iterdir()) <= set(names)\n"
            f"try:\n Path({str(secret)!r}).read_text()\nexcept OSError:\n pass\nelse:\n raise AssertionError('host secret visible')\n"
            "s = socket.socket()\ns.settimeout(0.2)\nassert s.connect_ex(('1.1.1.1', 80)) != 0\ns.close()\n"
            + SOURCE
        )
        table = pa.table(
            {"end": pa.array([datetime(2024, 1, 1)], type=pa.timestamp("us")), "close": [1.0]}
        )
        e.compute(table, KernelSource(source))
        assert e.last_receipt["network"] == "enforced"
        assert e.last_receipt["mounts"][:-1] == e.mounts
