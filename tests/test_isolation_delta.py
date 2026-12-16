import pytest
from test_isolation_scenarios import IDENTITY, table
from test_isolation_security_fixes import make_executor

from joseph_alpha.errors import AlphaError
from joseph_alpha.isolated import KernelSource


@pytest.mark.parametrize(
    "data,code",
    [
        ({"close": [1.0]}, "source_column_missing:end"),
        ({"end": [1]}, "source_type_mismatch:end"),
        (
            {
                "end": __import__("pyarrow").array(
                    [None], type=__import__("pyarrow").timestamp("us")
                )
            },
            "source_nullability_mismatch:end",
        ),
    ],
)
def test_invalid_input_end_before_spawn(data, code, monkeypatch):
    import pyarrow as pa

    e = make_executor()
    monkeypatch.setattr(
        "joseph_alpha.isolated.subprocess.Popen", lambda *a, **k: pytest.fail("spawned")
    )
    with pytest.raises(AlphaError, match=code):
        e.compute(pa.table(data), KernelSource(""))


@pytest.mark.parametrize(
    "body,code",
    [
        ("return __import__('pyarrow').table({'wrong':[1.,2.,3.]})", "output_schema_mismatch:sma"),
        ("return __import__('pyarrow').table({'sma':[1,2,3]})", "output_type_mismatch:sma"),
    ],
)
def test_invalid_output_host_validation(body, code):
    source = (
        "from joseph_alpha.kernels.sma import SimpleMovingAverageKernel\n"
        "class Candidate(SimpleMovingAverageKernel):\n"
        f" def compute(self, table): {body}\n"
        "kernel = Candidate(2)\n"
    )
    with pytest.raises(AlphaError, match=code):
        make_executor().compute(table(), KernelSource(source), expected_identity=IDENTITY)


def test_output_receipt():
    from test_isolation_scenarios import SOURCE

    e = make_executor(max_output_bytes=1024 * 1024)
    e.compute(table(), KernelSource(SOURCE))
    assert e.last_receipt["max_output_bytes"] == 1024 * 1024
    assert e.last_receipt["output_truncated"] is False
    with pytest.raises(AlphaError, match="kernel_output_limit_exceeded"):
        e.compute(table(), KernelSource("import os\nos.write(1,b'x'*2000000)\n"))
    assert e.last_receipt["output_truncated"] is True


def test_probe_includes_candidate_bind(monkeypatch):
    from test_isolation_scenarios import executor

    import joseph_alpha._isolation_controls as controls
    from joseph_alpha.isolated import IsolationLevel

    calls = []
    monkeypatch.setattr(controls, "_probe", lambda cmd: calls.append(cmd) or False)
    monkeypatch.setattr(controls.shutil, "which", lambda name: "/usr/bin/bwrap")
    with pytest.raises(AlphaError, match="isolation_unavailable:bwrap"):
        executor(IsolationLevel.RESTRICTED)
    assert "/candidate/kernel.py" in calls[0]
    index = calls[0].index("/candidate/kernel.py")
    assert calls[0][index - 2] == "--ro-bind"
