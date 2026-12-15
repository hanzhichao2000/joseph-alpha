import pytest
from test_isolation_scenarios import IDENTITY, table

from joseph_alpha.errors import AlphaError
from joseph_alpha.isolated import IsolatedExecutor, IsolationLevel, KernelSource, ResourceLimits


def make_executor(**kwargs):
    return IsolatedExecutor(
        level=IsolationLevel.PROCESS,
        limits=ResourceLimits(5, 2**30, 2**20, 64),
        timeout_s=2,
        **kwargs,
    )


@pytest.mark.parametrize(
    "key",
    [
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONSTARTUP",
        "PYTHONINSPECT",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
        "LD_OTHER",
    ],
)
def test_dangerous_environment_rejected(key):
    with pytest.raises(ValueError):
        make_executor(env_allowlist=(key,))


@pytest.mark.parametrize("fd", [1, 2])
def test_output_limit(fd):
    source = f"import os\nfor _ in range(200): os.write({fd}, b'x' * 1048576)\n"
    with pytest.raises(AlphaError, match="kernel_output_limit_exceeded:sma"):
        make_executor(max_output_bytes=1024 * 1024).compute(
            table(), KernelSource(source), expected_identity=IDENTITY
        )


def test_forged_child_code():
    from joseph_alpha.errors import KernelFailure

    source = 'import os\nos.write(2, b\'{"status":"error","code":"isolation_unavailable:bwrap"}\')\nos._exit(1)\n'
    with pytest.raises(KernelFailure) as caught:
        make_executor().compute(table(), KernelSource(source))
    assert caught.value.code == "kernel_failed"
    assert caught.value.child_code == "isolation_unavailable:bwrap"


def test_detached_pipe_timeout():
    import time

    source = "import os, time\nif os.fork() == 0:\n os.setsid()\n time.sleep(5)\n os._exit(0)\ntime.sleep(10)\n"
    started = time.monotonic()
    with pytest.raises(AlphaError, match="kernel_timeout:sma"):
        make_executor().compute(table(), KernelSource(source), expected_identity=IDENTITY)
    assert time.monotonic() - started < 4


def forged_source(body):
    return (
        "import os, json, pyarrow as pa\n"
        "from dataclasses import asdict\n"
        "from joseph_alpha.kernels.sma import SimpleMovingAverageKernel\n"
        "cap = asdict(SimpleMovingAverageKernel(2).capability)\n" + body
    )


def test_valid_status_truncated_ipc():
    from joseph_alpha.errors import KernelFailure

    source = forged_source(
        "os.write(2, json.dumps({'status':'ok','capability':cap}).encode())\nos.write(1,b'bad')\nos._exit(0)\n"
    )
    with pytest.raises(KernelFailure, match="kernel_protocol_error"):
        make_executor().compute(table(), KernelSource(source))


def test_malformed_capability_types():
    from joseph_alpha.errors import KernelFailure

    source = forged_source(
        "cap['outputs'][0]['nullable'] = 'yes'\ns = pa.BufferOutputStream()\nwith pa.ipc.new_stream(s, pa.schema([])): pass\nos.write(1, s.getvalue().to_pybytes())\nos.write(2, json.dumps({'status':'ok','capability':cap}).encode())\nos._exit(0)\n"
    )
    with pytest.raises(KernelFailure, match="kernel_protocol_error"):
        make_executor().compute(table(), KernelSource(source))


def test_numeric_only_forgery_rejected():
    from joseph_alpha.errors import KernelFailure

    source = forged_source(
        "t=pa.table({'sma':[1.,2.,3.]})\ns=pa.BufferOutputStream()\nwith pa.ipc.new_stream(s,t.schema) as w: w.write_table(t)\nos.write(1,s.getvalue().to_pybytes())\nos.write(2,json.dumps({'status':'ok','capability':cap}).encode())\nos._exit(0)\n"
    )
    with pytest.raises(KernelFailure, match="kernel_protocol_error"):
        make_executor().compute(table(), KernelSource(source))


def test_identity_mismatch_prevents_compute(tmp_path):
    marker = tmp_path / "executed"
    source = (
        "from joseph_alpha.kernels.sma import SimpleMovingAverageKernel\n"
        "class Candidate(SimpleMovingAverageKernel):\n"
        f" def compute(self, table):\n  open({str(marker)!r}, 'w').write('called')\n"
        "kernel = Candidate(2)\n"
    )
    with pytest.raises(AlphaError, match="kernel_identity_mismatch"):
        make_executor().compute(
            table(), KernelSource(source), expected_identity=("wrong", "1", "x")
        )
    assert not marker.exists()


def test_restricted_filesystem_has_no_arrow_inputs():
    from test_isolation_scenarios import SOURCE, executor

    try:
        e = executor(IsolationLevel.RESTRICTED)
    except AlphaError as exc:
        if exc.code == "isolation_unavailable:bwrap":
            pytest.skip("bubblewrap unavailable")
        raise
    source = (
        "import os\n"
        "for base in ('/candidate', '/tmp'):\n"
        " for root, dirs, files in os.walk(base):\n"
        "  assert not any(f.endswith(('.arrow', '.feather')) for f in files)\n" + SOURCE
    )
    e.compute(table(), KernelSource(source), expected_identity=IDENTITY)


def test_restricted_descendant_disappears():
    import subprocess
    import time
    import uuid

    from test_isolation_scenarios import executor

    try:
        e = executor(IsolationLevel.RESTRICTED)
    except AlphaError as exc:
        if exc.code == "isolation_unavailable:bwrap":
            pytest.skip("bubblewrap unavailable")
        raise
    marker = "isolated-child-" + uuid.uuid4().hex
    source = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)', {marker!r}], start_new_session=True)\n"
        "time.sleep(20)\n"
    )
    with pytest.raises(AlphaError, match="kernel_timeout"):
        e.compute(table(), KernelSource(source), expected_identity=IDENTITY)
    for _ in range(20):
        processes = subprocess.run(
            ["ps", "-eo", "args="], capture_output=True, text=True, check=True
        ).stdout
        if marker not in processes:
            break
        time.sleep(0.1)
    assert marker not in processes
