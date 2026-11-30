import os
import subprocess
import sys
from pathlib import Path

import pyarrow as pa


def test_incremental_state_is_byte_identical_across_processes():
    script = """
from datetime import datetime, timedelta
import sys
import pyarrow as pa
from joseph_alpha.kernel import Capability, ColumnSpec, FactorOutputSpec
from joseph_alpha.reference import ReferenceExecutor

class StatefulToy:
    capability = Capability(
        "ema", "1", "python", (), (ColumnSpec("close", "double", False),),
        (FactorOutputSpec("value", "double", False, 0.0),), "incremental_state", None,
    )

    def compute(self, table):
        state = 0.0
        values = []
        for value in table["close"].to_pylist():
            state = (state + value) / 2
            values.append(state)
        return pa.table({"value": pa.array(values, type=pa.float64())})

source = pa.table({
    "end": pa.array([datetime(2024, 1, 1) + timedelta(days=i) for i in range(3)],
                    type=pa.timestamp("us")),
    "close": pa.array([1.0, 2.0, 3.0], type=pa.float64()),
})
result = ReferenceExecutor().compute(source, StatefulToy())
sink = pa.BufferOutputStream()
with pa.ipc.new_stream(sink, result.schema) as writer:
    writer.write_table(result)
sys.stdout.buffer.write(sink.getvalue().to_pybytes())
"""
    env = os.environ.copy()
    src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (src, env.get("PYTHONPATH"))))
    outputs = []
    for seed in ("1", "2"):
        env["PYTHONHASHSEED"] = seed
        outputs.append(subprocess.check_output([sys.executable, "-c", script], env=env))

    assert outputs[0] == outputs[1]
    result = pa.ipc.open_stream(outputs[0]).read_all()
    assert result.column_names == ["end", "value"]
    assert result["value"].to_pylist() == [0.5, 1.25, 2.125]
