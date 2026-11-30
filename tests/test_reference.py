from datetime import datetime, timedelta

import pyarrow as pa
import pytest

from joseph_alpha.kernel import Capability, ColumnSpec, ContextWindow, FactorOutputSpec
from joseph_alpha.reference import AlphaError, Backend, ReferenceExecutor


def bars(values=(1.0, 2.0, 3.0)):
    return pa.table(
        {
            "end": pa.array(
                [datetime(2024, 1, 1) + timedelta(days=i) for i in range(len(values))],
                type=pa.timestamp("us"),
            ),
            "close": pa.array(values, type=pa.float64()),
        }
    )


class TestKernel:
    __test__ = False

    def __init__(self, mode, output=None):
        self.capability = Capability(
            "ema",
            "1",
            "python",
            (),
            (ColumnSpec("close", "double", False),),
            (FactorOutputSpec("value", "double", True, 9.0),),
            mode,
            ContextWindow(0) if mode == "bounded" else None,
        )
        self.output = output
        self.calls = 0

    def compute(self, table):
        self.calls += 1
        if self.output is not None:
            return self.output
        state = 0.0
        values = []
        for value in table["close"].to_pylist():
            state = (state + value) / 2
            values.append(state)
        return pa.table({"value": pa.array(values, type=pa.float64())})


@pytest.fixture(params=["bounded", "incremental_state"])
def kernel(request):
    return TestKernel(request.param)


def test_identity_optional_matching_and_same_identity(kernel):
    executor = ReferenceExecutor()
    assert isinstance(executor, Backend)
    identity = ("ema", "1", "python")
    assert executor.compute(bars(), kernel)["value"].to_pylist() == [0.5, 1.25, 2.125]
    assert executor.compute(bars(), kernel, expected_identity=identity).num_rows == 3
    assert (
        executor.compute(
            bars(), TestKernel(kernel.capability.context_mode), expected_identity=identity
        ).num_rows
        == 3
    )


@pytest.mark.parametrize(
    ("table", "identity", "code"),
    [
        (bars(), ("wrong", "1", "python"), "kernel_identity_mismatch"),
        (pa.table({"end": bars()["end"]}), None, "source_column_missing:close"),
        (pa.table({"close": bars()["close"]}), None, "source_column_missing:end"),
        (bars().set_column(1, "close", pa.array([1, 2, 3])), None, "source_type_mismatch:close"),
        (bars().set_column(0, "end", pa.array([1, 2, 3])), None, "source_type_mismatch:end"),
        (bars((1.0, None, 3.0)), None, "source_nullability_mismatch:close"),
        (
            bars().set_column(
                0,
                "end",
                pa.array(
                    [None, datetime(2024, 1, 2), datetime(2024, 1, 3)], type=pa.timestamp("us")
                ),
            ),
            None,
            "source_nullability_mismatch:end",
        ),
    ],
)
def test_source_errors_before_kernel(kernel, table, identity, code):
    with pytest.raises(AlphaError) as exc:
        ReferenceExecutor().compute(table, kernel, expected_identity=identity)
    assert exc.value.code == code
    assert kernel.calls == 0


@pytest.mark.parametrize(
    ("output", "code"),
    [
        (pa.table({"other": [1.0, 2.0, 3.0]}), "output_schema_mismatch:ema"),
        (pa.table({"value": [1.0]}), "output_row_count_mismatch:ema"),
        (pa.table({"value": [1, 2, 3]}), "output_type_mismatch:value"),
    ],
)
def test_output_errors(kernel, output, code):
    kernel.output = output
    with pytest.raises(AlphaError) as exc:
        ReferenceExecutor().compute(bars(), kernel)
    assert exc.value.code == code


def test_nonnullable_output_rejects_null(kernel):
    from dataclasses import replace

    kernel.capability = replace(
        kernel.capability, outputs=(FactorOutputSpec("value", "double", False, 0),)
    )
    kernel.output = pa.table({"value": pa.array([1.0, None, 3.0])})
    with pytest.raises(AlphaError) as exc:
        ReferenceExecutor().compute(bars(), kernel)
    assert exc.value.code == "output_nullability_mismatch:value"


def test_fill_nan_and_combine_chunks(kernel):
    import math

    kernel.output = pa.table(
        {"value": pa.chunked_array([[None, float("nan")], [3.0]], type=pa.float64())}
    )
    source = bars()
    result = ReferenceExecutor().compute(source, kernel)
    assert result.column_names == ["end", "value"]
    assert result["end"].equals(source["end"])
    assert all(column.num_chunks == 1 for column in result.columns)
    values = result["value"].to_pylist()
    assert values[0] == 9.0 and math.isnan(values[1]) and values[2] == 3.0


def test_stateful_calls_are_independent_and_repeat_byte_identical():
    kernel = TestKernel("incremental_state")
    executor = ReferenceExecutor()
    first = executor.compute(bars(), kernel)
    second = executor.compute(bars((4.0, 8.0)), kernel)
    again = executor.compute(bars(), kernel)
    assert second["value"].to_pylist() == [2.0, 5.0]

    def serialize(table):
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        return sink.getvalue().to_pybytes()

    assert serialize(first) == serialize(again)


def test_order_is_optional_and_strict_rejects_duplicates_before_compute(kernel):
    source = bars().set_column(
        0, "end", pa.array([datetime(2024, 1, 1)] * 3, type=pa.timestamp("us"))
    )
    assert ReferenceExecutor().compute(source, kernel).num_rows == 3
    kernel.calls = 0
    with pytest.raises(AlphaError) as exc:
        ReferenceExecutor(strict_order=True).compute(source, kernel)
    assert exc.value.code == "source_order_violation:end"
    assert kernel.calls == 0


def test_empty_output_has_one_chunk(kernel):
    result = ReferenceExecutor().compute(bars(()), kernel)
    assert all(column.num_chunks == 1 for column in result.columns)


def test_multiple_outputs_require_declared_order(kernel):
    from dataclasses import replace

    kernel.capability = replace(
        kernel.capability,
        outputs=(
            FactorOutputSpec("first", "double", False, 0),
            FactorOutputSpec("second", "double", False, 0),
        ),
    )
    kernel.output = pa.table({"second": [1.0] * 3, "first": [2.0] * 3})
    with pytest.raises(AlphaError) as exc:
        ReferenceExecutor().compute(bars(), kernel)
    assert exc.value.code == "output_schema_mismatch:ema"
    kernel.output = pa.table({"first": [2.0] * 3, "second": [1.0] * 3})
    result = ReferenceExecutor().compute(bars(), kernel)
    assert result.column_names == ["end", "first", "second"]
    assert result["first"].to_pylist() == [2.0, 2.0, 2.0]
