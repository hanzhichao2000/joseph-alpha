import math
from dataclasses import FrozenInstanceError

import pyarrow as pa
import pytest

from joseph_alpha import AlphaError as PublicAlphaError
from joseph_alpha.kernel import (
    Capability,
    ColumnSpec,
    ContextWindow,
    FactorOutputSpec,
    FactorParameter,
    Kernel,
)

DEFAULT_WINDOW = ContextWindow(2)


def capability(mode="bounded", window=DEFAULT_WINDOW, parameters=()):
    return Capability(
        factor_id="factor",
        algorithm_version="1",
        kernel_id="kernel",
        parameters=parameters,
        source_columns=(ColumnSpec("close", "float64", False),),
        outputs=(FactorOutputSpec("value", "float64", True, 0.0),),
        context_mode=mode,
        context_window=window,
    )


def test_column_type_is_canonical_and_output_is_fixed_width_numeric():
    assert ColumnSpec("close", "float64", False).arrow_type == "double"
    assert FactorOutputSpec("value", "float64", True, 0.0).arrow_type == "double"
    for arrow_type in ("string", "list<int64>", "bool", "timestamp[us]"):
        with pytest.raises(ValueError):
            FactorOutputSpec("value", arrow_type, True, 0.0)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), [], None])
def test_parameter_rejects_nonfinite_and_nonscalar_values(value):
    with pytest.raises((ValueError, TypeError)):
        FactorParameter("x", value)


def test_capability_sorts_parameters_and_has_content_fingerprint():
    first = capability(parameters=(FactorParameter("z", 1), FactorParameter("a", True)))
    second = capability(parameters=(FactorParameter("a", True), FactorParameter("z", 1)))
    assert [p.name for p in first.parameters] == ["a", "z"]
    assert first.fingerprint == second.fingerprint
    assert first.fingerprint != capability(parameters=(FactorParameter("z", 2),)).fingerprint
    with pytest.raises(FrozenInstanceError):
        first.factor_id = "other"


@pytest.mark.parametrize("bars", [-1, 1.5, True])
def test_window_rejects_nonnegative_nonintegers_and_negative(bars):
    with pytest.raises((ValueError, TypeError)):
        ContextWindow(bars)


def test_capability_context_modes_require_consistent_windows():
    assert capability().context_window == ContextWindow(2)
    assert capability("incremental_state", None).context_window is None
    for mode, window in (("bounded", None), ("incremental_state", ContextWindow(0)), ("bad", None)):
        with pytest.raises(ValueError):
            capability(mode, window)


def test_kernel_protocol_accepts_both_modes_and_rejects_missing_compute():
    class Example:
        def __init__(self, cap):
            self.capability = cap

        def compute(self, table):
            return table

    table = pa.table({"x": [1]})
    for cap in (capability(), capability("incremental_state", None)):
        kernel = Example(cap)
        assert isinstance(kernel, Kernel)
        assert kernel.compute(table).equals(table)
    assert not isinstance(object(), Kernel)


@pytest.mark.parametrize(
    "arrow_type, default", [("int64", 1.5), ("float32", 1e100), ("float16", 1e100)]
)
def test_output_default_rejects_lossy_integer_or_overflow_conversion(arrow_type, default):
    with pytest.raises(ValueError):
        FactorOutputSpec("value", arrow_type, True, default)


@pytest.mark.parametrize(
    "arrow_type, default", [("float32", 0.1), ("float16", 0.1), ("float32", 1e-50)]
)
def test_output_default_accepts_arrow_floating_point_rounding(arrow_type, default):
    output = FactorOutputSpec("value", arrow_type, True, default)
    assert output.default == default


def test_float32_default_fills_nulls_with_arrow_rounded_value():
    from joseph_alpha.reference import ReferenceExecutor

    class NullKernel:
        capability = Capability(
            "factor",
            "1",
            "kernel",
            (),
            (),
            (FactorOutputSpec("value", "float32", True, 0.1),),
            "bounded",
            ContextWindow(0),
        )

        def compute(self, table):
            return pa.table({"value": pa.array([None], type=pa.float32())})

    table = pa.table({"end": pa.array([0], type=pa.timestamp("us"))})
    result = ReferenceExecutor().compute(table, NullKernel())
    assert result["value"].to_pylist() == [0.10000000149011612]


def test_output_nan_default_is_preserved():
    output = FactorOutputSpec("value", "double", True, math.nan)
    assert math.isnan(output.default)


def test_identity_and_duplicate_parameter_validation():
    with pytest.raises(ValueError):
        Capability("", "1", "kernel", (), (), (), "bounded", ContextWindow(0))
    with pytest.raises(ValueError):
        capability(parameters=(FactorParameter("x", 1), FactorParameter("x", 2)))


def test_timestamp_source_type_is_canonical():
    assert ColumnSpec("end", "timestamp[us]", False).arrow_type == "timestamp[us]"


@pytest.mark.parametrize(
    "arrow_type", ["bool", "binary", "date32", "timestamp[ns]", "timestamp[us, tz=UTC]"]
)
def test_source_rejects_types_outside_contract(arrow_type):
    with pytest.raises(ValueError):
        ColumnSpec("source", arrow_type, True)


@pytest.mark.parametrize(
    "arrow_type", ["string", "timestamp[us]", "int8", "uint64", "float16", "float64"]
)
def test_source_accepts_contract_types(arrow_type):
    ColumnSpec("source", arrow_type, True)


@pytest.mark.parametrize("names, invalid", [(("end",), "end"), (("value", "value"), "value")])
def test_capability_rejects_reserved_or_duplicate_outputs(names, invalid):
    outputs = tuple(FactorOutputSpec(name, "float64", True, 0.0) for name in names)
    with pytest.raises(PublicAlphaError) as exc:
        Capability("factor", "1", "kernel", (), (), outputs, "bounded", ContextWindow(0))
    assert exc.value.code == f"output_name_invalid:{invalid}"
