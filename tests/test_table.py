import json
import math
from datetime import datetime

import numpy as np
import pyarrow as pa
import pytest
from joseph_api.enums import Exchange
from joseph_api.market import Bar

from joseph_alpha.table import BAR_SCHEMA, canonical_arrow_type, parse_arrow_type, to_numpy


def test_bar_schema_matches_api_field_order_and_types():
    compatible = {
        str: pa.string(),
        Exchange: pa.string(),
        datetime: pa.timestamp("us"),
        float: pa.float64(),
    }
    assert BAR_SCHEMA.names == list(Bar.model_fields)
    for name, field in Bar.model_fields.items():
        if name == "extra":
            assert BAR_SCHEMA.field(name).type == pa.string()
        else:
            assert BAR_SCHEMA.field(name).type == compatible[field.annotation]


def test_bar_dto_missing_numeric_values_remain_nan_not_null():
    bar = Bar(
        symbol="X",
        exchange=next(iter(Exchange)),
        start=datetime(2024, 1, 1),
        end=datetime(2024, 1, 2),
        open=1,
        high=2,
        low=0,
        close=1,
        volume=None,
        open_interest=None,
    )
    row = bar.model_dump()
    row["exchange"] = bar.exchange.value
    row["extra"] = json.dumps(row["extra"])
    table = pa.Table.from_pylist([row], schema=BAR_SCHEMA)
    for name in ("volume", "open_interest"):
        assert table[name].null_count == 0
        assert math.isnan(table[name][0].as_py())


def test_arrow_type_canonicalization():
    assert parse_arrow_type("double") == pa.float64()
    assert canonical_arrow_type("double") == "double"
    assert parse_arrow_type("timestamp[us]") == pa.timestamp("us")
    with pytest.raises(ValueError):
        parse_arrow_type("not-an-arrow-type")


def test_numeric_view_shares_arrow_buffer_and_preserves_nan():
    values = pa.array([1.0, float("nan"), 3.0], type=pa.float64())
    table = pa.table(
        {"end": pa.array([datetime(2024, 1, 1)] * 3, type=pa.timestamp("us")), "factor": values}
    )
    views = to_numpy(table)
    assert list(views) == ["factor"]
    assert np.shares_memory(views["factor"], np.frombuffer(values.buffers()[1], dtype=np.float64))
    assert np.isnan(views["factor"][1])


@pytest.mark.parametrize(
    "values",
    [
        pa.chunked_array([[1.0], [2.0]]),
        pa.chunked_array([[1.0, None]]),
    ],
)
def test_numeric_view_refuses_inputs_that_cannot_be_zero_copy(values):
    with pytest.raises((ValueError, pa.ArrowInvalid)):
        to_numpy(pa.table({"factor": values}))
