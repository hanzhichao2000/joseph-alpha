"""Arrow market-bar schema and zero-copy numeric views."""

import re

import numpy as np
import numpy.typing as npt
import pyarrow as pa  # type: ignore[import-untyped]

BAR_SCHEMA = pa.schema(
    [
        pa.field("symbol", pa.string()),
        pa.field("exchange", pa.string()),
        pa.field("start", pa.timestamp("us")),
        pa.field("end", pa.timestamp("us")),
        pa.field("open", pa.float64()),
        pa.field("high", pa.float64()),
        pa.field("low", pa.float64()),
        pa.field("close", pa.float64()),
        pa.field("adj_close", pa.float64()),
        pa.field("volume", pa.float64()),
        pa.field("open_interest", pa.float64()),
        pa.field("freq", pa.string()),
        pa.field("extra", pa.string()),
    ]
)


def parse_arrow_type(value: str) -> pa.DataType:
    """Parse an Arrow type alias or canonical timestamp type."""
    match = re.fullmatch(r"timestamp\[(s|ms|us|ns)(?:, tz=(.+))?\]", value)
    if match:
        return pa.timestamp(match.group(1), tz=match.group(2))
    try:
        return pa.type_for_alias(value)
    except (ValueError, KeyError) as exc:
        raise ValueError(f"Unsupported Arrow type: {value}") from exc


def canonical_arrow_type(value: str) -> str:
    """Normalize a supported Arrow type string."""
    return str(parse_arrow_type(value))


def to_numpy(table: pa.Table) -> dict[str, npt.NDArray[np.generic]]:
    """Return zero-copy views of numeric columns; reject nulls or multiple chunks."""
    result = {}
    for field, column in zip(table.schema, table.columns, strict=True):
        if not (pa.types.is_integer(field.type) or pa.types.is_floating(field.type)):
            continue
        if column.num_chunks != 1:
            raise ValueError(f"Numeric column {field.name!r} must have exactly one chunk")
        result[field.name] = column.chunk(0).to_numpy(zero_copy_only=True)
    return result
