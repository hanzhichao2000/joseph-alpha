"""Reference implementation of the one-shot Arrow backend."""

from __future__ import annotations

from itertools import pairwise
from typing import Protocol, runtime_checkable

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.compute as pc  # type: ignore[import-untyped]

from .errors import AlphaError
from .kernel import Kernel
from .table import parse_arrow_type

Identity = tuple[str, str, str]


@runtime_checkable
class Backend(Protocol):
    def compute(
        self, table: pa.Table, kernel: Kernel, *, expected_identity: Identity | None = None
    ) -> pa.Table: ...


class ReferenceExecutor:
    def __init__(self, strict_order: bool = False) -> None:
        self.strict_order = strict_order

    def compute(
        self, table: pa.Table, kernel: Kernel, *, expected_identity: Identity | None = None
    ) -> pa.Table:
        capability = kernel.capability
        identity = (capability.factor_id, capability.algorithm_version, capability.kernel_id)
        if expected_identity is not None and identity != expected_identity:
            raise AlphaError("kernel_identity_mismatch")

        if "end" not in table.column_names:
            raise AlphaError("source_column_missing:end")
        end = table["end"]
        if not pa.types.is_timestamp(end.type):
            raise AlphaError("source_type_mismatch:end")
        if end.null_count:
            raise AlphaError("source_nullability_mismatch:end")
        for column in capability.source_columns:
            if column.name not in table.column_names:
                raise AlphaError(f"source_column_missing:{column.name}")
            source = table[column.name]
            if source.type != parse_arrow_type(column.arrow_type):
                raise AlphaError(f"source_type_mismatch:{column.name}")
            if not column.nullable and source.null_count:
                raise AlphaError(f"source_nullability_mismatch:{column.name}")
        if self.strict_order:
            ends = end.cast(pa.int64()).to_pylist()
            if any(left >= right for left, right in pairwise(ends)):
                raise AlphaError("source_order_violation:end")

        result = kernel.compute(table)
        if result.column_names != [column.name for column in capability.outputs]:
            raise AlphaError(f"output_schema_mismatch:{capability.factor_id}")
        if result.num_rows != table.num_rows:
            raise AlphaError(f"output_row_count_mismatch:{capability.factor_id}")
        columns = [end.combine_chunks()]
        for declaration in capability.outputs:
            column = result[declaration.name]
            if column.type != parse_arrow_type(declaration.arrow_type):
                raise AlphaError(f"output_type_mismatch:{declaration.name}")
            if column.null_count:
                if not declaration.nullable:
                    raise AlphaError(f"output_nullability_mismatch:{declaration.name}")
                column = pc.fill_null(column, pa.scalar(declaration.default, type=column.type))
            columns.append(column.combine_chunks())
        return pa.Table.from_arrays(columns, names=["end", *(c.name for c in capability.outputs)])
