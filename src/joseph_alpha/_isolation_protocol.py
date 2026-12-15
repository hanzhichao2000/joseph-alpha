"""Untrusted child capability decoding."""

import pyarrow as pa  # type: ignore[import-untyped]

from .kernel import Capability, ColumnSpec, ContextWindow, FactorOutputSpec, FactorParameter


def _capability(data: dict) -> Capability:  # type: ignore[type-arg]
    window = data["context_window"]
    return Capability(
        data["factor_id"],
        data["algorithm_version"],
        data["kernel_id"],
        tuple(FactorParameter(**v) for v in data["parameters"]),
        tuple(ColumnSpec(**v) for v in data["source_columns"]),
        tuple(FactorOutputSpec(**v) for v in data["outputs"]),
        data["context_mode"],
        ContextWindow(**window) if window is not None else None,
    )


def validate_failed_output(
    table: object,
    out: bytes,
    status: dict[str, object],
    expected_identity: object,
    expected_outputs: object,
) -> None:
    from dataclasses import replace

    from .errors import KernelFailure
    from .reference import validate_output

    try:
        result = pa.ipc.open_stream(out).read_all()
        capability = _capability(status["capability"])  # type: ignore[arg-type]
    except (pa.ArrowException, KeyError, TypeError, ValueError) as exc:
        raise KernelFailure("kernel_protocol_error") from exc
    if isinstance(expected_identity, tuple):
        capability = replace(capability, factor_id=expected_identity[0])
    if isinstance(expected_outputs, (tuple, list)):
        capability = replace(capability, outputs=tuple(expected_outputs))
    validate_output(table, result, capability)


def validate_input(table: pa.Table) -> None:
    from .errors import AlphaError

    if "end" not in table.column_names:
        raise AlphaError("source_column_missing:end")
    if not pa.types.is_timestamp(table["end"].type):
        raise AlphaError("source_type_mismatch:end")
    if table["end"].null_count:
        raise AlphaError("source_nullability_mismatch:end")
    if not table.num_rows:
        raise AlphaError("source_row_count_invalid")
