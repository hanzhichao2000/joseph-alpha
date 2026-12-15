"""Untrusted child capability decoding."""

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
