"""Run frozen equivalence vectors against a backend."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]

from .errors import AlphaError
from .kernel import Kernel
from .reference import Backend, Identity
from .table import parse_arrow_type


class VectorMismatch(ValueError):
    """One or more vectors did not meet their declared expectations."""

    reports: list[dict[str, str]]


def _equal(actual: object, expected: object, tolerance: float | None) -> bool:
    if actual is None or expected is None:
        return actual is None and expected is None
    if isinstance(actual, float) and math.isnan(actual):
        return isinstance(expected, float) and math.isnan(expected)
    if isinstance(expected, float) and math.isnan(expected):
        return False
    if tolerance is None:
        return bool(actual == expected)
    if not isinstance(actual, (float, int)) or not isinstance(expected, (float, int)):
        return False
    return bool(actual == expected or abs(actual - expected) <= tolerance)


def _run(vector: dict[str, Any], backend: Backend, kernels: Mapping[Identity, Kernel]) -> None:
    identity = tuple(vector["identity"])
    if len(identity) != 3 or identity not in kernels:
        raise ValueError("kernel_identity_mismatch")
    kernel = kernels[identity]
    capability = kernel.capability
    if identity != (capability.factor_id, capability.algorithm_version, capability.kernel_id):
        raise ValueError("kernel_identity_mismatch")
    parameters = {parameter.name: parameter.value for parameter in capability.parameters}
    supplied = vector["parameters"]
    if supplied.keys() != parameters.keys() or any(
        type(supplied[key]) is not type(value) or supplied[key] != value
        for key, value in parameters.items()
    ):
        raise ValueError("parameter_mismatch")
    if vector["fingerprint"] != capability.fingerprint:
        raise ValueError("capability_fingerprint_mismatch")
    schema = vector["schema"]
    inputs = vector["input"]
    if schema.keys() != inputs.keys():
        raise ValueError("input_schema_mismatch")
    arrays = []
    for name, arrow_type in schema.items():
        data_type = parse_arrow_type(arrow_type)
        values = inputs[name]
        if pa.types.is_timestamp(data_type):
            values = [
                datetime.fromisoformat(value) if value is not None else None for value in values
            ]
        arrays.append(pa.array(values, type=data_type))
    table = pa.Table.from_arrays(arrays, names=list(schema))
    ends = table["end"].to_pylist()
    if any(value is None for value in ends) or any(a >= b for a, b in pairwise(ends)):
        raise ValueError("source_order_violation:end")
    result = backend.compute(table, kernel, expected_identity=identity)
    expected = vector["expected"]
    tiers = vector["tiers"]
    if set(expected) != set(tiers) or set(expected) != {o.name for o in capability.outputs}:
        raise ValueError("output_schema_mismatch")
    if result.column_names != ["end", *(o.name for o in capability.outputs)]:
        raise ValueError("output_schema_mismatch")
    if result["end"].type != table["end"].type:
        raise ValueError("output_type_mismatch:end")
    if result["end"].to_pylist() != ends:
        raise ValueError("output_end_mismatch")
    for output in capability.outputs:
        column = result[output.name]
        if column.type != parse_arrow_type(output.arrow_type):
            raise ValueError(f"output_type_mismatch:{output.name}")
        if column.num_chunks != 1:
            raise ValueError(f"output_chunks_mismatch:{output.name}")
    for name, tier in tiers.items():
        tolerance = None
        if tier != "exact":
            if not isinstance(tier, str) or not tier.startswith("abs:"):
                raise ValueError(f"invalid_tier:{name}")
            tolerance = float(tier[4:])
            if not math.isfinite(tolerance) or tolerance < 0:
                raise ValueError(f"invalid_tier:{name}")
        values = [float("nan") if value == "NaN" else value for value in expected[name]]
        actual = result[name].to_pylist()
        if len(actual) != len(values) or any(
            not _equal(a, b, tolerance) for a, b in zip(actual, values)
        ):
            raise ValueError(f"output_mismatch:{name}")


def run_vectors(
    vectors_dir: str | Path | None, backend: Backend, kernels: Mapping[Identity, Kernel]
) -> list[dict[str, str]]:
    directory = Path(vectors_dir) if vectors_dir is not None else Path(__file__).parent / "vectors"
    if not directory.is_dir():
        raise AlphaError(f"vectors_dir_missing:{directory}")
    paths = sorted(directory.rglob("*.json"))
    if not paths:
        raise AlphaError(f"vectors_dir_empty:{directory}")
    reports = []
    failures = []
    for path in paths:
        try:
            vector = json.loads(path.read_text(encoding="utf-8"))
            _run(vector, backend, kernels)
            reports.append({"vector": str(path), "status": "passed"})
        except Exception as exc:  # noqa: BLE001
            reports.append({"vector": str(path), "status": "failed", "error": str(exc)})
            failures.append(f"{path}: {exc}")
    if failures:
        error = VectorMismatch("; ".join(failures))
        error.reports = reports
        raise error
    return reports
