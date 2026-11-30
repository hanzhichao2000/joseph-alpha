"""Static factor kernel declarations over Arrow tables."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Literal, Protocol, TypeAlias, runtime_checkable

import pyarrow as pa  # type: ignore[import-untyped]

from .errors import AlphaError

ParameterValue: TypeAlias = str | int | float | bool


def _arrow_type(value: str) -> pa.DataType:
    if not isinstance(value, str) or not value:
        raise ValueError("arrow_type must be a non-empty string")
    match = re.fullmatch(r"timestamp\[(s|ms|us|ns)(?:, tz=(.+))?\]", value)
    if match:
        return pa.timestamp(match.group(1), tz=match.group(2))
    try:
        return pa.type_for_alias(value)
    except (ValueError, KeyError) as exc:
        raise ValueError("invalid Arrow type") from exc


def _name(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("name must be non-empty text")


@dataclass(frozen=True, slots=True)
class ColumnSpec:
    name: str
    arrow_type: str
    nullable: bool

    def __post_init__(self) -> None:
        _name(self.name)
        data_type = _arrow_type(self.arrow_type)
        if not (
            pa.types.is_string(data_type)
            or data_type == pa.timestamp("us")
            or pa.types.is_integer(data_type)
            or pa.types.is_floating(data_type)
        ):
            raise ValueError("source type must be string, timestamp[us], or fixed-width numeric")
        object.__setattr__(self, "arrow_type", str(data_type))
        if not isinstance(self.nullable, bool):
            raise TypeError("nullable must be a boolean")


@dataclass(frozen=True, slots=True)
class FactorParameter:
    name: str
    value: ParameterValue

    def __post_init__(self) -> None:
        _name(self.name)
        if not isinstance(self.value, (str, int, float, bool)):
            raise TypeError("parameter value must be scalar")
        if isinstance(self.value, float) and not math.isfinite(self.value):
            raise ValueError("parameter float must be finite")


@dataclass(frozen=True, slots=True)
class FactorOutputSpec:
    name: str
    arrow_type: str
    nullable: bool
    default: int | float

    def __post_init__(self) -> None:
        column = ColumnSpec(self.name, self.arrow_type, self.nullable)
        data_type = _arrow_type(column.arrow_type)
        if not (pa.types.is_integer(data_type) or pa.types.is_floating(data_type)):
            raise ValueError("output type must be fixed-width numeric")
        object.__setattr__(self, "arrow_type", column.arrow_type)
        if isinstance(self.default, bool) or not isinstance(self.default, (int, float)):
            raise TypeError("output default must be numeric")
        if (
            isinstance(self.default, float)
            and not math.isfinite(self.default)
            and not (math.isnan(self.default) and pa.types.is_floating(data_type))
        ):
            raise ValueError("invalid output default")
        try:
            converted = pa.scalar(self.default, type=data_type).as_py()
        except (ValueError, TypeError, OverflowError, pa.ArrowException) as exc:
            raise ValueError("output default is incompatible with its type") from exc
        if pa.types.is_integer(data_type) and converted != self.default:
            raise ValueError("output default is incompatible with its type")
        if pa.types.is_floating(data_type) and math.isinf(converted):
            raise ValueError("output default is incompatible with its type")


@dataclass(frozen=True, slots=True)
class ContextWindow:
    bars: int

    def __post_init__(self) -> None:
        if isinstance(self.bars, bool) or not isinstance(self.bars, int):
            raise TypeError("bars must be an integer")
        if self.bars < 0:
            raise ValueError("bars must be non-negative")


@dataclass(frozen=True, slots=True)
class Capability:
    factor_id: str
    algorithm_version: str
    kernel_id: str
    parameters: tuple[FactorParameter, ...]
    source_columns: tuple[ColumnSpec, ...]
    outputs: tuple[FactorOutputSpec, ...]
    context_mode: Literal["bounded", "incremental_state"]
    context_window: ContextWindow | None

    def __post_init__(self) -> None:
        for value in (self.factor_id, self.algorithm_version, self.kernel_id):
            _name(value)
        parameters = tuple(sorted(self.parameters, key=lambda parameter: parameter.name))
        if len({parameter.name for parameter in parameters}) != len(parameters):
            raise ValueError("duplicate parameter name")
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "source_columns", tuple(self.source_columns))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        names = {"end"}
        for output in self.outputs:
            if output.name in names:
                raise AlphaError(f"output_name_invalid:{output.name}")
            names.add(output.name)
        if self.context_mode == "bounded":
            if not isinstance(self.context_window, ContextWindow):
                raise ValueError("bounded mode requires a context window")
        elif self.context_mode == "incremental_state":
            if self.context_window is not None:
                raise ValueError("stateful mode does not have a context window")
        else:
            raise ValueError("invalid context mode")

    @property
    def fingerprint(self) -> str:
        content = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(content.encode("utf-8")).hexdigest()


@runtime_checkable
class Kernel(Protocol):
    capability: Capability

    def compute(self, table: pa.Table) -> pa.Table: ...
