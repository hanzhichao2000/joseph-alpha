"""Bounded simple moving average over closing prices."""

from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]

from joseph_alpha.kernel import (
    Capability,
    ColumnSpec,
    ContextWindow,
    FactorOutputSpec,
    FactorParameter,
)


@dataclass(frozen=True, slots=True)
class SimpleMovingAverageKernel:
    window: int
    capability: Capability = field(init=False)

    def __post_init__(self) -> None:
        if isinstance(self.window, bool) or not isinstance(self.window, int):
            raise TypeError("window must be an integer")
        if not 1 <= self.window <= 1000:
            raise ValueError("window must be between 1 and 1000")
        object.__setattr__(
            self,
            "capability",
            Capability(
                factor_id="sma",
                algorithm_version="1",
                kernel_id="simple_moving_average",
                parameters=(FactorParameter("window", self.window),),
                source_columns=(ColumnSpec("close", "double", False),),
                outputs=(FactorOutputSpec("sma", "double", False, float("nan")),),
                context_mode="bounded",
                context_window=ContextWindow(self.window - 1),
            ),
        )

    def compute(self, table: pa.Table) -> pa.Table:
        close = table.column("close").combine_chunks().to_numpy(zero_copy_only=False)
        result = np.full(len(close), self.capability.outputs[0].default, dtype=np.float64)
        count = len(close) - self.window + 1
        if count > 0:
            sums = np.zeros(count, dtype=np.float64)
            for offset in range(self.window):
                sums += close[offset : offset + count]
            result[self.window - 1 :] = sums / self.window
        return pa.table({"sma": pa.array(result, type=pa.float64(), from_pandas=False)})
