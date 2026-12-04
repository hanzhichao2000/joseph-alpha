"""Strategy declarations independent of execution and data access."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, ClassVar

from .kernel import Kernel


class Strategy:
    name: ClassVar[str]
    decision_timing: ClassVar[str] = "next_open"
    session_admission: ClassVar[bool] = False
    initial_capital: float
    commission_config: Any
    planning: ClassVar[str] = "none"
    warmup_sessions: ClassVar[int] = 0
    factors: ClassVar[tuple[Kernel, ...]] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not isinstance(getattr(cls, "name", None), str) or not cls.name.strip():
            raise ValueError("name must be non-empty text")
        if isinstance(cls.warmup_sessions, bool) or not isinstance(cls.warmup_sessions, int):
            raise TypeError("warmup_sessions must be a non-negative integer")
        if cls.warmup_sessions < 0:
            raise ValueError("warmup_sessions must be a non-negative integer")

    def __init__(self) -> None:
        self.sessions: list[date] = []
        self.warmup_dates: list[date] = []
        self.decisions: list[dict[str, Any]] = []

    def plan(self, sessions: list[date], warmup_sessions: list[date]) -> None:
        self.sessions = sessions
        self.warmup_dates = warmup_sessions

    def parameters(self) -> dict[str, Any]:
        return {}

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "decision_timing": self.decision_timing,
            "planning": self.planning,
            "warmup_sessions": self.warmup_sessions,
            "factors": [
                {
                    "factor_id": kernel.capability.factor_id,
                    "kernel_id": kernel.capability.kernel_id,
                    "algorithm_version": kernel.capability.algorithm_version,
                    "parameters": {p.name: p.value for p in kernel.capability.parameters},
                }
                for kernel in self.factors
            ],
            "parameters": self.parameters(),
        }

    def record_decision(
        self,
        trading_date: date,
        timestamp: datetime,
        symbol: str,
        target_quantity: float,
        weight: float | None = None,
        **inputs: Any,
    ) -> None:
        index = sum(record["trading_date"] == trading_date for record in self.decisions)
        self.decisions.append(
            {
                "decision_id": f"{trading_date}#{index}",
                "trading_date": trading_date,
                "timestamp": timestamp,
                "symbol": symbol,
                "target_quantity": target_quantity,
                "weight": weight,
                "inputs": inputs,
            }
        )

    def demands(self, start: date, end: date) -> Any:
        raise NotImplementedError("demands must be implemented by the strategy")

    def prepare(self, start: date, end: date, events: Any) -> Any:
        raise NotImplementedError("prepare must be implemented by the strategy")
