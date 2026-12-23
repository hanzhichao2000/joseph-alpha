"""Strategy declarations independent of execution and data access."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from inspect import getattr_static, signature
from typing import Any, ClassVar, Protocol, final

from ._decisions import _Decisions
from .kernel import Kernel


class Allocation(Protocol):
    def target(
        self, product: str, contract: str, weight: float, price: float, multiplier: float
    ) -> float: ...


class TargetContext(Protocol):
    allocation: Allocation

    def main(self, product: str, as_of: datetime) -> str | None: ...

    def price(self, contract: str, as_of: datetime) -> float: ...

    def multiplier(self, contract: str, as_of: datetime) -> float: ...


@dataclass(frozen=True)
class Target:
    as_of: datetime
    product: str
    weight: float
    contract: str | None = None
    quantity: float | None = None
    reason: str | None = None


class Strategy:
    """Recorded decisions are append-only records and must not be edited in place."""
    name: ClassVar[str]
    decision_timing: ClassVar[str] = "next_open"
    session_admission: ClassVar[bool] = False
    planning: ClassVar[str] = "none"
    warmup_sessions: ClassVar[int] = 0
    clock: ClassVar[str | None] = None
    lookback_sessions: ClassVar[int] = 0
    factors: ClassVar[tuple[Kernel, ...]] = ()
    decisions = _Decisions()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not isinstance(getattr(cls, "name", None), str) or not cls.name.strip():
            raise ValueError("name must be non-empty text")
        for field in ("warmup_sessions", "lookback_sessions"):
            value = getattr(cls, field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field} must be a non-negative integer")
            if value < 0:
                raise ValueError(f"{field} must be a non-negative integer")

    def __init__(self) -> None:
        self.sessions: list[date] = []
        self.warmup_dates: list[date] = []
        self.decisions = []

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
        weight: float | None = None,
        quantity: float | None = None,
        **inputs: Any,
    ) -> None:
        if (weight is None) == (quantity is None):
            raise ValueError("exactly one of weight and quantity is required")
        index = self.decisions.index_for(trading_date)
        record = {
            "decision_id": f"{trading_date}#{index}",
            "trading_date": trading_date,
            "timestamp": timestamp,
            "symbol": symbol,
            "inputs": inputs,
        }
        record["weight" if weight is not None else "quantity"] = (
            weight if weight is not None else quantity
        )
        self.decisions.append(record)

    def bind_factors(self, factors: Mapping[str, Any]) -> None:
        raise NotImplementedError("bind_factors must be implemented by the strategy")

    def demands(self, start: date, end: date) -> Any:
        raise NotImplementedError("demands must be implemented by the strategy")

    def decide(self, as_of: datetime, data: Any) -> Sequence[tuple[str, float]]:
        """Return ordered (product, weight) decisions from the injected as-of data."""
        raise NotImplementedError("decide must be implemented by the strategy")

    def prepare(self, start: date, end: date, events: Any) -> Any:
        """Prepare replay days for direct-quantity strategies."""
        raise NotImplementedError("prepare must be implemented by the strategy")


from ._composite_strategy import CompositeWeightStrategy


class WeightStrategy(CompositeWeightStrategy, Strategy):
    name = "weight_strategy"
    target_kind: ClassVar[str] = "weights"
    products: ClassVar[tuple[str, ...]]
    timezone: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        products = getattr(cls, "products", None)
        if (
            not isinstance(products, tuple)
            or not products
            or any(not isinstance(product, str) or not product.strip() for product in products)
        ):
            raise ValueError("products must be a non-empty tuple of non-empty strings")
        timezone = getattr(cls, "timezone", None)
        if not isinstance(timezone, str) or not timezone.strip():
            raise ValueError("timezone must be non-empty text")
        if "build_targets" in cls.__dict__:
            raise TypeError(
                "build_targets is final: the sizing authority is the injected allocation"
            )
        if "build_composite_targets" in cls.__dict__:
            raise TypeError("build_composite_targets is final")
        if not isinstance(cls.clock, str) or not cls.clock.strip():
            raise ValueError("clock must be non-empty text")
        if not callable(cls.decide) or cls.decide is Strategy.decide:
            raise TypeError("decide must be implemented by the strategy")
        try:
            method = getattr_static(cls, "decide")
            if hasattr(method, "__get__"):
                method = method.__get__(object(), cls)
            signature(method).bind(object(), object())
        except (TypeError, ValueError) as exc:
            raise TypeError("decide must accept as_of and data as positional arguments") from exc

    @final
    def build_targets(
        self, as_of: datetime, weights: Sequence[tuple[str, float]], context: TargetContext
    ) -> list[Target]:
        targets = []
        for product, weight in weights:
            contract = context.main(product, as_of)
            if contract is None:
                targets.append(
                    Target(
                        as_of, product, weight, reason="universe gap: no effective main contract"
                    )
                )
                continue
            quantity = context.allocation.target(
                product,
                contract,
                weight,
                context.price(contract, as_of),
                context.multiplier(contract, as_of),
            )
            targets.append(Target(as_of, product, weight, contract, quantity))
        return targets
