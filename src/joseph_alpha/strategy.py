"""Strategy declarations independent of execution and data access."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from inspect import getattr_static, signature
from typing import Any, ClassVar, Protocol, final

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
    name: ClassVar[str]
    decision_timing: ClassVar[str] = "next_open"
    session_admission: ClassVar[bool] = False
    planning: ClassVar[str] = "none"
    warmup_sessions: ClassVar[int] = 0
    clock: ClassVar[str | None] = None
    lookback_sessions: ClassVar[int] = 0
    factors: ClassVar[tuple[Kernel, ...]] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not isinstance(getattr(cls, "name", None), str) or not cls.name.strip():
            raise ValueError("name must be non-empty text")
        if isinstance(cls.warmup_sessions, bool) or not isinstance(cls.warmup_sessions, int):
            raise TypeError("warmup_sessions must be a non-negative integer")
        if cls.warmup_sessions < 0:
            raise ValueError("warmup_sessions must be a non-negative integer")
        if isinstance(cls.lookback_sessions, bool) or not isinstance(cls.lookback_sessions, int):
            raise TypeError("lookback_sessions must be a non-negative integer")
        if cls.lookback_sessions < 0:
            raise ValueError("lookback_sessions must be a non-negative integer")

    def __init__(self) -> None:
        self.sessions: list[date] = []
        self.warmup_dates: list[date] = []
        self.decisions: list[dict[str, Any]] = []
        self._decision_counts: dict[date, int] = {}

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
        index = self._decision_counts.get(trading_date, 0)
        record = {
            "decision_id": f"{trading_date}#{index}",
            "trading_date": trading_date,
            "timestamp": timestamp,
            "symbol": symbol,
            "inputs": inputs,
        }
        if weight is not None:
            record["weight"] = weight
        else:
            record["quantity"] = quantity
        self.decisions.append(record)
        self._decision_counts[trading_date] = index + 1

    def demands(self, start: date, end: date) -> Any:
        raise NotImplementedError("demands must be implemented by the strategy")

    def decide(self, as_of: datetime, data: Any) -> Sequence[tuple[str, float]]:
        """Return ordered (product, weight) decisions from the injected as-of data."""
        raise NotImplementedError("decide must be implemented by the strategy")

    def prepare(self, start: date, end: date, events: Any) -> Any:
        """Prepare replay days for direct-quantity strategies."""
        raise NotImplementedError("prepare must be implemented by the strategy")


class WeightStrategy(Strategy):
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
