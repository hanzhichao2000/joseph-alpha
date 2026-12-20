"""US-gated global equity momentum strategy."""

from collections.abc import Mapping, Sequence
from types import MappingProxyType

from .identity import FuturesIdentity
from .signals import SignalValue, StrategyIntent, StrategySnapshot, _text, eligible_order


class GEM:
    """Select the US-gated equity winner or bonds from a complete signal."""

    def __init__(self, factor: str, rebalance_interval: int, gate: str,
                 roles: Mapping[str, str]) -> None:
        _text(factor, "factor")
        if (isinstance(rebalance_interval, bool) or not isinstance(rebalance_interval, int)
                or rebalance_interval < 1):
            raise ValueError("rebalance_interval must be an integer of at least 1")
        if gate != "us_gate":
            raise ValueError("GEM requires us_gate")
        if not isinstance(roles, Mapping) or set(roles) != {
            "us", "international", "bonds", "hurdle"
        }:
            raise ValueError("GEM requires us, international, bonds and hurdle roles")
        for asset in roles.values():
            _text(asset, "factor")
        if len(set(roles.values())) != 4:
            raise ValueError("GEM roles must identify distinct instruments")
        self.factor = factor
        self.rebalance_interval = rebalance_interval
        self.gate = gate
        self.roles = MappingProxyType(dict(roles))

    @property
    def auxiliary_instruments(self) -> tuple[str, ...]:
        return (self.roles["hurdle"],)

    def publish(
        self, signal: SignalValue, *, universe: Sequence[str], strategy_id: str,
        granularity: str | None = None, identities: Mapping[str, FuturesIdentity] | None = None,
    ) -> StrategySnapshot:
        _text(strategy_id, "factor")
        order = eligible_order(universe)
        if identities is not None or granularity not in (None, "asset"):
            raise ValueError("GEM requires asset granularity without futures identities")
        if signal is None:
            raise ValueError("required signal is missing")
        if not isinstance(signal, SignalValue):
            raise TypeError("signal must be a SignalValue")
        if signal.source != self.factor:
            raise ValueError("signal source must match strategy factor")
        traded = {self.roles[key] for key in ("us", "international", "bonds")}
        if not traded.issubset(order) or self.roles["hurdle"] in order:
            raise ValueError("GEM trading roles must be in universe and hurdle must be outside it")
        required = set(self.roles.values())
        if not required.issubset(signal.values):
            raise ValueError("GEM requires complete scores for all roles")
        values = signal.values
        us, international = self.roles["us"], self.roles["international"]
        if values[us] > values[self.roles["hurdle"]]:
            selected = us if values[us] >= values[international] else international
        else:
            selected = self.roles["bonds"]
        intent = StrategyIntent(strategy_id, selected, 1, 1, 1.0, signal.as_of)
        return StrategySnapshot(strategy_id, signal.as_of, (intent,))
