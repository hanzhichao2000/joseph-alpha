"""Composite allocation for weight strategies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from math import isfinite
from typing import TYPE_CHECKING, final

from .forecasts import _instant
from .identity import CompositeTarget, SignalTarget, compose_targets

if TYPE_CHECKING:
    from .strategy import Target, TargetContext


class CompositeWeightStrategy:
    @final
    def build_composite_targets(
        self, as_of: datetime, signals: Sequence[SignalTarget],
        products: Mapping[str, str], context: TargetContext,
    ) -> list[tuple[Target, CompositeTarget]]:
        """Allocate once per resolved contract, retaining the contributing signals."""
        from .strategy import Target

        when = _instant(as_of)
        combined = compose_targets(signals)
        if any(item.as_of != when for item in combined):
            raise ValueError("composite targets must share the requested instant")
        if set(products) != {item.contract for item in combined} or any(
            not isinstance(product, str) or not product.strip() for product in products.values()
        ):
            raise ValueError("each contract needs an explicit product")
        market = []
        for item in combined:
            product = products[item.contract]
            price = context.price(item.contract, as_of)
            multiplier = context.multiplier(item.contract, as_of)
            if any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not isfinite(value) or value <= 0 for value in (price, multiplier)):
                raise ValueError("price and multiplier must be finite and positive")
            market.append((item, product, price, multiplier))
        result = []
        for item, product, price, multiplier in market:
            quantity = context.allocation.target(
                product, item.contract, item.weight, price, multiplier,
            )
            if (isinstance(quantity, bool) or not isinstance(quantity, (int, float))
                    or not isfinite(quantity)):
                raise ValueError("allocated quantity must be finite")
            result.append((Target(as_of, product, item.weight, item.contract, quantity), item))
        return result
