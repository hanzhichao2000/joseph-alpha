"""Spot weight target assembly."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from math import isfinite


@dataclass(frozen=True)
class SpotTarget:
    as_of: datetime
    product: str
    identity: str
    weight: float


def build_spot_targets(
    as_of: datetime,
    weights: Sequence[tuple[str, float]],
    allocation: Callable[[str, float], float],
    identities: Mapping[str, str],
) -> list[SpotTarget]:
    targets = []
    for product, weight in weights:
        if not isinstance(product, str) or not product.strip():
            raise ValueError("product must be non-empty text")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not isfinite(weight):
            raise ValueError("weight must be finite")
        identity = identities.get(product)
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError(f"missing spot identity for {product}")
        allocated = allocation(product, weight)
        if (isinstance(allocated, bool) or not isinstance(allocated, (int, float))
                or not isfinite(allocated)):
            raise ValueError("allocated weight must be finite")
        targets.append(SpotTarget(as_of, product, identity, allocated))
    return targets


