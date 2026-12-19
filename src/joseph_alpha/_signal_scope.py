"""Validation and identity mapping for strategy universes."""

from collections.abc import Mapping, Sequence
from datetime import datetime

from .forecasts import _instant
from .identity import FuturesIdentity


def _text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")


def _time(value: datetime) -> None:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("as_of must be a timezone-aware datetime")


def declared_order(universe: Sequence[str]) -> dict[str, int]:
    """Map each declared instrument to its position; ties break by this order."""
    if isinstance(universe, (str, bytes)) or not isinstance(universe, Sequence) or not universe:
        raise ValueError("universe must be a non-empty sequence of instruments")
    order: dict[str, int] = {}
    for asset in universe:
        _text(asset, "universe instrument")
        if asset in order:
            raise ValueError("universe instruments must be unique")
        order[asset] = len(order)
    return order


def eligible_order(universe: Sequence[str]) -> dict[str, int]:
    """A runtime membership may be empty; configured scope remains nonempty."""
    if isinstance(universe, Sequence) and not isinstance(universe, (str, bytes)) and not universe:
        return {}
    return declared_order(universe)


def mapped_universe(
    universe: Sequence[str], identities: Mapping[str, FuturesIdentity], *, as_of: datetime,
) -> list[str]:
    """Express a declared instrument order as the contracts published intents carry."""
    declared_order(universe)
    if not isinstance(identities, Mapping):
        raise TypeError("identities must be a mapping")
    when = _instant(as_of)
    mapped: list[str] = []
    for asset in universe:
        identity = identities.get(asset)
        if identity is None:
            raise ValueError(f"missing futures identity for {asset}")
        if (not isinstance(identity, FuturesIdentity) or not isinstance(identity.contract, str)
                or not identity.contract.strip() or _instant(identity.as_of) != when):
            raise ValueError(f"invalid or stale futures identity for {asset}")
        if identity.contract not in mapped:
            mapped.append(identity.contract)
    return mapped
