"""Explicit as-of identities for futures scoring and composite targets."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from math import fsum, isfinite

from .forecasts import _instant


@dataclass(frozen=True)
class FuturesIdentity:
    """Caller-supplied product and executable contract, resolved at the decision time."""

    kind: str
    product: str
    contract: str
    as_of: datetime


def align_selection_scores(
    scores: Mapping[str, float], *, granularity: str | None = None,
    identities: Mapping[str, FuturesIdentity] | None = None, as_of: datetime | None = None,
) -> dict[str, float]:
    """Require an explicit homogeneous declaration or complete as-of mappings."""
    if identities is None:
        if granularity not in ("asset", "product", "contract") or as_of is not None:
            raise ValueError("declare homogeneous granularity or supply as-of futures identities")
        return dict(scores)
    if granularity is not None or as_of is None:
        raise ValueError("futures identities require as_of without granularity")
    return align_futures_scores(scores, identities, as_of=as_of)


def align_futures_scores(
    scores: Mapping[str, float], identities: Mapping[str, FuturesIdentity], *, as_of: datetime
) -> dict[str, float]:
    """Rank by executable contract; identical aliases must have equal scores."""
    when = _instant(as_of)
    if set(scores) != set(identities):
        raise ValueError("each score needs exactly one explicit futures identity")
    aligned: dict[str, float] = {}
    products: dict[str, str] = {}
    for symbol, score in scores.items():
        identity = identities[symbol]
        if (not isinstance(identity, FuturesIdentity)
                or not isinstance(symbol, str) or not symbol.strip()
                or identity.kind not in ("product", "contract")
                or not isinstance(identity.product, str) or not identity.product.strip()
                or not isinstance(identity.contract, str) or not identity.contract.strip()
                or _instant(identity.as_of) != when):
            raise ValueError("invalid or stale futures identity")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not isfinite(score):
            raise ValueError("expected finite scores")
        contract = identity.contract
        if contract in products and products[contract] != identity.product:
            raise ValueError("conflicting product mapping for contract")
        if contract in aligned and aligned[contract] != score:
            raise ValueError("conflicting scores for contract aliases")
        products[contract] = identity.product
        aligned[contract] = score
    return aligned


@dataclass(frozen=True)
class SignalTarget:
    signal: str
    as_of: datetime
    contract: str
    weight: float


@dataclass(frozen=True)
class CompositeTarget:
    as_of: datetime
    contract: str
    weight: float
    contributions: tuple[SignalTarget, ...]


def compose_targets(targets: Sequence[SignalTarget]) -> list[CompositeTarget]:
    """Sum compatible weights per instant and contract while preserving contributors."""
    groups: dict[tuple[datetime, str], list[SignalTarget]] = {}
    seen: set[tuple[datetime, str, str]] = set()
    for target in targets:
        if (not isinstance(target.signal, str) or not target.signal.strip()
                or not isinstance(target.contract, str) or not target.contract.strip()
                or isinstance(target.weight, bool) or not isinstance(target.weight, (int, float))
                or not isfinite(target.weight)):
            raise ValueError("invalid signal target")
        key = (_instant(target.as_of), target.contract)
        contribution = (*key, target.signal)
        if contribution in seen:
            raise ValueError("duplicate signal contribution")
        seen.add(contribution)
        groups.setdefault(key, []).append(target)
    result = []
    for (when, contract), group in groups.items():
        try:
            total = fsum(target.weight for target in group)
        except OverflowError as exc:
            raise ValueError("non-finite composite weight") from exc
        if not isfinite(total):
            raise ValueError("non-finite composite weight")
        result.append(CompositeTarget(when, contract, total, tuple(group)))
    return result
