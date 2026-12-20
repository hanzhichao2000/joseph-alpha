"""One composition per portfolio boundary over the mounted strategies' snapshots."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from math import fsum, isfinite

from .forecasts import _instant
from .signals import StrategyIntent, StrategySnapshot, declared_order

Allocator = Callable[[Sequence[str], Mapping[str, float]], Mapping[str, float]]


def _number(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be finite")


def _gross(value: float) -> None:
    _number(value, "gross")
    if value <= 0:
        raise ValueError("gross must be positive")


@dataclass(frozen=True)
class Contribution:
    """One strategy's ranked intent behind a logical target."""

    source: str
    rank: int
    direction: int
    strength: float


@dataclass(frozen=True)
class LogicalTarget:
    """A signed nominal weight with every contributing strategy intent."""

    rank: int
    asset: str
    weight: float
    contributions: tuple[Contribution, ...]


@dataclass(frozen=True)
class PortfolioDecision:
    """Signed nominal weights after one direction and one gross application."""

    as_of: datetime
    gross: float
    targets: tuple[LogicalTarget, ...]
    unallocated: float = 0.0

    def __post_init__(self) -> None:
        _instant(self.as_of)
        _gross(self.gross)
        _number(self.unallocated, "unallocated exposure")
        if not 0 <= self.unallocated <= self.gross:
            raise ValueError("unallocated exposure exceeds budget")
        targets = tuple(self.targets)
        seen: set[str] = set()
        for rank, target in enumerate(targets, 1):
            if type(target) is not LogicalTarget or target.rank != rank or target.asset in seen:
                raise ValueError("targets must be ranked 1..n over unique assets")
            seen.add(target.asset)
            _number(target.weight, "target weight")
            items = target.contributions
            if not items or any(type(item) is not Contribution for item in items):
                raise ValueError("each target needs its contributing intents")
            direction = items[0].direction
            if (target.weight == 0 or len({item.direction for item in items}) != 1
                    or type(direction) is not int or direction not in (-1, 1)
                    or target.weight * direction < 0):
                raise ValueError("target weight must agree with its contributions")
        try:
            total = fsum(abs(target.weight) for target in targets)
        except OverflowError as exc:
            raise ValueError("non-finite target weight") from exc
        if targets and not abs(total + self.unallocated - self.gross) <= 1e-9 * self.gross:
            raise ValueError("target weights must sum to the gross exposure")
        object.__setattr__(self, "targets", targets)


def _shares(
    allocate: Allocator, selected: Sequence[str], risk: Mapping[str, float] | None,
) -> dict[str, float]:
    """Call the allocator once and require complete, finite shares that sum to one."""
    weights = allocate(selected, {} if risk is None else risk)
    if not isinstance(weights, Mapping) or set(weights) != set(selected):
        raise ValueError("the allocator must weight exactly the selected assets")
    if not selected:
        return {}
    try:
        for asset, weight in weights.items():
            _number(weight, f"allocator weight for {asset}")
            if weight <= 0:
                raise ValueError(f"allocator weight for {asset} must be positive")
        total = fsum(weights.values())
    except OverflowError as exc:
        raise ValueError("non-finite allocator weight") from exc
    if not isfinite(total) or abs(total - 1) > 1e-9:
        raise ValueError("allocator weights must sum to one")
    return dict(weights)


def _grouped(
    snapshots: Mapping[str, StrategySnapshot], as_of: datetime, universe: Sequence[str],
    risk: Mapping[str, float] | None,
) -> dict[str, tuple[Contribution, ...]]:
    """Check the whole boundary before allocation and order each source deterministically."""
    cutoff = _instant(as_of)
    order = declared_order(universe)
    if not isinstance(snapshots, Mapping):
        raise TypeError("snapshots must be a mapping of source to snapshot")
    if risk is not None and not isinstance(risk, Mapping):
        raise TypeError("risk must be a mapping")
    intents: dict[str, list[tuple[str, StrategyIntent]]] = {}
    for source, snapshot in snapshots.items():
        if type(snapshot) is not StrategySnapshot or source != snapshot.source:
            raise ValueError("each snapshot must be filed under its own source")
        if _instant(snapshot.as_of) > cutoff:
            raise ValueError("snapshot is later than the decision boundary")
        for intent in snapshot.intents:
            if intent.asset not in order:
                raise ValueError(f"{intent.asset} is outside the portfolio universe")
            intents.setdefault(intent.asset, []).append((source, intent))
    for asset, items in intents.items():
        if len({intent.direction for _, intent in items}) > 1:
            detail = ", ".join(f"{source}={intent.direction}" for source, intent in sorted(items))
            raise ValueError(f"conflicting directions for {asset}: {detail}")
    def priority(asset: str) -> tuple[int, int]:
        return min(intent.rank for _, intent in intents[asset]), order[asset]

    return {
        asset: tuple(Contribution(source, item.rank, item.direction, item.strength)
                     for source, item in sorted(intents[asset]))
        for asset in sorted(intents, key=priority)
    }


def compose_decision(
    allocate: Allocator, snapshots: Mapping[str, StrategySnapshot], *, as_of: datetime,
    universe: Sequence[str], risk: Mapping[str, float] | None = None, gross: float = 1.0,
    conflict: str = "reject",
) -> PortfolioDecision:
    """Aggregate attributed intents, weight the union once, then sign and scale once."""
    if conflict != "reject":
        raise ValueError(
            f"conflict policy {conflict!r} has no implementation; only 'reject' is available"
        )
    groups = _grouped(snapshots, as_of, universe, risk)
    weights = _shares(allocate, list(groups), risk)
    for asset, share in weights.items():
        if gross * share == 0:
            raise ValueError(f"gross underflows to a zero weight for {asset}")
    targets = tuple(
        LogicalTarget(rank, asset, items[0].direction * gross * weights[asset], items)
        for rank, (asset, items) in enumerate(groups.items(), 1)
    )
    return PortfolioDecision(as_of, gross, targets)


class ComposedPortfolio:
    """Compose mounted strategies once per boundary; subclasses supply the allocator."""

    factor: str | None = None

    def __init__(self, *, gross: float = 1.0, conflict: str = "reject") -> None:
        _gross(gross)
        if conflict != "reject":
            raise ValueError(
                f"conflict policy {conflict!r} has no implementation; only 'reject' is available"
            )
        self.gross = gross
        self.conflict = conflict

    def allocate(self, selected: Sequence[str], vols: Mapping[str, float]) -> dict[str, float]:
        raise NotImplementedError

    def compose(
        self, snapshots: Mapping[str, StrategySnapshot], *, as_of: datetime,
        universe: Sequence[str], risk: Mapping[str, float] | None = None,
    ) -> PortfolioDecision:
        return compose_decision(self.allocate, snapshots, as_of=as_of, universe=universe,
                                risk=risk, gross=self.gross, conflict=self.conflict)
