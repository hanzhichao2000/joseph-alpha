"""Portfolio policies that can leave part of the gross budget unused."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from math import fsum

from .composition import ComposedPortfolio, LogicalTarget, PortfolioDecision, _grouped
from .signals import StrategySnapshot


class FixedBudget(ComposedPortfolio):
    """Reserve one equal slice per declared instrument and honor its intent strength."""

    def compose(
        self,
        snapshots: Mapping[str, StrategySnapshot],
        *,
        as_of: datetime,
        universe: Sequence[str],
        risk: Mapping[str, float] | None = None,
    ) -> PortfolioDecision:
        groups = _grouped(snapshots, as_of, universe, risk)
        targets = []
        for rank, (asset, items) in enumerate(groups.items(), 1):
            first = items[0]
            if not 0 < first.strength <= 1:
                raise ValueError(f"strength for {asset} must be in (0, 1]")
            if any(item.strength != first.strength for item in items):
                raise ValueError(f"conflicting strengths for {asset}")
            weight = first.direction * first.strength * self.gross / len(universe)
            targets.append(LogicalTarget(rank, asset, weight, items))
        used = fsum(abs(target.weight) for target in targets)
        return PortfolioDecision(as_of, self.gross, tuple(targets), max(0.0, self.gross - used))
