from datetime import UTC, datetime, timedelta

import pytest

from joseph_alpha.components import PORTFOLIOS
from joseph_alpha.exposure import FixedBudget
from joseph_alpha.signals import StrategyIntent, StrategySnapshot

T = datetime(2024, 1, 1, tzinfo=UTC)


def signal(source, asset="A", strength=0.25, direction=-1):
    return StrategySnapshot(source, T, (StrategyIntent(source, asset, 1, direction, strength, T),))


def test_idle_budget_and_shared_sources_do_not_increase_exposure():
    assert PORTFOLIOS["FixedBudget"] is FixedBudget
    policy = FixedBudget(gross=1.6)
    empty = policy.compose({}, as_of=T, universe=["A", "B"])
    assert empty.targets == () and empty.unallocated == 1.6
    decisions = {"x": signal("x"), "y": signal("y")}
    shared = policy.compose(decisions, as_of=T, universe=["A", "B"])
    assert shared.targets[0].weight == pytest.approx(-0.2)
    assert shared.gross == 1.6 and shared.unallocated == pytest.approx(1.4)
    assert [c.source for c in shared.targets[0].contributions] == ["x", "y"]
    decisions["y"] = signal("y", "B", 1, 1)
    both = policy.compose(decisions, as_of=T, universe=["B", "A"])
    assert [t.weight for t in both.targets] == pytest.approx([0.8, -0.2])
    assert both.unallocated == pytest.approx(0.6)


@pytest.mark.parametrize(
    "other,reason",
    [
        (signal("y", strength=0.5), "strength"),
        (signal("y", direction=1), "direction"),
        (signal("y", asset="Z"), "outside"),
        (signal("y", asset="B", strength=0), "strength"),
        (signal("y", asset="B", strength=1.01), "strength"),
    ],
)
def test_fixed_budget_rejects_invalid_boundary(other, reason):
    with pytest.raises(ValueError, match=reason):
        FixedBudget().compose({"x": signal("x"), "y": other}, as_of=T, universe=["A", "B"])
    with pytest.raises(ValueError, match="later"):
        FixedBudget().compose({"x": signal("x")}, as_of=T - timedelta(days=1), universe=["A"])
