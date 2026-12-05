from dataclasses import FrozenInstanceError
from datetime import UTC, datetime

import pytest

from joseph_alpha import Target, WeightStrategy


class Example(WeightStrategy):
    name = "example"
    products = ("A", "B")
    timezone = "UTC"


class FakeAllocation:
    def __init__(self):
        self.calls = []

    def target(self, product, contract, weight, price, multiplier):
        self.calls.append((product, contract, weight, price, multiplier))
        return weight * price * multiplier


class FakeContext:
    def __init__(self, gap=None):
        self.gap = gap
        self.allocation = FakeAllocation()
        self.calls = []

    def main(self, product, as_of):
        self.calls.append(("main", product, as_of))
        return None if product == self.gap else product + "1"

    def price(self, contract, as_of):
        self.calls.append(("price", contract, as_of))
        return {"A1": 10.0, "B1": 20.0}[contract]

    def multiplier(self, contract, as_of):
        self.calls.append(("multiplier", contract, as_of))
        return {"A1": 2.0, "B1": 3.0}[contract]


def test_build_targets_preserves_order_and_delegates_allocation():
    as_of = datetime(2025, 1, 2, tzinfo=UTC)
    context = FakeContext()
    strategy = Example()
    weights = [("B", 0.5), ("A", 0.25)]
    expected = [Target(as_of, "B", 0.5, "B1", 30.0), Target(as_of, "A", 0.25, "A1", 5.0)]
    assert strategy.target_kind == "weights"
    assert strategy.build_targets(as_of, weights, context) == expected
    assert strategy.build_targets(as_of, weights, context) == expected
    assert (
        context.allocation.calls == [("B", "B1", 0.5, 20.0, 3.0), ("A", "A1", 0.25, 10.0, 2.0)] * 2
    )
    assert (
        context.calls
        == [
            ("main", "B", as_of),
            ("price", "B1", as_of),
            ("multiplier", "B1", as_of),
            ("main", "A", as_of),
            ("price", "A1", as_of),
            ("multiplier", "A1", as_of),
        ]
        * 2
    )
    with pytest.raises(FrozenInstanceError):
        expected[0].weight = 1.0


def test_gap_does_not_prevent_other_target():
    as_of = datetime(2025, 1, 2, tzinfo=UTC)
    context = FakeContext(gap="A")
    assert Example().build_targets(as_of, [("A", 0.25), ("B", 0.5)], context) == [
        Target(as_of, "A", 0.25, reason="universe gap: no effective main contract"),
        Target(as_of, "B", 0.5, "B1", 30.0),
    ]
    assert context.allocation.calls == [("B", "B1", 0.5, 20.0, 3.0)]
    assert context.calls == [
        ("main", "A", as_of),
        ("main", "B", as_of),
        ("price", "B1", as_of),
        ("multiplier", "B1", as_of),
    ]


@pytest.mark.parametrize("products", [(), ("A", 1), ("",), (" ",), ["A"], None])
def test_invalid_products(products):
    with pytest.raises(ValueError, match="products"):

        class Invalid(WeightStrategy):
            name = "invalid"
            timezone = "UTC"
            locals()["products"] = products


@pytest.mark.parametrize("zone", ["", " ", None, 1])
def test_invalid_timezone(zone):
    with pytest.raises(ValueError, match="timezone"):

        class Invalid(WeightStrategy):
            name = "invalid"
            products = ("A",)
            timezone = zone


def test_inherited_strategy_methods_remain_unimplemented():
    strategy = Example()
    with pytest.raises(NotImplementedError, match="demands"):
        strategy.demands(None, None)
    with pytest.raises(NotImplementedError, match="prepare"):
        strategy.prepare(None, None, [])


def test_build_targets_cannot_be_overridden() -> None:
    with pytest.raises(TypeError, match="build_targets is final"):

        class Rogue(WeightStrategy):
            products = ("IF",)
            timezone = "Asia/Shanghai"

            def build_targets(self, as_of, weights, context):  # type: ignore[override]
                return []

            def demands(self, start, end):
                return []

            def prepare(self, start, end, events):
                return {}
