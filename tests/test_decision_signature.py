from datetime import UTC, datetime

import pytest

from joseph_alpha import WeightStrategy


class Example(WeightStrategy):
    products = ("A",)
    timezone = "UTC"
    clock = "signal-bars"

    def decide(self, timestamp, view, /):
        return view[timestamp]


@pytest.mark.parametrize(
    "method",
    [
        lambda self: [],
        lambda self, as_of: [],
        lambda self, as_of, data, required: [],
        lambda self, as_of, *, data: [],
    ],
)
def test_weight_strategy_rejects_invalid_decision_signature(method):
    with pytest.raises(TypeError, match="decide"):
        type("Invalid", (Example,), {"decide": method})


def test_weight_strategy_accepts_inherited_decision_signature():
    class Child(Example):
        pass

    as_of = datetime(2025, 1, 2, tzinfo=UTC)
    assert Child().decide(as_of, {as_of: [("A", 0.5)]}) == [("A", 0.5)]
