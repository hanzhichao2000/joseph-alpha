from datetime import UTC, datetime

import pytest

from joseph_alpha import SpotTarget, build_spot_targets


def test_spot_targets_use_injected_allocation_and_identity_without_sizing():
    as_of = datetime(2025, 1, 2, tzinfo=UTC)
    calls = []

    def allocate(product, weight):
        calls.append((product, weight))
        return weight * 0.4

    targets = build_spot_targets(as_of, [("A", 1.0), ("B", 0.0)], allocate, {"A": "A.X", "B": "B.X"})
    assert targets == [SpotTarget(as_of, "A", "A.X", 0.4), SpotTarget(as_of, "B", "B.X", 0.0)]
    assert calls == [("A", 1.0), ("B", 0.0)]
    assert not hasattr(targets[0], "quantity")


@pytest.mark.parametrize("weight", [float("nan"), float("inf"), True, "bad"])
def test_spot_targets_reject_invalid_weights(weight):
    with pytest.raises((ValueError, TypeError)):
        build_spot_targets(datetime.now(UTC), [("A", weight)], lambda p, w: w, {"A": "A.X"})


def test_spot_targets_reject_missing_identity_and_invalid_allocation():
    with pytest.raises(ValueError, match="identity"):
        build_spot_targets(datetime.now(UTC), [("A", 1.0)], lambda p, w: w, {})
    with pytest.raises(ValueError, match="allocated"):
        build_spot_targets(datetime.now(UTC), [("A", 1.0)], lambda p, w: float("nan"), {"A": "A.X"})
