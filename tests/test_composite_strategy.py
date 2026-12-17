from datetime import UTC, datetime

import pytest
from test_weight_strategy import Example, FakeContext


def test_composite_targets_use_strategy_allocation_once_per_contract():
    from joseph_alpha.identity import SignalTarget

    as_of = datetime(2025, 1, 2, tzinfo=UTC)
    signals = [SignalTarget("first", as_of, "A1", .4),
               SignalTarget("second", as_of, "A1", -.1),
               SignalTarget("first", as_of, "A2", .2)]
    context = FakeContext()
    result = Example().build_composite_targets(as_of, signals, {"A1": "A", "A2": "A"}, context)
    assert result[0][0].weight == pytest.approx(.3)
    assert result[0][1].contributions == tuple(signals[:2])
    assert [call[1] for call in context.allocation.calls] == ["A1", "A2"]
    with pytest.raises(ValueError, match="duplicate"):
        Example().build_composite_targets(as_of, [signals[0], signals[0]], {"A1": "A"}, context)


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), 0., -1., True, 'bad'])
@pytest.mark.parametrize('field', ['price', 'multiplier'])
def test_composite_rejects_invalid_market_inputs_before_allocation(field, bad):
    from joseph_alpha.identity import SignalTarget

    now = datetime(2025, 1, 2, tzinfo=UTC)
    context = FakeContext()
    setattr(context, field, lambda contract, as_of: bad)
    with pytest.raises(ValueError):
        Example().build_composite_targets(now, [SignalTarget('one', now, 'A1', .5)], {'A1': 'A'}, context)
    assert not context.allocation.calls


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), True, 'bad'])
def test_composite_rejects_invalid_allocated_quantity(bad):
    from joseph_alpha.identity import SignalTarget

    now = datetime(2025, 1, 2, tzinfo=UTC)
    context = FakeContext()
    context.allocation.target = lambda *args: bad
    with pytest.raises(ValueError):
        Example().build_composite_targets(now, [SignalTarget('one', now, 'A1', .5)], {'A1': 'A'}, context)
