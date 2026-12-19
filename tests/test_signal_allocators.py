import pytest
from test_composed_signals import NOW, intent

from joseph_alpha.components import PORTFOLIOS
from joseph_alpha.signals import SnapshotBook, StrategySnapshot


def test_opposing_sources_stay_separate_and_allocators_are_gross_neutral():
    book = SnapshotBook()
    book.apply(StrategySnapshot('long', NOW, (intent('long', direction=1, strength=.6),)))
    book.apply(StrategySnapshot('short', NOW, (intent('short', direction=-1, strength=.4),)))
    kept = [(s, i.asset, i.direction, i.strength) for s, snap in book.snapshots.items()
            for i in snap.intents]
    assert kept == [('long', 'A', 1, .6), ('short', 'A', -1, .4)]
    equal = PORTFOLIOS['EqualWeight']().allocate(['A', 'B'], {})
    inverse = PORTFOLIOS['InverseVolatility']('risk').allocate(['A', 'B'], {'A': .1, 'B': .2})
    for weights in (equal, inverse):
        assert sum(weights.values()) == pytest.approx(1.0)
        assert all(weight > 0 for weight in weights.values())
