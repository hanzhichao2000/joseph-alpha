from datetime import UTC, datetime, timedelta

import pytest

from joseph_alpha.components import PORTFOLIOS, SIGNAL_GENERATORS, STRATEGIES
from joseph_alpha.composition import (
    ComposedPortfolio,
    compose_decision,
)
from joseph_alpha.portfolio import equal_weight
from joseph_alpha.signals import SnapshotBook, StrategyIntent, StrategySnapshot, declared_order

NOW = datetime(2025, 1, 1, tzinfo=UTC)
UNIVERSE = ['A', 'B', 'C']


def snap(source, *items, as_of=NOW):
    return StrategySnapshot(source, as_of, tuple(
        StrategyIntent(source, asset, rank, direction, strength, as_of)
        for rank, (asset, direction, strength) in enumerate(items, 1)
    ))


def sources():
    return {
        'one': snap('one', ('A', 1, .3), ('B', 1, .2)),
        'two': snap('two', ('B', 1, .4), ('C', 1, .1)),
    }


class SpyPortfolio(ComposedPortfolio):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.calls = []

    def allocate(self, selected, vols):
        self.calls.append((list(selected), dict(vols)))
        return equal_weight(selected)


def weights(decision):
    return {target.asset: target.weight for target in decision.targets}


def test_two_strategies_allocate_once_with_attributed_union():
    portfolio = SpyPortfolio()
    decision = portfolio.compose(sources(), as_of=NOW, universe=UNIVERSE)
    assert portfolio.calls == [(['A', 'B', 'C'], {})]
    assert [t.asset for t in decision.targets] == ['A', 'B', 'C']
    assert [t.rank for t in decision.targets] == [1, 2, 3]
    assert tuple((c.source, c.rank, c.direction, c.strength)
                 for c in decision.targets[1].contributions) == (
        ('one', 2, 1, .2), ('two', 1, 1, .4))
    assert [t.weight for t in decision.targets] == pytest.approx([1 / 3] * 3)
    assert decision.gross == 1.0
    assert sum(t.weight for t in decision.targets) == pytest.approx(1.0)


def test_reverse_snapshot_order_is_invariant():
    snapshots = sources()
    portfolio = PORTFOLIOS['EqualWeight']()
    forward = portfolio.compose(snapshots, as_of=NOW, universe=UNIVERSE)
    reverse = portfolio.compose(dict(reversed(list(snapshots.items()))), as_of=NOW,
                                universe=UNIVERSE)
    assert forward.targets == reverse.targets


def test_snapshot_book_silence_and_empty_replacement():
    book = SnapshotBook()
    snapshots = sources()
    for snapshot in snapshots.values():
        book.apply(snapshot)
    book.apply(None)
    assert dict(book.snapshots) == snapshots
    later = NOW + timedelta(days=1)
    book.apply(snap('one', as_of=later))
    portfolio = PORTFOLIOS['EqualWeight']()
    decision = portfolio.compose(book.snapshots, as_of=later, universe=UNIVERSE)
    assert [t.asset for t in decision.targets] == ['B', 'C']
    book.apply(snap('two', as_of=later))
    decision = portfolio.compose(book.snapshots, as_of=later, universe=UNIVERSE)
    assert decision.targets == ()
    assert decision.gross == 1.0


def test_compose_empty_snapshots():
    portfolio = PORTFOLIOS['EqualWeight']()
    assert portfolio.compose({}, as_of=NOW, universe=UNIVERSE).targets == ()


def test_gross_and_direction_applied_once_without_allocator_kwargs():
    snapshot = snap('s', ('A', -1, .3), ('B', 1, .2))
    portfolio = SpyPortfolio(gross=2.0)
    decision = portfolio.compose({'s': snapshot}, as_of=NOW, universe=UNIVERSE)
    assert portfolio.calls == [(['A', 'B'], {})]
    assert weights(decision) == {'A': -1.0, 'B': 1.0}
    assert decision.gross == 2.0
    equal = PORTFOLIOS['EqualWeight'](gross=2.0)
    assert weights(equal.compose({'s': snapshot}, as_of=NOW, universe=UNIVERSE)) == {
        'A': -1.0, 'B': 1.0}
    default = PORTFOLIOS['EqualWeight']()
    assert weights(default.compose({'s': snapshot}, as_of=NOW, universe=UNIVERSE)) == {
        'A': -.5, 'B': .5}


def test_conflicts_and_invalid_portfolio_configuration():
    snapshots = {'long': snap('long', ('A', 1, 1.0)),
                 'short': snap('short', ('A', -1, 1.0))}
    with pytest.raises(ValueError, match='conflicting directions'):
        SpyPortfolio().compose(snapshots, as_of=NOW, universe=UNIVERSE)
    with pytest.raises(ValueError):
        PORTFOLIOS['EqualWeight'](conflict='net')
    with pytest.raises(ValueError):
        PORTFOLIOS['InverseVolatility']('risk', conflict='override')
    for gross in (0, float('nan')):
        with pytest.raises(ValueError):
            SpyPortfolio(gross=gross)


@pytest.mark.parametrize('result', [
    {}, {'A': 1.0}, {'A': float('nan'), 'B': 1.0},
    {'A': float('inf'), 'B': 1.0}, {'A': -.5, 'B': 1.5}, {'A': 0.0, 'B': 1.0},
    {'A': .6, 'B': .6}, None, {'A': True, 'B': 1.0},
])
def test_invalid_allocator_results_are_rejected(result):
    snapshot = snap('s', ('A', 1, 1.0), ('B', 1, 1.0))
    with pytest.raises(ValueError):
        compose_decision(lambda selected, vols: result, {'s': snapshot},
                         as_of=NOW, universe=UNIVERSE)


def test_registry_top2_portfolio_substitution_and_risk():
    signal = SIGNAL_GENERATORS['ReturnScore'](unit='ratio').generate(
        {'A': .3, 'B': .2, 'C': -.1}, as_of=NOW, source='trend')
    snapshot = STRATEGIES['TopK']('trend', 2, 0.0, 5).publish(
        signal, universe=UNIVERSE, strategy_id='decision', granularity='asset')
    assert [(i.asset, i.rank, i.direction, i.strength) for i in snapshot.intents] == [
        ('A', 1, 1, .3), ('B', 2, 1, .2)]
    snapshots = {'decision': snapshot}
    risk = {'A': .1, 'B': .2}
    equal = PORTFOLIOS['EqualWeight'](gross=1.0)
    inverse = PORTFOLIOS['InverseVolatility']('risk', gross=1.0)
    decision = equal.compose(snapshots, as_of=NOW, universe=UNIVERSE)
    assert weights(decision) == {'A': .5, 'B': .5}
    assert weights(equal.compose(snapshots, as_of=NOW, universe=UNIVERSE, risk=risk)) == (
        weights(decision))
    assert weights(inverse.compose(snapshots, as_of=NOW, universe=UNIVERSE, risk=risk)) == (
        pytest.approx({'A': 2 / 3, 'B': 1 / 3}))
    with pytest.raises(ValueError):
        inverse.compose(snapshots, as_of=NOW, universe=UNIVERSE)


def test_invalid_compose_inputs():
    snapshots = sources()
    for portfolio in (PORTFOLIOS['EqualWeight'](), PORTFOLIOS['InverseVolatility']('risk')):
        with pytest.raises(TypeError):
            portfolio.compose(None, as_of=NOW, universe=UNIVERSE)
        with pytest.raises(TypeError):
            portfolio.compose(snapshots, as_of=NOW, universe=UNIVERSE, risk='risk')
        with pytest.raises(ValueError):
            portfolio.compose(snapshots, as_of=datetime(2025, 1, 1), universe=UNIVERSE)
    def equal(selected, vols):
        return equal_weight(selected)

    decision = compose_decision(equal, snapshots, as_of=NOW, universe=UNIVERSE)
    assert [t.asset for t in decision.targets] == ['A', 'B', 'C']
    with pytest.raises(ValueError, match='no implementation'):
        compose_decision(equal, snapshots, as_of=NOW, universe=UNIVERSE, conflict='net')


def test_boundary_and_universe_validation():
    portfolio = PORTFOLIOS['EqualWeight']()
    snapshot = snap('s', ('A', 1, 1.0))
    future = snap('s', ('A', 1, 1.0), as_of=NOW + timedelta(seconds=1))
    outside = snap('s', ('Z', 1, 1.0))
    for snapshots, universe in (({'s': future}, ['A', 'B']),
                                ({'s': outside}, ['A', 'B']),
                                ({'wrong': snapshot}, ['A', 'B']),
                                ({'s': snapshot}, []),
                                ({'s': snapshot}, ['A', 'A'])):
        with pytest.raises(ValueError):
            portfolio.compose(snapshots, as_of=NOW, universe=universe)
    with pytest.raises(ValueError):
        declared_order('A')
