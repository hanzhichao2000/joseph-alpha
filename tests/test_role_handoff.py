"""The documented host handoff: registries, klass(**params), then one role method per boundary."""

from datetime import UTC, datetime, timedelta

import pytest

from joseph_alpha.components import PORTFOLIOS, SIGNAL_GENERATORS, STRATEGIES
from joseph_alpha.identity import FuturesIdentity
from joseph_alpha.roles import PortfolioComposer, SignalGenerator, SnapshotStrategy
from joseph_alpha.signals import SnapshotBook, mapped_universe

T = datetime(2025, 1, 2, tzinfo=UTC)
POOL = ['A', 'B', 'C']


def snapshot(values, universe, source='trend', strategy_id='decision', **keys):
    signal = SIGNAL_GENERATORS['ReturnScore'](unit='ratio').generate(values, as_of=T, source=source)
    strategy = STRATEGIES['TopK'](factor=source, k=2, threshold=0.0, rebalance_interval=5)
    assert isinstance(strategy, SnapshotStrategy)
    return strategy.publish(signal, universe=universe, strategy_id=strategy_id, **keys)


def test_china_etf_example_through_registries_only():
    book = SnapshotBook()
    book.apply(snapshot({'A': .3, 'B': .2, 'C': -.1}, POOL, granularity='asset'))
    book.apply(None)
    equal = PORTFOLIOS['EqualWeight'](gross=1.0)
    inverse = PORTFOLIOS['InverseVolatility'](factor='risk', gross=1.0)
    assert isinstance(equal, PortfolioComposer) and isinstance(inverse, PortfolioComposer)
    risk = {'A': .1, 'B': .2}
    decisions = [equal.compose(book.snapshots, as_of=T, universe=POOL),
                 inverse.compose(book.snapshots, as_of=T, universe=POOL, risk=risk)]
    assert [[(t.rank, t.asset, t.contributions[0].direction) for t in d.targets]
            for d in decisions] == [[(1, 'A', 1), (2, 'B', 1)]] * 2
    expected = ({'A': .5, 'B': .5}, {'A': 2 / 3, 'B': 1 / 3})
    for decision, weights in zip(decisions, expected, strict=True):
        assert {t.asset: t.weight for t in decision.targets} == pytest.approx(weights)
    assert [(c.source, c.rank, c.strength) for t in decisions[0].targets
            for c in t.contributions] == [('decision', 1, .3), ('decision', 2, .2)]
    assert isinstance(SIGNAL_GENERATORS['ReturnScore'](unit='ratio'), SignalGenerator)


def test_futures_strategy_publishes_contracts_and_portfolio_follows_mapping():
    universe = ['SHFE.rb%1', 'SHFE.cu%1']
    identities = {'SHFE.rb%1': FuturesIdentity('product', 'SHFE.rb', 'SHFE.rb2505', T),
                  'SHFE.cu%1': FuturesIdentity('product', 'SHFE.cu', 'SHFE.cu2503', T)}
    book = SnapshotBook()
    book.apply(snapshot({'SHFE.rb%1': .2, 'SHFE.cu%1': .1}, universe, identities=identities))
    assert [i.asset for i in book.snapshots['decision'].intents] == ['SHFE.rb2505', 'SHFE.cu2503']
    with pytest.raises(ValueError):
        PORTFOLIOS['EqualWeight']().compose(book.snapshots, as_of=T, universe=universe)
    mapped = mapped_universe(universe, identities, as_of=T)
    assert mapped == ['SHFE.rb2505', 'SHFE.cu2503']
    decision = PORTFOLIOS['EqualWeight']().compose(book.snapshots, as_of=T, universe=mapped)
    assert [(t.rank, t.asset, t.weight) for t in decision.targets] == [
        (1, 'SHFE.rb2505', .5), (2, 'SHFE.cu2503', .5)]
    rolled = FuturesIdentity('product', 'SHFE.cu', 'SHFE.cu2504', T)
    later = dict(identities, **{'SHFE.cu%1': rolled})
    assert mapped_universe(universe, later, as_of=T) == ['SHFE.rb2505', 'SHFE.cu2504']
    with pytest.raises(ValueError, match='missing'):
        mapped_universe(universe, {'SHFE.rb%1': identities['SHFE.rb%1']}, as_of=T)
    stale = FuturesIdentity('product', 'SHFE.rb', 'SHFE.rb2505', T - timedelta(days=1))
    for bad in ('SHFE.rb2505', FuturesIdentity('product', 'SHFE.rb', None, T), stale):
        partial = {'SHFE.rb%1': bad, 'SHFE.cu%1': identities['SHFE.cu%1']}
        with pytest.raises(ValueError, match='invalid or stale'):
            mapped_universe(universe, partial, as_of=T)
    with pytest.raises(TypeError):
        mapped_universe(universe, 'mapping', as_of=T)


def test_roles_reject_retired_or_unimplemented_selections():
    with pytest.raises(ValueError, match='no implementation'):
        PORTFOLIOS['EqualWeight'](conflict='net')
    with pytest.raises(ValueError):
        PORTFOLIOS['InverseVolatility']('risk', gross=float('inf'))
    with pytest.raises(ValueError):
        snapshot({'A': -.2, 'B': -.1}, POOL, granularity='asset', strategy_id='')
    with pytest.raises(TypeError):
        PORTFOLIOS['InverseVolatility']()
    snapshot_ = snapshot({'A': .3, 'B': .2}, POOL, granularity='asset')
    with pytest.raises(ValueError, match='underflow'):
        tiny = PORTFOLIOS['EqualWeight'](gross=5e-324)
        tiny.compose({'decision': snapshot_}, as_of=T, universe=POOL)
    assert 'SignTrend' not in STRATEGIES and set(STRATEGIES) == {
        'TopK', 'SelectAll', 'GEM', 'LongShort', 'FactorToWeight',
    }
