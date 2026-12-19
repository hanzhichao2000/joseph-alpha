from datetime import UTC, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from joseph_alpha.components import PORTFOLIOS, SIGNAL_GENERATORS, STRATEGIES
from joseph_alpha.identity import FuturesIdentity as Identity
from joseph_alpha.signals import SnapshotBook, StrategyIntent, StrategySnapshot, topk_snapshot

NOW, DAY, POOL = datetime(2025, 1, 1, tzinfo=UTC), timedelta(1), ['A', 'B', 'C']
GENERATOR = SIGNAL_GENERATORS['ReturnScore'](unit='ratio')
STRATEGY = STRATEGIES['TopK']('trend', 2, 0, 5)


def publish(values, strategy=STRATEGY, source='strategy', universe=POOL, when=NOW, **keys):
    keys.setdefault('granularity', 'asset')
    signal = GENERATOR.generate(values, as_of=when, source='trend')
    return strategy.publish(signal, universe=universe, strategy_id=source, **keys)


def intent(source='s', asset='A', rank=1, direction=1, strength=1, when=NOW):
    return StrategyIntent(source, asset, rank, direction, strength, when)


def test_signal_snapshot_and_independent_allocators():
    snapshot = publish({'A': .3, 'B': .2, 'C': -.1})
    kept = [(i.source, i.asset, i.rank, i.direction, i.strength, i.as_of) for i in snapshot.intents]
    assert kept == [('strategy', 'A', 1, 1, .3, NOW), ('strategy', 'B', 2, 1, .2, NOW)]
    selected = [item.asset for item in snapshot.intents]
    assert PORTFOLIOS['EqualWeight']().allocate(selected, {}) == {'A': .5, 'B': .5}
    assert PORTFOLIOS['InverseVolatility']('risk').allocate(
        selected, {'A': .1, 'B': .2}) == pytest.approx({'A': 2 / 3, 'B': 1 / 3})
    other = STRATEGIES['TopK']('other', 2, 0, 5)
    for keys in ({'strategy': other}, {'source': ''}):
        with pytest.raises(ValueError):
            publish({'A': .3}, **keys)


def test_ties_follow_declared_universe_not_input_order():
    top3 = STRATEGIES['TopK']('trend', 3, 0, 5)
    first = publish({'A': .2, 'B': .2, 'C': .1}, top3, universe=['C', 'B', 'A'])
    second = publish({'C': .1, 'B': .2, 'A': .2}, top3, universe=['C', 'B', 'A'])
    assert [(i.asset, i.rank) for i in first.intents] == [('B', 1), ('A', 2), ('C', 3)]
    assert first.intents == second.intents
    scoped = publish({'Z': 9., 'B': .2, 'A': .1}, universe=['B', 'A'])
    assert [i.asset for i in scoped.intents] == ['B', 'A']
    assert top3.select({'A': .2, 'B': .2, 'C': .1}, granularity='asset') == ['A', 'B', 'C']
    for universe in (['A', 'A'], 'ABC', ['A', ''], {}):
        with pytest.raises(ValueError):
            publish({'A': .2}, universe=universe)


def test_negative_threshold_cannot_turn_scores_into_longs():
    signal = GENERATOR.generate({'A': -.2, 'B': -.4}, as_of=NOW, source='trend')
    negative = STRATEGIES['TopK']('trend', 2, -.5, 5)
    with pytest.raises(ValueError):
        negative.publish(signal, universe=POOL, strategy_id='s', granularity='asset')
    assert negative.select(signal.values, granularity='asset') == ['A', 'B']
    assert publish({'A': 0, 'B': -.4}).intents == ()


def test_silence_empty_replacement_and_sources():
    book = SnapshotBook()
    first, second = publish({'A': 1}, source='one'), publish({'A': 2}, source='two')
    book.apply(first)
    book.apply(second)
    book.apply(None)
    assert set(book.snapshots) == {'one', 'two'}
    assert [s.intents[0].asset for s in book.snapshots.values()] == ['A', 'A']
    book.apply(publish({}, source='one', when=NOW + timedelta(days=1)))
    assert book.snapshots['one'].intents == ()
    assert book.snapshots['two'] == second
    book.apply(publish({'B': 1}, source='two', when=NOW + timedelta(days=1)))
    assert [i.asset for i in book.snapshots['two'].intents] == ['B']


def test_invalid_signal_inputs():
    nan, naive = float('nan'), datetime(2025, 1, 1)
    bad = [({'A': nan}, NOW, 'trend'), ({'A': True}, NOW, 'trend'), ({'': 1}, NOW, 'trend'),
           ({'A': 1}, naive, 'trend'), ({'A': 1}, NOW, '')]
    for values, as_of, source in bad:
        with pytest.raises(ValueError):
            GENERATOR.generate(values, as_of=as_of, source=source)


def test_snapshot_order_and_utc_identity():
    book = SnapshotBook()
    good = StrategySnapshot('s', NOW, [intent()])
    book.apply(good)
    same_time = NOW.astimezone(timezone(timedelta(hours=8)))
    book.apply(StrategySnapshot('s', same_time, [intent(when=same_time)]))
    assert book.snapshots['s'] is good
    for bad in (StrategySnapshot('s', NOW - timedelta(seconds=1), ()),
                StrategySnapshot('s', same_time, ()),
                StrategySnapshot('s', same_time, [intent(strength=2)])):
        with pytest.raises(ValueError):
            book.apply(bad)
        assert book.snapshots['s'] is good
    book.apply(StrategySnapshot('other', NOW - timedelta(days=1), ()))
    assert book.snapshots['s'] is good


def test_snapshot_validation_and_copy():
    book, items = SnapshotBook(), [intent()]
    snapshot = StrategySnapshot('s', NOW, items)
    book.apply(snapshot)
    items.clear()
    assert snapshot.intents == (intent(),)
    def snap(source, when, *items):
        return StrategySnapshot(source, when, items)

    other = intent(asset='B', rank=2)
    bad = [lambda: intent(source=''), lambda: intent(asset=''), lambda: intent(rank=True),
           lambda: intent(rank=0), lambda: intent(rank=1.0), lambda: intent(direction=True),
           lambda: intent(direction=1.0), lambda: intent(direction=0), lambda: intent(strength=-1),
           lambda: intent(strength=float('nan')), lambda: intent(when=datetime(2025, 1, 1)),
           lambda: snap('', NOW), lambda: snap('s', datetime(2025, 1, 1)),
           lambda: snap('s', NOW, intent(), intent()), lambda: snap('s', NOW, other),
           lambda: snap('s', NOW, other, intent()), lambda: snap('s', NOW, object()),
           lambda: snap('s', NOW, intent(asset='B', rank=1), other),
           lambda: snap('s', NOW, intent(), intent(asset='B', rank=3)),
           lambda: snap('other', NOW, intent()), lambda: object(),
           lambda: snap('s', NOW + timedelta(seconds=1), intent())]
    for make in bad:
        with pytest.raises((ValueError, TypeError)):
            book.apply(make())
        assert book.snapshots['s'] is snapshot


def test_explicit_futures_identity_alignment():
    identities = {
        'product': Identity('product', 'P', 'P1', NOW),
        'alias': Identity('contract', 'P', 'P1', NOW),
        'other': Identity('product', 'Q', 'Q1', NOW),
    }
    universe = ['product', 'alias', 'other']
    keys = {'strategy_id': 's', 'granularity': None}
    values = {'product': .2, 'alias': .2, 'other': .1}
    signal = GENERATOR.generate(values, as_of=NOW, source='trend')
    result = topk_snapshot(STRATEGY, signal, universe=universe, identities=identities, **keys)
    assert [(i.asset, i.rank, i.strength) for i in result.intents] == [('P1', 1, .2), ('Q1', 2, .1)]
    with pytest.raises(ValueError):
        topk_snapshot(STRATEGY, signal, universe=universe, **keys)
    stale = dict(identities, alias=Identity('contract', 'P', 'P1', NOW - DAY))
    cases = ((dict(values, alias=.3), identities), (values, stale), ({'alias': .2}, {}))
    for scores, mapping in cases:
        signal = GENERATOR.generate(scores, as_of=NOW, source='trend')
        with pytest.raises(ValueError):
            topk_snapshot(STRATEGY, signal, universe=universe, identities=mapping, **keys)
    all_tied = GENERATOR.generate(values | {'alias': .2, 'other': .2}, as_of=NOW, source='trend')
    for order, expected in ((universe, ['P1', 'Q1']), (universe[::-1], ['Q1', 'P1']),
                            (['alias', 'other', 'product'], ['P1', 'Q1'])):
        tied = topk_snapshot(STRATEGY, all_tied, universe=order, identities=identities, **keys)
        assert [i.asset for i in tied.intents] == expected


def test_snapshot_order_during_clock_fold_and_zone_representation():
    zone = ZoneInfo('America/New_York')
    early = datetime(2025, 11, 2, 1, 30, tzinfo=zone, fold=0)
    late = early.replace(fold=1)
    book = SnapshotBook()
    current = StrategySnapshot('s', late, (intent(when=late),))
    book.apply(current)
    with pytest.raises(ValueError):
        book.apply(StrategySnapshot('s', early, ()))
    with pytest.raises(ValueError):
        StrategySnapshot('s', late, (intent(when=late + timedelta(seconds=1)),))
    instant = late.astimezone(UTC)
    book.apply(StrategySnapshot('s', instant, (intent(when=instant),)))
    assert book.snapshots['s'] is current
    shifted = instant.astimezone(timezone(timedelta(hours=8)))
    kept = StrategySnapshot('s', instant, (intent(when=shifted),)).intents[0].as_of.utcoffset()
    assert kept == shifted.utcoffset()


def test_identity_alignment_compares_utc_instants_and_rejects_mixing():
    universe = ['product', 'alias']
    shifted = NOW.astimezone(timezone(timedelta(hours=8)))
    identities = {'product': Identity('product', 'P', 'P1', shifted),
                  'alias': Identity('contract', 'P', 'P1', NOW)}
    signal = GENERATOR.generate({'product': .2, 'alias': .2}, as_of=NOW, source='trend')
    keys = {'strategy_id': 's', 'universe': universe, 'identities': identities}
    result = topk_snapshot(STRATEGY, signal, **keys)
    assert (result.as_of, [(i.asset, i.strength) for i in result.intents]) == (NOW, [('P1', .2)])
    mixed = {'strategy_id': 's', 'universe': universe, 'granularity': 'asset',
             'identities': identities}
    with pytest.raises(ValueError):
        topk_snapshot(STRATEGY, signal, **mixed)
