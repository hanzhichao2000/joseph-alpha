from datetime import UTC, datetime, timedelta
from math import sqrt

import pytest

from joseph_alpha.components import FACTORS, PORTFOLIOS, STRATEGIES
from joseph_alpha.signals import SignalValue

T = datetime(2024, 1, 1, tzinfo=UTC)


def test_select_all_clock_and_score():
    selector = STRATEGIES["SelectAll"](rebalance_interval=5)
    snap = selector.publish(None, as_of=T, universe=["B", "A"], strategy_id="s", granularity="asset")
    assert [i.asset for i in snap.intents] == ["B", "A"]
    equal = PORTFOLIOS["EqualWeight"]().compose({"s": snap}, as_of=T, universe=["B", "A"])
    assert [t.weight for t in equal.targets] == pytest.approx([.5, .5])
    inverse = PORTFOLIOS["InverseVolatility"]("risk").compose(
        {"s": snap}, as_of=T, universe=["B", "A"], risk={"B": .1, "A": .2})
    assert [t.weight for t in inverse.targets] == pytest.approx([2 / 3, 1 / 3])
    bound = STRATEGIES["SelectAll"](factor="trend")
    score = SignalValue({"A": 0., "B": -1.}, T, "trend", "ratio")
    assert [i.asset for i in bound.publish(score, universe=["B", "A", "C"], strategy_id="s").intents] == ["B", "A"]
    with pytest.raises(ValueError):
        bound.publish(None, universe=["A"], strategy_id="s")
    with pytest.raises(ValueError):
        bound.publish(SignalValue({}, T, "wrong", "ratio"), universe=["A"], strategy_id="s")
    with pytest.raises(ValueError):
        selector.publish(None, as_of=T.replace(tzinfo=None), universe=["A"], strategy_id="s")
    with pytest.raises(TypeError):
        STRATEGIES["TopK"](k=1, threshold=0, rebalance_interval=1)


@pytest.mark.parametrize("name, expected", [("Momentum", .1), ("Volatility", sqrt(.005))])
def test_prefixes_and_isolation(name, expected):
    factor = FACTORS[name](lookback=2)
    rows = [(T + timedelta(days=i), v) for i, v in enumerate([100., 110., 110., None, 100., 110., 110.])]
    batch = factor.batch(rows)
    stream = factor.stream()
    assert [stream.update(*row) for row in rows] == batch
    assert batch[2].value == pytest.approx(expected, abs=1e-15)
    assert batch[3].reason == "missing_input"
    assert batch[4].reason == "warmup"
    for i in range(len(rows)):
        assert factor.incremental(rows[:i + 1])[-1] == batch[i]
    assert factor.batch(rows[:3]) == factor.batch(rows[:3] + [(T + timedelta(days=3), 200.)])[:3]
    other = FACTORS[name](lookback=2)
    assert other.incremental(rows[:3]) == batch[:3]
    assert factor.incremental(rows[:3]) == batch[:3]
    with pytest.raises(ValueError, match="source_order_violation"):
        factor.batch([rows[1], rows[0]])


def test_interleaved_streams_are_independent():
    factor = FACTORS["Momentum"](lookback=2)
    left, right = factor.stream(), factor.stream()
    left_results, right_results = [], []
    for i, (a, b) in enumerate(zip([100., 110., 120.], [10., 20., 10.], strict=True)):
        when = T + timedelta(days=i)
        left_results.append(left.update(when, a))
        right_results.append(right.update(when, b))
    assert left_results[-1].value == pytest.approx(.2)
    assert right_results[-1].value == pytest.approx(0.)
    assert factor.stream().update(T, 100.).reason == "warmup"


def test_strategy_role_common_and_clock_calls():
    from joseph_alpha.roles import ClockSnapshotStrategy, SnapshotStrategy

    selector = STRATEGIES["SelectAll"](factor="trend")
    assert isinstance(selector, SnapshotStrategy)
    signal = SignalValue({"A": 0.}, T, "trend", "ratio")
    assert selector.publish(signal, universe=["A"], strategy_id="s", granularity="asset",
                            identities=None).intents[0].asset == "A"
    clock = STRATEGIES["SelectAll"]()
    assert isinstance(clock, ClockSnapshotStrategy)
    assert clock.accepts_no_signal is True
    assert clock.publish(None, universe=["A"], strategy_id="s", as_of=T,
                         granularity="asset", identities=None).intents[0].asset == "A"
    for granularity in ("product", "contract", "other"):
        with pytest.raises(ValueError, match="asset granularity"):
            clock.publish(None, universe=["A"], strategy_id="s", as_of=T,
                          granularity=granularity)
    with pytest.raises(ValueError, match="does not support futures identities"):
        clock.publish(None, universe=["A"], strategy_id="s", as_of=T, identities={})
    with pytest.raises(ValueError, match="does not support futures identities"):
        selector.publish(signal, universe=["A"], strategy_id="s", identities={})


def test_empty_runtime_members_and_contribution_replacement():
    from joseph_alpha.signals import SnapshotBook

    clock = STRATEGIES["SelectAll"]()
    scored = STRATEGIES["SelectAll"]("trend")
    topk = STRATEGIES["TopK"]("trend", 1, 0., 1)
    signal = SignalValue({"A": .1}, T, "trend", "ratio")
    earlier = T - timedelta(days=1)
    book = SnapshotBook()
    book.apply(clock.publish(None, as_of=earlier, universe=["A"], strategy_id="s"))
    book.apply(clock.publish(None, as_of=earlier, universe=["B"], strategy_id="other"))
    empty = clock.publish(None, as_of=T, universe=[], strategy_id="s", granularity="asset")
    assert empty.source == "s" and empty.as_of == T and empty.intents == ()
    assert scored.publish(signal, universe=[], strategy_id="s").intents == ()
    assert topk.publish(signal, universe=[], strategy_id="s", granularity="asset").intents == ()
    assert topk.select({"A": .1}, universe=[], granularity="asset") == []
    book.apply(empty)
    for portfolio in (PORTFOLIOS["EqualWeight"](), PORTFOLIOS["InverseVolatility"]("risk")):
        only_empty = portfolio.compose({"s": empty}, as_of=T, universe=["A", "B"])
        assert only_empty.targets == ()
        combined = portfolio.compose(book.snapshots, as_of=T, universe=["A", "B"],
                                     risk={"B": .2})
        assert [target.asset for target in combined.targets] == ["B"]
        assert [c.source for c in combined.targets[0].contributions] == ["other"]
        with pytest.raises(ValueError):
            portfolio.compose({"s": empty}, as_of=T, universe=[])
    for bad in ("", None, [""]):
        with pytest.raises((TypeError, ValueError)):
            clock.publish(None, as_of=T, universe=bad, strategy_id="s")
    with pytest.raises(ValueError, match="required signal"):
        scored.publish(None, universe=[], strategy_id="s")
    with pytest.raises(ValueError, match="required signal"):
        topk.publish(None, universe=[], strategy_id="s", granularity="asset")
    with pytest.raises(ValueError):
        clock.publish(None, as_of=T.replace(tzinfo=None), universe=[], strategy_id="s")
    with pytest.raises(ValueError):
        scored.publish(SignalValue({}, T, "wrong", "ratio"), universe=[], strategy_id="s")
    with pytest.raises(ValueError):
        topk.publish(signal, universe=[], strategy_id="s", granularity="invalid")
