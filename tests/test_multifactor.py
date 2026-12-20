"""Small, deterministic checks of the logical product handoff."""

from datetime import UTC, datetime, timedelta
from math import sqrt

import pytest

from joseph_alpha.components import FACTORS, PORTFOLIOS, SIGNAL_GENERATORS, STRATEGIES
from joseph_alpha.multifactor import Carry, LongShort, MeanFactorRank, Skew

T = datetime(2024, 1, 1, tzinfo=UTC)
POOL = [f"product{i}" for i in range(12)]


@pytest.mark.parametrize(
    "factor,inputs,anchor,expected",
    [
        (Carry(), [(120.0, 100.0), None, (90.0, 100.0)], 0, 0.2),
        # Returns 0, 0, 1 have adjusted sample skew sqrt(3).
        (Skew(3), [1.0, 1.0, 1.0, 2.0, None, 5.0, 5.0, 5.0, 5.0], 3, sqrt(3)),
    ],
)
def test_prefix_parity_with_independent_anchors(factor, inputs, anchor, expected):
    events = [(T + timedelta(days=i), x) for i, x in enumerate(inputs)]
    observations = factor.batch(events)
    assert observations == factor.incremental(events)
    assert observations[anchor].value == pytest.approx(expected, rel=1e-13, abs=1e-14)
    assert observations[anchor + 1].reason == "missing_input"
    assert observations[-1].value == pytest.approx(-0.1 if anchor == 0 else 0.0)
    first, second = factor.stream(), factor.stream()
    for i, event in enumerate(events):
        assert first.update(*event) == factor.batch(events[: i + 1])[-1] == observations[i]
        assert second.update(*event) == observations[i]
        assert observations[i].as_of == event[0]
    with pytest.raises(ValueError, match="source_order_violation"):
        first.update(*events[0])
    assert factor.batch(events[:-1] + [(events[-1][0], None)])[:-1] == observations[:-1]


def test_skew_and_carry_input_guards():
    assert FACTORS["Skew"] is Skew and FACTORS["Carry"] is Carry
    assert Skew(3).compute([1.0, 2.0, 2.0, 1.0]) > 0
    for invalid in (2, True, 3.5):
        with pytest.raises(ValueError):
            Skew(invalid)
    with pytest.raises(ValueError):
        Skew(3, output="negative")
    for invalid in ([1.0, 0.0], [2.0], [1.0, 2.0, 3.0], [1.0, float("inf")], [1.0, False]):
        with pytest.raises(ValueError):
            Carry().compute(invalid)
    with pytest.raises(ValueError):
        Skew(3).compute([1.0, 2.0, 0.0, 1.0])


def test_common_intersection_and_single_inversion_before_average_ties():
    assert SIGNAL_GENERATORS["MeanFactorRank"] is MeanFactorRank
    score = MeanFactorRank(invert=["skew"]).generate(
        {"trend": {"L": 1, "S": 1, "X": 0}, "skew": {"L": -1, "S": 1, "X": None}},
        as_of=T,
        source="score",
    )
    assert score.values == {"L": 1.75, "S": 1.25}
    assert score.unit == "mean_rank"


def test_four_factor_decision_from_first_ready_close_and_signed_allocation():
    assert STRATEGIES["LongShort"] is LongShort
    series = [1.0] * 252 + [1.1]
    long, short = FACTORS["Momentum"](230), FACTORS["Momentum"](20)
    skew = Skew(252)
    stream = skew.stream()
    for i, close in enumerate(series):
        point = stream.update(T + timedelta(days=i), close)
        assert point.reason == ("warmup" if i < 252 else None)
    columns = {
        "long_mom": dict.fromkeys(POOL, long.compute(series[-231:])),
        "short_mom": dict.fromkeys(POOL, short.compute(series[-21:])),
        "carry": {key: Carry().compute((12.0 - i, 10.0)) for i, key in enumerate(POOL)},
        "skew": dict.fromkeys(POOL, point.value),
    }
    signal = MeanFactorRank(invert=["skew"]).generate(columns, as_of=point.as_of, source="score")
    decision = LongShort(10, 5).publish(
        signal, universe=POOL, strategy_id="basket", as_of=point.as_of
    )
    weights = (
        PORTFOLIOS["EqualWeight"](gross=0.8)
        .compose({"basket": decision}, universe=POOL, as_of=point.as_of)
        .targets
    )
    assert [t.asset for t in weights] == POOL[:5] + POOL[-5:]
    assert [t.weight for t in weights] == pytest.approx([0.08] * 5 + [-0.08] * 5)
    assert all(t.contributions[0].source == "basket" for t in weights)


def test_insufficient_evidence_and_incompatible_input_are_rejected():
    rank = MeanFactorRank(invert=["skew"])
    for invalid in (
        {},
        {"x": {}},
        {"skew": {"a": 1}, "x": {}},
        {"skew": {"a": True}},
        {"skew": {"a": float("nan")}},
    ):
        with pytest.raises(ValueError):
            rank.generate(invalid, as_of=T, source="score")
    with pytest.raises(ValueError):
        MeanFactorRank(invert=["skew", "skew"])
    with pytest.raises(ValueError):
        LongShort(9, 5)
    scores = dict.fromkeys(reversed(POOL), 1.0)
    scores.update(dict.fromkeys(POOL[-3:], None))
    signal = rank.generate({"skew": scores}, as_of=T, source="score")
    with pytest.raises(ValueError, match="found 9"):
        LongShort(10, 5).publish(signal, universe=POOL, strategy_id="basket")
    strategy = LongShort(8, 4)
    result = strategy.publish(signal, universe=POOL, strategy_id="basket")
    assert [i.asset for i in result.intents] == POOL[:4] + POOL[5:9]
    with pytest.raises(ValueError, match="current"):
        strategy.publish(signal, universe=POOL, strategy_id="basket", as_of=T + timedelta(days=1))
    for scope in (POOL[1:], POOL + POOL):
        with pytest.raises(ValueError):
            strategy.publish(signal, universe=scope, strategy_id="basket")
