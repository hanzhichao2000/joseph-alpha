import pytest

from joseph_alpha.components import FACTORS, PORTFOLIOS, STRATEGIES


def test_plugins_compose():
    momentum = FACTORS["Momentum"](lookback=2)
    vol = FACTORS["Volatility"](lookback=2)
    strategy = STRATEGIES["TopK"]("momentum", 2, .05, 5)
    closes = {"A": [100., 110., 120.], "B": [100., 105., 110.], "C": [100., 99., 98.]}
    scores = {asset: momentum.compute(prices) for asset, prices in closes.items()}
    selected = strategy.select(scores, granularity="asset")
    vols = {asset: vol.compute(closes[asset]) for asset in selected}
    assert selected == ["A", "B"]
    assert (strategy.factor, strategy.k, strategy.threshold, strategy.rebalance_interval) == (
        "momentum", 2, .05, 5
    )
    equal = PORTFOLIOS["EqualWeight"]()
    inverse = PORTFOLIOS["InverseVolatility"]("vol")
    assert equal.factor is None and inverse.factor == "vol"
    assert equal.allocate(selected, {}) == {"A": .5, "B": .5}
    assert sum(inverse.allocate(selected, vols).values()) == pytest.approx(1.)
    assert strategy.select({"A": .05, "B": .1, "C": .1}, granularity="asset") == ["B", "C"]
    assert equal.allocate([], {}) == {}


@pytest.mark.parametrize("cls, lookback", [("Momentum", 0), ("Momentum", True),
                                           ("Volatility", 1)])
def test_invalid_lookback(cls, lookback):
    with pytest.raises(ValueError):
        FACTORS[cls](lookback)


def test_invalid_component_inputs():
    with pytest.raises(ValueError):
        FACTORS["Momentum"](2).compute([1., 2.])
    with pytest.raises(ValueError):
        FACTORS["Volatility"](2).compute([1., 0., 2.])
    for args in [("", 1, 0., 1), ("m", True, 0., 1), ("m", 1, float("nan"), 1),
                 ("m", 1, 0., 0)]:
        with pytest.raises(ValueError):
            STRATEGIES["TopK"](*args)
    with pytest.raises(ValueError):
        STRATEGIES["TopK"]("m", 1, 0., 1).select({"A": True}, granularity="asset")
    with pytest.raises(ValueError):
        PORTFOLIOS["InverseVolatility"]("vol").allocate(["A"], {})
    with pytest.raises(ValueError):
        PORTFOLIOS["InverseVolatility"]("")


def test_threshold_does_not_round_distinct_scores_into_a_tie():
    assert STRATEGIES["TopK"]("m", 1, -1, 1).select({"A": 0.0, "B": 1e-17}, granularity="asset") == ["B"]
