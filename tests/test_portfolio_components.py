import math

import pytest

from joseph_alpha.factors import momentum, volatility
from joseph_alpha.portfolio import equal_weight, inverse_volatility_weight, positive_top_k


def test_factors_and_portfolio_compose():
    closes = {"A": [100., 110., 120.], "B": [100., 105., 110.], "C": [100., 99., 98.]}
    scores = [(asset, momentum(prices)) for asset, prices in closes.items()]
    selected = positive_top_k(scores, 2, granularity="asset")
    assert selected == ["A", "B"]
    assert equal_weight(selected) == {"A": .5, "B": .5}
    weights = inverse_volatility_weight(selected, {a: volatility(closes[a]) for a in selected})
    assert sum(weights.values()) == pytest.approx(1)
    assert weights["B"] > weights["A"]
    assert equal_weight(positive_top_k(scores, 1, granularity="asset")) == {"A": 1.}
    assert momentum([100., 120.]) == pytest.approx(.2)
    assert volatility([100., 110., 110.]) == pytest.approx(math.sqrt(.005))


def test_selection_ties_shortfall_and_cash():
    assert positive_top_k([("B", .2), ("A", .2), ("C", 0)], 5, granularity="asset") == ["B", "A"]
    assert equal_weight(positive_top_k([("A", -1)], 2, granularity="asset")) == {}
    assert inverse_volatility_weight([], {}) == {}
    assert inverse_volatility_weight(["A", "B"], {"A": 1., "B": 2.}) == pytest.approx(
        {"A": 2 / 3, "B": 1 / 3}
    )


@pytest.mark.parametrize("closes", [[], [1.], [1., None], [1., float('nan')], [1., 0.]])
def test_missing_or_invalid_prices_rejected(closes):
    with pytest.raises(ValueError):
        momentum(closes)


def test_invalid_inputs_are_not_silently_dropped():
    with pytest.raises(ValueError):
        volatility([1., 2.])
    with pytest.raises(ValueError):
        positive_top_k([("A", 1.), ("A", 2.)], 2)
    with pytest.raises(ValueError):
        positive_top_k([("A", float('nan'))], 1)
    with pytest.raises(ValueError):
        positive_top_k([], 0)
    for values in ({}, {"A": 0.}, {"A": float('nan')}):
        with pytest.raises(ValueError):
            inverse_volatility_weight(["A"], values)
