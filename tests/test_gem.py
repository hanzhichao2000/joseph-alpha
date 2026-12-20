from datetime import UTC, datetime

import pytest

from joseph_alpha.components import GEM, PORTFOLIOS, STRATEGIES
from joseph_alpha.gem import GEM as GEM_CLASS
from joseph_alpha.signals import SignalValue

T = datetime(2024, 1, 31, tzinfo=UTC)
ROLES = {"us": "SPY", "international": "ACWX", "bonds": "AGG", "hurdle": "BIL"}
UNIVERSE = ["SPY", "ACWX", "AGG"]


def signal(us=.1, international=.2, bonds=-.1, hurdle=.05):
    return SignalValue(dict(zip(ROLES.values(), (us, international, bonds, hurdle))),
                       T, "score", "ratio")


@pytest.mark.parametrize("values, expected", [
    ((.1, .2, -.1, .05), "ACWX"),
    ((.1, .1, -.1, .05), "SPY"),
    ((.05, .2, -.1, .05), "AGG"),
    ((.04, .2, -.1, .05), "AGG"),
    ((-.1, -.2, -.3, -.15), "SPY"),
])
def test_us_gate_and_portfolio(values, expected):
    selector = STRATEGIES["GEM"]("score", 1, "us_gate", ROLES)
    snapshot = selector.publish(signal(*values), universe=UNIVERSE, strategy_id="gem",
                                granularity="asset")
    assert [(x.asset, x.direction, x.strength) for x in snapshot.intents] == [(expected, 1, 1.)]
    target = PORTFOLIOS["EqualWeight"]().compose({"gem": snapshot}, as_of=T, universe=UNIVERSE)
    assert [(x.asset, x.weight) for x in target.targets] == [(expected, 1.)]
    assert selector.auxiliary_instruments == ("BIL",)
    with pytest.raises(AttributeError):
        selector.auxiliary_instruments = ("AGG",)


def test_registration_class_path():
    assert GEM is GEM_CLASS is STRATEGIES["GEM"]
    assert GEM.__module__ == "joseph_alpha.gem"


def test_invalid_roles_and_incomplete_review():
    for roles in ({}, ROLES | {"hurdle": "SPY"}, ROLES | {"extra": "X"}):
        with pytest.raises(ValueError):
            GEM("score", 1, "us_gate", roles)
    with pytest.raises(ValueError):
        GEM("score", 1, "winner_gate", ROLES)
    selector = GEM("score", 1, "us_gate", ROLES)
    for missing in ROLES.values():
        values = dict(signal().values)
        del values[missing]
        with pytest.raises(ValueError, match="complete"):
            selector.publish(SignalValue(values, T, "score", "ratio"), universe=UNIVERSE,
                             strategy_id="gem")
    for universe in (["SPY", "ACWX"], UNIVERSE + ["BIL"]):
        with pytest.raises(ValueError):
            selector.publish(signal(), universe=universe, strategy_id="gem")
    with pytest.raises(ValueError):
        selector.publish(SignalValue(dict(signal().values), T, "other", "ratio"),
                         universe=UNIVERSE, strategy_id="gem")
    with pytest.raises(ValueError):
        selector.publish(signal(), universe=UNIVERSE, strategy_id="gem", identities={})
