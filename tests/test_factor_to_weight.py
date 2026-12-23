from datetime import date

import pytest
from _ftw_fixtures import known_rows, make_strategy, session_dates, stamp, write_scores

from joseph_alpha import WeightStrategy
from joseph_alpha.components import STRATEGIES
from joseph_alpha.factor_to_weight import FactorToWeight
from joseph_alpha.forecasts import ExternalForecast

DAYS = session_dates(16)


def forecast(tmp_path, scores, symbols=("AU",)):
    path = write_scores(tmp_path, known_rows(DAYS, scores, symbols))
    return ExternalForecast(path, model_id="m", horizon=5)


def test_registered_and_weight_strategy_contract():
    assert STRATEGIES["FactorToWeight"] is FactorToWeight
    assert issubclass(FactorToWeight, WeightStrategy)
    assert "build_targets" not in FactorToWeight.__dict__


@pytest.mark.parametrize("hold", [0, -1, True, 1.5, "1"])
def test_invalid_hold_rejected_before_read(hold):
    with pytest.raises(ValueError):
        FactorToWeight("missing-file.csv", "sign", hold, {"AU": "AU"})


def test_unknown_rule_before_file_read():
    with pytest.raises(ValueError, match="not_a_rule"):
        FactorToWeight(
            "/nonexistent/does-not-exist.csv", "not_a_rule", 1, {"AU": "AU"},
        )


@pytest.mark.parametrize(
    "override,match",
    [
        ({"scheduling": "overlap"}, "scheduling"),
        ({"decision_timing": "next_open"}, "same_close"),
        ({"decision_timing": "open"}, "same_close"),
        ({"require_complete": "yes"}, "require_complete"),
        ({"require_complete": 1}, "require_complete"),
        ({"units": 0}, "units"),
        ({"units": float("nan")}, "units"),
        ({"units": -2}, "units"),
        ({"tranche": 0}, "tranche"),
        ({"tranche": 1.5}, "tranche"),
        ({"tranche": -0.1}, "tranche"),
        ({"strength_scale": 0}, "strength_scale"),
        ({"quantile_lookback": 0}, "quantile_lookback"),
        ({"quantiles": (0.8, 0.2)}, "quantiles"),
        ({"quantiles": (0.1, 1.2)}, "quantiles"),
        ({"instruments": {"AU-RB": ("AU", "RB")}}, "instruments"),
        ({"instruments": {"AU": ("AU", "RB")}}, "instruments"),
        ({"instruments": {"AU": ""}}, "instruments"),
        ({"instruments": {"a": "AU", "b": "AU"}}, "instruments"),
        ({"instruments": {}}, "instruments"),
        ({"factor": ""}, "factor"),
        ({"terminal_capability": " "}, "terminal_capability"),
        ({"terminal_events": {"RB": "2030-04-05"}}, "terminal_events"),
        ({"terminal_events": {"AU": (date(2030, 4, 5), "")}}, "terminal_events"),
    ],
)
def test_invalid_constructor_options(tmp_path, override, match):
    params = {"factor": "unused.csv", "rule": "sign", "hold": 1, "instruments": {"AU": "AU"}}
    params.update(override)
    with pytest.raises(ValueError, match=match):
        FactorToWeight(**params)


def test_removed_terminal_policy_kwargs_rejected():
    for key in ("entry_policy", "allow_partial"):
        with pytest.raises(TypeError):
            FactorToWeight("x", "sign", 1, {"AU": "AU"}, **{key: "open"})


def test_canonical_rules_and_alias(tmp_path):
    scores = [0.0, 0.05, -0.04, 0.02, -0.01, 0.03]
    cases = [
        ("sign", 1.0, None, [0.0, 1.0, -1.0, 1.0]),
        ("long_short", 1.0, None, [0.0, 1.0, -1.0, 1.0]),
        ("long_only", 1.0, None, [0.0, 1.0, 0.0, 1.0]),
        ("strength", 1.0, 0.02, [0.0, 1.0, -1.0, 1.0]),
        ("always_long", 1.0, None, [1.0, 1.0, 1.0, 1.0]),
    ]
    for rule, scale, strength_scale, expected in cases:
        fc = forecast(tmp_path, scores)
        kw = {} if strength_scale is None else {"strength_scale": strength_scale}
        st = make_strategy(fc, DAYS[1:5], DAYS[:1], rule=rule, **kw)
        got = [
            st.decide(stamp(DAYS[i], 15), {})[0][1] for i in range(1, 5)
        ]
        assert got == expected, (rule, got)
        assert [d["inputs"]["rule"] for d in st.decisions] == [
            "sign" if rule == "long_short" else rule
        ] * 4


def test_strength_unclipped_middle(tmp_path):
    fc = forecast(tmp_path, [0.0, 0.01])
    st = make_strategy(fc, DAYS[1:3], DAYS[:1], rule="strength", strength_scale=0.02)
    assert st.decide(stamp(DAYS[2]), {}) == [("AU", 0.5)]


def test_symbol_alias_decouples_from_product(tmp_path):
    fc = forecast(tmp_path, [0.03], symbols=("AU_spot_proxy",))
    st = make_strategy(
        fc, DAYS[1:2], DAYS[:1], instruments={"AU_spot_proxy": "AU"}, factor="prediction",
    )
    out = st.decide(stamp(DAYS[1]), {})
    assert out == [("AU", 1.0)]
    assert st.decisions[0]["symbol"] == "AU"
    assert st.decisions[0]["inputs"]["signal_day"] == DAYS[0].isoformat()


def test_disjoint_changing_sign_and_zero_slot(tmp_path):
    scores = [0.03, -0.04, 0.05, -0.06, 0.07]
    st = make_strategy(forecast(tmp_path, scores), DAYS[1:6], DAYS[:1], hold=3)
    got = [st.decide(stamp(DAYS[i]), {})[0][1] for i in range(1, 6)]
    assert got == [1.0, 1.0, 1.0, -1.0, -1.0]
    assert [d["inputs"]["held"] for d in st.decisions] == [
        False, True, True, False, True,
    ]

    zero_slot = make_strategy(
        forecast(tmp_path, [-0.02, 0.05, 0.04, 0.06, 0.08]),
        DAYS[1:5], DAYS[:1], rule="long_only", hold=3,
    )
    lo_weights = [zero_slot.decide(stamp(DAYS[i]), {})[0][1] for i in range(1, 5)]
    assert lo_weights == [0.0, 0.0, 0.0, 1.0]


def test_tranche_changing_sign_and_hold_one(tmp_path):
    scores = [0.03, -0.04, 0.05, -0.06, 0.07]
    tr = make_strategy(
        forecast(tmp_path, scores), DAYS[1:6], DAYS[:1],
        rule="sign", scheduling="tranche", hold=3,
    )
    got = [tr.decide(stamp(DAYS[i]), {})[0][1] for i in range(1, 6)]
    expected = [1 / 3, 0.0, 1 / 3, -1 / 3, 1 / 3]
    assert got == pytest.approx(expected, abs=1e-12)
    for scheduling in ("disjoint", "tranche"):
        daily = make_strategy(
            forecast(tmp_path, scores), DAYS[1:5], DAYS[:1],
            rule="sign", scheduling=scheduling, hold=1,
        )
        daily_got = [daily.decide(stamp(DAYS[i]), {})[0][1] for i in range(1, 5)]
        assert daily_got == [1.0, -1.0, 1.0, -1.0]


def test_hold_five_spot_check_and_units_multiplier(tmp_path):
    scores = [0.03, -0.04, 0.05, -0.06, 0.07, -0.08, 0.09]
    st = make_strategy(
        forecast(tmp_path, scores), DAYS[1:9], DAYS[:1], rule="sign", hold=5, units=0.5,
    )
    got = [st.decide(stamp(DAYS[i]), {})[0][1] for i in range(1, 9)]
    assert got == [0.5, 0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5]


def test_decisions_ordered_and_provenance(tmp_path):
    fc = forecast(tmp_path, [0.03, -0.02], symbols=("AU", "RB"))
    st = make_strategy(
        fc, DAYS[1:3], DAYS[:1], instruments={"RB": "RB", "AU": "AU"}, hold=1,
    )
    first = st.decide(stamp(DAYS[1]), {})
    assert first == [("RB", -1.0), ("AU", 1.0)]
    assert len(st.decisions) == 2 and st.decisions[0]["weight"] == -1.0
    again = st.decide(stamp(DAYS[1]), {})
    assert again == [] and len(st.decisions) == 2
    inputs = st.decisions[0]["inputs"]
    assert inputs["fold"] == "f1" and inputs["assumed"] is False and inputs["assumption"] is None
    assert inputs["available_at"] == fc.at(DAYS[0], "RB", stamp(DAYS[1])).available_at.isoformat()
    assert inputs["sha256"] == fc.sha256 and inputs["model_id"] == "m"
