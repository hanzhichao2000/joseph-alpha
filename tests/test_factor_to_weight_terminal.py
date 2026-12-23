from datetime import date

import pytest
from _ftw_fixtures import known_rows, session_dates, stamp, write_scores

from joseph_alpha.demands import Demand
from joseph_alpha.factor_to_weight import FactorToWeight
from joseph_alpha.forecasts import ExternalForecast

DAYS = session_dates(16)


class FakeView:
    def __init__(self, rows, capability):
        self._rows = rows
        self._capability = capability
        self.seen = []

    def rows(self, capability):
        self.seen.append(capability)
        assert capability == self._capability
        return self._rows


def build(tmp_path, *, cap=None, view_rows=None, **kwargs):
    fc_path = write_scores(tmp_path, known_rows(DAYS, [0.03, -0.04, 0.05, -0.06, 0.07]))
    fc = ExternalForecast(fc_path, model_id="m", horizon=5)
    params = {
        "factor": "prediction", "rule": "sign", "hold": 3,
        "instruments": {"AU": "AU"}, "clock": "AU-test-clock",
    }
    if cap is not None:
        params["terminal_capability"] = cap
    params.update(kwargs)
    st = FactorToWeight(**params)
    st.plan(DAYS[1:8], DAYS[:1])
    st.bind_factors({"prediction": fc})
    return st, FakeView(view_rows or [], cap) if cap else {}


def test_demand_frozen_and_demands_output(tmp_path):
    st, _ = build(tmp_path)
    assert isinstance(st, FactorToWeight)
    got = st.demands(DAYS[1], DAYS[8])
    assert all(isinstance(item, Demand) for item in got)
    assert set(got) == {Demand("AU-test-clock", day, "AU") for day in DAYS[1:8]}
    assert len(got) == len(DAYS[1:8])
    assert st.products == ("AU",)
    item = got[0]
    assert (item.clock, item.day, item.product) == ("AU-test-clock", DAYS[1], "AU")
    with pytest.raises(AttributeError):
        item.day = date(2030, 4, 9)  # type: ignore[misc]

    cap_st, _ = build(tmp_path, cap="AU-terminal-cap")
    cap_got = cap_st.demands(DAYS[1], DAYS[8])
    expected = {Demand("AU-test-clock", d, "AU") for d in DAYS[1:8]} | {
        Demand("AU-terminal-cap", d, "AU") for d in DAYS[1:8]
    }
    assert set(cap_got) == expected and len(cap_got) == len(expected)


def test_terminal_events_and_plan_validation(tmp_path):
    bad = FactorToWeight(
        "prediction", "sign", 3, {"AU": "AU"},
        terminal_events={"AU": (date(1999, 1, 4), "expiry")},
    )
    with pytest.raises(ValueError):
        bad.plan(DAYS[1:8], DAYS[:1])
    st2, _ = build(tmp_path)
    with pytest.raises(ValueError):
        st2.plan(DAYS[1:5], [])
    st3 = FactorToWeight(
        "p", "sign", 1, {"AU": "AU"}, terminal_events={"AU": DAYS[3]},
    )
    with pytest.raises((KeyError, ValueError)):
        st3.bind_factors({})
    assert st3.parameters()["terminal_events"]


def test_default_partial_window_opens_and_terminates_early(tmp_path):
    st, _ = build(tmp_path, terminal_events={"AU": (DAYS[3], "expiry")})
    w1 = st.decide(stamp(DAYS[1]), {})[0][1]
    assert w1 == 1.0 and st.skipped_signals == []
    assert st.decisions[-1]["inputs"].get("skipped") is not True
    w2 = st.decide(stamp(DAYS[2]), {})[0][1]
    assert w2 == 1.0 and st.skipped_signals == []
    w3 = st.decide(stamp(DAYS[3]), {})[0][1]
    assert w3 == 0.0
    t3 = st.decisions[-1]["inputs"]
    assert t3["terminal_reason"] == "expiry" and t3["partial"] is True
    assert t3["completed_intervals"] == 2 and t3["skipped"] is True
    assert len(st.skipped_signals) == 1
    assert st.skipped_signals[0]["reason"] == "expiry"
    assert st.skipped_signals[0]["terminal_exit_session"] == DAYS[3].isoformat()


def test_default_partial_window_tranche_contribution(tmp_path):
    path = write_scores(tmp_path, known_rows(DAYS, [0.03, 0.0, 0.0, 0.0]), name="tr.csv")
    fc = ExternalForecast(path, model_id="m", horizon=5)
    st = FactorToWeight(
        "prediction", "sign", 3, {"AU": "AU"}, scheduling="tranche",
        terminal_events={"AU": [(DAYS[3], "expiry")]},
    )
    st.plan(DAYS[1:5], DAYS[:1])
    st.bind_factors({"prediction": fc})
    got = [st.decide(stamp(DAYS[i]), {})[0][1] for i in (1, 2, 3)]
    assert got == pytest.approx([1 / 3, 1 / 3, 0.0], abs=1e-12)


def test_full_window_no_early_cut_and_terminal_normalization(tmp_path):
    st, _ = build(tmp_path, terminal_events={"AU": DAYS[4]})
    weights = [st.decide(stamp(DAYS[i]), {})[0][1] for i in (1, 2, 3)]
    assert weights == [1.0, 1.0, 1.0]
    assert all(d["inputs"].get("partial") is False for d in st.decisions[:3])
    assert all("terminal_reason" not in d["inputs"] for d in st.decisions[:3])
    assert st.decide(stamp(DAYS[4]), {})[0][1] == 0.0


def test_require_complete_opt_in_skips_and_allows(tmp_path):
    st, _ = build(
        tmp_path, require_complete=True, terminal_events={"AU": (DAYS[3], "expiry")},
    )
    out = st.decide(stamp(DAYS[1]), {})
    assert out == [("AU", 0.0)]
    assert len(st.skipped_signals) == 1 and st.skipped_signals[0]["reason"] == "expiry"
    inputs = st.decisions[0]["inputs"]
    assert inputs["skipped"] is True and inputs["terminal_reason"] == "expiry"

    full, _ = build(
        tmp_path, require_complete=True, terminal_events={"AU": (DAYS[4], "expiry")},
    )
    assert full.decide(stamp(DAYS[1]), {}) == [("AU", 1.0)]
    assert full.skipped_signals == []


def test_terminal_capability_view_rows_and_malformed(tmp_path):
    row = {"product": "AU", "exit_session": DAYS[3].isoformat(), "reason": "expiry"}
    st_cap, view_cap = build(
        tmp_path, cap="AU-terminal-cap", view_rows=[row], require_complete=True,
        terminal_events=None,
    )
    out = st_cap.decide(stamp(DAYS[1]), view_cap)
    assert out == [("AU", 0.0)]
    assert view_cap.seen == ["AU-terminal-cap"]

    for bad in (
        {"product": "AU", "exit_session": "not-a-date", "reason": "expiry"},
        {"product": "AU", "exit_session": DAYS[3].isoformat(), "reason": ""},
        {"product": "AU", "exit_session": DAYS[3].isoformat()},
        {"product": "AU", "exit_session": "1999-01-04", "reason": "expiry"},
        "not-a-mapping",
    ):
        st_bad, view_bad = build(
            tmp_path, cap="AU-terminal-cap", view_rows=[bad], terminal_events=None,
        )
        with pytest.raises(ValueError):
            st_bad.decide(stamp(DAYS[1]), view_bad)
        assert st_bad.decisions == [] and st_bad.skipped_signals == []
