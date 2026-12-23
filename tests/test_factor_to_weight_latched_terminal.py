import json
import math

import pytest
from _ftw_fixtures import known_rows, session_dates, stamp, write_scores

from joseph_alpha.factor_to_weight import FactorToWeight
from joseph_alpha.forecasts import ExternalForecast

DAYS = session_dates(10)
CAP = "AU-expiry-cap"


class View:
    def __init__(self, rows):
        self.data = list(rows)

    def rows(self, capability):
        assert capability == CAP
        return self.data


def build(tmp_path, scores, mode, *, require_complete=False, config_events=None):
    fc = ExternalForecast(write_scores(tmp_path, known_rows(DAYS, scores)), model_id="m", horizon=5)
    st = FactorToWeight(
        "prediction", "sign", 3, {"AU": "AU"}, scheduling=mode, clock="AU-clock",
        terminal_capability=CAP if config_events is None else None,
        terminal_events=config_events, require_complete=require_complete,
    )
    st.plan(DAYS[1:6], DAYS[:1])
    st.bind_factors({"prediction": fc})
    return st


@pytest.mark.parametrize("mode", ["disjoint", "tranche"])
@pytest.mark.parametrize("cand_kind", ["available", "missing", "late", "blank"])
def test_view_terminal_latched_when_later_view_omits_it(tmp_path, mode, cand_kind):
    # hold=3, view expiry at e_idx=3 known at entry t=1, omitted from view at t=3
    scores = [0.03, 0.02, 0.99, 0.5]
    st = build(tmp_path, scores, mode)
    rows = known_rows(DAYS, scores)
    rows = [r for r in rows if r[0] != DAYS[2]]
    if cand_kind == "available":
        rows.append((DAYS[2], stamp(DAYS[2], 18).isoformat(), "AU", 0.99))
    elif cand_kind == "late":
        rows.append((DAYS[2], stamp(DAYS[3], 15, 1).isoformat(), "AU", 0.99))
    elif cand_kind == "blank":
        rows.append((DAYS[2], "", "AU", 0.99))
    fc = ExternalForecast(
        write_scores(tmp_path, rows, name=f"{mode}-{cand_kind}.csv"), model_id="m", horizon=5,
    )
    st.bind_factors({"prediction": fc})

    row = {"product": "AU", "exit_session": DAYS[3].isoformat(), "reason": "expiry"}
    view = View([row])
    w1 = st.decide(stamp(DAYS[1]), view)[0][1]
    w2 = st.decide(stamp(DAYS[2]), view)[0][1]
    view.data = []  # later view omits the expiry event
    out3 = st.decide(stamp(DAYS[3]), view)
    w3 = out3[0][1] if out3 else None

    assert w3 == 0.0, (mode, cand_kind, w1, w2, w3)
    if mode == "disjoint":
        assert [w1, w2, w3] == [1.0, 1.0, 0.0]
        assert st.decisions[-1]["inputs"]["completed_intervals"] == 2
    else:
        assert w1 == pytest.approx(1 / 3) and w2 == pytest.approx(2 / 3)
        inputs = st.decisions[-1]["inputs"]
        assert [w["completed_intervals"] for w in inputs["terminal_windows"]] == [2, 1]

    inputs = st.decisions[-1]["inputs"]
    assert inputs["partial"] is True and inputs["terminal_reason"] == "expiry"
    assert inputs["skipped"] is True and inputs["skip_reason"] == "expiry"
    assert math.isfinite(inputs["score"]) and inputs["score"] != 0.99
    assert inputs["signal_day"] != DAYS[2].isoformat()  # not candidate's signal day
    assert inputs["candidate_signal_day"] == DAYS[2].isoformat()
    assert inputs["available_at"]
    assert st.skipped_signals[-1]["reason"] == "expiry"
    assert st.skipped_signals[-1]["terminal_exit_session"] == DAYS[3].isoformat()
    assert json.loads(json.dumps(inputs)) == inputs


@pytest.mark.parametrize("mode", ["disjoint", "tranche"])
def test_later_earlier_view_terminal_supersedes_and_stays_latched(tmp_path, mode):
    st = build(tmp_path, [0.03, 0.02, 0.05, 0.04], mode)
    r_late = {"product": "AU", "exit_session": DAYS[4].isoformat(), "reason": "expiry"}
    r_early = {"product": "AU", "exit_session": DAYS[3].isoformat(), "reason": "expiry"}
    view = View([r_late])
    st.decide(stamp(DAYS[1]), view)
    view.data = [r_early]  # earlier terminal arrives at t=2
    st.decide(stamp(DAYS[2]), view)
    view.data = []  # both omitted later; earliest (DAYS[3]) must still bind
    w3 = st.decide(stamp(DAYS[3]), view)[0][1]
    assert w3 == 0.0
    inputs = st.decisions[-1]["inputs"]
    assert inputs["partial"] is True and inputs["terminal_exit_session"] == DAYS[3].isoformat()
    assert all(w["exit_session"] == DAYS[3].isoformat() for w in inputs["terminal_windows"])
    assert all(w["completed_intervals"] < 3 for w in inputs["terminal_windows"])


@pytest.mark.parametrize("mode", ["disjoint", "tranche"])
@pytest.mark.parametrize("cand_kind", ["missing", "late"])
def test_pure_flat_skip_still_fails_closed_on_bad_candidate_forecast(tmp_path, mode, cand_kind):
    rows = [(DAYS[1], stamp(DAYS[1], 18).isoformat(), "AU", 0.05)]
    if cand_kind == "late":
        rows.append((DAYS[2], stamp(DAYS[3], 15, 1).isoformat(), "AU", 0.07))
    fc = ExternalForecast(write_scores(tmp_path, rows), model_id="m", horizon=5)
    st = FactorToWeight(
        "prediction", "sign", 3, {"AU": "AU"}, scheduling=mode,
        terminal_events={"AU": (DAYS[3], "expiry")},
    )
    # no prior window open on DAYS[3]; candidate d_entry=3 has d_entry+1=4 > e_idx=3 (flat skip)
    st.plan([DAYS[3]], DAYS[:3])
    st.bind_factors({"prediction": fc})
    with pytest.raises(ValueError):
        st.decide(stamp(DAYS[3], 15), {})
    assert st.decisions == []
