import json
import math

import pytest
from _ftw_fixtures import known_rows, session_dates, stamp, write_scores

from joseph_alpha.factor_to_weight import FactorToWeight
from joseph_alpha.forecasts import ExternalForecast

DAYS = session_dates(12)


def make(tmp_path, scores, *, scheduling="disjoint", exit_day, require_complete=False, rows_override=None):
    rows = known_rows(DAYS, scores) if rows_override is None else rows_override
    fc = ExternalForecast(write_scores(tmp_path, rows), model_id="m", horizon=5)
    st = FactorToWeight(
        "prediction", "sign", 3, {"AU": "AU"}, scheduling=scheduling,
        terminal_events={"AU": (exit_day, "expiry")}, require_complete=require_complete,
    )
    st.plan(DAYS[1:6], DAYS[:1])
    st.bind_factors({"prediction": fc})
    return st


def test_tranche_single_partial_window_provenance(tmp_path):
    st = make(tmp_path, [0.03, 0.0, 0.0, 0.0], scheduling="tranche", exit_day=DAYS[2])
    w1 = st.decide(stamp(DAYS[1]), {})[0][1]
    assert w1 == pytest.approx(1 / 3)
    assert st.decisions[-1]["inputs"]["partial"] is False
    w2 = st.decide(stamp(DAYS[2]), {})[0][1]
    assert w2 == 0.0
    inputs = st.decisions[-1]["inputs"]
    assert inputs["partial"] is True and inputs["completed_intervals"] == 1
    assert inputs["terminal_reason"] == "expiry" and inputs["skipped"] is True
    term_windows = inputs["terminal_windows"]
    assert len(term_windows) == 1
    tw = term_windows[0]
    assert tw["completed_intervals"] == 1 and tw["partial"] is True
    assert tw["signal_day"] == DAYS[0].isoformat() and tw["terminal_reason"] == "expiry"
    assert tw["entry_session"] == DAYS[1].isoformat() and tw["exit_session"] == DAYS[2].isoformat()
    assert json.loads(json.dumps(inputs)) == inputs


def test_tranche_overlapping_partial_windows_provenance(tmp_path):
    # hold=3, e_idx=3: windows entered at indices 1 and 2 cut at terminal with 2 and 1 intervals
    st = make(tmp_path, [0.03, 0.05, 0.01, -0.02], scheduling="tranche", exit_day=DAYS[3])
    got = [st.decide(stamp(DAYS[i]), {})[0][1] for i in (1, 2, 3)]
    assert got == pytest.approx([1 / 3, 2 / 3, 0.0], abs=1e-12)
    inputs = st.decisions[-1]["inputs"]
    assert inputs["partial"] is True and inputs["terminal_reason"] == "expiry"
    assert isinstance(inputs["completed_intervals"], int)
    term_windows = inputs["terminal_windows"]
    assert [w["completed_intervals"] for w in term_windows] == [2, 1]
    assert [w["signal_day"] for w in term_windows] == [DAYS[0].isoformat(), DAYS[1].isoformat()]
    assert all(w["partial"] is True and w["terminal_reason"] == "expiry" for w in term_windows)
    assert json.loads(json.dumps(inputs)) == inputs
    assert len(st.skipped_signals) == 1 and st.skipped_signals[0]["reason"] == "expiry"


def test_tranche_normal_full_exit_not_partial(tmp_path):
    # Full hold of 3 intervals before terminal at index 4: window d_entry=1 is NOT cut early
    st = make(
        tmp_path, [0.03, 0.0, 0.0, 0.0, 0.0], scheduling="tranche", exit_day=DAYS[4],
        require_complete=False,
    )
    got = [st.decide(stamp(DAYS[i]), {})[0][1] for i in (1, 2, 3)]
    assert got == pytest.approx([1 / 3, 1 / 3, 1 / 3], abs=1e-12)
    for d in st.decisions[:3]:
        assert d["inputs"]["partial"] is False and "terminal_reason" not in d["inputs"]
        assert not d["inputs"].get("terminal_windows")
    st.decide(stamp(DAYS[4]), {})
    t4_inputs = st.decisions[-1]["inputs"]
    assert t4_inputs["partial"] is False or all(
        w["entry_session"] != DAYS[1].isoformat() for w in t4_inputs.get("terminal_windows", [])
    )
    for w in t4_inputs.get("terminal_windows", []):
        assert w["completed_intervals"] < 3


@pytest.mark.parametrize("mode", ["disjoint", "tranche"])
@pytest.mark.parametrize("bad_kind", ["missing", "late", "blank"])
def test_mandatory_terminal_close_ignores_missing_or_late_candidate(tmp_path, mode, bad_kind):
    base_rows = known_rows(DAYS, [0.03, 0.0, 0.0, 0.0])
    cand_row = next(r for r in base_rows if r[0] == DAYS[2])
    rows = [r for r in base_rows if r[0] != DAYS[2]]
    if bad_kind == "late":
        rows.append((DAYS[2], stamp(DAYS[3], 15, 1).isoformat(), "AU", 0.99))
    elif bad_kind == "blank":
        rows.append((DAYS[2], "", "AU", 0.99))
    assert cand_row[0] == DAYS[2]
    st = make(
        tmp_path, [0.03], scheduling=mode, exit_day=DAYS[3], rows_override=rows,
    )
    weights = [st.decide(stamp(DAYS[i]), {})[0][1] for i in (1, 2, 3)]
    assert weights[2] == 0.0 and weights[0] != 0.0
    if mode == "disjoint":
        assert weights == [1.0, 1.0, 0.0]
    inputs = st.decisions[-1]["inputs"]
    assert inputs["partial"] is True and inputs["terminal_reason"] == "expiry"
    assert isinstance(inputs["completed_intervals"], int) and inputs["completed_intervals"] < 3
    assert inputs["skipped"] is True and inputs["skip_reason"] == "expiry"
    assert math.isfinite(inputs["score"]) and inputs["score"] != 0.99  # no ungated candidate score
    if mode == "disjoint":
        assert inputs["completed_intervals"] == 2 and inputs["score"] == pytest.approx(0.03)
        assert inputs["signal_day"] == DAYS[0].isoformat()
        assert inputs["available_at"]
    assert inputs["signal_day"] != DAYS[2].isoformat()
    assert st.skipped_signals[-1]["reason"] == "expiry"
    assert st.skipped_signals[-1]["terminal_exit_session"] == DAYS[3].isoformat()
    assert json.loads(json.dumps(inputs)) == inputs
