import json
from datetime import date

import pytest
from _ftw_fixtures import known_rows, session_dates, stamp, write_scores

from joseph_alpha.decision_signals import decisions_to_signals
from joseph_alpha.factor_to_weight import FactorToWeight
from joseph_alpha.forecasts import ExternalForecast

DAYS = session_dates(14, start=date(2030, 3, 25))
ASSUMED = "18:00 Asia/Shanghai"


def ref_quantile_weight(score, prior, q_low=0.3, q_high=0.7):
    ordered = sorted(prior)

    def quantile(q):
        pos = q * (len(ordered) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(ordered) - 1)
        frac = pos - lo
        return ordered[lo] * (1 - frac) + ordered[hi] * frac

    if score <= quantile(q_low):
        return -1.0
    if score >= quantile(q_high):
        return 1.0
    return 0.0


def test_quantile_18_assumption_admitted_at_next_session_entry(tmp_path):
    scores = [0.01, 0.02, 0.03, 0.05, 0.01]
    rows = [(d, "", "AU", s) for d, s in zip(DAYS[:5], scores)]
    path = write_scores(tmp_path, rows)
    fc = ExternalForecast(path, model_id="m", horizon=5, assume_available_at=ASSUMED)
    for hour, minute in ((9, 30), (15, 0)):
        st = FactorToWeight(
            "prediction", "quantile", 1, {"AU": "AU"},
            quantile_lookback=3, quantiles=(0.3, 0.7),
        )
        st.plan(DAYS[1:5], DAYS[:1])
        st.bind_factors({"prediction": fc})
        out = st.decide(stamp(DAYS[4], hour, minute), {})
        assert out == [("AU", 1.0)]


class SpyFactor:
    def __init__(self, inner):
        self.inner = inner
        self.calls = []
        self.sha256 = inner.sha256
        self.model_id = inner.model_id
        self.horizon = inner.horizon

    def at(self, day, symbol, entry_at, **kwargs):
        self.calls.append((day, symbol, entry_at, kwargs))
        return self.inner.at(day, symbol, entry_at, **kwargs)


def test_quantile_warmup_zero_without_lookback_calls(tmp_path):
    path = write_scores(tmp_path, known_rows(DAYS, [0.05, 0.01, 0.02, 0.04]))
    fc = ExternalForecast(path, model_id="m", horizon=5)
    spy = SpyFactor(fc)
    st = FactorToWeight(
        "prediction", "quantile", 1, {"AU": "AU"}, quantile_lookback=3,
    )
    st.plan(DAYS[1:4], DAYS[:1])
    st.bind_factors({"prediction": spy})
    assert st.decide(stamp(DAYS[1]), {}) == [("AU", 0.0)]
    assert len(spy.calls) == 1  # current read only, zero lookback calls
    assert st.decide(stamp(DAYS[2]), {}) == [("AU", 0.0)]
    assert len(spy.calls) == 2  # second session adds only one current read
    assert all(call[3] == {} for call in spy.calls)  # decision_at omitted


@pytest.mark.parametrize("offset_min", [0, 1])
def test_quantile_lookback_late_prior_timestamp_raises(tmp_path, offset_min):
    rows = known_rows(DAYS[:5], [0.01, 0.02, 0.03, 0.05])
    # Prior index p=2 has signal day DAYS[2] and read session DAYS[3]; gate at read entry 15:00
    rows[2] = (DAYS[2], stamp(DAYS[3], 15, offset_min).isoformat(), "AU", 0.03)
    path = write_scores(tmp_path, rows)
    fc = ExternalForecast(path, model_id="m", horizon=5)
    warm = FactorToWeight(
        "prediction", "quantile", 1, {"AU": "AU"}, quantile_lookback=3,
        quantiles=(0.3, 0.7),
    )
    warm.plan(DAYS[2:3], DAYS[:2])  # signal index 1 < lookback 3: warm-up, no lookback reads
    warm.bind_factors({"prediction": fc})
    assert warm.decide(stamp(DAYS[2], 15), {}) == [("AU", 0.0)]

    st = FactorToWeight(
        "prediction", "quantile", 1, {"AU": "AU"}, quantile_lookback=3,
        quantiles=(0.3, 0.7),
    )
    st.plan(DAYS[4:6], DAYS[:4])
    st.bind_factors({"prediction": fc})
    with pytest.raises(ValueError):
        st.decide(stamp(DAYS[4], 15), {})
    assert st.decisions == []  # gating failure never yields a weight or recorded decision


def test_quantile_matches_reference_across_month_and_warmup(tmp_path):
    scores = [0.03, -0.01, 0.05, 0.02, -0.04, 0.01, 0.06, -0.02]
    path = write_scores(tmp_path, known_rows(DAYS, scores))
    fc = ExternalForecast(path, model_id="m", horizon=5)
    st = FactorToWeight(
        "prediction", "quantile", 1, {"AU": "AU"},
        quantile_lookback=3, quantiles=(0.3, 0.7),
    )
    st.plan(DAYS[1:9], DAYS[:1])
    st.bind_factors({"prediction": fc})
    for i in range(8):
        w = st.decide(stamp(DAYS[i + 1], 15, 0), {})[0][1]
        expected = 0.0 if i < 3 else ref_quantile_weight(scores[i], scores[i - 3 : i])
        assert abs(w - expected) < 1e-12, (i, w, expected)
        assert st.decisions[-1]["inputs"]["signal_day"] == DAYS[i].isoformat()


@pytest.mark.parametrize("kind", ["blank", "equal", "late"])
def test_default_factor_unknown_or_late_never_grants_weight(tmp_path, kind):
    bad_avail = "" if kind == "blank" else (
        stamp(DAYS[1], 15, 0) if kind == "equal" else stamp(DAYS[1], 15, 1)
    ).isoformat()
    rows = known_rows(DAYS[:2], [0.05])
    rows.append((DAYS[0], bad_avail, "RB", -0.05))
    path = write_scores(tmp_path, rows)
    fc = ExternalForecast(path, model_id="m", horizon=5)
    st = FactorToWeight("prediction", "sign", 1, {"AU": "AU", "RB": "RB"})
    st.plan(DAYS[1:2], DAYS[:1])
    st.bind_factors({"prediction": fc})
    with pytest.raises(ValueError):
        st.decide(stamp(DAYS[1]), {})
    assert st.decisions == [] and st.skipped_signals == []  # zero partial records
    # second identical attempt is not swallowed by last_session duplicate guard
    with pytest.raises(ValueError):
        st.decide(stamp(DAYS[1]), {})


def test_assumed_provenance_propagates_and_bridge_blanks(tmp_path):
    path = write_scores(tmp_path, [(DAYS[0], "", "AU", 0.05)])
    fc = ExternalForecast(path, model_id="m", horizon=5, assume_available_at=ASSUMED)
    st = FactorToWeight("prediction", "sign", 1, {"AU": "AU"})
    st.plan(DAYS[1:2], DAYS[:1])
    st.bind_factors({"prediction": fc})
    assert st.parameters()["assume_available_at"] == ASSUMED
    assert ASSUMED in str(st.describe())
    assert st.decide(stamp(DAYS[1]), {}) == [("AU", 1.0)]
    inputs = st.decisions[0]["inputs"]
    assert inputs["assumed"] is True and inputs["assumption"] == ASSUMED
    assert inputs["available_at"] == stamp(DAYS[0], 18, 0).isoformat()
    json.dumps(inputs)
    rows, skipped = decisions_to_signals(st.decisions, model_id="m", horizon=5)
    assert skipped == [] and rows[0]["available_at"] == ""


def test_bind_factors_validation_and_unbound_provenance(tmp_path):
    st = FactorToWeight("prediction", "sign", 2, {"AU": "AU"})
    assert st.parameters()["sha256"] is None and st.describe()["sha256"] is None
    assert st.describe()["model_id"] is None and st.describe()["horizon"] is None
    with pytest.raises((KeyError, ValueError)):
        st.bind_factors({"other": object()})
    assert st.signal is None
    with pytest.raises(ValueError):
        st.bind_factors({"prediction": object()})
    assert st.signal is None

    class NoProv:
        def at(self, *args, **kwargs):
            return None

    with pytest.raises(ValueError):
        st.bind_factors({"prediction": NoProv()})
    assert st.signal is None

    path = write_scores(tmp_path, known_rows(DAYS, [0.01]))
    fc = ExternalForecast(path, model_id="m", horizon=5)
    st.bind_factors({"prediction": fc})
    assert st.describe()["sha256"] == fc.sha256 and st.parameters()["horizon"] == 5
    other = FactorToWeight("prediction", "sign", 5, {"AU": "AU"}, scheduling="tranche")
    assert other.parameters() != st.parameters()
