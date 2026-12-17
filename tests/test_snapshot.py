from datetime import date, datetime, timedelta

import pytest

from joseph_alpha.components import EqualWeight, Momentum
from joseph_alpha.composite import CompositeFactor
from joseph_alpha.forecasts import ExternalForecast
from joseph_alpha.snapshot import factor_snapshot, long_short_weights


def test_inputs_cut_at_decision(tmp_path):
    day = date(2030, 4, 8)
    at = datetime.fromisoformat("2030-04-08T19:00:00+08:00")
    path = tmp_path / "scores.csv"
    path.write_text(
        "date,available_at,symbol,score,horizon,model_id,fold\n"
        "2030-04-08,2030-04-08T18:00:00+08:00,A,1,5,m,one\n"
        "2030-04-08,2030-04-08T18:00:00+08:00,B,2,5,m,one\n"
    )
    factors = {
        "signal": ExternalForecast(path, model_id="m", horizon=5),
        "trend": Momentum(1),
        "both": CompositeFactor({"signal": 1, "trend": -1}),
    }

    def compute(future):
        return factor_snapshot(
            factors,
            day=day,
            decision_at=at,
            entry_at=at + timedelta(hours=2),
            history={
                s: [(at - timedelta(days=1), 10.0), (at, x), (at + timedelta(seconds=1), future)]
                for s, x in [("A", 20.0), ("B", 5.0)]
            },
        )

    result = compute(123.0)
    assert result == compute(987.0)
    assert result["trend"] == {"A": 1.0, "B": -0.5}
    assert result["both"] == {"A": -1.0, "B": 1.0}
    assert EqualWeight().allocate(["A"], {}) == {"A": 1.0}
    with pytest.raises(ValueError):
        factor_snapshot(
            factors, day=day, decision_at=at, entry_at=at, history={"A": [(at, 1.0), (at, 2.0)]}
        )


def test_two_sided_allocation():
    scores = {"A": 2, "B": 3, "C": 0, "D": -1}
    assert long_short_weights(scores, k=1, granularity="asset") == {"B": 0.5, "D": -0.5}
    allocation = long_short_weights(scores, k=2, risk={"A": 1, "B": 2, "C": 3, "D": 6}, granularity="asset")
    assert allocation == pytest.approx({"A": 1 / 3, "B": 1 / 6, "C": -1 / 3, "D": -1 / 6})
    with pytest.raises(ValueError):
        long_short_weights(scores, k=3, granularity="asset")
