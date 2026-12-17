import datetime as dt
from pathlib import Path

import pytest

from joseph_alpha.components import FACTORS
from joseph_alpha.forecasts import ExternalForecast

DAY = dt.date(2030, 4, 8)
OPEN = dt.datetime.fromisoformat("2030-04-08T21:00:00+08:00")
HEADER = "date,available_at,symbol,score,horizon,model_id,fold\n"


def read(tmp_path: Path, rows: str):
    path = tmp_path / "signals.csv"
    path.write_text(HEADER + rows)
    return ExternalForecast(path, model_id="m", horizon=5)


def test_night_open_and_fold(tmp_path):
    data = read(
        tmp_path,
        "2030-04-08,2030-04-08T12:00:00Z,A,0.4,5,m,test\n"
        "2030-04-08,,B,0.8,5,m,test\n"
        "2030-04-08,2030-04-08T13:00:00Z,C,0.5,5,m,test\n"
        "2030-04-08,2030-04-08T13:01:00Z,D,0.5,5,m,test\n"
        "2030-04-08,,A,0.9,5,other,test\n"
        "2030-04-08,,A,0.9,1,m,test\n",
    )
    assert data.at(DAY, "A", OPEN).score == 0.4
    assert data.at(DAY, "A", OPEN).fold == "test"
    assert len(data.sha256) == 64
    for symbol in ("B", "C", "D", "E"):
        with pytest.raises(ValueError):
            data.at(DAY, symbol, OPEN)
    with pytest.raises(ValueError):
        data.at(DAY, "A", OPEN, decision_at=OPEN - dt.timedelta(hours=2))
    with pytest.raises(ValueError):
        data.at(DAY, "A", OPEN.replace(tzinfo=None))


@pytest.mark.parametrize(
    "value",
    [
        "2030-04-08,,A,1,5,m,a\n2030-04-08,,A,1,5,m,b",
        "2030-04-08,2030-04-08T12:00,A,1,5,m,a",
        "2030-04-08,,A,NaN,5,m,a",
        "2030-04-08,,A,inf,5,m,a",
        "2030-04-08,,A,1,5,m,",
        "2030-04-08,,A,1,5,m,a,extra",
        "2030-04-08,,A,1,5,different,a",
        "2030-04-08,,A,1,0,m,a",
        "",
    ],
)
def test_invalid_rows(tmp_path, value):
    with pytest.raises(ValueError):
        read(tmp_path, value)


def test_common_universe_and_signed_scores():
    combine = FACTORS["CompositeFactor"]({"trend": 2, "risk": -1})
    raw = {"trend": {"A": 1, "B": 2, "C": 30}, "risk": {"A": 2, "B": 1, "D": 40}}
    assert combine.compute(raw) == {"A": -1, "B": 1}
    assert raw["trend"]["C"] == 30
    for bad in ({}, {"trend": 0}, {"trend": True}, {"risk": float("nan")}):
        with pytest.raises(ValueError):
            FACTORS["CompositeFactor"](bad)
    with pytest.raises(ValueError):
        combine.compute({"trend": raw["trend"]})
    with pytest.raises(ValueError):
        combine.compute({"trend": {"A": 1, "B": 1}, "risk": raw["risk"]})
