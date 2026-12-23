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


def test_assumed_availability_default_strict(tmp_path):
    rows = (
        "2030-04-08,2030-04-08T17:30:00+08:00,AU,0.4,5,m,f1\n"
        "2030-04-08,,AU,0.8,5,m,f1\n"
    )
    path = tmp_path / "signals.csv"
    path.write_text(HEADER + rows.replace(",AU,0.8", ",RB,0.8"))
    factor = ExternalForecast(path, model_id="m", horizon=5)
    entry = dt.datetime.fromisoformat("2030-04-09T09:30:00+08:00")
    point = factor.at(DAY, "AU", entry)
    assert point.assumed is False and point.assumption is None
    assert point.available_at == dt.datetime.fromisoformat("2030-04-08T17:30:00+08:00")
    assert point.score == 0.4
    with pytest.raises(ValueError):
        factor.at(DAY, "RB", entry)
    assert factor.timing_counts() == {"rows": 2, "unknown": 1}
    explicit = ExternalForecast(path, model_id="m", horizon=5, assume_available_at=None)
    assert explicit.at(DAY, "AU", entry) == point
    assert explicit.timing_counts() == {"rows": 2, "unknown": 1}
    assert explicit.parameters() == {
        "model_id": "m", "horizon": 5, "sha256": factor.sha256, "assume_available_at": None,
    }


def test_assumed_availability_opt_in(tmp_path):
    path = tmp_path / "signals.csv"
    path.write_text(
        HEADER
        + "2030-04-08,,AU,0.4,5,m,f1\n"
        + "2030-04-08,2030-04-08T17:30:00+08:00,RB,0.5,5,m,f2\n"
        + "2030-04-08,2030-04-08T19:00:00+08:00,ES,0.6,5,m,f3\n"
        + "2030-04-08,2030-04-09T09:35:00+08:00,DEMO,0.7,5,m,f1\n"
    )
    factor = ExternalForecast(path, model_id="m", horizon=5, assume_available_at="18:00 Asia/Shanghai")
    entry = dt.datetime.fromisoformat("2030-04-09T09:30:00+08:00")
    assumed = factor.at(DAY, "AU", entry)
    assert assumed.assumed is True and assumed.assumption == "18:00 Asia/Shanghai"
    assert assumed.available_at == dt.datetime.fromisoformat("2030-04-08T18:00:00+08:00")
    assert assumed.score == 0.4
    with pytest.raises(ValueError):
        factor.at(DAY, "AU", dt.datetime.fromisoformat("2030-04-08T15:00:00+08:00"))
    known = factor.at(DAY, "RB", entry)
    assert known.assumed is False and known.assumption is None
    assert known.available_at == dt.datetime.fromisoformat("2030-04-08T17:30:00+08:00")
    evening = factor.at(DAY, "ES", entry)
    assert evening.assumed is False
    assert evening.available_at == dt.datetime.fromisoformat("2030-04-08T19:00:00+08:00")
    with pytest.raises(ValueError):
        factor.at(DAY, "DEMO", entry)
    counts = factor.timing_counts()
    assert counts == {"rows": 4, "unknown": 1, "assumed_rows": 1}
    params = factor.parameters()
    assert params == {
        "model_id": "m", "horizon": 5, "sha256": factor.sha256,
        "assume_available_at": "18:00 Asia/Shanghai",
    }
    desc = factor.describe()
    assert desc["parameters"] == params and "18:00 Asia/Shanghai" in str(desc)
    assert desc["sha256"] == factor.sha256 and desc["model_id"] == "m" and desc["horizon"] == 5
    secs = ExternalForecast(path, model_id="m", horizon=5, assume_available_at="18:00:30 Asia/Shanghai")
    assert secs.at(DAY, "AU", entry).available_at == dt.datetime.fromisoformat(
        "2030-04-08T18:00:30+08:00"
    )


@pytest.mark.parametrize(
    "value",
    [
        "25:00 Asia/Shanghai",
        "18:00 Not/AZone",
        "18:00",
        "02:30 America/New_York",
        "01:30 America/New_York",
        "18:00:61 Asia/Shanghai",
        "18:00  Asia/Shanghai",
        "18:00 Asia/Shanghai ",
        "",
    ],
)
def test_assumed_availability_invalid_init(tmp_path, value):
    path = tmp_path / "signals.csv"
    path.write_text(HEADER + "2030-04-08,,AU,0.4,5,m,f1\n")
    with pytest.raises(ValueError):
        ExternalForecast(path, model_id="m", horizon=5, assume_available_at=value)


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
