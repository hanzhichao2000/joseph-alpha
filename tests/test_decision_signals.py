import copy
import csv
import json
from datetime import date, datetime

import pytest

from joseph_alpha.decision_signals import decisions_to_signals
from joseph_alpha.forecasts import ExternalForecast

HEADER = "date,available_at,symbol,score,horizon,model_id,fold\n"


def rec(decision_id="d1", symbol="AU", **inputs):
    base = {
        "signal_day": "2030-04-08",
        "score": 0.03,
        "fold": "f1",
        "available_at": "2030-04-08T10:00:00+00:00",
    }
    base.update(inputs)
    return {"decision_id": decision_id, "symbol": symbol, "inputs": base}


def test_complete_rows_sorted_and_blank_preserved():
    rows = [
        rec("d3", "RB", signal_day=date(2030, 4, 9), available_at=None),
        rec("d1", "RB", available_at=""),
        rec("d2", "AU", assumed=False, available_at="2030-04-08T12:00:00+08:00"),
    ]
    snapshot = copy.deepcopy(rows)
    out, skipped = decisions_to_signals(rows, model_id="m", horizon=5)
    assert skipped == [] and rows == snapshot
    assert isinstance(out, list) and len(out) == 3
    assert list(out[0]) == [
        "date", "available_at", "symbol", "score", "horizon", "model_id", "fold",
    ]
    assert [(r["date"], r["symbol"]) for r in out] == [
        ("2030-04-08", "AU"), ("2030-04-08", "RB"), ("2030-04-09", "RB"),
    ]
    assert out[0]["available_at"] == "2030-04-08T12:00:00+08:00"
    assert out[1]["available_at"] == "" and out[2]["available_at"] == ""
    assert out[0]["date"] == "2030-04-08"
    assert all(r["model_id"] == "m" and r["horizon"] == 5 for r in out)
    # datetime available_at serializes to ISO
    dt_in = datetime.fromisoformat("2030-04-08T15:00:00+08:00")
    out_dt, _ = decisions_to_signals([rec("d4", "AU", available_at=dt_in)], model_id="m", horizon=5)
    assert out_dt[0]["available_at"] == dt_in.isoformat()


def test_assumed_rows_blanked_and_incomplete_reported():
    rows = [
        rec("ok", "AU"),
        rec("b1", "AU", score=float("nan")),
        rec("b2", "AU", score=float("inf")),
        rec("b3", "AU", fold=""),
        {"decision_id": "b4", "symbol": "AU", "inputs": {
            "score": 0.1, "fold": "f", "signal_day": "2030-04-08",
        }},
        rec("b5", "AU", signal_day=""),
        {"decision_id": "b6", "symbol": "AU"},
        {"symbol": "AU", "inputs": {"score": 1, "fold": "f", "signal_day": "2030-04-08"}},
    ]
    snapshot = copy.deepcopy(rows)
    out, skipped = decisions_to_signals(rows, model_id="m", horizon=5)
    assert len(out) == 1 and out[0]["fold"] == "f1"
    assert rows == snapshot
    by_id = {s["decision_id"]: s["missing_fields"] for s in skipped}
    assert set(by_id) == {"b1", "b2", "b3", "b4", "b5", "b6", "<missing>"}
    assert by_id["b1"] == ["score"] and by_id["b2"] == ["score"]
    assert by_id["b3"] == ["fold"] and by_id["b4"] == ["available_at"]
    assert by_id["b5"] == ["signal_day"]
    assert "inputs" in by_id["b6"]
    for item in skipped:
        assert item["missing_fields"] == sorted(item["missing_fields"])


def test_missing_decision_id_and_invalid_args():
    missing_id = rec("", "AU")
    del missing_id["decision_id"]
    out, skipped = decisions_to_signals([missing_id], model_id="m", horizon=5)
    assert out == []
    assert skipped[0]["decision_id"] == "<missing>"
    assert "decision_id" in skipped[0]["missing_fields"]
    for kwargs in (
        {"model_id": "", "horizon": 5},
        {"model_id": "  ", "horizon": 5},
        {"model_id": " m ", "horizon": 5},
        {"model_id": 1, "horizon": 5},
        {"model_id": "m", "horizon": 0},
        {"model_id": "m", "horizon": -1},
        {"model_id": "m", "horizon": True},
        {"model_id": "m", "horizon": 5.0},
    ):
        with pytest.raises(ValueError):
            decisions_to_signals([rec()], **kwargs)  # type: ignore[arg-type]


def test_parquet_adapted_rows_and_round_trip(tmp_path):
    rows = [
        {**rec("d-assumed", "AU", assumed=True, assumption="18:00 Asia/Shanghai",
               available_at="2030-04-08T18:00:00+08:00"), "trading_date": date(2030, 4, 9)},
        {**rec("d-known", "RB", assumed=False,
               available_at="2030-04-08T15:00:00+08:00"), "trading_date": date(2030, 4, 9)},
    ]
    parquet_like = [
        {**r, "payload": json.dumps(r["inputs"], sort_keys=True)} for r in rows
    ]
    adapted = [{**r, "inputs": json.loads(r["payload"])} for r in parquet_like]
    out, skipped = decisions_to_signals(adapted, model_id="m", horizon=5)
    assert skipped == []
    assert out[0]["available_at"] == "" and out[1]["available_at"] == "2030-04-08T15:00:00+08:00"
    csv_path = tmp_path / "signals.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "date", "available_at", "symbol", "score", "horizon", "model_id", "fold",
        ])
        writer.writeheader()
        writer.writerows(out)
    entry = datetime.fromisoformat("2030-04-09T09:30:00+08:00")
    strict = ExternalForecast(csv_path, model_id="m", horizon=5)
    with pytest.raises(ValueError):
        strict.at(date(2030, 4, 8), "AU", entry)
    assert strict.at(date(2030, 4, 8), "RB", entry).score == pytest.approx(0.03)
    assumed_factor = ExternalForecast(
        csv_path, model_id="m", horizon=5, assume_available_at="18:00 Asia/Shanghai",
    )
    again = assumed_factor.at(date(2030, 4, 8), "AU", entry)
    assert again.score == pytest.approx(0.03) and again.fold == "f1"
    assert again.assumed is True and again.assumption == "18:00 Asia/Shanghai"


def test_module_stdlib_only_in_subprocess():
    import subprocess
    import sys
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src/joseph_alpha/decision_signals.py"
    code = (
        "import importlib.abc, importlib.util, sys\n"
        "class Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        roots = ('pandas', 'pyarrow', 'numpy', 'joseph_dal', 'joseph_mini', 'joseph_exec')\n"
        "        if fullname.split('.')[0] in roots:\n"
        "            raise ImportError('blocked ' + fullname)\n"
        "sys.meta_path.insert(0, Block())\n"
        f"spec = importlib.util.spec_from_file_location('ds_probe', {str(src)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "out, skipped = mod.decisions_to_signals([], model_id='m', horizon=1)\n"
        "assert out == [] and skipped == []\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
