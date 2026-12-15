import json
import subprocess
import sys

import pytest

from joseph_alpha.factor_example import PRICES, evaluate, example


def test_report_from_installed_entrypoint():
    cmd = [sys.executable, "-m", "joseph_alpha.factor_example"]
    raw = subprocess.check_output(cmd)
    assert raw == subprocess.check_output(cmd)
    report = json.loads(raw)
    assert (
        report["input_sha256"] == "a2e79b0c62bbf17523cc2d67d1dd2debcd27d04019ad7eddf15eb1484cf3b23f"
    )
    assert report["coverage"] == {
        "sessions": 7,
        "assets": 4,
        "warmup": 1,
        "missing_forward_window": 2,
        "evaluated_dates": 4,
    }
    assert report["assumptions"]["fees_bps"] == 0
    rows = report["periods"]
    nav = 1
    for row in rows:
        r = sum(w * row["forward_returns"][s] for s, w in row["weights"].items())
        assert row["strategy_return"] == pytest.approx(r)
        nav *= 1 + r
        assert row["nav"] == pytest.approx(nav)
    assert len(rows) == 4
    first = rows[0]
    assert first["signal_at"] == "2025-01-07T16:00:00"
    assert first["rebalance_date"] == "2025-01-08"
    assert first["mark_date"] == "2025-01-09"
    assert first["scores"]["A"] == pytest.approx(104 / 102 - 1)
    assert first["weights"] == {"A": 0.5, "B": 0.5, "C": 0, "D": 0}
    assert first["rank_ic"] == pytest.approx(1)
    assert first["top_return"] == pytest.approx(0.02)
    assert first["bottom_return"] == pytest.approx(-0.02)
    assert first["factor_return"] == pytest.approx(0.04)
    assert first["nav"] == pytest.approx(1.02)
    assert first["turnover"] == 1
    assert rows[1]["pre_trade"]["A"] == pytest.approx(103 / 204)
    assert rows[1]["turnover"] == pytest.approx(1)


def test_later_prices_cannot_change_first_signal_or_portfolio(monkeypatch):
    first = example()["periods"][0]
    monkeypatch.setitem(PRICES, "D", PRICES["D"][:2] + [(500, 501)] * 5)
    changed = example()["periods"][0]
    assert changed["scores"] == first["scores"]
    assert changed["weights"] == first["weights"]
    assert changed["forward_returns"] != first["forward_returns"]


def test_average_tied_ranks_and_aligned_symbols():
    scores = {"C": 2, "B": 2, "D": 1, "A": 3}
    labels = {"B": 0.2, "C": 0.1, "A": 0.3, "D": 0}
    result = evaluate(scores, labels, {"A": 0.6, "B": 0.4, "C": 0, "D": 0})
    assert result.rank_ic == pytest.approx((4.5 / 5) ** 0.5)
    assert result.weights == {"A": 0.5, "B": 0.5, "C": 0, "D": 0}
    assert result.turnover == pytest.approx(0.1)
    zero = dict.fromkeys(scores, 0)
    assert evaluate(scores, zero, zero).rank_ic is None
    assert evaluate(zero, labels, zero).rank_ic is None


@pytest.mark.parametrize(
    "scores,returns,before,reason",
    [
        ({}, {}, {}, "even"),
        ({"A": 1}, {"A": 0}, {"A": 0}, "even"),
        ({"A": 1, "B": 2}, {"A": 0}, {"A": 0, "B": 0}, "align"),
        ({"A": float("nan"), "B": 2}, {"A": 1, "B": 0}, {"A": 0, "B": 0}, "score for A"),
        ({"A": 1, "B": 2}, {"A": -1, "B": 0}, {"A": 0, "B": 0}, "positive"),
        ({"A": 1, "B": 2}, {"A": 1, "B": 0}, {"A": 1, "B": 0.1}, "unlevered"),
    ],
)
def test_invalid_panel(scores, returns, before, reason):
    with pytest.raises(ValueError, match=reason):
        evaluate(scores, returns, before)
