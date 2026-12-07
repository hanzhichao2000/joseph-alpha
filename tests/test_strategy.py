from datetime import date, datetime

import pytest

from joseph_alpha import SimpleMovingAverageKernel


def test_strategy_contract():
    from joseph_alpha import Strategy

    class Example(Strategy):
        name = "example"
        decision_timing = "same_close"
        planning = "calendar"
        warmup_sessions = 10
        session_admission = True
        factors = (SimpleMovingAverageKernel(3),)

        def parameters(self):
            return {"threshold": 2}

        def demands(self, start, end):
            return [start, end]

        def prepare(self, start, end, events):
            for timestamp, symbol, weight in events:
                self.record_decision(start, timestamp, symbol, weight=weight, signal=1)
            return events

    strategy = Example()
    assert strategy.session_admission is True
    assert strategy.describe() == {
        "name": "example",
        "decision_timing": "same_close",
        "planning": "calendar",
        "warmup_sessions": 10,
        "factors": [
            {
                "factor_id": "sma",
                "kernel_id": "simple_moving_average",
                "algorithm_version": "1",
                "parameters": {"window": 3},
            }
        ],
        "parameters": {"threshold": 2},
    }
    sessions = [date(2025, 1, 2)]
    warmup = [date(2024, 12, 31)]
    strategy.plan(sessions, warmup)
    assert strategy.sessions == sessions and strategy.warmup_dates == warmup
    events = [
        (datetime(2025, 1, 2, 9), "A", 0.4),
        (datetime(2025, 1, 2, 10), "B", 0.0),
        (datetime(2025, 1, 2, 11), "C", 0.2),
    ]
    assert strategy.demands(sessions[0], sessions[0]) == sessions * 2
    assert strategy.prepare(sessions[0], sessions[0], events) == events
    assert [d["decision_id"] for d in strategy.decisions] == [
        "2025-01-02#0",
        "2025-01-02#1",
        "2025-01-02#2",
    ]
    assert [d["weight"] for d in strategy.decisions] == [0.4, 0.0, 0.2]
    assert all("quantity" not in d and "target_quantity" not in d for d in strategy.decisions)
    assert strategy.decisions[0]["inputs"] == {"signal": 1}
    strategy.record_decision(date(2025, 1, 3), datetime(2025, 1, 2), "D", quantity=1)
    strategy.record_decision(date(2025, 1, 2), datetime(2025, 1, 3), "E", quantity=1)
    assert [d["decision_id"] for d in strategy.decisions[-2:]] == ["2025-01-03#0", "2025-01-02#3"]


def test_decision_ids_match_prior_records_for_interleaved_dates():
    from joseph_alpha import Strategy

    class Bare(Strategy):
        name = "bare"

    strategy = Bare()
    dates = [date(2025, 1, day) for day in (2, 3, 4, 5, 6)]
    for i in range(3000):
        trading_date = dates[(i * 7 + i // 13) % len(dates)]
        index = sum(record["trading_date"] == trading_date for record in strategy.decisions)
        strategy.record_decision(trading_date, datetime(2025, 1, 2), "A", weight=0.5)
        assert strategy.decisions[-1]["decision_id"] == f"{trading_date}#{index}"


def test_record_decision_does_not_scan_previous_records():
    from joseph_alpha import Strategy

    class Bare(Strategy):
        name = "bare"

    class NoIterationList(list):
        def __iter__(self):
            raise AssertionError("previous decisions must not be scanned")

    strategy = Bare()
    strategy.decisions = NoIterationList()
    strategy.record_decision(date(2025, 1, 2), datetime(2025, 1, 2), "A", weight=0.5)
    strategy.record_decision(date(2025, 1, 2), datetime(2025, 1, 2), "A", weight=0.5)
    assert strategy.decisions[-1]["decision_id"] == "2025-01-02#1"


def test_defaults_and_abstract_methods():
    from joseph_alpha import Strategy

    class Bare(Strategy):
        name = "bare"

    strategy = Bare()
    assert strategy.decision_timing == "next_open"
    assert strategy.planning == "none"
    assert strategy.warmup_sessions == 0
    assert strategy.sessions == strategy.warmup_dates == strategy.decisions == []
    assert strategy.describe()["factors"] == []
    assert strategy.describe()["parameters"] == {}
    with pytest.raises(NotImplementedError, match="decide"):
        strategy.decide(datetime(2025, 1, 2), {})
    for method, args in ((strategy.demands, (None, None)), (strategy.prepare, (None, None, []))):
        with pytest.raises(NotImplementedError, match=method.__name__):
            method(*args)


def test_invalid_subclass_definitions():
    from joseph_alpha import Strategy

    with pytest.raises(ValueError, match="name"):

        class MissingName(Strategy):
            pass

    with pytest.raises(ValueError, match="warmup_sessions"):

        class NegativeWarmup(Strategy):
            name = "negative"
            warmup_sessions = -1

    with pytest.raises((TypeError, ValueError), match="warmup_sessions"):

        class FractionalWarmup(Strategy):
            name = "fractional"
            warmup_sessions = 1.5


def test_decision_lists_are_not_shared():
    from joseph_alpha import Strategy

    class Bare(Strategy):
        name = "bare"

    one, two = Bare(), Bare()
    one.record_decision(date(2025, 1, 2), datetime(2025, 1, 2), "A", quantity=0)
    assert two.decisions == []
    assert one.decisions[0]["trading_date"] == date(2025, 1, 2)
    assert one.decisions[0]["timestamp"] == datetime(2025, 1, 2)
    assert one.decisions[0]["symbol"] == "A"
    assert one.decisions[0]["quantity"] == 0
    assert "weight" not in one.decisions[0]
    assert one.decisions[0]["inputs"] == {}
    assert not hasattr(one, "initial_capital")
    assert not hasattr(one, "commission_config")


@pytest.mark.parametrize("values", [{}, {"weight": 0.5, "quantity": 2}])
def test_decision_rejects_neither_or_both(values):
    from joseph_alpha import Strategy

    class Direct(Strategy):
        name = "direct"

    strategy = Direct()
    with pytest.raises(ValueError):
        strategy.record_decision(date(2025, 1, 2), datetime(2025, 1, 2), "A", **values)
    assert strategy.decisions == []
