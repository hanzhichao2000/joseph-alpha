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
            for symbol, quantity in events:
                self.record_decision(
                    start, datetime(2025, 1, 2, 9), symbol, quantity, weight=0.5, signal=1
                )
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
    events = [("A", 4), ("B", 0), ("C", 2)]
    assert strategy.demands(sessions[0], sessions[0]) == sessions * 2
    assert strategy.prepare(sessions[0], sessions[0], events) == events
    assert [d["decision_id"] for d in strategy.decisions] == [
        "2025-01-02#0",
        "2025-01-02#1",
        "2025-01-02#2",
    ]
    assert [d["target_quantity"] for d in strategy.decisions] == [4, 0, 2]
    assert strategy.decisions[0]["weight"] == 0.5
    assert strategy.decisions[0]["inputs"] == {"signal": 1}
    strategy.record_decision(date(2025, 1, 3), datetime(2025, 1, 2), "D", 1)
    strategy.record_decision(date(2025, 1, 2), datetime(2025, 1, 3), "E", 1)
    assert [d["decision_id"] for d in strategy.decisions[-2:]] == ["2025-01-03#0", "2025-01-02#3"]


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
    one.record_decision(date(2025, 1, 2), datetime(2025, 1, 2), "A", 0)
    assert two.decisions == []
    assert one.decisions[0]["trading_date"] == date(2025, 1, 2)
    assert one.decisions[0]["timestamp"] == datetime(2025, 1, 2)
    assert one.decisions[0]["symbol"] == "A"
    assert one.decisions[0]["weight"] is None
    assert one.decisions[0]["inputs"] == {}
    assert not hasattr(one, "initial_capital")
    assert not hasattr(one, "commission_config")
