from datetime import date, datetime

import pytest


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


def test_record_decision_does_not_scan_previous_records(monkeypatch):
    from joseph_alpha import Strategy

    class Bare(Strategy):
        name = "bare"

    strategy = Bare()

    def no_iteration(self):
        raise AssertionError("previous decisions must not be scanned")

    monkeypatch.setattr(type(strategy.decisions), "__iter__", no_iteration, raising=False)
    strategy.record_decision(date(2025, 1, 2), datetime(2025, 1, 2), "A", weight=0.5)
    strategy.record_decision(date(2025, 1, 2), datetime(2025, 1, 2), "A", weight=0.5)
    assert strategy.decisions[-1]["decision_id"] == "2025-01-02#1"


@pytest.mark.parametrize("operation", ["clear", "append", "remove", "pop", "slice", "extend", "insert", "set", "delete", "iadd", "imul", "bypass", "reassign"])
def test_decision_index_tracks_list_mutations(operation):
    from joseph_alpha import Strategy

    class Bare(Strategy):
        name = "bare"

    strategy = Bare()
    day = date(2025, 1, 2)
    other = date(2025, 1, 3)
    for trading_date in (day, other, day):
        strategy.record_decision(trading_date, datetime(2025, 1, 2), "A", weight=0.5)
    records = strategy.decisions
    if operation == "clear":
        records.clear()
    elif operation == "append":
        records.append({"trading_date": day})
    elif operation == "remove":
        records.remove(records[0])
    elif operation == "pop":
        records.pop()
    elif operation == "slice":
        records[::2] = [{"trading_date": other}, {"trading_date": other}]
    elif operation == "extend":
        records.extend([{"trading_date": day}, {"trading_date": day}])
    elif operation == "insert":
        records.insert(0, {"trading_date": day})
    elif operation == "set":
        records[0] = {"trading_date": other}
    elif operation == "delete":
        del records[::2]
    elif operation == "iadd":
        records += [{"trading_date": day}]
    elif operation == "imul":
        records *= 3
    elif operation == "bypass":
        list.append(records, {"trading_date": day})
    else:
        strategy.decisions = [{"trading_date": day}]
    index = sum(record["trading_date"] == day for record in strategy.decisions)
    strategy.record_decision(day, datetime(2025, 1, 2), "A", weight=0.5)
    assert strategy.decisions[-1]["decision_id"] == f"{day}#{index}"
