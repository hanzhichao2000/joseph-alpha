from datetime import UTC, date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from joseph_alpha.learning import MonthlyFold, is_mature, monthly_folds

LOCAL = timezone(timedelta(hours=3))
JANUARY = date(2024, 1, 1)
DECEMBER = date(2023, 12, 28)
OPENING = date(2024, 1, 5)


def test_irregular_sessions_across_year_and_leap_month():
    sessions = [
        date(2023, 10, 31),
        date(2023, 11, 1),
        DECEMBER,
        OPENING,
        date(2024, 1, 30),
        date(2024, 2, 2),
        date(2024, 2, 29),
        date(2024, 3, 1),
    ]
    first, second = monthly_folds(
        sessions, start_month=JANUARY, months=2, train_months=2, cutoff=time(16, 30), tz=LOCAL
    )
    assert first == MonthlyFold(
        month=JANUARY,
        train_start=date(2023, 11, 1),
        train_sessions=tuple(sessions[1:3]),
        test_sessions=tuple(sessions[3:5]),
        fit_at=datetime(2023, 12, 28, 16, 30, tzinfo=LOCAL),
    )
    assert second == MonthlyFold(
        month=date(2024, 2, 1),
        train_start=date(2023, 12, 1),
        train_sessions=tuple(sessions[2:5]),
        test_sessions=tuple(sessions[5:7]),
        fit_at=datetime(2024, 1, 30, 16, 30, tzinfo=LOCAL),
    )


def test_multi_year_schedule_keeps_full_calendar_span():
    sessions = [date(year, month, 4) for year in range(2010, 2020) for month in range(1, 13)]
    folds = monthly_folds(
        sessions, start_month=date(2017, 12, 1), months=24, train_months=84, cutoff=time(17), tz=UTC
    )
    assert len(folds) == 24
    assert folds[0].train_start == date(2010, 12, 1)
    assert folds[-1].train_start == date(2012, 11, 1)
    for index, fold in enumerate(folds, start=95):
        assert fold.train_sessions == tuple(sessions[index - 84 : index])
        assert fold.test_sessions == (sessions[index],)
        assert fold.fit_at == datetime.combine(sessions[index - 1], time(17), UTC)


@pytest.mark.parametrize(
    "sessions",
    [
        [],
        [OPENING],
        [date(2023, 11, 30), OPENING],
        [OPENING, DECEMBER],
        [DECEMBER, DECEMBER, OPENING],
        [DECEMBER, datetime(2024, 1, 1)],
        [DECEMBER, date(2024, 2, 1)],
    ],
)
def test_rejects_invalid_calendars(sessions):
    with pytest.raises(ValueError):
        monthly_folds(
            sessions, start_month=JANUARY, months=1, train_months=1, cutoff=time(17), tz=LOCAL
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"start_month": OPENING},
        {"start_month": datetime(2024, 1, 1)},
        {"months": 0},
        {"months": 1.5},
        {"train_months": -1},
        {"train_months": True},
        {"cutoff": time(17, tzinfo=UTC)},
        {"tz": None},
    ],
)
def test_rejects_invalid_schedule(changes):
    args = {"start_month": JANUARY, "months": 1, "train_months": 1, "cutoff": time(17), "tz": LOCAL}
    with pytest.raises(ValueError):
        monthly_folds([DECEMBER, OPENING], **(args | changes))


def test_rejects_skipped_local_cutoff():
    with pytest.raises(ValueError):
        monthly_folds(
            [date(2024, 3, 10), date(2024, 4, 1)],
            start_month=date(2024, 4, 1),
            months=1,
            train_months=1,
            cutoff=time(2, 30),
            tz=ZoneInfo("America/New_York"),
        )


def test_each_target_requires_both_clocks_strictly_before_fit():
    fit = datetime(2024, 1, 5, 16, tzinfo=LOCAL)
    known = fit - timedelta(microseconds=1)
    at_fit = fit.astimezone(UTC)
    late = at_fit + timedelta(seconds=1)
    naive = known.replace(tzinfo=None)
    clocks = [
        (known, known.astimezone(UTC)),
        (known, at_fit),
        (at_fit, known),
        (late, known),
        (known, late),
        (known, None),
        (None, known),
        (naive, known),
        (known, naive),
    ]
    eligible = [
        is_mature(exit_at=end, available_at=published, fit_at=fit) for end, published in clocks
    ]
    assert eligible == [True] + [False] * 8


def test_repeated_wall_clock_compares_instants():
    local = ZoneInfo("America/New_York")
    first = datetime(2024, 11, 3, 1, 45, tzinfo=local, fold=0)
    second = datetime(2024, 11, 3, 1, 15, tzinfo=local, fold=1)
    assert is_mature(exit_at=first, available_at=first, fit_at=second)
    assert not is_mature(exit_at=second, available_at=second, fit_at=first)


def test_rejects_naive_fit():
    with pytest.raises(ValueError):
        is_mature(exit_at=None, available_at=None, fit_at=datetime(2024, 1, 5, 16))
