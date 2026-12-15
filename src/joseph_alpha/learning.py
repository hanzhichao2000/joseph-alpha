"""Calendar-based walk-forward splits and label eligibility."""

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, tzinfo
from itertools import pairwise

__all__ = ["MonthlyFold", "is_mature", "monthly_folds"]


@dataclass(frozen=True)
class MonthlyFold:
    """One test month, its preceding training window and the time of fitting."""

    month: date
    train_start: date
    train_sessions: tuple[date, ...]
    test_sessions: tuple[date, ...]
    fit_at: datetime


def _shift_month(start: date, months: int) -> date:
    year_delta, month = divmod(start.month - 1 + months, 12)
    return date(start.year + year_delta, month + 1, 1)


def _is_date(value: date) -> bool:
    return isinstance(value, date) and not isinstance(value, datetime)


def monthly_folds(
    sessions: Sequence[date],
    *,
    start_month: date,
    months: int,
    train_months: int,
    cutoff: time,
    tz: tzinfo,
) -> tuple[MonthlyFold, ...]:
    """Split strictly increasing session dates into successive calendar-month folds.

    Supply the first day of the first test month and a local wall time. Each
    training interval is [train_start, month), with fit on its last session.
    Each training and test interval must contain at least one session. The
    caller owns calendar completeness, including holidays and partial months.
    """
    if not _is_date(start_month) or start_month.day != 1:
        raise ValueError("start_month must be the first date of a month")
    for count in (months, train_months):
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("month counts must be positive integers")
    if not isinstance(cutoff, time) or cutoff.tzinfo is not None or not isinstance(tz, tzinfo):
        raise ValueError("supply a local cutoff time and a separate time zone")
    dates = tuple(sessions)
    if not all(_is_date(day) for day in dates):
        raise ValueError("sessions must be dates")
    if any(left >= right for left, right in pairwise(dates)):
        raise ValueError("sessions must be strictly increasing")

    folds = []
    for offset in range(months):
        month = _shift_month(start_month, offset)
        train_start = _shift_month(month, -train_months)
        split = bisect_left(dates, month)
        train = dates[bisect_left(dates, train_start) : split]
        test = dates[split : bisect_left(dates, _shift_month(month, 1))]
        if not train or not test:
            raise ValueError(f"missing training or test sessions for {month:%Y-%m}")
        fit_at = datetime.combine(train[-1], cutoff, tz)
        if fit_at.utcoffset() is None or fit_at.astimezone(UTC).astimezone(tz) != fit_at:
            raise ValueError(f"invalid local cutoff on {train[-1]}")
        folds.append(MonthlyFold(month, train_start, train, test, fit_at))
    return tuple(folds)


def is_mature(*, exit_at: datetime | None, available_at: datetime | None, fit_at: datetime) -> bool:
    """Require the target exit and latest publication to precede the fit instant.

    Call independently for each target. Missing or naive evidence is ineligible.
    """
    if not isinstance(fit_at, datetime) or fit_at.utcoffset() is None:
        raise ValueError("fit_at must be timezone-aware")
    fit_utc = fit_at.astimezone(UTC)
    return all(
        isinstance(stamp, datetime)
        and stamp.utcoffset() is not None
        and stamp.astimezone(UTC) < fit_utc
        for stamp in (exit_at, available_at)
    )
