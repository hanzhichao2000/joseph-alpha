"""Read frozen point forecasts without loading a model or an evaluation label."""

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from math import isfinite
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

_FIELDS = ["date", "available_at", "symbol", "score", "horizon", "model_id", "fold"]
_WALL_RE = re.compile(r"([0-9]{2}):([0-9]{2})(?::([0-9]{2}))?")


def _instant(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("expected a timestamp with a UTC offset")
    return value.astimezone(UTC)


def _checked_local(naive: datetime, zone: ZoneInfo) -> datetime:
    first = naive.replace(tzinfo=zone, fold=0)
    second = naive.replace(tzinfo=zone, fold=1)
    if first.utcoffset() != second.utcoffset():
        raise ValueError("ambiguous local wall time")
    if first.astimezone(UTC).astimezone(zone).replace(tzinfo=None) != naive:
        raise ValueError("nonexistent local wall time")
    return first


def _parse_assumption(value: str) -> tuple[time, ZoneInfo]:
    if not isinstance(value, str) or value.count(" ") != 1:
        raise ValueError("expected '<HH:MM[:SS]> <IANA-timezone>'")
    clock_part, zone_name = value.split(" ")
    match = _WALL_RE.fullmatch(clock_part)
    if match is None or not zone_name:
        raise ValueError("expected '<HH:MM[:SS]> <IANA-timezone>'")
    hour, minute, second = match.groups()
    try:
        wall = time(int(hour), int(minute), int(second or 0))
        zone = ZoneInfo(zone_name)
    except (KeyError, ValueError) as exc:
        raise ValueError("invalid assumption time or timezone") from exc
    start = date(2024, 1, 1)
    for offset in range(731):
        _checked_local(datetime.combine(start + timedelta(days=offset), wall), zone)
    return wall, zone


@dataclass(frozen=True)
class Forecast:
    score: float
    fold: str
    available_at: datetime | None
    assumed: bool = False
    assumption: str | None = None


class ExternalForecast:
    """Select a single model and horizon from an immutable seven-column input."""

    def __init__(
        self,
        path: str | Path,
        *,
        model_id: str,
        horizon: int,
        assume_available_at: str | None = None,
    ) -> None:
        if (
            not isinstance(model_id, str)
            or not model_id.strip()
            or type(horizon) is not int
            or horizon < 1
        ):
            raise ValueError("expected a model ID and a positive integer horizon")
        self.assume_available_at = assume_available_at
        self._assume_wall: time | None = None
        self._assume_zone: ZoneInfo | None = None
        if assume_available_at is not None:
            self._assume_wall, self._assume_zone = _parse_assumption(assume_available_at)
        data = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        self.model_id = model_id
        self.horizon = horizon
        rows = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        if next(rows, None) != _FIELDS:
            raise ValueError("unexpected forecast columns or order")
        self._values: dict[tuple[date, str], Forecast] = {}
        seen = set()
        for day, available, symbol, value, span, model, fold in rows:
            if any(not s.strip() or s.strip() != s for s in (model, symbol, fold)):
                raise ValueError("invalid forecast identifier")
            session = date.fromisoformat(day)
            score = float(value)
            if (
                not isfinite(score)
                or not span.isascii()
                or not span.isdecimal()
                or int(span) < 1
                or session.isoformat() != day
            ):
                raise ValueError("invalid forecast day, score or horizon")
            timestamp = _instant(datetime.fromisoformat(available)) if available else None
            key = model, symbol, int(span), session
            if key in seen:
                raise ValueError("duplicate forecast across folds")
            seen.add(key)
            if model == model_id and int(span) == horizon:
                self._values[session, symbol] = Forecast(score, fold, timestamp)
        if not self._values:
            raise ValueError("no forecasts for selected model and horizon")

    def at(
        self, day: date, symbol: str, entry_at: datetime, *, decision_at: datetime | None = None
    ) -> Forecast:
        """The caller supplies the actual first executable instant from its session calendar."""
        entry = _instant(entry_at)
        decision = _instant(decision_at) if decision_at is not None else entry
        point = self._values.get((day, symbol))
        if point is None:
            raise ValueError("missing forecast or unknown availability")
        available = point.available_at
        if available is None:
            if self._assume_wall is None or self._assume_zone is None:
                raise ValueError("missing forecast or unknown availability")
            naive = datetime.combine(day, self._assume_wall)
            assumed_at = _checked_local(naive, self._assume_zone)
            if decision > entry or assumed_at > decision or assumed_at >= entry:
                raise ValueError("forecast not available at decision or before entry")
            return Forecast(point.score, point.fold, assumed_at, True, self.assume_available_at)
        if decision > entry or available > decision or available >= entry:
            raise ValueError("forecast not available at decision or before entry")
        return point

    def timing_counts(self) -> dict[str, int]:
        """Count selected rows and stored blanks; assumed_rows also counts stored blanks."""
        unknown = sum(x.available_at is None for x in self._values.values())
        counts = {"rows": len(self._values), "unknown": unknown}
        if self.assume_available_at is not None:
            counts["assumed_rows"] = unknown
        return counts

    def parameters(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "horizon": self.horizon,
            "sha256": self.sha256,
            "assume_available_at": self.assume_available_at,
        }

    def describe(self) -> dict[str, Any]:
        return {
            "name": "ExternalForecast",
            "model_id": self.model_id,
            "horizon": self.horizon,
            "sha256": self.sha256,
            "assume_available_at": self.assume_available_at,
            "parameters": self.parameters(),
        }
