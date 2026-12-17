"""Read frozen point forecasts without loading a model or an evaluation label."""

import csv
import hashlib
import io
from dataclasses import dataclass
from datetime import UTC, date, datetime
from math import isfinite
from pathlib import Path

_FIELDS = ["date", "available_at", "symbol", "score", "horizon", "model_id", "fold"]


def _instant(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("expected a timestamp with a UTC offset")
    return value.astimezone(UTC)


@dataclass(frozen=True)
class Forecast:
    score: float
    fold: str
    available_at: datetime | None


class ExternalForecast:
    """Select a single model and horizon from an immutable seven-column input."""

    def __init__(self, path: str | Path, *, model_id: str, horizon: int) -> None:
        if (
            not isinstance(model_id, str)
            or not model_id.strip()
            or type(horizon) is not int
            or horizon < 1
        ):
            raise ValueError("expected a model ID and a positive integer horizon")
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
        if point is None or point.available_at is None:
            raise ValueError("missing forecast or unknown availability")
        if decision > entry or point.available_at > decision or point.available_at >= entry:
            raise ValueError("forecast not available at decision or before entry")
        return point

    def timing_counts(self) -> dict[str, int]:
        """Report coverage only. Unknown availability never grants access to a score."""
        return {
            "rows": len(self._values),
            "unknown": sum(x.available_at is None for x in self._values.values()),
        }
