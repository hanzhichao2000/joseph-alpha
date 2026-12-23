"""Convert strategy decision records to seven-column signal rows using stdlib only."""

from collections.abc import Iterable, Mapping
from datetime import date, datetime
from math import isfinite
from typing import Any


def _signal_day(value: Any) -> str | None:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str) and value:
        try:
            parsed = date.fromisoformat(value)
        except ValueError:
            return None
        return value if parsed.isoformat() == value else None
    return None


def _available_out(inputs: Mapping[str, Any]) -> tuple[bool, str]:
    if "available_at" not in inputs:
        return False, ""
    value = inputs["available_at"]
    assumed = inputs.get("assumed") is True
    if value is None or value == "":
        return True, ""
    if isinstance(value, datetime):
        return True, "" if assumed else value.isoformat()
    if isinstance(value, str) and value:
        return True, "" if assumed else value
    return False, ""


def _score_ok(value: Any) -> bool:
    if isinstance(value, (bool, str, bytes)) or value is None:
        return False
    try:
        return isfinite(float(value))
    except (TypeError, ValueError):
        return False


def decisions_to_signals(
    rows: Iterable[Mapping[str, Any]], *, model_id: str, horizon: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (signal_rows, skipped) without mutating inputs or fabricating values."""
    if not isinstance(model_id, str) or not model_id.strip() or model_id != model_id.strip():
        raise ValueError("model_id must be a non-empty stripped string")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")

    signal_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for row in rows:
        missing: list[str] = []
        if "decision_id" not in row or row["decision_id"] is None:
            decision_id = "<missing>"
            missing.append("decision_id")
        else:
            decision_id = str(row["decision_id"])

        symbol = row.get("symbol")
        if not isinstance(symbol, str) or not symbol.strip():
            missing.append("symbol")

        inputs = row.get("inputs")
        inner: dict[str, Any] = {}
        if not isinstance(inputs, Mapping):
            missing.extend(["inputs", "available_at", "fold", "score", "signal_day"])
        else:
            if "score" not in inputs or not _score_ok(inputs.get("score")):
                missing.append("score")
            else:
                inner["score"] = float(inputs["score"])
            if not isinstance(inputs.get("fold"), str) or not inputs.get("fold"):
                missing.append("fold")
            else:
                inner["fold"] = inputs["fold"]
            day_iso = _signal_day(inputs.get("signal_day")) if "signal_day" in inputs else None
            if day_iso is None:
                missing.append("signal_day")
            else:
                inner["date"] = day_iso
            ok_avail, avail_out = _available_out(inputs)
            if not ok_avail:
                missing.append("available_at")
            else:
                inner["available_at"] = avail_out

        if missing:
            skipped.append({"decision_id": decision_id, "missing_fields": sorted(set(missing))})
            continue
        signal_rows.append({
            "date": inner["date"],
            "available_at": inner["available_at"],
            "symbol": symbol,
            "score": inner["score"],
            "horizon": horizon,
            "model_id": model_id,
            "fold": inner["fold"],
        })

    signal_rows.sort(key=lambda r: (r["date"], r["model_id"], r["symbol"]))
    skipped.sort(key=lambda s: s["decision_id"])
    return signal_rows, skipped
