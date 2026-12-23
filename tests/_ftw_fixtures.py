from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from joseph_alpha.factor_to_weight import FactorToWeight
from joseph_alpha.forecasts import ExternalForecast

HEADER = "date,available_at,symbol,score,horizon,model_id,fold\n"
ZONE = ZoneInfo("Asia/Shanghai")


def session_dates(count: int, start: date = date(2030, 4, 1)) -> list[date]:
    days = []
    current = start
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def stamp(day: date, hour: int = 15, minute: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=ZONE)


def write_scores(
    root: Path, rows: list[tuple[date, str, str, float]], name: str = "scores.csv"
) -> Path:
    lines = [HEADER]
    for day, available, symbol, score in rows:
        lines.append(f"{day.isoformat()},{available},{symbol},{score!r},5,m,f1\n")
    path = root / name
    path.write_text("".join(lines))
    return path


def known_rows(
    days: list[date], scores: list[float], symbols: tuple[str, ...] = ("AU",)
) -> list[tuple[date, str, str, float]]:
    out = []
    for i, day in enumerate(days[: len(scores)]):
        for j, symbol in enumerate(symbols):
            value = scores[i] if j % 2 == 0 else -scores[i]
            out.append((day, stamp(day, 18, 0).isoformat(), symbol, value))
    return out


def make_strategy(
    forecast_obj: ExternalForecast,
    sessions: list[date],
    warmup: list[date],
    **kwargs,
) -> FactorToWeight:
    params = {"factor": "prediction", "rule": "sign", "hold": 1, "instruments": {"AU": "AU"}}
    params.update(kwargs)
    strategy = FactorToWeight(**params)
    strategy.plan(list(sessions), list(warmup))
    strategy.bind_factors({"prediction": forecast_obj})
    return strategy
