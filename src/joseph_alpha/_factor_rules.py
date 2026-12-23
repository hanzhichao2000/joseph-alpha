"""Validation and rule helpers for FactorToWeight."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

RULES = ("sign", "long_only", "strength", "quantile", "always_long", "long_short")
SCHEDULING = ("disjoint", "tranche")


@dataclass(frozen=True)
class FactorConfig:
    factor: str
    rule: str
    hold: int
    instruments: dict[str, str]
    products: tuple[str, ...]
    alias_by_product: dict[str, str]
    scheduling: str
    units: float
    strength_scale: float
    tranche: float
    quantile_lookback: int
    quantiles: tuple[float, float]
    clock: str
    timezone: str
    decision_timing: str
    terminal_events: dict[str, list[tuple[date, str]]]
    terminal_capability: str | None
    require_complete: bool


@dataclass(frozen=True)
class WindowSpec:
    d_entry: int
    weight: float
    provenance: dict[str, Any]
    e_idx: int | None = None
    reason: str | None = None
    exit_date: date | None = None


def parse_day(value: Any, name: str) -> date:
    if isinstance(value, date):
        return value.date() if isinstance(value, datetime) else value
    if isinstance(value, str) and value:
        try:
            parsed = date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{name} must be an ISO date") from exc
        if parsed.isoformat() == value:
            return parsed
    raise ValueError(f"{name} must be a date or YYYY-MM-DD string")


def _positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be positive finite number")  # noqa: TRY004
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be positive finite number")
    return number


def validate_config(
    factor: str, rule: str, hold: int, instruments: Mapping[str, str], *,
    scheduling: str = "disjoint", units: float = 1.0, strength_scale: float = 1.0,
    tranche: float | None = None, quantile_lookback: int = 120,
    quantiles: Sequence[float] = (0.3, 0.7), clock: str = "index-bars-5m",
    timezone: str = "Asia/Shanghai", decision_timing: str = "same_close",
    terminal_events: Mapping[str, Any] | None = None,
    terminal_capability: str | None = None, require_complete: bool = False,
) -> FactorConfig:
    if not isinstance(factor, str) or not factor.strip():
        raise ValueError("factor must be non-empty text")
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; allowed rules: {list(RULES)}")
    if type(hold) is not int or hold < 1:
        raise ValueError("hold must be a positive non-bool integer")
    if scheduling not in SCHEDULING:
        raise ValueError(f"unknown scheduling {scheduling!r}; allowed: {list(SCHEDULING)}")
    if decision_timing != "same_close":
        raise ValueError(f"decision_timing must be same_close, got {decision_timing!r}")
    if type(require_complete) is not bool:
        raise ValueError("require_complete must be a bool")
    unit_val = _positive(units, "units")
    strength_val = _positive(strength_scale, "strength_scale")
    tranche_val = 1.0 / hold if tranche is None else _positive(tranche, "tranche")
    if not 0 < tranche_val <= 1:
        raise ValueError("tranche must be in (0, 1]")
    if type(quantile_lookback) is not int or quantile_lookback < 1:
        raise ValueError("quantile_lookback must be a positive integer")
    bad_q = (
        isinstance(quantiles, (str, bytes)) or not isinstance(quantiles, Sequence) or len(quantiles) != 2
        or any(isinstance(q, bool) or not isinstance(q, (int, float)) for q in quantiles)
    )
    if bad_q:
        raise ValueError("quantiles must be two numbers in [0, 1]")
    q_low, q_high = float(quantiles[0]), float(quantiles[1])
    if not (0.0 <= q_low < q_high <= 1.0):
        raise ValueError("quantiles must satisfy 0 <= q_low < q_high <= 1")
    if not isinstance(clock, str) or not clock.strip():
        raise ValueError("clock must be non-empty text")
    if not isinstance(timezone, str) or not timezone.strip():
        raise ValueError("timezone must be non-empty text")
    try:
        ZoneInfo(timezone)
    except KeyError as exc:
        raise ValueError(f"unknown timezone {timezone!r}") from exc
    bad_inst = (
        not isinstance(instruments, Mapping) or not instruments
        or any(not isinstance(k, str) or not k.strip() or k != k.strip() for k in instruments)
        or any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in instruments.values())
        or len(set(instruments.values())) != len(instruments)
    )
    if bad_inst:
        raise ValueError("instruments must map unique aliases one-to-one to single products")
    inst_copy = dict(instruments)
    products = tuple(inst_copy.values())
    term_map: dict[str, list[tuple[date, str]]] = {}
    if terminal_events is not None:
        if not isinstance(terminal_events, Mapping):
            raise ValueError("terminal_events must be a mapping")
        for key, val in terminal_events.items():
            product = key if key in products else inst_copy.get(key)
            if not isinstance(key, str) or product is None:
                raise ValueError("terminal_events key must be a configured product or alias")
            entries = list(val) if isinstance(val, list) else [val]
            for entry in entries:
                if isinstance(entry, tuple):
                    if len(entry) != 2:
                        raise ValueError("terminal_events tuple must be (exit_session, reason)")
                    raw_day, reason = entry
                else:
                    raw_day, reason = entry, "terminal"
                exit_day = parse_day(raw_day, "terminal_events")
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError("terminal_events reason must be non-empty text")
                term_map.setdefault(product, []).append((exit_day, reason))
    if terminal_capability is not None and (
        not isinstance(terminal_capability, str) or not terminal_capability.strip()
    ):
        raise ValueError("terminal_capability must be None or non-empty text")
    canonical_rule = "sign" if rule == "long_short" else rule
    alias_rev = {product: alias for alias, product in inst_copy.items()}
    return FactorConfig(
        factor, canonical_rule, hold, inst_copy, products, alias_rev, scheduling,
        unit_val, strength_val, tranche_val, quantile_lookback, (q_low, q_high), clock, timezone,
        decision_timing, term_map, terminal_capability, require_complete,
    )


def simple_rule_weight(rule: str, score: float, strength_scale: float) -> float:
    if rule == "sign":
        return float((score > 0) - (score < 0))
    if rule == "long_only":
        return 1.0 if score > 0 else 0.0
    if rule == "strength":
        return min(1.0, max(-1.0, score / strength_scale))
    if rule == "always_long":
        return 1.0
    raise ValueError(f"unknown direct rule {rule!r}")


def quantile_rule(score: float, prior: list[float], quantiles: tuple[float, float]) -> float:
    q_low, q_high = np.quantile(np.asarray(prior, dtype=float), list(quantiles), method="linear")
    return -1.0 if score <= float(q_low) else (1.0 if score >= float(q_high) else 0.0)


def parse_view_terminals(
    rows: Any, session_index: Mapping[date, int]
) -> list[tuple[str, int, str, date]]:
    if rows is None or isinstance(rows, (str, bytes, Mapping)):
        raise ValueError("terminal view rows must be an iterable of mappings")
    try:
        items = list(rows)
    except TypeError as exc:
        raise ValueError("terminal view rows must be iterable") from exc
    out: list[tuple[str, int, str, date]] = []
    for row in items:
        if not isinstance(row, Mapping):
            raise ValueError("malformed terminal row: expected mapping")  # noqa: TRY004
        if not {"product", "exit_session", "reason"} <= set(row):
            raise ValueError("malformed terminal row: missing fields")
        product = row["product"]
        reason = row["reason"]
        if not isinstance(product, str) or not product.strip():
            raise ValueError("malformed terminal row: invalid product")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("malformed terminal row: invalid reason")
        exit_day = parse_day(row["exit_session"], "exit_session")
        if exit_day not in session_index:
            raise ValueError(f"terminal exit_session {exit_day} not in session_index")
        out.append((product, session_index[exit_day], reason, exit_day))
    return out
