"""Session decision computation for FactorToWeight."""

from __future__ import annotations

from datetime import date, datetime
from math import fsum
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from ._factor_rules import WindowSpec, parse_view_terminals

if TYPE_CHECKING:
    from .factor_to_weight import FactorToWeight

Terminal = tuple[int, str, date]


def _window_end(window: WindowSpec, hold: int, known: Terminal | None) -> int:
    caps = [x for x in (window.e_idx, known[0] if known else None) if x is not None]
    return min([window.d_entry + hold, *caps])


def _rule_and_prov(
    st: FactorToWeight, product: str, signal_day: date, as_of: datetime
) -> tuple[float, dict[str, Any]]:
    symbol = st._cfg.alias_by_product[product]
    point = st.signal.at(signal_day, symbol, as_of)
    rw = st._rule_weight(float(point.score), signal_day, symbol, as_of)
    return rw, st._provenance(point, signal_day)


def _admissible(st: FactorToWeight, t_idx: int, e_idx: int | None) -> bool:
    if e_idx is None:
        return True
    if st.require_complete:
        return t_idx + st.hold <= e_idx
    return t_idx + 1 <= e_idx


def _skip_fields(reason: str, exit_day: date) -> dict[str, Any]:
    return {
        "skipped": True, "skip_reason": reason, "terminal_reason": reason,
        "terminal_exit_session": exit_day.isoformat(),
    }


def _skip_record(
    product: str, day: date, signal_day: date, reason: str, exit_day: date
) -> dict[str, Any]:
    return {
        "product": product, "day": day.isoformat(), "signal_day": signal_day.isoformat(),
        "skipped": True, "reason": reason, "skip_reason": reason,
        "terminal_reason": reason, "terminal_exit_session": exit_day.isoformat(),
    }


def _disjoint_product(
    st: FactorToWeight,
    product: str,
    t_idx: int,
    day: date,
    signal_day: date,
    as_of: datetime,
    known: Terminal | None,
    prior: WindowSpec | None,
) -> tuple[float, dict[str, Any], dict[str, Any] | None, WindowSpec | None]:
    cut_end = _window_end(prior, st.hold, known) if prior is not None else None
    if prior is not None and cut_end is not None and prior.d_entry <= t_idx < cut_end:
        return prior.weight, {
            **prior.provenance,
            "held": t_idx > prior.d_entry,
            "partial": False,
        }, None, prior

    rw, prov = _rule_and_prov(st, product, signal_day, as_of)
    e_idx = known[0] if known is not None else None
    admissible = _admissible(st, t_idx, e_idx)
    cut_today = (
        prior is not None and cut_end is not None and t_idx == cut_end
        and cut_end < prior.d_entry + st.hold
    )
    if cut_today and prior is not None and cut_end is not None:
        reason = known[1] if known is not None else (prior.reason or "terminal")
        exit_day = known[2] if known is not None else prior.exit_date
        if exit_day is None:
            raise ValueError("cut window lacks terminal exit date")
        inputs = {
            **prov, "held": False, "partial": True,
            "completed_intervals": cut_end - prior.d_entry,
            **_skip_fields(reason, exit_day),
        }
        skip = _skip_record(product, day, signal_day, reason, exit_day)
        return 0.0, inputs, skip, None

    if admissible:
        weight = rw * st.units
        window = WindowSpec(t_idx, weight, prov, e_idx, known[1] if known else None,
                            known[2] if known else None)
        return weight, {**prov, "held": False, "partial": False}, None, window

    assert known is not None
    inputs = {**prov, "held": False, "partial": False, **_skip_fields(known[1], known[2])}
    skip = _skip_record(product, day, signal_day, known[1], known[2])
    return 0.0, inputs, skip, None


def _tranche_product(
    st: FactorToWeight,
    product: str,
    t_idx: int,
    day: date,
    signal_day: date,
    as_of: datetime,
    known: Terminal | None,
    tranches: list[WindowSpec],
) -> tuple[float, dict[str, Any], dict[str, Any] | None, list[WindowSpec]]:
    rw, prov = _rule_and_prov(st, product, signal_day, as_of)
    e_idx = known[0] if known is not None else None
    admissible = _admissible(st, t_idx, e_idx)
    updated = list(tranches)
    skip: dict[str, Any] | None = None
    if admissible:
        updated.append(WindowSpec(t_idx, rw * st.tranche, prov, e_idx,
                                  known[1] if known else None, known[2] if known else None))
    else:
        assert known is not None
        skip = _skip_record(product, day, signal_day, known[1], known[2])

    active = [w for w in updated if w.d_entry <= t_idx < _window_end(w, st.hold, known)]
    weight = float(fsum(w.weight for w in active))
    prov_used = max(active, key=lambda w: w.d_entry).provenance if active else prov
    inputs: dict[str, Any] = {
        **prov_used, "held": False, "active_tranches": len(active), "partial": False,
    }
    if skip is not None and known is not None:
        inputs.update(_skip_fields(known[1], known[2]))
    remaining = [w for w in updated if _window_end(w, st.hold, known) > t_idx]
    return weight, inputs, skip, remaining


def compute_decisions(
    st: FactorToWeight, as_of: datetime, view: Any
) -> list[tuple[str, float]]:
    if st.signal is None:
        raise ValueError("factor must be bound via bind_factors before decide")
    day = as_of.astimezone(ZoneInfo(st._cfg.timezone)).date()
    if day == st.last_session:
        return []
    if day not in st.previous or day not in st.session_index:
        raise ValueError(f"session {day} is not planned with a previous session")
    t_idx = st.session_index[day]
    signal_day = st.previous[day]
    view_terms = (
        parse_view_terminals(view.rows(st.terminal_capability), st.session_index)
        if st.terminal_capability is not None else []
    )

    results: list[tuple[str, float]] = []
    pending: list[tuple[str, float, dict[str, Any]]] = []
    skips: list[dict[str, Any]] = []
    next_open: dict[str, WindowSpec] = {}
    next_tranches: dict[str, list[WindowSpec]] = {}

    for product in st.products:
        known_list: list[Terminal] = [
            (st.session_index[d], r, d) for d, r in st._cfg.terminal_events.get(product, [])
        ]
        known_list.extend(
            (idx, reason, exit_d)
            for p, idx, reason, exit_d in view_terms if p == product
        )
        known = min(known_list, key=lambda item: item[0]) if known_list else None
        if st.scheduling == "disjoint":
            weight, inputs, skip, state_w = _disjoint_product(
                st, product, t_idx, day, signal_day, as_of, known, st._open_disjoint.get(product)
            )
            if state_w is not None:
                next_open[product] = state_w
        else:
            weight, inputs, skip, state_list = _tranche_product(
                st, product, t_idx, day, signal_day, as_of, known, st._tranches.get(product, [])
            )
            next_tranches[product] = state_list
        if skip is not None:
            skips.append(skip)
        inputs.update({
            "sha256": st.signal.sha256, "model_id": st.signal.model_id, "rule": st.rule,
            "hold": st.hold, "scheduling": st.scheduling,
        })
        results.append((product, weight))
        pending.append((product, weight, inputs))

    for product, weight, inputs in pending:
        st.record_decision(day, as_of, product, weight=weight, **inputs)
    st.skipped_signals.extend(skips)
    st._open_disjoint = next_open
    if st.scheduling == "tranche":
        st._tranches = next_tranches
    st.last_session = day
    return results
