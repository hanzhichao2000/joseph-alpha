"""Session decision computation for FactorToWeight.

Mandatory terminal closes emit 0.0 without reading an inadmissible candidate
forecast; their decision inputs carry the closing open window's entry provenance
(score, fold, signal_day, available_at, assumed, assumption) plus candidate skip
fields, so no score is ever fabricated or taken from an ungated candidate row.
"""

from __future__ import annotations

from datetime import date, datetime
from math import fsum
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from ._factor_rules import WindowSpec, parse_view_terminals
from ._factor_terminal import (
    Terminal,
    admissible,
    latch_view_terminals,
    partial_cut_fields,
    skip_fields,
    skip_record,
    window_end,
)

if TYPE_CHECKING:
    from .factor_to_weight import FactorToWeight


def _point_prov(st: FactorToWeight, product: str, signal_day: date, as_of: datetime) -> tuple[Any, dict[str, Any]]:
    symbol = st._cfg.alias_by_product[product]
    point = st.signal.at(signal_day, symbol, as_of)
    return point, st._provenance(point, signal_day)


def _disjoint_product(
    st: FactorToWeight, product: str, t_idx: int, day: date, signal_day: date,
    as_of: datetime, known: Terminal | None, prior: WindowSpec | None,
) -> tuple[float, dict[str, Any], dict[str, Any] | None, WindowSpec | None]:
    cut_end = window_end(prior, st.hold, known) if prior is not None else None
    if prior is not None and cut_end is not None and prior.d_entry <= t_idx < cut_end:
        return prior.weight, {
            **prior.provenance,
            "held": t_idx > prior.d_entry,
            "partial": False,
        }, None, prior

    e_idx = known[0] if known is not None else None
    is_admissible = admissible(st, t_idx, e_idx)
    closing_prior = prior is not None and cut_end is not None and t_idx == cut_end

    if closing_prior and not is_admissible:
        assert prior is not None and cut_end is not None
        reason = known[1] if known is not None else (prior.reason or "terminal")
        exit_day = known[2] if known is not None else prior.exit_date
        if exit_day is None:
            raise ValueError("closing window lacks terminal exit date")
        inputs = {
            **prior.provenance, "held": False,
            **skip_fields(reason, exit_day),
            "candidate_signal_day": signal_day.isoformat(),
        }
        cut_windows = [prior] if cut_end < prior.d_entry + st.hold else []
        if cut_windows:
            inputs.update(partial_cut_fields(st, cut_windows, reason, exit_day))
        else:
            inputs["partial"] = False
        skip = skip_record(product, day, signal_day, reason, exit_day)
        return 0.0, inputs, skip, None

    point, prov = _point_prov(st, product, signal_day, as_of)
    if is_admissible:
        rw = st._rule_weight(float(point.score), signal_day, st._cfg.alias_by_product[product], as_of)
        weight = rw * st.units
        window = WindowSpec(t_idx, weight, prov, e_idx, known[1] if known else None,
                            known[2] if known else None)
        return weight, {**prov, "held": False, "partial": False}, None, window

    assert known is not None
    inputs = {**prov, "held": False, "partial": False, **skip_fields(known[1], known[2])}
    skip = skip_record(product, day, signal_day, known[1], known[2])
    return 0.0, inputs, skip, None


def _tranche_product(
    st: FactorToWeight, product: str, t_idx: int, day: date, signal_day: date,
    as_of: datetime, known: Terminal | None, tranches: list[WindowSpec],
) -> tuple[float, dict[str, Any], dict[str, Any] | None, list[WindowSpec]]:
    e_idx = known[0] if known is not None else None
    is_admissible = admissible(st, t_idx, e_idx)
    closing_prior = [
        w for w in tranches if w.d_entry < t_idx and window_end(w, st.hold, known) == t_idx
    ]
    cut_windows = [
        w for w in closing_prior if window_end(w, st.hold, known) < w.d_entry + st.hold
    ]

    if not is_admissible and closing_prior:
        assert known is not None
        reason, exit_day = known[1], known[2]
        remaining = [w for w in tranches if window_end(w, st.hold, known) > t_idx]
        src_prov = max(closing_prior, key=lambda w: w.d_entry).provenance
        inputs: dict[str, Any] = {
            **src_prov, "held": False, "active_tranches": len(remaining), "partial": False,
            **skip_fields(reason, exit_day), "candidate_signal_day": signal_day.isoformat(),
        }
        if cut_windows:
            inputs.update(partial_cut_fields(st, cut_windows, reason, exit_day))
        close_skip = skip_record(product, day, signal_day, reason, exit_day)
        return float(fsum(w.weight for w in remaining)), inputs, close_skip, remaining

    point, prov = _point_prov(st, product, signal_day, as_of)
    updated = list(tranches)
    skip: dict[str, Any] | None = None
    if is_admissible:
        rw = st._rule_weight(float(point.score), signal_day, st._cfg.alias_by_product[product], as_of)
        updated.append(WindowSpec(t_idx, rw * st.tranche, prov, e_idx,
                                  known[1] if known else None, known[2] if known else None))
    else:
        assert known is not None
        skip = skip_record(product, day, signal_day, known[1], known[2])

    active = [w for w in updated if w.d_entry <= t_idx < window_end(w, st.hold, known)]
    weight = float(fsum(w.weight for w in active))
    prov_used = max(active, key=lambda w: w.d_entry).provenance if active else prov
    inputs = {
        **prov_used, "held": False, "active_tranches": len(active), "partial": False,
    }
    if skip is not None and known is not None:
        inputs.update(skip_fields(known[1], known[2]))
    if cut_windows:
        cut_reason = known[1] if known is not None else (cut_windows[0].reason or "terminal")
        inputs.update(partial_cut_fields(st, cut_windows, cut_reason, day))
    remaining = [w for w in updated if window_end(w, st.hold, known) > t_idx]
    return weight, inputs, skip, remaining


def compute_decisions(st: FactorToWeight, as_of: datetime, view: Any) -> list[tuple[str, float]]:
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
    next_latched = latch_view_terminals(st._latched_view_terminals, view_terms)

    for product in st.products:
        known_list: list[Terminal] = (
            [(st.session_index[d], r, d) for d, r in st._cfg.terminal_events.get(product, [])]
            + next_latched.get(product, [])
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
    st._latched_view_terminals = next_latched
    st.last_session = day
    return results
