"""Terminal window cutoff, skip and partial-exit provenance helpers."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Any

from ._factor_rules import WindowSpec

if TYPE_CHECKING:
    from .factor_to_weight import FactorToWeight

Terminal = tuple[int, str, date]


def window_end(window: WindowSpec, hold: int, known: Terminal | None) -> int:
    caps = [x for x in (window.e_idx, known[0] if known else None) if x is not None]
    return min([window.d_entry + hold, *caps])


def admissible(st: FactorToWeight, t_idx: int, e_idx: int | None) -> bool:
    if e_idx is None:
        return True
    if st.require_complete:
        return t_idx + st.hold <= e_idx
    return t_idx + 1 <= e_idx


def skip_fields(reason: str, exit_day: date) -> dict[str, Any]:
    return {
        "skipped": True, "skip_reason": reason, "terminal_reason": reason,
        "terminal_exit_session": exit_day.isoformat(),
    }


def skip_record(
    product: str, day: date, signal_day: date, reason: str, exit_day: date
) -> dict[str, Any]:
    return {
        "product": product, "day": day.isoformat(), "signal_day": signal_day.isoformat(),
        "skipped": True, "reason": reason, "skip_reason": reason,
        "terminal_reason": reason, "terminal_exit_session": exit_day.isoformat(),
    }


def latch_view_terminals(
    latched: dict[str, list[Terminal]], view_terms: list[tuple[str, int, str, date]]
) -> dict[str, list[Terminal]]:
    """Latch observed view terminals immutably; omission never cancels, min e_idx wins."""
    merged: dict[str, list[Terminal]] = {p: list(items) for p, items in latched.items()}
    for product, idx, reason, exit_day in view_terms:
        entry = (idx, reason, exit_day)
        entries = merged.setdefault(product, [])
        if entry not in entries:
            entries.append(entry)
    return merged


def partial_cut_fields(
    st: FactorToWeight, cut_windows: list[WindowSpec], reason: str, exit_day: date
) -> dict[str, Any]:
    """JSON-safe early-termination summary plus per-window details in terminal_windows.

    Top-level completed_intervals is the minimum intervals among windows cut on this
    session; each terminal_windows item holds exact per-window values.
    """
    exit_idx = st.session_index[exit_day]
    entries: list[dict[str, Any]] = []
    for window in sorted(cut_windows, key=lambda w: w.d_entry):
        entries.append({
            "signal_day": window.provenance["signal_day"],
            "entry_session": st._all_dates[window.d_entry].isoformat(),
            "exit_session": exit_day.isoformat(),
            "completed_intervals": exit_idx - window.d_entry,
            "partial": True,
            "terminal_reason": reason,
        })
    return {
        "partial": True,
        "completed_intervals": min(e["completed_intervals"] for e in entries),
        "terminal_reason": reason,
        "terminal_windows": entries,
    }
