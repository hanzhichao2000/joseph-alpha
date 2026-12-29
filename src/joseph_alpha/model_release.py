"""Online resolution and offline loading of pinned releases."""

from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from ._model_validation import (
    Kronos,
    Predict,
    Record,
    _build,
    _digest,
    _require,
    _time,
    verify,
)
from ._release_download import Transport
from ._release_download import retrieve as _retrieve
from ._release_identity import METHOD_FILES, Method, locked, method_identity

__all__ = [
    "METHOD_FILES",
    "Kronos",
    "Transport",
    "load",
    "retrieve",
    "retrieve_method",
    "select",
    "verify",
]


def retrieve_method(receipt: Record, transport: Transport, cache: Path) -> tuple[Path, Record]:
    """Download and lock a method independently of any fitted parameters."""
    return _retrieve(receipt, transport, cache, lambda root: method_identity(root, receipt)[1])


def retrieve(
    receipt: Record,
    transport: Transport,
    cache: Path,
    *,
    variant: str,
    kronos: Kronos | None = None,
    method: Method | None = None,
) -> tuple[Path, Record]:
    """Download one checkpoint. The pinned parent method is required for v2."""

    def check(root: Path) -> Record:
        manifest, lock = locked(root, receipt, variant, method)
        verify(root, manifest, kronos=kronos)
        return lock

    return _retrieve(receipt, transport, cache, check)


def load(
    root: Path,
    lock: Record,
    receipt: Record,
    *,
    method: Method | None = None,
    kronos: Kronos | None = None,
) -> Predict:
    """Load without transport access. Supply the independently persisted consumer lock."""
    _require(lock.get("kind") != "method", "missing checkpoint for inference")
    manifest, expected = locked(root, receipt, lock["variant"], method)
    _require(_digest(expected) == _digest(lock), "lock mismatch")
    verify(root, manifest, kronos=kronos)
    return _build(root, manifest, manifest["variants"][lock["variant"]]["contract"], kronos)


def select(
    candidates: Iterable[tuple[Path, Record, Record, Record]],
    *,
    model_version: str,
    variant: str,
    decision_at: str,
    method: Method | None = None,
    arm: str | None = None,
    task: str | None = None,
) -> Record:
    """Return the unique latest actual lock for one prediction key and decision."""
    decision = _time(decision_at)
    if method is None:
        _require(arm is None and task is None, "arm and task require a method")
    else:
        _require(arm and task, "method selection requires explicit arm and task")
    eligible: dict[tuple[datetime, int], Record] = {}
    for root, lock, receipt, event in candidates:
        _require(lock.get("kind") != "method", "missing checkpoint for selection")
        manifest, expected = locked(root, receipt, lock["variant"], method, event)
        _require(_digest(lock) == _digest(expected), "lock mismatch")
        if manifest["model_version"] != model_version or lock["variant"] != variant:
            continue
        if (
            event.get("clock") != "actual"
            or event.get("fit_id") != lock["fit_id"]
            or event.get("variant") != variant
        ):
            continue
        try:
            if method is not None:
                start = _time(manifest["valid_from"])
                generated = _time(event["generated_at"])
                if not (
                    event.get("arm") == arm == lock["arm"]
                    and event.get("task") == task == lock["task"]
                    and start <= generated <= decision < _time(manifest["valid_until"])
                    and _time(method[2]["verified_published_at"]) <= generated
                    and (
                        "observation_at" not in event
                        or start <= _time(event["observation_at"]) <= generated
                    )
                ):
                    continue
            fit = _time(manifest["fit_at"])
            published = _time(receipt["verified_published_at"])
            if not (
                _time(manifest["training_cutoff"])
                <= fit
                <= _time(manifest["fit_completed_at"])
                <= published
            ):
                continue
            if not (
                max(
                    published,
                    _time(manifest["declared_available_at"]),
                    _time(event["input_available_at"]),
                )
                <= _time(event["generated_at"])
                <= _time(event["prediction_available_at"])
                <= decision
            ):
                continue
        except (KeyError, ValueError):
            continue
        correction = manifest["correction"]
        _require(type(correction) is int and correction >= 0, "invalid correction")
        key = fit, correction
        _require(key not in eligible, "ambiguous ranking")
        eligible[key] = lock
    _require(eligible, "no eligible release")
    return eligible[max(eligible)]
