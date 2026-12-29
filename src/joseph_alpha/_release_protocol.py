"""Validate the method schedule before resolving any fit."""

import re
from itertools import pairwise

from ._model_validation import Record, _require, _time

PROTOCOL = {
    "calendar_revision",
    "timezone",
    "window",
    "warmup",
    "cadence",
    "cutoff",
    "maturity",
    "normalization",
    "seeds",
    "initialization",
    "prediction_intervals",
    "correction_policy",
}


def validate_protocol(protocol: Record) -> None:
    _require(PROTOCOL <= protocol.keys() and protocol["prediction_intervals"], "bad protocol")
    periods = sorted(
        (_time(i["valid_from"]), _time(i["valid_until"])) for i in protocol["prediction_intervals"]
    )
    _require(
        all(a < b for a, b in periods) and all(a[1] <= b[0] for a, b in pairwise(periods)),
        "ambiguous schedule",
    )
    window = protocol["window"]
    size = protocol.get("window_size")
    _require(
        window == "expanding" or (window == "rolling" and type(size) is int and size > 0),
        "invalid training window",
    )
    start = protocol["initialization"]
    predecessor = protocol.get("predecessor_sha256")
    _require(
        start == "from_scratch"
        or (
            start == "warm_start"
            and isinstance(predecessor, str)
            and re.fullmatch("[0-9a-f]{64}", predecessor)
        ),
        "invalid initialization or unpinned predecessor",
    )


def validate_observation(event: Record, fit: Record, manifest: Record) -> None:
    """Cross-check a trusted study assignment without launching a research run."""
    if "assignment" not in event:
        if "observation_at" in event:
            _require(
                _time(event["observation_at"]) == _time(fit["observation_at"]),
                "observation mismatch",
            )
        return
    key = event["assignment"]
    product = event.get("product")
    _require(
        isinstance(key, dict)
        and isinstance(product, str)
        and product.strip()
        and key.get("product") == product
        and key.get("variant") == event.get("variant")
        and key.get("fit_sha256") == manifest["fit_sha256"]
        and all(
            key.get(k) == fit[k]
            for k in ("study_id", "run_id", "method_sha256", "fit_id", "arm", "task")
        )
        and _time(key.get("observation_at", "")) == _time(event.get("observation_at", "")),
        "study assignment mismatch",
    )
