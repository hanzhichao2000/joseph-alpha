"""Pinned model release consumption. All local locks and adapter code must come from trusted storage."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

Record = dict[str, Any]
Predict = Callable[[list[float]], list[float]]


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _digest(data: object) -> str:
    return sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _file(path: Path) -> str:
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def _time(value: str) -> datetime:
    _require(isinstance(value, str) and "T" in value, "unknown clock")
    instant = datetime.fromisoformat(value)
    _require(instant.tzinfo, "missing timezone")
    return instant


@dataclass(frozen=True)
class Kronos:
    """Installed local-only factory and external component files indexed by component name."""

    paths: dict[str, Path]
    factory: Callable[[dict[str, Path], Record, Record], Predict]

    def build(self, manifest: Record, contract: Record) -> Predict:
        files = dict(self.paths)
        for key in ("source", "tokenizer", "base", "head", "preprocessor"):
            path = files.get(key)
            _require(path and path.is_file() and not path.is_symlink(), f"missing component {key}")
            assert path is not None
            spec = manifest["components"][key]
            _require(
                spec["revision"] and spec["config"] and _file(path) == spec["sha256"],
                f"incorrect {key}",
            )
        for name, component in (
            ("model.npz", "head"),
            ("preprocessor_config.json", "preprocessor"),
        ):
            if name in manifest["files"]:
                _require(
                    manifest["files"][name]["sha256"]
                    == manifest["components"][component]["sha256"],
                    f"unbound {component}",
                )
        with np.load(files["head"], allow_pickle=False) as weights:
            shapes = {k: list(weights[k].shape) for k in weights.files}
            _require(
                shapes and shapes == manifest["components"]["head"]["config"]["shapes"],
                "head dimensions",
            )
        predict = self.factory(files, contract, manifest["components"])

        def checked(values: list[float]) -> list[float]:
            shape = list(np.shape(values))
            dimensions = contract["dimensions"]
            if "window" in contract:
                window = contract["window"]
                _require(
                    type(window) is int and shape and 0 < shape[0] <= window, "input dimensions"
                )
                shape[0] = window
            _require(shape == dimensions, "input dimensions")
            return predict(values)

        return checked


def _build(root: Path, manifest: Record, contract: Record, kronos: Kronos | None) -> Predict:
    if manifest["backend"] == "kronos" and kronos:
        return kronos.build(manifest, contract)
    _require(manifest["backend"] == "linear", "unknown or unavailable adapter")
    weights = json.loads((root / "weights.json").read_bytes())
    inverse = contract["inverse"]

    def linear(values: list[float]) -> list[float]:
        _require(0 < len(values) <= contract["window"], "input dimensions")
        return [
            (value * weights["slope"] + weights["bias"]) * inverse["scale"] + inverse["offset"]
            for value in values
        ]

    return linear


def _inventory(root: Path, manifest: Record) -> None:
    _require(not root.is_symlink(), "linked bundle")
    _require(
        _digest(json.loads((root / "manifest.json").read_bytes())) == _digest(manifest),
        "manifest mismatch",
    )
    files = {}
    for path in root.rglob("*"):
        _require(not path.is_symlink(), "linked content")
        if not path.is_dir() and path != root / "manifest.json":
            _require(path.is_file(), "non-file content")
            files[path.relative_to(root).as_posix()] = {
                "size": path.stat().st_size,
                "sha256": _file(path),
            }
    _require(files == manifest["files"], "file integrity")


def _schema(manifest: Record) -> int:
    version = manifest.get("schema_version")
    _require(type(version) is int and version in (1, 2), "unsupported schema")
    if version == 1:
        _require(
            not ({"kind", "method_sha256", "fit_sha256"} & manifest.keys())
            and "fit.json" not in manifest["files"]
            and "training/walk_forward.yaml" not in manifest["files"],
            "invalid v1 lineage",
        )
    return int(manifest["schema_version"])


def verify(root: Path, manifest: Record, *, kronos: Kronos | None = None) -> None:
    """Validate local contents and run each checkpoint variant's reference vectors."""
    _require(
        _schema(manifest) == 1
        or (manifest["schema_version"] == 2 and manifest.get("kind") == "checkpoint"),
        "checkpoint required",
    )
    _inventory(root, manifest)
    _require(manifest["variants"], "missing variants")
    for variant in manifest["variants"].values():
        contract = variant["contract"]
        _require(
            {
                "legs",
                "dimensions",
                "window",
                "missing",
                "proxy",
                "fusion",
                "task",
                "units",
                "inverse",
            }
            <= contract.keys(),
            "incomplete contract",
        )
        predict = _build(root, manifest, contract, kronos)
        references = variant["references"]
        _require({r["regime"] for r in references} == {"full", "short"}, "reference coverage")
        for ref in references:
            _require(
                (len(ref["inputs"]) == contract["window"]) == (ref["regime"] == "full"),
                "reference regime",
            )
            expected = ref["expected"]
            _require(expected and ref["sha256"] == _digest(expected), "reference digest")
            actual = predict(ref["inputs"])
            atol = ref["atol"]
            _require(
                math.isfinite(atol)
                and atol >= 0
                and len(actual) == len(expected)
                and all(
                    math.isfinite(x) and abs(x - y) <= atol
                    for x, y in zip(actual, expected, strict=True)
                ),
                "reference prediction mismatch",
            )
