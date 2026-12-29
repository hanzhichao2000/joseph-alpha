"""Validate method lineage independently of checkpoint inference."""

import json
from pathlib import Path

from ._model_validation import Record, _digest, _file, _inventory, _require, _schema, _time
from ._release_download import _receipt
from ._release_protocol import validate_observation, validate_protocol

Method = tuple[Path, Record, Record]
METHOD_FILES = frozenset(
    {
        "README.md",
        "config.json",
        "preprocessor_config.json",
        "training/config.yaml",
        "training/walk_forward.yaml",
        "training/dataset.yaml",
        "training/features.yaml",
        "training/labels.yaml",
        "training/splits.yaml",
        "training/environment.lock",
        "training/README.md",
        "evaluation/config.yaml",
        "evaluation/metrics.json",
        "evaluation/report.md",
        "examples/reproduce.py",
        "examples/inference.py",
    }
)
FIT_FIELDS = (
    "method_sha256",
    "fit_id",
    "run_id",
    "arm",
    "task",
    "training_cutoff",
    "fit_at",
    "fit_completed_at",
    "declared_available_at",
    "valid_from",
    "valid_until",
    "correction",
)


def _base(root: Path, receipt: Record) -> tuple[Record, Record]:
    index = _receipt(receipt)
    path = root / "manifest.json"
    _require(
        not root.is_symlink()
        and path.is_file()
        and not path.is_symlink()
        and _file(path) == index["manifest_sha256"],
        "manifest integrity",
    )
    manifest = json.loads(path.read_bytes())
    _require(all(manifest[k] == index[k] for k in ("repository", "tag")), "identity mismatch")
    lock = {
        k: index[k]
        for k in ("repository", "release_id", "tag", "resolved_commit", "manifest_sha256", "assets")
    }
    lock["receipt_sha256"] = _digest(receipt)
    return manifest, lock


def method_identity(root: Path, receipt: Record) -> tuple[Record, Record, Record]:
    manifest, lock = _base(root, receipt)
    _require(_schema(manifest) == 2 and manifest.get("kind") == "method", "expected method")
    _inventory(root, manifest)
    _require(
        manifest["tag"] == "v" + manifest["model_version"]
        and manifest["arms"]
        and manifest["variants"]
        and set(manifest["files"]) == METHOD_FILES
        and "fit_id" not in manifest,
        "invalid method",
    )
    protocol = json.loads((root / "training/walk_forward.yaml").read_bytes())
    validate_protocol(protocol)
    lock.update(kind="method", model_version=manifest["model_version"])
    return manifest, lock, protocol


def _lineage(
    root: Path, manifest: Record, lock: Record, method: Method, event: Record | None
) -> None:
    parent, parent_lock, receipt = method
    definition, expected, protocol = method_identity(parent, receipt)
    _require(_digest(expected) == _digest(parent_lock), "method lock mismatch")
    _require(
        manifest["method_sha256"] == parent_lock["manifest_sha256"]
        and all(definition[k] == manifest[k] for k in ("repository", "model_version", "backend"))
        and manifest["tag"] == "checkpoint-" + manifest["fit_id"]
        and lock["release_id"] != parent_lock["release_id"]
        and manifest["arm"] in definition["arms"],
        "wrong method lineage",
    )
    _inventory(root, manifest)
    _require("fit.json" in manifest["files"], "missing fit record")
    _require(manifest["fit_sha256"] == manifest["files"]["fit.json"]["sha256"], "fit integrity")
    fit = json.loads((root / "fit.json").read_bytes())
    _require(
        fit["study_id"]
        and fit.get("retained") is True
        and fit["config"]["seed"] == protocol["seeds"][fit["arm"]]
        and type(manifest["correction"]) is int
        and manifest["correction"] >= 0
        and all(fit[k] == manifest[k] for k in FIT_FIELDS)
        and fit["protocol_sha256"] == definition["files"]["training/walk_forward.yaml"]["sha256"],
        "fit lineage mismatch",
    )
    for key, file in (
        ("config", "training/config.yaml"),
        ("trainer_state", "training/trainer_state.json"),
        ("environment", "training/environment.lock"),
        ("metrics", "evaluation/metrics.json"),
    ):
        _require(
            _digest(fit[key]) == _digest(json.loads((root / file).read_bytes())),
            "fit evidence mismatch",
        )
    state = fit["trainer_state"]
    _require(state["run_id"] == fit["run_id"] and state["fit_id"] == fit["fit_id"], "wrong run")
    if manifest["backend"] == "linear":
        _require(
            state["weights_sha256"] == manifest["files"]["weights.json"]["sha256"], "wrong weights"
        )
    for key, name in (
        ("dataset", "dataset"),
        ("features", "features"),
        ("splits", "splits"),
        ("recipe", "config"),
    ):
        _require(
            fit[key + "_sha256"] == manifest["files"][f"training/{name}.yaml"]["sha256"],
            "fit input mismatch",
        )
    interval = {k: fit[k] for k in ("valid_from", "valid_until")}
    _require(
        interval in protocol["prediction_intervals"]
        and _time(fit["valid_from"])
        <= _time(fit.get("observation_at"))
        < _time(fit["valid_until"]),
        "invalid fit interval",
    )
    if event is not None:
        validate_observation(event, fit, manifest)
    for name, data in manifest["variants"].items():
        contract = data["contract"]
        _require(
            name in definition["variants"]
            and contract["task"] == fit["task"]
            and _digest(contract) == _digest(definition["variants"][name]["contract"])
            and contract["inverse"] == fit["fitted_transforms"],
            "variant lineage mismatch",
        )
    lock.update(
        kind="checkpoint",
        method_lock_sha256=_digest(parent_lock),
        fit_sha256=manifest["fit_sha256"],
        arm=fit["arm"],
        task=fit["task"],
    )


def locked(
    root: Path, receipt: Record, variant: str, method: Method | None, event: Record | None = None
) -> tuple[Record, Record]:
    manifest, lock = _base(root, receipt)
    if _schema(manifest) == 2:
        _require(manifest.get("kind") == "checkpoint", "missing checkpoint for inference")
        if method is None:
            raise ValueError("checkpoint needs a verified method")
        _lineage(root, manifest, lock, method, event)
    else:
        _require(method is None, "unsupported method linkage")
    _require(variant and variant in manifest["variants"], "explicit variant required")
    lock.update(
        fit_id=manifest["fit_id"],
        variant=variant,
        contract_sha256=_digest(manifest["variants"][variant]["contract"]),
    )
    return manifest, lock
