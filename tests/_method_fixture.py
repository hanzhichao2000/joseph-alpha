"""Standalone method and retained checkpoint consumption."""

import io
import json
import tarfile
from hashlib import sha256

from joseph_alpha import model_release as mr
from joseph_alpha._model_validation import _file


def day(n):
    return f"2026-01-{n:02}T00:00:00Z"


CONTRACT = {
    "legs": ["price"],
    "dimensions": [1],
    "window": 2,
    "missing": "zero",
    "proxy": "none",
    "fusion": "identity",
    "task": "return",
    "units": "ratio",
    "inverse": {"scale": 1, "offset": 0},
}
INTERVAL = {"valid_from": day(5), "valid_until": day(20)}
COMMON = {
    "repository": "example/model",
    "schema_version": 2,
    "backend": "linear",
    "model_version": "1.0.0",
}


def digest(b):
    return sha256(b).hexdigest()


class Remote:
    def __init__(self, manifest, files, published, rid):
        manifest["files"] = {k: {"size": len(v), "sha256": digest(v)} for k, v in files.items()}
        raw = json.dumps(manifest).encode()
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w:gz") as tar:
            for k, v in {**files, "manifest.json": raw}.items():
                info = tarfile.TarInfo(k)
                info.size = len(v)
                tar.addfile(info, io.BytesIO(v))
        self.content = stream.getvalue()
        self.index = {
            "repository": manifest["repository"],
            "tag": manifest["tag"],
            "release_id": rid,
            "resolved_commit": "b" * 40,
            "verified_published_at": day(published),
            "manifest_sha256": digest(raw),
            "assets": [
                {"name": "model.tar.gz", "sha256": digest(self.content), "size": len(self.content)}
            ],
        }
        self.receipt = {
            **self.index,
            "verification_evidence": {**self.index, "observed_at": day(25)},
        }

    def inspect(self, *args):
        return self.index

    def download(self, *args):
        return self.content


def method(cache, published=2, **updates):
    protocol = {
        "calendar_revision": "a" * 64,
        "timezone": "UTC",
        "window": "expanding",
        "warmup": 9,
        "cadence": "monthly",
        "cutoff": "00:00:00Z",
        "maturity": "strict",
        "normalization": "identity",
        "seeds": {"U": 11, "W": 13},
        "initialization": "from_scratch",
        "prediction_intervals": [INTERVAL],
        "correction_policy": "append_only",
    }
    files = {name: b'{"a":1}' for name in mr.METHOD_FILES}
    files["training/walk_forward.yaml"] = json.dumps(protocol | updates).encode()
    t = Remote(
        {
            **COMMON,
            "kind": "method",
            "tag": "v1.0.0",
            "arms": ["U", "W"],
            "variants": {"A": {"contract": CONTRACT}},
        },
        files,
        published,
        1,
    )
    return (*mr.retrieve_method(t.receipt, t, cache), t.receipt)


def checkpoint(cache, parent, published=5, correction=0, **updates):
    files = {name: b'{"a":1}' for name in mr.METHOD_FILES if name != "training/walk_forward.yaml"}
    files["weights.json"] = b'{"slope":1,"bias":0}'
    files["training/config.yaml"] = b'{"seed":11}'
    fit = {
        "method_sha256": parent[1]["manifest_sha256"],
        "fit_id": f"jan-{correction}",
        "run_id": "run",
        "arm": "U",
        "task": "return",
        "training_cutoff": day(1),
        "fit_at": day(2),
        "fit_completed_at": day(3),
        "declared_available_at": day(4),
        "correction": correction,
        **INTERVAL,
    }
    state = {
        "fit_id": fit["fit_id"],
        "run_id": fit["run_id"],
        "weights_sha256": digest(files["weights.json"]),
    }
    record = {
        **fit,
        "study_id": "study",
        "observation_at": day(6),
        "retained": True,
        "protocol_sha256": _file(parent[0] / "training/walk_forward.yaml"),
        "fitted_transforms": CONTRACT["inverse"],
        "config": {"seed": 11},
        "trainer_state": state,
        "environment": {"a": 1},
        "metrics": {"a": 1},
        **{
            f"{k}_sha256": digest(
                files["training/config.yaml"] if k == "recipe" else files["training/dataset.yaml"]
            )
            for k in ("dataset", "features", "splits", "recipe")
        },
    }
    record.update(updates)
    if record["retained"] is None:
        del record["retained"]
    files["fit.json"] = json.dumps(record).encode()
    files["training/trainer_state.json"] = json.dumps(state).encode()
    refs = [
        {"inputs": x, "expected": x, "regime": r, "sha256": mr._digest(x), "atol": 0}
        for x, r in [([1, 2], "full"), ([2], "short")]
    ]
    t = Remote(
        {
            **COMMON,
            **fit,
            "kind": "checkpoint",
            "tag": "checkpoint-" + fit["fit_id"],
            "fit_sha256": digest(files["fit.json"]),
            "variants": {"A": {"contract": CONTRACT, "references": refs}},
        },
        files,
        published,
        2 + correction,
    )
    root, lock = mr.retrieve(t.receipt, t, cache, variant="A", method=parent)
    event = {
        "clock": "actual",
        "fit_id": fit["fit_id"],
        "arm": "U",
        "task": "return",
        "variant": "A",
        "observation_at": day(6),
        "input_available_at": day(4),
        "generated_at": day(7),
        "prediction_available_at": day(8),
    }
    return root, lock, t.receipt, event
