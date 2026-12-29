import io
import json
import tarfile
from hashlib import sha256

import pytest

from joseph_alpha import model_release as mr
from joseph_alpha._model_validation import _file


def stamp(i):
    return f"2026-02-{i:02d}T00:00:00Z"


class Transport:
    def __init__(self, root, fit=1, correction=0, published=5):
        repo = "example/model"
        weights = {"slope": 1, "bias": 0}
        root.mkdir()
        (root / "weights.json").write_text(json.dumps(weights))
        variants = {}
        for name, offset in [("A", 0), ("C", 1)]:
            refs = []
            for regime, inputs in [("short", [2]), ("full", [2, 3])]:
                expected = [x + offset for x in inputs]
                refs.append(
                    {
                        "regime": regime,
                        "inputs": inputs,
                        "expected": expected,
                        "sha256": mr._digest(expected),
                        "atol": 0,
                    }
                )
            contract = {
                "legs": ["price"],
                "dimensions": [1],
                "window": 2,
                "missing": "zero",
                "proxy": "none",
                "fusion": "identity",
                "task": "return",
                "units": "ratio",
                "inverse": {"scale": 1, "offset": offset},
            }
            variants[name] = {"contract": contract, "references": refs}
        self.manifest = {
            "schema_version": 1,
            "repository": repo,
            "tag": "v1",
            "model_version": "1",
            "backend": "linear",
            "fit_id": f"fit-{fit}-{correction}",
            "correction": correction,
            "fit_at": stamp(fit),
            "fit_completed_at": stamp(fit + 1),
            "training_cutoff": stamp(1),
            "declared_available_at": stamp(3),
            "variants": variants,
            "files": {
                "weights.json": {
                    "size": (root / "weights.json").stat().st_size,
                    "sha256": _file(root / "weights.json"),
                }
            },
        }
        (root / "manifest.json").write_text(json.dumps(self.manifest))
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode="w:gz") as archive:
            for path in root.iterdir():
                archive.add(path, path.name)
        self.data = raw.getvalue()
        self.index = {
            "repository": repo,
            "tag": "v1",
            "release_id": 1,
            "resolved_commit": "a" * 40,
            "manifest_sha256": _file(root / "manifest.json"),
            "assets": [
                {
                    "name": "model.tar.gz",
                    "size": len(self.data),
                    "sha256": sha256(self.data).hexdigest(),
                }
            ],
            "verified_published_at": stamp(published),
        }
        self.receipt = dict(
            self.index, verification_evidence=dict(self.index, observed_at=stamp(20))
        )

    def inspect(self, *args):
        return self.index

    def download(self, *args):
        return self.data


def test_retrieve(tmp_path):
    t = Transport(tmp_path / "source")

    def pull(name):
        return mr.retrieve(t.receipt, t, tmp_path / "cache", variant=name)

    with pytest.raises(ValueError, match="variant"):
        pull("")
    root, a = pull("A")
    _, c = pull("C")
    assert mr.load(root, a, t.receipt)([3]) == [3]
    assert mr.load(root, c, t.receipt)([3]) == [4]
    with pytest.raises(ValueError, match="lock"):
        mr.load(root, dict(a, variant="C"), t.receipt)
    with pytest.raises(ValueError, match="publication"):
        mr.load(root, a, dict(t.receipt, release_id=2))
    (root / "weights.json").write_text("{}")
    with pytest.raises(ValueError, match="integrity"):
        pull("C")


def test_transport(tmp_path):
    t = Transport(tmp_path / "source")

    def pull():
        mr.retrieve(t.receipt, t, tmp_path / "cache", variant="A")

    t.data = b""
    with pytest.raises(ValueError, match="asset integrity"):
        pull()
    t.index["resolved_commit"] = "b" * 40
    with pytest.raises(ValueError, match="changed"):
        pull()

    def denied(*args):
        raise PermissionError("restricted")

    t.inspect = denied
    with pytest.raises(ValueError, match="^release access failed$"):
        pull()


def test_select(tmp_path):
    def candidate(n, fit, correction, published):
        t = Transport(tmp_path / n, fit, correction, published)
        root, lock = mr.retrieve(t.receipt, t, tmp_path / "cache", variant="A")
        event = {
            "clock": "actual",
            "fit_id": lock["fit_id"],
            "variant": "A",
            "input_available_at": stamp(7),
            "generated_at": stamp(8),
            "prediction_available_at": stamp(9),
        }
        return root, lock, t.receipt, event

    old = candidate("old", 1, 0, 7)
    first = candidate("first", 2, 0, 5)
    fix = candidate("fix", 2, 1, 5)
    late = candidate("late", 3, 0, 10)

    def select(*args):
        return mr.select(args, model_version="1", variant="A", decision_at=stamp(9))

    assert select(fix, late, first, old) == fix[1]
    assert select(old) == old[1]
    with pytest.raises(ValueError, match="ambiguous"):
        select(first, first)
    for key, value in [
        ("clock", "simulation"),
        ("input_available_at", stamp(9)),
        ("generated_at", stamp(11)),
        ("prediction_available_at", None),
        ("variant", "C"),
        ("fit_id", "other"),
    ]:
        with pytest.raises(ValueError, match="eligible"):
            select((*old[:3], dict(old[3], **{key: value})))


def test_swapped_reference(tmp_path):
    root = tmp_path / "source"
    t = Transport(root)
    variants = t.manifest["variants"]
    variants["A"]["references"][0] = variants["C"]["references"][0]
    (root / "manifest.json").write_text(json.dumps(t.manifest))
    with pytest.raises(ValueError, match="prediction mismatch"):
        mr.verify(root, t.manifest)
