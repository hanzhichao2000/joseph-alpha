import json

import numpy as np
import pytest

from joseph_alpha import model_release as mr
from joseph_alpha._model_validation import _file


def test_components(tmp_path, monkeypatch):
    def disconnected(*args):
        raise AssertionError("network")

    monkeypatch.setattr("socket.socket.connect", disconnected)
    components = {}
    paths = {}
    for k in ("source", "tokenizer", "base", "head", "preprocessor"):
        path = tmp_path / (k + ".npz")
        np.savez(path, w=np.ones(2))
        paths[k] = path
        components[k] = {
            "sha256": _file(path),
            "config": {"shapes": {"w": [2]}},
            "revision": "a" * 40,
        }
    manifest = {
        "components": components,
        "files": {"model.npz": {"sha256": _file(paths["head"])}},
    }

    def factory(paths, contract, identities):
        assert identities["head"]["config"]["shapes"] == {"w": [2]}
        return lambda x: x

    adapter = mr.Kronos(paths, factory)
    contract = {"dimensions": [1]}
    predict = adapter.build(manifest, contract)
    assert predict([3]) == [3]
    with pytest.raises(ValueError, match="input dimensions"):
        predict([3, 4])
    for k, component in components.items():
        original = component["sha256"]
        component["sha256"] = "0" * 64
        with pytest.raises(ValueError, match=k):
            adapter.build(manifest, contract)
        component["sha256"] = original
    manifest["files"]["model.npz"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="unbound head"):
        adapter.build(manifest, contract)
    paths["tokenizer"].unlink()
    with pytest.raises(ValueError, match="missing"):
        adapter.build(manifest, contract)


def test_kronos_reference_windows(tmp_path):
    root = tmp_path / "bundle"
    root.mkdir()
    paths, components = {}, {}
    for name in ("source", "tokenizer", "base", "head", "preprocessor"):
        path = tmp_path / f"{name}.npz"
        np.savez(path, w=np.ones(2))
        paths[name] = path
        components[name] = {
            "sha256": _file(path),
            "config": {"shapes": {"w": [2]}},
            "revision": "a" * 40,
        }
    adapter = mr.Kronos(paths, lambda *_: lambda values: [values[-1][0]])
    contract = {
        "dimensions": [2, 1],
        "window": 2,
        "legs": ["price"],
        "missing": "zero",
        "proxy": "none",
        "fusion": "identity",
        "task": "return",
        "units": "ratio",
        "inverse": {"scale": 1, "offset": 0},
    }
    ref = {"expected": [2], "sha256": mr._digest([2]), "atol": 0}
    full = {**ref, "regime": "full", "inputs": [[1], [2]]}
    short = {**ref, "regime": "short", "inputs": [[2]]}
    manifest = {
        "schema_version": 1,
        "backend": "kronos",
        "components": components,
        "files": {},
        "variants": {"A": {"contract": contract, "references": [full, short]}},
    }

    def verify():
        (root / "manifest.json").write_text(json.dumps(manifest))
        mr.verify(root, manifest, kronos=adapter)

    verify()
    for bad in (full["inputs"], [], [[1], [2], [2]], [[2, 3]]):
        short["inputs"] = bad
        with pytest.raises(ValueError, match="reference regime|input dimensions"):
            verify()
