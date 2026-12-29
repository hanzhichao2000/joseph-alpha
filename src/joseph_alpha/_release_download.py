"""Verified archive download and atomic installation."""

import re
import tarfile
import tempfile
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Protocol

from ._model_validation import Record, _digest, _require, _time


class Transport(Protocol):
    def inspect(self, repository: str, release_id: int) -> Record: ...
    def download(self, repository: str, release_id: int, name: str) -> bytes: ...


def _unpack(archive: Path, target: Path) -> None:
    with tarfile.open(archive, "r:gz") as tar:
        for entry in tar:
            path = Path(entry.name)
            _require(
                entry.isfile()
                and not path.is_absolute()
                and ".." not in path.parts
                and str(path) == entry.name,
                "unsafe archive",
            )
            output = target / path
            output.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(entry)
            _require(source, "missing file")
            assert source is not None
            with source, output.open("xb") as stream:
                while chunk := source.read(1024 * 1024):
                    stream.write(chunk)


def retrieve(
    receipt: Record,
    transport: Transport,
    cache: Path,
    check: Callable[[Path], Record],
) -> tuple[Path, Record]:
    """Resolve the pinned receipt against live metadata and atomically populate a private cache."""
    index = _receipt(receipt)
    repo, rid = index["repository"], index["release_id"]
    try:
        actual = transport.inspect(repo, rid)
    except Exception:  # noqa: BLE001 - suppress transport credential details
        raise ValueError("release access failed") from None
    _require(_digest(actual) == _digest(index), "release changed")
    cache.mkdir(parents=True, exist_ok=True)
    root = cache / _digest(index)
    if root.exists() or root.is_symlink():
        lock = check(root)
        return root, lock
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        archive = Path(tmp) / "bundle"
        with archive.open("wb") as stream:
            for part in index["assets"]:
                try:
                    data = transport.download(repo, rid, part["name"])
                except Exception:  # noqa: BLE001 - suppress transport credential details
                    raise ValueError("asset access failed") from None
                _require(
                    len(data) == part["size"] and sha256(data).hexdigest() == part["sha256"],
                    "asset integrity",
                )
                stream.write(data)
        target = Path(tmp) / "model"
        target.mkdir(mode=0o700)
        _unpack(archive, target)
        lock = check(target)
        target.rename(root)
        return root, lock


def _receipt(receipt: Record) -> Record:
    index = dict(receipt)
    evidence = dict(index.pop("verification_evidence"))
    observed = _time(evidence.pop("observed_at"))
    _require(
        _digest(evidence) == _digest(index) and observed >= _time(index["verified_published_at"]),
        "invalid publication evidence",
    )
    _require(
        re.fullmatch("[0-9a-f]{40}", index["resolved_commit"]) and index["release_id"] > 0,
        "invalid release identity",
    )
    assets = index["assets"]
    _require(
        assets
        and [a["name"] for a in assets]
        == (
            ["model.tar.gz"]
            if len(assets) == 1
            else [f"model.tar.gz.part{i:04d}" for i in range(1, len(assets) + 1)]
        ),
        "invalid asset list",
    )
    return index
