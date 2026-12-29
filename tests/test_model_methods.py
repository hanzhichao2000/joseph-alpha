import json

import pytest
from _method_fixture import checkpoint, day, method

from joseph_alpha import model_release as mr


def select(parent, *items, decision=9):
    return mr.select(
        items,
        method=parent,
        model_version="1.0.0",
        arm="U",
        task="return",
        variant="A",
        decision_at=day(decision),
    )


def test_no_implicit_fit(tmp_path):
    parent = method(tmp_path)
    with pytest.raises(ValueError, match="checkpoint"):
        mr.load(*parent)
    with pytest.raises(ValueError, match="eligible"):
        select(parent)
    for update in ({"arm": "W"}, {"recipe_sha256": "1" * 64}, {"method_sha256": "2" * 64}):
        with pytest.raises(ValueError):
            checkpoint(tmp_path, parent, **update)
    old = checkpoint(tmp_path, parent)
    assert mr.load(*old[:3], method=parent)([5]) == [5]
    with pytest.raises(ValueError):
        mr.load(*old[:3])
    with pytest.raises(ValueError):
        mr.load(*old[:3], method=method(tmp_path, published=3))
    (parent[0] / "training/config.yaml").write_text("{}")
    with pytest.raises(ValueError):
        mr.load(*old[:3], method=parent)


def test_selection(tmp_path):
    parent = method(tmp_path)
    old = checkpoint(tmp_path, parent)
    fixed = checkpoint(tmp_path, parent, correction=1)
    assert select(parent, fixed, old) == fixed[1]
    assert select(parent, old) == old[1]
    with pytest.raises(ValueError):
        select(parent, old, decision=20)
    for k, v in [
        ("arm", "W"),
        ("task", "other"),
        ("observation_at", day(4)),
        ("generated_at", day(4)),
    ]:
        with pytest.raises(ValueError):
            select(parent, (*old[:3], {**old[3], k: v}))
    late = method(tmp_path, published=8)
    with pytest.raises(ValueError):
        select(late, checkpoint(tmp_path, late))
    with pytest.raises(ValueError):
        select(parent, checkpoint(tmp_path, parent, published=8))


@pytest.mark.parametrize("version", [1, True, 2.0, 3])
def test_unknown_or_downgraded_schema(tmp_path, version):
    parent = method(tmp_path)
    root, _, _, _ = checkpoint(tmp_path, parent)
    path = root / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["schema_version"] = version
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="schema|lineage"):
        mr.verify(root, manifest)


@pytest.mark.parametrize(
    "changes",
    [
        {"initialization": "warm_start"},
        {"initialization": "warm_start", "predecessor_sha256": "not-a-digest"},
        {"window": "unknown"},
        {"window": "rolling"},
        *[{"window": "rolling", "window_size": size} for size in (True, 0, -1)],
    ],
)
def test_bad_protocol(tmp_path, changes):
    with pytest.raises(ValueError):
        method(tmp_path, **changes)


def test_fit_observation(tmp_path):
    parent = method(tmp_path)
    for observation in (day(4), day(20)):
        with pytest.raises(ValueError):
            checkpoint(tmp_path, parent, observation_at=observation)
    item = checkpoint(tmp_path, parent)
    with pytest.raises(ValueError):
        select(parent, (*item[:3], {**item[3], "observation_at": day(5)}))


@pytest.mark.parametrize("retained", [False, None])
def test_retention_required(tmp_path, retained):
    with pytest.raises(ValueError):
        checkpoint(tmp_path, method(tmp_path), retained=retained)


def test_verified_monthly_assignment(tmp_path):
    parent = method(tmp_path)
    root, lock, receipt, event = checkpoint(tmp_path, parent)
    fit = json.loads((root / "fit.json").read_bytes())
    event.update(product="sample", observation_at=day(7))
    assignment = {
        key: fit[key] for key in ("study_id", "run_id", "method_sha256", "fit_id", "arm", "task")
    }
    assignment.update(
        observation_at=day(7), fit_sha256=lock["fit_sha256"], product="sample", variant="A"
    )
    event["assignment"] = assignment
    item = root, lock, receipt, event
    assert select(parent, item) == lock
    for key in assignment:
        event["assignment"] = {**assignment, key: "wrong"}
        with pytest.raises(ValueError):
            select(parent, item)
    event.update(
        assignment={**assignment, "observation_at": day(20)},
        observation_at=day(20),
        generated_at=day(20),
        prediction_available_at=day(20),
    )
    with pytest.raises(ValueError):
        select(parent, item, decision=20)
