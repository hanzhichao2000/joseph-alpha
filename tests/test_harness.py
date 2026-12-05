import json
from pathlib import Path

import pyarrow as pa
import pytest

from joseph_alpha.harness import VectorMismatch, run_vectors
from joseph_alpha.kernels import SimpleMovingAverageKernel
from joseph_alpha.reference import AlphaError, ReferenceExecutor

VECTOR = Path(__file__).parents[1] / "src" / "joseph_alpha" / "vectors" / "sma" / "basic.json"
IDENTITY = ("sma", "1", "simple_moving_average")


def run(path, backend=None, kernels=None):
    return run_vectors(
        path, backend or ReferenceExecutor(), kernels or {IDENTITY: SimpleMovingAverageKernel(3)}
    )


def vector_dir(tmp_path, change):
    vector = json.loads(VECTOR.read_text())
    change(vector)
    (tmp_path / "case.json").write_text(json.dumps(vector))
    return tmp_path


@pytest.mark.parametrize(
    "directory,code", [("missing", "vectors_dir_missing"), ("empty", "vectors_dir_empty")]
)
def test_missing_or_empty_vector_directory_raises_alpha_error(tmp_path, directory, code):
    path = tmp_path / directory
    if directory == "empty":
        path.mkdir()
    with pytest.raises(AlphaError) as exc_info:
        run(path)
    assert exc_info.value.code == f"{code}:{path}"


def test_none_uses_packaged_vectors():
    reports = run(None)
    assert len(reports) == 1
    assert reports[0]["status"] == "passed"


def test_frozen_vector_runs_on_reference_backend():
    reports = run(VECTOR.parents[1])
    assert len(reports) == 1


def test_external_directory_and_identity_selection(tmp_path):
    path = vector_dir(tmp_path, lambda v: None)
    reports = run(
        path, kernels={IDENTITY: SimpleMovingAverageKernel(3), ("other", "1", "k"): object()}
    )
    assert len(reports) == 1
    with pytest.raises(VectorMismatch):
        run(path, kernels={("other", "1", "k"): SimpleMovingAverageKernel(3)})


@pytest.mark.parametrize("field,value", [("parameters", {"window": 2}), ("fingerprint", "wrong")])
def test_rejects_parameter_or_fingerprint_mismatch(tmp_path, field, value):
    path = vector_dir(tmp_path, lambda v: v.__setitem__(field, value))
    with pytest.raises(VectorMismatch):
        run(path)


def test_exact_tier_nan_position_is_significant(tmp_path):
    def mutate(v):
        v["expected"]["sma"] = ["NaN", 2.0, "NaN", 3.0]

    with pytest.raises(VectorMismatch):
        run(vector_dir(tmp_path, mutate))


@pytest.mark.parametrize("expected,passes", [(2.125, True), (2.126, False)])
def test_absolute_tolerance_boundary(tmp_path, expected, passes):
    def mutate(v):
        v["tiers"]["sma"] = "abs:0.125"
        v["expected"]["sma"][2] = expected

    path = vector_dir(tmp_path, mutate)
    if passes:
        run(path)
    else:
        with pytest.raises(VectorMismatch):
            run(path)


@pytest.mark.parametrize("end", ["2024-01-01T00:00:00", "2023-12-31T00:00:00"])
def test_order_checked_before_backend_call(tmp_path, end):
    class NeverCalled:
        def compute(self, *args, **kwargs):
            pytest.fail("backend called on unordered input")

    path = vector_dir(tmp_path, lambda v: v["input"]["end"].__setitem__(1, end))
    with pytest.raises(VectorMismatch, match="source_order_violation:end"):
        run(path, backend=NeverCalled())


def test_null_is_distinct_from_nan(tmp_path):
    def mutate(v):
        v["expected"]["sma"][0] = None

    with pytest.raises(VectorMismatch):
        run(vector_dir(tmp_path, mutate))


@pytest.mark.parametrize("defect", ["type", "chunks"])
def test_backend_output_must_match_declared_type_and_single_chunk(tmp_path, defect):
    class InvalidBackend:
        def compute(self, table, kernel, *, expected_identity=None):
            result = ReferenceExecutor().compute(table, kernel, expected_identity=expected_identity)
            column = result["sma"]
            if defect == "type":
                column = column.cast(pa.float32())
            else:
                column = pa.chunked_array([column.chunk(0).slice(0, 2), column.chunk(0).slice(2)])
            return result.set_column(1, "sma", column)

    with pytest.raises(VectorMismatch, match=f"output_{defect}_mismatch:sma"):
        run(vector_dir(tmp_path, lambda v: None), backend=InvalidBackend())


def test_backend_rejects_end_with_different_timestamp_type(tmp_path):
    class InvalidBackend:
        def compute(self, table, kernel, *, expected_identity=None):
            result = ReferenceExecutor().compute(table, kernel, expected_identity=expected_identity)
            return result.set_column(0, "end", result["end"].cast(pa.timestamp("ns")))

    with pytest.raises(VectorMismatch, match="output_type_mismatch:end"):
        run(vector_dir(tmp_path, lambda v: None), backend=InvalidBackend())


def test_backend_accepts_chunked_end_with_matching_type_and_values(tmp_path):
    class ChunkedEndBackend:
        def compute(self, table, kernel, *, expected_identity=None):
            result = ReferenceExecutor().compute(table, kernel, expected_identity=expected_identity)
            end = result["end"].chunk(0)
            return result.set_column(0, "end", pa.chunked_array([end.slice(0, 2), end.slice(2)]))

    assert (
        run(vector_dir(tmp_path, lambda v: None), backend=ChunkedEndBackend())[0]["status"]
        == "passed"
    )


def test_backend_failure_is_reported_as_vector_mismatch(tmp_path):
    class FailingBackend:
        def compute(self, table, kernel, *, expected_identity=None):
            raise RuntimeError("backend failed")

    path = vector_dir(tmp_path, lambda v: None)
    with pytest.raises(VectorMismatch, match="backend failed") as exc_info:
        run(path, backend=FailingBackend())
    assert exc_info.value.reports[0]["status"] == "failed"


def test_bad_tolerance_is_rejected(tmp_path):
    with pytest.raises(VectorMismatch):
        run(vector_dir(tmp_path, lambda v: v["tiers"].__setitem__("sma", "abs:nan")))


def test_vector_is_stable_and_contains_expected_values():
    vector = json.loads(VECTOR.read_text())
    assert vector["identity"] == list(IDENTITY)
    assert vector["parameters"] == {"window": 3}
    assert vector["fingerprint"] == SimpleMovingAverageKernel(3).capability.fingerprint
    assert vector["input"]["close"] == [1.0, 2.0, 3.0, 4.0]
    assert vector["expected"]["sma"] == ["NaN", "NaN", 2.0, 3.0]
    assert vector["tiers"] == {"sma": "exact"}
    assert VECTOR.read_bytes() == (json.dumps(vector, indent=2) + "\n").encode()
