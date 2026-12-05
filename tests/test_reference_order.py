import pyarrow as pa
import pytest
from test_reference import TestKernel, bars

from joseph_alpha.reference import AlphaError, ReferenceExecutor


@pytest.fixture(params=["bounded", "incremental_state"])
def reference_kernel(request):
    return TestKernel(request.param)


@pytest.mark.parametrize(
    "ends", [[253402300800, 253402300801, 253402300802], [-62135596801, -62135596800, -62135596799]]
)
def test_strict_order_accepts_arrow_timestamps_outside_datetime_range(reference_kernel, ends):
    source = bars().set_column(0, "end", pa.array(ends, type=pa.timestamp("s")))
    result = ReferenceExecutor(strict_order=True).compute(source, reference_kernel)
    assert result["end"].equals(source["end"])
    assert reference_kernel.calls == 1


def test_strict_order_rejects_out_of_range_decreasing_timestamps(reference_kernel):
    source = bars().set_column(
        0, "end", pa.array([253402300802, 253402300801, 253402300800], type=pa.timestamp("s"))
    )
    with pytest.raises(AlphaError) as exc:
        ReferenceExecutor(strict_order=True).compute(source, reference_kernel)
    assert exc.value.code == "source_order_violation:end"
    assert reference_kernel.calls == 0


def test_strict_order_rejects_decreasing_timestamps(reference_kernel):
    source = bars().take(pa.array([2, 1, 0]))
    with pytest.raises(AlphaError) as exc:
        ReferenceExecutor(strict_order=True).compute(source, reference_kernel)
    assert exc.value.code == "source_order_violation:end"
    assert reference_kernel.calls == 0
