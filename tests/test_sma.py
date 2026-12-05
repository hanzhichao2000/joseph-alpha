import math
import os
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pytest

from joseph_alpha.kernel import ContextWindow, Kernel
from joseph_alpha.kernels import SimpleMovingAverageKernel


def table(values):
    return pa.table({"close": pa.array(values, type=pa.float64())})


def values(kernel, data):
    return kernel.compute(table(data)).column("sma").to_numpy()


def test_warmup_and_capability():
    kernel = SimpleMovingAverageKernel(3)
    assert isinstance(kernel, Kernel)
    assert kernel.capability.context_window == ContextWindow(2)
    assert kernel.capability.context_mode == "bounded"
    assert kernel.capability.parameters[0].value == 3
    assert math.isnan(kernel.capability.outputs[0].default)
    np.testing.assert_equal(values(kernel, [1.0, 2.0, 3.0, 4.0]), [np.nan, np.nan, 2.0, 3.0])


@pytest.mark.parametrize("window", [0, 1001, -1, True, 1.5])
def test_invalid_window_is_rejected(window):
    with pytest.raises((ValueError, TypeError)):
        SimpleMovingAverageKernel(window)


def test_window_boundaries_and_empty_input():
    np.testing.assert_equal(values(SimpleMovingAverageKernel(1), [2.0, 3.0]), [2.0, 3.0])
    result = values(SimpleMovingAverageKernel(1000), list(range(1000)))
    assert np.isnan(result[:-1]).all()
    assert result[-1] == 499.5
    assert len(values(SimpleMovingAverageKernel(3), [])) == 0


def test_repeat_and_subprocess_are_byte_identical():
    data = [0.1, -1e16, 1e16, 3.5, 0.2, 8.0]
    kernel = SimpleMovingAverageKernel(3)
    expected = values(kernel, data).tobytes()
    assert values(kernel, data).tobytes() == expected
    script = (
        "import pyarrow as pa; from joseph_alpha.kernels import SimpleMovingAverageKernel; "
        't=pa.table({"close": pa.array([0.1,-1e16,1e16,3.5,0.2,8.0], type=pa.float64())}); '
        'import sys; sys.stdout.buffer.write(SimpleMovingAverageKernel(3).compute(t)["sma"]'
        ".to_numpy().tobytes())"
    )
    assert (
        subprocess.check_output([sys.executable, "-c", script], env=os.environ.copy()) == expected
    )


def test_extra_context_preserves_only_complete_overlapping_windows():
    data = [1e16, 1.0, -1e16, 3.0, 7.0, 2.0, 9.0, 0.5]
    kernel = SimpleMovingAverageKernel(3)
    short = values(kernel, data[2:])
    long = values(kernel, data)
    assert np.isnan(short[:2]).all()
    assert short[2:].tobytes() == long[4:].tobytes()
    assert not np.isnan(long[2:4]).any()


def test_numpy_oracle_on_complete_windows():
    data = np.array([1.2, -3.4, 5.6, 10.0, -2.0, 4.25])
    window = 3
    result = values(SimpleMovingAverageKernel(window), data)
    assert np.isnan(result[: window - 1]).all()
    expected = np.array(
        [np.sum(data[i - window + 1 : i + 1]) / window for i in range(window - 1, len(data))]
    )
    np.testing.assert_allclose(result[window - 1 :], expected, rtol=0, atol=1e-12)


def test_pandas_oracle_on_complete_windows():
    pd = pytest.importorskip("pandas")
    data = [1.2, -3.4, 5.6, 10.0, -2.0, 4.25]
    window = 3
    result = values(SimpleMovingAverageKernel(window), data)
    assert np.isnan(result[: window - 1]).all()
    expected = pd.Series(data).rolling(window).mean().to_numpy()
    np.testing.assert_allclose(result[window - 1 :], expected[window - 1 :], rtol=0, atol=1e-12)


def test_future_values_do_not_affect_earlier_output():
    kernel = SimpleMovingAverageKernel(2)
    assert (
        values(kernel, [1.0, 3.0, 5.0, 7.0])[:3].tobytes()
        == values(kernel, [1.0, 3.0, 5.0, 100.0])[:3].tobytes()
    )


def test_nan_is_a_value_with_window_local_effect():
    result = values(SimpleMovingAverageKernel(2), [1.0, float("nan"), 3.0, 5.0])
    np.testing.assert_equal(result, [np.nan, np.nan, np.nan, 4.0])
