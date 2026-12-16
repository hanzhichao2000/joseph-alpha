from dataclasses import replace
from statistics import mean

import pytest

from joseph_alpha.daily import bounded_demand, mean_return, mean_return_demand
from joseph_alpha.kernels.sma import SimpleMovingAverageKernel


def test_mean_return_uses_the_full_declared_window():
    fields, widths = mean_return_demand(60)
    assert fields == ("close",)
    assert widths == (2, 60)
    closes = [100.0 + i for i in range(1 + sum(width - 1 for width in widths))]
    assert len(closes) == 61
    assert mean_return(closes, 60) == pytest.approx(mean(1 / v for v in closes[:-1]))
    assert mean_return([2, 1], 1) == -0.5


def test_bounded_demand_rejects_implicit_stateful_history():
    capability = SimpleMovingAverageKernel(5).capability
    assert bounded_demand(capability) == (("close",), (5,))
    stateful = replace(capability, context_mode="incremental_state", context_window=None)
    with pytest.raises(ValueError, match="bounded"):
        bounded_demand(stateful)


@pytest.mark.parametrize("size", [0, 59, 60, 62])
def test_inexact_window_fails_closed(size):
    with pytest.raises(ValueError, match="61 closes"):
        mean_return([100] * size, 60)


@pytest.mark.parametrize("bad", [False, True, None, float("nan"), float("inf"), 0, -1, "2"])
def test_invalid_close_fails_closed(bad):
    with pytest.raises(ValueError, match="positive finite"):
        mean_return([1, bad], 1)


def test_overflowing_calculation_fails_closed():
    with pytest.raises(ValueError, match="finite"):
        mean_return([1e-305, 1e305], 1)
