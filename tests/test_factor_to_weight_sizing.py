import math
import subprocess
import sys

import pytest
from _ftw_fixtures import known_rows, session_dates, stamp, write_scores

from joseph_alpha.factor_to_weight import FactorToWeight
from joseph_alpha.forecasts import ExternalForecast

DAYS = session_dates(22)
ZONE_STAMP = stamp(DAYS[1], 15, 0)


class GuardedAllocation:
    """Mirrors host allocation contract: positive finite multiplier or raise before sizing."""

    def __init__(self):
        self.quantities = []

    def target(self, product, contract, weight, price, multiplier):
        if (
            isinstance(multiplier, bool)
            or not isinstance(multiplier, (int, float))
            or not math.isfinite(multiplier)
            or multiplier <= 0
        ):
            raise ValueError("multiplier must be positive finite")
        quantity = 1_000_000.0 * weight / (price * multiplier)
        self.quantities.append((contract, quantity))
        return quantity


class FakeTargetContext:
    def __init__(self, multiplier=300.0, raises=False, gap=False):
        self.allocation = GuardedAllocation()
        self._multiplier = multiplier
        self._raises = raises
        self._gap = gap

    def main(self, product, as_of):
        return None if self._gap else f"{product}2506"

    def price(self, contract, as_of):
        return 500.0

    def multiplier(self, contract, as_of):
        if self._raises:
            raise KeyError("missing multiplier metadata")
        return self._multiplier


def _bound_strategy(tmp_path):
    path = write_scores(tmp_path, known_rows(DAYS, [0.03]))
    fc = ExternalForecast(path, model_id="m", horizon=5)
    st = FactorToWeight("prediction", "sign", 1, {"AU": "AU"})
    st.plan(DAYS[1:2], DAYS[:1])
    st.bind_factors({"prediction": fc})
    return st


def test_build_targets_fails_closed_on_bad_multiplier(tmp_path):
    st = _bound_strategy(tmp_path)
    weights = st.decide(stamp(DAYS[1]), {})
    assert weights == [("AU", 1.0)]
    for bad in (None, 0, -1, float("nan"), float("inf"), True, "300"):
        ctx = FakeTargetContext(multiplier=bad)
        with pytest.raises((ValueError, TypeError)):
            st.build_targets(ZONE_STAMP, weights, ctx)
        assert ctx.allocation.quantities == []
    raising = FakeTargetContext(raises=True)
    with pytest.raises(KeyError):
        st.build_targets(ZONE_STAMP, weights, raising)
    assert raising.allocation.quantities == []


def test_build_targets_valid_multiplier_and_universe_gap(tmp_path):
    st = _bound_strategy(tmp_path)
    weights = st.decide(stamp(DAYS[1]), {})
    ctx = FakeTargetContext(multiplier=10.0)
    targets = st.build_targets(ZONE_STAMP, weights, ctx)
    assert targets[0].quantity == pytest.approx(1_000_000 / (500.0 * 10.0))
    gap_ctx = FakeTargetContext(gap=True)
    gaps = st.build_targets(ZONE_STAMP, weights, gap_ctx)
    assert gaps[0].quantity is None and gaps[0].reason
    assert gap_ctx.allocation.quantities == []


def test_twenty_session_daily_sign_reference_loop(tmp_path):
    # 20 decision sessions over 2 instruments; deterministic sign/zero pattern
    scores_a = [0.03, -0.02, 0.0, 0.05, -0.04, 0.01, -0.01, 0.02, 0.0, -0.03,
                0.02, 0.04, -0.05, 0.03, -0.01, 0.0, 0.01, -0.02, 0.04, -0.03]
    scores_b = [-s for s in scores_a]
    rows = []
    for i in range(20):
        rows.append((DAYS[i], stamp(DAYS[i], 18).isoformat(), "AU", scores_a[i]))
        rows.append((DAYS[i], stamp(DAYS[i], 18).isoformat(), "RB", scores_b[i]))
    fc = ExternalForecast(write_scores(tmp_path, rows), model_id="m", horizon=5)
    st = FactorToWeight(
        "prediction", "sign", 1, {"AU": "AU", "RB": "RB"}, scheduling="disjoint",
    )
    st.plan(DAYS[1:21], DAYS[:1])
    st.bind_factors({"prediction": fc})

    # Independent reference daily sign-target loop over 20 sessions
    ref_decisions = []
    for t in range(1, 21):
        ref_decisions.append([
            ("AU", 1.0 if scores_a[t - 1] > 0 else (-1.0 if scores_a[t - 1] < 0 else 0.0)),
            ("RB", 1.0 if scores_b[t - 1] > 0 else (-1.0 if scores_b[t - 1] < 0 else 0.0)),
        ])

    for t in range(1, 21):
        assert st.decide(stamp(DAYS[t], 15), {}) == ref_decisions[t - 1]
    assert [d["weight"] for d in st.decisions] == [
        w for session in ref_decisions for _, w in session
    ]


def test_demands_without_dal_in_clean_subprocess():
    code = (
        "import importlib.abc, sys\n"
        "class Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in ('joseph_dal', 'joseph_mini'):\n"
        "            raise ImportError('blocked ' + fullname)\n"
        "sys.meta_path.insert(0, Block())\n"
        "from datetime import date\n"
        "from joseph_alpha.factor_to_weight import FactorToWeight\n"
        "st = FactorToWeight('f', 'sign', 1, {'AU': 'AU', 'RB': 'RB'}, clock='AU-clock')\n"
        "st.plan([date(2030, 4, 2), date(2030, 4, 3)], [date(2030, 4, 1)])\n"
        "cells = st.demands(date(2030, 4, 1), date(2030, 4, 4))\n"
        "assert len(cells) == 4\n"
        "assert {(c.clock, c.day, c.product) for c in cells} == {\n"
        "    ('AU-clock', d, p) for d in (date(2030, 4, 2), date(2030, 4, 3))\n"
        "    for p in ('AU', 'RB')}\n"
        "assert not any(m.startswith(('joseph_dal', 'joseph_mini')) for m in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
