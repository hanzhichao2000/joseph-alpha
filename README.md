# joseph-alpha
Licensed under the Apache License, Version 2.0.
To enable the local pre-push check, run `git config core.hooksPath .githooks`.
Run the public boundary checks with `python3 tools/check_public.py`.
## Numeric views and PyTorch
`to_numpy` returns zero-copy NumPy views for numeric columns of an Arrow table.
Each numeric column must have exactly one chunk and no nulls; NaN is preserved.
Non-numeric columns, including `end`, are omitted. The views are read-only and
retain the Arrow buffer; keep row coordinates separately when needed.
A PyTorch consumer can wrap these views in a `Dataset` and `DataLoader` without
adding PyTorch as an alpha dependency.

The view itself is zero-copy; batching or tensor conversion by PyTorch may copy.

## Spot targets

`build_spot_targets(as_of, weights, allocation, identities)` assembles ordered,
immutable `SpotTarget` values from strategy weights. Mini supplies an allocation
callable `(product, weight) -> allocated_weight` and a mapping from product to
admitted spot identity. Weights and allocated weights must be finite; missing or
empty identities are rejected. Zero weights are retained. These targets contain
no quantity: Mini owns subsequent order and funding decisions, while asset rules
and fees remain outside Alpha. This path does not resolve futures contracts or
read prices. The existing `WeightStrategy.build_targets` futures path is unchanged.

## Offline factor evaluation

Run the synthetic example from the checkout with Python 3.12.

```sh
uv sync --locked --extra dev
.venv/bin/python -m joseph_alpha.factor_example > .venv/factor.json
sha256sum .venv/factor.json
```

The JSON includes an example version, an input digest and four period records.
Each record gives the score, label, portfolio and attribution for four synthetic
assets. The seven consecutive sessions use a fictional calendar. The first
session warms up the two-close moving average. The last two lack enough future
opens to serve as signal dates.

At close t, the reference executor computes the signal `close / SMA(2) - 1`.
The strategy buys the upper half at equal weights at open t+1, then marks at
open t+2. One-period labels use that same open-to-open return. Rank IC is
cross-sectional Spearman correlation with average ranks for ties and null for
constant scores or labels. Ties at the portfolio cutoff break by ascending
symbol. Factor return is the upper minus lower equal-weight group return.
The long-only NAV starts at one and compounds upper-group returns.
Turnover is half the absolute weight change summed across assets and cash,
including drift and initial investment, with no terminal liquidation.
This diagnostic assumes fractional holdings, zero costs and zero slippage.

The first period holds A and B. Rank IC is 1, the two groups return 2% and
−2%, the spread is 4 percentage points and turnover is 100%.
For another factor, pass three symbol-keyed mappings to
`joseph_alpha.factor_example.evaluate(scores, returns, before)`.
The caller supplies scores available at decision time, matched forward labels,
and pre-trade weights. Incomplete panels, odd or empty universes, non-finite
numbers, returns of −100% or less and invalid long-only weights raise
`ValueError`. Resolve the underlying input issue before comparing results.

## Monthly walk-forward learning

`joseph_alpha.learning.monthly_folds` takes strictly increasing local session
dates and a start date on the first day of a calendar month. Each fold includes
the preceding `train_months` of sessions, the test month's sessions, and an
aware fit time on the last training session. Pass the complete calendar for
the requested span. The split uses only supplied dates and rejects empty
training or test windows. In this synthetic calendar the first test session
follows a holiday.

```python
from datetime import UTC, date, datetime, time
from joseph_alpha.learning import is_mature, monthly_folds

sessions = [date(2023, 12, 28), date(2024, 1, 5), date(2024, 2, 2)]
first, second = monthly_folds(
    sessions, start_month=date(2024, 1, 1), months=2,
    train_months=1, cutoff=time(16), tz=UTC,
)
assert first.fit_at == datetime(2023, 12, 28, 16, tzinfo=UTC)
assert second.train_sessions == first.test_sessions

exit_time = datetime(2023, 12, 28, 9, tzinfo=UTC)
published = datetime(2023, 12, 28, 10, tzinfo=UTC)
assert is_mature(exit_at=exit_time, available_at=published, fit_at=first.fit_at)
assert not is_mature(exit_at=exit_time, available_at=None, fit_at=first.fit_at)
```

Call `is_mature` separately for each horizon. Use the latest publication
time across all observations required for that target. Exit and publication
must both have known offsets and occur strictly before the fit instant.
A missing timestamp or equality at the cutoff excludes that target.

## Daily return factors

Use `joseph_alpha.daily.bounded_demand(capability)` to obtain the input fields and
window widths for one bounded kernel output. The width includes the current bar.
Incremental kernels require explicit state and cannot infer a finite history here.

```python
from joseph_alpha.daily import mean_return, mean_return_demand

fields, widths = mean_return_demand(60)  # ("close",), (2, 60)
closes = [100.0 + day for day in range(61)]
value = mean_return(closes, 60)
```

Apply widths from inner to outer. Two consecutive closes form each simple return,
then the moving average kernel consumes 60 returns. The result is an arithmetic
mean in fractional units. The caller must admit one symbol's consecutive daily
observations in chronological order at the requested cutoff. The calculation
rejects incorrect lengths, nonpositive or nonfinite closes, and nonfinite results.

## Composable daily factors and portfolio weights

The pure functions below use only supplied observations and return strategy intent.
They do not fetch data, place orders, size accounts, or apply fees. For example,
using synthetic closes already admitted at the decision cutoff:

```python
from joseph_alpha.factors import momentum, volatility
from joseph_alpha.portfolio import positive_top_k, equal_weight, inverse_volatility_weight

closes = {"A": [100., 110., 120.], "B": [100., 105., 110.], "C": [100., 99., 98.]}
scores = [(asset, momentum(prices)) for asset, prices in closes.items()]
selected = positive_top_k(scores, 2, granularity="asset")
top_one = equal_weight(positive_top_k(scores, 1, granularity="asset"))
top_two = equal_weight(selected)
risk_weighted = inverse_volatility_weight(
    selected, {asset: volatility(closes[asset]) for asset in selected}
)
single_asset = equal_weight(["A"])
cash = equal_weight([])  # {}
```

Momentum is last close / first close - 1. Volatility is the sample standard
deviation of consecutive simple returns, per session (no annualization). Supply
at least two closes for momentum and three for volatility; every close must be
positive and finite. Missing, invalid, or insufficient observations raise
`ValueError`; the caller must omit an asset with unavailable history before
forming scores. Scores must be unique by asset and finite; nonpositive scores
are excluded, ties retain input order, and fewer than K eligible assets are
accepted. Inverse-volatility weights require finite, strictly positive volatility
for every selected asset; missing or zero volatility raises `ValueError` rather
than silently changing the selection. An empty selection returns `{}` for cash.
Equal weighting one asset gives 100%.
The caller controls the decision cutoff, execution timing, capital, fees and
asset mapping. These functions cannot prevent future data from being supplied.
Futures allocation converts weights to quantities; spot target assembly delegates
allocation to its caller. Neither replaces cross-sectional weight calculations.

The same calculations are available as composable plugins via
`joseph_alpha.components`. Registry keys select classes; factor references are
caller-defined IDs, and the caller controls data admission and rebalance timing:

```python
from joseph_alpha.components import FACTORS, STRATEGIES, PORTFOLIOS

factor = FACTORS["Momentum"](lookback=2)
vol = FACTORS["Volatility"](lookback=2)
strategy = STRATEGIES["TopK"]("momentum", k=2, threshold=0., rebalance_interval=5)
portfolio = PORTFOLIOS["InverseVolatility"]("volatility")
scores = {asset: factor.compute(prices) for asset, prices in closes.items()}
selected = strategy.select(scores, granularity="asset")
weights = portfolio.allocate(selected, {asset: vol.compute(closes[asset]) for asset in selected})
```

Each factor requires exactly `lookback + 1` closes; momentum requires a lookback
of at least one and volatility at least two. TopK selects scores strictly above
its finite threshold, preserving input order for ties. `EqualWeight()` has a
`None` factor and ignores its `vols` argument. Inverse volatility requires a
nonempty factor ID and positive finite volatility for each selected asset.

## Point-in-time forecasts and snapshots

`ExternalForecast(path, model_id=..., horizon=...)` reads a frozen CSV with
columns `date,available_at,symbol,score,horizon,model_id,fold` and exposes its
SHA-256 digest. `at(day, symbol, entry_at, decision_at=...)` requires aware
timestamps: availability must be at or before the decision and strictly before
entry. Unknown availability cannot be used; `timing_counts()` reports it. The
caller supplies the actual executable entry time and is responsible for the
source and availability of each observation.

`factor_snapshot` combines caller-supplied timestamped price history, forecasts
and `CompositeFactor` values at a decision time before or at entry. It excludes
prices available after the decision and rejects prices at entry. A composite
standardizes each component over their common symbols and combines them using
normalized signed weights; constant components and insufficient overlap fail.
`long_short_weights(scores, k=..., granularity="asset")` selects disjoint top and bottom groups,
assigning half gross exposure to each side; optional positive risk values give
inverse-risk weights. Ties follow the caller's symbol order. These functions
produce factor values and target weights, not executed trades.

### Decision plugin roles
`SIGNAL_GENERATORS`, `STRATEGIES` and `PORTFOLIOS` in `joseph_alpha.components` are decision plugin roles (protocols in `joseph_alpha.roles`): the host calls `klass(**params)`, then one method
(`generate`, `publish`, `compose`) per boundary. Snapshots, composition, the futures universe
mapping and legacy routes: [host interface](FUTURES.md#decision-plugin-roles); [factor evaluation](FACTOR_EVALUATION.md).

GEM registration, class path and role requirements: [GEM](FUTURES.md#gem). [Verified model releases](MODEL_RELEASE.md).
