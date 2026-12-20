# Explicit ranking identity and composite signals

`long_short_weights`, `TopK.select` and `positive_top_k` require the same
keyword declaration (`granularity`, or `identities` plus `as_of`). This is an
API migration: callers
with homogeneous non-futures keys use `granularity="asset"`; callers with only
product keys or only distinct physical contract keys may declare `"product"`
or `"contract"` respectively. The caller is responsible for the truth of
that declaration. Only independently known non-futures assets may use `asset`;
unknown futures must not be classified as assets. Undeclared keys fail; Alpha
never guesses from symbol spelling.

For mixed futures keys, obtain authoritative mappings at the decision time:

```python
from datetime import UTC, datetime
from joseph_alpha.identity import FuturesIdentity
from joseph_alpha.snapshot import long_short_weights

t = datetime(2025, 1, 2, tzinfo=UTC)
identities = {
    "IF": FuturesIdentity("product", "IF", "CFFEX.IF2502", t),
    "CFFEX.IF2502": FuturesIdentity("contract", "IF", "CFFEX.IF2502", t),
    "CFFEX.IF2503": FuturesIdentity("contract", "IF", "CFFEX.IF2503", t),
}
weights = long_short_weights(
    {"IF": 1., "CFFEX.IF2502": 1., "CFFEX.IF2503": 2.}, k=1,
    risk={"IF": 2., "CFFEX.IF2502": 2., "CFFEX.IF2503": 1.},
    identities=identities, as_of=t,
)
```

All input keys require mappings at the same instant. Equal-score aliases for a
contract collapse; conflicting scores, risk or product mappings fail. Risk must
cover the same original keys. Results are keyed by executable contract, so
consumers must use those identities downstream. Distinct contracts stay distinct.
For TopK or positive_top_k, apply `align_futures_scores` to any risk mapping
using exactly the same identities and as_of before portfolio allocation; missing
keys and conflicting alias risk values fail. Selection validates all mappings
before threshold filtering.

`TopK.select(scores, granularity="asset")` and
`positive_top_k(list(scores.items()), k, granularity="asset")` are the
known-ETF migration; mapped futures use the same `identities=identities,
as_of=t` keywords as the long-short example. The installed package version is
still 0.4.0 for this unpublished candidate, not a compatible release identity;
pin the actual revision and coordinate a distinct release version and locks
before distributing it.

For a composite weight strategy, supply already-resolved `SignalTarget(signal,
as_of, contract, weight)` records to the existing strategy instance's
`build_composite_targets(as_of, signals, products, context)`. `products` maps
each contract to its authoritative product. The method combines compatible
weights for each contract at that instant, rejects duplicate signal contributions,
and calls the existing allocation once per contract. Every price and multiplier
must be finite and positive; all are checked before allocation starts. Each
allocated quantity must be finite (zero is valid). Allocation callbacks must be
side-effect-free: an invalid returned quantity is detected only after its call. Each returned pair contains
the regular `Target` and its `CompositeTarget`, including all contributions.
The caller must use compatible weight units, resolve mapping, and submit one
resulting target set to the account. The account and execution layers retain
responsibility for admission, fees and fills. Mini and DX must explicitly wire
these interfaces; no installed Batch integration is claimed by this package.

## Decision plugin roles

The decision-plugin registries in `joseph_alpha.components` are the only
registerable entry points: `SIGNAL_GENERATORS`, `STRATEGIES` and `PORTFOLIOS`
map a class name to `klass(**params)` (factors stay in `FACTORS` with their
`compute`). The runtime-checkable protocols in `joseph_alpha.roles` document the
one method each role exposes; a generic host constructs the plugins, schedules
reviews and never names an adapter function.

```python
from datetime import UTC, datetime

from joseph_alpha.components import PORTFOLIOS, SIGNAL_GENERATORS, STRATEGIES
from joseph_alpha.signals import SnapshotBook

t = datetime(2025, 1, 2, tzinfo=UTC)
pool = ["A", "B", "C"]
signal = SIGNAL_GENERATORS["ReturnScore"](unit="ratio").generate(
    {"A": 0.3, "B": 0.2}, as_of=t, source="trend")
strategy = STRATEGIES["TopK"](factor="trend", k=2, threshold=0.0, rebalance_interval=5)
snapshot = strategy.publish(signal, universe=pool, strategy_id="decision", granularity="asset")
book = SnapshotBook()
book.apply(snapshot)  # a merged batch publishes each source once
book.apply(None)      # no trigger: every contribution is retained
portfolio = PORTFOLIOS["EqualWeight"](gross=1.0)
decision = portfolio.compose(book.snapshots, as_of=t, universe=pool)
inverse = PORTFOLIOS["InverseVolatility"](factor="risk", gross=1.0)
decision = inverse.compose(book.snapshots, as_of=t, universe=pool, risk={"A": .1, "B": .2})
```

- `generate(values, *, as_of, source) -> SignalValue`: finite scores keyed by
  instrument, the factor ID as `source`, a free unit label and a timezone-aware
  time. Alpha never converts units.
- `publish(signal, *, universe, strategy_id, granularity=None, identities=None)
  -> StrategySnapshot`: ranks only the declared `universe`, breaks ties by its
  order and never by input order, and writes `rank` 1..n, `direction` and
  `strength` on each intent; `strategy_id` becomes the snapshot source. Keys
  outside the universe are not ranked. Declare `granularity` (`"asset"`,
  `"product"` or `"contract"`) or supply same-instant futures `identities`;
  equal-score aliases collapse to one contract and stale or conflicting entries
  fail. TopK emits long intents with the score as strength and rejects a negative
  threshold, so a negative score is never turned into a long.
- `compose(snapshots, *, as_of, universe, risk=None) -> PortfolioDecision`: the
  portfolio owns composition. It gathers every source's intents, rejects
  opposite directions unless a conflict policy is declared (only
  `conflict="reject"` exists; any other value fails at construction), orders
  targets by (best source rank, universe position), calls its allocator once
  with the union, checks that the shares cover exactly the selection, are finite
  and sum to one, then signs each by direction and scales by `gross` once. The
  `risk` mapping reaches only the allocator. A snapshot later than `as_of` fails;
  an older retained snapshot is valid. An unsupported conflict policy fails at
  construction or on the direct `compose_decision` call, before any snapshot is
  read.
- Legacy `select` and `allocate` stay backward compatible; `select` gained an
  optional `universe` keyword and neither takes gross.

`SnapshotBook.apply` keeps one full snapshot per source. `None` retains every
contribution, an empty snapshot replaces its source, and an older UTC instant is
rejected. Identical replays at the same instant are idempotent; different content
at that instant fails. Alpha has no clock: the host supplies the decision instant,
rejects data after its cutoff and publishes each merged batch once.

The portfolio universe is expressed in the keys the intents carry. A futures
strategy declares instruments but publishes contracts, so the host passes
`mapped_universe(universe, identities, as_of=t)`: the declared order with each
instrument replaced by its contract at that instant (every identity must be
current), first declared alias winning and duplicates dropped. Composition
rejects any intent whose contract is absent from the portfolio universe.

`targets` is the complete current logical portfolio. The host compares it with
its prior targets or holdings and emits an explicit zero target for every
instrument that must exit; an asset stays targeted while any source still
contributes it, silence alone never exits, and an empty decision exits
everything the portfolio held. `gross` must be large enough that `gross` times
each share stays representable; an underflow is reported, never emitted as a
zero target.

Each `LogicalTarget` carries `rank`, `asset`, the signed `weight` and one
`Contribution(source, rank, direction, strength)` per source. `PortfolioDecision`
also exposes `as_of` and `gross`; its absolute weights sum to `gross`, or to zero
for an empty decision.

## Legacy routes still present

These bypass the composed route and remain only for existing callers; they are
not registered for composition and must not be wired into new configurations:
`Strategy.decide`, `WeightStrategy.build_targets` and
`CompositeWeightStrategy.build_composite_targets` (strategy-owned weights and
quantities), `build_spot_targets`, `factor_snapshot` with `long_short_weights`,
`positive_top_k` with the free weighting functions, `TopK.select` plus
`allocate` driven by the caller, `compose_targets` over `SignalTarget` records,
and the `factor_example` evaluation portfolio. Their callers are the legacy Mini,
DX and Pilot paths and this package's own tests. The sections above describe
those routes.

## GEM

The registered `STRATEGIES["GEM"]` class is `joseph_alpha.gem.GEM` (also available via
`joseph_alpha.components.GEM`). Construct it with `factor="score"`, `rebalance_interval=1`,
`gate="us_gate"`, and `roles` mapping `us`, `international`, `bonds`, and `hurdle` to four
distinct instrument identifiers. When the US score is strictly above the hurdle, it selects
the higher-scoring equity; ties favor the US. Otherwise it selects bonds. The signal must contain
all four scores; the trading universe must include the first three and exclude the hurdle.
The read-only `auxiliary_instruments` tuple exposes the hurdle for the host to bind as a read-only
signal observation. Missing scores fail the review rather than publishing an incomplete decision.
The host owns scheduling, observation availability and execution; retrospective data does not
establish when an observation was received.
