# Selection and factor evaluation

`SelectAll(factor=None, rebalance_interval=1)` accepts a clock-driven review with
`publish(None, as_of=aware_time, universe=eligible_members, strategy_id=id,
granularity="asset")`. With `factor` bound it requires a matching `SignalValue`;
only members present in that complete signal are selected, in universe order,
including zero and negative scores. Source completeness and membership authority
remain the caller's responsibility. The common strategy call may pass
`identities=None`; SelectAll rejects non-None identities and any granularity
other than `asset` or its default. Futures identity mapping is not supported.
`SnapshotStrategy` describes signal calls and `ClockSnapshotStrategy` describes
the explicit no-signal call; a host must check `accepts_no_signal`.

Registered `Momentum` and `Volatility` retain single-window `compute`. Their
`batch` and `incremental` methods accept ordered `(aware_datetime, close_or_none)`
pairs and return one `FactorObservation` per input. `stream().update(time, close)`
processes a single event and each stream owns its state. A missing close resets the
window and reports `missing_input`; insufficient history reports `warmup`.
Both methods recompute bounded windows, share no state between calls, and reject
non-increasing times. These component methods do not establish host arrival or
cutoff semantics. The price factors below also expose both modes.

For SelectAll, the runtime eligible universe may be empty and produces an empty snapshot after
normal signal and time validation. Configuration must still reject an explicit
empty instrument scope; portfolio composition requires a nonempty authorized
universe even when a strategy publishes no intents.

## Ranking a complete cross-section

Use the classes from `joseph_alpha.multifactor` registered by `joseph_alpha.components`.
`Skew(252)` takes 253 positive closes and returns the raw adjusted Fisher–Pearson
skewness of 252 simple returns. Constant returns yield zero. Its window and gap
rules match `joseph_alpha.components.Momentum`. `Carry().compute((near, far))`
returns near / far − 1 using the same day's physical closes. For batch and stream
calls, supply one such pair per instant or `None` for an explicitly unavailable
pair. Price adjustment, maturity selection, point-in-time checks and coverage
remain with the host. Never use the far leg as an extra tradable product.

Supply one logical ID per product. The host verifies that every required column
is present and every cell has evidence at the same cutoff. The generator requires
identical product keys in each column. A known unavailable value is `None`. It
excludes the product from all ranks. Omitted keys and non-finite numbers fail.
Ranks start at one and tied values receive their average rank. Larger values
receive higher scores except for the columns named in `invert`.

```python
from joseph_alpha.multifactor import LongShort, MeanFactorRank

signal = MeanFactorRank(invert=["skew"]).generate(
    {"long_mom": momentum_230, "short_mom": momentum_20, "carry": ratios, "skew": raw_skew},
    as_of=cutoff, source="score",
)
snapshot = LongShort(min_valid=10, per_side=5).publish(
    signal, universe=products, strategy_id="decision", as_of=cutoff,
)
```

The strategy sorts descending with ties broken by declared product order and
publishes the first five longs and last five shorts in that order. Fewer than
ten valid products raises an error. `joseph_alpha.components.EqualWeight`
can compose the resulting snapshot before the host maps targets to contracts.

## Preserving unused exposure

`joseph_alpha.exposure.FixedBudget(gross=1.0)` accepts the same `compose` call
as EqualWeight. Pass the full authorized universe, including idle members.
Each unique instrument receives direction × strength × gross / universe size.
For two members with a single half-strength long and unit gross, the target is
+0.25 and `decision.unallocated` is 0.75. The gross ceiling stays at 1.
Strength must be in (0, 1]. Publish an empty snapshot for a flat source.
Multiple sources agreeing on strength and direction share one target with all
contributions retained. Conflicting strengths or directions fail the decision.
