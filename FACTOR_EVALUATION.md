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
cutoff semantics. Other registered factors do not declare these two modes.

A runtime eligible universe may be empty and produces an empty snapshot after
normal signal and time validation. Configuration must still reject an explicit
empty instrument scope; portfolio composition requires a nonempty authorized
universe even when a strategy publishes no intents.
