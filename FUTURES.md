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
