from datetime import UTC, datetime, timedelta

import pytest

from joseph_alpha.identity import (
    FuturesIdentity,
    SignalTarget,
    align_futures_scores,
    compose_targets,
)
from joseph_alpha.snapshot import long_short_weights

NOW = datetime(2025, 1, 1, tzinfo=UTC)


def identity(kind, product, contract, as_of=NOW):
    return FuturesIdentity(kind, product, contract, as_of)


@pytest.mark.parametrize("contract", ["IF2502", "CFFEX.IF2502"])
def test_mixed_scores_require_mapping_and_reject_conflicts(contract):
    scores = {"IF": 1., contract: 2.}
    with pytest.raises(ValueError, match="identity"):
        align_futures_scores(scores, {}, as_of=NOW)
    mapping = {"IF": identity("product", "IF", contract),
               contract: identity("contract", "IF", contract)}
    with pytest.raises(ValueError, match="conflicting scores"):
        align_futures_scores(scores, mapping, as_of=NOW)
    scores[contract] = 1.
    assert align_futures_scores(scores, mapping, as_of=NOW) == {contract: 1.}
    mapping[contract] = identity("contract", "other", contract)
    with pytest.raises(ValueError, match="conflicting product"):
        align_futures_scores(scores, mapping, as_of=NOW)


def test_distinct_contracts_and_stale_identity():
    scores = {"IF2502": 1., "IF2503": 2.}
    mapping = {s: identity("contract", "IF", s) for s in scores}
    aligned = align_futures_scores(scores, mapping, as_of=NOW)
    assert long_short_weights(aligned, k=1, granularity="contract") == {"IF2503": .5, "IF2502": -.5}
    mapping["IF2502"] = identity("contract", "IF", "IF2502", NOW - timedelta(days=1))
    with pytest.raises(ValueError, match="stale"):
        align_futures_scores(scores, mapping, as_of=NOW)


def test_composite_preserves_contributions_and_separates_time_and_contract():
    first = SignalTarget("one", NOW, "IF2502", .4)
    second = SignalTarget("two", NOW, "IF2502", -.1)
    later = SignalTarget("one", NOW + timedelta(days=1), "IF2502", .2)
    other = SignalTarget("one", NOW, "IF2503", .3)
    result = compose_targets([first, second, later, other])
    assert result[0].weight == pytest.approx(.3)
    assert result[0].contributions == (first, second)
    assert len(result) == 3


@pytest.mark.parametrize("contract", ["IF2502", "CFFEX.IF2502"])
def test_ranking_entry_rejects_undeclared_and_conflicting_aliases(contract):
    scores = {"IF": 1., contract: 2., "other": 3.}
    with pytest.raises(ValueError, match="granularity"):
        long_short_weights(scores, k=1)
    mapping = {"IF": identity("product", "IF", contract),
               contract: identity("contract", "IF", contract),
               "other": identity("contract", "IF", "IF2503")}
    with pytest.raises(ValueError, match="conflicting scores"):
        long_short_weights(scores, k=1, identities=mapping, as_of=NOW)
    scores[contract] = 1.
    assert long_short_weights(scores, k=1, identities=mapping, as_of=NOW,
                              risk={"IF": 2., contract: 2., "other": 1.}) == {
                                  "IF2503": .5, contract: -.5}
    with pytest.raises(ValueError, match="conflicting scores"):
        long_short_weights(scores, k=1, identities=mapping, as_of=NOW,
                           risk={"IF": 2., contract: 3., "other": 1.})


def test_duplicate_contribution_rejected():
    target = SignalTarget("one", NOW, "IF2502", .4)
    with pytest.raises(ValueError, match="duplicate"):
        compose_targets([target, target])


def test_inverse_risk_is_rekeyed_before_allocating_both_sides():
    scores = {"IF": 4., "CFFEX.IF2502": 4., "b": 3., "c": 2., "d": 1.}
    mapping = {
        "IF": identity("product", "IF", "CFFEX.IF2502"),
        "CFFEX.IF2502": identity("contract", "IF", "CFFEX.IF2502"),
        **{key: identity("contract", key, key + "1") for key in "bcd"},
    }
    result = long_short_weights(
        scores, k=2, identities=mapping, as_of=NOW,
        risk={"IF": 1., "CFFEX.IF2502": 1., "b": 2., "c": 3., "d": 6.},
    )
    assert result == pytest.approx({"CFFEX.IF2502": 1 / 3, "b1": 1 / 6,
                                    "c1": -1 / 3, "d1": -1 / 6})
