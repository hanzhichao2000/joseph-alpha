from datetime import UTC, datetime, timedelta

import pytest

from joseph_alpha.components import STRATEGIES
from joseph_alpha.identity import FuturesIdentity
from joseph_alpha.portfolio import positive_top_k

NOW = datetime(2025, 1, 1, tzinfo=UTC)


@pytest.mark.parametrize('contract', ['IF2502', 'CFFEX.IF2502'])
def test_configured_selectors_reject_unmapped_and_align_aliases(contract):
    strategy = STRATEGIES['TopK']('factor', 3, 0., 1)
    scores = {'IF': 1., contract: 1., 'other': 2.}
    for selector in (lambda: strategy.select(scores), lambda: positive_top_k(list(scores.items()), 3)):
        with pytest.raises(ValueError):
            selector()
    mapping = {'IF': FuturesIdentity('product', 'IF', contract, NOW),
               contract: FuturesIdentity('contract', 'IF', contract, NOW),
               'other': FuturesIdentity('contract', 'IF', 'IF2503', NOW)}
    assert strategy.select(scores, identities=mapping, as_of=NOW) == ['IF2503', contract]
    assert positive_top_k(list(scores.items()), 3, identities=mapping, as_of=NOW) == [
        'IF2503', contract]
    scores[contract] = 3.
    with pytest.raises(ValueError, match='conflicting'):
        strategy.select(scores, identities=mapping, as_of=NOW)
    mapping['other'] = FuturesIdentity('contract', 'IF', 'IF2503', NOW - timedelta(days=1))
    with pytest.raises(ValueError):
        positive_top_k(list(scores.items()), 3, identities=mapping, as_of=NOW)


def test_known_assets_are_explicitly_admitted():
    assert STRATEGIES['TopK']('f', 2, 0., 1).select({'ETF': 1., 'B': 2.}, granularity='asset') == ['B', 'ETF']
    assert positive_top_k([('ETF', 1.)], 1, granularity='asset') == ['ETF']
