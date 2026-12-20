import pytest
from test_portfolio_composition import NOW

from joseph_alpha.composition import Contribution, LogicalTarget, PortfolioDecision


def test_empty_portfolio_decision():
    assert PortfolioDecision(NOW, 1.0, ()).targets == ()


def test_portfolio_decision_validation():
    contribution = (Contribution('s', 1, 1, 1.0),)
    with pytest.raises(ValueError):
        PortfolioDecision(NOW, 1.0, (LogicalTarget(2, 'A', .5, contribution),
                                     LogicalTarget(1, 'B', .5, contribution)))
    with pytest.raises(ValueError):
        PortfolioDecision(NOW, 1.0, (LogicalTarget(1, 'A', -1.0, contribution),))
    with pytest.raises(ValueError):
        PortfolioDecision(NOW, 2.0, (LogicalTarget(1, 'A', .5, contribution),))
