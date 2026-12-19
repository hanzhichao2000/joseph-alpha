"""Role protocols behind the registries in ``components``.

A generic host constructs ``klass(**params)`` for each configured entity and then
calls the single method of its role. Scheduling, data admission, mapping to
physical contracts and sizing stay with the host; Alpha never fetches data.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Protocol, runtime_checkable

from .composition import PortfolioDecision
from .identity import FuturesIdentity
from .signals import SignalValue, StrategySnapshot


@runtime_checkable
class SignalGenerator(Protocol):
    """Turn admitted factor values into one signal; ``source`` is the factor ID."""

    def generate(
        self, values: Mapping[str, float], *, as_of: datetime, source: str
    ) -> SignalValue: ...


@runtime_checkable
class SnapshotStrategy(Protocol):
    """Publish a complete ranked snapshot for one externally triggered review.

    ``universe`` is the strategy's declared instrument order: only those keys are
    ranked and ties break by that order, never by input order. ``strategy_id``
    is the configured strategy ID and becomes the snapshot source.
    """

    def publish(
        self, signal: SignalValue, *, universe: Sequence[str], strategy_id: str,
        granularity: str | None = None, identities: Mapping[str, FuturesIdentity] | None = None,
    ) -> StrategySnapshot: ...


@runtime_checkable
class ClockSnapshotStrategy(Protocol):
    """A strategy explicitly permitting a review without a signal.

    The host verifies the class declaration ``accepts_no_signal`` before using
    this call; membership and the review timestamp are still mandatory.
    """

    accepts_no_signal: bool

    def publish(
        self, signal: None, *, universe: Sequence[str], strategy_id: str,
        as_of: datetime, granularity: str | None = None,
        identities: Mapping[str, FuturesIdentity] | None = None,
    ) -> StrategySnapshot: ...


@runtime_checkable
class PortfolioComposer(Protocol):
    """Compose every mounted strategy's snapshot once per portfolio boundary.

    ``risk`` carries the declared risk factor's values keyed like the intents;
    it only reaches the allocator. The result is signed and scaled once.
    """

    factor: str | None

    def compose(
        self, snapshots: Mapping[str, StrategySnapshot], *, as_of: datetime,
        universe: Sequence[str], risk: Mapping[str, float] | None = None,
    ) -> PortfolioDecision: ...
