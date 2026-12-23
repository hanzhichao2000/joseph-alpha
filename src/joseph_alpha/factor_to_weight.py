"""Convert gated factor scores into rule target weights on WeightStrategy."""

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from ._factor_decide import compute_decisions
from ._factor_rules import (
    FactorConfig,
    WindowSpec,
    quantile_rule,
    simple_rule_weight,
    validate_config,
)
from .demands import Demand
from .strategy import WeightStrategy


class FactorToWeight(WeightStrategy):
    name = "factor_to_weight"
    products = ("UNCONFIGURED",)
    timezone = "Asia/Shanghai"
    clock = "index-bars-5m"
    planning = "calendar"
    warmup_sessions = 1
    decision_timing = "same_close"

    def __init__(
        self, factor: str, rule: str, hold: int, instruments: Mapping[str, str], *,
        scheduling: str = "disjoint", units: float = 1.0, strength_scale: float = 1.0,
        tranche: float | None = None, quantile_lookback: int = 120,
        quantiles: Sequence[float] = (0.3, 0.7), clock: str = "index-bars-5m",
        timezone: str = "Asia/Shanghai", decision_timing: str = "same_close",
        terminal_events: Mapping[str, Any] | None = None,
        terminal_capability: str | None = None, require_complete: bool = False,
    ) -> None:
        cfg: FactorConfig = validate_config(
            factor, rule, hold, instruments, scheduling=scheduling, units=units,
            strength_scale=strength_scale, tranche=tranche,
            quantile_lookback=quantile_lookback, quantiles=quantiles, clock=clock,
            timezone=timezone, decision_timing=decision_timing,
            terminal_events=terminal_events, terminal_capability=terminal_capability,
            require_complete=require_complete,
        )
        super().__init__()
        self._cfg = cfg
        self.__dict__.update(
            products=cfg.products, timezone=cfg.timezone, clock=cfg.clock,
            decision_timing=cfg.decision_timing,
        )
        self.factor = cfg.factor
        self.rule = cfg.rule
        self.hold = cfg.hold
        self.scheduling = cfg.scheduling
        self.units = cfg.units
        self.tranche = cfg.tranche
        self.strength_scale = cfg.strength_scale
        self.quantile_lookback = cfg.quantile_lookback
        self.quantiles = cfg.quantiles
        self.require_complete = cfg.require_complete
        self.instruments = dict(cfg.instruments)
        self.terminal_capability = cfg.terminal_capability
        self.terminal_events = {
            p: [[d.isoformat(), reason] for d, reason in sorted(items)]
            for p, items in cfg.terminal_events.items()
        }
        self.signal: Any = None
        self.skipped_signals: list[dict[str, Any]] = []
        self.last_session: date | None = None
        self.previous: dict[date, date] = {}
        self.session_index: dict[date, int] = {}
        self._all_dates: list[date] = []
        self._open_disjoint: dict[str, WindowSpec] = {}
        self._tranches: dict[str, list[WindowSpec]] = {}
        self._latched_view_terminals: dict[str, list[tuple[int, str, date]]] = {}

    def bind_factors(self, factors: Mapping[str, Any]) -> None:
        if self.factor not in factors:
            raise KeyError(self.factor)
        candidate = factors[self.factor]
        if not callable(getattr(candidate, "at", None)):
            raise ValueError(f"factor {self.factor!r} must expose callable at()")  # noqa: TRY004
        for attr in ("sha256", "model_id", "horizon"):
            if getattr(candidate, attr, None) is None:
                raise ValueError(f"factor {self.factor!r} is missing {attr} provenance")
        self.signal = candidate

    def plan(self, sessions: list[date], warmup_sessions: list[date]) -> None:
        super().plan(sessions, warmup_sessions)
        if not warmup_sessions:
            raise ValueError("missing prior trading session")
        self._all_dates = sorted(set(self.sessions) | set(self.warmup_dates))
        self.session_index = {d: i for i, d in enumerate(self._all_dates)}
        self.previous = {}
        for day in self.sessions:
            idx = self.session_index[day]
            if idx < 1:
                raise ValueError(f"session {day} has no prior session")
            self.previous[day] = self._all_dates[idx - 1]
        for items in self._cfg.terminal_events.values():
            for exit_day, _ in items:
                if exit_day not in self.session_index:
                    raise ValueError(f"terminal exit {exit_day} is not in session_index")
        self.last_session = None
        self.skipped_signals = []
        self._open_disjoint = {}
        self._tranches = {product: [] for product in self.products}
        self._latched_view_terminals = {}

    def demands(self, start: date, end: date) -> list[Demand]:
        clock = self.clock
        days = list(self.sessions)
        items = [
            Demand(clock, day, product) for day in days for product in self.products
        ]
        if self.terminal_capability is not None:
            items.extend(
                Demand(self.terminal_capability, day, product)
                for day in days for product in self.products
            )
        return items

    def _provenance(self, point: Any, signal_day: date) -> dict[str, Any]:
        available = point.available_at
        assumption = getattr(point, "assumption", None)
        return {
            "score": float(point.score),
            "fold": str(point.fold),
            "signal_day": signal_day.isoformat(),
            "available_at": available.isoformat() if available is not None else None,
            "assumed": bool(getattr(point, "assumed", False)),
            "assumption": assumption if isinstance(assumption, str) else None,
        }

    def _rule_weight(
        self, score: float, signal_day: date, signal_symbol: str, as_of: datetime
    ) -> float:
        if self.rule != "quantile":
            return simple_rule_weight(self.rule, score, self.strength_scale)
        n = self.quantile_lookback
        s = self.session_index[signal_day]
        if s < n:
            return 0.0
        zone = ZoneInfo(self._cfg.timezone)
        tod = as_of.astimezone(zone).time()
        prior: list[float] = []
        for p in range(s - n, s):
            entry_read = datetime.combine(self._all_dates[p + 1], tod, tzinfo=zone)
            prior_point = self.signal.at(self._all_dates[p], signal_symbol, entry_read)
            prior.append(float(prior_point.score))
        return quantile_rule(score, prior, self.quantiles)

    def decide(self, as_of: datetime, view: Any) -> list[tuple[str, float]]:
        return compute_decisions(self, as_of, view)

    def parameters(self) -> dict[str, Any]:
        if self.signal is None:
            provenance: dict[str, Any] = dict.fromkeys(
                ("sha256", "model_id", "horizon", "assume_available_at")
            )
        else:
            assume_at = getattr(self.signal, "assume_available_at", None)
            params_fn = getattr(self.signal, "parameters", None)
            if callable(params_fn):
                reported = params_fn()
                if isinstance(reported, Mapping):
                    assume_at = reported.get("assume_available_at", assume_at)
            provenance = {
                "sha256": self.signal.sha256,
                "model_id": self.signal.model_id,
                "horizon": self.signal.horizon,
                "assume_available_at": assume_at,
            }
        return {
            "factor": self.factor, "rule": self.rule, "hold": self.hold,
            "scheduling": self.scheduling, "units": self.units, "tranche": self.tranche,
            "strength_scale": self.strength_scale, "quantile_lookback": self.quantile_lookback,
            "quantiles": list(self.quantiles), "clock": self.clock, "timezone": self.timezone,
            "decision_timing": self.decision_timing, "instruments": dict(self.instruments),
            "terminal_events": self.terminal_events,
            "terminal_capability": self.terminal_capability,
            "require_complete": self.require_complete, **provenance,
        }

    def describe(self) -> dict[str, Any]:
        params = self.parameters()
        return {
            **super().describe(),
            "sha256": params["sha256"],
            "model_id": params["model_id"],
            "horizon": params["horizon"],
            "assume_available_at": params["assume_available_at"],
        }
