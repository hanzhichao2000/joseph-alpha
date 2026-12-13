"""Public factor protocols and reference backend."""

from .errors import AlphaError
from .harness import VectorMismatch, run_vectors
from .kernel import Capability, ColumnSpec, ContextWindow, FactorOutputSpec, FactorParameter, Kernel
from .kernels.sma import SimpleMovingAverageKernel
from .reference import Backend, ReferenceExecutor
from .spot import SpotTarget, build_spot_targets
from .strategy import Allocation, Strategy, Target, TargetContext, WeightStrategy
from .table import BAR_SCHEMA, canonical_arrow_type, parse_arrow_type, to_numpy

__all__ = [
    "BAR_SCHEMA",
    "Allocation",
    "AlphaError",
    "Backend",
    "Capability",
    "ColumnSpec",
    "ContextWindow",
    "FactorOutputSpec",
    "FactorParameter",
    "Kernel",
    "ReferenceExecutor",
    "SimpleMovingAverageKernel",
    "SpotTarget",
    "Strategy",
    "Target",
    "TargetContext",
    "VectorMismatch",
    "WeightStrategy",
    "build_spot_targets",
    "canonical_arrow_type",
    "parse_arrow_type",
    "run_vectors",
    "to_numpy",
]
