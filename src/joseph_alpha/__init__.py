"""Public factor protocols and reference backend."""

from .errors import AlphaError
from .harness import VectorMismatch, run_vectors
from .kernel import Capability, ColumnSpec, ContextWindow, FactorOutputSpec, FactorParameter, Kernel
from .kernels.sma import SimpleMovingAverageKernel
from .reference import Backend, ReferenceExecutor
from .strategy import Strategy
from .table import BAR_SCHEMA, canonical_arrow_type, parse_arrow_type, to_numpy

__all__ = [
    "BAR_SCHEMA",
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
    "Strategy",
    "VectorMismatch",
    "canonical_arrow_type",
    "parse_arrow_type",
    "run_vectors",
    "to_numpy",
]
