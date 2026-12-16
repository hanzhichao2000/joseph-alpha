import pickle
import typing

import pytest
from test_acceptance_p1_6 import isolated, serialize
from test_isolation_scenarios import IDENTITY, table

from joseph_alpha.isolated import IsolationLevel, KernelSource
from joseph_alpha.kernels.sma import SimpleMovingAverageKernel
from joseph_alpha.loader import load_kernel
from joseph_alpha.reference import ReferenceExecutor

SOURCE = """\
from __future__ import annotations
from dataclasses import dataclass, fields
import pickle
import typing
from joseph_alpha.kernel import Capability
from joseph_alpha.kernels.sma import SimpleMovingAverageKernel

@dataclass(frozen=True)
class CandidateCapability(Capability):
    next: Extra | None = None

@dataclass(frozen=True)
class Extra:
    value: int = 1

class Candidate:
    def __init__(self):
        self.inner = SimpleMovingAverageKernel(2)
        base = self.inner.capability
        self.capability = CandidateCapability(*(getattr(base, f.name) for f in fields(Capability)))

    def compute(self, table):
        assert typing.get_type_hints(type(self.capability))["next"] == Extra | None
        restored = pickle.loads(pickle.dumps(self.capability))
        assert type(restored) is type(self.capability)
        assert restored.fingerprint == self.capability.fingerprint
        return self.inner.compute(table)

kernel = Candidate()
"""


def test_loaded_capability_forward_reference():
    kernel = load_kernel(SOURCE)
    hints = typing.get_type_hints(type(kernel.capability))
    assert hints["next"] is not None
    assert serialize(ReferenceExecutor().compute(table(), kernel)) == serialize(
        ReferenceExecutor().compute(table(), SimpleMovingAverageKernel(2))
    )


def test_loaded_capability_pickle_round_trip():
    capability = load_kernel(SOURCE).capability
    restored = pickle.loads(pickle.dumps(capability))
    assert type(restored) is type(capability)
    assert restored.fingerprint == capability.fingerprint


@pytest.mark.parametrize("level", [IsolationLevel.PROCESS, IsolationLevel.RESTRICTED])
def test_isolated_compute_resolves_annotations_and_pickles(level):
    actual = isolated(level).compute(table(), KernelSource(SOURCE), expected_identity=IDENTITY)
    expected = ReferenceExecutor().compute(table(), SimpleMovingAverageKernel(2))
    assert serialize(actual) == serialize(expected)
