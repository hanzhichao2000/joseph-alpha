"""Load trusted or already-audited kernel source in the current process."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import cast

from .errors import AlphaError
from .kernel import Kernel, ParameterValue
from .reference import Identity


def load_kernel(
    source: str | Path,
    *,
    expected_identity: Identity | None = None,
    params: Mapping[str, ParameterValue] | None = None,
) -> Kernel:
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")
        filename = str(source)
    else:
        text = source
        filename = "<kernel>"
    module = ModuleType("_candidate_kernel")
    module.__file__ = filename
    exec(compile(text, filename, "exec"), module.__dict__)  # noqa: S102
    if "kernel" in module.__dict__:
        kernel = cast(Kernel, module.kernel)
    else:
        kernel = cast(Kernel, module.build_kernel(dict(params or {})))
    capability = kernel.capability
    identity = (capability.factor_id, capability.algorithm_version, capability.kernel_id)
    if expected_identity is not None and identity != expected_identity:
        raise AlphaError("kernel_identity_mismatch")
    return kernel
