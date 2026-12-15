"""Load trusted or already-audited kernel source in the current process."""

from __future__ import annotations

import hashlib
import sys
import uuid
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
    """Load a kernel, retaining its module for process-lifetime class resolution.

    Successful loads retain their modules indefinitely, so repeated loads grow memory.
    """
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")
        filename = str(source)
    else:
        text = source
        filename = "<kernel>"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    name = f"_candidate_kernel_{digest}_{uuid.uuid4().hex}"
    module = ModuleType(name)
    module.__file__ = filename
    module.__package__ = ""
    sys.modules[name] = module
    try:
        exec(compile(text, filename, "exec", dont_inherit=True), module.__dict__)  # noqa: S102
        if "kernel" in module.__dict__:
            kernel = cast(Kernel, module.kernel)
        elif "build_kernel" in module.__dict__:
            kernel = cast(Kernel, module.build_kernel(dict(params or {})))
        else:
            classes = [
                value
                for value in module.__dict__.values()
                if isinstance(value, type)
                and value.__module__ == name
                and callable(getattr(value, "compute", None))
            ]
            if len(classes) != 1:
                raise ValueError("source must define exactly one kernel class")
            kernel = cast(Kernel, classes[0](**dict(params or {})))
        capability = kernel.capability
        identity = (capability.factor_id, capability.algorithm_version, capability.kernel_id)
        if expected_identity is not None and identity != expected_identity:
            raise AlphaError("kernel_identity_mismatch")
        return kernel
    except BaseException:
        sys.modules.pop(name, None)
        raise
