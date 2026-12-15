"""Out-of-process execution.

Linux supports rlimits and bubblewrap where available. macOS supports rlimits but
requires network isolation to be available or fails closed. Other platforms fail
closed when rlimits are unavailable. Process level is not a filesystem boundary.
This executor accepts KernelSource, not a Backend replacement. Explicitly allowlisted
credentials are the caller’s choice and their names appear in the receipt. Process
descendants that escape the process group cannot be reaped; restricted PID namespaces
and die-with-parent terminate descendants.
Using preexec_fn is not thread-safe; do not launch from a multithreaded process.
When supported, child CPU affinity is restricted to one CPU so numerical libraries do
not allocate many worker threads and exhaust a constrained RLIMIT_AS at startup.
Receipt declaration_source is manifest when trusted expected_outputs are provided;
otherwise it is child and claimed_outputs must not be treated as authorization.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa  # type: ignore[import-untyped]

from ._isolation_controls import IsolationControls, IsolationLevel, KernelSource
from ._isolation_controls import ResourceLimits as ResourceLimits  # noqa: PLC0414
from ._isolation_io import exchange
from ._isolation_protocol import _capability
from .errors import AlphaError, KernelFailure
from .kernel import FactorOutputSpec
from .reference import Identity, validate_output


class IsolatedExecutor(IsolationControls):
    def compute(
        self,
        table: pa.Table,
        kernel_source: KernelSource,
        *,
        expected_identity: Identity | None = None,
        expected_outputs: Sequence[FactorOutputSpec] | None = None,
    ) -> pa.Table:
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kernel.py"
            path.write_text(kernel_source.source, encoding="utf-8")
            source = str(path)
            prefix: list[str] = []
            mounts = list(self.mounts)
            if self.level is IsolationLevel.RESTRICTED:
                assert self.bwrap
                prefix = [self.bwrap]
                for host, target, _ in mounts:
                    prefix += ["--ro-bind", host, target]
                prefix += [
                    "--symlink",
                    "usr/lib",
                    "/lib",
                    "--symlink",
                    "usr/lib64",
                    "/lib64",
                    "--symlink",
                    "usr/bin",
                    "/bin",
                    "--proc",
                    "/proc",
                    "--dev",
                    "/dev",
                    "--tmpfs",
                    "/tmp",
                    "--unshare-all",
                    "--new-session",
                    "--die-with-parent",
                    "--chdir",
                    "/tmp",
                    "--ro-bind",
                    source,
                    "/candidate/kernel.py",
                    "--",
                ]
                mounts.append((source, "/candidate/kernel.py", "ro"))
                source = "/candidate/kernel.py"
            elif self.network:
                assert self.unshare
                prefix = [self.unshare, "-rn", "--"]
            env = {key: os.environ[key] for key in self.env_allowlist if key in os.environ}
            env.update({"PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8"})
            cmd = prefix + [
                sys.executable,
                "-m",
                "joseph_alpha._isolated_child",
                source,
                json.dumps(kernel_source.params or {}),
                json.dumps(expected_identity),
            ]
            child = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                start_new_session=True,
                preexec_fn=self._limits,  # noqa: PLW1509
            )
            self.last_receipt = {
                "level": self.level.value,
                "filesystem": "restricted" if self.level is IsolationLevel.RESTRICTED else "none",
                "network": "enforced" if self.network else "not_required",
                "user": "namespace" if self.level is IsolationLevel.RESTRICTED else "same_uid",
                "rlimits": asdict(self.limits),
                "timeout_s": self.timeout_s,
                "pid": child.pid,
                "env_allowlist": list(self.env_allowlist),
                "mounts": mounts,
                "source_readonly": self.level is IsolationLevel.RESTRICTED,
                "claimed_identity": None,
                "fixed_env": {"PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8"},
            }
            factor = expected_identity[0] if expected_identity else "unknown"
            out, err = exchange(
                child,
                sink.getvalue().to_pybytes(),
                self.timeout_s,
                self.max_output_bytes,
                factor,
                self.level is IsolationLevel.RESTRICTED,
            )
            try:
                status = json.loads(err)
                if not isinstance(status, dict):
                    raise TypeError("invalid status")
            except (ValueError, TypeError, UnicodeDecodeError) as exc:
                raise KernelFailure(
                    "kernel_failed" if child.returncode else "kernel_protocol_error"
                ) from exc
            self.last_receipt["claimed_identity"] = status.get("identity")
            if (
                expected_identity is not None
                and status.get("identity") is not None
                and status.get("identity") != list(expected_identity)
            ):
                raise AlphaError("kernel_identity_mismatch")
            if child.returncode or status.get("status") != "ok":
                code = status.get("code")
                message = status.get("message")
                raise KernelFailure(
                    "kernel_failed",
                    child_code=code if isinstance(code, str) else None,
                    child_message=message if isinstance(message, str) else None,
                )
            if expected_identity is not None and status.get("identity") != list(expected_identity):
                raise AlphaError("kernel_identity_mismatch")
            try:
                result = pa.ipc.open_stream(out).read_all()
                capability = _capability(status["capability"])
            except (pa.ArrowException, KeyError, TypeError, ValueError) as exc:
                raise KernelFailure("kernel_protocol_error") from exc
            self.last_receipt["claimed_outputs"] = status["capability"]["outputs"]
            self.last_receipt["declaration_source"] = (
                "manifest" if expected_outputs is not None else "child"
            )
            factor_id = expected_identity[0] if expected_identity else capability.factor_id
            if result.num_rows != table.num_rows:
                raise AlphaError(f"output_row_count_mismatch:{factor_id}")
            if (
                not result.column_names
                or result.column_names[0] != "end"
                or not result["end"].equals(table["end"])
            ):
                raise KernelFailure("kernel_protocol_error")
            if expected_outputs is not None:
                from dataclasses import replace

                if len(capability.outputs) != len(expected_outputs) or any(
                    (a.name, a.arrow_type, a.nullable) != (b.name, b.arrow_type, b.nullable)
                    or not (
                        a.default == b.default or (math.isnan(a.default) and math.isnan(b.default))
                    )
                    for a, b in zip(capability.outputs, expected_outputs, strict=True)
                ):
                    raise AlphaError(f"output_schema_mismatch:{factor_id}")
                capability = replace(capability, outputs=tuple(expected_outputs))
            return validate_output(table, result.drop(["end"]), capability)
