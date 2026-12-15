"""Out-of-process execution.

Linux supports rlimits and bubblewrap where available. macOS supports rlimits but
requires network isolation to be available or fails closed. Other platforms fail
closed when rlimits are unavailable. Process level is not a filesystem boundary.
Using preexec_fn is not thread-safe; do not launch from a multithreaded process.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path

import pyarrow as pa  # type: ignore[import-untyped]

import joseph_alpha

from .errors import AlphaError
from .kernel import (
    Capability,
    ColumnSpec,
    ContextWindow,
    FactorOutputSpec,
    FactorParameter,
    ParameterValue,
)
from .reference import Backend, Identity, validate_output

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]


class IsolationLevel(str, Enum):
    PROCESS = "process"
    RESTRICTED = "restricted"


@dataclass(frozen=True)
class ResourceLimits:
    cpu: int
    address_space: int
    file_size: int
    open_files: int


@dataclass(frozen=True)
class KernelSource:
    source: str
    params: Mapping[str, ParameterValue] | None = None


def _probe(command: list[str]) -> bool:
    try:
        return (
            subprocess.run(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def _capability(data: dict) -> Capability:  # type: ignore[type-arg]
    window = data["context_window"]
    return Capability(
        data["factor_id"],
        data["algorithm_version"],
        data["kernel_id"],
        tuple(FactorParameter(**v) for v in data["parameters"]),
        tuple(ColumnSpec(**v) for v in data["source_columns"]),
        tuple(FactorOutputSpec(**v) for v in data["outputs"]),
        data["context_mode"],
        ContextWindow(**window) if window is not None else None,
    )


class IsolatedExecutor:
    def __init__(
        self,
        backend: Backend,
        *,
        level: IsolationLevel,
        limits: ResourceLimits,
        timeout_s: float,
        require_network: bool = False,
        env_allowlist: tuple[str, ...] = ("PATH",),
    ) -> None:
        if resource is None:
            raise AlphaError("isolation_unavailable:rlimit")
        self.backend, self.level, self.limits = backend, IsolationLevel(level), limits
        self.timeout_s, self.env_allowlist = timeout_s, env_allowlist
        self.last_receipt: dict = {}  # type: ignore[type-arg]
        self.bwrap = shutil.which("bwrap")
        self.unshare = shutil.which("unshare")
        self.network = False
        self.mounts = []
        if self.level is IsolationLevel.RESTRICTED:
            if not self.bwrap or not _probe(
                [
                    self.bwrap,
                    "--ro-bind",
                    "/usr",
                    "/usr",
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
                    "--die-with-parent",
                    "--",
                    "true",
                ]
            ):
                raise AlphaError("isolation_unavailable:bwrap")
            paths = [
                Path("/usr"),
                Path(sys.base_prefix).resolve(),
                Path(sys.prefix).resolve(),
                Path(joseph_alpha.__file__).resolve().parent.parent,
            ]
            link = Path(sys.executable).absolute()
            target = Path(os.readlink(link)) if link.is_symlink() else link
            if not target.is_absolute():
                target = link.parent / target
            self.mounts = [(str(path), str(path), "ro") for path in dict.fromkeys(paths)]
            if target.parent.parent != target.parent.parent.resolve():
                self.mounts.append(
                    (str(target.parent.parent.resolve()), str(target.parent.parent), "ro")
                )
            self.network = True
        elif self.unshare:
            self.network = _probe([self.unshare, "-rn", "true"])
        if require_network and not self.network:
            raise AlphaError("isolation_unavailable:network")

    def _limits(self) -> None:
        assert resource is not None
        if hasattr(os, "sched_getaffinity"):
            os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        for kind, value in (
            (resource.RLIMIT_CPU, self.limits.cpu),
            (resource.RLIMIT_AS, self.limits.address_space),
            (resource.RLIMIT_FSIZE, self.limits.file_size),
            (resource.RLIMIT_NOFILE, self.limits.open_files),
        ):
            resource.setrlimit(kind, (value, value))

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
            try:
                out, err = child.communicate(sink.getvalue().to_pybytes(), timeout=self.timeout_s)
            except subprocess.TimeoutExpired as exc:
                os.killpg(child.pid, signal.SIGKILL)
                child.communicate()
                raise AlphaError(
                    f"kernel_timeout:{expected_identity[0] if expected_identity else 'unknown'}"
                ) from exc
            try:
                status = json.loads(err)
            except (ValueError, UnicodeDecodeError) as exc:
                raise AlphaError("kernel_execution_failed") from exc
            self.last_receipt["claimed_identity"] = status.get("identity")
            if child.returncode or status.get("status") != "ok":
                raise AlphaError(status.get("code", "kernel_execution_failed"))
            if expected_identity is not None and status.get("identity") != list(expected_identity):
                raise AlphaError("kernel_identity_mismatch")
            result = pa.ipc.open_stream(out).read_all()
            capability = _capability(status["capability"])
            self.last_receipt["claimed_outputs"] = status["capability"]["outputs"]
            self.last_receipt["declaration_source"] = (
                "manifest" if expected_outputs is not None else "child"
            )
            factor_id = expected_identity[0] if expected_identity else capability.factor_id
            if expected_outputs is not None:
                from dataclasses import replace

                if tuple(asdict(v) for v in capability.outputs) != tuple(
                    asdict(v) for v in expected_outputs
                ):
                    raise AlphaError(f"output_schema_mismatch:{factor_id}")
                return validate_output(
                    table, result, replace(capability, outputs=tuple(expected_outputs))
                )
            if result.num_rows != table.num_rows:
                raise AlphaError(f"output_row_count_mismatch:{factor_id}")
            if (
                len(set(result.column_names)) != len(result.column_names)
                or "end" in result.column_names
                or any(
                    col.null_count
                    or not (pa.types.is_integer(col.type) or pa.types.is_floating(col.type))
                    for col in result.columns
                )
            ):
                raise AlphaError(f"output_schema_mismatch:{factor_id}")
            return pa.Table.from_arrays(
                [table["end"].combine_chunks(), *(col.combine_chunks() for col in result.columns)],
                names=["end", *result.column_names],
            )
