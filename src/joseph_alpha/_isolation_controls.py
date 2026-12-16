"""Isolation controls and sandbox construction."""

import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path

import joseph_alpha

from .errors import AlphaError
from .kernel import ParameterValue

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


class IsolationControls:
    def __init__(
        self,
        *,
        level: IsolationLevel,
        limits: ResourceLimits,
        timeout_s: float,
        require_network: bool = False,
        env_allowlist: tuple[str, ...] = ("PATH",),
        max_output_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        if resource is None:
            raise AlphaError("isolation_unavailable:rlimit")
        if any(
            key in {"PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONINSPECT"}
            or key.startswith(("LD_", "DYLD_"))
            for key in env_allowlist
        ):
            raise ValueError("unsafe environment allowlist")
        if max_output_bytes < 1:
            raise ValueError("max_output_bytes must be positive")
        self.max_output_bytes = max_output_bytes
        self.level, self.limits = IsolationLevel(level), limits
        self.timeout_s, self.env_allowlist = timeout_s, env_allowlist
        self.last_receipt: dict = {}  # type: ignore[type-arg]
        self.bwrap = shutil.which("bwrap")
        self.unshare = shutil.which("unshare")
        self.network = False
        self.mounts = []
        if self.level is IsolationLevel.RESTRICTED:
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
            if not self.bwrap:
                raise AlphaError("isolation_unavailable:bwrap")
            command = [self.bwrap]
            for host, destination, _ in self.mounts:
                command += ["--ro-bind", host, destination]
            command += [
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
                "--",
                sys.executable,
                "-c",
                "pass",
            ]
            with tempfile.TemporaryDirectory() as directory:
                candidate = Path(directory) / "kernel.py"
                candidate.write_text("pass\n", encoding="utf-8")
                separator = command.index("--")
                command[separator:separator] = ["--ro-bind", str(candidate), "/candidate/kernel.py"]
                if not _probe(command):
                    raise AlphaError("isolation_unavailable:bwrap")
            self.network = True
        elif self.unshare:
            self.network = _probe([self.unshare, "-rn", "true"])
        if require_network and not self.network:
            raise AlphaError("isolation_unavailable:network")

    def _receipt(self, pid: int, mounts: list[tuple[str, str, str]]) -> dict:  # type: ignore[type-arg]
        return {
            "level": self.level.value,
            "filesystem": "restricted" if self.level is IsolationLevel.RESTRICTED else "none",
            "network": "enforced" if self.network else "not_required",
            "user": "namespace" if self.level is IsolationLevel.RESTRICTED else "same_uid",
            "rlimits": asdict(self.limits),
            "timeout_s": self.timeout_s,
            "max_output_bytes": self.max_output_bytes,
            "output_truncated": False,
            "pid": pid,
            "env_allowlist": list(self.env_allowlist),
            "mounts": mounts,
            "source_readonly": self.level is IsolationLevel.RESTRICTED,
            "claimed_identity": None,
            "fixed_env": {"PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8"},
        }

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
