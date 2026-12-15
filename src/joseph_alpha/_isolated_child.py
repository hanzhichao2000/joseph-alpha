"""Child entry point for isolated kernel execution."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa  # type: ignore[import-untyped]

from .errors import AlphaError
from .loader import load_kernel


def main() -> None:
    claimed = None
    try:
        source, params, expected = sys.argv[1:4]
        identity = json.loads(expected)
        kernel = load_kernel(
            Path(source),
            params=json.loads(params),
        )
        capability = kernel.capability
        claimed = [capability.factor_id, capability.algorithm_version, capability.kernel_id]
        if identity and claimed != identity:
            raise AlphaError("kernel_identity_mismatch")
        table = pa.ipc.open_stream(sys.stdin.buffer.read()).read_all()
        from .reference import ReferenceExecutor

        result = ReferenceExecutor().compute(table, kernel)
        with pa.ipc.new_stream(sys.stdout.buffer, result.schema) as writer:
            writer.write_table(result)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "code": "ok",
                    "identity": claimed,
                    "capability": asdict(capability),
                }
            ),
            file=sys.stderr,
        )
    except Exception as exc:  # noqa: BLE001
        code = exc.code if isinstance(exc, AlphaError) else "kernel_execution_failed"
        print(
            json.dumps({"status": "error", "code": code, "identity": claimed, "message": str(exc)}),
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
