"""Shared alpha errors."""


class AlphaError(ValueError):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class KernelFailure(AlphaError):
    def __init__(
        self, code: str, *, child_code: str | None = None, child_message: str | None = None
    ) -> None:
        if code not in {"kernel_failed", "kernel_protocol_error", "kernel_rejected"}:
            raise ValueError("invalid kernel failure code")
        self.child_code = child_code
        self.child_message = child_message
        super().__init__(code)
