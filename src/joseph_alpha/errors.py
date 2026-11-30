"""Shared alpha errors."""


class AlphaError(ValueError):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)
