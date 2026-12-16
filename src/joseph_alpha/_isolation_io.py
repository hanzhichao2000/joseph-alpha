"""Bounded nonblocking child IPC."""

import os
import selectors
import signal
import subprocess
import time

from .errors import AlphaError


def exchange(
    child: subprocess.Popen[bytes],
    data: bytes,
    timeout: float,
    limit: int,
    factor: str,
    restricted: bool,
) -> tuple[bytes, bytes]:
    assert child.stdin and child.stdout and child.stderr
    streams = (child.stdin, child.stdout, child.stderr)
    output = [bytearray(), bytearray()]
    selector = selectors.DefaultSelector()
    deadline = time.monotonic() + timeout
    offset = 0
    try:
        for stream in streams:
            os.set_blocking(stream.fileno(), False)
        if data:
            selector.register(child.stdin, selectors.EVENT_WRITE, -1)
        else:
            child.stdin.close()
        selector.register(child.stdout, selectors.EVENT_READ, 0)
        selector.register(child.stderr, selectors.EVENT_READ, 1)
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AlphaError(f"kernel_timeout:{factor}")
            for key, _ in selector.select(remaining):
                if key.data == -1:
                    try:
                        offset += os.write(key.fd, data[offset : offset + 65536])
                    except BrokenPipeError:
                        offset = len(data)
                    if offset == len(data):
                        selector.unregister(key.fileobj)
                        child.stdin.close()
                else:
                    buf = output[key.data]
                    chunk = os.read(key.fd, min(65536, limit - len(buf) + 1))
                    if not chunk:
                        selector.unregister(key.fileobj)
                        streams[key.data + 1].close()
                    elif len(buf) + len(chunk) > limit:
                        raise AlphaError(f"kernel_output_limit_exceeded:{factor}")
                    else:
                        buf.extend(chunk)
        remaining = deadline - time.monotonic()
        try:
            child.wait(timeout=max(0, remaining))
        except subprocess.TimeoutExpired as exc:
            raise AlphaError(f"kernel_timeout:{factor}") from exc
        return bytes(output[0]), bytes(output[1])
    except BaseException:
        try:
            if restricted:
                child.kill()
            else:
                os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            pass
        raise
    finally:
        selector.close()
        for stream in streams:
            stream.close()
