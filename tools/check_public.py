import fnmatch
import subprocess
import sys
from pathlib import Path

LINE_LIMIT_EXEMPT = {"uv.lock"}


def main():
    root = Path(__file__).resolve().parent.parent
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    patterns = (root / "public-files.allow").read_text().splitlines()
    words = [line for line in (root / "keywords/public-boundary.txt").read_text().splitlines() if line and not line.startswith("#")]
    if not patterns or not words:
        raise ValueError("Empty public boundary configuration")
    errors = []
    for name in filter(None, paths):
        path = root / name
        if not any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns):
            errors.append(f"Path not allowed: {name}")
        data = path.read_bytes()
        if b"\0" in data:
            errors.append(f"Binary file: {name}")
            continue
        text = data.decode("utf-8")
        if len(text.splitlines()) > 200 and name not in LINE_LIMIT_EXEMPT:
            errors.append(f"Line limit exceeded: {name}")
        if name != "keywords/public-boundary.txt" and any(word.casefold() in (name + "\n" + text).casefold() for word in words):
            errors.append(f"Public boundary violation: {name}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("Public boundary checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
