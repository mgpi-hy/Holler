"""Small deterministic stage command used only by orchestration tests."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", nargs="*", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(path.read_bytes() for path in args.inputs)
    args.output.write_bytes(payload + b"\nverified-stage\n")


if __name__ == "__main__":
    main()
