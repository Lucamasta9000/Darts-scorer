#!/usr/bin/env python3
"""Backwards-compatible launcher for Oche (`python Darts_scorer.py`).

Checks required runtime packages before importing `oche` so users receive clear,
OS-specific install guidance for Windows 10/11 and Linux distributions.
"""

from __future__ import annotations

import importlib.util
import sys


def _check_dependencies() -> list[str]:
    missing: list[str] = []
    for mod in ("flask", "numpy", "cv2"):
        if importlib.util.find_spec(mod) is None:
            missing.append(mod)
    return missing


def main() -> int:
    missing = _check_dependencies()
    if missing:
        from oche.net import format_dependency_help

        print(format_dependency_help(missing), file=sys.stderr)
        return 1

    from oche.__main__ import main as oche_main

    return oche_main()


if __name__ == "__main__":
    raise SystemExit(main())
