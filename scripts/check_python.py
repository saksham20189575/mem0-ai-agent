#!/usr/bin/env python3
"""Verify Python version meets Phase 0 requirements (3.10+)."""

from __future__ import annotations

import sys


def main() -> int:
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 10):
        print(f"✗ Python 3.10+ required; found {major}.{minor}")
        return 1
    print(f"✓ Python {major}.{minor} OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
