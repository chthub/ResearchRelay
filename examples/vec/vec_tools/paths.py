"""Where the VEC workspace lives: ``$VEC_ROOT``, holding ``task-inputs/`` and ``vec-agent/``."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def env_root() -> Path | None:
    value = os.environ.get("VEC_ROOT")
    return Path(value) if value else None


def add_root(parser: argparse.ArgumentParser, flag: str = "--root", subdir: str = "") -> None:
    """Add a path option defaulting to $VEC_ROOT[/subdir]; required when VEC_ROOT is unset."""
    root = env_root()
    default = root / subdir if root and subdir else root
    shown = "$VEC_ROOT" + (f"/{subdir}" if subdir else "")
    parser.add_argument(
        flag, type=Path, default=default, required=default is None, help=f"default: {shown}"
    )
