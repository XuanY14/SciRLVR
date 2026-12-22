"""Locate UniParser-Tools checkout and put it on sys.path."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional


def find_uniparser_home() -> Optional[str]:
    env = os.environ.get("UNIPARSER_TOOLS_HOME")
    if env and Path(env, "uniparser_tools").is_dir():
        return env
    here = Path(__file__).resolve()
    for candidate in (
        here.parents[1] / "UniParser-Tools",
        here.parents[2] / "UniParser-Tools",
    ):
        if (candidate / "uniparser_tools").is_dir():
            return str(candidate)
    return None


def ensure_uniparser_on_path() -> None:
    home = find_uniparser_home()
    if home and home not in sys.path:
        sys.path.insert(0, home)
