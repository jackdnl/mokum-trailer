"""Locate production inputs and working files for the archived scripts."""

import os
from pathlib import Path

ROOT = (
    str(
        Path(os.environ.get("MOKUM_ROOT", Path(__file__).resolve().parents[2]))
        .expanduser()
        .resolve()
    )
    + "/"
)
