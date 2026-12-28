"""Re-export host-runtime UTF-8 bootstrap (source of truth: gpu-common/python)."""

from __future__ import annotations

import sys
from pathlib import Path

_gc = Path(__file__).resolve().parents[2] / "gpu-common" / "python"
if str(_gc) not in sys.path:
    sys.path.insert(0, str(_gc))

from goliath_runtime import *  # noqa: F403
from goliath_runtime import (  # noqa: F401
    apply_subprocess_env_utf8,
    bootstrap_cli_runtime,
    configure_stdio_utf8,
    locale_looks_ascii_only,
    popen_utf8,
    subprocess_run_text,
)