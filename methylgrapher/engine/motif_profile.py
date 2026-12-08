"""Shim — replaces ``engine.motif_profile`` with ``longread/python/motif_profile.py`` in sys.modules."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from ._pkg_shim import load_sibling as _load_sibling

if TYPE_CHECKING:
    from motif_profile import *  # noqa: F403
else:
    _impl = _load_sibling("motif_profile", "longread/python/motif_profile.py")
    sys.modules[__name__] = _impl
