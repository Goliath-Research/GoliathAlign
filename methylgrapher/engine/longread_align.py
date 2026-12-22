"""Shim — replaces ``engine.longread_align`` with ``longread/python/longread_align.py`` in sys.modules."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from ._pkg_shim import load_sibling as _load_sibling

if TYPE_CHECKING:
    from longread_align import *  # noqa: F403
else:
    _impl = _load_sibling("longread_align", "longread/python/longread_align.py")
    sys.modules[__name__] = _impl
