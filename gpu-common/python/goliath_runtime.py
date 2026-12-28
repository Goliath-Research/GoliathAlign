"""POSIX-safe UTF-8 runtime bootstrap for GoliathAlign Python CLIs.

Minimal Linux containers often ship ``LC_CTYPE=POSIX`` or ``LC_ALL=C`` with no
``LANG`` / ``PYTHONUTF8``.  Python 3.14 coerces UTF-8 for stdio in many cases,
but ``subprocess`` with ``text=True`` still uses :func:`locale.getpreferredencoding`
and can raise ``UnicodeDecodeError`` on UTF-8 child output (e.g. Mojo logs with
``→`` / ``≈``).

This module reconfigures process stdio and provides explicit UTF-8 kwargs for
subprocess text mode.  It does not require the caller to set ``LANG`` or
``PYTHONUTF8`` in the environment.
"""

from __future__ import annotations

import locale
import os
import subprocess
import sys
from typing import Any, IO, Mapping, MutableMapping

TEXT_ENCODING = "utf-8"
TEXT_ERRORS = "replace"


def subprocess_text_kwargs() -> dict[str, Any]:
    """Keyword arguments for ``subprocess.run`` / ``Popen`` text mode."""
    return {"encoding": TEXT_ENCODING, "errors": TEXT_ERRORS}


def subprocess_run_text(text: bool = True, **extra: Any) -> dict[str, Any]:
    """Merge ``text=True`` with explicit UTF-8 decoding."""
    out: dict[str, Any] = dict(extra)
    if text:
        out.update(subprocess_text_kwargs())
        out["text"] = True
    return out


def locale_looks_ascii_only() -> bool:
    """True when the C locale would make subprocess ``text=True`` use ASCII."""
    for key in ("LC_ALL", "LANG", "LC_CTYPE"):
        val = os.environ.get(key, "").strip()
        if not val:
            continue
        low = val.lower()
        if low in {"c", "posix"}:
            return True
        if low.endswith(".utf-8") or low.endswith(".utf8"):
            return False
    try:
        enc = locale.getpreferredencoding(False).lower()
    except Exception:
        return True
    return enc in {"ascii", "ansi_x3.4-1968"}


def configure_stdio_utf8() -> None:
    """Reconfigure stdout/stderr (and stdin when possible) to UTF-8."""
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        if stream is None:
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        try:
            reconfigure(encoding=TEXT_ENCODING, errors=TEXT_ERRORS)
        except (OSError, ValueError):
            pass


def bootstrap_cli_runtime(*, force: bool = False) -> None:
    """One-shot CLI startup: UTF-8 stdio and best-effort C locale for children.

    Sets ``LANG`` / ``LC_CTYPE`` in-process only when the environment is bare
    ASCII/POSIX so forked tools see a UTF-8 locale.  Does not override a
    non-ASCII locale the operator already set.
    """
    configure_stdio_utf8()
    if force or locale_looks_ascii_only():
        for key in ("LANG", "LC_CTYPE"):
            cur = os.environ.get(key, "").strip()
            if cur.lower() in {"", "c", "posix"}:
                os.environ.setdefault(key, "C.UTF-8")
        os.environ.setdefault("LC_MESSAGES", "C")


def apply_subprocess_env_utf8(env: Mapping[str, str] | None) -> MutableMapping[str, str]:
    """Return a copy of ``env`` with UTF-8-friendly locale defaults."""
    out: MutableMapping[str, str] = dict(env if env is not None else os.environ)
    for key in ("LANG", "LC_CTYPE"):
        cur = out.get(key, "").strip()
        if cur.lower() in {"", "c", "posix"}:
            out.setdefault(key, "C.UTF-8")
    return out


def popen_utf8(
    args: list[str] | tuple[str, ...],
    *,
    stdout: int | IO[Any] | None = subprocess.PIPE,
    stderr: int | IO[Any] | None = None,
    env: Mapping[str, str] | None = None,
    **kwargs: Any,
) -> subprocess.Popen[str]:
    """``Popen`` with explicit UTF-8 text decoding on captured streams."""
    kw = dict(kwargs)
    if stdout == subprocess.PIPE or stderr == subprocess.PIPE:
        kw.update(subprocess_text_kwargs())
    merged = apply_subprocess_env_utf8(env)
    return subprocess.Popen(list(args), stdout=stdout, stderr=stderr, env=merged, **kw)