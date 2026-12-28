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
_UTF8_C_LOCALE = "C.UTF-8"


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


def _locale_token_ascii_only(value: str) -> bool:
    low = value.strip().lower()
    return low in {"", "c", "posix"}


def _locale_token_utf8(value: str) -> bool:
    low = value.strip().lower()
    return low.endswith(".utf-8") or low.endswith(".utf8")


def effective_charset_locale(env: Mapping[str, str] | None = None) -> str:
    """Return the charset locale name (POSIX: ``LC_ALL``, then ``LC_CTYPE``, then ``LANG``)."""
    source = os.environ if env is None else env
    for key in ("LC_ALL", "LC_CTYPE", "LANG"):
        val = source.get(key, "").strip()
        if val:
            return val
    return ""


def locale_looks_ascii_only(env: Mapping[str, str] | None = None) -> bool:
    """True when the effective character locale is ASCII / POSIX."""
    val = effective_charset_locale(env)
    if val:
        if _locale_token_ascii_only(val):
            return True
        if _locale_token_utf8(val):
            return False
    try:
        enc = locale.getpreferredencoding(False).lower()
    except Exception:
        return True
    return enc in {"ascii", "ansi_x3.4-1968"}


def _upgrade_ascii_locale_in_place(target: MutableMapping[str, str]) -> None:
    """Replace ``C`` / ``POSIX`` charset locale variables with ``C.UTF-8``.

    Unset ``LC_ALL`` stays unset: inventing ``LC_ALL=C.UTF-8`` would override an
    explicit UTF-8 ``LANG`` and every other ``LC_*`` category for children.
    Only upgrade ``LC_ALL`` when it is already set to ``C`` / ``POSIX``.
    """
    for key in ("LC_CTYPE", "LANG"):
        if _locale_token_ascii_only(target.get(key, "")):
            target[key] = _UTF8_C_LOCALE
    lc_all = target.get("LC_ALL", "").strip()
    if lc_all and _locale_token_ascii_only(lc_all):
        target["LC_ALL"] = _UTF8_C_LOCALE
    if _locale_token_ascii_only(target.get("LC_MESSAGES", "")):
        target["LC_MESSAGES"] = "C"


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
    """One-shot CLI startup: UTF-8 stdio and UTF-8 charset locale for children."""
    configure_stdio_utf8()
    if force or locale_looks_ascii_only():
        _upgrade_ascii_locale_in_place(os.environ)


def apply_subprocess_env_utf8(env: Mapping[str, str] | None) -> MutableMapping[str, str]:
    """Return a copy of ``env`` with UTF-8-friendly locale defaults."""
    out: MutableMapping[str, str] = dict(env if env is not None else os.environ)
    if locale_looks_ascii_only(out):
        _upgrade_ascii_locale_in_place(out)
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