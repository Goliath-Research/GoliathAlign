"""POSIX / LC_ALL=C UTF-8 runtime bootstrap tests."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest


def test_subprocess_utf8_under_lc_all_c(monkeypatch: pytest.MonkeyPatch):
    """Child UTF-8 logs must not crash the parent under ASCII POSIX locale."""
    from goliath_runtime import popen_utf8, subprocess_run_text

    monkeypatch.delenv("LANG", raising=False)
    monkeypatch.delenv("LC_ALL", raising=False)
    monkeypatch.setenv("LC_CTYPE", "POSIX")
    monkeypatch.setenv("PYTHONCOERCECLOCALE", "0")

    env = {
        "PATH": os.environ.get("PATH", ""),
        "LC_ALL": "C",
        "PYTHONCOERCECLOCALE": "0",
    }
    script = (
        "import sys; sys.stdout.buffer.write("
        "b'gpu_reads\\xe2\\x89\\x88 1 \\xe2\\x86\\x92 2\\n')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        check=True,
        env=env,
        **subprocess_run_text(),
    )
    assert "≈" in proc.stdout
    assert "→" in proc.stdout

    proc2 = popen_utf8(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )
    assert proc2.stdout is not None
    lines = list(proc2.stdout)
    proc2.wait()
    assert proc2.returncode == 0
    joined = "".join(lines)
    assert "≈" in joined


def test_bootstrap_sets_utf8_locale_when_posix(monkeypatch: pytest.MonkeyPatch):
    from goliath_runtime import bootstrap_cli_runtime, locale_looks_ascii_only

    monkeypatch.setenv("LC_ALL", "POSIX")
    monkeypatch.delenv("LANG", raising=False)
    assert locale_looks_ascii_only()
    bootstrap_cli_runtime()
    assert os.environ.get("LC_ALL") == "C.UTF-8"
    assert os.environ.get("LANG") == "C.UTF-8"


def test_lc_ctype_posix_with_utf8_lang_is_ascii(monkeypatch: pytest.MonkeyPatch):
    from goliath_runtime import bootstrap_cli_runtime, locale_looks_ascii_only

    monkeypatch.setenv("LANG", "en_US.UTF-8")
    monkeypatch.setenv("LC_CTYPE", "POSIX")
    monkeypatch.delenv("LC_ALL", raising=False)
    assert locale_looks_ascii_only()
    bootstrap_cli_runtime()
    assert os.environ.get("LC_CTYPE") == "C.UTF-8"
    assert os.environ.get("LANG") == "en_US.UTF-8"
    # Unset LC_ALL must stay unset so LANG / other LC_* keep effect.
    assert "LC_ALL" not in os.environ


def test_apply_subprocess_env_upgrades_lc_all_c():
    from goliath_runtime import apply_subprocess_env_utf8

    out = apply_subprocess_env_utf8(
        {"PATH": "/usr/bin", "LC_ALL": "C", "LANG": "C", "LC_CTYPE": "POSIX"}
    )
    assert out["LC_ALL"] == "C.UTF-8"
    assert out["LANG"] == "C.UTF-8"
    assert out["LC_CTYPE"] == "C.UTF-8"


def test_bootstrap_does_not_override_explicit_utf8_locale(monkeypatch: pytest.MonkeyPatch):
    from goliath_runtime import bootstrap_cli_runtime, locale_looks_ascii_only

    monkeypatch.setenv("LANG", "en_US.UTF-8")
    monkeypatch.delenv("LC_ALL", raising=False)
    assert not locale_looks_ascii_only()
    bootstrap_cli_runtime()
    assert os.environ.get("LANG") == "en_US.UTF-8"