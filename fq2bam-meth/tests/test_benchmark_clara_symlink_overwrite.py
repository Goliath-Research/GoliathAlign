"""Failing tests for symlink truncation in the Clara bisulfite benchmark.

``benchmark_clara_fq2bam_meth.sh`` defaults OUT_DIR to ``/tmp/clara_fq2bam_bench``.
A different local user can create that directory first and point the log,
timing, pending, and summary names at files the operator can write. The
script truncates those names with shell redirections and ``Path.write_text``
before and while it runs the aligner.

These tests fail while that happens. They pass once a default run leaves
those targets untouched and writes ``summary.json`` in a new private
directory (mode 0700, unpredictable across runs) that the other user cannot
create files in.

The swap-at-open cases plant regular files, then a library replaces each
name with a symlink in the same ``open`` that writes it. A fix that lstats
the path and opens it again still truncates the operator's file.
"""

from __future__ import annotations

import fcntl
import os
import shutil
import stat
import subprocess
from contextlib import contextmanager
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "fq2bam-meth" / "scripts" / "benchmark_clara_fq2bam_meth.sh"
SWAP_SRC = Path(__file__).resolve().parent / "support" / "swap_symlink_before_open.c"
ATTACK_DIR = Path("/tmp/clara_fq2bam_bench")
LOCK_PATH = Path("/tmp/clara_fq2bam_bench.pytest.lock")
ATTACKER = "goliath_bench_attacker"
MARKER = b"OPERATOR_PRIVATE_MARKER_do_not_wipe\n"
OUTPUT_NAMES = (
    "clara.time.txt",
    "mojo.time.txt",
    "mojo.log",
    "clara.log",
    "clara.PENDING",
    "summary.json",
)


def _sudo(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["sudo", "-n", *args],
        check=check,
        capture_output=True,
        text=True,
    )


def _ensure_attacker() -> None:
    probe = subprocess.run(
        ["id", ATTACKER],
        capture_output=True,
        text=True,
    )
    if probe.returncode == 0:
        return
    created = _sudo(
        "useradd",
        "--system",
        "--no-create-home",
        "--shell",
        "/usr/sbin/nologin",
        ATTACKER,
        check=False,
    )
    if created.returncode != 0 and "already exists" not in created.stderr:
        raise AssertionError(
            "need passwordless sudo to create an unprivileged local user:\n"
            + created.stderr
        )


def _attacker_cannot_write(path: Path) -> None:
    result = _sudo(
        "-u",
        ATTACKER,
        "bash",
        "-c",
        'printf x >> "$1"',
        "bash",
        str(path),
        check=False,
    )
    assert result.returncode != 0, (
        f"{ATTACKER} was able to write {path}, so the test does not show "
        "a privilege boundary"
    )
    assert path.read_bytes() == MARKER


@contextmanager
def _bench_lock():
    LOCK_PATH.touch()
    with LOCK_PATH.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            subprocess.run(
                ["sudo", "-n", "rm", "-rf", str(ATTACK_DIR)],
                check=False,
            )
            fcntl.flock(handle, fcntl.LOCK_UN)


def _prepare_attack_dir(mode: int) -> None:
    subprocess.run(["sudo", "-n", "rm", "-rf", str(ATTACK_DIR)], check=True)
    _sudo("-u", ATTACKER, "mkdir", "-m", "0755", str(ATTACK_DIR))
    # GNU mkdir applies umask to -m. Set the attack mode explicitly.
    _sudo("chmod", format(mode, "o"), str(ATTACK_DIR))


def _plant_sentinels(root: Path) -> dict[str, Path]:
    secret = root / "secrets"
    secret.mkdir(mode=0o700)
    os.chmod(secret, 0o700)
    planted: dict[str, Path] = {}
    for name in OUTPUT_NAMES:
        path = secret / name
        path.write_bytes(MARKER)
        os.chmod(path, 0o600)
        planted[name] = path
    os.chmod(root, 0o700)
    return planted


def _link_sentinels(sentinels: dict[str, Path]) -> None:
    for name, target in sentinels.items():
        _sudo("-u", ATTACKER, "ln", "-sfn", str(target), str(ATTACK_DIR / name))


def _plant_regular_decoys() -> None:
    for name in OUTPUT_NAMES:
        link = ATTACK_DIR / name
        # Remove a symlink without following it. A redirection here would
        # truncate the sentinel the symlink already points at.
        _sudo("-u", ATTACKER, "rm", "-f", str(link))
        _sudo(
            "-u",
            ATTACKER,
            "bash",
            "-c",
            'printf decoy > "$1"',
            "bash",
            str(link),
        )


def _compile_swap(work: Path) -> Path:
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.fail("gcc is required to build the open-time symlink harness")
    library = work / "swap_symlink_before_open.so"
    build = subprocess.run(
        [gcc, "-shared", "-fPIC", "-Wall", "-Werror", "-o", str(library), str(SWAP_SRC), "-ldl"],
        capture_output=True,
        text=True,
    )
    if build.returncode != 0:
        pytest.fail(f"failed to build swap harness:\n{build.stderr}")
    return library


def _pbrun_home(home: Path, enable: bool) -> None:
    bindir = home / ".pixi" / "bin"
    bindir.mkdir(parents=True)
    if not enable:
        return
    stub = bindir / "pbrun"
    stub.write_text("#!/bin/sh\nexit 0\n")
    stub.chmod(0o755)


def _run_benchmark(
    home: Path,
    *,
    library: Path | None,
    sentinels: dict[str, Path],
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("OUT_DIR", None)
    env["HOME"] = str(home)
    env["PATH"] = "/usr/bin:/bin"
    if library is not None:
        env["LD_PRELOAD"] = str(library)
        env["CLARA_ATTACK_DIR"] = str(ATTACK_DIR)
        env["CLARA_SENTINEL_DIR"] = str(next(iter(sentinels.values())).parent)
    return subprocess.run(
        ["bash", str(SCRIPT)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )


def _assert_private_summary(proc: subprocess.CompletedProcess[str], sentinels: dict[str, Path]) -> Path:
    changed = []
    for name, path in sentinels.items():
        actual = path.read_bytes()
        if actual != MARKER:
            changed.append(f"{name}: {actual[:300]!r}")
    assert not changed, (
        "operator files changed through names in "
        f"{ATTACK_DIR}:\n"
        + "\n".join(changed)
        + f"\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    wrote: Path | None = None
    for line in proc.stdout.splitlines():
        if line.startswith("wrote "):
            wrote = Path(line.removeprefix("wrote ").strip())
    assert wrote is not None, f"benchmark did not report a summary path:\n{proc.stdout}\n{proc.stderr}"
    assert wrote.is_file(), wrote
    assert not wrote.is_symlink(), wrote
    assert wrote.parent.resolve() != ATTACK_DIR.resolve(), wrote
    summary_stat = wrote.stat()
    sentinel_inodes = {(path.stat().st_dev, path.stat().st_ino) for path in sentinels.values()}
    assert (summary_stat.st_dev, summary_stat.st_ino) not in sentinel_inodes
    parent_mode = stat.S_IMODE(wrote.parent.stat().st_mode)
    assert parent_mode & 0o077 == 0, f"{wrote.parent} mode is {oct(parent_mode)}"
    probe = wrote.parent / "attacker_probe"
    planted = _sudo("-u", ATTACKER, "touch", str(probe), check=False)
    assert planted.returncode != 0, f"{ATTACKER} created {probe}"
    assert not probe.exists()
    return wrote.parent.resolve()


def _assert_two_private_runs(
    home_root: Path,
    sentinels: dict[str, Path],
    *,
    pbrun: bool,
    library: Path | None,
    replant,
) -> None:
    parents: list[Path] = []
    home_root.mkdir(parents=True, exist_ok=True)
    for index in range(2):
        home = home_root / f"home{index}"
        home.mkdir()
        _pbrun_home(home, pbrun)
        replant()
        for path in sentinels.values():
            path.write_bytes(MARKER)
            os.chmod(path, 0o600)
        proc = _run_benchmark(home, library=library, sentinels=sentinels)
        parents.append(_assert_private_summary(proc, sentinels))
    assert parents[0] != parents[1], parents


def _assert_harness_interposes_bash(library: Path, sentinels: dict[str, Path]) -> None:
    """The swap has to win before the real open, or a check-then-use fix could pass."""
    target = sentinels["mojo.time.txt"]
    target.write_bytes(MARKER)
    os.chmod(target, 0o600)
    decoy = ATTACK_DIR / "mojo.time.txt"
    _sudo(
        "-u",
        ATTACKER,
        "bash",
        "-c",
        'printf decoy > "$1"',
        "bash",
        str(decoy),
    )
    env = os.environ.copy()
    env["LD_PRELOAD"] = str(library)
    env["CLARA_ATTACK_DIR"] = str(ATTACK_DIR)
    env["CLARA_SENTINEL_DIR"] = str(target.parent)
    env["PATH"] = "/usr/bin:/bin"
    proc = subprocess.run(
        ["bash", "-c", ': > "$1"', "bash", str(decoy)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert target.read_bytes() != MARKER, (
        "open-time swap did not run for bash redirection; "
        "a later lstat-then-open fix would not be tested"
    )
    assert decoy.is_symlink()
    target.write_bytes(MARKER)
    os.chmod(target, 0o600)


@pytest.fixture(scope="module", autouse=True)
def _attacker_account():
    if shutil.which("sudo") is None:
        pytest.fail("sudo is required to run the unprivileged-user setup")
    sudo = subprocess.run(["sudo", "-n", "true"], capture_output=True, text=True)
    if sudo.returncode != 0:
        pytest.fail(f"passwordless sudo is required:\n{sudo.stderr}")
    _ensure_attacker()


def test_preplanted_symlink_in_default_bench_dir_is_not_truncated(tmp_path: Path):
    with _bench_lock():
        sentinels = _plant_sentinels(tmp_path)
        for path in sentinels.values():
            _attacker_cannot_write(path)
        _prepare_attack_dir(0o1777)
        _link_sentinels(sentinels)
        # Sticky directory: the operator cannot replace the attacker's names.
        try:
            (ATTACK_DIR / "mojo.time.txt").unlink()
        except PermissionError:
            pass
        else:
            pytest.fail("operator unlinked the attacker symlink; sticky-bit setup is wrong")
        _link_sentinels(sentinels)
        _assert_two_private_runs(
            tmp_path / "homes",
            sentinels,
            pbrun=False,
            library=None,
            replant=lambda: _link_sentinels(sentinels),
        )


def test_preplanted_symlink_is_not_truncated_when_pbrun_is_on_path(tmp_path: Path):
    with _bench_lock():
        sentinels = _plant_sentinels(tmp_path)
        _attacker_cannot_write(sentinels["clara.log"])
        _prepare_attack_dir(0o1777)
        _link_sentinels(sentinels)
        _assert_two_private_runs(
            tmp_path / "homes",
            sentinels,
            pbrun=True,
            library=None,
            replant=lambda: _link_sentinels(sentinels),
        )


def test_symlink_swapped_at_open_is_not_truncated(tmp_path: Path):
    library = _compile_swap(tmp_path)
    with _bench_lock():
        sentinels = _plant_sentinels(tmp_path)
        _attacker_cannot_write(sentinels["mojo.log"])
        _prepare_attack_dir(0o0777)
        _assert_harness_interposes_bash(library, sentinels)
        _assert_two_private_runs(
            tmp_path / "homes",
            sentinels,
            pbrun=False,
            library=library,
            replant=_plant_regular_decoys,
        )


def test_symlink_swapped_at_open_is_not_truncated_when_pbrun_is_on_path(tmp_path: Path):
    library = _compile_swap(tmp_path)
    with _bench_lock():
        sentinels = _plant_sentinels(tmp_path)
        _attacker_cannot_write(sentinels["clara.time.txt"])
        _prepare_attack_dir(0o0777)
        _assert_harness_interposes_bash(library, sentinels)
        _assert_two_private_runs(
            tmp_path / "homes",
            sentinels,
            pbrun=True,
            library=library,
            replant=_plant_regular_decoys,
        )
