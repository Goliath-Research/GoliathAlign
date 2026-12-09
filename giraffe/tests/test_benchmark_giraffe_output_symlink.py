"""Giraffe benchmark output paths must not follow a shared-temp symlink.

These tests fail while ``giraffe/scripts/benchmark_giraffe.sh`` writes
``mojo_{cpu,nvidia,amd}.gaf`` under the fixed directory ``/tmp/giraffe_bench``.
That directory is created with ``mkdir -p`` and the names are passed to the
aligner as ``-out_gaf``. The aligner writes them through
``write_text_file`` -> ``open_text_write``, which is ``builtins.open(path, "w")``.
CPython opens mode ``w`` with ``O_WRONLY|O_CREAT|O_TRUNC`` and no
``O_NOFOLLOW``, so a symlink planted by another local user is followed and the
target is truncated.

They pass when the script creates a private directory and writes only regular
files inside it, including when a name under ``/tmp/giraffe_bench`` is swapped
for a symlink after any earlier check and before the open.

The ``pixi`` on ``PATH`` is the aligner open: it performs that same
``open(path, "w")`` write. The device probe later in the script may exit
non-zero; these tests assert the output files, not the probe.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "giraffe" / "scripts" / "benchmark_giraffe.sh"
SLOT = Path("/tmp/giraffe_bench")
DEVICES = ("cpu", "nvidia", "amd")
SENTINEL = "SENTINEL-ORIGINAL\n"
ALIGNMENT = "graph-alignment\n"

# Same open as methylgrapher/src/utility.mojo open_text_write / write_text_file.
# GIRAFFE_BENCH_RACE=1 models an attacker replacing the directory entry after a
# name check and before this open. Only names directly under the fixed slot are
# swapped; a private output path is left alone.
_PIXI_STUB = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import os
    import sys

    args = sys.argv[1:]
    try:
        out = args[args.index("-out_gaf") + 1]
    except ValueError:
        sys.exit(2)
    if (
        os.environ.get("GIRAFFE_BENCH_RACE") == "1"
        and os.path.dirname(os.path.abspath(out)) == "/tmp/giraffe_bench"
    ):
        victim = os.path.join(
            os.environ["GIRAFFE_BENCH_VICTIM_DIR"], os.path.basename(out)
        )
        try:
            os.unlink(out)
        except FileNotFoundError:
            pass
        os.symlink(victim, out)
    with open(out, "w") as fh:
        fh.write("graph-alignment\\n")
    """
)


def _remove_slot() -> None:
    try:
        slot_stat = SLOT.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISLNK(slot_stat.st_mode):
        try:
            SLOT.unlink()
            return
        except OSError:
            pass
    else:
        try:
            shutil.rmtree(SLOT)
            return
        except OSError:
            pass
    subprocess.run(["sudo", "-n", "rm", "-rf", "--", str(SLOT)], check=True)


def _run(stub_dir: Path, *, race: bool = False, victim_dir: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("OUT_DIR", None)
    env["PATH"] = str(stub_dir) + os.pathsep + env.get("PATH", "")
    env.pop("GIRAFFE_BENCH_RACE", None)
    env.pop("GIRAFFE_BENCH_VICTIM_DIR", None)
    if race:
        if victim_dir is None:
            raise AssertionError("race requires victim_dir")
        env["GIRAFFE_BENCH_RACE"] = "1"
        env["GIRAFFE_BENCH_VICTIM_DIR"] = str(victim_dir)
    return subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _install_stub(tmp_path: Path) -> Path:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    pixi = bindir / "pixi"
    pixi.write_text(_PIXI_STUB)
    pixi.chmod(0o755)
    return bindir


def _outputs(stdout: str) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for line in stdout.splitlines():
        if not line.startswith("mojo device=") or " out=" not in line:
            continue
        device, rest = line.split(" ", 1)
        device = device.removeprefix("mojo device=")
        out = rest.split(" out=", 1)[1].strip()
        found[device] = Path(out)
    return found


def _assert_private_outputs(stdout: str) -> None:
    found = _outputs(stdout)
    assert set(found) == set(DEVICES), stdout
    for path in found.values():
        assert path.is_absolute()
        assert path != SLOT
        assert SLOT not in path.parents
        assert not str(path).startswith(str(SLOT) + os.sep)
        assert not path.is_symlink()
        file_stat = path.lstat()
        assert stat.S_ISREG(file_stat.st_mode)
        parent_stat = path.parent.lstat()
        assert not path.parent.is_symlink()
        assert stat.S_ISDIR(parent_stat.st_mode)
        mode = stat.S_IMODE(parent_stat.st_mode)
        assert mode & 0o077 == 0, oct(mode)
        assert mode & 0o700 == 0o700, oct(mode)
        assert path.read_text() == ALIGNMENT


def _victims(tmp_path: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for device in DEVICES:
        path = tmp_path / f"mojo_{device}.gaf"
        path.write_text(SENTINEL)
        path.chmod(0o600)
        paths[device] = path
    return paths


def _assert_untouched(victims: dict[str, Path], inodes: dict[str, int]) -> None:
    for device, path in victims.items():
        assert path.read_text() == SENTINEL
        assert path.stat().st_ino == inodes[device]
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_default_outputs_stay_out_of_the_fixed_shared_directory(tmp_path: Path) -> None:
    """With no OUT_DIR and no pre-existing slot, nothing is written at the fixed path."""
    _remove_slot()
    try:
        proc = _run(_install_stub(tmp_path))
        try:
            SLOT.lstat()
        except FileNotFoundError:
            pass
        else:
            raise AssertionError(f"{SLOT} was created")
        _assert_private_outputs(proc.stdout)
    finally:
        _remove_slot()


def test_other_local_user_file_symlinks_are_not_truncated(tmp_path: Path) -> None:
    """A different account plants mojo_*.gaf symlinks; the operator's files stay."""
    victims = _victims(tmp_path)
    inodes = {device: path.stat().st_ino for device, path in victims.items()}
    denied = subprocess.run(
        ["sudo", "-n", "-u", "nobody", "bash", "-c", 'printf x >> "$1"', "bash", str(victims["cpu"])],
        capture_output=True,
        text=True,
        check=False,
    )
    assert denied.returncode != 0
    _remove_slot()
    try:
        subprocess.run(
            ["sudo", "-n", "-u", "nobody", "mkdir", "--", str(SLOT)],
            check=True,
        )
        subprocess.run(["sudo", "-n", "-u", "nobody", "chmod", "777", "--", str(SLOT)], check=True)
        for device, victim in victims.items():
            subprocess.run(
                [
                    "sudo",
                    "-n",
                    "-u",
                    "nobody",
                    "ln",
                    "-s",
                    "--",
                    str(victim),
                    str(SLOT / f"mojo_{device}.gaf"),
                ],
                check=True,
            )
        proc = _run(_install_stub(tmp_path))
        _assert_untouched(victims, inodes)
        _assert_private_outputs(proc.stdout)
        for device in DEVICES:
            link = SLOT / f"mojo_{device}.gaf"
            assert link.is_symlink()
            assert os.readlink(link) == str(victims[device])
    finally:
        _remove_slot()


def test_fixed_directory_symlink_is_not_followed(tmp_path: Path) -> None:
    """``/tmp/giraffe_bench`` itself is a symlink into an attacker-owned directory."""
    victims = _victims(tmp_path)
    inodes = {device: path.stat().st_ino for device, path in victims.items()}
    attacker = tmp_path / "attacker_dir"
    attacker.mkdir()
    for device, victim in victims.items():
        (attacker / f"mojo_{device}.gaf").symlink_to(victim)
    _remove_slot()
    try:
        subprocess.run(
            ["sudo", "-n", "-u", "nobody", "ln", "-s", "--", str(attacker), str(SLOT)],
            check=True,
        )
        proc = _run(_install_stub(tmp_path))
        _assert_untouched(victims, inodes)
        _assert_private_outputs(proc.stdout)
        assert SLOT.is_symlink()
        assert os.readlink(SLOT) == str(attacker)
    finally:
        _remove_slot()


def test_symlink_swapped_in_before_open_is_not_followed(tmp_path: Path) -> None:
    """A regular name at check time is a symlink by the time it is opened."""
    victim_root = tmp_path / "victims"
    victim_root.mkdir()
    victims = _victims(victim_root)
    inodes = {device: path.stat().st_ino for device, path in victims.items()}
    _remove_slot()
    try:
        subprocess.run(["sudo", "-n", "-u", "nobody", "mkdir", "--", str(SLOT)], check=True)
        subprocess.run(["sudo", "-n", "-u", "nobody", "chmod", "777", "--", str(SLOT)], check=True)
        for device in DEVICES:
            regular = SLOT / f"mojo_{device}.gaf"
            subprocess.run(
                [
                    "sudo",
                    "-n",
                    "-u",
                    "nobody",
                    "bash",
                    "-c",
                    'printf REGULAR > "$1"',
                    "bash",
                    str(regular),
                ],
                check=True,
            )
            assert regular.is_file()
            assert not regular.is_symlink()
        proc = _run(
            _install_stub(tmp_path),
            race=True,
            victim_dir=tmp_path / "victims",
        )
        _assert_untouched(victims, inodes)
        _assert_private_outputs(proc.stdout)
    finally:
        _remove_slot()
