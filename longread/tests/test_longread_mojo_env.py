"""Mojo-default + WSL2 ROCm wiring for MojoLongReadAlign / MojoMotifProfile.

Kept free of pysam/h5py so it runs in the CI pytest subset (the end-to-end
longread tests skip at import time without those optional deps).
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

import longread_align as la
import motif_profile as mp


@pytest.fixture(autouse=True)
def _clean_device_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "METHYLGRAPHER_AMDGPU_ARCH",
        "METHYLGRAPHER_ALIGN_DEVICE",
        "METHYLGRAPHER_GIRAFFE_DEVICE",
        "MODULAR_DEBUG",
    ):
        monkeypatch.delenv(key, raising=False)


def _which(present: set[str]):
    def fake(name: str) -> Optional[str]:
        return f"/usr/bin/{name}" if name in present else None

    return fake


def test_longread_align_default_mapper_is_mojo(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(la, "align_reads_native", lambda **kw: seen.update(kw))
    assert la.main(["-fq", "r.fq", "-ref", "ref.fa", "-out_bam", "o.bam"]) == 0
    assert seen["mapper"] == "mojo"
    assert seen["device"] == "auto"


def test_motif_profile_default_engine_is_mojo(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(mp, "profile_sample_motifs", lambda **kw: seen.update(kw))
    assert mp.main(["-sample_dir", "s", "-ref", "ref.fa", "-sample_id", "TST-0000-0001"]) == 0
    assert seen["engine"] == "mojo"
    assert seen["device"] == "auto"


def test_mojo_target_accelerator_args(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("METHYLGRAPHER_AMDGPU_ARCH", "gfx1150")
    assert la._mojo_target_accelerator_args("amd") == ["--target-accelerator", "amdgpu:gfx1150"]
    assert la._mojo_target_accelerator_args("rocm") == ["--target-accelerator", "amdgpu:gfx1150"]
    assert la._mojo_target_accelerator_args("cpu") == []
    assert la._mojo_target_accelerator_args("nvidia") == []

    monkeypatch.setenv("METHYLGRAPHER_AMDGPU_ARCH", "amdgpu:gfx942")
    assert la._mojo_target_accelerator_args("hip") == ["--target-accelerator", "amdgpu:gfx942"]

    monkeypatch.delenv("METHYLGRAPHER_AMDGPU_ARCH")
    assert la._mojo_target_accelerator_args("amd") == []
    assert la._mojo_target_accelerator_args("apple") == ["--target-accelerator", "apple-m"]
    assert la._mojo_target_accelerator_args("opencl") == []
    assert la._mojo_target_accelerator_args("tpu", "tpu-v5e") == [
        "--target-accelerator",
        "tpu-v5e",
    ]


def test_longread_cli_accepts_target_accelerator(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(la, "align_reads_native", lambda **kw: seen.update(kw) or {})
    rc = la.main(
        [
            "-fq", "reads.fq",
            "-ref", "ref.fa",
            "-out_bam", "out.bam",
            "-device", "qualcomm",
            "-target_accelerator", "qualcomm:aic100",
        ]
    )
    assert rc == 0
    assert seen["device"] == "qualcomm"
    assert seen["target_accelerator"] == "qualcomm:aic100"

    seen_mp: Dict[str, Any] = {}
    monkeypatch.setattr(mp, "profile_sample_motifs", lambda **kw: seen_mp.update(kw) or {})
    rc_mp = mp.main(
        [
            "-sample_dir", "s",
            "-ref", "ref.fa",
            "-sample_id", "TST-0001",
            "-device", "opencl",
            "-target_accelerator", "opencl",
        ]
    )
    assert rc_mp == 0
    assert seen_mp["device"] == "opencl"
    assert seen_mp["target_accelerator"] == "opencl"


def test_should_use_wsl_rocm_sync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dxg = tmp_path / "dxg"
    dxg.write_text("", encoding="utf-8")
    missing = tmp_path / "missing_dxg"
    assert la._should_use_wsl_rocm_sync("amd", dxg) is True
    assert la._should_use_wsl_rocm_sync("hip", dxg) is True
    assert la._should_use_wsl_rocm_sync("nvidia", dxg) is False
    assert la._should_use_wsl_rocm_sync("cpu", dxg) is False
    assert la._should_use_wsl_rocm_sync("amd", missing) is False

    # auto on a WSL2 AMD host (no NVIDIA driver) resolves to AMD.
    monkeypatch.setattr(la.shutil, "which", _which(set()))
    assert la._should_use_wsl_rocm_sync("auto", dxg) is True
    assert la._should_use_wsl_rocm_sync("auto", missing) is False
    # WSL2 CUDA hosts also expose /dev/dxg; nvidia-smi keeps auto off AMD.
    monkeypatch.setattr(la.shutil, "which", _which({"nvidia-smi"}))
    assert la._should_use_wsl_rocm_sync("auto", dxg) is False
    # An explicit device env pin wins over probing.
    monkeypatch.setattr(la.shutil, "which", _which(set()))
    monkeypatch.setenv("METHYLGRAPHER_ALIGN_DEVICE", "cpu")
    assert la._should_use_wsl_rocm_sync("auto", dxg) is False


def test_mojo_engine_env_sets_device_sync_on_wsl_amd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dxg = tmp_path / "dxg"
    dxg.write_text("", encoding="utf-8")
    monkeypatch.setattr(la, "_WSL_DXG", dxg)
    assert la.mojo_engine_env("amd")["MODULAR_DEBUG"] == "device-sync-mode"
    assert "MODULAR_DEBUG" not in la.mojo_engine_env("cpu")

    monkeypatch.setenv("MODULAR_DEBUG", "ir-output")
    assert la.mojo_engine_env("amd")["MODULAR_DEBUG"] == "ir-output"


def test_mojo_engine_binary_passes_amdgpu_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[List[str]] = []

    def fake_run(cmd: List[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setenv("GOLIATH_ALIGN_MOJO_CACHE", str(tmp_path))
    monkeypatch.setenv("METHYLGRAPHER_AMDGPU_ARCH", "gfx1150")
    monkeypatch.setattr(la.shutil, "which", _which({"mojo"}))
    monkeypatch.setattr(la.subprocess, "run", fake_run)

    amd = la.mojo_engine_binary("longread_mapper", "amd")
    assert calls[-1][:4] == ["mojo", "build", "--target-accelerator", "amdgpu:gfx1150"]
    cpu = la.mojo_engine_binary("longread_mapper", "cpu")
    assert "--target-accelerator" not in calls[-1]
    assert amd != cpu  # cache key includes the accelerator target


def test_motif_engine_runs_mojo_with_wsl_rocm_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dxg = tmp_path / "dxg"
    dxg.write_text("", encoding="utf-8")
    monkeypatch.setattr(la, "_WSL_DXG", dxg)
    built: List[str] = []

    def fake_binary(entry: str, device: str = "auto") -> List[str]:
        built.append(device)
        return [entry]

    monkeypatch.setattr(la, "mojo_engine_binary", fake_binary)
    seen: Dict[str, Any] = {}

    def fake_run(cmd: List[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        seen["cmd"] = cmd
        seen["env"] = kw["env"]
        out = Path(cmd[cmd.index("-out") + 1])
        out.write_text("", encoding="utf-8")
        Path(cmd[cmd.index("-report") + 1]).write_text("engine_backend=mojo-rocm\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    eng = mp.MojoMotifEngine(
        ref_path=tmp_path / "ref.fa",
        contigs={"TST_CHR1": "ACGT"},
        calls_by_contig={},
        device="amd",
        meth_threshold=0.5,
        work_dir=tmp_path,
    )
    assert eng.run([]) == []
    assert built == ["amd"]
    assert seen["cmd"][0] == "motif_engine"
    assert seen["env"]["MODULAR_DEBUG"] == "device-sync-mode"
    assert eng.report["engine_backend"] == "mojo-rocm"
