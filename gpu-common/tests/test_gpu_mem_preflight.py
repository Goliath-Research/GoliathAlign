"""GPU HBM preflight helpers (no device required for pure logic tests)."""

from __future__ import annotations

import pytest

from engine import gpu_mem


def test_require_index_capacity_skips_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("METHYLGRAPHER_GPU_MEM_PREFLIGHT", "0")
    assert gpu_mem.require_index_capacity(37 << 30) == {"skipped": True}


def test_require_index_capacity_fails_closed_on_low_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("METHYLGRAPHER_GPU_MEM_PREFLIGHT", "1")
    monkeypatch.delenv("METHYLGRAPHER_GPU_HBM_FRACTION", raising=False)
    monkeypatch.setenv("METHYLGRAPHER_GPU_RESIDENT_OVERHEAD", "2.4")

    def fake_info(device: str = "nvidia") -> gpu_mem.GpuHbmInfo:
        # 10 GiB free / 96 GiB total — cannot hold 37 GiB science slabs
        return gpu_mem.GpuHbmInfo(10 << 30, 96 << 30, "nvidia-smi")

    monkeypatch.setattr(gpu_mem, "hbm_info", fake_info)
    with pytest.raises(RuntimeError, match="insufficient for Giraffe index slabs"):
        gpu_mem.require_index_capacity(37 << 30, device="nvidia")


def test_require_index_capacity_overhead_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("METHYLGRAPHER_GPU_MEM_PREFLIGHT", "1")
    monkeypatch.delenv("METHYLGRAPHER_GPU_HBM_FRACTION", raising=False)
    monkeypatch.setenv("METHYLGRAPHER_GPU_RESIDENT_OVERHEAD", "2.4")

    def fake_info(device: str = "nvidia") -> gpu_mem.GpuHbmInfo:
        # 50 GiB free: enough for 37 GiB science, not for 2.4× working set
        return gpu_mem.GpuHbmInfo(50 << 30, 96 << 30, "nvidia-smi")

    monkeypatch.setattr(gpu_mem, "hbm_info", fake_info)
    with pytest.raises(RuntimeError, match="DeviceContext working set"):
        gpu_mem.require_index_capacity(37 << 30, device="nvidia")


def test_require_index_capacity_fraction_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("METHYLGRAPHER_GPU_MEM_PREFLIGHT", "1")
    monkeypatch.delenv("METHYLGRAPHER_GPU_RESIDENT_OVERHEAD", raising=False)
    monkeypatch.setenv("METHYLGRAPHER_GPU_HBM_FRACTION", "0.90")

    def fake_info(device: str = "nvidia") -> gpu_mem.GpuHbmInfo:
        # 65 GiB free / 96 GiB total: below 90% budget (~86.4 GiB)
        return gpu_mem.GpuHbmInfo(65 << 30, 96 << 30, "nvidia-smi")

    monkeypatch.setattr(gpu_mem, "hbm_info", fake_info)
    with pytest.raises(RuntimeError, match="free-fraction budget"):
        gpu_mem.require_index_capacity(37 << 30, device="nvidia")


def test_require_index_capacity_fraction_ok(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("METHYLGRAPHER_GPU_MEM_PREFLIGHT", "1")
    monkeypatch.setenv("METHYLGRAPHER_GPU_HBM_FRACTION", "0.90")

    def fake_info(device: str = "nvidia") -> gpu_mem.GpuHbmInfo:
        return gpu_mem.GpuHbmInfo(95 << 30, 96 << 30, "nvidia-smi")

    monkeypatch.setattr(gpu_mem, "hbm_info", fake_info)
    out = gpu_mem.require_index_capacity(37 << 30, device="nvidia")
    assert out["budget_mode"] == "fraction"
    assert out["hbm_fraction"] == pytest.approx(0.90)
    assert out["need_bytes"] == int((96 << 30) * 0.90)


def test_require_index_capacity_ok(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("METHYLGRAPHER_GPU_MEM_PREFLIGHT", "1")
    monkeypatch.delenv("METHYLGRAPHER_GPU_HBM_FRACTION", raising=False)
    monkeypatch.setenv("METHYLGRAPHER_GPU_RESIDENT_OVERHEAD", "2.4")

    def fake_info(device: str = "nvidia") -> gpu_mem.GpuHbmInfo:
        return gpu_mem.GpuHbmInfo(95 << 30, 96 << 30, "nvidia-smi")

    monkeypatch.setattr(gpu_mem, "hbm_info", fake_info)
    out = gpu_mem.require_index_capacity(37 << 30, device="nvidia")
    assert out["skipped"] is False
    assert out["source"] == "nvidia-smi"
    assert out["free_bytes"] == 95 << 30
    assert out["budget_mode"] == "overhead"


def test_require_index_capacity_requires_budget_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("METHYLGRAPHER_GPU_MEM_PREFLIGHT", "1")
    monkeypatch.delenv("METHYLGRAPHER_GPU_HBM_FRACTION", raising=False)
    monkeypatch.delenv("METHYLGRAPHER_GPU_RESIDENT_OVERHEAD", raising=False)

    def fake_info(device: str = "nvidia") -> gpu_mem.GpuHbmInfo:
        return gpu_mem.GpuHbmInfo(95 << 30, 96 << 30, "nvidia-smi")

    monkeypatch.setattr(gpu_mem, "hbm_info", fake_info)
    with pytest.raises(RuntimeError, match="HBM_FRACTION"):
        gpu_mem.require_index_capacity(37 << 30, device="nvidia")


def test_wait_for_hbm_free_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_info(device: str = "nvidia") -> gpu_mem.GpuHbmInfo:
        return gpu_mem.GpuHbmInfo(95 << 30, 96 << 30, "nvidia-smi")

    monkeypatch.setattr(gpu_mem, "hbm_info", fake_info)
    out = gpu_mem.wait_for_hbm_free(90.0, device="nvidia", timeout_s=1.0, poll_s=0.1)
    assert out["free_gib"] > 90.0


def test_wait_for_hbm_free_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_info(device: str = "nvidia") -> gpu_mem.GpuHbmInfo:
        return gpu_mem.GpuHbmInfo(8 << 30, 96 << 30, "nvidia-smi")

    monkeypatch.setattr(gpu_mem, "hbm_info", fake_info)
    with pytest.raises(RuntimeError, match="did not reclaim"):
        gpu_mem.wait_for_hbm_free(90.0, device="nvidia", timeout_s=0.3, poll_s=0.1)


def test_parse_rocminfo_gpu_pool_bytes_ignores_cpu_and_group_pools() -> None:
    sample = (
        "Agent 1                  \n"
        "*******                  \n"
        "  Device Type:             CPU\n"
        "  Pool Info:               \n"
        "    Pool 1                   \n"
        "      Segment:                 GLOBAL; FLAGS: FINE GRAINED        \n"
        "      Size:                    99999999 (0x5f5e0ff) KB            \n"
        "Agent 2                  \n"
        "*******                  \n"
        "  Name:                    gfx1150\n"
        "  Device Type:             GPU\n"
        "  Pool Info:               \n"
        "    Pool 1                   \n"
        "      Segment:                 GLOBAL; FLAGS: COARSE GRAINED      \n"
        "      Size:                    49772892 (0x2f7795c) KB            \n"
        "    Pool 2                   \n"
        "      Segment:                 GROUP                              \n"
        "      Size:                    64 (0x40) KB                       \n"
    )
    assert gpu_mem._parse_rocminfo_gpu_pool_bytes(sample) == 49772892 * 1024


def test_hbm_info_rocm_falls_back_to_rocminfo(monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil
    import subprocess
    from types import SimpleNamespace

    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: f"/opt/rocm/bin/{name}" if name in {"rocm-smi", "rocminfo"} else None,
    )

    def fake_run(cmd, **_kwargs):
        if cmd[0] == "rocm-smi":
            return SimpleNamespace(
                returncode=0,
                stdout="GPU: 0\n    VRAM:\n        SIZE: 1877 MB\n",
                stderr="ERROR:root:Driver not initialized (amdgpu not found in modules)\n",
            )
        assert cmd[0] == "rocminfo"
        return SimpleNamespace(
            returncode=0,
            stdout=(
                "Agent 2\n"
                "  Device Type:             GPU\n"
                "    Pool 1\n"
                "      Segment:                 GLOBAL; FLAGS: COARSE GRAINED\n"
                "      Size:                    49772892 (0x2f7795c) KB\n"
            ),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    info = gpu_mem.hbm_info_rocm()
    assert info == gpu_mem.GpuHbmInfo(49772892 * 1024, 49772892 * 1024, "rocminfo")


def test_require_index_capacity_skips_for_max_plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("METHYLGRAPHER_GPU_MEM_PREFLIGHT", "1")
    for dev in ("opencl", "qualcomm", "tpu", "trainium", "broadcom"):
        out = gpu_mem.require_index_capacity(37 << 30, device=dev)
        assert out["skipped"] is True
        assert out["reason"] == "no_vendor_smi_for_plugin"
        assert out["device"] == dev


def test_hbm_info_apple_sysctl(monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil
    import subprocess
    from types import SimpleNamespace

    monkeypatch.setattr(gpu_mem.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/sbin/sysctl" if name == "sysctl" else None)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: SimpleNamespace(returncode=0, stdout=str(64 << 30) + "\n", stderr=""),
    )
    info = gpu_mem.hbm_info("apple")
    assert info == gpu_mem.GpuHbmInfo(64 << 30, 64 << 30, "sysctl")

