"""Unit + integration tests for MojoFq2bamMeth / linear WGBS Align."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from engine.fq2bam_meth import (
    convert_fasta_c2t,
    convert_fastq,
    resolve_linear_engine,
    resolve_linear_mapper,
    run_mojo_fq2bam_meth,
    write_parabricks_shaped_metrics,
    write_picard_deduplicate_metrics,
    _parse_flagstat,
    _parse_samtools_stats,
)

FIX = Path(__file__).resolve().parent / "data" / "fq2bam_fixture"


def test_convert_fasta_c2t(tmp_path: Path):
    src = tmp_path / "in.fa"
    dst = tmp_path / "out.fa"
    src.write_text(">chr1\nACGTCacgt\n")
    convert_fasta_c2t(src, dst)
    body = dst.read_text().splitlines()[1]
    assert body == "ATGTTaTgt"  # only C/c → T; other case preserved


def test_convert_fastq_modes(tmp_path: Path):
    src = tmp_path / "r.fq"
    src.write_text("@r\nACGT\n+\nIIII\n")
    c2t = tmp_path / "c2t.fq"
    g2a = tmp_path / "g2a.fq"
    convert_fastq(src, c2t, "C2T")
    convert_fastq(src, g2a, "G2A")
    assert c2t.read_text().splitlines()[1] == "ATGT"
    assert g2a.read_text().splitlines()[1] == "ACAT"


def test_resolve_linear_mapper_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("METHYLGRAPHER_LINEAR_MAPPER", raising=False)
    assert resolve_linear_mapper("auto") == "mojo"
    monkeypatch.setenv("METHYLGRAPHER_LINEAR_MAPPER", "bwa")
    assert resolve_linear_mapper("cpu") == "bwa"


def test_estimate_fastq_reads(tmp_path: Path):
    from engine.fq2bam_meth import estimate_bam_records, estimate_fastq_reads

    fq = tmp_path / "r.fq"
    rec = "@r1\n" + ("A" * 150) + "\n+\n" + ("I" * 150) + "\n"
    fq.write_text(rec * 10)
    # Size heuristic, not an exact parser — just in the right decade.
    n = estimate_fastq_reads(fq)
    assert 1 <= n <= 40
    assert estimate_bam_records(fq, "") == n
    assert estimate_fastq_reads(tmp_path / "missing.fq") == 0


def test_resolve_linear_engine_default_is_fm(monkeypatch: pytest.MonkeyPatch):
    from engine.fq2bam_meth import choose_fm_sort_tile

    monkeypatch.delenv("METHYLGRAPHER_LINEAR_ENGINE", raising=False)
    assert resolve_linear_engine() == "fm"
    monkeypatch.setenv("METHYLGRAPHER_LINEAR_ENGINE", "default")
    assert resolve_linear_engine() == "fm"
    monkeypatch.setenv("METHYLGRAPHER_LINEAR_ENGINE", "science")
    assert resolve_linear_engine() == "parity"
    monkeypatch.setenv("METHYLGRAPHER_LINEAR_ENGINE", "parity")
    assert resolve_linear_engine() == "parity"
    monkeypatch.setenv("METHYLGRAPHER_LINEAR_ENGINE", "speed")
    assert resolve_linear_engine() == "speed"
    monkeypatch.setenv("METHYLGRAPHER_LINEAR_ENGINE", "fast")
    assert resolve_linear_engine() == "speed"
    monkeypatch.setenv("METHYLGRAPHER_LINEAR_ENGINE", "fm")
    assert resolve_linear_engine() == "fm"
    monkeypatch.setenv("METHYLGRAPHER_LINEAR_ENGINE", "bwa-mem")
    assert resolve_linear_engine() == "fm"
    monkeypatch.setenv("METHYLGRAPHER_LINEAR_ENGINE", "vote")
    with pytest.raises(RuntimeError, match="fm.*parity.*speed"):
        resolve_linear_engine()

    monkeypatch.delenv("METHYLGRAPHER_FM_SORT_TILE", raising=False)
    host = 256 << 30
    # Dedicated 96 GiB + Parabricks-scale n → one-shot (no --low-memory analog).
    assert (
        choose_fm_sort_tile(
            batch_records=32768,
            total_bytes=96 << 30,
            estimated_records=53_000_000,
            host_bytes=host,
        )
        == 0
    )
    # 30× (~800M) uncompressed BAM does not fit in 96 GiB → auto tiles.
    tile_30x = choose_fm_sort_tile(
        batch_records=131072,
        total_bytes=96 << 30,
        estimated_records=800_000_000,
        host_bytes=host,
    )
    assert 131072 <= tile_30x < 800_000_000
    # Small GPU: Clara --low-memory analog, even for 53M.
    tile_small = choose_fm_sort_tile(
        batch_records=32768,
        total_bytes=16 << 30,
        estimated_records=53_000_000,
        host_bytes=host,
    )
    assert tile_small > 0
    assert choose_fm_sort_tile(batch_records=32768, explicit="0") == 0
    assert choose_fm_sort_tile(batch_records=131072, explicit="65536") == 131072
    # No n estimate: recommended HBM → one-shot; tiny card → tiles.
    assert (
        choose_fm_sort_tile(
            batch_records=32768, total_bytes=96 << 30, host_bytes=host
        )
        == 0
    )
    assert (
        choose_fm_sort_tile(
            batch_records=32768, total_bytes=16 << 30, host_bytes=host
        )
        > 0
    )


def test_picard_deduplicate_metrics_format(tmp_path: Path):
    out = tmp_path / "s.deduplicate_metrics.txt"
    write_picard_deduplicate_metrics(
        sample_id="s",
        out_path=out,
        flagstat={
            "total": 1000,
            "mapped": 900,
            "paired": 1000,
            "duplicates": 200,
        },
    )
    text = out.read_text()
    assert "## METRICS CLASS\tpicard.sam.DuplicationMetrics" in text
    body = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    assert len(body) == 2
    assert body[0].startswith("LIBRARY\t")
    cols = body[1].split("\t")
    assert cols[0] == "s"
    assert cols[2] == "500"  # READ_PAIRS_EXAMINED
    assert cols[6] == "100"  # READ_PAIR_DUPLICATES
    assert float(cols[8]) == 0.2


def test_metrics_marks_placeholders(tmp_path: Path):
    out = tmp_path / "m.json"
    write_parabricks_shaped_metrics(
        sample_id="s",
        out_json=out,
        flagstat={"total": 10, "mapped": 8},
        stats={"insert_size_average": 150.0, "average_quality": 37.0},
        mapper="mojo",
        device="cpu",
    )
    payload = json.loads(out.read_text())
    assert payload["metrics_source"] == "samtools+placeholders"
    assert "placeholder_fields" in payload
    assert payload["insert_size_metrics"]["median_insert_size"] == 150.0
    assert payload["alignment_summary"]["mapped_rate"] == 0.8


def test_parse_flagstat_and_stats():
    fs = _parse_flagstat(
        "100 + 0 in total\n80 + 0 mapped (80.00%)\n100 + 0 paired in sequencing\n"
    )
    assert fs["total"] == 100
    assert fs["mapped"] == 80
    st = _parse_samtools_stats(
        "SN\tinsert size average:\t180.5\nSN\taverage quality:\t36.2\n"
    )
    assert st["insert_size_average"] == 180.5
    assert st["average_quality"] == 36.2


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools required")
def test_end_to_end_mojo_mapper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("METHYLGRAPHER_LINEAR_MAPPER", "mojo")
    monkeypatch.setenv("METHYLGRAPHER_LINEAR_ENGINE", "parity")
    out_bam = tmp_path / "out.bam"
    qc = tmp_path / "qc"
    result = run_mojo_fq2bam_meth(
        fq1=FIX / "R1.fastq",
        fq2=FIX / "R2.fastq",
        reference_fasta=FIX / "ref.fa",
        out_bam=out_bam,
        out_qc_dir=qc,
        sample_id="toy",
        threads=2,
        device="cpu",
        work_dir=tmp_path / "work",
        k=8,
    )
    assert out_bam.is_file()
    assert Path(str(out_bam) + ".bai").is_file() or Path(str(out_bam) + ".csi").is_file()
    metrics = json.loads((qc / "toy.json").read_text())
    assert metrics["engine"] == "mojo_fq2bam_meth"
    assert metrics["mapper"] in {"mojo", "bwa_fallback"}
    assert metrics["alignment_summary"]["mapped_reads"] >= 1
    assert (qc / "toy.deduplicate_metrics.txt").is_file()
    assert result["bamPath"] == str(out_bam)


@pytest.mark.skipif(
    shutil.which("samtools") is None or shutil.which("bwa") is None,
    reason="bwa+samtools required",
)
def test_end_to_end_bwa_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("METHYLGRAPHER_LINEAR_MAPPER", "bwa")
    out_bam = tmp_path / "out.bam"
    qc = tmp_path / "qc"
    result = run_mojo_fq2bam_meth(
        fq1=FIX / "R1.fastq",
        fq2=FIX / "R2.fastq",
        reference_fasta=FIX / "ref.fa",
        out_bam=out_bam,
        out_qc_dir=qc,
        sample_id="toy",
        threads=2,
        device="cpu",
        work_dir=tmp_path / "work",
        k=8,
    )
    assert out_bam.is_file()
    assert result["mapper"] == "bwa"


def test_ensure_dense_pack_builds_under_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from mojo_linear_pack import ensure_dense_pack, pack_is_complete

    monkeypatch.delenv("METHYLGRAPHER_LINEAR_CACHE_BUILD", raising=False)
    c2t = tmp_path / "ref.C2T.fa"
    convert_fasta_c2t(FIX / "ref.fa", c2t)
    cache = tmp_path / "ref.fa.mojo_linear_k8"
    logs: list[str] = []
    out = ensure_dense_pack(c2t_fasta=c2t, cache_dir=cache, k=8, log=logs.append)
    assert out == cache
    assert pack_is_complete(cache)
    assert (cache / "ref.fa").exists()
    assert Path(str(cache) + ".lock").is_file()
    # Second call is a no-op (already complete).
    n_before = len(logs)
    ensure_dense_pack(c2t_fasta=c2t, cache_dir=cache, k=8, log=logs.append)
    assert len(logs) == n_before  # no lock/build messages


def test_ensure_dense_pack_respects_build_disable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from mojo_linear_pack import ensure_dense_pack

    monkeypatch.setenv("METHYLGRAPHER_LINEAR_CACHE_BUILD", "0")
    c2t = tmp_path / "ref.C2T.fa"
    convert_fasta_c2t(FIX / "ref.fa", c2t)
    cache = tmp_path / "missing.mojo_linear_k8"
    with pytest.raises(RuntimeError, match="missing"):
        ensure_dense_pack(c2t_fasta=c2t, cache_dir=cache, k=8)


def test_mojo_target_accelerator_args(monkeypatch: pytest.MonkeyPatch):
    from engine.fq2bam_meth import _mojo_target_accelerator_args

    monkeypatch.setenv("METHYLGRAPHER_AMDGPU_ARCH", "gfx1150")
    assert _mojo_target_accelerator_args("amd") == ["--target-accelerator", "amdgpu:gfx1150"]
    assert _mojo_target_accelerator_args("cpu") == []
    monkeypatch.setattr("engine.fq2bam_meth._detect_nvidia_compute_cap", lambda: "")
    assert _mojo_target_accelerator_args("nvidia") == []
    monkeypatch.setattr("engine.fq2bam_meth._detect_nvidia_compute_cap", lambda: "80")
    assert _mojo_target_accelerator_args("nvidia") == [
        "--target-accelerator",
        "nvidia:sm_80",
    ]
    # auto must not pin NVIDIA; Mojo select_device(auto) may open another backend.
    assert _mojo_target_accelerator_args("auto") == []
    assert _mojo_target_accelerator_args("") == []

    monkeypatch.setenv("METHYLGRAPHER_AMDGPU_ARCH", "amdgpu:gfx942")
    assert _mojo_target_accelerator_args("hip") == ["--target-accelerator", "amdgpu:gfx942"]

    monkeypatch.delenv("METHYLGRAPHER_AMDGPU_ARCH", raising=False)
    monkeypatch.setattr("engine.fq2bam_meth._detect_amdgpu_arch", lambda: "")
    assert _mojo_target_accelerator_args("amd") == []
    monkeypatch.setattr("engine.fq2bam_meth._detect_amdgpu_arch", lambda: "gfx1150")
    assert _mojo_target_accelerator_args("amd") == ["--target-accelerator", "amdgpu:gfx1150"]
    assert _mojo_target_accelerator_args("apple") == ["--target-accelerator", "apple-m"]
    assert _mojo_target_accelerator_args("opencl") == []
    assert _mojo_target_accelerator_args("qualcomm", "qualcomm:aic100") == [
        "--target-accelerator",
        "qualcomm:aic100",
    ]


def test_detect_nvidia_compute_cap_respects_cuda_visible_devices(
    monkeypatch: pytest.MonkeyPatch,
):
    from engine.fq2bam_meth import _detect_nvidia_compute_cap

    rows = [
        ("0", "GPU-aaa", "9.0"),
        ("1", "GPU-bbb", "8.0"),
        ("2", "GPU-ccc", "7.5"),
    ]
    monkeypatch.setattr("engine.fq2bam_meth._nvidia_smi_compute_cap_rows", lambda: rows)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert _detect_nvidia_compute_cap() == "90"

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert _detect_nvidia_compute_cap() == "80"

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    assert _detect_nvidia_compute_cap() == "75"

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bbb")
    assert _detect_nvidia_compute_cap() == "80"

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "9")
    assert _detect_nvidia_compute_cap() == ""

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-GPU-abc/0/0")
    monkeypatch.setattr(
        "engine.fq2bam_meth._nvidia_smi_compute_cap_for_id", lambda _id: "80"
    )
    assert _detect_nvidia_compute_cap() == "80"

    # When -i fails, match parent UUID embedded in legacy MIG-GPU-.../gi/ci.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-GPU-bbb/0/0")
    monkeypatch.setattr(
        "engine.fq2bam_meth._nvidia_smi_compute_cap_for_id", lambda _id: ""
    )
    assert _detect_nvidia_compute_cap() == "80"

    # Modern MIG UUID with no embedded parent: fall back to first listed GPU.
    monkeypatch.setenv(
        "CUDA_VISIBLE_DEVICES", "MIG-c6d22c44-ee50-5f38-89f5-723ae6d75663"
    )
    assert _detect_nvidia_compute_cap() == "90"


def test_should_use_wsl_rocm_sync(tmp_path: Path):
    from engine.fq2bam_meth import _should_use_wsl_rocm_sync

    dxg = tmp_path / "dxg"
    dxg.write_text("", encoding="utf-8")
    assert _should_use_wsl_rocm_sync("amd", dxg) is True
    assert _should_use_wsl_rocm_sync("hip", dxg) is True
    assert _should_use_wsl_rocm_sync("nvidia", dxg) is False
    assert _should_use_wsl_rocm_sync("cpu", dxg) is False
    assert _should_use_wsl_rocm_sync("amd", tmp_path / "missing_dxg") is False


def test_run_mojo_linear_map_forwards_library_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from engine import fq2bam_meth as mod

    seen_envs: list[dict[str, str]] = []

    class _FakeProc:
        stdout = iter([])

        def wait(self) -> int:
            return 0

    def _fake_popen(cmd, **kwargs):
        seen_envs.append(dict(kwargs.get("env") or {}))
        return _FakeProc()

    ref = tmp_path / "ref.c2t.fa"
    fq1 = tmp_path / "r1.fq.gz"
    fq2 = tmp_path / "r2.fq.gz"
    out_bam = tmp_path / "out.bam"
    cache = tmp_path / "cache"
    cache.mkdir()
    for p in (ref, fq1, fq2):
        p.write_bytes(b"")

    monkeypatch.setattr(mod, "popen_utf8", _fake_popen)
    monkeypatch.setattr(mod, "_resolve_linear_mapper_bin", lambda *a, **kw: Path("/bin/true"))
    monkeypatch.setattr(mod, "resolve_linear_engine", lambda: "fm")
    monkeypatch.delenv("METHYLGRAPHER_LIBRARY_PROTOCOL", raising=False)

    for proto in ("wgbs", "emseq"):
        mod.run_mojo_linear_map(
            c2t_ref=ref,
            c2t_r1=fq1,
            g2a_r2=fq2,
            out_sam=tmp_path / "out.sam",
            out_bam=out_bam,
            device="amd",
            k=15,
            cache_dir=cache,
            log=tmp_path / f"{proto}.log",
            use_aot=True,
            library_protocol=proto,
        )
    assert seen_envs[0]["METHYLGRAPHER_LIBRARY_PROTOCOL"] == "wgbs"
    assert seen_envs[1]["METHYLGRAPHER_LIBRARY_PROTOCOL"] == "emseq"

    mod.run_mojo_linear_map(
        c2t_ref=ref,
        c2t_r1=fq1,
        g2a_r2=fq2,
        out_sam=tmp_path / "out.sam",
        out_bam=out_bam,
        device="amd",
        k=15,
        cache_dir=cache,
        log=tmp_path / "none.log",
        use_aot=True,
        library_protocol=None,
    )
    assert "METHYLGRAPHER_LIBRARY_PROTOCOL" not in seen_envs[2]


