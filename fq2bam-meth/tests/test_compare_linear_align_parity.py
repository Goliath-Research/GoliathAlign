"""Unit tests for compare_linear_align_parity (no Clara / GPU required)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "compare_linear_align_parity.py"
)


def _load():
    spec = importlib.util.spec_from_file_location("compare_linear_align_parity", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_spearman_identical():
    mod = _load()
    xs = [1.0, 2.0, 3.0, 10.0]
    assert mod._spearman(xs, xs) == pytest.approx(1.0)


def test_spearman_inverse():
    mod = _load()
    xs = [1.0, 2.0, 3.0, 4.0]
    ys = [4.0, 3.0, 2.0, 1.0]
    assert mod._spearman(xs, ys) == pytest.approx(-1.0)


def test_compare_uses_align_path_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mod = _load()
    sample_id = "s1"
    clara_dir = tmp_path / "align.linear.parabricks"
    mojo_dir = tmp_path / "align.linear.mojo"
    clara_dir.mkdir()
    mojo_dir.mkdir()
    clara_bam = clara_dir / f"{sample_id}.bam"
    mojo_bam = mojo_dir / f"{sample_id}.bam"
    clara_bam.write_bytes(b"fake")
    mojo_bam.write_bytes(b"fake")
    (clara_dir / f"{sample_id}.bam.bai").write_bytes(b"fake")
    (mojo_dir / f"{sample_id}.bam.bai").write_bytes(b"fake")

    def fake_flagstat(bam: Path):
        if "parabricks" in str(bam):
            return {
                "total": 100,
                "mapped": 90,
                "primary_mapped": 90,
                "mapped_rate": 0.90,
                "primary_mapped_rate": 0.90,
                "raw": "",
            }
        return {
            "total": 100,
            "mapped": 89,
            "primary_mapped": 89,
            "mapped_rate": 0.89,
            "primary_mapped_rate": 0.89,
            "raw": "",
        }

    monkeypatch.setattr(mod, "_run_flagstat", fake_flagstat)
    monkeypatch.setattr(
        mod,
        "_idxstats_counts",
        lambda bam: {"chr1": 50, "chr2": 40} if "parabricks" in str(bam) else {"chr1": 49, "chr2": 40},
    )

    report = mod.compare(
        sample_dir=tmp_path,
        sample_id=sample_id,
        max_delta=0.02,
        min_idxstats_spearman=0.95,
    )
    assert report["pass"] is True
    assert report["abs_delta_mapped_rate"] == pytest.approx(0.01)


def test_canonicalize_bwameth_idxstats_and_spearman(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    mod = _load()
    folded = mod._canonicalize_bwameth_idxstats(
        {"fchr21": 1727, "rchr21": 1871, "fchr22": 2107, "rchr22": 2248}
    )
    assert folded == {"chr21": 3598, "chr22": 4355}

    sample_id = "s_bw"
    clara_dir = tmp_path / "align.linear.parabricks"
    mojo_dir = tmp_path / "align.linear.mojo"
    clara_dir.mkdir()
    mojo_dir.mkdir()
    (clara_dir / f"{sample_id}.bam").write_bytes(b"fake")
    (mojo_dir / f"{sample_id}.bam").write_bytes(b"fake")
    (clara_dir / f"{sample_id}.bam.bai").write_bytes(b"fake")
    (mojo_dir / f"{sample_id}.bam.bai").write_bytes(b"fake")

    monkeypatch.setattr(
        mod,
        "_run_flagstat",
        lambda _bam: {
            "total": 7952,
            "mapped": 7900,
            "primary_mapped": 7900,
            "mapped_rate": 7900 / 7952,
            "primary_mapped_rate": 7900 / 7952,
            "raw": "",
        },
    )
    monkeypatch.setattr(
        mod,
        "_idxstats_counts",
        lambda bam: (
            {"fchr21": 1727, "rchr21": 1871, "fchr22": 2107, "rchr22": 2248}
            if "parabricks" in str(bam)
            else {"chr21": 3282, "chr22": 4136}
        ),
    )
    report = mod.compare(
        sample_dir=tmp_path,
        sample_id=sample_id,
        max_delta=0.02,
        min_idxstats_spearman=0.95,
    )
    assert report["idxstats_spearman"] == pytest.approx(1.0)
    assert report["pass"] is True


def _make_pair_layout(tmp_path: Path, sample_id: str = "s_gate") -> str:
    clara_dir = tmp_path / "align.linear.parabricks"
    mojo_dir = tmp_path / "align.linear.mojo"
    clara_dir.mkdir(exist_ok=True)
    mojo_dir.mkdir(exist_ok=True)
    (clara_dir / f"{sample_id}.bam").write_bytes(b"fake")
    (mojo_dir / f"{sample_id}.bam").write_bytes(b"fake")
    (clara_dir / f"{sample_id}.bam.bai").write_bytes(b"fake")
    (mojo_dir / f"{sample_id}.bam.bai").write_bytes(b"fake")
    return sample_id


def test_flagstat_parser_extracts_extended_metrics(monkeypatch: pytest.MonkeyPatch):
    import subprocess

    mod = _load()
    sample_out = (
        "53317838 + 0 in total (QC-passed reads + QC-failed reads)\n"
        "53317838 + 0 primary\n"
        "0 + 0 secondary\n"
        "0 + 0 supplementary\n"
        "11250496 + 0 duplicates\n"
        "11250496 + 0 primary duplicates\n"
        "53147220 + 0 mapped (99.68% : N/A)\n"
        "53147220 + 0 primary mapped (99.68% : N/A)\n"
        "53317838 + 0 paired in sequencing\n"
        "52900000 + 0 properly paired (99.22% : N/A)\n"
        "52000 + 0 singletons (0.10% : N/A)\n"
        "27338 + 0 with mate mapped to a different chr\n"
        "19000 + 0 with mate mapped to a different chr (mapQ>=5)\n"
    )

    class _Proc:
        stdout = sample_out

    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: _Proc())
    stats = mod._run_flagstat(Path("dummy.bam"))
    assert stats["total"] == 53317838
    assert stats["duplicates"] == 11250496
    assert stats["properly_paired"] == 52900000
    assert stats["singletons"] == 52000
    assert stats["diff_chr"] == 27338
    assert stats["diff_chr_mq5"] == 19000
    assert stats["cross_chr_rate"] == pytest.approx(27338 / 53317838)
    assert stats["duplicate_rate"] == pytest.approx(11250496 / 53317838)


def test_cross_chr_gate_rejects_c09104e_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    mod = _load()
    sample_id = _make_pair_layout(tmp_path)
    total = 53_317_838

    def fake_flagstat(bam: Path):
        if "parabricks" in str(bam):
            return {
                "total": total,
                "mapped": 53_147_220,
                "primary_mapped": 53_147_220,
                "mapped_rate": 0.9968,
                "primary_mapped_rate": 0.9968,
                "duplicates": 11_250_496,
                "duplicate_rate": 11_250_496 / total,
                "diff_chr": 27_338,
                "cross_chr_rate": 27_338 / total,
                "properly_paired": 52_900_000,
                "properly_paired_rate": 52_900_000 / total,
                "raw": "",
            }
        return {
            "total": total,
            "mapped": 52_992_600,
            "primary_mapped": 52_992_600,
            "mapped_rate": 0.9939,
            "primary_mapped_rate": 0.9939,
            "duplicates": 11_246_880,
            "duplicate_rate": 11_246_880 / total,
            "diff_chr": 508_180,
            "cross_chr_rate": 508_180 / total,
            "properly_paired": 52_100_000,
            "properly_paired_rate": 52_100_000 / total,
            "raw": "",
        }

    monkeypatch.setattr(mod, "_run_flagstat", fake_flagstat)
    monkeypatch.setattr(mod, "_idxstats_counts", lambda _bam: {"chr1": 100, "chr2": 90})

    report = mod.compare(
        sample_dir=tmp_path,
        sample_id=sample_id,
        max_delta=0.005,
        min_idxstats_spearman=0.95,
    )
    assert report["gates"]["mapped_rate"] is True
    assert report["gates"]["duplicate_rate"] is True
    assert report["gates"]["cross_chr_mates"] is False
    assert report["pass"] is False


def test_duplicate_rate_gate_rejects_c229005_overmarking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    mod = _load()
    sample_id = _make_pair_layout(tmp_path)
    total = 53_317_838

    def fake_flagstat(bam: Path):
        if "parabricks" in str(bam):
            return {
                "total": total,
                "mapped": 53_147_220,
                "primary_mapped": 53_147_220,
                "mapped_rate": 0.9968,
                "primary_mapped_rate": 0.9968,
                "duplicates": 11_250_496,
                "duplicate_rate": 11_250_496 / total,
                "diff_chr": 27_338,
                "cross_chr_rate": 27_338 / total,
                "properly_paired": 52_900_000,
                "properly_paired_rate": 52_900_000 / total,
                "raw": "",
            }
        return {
            "total": total,
            "mapped": 52_880_000,
            "primary_mapped": 52_880_000,
            "mapped_rate": 0.9918,
            "primary_mapped_rate": 0.9918,
            "duplicates": 29_255_938,
            "duplicate_rate": 29_255_938 / total,
            "diff_chr": 55_420,
            "cross_chr_rate": 55_420 / total,
            "properly_paired": 52_400_000,
            "properly_paired_rate": 52_400_000 / total,
            "raw": "",
        }

    monkeypatch.setattr(mod, "_run_flagstat", fake_flagstat)
    monkeypatch.setattr(mod, "_idxstats_counts", lambda _bam: {"chr1": 100, "chr2": 90})

    report = mod.compare(
        sample_dir=tmp_path,
        sample_id=sample_id,
        max_delta=0.01,
        min_idxstats_spearman=0.95,
    )
    assert report["gates"]["cross_chr_mates"] is True
    assert report["gates"]["duplicate_rate"] is False
    assert report["pass"] is False


def test_same_clock_wall_time_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mod = _load()
    sample_id = _make_pair_layout(tmp_path)
    monkeypatch.setattr(
        mod,
        "_run_flagstat",
        lambda _bam: {
            "total": 1000,
            "mapped": 995,
            "primary_mapped": 995,
            "mapped_rate": 0.995,
            "primary_mapped_rate": 0.995,
            "duplicates": 200,
            "duplicate_rate": 0.20,
            "diff_chr": 1,
            "cross_chr_rate": 0.001,
            "properly_paired": 980,
            "properly_paired_rate": 0.98,
            "raw": "",
        },
    )
    monkeypatch.setattr(mod, "_idxstats_counts", lambda _bam: {"chr1": 500, "chr2": 495})

    rep_fail = mod.compare(
        sample_dir=tmp_path,
        sample_id=sample_id,
        max_delta=0.01,
        min_idxstats_spearman=0.95,
        clara_wall_s=152.0,
        mojo_wall_s=414.34,
        max_wall_ratio=1.5,
    )
    assert rep_fail["wall_ratio"] == pytest.approx(414.34 / 152.0)
    assert rep_fail["gates"]["wall_time"] is False
    assert rep_fail["pass"] is False

    rep_pass = mod.compare(
        sample_dir=tmp_path,
        sample_id=sample_id,
        max_delta=0.01,
        min_idxstats_spearman=0.95,
        clara_wall_s=152.0,
        mojo_wall_s=140.0,
        max_wall_ratio=1.0,
    )
    assert rep_pass["gates"]["wall_time"] is True
    assert rep_pass["pass"] is True

