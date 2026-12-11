"""Tests for MojoLongReadAlign (linear Nanopore aligner preserving MM/ML tags)."""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
from pathlib import Path

import pytest

pysam = pytest.importorskip("pysam")

from engine.cli import main as cli_main  # noqa: E402
from longread_align import reverse_complement  # noqa: E402


def _make_synthetic_bacterial_ref(path: Path) -> tuple[str, str]:
    rng = random.Random(42)
    chr1_l = [rng.choice("ACGT") for _ in range(1800)]
    # Embed GATC, CCAGG, CCTGG motifs inside chr1
    chr1_l[250:254] = list("GATC")
    chr1_l[420:425] = list("CCAGG")
    chr1_l[610:615] = list("CCTGG")
    chr1_s = "".join(chr1_l)

    plas1_l = [rng.choice("ACGT") for _ in range(700)]
    plas1_l[180:184] = list("GATC")
    plas1_s = "".join(plas1_l)

    path.write_text(
        f">TST_BACT_CHR1\n{chr1_s}\n>TST_BACT_PLAS1\n{plas1_s}\n",
        encoding="utf-8",
        newline="\n",
    )
    return chr1_s, plas1_s


def _build_mm_ml(
    seq: str,
    calls: list[tuple[str, str, int, list[tuple[int, int]]]],
) -> tuple[str, list[int]]:
    mm_parts: list[str] = []
    ml_vals: list[int] = []
    for canon, mod_code, is_imp, items in calls:
        target = {q: ml for q, ml in items}
        deltas: list[int] = []
        skipped = 0
        for idx, ch in enumerate(seq):
            if ch != canon:
                continue
            if idx in target:
                deltas.append(skipped)
                ml_vals.append(target[idx])
                skipped = 0
            else:
                skipped += 1
        sfx = "." if is_imp else "?"
        d_str = ",".join(str(d) for d in deltas)
        mm_parts.append(f"{canon}+{mod_code}{sfx},{d_str};" if d_str else f"{canon}+{mod_code}{sfx};")
    return "".join(mm_parts), ml_vals


def test_mojo_longread_align_ubam_preserves_mm_ml_strands(tmp_path: Path) -> None:
    if shutil.which("samtools") is None:
        pytest.skip("samtools not installed")

    ref = tmp_path / "bact.fa"
    chr1_s, plas1_s = _make_synthetic_bacterial_ref(ref)

    header = pysam.AlignmentHeader.from_dict(
        {
            "HD": {"VN": "1.6", "SO": "unsorted"},
            "RG": [{"ID": "RG_TST_01", "SM": "TST-0000-0001"}],
        }
    )
    ubam = tmp_path / "TST-0000-0001.ubam"
    with pysam.AlignmentFile(ubam, "wb", header=header) as out:
        # Read 1: forward on CHR1 [150..750), m6A on GATC (pos 251 -> local 101), m4C on CCAGG (pos 421 -> local 271)
        r1_seq = chr1_s[150:750]
        mm1, ml1 = _build_mm_ml(
            r1_seq,
            [
                ("A", "a", 1, [(251 - 150, 245)]),
                ("C", "21839", 1, [(421 - 150, 242)]),
                ("C", "m", 1, [(611 - 150, 240)]),
            ],
        )
        s1 = pysam.AlignedSegment(header)
        s1.query_name = "TST_READ_FWD"
        s1.flag = 4
        s1.query_sequence = r1_seq
        s1.query_qualities = pysam.qualitystring_to_array("I" * len(r1_seq))
        s1.set_tag("MM", mm1)
        s1.set_tag("ML", ml1)
        s1.set_tag("RG", "RG_TST_01")
        out.write(s1)

        # Read 2: sequenced on opposite strand of CHR1 [150..750), with 1bp mismatch SNP
        # Template 5'->3' is reverse complement of chr1_s[150:750].
        # Opposite strand of GATC (pos 252='T' in chr1_s) is 'A' in template at rc offset (749 - 252 = 497).
        r2_genomic = list(chr1_s[150:750])
        r2_genomic[300] = "T" if r2_genomic[300] != "T" else "A"  # synthetic SNP
        r2_template = reverse_complement("".join(r2_genomic))
        t_pos_gatc_minus = 749 - 252
        t_pos_cctgg_minus = 749 - 614
        mm2, ml2 = _build_mm_ml(
            r2_template,
            [
                ("A", "a", 1, [(t_pos_gatc_minus, 244)]),
                ("C", "m", 1, [(t_pos_cctgg_minus, 241)]),
            ],
        )
        s2 = pysam.AlignedSegment(header)
        s2.query_name = "TST_READ_REV"
        s2.flag = 4
        s2.query_sequence = r2_template
        s2.query_qualities = pysam.qualitystring_to_array("I" * len(r2_template))
        s2.set_tag("MM", mm2)
        s2.set_tag("ML", ml2)
        out.write(s2)

        # Read 3: plasmid PLAS1 [50..350)
        r3_seq = plas1_s[50:350]
        mm3, ml3 = _build_mm_ml(r3_seq, [("A", "a", 1, [(181 - 50, 240)])])
        s3 = pysam.AlignedSegment(header)
        s3.query_name = "TST_READ_PLAS"
        s3.flag = 4
        s3.query_sequence = r3_seq
        s3.query_qualities = pysam.qualitystring_to_array("I" * len(r3_seq))
        s3.set_tag("MM", mm3)
        s3.set_tag("ML", ml3)
        out.write(s3)

        # Read 4: unmappable random sequence -> flag=4
        r4_seq = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        s4 = pysam.AlignedSegment(header)
        s4.query_name = "TST_READ_UNMAP"
        s4.flag = 4
        s4.query_sequence = r4_seq
        s4.query_qualities = pysam.qualitystring_to_array("I" * len(r4_seq))
        out.write(s4)

    out_bam = tmp_path / "out" / "TST-0000-0001.bam"
    qc_dir = tmp_path / "qc"
    rc = cli_main(
        [
            "MojoLongReadAlign",
            "-in_bam",
            str(ubam),
            "-ref",
            str(ref),
            "-out_bam",
            str(out_bam),
            "-out_qc_dir",
            str(qc_dir),
            "-sample_id",
            "TST-0000-0001",
            "-device",
            "cpu",
            "-k",
            "11",
            "-w",
            "3",
        ]
    )
    assert rc == 0
    assert out_bam.is_file()
    assert Path(str(out_bam) + ".bai").is_file()

    by_name: dict[str, pysam.AlignedSegment] = {}
    with pysam.AlignmentFile(out_bam, "rb") as af:
        for seg in af:
            by_name[seg.query_name] = seg

    fwd = by_name["TST_READ_FWD"]
    assert not fwd.is_unmapped and not fwd.is_reverse
    assert fwd.reference_name == "TST_BACT_CHR1"
    assert fwd.reference_start == 150
    assert fwd.get_tag("MM") == mm1
    assert list(fwd.get_tag("ML")) == ml1
    assert fwd.get_tag("RG") == "RG_TST_01"

    rev = by_name["TST_READ_REV"]
    assert not rev.is_unmapped and rev.is_reverse
    assert rev.reference_name == "TST_BACT_CHR1"
    assert rev.reference_start == 150
    assert rev.get_tag("NM") >= 1
    # Per SAMtags spec, BAM SEQ is reverse-complemented while MM/ML tags stay in template orientation
    assert rev.query_sequence == reverse_complement(r2_template)
    assert rev.get_tag("MM") == mm2
    assert list(rev.get_tag("ML")) == ml2

    plas = by_name["TST_READ_PLAS"]
    assert not plas.is_unmapped and not plas.is_reverse
    assert plas.reference_name == "TST_BACT_PLAS1"
    assert plas.reference_start == 50

    unm = by_name["TST_READ_UNMAP"]
    assert unm.is_unmapped

    metrics = json.loads((out_bam.parent / "TST-0000-0001.alignment_metrics.json").read_text(encoding="utf-8"))
    assert metrics["tool"] == "GoliathAlign"
    assert metrics["engine"] == "mojo_longread_align"
    # Honest backend: the Mojo engine actually ran (never a silent Python fallback).
    assert metrics["engine_backend"] in {"mojo-cpu", "mojo-cuda", "mojo-rocm"}
    assert metrics["engine_report"]["align_stage"] == "mojo-host"
    assert metrics["reads_total"] == 4
    assert metrics["reads_mapped"] == 3
    assert metrics["mm_tag_reads"] == 3
    assert (qc_dir / "alignment_summary.json").is_file()

    # Mojo engine output must be record-for-record identical to the Python reference.
    py_bam = tmp_path / "py" / "TST-0000-0001.bam"
    rc_py = cli_main(
        [
            "MojoLongReadAlign", "-in_bam", str(ubam), "-ref", str(ref), "-out_bam", str(py_bam),
            "-sample_id", "TST-0000-0001", "-device", "cpu", "-k", "11", "-w", "3", "-mapper", "python",
        ]
    )
    assert rc_py == 0

    def _rows(path: Path) -> list[str]:
        with pysam.AlignmentFile(str(path), "rb", check_sq=False) as fh:
            return [r.to_string() for r in fh]

    assert _rows(out_bam) == _rows(py_bam)


def test_mojo_longread_align_fastq_input(tmp_path: Path) -> None:
    if shutil.which("samtools") is None:
        pytest.skip("samtools not installed")

    ref = tmp_path / "bact.fa"
    chr1_s, _ = _make_synthetic_bacterial_ref(ref)
    fq = tmp_path / "reads.fastq"
    seq = chr1_s[50:450]
    fq.write_text(
        f"@TST_FQ_1\n{seq}\n+\n{'I' * len(seq)}\n",
        encoding="utf-8",
        newline="\n",
    )
    out_bam = tmp_path / "out.bam"
    rc = cli_main(
        [
            "MojoLongReadAlign",
            "-fq",
            str(fq),
            "-ref",
            str(ref),
            "-out_bam",
            str(out_bam),
            "-sample_id",
            "TST-0000-0002",
            "-device",
            "cpu",
            "-k",
            "11",
            "-w",
            "3",
        ]
    )
    assert rc == 0
    with pysam.AlignmentFile(out_bam, "rb") as af:
        reads = list(af)
    assert len(reads) == 1
    assert reads[0].reference_name == "TST_BACT_CHR1"
    assert reads[0].reference_start == 50
