"""Tests for MojoMotifProfile (bacterial RM motif discovery & omics_features output)."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pytest

h5py = pytest.importorskip("h5py")
np = pytest.importorskip("numpy")

from engine.cli import main as cli_main  # noqa: E402


_SAMPLE_DTYPE = np.dtype(
    [("pos", np.uint32), ("mC", np.uint16), ("uC", np.uint16), ("tnc", np.uint8)]
)


def _write_site_h5(
    path: Path,
    rows: list[tuple[int, int, int, str]],
    *,
    context: str,
) -> None:
    arr = np.zeros(len(rows), dtype=_SAMPLE_DTYPE)
    for i, (pos, mc, uc, strand) in enumerate(rows):
        tnc_byte = (1 << 7) if strand == "-" else 0
        arr[i] = (pos, mc, uc, tnc_byte)
    with h5py.File(path, "w") as fh:
        fh.create_dataset("methylation_data", data=arr)
        fh.attrs["context"] = context


def test_mojo_motif_profile_discovers_type_i_and_type_ii_motifs(tmp_path: Path) -> None:
    # Build deterministic 3 kb sequence free of accidental motif matches,
    # then plant GATC (m6A), CCAGG + CCTGG -> CCWGG (5mC), and bipartite AACNNNNNNGTGC (m6A).
    rng = random.Random(42)
    seq_s = "".join(rng.choice("ACGT") for _ in range(3200))
    # Clear accidental GATC / CCWGG / AAC......GTGC occurrences
    seq_s = (
        seq_s.replace("GATC", "GTTC")
        .replace("CCAGG", "CAAGG")
        .replace("CCTGG", "CTTGG")
    )
    seq_l: list[str] = list(seq_s)

    gatc_starts = [100, 300, 500, 700, 900, 1100]
    for s in gatc_starts:
        seq_l[s : s + 4] = list("GATC")

    ccagg_starts = [1400, 1520, 1640, 1760]
    for s in ccagg_starts:
        seq_l[s : s + 5] = list("CCAGG")

    cctgg_starts = [1900, 2020, 2140, 2260]
    for s in cctgg_starts:
        seq_l[s : s + 5] = list("CCTGG")

    # EcoKI Type I bipartite: AAC NNNNNN GTGC with distinct spacers (mod A at pos 2 on '+', T->A at pos 12 on '-')
    ecoki_starts = [2450, 2600, 2750, 2900]
    ecoki_spacers = ["TGACCT", "CGTATG", "GTACGT", "ACTGCA"]
    for s, sp in zip(ecoki_starts, ecoki_spacers):
        seq_l[s : s + 13] = list("AAC" + sp + "GTGC")

    chr1 = "".join(seq_l)
    ref = tmp_path / "bact.fa"
    ref.write_text(f">TST_BACT_CHR1\n{chr1}\n", encoding="utf-8", newline="\n")

    sample_dir = tmp_path / "TST-0000-0001"
    sample_dir.mkdir()

    gatc_mod_plus = {m.start() + 2 for m in re.finditer("(?=GATC)", chr1)}  # 1-based A
    gatc_mod_minus = {m.start() + 3 for m in re.finditer("(?=GATC)", chr1)}  # 1-based T
    ecoki_mod_plus = {m.start() + 2 for m in re.finditer("(?=AAC......GTGC)", chr1)}
    ecoki_mod_minus = {m.start() + 11 for m in re.finditer("(?=AAC......GTGC)", chr1)}

    m6a_rows: list[tuple[int, int, int, str]] = []
    for idx0, ch in enumerate(chr1):
        p = idx0 + 1
        if ch == "A":
            if p in gatc_mod_plus or p in ecoki_mod_plus:
                m6a_rows.append((p, 19, 1, "+"))
            else:
                m6a_rows.append((p, 0, 20, "+"))
        elif ch == "T":
            if p in gatc_mod_minus or p in ecoki_mod_minus:
                m6a_rows.append((p, 18, 2, "-"))
            else:
                m6a_rows.append((p, 0, 20, "-"))
    _write_site_h5(sample_dir / "TST_BACT_CHR1-m6A.h5", m6a_rows, context="m6A")

    ccwgg_plus = {m.start() + 2 for m in re.finditer("(?=CC[AT]GG)", chr1)}
    ccwgg_minus = {m.start() + 4 for m in re.finditer("(?=CC[AT]GG)", chr1)}
    m5c_rows: list[tuple[int, int, int, str]] = []
    for idx0, ch in enumerate(chr1):
        p = idx0 + 1
        if ch == "C":
            m5c_rows.append((p, 19, 1, "+") if p in ccwgg_plus else (p, 0, 20, "+"))
        elif ch == "G":
            m5c_rows.append((p, 18, 2, "-") if p in ccwgg_minus else (p, 0, 20, "-"))
    _write_site_h5(sample_dir / "TST_BACT_CHR1-5mC.h5", m5c_rows, context="5mC")

    # Empty/low m4C baseline
    m4c_rows = [(idx0 + 1, 0, 20, "+") for idx0, ch in enumerate(chr1) if ch == "C"][:50]
    _write_site_h5(sample_dir / "TST_BACT_CHR1-m4C.h5", m4c_rows, context="m4C")

    known_tsv = tmp_path / "known_motifs.tsv"
    known_tsv.write_text(
        "motif\tmod_type\tmod_position\trm_system\tnotes\n"
        "GATC\tm6A\t2\tDam\tDam MTase\n"
        "CCWGG\t5mC\t2\tDcm\tDcm MTase\n",
        encoding="utf-8",
        newline="\n",
    )

    rc = cli_main(
        [
            "MojoMotifProfile",
            "-sample_dir",
            str(sample_dir),
            "-ref",
            str(ref),
            "-sample_id",
            "TST-0000-0001",
            "-contexts",
            "m6A,m4C,5mC",
            "-known_motifs",
            str(known_tsv),
            "-device",
            "cpu",
        ]
    )
    assert rc == 0

    h5_out = sample_dir / "TST-0000-0001.motifs.h5"
    summary_out = sample_dir / "TST-0000-0001.motifs_summary.json"
    assert h5_out.is_file()
    assert summary_out.is_file()

    # Check omics_features feature_store HDF5 schema parity
    with h5py.File(h5_out, "r") as fh:
        assert fh.attrs["source"] == "goliath_align_motif_profile"
        assert fh.attrs["kind"] == "motifs"
        assert fh.attrs["sample_id"] == "TST-0000-0001"
        fids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in fh["feature_id"][:]]
        vals = dict(zip(fids, [float(v) for v in fh["value"][:]]))
        assert vals["m6A:GATC:2"] >= 0.9
        assert vals["5mC:CCWGG:2"] >= 0.9
        assert any(k.startswith("m6A:AACNNNN") or k.startswith("m6A:GCACNNNN") for k in fids)
        for aux in ("n_sites", "fraction_methylated_sites", "mean_coverage", "enrichment_score"):
            assert aux in fh

    summary = json.loads(summary_out.read_text(encoding="utf-8"))
    assert summary["schema_name"] == "goliath_align.motif_profile"
    assert summary["n_motifs"] >= 2
    assert summary["engine"] == "mojo_motif_profile"

    # Run de novo discovery WITHOUT known_motifs TSV and confirm GATC + CCWGG are still discovered!
    denovo_dir = tmp_path / "denovo_out"
    rc2 = cli_main(
        [
            "MojoMotifProfile",
            "-sample_dir",
            str(sample_dir),
            "-ref",
            str(ref),
            "-sample_id",
            "TST-0000-0001",
            "-out_dir",
            str(denovo_dir),
            "-contexts",
            "m6A,5mC",
            "-device",
            "cpu",
        ]
    )
    assert rc2 == 0
    denovo_summary = json.loads((denovo_dir / "TST-0000-0001.motifs_summary.json").read_text(encoding="utf-8"))
    denovo_ids = {m["feature_id"] for m in denovo_summary["motifs"]}
    assert "m6A:GATC:2" in denovo_ids
    assert "5mC:CCWGG:2" in denovo_ids
    assert (
        "m6A:AACNNNNNNGTGC:2" in denovo_ids
        or "m6A:GCACNNNNNNGTT:3" in denovo_ids
    ), f"Expected planted EcoKI Type I motif in {denovo_ids}"

    # Mojo engine must match the Python reference engine exactly.
    py_dir = tmp_path / "denovo_py"
    rc3 = cli_main(
        [
            "MojoMotifProfile",
            "-sample_dir",
            str(sample_dir),
            "-ref",
            str(ref),
            "-sample_id",
            "TST-0000-0001",
            "-out_dir",
            str(py_dir),
            "-contexts",
            "m6A,5mC",
            "-device",
            "cpu",
            "-engine",
            "python",
        ]
    )
    assert rc3 == 0
    py_summary = json.loads((py_dir / "TST-0000-0001.motifs_summary.json").read_text(encoding="utf-8"))
    assert py_summary["engine"] == "python_reference"
    assert denovo_summary["engine"] == "mojo_motif_profile"
    assert denovo_summary["motifs"] == py_summary["motifs"]


def test_prune_subsumed_motifs_drops_flanking_extensions() -> None:
    import motif_profile

    selected_items = [
        ("ACCWGG", 3, 6113, 0.9998),
        ("CCWGG", 2, 23924, 0.9989),
        ("GATCTA", 2, 567, 1.0),
        ("GATCR", 2, 21920, 0.9982),
        ("RGATC", 3, 15969, 0.9972),
        ("GATC", 2, 37865, 0.9971),
        # Genuine longer motif whose shorter prefix has much lower methylation fraction
        ("CCWG", 2, 40000, 0.55),
        ("CCWGG", 2, 23924, 0.98),
    ]
    results = [{"feature_id": f"{m}:{p}"} for m, p, _, _ in selected_items]

    kept_items, kept_results = motif_profile._prune_subsumed_motifs(
        selected_items[:6], results[:6]
    )
    assert [(m, p) for m, p, _, _ in kept_items] == [("CCWGG", 2), ("GATC", 2)]
    assert [r["feature_id"] for r in kept_results] == ["CCWGG:2", "GATC:2"]

    kept_items_2, kept_results_2 = motif_profile._prune_subsumed_motifs(
        selected_items[6:], results[6:]
    )
    assert [(m, p) for m, p, _, _ in kept_items_2] == [("CCWG", 2), ("CCWGG", 2)]
    assert [r["feature_id"] for r in kept_results_2] == ["CCWG:2", "CCWGG:2"]
