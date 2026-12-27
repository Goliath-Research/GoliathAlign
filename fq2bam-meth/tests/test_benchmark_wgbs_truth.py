"""Unit tests for benchmark_wgbs_truth (simulated WGBS truth & real-wgbs mode)."""

from __future__ import annotations

import gzip
import importlib.util
import random
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_wgbs_truth.py"


def _load():
    spec = importlib.util.spec_from_file_location("benchmark_wgbs_truth", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synth_fasta(path: Path, seed: int = 7) -> dict[str, str]:
    rng = random.Random(seed)
    chroms: dict[str, str] = {}
    for name in ("chr1", "chr2"):
        # Enrich with CpG motifs so methylation RMSE has plenty of sites.
        chunks = []
        for _ in range(300):
            chunks.append(rng.choice(("CG", "AC", "GT", "TA", "CT", "GA", "TG", "CA")))
            chunks.append("".join(rng.choice("ACGT") for _ in range(10)))
        chroms[name] = "".join(chunks)
    with open(path, "w", encoding="utf-8") as fh:
        for k, v in chroms.items():
            fh.write(f">{k}\n{v}\n")
    return chroms


def _build_synthetic_sam_from_truth(mod, ref_seqs, truth_dir: Path, perfect: bool) -> str:
    read_truth = mod._load_read_truth(truth_dir / "read_truth.tsv")
    r1: dict[str, tuple[str, str]] = {}
    r2: dict[str, tuple[str, str]] = {}
    with gzip.open(truth_dir / "R1.fastq.gz", "rt", encoding="utf-8") as fh:
        while True:
            h = fh.readline()
            if not h:
                break
            seq = fh.readline().strip()
            fh.readline()
            qual = fh.readline().strip()
            r1[h.strip()[1:]] = (seq, qual)
    with gzip.open(truth_dir / "R2.fastq.gz", "rt", encoding="utf-8") as fh:
        while True:
            h = fh.readline()
            if not h:
                break
            seq = fh.readline().strip()
            fh.readline()
            qual = fh.readline().strip()
            r2[h.strip()[1:]] = (seq, qual)

    lines = ["@HD\tVN:1.6\tSO:unsorted"]
    for c, s in ref_seqs.items():
        lines.append(f"@SQ\tSN:{c}\tLN:{len(s)}")

    for (qname, mate), tr in sorted(read_truth.items()):
        raw_seq, raw_qual = (r1 if mate == 1 else r2)[qname]
        is_rev = (tr["strand"] == "OT" and mate == 2) or (tr["strand"] == "OB" and mate == 1)
        bam_seq = mod._revcomp(raw_seq) if is_rev else raw_seq
        bam_qual = raw_qual[::-1] if is_rev else raw_qual
        flag = 0x1 | 0x2 | (0x40 if mate == 1 else 0x80) | (0x10 if is_rev else 0)
        if perfect and tr["is_dup"]:
            flag |= 0x400
        chrom = tr["chrom"]
        pos0 = tr["pos0"]
        rseq = ref_seqs[chrom]
        qlen = len(bam_seq)

        if perfect:
            ad = tr["adapter_len"]
            mlen = qlen - ad
            if tr["indel_op"] == "I":
                ilen = tr["indel_len"]
                cigar = f"20M{ilen}I{mlen - 20 - ilen}M"
            elif tr["indel_op"] == "D":
                ilen = tr["indel_len"]
                cigar = f"20M{ilen}D{mlen - 20}M"
            else:
                cigar = f"{mlen}M"
            if ad > 0:
                cigar += f"{ad}S"
            ops = mod._parse_cigar(cigar)
            nm = mod._compute_bam_nm(rseq, pos0, ops, bam_seq)
        else:
            # Flawed aligner: gapless CIGAR everywhere + intentionally wrong NM=0.
            cigar = f"{qlen}M"
            nm = 0

        lines.append(
            f"{qname}\t{flag}\t{chrom}\t{pos0 + 1}\t60\t{cigar}\t=\t{pos0 + 1}\t200\t{bam_seq}\t{bam_qual}\tNM:i:{nm}"
        )
    return "\n".join(lines) + "\n"


def test_simulate_and_evaluate_perfect_vs_flawed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mod = _load()
    fa = tmp_path / "ref.fa"
    ref_seqs = _make_synth_fasta(fa)
    truth_dir = tmp_path / "truth"
    manifest = mod.simulate(
        ref_path=fa,
        out_dir=truth_dir,
        n_pairs=200,
        read_len=120,
        seed=123,
        indel_rate=0.15,
        adapter_rate=0.15,
        dup_rate=0.15,
        seq_err_rate=0.0,
    )
    assert manifest["n_cpg_truth"] > 100
    assert manifest["n_indel_pairs"] > 0
    assert manifest["n_adapter_pairs"] > 0
    assert manifest["n_dup_pairs"] > 0

    perfect_sam = _build_synthetic_sam_from_truth(mod, ref_seqs, truth_dir, perfect=True)
    flawed_sam = _build_synthetic_sam_from_truth(mod, ref_seqs, truth_dir, perfect=False)

    def fake_iter(bam: Path, max_reads=None):
        text = perfect_sam if "perfect" in str(bam) else flawed_sam
        for line in text.splitlines():
            if not line or line.startswith("@"):
                continue
            yield line.split("\t")

    monkeypatch.setattr(mod, "_iter_sam_records", fake_iter)
    read_truth = mod._load_read_truth(truth_dir / "read_truth.tsv")
    cpg_truth = mod._load_cpg_truth(truth_dir / "cpg_truth.tsv")

    res_ok = mod.evaluate_bam(
        label="perfect",
        bam=tmp_path / "perfect.bam",
        ref=ref_seqs,
        read_truth=read_truth,
        cpg_truth=cpg_truth,
        min_cov=1,
    )
    res_bad = mod.evaluate_bam(
        label="flawed",
        bam=tmp_path / "flawed.bam",
        ref=ref_seqs,
        read_truth=read_truth,
        cpg_truth=cpg_truth,
        min_cov=1,
    )

    assert res_ok["within_5bp_recall"] == pytest.approx(1.0)
    assert res_ok["indel"]["cigar_op_recovered_rate"] == pytest.approx(1.0)
    assert res_ok["adapter"]["softclip_recovered_rate"] == pytest.approx(1.0)
    assert res_ok["duplicates"]["f1"] == pytest.approx(1.0)
    assert res_ok["bam_compliance"]["nm_tag_exact_match_rate"] == pytest.approx(1.0)
    assert res_ok["bam_compliance"]["cigar_qlen_errors"] == 0
    assert res_ok["methylation_pileup"]["n_cpgs"] > 0

    assert res_bad["indel"]["cigar_op_recovered_rate"] == pytest.approx(0.0)
    assert res_bad["adapter"]["softclip_recovered_rate"] == pytest.approx(0.0)
    assert res_bad["bam_compliance"]["nm_tag_exact_match_rate"] < 0.5
    assert res_bad["duplicates"]["f1"] == pytest.approx(0.0)


def test_real_wgbs_pairwise_bedgraph(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mod = _load()
    fa = tmp_path / "ref.fa"
    _make_synth_fasta(fa)
    bg1 = tmp_path / "a.bedGraph"
    bg2 = tmp_path / "b.bedGraph"
    bg1.write_text(
        "track type=bedGraph\n"
        "chr1\t10\t11\t0.0\t0\t20\n"
        "chr1\t30\t31\t100.0\t20\t0\n"
        "chr1\t50\t51\t50.0\t10\t10\n",
        encoding="utf-8",
    )
    bg2.write_text(
        "track type=bedGraph\n"
        "chr1\t10\t11\t5.0\t1\t19\n"
        "chr1\t30\t31\t95.0\t19\t1\n"
        "chr1\t50\t51\t50.0\t10\t10\n",
        encoding="utf-8",
    )

    class _Proc:
        stdout = (
            "1000 + 0 in total (QC-passed reads + QC-failed reads)\n"
            "990 + 0 mapped (99.00% : N/A)\n"
            "100 + 0 duplicates\n"
            "970 + 0 properly paired (97.00% : N/A)\n"
            "2 + 0 with mate mapped to a different chr\n"
        )

    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: _Proc())
    monkeypatch.setattr(mod, "_iter_sam_records", lambda *a, **kw: iter([]))

    rep = mod.evaluate_real_wgbs(
        ref_path=fa,
        bams=[("mojo", tmp_path / "mojo.bam"), ("clara", tmp_path / "clara.bam")],
        bedgraphs={"mojo": bg1, "clara": bg2},
        min_cov=10,
    )
    assert rep["recommended_dataset"] == "GSE261315 / SRR28293403"
    assert len(rep["pairwise_bedgraph_concordance"]) == 1
    pw = rep["pairwise_bedgraph_concordance"][0]
    assert pw["shared_cpgs"] == 3
    assert pw["rmse"] < 0.05
    assert pw["pearson_r"] > 0.99


def test_simulate_focused_windows_and_short_frags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    mod = _load()
    fa = tmp_path / "ref.fa"
    ref_seqs = _make_synth_fasta(fa, seed=99)
    truth_dir = tmp_path / "truth_win"
    manifest = mod.simulate(
        ref_path=fa,
        out_dir=truth_dir,
        n_pairs=250,
        read_len=120,
        seed=55,
        short_frag_rate=0.25,
        target_windows=2,
        window_bp=1000,
        seq_err_rate=0.0,
    )
    assert len(manifest["target_windows"]) == 2
    assert manifest["window_bp"] == 1000
    assert manifest["n_short_frag_pairs"] > 0
    assert manifest["n_cpg_truth"] > 0

    perfect_sam = _build_synthetic_sam_from_truth(mod, ref_seqs, truth_dir, perfect=True)

    def fake_iter(_bam: Path, max_reads=None):
        for line in perfect_sam.splitlines():
            if not line or line.startswith("@"):
                continue
            yield line.split("\t")

    monkeypatch.setattr(mod, "_iter_sam_records", fake_iter)
    res = mod.evaluate_bam(
        label="perfect",
        bam=tmp_path / "perfect.bam",
        ref=ref_seqs,
        read_truth=mod._load_read_truth(truth_dir / "read_truth.tsv"),
        cpg_truth=mod._load_cpg_truth(truth_dir / "cpg_truth.tsv"),
        min_cov=5,
    )
    assert res["short_fragment"]["total"] > 0
    assert res["short_fragment"]["placed_within_5bp_rate"] == pytest.approx(1.0)
    assert res["short_fragment"]["proper_pair_rate"] == pytest.approx(1.0)
    assert res["methylation_pileup"]["n_cpgs"] > 0
    assert res["methylation_pileup"]["beta_rmse"] is not None
