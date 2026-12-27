#!/usr/bin/env python3
"""Compare align.linear.parabricks vs align.linear.mojo BAM concordance.

Expects the per-path sample layout from mojo-align:

  <sample-dir>/
    align.linear.parabricks/<sampleId>.bam
    align.linear.mojo/<sampleId>.bam

Primary gate: |Δ mapped_rate| ≤ --max-delta (default 0.02), matching
MethylPipeline mojo-fq2bam concordance gates.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Tuple


ALIGN_PARABRICKS = "align.linear.parabricks"
ALIGN_MOJO = "align.linear.mojo"


def _run_flagstat(bam: Path) -> Dict[str, Any]:
    proc = subprocess.run(
        ["samtools", "flagstat", str(bam)],
        capture_output=True,
        text=True,
        check=True,
    )
    total = mapped = primary_mapped = 0
    duplicates = primary_duplicates = 0
    properly_paired = singletons = 0
    diff_chr = diff_chr_mq5 = 0
    for line in proc.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            n = int(parts[0])
        except ValueError:
            continue
        if "in total" in line:
            total = n
        elif "primary mapped" in line:
            primary_mapped = n
        elif "mapped (" in line and "primary" not in line:
            mapped = n
        elif "primary duplicates" in line:
            primary_duplicates = n
        elif "duplicates" in line and "primary" not in line:
            duplicates = n
        elif "properly paired (" in line:
            properly_paired = n
        elif "singletons (" in line:
            singletons = n
        elif "with mate mapped to a different chr (mapQ>=5)" in line:
            diff_chr_mq5 = n
        elif "with mate mapped to a different chr" in line:
            diff_chr = n
    if total <= 0:
        raise RuntimeError(f"no total reads in flagstat for {bam}")
    dup_count = primary_duplicates if primary_duplicates > 0 else duplicates
    return {
        "total": total,
        "mapped": mapped,
        "primary_mapped": primary_mapped or mapped,
        "mapped_rate": mapped / total,
        "primary_mapped_rate": (primary_mapped or mapped) / total,
        "duplicates": dup_count,
        "duplicate_rate": dup_count / total,
        "properly_paired": properly_paired,
        "properly_paired_rate": properly_paired / total,
        "singletons": singletons,
        "diff_chr": diff_chr,
        "diff_chr_mq5": diff_chr_mq5,
        "cross_chr_rate": diff_chr / total,
        "raw": proc.stdout,
    }


def _check_dup_mate_consistency(bam: Path) -> Dict[str, int]:
    """Count mapped pairs where only one mate carries flag 0x400."""
    proc = subprocess.run(
        ["samtools", "view", "-F", "2316", str(bam)],
        capture_output=True,
        text=True,
        check=True,
    )
    seen: Dict[str, Tuple[int, int]] = {}
    inconsistent = 0
    both_dup = 0
    both_clean = 0
    for line in proc.stdout.splitlines():
        if not line:
            continue
        parts = line.split("\t", 3)
        if len(parts) < 2:
            continue
        qname = parts[0]
        flag = int(parts[1])
        mate = 1 if (flag & 0x40) else 2 if (flag & 0x80) else 0
        if mate == 0:
            continue
        is_dup = 1 if (flag & 0x400) else 0
        prev = seen.get(qname)
        if prev is None:
            seen[qname] = (mate, is_dup)
        else:
            prev_mate, prev_dup = prev
            if prev_mate != mate:
                del seen[qname]
                if prev_dup != is_dup:
                    inconsistent += 1
                elif is_dup:
                    both_dup += 1
                else:
                    both_clean += 1
    return {
        "both_dup_pairs": both_dup,
        "both_clean_pairs": both_clean,
        "inconsistent_dup_pairs": inconsistent,
    }


def _idxstats_counts(bam: Path) -> Dict[str, int]:
    proc = subprocess.run(
        ["samtools", "idxstats", str(bam)],
        capture_output=True,
        text=True,
        check=True,
    )
    out: Dict[str, int] = {}
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        chrom, _length, mapped = parts[0], parts[1], parts[2]
        if chrom == "*":
            continue
        out[chrom] = int(mapped)
    return out


def _canonicalize_bwameth_idxstats(counts: Dict[str, int]) -> Dict[str, int]:
    """Fold paired bwameth dual-strand contigs (``f<c>`` / ``r<c>``) into ``<c>``."""
    out: Dict[str, int] = {}
    for chrom, val in counts.items():
        if len(chrom) > 1 and chrom[0] in {"f", "r"}:
            canon = chrom[1:]
            if f"f{canon}" in counts and f"r{canon}" in counts:
                out[canon] = out.get(canon, 0) + val
                continue
        out[chrom] = out.get(chrom, 0) + val
    return out


def _spearman(xs: list[float], ys: list[float]) -> float:
    """Rank Spearman without numpy (small chrom vectors)."""
    n = len(xs)
    if n < 2:
        return 1.0

    def ranks(vals: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mean_x = sum(rx) / n
    mean_y = sum(ry) / n
    num = sum((rx[i] - mean_x) * (ry[i] - mean_y) for i in range(n))
    den_x = sum((rx[i] - mean_x) ** 2 for i in range(n)) ** 0.5
    den_y = sum((ry[i] - mean_y) ** 2 for i in range(n)) ** 0.5
    if den_x == 0.0 or den_y == 0.0:
        return 1.0 if xs == ys else 0.0
    return num / (den_x * den_y)


def resolve_bams(
    sample_dir: Path, sample_id: str
) -> Tuple[Path, Path]:
    clara = sample_dir / ALIGN_PARABRICKS / f"{sample_id}.bam"
    mojo = sample_dir / ALIGN_MOJO / f"{sample_id}.bam"
    return clara, mojo


def compare(
    *,
    sample_dir: Path,
    sample_id: str,
    max_delta: float,
    min_idxstats_spearman: float,
    max_cross_chr_rate: float = 0.002,
    max_cross_chr_ratio: float | None = 2.5,
    max_dup_rate_delta: float = 0.02,
    clara_wall_s: float | None = None,
    mojo_wall_s: float | None = None,
    max_wall_ratio: float | None = None,
    check_dup_mate_consistency: bool = False,
) -> Dict[str, Any]:
    clara_bam, mojo_bam = resolve_bams(sample_dir, sample_id)
    for bam in (clara_bam, mojo_bam):
        if not bam.is_file():
            raise FileNotFoundError(f"missing BAM: {bam}")
        bai = Path(str(bam) + ".bai")
        if not bai.is_file():
            # try .bam.bai already covered; also csi
            subprocess.run(
                ["samtools", "index", str(bam)], check=False, capture_output=True
            )

    f_clara = _run_flagstat(clara_bam)
    f_mojo = _run_flagstat(mojo_bam)
    delta = abs(f_clara["mapped_rate"] - f_mojo["mapped_rate"])

    idx_clara = _canonicalize_bwameth_idxstats(_idxstats_counts(clara_bam))
    idx_mojo = _canonicalize_bwameth_idxstats(_idxstats_counts(mojo_bam))
    # Gate on primary assembly contigs (1–22, X, Y, MT). Alt/decoy/random
    # contigs are sparse on 100k smokes and dominate all-contig Spearman noise
    # without reflecting WGBS science concordance.
    primary = {str(i) for i in range(1, 23)} | {"X", "Y", "MT", "chrM", "chrX", "chrY"}
    primary |= {f"chr{i}" for i in range(1, 23)}
    chroms_all = sorted(set(idx_clara) | set(idx_mojo))
    chroms = [c for c in chroms_all if c in primary]
    if len(chroms) < 2:
        chroms = chroms_all
    xs = [float(idx_clara.get(c, 0)) for c in chroms]
    ys = [float(idx_mojo.get(c, 0)) for c in chroms]
    spearman = _spearman(xs, ys) if chroms else 1.0
    xs_all = [float(idx_clara.get(c, 0)) for c in chroms_all]
    ys_all = [float(idx_mojo.get(c, 0)) for c in chroms_all]
    spearman_all = _spearman(xs_all, ys_all) if chroms_all else 1.0

    clara_dup_count = int(f_clara.get("duplicates", 0))
    mojo_dup_count = int(f_mojo.get("duplicates", 0))
    clara_dup_rate = float(
        f_clara.get("duplicate_rate", clara_dup_count / f_clara["total"])
    )
    mojo_dup_rate = float(
        f_mojo.get("duplicate_rate", mojo_dup_count / f_mojo["total"])
    )
    dup_rate_delta = abs(clara_dup_rate - mojo_dup_rate)

    clara_diff_chr = int(f_clara.get("diff_chr", 0))
    mojo_diff_chr = int(f_mojo.get("diff_chr", 0))
    clara_cross_rate = float(
        f_clara.get("cross_chr_rate", clara_diff_chr / f_clara["total"])
    )
    mojo_cross_rate = float(
        f_mojo.get("cross_chr_rate", mojo_diff_chr / f_mojo["total"])
    )
    clara_pp_rate = float(
        f_clara.get(
            "properly_paired_rate",
            int(f_clara.get("properly_paired", 0)) / f_clara["total"],
        )
    )
    mojo_pp_rate = float(
        f_mojo.get(
            "properly_paired_rate",
            int(f_mojo.get("properly_paired", 0)) / f_mojo["total"],
        )
    )

    mapped_pass = delta <= max_delta
    idx_pass = spearman >= min_idxstats_spearman
    cross_chr_pass = mojo_cross_rate <= max_cross_chr_rate
    if cross_chr_pass and max_cross_chr_ratio is not None and clara_diff_chr > 0:
        cross_chr_pass = mojo_diff_chr <= max(
            100.0, clara_diff_chr * max_cross_chr_ratio
        )
    dup_present = (clara_dup_count > 0) or (mojo_dup_count > 0)
    dup_pass = (not dup_present) or (dup_rate_delta <= max_dup_rate_delta)

    gates: Dict[str, bool] = {
        "mapped_rate": mapped_pass,
        "idxstats_spearman": idx_pass,
        "cross_chr_mates": cross_chr_pass,
        "duplicate_rate": dup_pass,
    }

    wall_ratio: float | None = None
    if clara_wall_s is not None and mojo_wall_s is not None and clara_wall_s > 0:
        wall_ratio = mojo_wall_s / clara_wall_s
        if max_wall_ratio is not None:
            gates["wall_time"] = wall_ratio <= max_wall_ratio

    dup_mate_clara: Dict[str, int] | None = None
    dup_mate_mojo: Dict[str, int] | None = None
    if check_dup_mate_consistency:
        dup_mate_clara = _check_dup_mate_consistency(clara_bam)
        dup_mate_mojo = _check_dup_mate_consistency(mojo_bam)

    report: Dict[str, Any] = {
        "sampleId": sample_id,
        "sampleDir": str(sample_dir),
        "paths": {
            ALIGN_PARABRICKS: str(clara_bam),
            ALIGN_MOJO: str(mojo_bam),
        },
        "clara": {
            "mapped_rate": f_clara["mapped_rate"],
            "primary_mapped_rate": f_clara["primary_mapped_rate"],
            "total": f_clara["total"],
            "mapped": f_clara["mapped"],
            "duplicates": clara_dup_count,
            "duplicate_rate": clara_dup_rate,
            "diff_chr": clara_diff_chr,
            "cross_chr_rate": clara_cross_rate,
            "properly_paired_rate": clara_pp_rate,
            "end_to_end_wall_s": clara_wall_s,
            **({"dup_mate_consistency": dup_mate_clara} if dup_mate_clara else {}),
        },
        "mojo": {
            "mapped_rate": f_mojo["mapped_rate"],
            "primary_mapped_rate": f_mojo["primary_mapped_rate"],
            "total": f_mojo["total"],
            "mapped": f_mojo["mapped"],
            "duplicates": mojo_dup_count,
            "duplicate_rate": mojo_dup_rate,
            "diff_chr": mojo_diff_chr,
            "cross_chr_rate": mojo_cross_rate,
            "properly_paired_rate": mojo_pp_rate,
            "end_to_end_wall_s": mojo_wall_s,
            **({"dup_mate_consistency": dup_mate_mojo} if dup_mate_mojo else {}),
        },
        "abs_delta_mapped_rate": delta,
        "max_delta": max_delta,
        "abs_delta_duplicate_rate": dup_rate_delta,
        "max_dup_rate_delta": max_dup_rate_delta,
        "max_cross_chr_rate": max_cross_chr_rate,
        "max_cross_chr_ratio": max_cross_chr_ratio,
        "end_to_end_wall_s": {
            "clara": clara_wall_s,
            "mojo": mojo_wall_s,
            "wall_ratio": wall_ratio,
            "max_wall_ratio": max_wall_ratio,
        },
        "wall_ratio": wall_ratio,
        "idxstats_spearman": spearman,
        "idxstats_spearman_all_contigs": spearman_all,
        "idxstats_chroms": chroms,
        "min_idxstats_spearman": min_idxstats_spearman,
        "gates": gates,
        "pass": all(gates.values()),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--sample-dir",
        type=Path,
        required=True,
        help="Sample root containing align.linear.parabricks/ and align.linear.mojo/",
    )
    p.add_argument("--sample-id", required=True)
    p.add_argument(
        "--max-delta",
        type=float,
        default=0.02,
        help="Max |Δ| mapped_rate (default 0.02; use 0.005 for full-genome runs)",
    )
    p.add_argument(
        "--min-idxstats-spearman",
        type=float,
        default=0.95,
        help="Min Spearman on per-contig mapped counts (default 0.95)",
    )
    p.add_argument(
        "--max-cross-chr-rate",
        type=float,
        default=0.002,
        help="Max fraction of reads with mate mapped to a different chr (default 0.002)",
    )
    p.add_argument(
        "--max-cross-chr-ratio",
        type=float,
        default=2.5,
        help="Max Mojo/Clara cross-chr mate ratio when Clara > 0 (default 2.5)",
    )
    p.add_argument(
        "--max-dup-rate-delta",
        type=float,
        default=0.02,
        help="Max |Δ| duplicate rate vs Clara (default 0.02)",
    )
    p.add_argument(
        "--clara-wall-s",
        type=float,
        default=None,
        help="End-to-end Clara wall time in seconds (same clock as --mojo-wall-s)",
    )
    p.add_argument(
        "--mojo-wall-s",
        type=float,
        default=None,
        help="End-to-end Mojo wall time in seconds (same clock as --clara-wall-s)",
    )
    p.add_argument(
        "--max-wall-ratio",
        type=float,
        default=None,
        help="Optional max mojo_wall_s / clara_wall_s ratio gate",
    )
    p.add_argument(
        "--check-dup-mate-consistency",
        action="store_true",
        help="Scan mapped pairs via samtools view to report mate duplicate mismatches",
    )
    p.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Write report JSON (default: <sample-dir>/linear_parity_report.json)",
    )
    args = p.parse_args(argv)

    try:
        report = compare(
            sample_dir=args.sample_dir.resolve(),
            sample_id=args.sample_id,
            max_delta=args.max_delta,
            min_idxstats_spearman=args.min_idxstats_spearman,
            max_cross_chr_rate=args.max_cross_chr_rate,
            max_cross_chr_ratio=args.max_cross_chr_ratio,
            max_dup_rate_delta=args.max_dup_rate_delta,
            clara_wall_s=args.clara_wall_s,
            mojo_wall_s=args.mojo_wall_s,
            max_wall_ratio=args.max_wall_ratio,
            check_dup_mate_consistency=args.check_dup_mate_consistency,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    out = args.out_json or (args.sample_dir / "linear_parity_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {out}", file=sys.stderr)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
