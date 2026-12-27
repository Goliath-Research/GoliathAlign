#!/usr/bin/env python3
"""Ground-truth simulated WGBS accuracy benchmark & real WGBS evaluator.

Subcommands:
  simulate   Generate deterministic paired-end directional WGBS (OT/OB) reads
             with known coordinates, SNPs, 1-6 bp I/D indels, 3' adapter tails,
             PCR duplicates, and per-CpG ground-truth methylation beta values.
  evaluate   Score one or more BAMs (and optional GoliathExtractor bedGraphs)
             against a simulated truth directory: placement precision/recall,
             indel CIGAR recovery, adapter soft-clipping, empirical MAPQ
             calibration, duplicate F1, unconverted-reference NM compliance,
             and CpG methylation beta RMSE (overall + within 50 bp of indels).
  real-wgbs  Evaluate real WGBS BAMs (e.g. GSE261315 / SRR28293403) and
             optional GoliathExtractor bedGraphs without requiring synthetic
             truth coordinates. Never assumes HG002 methylation truth.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

TRUSEQ_ADAPTER = "AGATCGGAAGAGCACACGTCTGAACTCCAGTCACATCACGATCTCGTATGCCGTCTTCTGCTTG"
_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
_CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")
_BASES = ("A", "C", "G", "T")


def _revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def _load_fasta(path: Path, chroms: set[str] | None = None) -> Dict[str, str]:
    seqs: Dict[str, List[str]] = {}
    name: str | None = None
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                tok = line[1:].split()[0]
                name = tok if (chroms is None or tok in chroms) else None
                if name is not None:
                    seqs[name] = []
            elif name is not None:
                seqs[name].append(line.upper())
    return {k: "".join(v) for k, v in seqs.items()}


def _canon_chrom(name: str) -> str:
    if len(name) > 1 and name[0] in {"f", "r"} and name[1:].startswith("chr"):
        return name[1:]
    return name


def _parse_cigar(cigar: str) -> List[Tuple[int, str]]:
    if not cigar or cigar == "*":
        return []
    return [(int(n), op) for n, op in _CIGAR_RE.findall(cigar)]


def _cigar_ref_len(ops: List[Tuple[int, str]]) -> int:
    return sum(n for n, op in ops if op in {"M", "D", "N", "=", "X"})


def _cigar_query_len(ops: List[Tuple[int, str]]) -> int:
    return sum(n for n, op in ops if op in {"M", "I", "S", "=", "X"})


def _pearson(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def _spearman(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0

    def _ranks(vals: List[float]) -> List[float]:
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

    return _pearson(_ranks(xs), _ranks(ys))


def _compute_bam_nm(ref_seq: str, pos0: int, ops: List[Tuple[int, str]], seq: str) -> int:
    nm = 0
    rp = pos0
    qp = 0
    rlen = len(ref_seq)
    for n, op in ops:
        if op in {"M", "=", "X"}:
            for _ in range(n):
                if rp < 0 or rp >= rlen:
                    nm += 1
                else:
                    rb = ref_seq[rp]
                    qb = seq[qp]
                    if rb not in "ACGT" or qb not in "ACGT" or rb != qb:
                        nm += 1
                rp += 1
                qp += 1
        elif op == "I":
            nm += n
            qp += n
        elif op == "D":
            nm += n
            rp += n
        elif op == "S":
            qp += n
        elif op == "N":
            rp += n
    return nm


def _bisulfite_convert(
    seq: str,
    chrom: str,
    ref_positions: List[int | None],
    is_ob_strand: bool,
    cpg_beta: Dict[Tuple[str, int], float],
    conversion_rate: float,
    rng: random.Random,
) -> str:
    """Apply directional bisulfite conversion to a template strand fragment."""
    out = list(seq)
    target = "G" if is_ob_strand else "C"
    converted = "A" if is_ob_strand else "T"
    for i, base in enumerate(out):
        if base != target:
            continue
        pos = ref_positions[i]
        beta: float | None = None
        if pos is not None:
            cpg_pos = (pos - 1) if is_ob_strand else pos
            beta = cpg_beta.get((chrom, cpg_pos))
        if beta is not None:
            if rng.random() >= beta:
                out[i] = converted
        else:
            if rng.random() < conversion_rate:
                out[i] = converted
    return "".join(out)


def _mutate_fragment(
    ref_seq: str,
    frag_start: int,
    frag_len: int,
    snp_rate: float,
    indel_op: str,
    indel_len: int,
    indel_offset: int,
    rng: random.Random,
) -> Tuple[str, List[int | None], int]:
    """Build mutated genomic fragment + per-base reference coordinate map."""
    raw = ref_seq[frag_start : frag_start + frag_len]
    bases: List[str] = []
    coords: List[int | None] = []
    i = 0
    indel_ref_pos = -1
    while i < len(raw):
        if indel_op == "I" and i == indel_offset:
            indel_ref_pos = frag_start + i
            for _ in range(indel_len):
                bases.append(rng.choice(_BASES))
                coords.append(None)
        if indel_op == "D" and i == indel_offset:
            indel_ref_pos = frag_start + i
            i += indel_len
            continue
        b = raw[i]
        if b in "ACGT" and rng.random() < snp_rate:
            alts = [x for x in _BASES if x != b]
            b = rng.choice(alts)
        bases.append(b)
        coords.append(frag_start + i)
        i += 1
    return "".join(bases), coords, indel_ref_pos


def _select_target_windows(
    usable: Dict[str, str],
    n_windows: int,
    window_bp: int,
    rng: random.Random,
) -> List[Tuple[str, int, int]]:
    """Deterministically pick non-N, CpG-bearing genomic windows across contigs."""
    chrom_names = sorted(usable.keys())
    if n_windows <= 0 or not chrom_names:
        return []
    candidates: List[Tuple[str, int, int]] = []
    # Distribute windows across contigs proportionally (at least 1 per contig up to n_windows).
    per_chrom: Dict[str, int] = {c: 0 for c in chrom_names}
    total_len = sum(len(usable[c]) for c in chrom_names)
    remaining = n_windows
    for c in chrom_names:
        if remaining <= 0:
            break
        share = max(1, int(round(n_windows * len(usable[c]) / total_len)))
        take = min(share, remaining)
        per_chrom[c] = take
        remaining -= take
    idx_c = 0
    while remaining > 0:
        per_chrom[chrom_names[idx_c % len(chrom_names)]] += 1
        remaining -= 1
        idx_c += 1

    for chrom in chrom_names:
        want = per_chrom[chrom]
        if want <= 0:
            continue
        seq = usable[chrom]
        clen = len(seq)
        wlen = min(window_bp, max(600, clen - 40))
        max_start = clen - wlen - 10
        if max_start <= 10:
            candidates.append((chrom, 0, clen))
            continue
        chosen_starts: List[int] = []
        for slot in range(want):
            # Spread slots across the contig, retrying near each slot to avoid N-gaps.
            anchor = 10 + int((slot + 0.5) * max_start / want)
            best_s = -1
            for attempt in range(20):
                offset = 0 if attempt == 0 else rng.randint(-max(100, wlen), max(100, wlen))
                cand = max(10, min(max_start, anchor + offset))
                win = seq[cand : cand + wlen]
                if win.count("N") <= wlen * 0.02 and win.count("CG") >= 10:
                    if all(abs(cand - prev) >= wlen // 2 for prev in chosen_starts):
                        best_s = cand
                        break
            if best_s < 0:
                best_s = max(10, min(max_start, anchor))
            chosen_starts.append(best_s)
            candidates.append((chrom, best_s, best_s + wlen))
    return candidates


def simulate(
    *,
    ref_path: Path,
    out_dir: Path,
    n_pairs: int,
    read_len: int = 150,
    seed: int = 42,
    chroms: List[str] | None = None,
    insert_mean: float = 380.0,
    insert_sd: float = 80.0,
    snp_rate: float = 0.001,
    indel_rate: float = 0.05,
    adapter_rate: float = 0.10,
    short_frag_rate: float = 0.15,
    dup_rate: float = 0.10,
    conversion_rate: float = 0.995,
    seq_err_rate: float = 0.002,
    target_windows: int | None = None,
    window_bp: int = 50_000,
    whole_genome: bool = False,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    chrom_filter = set(chroms) if chroms else None
    ref = _load_fasta(ref_path, chrom_filter)
    usable = {
        c: s
        for c, s in ref.items()
        if len(s) >= max(read_len * 2 + 200, 600) and (s.count("A") + s.count("C") + s.count("G") + s.count("T")) > len(s) * 0.5
    }
    if not usable:
        raise ValueError(f"No usable contigs in {ref_path}")

    total_usable_bp = sum(len(s) for s in usable.values())
    if whole_genome:
        eff_windows = 0
    elif target_windows is None:
        eff_windows = 20 if total_usable_bp > 50_000_000 else 0
    else:
        eff_windows = max(0, target_windows)

    windows = _select_target_windows(usable, eff_windows, window_bp, rng)
    out_dir.mkdir(parents=True, exist_ok=True)
    beta_levels = (0.0, 0.25, 0.50, 0.75, 1.0)
    cpg_beta: Dict[Tuple[str, int], float] = {}
    if windows:
        for chrom, w_start, w_end in windows:
            seq = usable[chrom]
            idx = w_start
            while True:
                idx = seq.find("CG", idx, w_end)
                if idx < 0:
                    break
                cpg_beta[(chrom, idx)] = rng.choice(beta_levels)
                idx += 1
    else:
        for chrom, seq in sorted(usable.items()):
            idx = 0
            while True:
                idx = seq.find("CG", idx)
                if idx < 0:
                    break
                cpg_beta[(chrom, idx)] = rng.choice(beta_levels)
                idx += 1

    chrom_names = sorted(usable.keys())
    chrom_weights = [len(usable[c]) for c in chrom_names]
    win_weights = [max(1, w_end - w_start) for _c, w_start, w_end in windows]

    r1_path = out_dir / "R1.fastq.gz"
    r2_path = out_dir / "R2.fastq.gz"
    truth_reads_path = out_dir / "read_truth.tsv"
    truth_cpg_path = out_dir / "cpg_truth.tsv"

    records_for_dup: List[Tuple[str, str, str, str, str, int, str, int, str, int, int, int, int, int]] = []
    n_indel_reads = 0
    n_adapter_reads = 0
    n_short_frag_pairs = 0
    n_dup_pairs = 0
    indel_cpg_positions: set[Tuple[str, int]] = set()

    def _apply_seq_err(seq: str) -> Tuple[str, str]:
        chars = list(seq)
        quals: List[str] = []
        n = len(chars)
        for i, b in enumerate(chars):
            # Mild 3' quality decay
            phred = 37 if i < int(n * 0.7) else max(18, 37 - (i - int(n * 0.7)) // 2)
            if rng.random() < seq_err_rate:
                alts = [x for x in _BASES if x != b]
                chars[i] = rng.choice(alts)
                phred = min(phred, 20)
            quals.append(chr(phred + 33))
        return "".join(chars), "".join(quals)

    with (
        gzip.open(r1_path, "wt", encoding="utf-8") as fq1,
        gzip.open(r2_path, "wt", encoding="utf-8") as fq2,
        open(truth_reads_path, "w", encoding="utf-8") as tr_fh,
    ):
        tr_fh.write(
            "qname\tmate\tchrom\tpos0\tstrand\tindel_op\tindel_len\tadapter_len\tis_dup\torig_pair_id\tindel_ref_pos\tis_short_frag\n"
        )
        for pid in range(n_pairs):
            qname = f"sim_{pid:06d}"
            is_dup = (pid > 0) and bool(records_for_dup) and (rng.random() < dup_rate)
            if is_dup:
                (
                    chrom,
                    r1_seq_raw,
                    r2_seq_raw,
                    strand,
                    r1_indel,
                    r1_ilen,
                    r2_indel,
                    r2_ilen,
                    _orig_qn,
                    r1_pos0,
                    r2_pos0,
                    r1_adapter_len,
                    r2_adapter_len,
                    is_short_i,
                ) = rng.choice(records_for_dup)
                r1_s, r1_q = _apply_seq_err(r1_seq_raw)
                r2_s, r2_q = _apply_seq_err(r2_seq_raw)
                fq1.write(f"@{qname}\n{r1_s}\n+\n{r1_q}\n")
                fq2.write(f"@{qname}\n{r2_s}\n+\n{r2_q}\n")
                tr_fh.write(
                    f"{qname}\t1\t{chrom}\t{r1_pos0}\t{strand}\t{r1_indel}\t{r1_ilen}\t{r1_adapter_len}\t1\t{_orig_qn}\t-1\t{is_short_i}\n"
                )
                tr_fh.write(
                    f"{qname}\t2\t{chrom}\t{r2_pos0}\t{strand}\t{r2_indel}\t{r2_ilen}\t{r2_adapter_len}\t1\t{_orig_qn}\t-1\t{is_short_i}\n"
                )
                n_dup_pairs += 1
                continue

            if windows:
                chrom, w_start, w_end = rng.choices(windows, weights=win_weights, k=1)[0]
            else:
                chrom = rng.choices(chrom_names, weights=chrom_weights, k=1)[0]
                w_start = 10
                w_end = len(usable[chrom]) - 10
            cseq = usable[chrom]
            clen = len(cseq)
            span_len = w_end - w_start
            is_short_frag = rng.random() < short_frag_rate
            if is_short_frag:
                short_lo = min(95, max(50, read_len - 55))
                short_hi = max(short_lo, read_len - 5)
                frag_len = rng.randint(short_lo, short_hi)
                n_short_frag_pairs += 1
            else:
                frag_len = int(round(rng.gauss(insert_mean, insert_sd)))
                min_frag = max(read_len + 20, 180)
                max_frag = min(800, span_len - 20)
                if max_frag <= min_frag:
                    frag_len = min(span_len - 20, read_len + 20)
                else:
                    frag_len = max(min_frag, min(max_frag, frag_len))
            start_lo = max(10, w_start)
            start_hi = min(clen - frag_len - 10, w_end - frag_len)
            if start_hi <= start_lo:
                start_lo = 10
                start_hi = max(10, clen - frag_len - 10)
            frag_start = start_lo
            for _ in range(25):
                cand = rng.randint(start_lo, start_hi)
                win = cseq[cand : cand + frag_len]
                if win.count("N") <= frag_len * 0.05:
                    frag_start = cand
                    break

            is_ob = rng.random() < 0.5
            strand = "OB" if is_ob else "OT"
            indel_op = "none"
            indel_len = 0
            indel_offset = -1
            if (not is_short_frag) and rng.random() < indel_rate:
                indel_op = rng.choice(("I", "D"))
                indel_len = rng.randint(1, 6)
                indel_offset = rng.randint(25, max(26, min(frag_len, read_len) - 30))

            mut_frag, coord_map, indel_ref_pos = _mutate_fragment(
                cseq, frag_start, frag_len, snp_rate, indel_op, indel_len, indel_offset, rng
            )
            if not is_short_frag and len(mut_frag) < read_len:
                continue

            if indel_ref_pos >= 0:
                for p in range(max(0, indel_ref_pos - 50), min(clen, indel_ref_pos + 51)):
                    if (chrom, p) in cpg_beta:
                        indel_cpg_positions.add((chrom, p))

            bs_frag = _bisulfite_convert(
                mut_frag, chrom, coord_map, is_ob, cpg_beta, conversion_rate, rng
            )
            if is_short_frag:
                # Bilateral 3' TruSeq adapter read-through when insert < read_len.
                r1_adapter_len = max(0, read_len - len(bs_frag))
                r2_adapter_len = max(0, read_len - len(bs_frag))
                n_adapter_reads += 1
                keep_len = len(bs_frag)
                if is_ob:
                    r1_body = _revcomp(bs_frag)
                    r2_body = bs_frag
                    r1_pos0 = frag_start
                    r2_pos0 = frag_start
                else:
                    r1_body = bs_frag
                    r2_body = _revcomp(bs_frag)
                    r1_pos0 = frag_start
                    r2_pos0 = frag_start
                r1_raw = r1_body + TRUSEQ_ADAPTER[:r1_adapter_len]
                r2_raw = r2_body + TRUSEQ_ADAPTER[:r2_adapter_len]
            else:
                r1_adapter_len = 0
                r2_adapter_len = 0
                if rng.random() < adapter_rate:
                    r1_adapter_len = rng.randint(15, 45)
                    n_adapter_reads += 1
                keep_len = read_len - r1_adapter_len
                if is_ob:
                    r1_body = _revcomp(bs_frag[len(bs_frag) - keep_len :])
                    r2_body = bs_frag[:read_len]
                    r1_pos0 = frag_start + frag_len - keep_len
                    r2_pos0 = frag_start
                else:
                    r1_body = bs_frag[:keep_len]
                    r2_body = _revcomp(bs_frag[len(bs_frag) - read_len :])
                    r1_pos0 = frag_start
                    r2_pos0 = frag_start + frag_len - read_len
                r1_raw = r1_body + (TRUSEQ_ADAPTER[:r1_adapter_len] if r1_adapter_len else "")
                r2_raw = r2_body

            if indel_op != "none":
                n_indel_reads += 1

            r1_s, r1_q = _apply_seq_err(r1_raw)
            r2_s, r2_q = _apply_seq_err(r2_raw)
            fq1.write(f"@{qname}\n{r1_s}\n+\n{r1_q}\n")
            fq2.write(f"@{qname}\n{r2_s}\n+\n{r2_q}\n")

            r1_indel = indel_op if (not is_ob and indel_offset < keep_len and not is_short_frag) else "none"
            r2_indel = indel_op if (is_ob and indel_offset < read_len and not is_short_frag) else "none"
            r1_ilen = indel_len if r1_indel != "none" else 0
            r2_ilen = indel_len if r2_indel != "none" else 0
            is_short_i = 1 if is_short_frag else 0
            tr_fh.write(
                f"{qname}\t1\t{chrom}\t{r1_pos0}\t{strand}\t{r1_indel}\t{r1_ilen}\t{r1_adapter_len}\t0\t{qname}\t{indel_ref_pos if r1_indel != 'none' else -1}\t{is_short_i}\n"
            )
            tr_fh.write(
                f"{qname}\t2\t{chrom}\t{r2_pos0}\t{strand}\t{r2_indel}\t{r2_ilen}\t{r2_adapter_len}\t0\t{qname}\t{indel_ref_pos if r2_indel != 'none' else -1}\t{is_short_i}\n"
            )
            records_for_dup.append(
                (chrom, r1_raw, r2_raw, strand, r1_indel, r1_ilen, r2_indel, r2_ilen, qname, r1_pos0, r2_pos0, r1_adapter_len, r2_adapter_len, is_short_i)
            )

    with open(truth_cpg_path, "w", encoding="utf-8") as cfh:
        cfh.write("chrom\tpos0\ttrue_beta\tnear_indel\n")
        for (chrom, pos0), beta in sorted(cpg_beta.items()):
            near = 1 if (chrom, pos0) in indel_cpg_positions else 0
            cfh.write(f"{chrom}\t{pos0}\t{beta:.4f}\t{near}\n")

    manifest: Dict[str, Any] = {
        "ref_path": str(ref_path),
        "n_pairs": n_pairs,
        "read_len": read_len,
        "seed": seed,
        "chroms": chrom_names,
        "insert_mean": insert_mean,
        "insert_sd": insert_sd,
        "snp_rate": snp_rate,
        "indel_rate": indel_rate,
        "adapter_rate": adapter_rate,
        "dup_rate": dup_rate,
        "conversion_rate": conversion_rate,
        "seq_err_rate": seq_err_rate,
        "n_cpg_truth": len(cpg_beta),
        "n_indel_pairs": n_indel_reads,
        "n_adapter_pairs": n_adapter_reads,
        "n_short_frag_pairs": n_short_frag_pairs,
        "n_dup_pairs": n_dup_pairs,
        "n_indel_window_cpgs": len(indel_cpg_positions),
        "target_windows": [
            {"chrom": c, "start": s, "end": e} for c, s, e in windows
        ],
        "window_bp": window_bp if windows else 0,
        "files": {
            "r1": str(r1_path),
            "r2": str(r2_path),
            "read_truth": str(truth_reads_path),
            "cpg_truth": str(truth_cpg_path),
        },
    }
    (out_dir / "truth_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _load_read_truth(path: Path) -> Dict[Tuple[str, int], Dict[str, Any]]:
    truth: Dict[Tuple[str, int], Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as fh:
        header = fh.readline()
        _ = header
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 10:
                continue
            truth[(p[0], int(p[1]))] = {
                "chrom": p[2],
                "pos0": int(p[3]),
                "strand": p[4],
                "indel_op": p[5],
                "indel_len": int(p[6]),
                "adapter_len": int(p[7]),
                "is_dup": p[8] == "1",
                "orig_pair_id": p[9],
                "indel_ref_pos": int(p[10]) if len(p) > 10 else -1,
                "is_short_frag": (p[11] == "1") if len(p) > 11 else False,
            }
    return truth


def _load_cpg_truth(path: Path) -> Dict[Tuple[str, int], Tuple[float, bool]]:
    out: Dict[Tuple[str, int], Tuple[float, bool]] = {}
    with open(path, "r", encoding="utf-8") as fh:
        _ = fh.readline()
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            near = (p[3] == "1") if len(p) > 3 else False
            out[(p[0], int(p[1]))] = (float(p[2]), near)
    return out


def _mapq_bin(mq: int) -> str:
    if mq >= 60:
        return "60"
    if mq >= 40:
        return "40-59"
    if mq >= 20:
        return "20-39"
    if mq >= 1:
        return "1-19"
    return "0"


def _load_bedgraph(path: Path) -> Dict[Tuple[str, int], Tuple[float, int]]:
    out: Dict[Tuple[str, int], Tuple[float, int]] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line or line.startswith("track") or line.startswith("#"):
                continue
            p = line.strip().split("\t")
            if len(p) < 6:
                continue
            chrom = _canon_chrom(p[0])
            pos0 = int(p[1])
            pct = float(p[3])
            meth = int(p[4])
            unmeth = int(p[5])
            cov = meth + unmeth
            if cov > 0:
                out[(chrom, pos0)] = (pct / 100.0, cov)
    return out


def _iter_sam_records(bam: Path, max_reads: int | None = None):
    proc = subprocess.Popen(
        ["samtools", "view", "-F", "2304", str(bam)],
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert proc.stdout is not None
    count = 0
    for line in proc.stdout:
        if not line:
            continue
        yield line.rstrip("\n").split("\t")
        count += 1
        if max_reads is not None and count >= max_reads:
            break
    proc.stdout.close()
    proc.wait()


def _beta_stats(
    observed: Dict[Tuple[str, int], Tuple[float, int]],
    truth: Dict[Tuple[str, int], Tuple[float, bool]],
    min_cov: int = 5,
    only_near_indel: bool = False,
) -> Dict[str, Any]:
    xs: List[float] = []
    ys: List[float] = []
    for key, (obs_b, cov) in observed.items():
        if cov < min_cov:
            continue
        t = truth.get(key)
        if t is None:
            continue
        t_beta, near = t
        if only_near_indel and not near:
            continue
        xs.append(t_beta)
        ys.append(obs_b)
    n = len(xs)
    if n == 0:
        return {
            "n_cpgs": 0,
            "beta_rmse": None,
            "beta_mae": None,
            "beta_bias": None,
            "beta_pearson_r": None,
            "beta_spearman_r": None,
        }
    diffs = [ys[i] - xs[i] for i in range(n)]
    rmse = math.sqrt(sum(d * d for d in diffs) / n)
    mae = sum(abs(d) for d in diffs) / n
    bias = sum(diffs) / n
    return {
        "n_cpgs": n,
        "beta_rmse": rmse,
        "beta_mae": mae,
        "beta_bias": bias,
        "beta_pearson_r": _pearson(xs, ys),
        "beta_spearman_r": _spearman(xs, ys),
    }


def evaluate_bam(
    *,
    label: str,
    bam: Path,
    ref: Dict[str, str],
    read_truth: Dict[Tuple[str, int], Dict[str, Any]],
    cpg_truth: Dict[Tuple[str, int], Tuple[float, bool]],
    bedgraph_path: Path | None = None,
    min_cov: int = 5,
) -> Dict[str, Any]:
    total = len(read_truth)
    mapped = 0
    proper = 0
    exact_pos = 0
    within_5 = 0
    wrong_chrom = 0
    wrong_strand = 0

    indel_total = 0
    indel_placed_5 = 0
    indel_op_ok = 0
    indel_len_ok = 0

    adapter_total = 0
    adapter_placed_5 = 0
    adapter_clipped = 0

    short_total = 0
    short_placed_5 = 0
    short_proper = 0

    dup_tp = dup_fp = dup_fn = 0
    cigar_qlen_err = 0
    nm_present = 0
    nm_exact = 0

    mapq_bins: Dict[str, List[int]] = {
        k: [0, 0] for k in ("60", "40-59", "20-39", "1-19", "0")
    }
    pair_dups: Dict[str, Dict[int, int]] = {}
    cpg_counts: Dict[Tuple[str, int], List[int]] = defaultdict(lambda: [0, 0])

    for parts in _iter_sam_records(bam):
        if len(parts) < 11:
            continue
        qname = parts[0]
        flag = int(parts[1])
        chrom = _canon_chrom(parts[2])
        pos0 = int(parts[3]) - 1
        mapq = int(parts[4])
        cigar = parts[5]
        seq = parts[9].upper()
        mate = 1 if (flag & 0x40) else 2 if (flag & 0x80) else 1
        tr = read_truth.get((qname, mate))
        if tr is None:
            continue

        is_mapped = (flag & 0x4) == 0 and chrom != "*"
        is_dup_flag = (flag & 0x400) != 0
        if is_dup_flag and tr["is_dup"]:
            dup_tp += 1
        elif is_dup_flag and not tr["is_dup"]:
            dup_fp += 1
        elif (not is_dup_flag) and tr["is_dup"]:
            dup_fn += 1

        if tr["indel_op"] != "none":
            indel_total += 1
        if tr["adapter_len"] > 0:
            adapter_total += 1
        if tr.get("is_short_frag"):
            short_total += 1

        if not is_mapped:
            continue
        mapped += 1
        if flag & 0x2:
            proper += 1

        pair_dups.setdefault(qname, {})[mate] = 1 if is_dup_flag else 0

        ops = _parse_cigar(cigar)
        if _cigar_query_len(ops) != len(seq) and seq != "*":
            cigar_qlen_err += 1

        nm_val: int | None = None
        for tag in parts[11:]:
            if tag.startswith("NM:i:"):
                nm_val = int(tag[5:])
                break
        if nm_val is not None:
            nm_present += 1
            rseq = ref.get(chrom)
            if rseq is not None and seq != "*":
                if _compute_bam_nm(rseq, pos0, ops, seq) == nm_val:
                    nm_exact += 1

        exp_chrom = tr["chrom"]
        exp_pos = tr["pos0"]
        exp_rev = (tr["strand"] == "OT" and mate == 2) or (tr["strand"] == "OB" and mate == 1)
        got_rev = (flag & 0x10) != 0

        placed_ok = False
        if chrom != exp_chrom:
            wrong_chrom += 1
        else:
            if got_rev != exp_rev:
                wrong_strand += 1
            dist = abs(pos0 - exp_pos)
            if dist == 0:
                exact_pos += 1
            if dist <= 5:
                within_5 += 1
                placed_ok = True

        mb = _mapq_bin(mapq)
        mapq_bins[mb][0] += 1
        if not placed_ok:
            mapq_bins[mb][1] += 1

        if tr["indel_op"] != "none" and placed_ok:
            indel_placed_5 += 1
            want_op = tr["indel_op"]
            want_len = tr["indel_len"]
            has_op = any(op == want_op for _, op in ops)
            has_len = any(op == want_op and n == want_len for n, op in ops)
            if has_op:
                indel_op_ok += 1
            if has_len:
                indel_len_ok += 1

        if tr["adapter_len"] > 0 and placed_ok:
            adapter_placed_5 += 1
            if any(op == "S" and n >= max(1, tr["adapter_len"] - 5) for n, op in ops):
                adapter_clipped += 1
        if tr.get("is_short_frag") and placed_ok:
            short_placed_5 += 1
            if flag & 0x2:
                short_proper += 1

        # Direct CpG pileup (non-duplicate, MAPQ >= 10)
        if (not is_dup_flag) and mapq >= 10 and seq != "*":
            rp = pos0
            qp = 0
            for n, op in ops:
                if op in {"M", "=", "X"}:
                    for _ in range(n):
                        key_ot = (chrom, rp)
                        key_ob = (chrom, rp - 1)
                        if (not got_rev) and key_ot in cpg_truth:
                            b = seq[qp]
                            if b == "C":
                                cpg_counts[key_ot][0] += 1
                            elif b == "T":
                                cpg_counts[key_ot][1] += 1
                        elif got_rev and key_ob in cpg_truth:
                            b = seq[qp]
                            if b == "G":
                                cpg_counts[key_ob][0] += 1
                            elif b == "A":
                                cpg_counts[key_ob][1] += 1
                        rp += 1
                        qp += 1
                elif op == "I" or op == "S":
                    qp += n
                elif op == "D" or op == "N":
                    rp += n

    dup_inconsistent = sum(
        1 for md in pair_dups.values() if 1 in md and 2 in md and md[1] != md[2]
    )
    dup_prec = dup_tp / (dup_tp + dup_fp) if (dup_tp + dup_fp) > 0 else 1.0
    dup_rec = dup_tp / (dup_tp + dup_fn) if (dup_tp + dup_fn) > 0 else 1.0
    dup_f1 = (2 * dup_prec * dup_rec / (dup_prec + dup_rec)) if (dup_prec + dup_rec) > 0 else 0.0

    obs_pileup: Dict[Tuple[str, int], Tuple[float, int]] = {}
    for k, (m_cnt, u_cnt) in cpg_counts.items():
        cov = m_cnt + u_cnt
        if cov > 0:
            obs_pileup[k] = (m_cnt / cov, cov)

    mapq_cal: Dict[str, Any] = {}
    for bname, (cnt, errs) in mapq_bins.items():
        err_rate = (errs / cnt) if cnt > 0 else None
        emp_q = (
            None
            if err_rate is None
            else (60.0 if err_rate == 0.0 else min(60.0, -10.0 * math.log10(err_rate)))
        )
        mapq_cal[bname] = {
            "count": cnt,
            "errors": errs,
            "empirical_error_rate": err_rate,
            "empirical_phred_q": emp_q,
        }

    result: Dict[str, Any] = {
        "label": label,
        "bam": str(bam),
        "total_truth_reads": total,
        "mapped_rate": (mapped / total) if total else 0.0,
        "exact_pos_recall": (exact_pos / total) if total else 0.0,
        "within_5bp_recall": (within_5 / total) if total else 0.0,
        "within_5bp_precision": (within_5 / mapped) if mapped else 0.0,
        "wrong_chrom_rate": (wrong_chrom / mapped) if mapped else 0.0,
        "wrong_strand_rate": (wrong_strand / mapped) if mapped else 0.0,
        "proper_pair_rate": (proper / total) if total else 0.0,
        "indel": {
            "total": indel_total,
            "placed_within_5bp_rate": (indel_placed_5 / indel_total) if indel_total else None,
            "cigar_op_recovered_rate": (indel_op_ok / indel_total) if indel_total else None,
            "exact_len_recovered_rate": (indel_len_ok / indel_total) if indel_total else None,
        },
        "adapter": {
            "total": adapter_total,
            "placed_within_5bp_rate": (adapter_placed_5 / adapter_total) if adapter_total else None,
            "softclip_recovered_rate": (adapter_clipped / adapter_total) if adapter_total else None,
        },
        "short_fragment": {
            "total": short_total,
            "placed_within_5bp_rate": (short_placed_5 / short_total) if short_total else None,
            "proper_pair_rate": (short_proper / short_total) if short_total else None,
        },
        "duplicates": {
            "tp": dup_tp,
            "fp": dup_fp,
            "fn": dup_fn,
            "precision": dup_prec,
            "recall": dup_rec,
            "f1": dup_f1,
            "mate_inconsistent_pairs": dup_inconsistent,
        },
        "bam_compliance": {
            "cigar_qlen_errors": cigar_qlen_err,
            "nm_tag_present_rate": (nm_present / mapped) if mapped else 0.0,
            "nm_tag_exact_match_rate": (nm_exact / nm_present) if nm_present else 0.0,
        },
        "mapq_calibration": mapq_cal,
        "methylation_pileup": _beta_stats(obs_pileup, cpg_truth, min_cov=min_cov, only_near_indel=False),
        "methylation_indel_window": _beta_stats(obs_pileup, cpg_truth, min_cov=min_cov, only_near_indel=True),
    }
    if bedgraph_path is not None:
        bg = _load_bedgraph(bedgraph_path)
        result["methylation_extractor"] = _beta_stats(bg, cpg_truth, min_cov=min_cov, only_near_indel=False)
    return result


def evaluate_real_wgbs(
    *,
    ref_path: Path,
    bams: List[Tuple[str, Path]],
    bedgraphs: Dict[str, Path],
    max_reads: int = 100_000,
    min_cov: int = 10,
) -> Dict[str, Any]:
    ref = _load_fasta(ref_path)
    entries: List[Dict[str, Any]] = []
    bg_data: Dict[str, Dict[Tuple[str, int], Tuple[float, int]]] = {}

    for label, bam in bams:
        proc = subprocess.run(
            ["samtools", "flagstat", str(bam)],
            capture_output=True,
            text=True,
            check=True,
        )
        total = mapped = dups = pp = diff_chr = 0
        for line in proc.stdout.splitlines():
            sp = line.split()
            if not sp:
                continue
            try:
                n = int(sp[0])
            except ValueError:
                continue
            if "in total" in line:
                total = n
            elif "mapped (" in line and "primary" not in line:
                mapped = n
            elif "duplicates" in line and "primary" not in line:
                dups = n
            elif "properly paired (" in line:
                pp = n
            elif "with mate mapped to a different chr" in line and "mapQ>=5" not in line:
                diff_chr = n

        sampled = 0
        indel_reads = 0
        nm_present = 0
        nm_exact = 0
        for parts in _iter_sam_records(bam, max_reads=max_reads):
            if len(parts) < 11:
                continue
            flag = int(parts[1])
            chrom = _canon_chrom(parts[2])
            if (flag & 0x4) != 0 or chrom == "*":
                continue
            sampled += 1
            pos0 = int(parts[3]) - 1
            ops = _parse_cigar(parts[5])
            if any(op in {"I", "D"} for _, op in ops):
                indel_reads += 1
            nm_val = None
            for tag in parts[11:]:
                if tag.startswith("NM:i:"):
                    nm_val = int(tag[5:])
                    break
            if nm_val is not None:
                nm_present += 1
                rseq = ref.get(chrom)
                if rseq is not None and parts[9] != "*":
                    if _compute_bam_nm(rseq, pos0, ops, parts[9].upper()) == nm_val:
                        nm_exact += 1

        entry: Dict[str, Any] = {
            "label": label,
            "bam": str(bam),
            "total": total,
            "mapped_rate": (mapped / total) if total else 0.0,
            "properly_paired_rate": (pp / total) if total else 0.0,
            "duplicate_rate": (dups / total) if total else 0.0,
            "cross_chr_rate": (diff_chr / total) if total else 0.0,
            "sampled_mapped": sampled,
            "indel_cigar_rate": (indel_reads / sampled) if sampled else 0.0,
            "nm_exact_match_rate": (nm_exact / nm_present) if nm_present else 0.0,
        }
        bg_path = bedgraphs.get(label)
        if bg_path is not None:
            bg = _load_bedgraph(bg_path)
            bg_data[label] = bg
            betas = sorted(b for b, c in bg.values() if c >= min_cov)
            n_b = len(betas)
            if n_b > 0:
                entry["bedgraph"] = {
                    "cpgs_ge_min_cov": n_b,
                    "mean_beta": sum(betas) / n_b,
                    "median_beta": betas[n_b // 2],
                    "frac_unmethylated_le_0_1": sum(1 for b in betas if b <= 0.1) / n_b,
                    "frac_methylated_ge_0_9": sum(1 for b in betas if b >= 0.9) / n_b,
                }
        entries.append(entry)

    pairwise: List[Dict[str, Any]] = []
    bg_labels = sorted(bg_data.keys())
    for i in range(len(bg_labels)):
        for j in range(i + 1, len(bg_labels)):
            la, lb = bg_labels[i], bg_labels[j]
            ba, bb = bg_data[la], bg_data[lb]
            shared = [k for k in ba if k in bb and ba[k][1] >= min_cov and bb[k][1] >= min_cov]
            xs = [ba[k][0] for k in shared]
            ys = [bb[k][0] for k in shared]
            rmse = (
                math.sqrt(sum((xs[k] - ys[k]) ** 2 for k in range(len(shared))) / len(shared))
                if shared
                else None
            )
            pairwise.append(
                {
                    "a": la,
                    "b": lb,
                    "shared_cpgs": len(shared),
                    "rmse": rmse,
                    "pearson_r": _pearson(xs, ys) if len(shared) >= 2 else None,
                    "spearman_r": _spearman(xs, ys) if len(shared) >= 2 else None,
                }
            )
    return {
        "mode": "real-wgbs",
        "ref_path": str(ref_path),
        "recommended_dataset": "GSE261315 / SRR28293403",
        "aligners": entries,
        "pairwise_bedgraph_concordance": pairwise,
    }


def _fmt(v: float | None, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    return f"{v:.{digits}f}"


def _render_md(report: Dict[str, Any]) -> str:
    lines = [
        "# Ground-Truth WGBS Alignment Accuracy Benchmark",
        "",
        "| Aligner | Mapped | ≤5 bp Recall | Wrong Chr | Indel Op Rec | Adapter Clip | Dup F1 | NM Exact | CpG β RMSE | Indel-Win β RMSE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report.get("aligners", []):
        lines.append(
            f"| {r['label']} | {_fmt(r['mapped_rate'])} | {_fmt(r['within_5bp_recall'])} "
            f"| {_fmt(r['wrong_chrom_rate'])} | {_fmt(r['indel']['cigar_op_recovered_rate'])} "
            f"| {_fmt(r['adapter']['softclip_recovered_rate'])} | {_fmt(r['duplicates']['f1'])} "
            f"| {_fmt(r['bam_compliance']['nm_tag_exact_match_rate'])} "
            f"| {_fmt(r['methylation_pileup']['beta_rmse'])} "
            f"| {_fmt(r['methylation_indel_window']['beta_rmse'])} |"
        )
    return "\n".join(lines) + "\n"


def _parse_kv(items: List[str]) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected <label>=<path>, got {item!r}")
        label, raw = item.split("=", 1)
        out.append((label, Path(raw)))
    return out


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("simulate", help="Generate simulated directional WGBS dataset")
    ps.add_argument("--ref", type=Path, required=True)
    ps.add_argument("--out-dir", type=Path, required=True)
    ps.add_argument("--n-pairs", type=int, default=10000)
    ps.add_argument("--read-len", type=int, default=150)
    ps.add_argument("--seed", type=int, default=42)
    ps.add_argument("--chroms", nargs="*", default=None)
    ps.add_argument("--insert-mean", type=float, default=380.0)
    ps.add_argument("--insert-sd", type=float, default=80.0)
    ps.add_argument("--snp-rate", type=float, default=0.001)
    ps.add_argument("--indel-rate", type=float, default=0.05)
    ps.add_argument("--adapter-rate", type=float, default=0.10)
    ps.add_argument("--short-frag-rate", type=float, default=0.15)
    ps.add_argument("--dup-rate", type=float, default=0.10)
    ps.add_argument("--conversion-rate", type=float, default=0.995)
    ps.add_argument("--seq-err-rate", type=float, default=0.002)
    ps.add_argument(
        "--target-windows",
        type=int,
        default=None,
        help="Focus reads into N windows for ~30x CpG depth (default: 20 on >50 Mb refs, 0 on small refs)",
    )
    ps.add_argument(
        "--window-bp",
        type=int,
        default=50_000,
        help="Length in bp of each target window (default: 50000)",
    )
    ps.add_argument(
        "--whole-genome",
        action="store_true",
        help="Force uniform whole-genome sampling (disable target windows)",
    )

    pe = sub.add_parser("evaluate", help="Evaluate BAM(s) against simulated truth")
    pe.add_argument("--truth-dir", type=Path, required=True)
    pe.add_argument("--ref", type=Path, required=True)
    pe.add_argument("--bam", action="append", required=True, help="<label>=<bam>")
    pe.add_argument(
        "--extractor-bedgraph",
        action="append",
        default=[],
        help="Optional <label>=<bedGraph>",
    )
    pe.add_argument("--min-cov", type=int, default=5)
    pe.add_argument("--out-json", type=Path, required=True)
    pe.add_argument("--out-md", type=Path, default=None)

    pr = sub.add_parser(
        "real-wgbs",
        help="Evaluate real WGBS BAM(s) (e.g. GSE261315 / SRR28293403) + bedGraphs",
    )
    pr.add_argument("--ref", type=Path, required=True)
    pr.add_argument("--bam", action="append", required=True, help="<label>=<bam>")
    pr.add_argument("--extractor-bedgraph", action="append", default=[])
    pr.add_argument("--max-reads", type=int, default=100_000)
    pr.add_argument("--min-cov", type=int, default=10)
    pr.add_argument("--out-json", type=Path, required=True)

    args = p.parse_args(argv)
    if args.cmd == "simulate":
        manifest = simulate(
            ref_path=args.ref,
            out_dir=args.out_dir,
            n_pairs=args.n_pairs,
            read_len=args.read_len,
            seed=args.seed,
            chroms=args.chroms,
            insert_mean=args.insert_mean,
            insert_sd=args.insert_sd,
            snp_rate=args.snp_rate,
            indel_rate=args.indel_rate,
            adapter_rate=args.adapter_rate,
            short_frag_rate=args.short_frag_rate,
            dup_rate=args.dup_rate,
            conversion_rate=args.conversion_rate,
            seq_err_rate=args.seq_err_rate,
            target_windows=args.target_windows,
            window_bp=args.window_bp,
            whole_genome=args.whole_genome,
        )
        print(json.dumps(manifest, indent=2))
        return 0

    if args.cmd == "evaluate":
        ref = _load_fasta(args.ref)
        read_truth = _load_read_truth(args.truth_dir / "read_truth.tsv")
        cpg_truth = _load_cpg_truth(args.truth_dir / "cpg_truth.tsv")
        bams = _parse_kv(args.bam)
        bgs = dict(_parse_kv(args.extractor_bedgraph))
        aligners = [
            evaluate_bam(
                label=label,
                bam=bam,
                ref=ref,
                read_truth=read_truth,
                cpg_truth=cpg_truth,
                bedgraph_path=bgs.get(label),
                min_cov=args.min_cov,
            )
            for label, bam in bams
        ]
        report = {
            "mode": "simulated-wgbs-truth",
            "truth_dir": str(args.truth_dir),
            "ref_path": str(args.ref),
            "aligners": aligners,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.out_md is not None:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(_render_md(report), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    if args.cmd == "real-wgbs":
        bams = _parse_kv(args.bam)
        bgs = dict(_parse_kv(args.extractor_bedgraph))
        report = evaluate_real_wgbs(
            ref_path=args.ref,
            bams=bams,
            bedgraphs=bgs,
            max_reads=args.max_reads,
            min_cov=args.min_cov,
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
