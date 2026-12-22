"""MojoLongReadAlign — MIT portable long-read linear aligner preserving MM/ML tags.

Supports unaligned uBAM (MM:Z / ML:B:C preserved verbatim on both strands)
and FASTQ[.gz], emitting coordinate-sorted, indexed linear BAM + QC JSON.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


_COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")
_BASE_BITS = {"A": 0, "C": 1, "G": 2, "T": 3}


def reverse_complement(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def load_fasta_contigs(ref_path: Path) -> List[Tuple[str, str]]:
    contigs: List[Tuple[str, str]] = []
    name: Optional[str] = None
    chunks: List[str] = []
    opener = gzip.open if str(ref_path).endswith(".gz") else open
    with opener(ref_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    contigs.append((name, "".join(chunks).upper()))
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
    if name is not None:
        contigs.append((name, "".join(chunks).upper()))
    if not contigs:
        raise ValueError(f"Reference FASTA contains no contigs: {ref_path}")
    return contigs


def _encode_kmer(seq: str, pos: int, k: int) -> Optional[int]:
    code = 0
    for j in range(k):
        bits = _BASE_BITS.get(seq[pos + j])
        if bits is None:
            return None
        code = (code << 2) | bits
    return code


def _wang_hash(key: int) -> int:
    key = (~key + (key << 21)) & 0xFFFFFFFFFFFFFFFF
    key ^= key >> 24
    key = ((key + (key << 3)) + (key << 8)) & 0xFFFFFFFFFFFFFFFF
    key ^= key >> 14
    key = ((key + (key << 2)) + (key << 4)) & 0xFFFFFFFFFFFFFFFF
    key ^= key >> 28
    key = (key + (key << 31)) & 0xFFFFFFFFFFFFFFFF
    return key


def extract_minimizers(seq: str, k: int, w: int) -> List[Tuple[int, int]]:
    """Return stranded (hash, pos) minimizers for DNA sequence."""
    n = len(seq)
    if n < k:
        return []
    win = max(1, w)
    kmers: List[Optional[int]] = []
    for p in range(n - k + 1):
        c = _encode_kmer(seq, p, k)
        kmers.append(_wang_hash(c) if c is not None else None)
    if len(kmers) <= win:
        valid = [(h, p) for p, h in enumerate(kmers) if h is not None]
        if not valid:
            return []
        best = min(valid, key=lambda x: (x[0], x[1]))
        return [best]

    out: List[Tuple[int, int]] = []
    last_pos = -1
    for i in range(len(kmers) - win + 1):
        best_h: Optional[int] = None
        best_p = -1
        for j in range(i, i + win):
            h = kmers[j]
            if h is not None and (best_h is None or h < best_h):
                best_h = h
                best_p = j
        if best_h is not None and best_p != last_pos:
            out.append((best_h, best_p))
            last_pos = best_p
    return out


@dataclass(frozen=True)
class MinimizerIndex:
    contigs: Dict[str, str]
    contig_order: List[str]
    k: int
    w: int
    buckets: Dict[int, List[Tuple[str, int]]]

    @classmethod
    def build(cls, contigs: List[Tuple[str, str]], k: int = 13, w: int = 5) -> "MinimizerIndex":
        contig_map = {name: seq for name, seq in contigs}
        contig_order = [name for name, _ in contigs]
        min_len = min(len(seq) for _, seq in contigs)
        eff_k = min(k, max(5, min_len))
        buckets: Dict[int, List[Tuple[str, int]]] = {}
        for cname, seq in contigs:
            for h, pos in extract_minimizers(seq, eff_k, w):
                buckets.setdefault(h, []).append((cname, pos))
        return cls(
            contigs=contig_map,
            contig_order=contig_order,
            k=eff_k,
            w=w,
            buckets=buckets,
        )


def _banded_edit_cigar(query: str, ref: str, *, band: int = 32) -> Tuple[str, int, int]:
    """Global-extension CIGAR with mismatch/indel DP over a compact band."""
    n = len(query)
    m = len(ref)
    if n == m and query == ref:
        return f"{n}M", n, 0
    if n == 0 or m == 0:
        return "*", 0, max(n, m)

    # For typical read/anchor slices up to a few kb, run banded Needleman-Wunsch.
    # For very long slices (>4 kb), extend by chunking in 1 kb blocks around main diag.
    if max(n, m) > 4096:
        step = 1024
        ops: List[str] = []
        tot_matches = 0
        tot_nm = 0
        qi = 0
        ri = 0
        while qi < n and ri < m:
            q_chunk = query[qi : min(n, qi + step)]
            r_chunk = ref[ri : min(m, ri + step)]
            sub_cig, sub_m, sub_nm = _banded_edit_cigar(q_chunk, r_chunk, band=band)
            ops.append(sub_cig)
            tot_matches += sub_m
            tot_nm += sub_nm
            qi += len(q_chunk)
            ri += len(r_chunk)
        if qi < n:
            ops.append(f"{n - qi}I")
            tot_nm += n - qi
        if ri < m:
            ops.append(f"{m - ri}D")
            tot_nm += m - ri
        return _compress_cigar("".join(ops)), tot_matches, tot_nm

    inf = 10**9
    width = band
    # dp[i] holds dict/offset row: (cost, op)
    # Represent offset j from i + d, where d in [-width, width].
    prev_row: Dict[int, Tuple[int, str]] = {}
    back: List[Dict[int, Tuple[int, str]]] = [{} for _ in range(n + 1)]
    for d in range(0, min(width, m) + 1):
        prev_row[d] = (d * 2, "D")
        back[0][d] = (d * 2, "D")
    prev_row[0] = (0, "")
    back[0][0] = (0, "")

    for i in range(1, n + 1):
        curr: Dict[int, Tuple[int, str]] = {}
        j_lo = max(0, i - width)
        j_hi = min(m, i + width)
        q_ch = query[i - 1]
        for j in range(j_lo, j_hi + 1):
            best_cost = inf
            best_op = "M"
            # Diagonal match/mismatch
            diag = prev_row.get(j - 1)
            if diag is not None:
                c = diag[0] + (0 if q_ch == ref[j - 1] else 1)
                if c < best_cost:
                    best_cost = c
                    best_op = "M"
            # Insertion (i-1 -> i, same j)
            ins = prev_row.get(j)
            if ins is not None:
                c = ins[0] + 2
                if c < best_cost:
                    best_cost = c
                    best_op = "I"
            # Deletion (same i, j-1 -> j)
            dels = curr.get(j - 1)
            if dels is not None:
                c = dels[0] + 2
                if c < best_cost:
                    best_cost = c
                    best_op = "D"
            curr[j] = (best_cost, best_op)
            back[i][j] = (best_cost, best_op)
        prev_row = curr

    if m not in back[n]:
        # Fallback to min-end column
        if not back[n]:
            l_min = min(n, m)
            ops_f = [f"{l_min}M"]
            if n > l_min:
                ops_f.append(f"{n - l_min}I")
            if m > l_min:
                ops_f.append(f"{m - l_min}D")
            matches = sum(1 for a, b in zip(query[:l_min], ref[:l_min]) if a == b)
            return "".join(ops_f), matches, (l_min - matches) + abs(n - m)
        end_j = min(back[n].keys(), key=lambda jj: back[n][jj][0])
    else:
        end_j = m

    raw_ops: List[str] = []
    if m > end_j:
        raw_ops.extend(["D"] * (m - end_j))
    ci, cj = n, end_j
    matches = 0
    nm = 0
    while ci > 0 or cj > 0:
        _, op = back[ci].get(cj, (0, "I" if ci > 0 else "D"))
        if op == "M":
            if query[ci - 1] == ref[cj - 1]:
                matches += 1
            else:
                nm += 1
            raw_ops.append("M")
            ci -= 1
            cj -= 1
        elif op == "I":
            nm += 1
            raw_ops.append("I")
            ci -= 1
        else:
            nm += 1
            raw_ops.append("D")
            cj -= 1
    raw_ops.reverse()
    return _compress_cigar_list(raw_ops), matches, nm


def _compress_cigar_list(ops: List[str]) -> str:
    if not ops:
        return "*"
    out: List[str] = []
    cur = ops[0]
    cnt = 1
    for ch in ops[1:]:
        if ch == cur:
            cnt += 1
        else:
            out.append(f"{cnt}{cur}")
            cur = ch
            cnt = 1
    out.append(f"{cnt}{cur}")
    return "".join(out)


def _compress_cigar(cigar_str: str) -> str:
    tokens = re.findall(r"(\d+)([MIDNSHP=X])", cigar_str)
    if not tokens:
        return cigar_str
    merged: List[Tuple[int, str]] = []
    for n_s, op in tokens:
        cnt = int(n_s)
        if merged and merged[-1][1] == op:
            merged[-1] = (merged[-1][0] + cnt, op)
        else:
            merged.append((cnt, op))
    return "".join(f"{cnt}{op}" for cnt, op in merged)


@dataclass
class CandidateChain:
    contig: str
    strand: str
    anchors: List[Tuple[int, int]]  # (ref_pos, q_pos) sorted by q_pos
    score: int


def _chain_strand(seq: str, strand: str, index: MinimizerIndex) -> List[CandidateChain]:
    mins = extract_minimizers(seq, index.k, index.w)
    if not mins:
        return []
    hits_by_contig: Dict[str, List[Tuple[int, int, int]]] = {}
    for h, qpos in mins:
        locs = index.buckets.get(h)
        if not locs or len(locs) > 128:
            continue
        for cname, rpos in locs:
            hits_by_contig.setdefault(cname, []).append((rpos - qpos, rpos, qpos))

    chains: List[CandidateChain] = []
    for cname, hits in hits_by_contig.items():
        hits.sort(key=lambda x: x[0])
        cluster: List[Tuple[int, int, int]] = []
        anchor_diag = hits[0][0]
        for diag, rpos, qpos in hits:
            if abs(diag - anchor_diag) <= 32:
                cluster.append((diag, rpos, qpos))
            else:
                ch = _finalize_cluster(cname, strand, cluster)
                if ch is not None:
                    chains.append(ch)
                cluster = [(diag, rpos, qpos)]
                anchor_diag = diag
        if cluster:
            ch = _finalize_cluster(cname, strand, cluster)
            if ch is not None:
                chains.append(ch)
    return chains


def _finalize_cluster(
    contig: str, strand: str, cluster: List[Tuple[int, int, int]]
) -> Optional[CandidateChain]:
    if not cluster:
        return None
    diags = sorted(d for d, _, _ in cluster)
    med_diag = diags[len(diags) // 2]
    tight = [(r, q) for d, r, q in cluster if abs(d - med_diag) <= 24]
    if not tight:
        return None
    tight.sort(key=lambda x: (x[1], x[0]))
    collinear = _extract_collinear(tight)
    if not collinear:
        return None
    return CandidateChain(contig, strand, collinear, len(collinear))


def _extract_collinear(points: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    collinear: List[Tuple[int, int]] = []
    last_r = -1
    last_q = -1
    for rpos, qpos in points:
        if rpos > last_r and qpos > last_q:
            collinear.append((rpos, qpos))
            last_r = rpos
            last_q = qpos
    return collinear


@dataclass
class AlignedRecord:
    qname: str
    flag: int
    rname: str
    pos_1based: int
    mapq: int
    cigar: str
    seq: str
    qual: str
    tags: List[str]
    is_mapped: bool
    read_len: int
    has_mm: bool
    has_ml: bool


def align_one_read(
    qname: str,
    template_seq: str,
    template_qual: str,
    preserved_tags: List[str],
    index: MinimizerIndex,
) -> AlignedRecord:
    seq_fwd = template_seq.upper()
    seq_rev = reverse_complement(seq_fwd)
    read_len = len(seq_fwd)
    has_mm = any(t.startswith("MM:Z:") or t.startswith("Mm:Z:") for t in preserved_tags)
    has_ml = any(t.startswith("ML:B:") or t.startswith("Ml:B:") for t in preserved_tags)
    base_tags = [t for t in preserved_tags if not t.startswith("NM:i:") and not t.startswith("AS:i:")]

    chains = _chain_strand(seq_fwd, "+", index) + _chain_strand(seq_rev, "-", index)
    chains.sort(key=lambda c: c.score, reverse=True)
    min_score = 1 if read_len < 120 else 2
    if not chains or chains[0].score < min_score:
        return AlignedRecord(
            qname=qname,
            flag=4,
            rname="*",
            pos_1based=0,
            mapq=0,
            cigar="*",
            seq=seq_fwd,
            qual=template_qual,
            tags=base_tags,
            is_mapped=False,
            read_len=read_len,
            has_mm=has_mm,
            has_ml=has_ml,
        )

    best = chains[0]
    second_score = chains[1].score if len(chains) > 1 else 0
    is_rev = best.strand == "-"
    oriented_seq = seq_rev if is_rev else seq_fwd
    oriented_qual = template_qual[::-1] if is_rev else template_qual
    ref_seq = index.contigs[best.contig]

    first_r, first_q = best.anchors[0]
    last_r, last_q = best.anchors[-1]

    # Left flank: extend if read fits cleanly at 5' end; otherwise soft-clip excess
    left_pad = min(first_q, first_r)
    q_start = first_q - left_pad
    r_start = first_r - left_pad
    # Also handle short overhang when contig starts inside read -> soft-clip q_start
    right_q_end = min(read_len, last_q + index.k + max(0, read_len - (last_q + index.k)))
    # Try full extension up to ref bounds; soft-clip any bases extending beyond ref contig ends
    right_rem_q = read_len - (last_q + index.k)
    right_rem_r = len(ref_seq) - (last_r + index.k)
    r_end = last_r + index.k + min(right_rem_q, right_rem_r)
    q_end = last_q + index.k + min(right_rem_q, right_rem_r)

    q_sub = oriented_seq[q_start:q_end]
    r_sub = ref_seq[r_start:r_end]
    core_cigar, matches, nm = _banded_edit_cigar(q_sub, r_sub)
    if core_cigar == "*":
        return AlignedRecord(
            qname=qname,
            flag=4,
            rname="*",
            pos_1based=0,
            mapq=0,
            cigar="*",
            seq=seq_fwd,
            qual=template_qual,
            tags=base_tags,
            is_mapped=False,
            read_len=read_len,
            has_mm=has_mm,
            has_ml=has_ml,
        )

    # Require reasonable identity across full aligned span (>= 65%)
    span_len = max(len(q_sub), len(r_sub))
    if span_len > 0 and (matches / span_len) < 0.65:
        return AlignedRecord(
            qname=qname,
            flag=4,
            rname="*",
            pos_1based=0,
            mapq=0,
            cigar="*",
            seq=seq_fwd,
            qual=template_qual,
            tags=base_tags,
            is_mapped=False,
            read_len=read_len,
            has_mm=has_mm,
            has_ml=has_ml,
        )

    cigar_parts: List[str] = []
    if q_start > 0:
        cigar_parts.append(f"{q_start}S")
    cigar_parts.append(core_cigar)
    if q_end < read_len:
        cigar_parts.append(f"{read_len - q_end}S")
    final_cigar = "".join(cigar_parts)

    if second_score <= 0:
        mapq = 60
    else:
        ratio = (best.score - second_score) / max(1, best.score)
        mapq = max(1, min(60, round(60.0 * ratio)))

    tags = list(base_tags) + [f"NM:i:{nm}", f"AS:i:{matches}"]
    return AlignedRecord(
        qname=qname,
        flag=16 if is_rev else 0,
        rname=best.contig,
        pos_1based=r_start + 1,
        mapq=mapq,
        cigar=final_cigar,
        seq=oriented_seq,
        qual=oriented_qual,
        tags=tags,
        is_mapped=True,
        read_len=read_len,
        has_mm=has_mm,
        has_ml=has_ml,
    )


def _unmapped_record(qname: str, template_seq: str, template_qual: str, tags: List[str]) -> AlignedRecord:
    seq_fwd = template_seq.upper()
    return AlignedRecord(
        qname=qname,
        flag=4,
        rname="*",
        pos_1based=0,
        mapq=0,
        cigar="*",
        seq=seq_fwd,
        qual=template_qual,
        tags=[t for t in tags if not t.startswith("NM:i:") and not t.startswith("AS:i:")],
        is_mapped=False,
        read_len=len(seq_fwd),
        has_mm=any(t.startswith("MM:Z:") or t.startswith("Mm:Z:") for t in tags),
        has_ml=any(t.startswith("ML:B:") or t.startswith("Ml:B:") for t in tags),
    )


def _count_mapped_primary(bam: Path) -> int:
    out = subprocess.run(
        ["samtools", "view", "-c", "-F", "0x904", str(bam)], check=True, capture_output=True, text=True
    )
    return int(out.stdout.strip() or "0")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


_AMD_DEVICES = frozenset({"amd", "hip", "rocm"})
_WSL_DXG = Path("/dev/dxg")


def _targets_amd(device: str, dxg_path: Optional[Path] = None) -> bool:
    """True when ``device`` is AMD, or ``auto`` that will resolve to AMD.

    ``auto`` mirrors ``gpu-common/src/gpu_device.mojo``: an explicit
    ``METHYLGRAPHER_GIRAFFE_DEVICE`` / ``METHYLGRAPHER_ALIGN_DEVICE`` wins;
    otherwise AMD is assumed when no NVIDIA driver is present and a ROCm
    stack is (``/dev/dxg`` on WSL2, or ``rocminfo`` / ``rocm-smi`` on PATH).
    """
    dev = device.strip().lower()
    if dev in _AMD_DEVICES:
        return True
    if dev not in {"", "auto"}:
        return False
    pinned = (
        os.environ.get("METHYLGRAPHER_GIRAFFE_DEVICE", "").strip()
        or os.environ.get("METHYLGRAPHER_ALIGN_DEVICE", "").strip()
    ).lower()
    if pinned and pinned != "auto":
        return pinned in _AMD_DEVICES
    if shutil.which("nvidia-smi") is not None:
        return False
    dxg = _WSL_DXG if dxg_path is None else dxg_path
    return dxg.exists() or shutil.which("rocminfo") is not None or shutil.which("rocm-smi") is not None


def _mojo_target_accelerator_args(
    device: str, target_accelerator: Optional[str] = None
) -> List[str]:
    """Pass explicit accelerator target or autodetected/pinned arch to ``mojo build``."""
    if target_accelerator and target_accelerator.strip():
        return ["--target-accelerator", target_accelerator.strip()]
    d = str(device).strip().lower()
    if d in {"apple", "metal"}:
        return ["--target-accelerator", "apple-m"]
    if not _targets_amd(device):
        return []
    arch = os.environ.get("METHYLGRAPHER_AMDGPU_ARCH", "").strip()
    if not arch:
        return []
    target = arch if ":" in arch else f"amdgpu:{arch}"
    return ["--target-accelerator", target]


def _should_use_wsl_rocm_sync(device: str, dxg_path: Optional[Path] = None) -> bool:
    """Return True when targeting AMD ROCm/HIP inside WSL2 (``/dev/dxg``)."""
    dxg = _WSL_DXG if dxg_path is None else dxg_path
    return dxg.exists() and _targets_amd(device, dxg)


def mojo_engine_env(device: str) -> Dict[str, str]:
    """Subprocess env for a longread Mojo engine.

    WSL2 ROCm (``/dev/dxg``) faults on the async HIP queue
    (``HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION``), so force
    ``MODULAR_DEBUG=device-sync-mode`` unless the caller already set it.
    """
    env = os.environ.copy()
    if _should_use_wsl_rocm_sync(device) and not env.get("MODULAR_DEBUG"):
        env["MODULAR_DEBUG"] = "device-sync-mode"
    return env


def mojo_engine_binary(
    entry: str, device: str = "auto", target_accelerator: Optional[str] = None
) -> List[str]:
    """Build (once, cached by source hash) and return argv for a longread Mojo engine.

    Raises RuntimeError when no Mojo toolchain is available: callers must never
    silently substitute the Python reference engine for the Mojo engine.
    """
    import hashlib

    root = _repo_root()
    lr_src = root / "longread" / "src"
    gc_src = root / "gpu-common" / "src"
    if not (lr_src / f"{entry}.mojo").is_file():
        # Flat image tree (scripts/stage_flat_image_tree.sh): engine/ + src/.
        flat = Path(__file__).resolve().parent.parent / "src"
        lr_src = flat
        gc_src = flat
        root = flat.parent
    if not (lr_src / f"{entry}.mojo").is_file():
        raise RuntimeError(f"Mojo engine source {entry}.mojo not found; MojoLongReadAlign engine unavailable")
    srcs = sorted(lr_src.glob("*.mojo")) + sorted(gc_src.glob("*.mojo"))
    h = hashlib.sha256()
    for src in srcs:
        h.update(src.name.encode())
        h.update(src.read_bytes())
    target_args = _mojo_target_accelerator_args(device, target_accelerator)
    h.update(" ".join(target_args).encode())
    cache = Path(os.environ.get("GOLIATH_ALIGN_MOJO_CACHE", str(Path(tempfile.gettempdir()) / "goliath_align_mojo")))
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / f"{entry}-{h.hexdigest()[:16]}"
    pixi = shutil.which("pixi")
    mojo = shutil.which("mojo")
    if pixi and (root / "pixi.toml").is_file():
        prefix = [pixi, "run", "--manifest-path", str(root / "pixi.toml")]
    elif mojo:
        prefix = []
    else:
        raise RuntimeError("Mojo toolchain (pixi or mojo) not found; MojoLongReadAlign engine unavailable")
    if not binary.exists():
        cmd = prefix + ["mojo", "build"] + target_args + [
            "-I", str(gc_src),
            "-I", str(lr_src),
            str(lr_src / f"{entry}.mojo"),
            "-o", str(binary),
        ]
        try:
            subprocess.run(cmd, check=True, cwd=str(root))
        except subprocess.CalledProcessError:
            # Minimal Linux images may omit a host C linker (gcc/clang); fall
            # back to `mojo run` so execution stays 100% native Mojo.
            return prefix + ["mojo", "run"] + target_args + [
                "-I", str(gc_src),
                "-I", str(lr_src),
                str(lr_src / f"{entry}.mojo"),
            ]
    return prefix + [str(binary)]


def _read_kv(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, val = line.split("=", 1)
            out[key.strip()] = val.strip()
    return out


def run_mojo_longread_engine(
    *,
    ref_path: Path,
    contigs: List[Tuple[str, str]],
    reads: List[Tuple[str, str, str, List[str]]],
    device: str,
    k: int,
    w: int,
    target_accelerator: Optional[str] = None,
    argv0: Optional[List[str]] = None,
) -> Tuple[List[AlignedRecord], Dict[str, str]]:
    """Run ``longread_mapper.mojo`` and rebuild records (MM/ML tags kept verbatim)."""
    if argv0 is None:
        argv0 = (
            mojo_engine_binary(
                "longread_mapper", device, target_accelerator=target_accelerator
            )
            if target_accelerator
            else mojo_engine_binary("longread_mapper", device)
        )
    with tempfile.TemporaryDirectory(prefix="mojo_lr_engine_") as tmp:
        tdir = Path(tmp)
        reads_tsv = tdir / "reads.tsv"
        with reads_tsv.open("w", encoding="utf-8", newline="\n") as fh:
            for qname, seq, qual, _tags in reads:
                fh.write(f"{qname}\t{seq}\t{qual}\n")
        out_tsv = tdir / "aln.tsv"
        report = tdir / "report.txt"
        subprocess.run(
            argv0
            + [
                "-ref", str(ref_path),
                "-reads", str(reads_tsv),
                "-out", str(out_tsv),
                "-report", str(report),
                "-device", device,
                "-k", str(k),
                "-w", str(w),
            ],
            check=True,
            env=mojo_engine_env(device),
        )
        rows = out_tsv.read_text(encoding="utf-8").splitlines()
        rep = _read_kv(report)
    if len(rows) != len(reads):
        raise RuntimeError(f"Mojo engine returned {len(rows)} rows for {len(reads)} reads")
    names = [c for c, _ in contigs]
    records: List[AlignedRecord] = []
    for row, (qname, template_seq, template_qual, tags) in zip(rows, reads):
        f = row.split("\t")
        flag = int(f[1])
        if flag == 4:
            records.append(_unmapped_record(qname, template_seq, template_qual, tags))
            continue
        seq_fwd = template_seq.upper()
        is_rev = bool(flag & 16)
        base = _unmapped_record(qname, template_seq, template_qual, tags)
        records.append(
            AlignedRecord(
                qname=qname,
                flag=flag,
                rname=names[int(f[2])],
                pos_1based=int(f[3]),
                mapq=int(f[4]),
                cigar=f[5],
                seq=reverse_complement(seq_fwd) if is_rev else seq_fwd,
                qual=template_qual[::-1] if is_rev else template_qual,
                tags=list(base.tags) + [f"NM:i:{int(f[6])}", f"AS:i:{int(f[7])}"],
                is_mapped=True,
                read_len=len(seq_fwd),
                has_mm=base.has_mm,
                has_ml=base.has_ml,
            )
        )
    return records, rep


def _iter_ubam_reads(
    in_bam: Path,
) -> Iterable[Tuple[str, str, str, List[str]]]:
    """Stream (qname, template_seq, template_qual, tags) from uBAM/BAM via samtools."""
    proc = subprocess.Popen(
        ["samtools", "view", str(in_bam)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            line = line.rstrip("\r\n")
            if not line or line.startswith("@"):
                continue
            fields = line.split("\t")
            if len(fields) < 11:
                continue
            qname = fields[0]
            in_flag = int(fields[1])
            if in_flag & (0x100 | 0x200 | 0x800):  # skip secondary/qcfail/supp inputs
                continue
            seq = fields[9]
            qual = fields[10]
            if seq == "*":
                continue
            if qual == "*" or len(qual) != len(seq):
                qual = "I" * len(seq)
            if in_flag & 16:
                seq = reverse_complement(seq)
                qual = qual[::-1]
            tags = fields[11:]
            yield qname, seq, qual, tags
    finally:
        stderr = proc.stderr.read() if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"samtools view failed on {in_bam}: {stderr.strip()}")


def _iter_fastq_reads(fq_path: Path) -> Iterable[Tuple[str, str, str, List[str]]]:
    opener = gzip.open if str(fq_path).endswith(".gz") else open
    with opener(fq_path, "rt", encoding="utf-8", errors="replace") as fh:
        while True:
            hdr = fh.readline()
            if not hdr:
                break
            seq = fh.readline().strip()
            _ = fh.readline()
            qual = fh.readline().strip()
            if not seq:
                break
            qname = hdr.strip().lstrip("@").split()[0]
            if not qual or len(qual) != len(seq):
                qual = "I" * len(seq)
            yield qname, seq, qual, []


def _n50(lengths: List[int]) -> int:
    if not lengths:
        return 0
    ordered = sorted(lengths, reverse=True)
    half = sum(ordered) / 2.0
    acc = 0
    for length in ordered:
        acc += length
        if acc >= half:
            return length
    return ordered[-1]


def _median_qscore(quals: List[str]) -> float:
    scores: List[float] = []
    for qstr in quals:
        if not qstr or qstr == "*":
            continue
        vals = [ord(ch) - 33 for ch in qstr]
        if vals:
            scores.append(sum(vals) / len(vals))
    if not scores:
        return 0.0
    return round(float(statistics.median(scores)), 3)


def align_reads_native(
    *,
    ref_path: Path,
    out_bam: Path,
    sample_id: str,
    in_bam: Optional[Path] = None,
    fq: Optional[Path] = None,
    out_qc_dir: Optional[Path] = None,
    device: str = "auto",
    threads: int = 4,
    k: int = 13,
    w: int = 5,
    mapper: str = "mojo",
    target_accelerator: Optional[str] = None,
) -> Dict[str, object]:
    if bool(in_bam) == bool(fq):
        raise ValueError("Provide exactly one of in_bam or fq")
    contigs = load_fasta_contigs(ref_path)
    out_bam.parent.mkdir(parents=True, exist_ok=True)
    if out_qc_dir is not None:
        out_qc_dir.mkdir(parents=True, exist_ok=True)

    # Optional MIT minimap2 -y engine override when explicitly requested
    if mapper == "minimap2":
        if shutil.which("minimap2") is None:
            raise RuntimeError("mapper=minimap2 requested but minimap2 not on PATH")
        if in_bam is not None:
            cmd = (
                f'samtools fastq -T "*" "{in_bam}" | '
                f'minimap2 -t {threads} -ax map-ont -y "{ref_path}" - | '
                f'samtools sort -@ {threads} -o "{out_bam}" - && '
                f'samtools index "{out_bam}"'
            )
        else:
            cmd = (
                f'minimap2 -t {threads} -ax map-ont -y "{ref_path}" "{fq}" | '
                f'samtools sort -@ {threads} -o "{out_bam}" - && '
                f'samtools index "{out_bam}"'
            )
        subprocess.run(["bash", "-lc", cmd], check=True)

    reads_iter = _iter_ubam_reads(in_bam) if in_bam is not None else _iter_fastq_reads(fq)  # type: ignore[arg-type]

    engine_name = "mojo_longread_align"
    engine_report: Dict[str, str] = {}
    n_total = 0
    n_mapped = 0
    n_mm = 0
    n_ml = 0
    read_lengths: List[int] = []
    quals_all: List[str] = []

    if mapper == "minimap2":
        reads = list(reads_iter)
        quals_all = [qual for _, _, qual, _ in reads]
        engine_name = "minimap2"
        engine_report = {"engine_backend": "minimap2"}
        records = [_unmapped_record(qn, sq, ql, tg) for qn, sq, ql, tg in reads]
        n_total = len(records)
        n_mapped = _count_mapped_primary(out_bam)
        n_mm = sum(1 for r in records if r.has_mm)
        n_ml = sum(1 for r in records if r.has_ml)
        read_lengths = [r.read_len for r in records]
    else:
        batch_size = 8192
        mojo_argv0: Optional[List[str]] = None
        python_index: Optional[MinimizerIndex] = None
        if mapper == "python":
            engine_name = "python_reference"
            engine_report = {"engine_backend": "python-reference"}
            python_index = MinimizerIndex.build(contigs, k=k, w=w)
        else:
            mojo_argv0 = (
                mojo_engine_binary(
                    "longread_mapper", device, target_accelerator=target_accelerator
                )
                if target_accelerator
                else mojo_engine_binary("longread_mapper", device)
            )

        with tempfile.TemporaryDirectory(prefix="mojo_lr_") as tmpdir:
            sam_path = Path(tmpdir) / f"{sample_id}.sam"
            with sam_path.open("w", encoding="utf-8", newline="\n") as fout:
                fout.write("@HD\tVN:1.6\tSO:unsorted\n")
                for cname, cseq in contigs:
                    fout.write(f"@SQ\tSN:{cname}\tLN:{len(cseq)}\n")
                fout.write(f"@PG\tID:GoliathAlign\tPN:MojoLongReadAlign\tVN:0.1.0\n")

                batch: List[Tuple[str, str, str, List[str]]] = []

                def _flush(items: List[Tuple[str, str, str, List[str]]]) -> None:
                    nonlocal engine_report, n_total, n_mapped, n_mm, n_ml
                    if not items:
                        return
                    if python_index is not None:
                        recs = [align_one_read(qn, sq, ql, tg, python_index) for qn, sq, ql, tg in items]
                    else:
                        recs, engine_report = run_mojo_longread_engine(
                            ref_path=ref_path,
                            contigs=contigs,
                            reads=items,
                            device=device,
                            k=k,
                            w=w,
                            target_accelerator=target_accelerator,
                            argv0=mojo_argv0,
                        )
                    for rec in recs:
                        cols = [
                            rec.qname,
                            str(rec.flag),
                            rec.rname,
                            str(rec.pos_1based),
                            str(rec.mapq),
                            rec.cigar,
                            "*",
                            "0",
                            "0",
                            rec.seq,
                            rec.qual,
                        ] + rec.tags
                        fout.write("\t".join(cols) + "\n")
                        n_total += 1
                        if rec.is_mapped:
                            n_mapped += 1
                        if rec.has_mm:
                            n_mm += 1
                        if rec.has_ml:
                            n_ml += 1
                        read_lengths.append(rec.read_len)
                    if len(quals_all) < 10000:
                        for _, _, ql, _ in items:
                            if len(quals_all) >= 10000:
                                break
                            quals_all.append(ql)

                for read in reads_iter:
                    batch.append(read)
                    if len(batch) >= batch_size:
                        _flush(batch)
                        batch.clear()
                _flush(batch)

            subprocess.run(
                ["samtools", "sort", "-@", str(max(1, threads)), "-o", str(out_bam), str(sam_path)],
                check=True,
            )
            subprocess.run(["samtools", "index", str(out_bam)], check=True)
    metrics: Dict[str, object] = {
        "tool": "GoliathAlign",
        "action": "sample.goliath_longread_align",
        "engine": engine_name,
        "device": device,
        "engine_backend": engine_report.get("engine_backend", "unknown"),
        "engine_report": engine_report,
        "sample_id": sample_id,
        "bam_path": str(out_bam),
        "reads_total": n_total,
        "reads_mapped": n_mapped,
        "mapping_rate": round(n_mapped / n_total, 6) if n_total > 0 else 0.0,
        "read_length_n50": _n50(read_lengths),
        "median_qscore": _median_qscore(quals_all),
        "mm_tag_reads": n_mm,
        "ml_tag_reads": n_ml,
        "supplementary_rate": 0.0,
        "contigs": [c for c, _ in contigs],
    }

    metrics_path = out_bam.parent / f"{sample_id}.alignment_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if out_qc_dir is not None:
        (out_qc_dir / "alignment_summary.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        (out_qc_dir / f"{sample_id}.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
    return metrics


def _normalize_single_dash_argv(argv: List[str]) -> List[str]:
    """Accept both single-dash (-in_bam) and double-dash (--in_bam) args."""
    out: List[str] = []
    for tok in argv:
        if tok.startswith("-") and not tok.startswith("--") and len(tok) > 2:
            out.append("--" + tok[1:])
        else:
            out.append(tok)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="MojoLongReadAlign")
    parser.add_argument("--in_bam", dest="in_bam", default=None)
    parser.add_argument("--fq", dest="fq", default=None)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--out_bam", required=True)
    parser.add_argument("--out_qc_dir", default=None)
    parser.add_argument("--sample_id", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--target_accelerator", default=None)
    parser.add_argument("-t", "--threads", type=int, default=4)
    parser.add_argument("-k", "--kmer", type=int, default=13)
    parser.add_argument("-w", "--window", type=int, default=5)
    parser.add_argument("--mapper", default="mojo", choices=["mojo", "minimap2", "auto", "python"])
    parser.add_argument("--work_dir", default=None)
    ns = parser.parse_args(_normalize_single_dash_argv(raw))

    out_bam = Path(ns.out_bam)
    sample_id = ns.sample_id or out_bam.name.split(".")[0]
    in_bam = Path(ns.in_bam) if ns.in_bam else None
    fq = Path(ns.fq) if ns.fq else None
    qc_dir = Path(ns.out_qc_dir) if ns.out_qc_dir else None

    align_reads_native(
        ref_path=Path(ns.ref),
        out_bam=out_bam,
        sample_id=sample_id,
        in_bam=in_bam,
        fq=fq,
        out_qc_dir=qc_dir,
        device=ns.device,
        threads=ns.threads,
        k=ns.kmer,
        w=ns.window,
        mapper=ns.mapper,
        target_accelerator=ns.target_accelerator,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
