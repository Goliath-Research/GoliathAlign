"""MojoMotifProfile — MIT bacterial RM motif discovery and evaluation (m6A/m4C/5mC).

Consumes GoliathExtractor --mod-bam strand-preserved HDF5 files ({contig}-{ctx}.h5)
or companion .txt outputs and emits:
  - {out_dir}/{sample_id}.motifs.h5 (GoliathOmics omics_features feature_store layout)
  - {out_dir}/{sample_id}.motifs_summary.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


_COMPLEMENT = str.maketrans("ACGTRYSWKMBDHVNacgtryswkmbdhvn", "TGCAYRSWMKVHDBNtgcayrswmkvhdbn")

_IUPAC_SET: Dict[str, frozenset[str]] = {
    "A": frozenset("A"),
    "C": frozenset("C"),
    "G": frozenset("G"),
    "T": frozenset("T"),
    "R": frozenset("AG"),
    "Y": frozenset("CT"),
    "S": frozenset("CG"),
    "W": frozenset("AT"),
    "K": frozenset("GT"),
    "M": frozenset("AC"),
    "B": frozenset("CGT"),
    "D": frozenset("AGT"),
    "H": frozenset("ACT"),
    "V": frozenset("ACG"),
    "N": frozenset("ACGT"),
}

_PAIR_TO_IUPAC: Dict[frozenset[str], str] = {
    frozenset(("A", "G")): "R",
    frozenset(("C", "T")): "Y",
    frozenset(("C", "G")): "S",
    frozenset(("A", "T")): "W",
    frozenset(("G", "T")): "K",
    frozenset(("A", "C")): "M",
}

_CONTEXT_TARGET_BASE: Dict[str, str] = {
    "m6A": "A",
    "m4C": "C",
    "5mC": "C",
    "5hmC": "C",
}


def reverse_complement_iupac(motif: str) -> str:
    return motif.translate(_COMPLEMENT)[::-1]


def iupac_to_regex(motif: str) -> str:
    parts: List[str] = []
    for ch in motif.upper():
        bases = sorted(_IUPAC_SET.get(ch, frozenset()))
        if not bases:
            raise ValueError(f"Unsupported IUPAC base {ch!r} in motif {motif!r}")
        if len(bases) == 1:
            parts.append(bases[0])
        elif ch == "N":
            parts.append("[ACGT]")
        else:
            parts.append("[" + "".join(bases) + "]")
    return "".join(parts)


def load_fasta_contigs(ref_path: Path) -> Dict[str, str]:
    contigs: Dict[str, str] = {}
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
                    contigs[name] = "".join(chunks).upper()
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
    if name is not None:
        contigs[name] = "".join(chunks).upper()
    return contigs


def load_site_calls(
    sample_dir: Path,
    contig: str,
    context: str,
    *,
    min_cov: int = 1,
) -> Dict[Tuple[int, str], Tuple[int, int]]:
    """Return mapping ``(pos_1based, '+'|'-') -> (mC, uC)``."""
    out: Dict[Tuple[int, str], Tuple[int, int]] = {}
    h5_path = sample_dir / f"{contig}-{context}.h5"
    txt_path = sample_dir / f"{contig}-{context}.txt"

    if h5_path.is_file():
        try:
            import h5py  # type: ignore[import-not-found]
        except ImportError:
            h5py = None
        if h5py is not None:
            try:
                import hdf5plugin  # type: ignore[import-not-found]  # noqa: F401
            except ImportError:
                pass
            with h5py.File(h5_path, "r") as fh:
                if "methylation_data" in fh:
                    arr = fh["methylation_data"][:]
                    for rec in arr:
                        mc = int(rec["mC"])
                        uc = int(rec["uC"])
                        if mc + uc < min_cov:
                            continue
                        strand = "-" if ((int(rec["tnc"]) >> 7) & 1) else "+"
                        out[(int(rec["pos"]), strand)] = (mc, uc)
            return out

    if txt_path.is_file():
        for line in txt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            pos = int(parts[0])
            strand = parts[1].strip()
            mc = int(parts[2])
            uc = int(parts[3])
            if mc + uc >= min_cov:
                out[(pos, strand)] = (mc, uc)
    return out


@dataclass(frozen=True)
class KnownMotifSpec:
    motif: str
    mod_type: str
    mod_position: int  # 1-based on motif
    rm_system: str = ""
    notes: str = ""


def load_known_motifs_tsv(path: Path) -> List[KnownMotifSpec]:
    specs: List[KnownMotifSpec] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return specs
    header = [h.strip() for h in lines[0].split("\t")]
    idx = {col: i for i, col in enumerate(header)}
    for raw in lines[1:]:
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        cols = raw.split("\t")
        motif = cols[idx["motif"]].strip().upper()
        mod_type = cols[idx["mod_type"]].strip()
        mod_pos = int(cols[idx["mod_position"]].strip())
        rm_sys = cols[idx["rm_system"]].strip() if "rm_system" in idx and idx["rm_system"] < len(cols) else ""
        notes = cols[idx["notes"]].strip() if "notes" in idx and idx["notes"] < len(cols) else ""
        specs.append(KnownMotifSpec(motif=motif, mod_type=mod_type, mod_position=mod_pos, rm_system=rm_sys, notes=notes))
    return specs


def evaluate_motif(
    motif: str,
    mod_type: str,
    mod_position: int,
    contigs: Dict[str, str],
    calls_by_contig: Dict[str, Dict[Tuple[int, str], Tuple[int, int]]],
    *,
    meth_threshold: float = 0.5,
    rm_system: str = "",
    discovery_source: str = "known",
    bg_meth_rate: float = 0.05,
) -> Dict[str, Any]:
    motif_u = motif.upper()
    m_len = len(motif_u)
    rc_motif = reverse_complement_iupac(motif_u)
    fwd_pat = re.compile(f"(?=({iupac_to_regex(motif_u)}))")
    rev_pat = re.compile(f"(?=({iupac_to_regex(rc_motif)}))")
    rc_mod_offset_0 = m_len - mod_position

    n_sites = 0
    n_covered = 0
    n_meth_sites = 0
    cov_sum = 0
    frac_sum = 0.0

    for cname, seq in contigs.items():
        calls = calls_by_contig.get(cname, {})
        # '+' strand motif hits
        for m in fwd_pat.finditer(seq):
            pos_1based = m.start() + (mod_position - 1) + 1
            n_sites += 1
            cu = calls.get((pos_1based, "+"))
            if cu is not None:
                tot = cu[0] + cu[1]
                if tot > 0:
                    n_covered += 1
                    cov_sum += tot
                    frac = cu[0] / tot
                    frac_sum += frac
                    if frac >= meth_threshold:
                        n_meth_sites += 1
        # '-' strand reverse-complement hits
        for m in rev_pat.finditer(seq):
            pos_1based = m.start() + rc_mod_offset_0 + 1
            n_sites += 1
            cu = calls.get((pos_1based, "-"))
            if cu is not None:
                tot = cu[0] + cu[1]
                if tot > 0:
                    n_covered += 1
                    cov_sum += tot
                    frac = cu[0] / tot
                    frac_sum += frac
                    if frac >= meth_threshold:
                        n_meth_sites += 1

    return _finalize_eval(
        motif_u, mod_type, mod_position, rm_system, discovery_source, bg_meth_rate,
        n_sites, n_covered, n_meth_sites, cov_sum, frac_sum,
    )


def _finalize_eval(
    motif_u: str,
    mod_type: str,
    mod_position: int,
    rm_system: str,
    discovery_source: str,
    bg_meth_rate: float,
    n_sites: int,
    n_covered: int,
    n_meth_sites: int,
    cov_sum: int,
    frac_sum: float,
) -> Dict[str, Any]:
    mean_meth = (frac_sum / n_covered) if n_covered > 0 else 0.0
    frac_meth = (n_meth_sites / n_covered) if n_covered > 0 else 0.0
    mean_cov = (cov_sum / n_covered) if n_covered > 0 else 0.0
    p0 = min(0.95, max(0.005, bg_meth_rate))
    se = math.sqrt((p0 * (1.0 - p0)) / max(1, n_covered))
    z_score = ((frac_meth - p0) / se) if n_covered > 0 else 0.0

    return {
        "feature_id": f"{mod_type}:{motif_u}:{mod_position}",
        "motif": motif_u,
        "mod_type": mod_type,
        "mod_position": mod_position,
        "rm_system": rm_system,
        "discovery_source": discovery_source,
        "n_sites": n_sites,
        "n_covered_sites": n_covered,
        "n_methylated_sites": n_meth_sites,
        "mean_methylation": round(mean_meth, 6),
        "fraction_methylated_sites": round(frac_meth, 6),
        "mean_coverage": round(mean_cov, 4),
        "enrichment_score": round(max(0.0, z_score), 4),
    }


def _oriented_window(seq: str, pos_1based: int, strand: str, left: int, right: int) -> Optional[str]:
    idx = pos_1based - 1
    if strand == "+":
        if idx - left < 0 or idx + right >= len(seq):
            return None
        return seq[idx - left : idx + right + 1]
    # '-' strand: 5'->3' on opposite strand means take [idx - right .. idx + left] and revcomp
    if idx - right < 0 or idx + left >= len(seq):
        return None
    raw = seq[idx - right : idx + left + 1]
    return reverse_complement_iupac(raw)


def _collapse_pairwise_iupac(
    candidates: List[Tuple[str, int, int, int]],
    *,
    min_motif_fraction: float,
    min_motif_sites: int,
) -> List[Tuple[str, int, int, int]]:
    """Collapse exact k-mers differing at 1 non-anchor position into IUPAC 2-base symbols (e.g. CCAGG+CCTGG->CCWGG)."""
    collapsed: List[Tuple[str, int, int, int]] = []
    used: set[Tuple[str, int]] = set()
    by_len_offset: Dict[Tuple[int, int], List[Tuple[str, int, int, int]]] = {}
    for item in candidates:
        by_len_offset.setdefault((len(item[0]), item[1]), []).append(item)

    for (mlen, mpos), items in by_len_offset.items():
        n = len(items)
        for i in range(n):
            m1, p1, m_cnt1, tot1 = items[i]
            if (m1, p1) in used:
                continue
            for j in range(i + 1, n):
                m2, p2, m_cnt2, tot2 = items[j]
                if (m2, p2) in used:
                    continue
                diffs = [idx for idx in range(mlen) if m1[idx] != m2[idx]]
                if len(diffs) != 1:
                    continue
                d_idx = diffs[0]
                if d_idx + 1 == mpos:  # do not wildcard the modified base itself
                    continue
                sym = _PAIR_TO_IUPAC.get(frozenset((m1[d_idx], m2[d_idx])))
                if not sym:
                    continue
                comb_m = m_cnt1 + m_cnt2
                comb_t = tot1 + tot2
                if comb_m >= min_motif_sites and (comb_m / max(1, comb_t)) >= min_motif_fraction:
                    merged_seq = m1[:d_idx] + sym + m1[d_idx + 1 :]
                    collapsed.append((merged_seq, mpos, comb_m, comb_t))
                    used.add((m1, p1))
                    used.add((m2, p2))
                    break
    for item in candidates:
        if (item[0], item[1]) not in used:
            collapsed.append(item)
    return collapsed


def _non_n_len(m: str) -> int:
    return sum(1 for ch in m if ch != "N")


def _is_submotif(short_m: str, short_pos: int, long_m: str, long_pos: int) -> bool:
    if len(short_m) >= len(long_m):
        return False
    for idx in range(len(long_m) - len(short_m) + 1):
        if idx + short_pos != long_pos:
            continue
        sub = long_m[idx : idx + len(short_m)]
        if all(
            _IUPAC_SET.get(sub[j], frozenset()) <= _IUPAC_SET.get(short_m[j], frozenset())
            for j in range(len(short_m))
        ):
            return True
    return False


def _is_redundant(
    motif_seq: str, mpos: int, m_cnt: int, frac: float, selected_items: List[Tuple[str, int, int, float]]
) -> bool:
    for s_motif, s_pos, s_mcnt, s_frac in selected_items:
        if len(s_motif) == len(motif_seq) and s_motif == motif_seq and s_pos == mpos:
            return True
        if _is_submotif(s_motif, s_pos, motif_seq, mpos):
            if s_mcnt > m_cnt or s_frac > frac:
                return True
        if _is_submotif(motif_seq, mpos, s_motif, s_pos):
            if s_mcnt >= 0.9 * m_cnt and s_frac >= frac - 0.02:
                return True
    return False


def _prune_subsumed_motifs(
    selected_items: List[Tuple[str, int, int, float]],
    results: List[Dict[str, Any]],
) -> Tuple[List[Tuple[str, int, int, float]], List[Dict[str, Any]]]:
    """Drop flanking extensions subsumed by a shorter core motif with more sites and comparable fraction."""
    kept_items: List[Tuple[str, int, int, float]] = []
    kept_results: List[Dict[str, Any]] = []
    for item, ev in zip(selected_items, results):
        long_m, long_pos, long_mcnt, long_frac = item
        subsumed = any(
            _is_submotif(short_m, short_pos, long_m, long_pos)
            and short_mcnt > long_mcnt
            and short_frac >= long_frac - 0.05
            for short_m, short_pos, short_mcnt, short_frac in selected_items
        )
        if not subsumed:
            kept_items.append(item)
            kept_results.append(ev)
    return kept_items, kept_results


def discover_denovo_motifs(
    context: str,
    contigs: Dict[str, str],
    calls_by_contig: Dict[str, Dict[Tuple[int, str], Tuple[int, int]]],
    *,
    meth_threshold: float = 0.5,
    min_motif_sites: int = 3,
    min_motif_fraction: float = 0.5,
) -> List[Dict[str, Any]]:
    target_base = _CONTEXT_TARGET_BASE.get(context)
    if target_base is None:
        return []

    total_covered = 0
    total_meth = 0
    covered_sites: List[Tuple[str, int, str, bool]] = []
    for cname, calls in calls_by_contig.items():
        seq = contigs.get(cname, "")
        for (pos_1b, strand), (mc, uc) in calls.items():
            tot = mc + uc
            if tot <= 0 or pos_1b < 1 or pos_1b > len(seq):
                continue
            is_m = (mc / tot) >= meth_threshold
            covered_sites.append((cname, pos_1b, strand, is_m))
            total_covered += 1
            if is_m:
                total_meth += 1

    if total_meth < min_motif_sites or total_covered == 0:
        return []
    bg_rate = total_meth / total_covered

    # 1) Type II / Type III contiguous motifs (k=4, 5, 6)
    exact_candidates: List[Tuple[str, int, int, int]] = []
    for k in (4, 5, 6):
        for offset_0 in range(k):
            left = offset_0
            right = k - 1 - offset_0
            counts: Dict[str, List[int]] = {}
            for cname, pos_1b, strand, is_m in covered_sites:
                win = _oriented_window(contigs[cname], pos_1b, strand, left, right)
                if win is None or any(ch not in "ACGT" for ch in win):
                    continue
                if win[offset_0] != target_base:
                    continue
                rec = counts.setdefault(win, [0, 0])
                rec[1] += 1
                if is_m:
                    rec[0] += 1
            for motif_seq, (m_cnt, tot_cnt) in counts.items():
                if m_cnt >= min_motif_sites and tot_cnt >= min_motif_sites:
                    frac = m_cnt / tot_cnt
                    if frac >= min_motif_fraction and frac > bg_rate + 0.15:
                        exact_candidates.append((motif_seq, offset_0 + 1, m_cnt, tot_cnt))

    merged_candidates = _collapse_pairwise_iupac(
        exact_candidates,
        min_motif_fraction=min_motif_fraction,
        min_motif_sites=min_motif_sites,
    )

    # Prefer higher methylated fraction, higher methylated count, then HIGHER specificity
    # (longer motif when it keeps the same methylated sites, e.g. CCWGG over CCWG/CWGG;
    # meanwhile GATC keeps 2-4x more sites than a single flanking 5-mer like AGATC).
    merged_candidates.sort(
        key=lambda x: (-(x[2] / max(1, x[3])), -x[2], -_non_n_len(x[0]), x[0])
    )

    selected_items: List[Tuple[str, int, int, float]] = []
    results: List[Dict[str, Any]] = []

    for motif_seq, mpos, m_cnt, tot_cnt in merged_candidates:
        frac = m_cnt / max(1, tot_cnt)
        # Skip if an already-selected motif relates cleanly to this candidate:
        # - if already selected s is shorter and has MORE methylated sites (m_s > m_cnt / 0.9), prune this narrow extension (AGATC < GATC)
        # - if already selected s is longer/specific and explains >= this candidate's sites (e.g. CCWGG > CCWG), prune truncated sub-motif
        redundant = False
        for s_motif, s_pos, s_mcnt, s_frac in selected_items:
            if len(s_motif) == len(motif_seq) and s_motif == motif_seq and s_pos == mpos:
                redundant = True
                break
            if _is_submotif(s_motif, s_pos, motif_seq, mpos):
                if s_mcnt > m_cnt or s_frac > frac:
                    redundant = True
                    break
            if _is_submotif(motif_seq, mpos, s_motif, s_pos):
                if s_mcnt >= 0.9 * m_cnt and s_frac >= frac - 0.02:
                    redundant = True
                    break
        if redundant:
            continue

        ev = evaluate_motif(
            motif_seq,
            context,
            mpos,
            contigs,
            calls_by_contig,
            meth_threshold=meth_threshold,
            discovery_source="denovo_type_ii",
            bg_meth_rate=bg_rate,
        )
        if (
            ev["n_methylated_sites"] >= min_motif_sites
            and ev["fraction_methylated_sites"] >= min_motif_fraction
            and ev["enrichment_score"] >= 2.0
        ):
            selected_items.append((motif_seq, mpos, ev["n_methylated_sites"], ev["fraction_methylated_sites"]))
            results.append(ev)

    selected_items, results = _prune_subsumed_motifs(selected_items, results)

    # Track methylated sites already explained by selected Type II/III motifs so Type I bipartite search
    # focuses on unexplained methylated sites (e.g. EcoKI AACNNNNNNGTGC).
    explained_sites: set[Tuple[str, int, str]] = set()
    for s_motif, s_pos, _, _ in selected_items:
        rc_m = reverse_complement_iupac(s_motif)
        f_pat = re.compile(f"(?=({iupac_to_regex(s_motif)}))")
        r_pat = re.compile(f"(?=({iupac_to_regex(rc_m)}))")
        rc_off = len(s_motif) - s_pos
        for cname, seq in contigs.items():
            for m in f_pat.finditer(seq):
                explained_sites.add((cname, m.start() + s_pos, "+"))
            for m in r_pat.finditer(seq):
                explained_sites.add((cname, m.start() + rc_off + 1, "-"))

    # 2) Type I bipartite motifs: (3,3), (3,4), (4,3) flanks + N{4..8} spacer (m6A / m4C)
    # e.g. EcoKI AACNNNNNNGTGC (3+6+4) / GCACNNNNNNGTT (4+6+3)
    bipartite_candidates: List[Tuple[str, int, int, int]] = []
    for pre, suf in ((3, 3), (3, 4), (4, 3)):
        for spacer in range(4, 9):
            total_len = pre + suf + spacer
            for mod_off0 in range(pre):
                left = mod_off0
                right = total_len - 1 - mod_off0
                bcounts: Dict[str, List[int]] = {}
                for cname, pos_1b, strand, is_m in covered_sites:
                    if is_m and (cname, pos_1b, strand) in explained_sites:
                        continue
                    win = _oriented_window(contigs[cname], pos_1b, strand, left, right)
                    if win is None or any(ch not in "ACGT" for ch in win):
                        continue
                    if win[mod_off0] != target_base:
                        continue
                    key = f"{win[:pre]}{'N' * spacer}{win[-suf:]}"
                    rec = bcounts.setdefault(key, [0, 0])
                    rec[1] += 1
                    if is_m:
                        rec[0] += 1
                for bmotif, (m_cnt, tot_cnt) in bcounts.items():
                    if m_cnt >= min_motif_sites and tot_cnt >= min_motif_sites:
                        frac = m_cnt / tot_cnt
                        if frac >= min_motif_fraction and frac > bg_rate + 0.15:
                            bipartite_candidates.append((bmotif, mod_off0 + 1, m_cnt, tot_cnt))

    bipartite_candidates.sort(key=lambda x: (-(x[2] / max(1, x[3])), -x[2], -_non_n_len(x[0]), x[0]))
    filtered_bipartite: List[Tuple[str, int, int, int]] = []
    for bmotif, mpos, m_cnt, tot_cnt in bipartite_candidates:
        first_n = bmotif.find("N")
        last_n = bmotif.rfind("N")
        prefix = bmotif[:first_n] if first_n >= 0 else bmotif
        suffix = bmotif[last_n + 1 :] if last_n >= 0 else ""
        if any(s_motif in prefix or s_motif in suffix for s_motif, _, _, _ in selected_items):
            continue
        filtered_bipartite.append((bmotif, mpos, m_cnt, tot_cnt))
        if len(filtered_bipartite) >= 32:
            break

    bi_selected: List[Tuple[str, int, int, float]] = []
    bi_results: List[Dict[str, Any]] = []
    for bmotif, mpos, _, _ in filtered_bipartite:
        ev = evaluate_motif(
            bmotif,
            context,
            mpos,
            contigs,
            calls_by_contig,
            meth_threshold=meth_threshold,
            discovery_source="denovo_type_i",
            bg_meth_rate=bg_rate,
        )
        if (
            ev["n_methylated_sites"] >= min_motif_sites
            and ev["fraction_methylated_sites"] >= min_motif_fraction
            and ev["enrichment_score"] >= 2.0
        ):
            bi_selected.append((bmotif, mpos, ev["n_methylated_sites"], ev["fraction_methylated_sites"]))
            bi_results.append(ev)
    _, bi_results = _prune_subsumed_motifs(bi_selected, bi_results)
    results.extend(bi_results)

    return results


class MojoMotifEngine:
    """Runs ``longread/src/motif_engine.mojo`` for one context's site calls.

    All genome scans, per-site methylation accumulation and window histograms
    execute in Mojo; this class only writes inputs and parses outputs.
    """

    def __init__(
        self,
        *,
        ref_path: Path,
        contigs: Dict[str, str],
        calls_by_contig: Dict[str, Dict[Tuple[int, str], Tuple[int, int]]],
        device: str,
        meth_threshold: float,
        work_dir: Path,
        target_accelerator: Optional[str] = None,
    ) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from longread_align import mojo_engine_binary, mojo_engine_env

        self.argv0 = (
            mojo_engine_binary(
                "motif_engine", device, target_accelerator=target_accelerator
            )
            if target_accelerator
            else mojo_engine_binary("motif_engine", device)
        )
        self.env = mojo_engine_env(device)
        self.ref_path = ref_path
        self.device = device
        self.meth_threshold = meth_threshold
        self.work_dir = work_dir
        self.report: Dict[str, str] = {}
        self.calls = 0
        names = list(contigs.keys())
        self.sites_path = work_dir / "sites.tsv"
        with self.sites_path.open("w", encoding="utf-8", newline="\n") as fh:
            for ci, cname in enumerate(names):
                for (pos, strand), (mc, uc) in calls_by_contig.get(cname, {}).items():
                    fh.write(f"{ci}\t{pos}\t{1 if strand == '-' else 0}\t{mc}\t{uc}\n")

    def run(self, jobs: List[str]) -> List[List[str]]:
        import struct
        import subprocess

        self.calls += 1
        jobs_path = self.work_dir / f"jobs{self.calls}.tsv"
        out_path = self.work_dir / f"out{self.calls}.tsv"
        rep_path = self.work_dir / f"report{self.calls}.txt"
        jobs_path.write_text("".join(j + "\n" for j in jobs), encoding="utf-8")
        subprocess.run(
            self.argv0
            + [
                "-ref", str(self.ref_path),
                "-sites", str(self.sites_path),
                "-jobs", str(jobs_path),
                "-out", str(out_path),
                "-report", str(rep_path),
                "-device", self.device,
                "-threshold", repr(float(self.meth_threshold)),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            env=self.env,
        )
        for line in rep_path.read_text(encoding="utf-8").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                self.report[k] = v
        rows = [r.split("\t") for r in out_path.read_text(encoding="utf-8").splitlines() if r]
        for r in rows:
            if r[0] == "E":
                r[6] = repr(struct.unpack("<d", struct.pack("<Q", int(r[6])))[0])
        return rows

    def evaluate_many(
        self, specs: List[Tuple[str, str, int, str, str, float]], pre_jobs: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """specs: (motif, mod_type, mod_position, rm_system, source, bg_rate)."""
        if not specs:
            return []
        jobs = list(pre_jobs or [])
        first = len(jobs)
        jobs += [f"E\t{m.upper()}\t{pos}" for m, _, pos, _, _, _ in specs]
        rows = {int(r[1]): r for r in self.run(jobs) if r[0] == "E"}
        out: List[Dict[str, Any]] = []
        for i, (m, mod_type, pos, rm, src, bg) in enumerate(specs):
            r = rows[first + i]
            out.append(
                _finalize_eval(
                    m.upper(), mod_type, pos, rm, src, bg,
                    int(r[2]), int(r[3]), int(r[4]), int(r[5]), float(r[6]),
                )
            )
        return out

    def window_counts(self, specs: List[Tuple[int, int, int, int, str, bool]], pre_jobs: Optional[List[str]] = None) -> List[List[Tuple[str, int, int]]]:
        jobs = list(pre_jobs or [])
        first = len(jobs)
        jobs += [f"W\t{l}\t{r}\t{p}\t{s}\t{t}\t{1 if x else 0}" for l, r, p, s, t, x in specs]
        res: List[List[Tuple[str, int, int]]] = [[] for _ in specs]
        for row in self.run(jobs):
            if row[0] == "W":
                res[int(row[1]) - first].append((row[2], int(row[3]), int(row[4])))
        return res


def discover_denovo_motifs_mojo(
    context: str,
    contigs: Dict[str, str],
    calls_by_contig: Dict[str, Dict[Tuple[int, str], Tuple[int, int]]],
    engine: MojoMotifEngine,
    *,
    meth_threshold: float = 0.5,
    min_motif_sites: int = 3,
    min_motif_fraction: float = 0.5,
) -> List[Dict[str, Any]]:
    """Mojo-engine twin of :func:`discover_denovo_motifs` (same selection rules)."""
    target_base = _CONTEXT_TARGET_BASE.get(context)
    if target_base is None:
        return []
    total_covered = 0
    total_meth = 0
    for cname, calls in calls_by_contig.items():
        seq_len = len(contigs.get(cname, ""))
        for (pos_1b, _strand), (mc, uc) in calls.items():
            tot = mc + uc
            if tot <= 0 or pos_1b < 1 or pos_1b > seq_len:
                continue
            total_covered += 1
            if (mc / tot) >= meth_threshold:
                total_meth += 1
    if total_meth < min_motif_sites or total_covered == 0:
        return []
    bg_rate = total_meth / total_covered

    w_specs: List[Tuple[int, int, int, int, str, bool]] = []
    w_meta: List[int] = []
    for k in (4, 5, 6):
        for offset_0 in range(k):
            w_specs.append((offset_0, k - 1 - offset_0, k, 0, target_base, False))
            w_meta.append(offset_0)
    exact_candidates: List[Tuple[str, int, int, int]] = []
    for offset_0, bins in zip(w_meta, engine.window_counts(w_specs)):
        for motif_seq, m_cnt, tot_cnt in bins:
            if m_cnt >= min_motif_sites and tot_cnt >= min_motif_sites:
                frac = m_cnt / tot_cnt
                if frac >= min_motif_fraction and frac > bg_rate + 0.15:
                    exact_candidates.append((motif_seq, offset_0 + 1, m_cnt, tot_cnt))

    merged_candidates = _collapse_pairwise_iupac(
        exact_candidates,
        min_motif_fraction=min_motif_fraction,
        min_motif_sites=min_motif_sites,
    )
    merged_candidates.sort(
        key=lambda x: (-(x[2] / max(1, x[3])), -x[2], -_non_n_len(x[0]), x[0])
    )
    # Evaluate every candidate in one Mojo pass; selection below is sequential
    # exactly like the reference, so results are identical.
    evals = engine.evaluate_many(
        [(m, context, pos, "", "denovo_type_ii", bg_rate) for m, pos, _, _ in merged_candidates]
    )
    selected_items: List[Tuple[str, int, int, float]] = []
    results: List[Dict[str, Any]] = []
    for (motif_seq, mpos, m_cnt, tot_cnt), ev in zip(merged_candidates, evals):
        frac = m_cnt / max(1, tot_cnt)
        if _is_redundant(motif_seq, mpos, m_cnt, frac, selected_items):
            continue
        if (
            ev["n_methylated_sites"] >= min_motif_sites
            and ev["fraction_methylated_sites"] >= min_motif_fraction
            and ev["enrichment_score"] >= 2.0
        ):
            selected_items.append((motif_seq, mpos, ev["n_methylated_sites"], ev["fraction_methylated_sites"]))
            results.append(ev)

    selected_items, results = _prune_subsumed_motifs(selected_items, results)

    x_jobs = [f"X\t{s_motif}\t{s_pos}" for s_motif, s_pos, _, _ in selected_items]
    b_specs: List[Tuple[int, int, int, int, str, bool]] = []
    b_meta: List[int] = []
    for pre, suf in ((3, 3), (3, 4), (4, 3)):
        for spacer in range(4, 9):
            total_len = pre + suf + spacer
            for mod_off0 in range(pre):
                b_specs.append((mod_off0, total_len - 1 - mod_off0, pre, suf, target_base, True))
                b_meta.append(mod_off0)
    bipartite_candidates: List[Tuple[str, int, int, int]] = []
    for mod_off0, bins in zip(b_meta, engine.window_counts(b_specs, pre_jobs=x_jobs)):
        for bmotif, m_cnt, tot_cnt in bins:
            if m_cnt >= min_motif_sites and tot_cnt >= min_motif_sites:
                frac = m_cnt / tot_cnt
                if frac >= min_motif_fraction and frac > bg_rate + 0.15:
                    bipartite_candidates.append((bmotif, mod_off0 + 1, m_cnt, tot_cnt))
    bipartite_candidates.sort(key=lambda x: (-(x[2] / max(1, x[3])), -x[2], -_non_n_len(x[0]), x[0]))
    todo: List[Tuple[str, int]] = []
    for bmotif, mpos, _, _ in bipartite_candidates:
        first_n = bmotif.find("N")
        last_n = bmotif.rfind("N")
        prefix = bmotif[:first_n] if first_n >= 0 else bmotif
        suffix = bmotif[last_n + 1 :] if last_n >= 0 else ""
        if any(s_motif in prefix or s_motif in suffix for s_motif, _, _, _ in selected_items):
            continue
        todo.append((bmotif, mpos))
        if len(todo) >= 32:
            break
    bi_selected: List[Tuple[str, int, int, float]] = []
    bi_results: List[Dict[str, Any]] = []
    for ev in engine.evaluate_many([(m, context, pos, "", "denovo_type_i", bg_rate) for m, pos in todo]):
        if (
            ev["n_methylated_sites"] >= min_motif_sites
            and ev["fraction_methylated_sites"] >= min_motif_fraction
            and ev["enrichment_score"] >= 2.0
        ):
            bi_selected.append((ev["motif"], ev["mod_position"], ev["n_methylated_sites"], ev["fraction_methylated_sites"]))
            bi_results.append(ev)
    _, bi_results = _prune_subsumed_motifs(bi_selected, bi_results)
    results.extend(bi_results)
    return results


def profile_sample_motifs(
    *,
    sample_dir: Path,
    ref_path: Path,
    sample_id: str,
    out_dir: Optional[Path] = None,
    contexts: Sequence[str] = ("m6A", "m4C", "5mC"),
    known_motifs_path: Optional[Path] = None,
    device: str = "auto",
    min_cov: int = 1,
    meth_threshold: float = 0.5,
    min_motif_sites: int = 3,
    min_motif_fraction: float = 0.5,
    engine: str = "mojo",
    target_accelerator: Optional[str] = None,
) -> Dict[str, Any]:
    if engine not in {"mojo", "python"}:
        raise ValueError("engine must be 'mojo' or 'python'")
    dest_dir = out_dir if out_dir is not None else sample_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    contigs = load_fasta_contigs(ref_path)

    known_specs = load_known_motifs_tsv(known_motifs_path) if known_motifs_path else []
    merged_by_id: Dict[str, Dict[str, Any]] = {}
    engine_report: Dict[str, str] = (
        {"engine_backend": "python-reference"} if engine == "python" else {"engine_backend": "mojo-cpu-not-run"}
    )

    for ctx in contexts:
        calls_by_contig: Dict[str, Dict[Tuple[int, str], Tuple[int, int]]] = {}
        for cname in contigs:
            calls_by_contig[cname] = load_site_calls(
                sample_dir, cname, ctx, min_cov=min_cov
            )

        if engine == "mojo":
            import tempfile

            with tempfile.TemporaryDirectory(prefix="mojo_motif_") as tmp:
                eng = MojoMotifEngine(
                    ref_path=ref_path,
                    contigs=contigs,
                    calls_by_contig=calls_by_contig,
                    device=device,
                    meth_threshold=meth_threshold,
                    work_dir=Path(tmp),
                    target_accelerator=target_accelerator,
                )
                known_ctx = [ks for ks in known_specs if ks.mod_type == ctx]
                for ev in eng.evaluate_many(
                    [(ks.motif, ks.mod_type, ks.mod_position, ks.rm_system, "known", 0.05) for ks in known_ctx]
                ):
                    merged_by_id[ev["feature_id"]] = ev
                for dv in discover_denovo_motifs_mojo(
                    ctx,
                    contigs,
                    calls_by_contig,
                    eng,
                    meth_threshold=meth_threshold,
                    min_motif_sites=min_motif_sites,
                    min_motif_fraction=min_motif_fraction,
                ):
                    merged_by_id.setdefault(dv["feature_id"], dv)
                if eng.report:
                    engine_report = dict(eng.report)
            continue

        # Known motifs for this context
        for ks in known_specs:
            if ks.mod_type != ctx:
                continue
            ev = evaluate_motif(
                ks.motif,
                ks.mod_type,
                ks.mod_position,
                contigs,
                calls_by_contig,
                meth_threshold=meth_threshold,
                rm_system=ks.rm_system,
                discovery_source="known",
            )
            merged_by_id[ev["feature_id"]] = ev

        # De novo discovery (adds novel RM motifs not already evaluated via known TSV)
        for dv in discover_denovo_motifs(
            ctx,
            contigs,
            calls_by_contig,
            meth_threshold=meth_threshold,
            min_motif_sites=min_motif_sites,
            min_motif_fraction=min_motif_fraction,
        ):
            merged_by_id.setdefault(dv["feature_id"], dv)

    sorted_features = sorted(merged_by_id.keys())
    motifs_list = [merged_by_id[fid] for fid in sorted_features]

    # Write omics_features feature_store HDF5 when h5py + numpy are present
    h5_written: Optional[str] = None
    try:
        import h5py  # type: ignore[import-not-found]
        import numpy as np
    except ImportError:
        h5py = None
        np = None  # type: ignore[assignment]

    if h5py is not None and np is not None:
        h5_out = dest_dir / f"{sample_id}.motifs.h5"
        with h5py.File(h5_out, "w") as fh:
            dt = h5py.string_dtype(encoding="utf-8")
            fh.create_dataset("feature_id", data=np.asarray(sorted_features, dtype=object), dtype=dt)
            fh.create_dataset(
                "value",
                data=np.asarray([float(m["mean_methylation"]) for m in motifs_list], dtype=np.float64),
            )
            fh.create_dataset(
                "n_sites",
                data=np.asarray([float(m["n_sites"]) for m in motifs_list], dtype=np.float64),
            )
            fh.create_dataset(
                "fraction_methylated_sites",
                data=np.asarray([float(m["fraction_methylated_sites"]) for m in motifs_list], dtype=np.float64),
            )
            fh.create_dataset(
                "mean_coverage",
                data=np.asarray([float(m["mean_coverage"]) for m in motifs_list], dtype=np.float64),
            )
            fh.create_dataset(
                "enrichment_score",
                data=np.asarray([float(m["enrichment_score"]) for m in motifs_list], dtype=np.float64),
            )
            fh.attrs["source"] = "goliath_align_motif_profile"
            fh.attrs["kind"] = "motifs"
            fh.attrs["n_features"] = len(sorted_features)
            fh.attrs["sample_id"] = sample_id
        h5_written = str(h5_out)

    summary_out = dest_dir / f"{sample_id}.motifs_summary.json"
    summary: Dict[str, Any] = {
        "schema_name": "goliath_align.motif_profile",
        "schema_version": "1.0.0",
        "tool": "GoliathAlign",
        "action": "sample.goliath_motif_profile",
        "sample_id": sample_id,
        "device": device,
        "engine": "mojo_motif_profile" if engine == "mojo" else "python_reference",
        "engine_backend": engine_report.get("engine_backend", "unknown"),
        "engine_report": engine_report,
        "contexts": list(contexts),
        "n_motifs": len(motifs_list),
        "motifs_h5": h5_written,
        "motifs": motifs_list,
    }
    summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _normalize_single_dash_argv(argv: List[str]) -> List[str]:
    out: List[str] = []
    for tok in argv:
        if tok.startswith("-") and not tok.startswith("--") and len(tok) > 2:
            out.append("--" + tok[1:])
        else:
            out.append(tok)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="MojoMotifProfile")
    parser.add_argument("--sample_dir", required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--sample_id", required=True)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--contexts", default="m6A,m4C,5mC")
    parser.add_argument("--known_motifs", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--target_accelerator", default=None)
    parser.add_argument("--min_cov", type=int, default=1)
    parser.add_argument("--meth_threshold", type=float, default=0.5)
    parser.add_argument("--min_motif_sites", type=int, default=3)
    parser.add_argument("--min_motif_fraction", type=float, default=0.5)
    parser.add_argument("--engine", default="mojo", choices=["mojo", "python"])
    ns = parser.parse_args(_normalize_single_dash_argv(raw))

    contexts = [c.strip() for c in ns.contexts.split(",") if c.strip()]
    profile_sample_motifs(
        sample_dir=Path(ns.sample_dir),
        ref_path=Path(ns.ref),
        sample_id=ns.sample_id,
        out_dir=Path(ns.out_dir) if ns.out_dir else None,
        contexts=contexts,
        known_motifs_path=Path(ns.known_motifs) if ns.known_motifs else None,
        device=ns.device,
        min_cov=ns.min_cov,
        meth_threshold=ns.meth_threshold,
        min_motif_sites=ns.min_motif_sites,
        min_motif_fraction=ns.min_motif_fraction,
        engine=ns.engine,
        target_accelerator=ns.target_accelerator,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
