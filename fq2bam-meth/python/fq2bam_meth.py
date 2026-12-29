"""MojoFq2bamMeth — portable linear WGBS Align (Clara fq2bam_meth substitute).

Directional C↔T / G↔A conversion + **Mojo linear GPU mapper** (NVIDIA / AMD)
against a C2T-converted reference. Parity/speed engines finish with samtools
fixmate/sort/markdup; the FM engine writes a GPU coordinate-sorted,
dup-marked BAM and only indexes. Emits a Parabricks-shaped metrics JSON
subset and qc-metrics directory consumed by methyl_alignment_qc.

Mapper selection (``METHYLGRAPHER_LINEAR_MAPPER``):

- ``mojo`` (default when GPU/device path ready) — ``src/linear_mapper.mojo``
- ``bwa`` — CPU fallback via BWA-MEM

Mojo GPU engine (``METHYLGRAPHER_LINEAR_ENGINE``):

- ``fm`` (default) — BWA-MEM-style FM-index mapper (``linear_gpu_fm.mojo``)
- ``parity`` / ``science`` — frozen k-mer mapper (``linear_gpu_locate.mojo``)
- ``speed`` — experimental k-mer consensus mapper

Device selection mirrors Giraffe: ``-device auto|cpu|nvidia|amd`` /
``METHYLGRAPHER_ALIGN_DEVICE``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, NamedTuple, Optional

def _load_goliath_runtime():
    _gpu_common_py = str(Path(__file__).resolve().parents[2] / "gpu-common" / "python")
    if Path(_gpu_common_py).is_dir() and _gpu_common_py not in sys.path:
        sys.path.insert(0, _gpu_common_py)
    try:
        from goliath_runtime import (
            apply_subprocess_env_utf8,
            bootstrap_cli_runtime,
            popen_utf8,
            subprocess_run_text,
        )

        return (
            apply_subprocess_env_utf8,
            bootstrap_cli_runtime,
            popen_utf8,
            subprocess_run_text,
        )
    except ImportError:
        from engine.goliath_runtime import (
            apply_subprocess_env_utf8,
            bootstrap_cli_runtime,
            popen_utf8,
            subprocess_run_text,
        )

        return (
            apply_subprocess_env_utf8,
            bootstrap_cli_runtime,
            popen_utf8,
            subprocess_run_text,
        )


try:
    (
        apply_subprocess_env_utf8,
        bootstrap_cli_runtime,
        popen_utf8,
        subprocess_run_text,
    ) = _load_goliath_runtime()
    bootstrap_cli_runtime()
except ImportError:

    def apply_subprocess_env_utf8(env):  # type: ignore[no-redef]
        return dict(env if env is not None else os.environ)

    def subprocess_run_text(text: bool = True, **extra):  # type: ignore[no-redef]
        out = dict(extra)
        if text:
            out["text"] = True
            out.setdefault("encoding", "utf-8")
            out.setdefault("errors", "replace")
        return out

    def popen_utf8(args, **kwargs):  # type: ignore[no-redef]
        kw = dict(kwargs)
        if kw.get("stdout") == subprocess.PIPE or kw.get("stderr") == subprocess.PIPE:
            kw.setdefault("text", True)
            kw.setdefault("encoding", "utf-8")
            kw.setdefault("errors", "replace")
        return subprocess.Popen(list(args), **kw)

    def bootstrap_cli_runtime(**_kw):  # type: ignore[no-redef]
        pass


def _open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


_C2T_TABLE = str.maketrans("Cc", "Tt")
_G2A_TABLE = str.maketrans("Gg", "Aa")


def _convert_base(base: str, mode: str) -> str:
    b = base.upper()
    if mode == "C2T":
        return "T" if b == "C" else base
    if mode == "G2A":
        return "A" if b == "G" else base
    return base


def convert_fastq(src: Path, dst: Path, mode: str) -> None:
    """Directional convert; uses str.translate (not per-base Python loops)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    table = _C2T_TABLE if mode == "C2T" else _G2A_TABLE
    opener = gzip.open if str(dst).endswith(".gz") else open
    with _open_text(src) as fin, opener(dst, "wt", encoding="utf-8") as fout:
        while True:
            header = fin.readline()
            if not header:
                break
            seq = fin.readline()
            plus = fin.readline()
            qual = fin.readline()
            if not seq:
                break
            fout.write(header)
            fout.write(seq.translate(table))
            fout.write(plus if plus else "+\n")
            fout.write(qual if qual else "\n")


def convert_fasta_c2t(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("r", encoding="utf-8", errors="replace") as fin, dst.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            if line.startswith(">"):
                fout.write(line)
            else:
                fout.write("".join("T" if ch in "Cc" else ch for ch in line))


def fleet_bwameth_c2t_fasta(reference_fasta: Path) -> Path:
    """bwameth dual-strand FASTA (``f*``=C→T, ``r*``=G→A), Clara's index source."""
    return Path(str(reference_fasta) + ".bwameth.c2t")


def fleet_c2t_fasta(reference_fasta: Path) -> Path:
    """Sibling single-strand C2T FASTA (``${REF}.C2T.fa``) — legacy / incomplete."""
    return Path(str(reference_fasta) + ".C2T.fa")


def fleet_mojo_linear_cache_dir(reference_fasta: Path, k: int) -> Path:
    """Sibling Mojo k-mer cache (``${REF}.mojo_linear_k${k}/``), like bwameth."""
    return Path(str(reference_fasta) + f".mojo_linear_k{k}")


def fleet_bwameth_mojo_cache_dir(reference_fasta: Path, k: int) -> Path:
    """Dense pack beside bwameth.c2t (dual-strand; required for Clara map-rate)."""
    return Path(str(fleet_bwameth_c2t_fasta(reference_fasta)) + f".mojo_linear_k{k}")


def _is_fleet_genome_path(path: Path) -> bool:
    try:
        resolved = str(path.resolve())
    except OSError:
        resolved = str(path)
    return "/genomes/" in resolved or resolved.startswith("/work/genomes/")


def resolve_c2t_fasta(reference_fasta: Path, work: Path) -> Path:
    """Prefer bwameth dual-strand FASTA, then ``${REF}.C2T.fa``, else work/.

    Clara ``fq2bam_meth`` / bwameth index both strands (``f*`` + ``r*``). Mapping
    only against single-strand C2T caps map rate near ~40%.
    """
    bw = fleet_bwameth_c2t_fasta(reference_fasta)
    if bw.is_file():
        return bw
    fleet = fleet_c2t_fasta(reference_fasta)
    if fleet.is_file():
        return fleet
    if _is_fleet_genome_path(reference_fasta):
        # Prefer creating/using bwameth sibling when on fleet.
        return bw if bw.parent.exists() else fleet
    return work / (reference_fasta.name + ".C2T.fa")


def resolve_mojo_linear_cache_dir(
    reference_fasta: Path,
    work: Path,
    k: int,
    cache_dir: Optional[Path] = None,
) -> Path:
    """Resolve Mojo linear index dir: explicit → env → bwameth pack → C2T pack → work/."""
    if cache_dir is not None:
        return Path(cache_dir)
    env = os.environ.get("METHYLGRAPHER_LINEAR_CACHE_DIR", "").strip()
    if env:
        return Path(env)
    bw_pack = fleet_bwameth_mojo_cache_dir(reference_fasta, k)
    if (bw_pack / "kmers.bin").is_file() and (bw_pack / "meta.json").is_file():
        return bw_pack
    fleet = fleet_mojo_linear_cache_dir(reference_fasta, k)
    if (fleet / "kmers.bin").is_file() and (fleet / "meta.json").is_file():
        return fleet
    if (fleet / "hits.tsv").is_file():  # legacy text cache
        return fleet
    # Default build target: dual-strand pack next to bwameth.c2t when present.
    if fleet_bwameth_c2t_fasta(reference_fasta).is_file():
        return bw_pack
    if _is_fleet_genome_path(reference_fasta):
        return fleet
    return work / "mojo_linear_index"


def _run(cmd: List[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("COMMAND: " + " ".join(cmd) + "\n")
        proc = subprocess.run(
            cmd, capture_output=True, check=False, **subprocess_run_text()
        )
        if proc.stdout:
            log.write(proc.stdout)
        if proc.stderr:
            log.write(proc.stderr)
        if proc.returncode != 0:
            raise RuntimeError(
                proc.stderr.strip() or proc.stdout.strip() or f"command failed: {cmd[0]}"
            )


def _ensure_bwa_index(fasta: Path, log_path: Path) -> None:
    if (Path(str(fasta) + ".bwt")).is_file() or (Path(str(fasta) + ".bwt.2bit.64")).is_file():
        return
    bwa = shutil.which("bwa")
    if not bwa:
        raise RuntimeError("bwa not found on PATH (required for BWA fallback)")
    _run([bwa, "index", str(fasta)], log_path)


def _parse_flagstat(text: str) -> Dict[str, int]:
    out = {"total": 0, "mapped": 0, "paired": 0, "properly_paired": 0, "duplicates": 0}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            n = int(parts[0])
        except ValueError:
            continue
        if "in total" in line:
            out["total"] = n
        elif "mapped (" in line:
            out["mapped"] = n
        elif "paired in sequencing" in line:
            out["paired"] = n
        elif "properly paired" in line:
            out["properly_paired"] = n
        elif "duplicates" in line:
            out["duplicates"] = n
    return out


def _parse_samtools_stats(text: str) -> Dict[str, float]:
    """Extract useful SN fields from ``samtools stats``."""
    out: Dict[str, float] = {}
    for line in text.splitlines():
        if not line.startswith("SN"):
            continue
        # SN\tkey:\tvalue
        m = re.match(r"SN\t([^:]+):\t([0-9.]+)", line)
        if not m:
            continue
        key = m.group(1).strip().lower().replace(" ", "_")
        try:
            out[key] = float(m.group(2))
        except ValueError:
            continue
    return out


def write_parabricks_shaped_metrics(
    *,
    sample_id: str,
    out_json: Path,
    flagstat: Dict[str, int],
    stats: Optional[Dict[str, float]] = None,
    mean_insert: Optional[float] = None,
    deamination_qscore: int = 5,
    mapper: str = "mojo",
    device: str = "auto",
) -> None:
    """Parabricks-shaped JSON for methyl_alignment_qc.wgbs_parabricks_qc."""
    stats = stats or {}
    total = max(int(flagstat.get("total") or 0), 1)
    mapped = int(flagstat.get("mapped") or 0)
    pf = total
    bases_mapped = int(stats.get("bases_mapped_(cigar)", 0) or 0)
    if bases_mapped <= 0:
        bases_mapped = mapped * 100
    avg_qual = float(stats.get("average_quality", 36.0) or 36.0)
    insert = mean_insert
    if insert is None:
        insert = float(stats.get("insert_size_average", 200.0) or 200.0)
    # Cycle qualities: constant from samtools average (not Clara per-cycle).
    mean_quality = [float(avg_qual)] * 100
    q30_frac = min(max(avg_qual / 40.0, 0.0), 1.0)
    placeholders = ["pre_adapter_summaries.TOTAL_QSCORE", "gc_bias_summary"]
    payload = {
        "sample_id": sample_id,
        "engine": "mojo_fq2bam_meth",
        "mapper": mapper,
        "device": device,
        "metrics_source": "samtools+placeholders",
        "placeholder_fields": placeholders,
        "quality_yield": {
            "total_reads": total,
            "pf_reads": pf,
            "pf_bases": bases_mapped if bases_mapped > 0 else pf * 100,
            "pf_q30_bases": int((bases_mapped if bases_mapped > 0 else pf * 100) * q30_frac),
        },
        "mean_quality_by_cycle": {"mean_quality": mean_quality},
        "gc_bias_summary": {"at_dropout": 1.0, "gc_dropout": 1.0},
        "insert_size_metrics": {"median_insert_size": float(insert)},
        "pre_adapter_summaries": {
            "ARTIFACT_NAME": ["Deamination", "OxoG"],
            "TOTAL_QSCORE": [int(deamination_qscore), 40],
        },
        "alignment_summary": {
            "total_reads": total,
            "mapped_reads": mapped,
            "mapped_rate": mapped / total,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_picard_deduplicate_metrics(
    *,
    sample_id: str,
    out_path: Path,
    flagstat: Dict[str, int],
    library: Optional[str] = None,
) -> None:
    """Picard ``DeduplicationMetrics`` text for GoliathOmics ``methyl_qc``."""
    lib = library or sample_id
    total = int(flagstat.get("total") or 0)
    paired_seq = int(flagstat.get("paired") or 0)
    pairs_examined = paired_seq // 2
    mapped = int(flagstat.get("mapped") or 0)
    duplicates = int(flagstat.get("duplicates") or 0)
    unmapped_estimate = max(0, total - mapped)
    pair_dups = duplicates // 2 if paired_seq else 0
    unpaired_dups = duplicates - (pair_dups * 2)
    pct_dup = (duplicates / total) if total else 0.0
    est_lib = 0
    if pct_dup > 0 and pct_dup < 1 and pairs_examined > 0:
        est_lib = int(max(0, (pairs_examined - pair_dups) / (1.0 - pct_dup)))

    header = (
        "## METRICS CLASS\tpicard.sam.DuplicationMetrics\n"
        "LIBRARY\tUNPAIRED_READS_EXAMINED\tREAD_PAIRS_EXAMINED\t"
        "SECONDARY_OR_SUPPLEMENTARY_RDS\tUNMAPPED_READS\tUNPAIRED_READ_DUPLICATES\t"
        "READ_PAIR_DUPLICATES\tREAD_PAIR_OPTICAL_DUPLICATES\tPERCENT_DUPLICATION\t"
        "ESTIMATED_LIBRARY_SIZE\n"
    )
    row = (
        f"{lib}\t0\t{pairs_examined}\t0\t{unmapped_estimate}\t{unpaired_dups}\t"
        f"{pair_dups}\t0\t{pct_dup:.6f}\t{est_lib}\n"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header + row, encoding="utf-8")


def _repo_root() -> Path:
    # fq2bam-meth/python/fq2bam_meth.py → mojo-align root
    return Path(__file__).resolve().parents[2]


def _gpu_require() -> bool:
    raw = os.environ.get("METHYLGRAPHER_GPU_REQUIRE", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def resolve_linear_mapper(device: str) -> str:
    """Return ``mojo`` or ``bwa`` based on env + device availability."""
    raw = os.environ.get("METHYLGRAPHER_LINEAR_MAPPER", "").strip().lower()
    if _gpu_require() and raw in {"bwa"}:
        raise RuntimeError(
            "METHYLGRAPHER_GPU_REQUIRE=1 forbids LINEAR_MAPPER=bwa "
            "(bakeoff fail-closed)"
        )
    if raw in {"mojo", "bwa"}:
        return raw
    if raw in {"auto", ""}:
        # Prefer Mojo linear kernels unless explicitly forced to BWA.
        # CPU device still uses Mojo CPU DeviceContext path (not BWA).
        return "mojo"
    raise RuntimeError(
        "METHYLGRAPHER_LINEAR_MAPPER must be 'mojo', 'bwa', or 'auto' "
        f"(got {raw!r})"
    )


# FM index (bwt+sa+pac) ~10.1 GiB on GRCh38. The Align worker owns the GPU,
# so we budget from nvidia-smi *total* HBM (not leftover free).
_FM_INDEX_RESERVE = 12 * 1024**3
_FM_MAP_SLACK = 2 * 1024**3  # 2-deep map kernels only
_FM_SORT_BYTES_PER_REC = 64  # GPU radix double buffers + hist
_FM_BAM_BYTES_PER_REC = 384  # uncompressed BAM if it lived in HBM
_FM_HOST_SIDECAR_PER_REC = 48
_FM_HBM_FRACTION = 0.90
_FM_DEFAULT_SORT_CAP = 67_108_864
_FM_RECOMMENDED_HBM = 48 * 1024**3  # Clara-class card; below this → auto low-mem


def resolve_linear_engine() -> str:
    """Return ``fm``, ``parity``, or ``speed``. Default is the FM mapper."""
    raw = os.environ.get("METHYLGRAPHER_LINEAR_ENGINE", "").strip().lower()
    if raw in {"", "fm", "bwa-mem", "bwamem", "default"}:
        return "fm"
    if raw in {"parity", "science", "kmer", "k-mer"}:
        return "parity"
    if raw in {"speed", "fast"}:
        return "speed"
    raise RuntimeError(
        "METHYLGRAPHER_LINEAR_ENGINE must be 'fm', 'parity', or 'speed' "
        f"(got {raw!r})"
    )


class FmSortPlan(NamedTuple):
    tile: int  # 0 = one-shot
    cap: int
    reason: str


def _host_available_bytes() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return 0
    return 0


def _gzip_uncompressed_hint(path: Path) -> Optional[int]:
    """Last-member ISIZE if it looks plausible (wrong when uncompressed > 4 GiB)."""
    try:
        on_disk = path.stat().st_size
        with path.open("rb") as fh:
            fh.seek(-4, os.SEEK_END)
            isize = int.from_bytes(fh.read(4), "little")
    except OSError:
        return None
    # ISIZE is uncompressed mod 2^32 — reject unless the ratio looks like gzip.
    if on_disk * 2 <= isize <= on_disk * 8:
        return isize
    return None


def estimate_fastq_reads(path: Path) -> int:
    """Approximate read count from file size (no full parse)."""
    p = Path(path)
    if not p.is_file():
        return 0
    raw = p.stat().st_size
    name = p.name.lower()
    if name.endswith(".gz") or name.endswith(".bgz"):
        hint = _gzip_uncompressed_hint(p)
        raw = hint if hint is not None else int(raw * 4.0)
    # 150 bp FASTQ record ≈ name + seq + '+' + qual + newlines.
    return max(0, raw // 360)


def estimate_bam_records(fq1: Path, fq2: Path | str = "") -> int:
    """PE records = R1 reads + R2 reads; SE is R1 only."""
    n1 = estimate_fastq_reads(Path(fq1))
    n2 = estimate_fastq_reads(Path(fq2)) if fq2 else 0
    return n1 + n2


def _hbm_total_bytes(device: str = "auto") -> int:
    try:
        from gpu_mem import hbm_info

        return int(hbm_info(device).total_bytes)
    except Exception:
        return 0


def choose_fm_sort_plan(
    *,
    batch_records: int = 32768,
    estimated_records: int = 0,
    total_bytes: Optional[int] = None,
    host_bytes: Optional[int] = None,
    explicit: Optional[str] = None,
    device: str = "auto",
) -> FmSortPlan:
    """Pick one-shot vs SSD tiles from dedicated-GPU HBM (nvidia-smi total).

    No operator flag. Same idea as Clara ``--low-memory``: only leave the
    fast path when the whole uncompressed BAM + sort keys would not fit.
    """
    raw = (
        explicit
        if explicit is not None
        else os.environ.get("METHYLGRAPHER_FM_SORT_TILE", "")
    ).strip().lower()
    min_tile = max(int(batch_records), 1)
    if raw in {"0", "oneshot", "one-shot", "off"}:
        return FmSortPlan(0, _FM_DEFAULT_SORT_CAP, "explicit one-shot")
    if raw not in {"", "auto"}:
        n = int(raw)
        if n < 0:
            raise ValueError(f"METHYLGRAPHER_FM_SORT_TILE must be >= 0 (got {n})")
        if n == 0:
            return FmSortPlan(0, _FM_DEFAULT_SORT_CAP, "explicit one-shot")
        tile = max(n, min_tile)
        return FmSortPlan(tile, tile, f"explicit tile={tile}")

    if total_bytes is None:
        total_bytes = _hbm_total_bytes(device)
    if host_bytes is None:
        host_bytes = _host_available_bytes()
    total = max(int(total_bytes), 0)
    host = max(int(host_bytes), 0)
    budget = int(total * _FM_HBM_FRACTION)
    remain = budget - _FM_INDEX_RESERVE - _FM_MAP_SLACK
    n = max(int(estimated_records), 0)

    def _lowmem_tile() -> int:
        per = _FM_SORT_BYTES_PER_REC + _FM_BAM_BYTES_PER_REC
        if remain < (1 << 30):
            return min_tile
        tile = remain // per
        if host > 0:
            tile = min(tile, max(host // (2 * _FM_HOST_SIDECAR_PER_REC), min_tile))
        return max(tile, min_tile)

    if n > 0:
        gpu_keys = _FM_INDEX_RESERVE + _FM_MAP_SLACK + n * _FM_SORT_BYTES_PER_REC
        gpu_bam = n * _FM_BAM_BYTES_PER_REC
        host_need = n * _FM_HOST_SIDECAR_PER_REC
        host_ok = host == 0 or host_need <= host // 2
        if gpu_keys <= budget and gpu_bam <= max(remain, 0) and host_ok:
            cap = max(_FM_DEFAULT_SORT_CAP, int(n * 1.25) + min_tile)
            return FmSortPlan(
                0,
                cap,
                f"one-shot n≈{n} keys+BAM fit in {total / 1024**3:.1f} GiB HBM",
            )
        tile = _lowmem_tile()
        return FmSortPlan(
            tile,
            tile,
            f"low-memory n≈{n} BAM would need {gpu_bam / 1024**3:.1f} GiB "
            f"on {total / 1024**3:.1f} GiB HBM; tile={tile}",
        )

    if total >= _FM_RECOMMENDED_HBM:
        return FmSortPlan(
            0,
            _FM_DEFAULT_SORT_CAP,
            f"one-shot (no n estimate; {total / 1024**3:.1f} GiB ≥ recommended)",
        )
    tile = _lowmem_tile()
    return FmSortPlan(
        tile,
        tile,
        f"low-memory (no n estimate; {total / 1024**3:.1f} GiB < recommended); tile={tile}",
    )


def choose_fm_sort_tile(
    *,
    batch_records: int = 32768,
    free_bytes: Optional[int] = None,
    total_bytes: Optional[int] = None,
    estimated_records: int = 0,
    host_bytes: Optional[int] = None,
    explicit: Optional[str] = None,
    device: str = "auto",
) -> int:
    """Return ``SORT_TILE`` (0 = one-shot). ``free_bytes`` is accepted as total."""
    tot = total_bytes if total_bytes is not None else free_bytes
    return choose_fm_sort_plan(
        batch_records=batch_records,
        estimated_records=estimated_records,
        total_bytes=tot,
        host_bytes=host_bytes,
        explicit=explicit,
        device=device,
    ).tile


def _mojo_bin() -> List[str]:
    """Return argv prefix to run Mojo under pixi when available."""
    pixi = shutil.which("pixi")
    if pixi:
        return [pixi, "run", "mojo"]
    mojo = shutil.which("mojo")
    if mojo:
        return [mojo]
    raise RuntimeError("mojo / pixi not found (required for Mojo linear mapper)")


def _nvidia_smi_compute_cap_rows() -> List[tuple[str, str, str]]:
    """Return ``(index, uuid, compute_cap)`` rows from ``nvidia-smi`` (all physical GPUs)."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return []
    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=index,uuid,compute_cap",
                "--format=csv,noheader",
            ],
            capture_output=True,
            timeout=10,
            check=False,
            **subprocess_run_text(),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    rows: List[tuple[str, str, str]] = []
    for line in (proc.stdout or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        rows.append((parts[0], parts[1], parts[2]))
    return rows


def _digits_from_compute_cap(raw: str) -> str:
    cc = raw.strip().replace(".", "")
    digits = "".join(ch for ch in cc if ch.isdigit())
    return digits if digits else ""


def _nvidia_smi_compute_cap_for_id(gpu_id: str) -> str:
    """Query ``compute_cap`` for one ``nvidia-smi -i`` selector (index, UUID, or MIG id)."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi or not gpu_id.strip():
        return ""
    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "-i",
                gpu_id.strip(),
                "--query-gpu=compute_cap",
                "--format=csv,noheader",
            ],
            capture_output=True,
            timeout=10,
            check=False,
            **subprocess_run_text(),
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0:
        return ""
    line = (proc.stdout or "").strip().splitlines()
    if not line:
        return ""
    return _digits_from_compute_cap(line[0])


def _select_nvidia_row_for_visible_device(
    rows: List[tuple[str, str, str]],
) -> tuple[str, str, str] | None:
    """Pick the physical GPU that becomes CUDA ordinal 0 under ``CUDA_VISIBLE_DEVICES``."""
    if not rows:
        return None
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible:
        return rows[0]
    first = visible.split(",")[0].strip()
    if not first:
        return None
    if first.isdigit():
        for row in rows:
            if row[0] == first:
                return row
        return None
    needle = first.lower()
    for row in rows:
        uuid = row[1].lower()
        # Match GPU UUID / abbreviation, or parent UUID embedded in legacy
        # ``MIG-GPU-<uuid>/<gi>/<ci>`` visibility strings.
        if (
            uuid == needle
            or uuid.endswith(needle)
            or needle in uuid
            or uuid in needle
        ):
            return row
    return None


def _detect_nvidia_compute_cap() -> str:
    """Return compute capability digits for the CUDA-visible GPU (ordinal 0).

    Honors ``CUDA_VISIBLE_DEVICES``: ``nvidia-smi`` lists physical GPUs, so the
    first CSV line is not always the device this process will open. MIG device
    UUIDs (``MIG-...``) are resolved via ``nvidia-smi -i``, with a fallback that
    matches a parent GPU UUID embedded in legacy MIG visibility strings.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    first = visible.split(",")[0].strip() if visible else ""
    if first.upper().startswith("MIG"):
        cap = _nvidia_smi_compute_cap_for_id(first)
        if cap:
            return cap
        rows = _nvidia_smi_compute_cap_rows()
        selected = _select_nvidia_row_for_visible_device(rows)
        if selected is not None:
            return _digits_from_compute_cap(selected[2])
        if rows:
            return _digits_from_compute_cap(rows[0][2])
        return ""

    rows = _nvidia_smi_compute_cap_rows()
    selected = _select_nvidia_row_for_visible_device(rows)
    if selected is None:
        return ""
    return _digits_from_compute_cap(selected[2])


def _detect_amdgpu_arch() -> str:
    """Detect local AMD GPU ISA (e.g. ``gfx1150``, ``gfx942``) from ``rocminfo``."""
    rocminfo = shutil.which("rocminfo")
    if not rocminfo:
        return ""
    try:
        proc = subprocess.run(
            [rocminfo],
            capture_output=True,
            timeout=10,
            check=False,
            **subprocess_run_text(),
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0:
        return ""
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("Name:"):
            tok = stripped.split(":", 1)[1].strip()
            if tok.startswith("gfx"):
                return tok
    return ""


def _mojo_target_accelerator_args(
    device: str, target_accelerator: Optional[str] = None
) -> List[str]:
    """Pass explicit accelerator target or autodetected/pinned arch to ``mojo``."""
    if target_accelerator and target_accelerator.strip():
        return ["--target-accelerator", target_accelerator.strip()]
    d = str(device).strip().lower()
    if d in {"amd", "hip", "rocm"}:
        arch = os.environ.get("METHYLGRAPHER_AMDGPU_ARCH", "").strip()
        if not arch:
            arch = _detect_amdgpu_arch()
        if not arch:
            return []
        target = arch if ":" in arch else f"amdgpu:{arch}"
        return ["--target-accelerator", target]
    if d in {"apple", "metal"}:
        return ["--target-accelerator", "apple-m"]
    # ``auto`` / empty must not pin NVIDIA: Mojo ``select_device("auto")`` may
    # open AMD/Apple/plugin after a failed CUDA DeviceContext probe.
    if d in {"nvidia", "cuda"}:
        cc = _detect_nvidia_compute_cap()
        if cc:
            return ["--target-accelerator", f"nvidia:sm_{cc}"]
    return []


def _apply_accel_target_env(
    env: MutableMapping[str, str], tgt: str, device: str
) -> None:
    """Mirror ``--target-accelerator`` into Mojo banner env vars."""
    if not tgt:
        return
    if not env.get("METHYLGRAPHER_TARGET_ACCELERATOR", "").strip():
        env["METHYLGRAPHER_TARGET_ACCELERATOR"] = tgt
    dev = str(device).strip().lower()
    if dev in {"amd", "hip", "rocm"} and not env.get(
        "METHYLGRAPHER_AMDGPU_ARCH", ""
    ).strip():
        env["METHYLGRAPHER_AMDGPU_ARCH"] = tgt
    if tgt.startswith("nvidia:") and not env.get("METHYLGRAPHER_NVIDIA_SM", "").strip():
        sm = tgt.split(":", 1)[1]
        if sm.startswith("sm_"):
            env["METHYLGRAPHER_NVIDIA_SM"] = sm[3:]
        elif sm.isdigit():
            env["METHYLGRAPHER_NVIDIA_SM"] = sm


def _resolve_linear_mapper_bin(
    root: Path,
    device: str,
    accel_args: List[str],
    use_aot: bool = True,
) -> Optional[Path]:
    """Build or reuse an AOT binary for linear_mapper.mojo when a C linker is available."""
    if not use_aot:
        return None
    if os.environ.get("METHYLGRAPHER_MOJO_AOT", "1").strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }:
        return None
    if not (shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")):
        return None
    cache_dir = Path(os.path.join(tempfile.gettempdir(), "goliath_align_aot"))
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    import hashlib

    h = hashlib.sha256()
    h.update((" ".join(accel_args) or "host").encode("utf-8"))
    for pkg in ("gpu-common/src", "fq2bam-meth/src", "giraffe/src", "methylgrapher/src"):
        src_dir = root / pkg
        if src_dir.is_dir():
            for fp in sorted(src_dir.glob("*.mojo")):
                h.update(fp.name.encode("utf-8"))
                h.update(fp.read_bytes())
    digest = h.hexdigest()[:16]
    bin_path = cache_dir / f"linear_mapper_{digest}"
    if bin_path.is_file() and os.access(bin_path, os.X_OK):
        return bin_path
    tmp_bin = cache_dir / f"linear_mapper_{digest}.tmp.{os.getpid()}"
    build_cmd = (
        _mojo_bin()
        + ["build"]
        + accel_args
        + [
            "-I", "gpu-common/src",
            "-I", "fq2bam-meth/src",
            "-I", "giraffe/src",
            "-I", "methylgrapher/src",
            "fq2bam-meth/src/linear_mapper.mojo",
            "-o", str(tmp_bin),
        ]
    )
    res = subprocess.run(
        build_cmd, cwd=str(root), capture_output=True, **subprocess_run_text()
    )
    if res.returncode == 0 and tmp_bin.is_file():
        os.replace(tmp_bin, bin_path)
        return bin_path
    try:
        tmp_bin.unlink(missing_ok=True)
    except OSError:
        pass
    return None


def _should_use_wsl_rocm_sync(device: str, dxg_path: Path = Path("/dev/dxg")) -> bool:
    """Return True when targeting AMD ROCm/HIP inside WSL2 (``/dev/dxg``)."""
    return (
        str(device).strip().lower() in {"amd", "hip", "rocm"}
        and dxg_path.exists()
    )


def run_mojo_linear_map(
    *,
    c2t_ref: Path,
    c2t_r1: Path,
    g2a_r2: Path,
    out_sam: Path,
    device: str,
    k: int,
    cache_dir: Path,
    log: Path,
    bs_r1: str = "",
    bs_r2: str = "",
    out_bam: Path | None = None,
    target_accelerator: Optional[str] = None,
    bam_writer: str = "mojo",
    use_aot: bool = True,
    library_protocol: Optional[str] = None,
) -> None:
    """Run the Mojo mapper.

    FM engine writes BAM natively when ``out_bam`` is set (no SAM, no
    ``samtools view``). Other engines still stream SAM through a FIFO into
    ``samtools view -u``.
    """
    root = _repo_root()
    samtools = shutil.which("samtools")
    map_path = out_sam
    view_proc: subprocess.Popen[str] | None = None
    view_err = None
    fifo: Path | None = None
    native_bam = (
        out_bam is not None
        and resolve_linear_engine() == "fm"
        and str(device).lower() not in {"cpu", "host"}
    )
    if native_bam:
        map_path = out_bam
    elif out_bam is not None:
        if not samtools:
            raise RuntimeError("samtools required to stream Mojo SAM → BAM")
        fifo = out_bam.parent / "aligned.sam.fifo"
        if fifo.exists() or fifo.is_fifo():
            try:
                fifo.unlink()
            except OSError:
                pass
        os.mkfifo(fifo)
        map_path = fifo
        # Uncompressed BAM (-u): encode is cheap; sort/markdup recompress.
        # stderr → log (not PIPE) so a chatty samtools cannot deadlock.
        view_err = log.open("a", encoding="utf-8")
        view_proc = subprocess.Popen(
            [samtools, "view", "-u", "-o", str(out_bam), str(fifo)],
            stdout=subprocess.DEVNULL,
            stderr=view_err,
        )
    accel_args = _mojo_target_accelerator_args(device, target_accelerator)
    aot_bin = _resolve_linear_mapper_bin(root, device, accel_args, use_aot=use_aot)
    if aot_bin is not None:
        cmd = [str(aot_bin)]
    else:
        cmd = _mojo_bin() + ["run"] + accel_args + [
            "-I",
            "gpu-common/src",
            "-I",
            "fq2bam-meth/src",
            "-I",
            "giraffe/src",
            "-I",
            "methylgrapher/src",
            "fq2bam-meth/src/linear_mapper.mojo",
        ]
    cmd.extend([
        "-ref",
        str(c2t_ref),
        "-fq1",
        str(c2t_r1),
        "-fq2",
        str(g2a_r2),
        "-out_sam",
        str(map_path),
        "-device",
        device,
        "-k",
        str(k),
        "-cache_dir",
        str(cache_dir),
        "-bam_writer",
        bam_writer,
    ])
    if bs_r1:
        cmd.extend(["-bs_r1", bs_r1])
    if bs_r2:
        cmd.extend(["-bs_r2", bs_r2])
    with log.open("a", encoding="utf-8") as handle:
        handle.write("COMMAND: " + " ".join(cmd) + "\n")
        handle.write("LINEAR_ENGINE: " + resolve_linear_engine() + "\n")
        if native_bam:
            handle.write(
                f"NATIVE_BAM: {out_bam} (Mojo BGZF, GPU sort+markdup, no SAM)\n"
            )
        elif out_bam is not None:
            handle.write(f"STREAM_BAM: {out_bam} (no on-disk SAM)\n")
        handle.flush()
        env = apply_subprocess_env_utf8(os.environ)
        pixi_lib = root / ".pixi" / "envs" / "default" / "lib"
        if aot_bin is not None and pixi_lib.is_dir():
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{pixi_lib}{os.pathsep}{prev_ld}" if prev_ld else str(pixi_lib)
            env.setdefault("PYTHONHOME", str(root / ".pixi" / "envs" / "default"))
        if _should_use_wsl_rocm_sync(device) and not env.get("MODULAR_DEBUG"):
            env["MODULAR_DEBUG"] = "device-sync-mode"
        if len(accel_args) >= 2 and accel_args[0] == "--target-accelerator":
            _apply_accel_target_env(env, accel_args[1].strip(), device)
        eng = resolve_linear_engine()
        if str(device).lower() in {"cpu", "host"} and eng == "fm":
            eng = "parity"
        env["METHYLGRAPHER_LINEAR_ENGINE"] = eng
        proto = (
            str(library_protocol).strip().lower()
            if library_protocol is not None
            else str(env.get("METHYLGRAPHER_LIBRARY_PROTOCOL", "")).strip().lower()
        )
        if proto:
            env["METHYLGRAPHER_LIBRARY_PROTOCOL"] = proto
            handle.write(f"LIBRARY_PROTOCOL: {proto}\n")
        else:
            env.pop("METHYLGRAPHER_LIBRARY_PROTOCOL", None)
        py = str(root / "fq2bam-meth" / "python")
        env["PYTHONPATH"] = py + os.pathsep + env.get("PYTHONPATH", "")
        if eng == "fm":
            batch = int(env.get("METHYLGRAPHER_LINEAR_READ_BATCH") or "16384")
            recs = batch * 2 if str(g2a_r2) else batch
            n_est = estimate_bam_records(Path(c2t_r1), g2a_r2)
            plan = choose_fm_sort_plan(
                batch_records=recs,
                estimated_records=n_est,
                device=device,
            )
            env["METHYLGRAPHER_FM_SORT_TILE"] = str(plan.tile)
            env["METHYLGRAPHER_FM_SORT_CAP"] = str(plan.cap)
            handle.write(
                f"FM_SORT_TILE={plan.tile} SORT_CAP={plan.cap} "
                f"estimated_records={n_est} ({plan.reason})\n"
            )
        if not env.get("METHYLGRAPHER_BAM_ARENA_DIR"):
            arena = log.parent / "bam_arena"
            arena.mkdir(parents=True, exist_ok=True)
            env["METHYLGRAPHER_BAM_ARENA_DIR"] = str(arena)
        proc = popen_utf8(
            cmd,
            cwd=str(root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            handle.write(line)
            handle.flush()
            print(line, end="", flush=True)
        rc = proc.wait()
        if view_proc is not None:
            if rc != 0 and view_proc.poll() is None:
                view_proc.terminate()
                try:
                    view_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    view_proc.kill()
                    view_proc.wait()
                if view_err is not None:
                    try:
                        view_err.close()
                    except Exception:
                        pass
            else:
                vrc = view_proc.wait()
                if view_err is not None:
                    try:
                        view_err.close()
                    except Exception:
                        pass
                if vrc != 0 and rc == 0:
                    handle.write(f"samtools view -u failed rc={vrc}\n")
                    raise RuntimeError(
                        f"samtools view -u failed (exit {vrc}); see {log}"
                    )
        if fifo is not None:
            try:
                fifo.unlink()
            except OSError:
                pass
        if rc != 0:
            raise RuntimeError(f"Mojo linear mapper failed (exit {rc}); see {log}")


def run_bwa_mem_stream(
    *,
    bwa: str,
    samtools: str,
    c2t_ref: Path,
    c2t_r1: Path,
    g2a_r2: Path,
    bam_unsorted: Path,
    threads: int,
    log: Path,
) -> None:
    """Stream BWA SAM → samtools view (never buffer full SAM in Python)."""
    bwa_cmd = [bwa, "mem", "-t", str(threads), str(c2t_ref), str(c2t_r1), str(g2a_r2)]
    view_cmd = [samtools, "view", "-bS", "-o", str(bam_unsorted), "-"]
    with log.open("a", encoding="utf-8") as handle:
        handle.write("COMMAND: " + " ".join(bwa_cmd) + " | " + " ".join(view_cmd) + "\n")
        bwa_proc = subprocess.Popen(
            bwa_cmd,
            stdout=subprocess.PIPE,
            stderr=handle,
        )
        assert bwa_proc.stdout is not None
        view_proc = subprocess.run(
            view_cmd,
            stdin=bwa_proc.stdout,
            stderr=handle,
            check=False,
        )
        bwa_proc.stdout.close()
        bwa_rc = bwa_proc.wait()
    if bwa_rc != 0:
        raise RuntimeError(f"bwa mem failed (exit {bwa_rc}); see {log}")
    if view_proc.returncode != 0:
        raise RuntimeError(
            f"samtools view failed (exit {view_proc.returncode}); see {log}"
        )


def run_mojo_fq2bam_meth(
    *,
    fq1: Path,
    fq2: Path,
    reference_fasta: Path,
    out_bam: Path,
    out_qc_dir: Path,
    sample_id: str,
    threads: int = 16,
    device: str = "auto",
    work_dir: Optional[Path] = None,
    log_path: Optional[Path] = None,
    k: int = 15,
    cache_dir: Optional[Path] = None,
    target_accelerator: Optional[str] = None,
    bam_writer: str = "mojo",
    use_aot: bool = True,
    library_protocol: Optional[str] = None,
) -> Dict[str, str]:
    samtools = shutil.which("samtools")
    if not samtools:
        raise RuntimeError("MojoFq2bamMeth requires samtools on PATH")

    work = Path(work_dir or tempfile.mkdtemp(prefix="mojo_fq2bam_"))
    work.mkdir(parents=True, exist_ok=True)
    log = Path(log_path or (work / "mojo_fq2bam_meth.log"))
    mapper = resolve_linear_mapper(device)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(
            f"device={device} threads={threads} mapper={mapper} "
            f"linear_engine={resolve_linear_engine()}\n"
        )

    try:
        scripts = Path(__file__).resolve().parents[2] / "giraffe" / "scripts"
        sys.path.insert(0, str(scripts))
        from giraffe_gpu_minimizer import device_probe, _sync_device  # type: ignore

        probe = device_probe()
        backend = _sync_device(device if device != "auto" else "cpu")
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"device_probe={json.dumps(probe)} sync_backend={backend}\n")
    except Exception as exc:  # pragma: no cover
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"device_probe_skipped={exc}\n")

    c2t_ref = resolve_c2t_fasta(reference_fasta, work)
    if not c2t_ref.is_file():
        convert_fasta_c2t(reference_fasta, c2t_ref)

    bam_unsorted = work / "aligned.bam"
    used_mapper = mapper
    # Mojo path: fuse BS convert in the mapper (-bs_r1/-bs_r2) — do not rewrite
    # multi-GB FASTQs to NFS with a Python loop (that was the full-sample hang).
    c2t_r1 = fq1
    g2a_r2 = fq2
    if mapper != "mojo":
        c2t_r1 = work / "C2T.R1.fastq.gz"
        g2a_r2 = work / "G2A.R2.fastq.gz"
        convert_fastq(fq1, c2t_r1, "C2T")
        convert_fastq(fq2, g2a_r2, "G2A")

    if mapper == "mojo":
        try:
            eng = resolve_linear_engine()
            resolved_cache = resolve_mojo_linear_cache_dir(
                reference_fasta, work, k, cache_dir=cache_dir
            )
            # FM engine uses BWA .bwt/.sa/.pac; k-mer engines need dense-v1.
            if eng != "fm":
                from mojo_linear_pack import ensure_dense_pack

                def _pack_log(msg: str) -> None:
                    with log.open("a", encoding="utf-8") as handle:
                        handle.write(msg + "\n")

                resolved_cache = ensure_dense_pack(
                    c2t_fasta=c2t_ref,
                    cache_dir=resolved_cache,
                    k=k,
                    log=_pack_log,
                )
            with log.open("a", encoding="utf-8") as handle:
                handle.write(
                    f"c2t_ref={c2t_ref} mojo_linear_cache={resolved_cache} "
                    f"linear_engine={eng} bs_fused=C2T/G2A fq1={fq1} fq2={fq2}\n"
                )
            run_mojo_linear_map(
                c2t_ref=c2t_ref,
                c2t_r1=fq1,
                g2a_r2=fq2,
                out_sam=work / "aligned.sam.fifo",
                out_bam=bam_unsorted,
                device=device,
                k=k,
                cache_dir=resolved_cache,
                log=log,
                bs_r1="C2T",
                bs_r2="G2A",
                target_accelerator=target_accelerator,
                bam_writer=bam_writer,
                use_aot=use_aot,
                library_protocol=library_protocol,
            )
        except Exception as exc:
            if _gpu_require():
                raise RuntimeError(
                    f"Mojo linear mapper failed under METHYLGRAPHER_GPU_REQUIRE=1 "
                    f"(no BWA fallback): {exc}"
                ) from exc
            with log.open("a", encoding="utf-8") as handle:
                handle.write(f"mojo_linear_failed={exc}; falling back to bwa\n")
            bwa = shutil.which("bwa")
            if not bwa:
                raise RuntimeError(
                    f"Mojo linear mapper failed and bwa unavailable: {exc}"
                ) from exc
            c2t_r1 = work / "C2T.R1.fastq.gz"
            g2a_r2 = work / "G2A.R2.fastq.gz"
            if not c2t_r1.is_file():
                convert_fastq(fq1, c2t_r1, "C2T")
            if not g2a_r2.is_file():
                convert_fastq(fq2, g2a_r2, "G2A")
            _ensure_bwa_index(c2t_ref, log)
            run_bwa_mem_stream(
                bwa=bwa,
                samtools=samtools,
                c2t_ref=c2t_ref,
                c2t_r1=c2t_r1,
                g2a_r2=g2a_r2,
                bam_unsorted=bam_unsorted,
                threads=threads,
                log=log,
            )
            used_mapper = "bwa_fallback"
    else:
        bwa = shutil.which("bwa")
        if not bwa:
            raise RuntimeError("MojoFq2bamMeth BWA fallback requires bwa on PATH")
        _ensure_bwa_index(c2t_ref, log)
        run_bwa_mem_stream(
            bwa=bwa,
            samtools=samtools,
            c2t_ref=c2t_ref,
            c2t_r1=c2t_r1,
            g2a_r2=g2a_r2,
            bam_unsorted=bam_unsorted,
            threads=threads,
            log=log,
        )
        used_mapper = "bwa"

    out_bam.parent.mkdir(parents=True, exist_ok=True)
    fm_gpu_sorted = (
        used_mapper == "mojo"
        and resolve_linear_engine() == "fm"
        and str(device).lower() not in {"cpu", "host"}
    )
    if fm_gpu_sorted:
        # Mojo wrote coordinate-sorted, dup-marked BGZF BAM.
        with log.open("a", encoding="utf-8") as handle:
            handle.write(
                "POST: gpu-sort+markdup (skip samtools fixmate/sort/markdup)\n"
            )
        if bam_unsorted.resolve() != out_bam.resolve():
            shutil.move(str(bam_unsorted), str(out_bam))
        _run([samtools, "index", str(out_bam)], log)
    else:
        # GATK4 / Picard expect coordinate-sorted BAMs with consistent mates.
        # fixmate -m fills MC/ms so markdup (and ValidateSamFile) can run.
        bam_fixmate = work / "aligned.fixmate.bam"
        bam_sorted = work / "aligned.sorted.bam"
        st = max(1, threads)
        _run(
            [samtools, "fixmate", "-@", str(st), "-m", str(bam_unsorted), str(bam_fixmate)],
            log,
        )
        _run(
            [
                samtools,
                "sort",
                "-@",
                str(st),
                "-m",
                "2G",
                "-l",
                "1",
                "-o",
                str(bam_sorted),
                str(bam_fixmate),
            ],
            log,
        )
        markdup_on = os.environ.get("METHYLGRAPHER_LINEAR_MARKDUP", "1").strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        if markdup_on:
            _run(
                [
                    samtools,
                    "markdup",
                    "-@",
                    str(st),
                    str(bam_sorted),
                    str(out_bam),
                ],
                log,
            )
        else:
            shutil.copy2(bam_sorted, out_bam)
        _run([samtools, "index", str(out_bam)], log)

    if os.environ.get("METHYLGRAPHER_WRITE_METH_TAGS", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        from meth_tags import annotate_bam_meth_tags

        annotate_bam_meth_tags(
            out_bam, Path(reference_fasta), samtools=samtools, log=log
        )

    fs = subprocess.run(
        [samtools, "flagstat", str(out_bam)],
        capture_output=True,
        check=False,
        **subprocess_run_text(),
    )
    flagstat = _parse_flagstat(fs.stdout or "")
    st = subprocess.run(
        [samtools, "stats", str(out_bam)],
        capture_output=True,
        check=False,
        **subprocess_run_text(),
    )
    stats = _parse_samtools_stats(st.stdout or "")

    out_qc_dir.mkdir(parents=True, exist_ok=True)
    metrics_json = out_bam.parent / f"{sample_id}.json"
    write_parabricks_shaped_metrics(
        sample_id=sample_id,
        out_json=metrics_json,
        flagstat=flagstat,
        stats=stats,
        mapper=used_mapper,
        device=device,
    )
    (out_qc_dir / "alignment_summary.json").write_text(
        json.dumps({"flagstat": flagstat, "stats": stats, "mapper": used_mapper}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    shutil.copy2(metrics_json, out_qc_dir / f"{sample_id}.json")
    write_picard_deduplicate_metrics(
        sample_id=sample_id,
        out_path=out_qc_dir / f"{sample_id}.deduplicate_metrics.txt",
        flagstat=flagstat,
    )

    return {
        "bamPath": str(out_bam),
        "metricsJson": str(metrics_json),
        "qcMetricsDir": str(out_qc_dir),
        "logPath": str(log),
        "engine": "mojo_fq2bam_meth",
        "mapper": used_mapper,
        "device": device,
    }


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="MojoFq2bamMeth portable linear WGBS Align")
    p.add_argument("-config", default=None, help="Optional JSON config file (CLI flags override JSON; env vars are fallback only)")
    p.add_argument("-fq1", required=True)
    p.add_argument("-fq2", required=True)
    p.add_argument("-ref", required=True)
    p.add_argument("-out_bam", required=True)
    p.add_argument("-out_qc_dir", required=True)
    p.add_argument("-sample_id", required=True)
    p.add_argument("-t", type=int, default=None)
    p.add_argument("-device", default=None)
    p.add_argument("-work_dir", default=None)
    p.add_argument("-k", type=int, default=None)
    p.add_argument(
        "-cache_dir",
        default=None,
        help="Mojo linear k-mer cache (default: ${REF}.mojo_linear_k${k}/ under /work/genomes)",
    )
    p.add_argument("-target_accelerator", default=None)
    p.add_argument("-bam_writer", choices=["mojo", "python"], default=None)
    p.add_argument("-engine", choices=["fm", "parity", "speed"], default=None)
    p.add_argument("-arena_dir", default=None, help="Directory for rolling arena.bin (or 'ram')")
    p.add_argument("-sort_tile", type=int, default=None)
    p.add_argument("-sort_cap", type=int, default=None)
    p.add_argument("--write-meth-tags", action="store_true", default=None)
    p.add_argument("--no-markdup", action="store_true", default=None)
    p.add_argument(
        "-library_protocol",
        default=None,
        help="Optional library protocol (e.g. wgbs, wgbs_linear, emseq) for protocol-specific pairing",
    )
    p.add_argument("--no-aot", action="store_true", help="Disable cached AOT Mojo build")
    args = p.parse_args(argv)

    cfg: dict[str, Any] = {}
    if args.config:
        cfg_path = Path(args.config)
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise ValueError(f"-config must be a JSON object: {cfg_path}")

    def _pick(cli_val: Any, key: str, env_key: str, default: Any) -> Any:
        if cli_val is not None:
            return cli_val
        if key in cfg and cfg[key] is not None:
            return cfg[key]
        raw = os.environ.get(env_key, "").strip()
        return raw if raw else default

    threads = int(_pick(args.t, "threads", "METHYLGRAPHER_BWA_THREADS", 16))
    device = str(_pick(args.device, "device", "METHYLGRAPHER_ALIGN_DEVICE", "auto"))
    k = int(_pick(args.k, "k", "METHYLGRAPHER_LINEAR_K", 15))
    cache_dir_val = _pick(args.cache_dir, "cache_dir", "METHYLGRAPHER_LINEAR_CACHE_DIR", None)
    target_accel = _pick(args.target_accelerator, "target_accelerator", "METHYLGRAPHER_TARGET_ACCELERATOR", None)
    bam_writer = str(_pick(args.bam_writer, "bam_writer", "METHYLGRAPHER_BAM_WRITER", "mojo"))
    engine_val = args.engine if args.engine is not None else cfg.get("linear_engine")
    if engine_val:
        os.environ["METHYLGRAPHER_LINEAR_ENGINE"] = str(engine_val)
    arena_val = args.arena_dir if args.arena_dir is not None else cfg.get("arena_dir")
    if arena_val is not None:
        os.environ["METHYLGRAPHER_BAM_ARENA_DIR"] = str(arena_val)
    if args.sort_tile is not None or "sort_tile" in cfg:
        os.environ["METHYLGRAPHER_FM_SORT_TILE"] = str(args.sort_tile if args.sort_tile is not None else cfg["sort_tile"])
    if args.sort_cap is not None or "sort_cap" in cfg:
        os.environ["METHYLGRAPHER_FM_SORT_CAP"] = str(args.sort_cap if args.sort_cap is not None else cfg["sort_cap"])
    if args.write_meth_tags is True or cfg.get("write_meth_tags") is True:
        os.environ["METHYLGRAPHER_WRITE_METH_TAGS"] = "1"
    if args.no_markdup is True or cfg.get("markdup") is False:
        os.environ["METHYLGRAPHER_LINEAR_MARKDUP"] = "0"
    lib_proto_val = _pick(
        args.library_protocol,
        "library_protocol",
        "METHYLGRAPHER_LIBRARY_PROTOCOL",
        None,
    )
    lib_proto = str(lib_proto_val).strip().lower() if lib_proto_val else None
    use_aot = (not args.no_aot) and bool(cfg.get("use_aot", True))

    run_mojo_fq2bam_meth(
        fq1=Path(args.fq1),
        fq2=Path(args.fq2),
        reference_fasta=Path(args.ref),
        out_bam=Path(args.out_bam),
        out_qc_dir=Path(args.out_qc_dir),
        sample_id=args.sample_id,
        threads=threads,
        device=device,
        work_dir=Path(args.work_dir) if args.work_dir else None,
        k=k,
        cache_dir=Path(cache_dir_val) if cache_dir_val else None,
        target_accelerator=str(target_accel) if target_accel else None,
        bam_writer=bam_writer,
        use_aot=use_aot,
        library_protocol=lib_proto,
    )
    print("MojoFq2bamMeth OK", args.out_bam)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
