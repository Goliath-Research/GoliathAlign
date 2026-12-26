"""BAM emit: BGZF framing + samtools-readable records."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path

import pytest

from bam_emit import (
    BamArena,
    BamWriter,
    _pack_seq,
    _reg2bin,
    unclipped_5prime_0based,
)


def test_pack_seq_and_bin():
    assert _pack_seq(b"ACGT") == bytes([0x12, 0x48])  # A=1 C=2 G=4 T=8
    assert _reg2bin(0, 1) == ((1 << 15) - 1) // 7


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools required")
def test_bam_writer_roundtrip(tmp_path: Path):
    bam = tmp_path / "t.bam"
    w = BamWriter(
        str(bam), ["chr1"], [1000], rg_id="mojo1", level=1, sort_order="coordinate"
    )
    w.write_batch(
        qnames=["r1", "r1"],
        flags=[99, 147],
        tids=[0, 0],
        pos0s=[10, 50],
        mapqs=[60, 60],
        sls=[0, 0],
        srs=[0, 0],
        seqs=["ACGTACGTAC", "TGCATGCATG"],
        quals=["IIIIIIIIII", "IIIIIIIIII"],
        next_tids=[0, 0],
        next_pos0s=[50, 10],
        tlens=[50, -50],
        nms=[0, 1],
    )
    w.close()
    view = subprocess.run(
        ["samtools", "view", "-h", str(bam)],
        check=True,
        capture_output=True,
        text=True,
    )
    text = view.stdout
    assert "@HD\tVN:1.6\tSO:coordinate" in text
    assert "@SQ\tSN:chr1\tLN:1000" in text
    assert "@RG\tID:mojo1" in text
    lines = [ln for ln in text.splitlines() if not ln.startswith("@")]
    assert len(lines) == 2
    p = lines[0].split("\t")
    assert p[0] == "r1"
    assert p[1] == "99"
    assert p[2] == "chr1"
    assert p[3] == "11"  # 1-based
    assert p[5] == "10M"
    assert p[9] == "ACGTACGTAC"
    assert "RG:Z:mojo1" in lines[0]
    assert "NM:i:0" in lines[0]


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools required")
def test_bam_writer_xm_xg_tags(tmp_path: Path):
    bam = tmp_path / "meth.bam"
    w = BamWriter(
        str(bam), ["chr1"], [1000], rg_id="mojo1", level=1, sort_order="coordinate"
    )
    w.write_batch(
        qnames=["r1"],
        flags=[99],
        tids=[0],
        pos0s=[10],
        mapqs=[60],
        sls=[0],
        srs=[0],
        seqs=["ACGTACGTAC"],
        quals=["IIIIIIIIII"],
        next_tids=[0],
        next_pos0s=[50],
        tlens=[50],
        nms=[0],
        xms=[".Z..z....."],
        xgs=["CT"],
    )
    w.close()
    view = subprocess.run(
        ["samtools", "view", str(bam)],
        check=True,
        capture_output=True,
        text=True,
    )
    line = view.stdout.splitlines()[0]
    assert "XM:Z:.Z..z....." in line
    assert "XG:Z:CT" in line
    fs = subprocess.run(
        ["samtools", "flagstat", str(bam)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "1 + 0 mapped" in fs.stdout


def test_bam_arena_chunks():
    payload = bytearray(b"defgh")
    buf = (ctypes.c_char * 5).from_buffer(payload)
    arena = BamArena()
    idx = arena.append_raw(ctypes.addressof(buf), 5)
    assert idx == 0
    assert arena.n_chunks() == 1
    assert arena.chunk_len(0) == 5
    assert arena.nbytes() == 5
    assert ctypes.string_at(arena.chunk_addr(0), 5) == b"defgh"


def test_bam_arena_spill_mmap(tmp_path: Path):
    payload = bytearray(b"spillok")
    buf = (ctypes.c_char * 7).from_buffer(payload)
    arena = BamArena(spill_dir=tmp_path)
    idx = arena.append_raw(ctypes.addressof(buf), 7)
    assert idx == 0
    assert (tmp_path / "arena.bin").is_file()
    assert arena.chunk_len(0) == 7
    assert ctypes.string_at(arena.chunk_addr(0), 7) == b"spillok"
    empty = arena.append_raw(0, 0)
    assert empty == 1
    assert arena.chunk_len(1) == 0
    assert arena.n_chunks() == 2


def test_order_run_perms():
    from bam_emit import order_run_perms

    n = 5
    coord, ca = _u64([50, 10, 40, 20, 30])
    dhi, hia = _u64([9, 1, 1, 2, 8])
    dlo, loa = _u64([0, 5, 3, 0, 0])
    perm, pma = _u32([0, 0, 0, 0, 0])
    dup, dpa = _u32([0, 0, 0, 0, 0])
    order_run_perms(n, ca, hia, loa, pma, dpa)
    assert list(perm) == [1, 3, 4, 2, 0]
    assert list(dup) == [2, 1, 3, 4, 0]
    _ = (coord, dhi, dlo)


def test_bam_arena_clear(tmp_path: Path):
    payload = bytearray(b"xyz")
    buf = (ctypes.c_char * 3).from_buffer(payload)
    arena = BamArena(spill_dir=tmp_path)
    arena.append_raw(ctypes.addressof(buf), 3)
    assert arena.n_chunks() == 1
    arena.clear()
    assert arena.n_chunks() == 0
    assert arena.nbytes() == 0
    assert not (tmp_path / "chunk_000000.bin").exists()


def _u64(vals: list[int]):
    a = (ctypes.c_uint64 * len(vals))(*vals)
    return a, ctypes.addressof(a)


def _u32(vals: list[int]):
    a = (ctypes.c_uint32 * len(vals))(*vals)
    return a, ctypes.addressof(a)


class _ByteSink:
    def __init__(self) -> None:
        self.chunks: list[bytes] = []

    def write_bytes(self, data: bytes | bytearray | memoryview) -> None:
        self.chunks.append(bytes(data))


def _fake_bam_rec(tid: int, pos: int) -> bytes:
    """Minimal uncompressed BAM: block_size + 32-byte core (tid/pos at +4/+8)."""
    import struct

    body = struct.pack("<iiIIiiii", tid, pos, 0, 0, 0, -1, -1, 0)
    return struct.pack("<i", len(body)) + body


def test_write_sorted_from_arena_uses_packed_tid_pos(tmp_path: Path):
    from bam_emit import BamRunStore

    recs = [
        _fake_bam_rec(2, 50),
        _fake_bam_rec(0, 10),
        _fake_bam_rec(-1, 0),
        _fake_bam_rec(0, 5),
    ]
    blob = b"".join(recs)
    buf = ctypes.create_string_buffer(blob)
    arena = BamArena(spill_dir=tmp_path / "arena")
    arena.append_raw(ctypes.addressof(buf), len(blob))
    n = len(recs)
    perm, pma = _u32([0] * n)
    rec_dummy, ra = _u64([0] * n)
    ln_dummy, la = _u32([0] * n)
    store = BamRunStore(spill_dir=tmp_path)
    store.write_sorted_from_arena(n, arena, ra, la, pma)
    assert list(perm) == [3, 1, 0, 2]
    bam_path = tmp_path / "sorted_runs" / "run_000000.bam.bin"
    raw = bam_path.read_bytes()
    assert raw == recs[3] + recs[1] + recs[0] + recs[2]
    _ = (rec_dummy, ln_dummy)


def test_bam_run_store_merge_and_markdup(tmp_path: Path):
    from bam_emit import BamRunStore, _or_dup_flag_bytes

    store = BamRunStore(spill_dir=tmp_path)
    recs0 = [_fake_bam_rec(0, 100), _fake_bam_rec(0, 300)]
    recs1 = [_fake_bam_rec(0, 200), _fake_bam_rec(0, 400)]

    def add(recs, coords, dhis, dlos, scores, pairs, perm, dupperm):
        n = len(recs)
        w = store.open_raw_writer()
        ordered = b"".join(recs[p] for p in perm)
        buf = ctypes.create_string_buffer(ordered)
        w.write_raw(ctypes.addressof(buf), len(ordered))
        w.close()
        c, ca = _u64(coords)
        hi, hia = _u64(dhis)
        lo, loa = _u64(dlos)
        sc, sca = _u32(scores)
        pr, pra = _u32(pairs)
        ln, lna = _u32([len(r) for r in recs])
        pm, pma = _u32(perm)
        dp, dpa = _u32(dupperm)
        store.write_keys(n, ca, hia, loa, sca, pra, lna, pma, dpa)
        return c, hi, lo, sc, pr, ln, pm, dp

    keep0 = add(
        recs0,
        coords=[100, 300],
        dhis=[1, 9],
        dlos=[1, 9],
        scores=[100, 1],
        pairs=[0, 2],
        perm=[0, 1],
        dupperm=[0, 1],
    )
    keep1 = add(
        recs1,
        coords=[200, 400],
        dhis=[1, 8],
        dlos=[1, 8],
        scores=[50, 1],
        pairs=[1, 3],
        perm=[0, 1],
        dupperm=[0, 1],
    )
    _ = (keep0, keep1)
    sink = _ByteSink()
    marked = store.merge_into(sink, do_markdup=True)
    assert marked == 1
    dup = bytearray(recs1[0])
    _or_dup_flag_bytes(dup)
    out = b"".join(sink.chunks)
    assert out == recs0[0] + bytes(dup) + recs0[1] + recs1[1]


def test_unclipped_5prime_reverse_uses_trailing_soft_clip():
    pos0 = 1000
    qlen = 100
    sl, sr = 10, 5
    fwd = unclipped_5prime_0based(0, pos0, sl, sr, qlen)
    rev = unclipped_5prime_0based(16, pos0, sl, sr, qlen)
    assert fwd == pos0 - sl
    mid = qlen - sl - sr
    assert rev == pos0 + mid + sr - 1
    # Regression: trailing clip on reverse must not use leading clip (sl).
    assert rev != pos0 + mid + sl - 1


def test_markdup_from_addrs_matches_markdup_runs():
    import array
    from types import SimpleNamespace

    from bam_emit import _markdup_runs, markdup_from_addrs

    n = 260  # not a multiple of 256 (GPU radix regression size)
    dhi_v = [1, 1, 1, 2, 2] + [3] * (n - 5)
    dlo_v = [10, 10, 11, 0, 0] + [7] * (n - 5)
    scores = [100, 90, 80, 50, 40] + [30] * (n - 5)
    pairs = [0, 1, 2, 3, 4] + list(range(5, n))
    dhi, hia = _u64(dhi_v)
    dlo, loa = _u64(dlo_v)
    sc, sca = _u32(scores)
    pr, pra = _u32(pairs)
    isd, ida = _u32([0] * n)

    marked = markdup_from_addrs(n, hia, loa, sca, pra, ida, 0)
    assert marked == sum(1 for x in list(isd) if x == 1)

    idx = list(range(n))
    idx.sort(key=lambda i: (dhi_v[i], dlo_v[i], i))
    keys = SimpleNamespace(
        n=n,
        dhi=array.array("Q", dhi_v),
        dlo=array.array("Q", dlo_v),
        score=array.array("I", scores),
        pair=array.array("I", pairs),
        dupperm=array.array("I", idx),
    )
    flags = [array.array("B", [0] * n)]
    marked_runs = _markdup_runs([(keys, Path("."))], flags)
    assert marked == marked_runs
    assert list(isd) == list(flags[0])
    _ = (sc, pr, dhi, dlo)


def test_markdup_from_addrs_marks_weaker_pair_only():
    from bam_emit import markdup_from_addrs

    dhi, hia = _u64([5, 5, 5, 5])
    dlo, loa = _u64([1, 1, 1, 1])
    sc, sca = _u32([200, 200, 100, 100])
    pr, pra = _u32([10, 10, 11, 11])
    isd, ida = _u32([0, 0, 0, 0])
    marked = markdup_from_addrs(4, hia, loa, sca, pra, ida, 0)
    assert marked == 2
    assert list(isd) == [0, 0, 1, 1]
    _ = (dhi, dlo, sc, pr)


def test_markdup_runs_requires_globally_unique_pair_ids():
    """Tile-local pair IDs (same pid in two runs) must not keep both duplicates.

    ``_markdup_runs`` keeps every record whose ``pair`` equals ``best_pair``.
    If unrelated pairs from different tiles reuse the same tile-local pid and
    share a dup key, the lower-score pair would escape marking. Global pids
    (as emitted via ``n_total + n_reads``) avoid that.
    """
    import array
    from types import SimpleNamespace

    from bam_emit import _markdup_runs

    def keys(score: int, pair: int) -> SimpleNamespace:
        return SimpleNamespace(
            n=1,
            dhi=array.array("Q", [1]),
            dlo=array.array("Q", [1]),
            score=array.array("I", [score]),
            pair=array.array("I", [pair]),
            dupperm=array.array("I", [0]),
        )

    # Unique global pids: weaker score is marked.
    flags = [array.array("B", [0]), array.array("B", [0])]
    marked = _markdup_runs(
        [(keys(100, 0), Path(".")), (keys(50, 500), Path("."))],
        flags,
    )
    assert marked == 1
    assert flags[0][0] == 0
    assert flags[1][0] == 1

    # Colliding tile-local pid=0 incorrectly keeps both.
    flags_bad = [array.array("B", [0]), array.array("B", [0])]
    marked_bad = _markdup_runs(
        [(keys(100, 0), Path(".")), (keys(50, 0), Path("."))],
        flags_bad,
    )
    assert marked_bad == 0
    assert flags_bad[0][0] == 0 and flags_bad[1][0] == 0


def test_pack_dup_end_unique_for_grch38_edges():
    from bam_emit import pack_dup_end, unclipped_5prime_0based

    seen: set[tuple[int, int, int, int]] = set()
    qlen = 150
    for tid in (0, 10, 24, 47):
        for pos in (0, 50_000_000, 150_000_000, 248_955_612):
            for sl, sr, rev in ((0, 0, False), (10, 5, True), (5, 10, True)):
                flag = (16 if rev else 0) | 1
                u5 = unclipped_5prime_0based(flag, pos, sl, sr, qlen)
                for strand in (0, 1):
                    k = pack_dup_end(tid, u5, strand)
                    sig = (tid, u5, strand, k)
                    assert sig not in seen, (tid, pos, sl, sr, rev, strand)
                    seen.add(sig)


def test_pe_dup_keys_picard_pair_and_fragment():
    from bam_emit import _DUP_SENTINEL, pe_dup_keys, pe_dup_keys_per_mate

    qlen = 150
    # FR pair chr1 — both mates share ordered pair key
    dhi, dlo = pe_dup_keys(
        0, 1000, 0, 0, 0, qlen, 0, 1100, 16, 0, 0, qlen, 0
    )
    assert dhi != _DUP_SENTINEL and dlo != 0 and dhi != dlo
    (dhi2, dlo2), (dhi2b, dlo2b) = pe_dup_keys_per_mate(
        0, 1000, 0, 0, 0, qlen, 0, 1100, 16, 0, 0, qlen, 2, 3
    )
    assert (dhi2, dlo2) == (dhi2b, dlo2b)
    assert (dhi, dlo) == (dhi2, dlo2)
    # Half-mapped: unmapped mate is sentinel; mapped mate uses fragment (e, 0)
    (u_hi, u_lo), (m_hi, m_lo) = pe_dup_keys_per_mate(
        -1, 0, 4, 0, 0, qlen, 0, 5000, 16, 0, 0, qlen, 4, 5
    )
    assert u_hi == _DUP_SENTINEL and m_lo == 0 and m_hi != _DUP_SENTINEL


def test_half_mapped_fragment_keys_avoid_double_marking():
    """Picard fragSort: only mapped mates share (e,0); old code grouped 2× reads/pair."""
    from bam_emit import markdup_from_addrs, pe_dup_keys_per_mate

    qlen = 150
    frag = (1, 0)  # same mapped end for two half-mapped pairs
    _, m1_key = pe_dup_keys_per_mate(
        -1, 0, 4, 0, 0, qlen, 0, 5000, 16, 0, 0, qlen, 0, 1
    )
    _, m2_key = pe_dup_keys_per_mate(
        -1, 0, 4, 0, 0, qlen, 0, 5000, 16, 0, 0, qlen, 2, 3
    )
    keys_new = [m1_key, m2_key]
    keys_old = [frag, frag, frag, frag]

    def mark(keys: list[tuple[int, int]], pairs: list[int]) -> int:
        n = len(keys)
        dhi, hia = _u64([k[0] for k in keys])
        dlo, loa = _u64([k[1] for k in keys])
        sc, sca = _u32([200] * n)
        pr, pra = _u32(pairs)
        isd, ida = _u32([0] * n)
        return markdup_from_addrs(n, hia, loa, sca, pra, ida, 0)

    assert mark(keys_old, [0, 0, 1, 1]) == 2  # both mates in group → 2 losers
    assert mark(keys_new, [0, 1]) == 1  # fragment group → 1 loser (Picard)


def test_dup_key_sort_order_matches_gpu_merge_rule():
    """Host argsort (dhi, dlo, i) matches GPU tile merge comparator."""
    from bam_emit import markdup_from_addrs

    n = 300
    rng = __import__("random").Random(42)
    dhi_v = [rng.randint(1, 10_000) for _ in range(n)]
    dlo_v = [rng.randint(0, 10_000) for _ in range(n)]
    pairs = [i // 2 for i in range(n)]
    scores = [rng.randint(1, 500) for _ in range(n)]
    dhi, hia = _u64(dhi_v)
    dlo, loa = _u64(dlo_v)
    sc, sca = _u32(scores)
    pr, pra = _u32(pairs)
    isd_gpu, ida_gpu = _u32([0] * n)
    isd_ref, ida_ref = _u32([0] * n)

    idx = list(range(n))
    idx.sort(key=lambda i: (dhi_v[i], dlo_v[i], i))
    gi = 0
    while gi < n:
        o0 = idx[gi]
        gj = gi + 1
        while gj < n and dhi_v[idx[gj]] == dhi_v[o0] and dlo_v[idx[gj]] == dlo_v[o0]:
            gj += 1
        best_pair = pairs[o0]
        best_score = scores[o0]
        for gk in range(gi, gj):
            ok = idx[gk]
            if scores[ok] > best_score or (
                scores[ok] == best_score and pairs[ok] < best_pair
            ):
                best_score = scores[ok]
                best_pair = pairs[ok]
        for gk in range(gi, gj):
            ok2 = idx[gk]
            isd_ref[ok2] = 1 if pairs[ok2] != best_pair else 0
        gi = gj

    marked = markdup_from_addrs(n, hia, loa, sca, pra, ida_gpu, 0)
    assert marked == sum(isd_ref)
    assert list(isd_gpu) == list(isd_ref)


def _pack_minimal_bam_rec(
    tid: int, pos: int, flag: int, qlen: int = 10, sl: int = 0, sr: int = 0
) -> bytes:
    import struct

    from bam_emit import _pack_seq, _qual_phred, _reg2bin

    mid = qlen - sl - sr
    if mid < 1:
        mid = 1
    cigar: list[int] = []
    if sl:
        cigar.append((sl << 4) | 4)
    cigar.append((mid << 4) | 0)
    if sr:
        cigar.append((sr << 4) | 4)
    seq = b"A" * qlen
    n_cigar = len(cigar)
    l_qname = 3
    qn = b"r\x00\x00"
    block = 32 + l_qname + 4 * n_cigar + (qlen + 1) // 2 + qlen
    end = pos + mid
    if end <= pos:
        end = pos + 1
    bin_ = _reg2bin(pos, end)
    rec = bytearray(4 + block)
    struct.pack_into(
        "<iiiIIiiii",
        rec,
        0,
        block,
        tid,
        pos,
        (bin_ << 16) | (60 << 8) | l_qname,
        (flag << 16) | n_cigar,
        qlen,
        -1,
        -1,
        0,
    )
    off = 36
    rec[off : off + l_qname] = qn
    off += l_qname
    if n_cigar:
        struct.pack_into("<" + "I" * n_cigar, rec, off, *cigar)
        off += 4 * n_cigar
    packed = _pack_seq(seq)
    rec[off : off + len(packed)] = packed
    off += len(packed)
    rec[off : off + qlen] = _qual_phred("", qlen)
    return bytes(rec)


def test_per_read_fragment_keys_can_mark_only_one_mate():
    """Per-mate (e,0) keys duplicate independently; pair keys mark mates together."""
    from bam_emit import markdup_from_addrs, pack_dup_end, pe_dup_keys_per_mate

    e1 = pack_dup_end(0, 100, 0)
    e2 = pack_dup_end(0, 200, 1)
    (pair_hi, pair_lo), _mate2 = pe_dup_keys_per_mate(
        0, 50, 99, 0, 0, 10, 0, 150, 147, 0, 0, 10, 0, 1
    )
    assert pair_hi != 0 and pair_lo != 0
    assert _mate2 == (pair_hi, pair_lo)

    frag_keys = [(e1, 0), (e2, 0), (e1, 0), (e2, 0)]
    pair_keys = [(pair_hi, pair_lo)] * 4

    def dup_flags(
        keys: list[tuple[int, int]], scores: list[int] | None = None
    ) -> list[int]:
        n = 4
        dhi, hia = _u64([k[0] for k in keys])
        dlo, loa = _u64([k[1] for k in keys])
        sc_v = scores if scores is not None else [500] * n
        sc, sca = _u32(sc_v)
        pr, pra = _u32([0, 0, 1, 1])
        isd, ida = _u32([0] * n)
        markdup_from_addrs(n, hia, loa, sca, pra, ida, 0)
        return list(isd)

    frag_flags = dup_flags(frag_keys, [500, 100, 500, 500])
    pair_flags = dup_flags(pair_keys)
    assert frag_flags[0] != frag_flags[1]
    assert frag_flags[2] != frag_flags[3]
    assert pair_flags[0] == pair_flags[1]
    assert pair_flags[2] == pair_flags[3]
    assert sum(pair_flags) == 2
    assert sum(frag_flags) == 2


def test_pair_keys_mark_both_mates_of_duplicate_pair():
    """Picard pair-key groups mark both mates of the weaker duplicate pair."""
    from bam_emit import markdup_from_addrs, pe_dup_keys_per_mate

    (khi, klo), _m2 = pe_dup_keys_per_mate(
        0, 50, 99, 0, 0, 10, 0, 150, 147, 0, 0, 10, 0, 1
    )
    assert _m2 == (khi, klo)
    keys = [(khi, klo)] * 4
    n = 4
    dhi, hia = _u64([k[0] for k in keys])
    dlo, loa = _u64([k[1] for k in keys])
    sc, sca = _u32([100, 100, 90, 90])
    pr, pra = _u32([0, 0, 1, 1])
    isd, ida = _u32([0] * n)
    marked = markdup_from_addrs(n, hia, loa, sca, pra, ida, 0)
    assert marked == 2
    assert list(isd) == [0, 0, 1, 1]


def test_sync_dup_keys_from_arena_pair_keys(tmp_path: Path):
    from bam_emit import pe_dup_keys_per_mate, sync_dup_keys_from_arena

    r1a = _pack_minimal_bam_rec(0, 100, 99)
    r2a = _pack_minimal_bam_rec(0, 150, 147)
    r1b = _pack_minimal_bam_rec(0, 100, 99)
    r2b = _pack_minimal_bam_rec(0, 150, 147)
    blob = r1a + r2a + r1b + r2b
    arena = BamArena(spill_dir=tmp_path / "arena")
    buf = ctypes.create_string_buffer(blob)
    arena.append_raw(ctypes.addressof(buf), len(blob))
    n = 4
    rec, ra = _u64([0, 0, 0, 0])
    ln, la = _u32([len(r1a), len(r2a), len(r1b), len(r2b)])
    offsets = [0, len(r1a), len(r1a) + len(r2a), len(r1a) + len(r2a) + len(r1b)]
    for i, off in enumerate(offsets):
        rec[i] = off  # chunk 0 only; offset in low 32 bits
    hi, hia = _u64([1, 2, 1, 2])
    lo, loa = _u64([0, 0, 0, 0])
    sync_dup_keys_from_arena(arena, n, 0, ra, la, hia, loa, paired=True)
    exp, exp2 = pe_dup_keys_per_mate(
        0, 100, 99, 0, 0, 10, 0, 150, 147, 0, 0, 10, 0, 1, global_base=0
    )
    assert exp == exp2
    assert (hi[0], lo[0]) == exp
    assert (hi[1], lo[1]) == exp
    _ = (rec, ln)


def test_parse_bam_record_soft_clip_trailing_only_reverse():
    """Trailing soft clip is right-only; reverse strand must not assign it to soft_l."""
    from bam_emit import parse_bam_record_dup_fields

    rec = _pack_minimal_bam_rec(0, 1000, flag=16 | 147, qlen=15, sl=0, sr=5)
    tid, pos0, flag, soft_l, soft_r, qlen = parse_bam_record_dup_fields(rec)
    assert tid == 0 and pos0 == 1000 and flag == (16 | 147)
    assert soft_l == 0
    assert soft_r == 5
    assert qlen == 15


def test_parse_bam_record_soft_clip_leading_only():
    """Leading soft clip is left-only."""
    from bam_emit import parse_bam_record_dup_fields

    rec = _pack_minimal_bam_rec(0, 500, 99, qlen=15, sl=5, sr=0)
    _tid, _pos0, _flag, soft_l, soft_r, qlen = parse_bam_record_dup_fields(rec)
    assert soft_l == 5
    assert soft_r == 0
    assert qlen == 15


def test_sync_dup_keys_logs_sidecar_mismatch_count(tmp_path: Path, capsys):
    from bam_emit import sync_dup_keys_from_arena

    r1a = _pack_minimal_bam_rec(0, 100, 99)
    r2a = _pack_minimal_bam_rec(0, 150, 147)
    blob = r1a + r2a
    arena = BamArena(spill_dir=tmp_path / "arena2")
    buf = ctypes.create_string_buffer(blob)
    arena.append_raw(ctypes.addressof(buf), len(blob))
    n = 2
    rec, ra = _u64([0, len(r1a)])
    ln, la = _u32([len(r1a), len(r2a)])
    hi, hia = _u64([999, 998])
    lo, loa = _u64([1, 2])
    sync_dup_keys_from_arena(arena, n, 0, ra, la, hia, loa, paired=True)
    out = capsys.readouterr().out
    assert "sidecar_mismatch=2 n=2" in out
    assert hi[0] != 999
    _ = (rec, ln)
