"""Unit tests for pure-Mojo Picard markdup, MAPQ, base-qual score, and ASAP lifetime safety."""

from std.collections import List
from std.memory import Pointer
from std.sys import exit

from linear_gpu_fm import (
    _fm_local_clip_scores_from_matches,
    _fm_mapq_from_hits,
    _picard_base_qual_score,
)
from linear_gpu_sort import picard_markdup_from_sorted_order


struct _LifetimeProbe(Movable):
    var flag_addr: Int

    def __init__(out self, flag: Pointer[Int, MutAnyOrigin]):
        self.flag_addr = Int(flag)
        flag[] = 1

    def addr(self) -> Int:
        return self.flag_addr

    def __deinit__(deinit self):
        Pointer[Int, MutAnyOrigin](unsafe_from_address=self.flag_addr)[] = 0


def _test_markdup_logic() raises:
    var sentinel = ~UInt64(0)

    # Case 1: duplicate both-mapped pairs + half-mapped singleton vs singleton +
    # singleton vs pair (matching dhi AND matching dlo) + unmapped pair.
    # Records (10 total):
    #   0,1: pair 0 (both mapped, key (100,200), score 500) -> WINNER
    #   2,3: pair 1 (both mapped, key (100,200), score 400) -> DUP (pair_dups=2)
    #   4:   pair 2 mapped mate (singleton, key (100,0), score 900) -> matches pair dhi=100 -> DUP!
    #   5:   pair 2 unmapped mate (sentinel, 5) -> NEVER DUP
    #   6:   pair 3 mapped mate (singleton, key (200,0), score 900) -> matches pair dlo=200 -> DUP!
    #   7:   pair 3 unmapped mate (sentinel, 7) -> NEVER DUP
    #   8:   pair 4 mapped mate (singleton, key (500,0), score 300) -> WINNER
    #   9:   pair 5 mapped mate (singleton, key (500,0), score 200) -> DUP (singleton vs singleton)
    var n = 10
    var dhi = List[UInt64](length=n, fill=0)
    var dlo = List[UInt64](length=n, fill=0)
    var score = List[UInt32](length=n, fill=0)
    var pair = List[UInt32](length=n, fill=0)
    var is_dup = List[UInt32](length=n, fill=0)
    var sorted_idx = List[UInt32](length=n, fill=0)

    dhi[0] = 100; dlo[0] = 200; score[0] = 500; pair[0] = 0
    dhi[1] = 100; dlo[1] = 200; score[1] = 500; pair[1] = 0
    dhi[2] = 100; dlo[2] = 200; score[2] = 400; pair[2] = 1
    dhi[3] = 100; dlo[3] = 200; score[3] = 400; pair[3] = 1
    dhi[4] = 100; dlo[4] = 0;   score[4] = 900; pair[4] = 2
    dhi[5] = sentinel; dlo[5] = 5; score[5] = 0; pair[5] = 2
    dhi[6] = 200; dlo[6] = 0;   score[6] = 900; pair[6] = 3
    dhi[7] = sentinel; dlo[7] = 7; score[7] = 0; pair[7] = 3
    dhi[8] = 500; dlo[8] = 0;   score[8] = 300; pair[8] = 4
    dhi[9] = 500; dlo[9] = 0;   score[9] = 200; pair[9] = 5

    # Exact (dhi, dlo, orig) order:
    sorted_idx[0] = 4  # (100, 0)
    sorted_idx[1] = 0  # (100, 200)
    sorted_idx[2] = 1  # (100, 200)
    sorted_idx[3] = 2  # (100, 200)
    sorted_idx[4] = 3  # (100, 200)
    sorted_idx[5] = 6  # (200, 0)
    sorted_idx[6] = 8  # (500, 0)
    sorted_idx[7] = 9  # (500, 0)
    sorted_idx[8] = 5  # (sentinel, 5)
    sorted_idx[9] = 7  # (sentinel, 7)

    var p_dups = 0
    var s_dups = 0
    var mismatch = 0
    var total = picard_markdup_from_sorted_order(
        n,
        Int(sorted_idx.unsafe_ptr()),
        Int(dhi.unsafe_ptr()),
        Int(dlo.unsafe_ptr()),
        Int(score.unsafe_ptr()),
        Int(pair.unsafe_ptr()),
        Int(is_dup.unsafe_ptr()),
        p_dups,
        s_dups,
        mismatch,
    )
    if total != 5 or p_dups != 2 or s_dups != 3 or mismatch != 0:
        print("FAIL counts total=", total, "p=", p_dups, "s=", s_dups, "mm=", mismatch)
        exit(1)
    if is_dup[0] != 0 or is_dup[1] != 0:
        print("FAIL winning pair marked")
        exit(1)
    if is_dup[2] != 1 or is_dup[3] != 1:
        print("FAIL losing pair not marked")
        exit(1)
    if is_dup[4] != 1 or is_dup[5] != 0:
        print("FAIL singleton matching pair dhi")
        exit(1)
    if is_dup[6] != 1 or is_dup[7] != 0:
        print("FAIL singleton matching pair dlo")
        exit(1)
    if is_dup[8] != 0 or is_dup[9] != 1:
        print("FAIL singleton vs singleton")
        exit(1)

    # Case 2: non-multiple-of-256 (n=260) unmapped + unique pairs.
    var n2 = 260
    var dhi2 = List[UInt64](length=n2, fill=0)
    var dlo2 = List[UInt64](length=n2, fill=0)
    var sc2 = List[UInt32](length=n2, fill=100)
    var pr2 = List[UInt32](length=n2, fill=0)
    var dup2 = List[UInt32](length=n2, fill=0)
    var idx2 = List[UInt32](length=n2, fill=0)
    for i in range(n2):
        idx2[i] = UInt32(i)
        pr2[i] = UInt32(i // 2)
        if i < 4:
            dhi2[i] = 10
            dlo2[i] = 20
            sc2[i] = UInt32(200 if i < 2 else 100)
        elif i >= 256:
            dhi2[i] = sentinel
            dlo2[i] = UInt64(i)
        else:
            dhi2[i] = UInt64(100 + i // 2)
            dlo2[i] = UInt64(200 + i // 2)
    var p2 = 0
    var s2 = 0
    var m2 = 0
    var t2 = picard_markdup_from_sorted_order(
        n2,
        Int(idx2.unsafe_ptr()),
        Int(dhi2.unsafe_ptr()),
        Int(dlo2.unsafe_ptr()),
        Int(sc2.unsafe_ptr()),
        Int(pr2.unsafe_ptr()),
        Int(dup2.unsafe_ptr()),
        p2,
        s2,
        m2,
    )
    if t2 != 2 or p2 != 2 or s2 != 0 or m2 != 0:
        print("FAIL n=260 total=", t2, "p=", p2, "s=", s2, "mm=", m2)
        exit(1)
    if dup2[2] != 1 or dup2[3] != 1 or dup2[259] != 0:
        print("FAIL n=260 flags")
        exit(1)


def _test_mapq_and_qual_score():
    # Unique hits with no competing alignment (second_nm=9999)
    if _fm_mapq_from_hits(0, 9999, 1, 150, True) != 60:
        print("FAIL mapq unique nm=0")
        exit(1)
    if _fm_mapq_from_hits(1, 9999, 1, 150, True) != 60:
        print("FAIL mapq unique nm=1")
        exit(1)
    if _fm_mapq_from_hits(5, 9999, 1, 150, True) != 60:
        print("FAIL mapq unique nm=5")
        exit(1)
    if _fm_mapq_from_hits(8, 9999, 1, 150, True) != 45:
        print("FAIL mapq unique nm=8")
        exit(1)
    # Non-unique seed without confirmed margin is capped at 40
    if _fm_mapq_from_hits(1, 9999, 1, 150, False) != 40:
        print("FAIL mapq non-unique seed")
        exit(1)
    # Multi-mapper ties
    if _fm_mapq_from_hits(0, 0, 2, 150, True) != 0:
        print("FAIL mapq tie")
        exit(1)
    # Margin scaling (second_nm - best_nm) * 15 capped at 60
    if _fm_mapq_from_hits(1, 2, 1, 150, True) != 15:
        print("FAIL mapq diff=1")
        exit(1)
    if _fm_mapq_from_hits(1, 3, 1, 150, True) != 30:
        print("FAIL mapq diff=2")
        exit(1)
    if _fm_mapq_from_hits(1, 4, 1, 150, True) != 45:
        print("FAIL mapq diff=3")
        exit(1)
    if _fm_mapq_from_hits(1, 5, 1, 150, True) != 60:
        print("FAIL mapq diff=4")
        exit(1)
    # 1D local soft-clip (+1 match, -4 mismatch, T=30, alen>=30):
    # 105 bp good prefix with 1 mismatch (score = 104 - 4 = 100) + 45 bp garbage tail
    # containing incidental matches every 4th base (must NOT stop clipping!).
    var m = List[UInt8](length=150, fill=UInt8(0))
    for i in range(105):
        m[i] = UInt8(1)
    m[50] = UInt8(0)
    for i in range(105, 150):
        if (i - 105) % 4 == 2:
            m[i] = UInt8(1)
    var c_sl = 0
    var c_sr = 0
    var c_nm = 0
    var c_sc = 0
    var ok = _fm_local_clip_scores_from_matches(m, c_sl, c_sr, c_nm, c_sc)
    if not ok or c_sl != 0 or c_sr != 45 or c_nm != 1 or c_sc != 100:
        print("FAIL local_clip tail ok=", ok, "sl=", c_sl, "sr=", c_sr, "nm=", c_nm, "sc=", c_sc)
        exit(1)
    # Garbage read fails T=30
    var g = List[UInt8](length=150, fill=UInt8(0))
    for i in range(0, 150, 4):
        g[i] = UInt8(1)
    var g_ok = _fm_local_clip_scores_from_matches(g, c_sl, c_sr, c_nm, c_sc)
    if g_ok or c_sc >= 30:
        print("FAIL local_clip garbage ok=", g_ok, "sc=", c_sc)
        exit(1)
    # Picard base quality score: only Phred >= 15 (ASCII >= 48) summed.
    # '!' (33 -> Q0), '/' (47 -> Q14), '0' (48 -> Q15), 'I' (73 -> Q40)
    var q = String("!/0I")
    var qb = q.as_bytes()
    var qs = _picard_base_qual_score(Int(qb.unsafe_ptr()), len(qb))
    _ = q^
    if qs != 55:
        print("FAIL qual score got=", qs, "want=55")
        exit(1)


def _release_probe(var x: _LifetimeProbe):
    pass


def _read_raw_int(raw: Int) -> Int:
    return Pointer[Int, MutAnyOrigin](unsafe_from_address=raw)[]


def _test_asap_keepalive_pattern():
    var alive = List[Int](length=1, fill=0)
    var probe = _LifetimeProbe(alive.unsafe_ptr())
    var raw = probe.addr()
    var seen = _read_raw_int(raw)
    _release_probe(probe^)
    if seen != 1 or alive[0] != 0:
        print("FAIL asap keepalive seen=", seen, "alive_after=", alive[0])
        exit(1)


def main() raises:
    _test_markdup_logic()
    _test_mapq_and_qual_score()
    _test_asap_keepalive_pattern()
    print("OK linear_markdup_logic")
