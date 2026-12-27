"""Unit tests for pure-Mojo Picard markdup, MAPQ, base-qual score, and ASAP lifetime safety."""

from std.collections import List
from std.memory import Pointer
from std.sys import argv, exit

from linear_bgzf import MojoBamWriter
from linear_gpu_fm import (
    _clamp_hit_to_contig,
    _compute_unconverted_nm,
    _compute_unconverted_nm_amb,
    _fm_align_score,
    _fm_head_tail_indel_trigger,
    _fm_local_clip_scores_from_matches,
    _fm_mapq_from_hits,
    _fm_mapq_from_scores,
    _fm_shift_indel_split_host,
    _indel_pack,
    _indel_ref_span,
    _pack_bam_aln,
    _picard_base_qual_score,
    _unclipped5,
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


def _pack_pac_base(mut pac: List[UInt8], pos: Int, code: Int):
    var byte_i = pos >> 2
    var shift = ((~pos) & 3) << 1
    var mask = ~(3 << shift)
    pac[byte_i] = UInt8((Int(pac[byte_i]) & mask) | ((code & 3) << shift))


def _ascii_2bit_test(b: UInt8) -> Int:
    if b == 65 or b == 97:
        return 0
    if b == 67 or b == 99:
        return 1
    if b == 71 or b == 103:
        return 2
    return 3


def _build_dual_pac(ref_seq: String, mut f_coff: Int, mut r_coff: Int) -> List[UInt8]:
    var rb = ref_seq.as_bytes()
    var n = len(rb)
    f_coff = 0
    r_coff = n
    var total_bytes = (2 * n + 3) // 4 + 1
    var pac = List[UInt8](length=total_bytes, fill=UInt8(0))
    for i in range(n):
        var c = _ascii_2bit_test(rb[i])
        var fc = 3 if c == 1 else c  # C -> T
        var rc = 0 if c == 2 else c  # G -> A
        _pack_pac_base(pac, f_coff + i, fc)
        _pack_pac_base(pac, r_coff + i, rc)
    _ = ref_seq
    return pac^


def _test_score_ranking_and_mapq():
    # A 150 bp read with 1 mismatch must beat a spurious 30 bp clipped nm=0 match.
    var sc_true = _fm_align_score(150, 1, 0, 0, UInt32(0))
    var sc_spurious = _fm_align_score(30, 0, 60, 60, UInt32(0))
    if sc_true != 145 or sc_spurious != 20 or not (sc_true > sc_spurious):
        print("FAIL score rank true=", sc_true, "spurious=", sc_spurious)
        exit(1)

    # A 150 bp read with a 2 bp deletion (subst_nm=0) must beat a 75 bp clipped hit.
    var ind_d2 = _indel_pack(2, 2, 75)
    var sc_del = _fm_align_score(150, 0, 0, 0, ind_d2)
    var sc_clip75 = _fm_align_score(75, 0, 0, 75, UInt32(0))
    if sc_del != 142 or sc_clip75 != 70 or not (sc_del > sc_clip75):
        print("FAIL score del=", sc_del, "clip75=", sc_clip75)
        exit(1)

    # A 150 bp read with a 2 bp insertion (subst_nm=0): aligned bases = 148, gap pen = 8.
    var ind_i2 = _indel_pack(1, 2, 75)
    var sc_ins = _fm_align_score(150, 0, 0, 0, ind_i2)
    if sc_ins != 140:
        print("FAIL score ins=", sc_ins)
        exit(1)

    if _fm_mapq_from_scores(150, -999999, 1, 150, True) != 60:
        print("FAIL mapq_scores unique")
        exit(1)
    if _fm_mapq_from_scores(145, 145, 2, 150, True) != 0:
        print("FAIL mapq_scores tie")
        exit(1)
    if _fm_mapq_from_scores(145, 140, 1, 150, True) != 15:
        print("FAIL mapq_scores sdiff=5")
        exit(1)
    if _fm_mapq_from_scores(145, 125, 1, 150, True) != 60:
        print("FAIL mapq_scores sdiff=20")
        exit(1)


def _test_indel_split_span_and_unconverted_nm() raises:
    # Split detection: left matches [0..39], right matches [40..99] -> split=40, subst_nm=0.
    var ml = List[UInt8](length=100, fill=UInt8(0))
    var mr = List[UInt8](length=100, fill=UInt8(0))
    for i in range(40):
        ml[i] = UInt8(1)
    for i in range(40, 100):
        mr[i] = UInt8(1)
    var sp = 0
    var snm = 0
    if not _fm_shift_indel_split_host(ml, mr, sp, snm) or sp != 40 or snm != 0:
        print("FAIL shift split sp=", sp, "snm=", snm)
        exit(1)
    # One extra SNP at position 10 -> subst_nm=1.
    ml[10] = UInt8(0)
    if not _fm_shift_indel_split_host(ml, mr, sp, snm) or sp != 40 or snm != 1:
        print("FAIL shift split snp sp=", sp, "snm=", snm)
        exit(1)

    # _indel_ref_span and _unclipped5 for gapless, I, D on fwd and rev strands.
    var ind_i3 = _indel_pack(1, 3, 20)
    var ind_d4 = _indel_pack(2, 4, 20)
    if _indel_ref_span(50, 0, 0, UInt32(0)) != 50:
        print("FAIL span gapless")
        exit(1)
    if _indel_ref_span(50, 0, 0, ind_i3) != 47:
        print("FAIL span ins")
        exit(1)
    if _indel_ref_span(50, 0, 0, ind_d4) != 54:
        print("FAIL span del")
        exit(1)
    if _unclipped5(16, 10, 0, 5, 50, ind_d4) != 10 + 49 + 5 - 1:
        print("FAIL unclipped5 rev del")
        exit(1)
    if _unclipped5(16, 10, 0, 5, 50, ind_i3) != 10 + 42 + 5 - 1:
        print("FAIL unclipped5 rev ins")
        exit(1)

    # Unconverted-reference NM on dual-strand bwameth C2T/G2A .pac.
    # 0-based index: 0..39 (40 bp), pos=5 (30 bp window: 5..34)
    var ref_seq = String("ACGTACGTCCGGTTAAACCGGTTGGCCAACGTACGTACGTACGTACGTAC")
    var f_coff = 0
    var r_coff = 0
    var pac = _build_dual_pac(ref_seq, f_coff, r_coff)
    var clen = ref_seq.byte_length()

    # Exact forward match at pos=5 (20 bp): ref[5..24] = "CGTCCGGTTAAACCGGTTGG"
    var q_exact = String("CGTCCGGTTAAACCGGTTGG")
    var qeb = q_exact.as_bytes()
    var nm_exact = _compute_unconverted_nm(
        Int(pac.unsafe_ptr()), f_coff, r_coff, clen, 5, 0, 0, 0, UInt32(0),
        Int(qeb.unsafe_ptr()), len(qeb),
    )
    if nm_exact != 0:
        print("FAIL nm_exact got=", nm_exact)
        exit(1)

    # Unmethylated C->T at 2 positions (index 0 'C'->'T', index 3 'C'->'T'):
    # against unconverted ref, NM MUST be 2 (NOT 0 as against C2T ref!).
    var q_ct = String("TGTTCGGTTAAACCGGTTGG")
    var qctb = q_ct.as_bytes()
    var nm_ct = _compute_unconverted_nm(
        Int(pac.unsafe_ptr()), f_coff, r_coff, clen, 5, 0, 0, 0, UInt32(0),
        Int(qctb.unsafe_ptr()), len(qctb),
    )
    if nm_ct != 2:
        print("FAIL nm_ct got=", nm_ct, "want=2")
        exit(1)

    # 3 bp insertion after base 10: NM must be 3.
    var q_ins = String("CGTCCGGTTA" + "AAA" + "AACCGGTTGG")
    var qib = q_ins.as_bytes()
    var nm_ins = _compute_unconverted_nm(
        Int(pac.unsafe_ptr()), f_coff, r_coff, clen, 5, 0, 0, 0,
        _indel_pack(1, 3, 10), Int(qib.unsafe_ptr()), len(qib),
    )
    if nm_ins != 3:
        print("FAIL nm_ins got=", nm_ins, "want=3")
        exit(1)

    # 4 bp deletion after base 10 (skips ref[15..18] = "AACC"): NM must be 4.
    # ref[5..14] = "CGTCCGGTTA", ref[19..28] = "GGTTGGCCAA"
    var q_del = String("CGTCCGGTTA" + "GGTTGGCCAA")
    var qdb = q_del.as_bytes()
    var nm_del = _compute_unconverted_nm(
        Int(pac.unsafe_ptr()), f_coff, r_coff, clen, 5, 0, 0, 0,
        _indel_pack(2, 4, 10), Int(qdb.unsafe_ptr()), len(qdb),
    )
    if nm_del != 4:
        print("FAIL nm_del got=", nm_del, "want=4")
        exit(1)

    # Soft-clipped flanking bases must NOT affect NM.
    var q_clip = String("NNNN" + "CGTCCGGTTAAACCGGTTGG" + "TTTT")
    var qcb = q_clip.as_bytes()
    var nm_clip = _compute_unconverted_nm(
        Int(pac.unsafe_ptr()), f_coff, r_coff, clen, 5, 0, 4, 4,
        UInt32(0), Int(qcb.unsafe_ptr()), len(qcb),
    )
    if nm_clip != 0:
        print("FAIL nm_clip got=", nm_clip, "want=0")
        exit(1)

    # Reverse-strand read: orig_seq is UN-revcomped FASTQ read.
    # RC("CGTCCGGTTAAACCGGTTGG") = "CCAACCGGTTTAACCGGACG"
    # Mutate 1 base (G->A on RC read, i.e., C->T on ref): NM must be 1.
    var q_rev = String("CCAACCGGTTTAACCGGA" + "TA")  # last 2: 'CG'->'TA' (C->T, G->A => 2 diffs)
    var qrb = q_rev.as_bytes()
    var nm_rev = _compute_unconverted_nm(
        Int(pac.unsafe_ptr()), f_coff, r_coff, clen, 5, 16, 0, 0,
        UInt32(0), Int(qrb.unsafe_ptr()), len(qrb),
    )
    if nm_rev != 2:
        print("FAIL nm_rev got=", nm_rev, "want=2")
        exit(1)

    # .amb N-hole handling (GATK 4.7.0.0 verified rule: N vs N == 0, N vs ACGT == 1).
    var amb_off = List[Int]()
    amb_off.append(7)  # positions 7,8 in contig (ref[7..8] treated as 'NN')
    var amb_len = List[Int]()
    amb_len.append(2)
    var q_na = String("CGTCCGGTTAAACCGGTTGG")  # 'TC' at [7..8] vs 'NN' -> NM=2
    var qnab = q_na.as_bytes()
    var nm_na = _compute_unconverted_nm_amb(
        Int(pac.unsafe_ptr()), f_coff, r_coff, clen, 5, 0, 0, 0,
        UInt32(0), Int(qnab.unsafe_ptr()), len(qnab),
        amb_off, amb_len, 0, 1,
    )
    if nm_na != 2:
        print("FAIL nm_amb_na got=", nm_na, "want=2")
        exit(1)
    var q_nn = String("CGNN" + "CGGTTAAACCGGTTGG")  # 'NN' at [7..8] vs 'NN' -> NM=0
    var qnnb = q_nn.as_bytes()
    var nm_nn = _compute_unconverted_nm_amb(
        Int(pac.unsafe_ptr()), f_coff, r_coff, clen, 5, 0, 0, 0,
        UInt32(0), Int(qnnb.unsafe_ptr()), len(qnnb),
        amb_off, amb_len, 0, 1,
    )
    if nm_nn != 0:
        print("FAIL nm_amb_nn got=", nm_nn, "want=0")
        exit(1)

    # Contig-end clamping guard (prevents CIGAR_MAPS_OFF_REFERENCE).
    var p_c = 90
    var sl_c = 0
    var sr_c = 0
    var ind_c = _indel_pack(2, 4, 5)
    if not _clamp_hit_to_contig(100, p_c, sl_c, sr_c, 20, ind_c):
        print("FAIL clamp valid")
        exit(1)
    if p_c + _indel_ref_span(20, sl_c, sr_c, ind_c) > 100 or sr_c != 10:
        print("FAIL clamp result p=", p_c, "sr=", sr_c, "ind=", ind_c)
        exit(1)
    var p_oob = 105
    if _clamp_hit_to_contig(100, p_oob, sl_c, sr_c, 20, ind_c):
        print("FAIL clamp oob should reject")
        exit(1)

    # Head/tail 30 bp indel trigger catches middle-of-read indels (k=60, k=90)
    # and rejects pure garbage where both head and tail fail.
    var hm = 0
    var tm = 0
    var mid_l = List[UInt8](length=150, fill=UInt8(1))
    for i in range(60, 150, 3):
        mid_l[i] = UInt8(0)
    if not _fm_head_tail_indel_trigger(mid_l, 24, hm, tm) or hm != 0 or tm <= 4:
        print("FAIL indel_trigger left-anchored hm=", hm, "tm=", tm)
        exit(1)
    var mid_r = List[UInt8](length=150, fill=UInt8(1))
    for i in range(0, 90, 3):
        mid_r[i] = UInt8(0)
    if not _fm_head_tail_indel_trigger(mid_r, 24, hm, tm) or hm <= 4 or tm != 0:
        print("FAIL indel_trigger right-anchored hm=", hm, "tm=", tm)
        exit(1)
    var garb = List[UInt8](length=150, fill=UInt8(0))
    for i in range(0, 150, 4):
        garb[i] = UInt8(1)
    if _fm_head_tail_indel_trigger(garb, 24, hm, tm):
        print("FAIL indel_trigger garbage should reject hm=", hm, "tm=", tm)
        exit(1)

    _ = ref_seq
    _ = pac^


def _write_gatk_test_bam(bam_path: String) raises:
    var ref_seq = String(
        "ACGTACGTCCGGTTAAACCGGTTGGCCAACGTACGTACGTACGTACGTAC"
        + "TTGGCCAACCGGTTAAACCGTAACCGGTTGGCCAACGTACGTACGTACNN"
    )
    var f_coff = 0
    var r_coff = 0
    var pac = _build_dual_pac(ref_seq, f_coff, r_coff)
    var clen = ref_seq.byte_length()
    var amb_off = List[Int]()
    amb_off.append(98)
    var amb_len = List[Int]()
    amb_len.append(2)
    var sq_names = List[String]()
    sq_names.append(String("chr1"))
    var sq_lens = List[Int]()
    sq_lens.append(clen)
    var w = MojoBamWriter(
        bam_path,
        sq_names,
        sq_lens,
        "mojo1",
        "sample",
        "lib1",
        "ILLUMINA",
        "0.1.0-test",
        1,
        "coordinate",
        1,
    )
    var buf = List[UInt8](length=65536, fill=UInt8(0))
    var bp = buf.unsafe_ptr()
    var rg = String("mojo1")
    var rgb = rg.as_bytes()
    var off = 0

    # Read 1: forward exact + soft clip (2S20M2S) at pos0=5
    var n1 = String("r_clip")
    var s1 = String("AACGTCCGGTTAAACCGGTTGGTT")
    var q1 = String("IIIIIIIIIIIIIIIIIIIIIIII")
    var n1b = n1.as_bytes(); var s1b = s1.as_bytes(); var q1b = q1.as_bytes()
    var nm1 = _compute_unconverted_nm_amb(Int(pac.unsafe_ptr()), f_coff, r_coff, clen, 5, 0, 2, 2, UInt32(0), Int(s1b.unsafe_ptr()), len(s1b), amb_off, amb_len, 0, 1)
    off = _pack_bam_aln(bp, off, 65536, Int(n1b.unsafe_ptr()), len(n1b), 0, 0, 5, 60, 2, 2, Int(s1b.unsafe_ptr()), len(s1b), Int(q1b.unsafe_ptr()), len(q1b), -1, -1, 0, nm1, Int(rgb.unsafe_ptr()), len(rgb), UInt32(0))

    # Read 2: forward with 3I (10M3I10M) at pos0=5
    var n2 = String("r_ins")
    var s2 = String("CGTCCGGTTA" + "AAA" + "AACCGGTTGG")
    var q2 = String("IIIIIIIIIIIIIIIIIIIIIII")
    var ind2 = _indel_pack(1, 3, 10)
    var n2b = n2.as_bytes(); var s2b = s2.as_bytes(); var q2b = q2.as_bytes()
    var nm2 = _compute_unconverted_nm_amb(Int(pac.unsafe_ptr()), f_coff, r_coff, clen, 5, 0, 0, 0, ind2, Int(s2b.unsafe_ptr()), len(s2b), amb_off, amb_len, 0, 1)
    off = _pack_bam_aln(bp, off, 65536, Int(n2b.unsafe_ptr()), len(n2b), 0, 0, 5, 60, 0, 0, Int(s2b.unsafe_ptr()), len(s2b), Int(q2b.unsafe_ptr()), len(q2b), -1, -1, 0, nm2, Int(rgb.unsafe_ptr()), len(rgb), ind2)

    # Read 3: forward with 4D (10M4D10M) at pos0=5
    var n3 = String("r_del")
    var s3 = String("CGTCCGGTTA" + "GGTTGGCCAA")
    var q3 = String("IIIIIIIIIIIIIIIIIIII")
    var ind3 = _indel_pack(2, 4, 10)
    var n3b = n3.as_bytes(); var s3b = s3.as_bytes(); var q3b = q3.as_bytes()
    var nm3 = _compute_unconverted_nm_amb(Int(pac.unsafe_ptr()), f_coff, r_coff, clen, 5, 0, 0, 0, ind3, Int(s3b.unsafe_ptr()), len(s3b), amb_off, amb_len, 0, 1)
    off = _pack_bam_aln(bp, off, 65536, Int(n3b.unsafe_ptr()), len(n3b), 0, 0, 5, 60, 0, 0, Int(s3b.unsafe_ptr()), len(s3b), Int(q3b.unsafe_ptr()), len(q3b), -1, -1, 0, nm3, Int(rgb.unsafe_ptr()), len(rgb), ind3)

    # Read 4: reverse strand exact (pos0=5, 20M, RC of ref[5..24])
    var n4 = String("r_rev")
    var s4 = String("CCAACCGGTTTAACCGGACG")
    var q4 = String("IIIIIIIIIIIIIIIIIIII")
    var n4b = n4.as_bytes(); var s4b = s4.as_bytes(); var q4b = q4.as_bytes()
    var nm4 = _compute_unconverted_nm_amb(Int(pac.unsafe_ptr()), f_coff, r_coff, clen, 5, 16, 0, 0, UInt32(0), Int(s4b.unsafe_ptr()), len(s4b), amb_off, amb_len, 0, 1)
    off = _pack_bam_aln(bp, off, 65536, Int(n4b.unsafe_ptr()), len(n4b), 16, 0, 5, 60, 0, 0, Int(s4b.unsafe_ptr()), len(s4b), Int(q4b.unsafe_ptr()), len(q4b), -1, -1, 0, nm4, Int(rgb.unsafe_ptr()), len(rgb), UInt32(0))

    # Read 5: overlapping .amb N-hole at contig end (pos0=80, 20M, ref[98..99]='NN', read='AA' -> NM=2)
    var n5 = String("r_nhole_a")
    var s5 = String("GGCCAACGTACGTACGTAAA")
    var q5 = String("IIIIIIIIIIIIIIIIIIII")
    var n5b = n5.as_bytes(); var s5b = s5.as_bytes(); var q5b = q5.as_bytes()
    var p5 = 80; var sl5 = 0; var sr5 = 0; var ind5 = UInt32(0)
    _ = _clamp_hit_to_contig(clen, p5, sl5, sr5, len(s5b), ind5)
    var nm5 = _compute_unconverted_nm_amb(Int(pac.unsafe_ptr()), f_coff, r_coff, clen, p5, 0, sl5, sr5, ind5, Int(s5b.unsafe_ptr()), len(s5b), amb_off, amb_len, 0, 1)
    off = _pack_bam_aln(bp, off, 65536, Int(n5b.unsafe_ptr()), len(n5b), 0, 0, p5, 60, sl5, sr5, Int(s5b.unsafe_ptr()), len(s5b), Int(q5b.unsafe_ptr()), len(q5b), -1, -1, 0, nm5, Int(rgb.unsafe_ptr()), len(rgb), ind5)

    # Read 6: overlapping .amb N-hole with matching 'NN' (pos0=80, 20M -> NM=0)
    var n6 = String("r_nhole_n")
    var s6 = String("GGCCAACGTACGTACGTANN")
    var q6 = String("IIIIIIIIIIIIIIIIIIII")
    var n6b = n6.as_bytes(); var s6b = s6.as_bytes(); var q6b = q6.as_bytes()
    var p6 = 80; var sl6 = 0; var sr6 = 0; var ind6 = UInt32(0)
    _ = _clamp_hit_to_contig(clen, p6, sl6, sr6, len(s6b), ind6)
    var nm6 = _compute_unconverted_nm_amb(Int(pac.unsafe_ptr()), f_coff, r_coff, clen, p6, 0, sl6, sr6, ind6, Int(s6b.unsafe_ptr()), len(s6b), amb_off, amb_len, 0, 1)
    off = _pack_bam_aln(bp, off, 65536, Int(n6b.unsafe_ptr()), len(n6b), 0, 0, p6, 60, sl6, sr6, Int(s6b.unsafe_ptr()), len(s6b), Int(q6b.unsafe_ptr()), len(q6b), -1, -1, 0, nm6, Int(rgb.unsafe_ptr()), len(rgb), ind6)

    w.write_raw(Int(bp), off)
    w.close()
    _ = buf^
    _ = pac^
    _ = rg
    _ = n1; _ = s1; _ = q1
    _ = n2; _ = s2; _ = q2
    _ = n3; _ = s3; _ = q3
    _ = n4; _ = s4; _ = q4
    _ = n5; _ = s5; _ = q5
    _ = n6; _ = s6; _ = q6
    _ = ref_seq


def main() raises:
    _test_markdup_logic()
    _test_mapq_and_qual_score()
    _test_score_ranking_and_mapq()
    _test_indel_split_span_and_unconverted_nm()
    _test_asap_keepalive_pattern()
    var args = argv()
    var i = 1
    while i + 1 < len(args):
        if String(args[i]) == "--write-bam":
            _write_gatk_test_bam(String(args[i + 1]))
            print("WROTE_BAM", String(args[i + 1]))
            i += 2
        else:
            i += 1
    print("OK linear_markdup_logic")
