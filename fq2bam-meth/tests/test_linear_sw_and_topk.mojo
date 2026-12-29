"""Unit tests for banded Gotoh affine-gap SW and Top-K joint PE pairing."""

from linear_gpu_fm import (
    _bam_aln_size,
    _clamp_hit_to_contig,
    _compute_unconverted_nm_amb,
    _fm_align_score,
    _fm_banded_sw_host,
    _fm_pack_cand_meta,
    _fm_pe_pair_select_host,
    _is_wgbs_protocol,
    _pack_bam_aln,
)
from std.sys import exit


def _assert_eq(label: String, got: Int, want: Int):
    if got != want:
        print("FAIL", label, "got=", got, "want=", want)
        exit(1)


def _assert_true(label: String, cond: Bool):
    if not cond:
        print("FAIL", label, "expected True")
        exit(1)


def _assert_false(label: String, cond: Bool):
    if cond:
        print("FAIL", label, "expected False")
        exit(1)


def _make_ref(n: Int) -> List[UInt8]:
    """Deterministic pseudo-random 2-bit DNA sequence (0..3)."""
    var out = List[UInt8](capacity=n)
    var x: UInt32 = 0x12345678
    var i = 0
    while i < n:
        x = x * 1664525 + 1013904223
        out.append(UInt8((x >> 24) & 3))
        i += 1
    return out^


def _slice_copy(src: List[UInt8], start: Int, length: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=length)
    var i = 0
    while i < length:
        out.append(src[start + i])
        i += 1
    return out^


def _make_ins_read(ref_seq: List[UInt8], start: Int, qlen: Int, split: Int, dlen: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=qlen)
    var i = 0
    while i < split:
        out.append(ref_seq[start + i])
        i += 1
    var k = 0
    while k < dlen:
        # Pick a base that differs from the local ref base to avoid ambiguity
        var rb = Int(ref_seq[start + split + k])
        out.append(UInt8((rb + 2) & 3))
        k += 1
    var r = start + split
    while len(out) < qlen:
        out.append(ref_seq[r])
        r += 1
    return out^


def _make_del_read(ref_seq: List[UInt8], start: Int, qlen: Int, split: Int, dlen: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=qlen)
    var i = 0
    while i < split:
        out.append(ref_seq[start + i])
        i += 1
    var r = start + split + dlen
    while len(out) < qlen:
        out.append(ref_seq[r])
        r += 1
    return out^


def _append_adapter(mut q: List[UInt8], ref_seq: List[UInt8], ref_start: Int, keep_len: Int):
    """Replace the 3' tail starting at keep_len with deterministic mismatching bases."""
    var i = keep_len
    while i < len(q):
        q[i] = UInt8((Int(ref_seq[ref_start + i]) + 2) & 3)
        i += 1


def _prepend_clip(mut q: List[UInt8], ref_seq: List[UInt8], ref_start: Int, clip_len: Int):
    """Replace the 5' prefix [0, clip_len) with deterministic mismatching bases."""
    var i = 0
    while i < clip_len:
        q[i] = UInt8((Int(ref_seq[ref_start + i]) + 2) & 3)
        i += 1


def _code_to_ascii(c: UInt8) -> UInt8:
    if c == 0:
        return UInt8(65)  # A
    if c == 1:
        return UInt8(67)  # C
    if c == 2:
        return UInt8(71)  # G
    return UInt8(84)      # T


def _pack_ref_to_pac(ref_seq: List[UInt8]) -> List[UInt8]:
    var n = len(ref_seq)
    var n_bytes = (n + 3) // 4
    var pac = List[UInt8](length=n_bytes, fill=UInt8(0))
    var i = 0
    while i < n:
        var shift = UInt8((3 - (i & 3)) * 2)
        pac[i >> 2] = pac[i >> 2] | (ref_seq[i] << shift)
        i += 1
    return pac^


def _check_bam_roundtrip(
    label: String,
    ref_seq: List[UInt8],
    q: List[UInt8],
    pos0_in: Int,
    sl_in: Int,
    sr_in: Int,
    ind_in: UInt32,
) raises:
    var pos0 = pos0_in
    var sl = sl_in
    var sr = sr_in
    var ind = ind_in
    var qlen = len(q)
    _assert_true(
        label + "_clamp",
        _clamp_hit_to_contig(len(ref_seq), pos0, sl, sr, qlen, ind),
    )
    var pac = _pack_ref_to_pac(ref_seq)
    var seq = List[UInt8](capacity=qlen)
    var qual = List[UInt8](length=qlen, fill=UInt8(63))
    var i = 0
    while i < qlen:
        seq.append(_code_to_ascii(q[i]))
        i += 1
    var empty = List[Int]()
    var nm = _compute_unconverted_nm_amb(
        Int(pac.unsafe_ptr()), 0, 0, len(ref_seq), pos0, 0, sl, sr, ind,
        Int(seq.unsafe_ptr()), qlen, empty, empty, 0, 0,
    )
    var name_buf = List[UInt8](length=8, fill=UInt8(78))
    var rg_buf = List[UInt8](length=4, fill=UInt8(82))
    var out_buf = List[UInt8](length=1024, fill=UInt8(0))
    var want = _bam_aln_size(7, qlen, 0, 0, sl, sr, ind, nm, 3)
    var got = _pack_bam_aln(
        out_buf.unsafe_ptr(), 0, 1024,
        Int(name_buf.unsafe_ptr()), 7, 0, 0, pos0, 60, sl, sr,
        Int(seq.unsafe_ptr()), qlen, Int(qual.unsafe_ptr()), qlen,
        0, pos0, 0, nm, Int(rg_buf.unsafe_ptr()), 3, ind,
    )
    # Keep backing buffers alive across unsafe_ptr -> Int calls (Mojo ASAP destruction).
    if len(pac) == 0 or len(seq) == 0 or len(qual) == 0 or len(name_buf) == 0 or len(rg_buf) == 0 or len(out_buf) == 0:
        exit(1)
    _assert_eq(label + "_bam_size", got, want)


def main() raises:
    var ref_seq = _make_ref(600)
    var pos = 0
    var sl = 0
    var sr = 0
    var nm = 0
    var ind = UInt32(0)

    # 1. Clean gapless read must NOT spuriously open a gap (cur_score already optimal)
    var q_clean = _slice_copy(ref_seq, 100, 150)
    _assert_false(
        "sw_clean_no_change",
        _fm_banded_sw_host(ref_seq, q_clean, 100, 20, 150, pos, sl, sr, nm, ind),
    )

    # 2. Interior 1 bp, 3 bp, 6 bp insertions
    for d in [1, 3, 6]:
        var q_ins = _make_ins_read(ref_seq, 100, 150, 70, d)
        var ok_i = _fm_banded_sw_host(ref_seq, q_ins, 100, 20, 0, pos, sl, sr, nm, ind)
        _assert_true("sw_ins_ok", ok_i)
        _assert_eq("sw_ins_pos", pos, 100)
        _assert_eq("sw_ins_sl", sl, 0)
        _assert_eq("sw_ins_sr", sr, 0)
        _assert_eq("sw_ins_nm", nm, 0)
        _assert_eq("sw_ins_kind", Int(ind >> 24), 1)
        _assert_eq("sw_ins_len", Int((ind >> 16) & 255), d)
        _check_bam_roundtrip("sw_ins_rt", ref_seq, q_ins, pos, sl, sr, ind)

    # 3. Interior 1 bp, 3 bp, 6 bp deletions
    for d in [1, 3, 6]:
        var q_del = _make_del_read(ref_seq, 100, 150, 65, d)
        var ok_d = _fm_banded_sw_host(ref_seq, q_del, 100, 20, 0, pos, sl, sr, nm, ind)
        _assert_true("sw_del_ok", ok_d)
        _assert_eq("sw_del_pos", pos, 100)
        _assert_eq("sw_del_sl", sl, 0)
        _assert_eq("sw_del_sr", sr, 0)
        _assert_eq("sw_del_nm", nm, 0)
        _assert_eq("sw_del_kind", Int(ind >> 24), 2)
        _assert_eq("sw_del_len", Int((ind >> 16) & 255), d)
        _check_bam_roundtrip("sw_del_rt", ref_seq, q_del, pos, sl, sr, ind)

    # 4. Indel + 25 bp 3' adapter (must recover BOTH 3D AND sr=25!)
    var q_ia = _make_del_read(ref_seq, 100, 150, 60, 3)
    _append_adapter(q_ia, ref_seq, 103, 125)
    var gapless_clip_sc = _fm_align_score(60, 0, 0, 90, UInt32(0))
    _assert_true(
        "sw_indel_plus_adapter_ok",
        _fm_banded_sw_host(ref_seq, q_ia, 100, 20, gapless_clip_sc, pos, sl, sr, nm, ind),
    )
    _assert_eq("sw_ia_pos", pos, 100)
    _assert_eq("sw_ia_sl", sl, 0)
    _assert_eq("sw_ia_sr", sr, 25)
    _assert_eq("sw_ia_nm", nm, 0)
    _assert_eq("sw_ia_kind", Int(ind >> 24), 2)
    _assert_eq("sw_ia_len", Int((ind >> 16) & 255), 3)
    _assert_eq("sw_ia_split", Int(ind & 65535), 60)
    _check_bam_roundtrip("sw_ia_rt", ref_seq, q_ia, pos, sl, sr, ind)

    # 5. Indel + 15 bp 5' soft-clip (must recover BOTH 2I AND sl=15!)
    var q_ci = _make_ins_read(ref_seq, 100, 150, 60, 2)
    _prepend_clip(q_ci, ref_seq, 100, 15)
    var ok_ci = _fm_banded_sw_host(ref_seq, q_ci, 100, 20, 0, pos, sl, sr, nm, ind)
    _assert_true("sw_clip_plus_indel_ok", ok_ci)
    _assert_eq("sw_ci_pos", pos, 115)
    _assert_eq("sw_ci_sl", sl, 15)
    _assert_eq("sw_ci_sr", sr, 0)
    _assert_eq("sw_ci_nm", nm, 0)
    _assert_eq("sw_ci_kind", Int(ind >> 24), 1)
    _assert_eq("sw_ci_len", Int((ind >> 16) & 255), 2)
    _assert_eq("sw_ci_split", Int(ind & 65535), 45)
    _check_bam_roundtrip("sw_ci_rt", ref_seq, q_ci, pos, sl, sr, ind)

    # 6. End-proximal 1 bp deletion at offset 8 (8M1D142M = 143 beats 8S142M = 137)
    var q_end = _make_del_read(ref_seq, 100, 150, 8, 1)
    var sc_8s = _fm_align_score(142, 0, 8, 0, UInt32(0))
    _assert_true(
        "sw_end_prox_del_ok",
        _fm_banded_sw_host(ref_seq, q_end, 100, 20, sc_8s, pos, sl, sr, nm, ind),
    )
    _assert_eq("sw_end_pos", pos, 100)
    _assert_eq("sw_end_sl", sl, 0)
    _assert_eq("sw_end_sr", sr, 0)
    _assert_eq("sw_end_nm", nm, 0)
    _assert_eq("sw_end_kind", Int(ind >> 24), 2)
    _assert_eq("sw_end_len", Int((ind >> 16) & 255), 1)
    _assert_eq("sw_end_split", Int(ind & 65535), 8)
    _check_bam_roundtrip("sw_end_rt", ref_seq, q_end, pos, sl, sr, ind)

    # 7. Two-indel safety rejection (must return False since BAM encodes <=1 indel)
    var q_two = List[UInt8](capacity=150)
    var i = 0
    while i < 40:
        q_two.append(ref_seq[100 + i])
        i += 1
    var r = 142  # 2 bp del #1 at offset 40
    while len(q_two) < 95:
        q_two.append(ref_seq[r])
        r += 1
    r += 2  # 2 bp del #2 at offset 95
    while len(q_two) < 150:
        q_two.append(ref_seq[r])
        r += 1
    _assert_false(
        "sw_two_indels_rejected",
        _fm_banded_sw_host(ref_seq, q_two, 100, 20, 0, pos, sl, sr, nm, ind),
    )

    # 8. Contig boundary clamping near end of contig (no off-reference)
    var q_edge = _make_del_read(ref_seq, 440, 150, 50, 3)
    var ok_edge = _fm_banded_sw_host(ref_seq, q_edge, 440, 20, 0, pos, sl, sr, nm, ind)
    _assert_true("sw_edge_ok", ok_edge)
    _assert_true("sw_edge_bounds", pos >= 0 and pos + 150 + 3 <= len(ref_seq))
    _check_bam_roundtrip("sw_edge_rt", ref_seq, q_edge, pos, sl, sr, ind)

    # --- Top-K joint PE pairing tests ---
    var k1 = -1
    var k2 = -1
    var mq1 = 0
    var mq2 = 0

    # 9. Cross-chr repeat elimination: mate 1 unique on chr0:1000 (+), mate 2 prefers chr5:5000 (150) over chr0:1200 (145)
    var r1 = List[Int]()
    r1.append(0)
    var p1 = List[Int]()
    p1.append(1000)
    var s1 = List[Int]()
    s1.append(150)
    var m1 = List[UInt32]()
    m1.append(_fm_pack_cand_meta(0, 0, 0, 0, True, False))
    var d1 = List[UInt32]()
    d1.append(UInt32(0))
    var r2 = List[Int]()
    r2.append(5)
    r2.append(0)
    var p2 = List[Int]()
    p2.append(5000)
    p2.append(1200)
    var s2 = List[Int]()
    s2.append(150)
    s2.append(145)
    var m2 = List[UInt32]()
    m2.append(_fm_pack_cand_meta(1, 0, 0, 0, False, False))
    m2.append(_fm_pack_cand_meta(1, 0, 0, 1, False, False))
    var d2 = List[UInt32]()
    d2.append(UInt32(0))
    d2.append(UInt32(0))
    _assert_true(
        "topk_cross_chr_fixed",
        _fm_pe_pair_select_host(
            r1, p1, s1, m1, d1, 150, r2, p2, s2, m2, d2, 150,
            0, 1000, False, 0, 0, UInt32(0), 150, 60,
            5, 5000, True, 0, 0, UInt32(0), 150, 15,
            1200, k1, k2, mq1, mq2,
        ),
    )
    _assert_eq("topk_k1", k1, 0)
    _assert_eq("topk_k2", k2, 1)
    _assert_eq("topk_mq1", mq1, 60)

    # 10. Both mates repeat: shared locus (chr2:2000 / chr2:2250) beats cross-chr (chr0:1000 / chr7:9000)
    var rr1 = List[Int]()
    rr1.append(0)
    rr1.append(2)
    var pp1 = List[Int]()
    pp1.append(1000)
    pp1.append(2000)
    var ss1 = List[Int]()
    ss1.append(150)
    ss1.append(145)
    var mm1 = List[UInt32]()
    mm1.append(_fm_pack_cand_meta(0, 0, 0, 0, False, False))
    mm1.append(_fm_pack_cand_meta(0, 0, 0, 1, False, False))
    var dd1 = List[UInt32]()
    dd1.append(UInt32(0))
    dd1.append(UInt32(0))
    var rr2 = List[Int]()
    rr2.append(7)
    rr2.append(2)
    var pp2 = List[Int]()
    pp2.append(9000)
    pp2.append(2250)
    var ss2 = List[Int]()
    ss2.append(150)
    ss2.append(145)
    var mm2 = List[UInt32]()
    mm2.append(_fm_pack_cand_meta(1, 0, 0, 0, False, False))
    mm2.append(_fm_pack_cand_meta(1, 0, 0, 1, False, False))
    var dd2 = List[UInt32]()
    dd2.append(UInt32(0))
    dd2.append(UInt32(0))
    _assert_true(
        "topk_both_repeat_shared",
        _fm_pe_pair_select_host(
            rr1, pp1, ss1, mm1, dd1, 150, rr2, pp2, ss2, mm2, dd2, 150,
            0, 1000, False, 0, 0, UInt32(0), 150, 0,
            7, 9000, True, 0, 0, UInt32(0), 150, 0,
            1200, k1, k2, mq1, mq2,
        ),
    )
    _assert_eq("topk_both_k1", k1, 1)
    _assert_eq("topk_both_k2", k2, 1)

    # 11. Tied proper pairs -> MAPQ = 0
    var tr1 = List[Int]()
    tr1.append(1)
    tr1.append(3)
    var tp1 = List[Int]()
    tp1.append(1000)
    tp1.append(4000)
    var ts1 = List[Int]()
    ts1.append(145)
    ts1.append(145)
    var tm1 = List[UInt32]()
    tm1.append(_fm_pack_cand_meta(0, 0, 0, 1, False, False))
    tm1.append(_fm_pack_cand_meta(0, 0, 0, 1, False, False))
    var td1 = List[UInt32]()
    td1.append(UInt32(0))
    td1.append(UInt32(0))
    var tr2 = List[Int]()
    tr2.append(1)
    tr2.append(3)
    var tp2 = List[Int]()
    tp2.append(1250)
    tp2.append(4250)
    var ts2 = List[Int]()
    ts2.append(145)
    ts2.append(145)
    var tm2 = List[UInt32]()
    tm2.append(_fm_pack_cand_meta(1, 0, 0, 1, False, False))
    tm2.append(_fm_pack_cand_meta(1, 0, 0, 1, False, False))
    var td2 = List[UInt32]()
    td2.append(UInt32(0))
    td2.append(UInt32(0))
    _assert_true(
        "topk_tied_pairs_ok",
        _fm_pe_pair_select_host(
            tr1, tp1, ts1, tm1, td1, 150, tr2, tp2, ts2, tm2, td2, 150,
            1, 1000, False, 0, 0, UInt32(0), 145, 0,
            3, 4250, True, 0, 0, UInt32(0), 145, 0,
            1200, k1, k2, mq1, mq2,
        ),
    )
    _assert_eq("topk_tied_mq1", mq1, 0)
    _assert_eq("topk_tied_mq2", mq2, 0)

    # 12. True structural cross-chr pair preserved when proper pair loses > 35 pts
    var sr1 = List[Int]()
    sr1.append(0)
    var sp1 = List[Int]()
    sp1.append(1000)
    var ss_1 = List[Int]()
    ss_1.append(150)
    var sm1 = List[UInt32]()
    sm1.append(_fm_pack_cand_meta(0, 0, 0, 0, True, False))
    var sd1 = List[UInt32]()
    sd1.append(UInt32(0))
    var sr2 = List[Int]()
    sr2.append(9)
    sr2.append(0)
    var sp2 = List[Int]()
    sp2.append(8000)
    sp2.append(1250)
    var ss_2 = List[Int]()
    ss_2.append(150)
    ss_2.append(110)  # gap of 40 > unpaired_pen 35
    var sm2 = List[UInt32]()
    sm2.append(_fm_pack_cand_meta(1, 0, 0, 0, True, False))
    sm2.append(_fm_pack_cand_meta(1, 0, 0, 8, False, False))
    var sd2 = List[UInt32]()
    sd2.append(UInt32(0))
    sd2.append(UInt32(0))
    _assert_false(
        "topk_preserve_true_sv",
        _fm_pe_pair_select_host(
            sr1, sp1, ss_1, sm1, sd1, 150, sr2, sp2, ss_2, sm2, sd2, 150,
            0, 1000, False, 0, 0, UInt32(0), 150, 60,
            9, 8000, True, 0, 0, UInt32(0), 150, 60,
            1200, k1, k2, mq1, mq2,
        ),
    )

    # 13. Protocol gating: WGBS-only tuning NEVER fires for EM-seq / enzymatic / empty
    _assert_true("proto_wgbs", _is_wgbs_protocol("wgbs"))
    _assert_true("proto_wgbs_linear", _is_wgbs_protocol("wgbs_linear"))
    _assert_true("proto_wgbs_dash", _is_wgbs_protocol("WGBS-Linear"))
    _assert_true("proto_bisulfite", _is_wgbs_protocol("bisulfite"))
    _assert_true("proto_bsseq", _is_wgbs_protocol("bs-seq"))
    _assert_false("proto_empty", _is_wgbs_protocol(""))
    _assert_false("proto_emseq", _is_wgbs_protocol("emseq"))
    _assert_false("proto_em_seq", _is_wgbs_protocol("em-seq"))
    _assert_false("proto_em_under", _is_wgbs_protocol("em_seq"))
    _assert_false("proto_enzymatic", _is_wgbs_protocol("enzymatic"))
    _assert_false("proto_taps", _is_wgbs_protocol("taps"))
    _assert_false("proto_wgs", _is_wgbs_protocol("wgs"))

    # 14. Borderline cross-chr pair (gap=40): preserved in default/EM-seq (pen=35), rescued in WGBS (pen=52)
    _assert_false(
        "topk_emseq_preserves_gap40",
        _fm_pe_pair_select_host(
            sr1, sp1, ss_1, sm1, sd1, 150, sr2, sp2, ss_2, sm2, sd2, 150,
            0, 1000, False, 0, 0, UInt32(0), 150, 60,
            9, 8000, True, 0, 0, UInt32(0), 150, 60,
            1200, k1, k2, mq1, mq2, 0,
        ),
    )
    _assert_true(
        "topk_wgbs_rescues_gap40",
        _fm_pe_pair_select_host(
            sr1, sp1, ss_1, sm1, sd1, 150, sr2, sp2, ss_2, sm2, sd2, 150,
            0, 1000, False, 0, 0, UInt32(0), 150, 60,
            9, 8000, True, 0, 0, UInt32(0), 150, 60,
            1200, k1, k2, mq1, mq2, 1,
        ),
    )
    _assert_eq("topk_wgbs_k1", k1, 0)
    _assert_eq("topk_wgbs_k2", k2, 1)

    print("OK linear_sw_and_topk")
