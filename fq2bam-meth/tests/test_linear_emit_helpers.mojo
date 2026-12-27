"""Unit tests for .amb overlap pre-check, unconverted NM fast path, and exact BAM record sizing."""

from linear_gpu_fm import (
    _amb_first_overlap_idx,
    _bam_aln_size,
    _compute_unconverted_nm_amb,
    _pack_bam_aln,
)
from std.sys import exit


def _assert_eq(label: String, got: Int, want: Int):
    if got != want:
        print("FAIL", label, "got=", got, "want=", want)
        exit(1)


def _pack_size_check(
    label: String,
    name_len: Int,
    qlen: Int,
    flag: Int,
    tid: Int,
    sl: Int,
    sr: Int,
    indel_spec: UInt32,
    nm: Int,
    rg_n: Int,
) raises:
    var name_buf = List[UInt8](length=name_len + 1, fill=UInt8(65))
    var seq_buf = List[UInt8](length=qlen + 1, fill=UInt8(65))
    var qual_buf = List[UInt8](length=qlen + 1, fill=UInt8(63))
    var rg_buf = List[UInt8](length=rg_n + 1, fill=UInt8(82))
    var out_cap = 1024
    var out_buf = List[UInt8](length=out_cap, fill=UInt8(0))
    var want = _bam_aln_size(name_len, qlen, flag, tid, sl, sr, indel_spec, nm, rg_n)
    var got = _pack_bam_aln(
        out_buf.unsafe_ptr(),
        0,
        out_cap,
        Int(name_buf.unsafe_ptr()),
        name_len,
        flag,
        tid,
        10,
        60,
        sl,
        sr,
        Int(seq_buf.unsafe_ptr()),
        qlen,
        Int(qual_buf.unsafe_ptr()),
        qlen,
        tid,
        10,
        0,
        nm,
        Int(rg_buf.unsafe_ptr()),
        rg_n,
        indel_spec,
    )
    if len(name_buf) == 0 or len(seq_buf) == 0 or len(qual_buf) == 0 or len(rg_buf) == 0 or len(out_buf) == 0:
        exit(1)
    _assert_eq(label, got, want)


def main() raises:
    # --- 1. _amb_first_overlap_idx edge cases ---
    var amb_off = List[Int]()
    var amb_len = List[Int]()
    amb_off.append(10)
    amb_len.append(5)   # [10, 15)
    amb_off.append(30)
    amb_len.append(10)  # [30, 40)
    amb_off.append(80)
    amb_len.append(20)  # [80, 100)

    _assert_eq("amb_empty_range", _amb_first_overlap_idx(0, 10, amb_off, amb_len, 1, 1), -1)
    _assert_eq("amb_before_all", _amb_first_overlap_idx(0, 10, amb_off, amb_len, 0, 3), -1)
    _assert_eq("amb_between_1_2", _amb_first_overlap_idx(15, 30, amb_off, amb_len, 0, 3), -1)
    _assert_eq("amb_after_all", _amb_first_overlap_idx(100, 150, amb_off, amb_len, 0, 3), -1)
    _assert_eq("amb_touch_left_0", _amb_first_overlap_idx(5, 11, amb_off, amb_len, 0, 3), 0)
    _assert_eq("amb_inside_0", _amb_first_overlap_idx(12, 14, amb_off, amb_len, 0, 3), 0)
    _assert_eq("amb_tail_0", _amb_first_overlap_idx(14, 25, amb_off, amb_len, 0, 3), 0)
    _assert_eq("amb_hit_1_mid", _amb_first_overlap_idx(20, 35, amb_off, amb_len, 0, 3), 1)
    _assert_eq("amb_hit_2_end", _amb_first_overlap_idx(95, 120, amb_off, amb_len, 0, 3), 2)
    _assert_eq("amb_subrange_skip", _amb_first_overlap_idx(12, 14, amb_off, amb_len, 1, 3), -1)

    # --- 2. _compute_unconverted_nm_amb fast path vs overlap path ---
    var pac = List[UInt8](length=8, fill=UInt8(0))
    var seq = List[UInt8](length=12, fill=UInt8(65))
    var empty_off = List[Int]()
    var empty_len = List[Int]()
    # Fast path (no .amb): 10 A's vs 10 A's -> NM = 0
    _assert_eq(
        "nm_fast_zero",
        _compute_unconverted_nm_amb(
            Int(pac.unsafe_ptr()), 0, 0, 10, 0, 0, 0, 0, UInt32(0), Int(seq.unsafe_ptr()), 10,
            empty_off, empty_len, 0, 0,
        ),
        0,
    )
    # One mismatch in read
    seq[3] = UInt8(67)  # 'C'
    _assert_eq(
        "nm_fast_one_mm",
        _compute_unconverted_nm_amb(
            Int(pac.unsafe_ptr()), 0, 0, 10, 0, 0, 0, 0, UInt32(0), Int(seq.unsafe_ptr()), 10,
            empty_off, empty_len, 0, 0,
        ),
        1,
    )
    # Overlap path with .amb hole [2, 5): bases 2,3,4 are N (all mismatch 'A'/'C') -> NM = 3
    var h_off = List[Int]()
    var h_len = List[Int]()
    h_off.append(2)
    h_len.append(3)
    _assert_eq(
        "nm_amb_hole",
        _compute_unconverted_nm_amb(
            Int(pac.unsafe_ptr()), 0, 0, 10, 0, 0, 0, 0, UInt32(0), Int(seq.unsafe_ptr()), 10,
            h_off, h_len, 0, 1,
        ),
        3,
    )
    # Read with insertion of 2 bp at split=3 (kind=1, d=2, split=3) over no .amb hole
    seq[3] = UInt8(65)
    var ins_spec = UInt32((1 << 24) | (2 << 16) | 3)
    _assert_eq(
        "nm_fast_ins",
        _compute_unconverted_nm_amb(
            Int(pac.unsafe_ptr()), 0, 0, 10, 0, 0, 0, 0, ins_spec, Int(seq.unsafe_ptr()), 10,
            empty_off, empty_len, 0, 0,
        ),
        2,
    )
    # Read with deletion of 2 bp at split=3 (kind=2, d=2, split=3) over no .amb hole
    var del_spec = UInt32((2 << 24) | (2 << 16) | 3)
    _assert_eq(
        "nm_fast_del",
        _compute_unconverted_nm_amb(
            Int(pac.unsafe_ptr()), 0, 0, 12, 0, 0, 0, 0, del_spec, Int(seq.unsafe_ptr()), 10,
            empty_off, empty_len, 0, 0,
        ),
        2,
    )
    # Keep backing buffers alive across unsafe_ptr -> Int calls (Mojo ASAP destruction).
    if len(pac) == 0 or len(seq) == 0:
        exit(1)

    # --- 3. _bam_aln_size == actual _pack_bam_aln bytes ---
    _pack_size_check("size_unmapped", 8, 50, 4, -1, 0, 0, UInt32(0), 0, 3)
    _pack_size_check("size_mapped_gapless", 10, 150, 0, 0, 0, 0, UInt32(0), 2, 4)
    _pack_size_check("size_mapped_clipped", 9, 151, 16, 0, 12, 7, UInt32(0), 3, 2)
    _pack_size_check("size_mapped_ins", 7, 100, 0, 0, 0, 0, UInt32((1 << 24) | (3 << 16) | 40), 5, 5)
    _pack_size_check("size_mapped_del", 7, 100, 0, 0, 5, 4, UInt32((2 << 24) | (2 << 16) | 30), 4, 5)
    _pack_size_check("size_mapped_big_nm", 6, 300, 0, 0, 0, 0, UInt32(0), 260, 3)
    print("OK linear_emit_helpers")
