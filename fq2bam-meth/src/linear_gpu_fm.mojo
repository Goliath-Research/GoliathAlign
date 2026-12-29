# FM / BWA-MEM-style GPU engine (opt-in). METHYLGRAPHER_LINEAR_ENGINE=fm
#
# Uses Clara's bwameth BWA 0.7 FM-index (.bwt/.sa/.pac/.ann), not the dense-v1
# k-mer posting pack. Seed via FM backward search (min_seed_len=19), SA resolve,
# gapless/softclip extend on the forward pac (f*/r* contigs). Default remains
# parity until Clara gates pass.

from max.algorithm import parallelize
from std.collections import Dict, List, Set
from std.memory import Pointer, unsafe_memcpy
from std.python import Python, PythonObject
from std.sys import has_accelerator
from std.time import perf_counter as _tick

from align_errors import AlignIoError, FastqFormatError
from gpu_device import select_device
from gpu_kernels import (
    _device_api,
    is_gpu_backend_label,
    kernel_target_label,
    probe_device_context,
)
from linear_bam_merge import merge_sorted_bam_runs
from linear_bgzf import MojoBamWriter
from linear_extend import (
    fm_is_proper_fr_pair,
    hit_to_sam_line,
    pair_hits,
    LinearHit,
)
from linear_fm_index import FmIndex, fm_prefix_from_ref
from linear_fastq import (
    FastqArena,
    FastqPairStream,
    fq_close,
    fq_export_ptrs,
    fq_open,
    fq_pack_bases,
    fq_read_batch,
    fq_reserve,
)
from linear_gpu_sort import gpu_sort_markdup
from linear_gpu_locate import (
    FastqRec,
    _canonical_contig,
    _env_int,
    _env_str,
    _require_hbm,
)
from utility import open_text_write, reverse_complement


def _write_sam_header_fm(fh: PythonObject, index: FmIndex) raises:
    fh.write("@HD\tVN:1.6\tSO:unsorted\n")
    var seen = Set[String]()
    var ci = 0
    while ci < index.contig_count():
        var canon = _canonical_contig(index.contig_name(ci))
        if canon not in seen:
            seen.add(canon)
            fh.write(
                "@SQ\tSN:"
                + canon
                + "\tLN:"
                + String(index.contig_length(ci))
                + "\n"
            )
        ci += 1
    var rg = _env_str("METHYLGRAPHER_RG_ID", "mojo1")
    var sm = _env_str("METHYLGRAPHER_RG_SM", "sample")
    var lb = _env_str("METHYLGRAPHER_RG_LB", "lib1")
    var pl = _env_str("METHYLGRAPHER_RG_PL", "ILLUMINA")
    fh.write(
        "@RG\tID:"
        + rg
        + "\tSM:"
        + sm
        + "\tLB:"
        + lb
        + "\tPL:"
        + pl
        + "\tPU:"
        + rg
        + "\n"
    )
    fh.write("@PG\tID:MojoFq2bamMeth\tPN:MojoFq2bamMeth\tVN:0.1.0-mojo-fm\n")
    try:
        fh.flush()
    except e:
        raise AlignIoError("flush_sam_header", "", String(e)).to_error()


def _sam_with_rg_fm(h: LinearHit) raises -> String:
    return hit_to_sam_line(h) + "\tRG:Z:" + _env_str("METHYLGRAPHER_RG_ID", "mojo1")


def _path_is_bam(path: String) -> Bool:
    var n = path.byte_length()
    if n < 4:
        return False
    return String(path[byte = n - 4 : n]).lower() == ".bam"


def _open_bam_writer(
    index: FmIndex, path: String
) raises -> PythonObject:
    """Canonical @SQ list + rid→tid map packed into the writer via sq order."""
    var bam_mod = Python.import_module("bam_emit")
    var sq_names = Python.list()
    var sq_lens = Python.list()
    var seen = Set[String]()
    var ci = 0
    while ci < index.contig_count():
        var canon = _canonical_contig(index.contig_name(ci))
        if canon not in seen:
            seen.add(canon)
            sq_names.append(canon)
            sq_lens.append(index.contig_length(ci))
        ci += 1
    var rg = _env_str("METHYLGRAPHER_RG_ID", "mojo1")
    var sm = _env_str("METHYLGRAPHER_RG_SM", "sample")
    var lb = _env_str("METHYLGRAPHER_RG_LB", "lib1")
    var pl = _env_str("METHYLGRAPHER_RG_PL", "ILLUMINA")
    var level = _env_int("METHYLGRAPHER_BAM_LEVEL", 1)
    return bam_mod.BamWriter(
        path,
        sq_names,
        sq_lens,
        rg,
        sm,
        lb,
        pl,
        "0.1.0-mojo-fm",
        level,
        "coordinate",
    )


def _open_fq_reader(
    fq1: String, fq2: String, bs_r1: String, bs_r2: String
) raises -> PythonObject:
    var mod = Python.import_module("fastq_batch")
    return mod.FastqPairReader(fq1, fq2, bs_r1, bs_r2)


def _py_batch_to_recs(
    b: PythonObject,
    paired: Bool,
    mut batch1: List[FastqRec],
    mut batch2: List[FastqRec],
) raises -> Int:
    batch1 = List[FastqRec]()
    batch2 = List[FastqRec]()
    var n1 = Int(py=b.n1)
    var i = 0
    while i < n1:
        batch1.append(
            FastqRec(
                String(b.names1[i]),
                String(b.seq1[i].decode()),
                String(b.qual1[i].decode()),
                String(b.orig1[i].decode()),
            )
        )
        if paired:
            batch2.append(
                FastqRec(
                    String(b.names2[i]),
                    String(b.seq2[i].decode()),
                    String(b.qual2[i].decode()),
                    String(b.orig2[i].decode()),
                )
            )
        i += 1
    return n1


def _open_mojo_bam_writer(
    index: FmIndex, path: String, bam_threads: Int = 0, bam_level: Int = -1
) raises -> MojoBamWriter:
    """Canonical @SQ list -> pure-Mojo parallel BGZF BAM writer."""
    var sq_names = List[String]()
    var sq_lens = List[Int]()
    var seen = Set[String]()
    var ci = 0
    while ci < index.contig_count():
        var canon = _canonical_contig(index.contig_name(ci))
        if canon not in seen:
            seen.add(canon)
            sq_names.append(canon)
            sq_lens.append(index.contig_length(ci))
        ci += 1
    var rg = _env_str("METHYLGRAPHER_RG_ID", "mojo1")
    var sm = _env_str("METHYLGRAPHER_RG_SM", "sample")
    var lb = _env_str("METHYLGRAPHER_RG_LB", "lib1")
    var pl = _env_str("METHYLGRAPHER_RG_PL", "ILLUMINA")
    var level = bam_level if bam_level >= 0 else _env_int("METHYLGRAPHER_BAM_LEVEL", 1)
    return MojoBamWriter(
        path,
        sq_names,
        sq_lens,
        rg,
        sm,
        lb,
        pl,
        "0.1.0-mojo-fm",
        level,
        "coordinate",
        bam_threads,
    )


def _open_bam_arena() raises -> PythonObject:
    var bam_mod = Python.import_module("bam_emit")
    return bam_mod.BamArena()


def _open_bam_run_store() raises -> PythonObject:
    var bam_mod = Python.import_module("bam_emit")
    return bam_mod.BamRunStore()


def _gather_perm_to_writer(
    writer: PythonObject,
    n: Int,
    bam_arena: PythonObject,
    perm_addr: Int,
    rec_addr: Int,
    len_addr: Int,
    dup_addr: Int,
    bam_blob_addr: Int,
    bam_cap: Int,
    apply_dup: Bool,
) raises:
    var h_perm = _u32_at(perm_addr)
    var h_rec = _u64_at(rec_addr)
    var h_len = _u32_at(len_addr)
    var h_dup = _u32_at(dup_addr)
    var n_chunks = Int(py=bam_arena.n_chunks())
    var chunk_addrs = List[Int]()
    var cii = 0
    while cii < n_chunks:
        chunk_addrs.append(Int(py=bam_arena.chunk_addr(cii)))
        cii += 1
    var bp_out = _u8_at(bam_blob_addr)
    var win_cap = 65536
    var win_src = List[Int](capacity=win_cap)
    var win_dst = List[Int](capacity=win_cap)
    var win_len = List[Int](capacity=win_cap)
    var win_dup = List[UInt8](capacity=win_cap)
    var gi = 0
    while gi < n:
        win_src.clear()
        win_dst.clear()
        win_len.clear()
        win_dup.clear()
        var gout = 0
        while gi < n and len(win_src) < win_cap:
            var orig = Int(h_perm[unsafe_offset=gi])
            var rlen = Int(h_len[unsafe_offset=orig])
            if rlen > bam_cap:
                raise Error("BAM record larger than batch buffer")
            if gout + rlen > bam_cap and len(win_src) > 0:
                break
            var packed = h_rec[unsafe_offset=orig]
            var cid = Int(packed >> 32)
            var loc = Int(packed & 4294967295)
            win_src.append(chunk_addrs[cid] + loc)
            win_dst.append(gout)
            win_len.append(rlen)
            win_dup.append(
                UInt8(1)
                if (apply_dup and Int(h_dup[unsafe_offset=orig]) != 0)
                else UInt8(0)
            )
            gout += rlen
            gi += 1
        var wn = len(win_src)
        if wn > 0:
            def copy_rec(k: Int) {
                ref win_src,
                ref win_dst,
                ref win_len,
                ref win_dup,
                bam_blob_addr,
                bp_out,
            }:
                var src = Pointer[UInt8, MutAnyOrigin](
                    unsafe_from_address=win_src[k]
                )
                var dst = Pointer[UInt8, MutAnyOrigin](
                    unsafe_from_address=bam_blob_addr + win_dst[k]
                )
                unsafe_memcpy(dest=dst, src=src, count=win_len[k])
                if win_dup[k] != 0:
                    _or_dup_flag(bp_out, win_dst[k])

            if wn >= 128:
                parallelize(copy_rec, wn)
            else:
                for k in range(wn):
                    copy_rec(k)
            writer.write_raw(bam_blob_addr, gout)


def _gather_perm_to_mojo_writer(
    mut writer: MojoBamWriter,
    n: Int,
    bam_arena: PythonObject,
    perm_addr: Int,
    rec_addr: Int,
    len_addr: Int,
    dup_addr: Int,
    bam_blob_addr: Int,
    bam_cap: Int,
    apply_dup: Bool,
) raises:
    var h_perm = _u32_at(perm_addr)
    var h_rec = _u64_at(rec_addr)
    var h_len = _u32_at(len_addr)
    var h_dup = _u32_at(dup_addr)
    var n_chunks = Int(py=bam_arena.n_chunks())
    var chunk_addrs = List[Int]()
    var cii = 0
    while cii < n_chunks:
        chunk_addrs.append(Int(py=bam_arena.chunk_addr(cii)))
        cii += 1
    var bp_out = _u8_at(bam_blob_addr)
    var win_cap = 65536
    var win_src = List[Int](capacity=win_cap)
    var win_dst = List[Int](capacity=win_cap)
    var win_len = List[Int](capacity=win_cap)
    var win_dup = List[UInt8](capacity=win_cap)
    var gi = 0
    while gi < n:
        win_src.clear()
        win_dst.clear()
        win_len.clear()
        win_dup.clear()
        var gout = 0
        while gi < n and len(win_src) < win_cap:
            var orig = Int(h_perm[unsafe_offset=gi])
            var rlen = Int(h_len[unsafe_offset=orig])
            if rlen > bam_cap:
                raise Error("BAM record larger than batch buffer")
            if gout + rlen > bam_cap and len(win_src) > 0:
                break
            var packed = h_rec[unsafe_offset=orig]
            var cid = Int(packed >> 32)
            var loc = Int(packed & 4294967295)
            win_src.append(chunk_addrs[cid] + loc)
            win_dst.append(gout)
            win_len.append(rlen)
            win_dup.append(
                UInt8(1)
                if (apply_dup and Int(h_dup[unsafe_offset=orig]) != 0)
                else UInt8(0)
            )
            gout += rlen
            gi += 1
        var wn = len(win_src)
        if wn > 0:
            def copy_rec_m(k: Int) {
                ref win_src,
                ref win_dst,
                ref win_len,
                ref win_dup,
                bam_blob_addr,
                bp_out,
            }:
                var src = Pointer[UInt8, MutAnyOrigin](
                    unsafe_from_address=win_src[k]
                )
                var dst = Pointer[UInt8, MutAnyOrigin](
                    unsafe_from_address=bam_blob_addr + win_dst[k]
                )
                unsafe_memcpy(dest=dst, src=src, count=win_len[k])
                if win_dup[k] != 0:
                    _or_dup_flag(bp_out, win_dst[k])

            if wn >= 128:
                parallelize(copy_rec_m, wn)
            else:
                for k in range(wn):
                    copy_rec_m(k)
            writer.write_raw(bam_blob_addr, gout)


def _flush_sorted_bam_run(
    api: String,
    n_tile: Int,
    do_markdup: Bool,
    bam_arena: PythonObject,
    run_store: PythonObject,
    coord_addr: Int,
    dhi_addr: Int,
    dlo_addr: Int,
    score_addr: Int,
    pair_addr: Int,
    dup_addr: Int,
    perm_addr: Int,
    dupperm_addr: Int,
    rec_addr: Int,
    len_addr: Int,
    bam_blob_addr: Int,
    bam_cap: Int,
) raises:
    if n_tile <= 0:
        return
    _ = gpu_sort_markdup(
        api,
        n_tile,
        coord_addr,
        dhi_addr,
        dlo_addr,
        score_addr,
        pair_addr,
        dup_addr,
        perm_addr,
        do_markdup,
        dupperm_addr,
    )
    var bam_mod = Python.import_module("bam_emit")
    bam_mod.order_run_perms(
        n_tile,
        coord_addr,
        dhi_addr,
        dlo_addr,
        perm_addr,
        dupperm_addr,
    )
    _ = run_store.write_sorted_from_arena(
        n_tile,
        bam_arena,
        rec_addr,
        len_addr,
        perm_addr,
    )
    _ = run_store.write_keys(
        n_tile,
        coord_addr,
        dhi_addr,
        dlo_addr,
        score_addr,
        pair_addr,
        len_addr,
        perm_addr,
        dupperm_addr,
    )
    bam_arena.clear()
    print("MojoLinear GPU-fm flushed sorted BAM run records=", n_tile)


def _maybe_flush_tile(
    use_runs: Bool,
    paired: Bool,
    n1: Int,
    mut n_reads: Int,
    mut n_total: Int,
    mut tile_chunks: Int,
    meta_cap: Int,
    api: String,
    do_markdup: Bool,
    bam_arena: PythonObject,
    run_store: PythonObject,
    coord_addr: Int,
    dhi_addr: Int,
    dlo_addr: Int,
    score_addr: Int,
    pair_addr: Int,
    dup_addr: Int,
    perm_addr: Int,
    dupperm_addr: Int,
    rec_addr: Int,
    len_addr: Int,
    bam_blob_addr: Int,
    bam_cap: Int,
) raises:
    if not use_runs or n1 <= 0:
        return
    var need = n1
    if paired:
        need = n1 * 2
    if n_reads + need <= meta_cap:
        return
    _flush_sorted_bam_run(
        api,
        n_reads,
        do_markdup,
        bam_arena,
        run_store,
        coord_addr,
        dhi_addr,
        dlo_addr,
        score_addr,
        pair_addr,
        dup_addr,
        perm_addr,
        dupperm_addr,
        rec_addr,
        len_addr,
        bam_blob_addr,
        bam_cap,
    )
    n_total += n_reads
    n_reads = 0
    tile_chunks = 0


def _u8_at(addr: Int) -> Pointer[UInt8, MutAnyOrigin]:
    return Pointer[UInt8, MutAnyOrigin](unsafe_from_address=addr)


def _i32_at(addr: Int) -> Pointer[Int32, MutAnyOrigin]:
    return Pointer[Int32, MutAnyOrigin](unsafe_from_address=addr)


def _u32_at(addr: Int) -> Pointer[UInt32, MutAnyOrigin]:
    return Pointer[UInt32, MutAnyOrigin](unsafe_from_address=addr)


def _u64_at(addr: Int) -> Pointer[UInt64, MutAnyOrigin]:
    return Pointer[UInt64, MutAnyOrigin](unsafe_from_address=addr)


def _copy_bytes(dst: Int, src: Int, nbytes: Int):
    if nbytes <= 0:
        return
    unsafe_memcpy(dest=_u8_at(dst), src=_u8_at(src), count=nbytes)


def _indel_pack(kind: Int, d: Int, split: Int) -> UInt32:
    if kind <= 0 or d <= 0 or split <= 0:
        return UInt32(0)
    return (UInt32(kind & 255) << 24) | (UInt32(d & 255) << 16) | UInt32(split & 65535)


def _indel_ref_span(qlen: Int, sl: Int, sr: Int, indel_spec: UInt32 = 0) -> Int:
    if qlen <= 0:
        return 0
    var slv = sl
    var srv = sr
    if slv < 0:
        slv = 0
    if srv < 0:
        srv = 0
    if slv + srv >= qlen:
        slv = 0
        srv = 0
    var mid = qlen - slv - srv
    if indel_spec != 0:
        var kind = Int(indel_spec >> 24)
        var d = Int((indel_spec >> 16) & 255)
        var split = Int(indel_spec & 65535)
        if kind == 1 and d >= 1 and split >= 1 and split + d < mid:
            return mid - d
        if kind == 2 and d >= 1 and split >= 1 and split < mid:
            return mid + d
    return mid


def _unclipped5(
    flag: Int,
    pos0: Int,
    sl: Int,
    sr: Int,
    qlen: Int,
    indel_spec: UInt32 = 0,
) -> Int:
    if (flag & 4) != 0 or qlen <= 0:
        return 0
    var slv = sl
    var srv = sr
    if slv < 0:
        slv = 0
    if srv < 0:
        srv = 0
    if slv + srv >= qlen:
        slv = 0
        srv = 0
    if (flag & 16) != 0:
        # 5' on reverse is the right end on reference (+ trailing soft clip).
        var rspan = _indel_ref_span(qlen, slv, srv, indel_spec)
        return pos0 + rspan + srv - 1
    return pos0 - slv


def _picard_base_qual_score(qual_addr: Int, qual_len: Int) -> Int:
    """Picard MarkDuplicates score: sum of Phred base qualities >= 15 (ASCII >= 48)."""
    if qual_addr == 0 or qual_len <= 0:
        return 0
    var qp = _u8_at(qual_addr)
    var s = 0
    var i = 0
    while i < qual_len:
        var b = Int(qp[unsafe_offset=i])
        if b >= 48:
            s += b - 33
        i += 1
    return s


def _fm_local_clip_scores_from_matches(
    matches: List[UInt8],
    mut out_sl: Int,
    mut out_sr: Int,
    mut out_nm: Int,
    mut out_score: Int,
) -> Bool:
    """1D Kadane gapless local alignment (+1 match, -4 mismatch, T=30, alen>=30).

    Host-testable mirror of the GPU ``_fm_local_clip_1d_gpu`` helper.
    """
    var n = len(matches)
    out_sl = 0
    out_sr = 0
    out_nm = n
    out_score = 0
    if n < 30:
        return False
    var cur_sc = 0
    var cur_l = 0
    var best_sc = 0
    var best_l = 0
    var best_r = 0
    var i = 0
    while i < n:
        var step = 1 if matches[i] != 0 else -4
        if cur_sc <= 0:
            cur_sc = step
            cur_l = i
        else:
            cur_sc += step
        if cur_sc > best_sc:
            best_sc = cur_sc
            best_l = cur_l
            best_r = i + 1
        i += 1
    var alen = best_r - best_l
    if best_sc < 30 or alen < 30:
        out_score = best_sc
        return False
    var nm_in = 0
    var k = best_l
    while k < best_r:
        if matches[k] == 0:
            nm_in += 1
        k += 1
    out_sl = best_l
    out_sr = n - best_r
    out_nm = nm_in
    out_score = best_sc
    return True


def _fm_head_tail_indel_trigger(
    matches: List[UInt8],
    budget: Int,
    mut out_head_mm: Int,
    mut out_tail_mm: Int,
) -> Bool:
    """Host-testable mirror of GPU head/tail 30 bp indel trigger.

    Catches indels at ANY interior offset (including middle 50..100 of a 150 bp read),
    while skipping pure garbage where both the first 30 bp and last 30 bp fail.
    """
    var n = len(matches)
    var head_end = 30 if n > 30 else n
    var tail_start = n - 30 if n > 30 else 0
    var head_mm = 0
    var tail_mm = 0
    var nm_all = 0
    var j = 0
    while j < n:
        if matches[j] == 0:
            nm_all += 1
            if j < head_end:
                head_mm += 1
            if j >= tail_start:
                tail_mm += 1
            if j >= head_end and head_mm > 4 and nm_all > budget and j < tail_start:
                j = tail_start
                continue
        j += 1
    out_head_mm = head_mm
    out_tail_mm = tail_mm
    return nm_all >= 3 and (head_mm <= 4 or tail_mm <= 4)


def _fm_pack_cand_meta(
    is_rev: Int,
    sl: Int,
    sr: Int,
    nm: Int,
    unique: Bool,
    truncated: Bool,
) -> UInt32:
    var slc = sl
    if slc < 0:
        slc = 0
    elif slc > 1023:
        slc = 1023
    var src = sr
    if src < 0:
        src = 0
    elif src > 1023:
        src = 1023
    var nmc = nm
    if nmc < 0:
        nmc = 0
    elif nmc > 255:
        nmc = 255
    var u = UInt32(1) if is_rev != 0 else UInt32(0)
    u |= UInt32(slc) << 1
    u |= UInt32(src) << 11
    u |= UInt32(nmc) << 21
    if unique:
        u |= UInt32(1) << 29
    if truncated:
        u |= UInt32(1) << 30
    return u


def _fm_cand_rev(meta: UInt32) -> Int:
    return Int(meta & 1)


def _fm_cand_sl(meta: UInt32) -> Int:
    return Int((meta >> 1) & 1023)


def _fm_cand_sr(meta: UInt32) -> Int:
    return Int((meta >> 11) & 1023)


def _fm_cand_nm(meta: UInt32) -> Int:
    return Int((meta >> 21) & 255)


def _fm_cand_unique(meta: UInt32) -> Bool:
    return ((meta >> 29) & 1) != 0


def _fm_cand_truncated(meta: UInt32) -> Bool:
    return ((meta >> 30) & 1) != 0


def _fm_pe_proper_fr_host(
    rid1: Int,
    pos1: Int,
    rev1: Bool,
    sl1: Int,
    sr1: Int,
    ind1: UInt32,
    qlen1: Int,
    rid2: Int,
    pos2: Int,
    rev2: Bool,
    sl2: Int,
    sr2: Int,
    ind2: UInt32,
    qlen2: Int,
    max_insert: Int,
    mut out_isz: Int,
) -> Bool:
    out_isz = 0
    if rid1 < 0 or rid2 < 0 or rid1 != rid2 or rev1 == rev2:
        return False
    var pf: Int
    var slf: Int
    var spanf: Int
    var pr: Int
    var srr: Int
    var spanr: Int
    if not rev1:
        pf = pos1
        slf = sl1 if sl1 > 0 else 0
        spanf = _indel_ref_span(qlen1, sl1, sr1, ind1)
        pr = pos2
        srr = sr2 if sr2 > 0 else 0
        spanr = _indel_ref_span(qlen2, sl2, sr2, ind2)
    else:
        pf = pos2
        slf = sl2 if sl2 > 0 else 0
        spanf = _indel_ref_span(qlen2, sl2, sr2, ind2)
        pr = pos1
        srr = sr1 if sr1 > 0 else 0
        spanr = _indel_ref_span(qlen1, sl1, sr1, ind1)
    var endf = pf + spanf
    var endr = pr + spanr
    var orient_ok = False
    if pf <= pr:
        orient_ok = True
    elif (
        pf > pr
        and pf < endr
        and pf - slf <= pr + 10
        and endf <= endr + srr + 10
    ):
        orient_ok = True
    if not orient_ok:
        return False
    var left = pf if pf <= pr else pr
    var right = endf if endf >= endr else endr
    var isz = right - left
    out_isz = isz
    return isz >= 0 and isz <= max_insert


def _is_wgbs_protocol(proto: String) -> Bool:
    """Return True only for bisulfite WGBS protocols (never EM-seq / enzymatic / generic)."""
    var p = proto.strip().lower()
    return (
        p == "wgbs"
        or p == "wgbs_linear"
        or p == "wgbs-linear"
        or p == "bisulfite"
        or p == "bs-seq"
        or p == "bsseq"
    )


def _fm_pe_pair_select_host(
    rid1: List[Int],
    pos1: List[Int],
    sc1: List[Int],
    meta1: List[UInt32],
    ind1: List[UInt32],
    qlen1: Int,
    rid2: List[Int],
    pos2: List[Int],
    sc2: List[Int],
    meta2: List[UInt32],
    ind2: List[UInt32],
    qlen2: Int,
    cur_rid1: Int,
    cur_pos1: Int,
    cur_rev1: Bool,
    cur_sl1: Int,
    cur_sr1: Int,
    cur_ind1: UInt32,
    cur_sc1: Int,
    cur_mq1: Int,
    cur_rid2: Int,
    cur_pos2: Int,
    cur_rev2: Bool,
    cur_sl2: Int,
    cur_sr2: Int,
    cur_ind2: UInt32,
    cur_sc2: Int,
    cur_mq2: Int,
    max_insert: Int,
    mut out_k1: Int,
    mut out_k2: Int,
    mut out_mq1: Int,
    mut out_mq2: Int,
    wgbs_mode: Int = 0,
) -> Bool:
    """Host-testable mirror of GPU ``fm_pe_pair_kernel`` Top-K joint selection."""
    out_k1 = -1
    out_k2 = -1
    out_mq1 = cur_mq1
    out_mq2 = cur_mq2
    var n1 = len(rid1)
    var n2 = len(rid2)
    if n1 <= 0 or n2 <= 0:
        return False
    var cur_isz = 0
    var cur_proper = _fm_pe_proper_fr_host(
        cur_rid1, cur_pos1, cur_rev1, cur_sl1, cur_sr1, cur_ind1, qlen1,
        cur_rid2, cur_pos2, cur_rev2, cur_sl2, cur_sr2, cur_ind2, qlen2,
        max_insert, cur_isz,
    )
    var cur_pair_jsc = -999999
    if cur_proper:
        var cur_pen = 0 if cur_isz <= 600 else (cur_isz - 600) // 150
        if cur_pen > 4:
            cur_pen = 4
        cur_pair_jsc = cur_sc1 + cur_sc2 - cur_pen
    var best_k1 = -1
    var best_k2 = -1
    var best_jsc = -999999
    var second_jsc = -999999
    var n_best = 0
    var i = 0
    while i < n1:
        var r1 = rid1[i]
        var p1 = pos1[i]
        var m1 = meta1[i]
        var j = 0
        while j < n2:
            var isz = 0
            if _fm_pe_proper_fr_host(
                r1, p1, _fm_cand_rev(m1) != 0, _fm_cand_sl(m1), _fm_cand_sr(m1), ind1[i], qlen1,
                rid2[j], pos2[j], _fm_cand_rev(meta2[j]) != 0, _fm_cand_sl(meta2[j]), _fm_cand_sr(meta2[j]), ind2[j], qlen2,
                max_insert, isz,
            ):
                var ipen = 0 if isz <= 600 else (isz - 600) // 150
                if ipen > 4:
                    ipen = 4
                var jsc = sc1[i] + sc2[j] - ipen
                var same_best = False
                if best_k1 >= 0:
                    var d1 = p1 - pos1[best_k1]
                    if d1 < 0:
                        d1 = -d1
                    var d2 = pos2[j] - pos2[best_k2]
                    if d2 < 0:
                        d2 = -d2
                    if r1 == rid1[best_k1] and d1 <= 16 and d2 <= 16:
                        same_best = True
                if jsc > best_jsc:
                    if best_k1 >= 0 and (not same_best):
                        second_jsc = best_jsc
                    best_jsc = jsc
                    best_k1 = i
                    best_k2 = j
                    n_best = 1
                elif jsc == best_jsc:
                    if not same_best:
                        n_best += 1
                elif jsc > second_jsc and (not same_best):
                    second_jsc = jsc
            j += 1
        i += 1
    if best_k1 < 0:
        return False
    if cur_proper:
        if best_jsc <= cur_pair_jsc:
            return False
    else:
        var best_se1 = cur_sc1
        var k = 0
        while k < n1:
            if sc1[k] > best_se1:
                best_se1 = sc1[k]
            k += 1
        var best_se2 = cur_sc2
        k = 0
        while k < n2:
            if sc2[k] > best_se2:
                best_se2 = sc2[k]
            k += 1
        var cross_pen = 52 if wgbs_mode != 0 else 35
        var same_pen = 32 if wgbs_mode != 0 else 25
        var unpaired_pen = cross_pen if (cur_rid1 >= 0 and cur_rid2 >= 0 and cur_rid1 != cur_rid2) else same_pen
        if best_jsc < best_se1 + best_se2 - unpaired_pen:
            return False
    var trunc1 = _fm_cand_truncated(meta1[best_k1])
    var trunc2 = _fm_cand_truncated(meta2[best_k2])
    var mq_p: Int
    if n_best > 1 or (second_jsc >= best_jsc and second_jsc > -999999):
        mq_p = 0
    elif second_jsc > -999999:
        mq_p = (best_jsc - second_jsc) * 3
        if mq_p > 60:
            mq_p = 60
    else:
        mq_p = cur_mq1 if cur_mq1 >= cur_mq2 else cur_mq2
        if mq_p < 40:
            mq_p = 40
    if trunc1 and trunc2 and mq_p > 15:
        mq_p = 15
    var alen1 = qlen1 - _fm_cand_sl(meta1[best_k1]) - _fm_cand_sr(meta1[best_k1])
    var alen2 = qlen2 - _fm_cand_sl(meta2[best_k2]) - _fm_cand_sr(meta2[best_k2])
    var mq1_out = mq_p
    var mq2_out = mq_p
    if (alen1 < 80 or sc1[best_k1] < alen1 - 25) and mq1_out > 45:
        mq1_out = 45
    if (alen2 < 80 or sc2[best_k2] < alen2 - 25) and mq2_out > 45:
        mq2_out = 45
    if (not trunc1) and cur_mq1 > mq1_out and n_best == 1 and second_jsc < best_jsc:
        mq1_out = cur_mq1
    if (not trunc2) and cur_mq2 > mq2_out and n_best == 1 and second_jsc < best_jsc:
        mq2_out = cur_mq2
    out_k1 = best_k1
    out_k2 = best_k2
    out_mq1 = mq1_out
    out_mq2 = mq2_out
    return True


comptime FM_SW_W = 12
comptime FM_SW_BW = 25


def _fm_banded_sw_host(
    ref_bases: List[UInt8],
    query_bases: List[UInt8],
    base_local: Int,
    budget: Int,
    cur_score: Int,
    mut out_pos: Int,
    mut out_sl: Int,
    mut out_sr: Int,
    mut out_nm: Int,
    mut out_indel: UInt32,
) -> Bool:
    """Host-testable mirror of GPU banded Gotoh affine-gap local SW with traceback.

    Exact BWA-MEM scoring: match=+1, mismatch=-4, gap_open=6, gap_ext=1, clip_pen=5.
    Rejects multi-indel alignments (``n_indels > 1``) so output stays compatible with
    the single-indel ``UInt32`` BAM representation.
    """
    var qlen = len(query_bases)
    var clen = len(ref_bases)
    if qlen <= 0 or qlen > 256 or clen <= 0:
        return False
    comptime NEG_INF = -1000000
    var h_prev = Array[Int, FM_SW_BW](fill=0)
    var e_prev = Array[Int, FM_SW_BW](fill=NEG_INF)
    var h_cur = Array[Int, FM_SW_BW](fill=0)
    var e_cur = Array[Int, FM_SW_BW](fill=NEG_INF)
    var f_cur = Array[Int, FM_SW_BW](fill=NEG_INF)
    var tb_m = Array[UInt64, 256](fill=UInt64(0))
    var tb_e = Array[UInt32, 256](fill=UInt32(0))
    var tb_f = Array[UInt32, 256](fill=UInt32(0))

    var best_tot = NEG_INF
    var best_i = -1
    var best_col = -1

    var i = 0
    while i < qlen:
        var qc = Int(query_bases[i])
        var m_row = UInt64(0)
        var e_row = UInt32(0)
        var f_row = UInt32(0)
        var end_bonus = 5 if i == qlen - 1 else 0
        var start_bonus = 5 if i == 0 else 0
        var col = 0
        while col < FM_SW_BW:
            var d = col - FM_SW_W
            var j = base_local + i + d
            if j < 0 or j >= clen:
                h_cur[col] = 0
                e_cur[col] = NEG_INF
                f_cur[col] = NEG_INF
                col += 1
                continue
            var rb = Int(ref_bases[j])
            var sub = 1 if (rb <= 3 and qc <= 3 and rb == qc) else -4
            # Vertical E (insertion in query: consumes q[i], not ref j)
            var e_val = NEG_INF
            if i > 0 and col + 1 < FM_SW_BW:
                var e_open = h_prev[col + 1] - 7
                var e_ext = e_prev[col + 1] - 1
                if e_ext > e_open:
                    e_val = e_ext
                    e_row |= UInt32(1) << UInt32(col)
                else:
                    e_val = e_open
            e_cur[col] = e_val
            # Horizontal F (deletion from ref: consumes ref j, not q[i])
            var f_val = NEG_INF
            if col > 0 and j > 0:
                var f_open = h_cur[col - 1] - 7
                var f_ext = f_cur[col - 1] - 1
                if f_ext > f_open:
                    f_val = f_ext
                    f_row |= UInt32(1) << UInt32(col)
                else:
                    f_val = f_open
            f_cur[col] = f_val
            # Match/mismatch / start fresh
            var h_best = 0
            var src = 0
            var h_start = start_bonus + sub
            if h_start > 0:
                h_best = h_start
                src = 0
            if i > 0 and j > 0:
                var h_diag = h_prev[col] + sub
                if h_diag > h_best:
                    h_best = h_diag
                    src = 1
            if e_val > h_best:
                h_best = e_val
                src = 2
            if f_val > h_best:
                h_best = f_val
                src = 3
            h_cur[col] = h_best
            m_row |= UInt64(src) << UInt64(col * 2)
            if h_best > 0:
                var tot = h_best + end_bonus
                if tot > best_tot:
                    best_tot = tot
                    best_i = i
                    best_col = col
            col += 1
        tb_m[i] = m_row
        tb_e[i] = e_row
        tb_f[i] = f_row
        var c2 = 0
        while c2 < FM_SW_BW:
            h_prev[c2] = h_cur[c2]
            e_prev[c2] = e_cur[c2]
            c2 += 1
        i += 1

    if best_i < 0 or (best_tot - 10) <= cur_score or (best_tot - 10) < 30:
        return False

    # Traceback
    var ti = best_i
    var tcol = best_col
    var state = 0  # 0=H, 1=E(I), 2=F(D)
    var cur_op = 0  # 0=none/M, 1=I, 2=D
    var cur_len = 0
    var n_indels = 0
    var ind_kind = 0
    var ind_len = 0
    var ind_q_start = 0
    var subst_nm = 0
    var start_i = best_i
    var start_j = base_local + best_i + (best_col - FM_SW_W)
    var steps = 0
    var max_steps = qlen + FM_SW_BW + 4
    var ok_tb = False
    while steps < max_steps:
        steps += 1
        if ti < 0 or tcol < 0 or tcol >= FM_SW_BW:
            break
        var tj = base_local + ti + (tcol - FM_SW_W)
        if state == 0:
            var code = Int((tb_m[ti] >> UInt64(tcol * 2)) & 3)
            if code == 0 or code == 1:
                if cur_op == 1 or cur_op == 2:
                    n_indels += 1
                    ind_kind = cur_op
                    ind_len = cur_len
                    ind_q_start = ti + 1
                    cur_op = 0
                    cur_len = 0
                if tj < 0 or tj >= clen:
                    break
                var rb_t = Int(ref_bases[tj])
                var qc_t = Int(query_bases[ti])
                if rb_t > 3 or qc_t > 3 or rb_t != qc_t:
                    subst_nm += 1
                start_i = ti
                start_j = tj
                if code == 0 or ti == 0 or tj == 0:
                    ok_tb = True
                    break
                ti -= 1
            elif code == 2:
                state = 1
            else:
                state = 2
        elif state == 1:
            # Insertion in query: consumes q[ti], keeps ref tj constant -> (ti-1, tcol+1)
            if cur_op == 1:
                cur_len += 1
            else:
                if cur_op == 2:
                    n_indels += 1
                    ind_kind = cur_op
                    ind_len = cur_len
                    ind_q_start = ti + 1
                cur_op = 1
                cur_len = 1
            var ext_e = (tb_e[ti] >> UInt32(tcol)) & 1
            ti -= 1
            tcol += 1
            if ext_e == 0:
                state = 0
        else:
            # Deletion from ref: consumes ref tj, keeps q[ti] constant -> (ti, tcol-1)
            if cur_op == 2:
                cur_len += 1
            else:
                if cur_op == 1:
                    n_indels += 1
                    ind_kind = cur_op
                    ind_len = cur_len
                    ind_q_start = ti + 1
                cur_op = 2
                cur_len = 1
            var ext_f = (tb_f[ti] >> UInt32(tcol)) & 1
            tcol -= 1
            if ext_f == 0:
                state = 0

    if not ok_tb:
        return False
    if cur_op == 1 or cur_op == 2:
        n_indels += 1
        ind_kind = cur_op
        ind_len = cur_len
        ind_q_start = start_i
    if n_indels > 1 or start_j < 0 or subst_nm > budget:
        return False
    var new_sl = start_i
    var new_sr = qlen - 1 - best_i
    if new_sl < 0 or new_sr < 0 or new_sl + new_sr >= qlen:
        return False
    var new_alen = qlen - new_sl - new_sr
    if new_alen < 30:
        return False
    var new_indel = UInt32(0)
    if n_indels == 1:
        var split = ind_q_start - new_sl
        if ind_len < 1 or ind_len > 12 or split < 1:
            return False
        if ind_kind == 1 and split + ind_len >= new_alen:
            return False
        if ind_kind == 2 and split >= new_alen:
            return False
        new_indel = _indel_pack(ind_kind, ind_len, split)
    var rspan = _indel_ref_span(qlen, new_sl, new_sr, new_indel)
    if start_j + rspan > clen:
        return False
    var exact_sc = _fm_align_score(new_alen, subst_nm, new_sl, new_sr, new_indel)
    if exact_sc < 30 or exact_sc <= cur_score:
        return False
    out_pos = start_j
    out_sl = new_sl
    out_sr = new_sr
    out_nm = subst_nm
    out_indel = new_indel
    return True


def _fm_align_score(
    alen: Int,
    nm: Int,
    sl: Int,
    sr: Int,
    indel_spec: UInt32 = 0,
) -> Int:
    """BWA-MEM-style alignment score (+1 match, -4 mismatch, -5 clip, -(6+d) gap)."""
    var clip_pen = (5 if sl > 0 else 0) + (5 if sr > 0 else 0)
    if indel_spec != 0:
        var kind = Int(indel_spec >> 24)
        var d = Int((indel_spec >> 16) & 255)
        if kind == 1:
            return (alen - d) - 5 * nm - (6 + d) - clip_pen
        if kind == 2:
            return alen - 5 * nm - (6 + d) - clip_pen
    return alen - 5 * nm - clip_pen


def _fm_shift_indel_split_host(
    m_left: List[UInt8],
    m_right: List[UInt8],
    mut out_split: Int,
    mut out_subst_nm: Int,
) -> Bool:
    """Host-testable mirror of GPU ``_fm_shift_indel_cost`` interior split finder."""
    var n_cmp = len(m_left)
    if len(m_right) < n_cmp:
        n_cmp = len(m_right)
    out_split = 0
    out_subst_nm = n_cmp
    if n_cmp < 4:
        return False
    var tot_r = 0
    var delta = 0
    var min_delta = 999999
    var best_k = -1
    var i = 0
    while i < n_cmp:
        var ml = 0 if m_left[i] != 0 else 1
        var mr = 0 if m_right[i] != 0 else 1
        tot_r += mr
        delta += ml - mr
        var k = i + 1
        if k >= 2 and k <= n_cmp - 2 and delta < min_delta:
            min_delta = delta
            best_k = k
        i += 1
    if best_k < 0:
        return False
    out_split = best_k
    out_subst_nm = tot_r + min_delta
    return True


def _fm_mapq_from_scores(
    best_score: Int,
    second_score: Int,
    n_at_best: Int,
    best_alen: Int,
    from_unique_seed: Bool = True,
) -> Int:
    """Score-margin MAPQ (1 mismatch = 5 score pts -> 15 MAPQ pts)."""
    if n_at_best > 1 or (second_score >= best_score and second_score > -999999):
        return 0
    if second_score <= -999999:
        if from_unique_seed and best_alen >= 100 and best_score >= best_alen - 25:
            return 60
        if from_unique_seed and best_alen >= 60 and best_score * 10 >= best_alen * 7:
            return 45
        if best_alen >= 50 and best_score >= best_alen - 25:
            return 40
        if best_alen >= 35 and best_score * 2 >= best_alen:
            return 30
        return 20
    var sdiff = best_score - second_score
    var raw = sdiff * 3
    if not from_unique_seed and sdiff < 20 and raw > 40:
        raw = 40
    if (best_alen < 100 or best_score < best_alen - 25) and raw > 50:
        raw = 50
    if best_score * 10 < best_alen * 6 and raw > 40:
        raw = 40
    if raw > 60:
        raw = 60
    return raw


def _fm_mapq_from_hits(
    best_nm: Int,
    second_nm: Int,
    n_at_best: Int,
    alen: Int = 150,
    from_unique_seed: Bool = True,
) -> Int:
    if n_at_best > 1 or (second_nm <= best_nm and second_nm < 9999):
        return 0
    if second_nm >= 9999:
        if from_unique_seed and alen >= 100 and best_nm <= 5:
            return 60
        if from_unique_seed and alen >= 60 and best_nm <= 8 and best_nm * 10 <= alen:
            return 45
        if alen >= 50 and best_nm <= 5:
            return 40
        if alen >= 35 and best_nm * 5 <= alen:
            return 30
        return 20
    var diff = second_nm - best_nm
    var raw = diff * 15
    if not from_unique_seed and diff < 4 and raw > 40:
        raw = 40
    if (alen < 100 or best_nm > 5) and raw > 50:
        raw = 50
    if best_nm * 10 > alen and raw > 40:
        raw = 40
    if raw > 60:
        raw = 60
    return raw


def _fm_pe_max_insert() raises -> Int:
    """Read once on the main thread; never call from ``parallelize`` workers."""
    return _env_int("METHYLGRAPHER_FM_MAX_INSERT", 1200)


def _coord_key(tid: Int, pos0: Int, orig: Int) -> UInt64:
    if tid < 0:
        return (UInt64(4294967295) << 32) | (UInt64(orig) & 4294967295)
    var p = pos0
    if p < 0:
        p = 0
    return (UInt64(tid) << 32) | UInt64(p)


def _pack_end(tid: Int, u5: Int, strand: Int) -> UInt64:
    var t = 0
    if tid >= 0:
        t = tid + 1
    var u = u5 + 1073741824
    if u < 0:
        u = 0
    return (UInt64(t) << 48) | (UInt64(strand & 1) << 47) | (UInt64(u) & 140737488355327)


def _or_dup_flag(p: Pointer[UInt8, MutAnyOrigin], rec_off: Int):
    var b0 = Int(p[unsafe_offset=rec_off + 16])
    var b1 = Int(p[unsafe_offset=rec_off + 17])
    var b2 = Int(p[unsafe_offset=rec_off + 18])
    var b3 = Int(p[unsafe_offset=rec_off + 19])
    var flag_nc = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    var flag = (flag_nc >> 16) | 1024
    var nc = flag_nc & 65535
    var v = (flag << 16) | nc
    p[unsafe_offset=rec_off + 16] = UInt8(v & 255)
    p[unsafe_offset=rec_off + 17] = UInt8((v >> 8) & 255)
    p[unsafe_offset=rec_off + 18] = UInt8((v >> 16) & 255)
    p[unsafe_offset=rec_off + 19] = UInt8((v >> 24) & 255)


def _rid_to_tid_table(index: FmIndex) raises -> List[Int]:
    var out = List[Int]()
    var seen = Dict[String, Int]()
    var n_sq = 0
    var ci = 0
    while ci < index.contig_count():
        var canon = _canonical_contig(index.contig_name(ci))
        if canon not in seen:
            seen[canon] = n_sq
            n_sq += 1
        out.append(seen[canon])
        ci += 1
    return out^


def _build_tid_pac_tables(
    index: FmIndex,
    mut tid_f_coff: List[Int],
    mut tid_r_coff: List[Int],
    mut tid_clen: List[Int],
) raises:
    """Map canonical tid -> (f_coff, r_coff, clen) in ``.pac`` for lossless unconverted NM."""
    tid_f_coff = List[Int]()
    tid_r_coff = List[Int]()
    tid_clen = List[Int]()
    var seen = Dict[String, Int]()
    var n_sq = 0
    var ci = 0
    while ci < index.contig_count():
        var raw_name = index.contig_name(ci)
        var canon = _canonical_contig(raw_name)
        var coff = index.contig_offset(ci)
        var clen = index.contig_length(ci)
        var tid: Int
        if canon not in seen:
            tid = n_sq
            seen[canon] = tid
            n_sq += 1
            tid_f_coff.append(coff)
            tid_r_coff.append(coff)
            tid_clen.append(clen)
        else:
            tid = seen[canon]
        if raw_name.byte_length() >= 2:
            var p = String(raw_name[byte = 0 : 1])
            if p == "f":
                tid_f_coff[tid] = coff
                tid_clen[tid] = clen
            elif p == "r":
                tid_r_coff[tid] = coff
        ci += 1


@inline(.always)
def _ascii_to_2bit(b: UInt8) -> Int:
    if b == 65 or b == 97:
        return 0
    if b == 67 or b == 99:
        return 1
    if b == 71 or b == 103:
        return 2
    if b == 84 or b == 116:
        return 3
    return 4


@inline(.always)
def _pac_unconverted_base(
    pac: Pointer[UInt8, MutAnyOrigin],
    f_coff: Int,
    r_coff: Int,
    rp: Int,
) -> Int:
    """Lossless unconverted ref base (A=0,C=1,G=2,T=3) from dual-strand C2T/G2A .pac."""
    var fp = f_coff + rp
    var fb = Int((pac[unsafe_offset=fp >> 2] >> UInt8(((~fp) & 3) << 1)) & 3)
    if r_coff == f_coff:
        return fb
    var rp2 = r_coff + rp
    var rb = Int((pac[unsafe_offset=rp2 >> 2] >> UInt8(((~rp2) & 3) << 1)) & 3)
    return 1 if rb == 1 else fb


def _build_tid_amb_ranges(
    index: FmIndex,
    tid_f_coff: List[Int],
    tid_clen: List[Int],
    mut tid_amb_beg: List[Int],
    mut tid_amb_end: List[Int],
):
    """Map canonical tid -> [beg, end) slice into sorted ``index.amb_off``."""
    tid_amb_beg = List[Int]()
    tid_amb_end = List[Int]()
    var n_amb = len(index.amb_off)
    var n_tid = len(tid_f_coff)
    var t = 0
    while t < n_tid:
        if n_amb == 0:
            tid_amb_beg.append(0)
            tid_amb_end.append(0)
            t += 1
            continue
        var c_start = tid_f_coff[t]
        var c_end = c_start + tid_clen[t]
        # Binary search first hole that can overlap [c_start, c_end): amb_off + amb_len > c_start.
        var lo = 0
        var hi = n_amb
        while lo < hi:
            var mid = (lo + hi) // 2
            if index.amb_off[mid] + index.amb_len[mid] <= c_start:
                lo = mid + 1
            else:
                hi = mid
        var beg = lo
        var end = lo
        while end < n_amb and index.amb_off[end] < c_end:
            end += 1
        tid_amb_beg.append(beg)
        tid_amb_end.append(end)
        t += 1


@inline(.always)
def _is_amb_hole(
    global_pos: Int,
    amb_off: List[Int],
    amb_len: List[Int],
    beg: Int,
    end: Int,
) -> Bool:
    if beg >= end:
        return False
    var lo = beg
    var hi = end
    while lo < hi:
        var mid = (lo + hi) // 2
        if amb_off[mid] <= global_pos:
            lo = mid + 1
        else:
            hi = mid
    var idx = lo - 1
    if idx < beg:
        return False
    return global_pos < amb_off[idx] + amb_len[idx]


@inline(.always)
def _amb_first_overlap_idx(
    r_lo: Int,
    r_hi: Int,
    amb_off: List[Int],
    amb_len: List[Int],
    beg: Int,
    end: Int,
) -> Int:
    """Return index of first .amb hole overlapping [r_lo, r_hi), or -1 if none."""
    if beg >= end or r_hi <= r_lo:
        return -1
    var lo = beg
    var hi = end
    while lo < hi:
        var mid = (lo + hi) // 2
        if amb_off[mid] <= r_lo:
            lo = mid + 1
        else:
            hi = mid
    var idx = lo - 1
    if idx >= beg and amb_off[idx] + amb_len[idx] > r_lo:
        return idx
    idx = lo
    if idx < end and amb_off[idx] < r_hi:
        return idx
    return -1


def _clamp_hit_to_contig(
    clen: Int,
    mut pos0: Int,
    mut sl: Int,
    mut sr: Int,
    qlen: Int,
    mut indel_spec: UInt32,
) -> Bool:
    """Guarantee pos0 >= 0 and pos0 + ref_span <= clen (prevents CIGAR_MAPS_OFF_REFERENCE)."""
    if clen <= 0 or qlen <= 0 or pos0 < 0 or pos0 >= clen:
        return False
    if sl < 0:
        sl = 0
    if sr < 0:
        sr = 0
    if sl + sr >= qlen:
        return False
    var rspan = _indel_ref_span(qlen, sl, sr, indel_spec)
    if pos0 + rspan > clen:
        if indel_spec != 0:
            indel_spec = UInt32(0)
            rspan = _indel_ref_span(qlen, sl, sr, indel_spec)
        if pos0 + rspan > clen:
            sr += (pos0 + rspan) - clen
            if sl + sr >= qlen:
                return False
    return True


def _compute_unconverted_nm_amb(
    pac_addr: Int,
    f_coff: Int,
    r_coff: Int,
    clen: Int,
    pos0: Int,
    flag: Int,
    sl: Int,
    sr: Int,
    indel_spec: UInt32,
    orig_seq_addr: Int,
    qlen: Int,
    amb_off: List[Int],
    amb_len: List[Int],
    amb_beg: Int,
    amb_end: Int,
) -> Int:
    """Compute BAM-spec NM edit distance against unconverted ref (with .amb N-holes)."""
    if (flag & 4) != 0 or pac_addr == 0 or orig_seq_addr == 0 or qlen <= 0:
        return 0
    var slv = sl
    var srv = sr
    if slv < 0:
        slv = 0
    if srv < 0:
        srv = 0
    if slv + srv >= qlen:
        slv = 0
        srv = 0
    var mid = qlen - slv - srv
    var rev = (flag & 16) != 0
    var pac = _u8_at(pac_addr)
    var seq = _u8_at(orig_seq_addr)
    var kind = Int(indel_spec >> 24)
    var d = Int((indel_spec >> 16) & 255)
    var split = Int(indel_spec & 65535)
    var use_indel = (
        (kind == 1 and d >= 1 and split >= 1 and split + d < mid)
        or (kind == 2 and d >= 1 and split >= 1 and split < mid)
    )
    var rspan_amb = _indel_ref_span(qlen, slv, srv, indel_spec if use_indel else UInt32(0))
    var first_amb = _amb_first_overlap_idx(
        f_coff + pos0,
        f_coff + pos0 + rspan_amb,
        amb_off,
        amb_len,
        amb_beg,
        amb_end,
    )
    var nm = 0
    var qp = slv
    var rp = pos0
    if first_amb < 0:
        if use_indel:
            var k = 0
            while k < split:
                var src_i = (qlen - 1 - qp) if rev else qp
                var qb = _ascii_to_2bit(seq[unsafe_offset=src_i])
                if rev and qb <= 3:
                    qb = 3 - qb
                if rp < 0 or rp >= clen or _pac_unconverted_base(pac, f_coff, r_coff, rp) != qb:
                    nm += 1
                qp += 1
                rp += 1
                k += 1
            nm += d
            var tail_m: Int
            if kind == 1:
                qp += d
                tail_m = mid - split - d
            else:
                rp += d
                tail_m = mid - split
            var t = 0
            while t < tail_m:
                var src_t = (qlen - 1 - qp) if rev else qp
                var qbt = _ascii_to_2bit(seq[unsafe_offset=src_t])
                if rev and qbt <= 3:
                    qbt = 3 - qbt
                if rp < 0 or rp >= clen or _pac_unconverted_base(pac, f_coff, r_coff, rp) != qbt:
                    nm += 1
                qp += 1
                rp += 1
                t += 1
        else:
            var m = 0
            while m < mid:
                var src_m = (qlen - 1 - qp) if rev else qp
                var qbm = _ascii_to_2bit(seq[unsafe_offset=src_m])
                if rev and qbm <= 3:
                    qbm = 3 - qbm
                if rp < 0 or rp >= clen or _pac_unconverted_base(pac, f_coff, r_coff, rp) != qbm:
                    nm += 1
                qp += 1
                rp += 1
                m += 1
        return nm
    if use_indel:
        var k = 0
        while k < split:
            var src_i = (qlen - 1 - qp) if rev else qp
            var qb = _ascii_to_2bit(seq[unsafe_offset=src_i])
            if rev and qb <= 3:
                qb = 3 - qb
            if rp < 0 or rp >= clen:
                nm += 1
            else:
                var ref_b = (
                    4
                    if _is_amb_hole(f_coff + rp, amb_off, amb_len, first_amb, amb_end)
                    else _pac_unconverted_base(pac, f_coff, r_coff, rp)
                )
                if ref_b != qb:
                    nm += 1
            qp += 1
            rp += 1
            k += 1
        nm += d
        var tail_m: Int
        if kind == 1:
            qp += d
            tail_m = mid - split - d
        else:
            rp += d
            tail_m = mid - split
        var t = 0
        while t < tail_m:
            var src_t = (qlen - 1 - qp) if rev else qp
            var qbt = _ascii_to_2bit(seq[unsafe_offset=src_t])
            if rev and qbt <= 3:
                qbt = 3 - qbt
            if rp < 0 or rp >= clen:
                nm += 1
            else:
                var ref_bt = (
                    4
                    if _is_amb_hole(f_coff + rp, amb_off, amb_len, first_amb, amb_end)
                    else _pac_unconverted_base(pac, f_coff, r_coff, rp)
                )
                if ref_bt != qbt:
                    nm += 1
            qp += 1
            rp += 1
            t += 1
    else:
        var m = 0
        while m < mid:
            var src_m = (qlen - 1 - qp) if rev else qp
            var qbm = _ascii_to_2bit(seq[unsafe_offset=src_m])
            if rev and qbm <= 3:
                qbm = 3 - qbm
            if rp < 0 or rp >= clen:
                nm += 1
            else:
                var ref_bm = (
                    4
                    if _is_amb_hole(f_coff + rp, amb_off, amb_len, first_amb, amb_end)
                    else _pac_unconverted_base(pac, f_coff, r_coff, rp)
                )
                if ref_bm != qbm:
                    nm += 1
            qp += 1
            rp += 1
            m += 1
    return nm


def _compute_unconverted_nm(
    pac_addr: Int,
    f_coff: Int,
    r_coff: Int,
    clen: Int,
    pos0: Int,
    flag: Int,
    sl: Int,
    sr: Int,
    indel_spec: UInt32,
    orig_seq_addr: Int,
    qlen: Int,
) -> Int:
    """Compute BAM-spec NM edit distance against unconverted ref (without .amb)."""
    var empty = List[Int]()
    return _compute_unconverted_nm_amb(
        pac_addr, f_coff, r_coff, clen, pos0, flag, sl, sr, indel_spec,
        orig_seq_addr, qlen, empty, empty, 0, 0,
    )


def _put_i32(p: Pointer[UInt8, MutAnyOrigin], off: Int, v: Int):
    var u = v
    if u < 0:
        u = u + 4294967296
    p[unsafe_offset=off] = UInt8(u & 255)
    p[unsafe_offset=off + 1] = UInt8((u >> 8) & 255)
    p[unsafe_offset=off + 2] = UInt8((u >> 16) & 255)
    p[unsafe_offset=off + 3] = UInt8((u >> 24) & 255)


def _put_u32(p: Pointer[UInt8, MutAnyOrigin], off: Int, v: UInt32):
    p[unsafe_offset=off] = UInt8(Int(v) & 255)
    p[unsafe_offset=off + 1] = UInt8(Int(v >> 8) & 255)
    p[unsafe_offset=off + 2] = UInt8(Int(v >> 16) & 255)
    p[unsafe_offset=off + 3] = UInt8(Int(v >> 24) & 255)


def _nt16(b: UInt8) -> UInt8:
    if b == 65 or b == 97:
        return 1
    if b == 67 or b == 99:
        return 2
    if b == 71 or b == 103:
        return 4
    if b == 84 or b == 116:
        return 8
    return 15


def _nt16_comp(b: UInt8) -> UInt8:
    if b == 1:
        return 8
    if b == 8:
        return 1
    if b == 2:
        return 4
    if b == 4:
        return 2
    return 15


def _reg2bin(beg: Int, end: Int) -> Int:
    var e = end
    if e <= beg:
        e = beg + 1
    e -= 1
    if (beg >> 14) == (e >> 14):
        return 4681 + (beg >> 14)
    if (beg >> 17) == (e >> 17):
        return 585 + (beg >> 17)
    if (beg >> 20) == (e >> 20):
        return 73 + (beg >> 20)
    if (beg >> 23) == (e >> 23):
        return 9 + (beg >> 23)
    if (beg >> 26) == (e >> 26):
        return 1 + (beg >> 26)
    return 0


@inline(.always)
def _bam_aln_size(
    name_len: Int,
    qlen: Int,
    flag: Int,
    tid: Int,
    sl: Int,
    sr: Int,
    indel_spec: UInt32,
    nm: Int,
    rg_n: Int,
) -> Int:
    """Exact byte count (4 + block_size) written by _pack_bam_aln."""
    var is_mapped = tid >= 0 and (flag & 4) == 0
    var slv = sl
    var srv = sr
    if slv < 0:
        slv = 0
    if srv < 0:
        srv = 0
    if slv + srv >= qlen:
        slv = 0
        srv = 0
    var mid = qlen - slv - srv
    var kind = Int(indel_spec >> 24)
    var d = Int((indel_spec >> 16) & 255)
    var split = Int(indel_spec & 65535)
    var use_indel = (
        is_mapped
        and (
            (kind == 1 and d >= 1 and split >= 1 and split + d < mid)
            or (kind == 2 and d >= 1 and split >= 1 and split < mid)
        )
    )
    var n_cigar = 0
    if is_mapped:
        if slv > 0:
            n_cigar += 1
        if use_indel:
            n_cigar += 3
        elif mid > 0:
            n_cigar += 1
        if srv > 0:
            n_cigar += 1
    var l_qname = name_len + 1
    var seq_packed_n = (qlen + 1) // 2
    var nmv = nm
    if nmv < 0:
        nmv = 0
    var nm_tag_n = 0
    if is_mapped:
        nm_tag_n = 4 if nmv <= 255 else 7
    var tags_n = 3 + rg_n + 1 + nm_tag_n
    var block = 32 + l_qname + 4 * n_cigar + seq_packed_n + qlen + tags_n
    return 4 + block


def _pack_bam_aln(
    p: Pointer[UInt8, MutAnyOrigin],
    off0: Int,
    cap: Int,
    name_addr: Int,
    name_len: Int,
    flag: Int,
    tid: Int,
    pos0: Int,
    mapq: Int,
    sl: Int,
    sr: Int,
    seq_addr: Int,
    qlen: Int,
    qual_addr: Int,
    qual_len: Int,
    ntid: Int,
    npos: Int,
    tlen: Int,
    nm: Int,
    rg_addr: Int,
    rg_n: Int,
    indel_spec: UInt32 = 0,
) raises -> Int:
    var rev = (flag & 16) != 0
    var is_mapped = tid >= 0 and (flag & 4) == 0
    var slv = sl
    var srv = sr
    if slv < 0:
        slv = 0
    if srv < 0:
        srv = 0
    if slv + srv >= qlen:
        slv = 0
        srv = 0
    var mid = qlen - slv - srv
    var kind = Int(indel_spec >> 24)
    var d = Int((indel_spec >> 16) & 255)
    var split = Int(indel_spec & 65535)
    var use_indel = (
        is_mapped
        and (
            (kind == 1 and d >= 1 and split >= 1 and split + d < mid)
            or (kind == 2 and d >= 1 and split >= 1 and split < mid)
        )
    )
    var n_cigar = 0
    if is_mapped:
        if slv > 0:
            n_cigar += 1
        if use_indel:
            n_cigar += 3
        elif mid > 0:
            n_cigar += 1
        if srv > 0:
            n_cigar += 1
    var l_qname = name_len + 1
    var seq_packed_n = (qlen + 1) // 2
    var nmv = nm
    if nmv < 0:
        nmv = 0
    var nm_tag_n = 0
    if is_mapped:
        nm_tag_n = 4 if nmv <= 255 else 7
    var tags_n = 3 + rg_n + 1 + nm_tag_n
    var block = 32 + l_qname + 4 * n_cigar + seq_packed_n + qlen + tags_n
    var need = off0 + 4 + block
    if need > cap:
        raise Error("BAM batch buffer overflow")
    var bin_v = 4680
    var tid_w = -1
    var pos_w = -1
    if is_mapped:
        tid_w = tid
        pos_w = pos0
        var rspan = _indel_ref_span(qlen, slv, srv, indel_spec if use_indel else UInt32(0))
        var end = pos0 + rspan
        if end <= pos0:
            end = pos0 + 1
        bin_v = _reg2bin(pos0, end)
    var ntid_w = ntid
    var npos_w = npos
    if ntid_w < 0:
        ntid_w = -1
        npos_w = -1
    var mq = mapq
    if mq < 0:
        mq = 0
    if mq > 255:
        mq = 255
    _put_i32(p, off0, block)
    _put_i32(p, off0 + 4, tid_w)
    _put_i32(p, off0 + 8, pos_w)
    _put_u32(
        p,
        off0 + 12,
        UInt32((bin_v << 16) | (mq << 8) | l_qname),
    )
    _put_u32(p, off0 + 16, UInt32((flag << 16) | n_cigar))
    _put_i32(p, off0 + 20, qlen)
    _put_i32(p, off0 + 24, ntid_w)
    _put_i32(p, off0 + 28, npos_w)
    _put_i32(p, off0 + 32, tlen)
    var name = _u8_at(name_addr)
    var seq = _u8_at(seq_addr)
    var qual = _u8_at(qual_addr)
    var rg = _u8_at(rg_addr)
    var off = off0 + 36
    var ni = 0
    while ni < name_len:
        p[unsafe_offset=off + ni] = name[unsafe_offset=ni]
        ni += 1
    p[unsafe_offset=off + ni] = 0
    off += l_qname
    if n_cigar > 0:
        if slv > 0:
            _put_u32(p, off, UInt32((slv << 4) | 4))
            off += 4
        if use_indel:
            _put_u32(p, off, UInt32((split << 4) | 0))
            off += 4
            _put_u32(p, off, UInt32((d << 4) | kind))
            off += 4
            var tail_m = (mid - split - d) if kind == 1 else (mid - split)
            _put_u32(p, off, UInt32((tail_m << 4) | 0))
            off += 4
        elif mid > 0:
            _put_u32(p, off, UInt32((mid << 4) | 0))
            off += 4
        if srv > 0:
            _put_u32(p, off, UInt32((srv << 4) | 4))
            off += 4
    var si = 0
    while si + 1 < qlen:
        var ia = si
        var ib = si + 1
        if rev:
            ia = qlen - 1 - si
            ib = qlen - 2 - si
        var a = _nt16(seq[unsafe_offset=ia])
        var b = _nt16(seq[unsafe_offset=ib])
        if rev:
            a = _nt16_comp(a)
            b = _nt16_comp(b)
        p[unsafe_offset=off] = (a << 4) | b
        off += 1
        si += 2
    if si < qlen:
        var ic = si
        if rev:
            ic = 0
        var c = _nt16(seq[unsafe_offset=ic])
        if rev:
            c = _nt16_comp(c)
        p[unsafe_offset=off] = c << 4
        off += 1
    var qi2 = 0
    if qual_len == qlen and qual_addr != 0:
        while qi2 < qlen:
            var srcq = qi2
            if rev:
                srcq = qlen - 1 - qi2
            var qb2 = qual[unsafe_offset=srcq]
            if qb2 >= 33:
                p[unsafe_offset=off + qi2] = qb2 - 33
            else:
                p[unsafe_offset=off + qi2] = 255
            qi2 += 1
    else:
        while qi2 < qlen:
            p[unsafe_offset=off + qi2] = 255
            qi2 += 1
    off += qlen
    p[unsafe_offset=off] = 82
    p[unsafe_offset=off + 1] = 71
    p[unsafe_offset=off + 2] = 90
    off += 3
    var ri = 0
    while ri < rg_n:
        p[unsafe_offset=off + ri] = rg[unsafe_offset=ri]
        ri += 1
    p[unsafe_offset=off + rg_n] = 0
    off += rg_n + 1
    if is_mapped:
        p[unsafe_offset=off] = 78
        p[unsafe_offset=off + 1] = 77
        if nmv <= 255:
            p[unsafe_offset=off + 2] = 67
            p[unsafe_offset=off + 3] = UInt8(nmv)
            off += 4
        else:
            p[unsafe_offset=off + 2] = 105
            _put_i32(p, off + 3, nmv)
            off += 7
    return off



def _emit_bam_from_batch(
    mut arena: FastqArena,
    paired: Bool,
    n1: Int,
    rid_addr: Int,
    pos_addr: Int,
    mapq_addr: Int,
    flag_addr: Int,
    sl_addr: Int,
    sr_addr: Int,
    nm_addr: Int,
    indel_addr: Int,
    pac_addr: Int,
    tid_f_coff: List[Int],
    tid_r_coff: List[Int],
    tid_clen: List[Int],
    amb_off: List[Int],
    amb_len: List[Int],
    tid_amb_beg: List[Int],
    tid_amb_end: List[Int],
    n1_name_a: Int,
    n1_name_n: Int,
    n1_orig_a: Int,
    n1_orig_n: Int,
    n1_qual_a: Int,
    n1_qual_n: Int,
    n2_name_a: Int,
    n2_name_n: Int,
    n2_orig_a: Int,
    n2_orig_n: Int,
    n2_qual_a: Int,
    n2_qual_n: Int,
    bam_p: Pointer[UInt8, MutAnyOrigin],
    bam_cap: Int,
    rid_to_tid: List[Int],
    rg_p: Pointer[UInt8, ...],
    rg_n: Int,
    coord_addr: Int,
    dhi_addr: Int,
    dlo_addr: Int,
    rec_addr: Int,
    len_addr: Int,
    score_addr: Int,
    pair_addr: Int,
    fm_max_insert: Int,
    mut n_reads: Int,
    mut n_mapped: Int,
    n_batches: Int,
    meta_cap: Int,
    n_total: Int,
) raises -> Int:
    fq_export_ptrs(
        arena,
        paired,
        n1_name_a,
        n1_name_n,
        n1_orig_a,
        n1_orig_n,
        n1_qual_a,
        n1_qual_n,
        n2_name_a,
        n2_name_n,
        n2_orig_a,
        n2_orig_n,
        n2_qual_a,
        n2_qual_n,
    )
    var host_rid = _i32_at(rid_addr)
    var host_pos = _u32_at(pos_addr)
    var host_mapq = _u32_at(mapq_addr)
    var host_flag = _i32_at(flag_addr)
    var host_sl = _u32_at(sl_addr)
    var host_sr = _u32_at(sr_addr)
    var host_nm = _u32_at(nm_addr)
    var host_indel = _u32_at(indel_addr)
    var name1_a = _u64_at(n1_name_a)
    var name1_n = _u32_at(n1_name_n)
    var orig1_a = _u64_at(n1_orig_a)
    var orig1_n = _u32_at(n1_orig_n)
    var qual1_a = _u64_at(n1_qual_a)
    var qual1_n = _u32_at(n1_qual_n)
    var name2_a = _u64_at(n2_name_a)
    var name2_n = _u32_at(n2_name_n)
    var orig2_a = _u64_at(n2_orig_a)
    var orig2_n = _u32_at(n2_orig_n)
    var qual2_a = _u64_at(n2_qual_a)
    var qual2_n = _u32_at(n2_qual_n)
    var h_coord = _u64_at(coord_addr)
    var h_dhi = _u64_at(dhi_addr)
    var h_dlo = _u64_at(dlo_addr)
    var h_rec = _u64_at(rec_addr)
    var h_len = _u32_at(len_addr)
    var h_score = _u32_at(score_addr)
    var h_pair = _u32_at(pair_addr)
    var rg_addr = Int(rg_p)
    var off = 0
    var pj = 0
    while pj < n1:
        var rid1 = Int(host_rid[unsafe_offset=pj])
        var pos1 = Int(host_pos[unsafe_offset=pj])
        var mq1 = Int(host_mapq[unsafe_offset=pj])
        var fl1 = Int(host_flag[unsafe_offset=pj]) | 1 | 64
        var sl1 = Int(host_sl[unsafe_offset=pj])
        var sr1 = Int(host_sr[unsafe_offset=pj])
        var nm1 = Int(host_nm[unsafe_offset=pj])
        var ind1 = host_indel[unsafe_offset=pj]
        var tid1 = -1
        if rid1 >= 0 and rid1 < len(rid_to_tid):
            tid1 = rid_to_tid[rid1]
        else:
            fl1 = fl1 | 4
        var qlen1 = Int(orig1_n[unsafe_offset=pj])
        var q1n = Int(qual1_n[unsafe_offset=pj])
        var n1len = Int(name1_n[unsafe_offset=pj])
        if tid1 >= 0 and (fl1 & 4) == 0 and tid1 < len(tid_clen):
            if not _clamp_hit_to_contig(tid_clen[tid1], pos1, sl1, sr1, qlen1, ind1):
                tid1 = -1
                fl1 = fl1 | 4
        var nm1_bam = nm1
        if tid1 >= 0 and (fl1 & 4) == 0 and pac_addr != 0 and tid1 < len(tid_f_coff):
            nm1_bam = _compute_unconverted_nm_amb(
                pac_addr,
                tid_f_coff[tid1],
                tid_r_coff[tid1],
                tid_clen[tid1],
                pos1,
                fl1,
                sl1,
                sr1,
                ind1,
                Int(orig1_a[unsafe_offset=pj]),
                qlen1,
                amb_off,
                amb_len,
                tid_amb_beg[tid1],
                tid_amb_end[tid1],
            )
        if not paired:
            if n_reads >= meta_cap:
                raise Error(
                    "FM sort cap exceeded; set METHYLGRAPHER_FM_SORT_CAP"
                )
            var rec_start = off
            off = _pack_bam_aln(
                bam_p,
                off,
                bam_cap,
                Int(name1_a[unsafe_offset=pj]),
                n1len,
                fl1,
                tid1,
                pos1,
                mq1,
                sl1,
                sr1,
                Int(orig1_a[unsafe_offset=pj]),
                qlen1,
                Int(qual1_a[unsafe_offset=pj]),
                q1n,
                -1,
                -1,
                0,
                nm1_bam,
                rg_addr,
                rg_n,
                ind1,
            )
            h_coord[unsafe_offset=n_reads] = _coord_key(tid1, pos1, n_reads)
            if tid1 >= 0:
                h_dhi[unsafe_offset=n_reads] = _pack_end(
                    tid1,
                    _unclipped5(fl1, pos1, sl1, sr1, qlen1, ind1),
                    (fl1 >> 4) & 1,
                )
                h_dlo[unsafe_offset=n_reads] = 0
            else:
                h_dhi[unsafe_offset=n_reads] = ~UInt64(0)
                h_dlo[unsafe_offset=n_reads] = UInt64(n_reads)
            h_rec[unsafe_offset=n_reads] = (UInt64(n_batches) << 32) | UInt64(rec_start)
            h_len[unsafe_offset=n_reads] = UInt32(off - rec_start)
            var nm_c = nm1_bam
            if nm_c < 0:
                nm_c = 0
            if nm_c > 255:
                nm_c = 255
            var qscore1 = _picard_base_qual_score(Int(qual1_a[unsafe_offset=pj]), q1n)
            if qscore1 > 0:
                h_score[unsafe_offset=n_reads] = UInt32(qscore1)
            else:
                h_score[unsafe_offset=n_reads] = UInt32((mq1 << 8) | (255 - nm_c))
            # Globally unique across tiles: n_reads resets on flush but n_total does not.
            h_pair[unsafe_offset=n_reads] = UInt32(n_total + n_reads)
            if tid1 >= 0:
                n_mapped += 1
            n_reads += 1
        else:
            var r2i = n1 + pj
            var rid2 = Int(host_rid[unsafe_offset=r2i])
            var pos2 = Int(host_pos[unsafe_offset=r2i])
            var mq2 = Int(host_mapq[unsafe_offset=r2i])
            var fl2 = Int(host_flag[unsafe_offset=r2i]) | 1 | 128
            var sl2 = Int(host_sl[unsafe_offset=r2i])
            var sr2 = Int(host_sr[unsafe_offset=r2i])
            var nm2 = Int(host_nm[unsafe_offset=r2i])
            var ind2 = host_indel[unsafe_offset=r2i]
            var tid2 = -1
            if rid2 >= 0 and rid2 < len(rid_to_tid):
                tid2 = rid_to_tid[rid2]
            else:
                fl2 = fl2 | 4
            if tid1 < 0:
                fl2 = fl2 | 8
            if tid2 < 0:
                fl1 = fl1 | 8
            if (fl2 & 16) != 0 and (fl2 & 4) == 0:
                fl1 = fl1 | 32
            if (fl1 & 16) != 0 and (fl1 & 4) == 0:
                fl2 = fl2 | 32
            var ntid1 = -1
            var npos1 = -1
            var ntid2 = -1
            var npos2 = -1
            var tlen1 = 0
            var tlen2 = 0
            var qlen2 = Int(orig2_n[unsafe_offset=pj])
            if tid2 >= 0 and (fl2 & 4) == 0 and tid2 < len(tid_clen):
                if not _clamp_hit_to_contig(tid_clen[tid2], pos2, sl2, sr2, qlen2, ind2):
                    tid2 = -1
                    fl2 = fl2 | 4
            if tid1 < 0:
                fl2 = fl2 | 8
            if tid2 < 0:
                fl1 = fl1 | 8
            if (fl2 & 16) != 0 and (fl2 & 4) == 0:
                fl1 = fl1 | 32
            if (fl1 & 16) != 0 and (fl1 & 4) == 0:
                fl2 = fl2 | 32
            var nm2_bam = nm2
            if tid2 >= 0 and (fl2 & 4) == 0 and pac_addr != 0 and tid2 < len(tid_f_coff):
                nm2_bam = _compute_unconverted_nm_amb(
                    pac_addr,
                    tid_f_coff[tid2],
                    tid_r_coff[tid2],
                    tid_clen[tid2],
                    pos2,
                    fl2,
                    sl2,
                    sr2,
                    ind2,
                    Int(orig2_a[unsafe_offset=pj]),
                    qlen2,
                    amb_off,
                    amb_len,
                    tid_amb_beg[tid2],
                    tid_amb_end[tid2],
                )
            var rspan1 = _indel_ref_span(qlen1, sl1, sr1, ind1)
            var rspan2 = _indel_ref_span(qlen2, sl2, sr2, ind2)
            var max_is = fm_max_insert
            if tid1 >= 0:
                ntid2 = tid1
                npos2 = pos1
            if tid2 >= 0:
                ntid1 = tid2
                npos1 = pos2
            if fm_is_proper_fr_pair(
                tid1,
                pos1,
                fl1,
                sl1,
                sr1,
                qlen1,
                tid2,
                pos2,
                fl2,
                sl2,
                sr2,
                qlen2,
                max_is,
            ):
                fl1 = fl1 | 2
                fl2 = fl2 | 2
                ntid1 = tid1
                ntid2 = tid2
                npos1 = pos2
                npos2 = pos1
                var left = pos1 if pos1 <= pos2 else pos2
                var e1_end = pos1 + rspan1
                var e2_end = pos2 + rspan2
                var right = e1_end if e1_end >= e2_end else e2_end
                var tl = right - left
                if pos1 < pos2 or (pos1 == pos2 and (fl1 & 16) == 0):
                    tlen1 = tl
                    tlen2 = -tl
                else:
                    tlen1 = -tl
                    tlen2 = tl
            var q2n = Int(qual2_n[unsafe_offset=pj])
            var n2len = Int(name2_n[unsafe_offset=pj])
            if n_reads + 1 >= meta_cap:
                raise Error(
                    "FM sort cap exceeded; set METHYLGRAPHER_FM_SORT_CAP"
                )
            var rec_start1 = off
            off = _pack_bam_aln(
                bam_p,
                off,
                bam_cap,
                Int(name1_a[unsafe_offset=pj]),
                n1len,
                fl1,
                tid1,
                pos1,
                mq1,
                sl1,
                sr1,
                Int(orig1_a[unsafe_offset=pj]),
                qlen1,
                Int(qual1_a[unsafe_offset=pj]),
                q1n,
                ntid1,
                npos1,
                tlen1,
                nm1_bam,
                rg_addr,
                rg_n,
                ind1,
            )
            var rec_len1 = off - rec_start1
            var rec_start2 = off
            off = _pack_bam_aln(
                bam_p,
                off,
                bam_cap,
                Int(name2_a[unsafe_offset=pj]),
                n2len,
                fl2,
                tid2,
                pos2,
                mq2,
                sl2,
                sr2,
                Int(orig2_a[unsafe_offset=pj]),
                qlen2,
                Int(qual2_a[unsafe_offset=pj]),
                q2n,
                ntid2,
                npos2,
                tlen2,
                nm2_bam,
                rg_addr,
                rg_n,
                ind2,
            )
            var rec_len2 = off - rec_start2
            var i1 = n_reads
            var i2 = n_reads + 1
            # Globally unique across tiles: n_reads resets on flush but n_total does not.
            var pid = UInt32((n_total + n_reads) // 2)
            var nm_sum = nm1_bam + nm2_bam
            if nm_sum < 0:
                nm_sum = 0
            if nm_sum > 255:
                nm_sum = 255
            var qscore1 = _picard_base_qual_score(Int(qual1_a[unsafe_offset=pj]), q1n)
            var qscore2 = _picard_base_qual_score(Int(qual2_a[unsafe_offset=pj]), q2n)
            var pscore: UInt32
            if tid1 >= 0 and tid2 >= 0:
                var qsum = qscore1 + qscore2
                if qsum > 0:
                    pscore = UInt32(qsum)
                else:
                    pscore = UInt32(((mq1 + mq2) << 8) | (255 - nm_sum))
            elif tid1 >= 0:
                if qscore1 > 0:
                    pscore = UInt32(qscore1)
                else:
                    pscore = UInt32((mq1 << 8) | (255 - nm_sum))
            elif tid2 >= 0:
                if qscore2 > 0:
                    pscore = UInt32(qscore2)
                else:
                    pscore = UInt32((mq2 << 8) | (255 - nm_sum))
            else:
                pscore = UInt32(0)
            var sentinel = ~UInt64(0)
            var dhi1 = sentinel
            var dlo1 = UInt64(n_total + i1)
            var dhi2 = sentinel
            var dlo2 = UInt64(n_total + i2)
            if tid1 >= 0 or tid2 >= 0:
                var e1 = _pack_end(
                    tid1,
                    _unclipped5(fl1, pos1, sl1, sr1, qlen1, ind1),
                    (fl1 >> 4) & 1,
                )
                var e2 = _pack_end(
                    tid2,
                    _unclipped5(fl2, pos2, sl2, sr2, qlen2, ind2),
                    (fl2 >> 4) & 1,
                )
                if tid1 < 0:
                    # Picard fragSort: only the mapped mate enters duplicate groups.
                    dhi2 = e2
                    dlo2 = 0
                elif tid2 < 0:
                    dhi1 = e1
                    dlo1 = 0
                elif e1 <= e2:
                    dhi1 = e1
                    dlo1 = e2
                    dhi2 = e1
                    dlo2 = e2
                else:
                    dhi1 = e2
                    dlo1 = e1
                    dhi2 = e2
                    dlo2 = e1
            h_coord[unsafe_offset=i1] = _coord_key(tid1, pos1, i1)
            h_coord[unsafe_offset=i2] = _coord_key(tid2, pos2, i2)
            h_dhi[unsafe_offset=i1] = dhi1
            h_dhi[unsafe_offset=i2] = dhi2
            h_dlo[unsafe_offset=i1] = dlo1
            h_dlo[unsafe_offset=i2] = dlo2
            h_rec[unsafe_offset=i1] = (UInt64(n_batches) << 32) | UInt64(rec_start1)
            h_rec[unsafe_offset=i2] = (UInt64(n_batches) << 32) | UInt64(rec_start2)
            h_len[unsafe_offset=i1] = UInt32(rec_len1)
            h_len[unsafe_offset=i2] = UInt32(rec_len2)
            h_score[unsafe_offset=i1] = pscore
            h_score[unsafe_offset=i2] = pscore
            h_pair[unsafe_offset=i1] = pid
            h_pair[unsafe_offset=i2] = pid
            if tid1 >= 0:
                n_mapped += 1
            if tid2 >= 0:
                n_mapped += 1
            n_reads += 2
        pj += 1
    return off


def _emit_prep_slice(
    n1: Int,
    s_w: Int,
    e_w: Int,
    rid_addr: Int,
    pos_addr: Int,
    flag_addr: Int,
    sl_addr: Int,
    sr_addr: Int,
    nm_addr: Int,
    indel_addr: Int,
    pac_addr: Int,
    tid_f_coff: List[Int],
    tid_r_coff: List[Int],
    tid_clen: List[Int],
    amb_off: List[Int],
    amb_len: List[Int],
    tid_amb_beg: List[Int],
    tid_amb_end: List[Int],
    n1_name_n: Int,
    n1_orig_a: Int,
    n1_orig_n: Int,
    n2_name_n: Int,
    n2_orig_a: Int,
    n2_orig_n: Int,
    rid_to_tid: List[Int],
    rg_n: Int,
) -> Tuple[Int, Int]:
    """Clamp hits, compute unconverted NM, and return exact (bytes, mapped) for paired slice [s_w, e_w)."""
    var host_rid = _i32_at(rid_addr)
    var host_pos = _u32_at(pos_addr)
    var host_flag = _i32_at(flag_addr)
    var host_sl = _u32_at(sl_addr)
    var host_sr = _u32_at(sr_addr)
    var host_nm = _u32_at(nm_addr)
    var host_indel = _u32_at(indel_addr)
    var name1_n = _u32_at(n1_name_n)
    var orig1_a = _u64_at(n1_orig_a)
    var orig1_n = _u32_at(n1_orig_n)
    var name2_n = _u32_at(n2_name_n)
    var orig2_a = _u64_at(n2_orig_a)
    var orig2_n = _u32_at(n2_orig_n)
    var bytes_tot = 0
    var mapped_tot = 0
    var pj = s_w
    while pj < e_w:
        var rid1 = Int(host_rid[unsafe_offset=pj])
        var pos1 = Int(host_pos[unsafe_offset=pj])
        var fl1 = Int(host_flag[unsafe_offset=pj]) | 1 | 64
        var sl1 = Int(host_sl[unsafe_offset=pj])
        var sr1 = Int(host_sr[unsafe_offset=pj])
        var nm1 = Int(host_nm[unsafe_offset=pj])
        var ind1 = host_indel[unsafe_offset=pj]
        var tid1 = -1
        if rid1 >= 0 and rid1 < len(rid_to_tid):
            tid1 = rid_to_tid[rid1]
        else:
            fl1 = fl1 | 4
        var qlen1 = Int(orig1_n[unsafe_offset=pj])
        var n1len = Int(name1_n[unsafe_offset=pj])
        if tid1 >= 0 and (fl1 & 4) == 0 and tid1 < len(tid_clen):
            if not _clamp_hit_to_contig(tid_clen[tid1], pos1, sl1, sr1, qlen1, ind1):
                tid1 = -1
                rid1 = -1
                fl1 = fl1 | 4
        var nm1_bam = nm1
        if tid1 >= 0 and (fl1 & 4) == 0 and pac_addr != 0 and tid1 < len(tid_f_coff):
            nm1_bam = _compute_unconverted_nm_amb(
                pac_addr,
                tid_f_coff[tid1],
                tid_r_coff[tid1],
                tid_clen[tid1],
                pos1,
                fl1,
                sl1,
                sr1,
                ind1,
                Int(orig1_a[unsafe_offset=pj]),
                qlen1,
                amb_off,
                amb_len,
                tid_amb_beg[tid1],
                tid_amb_end[tid1],
            )
        host_rid[unsafe_offset=pj] = Int32(rid1)
        host_pos[unsafe_offset=pj] = UInt32(pos1)
        host_sl[unsafe_offset=pj] = UInt32(sl1)
        host_sr[unsafe_offset=pj] = UInt32(sr1)
        host_nm[unsafe_offset=pj] = UInt32(nm1_bam)
        host_indel[unsafe_offset=pj] = ind1
        bytes_tot += _bam_aln_size(n1len, qlen1, fl1, tid1, sl1, sr1, ind1, nm1_bam, rg_n)
        if tid1 >= 0:
            mapped_tot += 1

        var r2i = n1 + pj
        var rid2 = Int(host_rid[unsafe_offset=r2i])
        var pos2 = Int(host_pos[unsafe_offset=r2i])
        var fl2 = Int(host_flag[unsafe_offset=r2i]) | 1 | 128
        var sl2 = Int(host_sl[unsafe_offset=r2i])
        var sr2 = Int(host_sr[unsafe_offset=r2i])
        var nm2 = Int(host_nm[unsafe_offset=r2i])
        var ind2 = host_indel[unsafe_offset=r2i]
        var tid2 = -1
        if rid2 >= 0 and rid2 < len(rid_to_tid):
            tid2 = rid_to_tid[rid2]
        else:
            fl2 = fl2 | 4
        var qlen2 = Int(orig2_n[unsafe_offset=pj])
        var n2len = Int(name2_n[unsafe_offset=pj])
        if tid2 >= 0 and (fl2 & 4) == 0 and tid2 < len(tid_clen):
            if not _clamp_hit_to_contig(tid_clen[tid2], pos2, sl2, sr2, qlen2, ind2):
                tid2 = -1
                rid2 = -1
                fl2 = fl2 | 4
        var nm2_bam = nm2
        if tid2 >= 0 and (fl2 & 4) == 0 and pac_addr != 0 and tid2 < len(tid_f_coff):
            nm2_bam = _compute_unconverted_nm_amb(
                pac_addr,
                tid_f_coff[tid2],
                tid_r_coff[tid2],
                tid_clen[tid2],
                pos2,
                fl2,
                sl2,
                sr2,
                ind2,
                Int(orig2_a[unsafe_offset=pj]),
                qlen2,
                amb_off,
                amb_len,
                tid_amb_beg[tid2],
                tid_amb_end[tid2],
            )
        host_rid[unsafe_offset=r2i] = Int32(rid2)
        host_pos[unsafe_offset=r2i] = UInt32(pos2)
        host_sl[unsafe_offset=r2i] = UInt32(sl2)
        host_sr[unsafe_offset=r2i] = UInt32(sr2)
        host_nm[unsafe_offset=r2i] = UInt32(nm2_bam)
        host_indel[unsafe_offset=r2i] = ind2
        bytes_tot += _bam_aln_size(n2len, qlen2, fl2, tid2, sl2, sr2, ind2, nm2_bam, rg_n)
        if tid2 >= 0:
            mapped_tot += 1
        pj += 1
    return (bytes_tot, mapped_tot)


def _emit_pack_slice(
    n1: Int,
    s_w: Int,
    e_w: Int,
    off_start: Int,
    expected_bytes: Int,
    rid_addr: Int,
    pos_addr: Int,
    mapq_addr: Int,
    flag_addr: Int,
    sl_addr: Int,
    sr_addr: Int,
    nm_addr: Int,
    indel_addr: Int,
    n1_name_a: Int,
    n1_name_n: Int,
    n1_orig_a: Int,
    n1_orig_n: Int,
    n1_qual_a: Int,
    n1_qual_n: Int,
    n2_name_a: Int,
    n2_name_n: Int,
    n2_orig_a: Int,
    n2_orig_n: Int,
    n2_qual_a: Int,
    n2_qual_n: Int,
    bam_p: Pointer[UInt8, MutAnyOrigin],
    bam_cap: Int,
    rid_to_tid: List[Int],
    rg_addr: Int,
    rg_n: Int,
    coord_addr: Int,
    dhi_addr: Int,
    dlo_addr: Int,
    rec_addr: Int,
    len_addr: Int,
    score_addr: Int,
    pair_addr: Int,
    fm_max_insert: Int,
    base_reads: Int,
    n_batches: Int,
    n_total: Int,
) raises:
    """Pack prepped paired slice [s_w, e_w) into disjoint bam_p and metadata ranges."""
    var host_rid = _i32_at(rid_addr)
    var host_pos = _u32_at(pos_addr)
    var host_mapq = _u32_at(mapq_addr)
    var host_flag = _i32_at(flag_addr)
    var host_sl = _u32_at(sl_addr)
    var host_sr = _u32_at(sr_addr)
    var host_nm = _u32_at(nm_addr)
    var host_indel = _u32_at(indel_addr)
    var name1_a = _u64_at(n1_name_a)
    var name1_n = _u32_at(n1_name_n)
    var orig1_a = _u64_at(n1_orig_a)
    var orig1_n = _u32_at(n1_orig_n)
    var qual1_a = _u64_at(n1_qual_a)
    var qual1_n = _u32_at(n1_qual_n)
    var name2_a = _u64_at(n2_name_a)
    var name2_n = _u32_at(n2_name_n)
    var orig2_a = _u64_at(n2_orig_a)
    var orig2_n = _u32_at(n2_orig_n)
    var qual2_a = _u64_at(n2_qual_a)
    var qual2_n = _u32_at(n2_qual_n)
    var h_coord = _u64_at(coord_addr)
    var h_dhi = _u64_at(dhi_addr)
    var h_dlo = _u64_at(dlo_addr)
    var h_rec = _u64_at(rec_addr)
    var h_len = _u32_at(len_addr)
    var h_score = _u32_at(score_addr)
    var h_pair = _u32_at(pair_addr)
    var off = off_start
    var sentinel = ~UInt64(0)
    var pj = s_w
    while pj < e_w:
        var rid1 = Int(host_rid[unsafe_offset=pj])
        var pos1 = Int(host_pos[unsafe_offset=pj])
        var mq1 = Int(host_mapq[unsafe_offset=pj])
        var fl1 = Int(host_flag[unsafe_offset=pj]) | 1 | 64
        var sl1 = Int(host_sl[unsafe_offset=pj])
        var sr1 = Int(host_sr[unsafe_offset=pj])
        var nm1_bam = Int(host_nm[unsafe_offset=pj])
        var ind1 = host_indel[unsafe_offset=pj]
        var tid1 = -1
        if rid1 >= 0 and rid1 < len(rid_to_tid):
            tid1 = rid_to_tid[rid1]
        else:
            fl1 = fl1 | 4
        var qlen1 = Int(orig1_n[unsafe_offset=pj])
        var q1n = Int(qual1_n[unsafe_offset=pj])
        var n1len = Int(name1_n[unsafe_offset=pj])

        var r2i = n1 + pj
        var rid2 = Int(host_rid[unsafe_offset=r2i])
        var pos2 = Int(host_pos[unsafe_offset=r2i])
        var mq2 = Int(host_mapq[unsafe_offset=r2i])
        var fl2 = Int(host_flag[unsafe_offset=r2i]) | 1 | 128
        var sl2 = Int(host_sl[unsafe_offset=r2i])
        var sr2 = Int(host_sr[unsafe_offset=r2i])
        var nm2_bam = Int(host_nm[unsafe_offset=r2i])
        var ind2 = host_indel[unsafe_offset=r2i]
        var tid2 = -1
        if rid2 >= 0 and rid2 < len(rid_to_tid):
            tid2 = rid_to_tid[rid2]
        else:
            fl2 = fl2 | 4
        var qlen2 = Int(orig2_n[unsafe_offset=pj])
        var q2n = Int(qual2_n[unsafe_offset=pj])
        var n2len = Int(name2_n[unsafe_offset=pj])

        if tid1 < 0:
            fl2 = fl2 | 8
        if tid2 < 0:
            fl1 = fl1 | 8
        if (fl2 & 16) != 0 and (fl2 & 4) == 0:
            fl1 = fl1 | 32
        if (fl1 & 16) != 0 and (fl1 & 4) == 0:
            fl2 = fl2 | 32
        var ntid1 = -1
        var npos1 = -1
        var ntid2 = -1
        var npos2 = -1
        var tlen1 = 0
        var tlen2 = 0
        var rspan1 = _indel_ref_span(qlen1, sl1, sr1, ind1)
        var rspan2 = _indel_ref_span(qlen2, sl2, sr2, ind2)
        if tid1 >= 0:
            ntid2 = tid1
            npos2 = pos1
        if tid2 >= 0:
            ntid1 = tid2
            npos1 = pos2
        if fm_is_proper_fr_pair(
            tid1,
            pos1,
            fl1,
            sl1,
            sr1,
            qlen1,
            tid2,
            pos2,
            fl2,
            sl2,
            sr2,
            qlen2,
            fm_max_insert,
        ):
            fl1 = fl1 | 2
            fl2 = fl2 | 2
            ntid1 = tid1
            ntid2 = tid2
            npos1 = pos2
            npos2 = pos1
            var left = pos1 if pos1 <= pos2 else pos2
            var e1_end = pos1 + rspan1
            var e2_end = pos2 + rspan2
            var right = e1_end if e1_end >= e2_end else e2_end
            var tl = right - left
            if pos1 < pos2 or (pos1 == pos2 and (fl1 & 16) == 0):
                tlen1 = tl
                tlen2 = -tl
            else:
                tlen1 = -tl
                tlen2 = tl

        var rec_start1 = off
        off = _pack_bam_aln(
            bam_p,
            off,
            bam_cap,
            Int(name1_a[unsafe_offset=pj]),
            n1len,
            fl1,
            tid1,
            pos1,
            mq1,
            sl1,
            sr1,
            Int(orig1_a[unsafe_offset=pj]),
            qlen1,
            Int(qual1_a[unsafe_offset=pj]),
            q1n,
            ntid1,
            npos1,
            tlen1,
            nm1_bam,
            rg_addr,
            rg_n,
            ind1,
        )
        var rec_len1 = off - rec_start1
        var rec_start2 = off
        off = _pack_bam_aln(
            bam_p,
            off,
            bam_cap,
            Int(name2_a[unsafe_offset=pj]),
            n2len,
            fl2,
            tid2,
            pos2,
            mq2,
            sl2,
            sr2,
            Int(orig2_a[unsafe_offset=pj]),
            qlen2,
            Int(qual2_a[unsafe_offset=pj]),
            q2n,
            ntid2,
            npos2,
            tlen2,
            nm2_bam,
            rg_addr,
            rg_n,
            ind2,
        )
        var rec_len2 = off - rec_start2
        var i1 = base_reads + 2 * pj
        var i2 = i1 + 1
        var pid = UInt32((n_total + i1) // 2)
        var nm_sum = nm1_bam + nm2_bam
        if nm_sum < 0:
            nm_sum = 0
        if nm_sum > 255:
            nm_sum = 255
        var qscore1 = _picard_base_qual_score(Int(qual1_a[unsafe_offset=pj]), q1n)
        var qscore2 = _picard_base_qual_score(Int(qual2_a[unsafe_offset=pj]), q2n)
        var pscore: UInt32
        if tid1 >= 0 and tid2 >= 0:
            var qsum = qscore1 + qscore2
            if qsum > 0:
                pscore = UInt32(qsum)
            else:
                pscore = UInt32(((mq1 + mq2) << 8) | (255 - nm_sum))
        elif tid1 >= 0:
            if qscore1 > 0:
                pscore = UInt32(qscore1)
            else:
                pscore = UInt32((mq1 << 8) | (255 - nm_sum))
        elif tid2 >= 0:
            if qscore2 > 0:
                pscore = UInt32(qscore2)
            else:
                pscore = UInt32((mq2 << 8) | (255 - nm_sum))
        else:
            pscore = UInt32(0)
        var dhi1 = sentinel
        var dlo1 = UInt64(n_total + i1)
        var dhi2 = sentinel
        var dlo2 = UInt64(n_total + i2)
        if tid1 >= 0 or tid2 >= 0:
            var e1 = _pack_end(
                tid1,
                _unclipped5(fl1, pos1, sl1, sr1, qlen1, ind1),
                (fl1 >> 4) & 1,
            )
            var e2 = _pack_end(
                tid2,
                _unclipped5(fl2, pos2, sl2, sr2, qlen2, ind2),
                (fl2 >> 4) & 1,
            )
            if tid1 < 0:
                dhi2 = e2
                dlo2 = 0
            elif tid2 < 0:
                dhi1 = e1
                dlo1 = 0
            elif e1 <= e2:
                dhi1 = e1
                dlo1 = e2
                dhi2 = e1
                dlo2 = e2
            else:
                dhi1 = e2
                dlo1 = e1
                dhi2 = e2
                dlo2 = e1
        h_coord[unsafe_offset=i1] = _coord_key(tid1, pos1, i1)
        h_coord[unsafe_offset=i2] = _coord_key(tid2, pos2, i2)
        h_dhi[unsafe_offset=i1] = dhi1
        h_dhi[unsafe_offset=i2] = dhi2
        h_dlo[unsafe_offset=i1] = dlo1
        h_dlo[unsafe_offset=i2] = dlo2
        h_rec[unsafe_offset=i1] = (UInt64(n_batches) << 32) | UInt64(rec_start1)
        h_rec[unsafe_offset=i2] = (UInt64(n_batches) << 32) | UInt64(rec_start2)
        h_len[unsafe_offset=i1] = UInt32(rec_len1)
        h_len[unsafe_offset=i2] = UInt32(rec_len2)
        h_score[unsafe_offset=i1] = pscore
        h_score[unsafe_offset=i2] = pscore
        h_pair[unsafe_offset=i1] = pid
        h_pair[unsafe_offset=i2] = pid
        pj += 1
    if off != off_start + expected_bytes:
        raise Error("BAM parallel emit size mismatch")


def _hit_from_fm(
    index: FmIndex,
    name: String,
    align_seq: String,
    original_seq: String,
    rid: Int,
    start0: Int,
    mapq: Int,
    flag: Int,
    soft_l: Int,
    soft_r: Int,
    indel_spec: UInt32 = 0,
) raises -> LinearHit:
    var qlen = align_seq.byte_length()
    var emit = original_seq
    if emit.byte_length() == 0:
        emit = align_seq
    if rid < 0:
        return LinearHit(name, 4, "*", 0, 0, "*", emit, "*")
    var m = qlen - soft_l - soft_r
    if m < 1:
        return LinearHit(name, 4, "*", 0, 0, "*", emit, "*")
    var cigar = String("")
    if soft_l > 0:
        cigar = cigar + String(soft_l) + "S"
    var kind = Int(indel_spec >> 24)
    var d = Int((indel_spec >> 16) & 255)
    var split = Int(indel_spec & 65535)
    if kind == 1 and d >= 1 and split >= 1 and split + d < m:
        cigar = (
            cigar
            + String(split)
            + "M"
            + String(d)
            + "I"
            + String(m - split - d)
            + "M"
        )
    elif kind == 2 and d >= 1 and split >= 1 and split < m:
        cigar = (
            cigar
            + String(split)
            + "M"
            + String(d)
            + "D"
            + String(m - split)
            + "M"
        )
    else:
        cigar = cigar + String(m) + "M"
    if soft_r > 0:
        cigar = cigar + String(soft_r) + "S"
    if (flag & 16) != 0:
        emit = reverse_complement(emit)
    return LinearHit(
        name,
        flag,
        _canonical_contig(index.contig_name(rid)),
        start0 + 1,
        mapq,
        cigar,
        emit,
        "*",
    )


def map_fastq_fm_gpu(
    ref_fa: String,
    fq1: String,
    out_sam: String,
    device: String,
    fq2: String = "",
    bs_r1: String = "",
    bs_r2: String = "",
    bam_writer: String = "mojo",
    bam_threads: Int = 0,
    bam_level: Int = -1,
) raises -> Int:
    """FM-index GPU map: BWA-MEM-shaped exact seed + extend on .pac."""
    var prefix = fm_prefix_from_ref(ref_fa)
    var index = FmIndex()
    index.load(prefix)

    var resolved = select_device(device)
    var backend = probe_device_context(resolved)
    var target = kernel_target_label(resolved)
    print(
        "MojoLinear GPU-fm device=",
        resolved,
        " target=",
        target,
        " backend=",
        backend,
    )
    if not is_gpu_backend_label(backend):
        raise Error(
            "MojoLinear GPU-fm needs a DeviceContext accelerator backend, got "
            + backend
        )

    comptime if not has_accelerator():
        raise Error("map_fastq_fm_gpu requires accelerator build")
    else:
        from max.gpu import block_dim, block_idx, thread_idx
        from max.gpu.host import (
            DeviceBuffer,
            DeviceContext,
            DeviceEvent,
            DeviceFunction,
            DeviceStream,
            HostBuffer,
        )
        from std.memory import Pointer, unsafe_memcpy

        def copy_bytes_offset_kernel(
            dst: Pointer[UInt8, MutAnyOrigin],
            src: Pointer[UInt8, MutAnyOrigin],
            dst_off: Int64,
            n: Int64,
        ):
            var tid = Int64(block_idx.x * block_dim.x + thread_idx.x)
            if tid < n:
                dst[unsafe_offset=dst_off + tid] = src[unsafe_offset=tid]

        def upload_mmap_to_device[dst_origin: Origin](
            ctx: DeviceContext,
            dst: Pointer[UInt8, dst_origin],
            host_addr: Int,
            nbytes: Int,
            label: String,
        ) raises:
            if nbytes <= 0:
                return
            if host_addr == 0:
                raise Error("upload_mmap_to_device: null host mmap address")
            comptime CHUNK = 64 * 1024 * 1024
            comptime BLOCK = 256
            var off = 0
            var last_log = 0
            while off < nbytes:
                var n = nbytes - off
                if n > CHUNK:
                    n = CHUNK
                var host = ctx.enqueue_create_host_buffer[DType.uint8](n)
                var src = Pointer[UInt8, MutAnyOrigin](
                    unsafe_from_address=host_addr + off
                )
                unsafe_memcpy(dest=host.unsafe_ptr(), src=src, count=n)
                var stage = ctx.enqueue_create_buffer[DType.uint8](n)
                ctx.enqueue_copy(src_buf=host, dst_buf=stage)
                var grid = (n + BLOCK - 1) // BLOCK
                var dst_any = Pointer[UInt8, MutAnyOrigin](
                    unsafe_from_address=Int(dst)
                )
                ctx.enqueue_function[copy_bytes_offset_kernel](
                    dst_any,
                    stage.unsafe_ptr(),
                    Int64(off),
                    Int64(n),
                    grid_dim=grid,
                    block_dim=BLOCK,
                )
                ctx.synchronize()
                _ = host^
                _ = stage^
                off += n
                if off - last_log >= 1 << 30 or off == nbytes:
                    print(
                        "MojoLinear GPU-fm upload ",
                        label,
                        " ",
                        off,
                        "/",
                        nbytes,
                    )
                    last_log = off

        def pack_bases_kernel(
            bases: Pointer[UInt8, MutAnyOrigin],
            codes: Pointer[UInt8, MutAnyOrigin],
            n: Int64,
        ):
            var idx = Int64(block_idx.x * block_dim.x + thread_idx.x)
            if idx >= n:
                return
            var b = bases[unsafe_offset=idx]
            var code: UInt8 = 255
            if b == 65 or b == 97:
                code = 0
            elif b == 67 or b == 99:
                code = 1
            elif b == 71 or b == 103:
                code = 2
            elif b == 84 or b == 116:
                code = 3
            codes[unsafe_offset=idx] = code

        @inline(.always)
        def _fm_pac_base(pac: Pointer[UInt8, MutAnyOrigin], pos: Int64) -> Int64:
            return Int64(
                (pac[unsafe_offset=pos >> 2] >> UInt8(((~pos) & 3) << 1)) & 3
            )

        @inline(.always)
        def _fm_q_code(
            codes: Pointer[UInt8, MutAnyOrigin],
            q_base: Int64,
            qlen: Int64,
            is_rev: Int64,
            k: Int64,
        ) -> Int64:
            if is_rev == 0:
                return Int64(codes[unsafe_offset=q_base + k])
            var qr = Int64(codes[unsafe_offset=q_base + (qlen - 1 - k)])
            if qr <= 3:
                return 3 - qr
            return 4

        @inline(.always)
        def _fm_local_clip_1d_gpu(
            pac: Pointer[UInt8, MutAnyOrigin],
            codes: Pointer[UInt8, MutAnyOrigin],
            q_base: Int64,
            qlen: Int64,
            is_rev: Int64,
            bstart: Int64,
            coff: Int64,
            clen: Int64,
            sl0: Int64,
            sr0: Int64,
            budget: Int64,
            mut out_sl: Int64,
            mut out_sr: Int64,
            mut out_nm: Int64,
        ) -> Bool:
            """1D Kadane gapless local alignment (+1 match, -4 mismatch, T=30, alen>=30)."""
            var end_j = qlen - sr0
            if end_j - sl0 < 30:
                return False
            var cur_sc = Int64(0)
            var cur_l = sl0
            var best_sc = Int64(0)
            var best_l = sl0
            var best_r = sl0
            var j = sl0
            while j < end_j:
                var ppos = bstart + j
                var step = Int64(-4)
                if ppos >= coff and ppos < coff + clen:
                    var rb = _fm_pac_base(pac, ppos)
                    var qc = _fm_q_code(codes, q_base, qlen, is_rev, j)
                    if rb <= 3 and qc <= 3 and rb == qc:
                        step = 1
                if cur_sc <= 0:
                    cur_sc = step
                    cur_l = j
                else:
                    cur_sc += step
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    best_l = cur_l
                    best_r = j + 1
                j += 1
            var alen = best_r - best_l
            if best_sc < 30 or alen < 30:
                return False
            var nm_in = Int64(0)
            var k = best_l
            while k < best_r and nm_in <= budget:
                var pk = bstart + k
                if pk < coff or pk >= coff + clen:
                    nm_in += 1
                else:
                    var rbk = _fm_pac_base(pac, pk)
                    var qck = _fm_q_code(codes, q_base, qlen, is_rev, k)
                    if rbk > 3 or qck > 3 or rbk != qck:
                        nm_in += 1
                k += 1
            if nm_in > budget:
                return False
            out_sl = best_l
            out_sr = qlen - best_r
            out_nm = nm_in
            return True

        @inline(.always)
        def _fm_local_clip_1d_arr_gpu(
            pac: Pointer[UInt8, MutAnyOrigin],
            ref q_arr: Array[UInt8, 256],
            qlen: Int64,
            bstart: Int64,
            coff: Int64,
            clen: Int64,
            budget: Int64,
            mut out_sl: Int64,
            mut out_sr: Int64,
            mut out_nm: Int64,
        ) -> Bool:
            """1D Kadane gapless local alignment using cached query codes."""
            if qlen < 30:
                return False
            var cur_sc = Int64(0)
            var cur_l = Int64(0)
            var best_sc = Int64(0)
            var best_l = Int64(0)
            var best_r = Int64(0)
            var j = Int64(0)
            while j < qlen:
                var ppos = bstart + j
                var step = Int64(-4)
                if ppos >= coff and ppos < coff + clen:
                    var rb = _fm_pac_base(pac, ppos)
                    var qc = Int64(q_arr[j])
                    if rb <= 3 and qc <= 3 and rb == qc:
                        step = 1
                if cur_sc <= 0:
                    cur_sc = step
                    cur_l = j
                else:
                    cur_sc += step
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    best_l = cur_l
                    best_r = j + 1
                j += 1
            var alen = best_r - best_l
            if best_sc < 30 or alen < 30:
                return False
            var nm_in = Int64(0)
            var k = best_l
            while k < best_r and nm_in <= budget:
                var pk = bstart + k
                if pk < coff or pk >= coff + clen:
                    nm_in += 1
                else:
                    var rbk = _fm_pac_base(pac, pk)
                    var qck = Int64(q_arr[k])
                    if rbk > 3 or qck > 3 or rbk != qck:
                        nm_in += 1
                k += 1
            if nm_in > budget:
                return False
            out_sl = best_l
            out_sr = qlen - best_r
            out_nm = nm_in
            return True

        @inline(.always)
        def _fm_indel_pack_gpu(kind: Int64, d: Int64, split: Int64) -> UInt32:
            if kind <= 0 or d <= 0 or split <= 0:
                return UInt32(0)
            return (
                (UInt32(kind & 255) << 24)
                | (UInt32(d & 255) << 16)
                | UInt32(split & 65535)
            )

        @inline(.always)
        def _fm_align_score_gpu(
            alen: Int64,
            nm: Int64,
            sl: Int64,
            sr: Int64,
            indel_spec: UInt32,
        ) -> Int64:
            var clip_pen = (Int64(5) if sl > 0 else Int64(0)) + (
                Int64(5) if sr > 0 else Int64(0)
            )
            if indel_spec != 0:
                var kind = Int64(indel_spec >> 24)
                var d = Int64((indel_spec >> 16) & 255)
                if kind == 1:
                    return (alen - d) - 5 * nm - (6 + d) - clip_pen
                if kind == 2:
                    return alen - 5 * nm - (6 + d) - clip_pen
            return alen - 5 * nm - clip_pen

        @inline(.always)
        def _fm_shift_indel_cost(
            pac: Pointer[UInt8, MutAnyOrigin],
            codes: Pointer[UInt8, MutAnyOrigin],
            q_base: Int64,
            qlen: Int64,
            is_rev: Int64,
            ref_l: Int64,
            q_l: Int64,
            ref_r: Int64,
            q_r: Int64,
            n_cmp: Int64,
            gap_pen: Int64,
            mut out_split: Int64,
            mut out_subst_nm: Int64,
        ) -> Int64:
            out_split = 0
            out_subst_nm = n_cmp
            if n_cmp < 4:
                return Int64(999999)
            var tot_r = Int64(0)
            var delta = Int64(0)
            var min_delta = Int64(999999)
            var best_k = Int64(-1)
            var i = Int64(0)
            while i < n_cmp:
                var rl = _fm_pac_base(pac, ref_l + i)
                var ql = _fm_q_code(codes, q_base, qlen, is_rev, q_l + i)
                var rr = _fm_pac_base(pac, ref_r + i)
                var qr = _fm_q_code(codes, q_base, qlen, is_rev, q_r + i)
                var ml = Int64(1) if (rl > 3 or ql > 3 or rl != ql) else Int64(0)
                var mr = Int64(1) if (rr > 3 or qr > 3 or rr != qr) else Int64(0)
                tot_r += mr
                delta += ml - mr
                var k = i + 1
                if k >= 2 and k <= n_cmp - 2 and delta < min_delta:
                    min_delta = delta
                    best_k = k
                i += 1
            if best_k < 0:
                return Int64(999999)
            out_split = best_k
            out_subst_nm = tot_r + min_delta
            return out_subst_nm + gap_pen

        @inline(.always)
        def _fm_eval_indels(
            pac: Pointer[UInt8, MutAnyOrigin],
            codes: Pointer[UInt8, MutAnyOrigin],
            q_base: Int64,
            qlen: Int64,
            is_rev: Int64,
            coff: Int64,
            clen: Int64,
            base_local: Int64,
            q_off: Int64,
            sub_len: Int64,
            max_d: Int64,
            budget: Int64,
            mut best_score: Int64,
            mut best_subst_nm: Int64,
            mut best_local: Int64,
            mut best_indel: UInt32,
        ) -> Bool:
            var improved = False
            var bstart = coff + base_local
            var d = Int64(1)
            while d <= max_d:
                var gap_pen = Int64(2) + (d >> 2)
                var sp = Int64(0)
                var snm = Int64(0)
                if sub_len >= 24 and bstart >= coff and bstart + sub_len + d <= coff + clen:
                    var c1 = _fm_shift_indel_cost(
                        pac, codes, q_base, qlen, is_rev,
                        bstart, q_off, bstart + d, q_off, sub_len, gap_pen,
                        sp, snm,
                    )
                    if sp >= 2 and snm <= budget:
                        var ind1 = _fm_indel_pack_gpu(2, d, sp)
                        var sc1 = _fm_align_score_gpu(sub_len, snm, 0, 0, ind1)
                        if sc1 >= 30 and sc1 > best_score:
                            best_score = sc1
                            best_subst_nm = snm
                            best_local = base_local
                            best_indel = ind1
                            improved = True
                if (
                    sub_len >= 24
                    and base_local >= d
                    and bstart - d >= coff
                    and bstart + sub_len <= coff + clen
                ):
                    var c2 = _fm_shift_indel_cost(
                        pac, codes, q_base, qlen, is_rev,
                        bstart - d, q_off, bstart, q_off, sub_len, gap_pen,
                        sp, snm,
                    )
                    if sp >= 2 and snm <= budget:
                        var ind2 = _fm_indel_pack_gpu(2, d, sp)
                        var sc2 = _fm_align_score_gpu(sub_len, snm, 0, 0, ind2)
                        if sc2 >= 30 and sc2 > best_score:
                            best_score = sc2
                            best_subst_nm = snm
                            best_local = base_local - d
                            best_indel = ind2
                            improved = True
                var ins_len = sub_len - d
                if ins_len >= 24:
                    if bstart >= coff and bstart + ins_len <= coff + clen:
                        var c3 = _fm_shift_indel_cost(
                            pac, codes, q_base, qlen, is_rev,
                            bstart, q_off, bstart, q_off + d, ins_len, gap_pen,
                            sp, snm,
                        )
                        if sp >= 2 and snm <= budget:
                            var ind3 = _fm_indel_pack_gpu(1, d, sp)
                            var sc3 = _fm_align_score_gpu(sub_len, snm, 0, 0, ind3)
                            if sc3 >= 30 and sc3 > best_score:
                                best_score = sc3
                                best_subst_nm = snm
                                best_local = base_local
                                best_indel = ind3
                                improved = True
                    if bstart + d >= coff and bstart + d + ins_len <= coff + clen:
                        var c4 = _fm_shift_indel_cost(
                            pac, codes, q_base, qlen, is_rev,
                            bstart + d, q_off, bstart + d, q_off + d, ins_len, gap_pen,
                            sp, snm,
                        )
                        if sp >= 2 and snm <= budget:
                            var ind4 = _fm_indel_pack_gpu(1, d, sp)
                            var sc4 = _fm_align_score_gpu(sub_len, snm, 0, 0, ind4)
                            if sc4 >= 30 and sc4 > best_score:
                                best_score = sc4
                                best_subst_nm = snm
                                best_local = base_local + d
                                best_indel = ind4
                                improved = True
                if improved and best_subst_nm == 0:
                    break
                d += 1
            return improved

        @inline(.always)
        def _fm_pack_cand_meta_gpu(
            is_rev: Int64,
            sl: Int64,
            sr: Int64,
            nm: Int64,
            unique: Bool,
            truncated: Bool,
        ) -> UInt32:
            var slc = sl
            if slc < 0:
                slc = 0
            elif slc > 1023:
                slc = 1023
            var src = sr
            if src < 0:
                src = 0
            elif src > 1023:
                src = 1023
            var nmc = nm
            if nmc < 0:
                nmc = 0
            elif nmc > 255:
                nmc = 255
            var u = UInt32(1) if is_rev != 0 else UInt32(0)
            u |= UInt32(slc) << 1
            u |= UInt32(src) << 11
            u |= UInt32(nmc) << 21
            if unique:
                u |= UInt32(1) << 29
            if truncated:
                u |= UInt32(1) << 30
            return u

        @inline(.always)
        def _fm_record_cand_gpu(
            mut c_rid: Array[Int32, 8],
            mut c_pos: Array[UInt32, 8],
            mut c_sc: Array[Int16, 8],
            mut c_meta: Array[UInt32, 8],
            mut c_ind: Array[UInt32, 8],
            mut c_n: Int64,
            rid_v: Int64,
            pos_v: Int64,
            sc_v: Int64,
            meta_v: UInt32,
            ind_v: UInt32,
        ):
            if sc_v < 30 or rid_v < 0 or pos_v < 0:
                return
            var sc_clamped = sc_v
            if sc_clamped > 32767:
                sc_clamped = 32767
            elif sc_clamped < -32768:
                sc_clamped = -32768
            var sc16 = Int16(sc_clamped)
            var k = Int64(0)
            while k < c_n:
                if Int64(c_rid[k]) == rid_v:
                    var dp = pos_v - Int64(c_pos[k])
                    if dp < 0:
                        dp = -dp
                    if dp <= 32:
                        if sc16 > c_sc[k]:
                            c_pos[k] = UInt32(pos_v)
                            c_sc[k] = sc16
                            c_meta[k] = meta_v
                            c_ind[k] = ind_v
                        return
                k += 1
            if c_n < 8:
                c_rid[c_n] = Int32(rid_v)
                c_pos[c_n] = UInt32(pos_v)
                c_sc[c_n] = sc16
                c_meta[c_n] = meta_v
                c_ind[c_n] = ind_v
                c_n += 1
                return
            var min_k = Int64(0)
            var min_sc = c_sc[0]
            k = 1
            while k < 8:
                if c_sc[k] < min_sc:
                    min_sc = c_sc[k]
                    min_k = k
                k += 1
            if sc16 > min_sc:
                c_rid[min_k] = Int32(rid_v)
                c_pos[min_k] = UInt32(pos_v)
                c_sc[min_k] = sc16
                c_meta[min_k] = meta_v
                c_ind[min_k] = ind_v

        @inline(.always)
        def _fm_banded_sw_gpu(
            pac: Pointer[UInt8, MutAnyOrigin],
            codes: Pointer[UInt8, MutAnyOrigin],
            q_base: Int64,
            qlen: Int64,
            is_rev: Int64,
            coff: Int64,
            clen: Int64,
            base_local: Int64,
            budget: Int64,
            cur_score: Int64,
            mut out_pos: Int64,
            mut out_sl: Int64,
            mut out_sr: Int64,
            mut out_nm: Int64,
            mut out_indel: UInt32,
        ) -> Bool:
            if qlen <= 0 or qlen > 256 or clen <= 0:
                return False
            comptime SW_W = Int64(12)
            comptime SW_BW = 25
            comptime NEG_INF = Int64(-1000000)
            var q_arr = Array[UInt8, 256](fill=UInt8(4))
            var qi = Int64(0)
            while qi < qlen:
                q_arr[qi] = UInt8(_fm_q_code(codes, q_base, qlen, is_rev, qi))
                qi += 1
            var h_prev = Array[Int32, SW_BW](fill=Int32(0))
            var e_prev = Array[Int32, SW_BW](fill=Int32(-1000000))
            var h_cur = Array[Int32, SW_BW](fill=Int32(0))
            var e_cur = Array[Int32, SW_BW](fill=Int32(-1000000))
            var f_cur = Array[Int32, SW_BW](fill=Int32(-1000000))
            var tb_m = Array[UInt64, 256](fill=UInt64(0))
            var tb_e = Array[UInt32, 256](fill=UInt32(0))
            var tb_f = Array[UInt32, 256](fill=UInt32(0))

            var best_tot = NEG_INF
            var best_i = Int64(-1)
            var best_col = Int64(-1)

            var i = Int64(0)
            while i < qlen:
                var qc = Int64(q_arr[i])
                var m_row = UInt64(0)
                var e_row = UInt32(0)
                var f_row = UInt32(0)
                var end_bonus = Int64(5) if i == qlen - 1 else Int64(0)
                var start_bonus = Int64(5) if i == 0 else Int64(0)
                var col = Int64(0)
                while col < SW_BW:
                    var d = col - SW_W
                    var j = base_local + i + d
                    if j < 0 or j >= clen:
                        h_cur[col] = Int32(0)
                        e_cur[col] = Int32(-1000000)
                        f_cur[col] = Int32(-1000000)
                        col += 1
                        continue
                    var rb = _fm_pac_base(pac, coff + j)
                    var sub = Int64(1) if (rb <= 3 and qc <= 3 and rb == qc) else Int64(-4)
                    var e_val = NEG_INF
                    if i > 0 and col + 1 < SW_BW:
                        var e_open = Int64(h_prev[col + 1]) - 7
                        var e_ext = Int64(e_prev[col + 1]) - 1
                        if e_ext > e_open:
                            e_val = e_ext
                            e_row |= UInt32(1) << UInt32(col)
                        else:
                            e_val = e_open
                    e_cur[col] = Int32(e_val)
                    var f_val = NEG_INF
                    if col > 0 and j > 0:
                        var f_open = Int64(h_cur[col - 1]) - 7
                        var f_ext = Int64(f_cur[col - 1]) - 1
                        if f_ext > f_open:
                            f_val = f_ext
                            f_row |= UInt32(1) << UInt32(col)
                        else:
                            f_val = f_open
                    f_cur[col] = Int32(f_val)
                    var h_best = Int64(0)
                    var src = UInt64(0)
                    var h_start = start_bonus + sub
                    if h_start > 0:
                        h_best = h_start
                        src = UInt64(0)
                    if i > 0 and j > 0:
                        var h_diag = Int64(h_prev[col]) + sub
                        if h_diag > h_best:
                            h_best = h_diag
                            src = UInt64(1)
                    if e_val > h_best:
                        h_best = e_val
                        src = UInt64(2)
                    if f_val > h_best:
                        h_best = f_val
                        src = UInt64(3)
                    h_cur[col] = Int32(h_best)
                    m_row |= src << UInt64(col * 2)
                    if h_best > 0:
                        var tot = h_best + end_bonus
                        if tot > best_tot:
                            best_tot = tot
                            best_i = i
                            best_col = col
                    col += 1
                tb_m[i] = m_row
                tb_e[i] = e_row
                tb_f[i] = f_row
                var c2 = Int64(0)
                while c2 < SW_BW:
                    h_prev[c2] = h_cur[c2]
                    e_prev[c2] = e_cur[c2]
                    c2 += 1
                i += 1

            if best_i < 0 or (best_tot - 10) <= cur_score or (best_tot - 10) < 30:
                return False

            var ti = best_i
            var tcol = best_col
            var state = Int64(0)
            var cur_op = Int64(0)
            var cur_len = Int64(0)
            var n_indels = Int64(0)
            var ind_kind = Int64(0)
            var ind_len = Int64(0)
            var ind_q_start = Int64(0)
            var subst_nm = Int64(0)
            var start_i = best_i
            var start_j = base_local + best_i + (best_col - SW_W)
            var steps = Int64(0)
            var max_steps = qlen + Int64(SW_BW) + 4
            var ok_tb = False
            while steps < max_steps:
                steps += 1
                if ti < 0 or tcol < 0 or tcol >= SW_BW:
                    break
                var tj = base_local + ti + (tcol - SW_W)
                if state == 0:
                    var code = Int64((tb_m[ti] >> UInt64(tcol * 2)) & 3)
                    if code == 0 or code == 1:
                        if cur_op == 1 or cur_op == 2:
                            n_indels += 1
                            ind_kind = cur_op
                            ind_len = cur_len
                            ind_q_start = ti + 1
                            cur_op = 0
                            cur_len = 0
                        if tj < 0 or tj >= clen:
                            break
                        var rb_t = _fm_pac_base(pac, coff + tj)
                        var qc_t = Int64(q_arr[ti])
                        if rb_t > 3 or qc_t > 3 or rb_t != qc_t:
                            subst_nm += 1
                        start_i = ti
                        start_j = tj
                        if code == 0 or ti == 0 or tj == 0:
                            ok_tb = True
                            break
                        ti -= 1
                    elif code == 2:
                        state = 1
                    else:
                        state = 2
                elif state == 1:
                    if cur_op == 1:
                        cur_len += 1
                    else:
                        if cur_op == 2:
                            n_indels += 1
                            ind_kind = cur_op
                            ind_len = cur_len
                            ind_q_start = ti + 1
                        cur_op = 1
                        cur_len = 1
                    var ext_e = (tb_e[ti] >> UInt32(tcol)) & 1
                    ti -= 1
                    tcol += 1
                    if ext_e == 0:
                        state = 0
                else:
                    if cur_op == 2:
                        cur_len += 1
                    else:
                        if cur_op == 1:
                            n_indels += 1
                            ind_kind = cur_op
                            ind_len = cur_len
                            ind_q_start = ti + 1
                        cur_op = 2
                        cur_len = 1
                    var ext_f = (tb_f[ti] >> UInt32(tcol)) & 1
                    tcol -= 1
                    if ext_f == 0:
                        state = 0

            if not ok_tb:
                return False
            if cur_op == 1 or cur_op == 2:
                n_indels += 1
                ind_kind = cur_op
                ind_len = cur_len
                ind_q_start = start_i
            if n_indels > 1 or start_j < 0 or subst_nm > budget:
                return False
            var new_sl = start_i
            var new_sr = qlen - 1 - best_i
            if new_sl < 0 or new_sr < 0 or new_sl + new_sr >= qlen:
                return False
            var new_alen = qlen - new_sl - new_sr
            if new_alen < 30:
                return False
            var new_indel = UInt32(0)
            if n_indels == 1:
                var split = ind_q_start - new_sl
                if ind_len < 1 or ind_len > 12 or split < 1:
                    return False
                if ind_kind == 1 and split + ind_len >= new_alen:
                    return False
                if ind_kind == 2 and split >= new_alen:
                    return False
                new_indel = _fm_indel_pack_gpu(ind_kind, ind_len, split)
            var rspan = new_alen
            if n_indels == 1:
                if ind_kind == 1:
                    rspan = new_alen - ind_len
                elif ind_kind == 2:
                    rspan = new_alen + ind_len
            if start_j + rspan > clen:
                return False
            var exact_sc = _fm_align_score_gpu(new_alen, subst_nm, new_sl, new_sr, new_indel)
            if exact_sc < 30 or exact_sc <= cur_score:
                return False
            out_pos = start_j
            out_sl = new_sl
            out_sr = new_sr
            out_nm = subst_nm
            out_indel = new_indel
            return True

        def fm_seed_extend_kernel(
            bwt: Pointer[UInt32, MutAnyOrigin],
            sa: Pointer[UInt64, MutAnyOrigin],
            pac: Pointer[UInt8, MutAnyOrigin],
            contig_off: Pointer[UInt64, MutAnyOrigin],
            contig_len: Pointer[UInt32, MutAnyOrigin],
            n_contigs: Int64,
            primary: UInt64,
            seq_len: UInt64,
            l_pac: UInt64,
            l2_0: UInt64,
            l2_1: UInt64,
            l2_2: UInt64,
            l2_3: UInt64,
            l2_4: UInt64,
            sa_intv: Int64,
            n_sa: Int64,
            codes: Pointer[UInt8, MutAnyOrigin],
            read_lens: Pointer[UInt32, MutAnyOrigin],
            max_len: Int64,
            n_reads: Int64,
            seed_len: Int64,
            seed_stride: Int64,
            max_occ: Int64,
            max_diff: Int64,
            max_soft: Int64,
            max_adj: Int64,
            out_rid: Pointer[Int32, MutAnyOrigin],
            out_pos: Pointer[UInt32, MutAnyOrigin],
            out_mapq: Pointer[UInt32, MutAnyOrigin],
            out_flag: Pointer[Int32, MutAnyOrigin],
            out_sl: Pointer[UInt32, MutAnyOrigin],
            out_sr: Pointer[UInt32, MutAnyOrigin],
            out_nm: Pointer[UInt32, MutAnyOrigin],
            out_indel: Pointer[UInt32, MutAnyOrigin],
            cand_rid: Pointer[Int32, MutAnyOrigin],
            cand_pos: Pointer[UInt32, MutAnyOrigin],
            cand_score: Pointer[Int16, MutAnyOrigin],
            cand_meta: Pointer[UInt32, MutAnyOrigin],
            cand_indel: Pointer[UInt32, MutAnyOrigin],
            cand_n: Pointer[UInt8, MutAnyOrigin],
            save_topk: Int64,
        ):
            var rid = Int64(block_idx.x * block_dim.x + thread_idx.x)
            if rid >= n_reads:
                return
            out_rid[unsafe_offset=rid] = Int32(-1)
            out_pos[unsafe_offset=rid] = 0
            out_mapq[unsafe_offset=rid] = 0
            out_flag[unsafe_offset=rid] = Int32(4)
            out_sl[unsafe_offset=rid] = 0
            out_sr[unsafe_offset=rid] = 0
            out_nm[unsafe_offset=rid] = 0
            out_indel[unsafe_offset=rid] = UInt32(0)
            if save_topk != 0:
                cand_n[unsafe_offset=rid] = UInt8(0)
            var qlen = Int64(read_lens[unsafe_offset=rid])
            if qlen < seed_len:
                return
            var min_seed_alen = Int64(40) if qlen >= 60 else (Int64(30) if qlen >= 30 else qlen)
            var budget = max_diff
            if budget < 2:
                budget = 2
            var score_budget = (qlen - 30) // 5
            if score_budget > budget:
                budget = score_budget
            if budget > qlen // 2:
                budget = qlen // 2
            var clip_cap = max_soft
            if clip_cap > qlen // 4:
                clip_cap = qlen // 4
            var adj_cap = max_adj
            if adj_cap < 0:
                adj_cap = 0
            if adj_cap > 12:
                adj_cap = 12
            var q_base = rid * max_len
            var L2_0 = l2_0
            var L2_1 = l2_1
            var L2_2 = l2_2
            var L2_3 = l2_3
            var L2_4 = l2_4

            var best_score = Int64(-999999)
            var second_score = Int64(-999999)
            var best_nm = Int64(9999)
            var n_at_best = Int64(0)
            var best_rid = Int64(-1)
            var best_pos = Int64(0)
            var best_sl = Int64(0)
            var best_sr = Int64(0)
            var best_flag = Int64(0)
            var best_alen = Int64(0)
            var best_indel = UInt32(0)
            var best_unique = False
            var best_truncated = False
            var unique_low_nm_seen = False
            var unique_eval_count = Int64(0)
            var multi_eval_count = Int64(0)
            var best_rep_mlen = Int64(0)
            var best_rep_k: UInt64 = 0
            var best_rep_l: UInt64 = 0
            var best_rep_s = Int64(-1)
            var best_rep_e = Int64(-1)
            var c_rid = Array[Int32, 8](fill=Int32(-1))
            var c_pos = Array[UInt32, 8](fill=UInt32(0))
            var c_sc = Array[Int16, 8](fill=Int16(-32768))
            var c_meta = Array[UInt32, 8](fill=UInt32(0))
            var c_ind = Array[UInt32, 8](fill=UInt32(0))
            var c_n = Int64(0)

            # Unique SMEM: left-extend from each right endpoint until occ==1.
            # Multi-hit seeds use a separate budget and deferred repeat fallback.
            var e = seed_len - 1
            var in_rep_fallback = False
            var done_search = False
            while not done_search:
                var uk: UInt64 = 0
                var ul: UInt64 = 0
                var us = Int64(-1)
                var seed_e = e
                var found = False
                var seed_truncated = False
                if e >= qlen:
                    if best_rid < 0 and best_rep_mlen >= seed_len:
                        in_rep_fallback = True
                        uk = best_rep_k
                        ul = best_rep_k + UInt64(7)
                        if ul > best_rep_l:
                            ul = best_rep_l
                        us = best_rep_s
                        seed_e = best_rep_e
                        found = True
                        seed_truncated = True
                    elif best_rid >= 0 and second_score <= Int64(-999999) and best_rep_mlen >= 60:
                        in_rep_fallback = True
                        uk = best_rep_k
                        ul = best_rep_k + UInt64(3)
                        if ul > best_rep_l:
                            ul = best_rep_l
                        us = best_rep_s
                        seed_e = best_rep_e
                        found = True
                        seed_truncated = True
                    else:
                        done_search = True
                        break
                else:
                    var k: UInt64 = 0
                    var l = seq_len
                    var s = e
                    var last_k: UInt64 = 0
                    var last_l: UInt64 = 0
                    var last_s = Int64(-1)
                    while s >= 0:
                        var cc = Int64(codes[unsafe_offset=q_base + s])
                        if cc > 3:
                            break
                        var ok: UInt64 = 0
                        var ol: UInt64 = 0
                        var pass_i = Int64(0)
                        while pass_i < 2:
                            if pass_i == 0 and k == 0:
                                ok = 0
                                pass_i += 1
                                continue
                            var kv: UInt64 = l
                            if pass_i == 0:
                                kv = k - 1
                            var nocc: UInt64 = 0
                            var k_m = Int64(kv)
                            if k_m < 0:
                                nocc = 0
                            elif UInt64(k_m) == seq_len:
                                if cc == 0:
                                    nocc = L2_1 - L2_0
                                elif cc == 1:
                                    nocc = L2_2 - L2_1
                                elif cc == 2:
                                    nocc = L2_3 - L2_2
                                else:
                                    nocc = L2_4 - L2_3
                            else:
                                var kko = UInt64(k_m)
                                if kko >= primary:
                                    kko -= 1
                                var baseo = Int64((kko >> 7) << 4)
                                nocc = UInt64(bwt[unsafe_offset=baseo + cc * 2]) | (
                                    UInt64(bwt[unsafe_offset=baseo + cc * 2 + 1]) << 32
                                )
                                var po = baseo + 8
                                var endo = po + Int64(
                                    (
                                        (
                                            (kko >> 5)
                                            - ((kko & UInt64(0xFFFFFFFFFFFFFF80)) >> 5)
                                        )
                                        << 1
                                    )
                                )
                                while po < endo:
                                    var yo = (UInt64(bwt[unsafe_offset=po]) << 32) | UInt64(
                                        bwt[unsafe_offset=po + 1]
                                    )
                                    var ao: UInt64
                                    var bo: UInt64
                                    if (cc & 2) != 0:
                                        ao = yo
                                    else:
                                        ao = ~yo
                                    if (cc & 1) != 0:
                                        bo = yo
                                    else:
                                        bo = ~yo
                                    var yyo = (ao >> 1) & bo & UInt64(
                                        0x5555555555555555
                                    )
                                    yyo = (yyo & UInt64(0x3333333333333333)) + (
                                        (yyo >> 2) & UInt64(0x3333333333333333)
                                    )
                                    yyo = (
                                        (yyo + (yyo >> 4))
                                        & UInt64(0x0F0F0F0F0F0F0F0F)
                                    ) * UInt64(0x0101010101010101)
                                    nocc += yyo >> 56
                                    po += 2
                                var bitso = Int64(((~Int64(kko)) & 31) << 1)
                                var masko: UInt64 = UInt64(0xFFFFFFFFFFFFFFFF)
                                if bitso > 0 and bitso < 64:
                                    masko = ~((UInt64(1) << UInt64(bitso)) - 1)
                                var y5 = (
                                    (UInt64(bwt[unsafe_offset=po]) << 32) | UInt64(bwt[unsafe_offset=po + 1])
                                ) & masko
                                var a5: UInt64
                                var b6: UInt64
                                if (cc & 2) != 0:
                                    a5 = y5
                                else:
                                    a5 = ~y5
                                if (cc & 1) != 0:
                                    b6 = y5
                                else:
                                    b6 = ~y5
                                var yy5 = (a5 >> 1) & b6 & UInt64(
                                    0x5555555555555555
                                )
                                yy5 = (yy5 & UInt64(0x3333333333333333)) + (
                                    (yy5 >> 2) & UInt64(0x3333333333333333)
                                )
                                yy5 = (
                                    (yy5 + (yy5 >> 4)) & UInt64(0x0F0F0F0F0F0F0F0F)
                                ) * UInt64(0x0101010101010101)
                                nocc += yy5 >> 56
                                if cc == 0:
                                    nocc -= UInt64((~Int64(kko)) & 31)

                            if pass_i == 0:
                                if Int64(k) == 0:
                                    ok = 0
                                else:
                                    ok = nocc
                            else:
                                ol = nocc
                            pass_i += 1
                        var Lc: UInt64 = L2_0
                        if cc == 1:
                            Lc = L2_1
                        elif cc == 2:
                            Lc = L2_2
                        elif cc == 3:
                            Lc = L2_3
                        k = Lc + ok + 1
                        l = Lc + ol
                        if k > l:
                            break
                        var occ_n = Int64(l - k + 1)
                        var mlen = e - s + 1
                        if occ_n == 1 and mlen >= seed_len:
                            uk = k
                            ul = l
                            us = s
                            found = True
                            break
                        if occ_n >= 1 and occ_n <= 8 and mlen >= seed_len:
                            last_k = k
                            last_l = l
                            last_s = s
                        elif occ_n >= 9 and occ_n <= 32 and mlen >= 24:
                            last_k = k
                            last_l = l
                            last_s = s
                        if mlen >= seed_len and occ_n > 32 and mlen > best_rep_mlen:
                            best_rep_mlen = mlen
                            best_rep_k = k
                            best_rep_l = l
                            best_rep_s = s
                            best_rep_e = e
                        if mlen >= 40 and last_s >= 0:
                            break
                        s -= 1
                    if not found and last_s >= 0:
                        uk = last_k
                        ul = last_l
                        us = last_s
                        found = True
                if found:
                    var seed_unique = ul == uk
                    var hi = uk
                    while hi <= ul:
                        # SA lookup of interval member hi
                        var kk = hi
                        var sa_v: UInt64 = 0
                        var smask = UInt64(sa_intv - 1)
                        var sa_ok = True
                        while (kk & smask) != 0:
                            sa_v += 1
                            if kk == primary:
                                kk = 0
                                break
                            var xpsi = kk
                            if kk > primary:
                                xpsi -= 1
                            var bi = Int64(xpsi)
                            var bidx = ((bi >> 7) << 4) + 8 + ((bi & 0x7F) >> 4)
                            var w = bwt[unsafe_offset=bidx]
                            var cc = Int64((w >> UInt32(((~bi) & 15) << 1)) & 3)
                            var kv = kk

                            var nocc: UInt64 = 0
                            var k_m = Int64(kv)
                            if k_m < 0:
                                nocc = 0
                            elif UInt64(k_m) == seq_len:
                                if cc == 0:
                                    nocc = L2_1 - L2_0
                                elif cc == 1:
                                    nocc = L2_2 - L2_1
                                elif cc == 2:
                                    nocc = L2_3 - L2_2
                                else:
                                    nocc = L2_4 - L2_3
                            else:
                                var kko = UInt64(k_m)
                                if kko >= primary:
                                    kko -= 1
                                var baseo = Int64((kko >> 7) << 4)
                                nocc = UInt64(bwt[unsafe_offset=baseo + cc * 2]) | (
                                    UInt64(bwt[unsafe_offset=baseo + cc * 2 + 1]) << 32
                                )
                                var po = baseo + 8
                                var endo = po + Int64(
                                    (
                                        (
                                            (kko >> 5)
                                            - ((kko & UInt64(0xFFFFFFFFFFFFFF80)) >> 5)
                                        )
                                        << 1
                                    )
                                )
                                while po < endo:
                                    var yo = (UInt64(bwt[unsafe_offset=po]) << 32) | UInt64(
                                        bwt[unsafe_offset=po + 1]
                                    )
                                    var ao: UInt64
                                    var bo: UInt64
                                    if (cc & 2) != 0:
                                        ao = yo
                                    else:
                                        ao = ~yo
                                    if (cc & 1) != 0:
                                        bo = yo
                                    else:
                                        bo = ~yo
                                    var yyo = (ao >> 1) & bo & UInt64(
                                        0x5555555555555555
                                    )
                                    yyo = (yyo & UInt64(0x3333333333333333)) + (
                                        (yyo >> 2) & UInt64(0x3333333333333333)
                                    )
                                    yyo = (
                                        (yyo + (yyo >> 4))
                                        & UInt64(0x0F0F0F0F0F0F0F0F)
                                    ) * UInt64(0x0101010101010101)
                                    nocc += yyo >> 56
                                    po += 2
                                var bitso = Int64(((~Int64(kko)) & 31) << 1)
                                var masko: UInt64 = UInt64(0xFFFFFFFFFFFFFFFF)
                                if bitso > 0 and bitso < 64:
                                    masko = ~((UInt64(1) << UInt64(bitso)) - 1)
                                var y5 = (
                                    (UInt64(bwt[unsafe_offset=po]) << 32) | UInt64(bwt[unsafe_offset=po + 1])
                                ) & masko
                                var a5: UInt64
                                var b6: UInt64
                                if (cc & 2) != 0:
                                    a5 = y5
                                else:
                                    a5 = ~y5
                                if (cc & 1) != 0:
                                    b6 = y5
                                else:
                                    b6 = ~y5
                                var yy5 = (a5 >> 1) & b6 & UInt64(
                                    0x5555555555555555
                                )
                                yy5 = (yy5 & UInt64(0x3333333333333333)) + (
                                    (yy5 >> 2) & UInt64(0x3333333333333333)
                                )
                                yy5 = (
                                    (yy5 + (yy5 >> 4)) & UInt64(0x0F0F0F0F0F0F0F0F)
                                ) * UInt64(0x0101010101010101)
                                nocc += yy5 >> 56
                                if cc == 0:
                                    nocc -= UInt64((~Int64(kko)) & 31)

                            var Lc2: UInt64 = L2_0
                            if cc == 1:
                                Lc2 = L2_1
                            elif cc == 2:
                                Lc2 = L2_2
                            elif cc == 3:
                                Lc2 = L2_3
                            kk = Lc2 + nocc
                        var sidx = Int64(kk // UInt64(sa_intv))
                        if sidx <= 0 or sidx >= n_sa:
                            sa_ok = False
                        var sa_pos = sa_v
                        if sa_ok:
                            sa_pos = sa_v + sa[unsafe_offset=sidx - 1]
                        if sa_ok:
                            var is_rev = Int64(0)
                            var b0 = Int64(0)
                            var plen = seed_e - us + 1
                            if sa_pos < l_pac:
                                b0 = Int64(sa_pos) - us
                                is_rev = 0
                            else:
                                var seed_end = sa_pos + UInt64(plen) - 1
                                if seed_end >= l_pac * 2:
                                    sa_ok = False
                                else:
                                    var fp_end = Int64(l_pac * 2 - 1 - sa_pos)
                                    var fp_start = fp_end - (plen - 1)
                                    b0 = fp_start - (qlen - 1 - seed_e)
                                    is_rev = 1
                            if sa_ok:
                                # Evaluate adj==0 directly; indels are handled by _fm_eval_indels.
                                var bstart = b0
                                var probe = bstart
                                if probe < 0:
                                    probe = 0
                                if UInt64(probe) >= l_pac:
                                    probe = Int64(l_pac) - 1
                                var lo = Int64(0)
                                var hi2 = n_contigs
                                var crid = Int64(-1)
                                while lo < hi2:
                                    var mid = (lo + hi2) // 2
                                    var off = Int64(contig_off[unsafe_offset=mid])
                                    var ln = Int64(contig_len[unsafe_offset=mid])
                                    if probe < off:
                                        hi2 = mid
                                    elif probe >= off + ln:
                                        lo = mid + 1
                                    else:
                                        crid = mid
                                        break
                                if crid >= 0:
                                    var coff = Int64(contig_off[unsafe_offset=crid])
                                    var clen = Int64(contig_len[unsafe_offset=crid])
                                    var local = bstart - coff
                                    var same_best_locus = False
                                    if crid == best_rid:
                                        var d_same = (local + best_sl) - best_pos
                                        if d_same < 0:
                                            d_same = -d_same
                                        var d_raw = local - best_pos
                                        if d_raw < 0:
                                            d_raw = -d_raw
                                        if d_same <= 2 or d_raw <= 2:
                                            same_best_locus = True
                                    if same_best_locus:
                                        if seed_unique and (not seed_truncated):
                                            best_unique = True
                                            best_truncated = False
                                            if best_nm <= 2 and best_alen >= qlen - 4 and best_indel == 0:
                                                unique_low_nm_seen = True
                                    else:
                                        var allow_eval = False
                                        if seed_unique and (not seed_truncated):
                                            if unique_eval_count < 24:
                                                unique_eval_count += 1
                                                allow_eval = True
                                        elif seed_truncated:
                                            allow_eval = True
                                        else:
                                            var multi_cap = Int64(8) if (best_unique and best_score >= qlen - 15) else Int64(24)
                                            if multi_eval_count < multi_cap:
                                                multi_eval_count += 1
                                                allow_eval = True
                                        if allow_eval:
                                            var sl0 = Int64(0)
                                            var sr0 = Int64(0)
                                            if local < 0:
                                                sl0 = -local
                                            if local + qlen > clen:
                                                sr0 = local + qlen - clen
                                            if (
                                                sl0 + sr0 < qlen
                                                and sl0 <= qlen // 2
                                                and sr0 <= qlen // 2
                                            ):
                                                var end_j = qlen - sr0
                                                var head_end = sl0 + 30
                                                if head_end > end_j:
                                                    head_end = end_j
                                                var tail_start = end_j - 30
                                                if tail_start < sl0:
                                                    tail_start = sl0
                                                var nm_all = Int64(0)
                                                var head_mm = Int64(0)
                                                var tail_mm = Int64(0)
                                                var j = sl0
                                                while j < end_j:
                                                    var ppos = bstart + j
                                                    var rb = _fm_pac_base(pac, ppos)
                                                    var qc = _fm_q_code(codes, q_base, qlen, is_rev, j)
                                                    if rb > 3 or qc > 3 or rb != qc:
                                                        nm_all += 1
                                                        if j < head_end:
                                                            head_mm += 1
                                                        if j >= tail_start:
                                                            tail_mm += 1
                                                        if (
                                                            j >= head_end
                                                            and head_mm > 4
                                                            and nm_all > budget
                                                            and j < tail_start
                                                        ):
                                                            j = tail_start
                                                            continue
                                                    j += 1
                                                if (
                                                    seed_unique
                                                    and (not seed_truncated)
                                                    and sl0 == 0
                                                    and sr0 == 0
                                                    and nm_all == 0
                                                ):
                                                    out_rid[unsafe_offset=rid] = Int32(crid)
                                                    out_pos[unsafe_offset=rid] = UInt32(local)
                                                    out_mapq[unsafe_offset=rid] = UInt32(60)
                                                    out_flag[unsafe_offset=rid] = Int32(is_rev * 16)
                                                    out_sl[unsafe_offset=rid] = UInt32(0)
                                                    out_sr[unsafe_offset=rid] = UInt32(0)
                                                    out_nm[unsafe_offset=rid] = UInt32(0)
                                                    out_indel[unsafe_offset=rid] = UInt32(0)
                                                    if save_topk != 0:
                                                        var cb0 = rid * 8
                                                        cand_rid[unsafe_offset=cb0] = Int32(crid)
                                                        cand_pos[unsafe_offset=cb0] = UInt32(local)
                                                        cand_score[unsafe_offset=cb0] = Int16(qlen if qlen <= 32767 else 32767)
                                                        cand_meta[unsafe_offset=cb0] = _fm_pack_cand_meta_gpu(is_rev, 0, 0, 0, True, False)
                                                        cand_indel[unsafe_offset=cb0] = UInt32(0)
                                                        cand_n[unsafe_offset=rid] = UInt8(1)
                                                    return
                                                # Candidate 1: gapless (BWA-MEM -T 30 raw score floor).
                                                var alen0 = qlen - sl0 - sr0
                                                if nm_all <= budget and alen0 >= min_seed_alen and (alen0 - 5 * nm_all) >= 30:
                                                    var sc_g = _fm_align_score_gpu(alen0, nm_all, sl0, sr0, UInt32(0))
                                                    if save_topk != 0:
                                                        _fm_record_cand_gpu(
                                                            c_rid, c_pos, c_sc, c_meta, c_ind, c_n,
                                                            crid, local + sl0, sc_g,
                                                            _fm_pack_cand_meta_gpu(is_rev, sl0, sr0, nm_all, seed_unique, seed_truncated),
                                                            UInt32(0),
                                                        )
                                                    if seed_unique and (not seed_truncated) and nm_all <= 2 and alen0 >= qlen - 4:
                                                        unique_low_nm_seen = True
                                                    var cand_pos_g = local + sl0
                                                    var dpos_g = cand_pos_g - best_pos
                                                    if dpos_g < 0:
                                                        dpos_g = -dpos_g
                                                    if sc_g > best_score:
                                                        if best_rid >= 0 and (crid != best_rid or dpos_g > 8):
                                                            second_score = best_score
                                                        best_score = sc_g
                                                        best_nm = nm_all
                                                        n_at_best = 1
                                                        best_rid = crid
                                                        best_pos = cand_pos_g
                                                        best_sl = sl0
                                                        best_sr = sr0
                                                        best_alen = alen0
                                                        best_indel = UInt32(0)
                                                        best_unique = seed_unique
                                                        best_truncated = seed_truncated
                                                        best_flag = is_rev * 16
                                                    elif sc_g == best_score and (crid != best_rid or dpos_g > 8):
                                                        if (not seed_truncated) and best_truncated:
                                                            best_truncated = False
                                                            best_nm = nm_all
                                                            n_at_best = 1
                                                            best_rid = crid
                                                            best_pos = cand_pos_g
                                                            best_sl = sl0
                                                            best_sr = sr0
                                                            best_alen = alen0
                                                            best_indel = UInt32(0)
                                                            best_unique = seed_unique
                                                            best_flag = is_rev * 16
                                                        else:
                                                            n_at_best += 1
                                                    elif sc_g < best_score and sc_g > second_score and (crid != best_rid or dpos_g > 8):
                                                        second_score = sc_g
                                                # Candidate 2: 1D local soft-clip (catches 15-22 bp adapters even when nm_all <= budget).
                                                if nm_all >= 2:
                                                    var c_sl = sl0
                                                    var c_sr = sr0
                                                    var c_nm = nm_all
                                                    var clip_ok = _fm_local_clip_1d_gpu(
                                                        pac, codes, q_base, qlen, is_rev,
                                                        bstart, coff, clen, sl0, sr0, budget,
                                                        c_sl, c_sr, c_nm,
                                                    )
                                                    var c_alen = qlen - c_sl - c_sr
                                                    if clip_ok and c_nm <= budget and c_alen >= min_seed_alen and (c_alen - 5 * c_nm) >= 30:
                                                        var sc_c = _fm_align_score_gpu(c_alen, c_nm, c_sl, c_sr, UInt32(0))
                                                        if save_topk != 0:
                                                            _fm_record_cand_gpu(
                                                                c_rid, c_pos, c_sc, c_meta, c_ind, c_n,
                                                                crid, local + c_sl, sc_c,
                                                                _fm_pack_cand_meta_gpu(is_rev, c_sl, c_sr, c_nm, seed_unique, seed_truncated),
                                                                UInt32(0),
                                                            )
                                                        var cand_pos_c = local + c_sl
                                                        var dpos_c = cand_pos_c - best_pos
                                                        if dpos_c < 0:
                                                            dpos_c = -dpos_c
                                                        if sc_c > best_score:
                                                            if best_rid >= 0 and (crid != best_rid or dpos_c > 8):
                                                                second_score = best_score
                                                            best_score = sc_c
                                                            best_nm = c_nm
                                                            n_at_best = 1
                                                            best_rid = crid
                                                            best_pos = cand_pos_c
                                                            best_sl = c_sl
                                                            best_sr = c_sr
                                                            best_alen = c_alen
                                                            best_indel = UInt32(0)
                                                            best_unique = seed_unique
                                                            best_truncated = seed_truncated
                                                            best_flag = is_rev * 16
                                                        elif sc_c == best_score and (crid != best_rid or dpos_c > 8):
                                                            if (not seed_truncated) and best_truncated:
                                                                best_truncated = False
                                                                best_nm = c_nm
                                                                n_at_best = 1
                                                                best_rid = crid
                                                                best_pos = cand_pos_c
                                                                best_sl = c_sl
                                                                best_sr = c_sr
                                                                best_alen = c_alen
                                                                best_indel = UInt32(0)
                                                                best_unique = seed_unique
                                                                best_flag = is_rev * 16
                                                            else:
                                                                n_at_best += 1
                                                        elif sc_c < best_score and sc_c > second_score and (crid != best_rid or dpos_c > 8):
                                                            second_score = sc_c
                                                # Candidate 3: gapped I/D indel evaluation (head/tail 30 bp trigger catches middle indels).
                                                if nm_all >= 3 and (head_mm <= 4 or tail_mm <= 4):
                                                    var ind_sc = best_score
                                                    var ind_snm = Int64(0)
                                                    var ind_local = local
                                                    var ind_spec = UInt32(0)
                                                    if _fm_eval_indels(
                                                        pac, codes, q_base, qlen, is_rev,
                                                        coff, clen, local, 0, qlen, 12, budget,
                                                        ind_sc, ind_snm, ind_local, ind_spec,
                                                    ):
                                                        if save_topk != 0:
                                                            _fm_record_cand_gpu(
                                                                c_rid, c_pos, c_sc, c_meta, c_ind, c_n,
                                                                crid, ind_local, ind_sc,
                                                                _fm_pack_cand_meta_gpu(is_rev, 0, 0, ind_snm, seed_unique, seed_truncated),
                                                                ind_spec,
                                                            )
                                                        var dpos_i = ind_local - best_pos
                                                        if dpos_i < 0:
                                                            dpos_i = -dpos_i
                                                        if best_rid >= 0 and (crid != best_rid or dpos_i > 8):
                                                            second_score = best_score
                                                        best_score = ind_sc
                                                        best_nm = ind_snm
                                                        n_at_best = 1
                                                        best_rid = crid
                                                        best_pos = ind_local
                                                        best_sl = 0
                                                        best_sr = 0
                                                        best_alen = qlen
                                                        best_indel = ind_spec
                                                        best_unique = seed_unique
                                                        best_truncated = seed_truncated
                                                        best_flag = is_rev * 16
                        hi += 1
                if in_rep_fallback:
                    done_search = True
                else:
                    var step = seed_stride
                    if unique_low_nm_seen and second_score > Int64(-999999):
                        var jump = qlen // 3
                        if jump > step:
                            step = jump
                    elif (unique_low_nm_seen or best_score >= qlen - 30) and step < 16:
                        step = 16
                    e += step

            if best_rid >= 0:
                var mq_i: Int64
                if best_truncated or n_at_best > 1 or (
                    second_score >= best_score and second_score > Int64(-999999)
                ):
                    mq_i = 0
                elif second_score <= Int64(-999999):
                    if best_unique and best_alen >= 100 and best_score >= best_alen - 25:
                        mq_i = 60
                    elif best_unique and best_alen >= 60 and best_score * 10 >= best_alen * 7:
                        mq_i = 45
                    elif best_alen >= 60 and best_score >= best_alen - 25:
                        mq_i = 35
                    elif best_alen >= 45 and best_score >= 50:
                        mq_i = 20
                    else:
                        mq_i = (best_score - 30) // 2
                        if mq_i < 0:
                            mq_i = 0
                        elif mq_i > 12:
                            mq_i = 12
                    if (not best_unique) and best_rep_mlen >= 50 and mq_i > 15:
                        mq_i = 15
                else:
                    var sdiff = best_score - second_score
                    mq_i = sdiff * 3
                    if (not best_unique) and sdiff < 20 and mq_i > 40:
                        mq_i = 40
                    if (best_alen < 100 or best_score < best_alen - 25) and mq_i > 50:
                        mq_i = 50
                    if best_score * 10 < best_alen * 6 and mq_i > 40:
                        mq_i = 40
                    if mq_i > 60:
                        mq_i = 60
                out_rid[unsafe_offset=rid] = Int32(best_rid)
                out_pos[unsafe_offset=rid] = UInt32(best_pos)
                out_mapq[unsafe_offset=rid] = UInt32(mq_i)
                out_flag[unsafe_offset=rid] = Int32(best_flag)
                out_sl[unsafe_offset=rid] = UInt32(best_sl)
                out_sr[unsafe_offset=rid] = UInt32(best_sr)
                out_nm[unsafe_offset=rid] = UInt32(best_nm)
                out_indel[unsafe_offset=rid] = best_indel
            if save_topk != 0:
                var cb = rid * 8
                var ck = Int64(0)
                while ck < c_n:
                    cand_rid[unsafe_offset=cb + ck] = c_rid[ck]
                    cand_pos[unsafe_offset=cb + ck] = c_pos[ck]
                    cand_score[unsafe_offset=cb + ck] = c_sc[ck]
                    cand_meta[unsafe_offset=cb + ck] = c_meta[ck]
                    cand_indel[unsafe_offset=cb + ck] = c_ind[ck]
                    ck += 1
                cand_n[unsafe_offset=rid] = UInt8(c_n)

        @inline(.always)
        def _fm_mspan_gpu(
            qlen: Int64,
            sl: Int64,
            sr: Int64,
            indel_spec: UInt32,
        ) -> Int64:
            var slv = sl
            var srv = sr
            if slv < 0:
                slv = 0
            if srv < 0:
                srv = 0
            if slv + srv >= qlen:
                return qlen
            var mid = qlen - slv - srv
            if indel_spec != 0:
                var kind = Int64(indel_spec >> 24)
                var d = Int64((indel_spec >> 16) & 255)
                var sp = Int64(indel_spec & 65535)
                if kind == 1 and d >= 1 and sp >= 1 and sp + d < mid:
                    return mid - d
                if kind == 2 and d >= 1 and sp >= 1 and sp < mid:
                    return mid + d
            return mid

        @inline(.always)
        def _fm_isize_gpu(
            pos1: Int64,
            qlen1: Int64,
            sl1: Int64,
            sr1: Int64,
            indel1: UInt32,
            pos2: Int64,
            qlen2: Int64,
            sl2: Int64,
            sr2: Int64,
            indel2: UInt32,
        ) -> Int64:
            if pos1 <= pos2:
                return pos2 + _fm_mspan_gpu(qlen2, sl2, sr2, indel2) - pos1
            return pos1 + _fm_mspan_gpu(qlen1, sl1, sr1, indel1) - pos2

        @inline(.always)
        def _fm_proper_fr_vals_gpu(
            rid1: Int64,
            pos1: Int64,
            fl1: Int64,
            sl1: Int64,
            sr1: Int64,
            indel1: UInt32,
            qlen1: Int64,
            rid2: Int64,
            pos2: Int64,
            fl2: Int64,
            sl2: Int64,
            sr2: Int64,
            indel2: UInt32,
            qlen2: Int64,
            max_insert: Int64,
        ) -> Bool:
            if rid1 < 0 or rid2 < 0 or rid1 != rid2:
                return False
            if (fl1 & 4) != 0 or (fl2 & 4) != 0:
                return False
            var rev1 = (fl1 & 16) != 0
            var rev2 = (fl2 & 16) != 0
            if rev1 == rev2:
                return False
            var pf: Int64
            var slf: Int64
            var spanf: Int64
            var pr: Int64
            var srr: Int64
            var spanr: Int64
            if not rev1:
                pf = pos1
                slf = sl1 if sl1 > 0 else Int64(0)
                spanf = _fm_mspan_gpu(qlen1, sl1, sr1, indel1)
                pr = pos2
                srr = sr2 if sr2 > 0 else Int64(0)
                spanr = _fm_mspan_gpu(qlen2, sl2, sr2, indel2)
            else:
                pf = pos2
                slf = sl2 if sl2 > 0 else Int64(0)
                spanf = _fm_mspan_gpu(qlen2, sl2, sr2, indel2)
                pr = pos1
                srr = sr1 if sr1 > 0 else Int64(0)
                spanr = _fm_mspan_gpu(qlen1, sl1, sr1, indel1)
            var endf = pf + spanf
            var endr = pr + spanr
            var orient_ok = False
            if pf <= pr:
                orient_ok = True
            elif (
                pf > pr
                and pf < endr
                and pf - slf <= pr + 10
                and endf <= endr + srr + 10
            ):
                orient_ok = True
            if not orient_ok:
                return False
            var left = pf if pf <= pr else pr
            var right = endf if endf >= endr else endr
            var isz = right - left
            return isz >= 0 and isz <= max_insert

        @inline(.always)
        def _fm_proper_fr_idx_gpu(
            i1: Int64,
            i2: Int64,
            max_insert: Int64,
            out_rid: Pointer[Int32, MutAnyOrigin],
            out_pos: Pointer[UInt32, MutAnyOrigin],
            out_flag: Pointer[Int32, MutAnyOrigin],
            out_sl: Pointer[UInt32, MutAnyOrigin],
            out_sr: Pointer[UInt32, MutAnyOrigin],
            out_indel: Pointer[UInt32, MutAnyOrigin],
            read_lens: Pointer[UInt32, MutAnyOrigin],
        ) -> Bool:
            return _fm_proper_fr_vals_gpu(
                Int64(out_rid[unsafe_offset=i1]),
                Int64(out_pos[unsafe_offset=i1]),
                Int64(out_flag[unsafe_offset=i1]),
                Int64(out_sl[unsafe_offset=i1]),
                Int64(out_sr[unsafe_offset=i1]),
                out_indel[unsafe_offset=i1],
                Int64(read_lens[unsafe_offset=i1]),
                Int64(out_rid[unsafe_offset=i2]),
                Int64(out_pos[unsafe_offset=i2]),
                Int64(out_flag[unsafe_offset=i2]),
                Int64(out_sl[unsafe_offset=i2]),
                Int64(out_sr[unsafe_offset=i2]),
                out_indel[unsafe_offset=i2],
                Int64(read_lens[unsafe_offset=i2]),
                max_insert,
            )

        def _fm_try_rescue_pair(
            pac: Pointer[UInt8, MutAnyOrigin],
            contig_off: Pointer[UInt64, MutAnyOrigin],
            contig_len: Pointer[UInt32, MutAnyOrigin],
            n_contigs: Int64,
            l_pac: UInt64,
            codes: Pointer[UInt8, MutAnyOrigin],
            read_lens: Pointer[UInt32, MutAnyOrigin],
            max_len: Int64,
            window: Int64,
            max_diff: Int64,
            max_soft: Int64,
            max_insert: Int64,
            src: Int64,
            dst: Int64,
            discordant: Bool,
            wgbs_mode: Int64,
            out_rid: Pointer[Int32, MutAnyOrigin],
            out_pos: Pointer[UInt32, MutAnyOrigin],
            out_mapq: Pointer[UInt32, MutAnyOrigin],
            out_flag: Pointer[Int32, MutAnyOrigin],
            out_sl: Pointer[UInt32, MutAnyOrigin],
            out_sr: Pointer[UInt32, MutAnyOrigin],
            out_nm: Pointer[UInt32, MutAnyOrigin],
            out_indel: Pointer[UInt32, MutAnyOrigin],
        ) -> Bool:
            var old_dst_nm = Int64(out_nm[unsafe_offset=dst])
            var old_dst_mq = Int64(out_mapq[unsafe_offset=dst])
            var old_dst_sl = Int64(out_sl[unsafe_offset=dst])
            var old_dst_sr = Int64(out_sr[unsafe_offset=dst])
            var old_dst_indel = out_indel[unsafe_offset=dst]
            var crid = Int64(out_rid[unsafe_offset=src])
            if crid < 0 or crid >= n_contigs:
                return False
            var qlen = Int64(read_lens[unsafe_offset=dst])
            if qlen < 24:
                return False
            var old_dst_alen = qlen - old_dst_sl - old_dst_sr
            var old_dst_sc = _fm_align_score_gpu(
                old_dst_alen, old_dst_nm, old_dst_sl, old_dst_sr, old_dst_indel
            )
            var coff = Int64(contig_off[unsafe_offset=crid])
            var clen = Int64(contig_len[unsafe_offset=crid])
            var mate_pos = Int64(out_pos[unsafe_offset=src])
            var mate_rev = (Int64(out_flag[unsafe_offset=src]) & 16) != 0
            var anchor_mq = Int64(out_mapq[unsafe_offset=src])
            var eff_win = max_insert
            var min_win = window if window >= 512 else Int64(512)
            if eff_win < min_win:
                eff_win = min_win
            var max_eff_win = Int64(2000) if wgbs_mode != 0 else Int64(1500)
            if eff_win > max_eff_win:
                eff_win = max_eff_win
            # Directional proper-FR search covering read-through overlap + [0, max_insert].
            var lo: Int64
            var hi: Int64
            var primary_rev: Int64
            if not mate_rev:
                lo = mate_pos - qlen
                hi = mate_pos + eff_win
                primary_rev = 1
            else:
                lo = mate_pos - eff_win
                hi = mate_pos + qlen
                primary_rev = 0
            if lo < 0:
                lo = 0
            if hi > clen - 24:
                hi = clen - 24
            if hi <= lo:
                return False
            var budget = max_diff
            if budget < 2:
                budget = 2
            var score_budget = (qlen - 30) // 5
            if score_budget > budget:
                budget = score_budget
            if wgbs_mode != 0 and discordant and Int64(out_rid[unsafe_offset=dst]) != crid:
                budget += 2
            if budget > qlen // 2:
                budget = qlen // 2
            var q_base = dst * max_len
            var best_sc = Int64(-999999)
            var best_nm = Int64(9999)
            var best_pos = Int64(0)
            var best_flag = Int64(0)
            var best_sl = Int64(0)
            var best_sr = Int64(0)
            var best_indel = UInt32(0)
            var half = qlen // 2
            var scan_l_mm = Int64(9999)
            var scan_l_local = lo
            var scan_l_rev = primary_rev
            var scan_r_mm = Int64(9999)
            var scan_r_local = lo
            var scan_r_rev = primary_rev
            var max_passes = Int64(1) if discordant else Int64(2)
            var use_q_arr = qlen <= 256
            var q_arr = Array[UInt8, 256](fill=UInt8(4))
            var pass_s = Int64(0)
            while pass_s < max_passes:
                var is_rev = primary_rev if pass_s == 0 else (1 - primary_rev)
                if use_q_arr:
                    var qi = Int64(0)
                    while qi < qlen:
                        q_arr[qi] = UInt8(_fm_q_code(codes, q_base, qlen, is_rev, qi))
                        qi += 1
                var p_lo = lo
                var p_hi = hi
                if pass_s == 1:
                    var fb_win = window if window >= 32 else Int64(32)
                    if fb_win > 1024:
                        fb_win = 1024
                    p_lo = mate_pos - fb_win
                    if p_lo < 0:
                        p_lo = 0
                    p_hi = mate_pos + fb_win
                    if p_hi > clen - 24:
                        p_hi = clen - 24
                var local = p_lo
                while local <= p_hi:
                    var bstart = coff + local
                    if local < 0 or local + qlen > clen:
                        local += 1
                        continue
                    var left_mm = Int64(0)
                    var right_mm = Int64(0)
                    var j = Int64(0)
                    var aborted = False
                    while j < half:
                        var rb = _fm_pac_base(pac, bstart + j)
                        var qc = Int64(q_arr[j]) if use_q_arr else _fm_q_code(codes, q_base, qlen, is_rev, j)
                        if rb > 3 or qc > 3 or rb != qc:
                            left_mm += 1
                            if left_mm > budget and left_mm >= scan_l_mm:
                                break
                        j += 1
                    j = half
                    while j < qlen:
                        var rb2 = _fm_pac_base(pac, bstart + j)
                        var qc2 = Int64(q_arr[j]) if use_q_arr else _fm_q_code(codes, q_base, qlen, is_rev, j)
                        if rb2 > 3 or qc2 > 3 or rb2 != qc2:
                            right_mm += 1
                            if right_mm >= scan_r_mm and left_mm + right_mm > budget:
                                aborted = True
                                break
                        j += 1
                    if not aborted:
                        var nm = left_mm + right_mm
                        if left_mm < scan_l_mm:
                            scan_l_mm = left_mm
                            scan_l_local = local
                            scan_l_rev = is_rev
                        if right_mm < scan_r_mm:
                            scan_r_mm = right_mm
                            scan_r_local = local
                            scan_r_rev = is_rev
                        if nm <= budget:
                            var sc = _fm_align_score_gpu(qlen, nm, 0, 0, UInt32(0))
                            if sc > best_sc:
                                best_sc = sc
                                best_nm = nm
                                best_pos = local
                                best_flag = is_rev * 16
                                best_sl = 0
                                best_sr = 0
                                best_indel = UInt32(0)
                                if best_nm == 0:
                                    break
                    local += 1
                if best_nm <= budget:
                    break
                pass_s += 1
            if best_nm >= 2:
                var ci = Int64(0)
                while ci < 2:
                    var cand_mm = scan_l_mm if ci == 0 else scan_r_mm
                    var cand_local = scan_l_local if ci == 0 else scan_r_local
                    var cand_rev = scan_l_rev if ci == 0 else scan_r_rev
                    if cand_mm < 9999:
                        var bstart = coff + cand_local
                        var c_sl = Int64(0)
                        var c_sr = Int64(0)
                        var c_nm = Int64(0)
                        var clip_ok: Bool
                        if use_q_arr:
                            var qi2 = Int64(0)
                            while qi2 < qlen:
                                q_arr[qi2] = UInt8(_fm_q_code(codes, q_base, qlen, cand_rev, qi2))
                                qi2 += 1
                            clip_ok = _fm_local_clip_1d_arr_gpu(
                                pac, q_arr, qlen, bstart, coff, clen, budget,
                                c_sl, c_sr, c_nm,
                            )
                        else:
                            clip_ok = _fm_local_clip_1d_gpu(
                                pac, codes, q_base, qlen, cand_rev, bstart, coff, clen,
                                Int64(0), Int64(0), budget, c_sl, c_sr, c_nm,
                            )
                        if clip_ok:
                            var c_alen = qlen - c_sl - c_sr
                            var c_sc = _fm_align_score_gpu(c_alen, c_nm, c_sl, c_sr, UInt32(0))
                            if c_sc >= 30 and c_sc > best_sc:
                                best_sc = c_sc
                                best_nm = c_nm
                                best_pos = cand_local + c_sl
                                best_flag = cand_rev * 16
                                best_sl = c_sl
                                best_sr = c_sr
                                best_indel = UInt32(0)
                        if cand_mm <= budget + 15 and qlen <= 256:
                            var sw_pos = Int64(0)
                            var sw_sl = Int64(0)
                            var sw_sr = Int64(0)
                            var sw_nm = Int64(0)
                            var sw_ind = UInt32(0)
                            if _fm_banded_sw_gpu(
                                pac, codes, q_base, qlen, cand_rev,
                                coff, clen, cand_local, budget, best_sc,
                                sw_pos, sw_sl, sw_sr, sw_nm, sw_ind,
                            ):
                                best_sc = _fm_align_score_gpu(qlen - sw_sl - sw_sr, sw_nm, sw_sl, sw_sr, sw_ind)
                                best_nm = sw_nm
                                best_pos = sw_pos
                                best_flag = cand_rev * 16
                                best_sl = sw_sl
                                best_sr = sw_sr
                                best_indel = sw_ind
                        elif cand_mm <= 6:
                            var ind_sc = best_sc
                            var ind_snm = Int64(0)
                            var ind_local = cand_local
                            var ind_spec = UInt32(0)
                            if _fm_eval_indels(
                                pac, codes, q_base, qlen, cand_rev,
                                coff, clen, cand_local, 0, qlen, 12, budget,
                                ind_sc, ind_snm, ind_local, ind_spec,
                            ):
                                best_sc = ind_sc
                                best_nm = ind_snm
                                best_pos = ind_local
                                best_flag = cand_rev * 16
                                best_sl = 0
                                best_sr = 0
                                best_indel = ind_spec
                    ci += 1
            if best_nm <= budget and best_sc >= 30:
                if discordant:
                    var same_rid = Int64(out_rid[unsafe_offset=dst]) == crid
                    var pair_bonus = Int64(15)
                    if not same_rid:
                        if old_dst_mq == 0:
                            pair_bonus = Int64(55) if wgbs_mode != 0 else Int64(45)
                        elif old_dst_mq < anchor_mq or old_dst_alen < 80:
                            pair_bonus = Int64(45) if wgbs_mode != 0 else Int64(35)
                        else:
                            pair_bonus = Int64(35) if wgbs_mode != 0 else Int64(25)
                    elif old_dst_mq == 0:
                        pair_bonus = 25
                    if best_sc + pair_bonus < old_dst_sc:
                        return False
                    if not _fm_proper_fr_vals_gpu(
                        crid,
                        Int64(out_pos[unsafe_offset=src]),
                        Int64(out_flag[unsafe_offset=src]),
                        Int64(out_sl[unsafe_offset=src]),
                        Int64(out_sr[unsafe_offset=src]),
                        out_indel[unsafe_offset=src],
                        Int64(read_lens[unsafe_offset=src]),
                        crid,
                        best_pos,
                        best_flag,
                        best_sl,
                        best_sr,
                        best_indel,
                        qlen,
                        max_insert,
                    ):
                        return False
                var alen_best = qlen - best_sl - best_sr
                var mq: UInt32 = 20
                if alen_best >= 100 and best_nm <= 3:
                    mq = 60
                elif alen_best >= 60 and best_nm <= 6:
                    mq = 40
                if anchor_mq > 0 and Int64(mq) > anchor_mq:
                    mq = UInt32(anchor_mq)
                out_rid[unsafe_offset=dst] = Int32(crid)
                out_pos[unsafe_offset=dst] = UInt32(best_pos)
                out_mapq[unsafe_offset=dst] = mq
                out_flag[unsafe_offset=dst] = Int32(best_flag)
                out_sl[unsafe_offset=dst] = UInt32(best_sl)
                out_sr[unsafe_offset=dst] = UInt32(best_sr)
                out_nm[unsafe_offset=dst] = UInt32(best_nm)
                out_indel[unsafe_offset=dst] = best_indel
                return True
            return False

        def fm_mate_rescue_kernel(
            pac: Pointer[UInt8, MutAnyOrigin],
            contig_off: Pointer[UInt64, MutAnyOrigin],
            contig_len: Pointer[UInt32, MutAnyOrigin],
            n_contigs: Int64,
            l_pac: UInt64,
            codes: Pointer[UInt8, MutAnyOrigin],
            read_lens: Pointer[UInt32, MutAnyOrigin],
            max_len: Int64,
            n_pairs: Int64,
            window: Int64,
            max_diff: Int64,
            max_soft: Int64,
            max_insert: Int64,
            wgbs_mode: Int64,
            out_rid: Pointer[Int32, MutAnyOrigin],
            out_pos: Pointer[UInt32, MutAnyOrigin],
            out_mapq: Pointer[UInt32, MutAnyOrigin],
            out_flag: Pointer[Int32, MutAnyOrigin],
            out_sl: Pointer[UInt32, MutAnyOrigin],
            out_sr: Pointer[UInt32, MutAnyOrigin],
            out_nm: Pointer[UInt32, MutAnyOrigin],
            out_indel: Pointer[UInt32, MutAnyOrigin],
        ):
            # Unmapped mate rescue + discordant/improper remaps anchored by (mapq, score).
            var pi = Int64(block_idx.x * block_dim.x + thread_idx.x)
            if pi >= n_pairs:
                return
            var i1 = pi
            var i2 = pi + n_pairs
            var m1 = Int64(out_rid[unsafe_offset=i1]) >= 0
            var m2 = Int64(out_rid[unsafe_offset=i2]) >= 0
            if not m1 and not m2:
                return
            var discordant = False
            var src = i1
            var dst = i2
            if m1 and m2:
                if _fm_proper_fr_idx_gpu(
                    i1,
                    i2,
                    max_insert,
                    out_rid,
                    out_pos,
                    out_flag,
                    out_sl,
                    out_sr,
                    out_indel,
                    read_lens,
                ):
                    return
                discordant = True
                var mq1 = Int64(out_mapq[unsafe_offset=i1])
                var mq2 = Int64(out_mapq[unsafe_offset=i2])
                var qlen1 = Int64(read_lens[unsafe_offset=i1])
                var qlen2 = Int64(read_lens[unsafe_offset=i2])
                var sl1 = Int64(out_sl[unsafe_offset=i1])
                var sr1 = Int64(out_sr[unsafe_offset=i1])
                var sl2 = Int64(out_sl[unsafe_offset=i2])
                var sr2 = Int64(out_sr[unsafe_offset=i2])
                var sc1 = _fm_align_score_gpu(
                    qlen1 - sl1 - sr1,
                    Int64(out_nm[unsafe_offset=i1]),
                    sl1,
                    sr1,
                    out_indel[unsafe_offset=i1],
                )
                var sc2 = _fm_align_score_gpu(
                    qlen2 - sl2 - sr2,
                    Int64(out_nm[unsafe_offset=i2]),
                    sl2,
                    sr2,
                    out_indel[unsafe_offset=i2],
                )
                if mq1 > mq2 or (mq1 == mq2 and sc1 >= sc2):
                    src = i1
                    dst = i2
                else:
                    src = i2
                    dst = i1
            elif m1:
                src = i1
                dst = i2
            else:
                src = i2
                dst = i1
            var ok = _fm_try_rescue_pair(
                pac, contig_off, contig_len, n_contigs, l_pac, codes, read_lens,
                max_len, window, max_diff, max_soft, max_insert, src, dst, discordant, wgbs_mode,
                out_rid, out_pos, out_mapq, out_flag, out_sl, out_sr, out_nm, out_indel,
            )
            if (not ok) and discordant:
                var mq_src = Int64(out_mapq[unsafe_offset=src])
                var mq_dst = Int64(out_mapq[unsafe_offset=dst])
                var cross_chr = Int64(out_rid[unsafe_offset=src]) != Int64(out_rid[unsafe_offset=dst])
                var qlen_d = Int64(read_lens[unsafe_offset=dst])
                var sl_d = Int64(out_sl[unsafe_offset=dst])
                var sr_d = Int64(out_sr[unsafe_offset=dst])
                var sc_dst = _fm_align_score_gpu(
                    qlen_d - sl_d - sr_d,
                    Int64(out_nm[unsafe_offset=dst]),
                    sl_d,
                    sr_d,
                    out_indel[unsafe_offset=dst],
                )
                if mq_src <= mq_dst + 30 or mq_dst >= 30 or (cross_chr and (wgbs_mode != 0 or mq_dst > 0 or sc_dst >= 60)):
                    _ = _fm_try_rescue_pair(
                        pac, contig_off, contig_len, n_contigs, l_pac, codes, read_lens,
                        max_len, window, max_diff, max_soft, max_insert, dst, src, True, wgbs_mode,
                        out_rid, out_pos, out_mapq, out_flag, out_sl, out_sr, out_nm, out_indel,
                    )

        def fm_pe_pair_kernel(
            read_lens: Pointer[UInt32, MutAnyOrigin],
            n_pairs: Int64,
            max_insert: Int64,
            wgbs_mode: Int64,
            cand_rid: Pointer[Int32, MutAnyOrigin],
            cand_pos: Pointer[UInt32, MutAnyOrigin],
            cand_score: Pointer[Int16, MutAnyOrigin],
            cand_meta: Pointer[UInt32, MutAnyOrigin],
            cand_indel: Pointer[UInt32, MutAnyOrigin],
            cand_n: Pointer[UInt8, MutAnyOrigin],
            out_rid: Pointer[Int32, MutAnyOrigin],
            out_pos: Pointer[UInt32, MutAnyOrigin],
            out_mapq: Pointer[UInt32, MutAnyOrigin],
            out_flag: Pointer[Int32, MutAnyOrigin],
            out_sl: Pointer[UInt32, MutAnyOrigin],
            out_sr: Pointer[UInt32, MutAnyOrigin],
            out_nm: Pointer[UInt32, MutAnyOrigin],
            out_indel: Pointer[UInt32, MutAnyOrigin],
        ):
            var pi = Int64(block_idx.x * block_dim.x + thread_idx.x)
            if pi >= n_pairs:
                return
            var i1 = pi
            var i2 = pi + n_pairs
            var n1 = Int64(cand_n[unsafe_offset=i1])
            var n2 = Int64(cand_n[unsafe_offset=i2])
            if n1 <= 0 or n2 <= 0:
                return
            var cur_rid1 = Int64(out_rid[unsafe_offset=i1])
            var cur_rid2 = Int64(out_rid[unsafe_offset=i2])
            var cur_proper = _fm_proper_fr_idx_gpu(
                i1, i2, max_insert,
                out_rid, out_pos, out_flag, out_sl, out_sr, out_indel, read_lens,
            )
            if n1 == 1 and n2 == 1 and cur_proper:
                return
            var qlen1 = Int64(read_lens[unsafe_offset=i1])
            var qlen2 = Int64(read_lens[unsafe_offset=i2])
            var cur_sc1 = Int64(-999999)
            if cur_rid1 >= 0:
                var csl1 = Int64(out_sl[unsafe_offset=i1])
                var csr1 = Int64(out_sr[unsafe_offset=i1])
                cur_sc1 = _fm_align_score_gpu(qlen1 - csl1 - csr1, Int64(out_nm[unsafe_offset=i1]), csl1, csr1, out_indel[unsafe_offset=i1])
            var cur_sc2 = Int64(-999999)
            if cur_rid2 >= 0:
                var csl2 = Int64(out_sl[unsafe_offset=i2])
                var csr2 = Int64(out_sr[unsafe_offset=i2])
                cur_sc2 = _fm_align_score_gpu(qlen2 - csl2 - csr2, Int64(out_nm[unsafe_offset=i2]), csl2, csr2, out_indel[unsafe_offset=i2])
            var cur_pair_jsc = Int64(-999999)
            if cur_proper:
                var c_isz = _fm_isize_gpu(
                    Int64(out_pos[unsafe_offset=i1]), qlen1, Int64(out_sl[unsafe_offset=i1]), Int64(out_sr[unsafe_offset=i1]), out_indel[unsafe_offset=i1],
                    Int64(out_pos[unsafe_offset=i2]), qlen2, Int64(out_sl[unsafe_offset=i2]), Int64(out_sr[unsafe_offset=i2]), out_indel[unsafe_offset=i2],
                )
                var c_pen = Int64(0) if c_isz <= 600 else (c_isz - 600) // 150
                if c_pen > 4:
                    c_pen = 4
                cur_pair_jsc = cur_sc1 + cur_sc2 - c_pen
            var b1 = i1 * 8
            var b2 = i2 * 8
            var best_k1 = Int64(-1)
            var best_k2 = Int64(-1)
            var best_jsc = Int64(-999999)
            var second_jsc = Int64(-999999)
            var n_best = Int64(0)
            var best_p1 = Int64(0)
            var best_p2 = Int64(0)
            var best_r1 = Int64(-1)
            var k1 = Int64(0)
            while k1 < n1:
                var r1 = Int64(cand_rid[unsafe_offset=b1 + k1])
                var p1 = Int64(cand_pos[unsafe_offset=b1 + k1])
                var s1 = Int64(cand_score[unsafe_offset=b1 + k1])
                var m1 = cand_meta[unsafe_offset=b1 + k1]
                var fl1 = Int64(m1 & 1) * 16
                var sl1 = Int64((m1 >> 1) & 1023)
                var sr1 = Int64((m1 >> 11) & 1023)
                var ind1 = cand_indel[unsafe_offset=b1 + k1]
                var k2 = Int64(0)
                while k2 < n2:
                    var r2 = Int64(cand_rid[unsafe_offset=b2 + k2])
                    if r1 == r2 and r1 >= 0:
                        var p2 = Int64(cand_pos[unsafe_offset=b2 + k2])
                        var m2 = cand_meta[unsafe_offset=b2 + k2]
                        var fl2 = Int64(m2 & 1) * 16
                        var sl2 = Int64((m2 >> 1) & 1023)
                        var sr2 = Int64((m2 >> 11) & 1023)
                        var ind2 = cand_indel[unsafe_offset=b2 + k2]
                        if _fm_proper_fr_vals_gpu(
                            r1, p1, fl1, sl1, sr1, ind1, qlen1,
                            r2, p2, fl2, sl2, sr2, ind2, qlen2,
                            max_insert,
                        ):
                            var isz = _fm_isize_gpu(
                                p1, qlen1, sl1, sr1, ind1,
                                p2, qlen2, sl2, sr2, ind2,
                            )
                            var ipen = Int64(0) if isz <= 600 else (isz - 600) // 150
                            if ipen > 4:
                                ipen = 4
                            var jsc = s1 + Int64(cand_score[unsafe_offset=b2 + k2]) - ipen
                            var same_best = False
                            if best_k1 >= 0:
                                var d1 = p1 - best_p1
                                if d1 < 0:
                                    d1 = -d1
                                var d2 = p2 - best_p2
                                if d2 < 0:
                                    d2 = -d2
                                if r1 == best_r1 and d1 <= 16 and d2 <= 16:
                                    same_best = True
                            if jsc > best_jsc:
                                if best_k1 >= 0 and (not same_best):
                                    second_jsc = best_jsc
                                best_jsc = jsc
                                best_k1 = k1
                                best_k2 = k2
                                best_r1 = r1
                                best_p1 = p1
                                best_p2 = p2
                                n_best = 1
                            elif jsc == best_jsc:
                                if not same_best:
                                    n_best += 1
                            elif jsc > second_jsc and (not same_best):
                                second_jsc = jsc
                    k2 += 1
                k1 += 1
            if best_k1 < 0:
                return
            if cur_proper:
                if best_jsc <= cur_pair_jsc:
                    return
            else:
                var best_se1 = cur_sc1
                var t1 = Int64(0)
                while t1 < n1:
                    var sv1 = Int64(cand_score[unsafe_offset=b1 + t1])
                    if sv1 > best_se1:
                        best_se1 = sv1
                    t1 += 1
                var best_se2 = cur_sc2
                var t2 = Int64(0)
                while t2 < n2:
                    var sv2 = Int64(cand_score[unsafe_offset=b2 + t2])
                    if sv2 > best_se2:
                        best_se2 = sv2
                    t2 += 1
                var cross_pen = Int64(52) if wgbs_mode != 0 else Int64(35)
                var same_pen = Int64(32) if wgbs_mode != 0 else Int64(25)
                var unpaired_pen = cross_pen if (cur_rid1 >= 0 and cur_rid2 >= 0 and cur_rid1 != cur_rid2) else same_pen
                if best_jsc < best_se1 + best_se2 - unpaired_pen:
                    return
            var wm1 = cand_meta[unsafe_offset=b1 + best_k1]
            var wm2 = cand_meta[unsafe_offset=b2 + best_k2]
            var wsl1 = Int64((wm1 >> 1) & 1023)
            var wsr1 = Int64((wm1 >> 11) & 1023)
            var wnm1 = Int64((wm1 >> 21) & 255)
            var wtr1 = ((wm1 >> 30) & 1) != 0
            var wsc1 = Int64(cand_score[unsafe_offset=b1 + best_k1])
            var wsl2 = Int64((wm2 >> 1) & 1023)
            var wsr2 = Int64((wm2 >> 11) & 1023)
            var wnm2 = Int64((wm2 >> 21) & 255)
            var wtr2 = ((wm2 >> 30) & 1) != 0
            var wsc2 = Int64(cand_score[unsafe_offset=b2 + best_k2])
            var cur_mq1 = Int64(out_mapq[unsafe_offset=i1])
            var cur_mq2 = Int64(out_mapq[unsafe_offset=i2])
            var mq_p: Int64
            if n_best > 1 or (second_jsc >= best_jsc and second_jsc > Int64(-999999)):
                mq_p = 0
            elif second_jsc > Int64(-999999):
                mq_p = (best_jsc - second_jsc) * 3
                if mq_p > 60:
                    mq_p = 60
            else:
                mq_p = cur_mq1 if cur_mq1 >= cur_mq2 else cur_mq2
                if mq_p < 40:
                    mq_p = 40
            if wtr1 and wtr2 and mq_p > 15:
                mq_p = 15
            var alen1 = qlen1 - wsl1 - wsr1
            var alen2 = qlen2 - wsl2 - wsr2
            var mq1_out = mq_p
            var mq2_out = mq_p
            if (alen1 < 80 or wsc1 < alen1 - 25) and mq1_out > 45:
                mq1_out = 45
            if (alen2 < 80 or wsc2 < alen2 - 25) and mq2_out > 45:
                mq2_out = 45
            if (not wtr1) and cur_mq1 > mq1_out and n_best == 1 and second_jsc < best_jsc:
                mq1_out = cur_mq1
            if (not wtr2) and cur_mq2 > mq2_out and n_best == 1 and second_jsc < best_jsc:
                mq2_out = cur_mq2
            out_rid[unsafe_offset=i1] = cand_rid[unsafe_offset=b1 + best_k1]
            out_pos[unsafe_offset=i1] = cand_pos[unsafe_offset=b1 + best_k1]
            out_mapq[unsafe_offset=i1] = UInt32(mq1_out)
            out_flag[unsafe_offset=i1] = Int32((wm1 & 1) * 16)
            out_sl[unsafe_offset=i1] = UInt32(wsl1)
            out_sr[unsafe_offset=i1] = UInt32(wsr1)
            out_nm[unsafe_offset=i1] = UInt32(wnm1)
            out_indel[unsafe_offset=i1] = cand_indel[unsafe_offset=b1 + best_k1]
            out_rid[unsafe_offset=i2] = cand_rid[unsafe_offset=b2 + best_k2]
            out_pos[unsafe_offset=i2] = cand_pos[unsafe_offset=b2 + best_k2]
            out_mapq[unsafe_offset=i2] = UInt32(mq2_out)
            out_flag[unsafe_offset=i2] = Int32((wm2 & 1) * 16)
            out_sl[unsafe_offset=i2] = UInt32(wsl2)
            out_sr[unsafe_offset=i2] = UInt32(wsr2)
            out_nm[unsafe_offset=i2] = UInt32(wnm2)
            out_indel[unsafe_offset=i2] = cand_indel[unsafe_offset=b2 + best_k2]

        def fm_banded_sw_kernel(
            pac: Pointer[UInt8, MutAnyOrigin],
            contig_off: Pointer[UInt64, MutAnyOrigin],
            contig_len: Pointer[UInt32, MutAnyOrigin],
            n_contigs: Int64,
            codes: Pointer[UInt8, MutAnyOrigin],
            read_lens: Pointer[UInt32, MutAnyOrigin],
            max_len: Int64,
            n_seq: Int64,
            max_diff: Int64,
            max_insert: Int64,
            paired_i: Int64,
            out_rid: Pointer[Int32, MutAnyOrigin],
            out_pos: Pointer[UInt32, MutAnyOrigin],
            out_flag: Pointer[Int32, MutAnyOrigin],
            out_sl: Pointer[UInt32, MutAnyOrigin],
            out_sr: Pointer[UInt32, MutAnyOrigin],
            out_nm: Pointer[UInt32, MutAnyOrigin],
            out_indel: Pointer[UInt32, MutAnyOrigin],
        ):
            var rid = Int64(block_idx.x * block_dim.x + thread_idx.x)
            if rid >= n_seq:
                return
            var crid = Int64(out_rid[unsafe_offset=rid])
            if crid < 0 or crid >= n_contigs:
                return
            var qlen = Int64(read_lens[unsafe_offset=rid])
            if qlen <= 0 or qlen > 256:
                return
            var sl = Int64(out_sl[unsafe_offset=rid])
            var sr = Int64(out_sr[unsafe_offset=rid])
            var nm = Int64(out_nm[unsafe_offset=rid])
            var ind = out_indel[unsafe_offset=rid]
            if nm < 2 and (sl + sr) < 6 and ind == 0:
                return
            var coff = Int64(contig_off[unsafe_offset=crid])
            var clen = Int64(contig_len[unsafe_offset=crid])
            var pos = Int64(out_pos[unsafe_offset=rid])
            var fl = Int64(out_flag[unsafe_offset=rid])
            var is_rev = Int64(1) if (fl & 16) != 0 else Int64(0)
            var base_local = pos - sl
            if base_local < 0:
                base_local = 0
            var cur_alen = qlen - sl - sr
            var cur_sc = _fm_align_score_gpu(cur_alen, nm, sl, sr, ind)
            var budget = max_diff
            if budget < 2:
                budget = 2
            var score_budget = (qlen - 30) // 5
            if score_budget > budget:
                budget = score_budget
            if budget > qlen // 2:
                budget = qlen // 2
            var sw_pos = Int64(0)
            var sw_sl = Int64(0)
            var sw_sr = Int64(0)
            var sw_nm = Int64(0)
            var sw_ind = UInt32(0)
            if not _fm_banded_sw_gpu(
                pac, codes, rid * max_len, qlen, is_rev,
                coff, clen, base_local, budget, cur_sc,
                sw_pos, sw_sl, sw_sr, sw_nm, sw_ind,
            ):
                return
            if paired_i != 0:
                var n_pairs = n_seq // 2
                var mate = rid + n_pairs if rid < n_pairs else rid - n_pairs
                var was_proper = _fm_proper_fr_idx_gpu(
                    rid, mate, max_insert,
                    out_rid, out_pos, out_flag, out_sl, out_sr, out_indel, read_lens,
                )
                if was_proper:
                    var now_proper = _fm_proper_fr_vals_gpu(
                        crid, sw_pos, fl, sw_sl, sw_sr, sw_ind, qlen,
                        Int64(out_rid[unsafe_offset=mate]),
                        Int64(out_pos[unsafe_offset=mate]),
                        Int64(out_flag[unsafe_offset=mate]),
                        Int64(out_sl[unsafe_offset=mate]),
                        Int64(out_sr[unsafe_offset=mate]),
                        out_indel[unsafe_offset=mate],
                        Int64(read_lens[unsafe_offset=mate]),
                        max_insert,
                    )
                    if not now_proper:
                        return
            out_pos[unsafe_offset=rid] = UInt32(sw_pos)
            out_sl[unsafe_offset=rid] = UInt32(sw_sl)
            out_sr[unsafe_offset=rid] = UInt32(sw_sr)
            out_nm[unsafe_offset=rid] = UInt32(sw_nm)
            out_indel[unsafe_offset=rid] = sw_ind

        var api = _device_api(resolved)
        var ctx = DeviceContext(api=api)
        var bwt_bytes = index.bwt_size * 4
        var sa_bytes = (index.n_sa - 1) * 8
        var pac_bytes = index.pac_size
        var n_contigs = index.contig_count()
        var science = bwt_bytes + sa_bytes + pac_bytes + n_contigs * 12
        _require_hbm(science, resolved)
        print(
            "MojoLinear GPU-fm upload science_bytes=",
            science,
            " bwt=",
            bwt_bytes,
            " sa=",
            sa_bytes,
            " pac=",
            pac_bytes,
        )

        var time_mod = Python.import_module("time")
        var t_upload0 = time_mod.perf_counter()
        var dev_bwt = ctx.enqueue_create_buffer[DType.uint32](index.bwt_size)
        var dev_sa = ctx.enqueue_create_buffer[DType.uint64](index.n_sa - 1)
        var dev_pac = ctx.enqueue_create_buffer[DType.uint8](pac_bytes)
        var dev_coff = ctx.enqueue_create_buffer[DType.uint64](n_contigs)
        var dev_clen = ctx.enqueue_create_buffer[DType.uint32](n_contigs)
        upload_mmap_to_device(
            ctx,
            dev_bwt.unsafe_ptr().unsafe_bitcast[UInt8](),
            index.bwt_addr + 40,
            bwt_bytes,
            "bwt",
        )
        upload_mmap_to_device(
            ctx,
            dev_sa.unsafe_ptr().unsafe_bitcast[UInt8](),
            index.sa_addr + 56,
            sa_bytes,
            "sa",
        )
        upload_mmap_to_device(
            ctx,
            dev_pac.unsafe_ptr(),
            index.pac_addr,
            pac_bytes,
            "pac",
        )
        var host_coff = ctx.enqueue_create_host_buffer[DType.uint64](n_contigs)
        var host_clen = ctx.enqueue_create_host_buffer[DType.uint32](n_contigs)
        var ci = Int(0)
        while ci < n_contigs:
            host_coff[ci] = UInt64(index.contig_offset(ci))
            host_clen[ci] = UInt32(index.contig_length(ci))
            ci += 1
        ctx.enqueue_copy(src_buf=host_coff, dst_buf=dev_coff)
        ctx.enqueue_copy(src_buf=host_clen, dst_buf=dev_clen)
        ctx.synchronize()
        var t_upload1 = time_mod.perf_counter()
        print("MojoLinear GPU-fm upload_wall_s=", t_upload1 - t_upload0)
        print("MojoLinear GPU-fm index resident ok")

        var batch_size = _env_int("METHYLGRAPHER_LINEAR_READ_BATCH", 16384)
        var seed_len = _env_int("METHYLGRAPHER_FM_SEED_LEN", 18)
        # Unique SMEM left-extend; stride is right-endpoint spacing.
        var seed_stride = _env_int("METHYLGRAPHER_FM_SEED_STRIDE", 8)
        var max_occ = _env_int("METHYLGRAPHER_FM_MAX_OCC", 4096)
        var max_diff = _env_int("METHYLGRAPHER_FM_MAX_DIFF", 16)
        var max_soft = _env_int("METHYLGRAPHER_FM_MAX_SOFT", 20)
        var max_adj = _env_int("METHYLGRAPHER_FM_ADJ", 8)
        var rescue_win = _env_int("METHYLGRAPHER_FM_RESCUE_WIN", 512)
        var fm_max_insert = _fm_pe_max_insert()
        var lib_proto = _env_str("METHYLGRAPHER_LIBRARY_PROTOCOL", "").lower()
        var wgbs_mode = Int64(1) if _is_wgbs_protocol(lib_proto) else Int64(0)
        var paired = fq2.byte_length() > 0
        var emit_bam = _path_is_bam(out_sam)
        var emit_kind = String("sam")
        if emit_bam:
            emit_kind = String("bam")
        print(
            "MojoLinear GPU-fm map start batch=",
            batch_size,
            " seed_len=",
            seed_len,
            " stride=",
            seed_stride,
            " max_occ=",
            max_occ,
            " max_diff=",
            max_diff,
            " adj=",
            max_adj,
            " rescue_win=",
            rescue_win,
            " paired=",
            paired,
            " lib_proto=",
            lib_proto if lib_proto.byte_length() > 0 else String("none"),
            " wgbs_mode=",
            wgbs_mode,
            " emit=",
            emit_kind,
        )

        var fh = Python.none()
        var bam_w = Python.none()
        var mojo_bam_w = MojoBamWriter()
        var bam_arena = Python.none()
        var bam_runs = Python.none()
        var rid_to_tid = List[Int]()
        var tid_f_coff = List[Int]()
        var tid_r_coff = List[Int]()
        var tid_clen = List[Int]()
        var tid_amb_beg = List[Int]()
        var tid_amb_end = List[Int]()
        var index_pac_addr = index.pac_addr
        var index_amb_off = index.amb_off.copy()
        var index_amb_len = index.amb_len.copy()
        var bam_cap = 1
        var bam_blob = ctx.enqueue_create_host_buffer[DType.uint8](1)
        var rg_s = _env_str("METHYLGRAPHER_RG_ID", "mojo1")
        var sort_tile = Int(0)
        var meta_cap = 1
        var use_runs = False
        var use_mojo_bgzf = False
        if emit_bam:
            sort_tile = _env_int("METHYLGRAPHER_FM_SORT_TILE", 0)
            meta_cap = _env_int("METHYLGRAPHER_FM_SORT_CAP", 67108864)
            if sort_tile > 0:
                use_runs = True
                meta_cap = sort_tile
                var min_tile = batch_size
                if paired:
                    min_tile = batch_size * 2
                if meta_cap < min_tile:
                    raise Error(
                        "METHYLGRAPHER_FM_SORT_TILE must be >= records per FASTQ batch"
                    )
        var h_coord = ctx.enqueue_create_host_buffer[DType.uint64](meta_cap)
        var h_dhi = ctx.enqueue_create_host_buffer[DType.uint64](meta_cap)
        var h_dlo = ctx.enqueue_create_host_buffer[DType.uint64](meta_cap)
        var h_rec = ctx.enqueue_create_host_buffer[DType.uint64](meta_cap)
        var h_len = ctx.enqueue_create_host_buffer[DType.uint32](meta_cap)
        var h_score = ctx.enqueue_create_host_buffer[DType.uint32](meta_cap)
        var h_pair = ctx.enqueue_create_host_buffer[DType.uint32](meta_cap)
        var h_perm = ctx.enqueue_create_host_buffer[DType.uint32](meta_cap)
        var h_dup = ctx.enqueue_create_host_buffer[DType.uint32](meta_cap)
        var dupperm_n = 1
        if use_runs:
            dupperm_n = meta_cap
        var h_dupperm = ctx.enqueue_create_host_buffer[DType.uint32](dupperm_n)
        var md_raw = _env_str("METHYLGRAPHER_LINEAR_MARKDUP", "1").lower()
        var do_markdup = True
        if md_raw == "0" or md_raw == "false" or md_raw == "no" or md_raw == "off":
            do_markdup = False
        if emit_bam:
            use_mojo_bgzf = bam_writer.lower() != "python"
            if use_mojo_bgzf:
                mojo_bam_w = _open_mojo_bam_writer(index, out_sam, bam_threads, bam_level)
            else:
                bam_w = _open_bam_writer(index, out_sam)
            bam_arena = _open_bam_arena()
            if use_runs:
                bam_runs = _open_bam_run_store()
            rid_to_tid = _rid_to_tid_table(index)
            _build_tid_pac_tables(index, tid_f_coff, tid_r_coff, tid_clen)
            _build_tid_amb_ranges(index, tid_f_coff, tid_clen, tid_amb_beg, tid_amb_end)
            bam_cap = batch_size * 2 * 512
            if bam_cap < 1 << 20:
                bam_cap = 1 << 20
            bam_blob = ctx.enqueue_create_host_buffer[DType.uint8](bam_cap)
            var sort_mode = String("oneshot")
            if use_runs:
                sort_mode = String("tile-merge")
            print(
                "MojoLinear GPU-fm native BAM coordinate-sort cap=",
                meta_cap,
                " sort_tile=",
                sort_tile,
                " sort_mode=",
                sort_mode,
                " runs=",
                use_runs,
                " markdup=",
                do_markdup,
                " bgzf=",
                mojo_bam_w.backend_name() if use_mojo_bgzf else String("python"),
            )
        else:
            fh = open_text_write(out_sam)
            _write_sam_header_fm(fh, index)
        var fq_reader = Python.none()
        var fq_stream = FastqPairStream()
        var arena_cur = FastqArena()
        var arena_ready = FastqArena()
        var arena_spare = FastqArena()
        if emit_bam:
            fq_stream = fq_open(fq1, fq2, bs_r1, bs_r2)
            fq_reserve(arena_cur, batch_size, paired)
            fq_reserve(arena_ready, batch_size, paired)
            fq_reserve(arena_spare, batch_size, paired)
            print(
                "MojoLinear GPU-fm FASTQ=mojo-bulk overlap=pack||fq gpu=2-deep"
            )
        else:
            fq_reader = _open_fq_reader(fq1, fq2, bs_r1, bs_r2)

        var cap_n = batch_size * 2
        if cap_n < 2:
            cap_n = 2
        var max_len_cap = 1024
        var bases_cap = cap_n * max_len_cap
        var host_bases = ctx.enqueue_create_host_buffer[DType.uint8](bases_cap)
        var host_lens = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var dev_bases = ctx.enqueue_create_buffer[DType.uint8](bases_cap)
        var dev_codes = ctx.enqueue_create_buffer[DType.uint8](bases_cap)
        var dev_lens = ctx.enqueue_create_buffer[DType.uint32](cap_n)
        var dev_rid = ctx.enqueue_create_buffer[DType.int32](cap_n)
        var dev_pos = ctx.enqueue_create_buffer[DType.uint32](cap_n)
        var dev_mapq = ctx.enqueue_create_buffer[DType.uint32](cap_n)
        var dev_flag = ctx.enqueue_create_buffer[DType.int32](cap_n)
        var dev_sl = ctx.enqueue_create_buffer[DType.uint32](cap_n)
        var dev_sr = ctx.enqueue_create_buffer[DType.uint32](cap_n)
        var dev_nm = ctx.enqueue_create_buffer[DType.uint32](cap_n)
        var dev_indel = ctx.enqueue_create_buffer[DType.uint32](cap_n)
        var cand_cap = (cap_n * 8) if paired else 8
        var cand_n_cap = cap_n if paired else 1
        var dev_cand_rid = ctx.enqueue_create_buffer[DType.int32](cand_cap)
        var dev_cand_pos = ctx.enqueue_create_buffer[DType.uint32](cand_cap)
        var dev_cand_score = ctx.enqueue_create_buffer[DType.int16](cand_cap)
        var dev_cand_meta = ctx.enqueue_create_buffer[DType.uint32](cand_cap)
        var dev_cand_indel = ctx.enqueue_create_buffer[DType.uint32](cand_cap)
        var dev_cand_n = ctx.enqueue_create_buffer[DType.uint8](cand_n_cap)
        var host_rid = ctx.enqueue_create_host_buffer[DType.int32](cap_n)
        var host_pos = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var host_mapq = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var host_flag = ctx.enqueue_create_host_buffer[DType.int32](cap_n)
        var host_sl = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var host_sr = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var host_nm = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var host_indel = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var host_bases1 = ctx.enqueue_create_host_buffer[DType.uint8](bases_cap)
        var host_lens1 = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var dev_bases1 = ctx.enqueue_create_buffer[DType.uint8](bases_cap)
        var dev_codes1 = ctx.enqueue_create_buffer[DType.uint8](bases_cap)
        var dev_lens1 = ctx.enqueue_create_buffer[DType.uint32](cap_n)
        var dev_rid1 = ctx.enqueue_create_buffer[DType.int32](cap_n)
        var dev_pos1 = ctx.enqueue_create_buffer[DType.uint32](cap_n)
        var dev_mapq1 = ctx.enqueue_create_buffer[DType.uint32](cap_n)
        var dev_flag1 = ctx.enqueue_create_buffer[DType.int32](cap_n)
        var dev_sl1 = ctx.enqueue_create_buffer[DType.uint32](cap_n)
        var dev_sr1 = ctx.enqueue_create_buffer[DType.uint32](cap_n)
        var dev_nm1 = ctx.enqueue_create_buffer[DType.uint32](cap_n)
        var dev_indel1 = ctx.enqueue_create_buffer[DType.uint32](cap_n)
        var dev_cand_rid1 = ctx.enqueue_create_buffer[DType.int32](cand_cap)
        var dev_cand_pos1 = ctx.enqueue_create_buffer[DType.uint32](cand_cap)
        var dev_cand_score1 = ctx.enqueue_create_buffer[DType.int16](cand_cap)
        var dev_cand_meta1 = ctx.enqueue_create_buffer[DType.uint32](cand_cap)
        var dev_cand_indel1 = ctx.enqueue_create_buffer[DType.uint32](cand_cap)
        var dev_cand_n1 = ctx.enqueue_create_buffer[DType.uint8](cand_n_cap)
        var host_rid1 = ctx.enqueue_create_host_buffer[DType.int32](cap_n)
        var host_pos1 = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var host_mapq1 = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var host_flag1 = ctx.enqueue_create_host_buffer[DType.int32](cap_n)
        var host_sl1 = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var host_sr1 = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var host_nm1 = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var host_indel1 = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var ev0 = ctx.create_event()
        var ev1 = ctx.create_event()
        var gpu_st = ctx.stream()
        var emit_rid = ctx.enqueue_create_host_buffer[DType.int32](cap_n)
        var emit_pos = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var emit_mapq = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var emit_flag = ctx.enqueue_create_host_buffer[DType.int32](cap_n)
        var emit_sl = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var emit_sr = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var emit_nm = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var emit_indel = ctx.enqueue_create_host_buffer[DType.uint32](cap_n)
        var ptr_cap = batch_size
        if ptr_cap < 1:
            ptr_cap = 1
        var h_n1_name_a = ctx.enqueue_create_host_buffer[DType.uint64](ptr_cap)
        var h_n1_name_n = ctx.enqueue_create_host_buffer[DType.uint32](ptr_cap)
        var h_n1_orig_a = ctx.enqueue_create_host_buffer[DType.uint64](ptr_cap)
        var h_n1_orig_n = ctx.enqueue_create_host_buffer[DType.uint32](ptr_cap)
        var h_n1_qual_a = ctx.enqueue_create_host_buffer[DType.uint64](ptr_cap)
        var h_n1_qual_n = ctx.enqueue_create_host_buffer[DType.uint32](ptr_cap)
        var h_n2_name_a = ctx.enqueue_create_host_buffer[DType.uint64](ptr_cap)
        var h_n2_name_n = ctx.enqueue_create_host_buffer[DType.uint32](ptr_cap)
        var h_n2_orig_a = ctx.enqueue_create_host_buffer[DType.uint64](ptr_cap)
        var h_n2_orig_n = ctx.enqueue_create_host_buffer[DType.uint32](ptr_cap)
        var h_n2_qual_a = ctx.enqueue_create_host_buffer[DType.uint64](ptr_cap)
        var h_n2_qual_n = ctx.enqueue_create_host_buffer[DType.uint32](ptr_cap)
        var h_seq_a = ctx.enqueue_create_host_buffer[DType.uint64](cap_n)
        var rg_bytes = rg_s.as_bytes()
        var rg_p = rg_bytes.unsafe_ptr()
        var rg_n = rg_s.byte_length()
        var paired_i = Int(0)
        if paired:
            paired_i = 1

        var n_mapped = Int(0)
        var n_reads = Int(0)
        var n_total = Int(0)
        var n_batches = Int(0)
        var tile_chunks = Int(0)
        var t_map0 = time_mod.perf_counter()
        var t_gpu = time_mod.perf_counter() * 0
        var t_emit = time_mod.perf_counter() * 0
        var t_fastq = time_mod.perf_counter() * 0
        comptime BLOCK = 256
        def _fm_fire_batch(
            ctx: DeviceContext,
            st: DeviceStream,
            mut host_bases: HostBuffer[DType.uint8],
            mut host_lens: HostBuffer[DType.uint32],
            mut host_rid: HostBuffer[DType.int32],
            mut host_pos: HostBuffer[DType.uint32],
            mut host_mapq: HostBuffer[DType.uint32],
            mut host_flag: HostBuffer[DType.int32],
            mut host_sl: HostBuffer[DType.uint32],
            mut host_sr: HostBuffer[DType.uint32],
            mut host_nm: HostBuffer[DType.uint32],
            mut host_indel: HostBuffer[DType.uint32],
            mut dev_bases: DeviceBuffer[DType.uint8],
            mut dev_codes: DeviceBuffer[DType.uint8],
            mut dev_lens: DeviceBuffer[DType.uint32],
            mut dev_rid: DeviceBuffer[DType.int32],
            mut dev_pos: DeviceBuffer[DType.uint32],
            mut dev_mapq: DeviceBuffer[DType.uint32],
            mut dev_flag: DeviceBuffer[DType.int32],
            mut dev_sl: DeviceBuffer[DType.uint32],
            mut dev_sr: DeviceBuffer[DType.uint32],
            mut dev_nm: DeviceBuffer[DType.uint32],
            mut dev_indel: DeviceBuffer[DType.uint32],
            mut dev_cand_rid: DeviceBuffer[DType.int32],
            mut dev_cand_pos: DeviceBuffer[DType.uint32],
            mut dev_cand_score: DeviceBuffer[DType.int16],
            mut dev_cand_meta: DeviceBuffer[DType.uint32],
            mut dev_cand_indel: DeviceBuffer[DType.uint32],
            mut dev_cand_n: DeviceBuffer[DType.uint8],
            mut ev: DeviceEvent,
            n_bases: Int,
            n_seq: Int,
            max_len: Int,
            mut index_bwt: DeviceBuffer[DType.uint32],
            mut index_sa: DeviceBuffer[DType.uint64],
            mut index_pac: DeviceBuffer[DType.uint8],
            mut index_coff: DeviceBuffer[DType.uint64],
            mut index_clen: DeviceBuffer[DType.uint32],
            n_contigs: Int,
            primary: UInt64,
            seq_len: UInt64,
            l_pac: UInt64,
            l2_0: UInt64,
            l2_1: UInt64,
            l2_2: UInt64,
            l2_3: UInt64,
            l2_4: UInt64,
            sa_intv: Int,
            n_sa: Int,
            seed_len: Int,
            seed_stride: Int,
            max_occ: Int,
            max_diff: Int,
            max_soft: Int,
            max_adj: Int,
            rescue_win: Int,
            max_insert: Int,
            paired: Bool,
            wgbs_mode: Int64,
        ) raises:
            ctx.enqueue_copy(src_buf=host_bases, dst_buf=dev_bases)
            ctx.enqueue_copy(src_buf=host_lens, dst_buf=dev_lens)
            var grid_b = (n_bases + 256 - 1) // 256
            var grid_r = (n_seq + 256 - 1) // 256
            ctx.enqueue_function[pack_bases_kernel](
                dev_bases.unsafe_ptr(),
                dev_codes.unsafe_ptr(),
                Int64(n_bases),
                grid_dim=grid_b,
                block_dim=256,
            )
            ctx.enqueue_function[fm_seed_extend_kernel](
                index_bwt.unsafe_ptr(),
                index_sa.unsafe_ptr(),
                index_pac.unsafe_ptr(),
                index_coff.unsafe_ptr(),
                index_clen.unsafe_ptr(),
                Int64(n_contigs),
                primary,
                seq_len,
                l_pac,
                l2_0,
                l2_1,
                l2_2,
                l2_3,
                l2_4,
                Int64(sa_intv),
                Int64(n_sa),
                dev_codes.unsafe_ptr(),
                dev_lens.unsafe_ptr(),
                Int64(max_len),
                Int64(n_seq),
                Int64(seed_len),
                Int64(seed_stride),
                Int64(max_occ),
                Int64(max_diff),
                Int64(max_soft),
                Int64(max_adj),
                dev_rid.unsafe_ptr(),
                dev_pos.unsafe_ptr(),
                dev_mapq.unsafe_ptr(),
                dev_flag.unsafe_ptr(),
                dev_sl.unsafe_ptr(),
                dev_sr.unsafe_ptr(),
                dev_nm.unsafe_ptr(),
                dev_indel.unsafe_ptr(),
                dev_cand_rid.unsafe_ptr(),
                dev_cand_pos.unsafe_ptr(),
                dev_cand_score.unsafe_ptr(),
                dev_cand_meta.unsafe_ptr(),
                dev_cand_indel.unsafe_ptr(),
                dev_cand_n.unsafe_ptr(),
                Int64(1) if paired else Int64(0),
                grid_dim=grid_r,
                block_dim=256,
            )
            if paired:
                var n_pairs_pe = n_seq // 2
                var grid_pe = (n_pairs_pe + 256 - 1) // 256
                ctx.enqueue_function[fm_pe_pair_kernel](
                    dev_lens.unsafe_ptr(),
                    Int64(n_pairs_pe),
                    Int64(max_insert),
                    wgbs_mode,
                    dev_cand_rid.unsafe_ptr(),
                    dev_cand_pos.unsafe_ptr(),
                    dev_cand_score.unsafe_ptr(),
                    dev_cand_meta.unsafe_ptr(),
                    dev_cand_indel.unsafe_ptr(),
                    dev_cand_n.unsafe_ptr(),
                    dev_rid.unsafe_ptr(),
                    dev_pos.unsafe_ptr(),
                    dev_mapq.unsafe_ptr(),
                    dev_flag.unsafe_ptr(),
                    dev_sl.unsafe_ptr(),
                    dev_sr.unsafe_ptr(),
                    dev_nm.unsafe_ptr(),
                    dev_indel.unsafe_ptr(),
                    grid_dim=grid_pe,
                    block_dim=256,
                )
            if paired and rescue_win > 0:
                var n_pairs = n_seq // 2
                var grid_p = (n_pairs + 256 - 1) // 256
                ctx.enqueue_function[fm_mate_rescue_kernel](
                    index_pac.unsafe_ptr(),
                    index_coff.unsafe_ptr(),
                    index_clen.unsafe_ptr(),
                    Int64(n_contigs),
                    l_pac,
                    dev_codes.unsafe_ptr(),
                    dev_lens.unsafe_ptr(),
                    Int64(max_len),
                    Int64(n_pairs),
                    Int64(rescue_win),
                    Int64(max_diff),
                    Int64(max_soft),
                    Int64(max_insert),
                    wgbs_mode,
                    dev_rid.unsafe_ptr(),
                    dev_pos.unsafe_ptr(),
                    dev_mapq.unsafe_ptr(),
                    dev_flag.unsafe_ptr(),
                    dev_sl.unsafe_ptr(),
                    dev_sr.unsafe_ptr(),
                    dev_nm.unsafe_ptr(),
                    dev_indel.unsafe_ptr(),
                    grid_dim=grid_p,
                    block_dim=256,
                )
            ctx.enqueue_function[fm_banded_sw_kernel](
                index_pac.unsafe_ptr(),
                index_coff.unsafe_ptr(),
                index_clen.unsafe_ptr(),
                Int64(n_contigs),
                dev_codes.unsafe_ptr(),
                dev_lens.unsafe_ptr(),
                Int64(max_len),
                Int64(n_seq),
                Int64(max_diff),
                Int64(max_insert),
                Int64(1) if paired else Int64(0),
                dev_rid.unsafe_ptr(),
                dev_pos.unsafe_ptr(),
                dev_flag.unsafe_ptr(),
                dev_sl.unsafe_ptr(),
                dev_sr.unsafe_ptr(),
                dev_nm.unsafe_ptr(),
                dev_indel.unsafe_ptr(),
                grid_dim=grid_r,
                block_dim=256,
            )
            ctx.enqueue_copy(src_buf=dev_rid, dst_buf=host_rid)
            ctx.enqueue_copy(src_buf=dev_pos, dst_buf=host_pos)
            ctx.enqueue_copy(src_buf=dev_mapq, dst_buf=host_mapq)
            ctx.enqueue_copy(src_buf=dev_flag, dst_buf=host_flag)
            ctx.enqueue_copy(src_buf=dev_sl, dst_buf=host_sl)
            ctx.enqueue_copy(src_buf=dev_sr, dst_buf=host_sr)
            ctx.enqueue_copy(src_buf=dev_nm, dst_buf=host_nm)
            ctx.enqueue_copy(src_buf=dev_indel, dst_buf=host_indel)
            st.record_event(ev)


        var t_f0 = time_mod.perf_counter()
        var py_cur = Python.none()
        var n1_cur: Int
        if emit_bam:
            fq_read_batch(fq_stream, arena_cur, batch_size)
            n1_cur = arena_cur.n1
        else:
            py_cur = fq_reader.read_batch(batch_size)
            n1_cur = Int(py=py_cur.n1)
        t_fastq = t_fastq + (time_mod.perf_counter() - t_f0)
        var py_ready = Python.none()
        var n1_ready = 0
        var have_ready = False
        var gpu_live = False
        var gpu_g = 0
        var n_seq_g = 0


        while n1_cur > 0:
            var t_g0 = time_mod.perf_counter()
            var max_len: Int
            if emit_bam:
                max_len = arena_cur.max_len
            else:
                max_len = Int(py=py_cur.max_len)
            if max_len < seed_len:
                max_len = seed_len
            if max_len > max_len_cap:
                raise Error("read longer than FM base cap (1024)")
            if n1_cur > ptr_cap:
                raise Error("FASTQ batch larger than pointer tables")
            var n_seq = n1_cur
            if paired:
                n_seq = n1_cur * 2
            if n_seq > cap_n:
                raise Error("FASTQ batch larger than GPU buffers")
            var n_bases = n_seq * max_len

            var next_live = False
            var n_seq_next = 0
            var gpu_g2 = gpu_g
            var n1_next = 0
            var py_next = Python.none()
            var t_emit_ov = time_mod.perf_counter() * 0
            var t_overlap = time_mod.perf_counter() * 0
            var do_fire = False
            var fire_g = 0
            var fire_n_seq = n_seq
            var fire_max_len = max_len
            var fire_n_bases = n_bases

            if emit_bam:
                if not gpu_live:
                    if gpu_g == 0:
                        fq_pack_bases(
                            arena_cur,
                            paired,
                            Int(host_bases.unsafe_ptr()),
                            max_len,
                            Int(host_lens.unsafe_ptr()),
                        )
                    else:
                        fq_pack_bases(
                            arena_cur,
                            paired,
                            Int(host_bases1.unsafe_ptr()),
                            max_len,
                            Int(host_lens1.unsafe_ptr()),
                        )
                    do_fire = True
                    fire_g = gpu_g
                    n_seq_g = n_seq
                    gpu_live = True
            else:
                py_cur.zero_align(Int(host_bases.unsafe_ptr()), n_bases)
                py_cur.export_seq_ptrs(
                    Int(h_seq_a.unsafe_ptr()),
                    Int(host_lens.unsafe_ptr()),
                    paired_i,
                )
                var bases_addr = Int(host_bases.unsafe_ptr())
                var seq_ap = _u64_at(Int(h_seq_a.unsafe_ptr()))
                var si = 0
                while si < n_seq:
                    var ln = Int(host_lens[si])
                    if ln > 0:
                        unsafe_memcpy(
                            dest=_u8_at(bases_addr + si * max_len),
                            src=_u8_at(Int(seq_ap[unsafe_offset=si])),
                            count=ln,
                        )
                    si += 1
                do_fire = True
                fire_g = 0

            if do_fire:
                if fire_g == 0:
                    _fm_fire_batch(
                        ctx,
                        gpu_st,
                        host_bases,
                        host_lens,
                        host_rid,
                        host_pos,
                        host_mapq,
                        host_flag,
                        host_sl,
                        host_sr,
                        host_nm,
                        host_indel,
                        dev_bases,
                        dev_codes,
                        dev_lens,
                        dev_rid,
                        dev_pos,
                        dev_mapq,
                        dev_flag,
                        dev_sl,
                        dev_sr,
                        dev_nm,
                        dev_indel,
                        dev_cand_rid,
                        dev_cand_pos,
                        dev_cand_score,
                        dev_cand_meta,
                        dev_cand_indel,
                        dev_cand_n,
                        ev0,
                        fire_n_bases,
                        fire_n_seq,
                        fire_max_len,
                        dev_bwt,
                        dev_sa,
                        dev_pac,
                        dev_coff,
                        dev_clen,
                        n_contigs,
                        index.primary,
                        index.seq_len,
                        index.l_pac,
                        index.L2[0],
                        index.L2[1],
                        index.L2[2],
                        index.L2[3],
                        index.L2[4],
                        index.sa_intv,
                        index.n_sa,
                        seed_len,
                        seed_stride,
                        max_occ,
                        max_diff,
                        max_soft,
                        max_adj,
                        rescue_win,
                        fm_max_insert,
                        paired,
                        wgbs_mode,
                    )
                else:
                    _fm_fire_batch(
                        ctx,
                        gpu_st,
                        host_bases1,
                        host_lens1,
                        host_rid1,
                        host_pos1,
                        host_mapq1,
                        host_flag1,
                        host_sl1,
                        host_sr1,
                        host_nm1,
                        host_indel1,
                        dev_bases1,
                        dev_codes1,
                        dev_lens1,
                        dev_rid1,
                        dev_pos1,
                        dev_mapq1,
                        dev_flag1,
                        dev_sl1,
                        dev_sr1,
                        dev_nm1,
                        dev_indel1,
                        dev_cand_rid1,
                        dev_cand_pos1,
                        dev_cand_score1,
                        dev_cand_meta1,
                        dev_cand_indel1,
                        dev_cand_n1,
                        ev1,
                        fire_n_bases,
                        fire_n_seq,
                        fire_max_len,
                        dev_bwt,
                        dev_sa,
                        dev_pac,
                        dev_coff,
                        dev_clen,
                        n_contigs,
                        index.primary,
                        index.seq_len,
                        index.l_pac,
                        index.L2[0],
                        index.L2[1],
                        index.L2[2],
                        index.L2[3],
                        index.L2[4],
                        index.sa_intv,
                        index.n_sa,
                        seed_len,
                        seed_stride,
                        max_occ,
                        max_diff,
                        max_soft,
                        max_adj,
                        rescue_win,
                        fm_max_insert,
                        paired,
                        wgbs_mode,
                    )
            do_fire = False
            var t_ov0 = time_mod.perf_counter()
            var fut = Python.none()
            if not emit_bam:
                fut = fq_reader.read_batch_async(batch_size)
            t_emit_ov = time_mod.perf_counter() * 0
            if emit_bam and have_ready:
                _maybe_flush_tile(
                    use_runs,
                    paired,
                    n1_ready,
                    n_reads,
                    n_total,
                    tile_chunks,
                    meta_cap,
                    api,
                    do_markdup,
                    bam_arena,
                    bam_runs,
                    Int(h_coord.unsafe_ptr()),
                    Int(h_dhi.unsafe_ptr()),
                    Int(h_dlo.unsafe_ptr()),
                    Int(h_score.unsafe_ptr()),
                    Int(h_pair.unsafe_ptr()),
                    Int(h_dup.unsafe_ptr()),
                    Int(h_perm.unsafe_ptr()),
                    Int(h_dupperm.unsafe_ptr()),
                    Int(h_rec.unsafe_ptr()),
                    Int(h_len.unsafe_ptr()),
                    Int(bam_blob.unsafe_ptr()),
                    bam_cap,
                )
                if paired and n1_ready >= 4096:
                    var nw = 8
                    if n1_ready // nw < 512:
                        nw = n1_ready // 512
                    if nw < 1:
                        nw = 1
                    var t_p0 = _tick()
                    fq_export_ptrs(
                        arena_ready,
                        paired,
                        Int(h_n1_name_a.unsafe_ptr()),
                        Int(h_n1_name_n.unsafe_ptr()),
                        Int(h_n1_orig_a.unsafe_ptr()),
                        Int(h_n1_orig_n.unsafe_ptr()),
                        Int(h_n1_qual_a.unsafe_ptr()),
                        Int(h_n1_qual_n.unsafe_ptr()),
                        Int(h_n2_name_a.unsafe_ptr()),
                        Int(h_n2_name_n.unsafe_ptr()),
                        Int(h_n2_orig_a.unsafe_ptr()),
                        Int(h_n2_orig_n.unsafe_ptr()),
                        Int(h_n2_qual_a.unsafe_ptr()),
                        Int(h_n2_qual_n.unsafe_ptr()),
                    )
                    var chunk_bytes = List[Int](length=nw, fill=0)
                    var chunk_mapped = List[Int](length=nw, fill=0)
                    var chunk_off = List[Int](length=nw, fill=0)
                    var p1_fail = List[Int](length=nw + 1, fill=0)
                    var p1_err = List[String]()
                    var pi_e = 0
                    while pi_e < nw + 1:
                        p1_err.append(String(""))
                        pi_e += 1
                    var fq_t = List[Float64](length=1, fill=Float64(0))
                    var per_w = (n1_ready + nw - 1) // nw

                    def prep_and_fq(i: Int) {
                        mut chunk_bytes,
                        mut chunk_mapped,
                        mut p1_fail,
                        mut p1_err,
                        mut fq_t,
                        mut fq_stream,
                        mut arena_spare,
                        imm nw,
                        imm per_w,
                        imm n1_ready,
                        imm batch_size,
                        imm emit_rid,
                        imm emit_pos,
                        imm emit_flag,
                        imm emit_sl,
                        imm emit_sr,
                        imm emit_nm,
                        imm emit_indel,
                        imm index_pac_addr,
                        imm tid_f_coff,
                        imm tid_r_coff,
                        imm tid_clen,
                        imm index_amb_off,
                        imm index_amb_len,
                        imm tid_amb_beg,
                        imm tid_amb_end,
                        imm h_n1_name_n,
                        imm h_n1_orig_a,
                        imm h_n1_orig_n,
                        imm h_n2_name_n,
                        imm h_n2_orig_a,
                        imm h_n2_orig_n,
                        imm rid_to_tid,
                        imm rg_n,
                    }:
                        try:
                            if i == nw:
                                var tf = _tick()
                                fq_read_batch(fq_stream, arena_spare, batch_size)
                                fq_t[0] = _tick() - tf
                            else:
                                var sw = i * per_w
                                var ew = sw + per_w
                                if ew > n1_ready:
                                    ew = n1_ready
                                if sw < ew:
                                    var bm = _emit_prep_slice(
                                        n1_ready,
                                        sw,
                                        ew,
                                        Int(emit_rid.unsafe_ptr()),
                                        Int(emit_pos.unsafe_ptr()),
                                        Int(emit_flag.unsafe_ptr()),
                                        Int(emit_sl.unsafe_ptr()),
                                        Int(emit_sr.unsafe_ptr()),
                                        Int(emit_nm.unsafe_ptr()),
                                        Int(emit_indel.unsafe_ptr()),
                                        index_pac_addr,
                                        tid_f_coff,
                                        tid_r_coff,
                                        tid_clen,
                                        index_amb_off,
                                        index_amb_len,
                                        tid_amb_beg,
                                        tid_amb_end,
                                        Int(h_n1_name_n.unsafe_ptr()),
                                        Int(h_n1_orig_a.unsafe_ptr()),
                                        Int(h_n1_orig_n.unsafe_ptr()),
                                        Int(h_n2_name_n.unsafe_ptr()),
                                        Int(h_n2_orig_a.unsafe_ptr()),
                                        Int(h_n2_orig_n.unsafe_ptr()),
                                        rid_to_tid,
                                        rg_n,
                                    )
                                    chunk_bytes[i] = bm[0]
                                    chunk_mapped[i] = bm[1]
                        except e:
                            p1_fail[i] = 1
                            p1_err[i] = String(e)

                    parallelize(prep_and_fq, nw + 1, nw + 1)
                    var wi_c = 0
                    while wi_c < nw:
                        if p1_fail[wi_c] != 0:
                            raise AlignIoError("fm_prep_bam", out_sam, p1_err[wi_c]).to_error()
                        wi_c += 1
                    if p1_fail[nw] != 0:
                        raise FastqFormatError(fq1, p1_err[nw]).to_error()

                    var total_bytes = 0
                    var mapped_add = 0
                    var wi_p = 0
                    while wi_p < nw:
                        chunk_off[wi_p] = total_bytes
                        total_bytes += chunk_bytes[wi_p]
                        mapped_add += chunk_mapped[wi_p]
                        wi_p += 1
                    if total_bytes > bam_cap:
                        raise AlignIoError("fm_pack_bam", out_sam, "BAM batch buffer overflow").to_error()
                    if n_reads + 2 * n1_ready > meta_cap:
                        raise AlignIoError("fm_pack_bam", out_sam, "FM sort cap exceeded; set METHYLGRAPHER_FM_SORT_CAP").to_error()

                    var p2_fail = List[Int](length=nw, fill=0)
                    var p2_err = List[String]()
                    var pi_e2 = 0
                    while pi_e2 < nw:
                        p2_err.append(String(""))
                        pi_e2 += 1
                    var base_reads = n_reads
                    var rg_addr_v = Int(rg_p)
                    var bam_blob_addr = Int(bam_blob.unsafe_ptr())

                    def pack_slices(i: Int) {
                        mut p2_fail,
                        mut p2_err,
                        imm chunk_off,
                        imm chunk_bytes,
                        imm per_w,
                        imm n1_ready,
                        imm emit_rid,
                        imm emit_pos,
                        imm emit_mapq,
                        imm emit_flag,
                        imm emit_sl,
                        imm emit_sr,
                        imm emit_nm,
                        imm emit_indel,
                        imm h_n1_name_a,
                        imm h_n1_name_n,
                        imm h_n1_orig_a,
                        imm h_n1_orig_n,
                        imm h_n1_qual_a,
                        imm h_n1_qual_n,
                        imm h_n2_name_a,
                        imm h_n2_name_n,
                        imm h_n2_orig_a,
                        imm h_n2_orig_n,
                        imm h_n2_qual_a,
                        imm h_n2_qual_n,
                        imm bam_blob_addr,
                        imm bam_cap,
                        imm rid_to_tid,
                        imm rg_addr_v,
                        imm rg_n,
                        imm h_coord,
                        imm h_dhi,
                        imm h_dlo,
                        imm h_rec,
                        imm h_len,
                        imm h_score,
                        imm h_pair,
                        imm fm_max_insert,
                        imm base_reads,
                        imm tile_chunks,
                        imm n_total,
                    }:
                        try:
                            var sw = i * per_w
                            var ew = sw + per_w
                            if ew > n1_ready:
                                ew = n1_ready
                            if sw < ew:
                                _emit_pack_slice(
                                    n1_ready,
                                    sw,
                                    ew,
                                    chunk_off[i],
                                    chunk_bytes[i],
                                    Int(emit_rid.unsafe_ptr()),
                                    Int(emit_pos.unsafe_ptr()),
                                    Int(emit_mapq.unsafe_ptr()),
                                    Int(emit_flag.unsafe_ptr()),
                                    Int(emit_sl.unsafe_ptr()),
                                    Int(emit_sr.unsafe_ptr()),
                                    Int(emit_nm.unsafe_ptr()),
                                    Int(emit_indel.unsafe_ptr()),
                                    Int(h_n1_name_a.unsafe_ptr()),
                                    Int(h_n1_name_n.unsafe_ptr()),
                                    Int(h_n1_orig_a.unsafe_ptr()),
                                    Int(h_n1_orig_n.unsafe_ptr()),
                                    Int(h_n1_qual_a.unsafe_ptr()),
                                    Int(h_n1_qual_n.unsafe_ptr()),
                                    Int(h_n2_name_a.unsafe_ptr()),
                                    Int(h_n2_name_n.unsafe_ptr()),
                                    Int(h_n2_orig_a.unsafe_ptr()),
                                    Int(h_n2_orig_n.unsafe_ptr()),
                                    Int(h_n2_qual_a.unsafe_ptr()),
                                    Int(h_n2_qual_n.unsafe_ptr()),
                                    Pointer[UInt8, MutAnyOrigin](
                                        unsafe_from_address=bam_blob_addr
                                    ),
                                    bam_cap,
                                    rid_to_tid,
                                    rg_addr_v,
                                    rg_n,
                                    Int(h_coord.unsafe_ptr()),
                                    Int(h_dhi.unsafe_ptr()),
                                    Int(h_dlo.unsafe_ptr()),
                                    Int(h_rec.unsafe_ptr()),
                                    Int(h_len.unsafe_ptr()),
                                    Int(h_score.unsafe_ptr()),
                                    Int(h_pair.unsafe_ptr()),
                                    fm_max_insert,
                                    base_reads,
                                    tile_chunks,
                                    n_total,
                                )
                        except e:
                            p2_fail[i] = 1
                            p2_err[i] = String(e)

                    parallelize(pack_slices, nw, nw)
                    var wi_k = 0
                    while wi_k < nw:
                        if p2_fail[wi_k] != 0:
                            raise AlignIoError("fm_pack_bam", out_sam, p2_err[wi_k]).to_error()
                        wi_k += 1

                    n_reads += 2 * n1_ready
                    n_mapped += mapped_add
                    _ = bam_arena.append_raw(bam_blob_addr, total_bytes)
                    tile_chunks += 1
                    t_emit_ov = _tick() - t_p0
                    t_emit = t_emit + t_emit_ov
                    t_fastq = t_fastq + fq_t[0]
                    n1_next = arena_spare.n1
                    n_batches += 1
                    if n_batches == 1 or n_batches % 5 == 0:
                        print(
                            "MojoLinear GPU-fm progress batches=",
                            n_batches,
                            " gpu_reads≈",
                            n_total + n_reads,
                        )
                else:
                    var ov_packed = List[Int](length=1, fill=0)
                    var ov_fail = List[Int](length=2, fill=0)
                    var ov_err = List[String]()
                    ov_err.append(String(""))
                    ov_err.append(String(""))
                    var ov_t = List[Float64](length=2, fill=Float64(0))

                    def ov_work(i: Int) {
                        mut ov_packed,
                        mut ov_fail,
                        mut ov_err,
                        mut ov_t,
                        mut fq_stream,
                        mut arena_spare,
                        mut arena_ready,
                        imm paired,
                        imm n1_ready,
                        imm batch_size,
                        imm emit_rid,
                        imm emit_pos,
                        imm emit_mapq,
                        imm emit_flag,
                        imm emit_sl,
                        imm emit_sr,
                        imm emit_nm,
                        imm emit_indel,
                        imm index_pac_addr,
                        imm tid_f_coff,
                        imm tid_r_coff,
                        imm tid_clen,
                        imm index_amb_off,
                        imm index_amb_len,
                        imm tid_amb_beg,
                        imm tid_amb_end,
                        imm h_n1_name_a,
                        imm h_n1_name_n,
                        imm h_n1_orig_a,
                        imm h_n1_orig_n,
                        imm h_n1_qual_a,
                        imm h_n1_qual_n,
                        imm h_n2_name_a,
                        imm h_n2_name_n,
                        imm h_n2_orig_a,
                        imm h_n2_orig_n,
                        imm h_n2_qual_a,
                        imm h_n2_qual_n,
                        imm bam_blob,
                        imm bam_cap,
                        imm rid_to_tid,
                        imm rg_p,
                        imm rg_n,
                        imm h_coord,
                        imm h_dhi,
                        imm h_dlo,
                        imm h_rec,
                        imm h_len,
                        imm h_score,
                        imm h_pair,
                        imm fm_max_insert,
                        mut n_reads,
                        mut n_mapped,
                        imm tile_chunks,
                        imm meta_cap,
                        imm n_total,
                    }:
                        var tw = _tick()
                        try:
                            if i == 0:
                                ov_packed[0] = _emit_bam_from_batch(
                                    arena_ready,
                                    paired,
                                    n1_ready,
                                    Int(emit_rid.unsafe_ptr()),
                                    Int(emit_pos.unsafe_ptr()),
                                    Int(emit_mapq.unsafe_ptr()),
                                    Int(emit_flag.unsafe_ptr()),
                                    Int(emit_sl.unsafe_ptr()),
                                    Int(emit_sr.unsafe_ptr()),
                                    Int(emit_nm.unsafe_ptr()),
                                    Int(emit_indel.unsafe_ptr()),
                                    index_pac_addr,
                                    tid_f_coff,
                                    tid_r_coff,
                                    tid_clen,
                                    index_amb_off,
                                    index_amb_len,
                                    tid_amb_beg,
                                    tid_amb_end,
                                    Int(h_n1_name_a.unsafe_ptr()),
                                    Int(h_n1_name_n.unsafe_ptr()),
                                    Int(h_n1_orig_a.unsafe_ptr()),
                                    Int(h_n1_orig_n.unsafe_ptr()),
                                    Int(h_n1_qual_a.unsafe_ptr()),
                                    Int(h_n1_qual_n.unsafe_ptr()),
                                    Int(h_n2_name_a.unsafe_ptr()),
                                    Int(h_n2_name_n.unsafe_ptr()),
                                    Int(h_n2_orig_a.unsafe_ptr()),
                                    Int(h_n2_orig_n.unsafe_ptr()),
                                    Int(h_n2_qual_a.unsafe_ptr()),
                                    Int(h_n2_qual_n.unsafe_ptr()),
                                    Pointer[UInt8, MutAnyOrigin](
                                        unsafe_from_address=Int(bam_blob.unsafe_ptr())
                                    ),
                                    bam_cap,
                                    rid_to_tid,
                                    rg_p,
                                    rg_n,
                                    Int(h_coord.unsafe_ptr()),
                                    Int(h_dhi.unsafe_ptr()),
                                    Int(h_dlo.unsafe_ptr()),
                                    Int(h_rec.unsafe_ptr()),
                                    Int(h_len.unsafe_ptr()),
                                    Int(h_score.unsafe_ptr()),
                                    Int(h_pair.unsafe_ptr()),
                                    fm_max_insert,
                                    n_reads,
                                    n_mapped,
                                    tile_chunks,
                                    meta_cap,
                                    n_total,
                                )
                            else:
                                # Pure-Mojo SIMD FASTQ reader (zero CPython calls).
                                fq_read_batch(fq_stream, arena_spare, batch_size)
                        except e:
                            ov_fail[i] = 1
                            ov_err[i] = String(e)
                        ov_t[i] = _tick() - tw

                    parallelize(ov_work, 2, 2)
                    if ov_fail[0] != 0:
                        raise AlignIoError("fm_pack_bam", out_sam, ov_err[0]).to_error()
                    if ov_fail[1] != 0:
                        raise FastqFormatError(fq1, ov_err[1]).to_error()
                    _ = bam_arena.append_raw(
                        Int(bam_blob.unsafe_ptr()), ov_packed[0]
                    )
                    tile_chunks += 1
                    t_emit_ov = ov_t[0]
                    t_emit = t_emit + t_emit_ov
                    t_fastq = t_fastq + ov_t[1]
                    n1_next = arena_spare.n1
                    n_batches += 1
                    if n_batches == 1 or n_batches % 5 == 0:
                        print(
                            "MojoLinear GPU-fm progress batches=",
                            n_batches,
                            " gpu_reads≈",
                            n_total + n_reads,
                        )
            elif emit_bam:
                var t_f1 = time_mod.perf_counter()
                fq_read_batch(fq_stream, arena_spare, batch_size)
                n1_next = arena_spare.n1
                t_fastq = t_fastq + (time_mod.perf_counter() - t_f1)
            else:
                if have_ready:
                    var t_e0 = time_mod.perf_counter()
                    var batch1 = List[FastqRec]()
                    var batch2 = List[FastqRec]()
                    _ = _py_batch_to_recs(py_ready, paired, batch1, batch2)
                    var pj = 0
                    while pj < n1_ready:
                        var h1 = _hit_from_fm(
                            index,
                            batch1[pj].name,
                            batch1[pj].seq,
                            batch1[pj].original_seq,
                            Int(emit_rid[pj]),
                            Int(emit_pos[pj]),
                            Int(emit_mapq[pj]),
                            Int(emit_flag[pj]),
                            Int(emit_sl[pj]),
                            Int(emit_sr[pj]),
                            emit_indel[pj],
                        )
                        h1.qual = batch1[pj].qual
                        if not paired:
                            if h1.contig != "*":
                                n_mapped += 1
                            fh.write(_sam_with_rg_fm(h1) + "\n")
                            n_reads += 1
                        else:
                            var r2i = n1_ready + pj
                            var h2 = _hit_from_fm(
                                index,
                                batch2[pj].name,
                                batch2[pj].seq,
                                batch2[pj].original_seq,
                                Int(emit_rid[r2i]),
                                Int(emit_pos[r2i]),
                                Int(emit_mapq[r2i]),
                                Int(emit_flag[r2i]),
                                Int(emit_sl[r2i]),
                                Int(emit_sr[r2i]),
                                emit_indel[r2i],
                            )
                            h2.qual = batch2[pj].qual
                            var paired_hits = pair_hits(h1, h2)
                            var p1 = paired_hits.r1.copy()
                            var p2 = paired_hits.r2.copy()
                            if p1.contig != "*":
                                n_mapped += 1
                            if p2.contig != "*":
                                n_mapped += 1
                            fh.write(_sam_with_rg_fm(p1) + "\n")
                            fh.write(_sam_with_rg_fm(p2) + "\n")
                            n_reads += 2
                        pj += 1
                    t_emit_ov = time_mod.perf_counter() - t_e0
                    t_emit = t_emit + t_emit_ov
                    n_batches += 1
                    if n_batches == 1 or n_batches % 5 == 0:
                        print(
                            "MojoLinear GPU-fm progress batches=",
                            n_batches,
                            " gpu_reads≈",
                            n_reads,
                        )
                py_next = fut.result()
                n1_next = Int(py=py_next.n1)
            t_overlap = time_mod.perf_counter() - t_ov0
            if not emit_bam:
                var t_fq_part = t_overlap - t_emit_ov
                if t_fq_part < 0:
                    t_fq_part = 0
                t_fastq = t_fastq + t_fq_part
            if emit_bam and n1_next > 0:
                gpu_g2 = 1 - gpu_g
                var max_len_n = arena_spare.max_len
                if max_len_n < seed_len:
                    max_len_n = seed_len
                if max_len_n > max_len_cap:
                    raise Error("read longer than FM base cap (1024)")
                if n1_next > ptr_cap:
                    raise Error("FASTQ batch larger than pointer tables")
                var n_seq_n = n1_next
                if paired:
                    n_seq_n = n1_next * 2
                if n_seq_n > cap_n:
                    raise Error("FASTQ batch larger than GPU buffers")
                var n_bases_n = n_seq_n * max_len_n
                if gpu_g2 == 0:
                    fq_pack_bases(
                        arena_spare,
                        paired,
                        Int(host_bases.unsafe_ptr()),
                        max_len_n,
                        Int(host_lens.unsafe_ptr()),
                    )
                else:
                    fq_pack_bases(
                        arena_spare,
                        paired,
                        Int(host_bases1.unsafe_ptr()),
                        max_len_n,
                        Int(host_lens1.unsafe_ptr()),
                    )
                do_fire = True
                fire_g = gpu_g2
                fire_n_seq = n_seq_n
                fire_max_len = max_len_n
                fire_n_bases = n_bases_n
                n_seq_next = n_seq_n
                next_live = True

            if do_fire:
                if fire_g == 0:
                    _fm_fire_batch(
                        ctx,
                        gpu_st,
                        host_bases,
                        host_lens,
                        host_rid,
                        host_pos,
                        host_mapq,
                        host_flag,
                        host_sl,
                        host_sr,
                        host_nm,
                        host_indel,
                        dev_bases,
                        dev_codes,
                        dev_lens,
                        dev_rid,
                        dev_pos,
                        dev_mapq,
                        dev_flag,
                        dev_sl,
                        dev_sr,
                        dev_nm,
                        dev_indel,
                        dev_cand_rid,
                        dev_cand_pos,
                        dev_cand_score,
                        dev_cand_meta,
                        dev_cand_indel,
                        dev_cand_n,
                        ev0,
                        fire_n_bases,
                        fire_n_seq,
                        fire_max_len,
                        dev_bwt,
                        dev_sa,
                        dev_pac,
                        dev_coff,
                        dev_clen,
                        n_contigs,
                        index.primary,
                        index.seq_len,
                        index.l_pac,
                        index.L2[0],
                        index.L2[1],
                        index.L2[2],
                        index.L2[3],
                        index.L2[4],
                        index.sa_intv,
                        index.n_sa,
                        seed_len,
                        seed_stride,
                        max_occ,
                        max_diff,
                        max_soft,
                        max_adj,
                        rescue_win,
                        fm_max_insert,
                        paired,
                        wgbs_mode,
                    )
                else:
                    _fm_fire_batch(
                        ctx,
                        gpu_st,
                        host_bases1,
                        host_lens1,
                        host_rid1,
                        host_pos1,
                        host_mapq1,
                        host_flag1,
                        host_sl1,
                        host_sr1,
                        host_nm1,
                        host_indel1,
                        dev_bases1,
                        dev_codes1,
                        dev_lens1,
                        dev_rid1,
                        dev_pos1,
                        dev_mapq1,
                        dev_flag1,
                        dev_sl1,
                        dev_sr1,
                        dev_nm1,
                        dev_indel1,
                        dev_cand_rid1,
                        dev_cand_pos1,
                        dev_cand_score1,
                        dev_cand_meta1,
                        dev_cand_indel1,
                        dev_cand_n1,
                        ev1,
                        fire_n_bases,
                        fire_n_seq,
                        fire_max_len,
                        dev_bwt,
                        dev_sa,
                        dev_pac,
                        dev_coff,
                        dev_clen,
                        n_contigs,
                        index.primary,
                        index.seq_len,
                        index.l_pac,
                        index.L2[0],
                        index.L2[1],
                        index.L2[2],
                        index.L2[3],
                        index.L2[4],
                        index.sa_intv,
                        index.n_sa,
                        seed_len,
                        seed_stride,
                        max_occ,
                        max_diff,
                        max_soft,
                        max_adj,
                        rescue_win,
                        fm_max_insert,
                        paired,
                        wgbs_mode,
                    )

            var t_w0 = time_mod.perf_counter()
            if emit_bam:
                if gpu_g == 0:
                    ev0.synchronize()
                    _copy_bytes(
                        Int(emit_rid.unsafe_ptr()), Int(host_rid.unsafe_ptr()), n_seq_g * 4
                    )
                    _copy_bytes(
                        Int(emit_pos.unsafe_ptr()), Int(host_pos.unsafe_ptr()), n_seq_g * 4
                    )
                    _copy_bytes(
                        Int(emit_mapq.unsafe_ptr()), Int(host_mapq.unsafe_ptr()), n_seq_g * 4
                    )
                    _copy_bytes(
                        Int(emit_flag.unsafe_ptr()), Int(host_flag.unsafe_ptr()), n_seq_g * 4
                    )
                    _copy_bytes(
                        Int(emit_sl.unsafe_ptr()), Int(host_sl.unsafe_ptr()), n_seq_g * 4
                    )
                    _copy_bytes(
                        Int(emit_sr.unsafe_ptr()), Int(host_sr.unsafe_ptr()), n_seq_g * 4
                    )
                    _copy_bytes(
                        Int(emit_nm.unsafe_ptr()), Int(host_nm.unsafe_ptr()), n_seq_g * 4
                    )
                    _copy_bytes(
                        Int(emit_indel.unsafe_ptr()), Int(host_indel.unsafe_ptr()), n_seq_g * 4
                    )
                else:
                    ev1.synchronize()
                    _copy_bytes(
                        Int(emit_rid.unsafe_ptr()), Int(host_rid1.unsafe_ptr()), n_seq_g * 4
                    )
                    _copy_bytes(
                        Int(emit_pos.unsafe_ptr()), Int(host_pos1.unsafe_ptr()), n_seq_g * 4
                    )
                    _copy_bytes(
                        Int(emit_mapq.unsafe_ptr()), Int(host_mapq1.unsafe_ptr()), n_seq_g * 4
                    )
                    _copy_bytes(
                        Int(emit_flag.unsafe_ptr()), Int(host_flag1.unsafe_ptr()), n_seq_g * 4
                    )
                    _copy_bytes(
                        Int(emit_sl.unsafe_ptr()), Int(host_sl1.unsafe_ptr()), n_seq_g * 4
                    )
                    _copy_bytes(
                        Int(emit_sr.unsafe_ptr()), Int(host_sr1.unsafe_ptr()), n_seq_g * 4
                    )
                    _copy_bytes(
                        Int(emit_nm.unsafe_ptr()), Int(host_nm1.unsafe_ptr()), n_seq_g * 4
                    )
                    _copy_bytes(
                        Int(emit_indel.unsafe_ptr()), Int(host_indel1.unsafe_ptr()), n_seq_g * 4
                    )
                t_gpu = t_gpu + (time_mod.perf_counter() - t_w0)
                gpu_live = next_live
                if next_live:
                    gpu_g = gpu_g2
                    n_seq_g = n_seq_next
            else:
                ctx.synchronize()
                t_gpu = t_gpu + (time_mod.perf_counter() - t_g0) - t_overlap
                _copy_bytes(
                    Int(emit_rid.unsafe_ptr()), Int(host_rid.unsafe_ptr()), n_seq * 4
                )
                _copy_bytes(
                    Int(emit_pos.unsafe_ptr()), Int(host_pos.unsafe_ptr()), n_seq * 4
                )
                _copy_bytes(
                    Int(emit_mapq.unsafe_ptr()), Int(host_mapq.unsafe_ptr()), n_seq * 4
                )
                _copy_bytes(
                    Int(emit_flag.unsafe_ptr()), Int(host_flag.unsafe_ptr()), n_seq * 4
                )
                _copy_bytes(
                    Int(emit_sl.unsafe_ptr()), Int(host_sl.unsafe_ptr()), n_seq * 4
                )
                _copy_bytes(
                    Int(emit_sr.unsafe_ptr()), Int(host_sr.unsafe_ptr()), n_seq * 4
                )
                _copy_bytes(
                    Int(emit_nm.unsafe_ptr()), Int(host_nm.unsafe_ptr()), n_seq * 4
                )
                _copy_bytes(
                    Int(emit_indel.unsafe_ptr()), Int(host_indel.unsafe_ptr()), n_seq * 4
                )
            if emit_bam:
                var tmp = arena_ready^
                arena_ready = arena_cur^
                arena_cur = arena_spare^
                arena_spare = tmp^
            else:
                py_ready = py_cur
                py_cur = py_next
            n1_ready = n1_cur
            have_ready = True
            n1_cur = n1_next

        if have_ready:
            var t_e1 = time_mod.perf_counter()
            if emit_bam:
                _maybe_flush_tile(
                    use_runs,
                    paired,
                    n1_ready,
                    n_reads,
                    n_total,
                    tile_chunks,
                    meta_cap,
                    api,
                    do_markdup,
                    bam_arena,
                    bam_runs,
                    Int(h_coord.unsafe_ptr()),
                    Int(h_dhi.unsafe_ptr()),
                    Int(h_dlo.unsafe_ptr()),
                    Int(h_score.unsafe_ptr()),
                    Int(h_pair.unsafe_ptr()),
                    Int(h_dup.unsafe_ptr()),
                    Int(h_perm.unsafe_ptr()),
                    Int(h_dupperm.unsafe_ptr()),
                    Int(h_rec.unsafe_ptr()),
                    Int(h_len.unsafe_ptr()),
                    Int(bam_blob.unsafe_ptr()),
                    bam_cap,
                )
                var packed_last = _emit_bam_from_batch(
                    arena_ready,
                    paired,
                    n1_ready,
                    Int(emit_rid.unsafe_ptr()),
                    Int(emit_pos.unsafe_ptr()),
                    Int(emit_mapq.unsafe_ptr()),
                    Int(emit_flag.unsafe_ptr()),
                    Int(emit_sl.unsafe_ptr()),
                    Int(emit_sr.unsafe_ptr()),
                    Int(emit_nm.unsafe_ptr()),
                    Int(emit_indel.unsafe_ptr()),
                    index_pac_addr,
                    tid_f_coff,
                    tid_r_coff,
                    tid_clen,
                    index_amb_off,
                    index_amb_len,
                    tid_amb_beg,
                    tid_amb_end,
                    Int(h_n1_name_a.unsafe_ptr()),
                    Int(h_n1_name_n.unsafe_ptr()),
                    Int(h_n1_orig_a.unsafe_ptr()),
                    Int(h_n1_orig_n.unsafe_ptr()),
                    Int(h_n1_qual_a.unsafe_ptr()),
                    Int(h_n1_qual_n.unsafe_ptr()),
                    Int(h_n2_name_a.unsafe_ptr()),
                    Int(h_n2_name_n.unsafe_ptr()),
                    Int(h_n2_orig_a.unsafe_ptr()),
                    Int(h_n2_orig_n.unsafe_ptr()),
                    Int(h_n2_qual_a.unsafe_ptr()),
                    Int(h_n2_qual_n.unsafe_ptr()),
                    Pointer[UInt8, MutAnyOrigin](
                        unsafe_from_address=Int(bam_blob.unsafe_ptr())
                    ),
                    bam_cap,
                    rid_to_tid,
                    rg_p,
                    rg_n,
                    Int(h_coord.unsafe_ptr()),
                    Int(h_dhi.unsafe_ptr()),
                    Int(h_dlo.unsafe_ptr()),
                    Int(h_rec.unsafe_ptr()),
                    Int(h_len.unsafe_ptr()),
                    Int(h_score.unsafe_ptr()),
                    Int(h_pair.unsafe_ptr()),
                    fm_max_insert,
                    n_reads,
                    n_mapped,
                    tile_chunks,
                    meta_cap,
                    n_total,
                )
                _ = bam_arena.append_raw(
                    Int(bam_blob.unsafe_ptr()), packed_last
                )
                tile_chunks += 1
            else:
                var batch1 = List[FastqRec]()
                var batch2 = List[FastqRec]()
                _ = _py_batch_to_recs(py_ready, paired, batch1, batch2)
                var pj = 0
                while pj < n1_ready:
                    var h1 = _hit_from_fm(
                        index,
                        batch1[pj].name,
                        batch1[pj].seq,
                        batch1[pj].original_seq,
                        Int(emit_rid[pj]),
                        Int(emit_pos[pj]),
                        Int(emit_mapq[pj]),
                        Int(emit_flag[pj]),
                        Int(emit_sl[pj]),
                        Int(emit_sr[pj]),
                        emit_indel[pj],
                    )
                    h1.qual = batch1[pj].qual
                    if not paired:
                        if h1.contig != "*":
                            n_mapped += 1
                        fh.write(_sam_with_rg_fm(h1) + "\n")
                        n_reads += 1
                    else:
                        var r2i = n1_ready + pj
                        var h2 = _hit_from_fm(
                            index,
                            batch2[pj].name,
                            batch2[pj].seq,
                            batch2[pj].original_seq,
                            Int(emit_rid[r2i]),
                            Int(emit_pos[r2i]),
                            Int(emit_mapq[r2i]),
                            Int(emit_flag[r2i]),
                            Int(emit_sl[r2i]),
                            Int(emit_sr[r2i]),
                            emit_indel[r2i],
                        )
                        h2.qual = batch2[pj].qual
                        var paired_hits = pair_hits(h1, h2)
                        var p1 = paired_hits.r1.copy()
                        var p2 = paired_hits.r2.copy()
                        if p1.contig != "*":
                            n_mapped += 1
                        if p2.contig != "*":
                            n_mapped += 1
                        fh.write(_sam_with_rg_fm(p1) + "\n")
                        fh.write(_sam_with_rg_fm(p2) + "\n")
                        n_reads += 2
                    pj += 1
            t_emit = t_emit + (time_mod.perf_counter() - t_e1)
            n_batches += 1
            if n_batches == 1 or n_batches % 5 == 0:
                print(
                    "MojoLinear GPU-fm progress batches=",
                    n_batches,
                    " gpu_reads≈",
                    n_total + n_reads,
                )

        if emit_bam:
            fq_close(fq_stream)
        else:
            fq_reader.close()
        # Ensure all GPU mapping streams finish before freeing index buffers
        # (and prevent ASAP destruction of raw-pointer-captured host/device buffers).
        ctx.synchronize()
        _ = dev_bwt^
        _ = dev_sa^
        _ = dev_pac^
        _ = dev_coff^
        _ = dev_clen^
        _ = dev_bases^
        _ = dev_codes^
        _ = dev_lens^
        _ = dev_rid^
        _ = dev_pos^
        _ = dev_mapq^
        _ = dev_flag^
        _ = dev_sl^
        _ = dev_sr^
        _ = dev_nm^
        _ = dev_indel^
        _ = dev_bases1^
        _ = dev_codes1^
        _ = dev_lens1^
        _ = dev_rid1^
        _ = dev_pos1^
        _ = dev_mapq1^
        _ = dev_flag1^
        _ = dev_sl1^
        _ = dev_sr1^
        _ = dev_nm1^
        _ = dev_indel1^
        _ = host_bases^
        _ = host_lens^
        _ = host_rid^
        _ = host_pos^
        _ = host_mapq^
        _ = host_flag^
        _ = host_sl^
        _ = host_sr^
        _ = host_nm^
        _ = host_indel^
        _ = host_bases1^
        _ = host_lens1^
        _ = host_rid1^
        _ = host_pos1^
        _ = host_mapq1^
        _ = host_flag1^
        _ = host_sl1^
        _ = host_sr1^
        _ = host_nm1^
        _ = host_indel1^
        _ = emit_rid^
        _ = emit_pos^
        _ = emit_mapq^
        _ = emit_flag^
        _ = emit_sl^
        _ = emit_sr^
        _ = emit_nm^
        _ = emit_indel^
        _ = h_n1_name_a^
        _ = h_n1_name_n^
        _ = h_n1_orig_a^
        _ = h_n1_orig_n^
        _ = h_n1_qual_a^
        _ = h_n1_qual_n^
        _ = h_n2_name_a^
        _ = h_n2_name_n^
        _ = h_n2_orig_a^
        _ = h_n2_orig_n^
        _ = h_n2_qual_a^
        _ = h_n2_qual_n^
        _ = h_seq_a^
        _ = rg_s^
        var t_sort = time_mod.perf_counter() * 0
        if emit_bam:
            var t_s0 = time_mod.perf_counter()
            var t_g0s: PythonObject
            var n_dups = 0
            if use_runs:
                if n_reads > 0:
                    _flush_sorted_bam_run(
                        api,
                        n_reads,
                        do_markdup,
                        bam_arena,
                        bam_runs,
                        Int(h_coord.unsafe_ptr()),
                        Int(h_dhi.unsafe_ptr()),
                        Int(h_dlo.unsafe_ptr()),
                        Int(h_score.unsafe_ptr()),
                        Int(h_pair.unsafe_ptr()),
                        Int(h_dup.unsafe_ptr()),
                        Int(h_perm.unsafe_ptr()),
                        Int(h_dupperm.unsafe_ptr()),
                        Int(h_rec.unsafe_ptr()),
                        Int(h_len.unsafe_ptr()),
                        Int(bam_blob.unsafe_ptr()),
                        bam_cap,
                    )
                    n_total += n_reads
                    n_reads = 0
                t_sort = time_mod.perf_counter() - t_s0
                t_g0s = time_mod.perf_counter()
                if use_mojo_bgzf:
                    n_dups = merge_sorted_bam_runs(
                        mojo_bam_w,
                        String(bam_runs.runs_dir()),
                        Int(py=bam_runs.n_runs()),
                        do_markdup,
                    )
                    mojo_bam_w.close()
                else:
                    n_dups = Int(py=bam_runs.merge_into(bam_w, do_markdup))
                    bam_w.close()
            else:
                if n_reads > 0:
                    n_dups = gpu_sort_markdup(
                        api,
                        n_reads,
                        Int(h_coord.unsafe_ptr()),
                        Int(h_dhi.unsafe_ptr()),
                        Int(h_dlo.unsafe_ptr()),
                        Int(h_score.unsafe_ptr()),
                        Int(h_pair.unsafe_ptr()),
                        Int(h_dup.unsafe_ptr()),
                        Int(h_perm.unsafe_ptr()),
                        do_markdup,
                        0,
                    )
                t_sort = time_mod.perf_counter() - t_s0
                t_g0s = time_mod.perf_counter()
                if n_reads > 0:
                    if use_mojo_bgzf:
                        _gather_perm_to_mojo_writer(
                            mojo_bam_w,
                            n_reads,
                            bam_arena,
                            Int(h_perm.unsafe_ptr()),
                            Int(h_rec.unsafe_ptr()),
                            Int(h_len.unsafe_ptr()),
                            Int(h_dup.unsafe_ptr()),
                            Int(bam_blob.unsafe_ptr()),
                            bam_cap,
                            True,
                        )
                    else:
                        _gather_perm_to_writer(
                            bam_w,
                            n_reads,
                            bam_arena,
                            Int(h_perm.unsafe_ptr()),
                            Int(h_rec.unsafe_ptr()),
                            Int(h_len.unsafe_ptr()),
                            Int(h_dup.unsafe_ptr()),
                            Int(bam_blob.unsafe_ptr()),
                            bam_cap,
                            True,
                        )
                n_total = n_reads
                if use_mojo_bgzf:
                    mojo_bam_w.close()
                else:
                    bam_w.close()
            t_emit = t_emit + (time_mod.perf_counter() - t_g0s)
            var n_run_out = 0
            if use_runs:
                n_run_out = Int(py=bam_runs.n_runs())
            var sort_mode_done = String("oneshot")
            if use_runs:
                sort_mode_done = String("tile-merge")
            print(
                "MojoLinear GPU-fm sort_markdup_s=",
                t_sort,
                " gather_bgzf_s=",
                time_mod.perf_counter() - t_g0s,
                " arena_bytes=",
                Int(py=bam_arena.nbytes()),
                " sort_mode=",
                sort_mode_done,
                " runs=",
                n_run_out,
                " dups_marked=",
                n_dups,
            )
        else:
            fh.close()
        var t_map1 = time_mod.perf_counter()
        # Keep all pinned sort/emit sidecar buffers alive until after
        # gpu_sort_markdup and _gather_perm_* finish (prevents Mojo ASAP UAF).
        _ = h_coord^
        _ = h_dhi^
        _ = h_dlo^
        _ = h_rec^
        _ = h_len^
        _ = h_score^
        _ = h_pair^
        _ = h_perm^
        _ = h_dup^
        _ = h_dupperm^
        _ = bam_blob^
        print(
            "wrote records -> ",
            out_sam,
            " mapped_records=",
            n_mapped,
            " reads=",
            n_total,
            " backend=gpu-fm",
        )
        print(
            "MojoLinear GPU-fm map_wall_s=",
            t_map1 - t_map0,
            " gpu_kernel_s=",
            t_gpu,
            " emit_s=",
            t_emit,
            " sort_s=",
            t_sort,
            " fastq_s=",
            t_fastq,
            " reads=",
            n_reads,
        )
        return n_mapped
