# GPU coordinate sort + Picard-style PE markdup for native FM BAM.
#
# LSD 8-bit radix on 64-bit keys, tiled so device working set is O(tile) not
# O(n). Default tile = n (one shot). METHYLGRAPHER_FM_SORT_TILE forces smaller
# tiles; host k-way merge reconstructs global order. Oneshot runs GPU 128-bit
# (dhi, dlo) radix sort + pure-Mojo Picard scan; tiled path marks in ``merge_into``.

from std.collections import Dict, List
from std.memory import Pointer, unsafe_memcpy
from std.os import getenv
from std.sys import has_accelerator


def picard_markdup_from_sorted_order(
    n: Int,
    sorted_idx_addr: Int,
    dup_hi_addr: Int,
    dup_lo_addr: Int,
    score_addr: Int,
    pair_addr: Int,
    is_dup_addr: Int,
    mut pairs_marked: Int,
    mut singletons_marked: Int,
    mut mate_key_mismatch: Int,
) -> Int:
    """Pure-Mojo Picard-style markdup over ``n`` records in ``(dhi, dlo, orig)`` order.

    Enforces:
    - Unmapped records (``dhi == ~0``) are never marked.
    - Equal-key groups pick the winner maximizing ``score``, tie-breaking by
      lowest ``pair`` id then lowest original index.
    - Picard "paired-end beats fragment/singleton": any surviving half-mapped
      singleton (``dlo == 0``) whose 5' end matches either end (``dhi`` or
      ``dlo``) of a both-mapped pair (``dlo != 0``) is marked duplicate.
    - Logs adjacent mate key mismatches for paired records sharing ``pair[i]``.
    """
    pairs_marked = 0
    singletons_marked = 0
    mate_key_mismatch = 0
    if n <= 0:
        return 0
    var sorted_idx = Pointer[UInt32, MutAnyOrigin](
        unsafe_from_address=sorted_idx_addr
    )
    var p_dhi = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=dup_hi_addr)
    var p_dlo = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=dup_lo_addr)
    var p_score = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=score_addr)
    var p_pair = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=pair_addr)
    var p_dup = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=is_dup_addr)
    var zi = 0
    while zi < n:
        p_dup[unsafe_offset=zi] = 0
        zi += 1
    var sentinel = ~UInt64(0)
    var singleton_winner = Dict[UInt64, Int]()
    var gi = 0
    while gi < n:
        var o0 = Int(sorted_idx[unsafe_offset=gi])
        var hi0 = p_dhi[unsafe_offset=o0]
        if hi0 == sentinel:
            p_dup[unsafe_offset=o0] = 0
            gi += 1
            continue
        var lo0 = p_dlo[unsafe_offset=o0]
        var gj = gi + 1
        while gj < n:
            var oj = Int(sorted_idx[unsafe_offset=gj])
            if p_dhi[unsafe_offset=oj] != hi0 or p_dlo[unsafe_offset=oj] != lo0:
                break
            gj += 1
        var best_pair = p_pair[unsafe_offset=o0]
        var best_score = p_score[unsafe_offset=o0]
        var best_orig = o0
        var gk = gi + 1
        while gk < gj:
            var ok = Int(sorted_idx[unsafe_offset=gk])
            var sc = p_score[unsafe_offset=ok]
            var pid = p_pair[unsafe_offset=ok]
            if (
                sc > best_score
                or (sc == best_score and pid < best_pair)
                or (sc == best_score and pid == best_pair and ok < best_orig)
            ):
                best_score = sc
                best_pair = pid
                best_orig = ok
            gk += 1
        var is_frag = lo0 == 0
        gk = gi
        while gk < gj:
            var ok2 = Int(sorted_idx[unsafe_offset=gk])
            if p_pair[unsafe_offset=ok2] != best_pair:
                p_dup[unsafe_offset=ok2] = 1
                if is_frag:
                    singletons_marked += 1
                else:
                    pairs_marked += 1
            else:
                p_dup[unsafe_offset=ok2] = 0
            gk += 1
        if is_frag:
            singleton_winner[hi0] = best_orig
        gi = gj

    # Picard rule: a both-mapped pair beats any singleton/fragment sharing either end.
    if len(singleton_winner) > 0:
        var i = 0
        while i < n:
            var hi = p_dhi[unsafe_offset=i]
            var lo = p_dlo[unsafe_offset=i]
            if hi != sentinel and lo != 0:
                var found_hi = singleton_winner.get(hi)
                if found_hi:
                    var w = found_hi.value()
                    if w >= 0 and p_dup[unsafe_offset=w] == 0:
                        p_dup[unsafe_offset=w] = 1
                        singletons_marked += 1
                        singleton_winner[hi] = -1
                var found_lo = singleton_winner.get(lo)
                if found_lo:
                    var w2 = found_lo.value()
                    if w2 >= 0 and p_dup[unsafe_offset=w2] == 0:
                        p_dup[unsafe_offset=w2] = 1
                        singletons_marked += 1
                        singleton_winner[lo] = -1
            i += 1

    # Diagnostic invariant check for paired records emitted adjacently.
    var mi = 0
    while mi + 1 < n:
        if p_pair[unsafe_offset=mi] == p_pair[unsafe_offset=mi + 1]:
            var ha = p_dhi[unsafe_offset=mi]
            var hb = p_dhi[unsafe_offset=mi + 1]
            if ha != sentinel and hb != sentinel:
                if ha != hb or p_dlo[unsafe_offset=mi] != p_dlo[unsafe_offset=mi + 1]:
                    mate_key_mismatch += 1
            mi += 2
        else:
            mi += 1

    return pairs_marked + singletons_marked


def _sort_tile_size(n: Int) raises -> Int:
    var raw = getenv("METHYLGRAPHER_FM_SORT_TILE", "0")
    var t = Int(raw)
    if t < 1 or t >= n:
        return n
    return t


def gpu_sort_markdup(
    api: String,
    n: Int,
    coord_addr: Int,
    dup_hi_addr: Int,
    dup_lo_addr: Int,
    score_addr: Int,
    pair_addr: Int,
    is_dup_addr: Int,
    perm_addr: Int,
    do_markdup: Bool,
    dup_perm_addr: Int,
) raises -> Int:
    """Sort ``n`` records. Writes original-order ``is_dup`` and coord ``perm``.

    Returns duplicate reads marked (0 when ``dup_perm_addr != 0`` — tile-merge
    marks in ``BamRunStore.merge_into``).

    Addresses are host pointers to UInt64 (coord/dup_*) or UInt32
    (score/pair/is_dup/perm) arrays of length ``n``.
    """
    if n <= 0:
        return 0
    comptime if not has_accelerator():
        raise Error("gpu_sort_markdup requires accelerator build")
    else:
        from max.gpu import block_dim, block_idx, thread_idx
        from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer

        comptime RADIX_R = 256
        comptime BINS = 256
        comptime BLOCK = 256

        def init_idx_kernel(
            idx: Pointer[UInt32, MutAnyOrigin], n0: Int64
        ):
            var i = Int64(block_idx.x * block_dim.x + thread_idx.x)
            if i < n0:
                idx[unsafe_offset=i] = UInt32(i)

        def hist_kernel(
            keys: Pointer[UInt64, MutAnyOrigin],
            n0: Int64,
            shift: Int64,
            n_threads: Int64,
            hist: Pointer[UInt32, MutAnyOrigin],
        ):
            var t = Int64(block_idx.x * block_dim.x + thread_idx.x)
            if t >= n_threads:
                return
            var base = t * BINS
            var d = Int64(0)
            while d < BINS:
                hist[unsafe_offset=base + d] = 0
                d += 1
            var start = t * RADIX_R
            var end = start + RADIX_R
            if end > n0:
                end = n0
            var i = start
            while i < end:
                var digit = Int64((keys[unsafe_offset=i] >> UInt64(shift)) & 255)
                hist[unsafe_offset=base + digit] = hist[unsafe_offset=base + digit] + 1
                i += 1

        def col_sum_kernel(
            hist: Pointer[UInt32, MutAnyOrigin],
            n_threads: Int64,
            totals: Pointer[UInt32, MutAnyOrigin],
        ):
            var d = Int64(block_idx.x * block_dim.x + thread_idx.x)
            if d >= BINS:
                return
            var s: UInt32 = 0
            var t = Int64(0)
            while t < n_threads:
                s = s + hist[unsafe_offset=t * BINS + d]
                t += 1
            totals[unsafe_offset=d] = s

        def scan_hist_kernel(
            hist: Pointer[UInt32, MutAnyOrigin],
            n_threads: Int64,
            digit_base: Pointer[UInt32, MutAnyOrigin],
            offsets: Pointer[UInt32, MutAnyOrigin],
        ):
            var d = Int64(block_idx.x * block_dim.x + thread_idx.x)
            if d >= BINS:
                return
            var running = digit_base[unsafe_offset=d]
            var t = Int64(0)
            while t < n_threads:
                var slot = t * BINS + d
                var c = hist[unsafe_offset=slot]
                offsets[unsafe_offset=slot] = running
                running = running + c
                t += 1

        def scatter_kernel(
            keys_in: Pointer[UInt64, MutAnyOrigin],
            idx_in: Pointer[UInt32, MutAnyOrigin],
            keys_out: Pointer[UInt64, MutAnyOrigin],
            idx_out: Pointer[UInt32, MutAnyOrigin],
            n0: Int64,
            shift: Int64,
            n_threads: Int64,
            offsets: Pointer[UInt32, MutAnyOrigin],
        ):
            var t = Int64(block_idx.x * block_dim.x + thread_idx.x)
            if t >= n_threads:
                return
            var local = Array[UInt32, BINS](fill=UInt32(0))
            var start = t * RADIX_R
            var end = start + RADIX_R
            if end > n0:
                end = n0
            var i = start
            while i < end:
                var digit = Int64((keys_in[unsafe_offset=i] >> UInt64(shift)) & 255)
                var pos = Int64(offsets[unsafe_offset=t * BINS + digit] + local[digit])
                local[digit] = local[digit] + 1
                keys_out[unsafe_offset=pos] = keys_in[unsafe_offset=i]
                idx_out[unsafe_offset=pos] = idx_in[unsafe_offset=i]
                i += 1

        def permute_u64_kernel(
            src: Pointer[UInt64, MutAnyOrigin],
            perm: Pointer[UInt32, MutAnyOrigin],
            dst: Pointer[UInt64, MutAnyOrigin],
            n0: Int64,
        ):
            var i = Int64(block_idx.x * block_dim.x + thread_idx.x)
            if i < n0:
                dst[unsafe_offset=i] = src[unsafe_offset=Int64(perm[unsafe_offset=i])]

        def radix8(
            ctx: DeviceContext,
            mut ka: DeviceBuffer[DType.uint64],
            mut kb: DeviceBuffer[DType.uint64],
            mut ia: DeviceBuffer[DType.uint32],
            mut ib: DeviceBuffer[DType.uint32],
            mut hist: DeviceBuffer[DType.uint32],
            mut offb: DeviceBuffer[DType.uint32],
            mut tot: DeviceBuffer[DType.uint32],
            mut h_tot: HostBuffer[DType.uint32],
            mut h_base: HostBuffer[DType.uint32],
            n_t: Int,
        ) raises:
            var n_threads = (n_t + RADIX_R - 1) // RADIX_R
            var grid_t = (n_threads + BLOCK - 1) // BLOCK
            var p = 0
            while p < 8:
                var shift = p * 8
                var keys_in = Pointer[UInt64, MutAnyOrigin](
                    unsafe_from_address=Int(ka.unsafe_ptr())
                )
                var keys_out = Pointer[UInt64, MutAnyOrigin](
                    unsafe_from_address=Int(kb.unsafe_ptr())
                )
                var idx_in = Pointer[UInt32, MutAnyOrigin](
                    unsafe_from_address=Int(ia.unsafe_ptr())
                )
                var idx_out = Pointer[UInt32, MutAnyOrigin](
                    unsafe_from_address=Int(ib.unsafe_ptr())
                )
                if (p & 1) == 1:
                    keys_in = Pointer[UInt64, MutAnyOrigin](
                        unsafe_from_address=Int(kb.unsafe_ptr())
                    )
                    keys_out = Pointer[UInt64, MutAnyOrigin](
                        unsafe_from_address=Int(ka.unsafe_ptr())
                    )
                    idx_in = Pointer[UInt32, MutAnyOrigin](
                        unsafe_from_address=Int(ib.unsafe_ptr())
                    )
                    idx_out = Pointer[UInt32, MutAnyOrigin](
                        unsafe_from_address=Int(ia.unsafe_ptr())
                    )
                ctx.enqueue_function[hist_kernel](
                    keys_in,
                    Int64(n_t),
                    Int64(shift),
                    Int64(n_threads),
                    hist.unsafe_ptr(),
                    grid_dim=grid_t,
                    block_dim=BLOCK,
                )
                ctx.enqueue_function[col_sum_kernel](
                    hist.unsafe_ptr(),
                    Int64(n_threads),
                    tot.unsafe_ptr(),
                    grid_dim=1,
                    block_dim=BINS,
                )
                ctx.enqueue_copy(src_buf=tot, dst_buf=h_tot)
                ctx.synchronize()
                var run: UInt32 = 0
                var d = 0
                while d < BINS:
                    h_base[d] = run
                    run = run + h_tot[d]
                    d += 1
                ctx.enqueue_copy(src_buf=h_base, dst_buf=tot)
                ctx.enqueue_function[scan_hist_kernel](
                    hist.unsafe_ptr(),
                    Int64(n_threads),
                    tot.unsafe_ptr(),
                    offb.unsafe_ptr(),
                    grid_dim=1,
                    block_dim=BINS,
                )
                ctx.enqueue_function[scatter_kernel](
                    keys_in,
                    idx_in,
                    keys_out,
                    idx_out,
                    Int64(n_t),
                    Int64(shift),
                    Int64(n_threads),
                    offb.unsafe_ptr(),
                    grid_dim=grid_t,
                    block_dim=BLOCK,
                )
                p += 1

        var tile = _sort_tile_size(n)
        var n_tiles = (n + tile - 1) // tile
        print(
            "MojoLinear GPU-fm sort n=",
            n,
            " tile=",
            tile,
            " tiles=",
            n_tiles,
        )
        var ctx = DeviceContext(api=api)
        # Read directly from caller-owned live pinned host buffers (no redundant 2.5 GiB copy).
        var p_coord = Pointer[UInt64, MutAnyOrigin](
            unsafe_from_address=coord_addr
        )
        var p_dhi = Pointer[UInt64, MutAnyOrigin](
            unsafe_from_address=dup_hi_addr
        )
        var p_dlo = Pointer[UInt64, MutAnyOrigin](
            unsafe_from_address=dup_lo_addr
        )
        var hist_n = ((tile + RADIX_R - 1) // RADIX_R) * BINS
        var d_key_a = ctx.enqueue_create_buffer[DType.uint64](tile)
        var d_key_b = ctx.enqueue_create_buffer[DType.uint64](tile)
        var d_idx_a = ctx.enqueue_create_buffer[DType.uint32](tile)
        var d_idx_b = ctx.enqueue_create_buffer[DType.uint32](tile)
        var d_hist = ctx.enqueue_create_buffer[DType.uint32](hist_n)
        var d_off = ctx.enqueue_create_buffer[DType.uint32](hist_n)
        var d_tot = ctx.enqueue_create_buffer[DType.uint32](BINS)
        var d_hi_src = ctx.enqueue_create_buffer[DType.uint64](tile)
        var h_tot = ctx.enqueue_create_host_buffer[DType.uint32](BINS)
        var h_base = ctx.enqueue_create_host_buffer[DType.uint32](BINS)
        var h_tile_key = ctx.enqueue_create_host_buffer[DType.uint64](tile)
        var h_tile_hi = ctx.enqueue_create_host_buffer[DType.uint64](tile)
        var h_tile_idx = ctx.enqueue_create_host_buffer[DType.uint32](tile)
        var run_orig = ctx.enqueue_create_host_buffer[DType.uint32](n)
        var tlen = List[Int](length=n_tiles, fill=0)
        var ti = 0
        while ti < n_tiles:
            var b = ti * tile
            var nt = tile
            if b + nt > n:
                nt = n - b
            tlen[ti] = nt
            ti += 1

        var p_dup_out = Pointer[UInt32, MutAnyOrigin](
            unsafe_from_address=is_dup_addr
        )
        var zi = 0
        while zi < n:
            p_dup_out[unsafe_offset=zi] = 0
            zi += 1

        var n_marked = 0
        var pairs_marked = 0
        var singletons_marked = 0
        var mate_key_mismatch = 0

        var t = 0
        while t < n_tiles:
            if not do_markdup:
                t += 1
                continue
            var base = t * tile
            var n_t = tlen[t]
            var grid_n = (n_t + BLOCK - 1) // BLOCK
            unsafe_memcpy(
                dest=h_tile_key.unsafe_ptr(),
                src=p_dlo.unsafe_offset(base),
                count=n_t,
            )
            ctx.enqueue_copy(src_buf=h_tile_key, dst_buf=d_key_a)
            ctx.enqueue_function[init_idx_kernel](
                d_idx_a.unsafe_ptr(),
                Int64(n_t),
                grid_dim=grid_n,
                block_dim=BLOCK,
            )
            radix8(
                ctx,
                d_key_a,
                d_key_b,
                d_idx_a,
                d_idx_b,
                d_hist,
                d_off,
                d_tot,
                h_tot,
                h_base,
                n_t,
            )
            unsafe_memcpy(
                dest=h_tile_hi.unsafe_ptr(),
                src=p_dhi.unsafe_offset(base),
                count=n_t,
            )
            ctx.enqueue_copy(src_buf=h_tile_hi, dst_buf=d_hi_src)
            ctx.enqueue_function[permute_u64_kernel](
                d_hi_src.unsafe_ptr(),
                d_idx_a.unsafe_ptr(),
                d_key_a.unsafe_ptr(),
                Int64(n_t),
                grid_dim=grid_n,
                block_dim=BLOCK,
            )
            radix8(
                ctx,
                d_key_a,
                d_key_b,
                d_idx_a,
                d_idx_b,
                d_hist,
                d_off,
                d_tot,
                h_tot,
                h_base,
                n_t,
            )
            ctx.enqueue_copy(src_buf=d_idx_a, dst_buf=h_tile_idx)
            ctx.synchronize()
            var i = 0
            while i < n_t:
                var loc = Int(h_tile_idx[i])
                run_orig[base + i] = UInt32(base + loc)
                i += 1
            t += 1

        if do_markdup:
            if n_tiles == 1:
                if dup_perm_addr != 0:
                    unsafe_memcpy(
                        dest=Pointer[UInt32, MutAnyOrigin](
                            unsafe_from_address=dup_perm_addr
                        ),
                        src=run_orig.unsafe_ptr(),
                        count=n,
                    )
                else:
                    n_marked = picard_markdup_from_sorted_order(
                        n,
                        Int(run_orig.unsafe_ptr()),
                        dup_hi_addr,
                        dup_lo_addr,
                        score_addr,
                        pair_addr,
                        is_dup_addr,
                        pairs_marked,
                        singletons_marked,
                        mate_key_mismatch,
                    )
                    print(
                        "MojoLinear GPU-fm markdup dups_marked=",
                        n_marked,
                        " pair_dups=",
                        pairs_marked,
                        " singleton_dups=",
                        singletons_marked,
                        " mate_key_mismatch=",
                        mate_key_mismatch,
                        " n=",
                        n,
                    )
            else:
                var merged = ctx.enqueue_create_host_buffer[DType.uint32](n)
                var head = List[Int](length=n_tiles, fill=0)
                var out_i = 0
                while out_i < n:
                    var best = -1
                    var t2 = 0
                    while t2 < n_tiles:
                        if head[t2] < tlen[t2]:
                            var o = Int(run_orig[t2 * tile + head[t2]])
                            if best < 0:
                                best = t2
                            else:
                                var bo = Int(run_orig[best * tile + head[best]])
                                var hi = p_dhi[unsafe_offset=o]
                                var bhi = p_dhi[unsafe_offset=bo]
                                var lo = p_dlo[unsafe_offset=o]
                                var blo = p_dlo[unsafe_offset=bo]
                                var take = False
                                if hi < bhi:
                                    take = True
                                elif hi == bhi:
                                    if lo < blo:
                                        take = True
                                    elif lo == blo and o < bo:
                                        take = True
                                if take:
                                    best = t2
                        t2 += 1
                    merged[out_i] = run_orig[best * tile + head[best]]
                    head[best] = head[best] + 1
                    out_i += 1
                if dup_perm_addr != 0:
                    unsafe_memcpy(
                        dest=Pointer[UInt32, MutAnyOrigin](
                            unsafe_from_address=dup_perm_addr
                        ),
                        src=merged.unsafe_ptr(),
                        count=n,
                    )
                else:
                    n_marked = picard_markdup_from_sorted_order(
                        n,
                        Int(merged.unsafe_ptr()),
                        dup_hi_addr,
                        dup_lo_addr,
                        score_addr,
                        pair_addr,
                        is_dup_addr,
                        pairs_marked,
                        singletons_marked,
                        mate_key_mismatch,
                    )
                    print(
                        "MojoLinear GPU-fm markdup dups_marked=",
                        n_marked,
                        " pair_dups=",
                        pairs_marked,
                        " singleton_dups=",
                        singletons_marked,
                        " mate_key_mismatch=",
                        mate_key_mismatch,
                        " n=",
                        n,
                    )
                _ = merged^

        t = 0
        while t < n_tiles:
            var base2 = t * tile
            var n_t2 = tlen[t]
            var grid_n2 = (n_t2 + BLOCK - 1) // BLOCK
            unsafe_memcpy(
                dest=h_tile_key.unsafe_ptr(),
                src=p_coord.unsafe_offset(base2),
                count=n_t2,
            )
            ctx.enqueue_copy(src_buf=h_tile_key, dst_buf=d_key_a)
            ctx.enqueue_function[init_idx_kernel](
                d_idx_a.unsafe_ptr(),
                Int64(n_t2),
                grid_dim=grid_n2,
                block_dim=BLOCK,
            )
            radix8(
                ctx,
                d_key_a,
                d_key_b,
                d_idx_a,
                d_idx_b,
                d_hist,
                d_off,
                d_tot,
                h_tot,
                h_base,
                n_t2,
            )
            ctx.enqueue_copy(src_buf=d_idx_a, dst_buf=h_tile_idx)
            ctx.synchronize()
            var j = 0
            while j < n_t2:
                var loc2 = Int(h_tile_idx[j])
                run_orig[base2 + j] = UInt32(base2 + loc2)
                j += 1
            t += 1

        if n_tiles == 1:
            unsafe_memcpy(
                dest=Pointer[UInt32, MutAnyOrigin](
                    unsafe_from_address=perm_addr
                ),
                src=run_orig.unsafe_ptr(),
                count=n,
            )
        else:
            var h_perm = ctx.enqueue_create_host_buffer[DType.uint32](n)
            var headc = List[Int](length=n_tiles, fill=0)
            var out_c = 0
            while out_c < n:
                var bestc = -1
                var t3 = 0
                while t3 < n_tiles:
                    if headc[t3] < tlen[t3]:
                        var oc = Int(run_orig[t3 * tile + headc[t3]])
                        if bestc < 0:
                            bestc = t3
                        else:
                            var boc = Int(run_orig[bestc * tile + headc[bestc]])
                            var ck = p_coord[unsafe_offset=oc]
                            var bck = p_coord[unsafe_offset=boc]
                            if ck < bck or (ck == bck and oc < boc):
                                bestc = t3
                    t3 += 1
                h_perm[out_c] = run_orig[bestc * tile + headc[bestc]]
                headc[bestc] = headc[bestc] + 1
                out_c += 1
            unsafe_memcpy(
                dest=Pointer[UInt32, MutAnyOrigin](
                    unsafe_from_address=perm_addr
                ),
                src=h_perm.unsafe_ptr(),
                count=n,
            )
            _ = h_perm^

        if dup_perm_addr != 0 and not do_markdup:
            var dp2 = Pointer[UInt32, MutAnyOrigin](
                unsafe_from_address=dup_perm_addr
            )
            var ii = 0
            while ii < n:
                dp2[unsafe_offset=ii] = UInt32(ii)
                ii += 1
        ctx.synchronize()
        _ = d_key_a^
        _ = d_key_b^
        _ = d_idx_a^
        _ = d_idx_b^
        _ = d_hist^
        _ = d_off^
        _ = d_tot^
        _ = d_hi_src^
        _ = h_tot^
        _ = h_base^
        _ = h_tile_key^
        _ = h_tile_hi^
        _ = h_tile_idx^
        _ = run_orig^
        return n_marked
