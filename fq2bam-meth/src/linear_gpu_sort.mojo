# GPU coordinate sort + Picard-style PE markdup for native FM BAM.
#
# LSD 8-bit radix on 64-bit keys, tiled so device working set is O(tile) not
# O(n). Default tile = n (one shot, same as before). METHYLGRAPHER_FM_SORT_TILE
# forces smaller tiles; host k-way merge reconstructs global order. Oneshot markdup
# uses host argsort (``markdup_from_addrs``); tile-merge uses ``order_run_perms``.

from std.collections import List
from std.memory import Pointer, unsafe_memcpy
from std.os import getenv
from std.sys import has_accelerator
from std.python import Python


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
    """GPU coordinate sort; optional host Picard markdup (oneshot only).

    Returns duplicate reads marked (0 when ``dup_perm_addr != 0`` — tile-merge
  marks in ``BamRunStore.merge_into`` after ``order_run_perms``).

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
        var h_coord = ctx.enqueue_create_host_buffer[DType.uint64](n)
        unsafe_memcpy(
            dest=h_coord.unsafe_ptr(),
            src=Pointer[UInt64, MutAnyOrigin](
                unsafe_from_address=coord_addr
            ),
            count=n,
        )

        var hist_n = ((tile + RADIX_R - 1) // RADIX_R) * BINS
        var d_key_a = ctx.enqueue_create_buffer[DType.uint64](tile)
        var d_key_b = ctx.enqueue_create_buffer[DType.uint64](tile)
        var d_idx_a = ctx.enqueue_create_buffer[DType.uint32](tile)
        var d_idx_b = ctx.enqueue_create_buffer[DType.uint32](tile)
        var d_hist = ctx.enqueue_create_buffer[DType.uint32](hist_n)
        var d_off = ctx.enqueue_create_buffer[DType.uint32](hist_n)
        var d_tot = ctx.enqueue_create_buffer[DType.uint32](BINS)
        var h_tot = ctx.enqueue_create_host_buffer[DType.uint32](BINS)
        var h_base = ctx.enqueue_create_host_buffer[DType.uint32](BINS)
        var h_tile_key = ctx.enqueue_create_host_buffer[DType.uint64](tile)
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

        var n_marked = 0
        var t = 0
        while t < n_tiles:
            var base2 = t * tile
            var n_t2 = tlen[t]
            var grid_n2 = (n_t2 + BLOCK - 1) // BLOCK
            unsafe_memcpy(
                dest=h_tile_key.unsafe_ptr(),
                src=h_coord.unsafe_ptr().unsafe_offset(base2),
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
                        var ck = h_coord[oc]
                        var bck = h_coord[boc]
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
        if do_markdup and dup_perm_addr == 0:
            var py = Python.import_module("bam_emit")
            n_marked = Int(
                py=py.markdup_from_addrs(
                    n,
                    dup_hi_addr,
                    dup_lo_addr,
                    score_addr,
                    pair_addr,
                    is_dup_addr,
                    0,
                )
            )
        else:
            var dp = Pointer[UInt32, MutAnyOrigin](
                unsafe_from_address=is_dup_addr
            )
            var zi = 0
            while zi < n:
                dp[unsafe_offset=zi] = 0
                zi += 1
        if dup_perm_addr != 0 and not do_markdup:
            var dp2 = Pointer[UInt32, MutAnyOrigin](
                unsafe_from_address=dup_perm_addr
            )
            var ii = 0
            while ii < n:
                dp2[unsafe_offset=ii] = UInt32(ii)
                ii += 1
        return n_marked