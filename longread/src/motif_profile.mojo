# Portable bacterial RM motif accumulation kernels (MIT).
# Same results on NVIDIA CUDA, AMD HIP (ROCm) and CPU: GPU backends launch
# ``kmer_hist_kernel`` through MAX DeviceContext (gpu-common); CPU runs the
# native Mojo host loop. Used by motif_engine.mojo (MojoMotifProfile).

from std.collections import List
from std.sys import has_accelerator

from gpu_device import require_device_or_raise, select_device
from gpu_kernels import _device_api, is_gpu_backend_label, probe_device_context


def probe_motif_device(device: String) raises -> String:
    return probe_device_context(select_device(device))


def require_motif_device(device: String) raises -> String:
    return require_device_or_raise(device)


def is_gpu_backend(backend: String) -> Bool:
    return is_gpu_backend_label(backend)


def accumulate_kmer_meth_host(
    codes: List[Int32], is_meth: List[UInt32], n_bins: Int,
    mut meth_counts: List[UInt32], mut total_counts: List[UInt32],
):
    """Host reference: per-bin methylated / total counts (codes <0 skipped)."""
    meth_counts = List[UInt32](length=n_bins, fill=0)
    total_counts = List[UInt32](length=n_bins, fill=0)
    for i in range(len(codes)):
        var c = Int(codes[i])
        if c < 0 or c >= n_bins:
            continue
        total_counts[c] += 1
        meth_counts[c] += is_meth[i]


def accumulate_kmer_meth_device(
    resolved: String, backend: String,
    codes: List[Int32], is_meth: List[UInt32], n_bins: Int,
    mut meth_counts: List[UInt32], mut total_counts: List[UInt32],
) raises:
    """Accumulate on the probed backend (atomic histogram kernel on GPU)."""
    var batches = List[List[Int32]]()
    batches.append(codes.copy())
    var meth_batches = List[List[UInt32]]()
    meth_batches.append(is_meth.copy())
    var bins_list = List[Int]()
    bins_list.append(n_bins)
    var out_m = List[List[UInt32]]()
    var out_t = List[List[UInt32]]()
    accumulate_kmer_meth_batch_device(
        resolved, backend, batches, meth_batches, bins_list, out_m, out_t
    )
    meth_counts = out_m[0].copy()
    total_counts = out_t[0].copy()


def accumulate_kmer_meth_batch_device(
    resolved: String,
    backend: String,
    codes_batch: List[List[Int32]],
    meth_batch: List[List[UInt32]],
    bins_batch: List[Int],
    mut out_meth: List[List[UInt32]],
    mut out_total: List[List[UInt32]],
) raises:
    """Accumulate a batch of histogram jobs while opening DeviceContext once."""
    var n_jobs = len(codes_batch)
    out_meth = List[List[UInt32]]()
    out_total = List[List[UInt32]]()
    if n_jobs == 0:
        return
    comptime if has_accelerator():
        from std.atomic import Atomic
        from max.gpu import block_dim, block_idx, thread_idx
        from max.gpu.host import DeviceContext
        from std.memory import Pointer, unsafe_memcpy

        def kmer_hist_kernel(
            codes_p: Pointer[Int32, MutAnyOrigin],
            meth_flag: Pointer[UInt32, MutAnyOrigin],
            dst_meth: Pointer[UInt32, MutAnyOrigin],
            dst_total: Pointer[UInt32, MutAnyOrigin],
            n: Int64,
            bins: Int64,
        ):
            var i = Int64(block_idx.x * block_dim.x + thread_idx.x)
            if i >= n:
                return
            var c = Int64(codes_p[unsafe_offset=i])
            if c < 0 or c >= bins:
                return
            _ = Atomic[UInt32].fetch_add(dst_total.unsafe_offset(c), UInt32(1))
            var m = meth_flag[unsafe_offset=i]
            if m != 0:
                _ = Atomic[UInt32].fetch_add(dst_meth.unsafe_offset(c), m)

        if is_gpu_backend(backend):
            var ctx = DeviceContext(api=_device_api(resolved))
            for ji in range(n_jobs):
                ref codes = codes_batch[ji]
                ref is_meth = meth_batch[ji]
                var n_bins = bins_batch[ji]
                var n = len(codes)
                var mc = List[UInt32]()
                var tc = List[UInt32]()
                if n > 0 and n_bins > 0:
                    var host_codes = ctx.enqueue_create_host_buffer[DType.int32](n)
                    var host_meth = ctx.enqueue_create_host_buffer[DType.uint32](n)
                    var host_dm = ctx.enqueue_create_host_buffer[DType.uint32](n_bins)
                    var host_dt = ctx.enqueue_create_host_buffer[DType.uint32](n_bins)
                    ctx.synchronize()
                    unsafe_memcpy(dest=host_codes.unsafe_ptr(), src=codes.unsafe_ptr(), count=n)
                    unsafe_memcpy(dest=host_meth.unsafe_ptr(), src=is_meth.unsafe_ptr(), count=n)
                    for i in range(n_bins):
                        host_dm[i] = 0
                        host_dt[i] = 0
                    var dev_codes = ctx.enqueue_create_buffer[DType.int32](n)
                    var dev_meth = ctx.enqueue_create_buffer[DType.uint32](n)
                    var dev_dm = ctx.enqueue_create_buffer[DType.uint32](n_bins)
                    var dev_dt = ctx.enqueue_create_buffer[DType.uint32](n_bins)
                    ctx.enqueue_copy(src_buf=host_codes, dst_buf=dev_codes)
                    ctx.enqueue_copy(src_buf=host_meth, dst_buf=dev_meth)
                    ctx.enqueue_copy(src_buf=host_dm, dst_buf=dev_dm)
                    ctx.enqueue_copy(src_buf=host_dt, dst_buf=dev_dt)
                    comptime BLOCK = 256
                    ctx.enqueue_function[kmer_hist_kernel](
                        dev_codes.unsafe_ptr(),
                        dev_meth.unsafe_ptr(),
                        dev_dm.unsafe_ptr(),
                        dev_dt.unsafe_ptr(),
                        Int64(n),
                        Int64(n_bins),
                        grid_dim=(n + BLOCK - 1) // BLOCK,
                        block_dim=BLOCK,
                    )
                    ctx.enqueue_copy(src_buf=dev_dm, dst_buf=host_dm)
                    ctx.enqueue_copy(src_buf=dev_dt, dst_buf=host_dt)
                    ctx.synchronize()
                    mc = List[UInt32](length=n_bins, fill=0)
                    tc = List[UInt32](length=n_bins, fill=0)
                    unsafe_memcpy(dest=mc.unsafe_ptr(), src=host_dm.unsafe_ptr(), count=n_bins)
                    unsafe_memcpy(dest=tc.unsafe_ptr(), src=host_dt.unsafe_ptr(), count=n_bins)
                else:
                    accumulate_kmer_meth_host(codes, is_meth, n_bins, mc, tc)
                out_meth.append(mc^)
                out_total.append(tc^)
            return
    for ji in range(n_jobs):
        var mc = List[UInt32]()
        var tc = List[UInt32]()
        accumulate_kmer_meth_host(codes_batch[ji], meth_batch[ji], bins_batch[ji], mc, tc)
        out_meth.append(mc^)
        out_total.append(tc^)


def _smoke_motif_profile() raises:
    var codes = List[Int32]()
    var meth = List[UInt32]()
    var cv: List[Int] = [1, 1, 2, 3, 1, -1]
    var mv: List[Int] = [1, 1, 0, 1, 0, 1]
    for i in range(len(cv)):
        codes.append(Int32(cv[i]))
        meth.append(UInt32(mv[i]))
    var m = List[UInt32]()
    var t = List[UInt32]()
    accumulate_kmer_meth_host(codes, meth, 4, m, t)
    if m[1] != 2 or t[1] != 3 or t[0] != 0:
        raise Error("motif k-mer histogram accumulation smoke failed")


def main() raises:
    var device = String("auto")
    var resolved = select_device(device)
    var backend = probe_device_context(resolved)
    print("motif_profile probe backend=", backend)
    _smoke_motif_profile()
    print("motif_profile smoke ok")
