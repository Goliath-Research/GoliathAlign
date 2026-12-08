# Portable bacterial RM motif accumulation DeviceContext kernels (MIT).
# Works identically across NVIDIA CUDA, AMD HIP (ROCm), and CPU via gpu-common.

from std.python import Python, PythonObject
from std.sys import has_accelerator

from gpu_device import require_device_or_raise, select_device
from gpu_kernels import _device_api, probe_device_context


def probe_motif_device(device: String) raises -> String:
    return probe_device_context(select_device(device))


def require_motif_device(device: String) raises -> String:
    return require_device_or_raise(device)


def accumulate_kmer_meth_host(
    kmer_codes: PythonObject, is_meth: PythonObject, n_bins: Int
) raises -> PythonObject:
    """Host reference returning (meth_counts, total_counts) uint32 arrays."""
    var np = Python.import_module("numpy")
    var codes = np.asarray(kmer_codes, dtype=np.intp)
    var meth = np.asarray(is_meth, dtype=np.uint32)
    var meth_counts = np.zeros(n_bins, dtype=np.uint32)
    var total_counts = np.zeros(n_bins, dtype=np.uint32)
    var valid = (codes >= 0) & (codes < n_bins)
    var v_codes = codes[valid]
    var v_meth = meth[valid]
    np.add.at(total_counts, v_codes, 1)
    np.add.at(meth_counts, v_codes, v_meth)
    return Python.tuple(meth_counts, total_counts)


def accumulate_kmer_meth_on_device(
    device: String, kmer_codes: PythonObject, is_meth: PythonObject, n_bins: Int
) raises -> PythonObject:
    """Accumulate (meth_counts, total_counts) per motif k-mer code on NVIDIA/AMD/CPU."""
    var resolved = select_device(device)
    var backend = probe_device_context(resolved)

    comptime if has_accelerator():
        from std.atomic import Atomic
        from max.gpu import block_dim, block_idx, thread_idx
        from max.gpu.host import DeviceContext
        from std.memory import Pointer

        def kmer_hist_kernel(
            codes: Pointer[Int32, MutAnyOrigin],
            meth_flag: Pointer[UInt32, MutAnyOrigin],
            dst_meth: Pointer[UInt32, MutAnyOrigin],
            dst_total: Pointer[UInt32, MutAnyOrigin],
            n: Int64,
            bins: Int64,
        ):
            var i = Int64(block_idx.x * block_dim.x + thread_idx.x)
            if i >= n:
                return
            var c = Int64(codes[unsafe_offset=i])
            if c < 0 or c >= bins:
                return
            _ = Atomic[UInt32].fetch_add(dst_total.unsafe_offset(c), UInt32(1))
            var m = meth_flag[unsafe_offset=i]
            if m != 0:
                _ = Atomic[UInt32].fetch_add(dst_meth.unsafe_offset(c), m)

        if backend.startswith("devicecontext-cuda") or backend.startswith(
            "devicecontext-hip"
        ):
            var np = Python.import_module("numpy")
            var codes_h = np.ascontiguousarray(kmer_codes, dtype=np.int32)
            var meth_h = np.ascontiguousarray(is_meth, dtype=np.uint32)
            var n = Int(py=codes_h.shape[0])
            if n <= 0 or n_bins <= 0:
                return accumulate_kmer_meth_host(kmer_codes, is_meth, n_bins)

            var api = _device_api(resolved)
            var ctx = DeviceContext(api=api)
            var host_codes = ctx.enqueue_create_host_buffer[DType.int32](n)
            var host_meth_in = ctx.enqueue_create_host_buffer[DType.uint32](n)
            var host_dst_m = ctx.enqueue_create_host_buffer[DType.uint32](n_bins)
            var host_dst_t = ctx.enqueue_create_host_buffer[DType.uint32](n_bins)

            var i = 0
            while i < n:
                host_codes[i] = Int32(Int(py=codes_h[i]))
                host_meth_in[i] = UInt32(Int(py=meth_h[i]))
                i += 1
            i = 0
            while i < n_bins:
                host_dst_m[i] = UInt32(0)
                host_dst_t[i] = UInt32(0)
                i += 1

            var dev_codes = ctx.enqueue_create_buffer[DType.int32](n)
            var dev_meth_in = ctx.enqueue_create_buffer[DType.uint32](n)
            var dev_dst_m = ctx.enqueue_create_buffer[DType.uint32](n_bins)
            var dev_dst_t = ctx.enqueue_create_buffer[DType.uint32](n_bins)
            ctx.enqueue_copy(src_buf=host_codes, dst_buf=dev_codes)
            ctx.enqueue_copy(src_buf=host_meth_in, dst_buf=dev_meth_in)
            ctx.enqueue_copy(src_buf=host_dst_m, dst_buf=dev_dst_m)
            ctx.enqueue_copy(src_buf=host_dst_t, dst_buf=dev_dst_t)

            comptime BLOCK = 256
            var grid = (n + BLOCK - 1) // BLOCK
            ctx.enqueue_function[kmer_hist_kernel](
                dev_codes.unsafe_ptr(),
                dev_meth_in.unsafe_ptr(),
                dev_dst_m.unsafe_ptr(),
                dev_dst_t.unsafe_ptr(),
                Int64(n),
                Int64(n_bins),
                grid_dim=grid,
                block_dim=BLOCK,
            )
            ctx.enqueue_copy(src_buf=dev_dst_m, dst_buf=host_dst_m)
            ctx.enqueue_copy(src_buf=dev_dst_t, dst_buf=host_dst_t)
            ctx.synchronize()

            var out_m = np.zeros(n_bins, dtype=np.uint32)
            var out_t = np.zeros(n_bins, dtype=np.uint32)
            i = 0
            while i < n_bins:
                out_m[i] = Int(host_dst_m[i])
                out_t[i] = Int(host_dst_t[i])
                i += 1
            return Python.tuple(out_m, out_t)

    return accumulate_kmer_meth_host(kmer_codes, is_meth, n_bins)


def _smoke_motif_profile() raises:
    var np = Python.import_module("numpy")
    var codes = np.array([1, 1, 2, 3, 1], dtype=np.int32)
    var meth = np.array([1, 1, 0, 1, 0], dtype=np.uint32)
    var res = accumulate_kmer_meth_on_device("cpu", codes, meth, 4)
    if Int(py=res[0][1]) != 2 or Int(py=res[1][1]) != 3:
        raise Error("motif k-mer histogram accumulation smoke failed")


def main() raises:
    var os_mod = Python.import_module("os")
    var device = String(os_mod.environ.get("METHYLGRAPHER_ALIGN_DEVICE", "auto"))
    var backend = probe_motif_device(device)
    print("motif_profile probe backend=", backend)
    _smoke_motif_profile()
    print("motif_profile smoke ok")
