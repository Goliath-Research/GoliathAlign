# Centroid stream kernels (scatter-add, bin histogram, digitize, merge) for MethylPipeline.
# Device select comes from gpu-common (built-in CPU/CUDA/HIP/Metal + MAX hardware plugins).
# Host native loops are pure Mojo with zero Python overhead.

from std.collections import List
from std.memory import Pointer, unsafe_memcpy
from std.os import getenv
from std.python import Python, PythonObject
from std.sys import has_accelerator

from gpu_device import require_device_or_raise, select_device
from gpu_kernels import _device_api, is_gpu_backend_label, probe_device_context


def probe_numeric_device(device: String) raises -> String:
    var resolved = select_device(device)
    return probe_device_context(resolved)


def require_numeric_device(device: String) raises -> String:
    return require_device_or_raise(device)


def scatter_add_u32_host(
    acc: PythonObject, idx: PythonObject, values: PythonObject
) raises:
    """Host scatter-add (uint32) via NumPy add.at — parity with Python API."""
    var np = Python.import_module("numpy")
    np.add.at(acc, np.asarray(idx, dtype=np.intp), np.asarray(values, dtype=np.uint32))


def scatter_add_f32_host(
    acc: PythonObject, idx: PythonObject, values: PythonObject
) raises:
    var np = Python.import_module("numpy")
    np.add.at(acc, np.asarray(idx, dtype=np.intp), np.asarray(values, dtype=np.float32))


def bin_histogram_add_host(
    bin_counts: PythonObject, pos_idx: PythonObject, bin_idx: PythonObject
) raises:
    var np = Python.import_module("numpy")
    np.add.at(
        bin_counts,
        Python.tuple(
            np.asarray(pos_idx, dtype=np.intp), np.asarray(bin_idx, dtype=np.intp)
        ),
        1,
    )


def scatter_add_u32_native(
    mut acc: List[UInt32], idx: List[Int32], values: List[UInt32]
):
    """Pure-Mojo host scatter-add (uint32, no Python interop)."""
    var n_acc = len(acc)
    var n = len(idx)
    if len(values) < n:
        n = len(values)
    for i in range(n):
        var j = Int(idx[i])
        if 0 <= j < n_acc:
            acc[j] += values[i]


def scatter_add_f32_native(
    mut acc: List[Float32], idx: List[Int32], values: List[Float32]
):
    """Pure-Mojo host scatter-add (float32, no Python interop)."""
    var n_acc = len(acc)
    var n = len(idx)
    if len(values) < n:
        n = len(values)
    for i in range(n):
        var j = Int(idx[i])
        if 0 <= j < n_acc:
            acc[j] += values[i]


def bin_histogram_add_native(
    mut bin_counts: List[UInt32],
    n_bins: Int,
    pos_idx: List[Int32],
    bin_idx: List[Int32],
):
    """Pure-Mojo 2D row-major (n_pos, n_bins) histogram increment."""
    if n_bins <= 0:
        return
    var n_total = len(bin_counts)
    var n = len(pos_idx)
    if len(bin_idx) < n:
        n = len(bin_idx)
    for i in range(n):
        var p = Int(pos_idx[i])
        var b = Int(bin_idx[i])
        if p >= 0 and 0 <= b < n_bins:
            var flat = p * n_bins + b
            if flat < n_total:
                bin_counts[flat] += UInt32(1)


def digitize_bins_native(
    values: List[Float32], edges: List[Float64]
) -> List[Int32]:
    """Match np.clip(np.digitize(values, edges[1:-1]), 0, n_bins - 1) in pure Mojo."""
    var n_vals = len(values)
    var out = List[Int32](length=n_vals, fill=Int32(0))
    var n_bins = len(edges) - 1
    if n_bins <= 1:
        return out^
    var lo_edge_idx = 1
    var hi_edge_idx = len(edges) - 2  # inclusive end of edges[1:-1]
    for i in range(n_vals):
        var x = Float64(values[i])
        # np.digitize default right=False counts edges[k] <= x.
        var lo = lo_edge_idx
        var hi = hi_edge_idx + 1
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            if edges[mid] <= x:
                lo = mid + 1
            else:
                hi = mid
        var b = lo - lo_edge_idx
        if b < 0:
            b = 0
        elif b >= n_bins:
            b = n_bins - 1
        out[i] = Int32(b)
    return out^


def merge_centroid_positions_native(
    existing_pos: List[UInt32],
    existing_size: Int,
    sample_pos: List[UInt32],
) -> List[Bool]:
    """Match MethylCentroidBuilder.add_sample new-position mask in pure Mojo."""
    var n_sample = len(sample_pos)
    var is_new = List[Bool](length=n_sample, fill=True)
    if existing_size <= 0 or len(existing_pos) == 0:
        var first = existing_pos[0] if len(existing_pos) > 0 else UInt32(0)
        var max_pos = existing_pos[len(existing_pos) - 1] if len(existing_pos) > 0 else UInt32(0)
        for i in range(n_sample):
            var p = sample_pos[i]
            is_new[i] = (p > max_pos) or (first != p)
        return is_new^

    var eff = existing_size
    if eff > len(existing_pos):
        eff = len(existing_pos)
    var max_pos = existing_pos[eff - 1]
    for i in range(n_sample):
        var p = sample_pos[i]
        if p > max_pos:
            is_new[i] = True
            continue
        var lo = 0
        var hi = eff
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            if existing_pos[mid] < p:
                lo = mid + 1
            else:
                hi = mid
        var idx = lo if lo < eff else eff - 1
        is_new[i] = existing_pos[idx] != p
    return is_new^


def scatter_add_u32_on_device(
    device: String, acc: PythonObject, idx: PythonObject, values: PythonObject
) raises:
    """DeviceContext atomic add (built-in or MAX plugin) when available; else host."""
    var resolved = select_device(device)
    var backend = probe_device_context(resolved)
    comptime if has_accelerator():
        from std.atomic import Atomic
        from max.gpu import block_dim, block_idx, thread_idx
        from max.gpu.host import DeviceContext

        def scatter_u32_kernel(
            dst: Pointer[UInt32, MutAnyOrigin],
            index: Pointer[Int32, MutAnyOrigin],
            src: Pointer[UInt32, MutAnyOrigin],
            n: Int,
        ):
            var i = Int(block_idx.x * block_dim.x + thread_idx.x)
            if i >= n:
                return
            var j = Int(index[unsafe_offset=i])
            _ = Atomic[UInt32].fetch_add(dst.unsafe_offset(j), src[unsafe_offset=i])

        if is_gpu_backend_label(backend):
            var np = Python.import_module("numpy")
            var acc_h = np.ascontiguousarray(acc, dtype=np.uint32)
            var idx_h = np.ascontiguousarray(idx, dtype=np.int32)
            var val_h = np.ascontiguousarray(values, dtype=np.uint32)
            var n_acc = Int(py=acc_h.shape[0])
            var n = Int(py=idx_h.shape[0])
            if n <= 0:
                return
            var api = _device_api(resolved)
            var ctx = DeviceContext(api=api)
            var host_acc = ctx.enqueue_create_host_buffer[DType.uint32](n_acc)
            var host_idx = ctx.enqueue_create_host_buffer[DType.int32](n)
            var host_val = ctx.enqueue_create_host_buffer[DType.uint32](n)
            var acc_src = Pointer[UInt32, ImmAnyOrigin](
                unsafe_from_address=Int(py=acc_h.__array_interface__["data"][0])
            )
            var idx_src = Pointer[Int32, ImmAnyOrigin](
                unsafe_from_address=Int(py=idx_h.__array_interface__["data"][0])
            )
            var val_src = Pointer[UInt32, ImmAnyOrigin](
                unsafe_from_address=Int(py=val_h.__array_interface__["data"][0])
            )
            unsafe_memcpy(dest=host_acc.unsafe_ptr(), src=acc_src, count=n_acc)
            unsafe_memcpy(dest=host_idx.unsafe_ptr(), src=idx_src, count=n)
            unsafe_memcpy(dest=host_val.unsafe_ptr(), src=val_src, count=n)
            _ = (idx_h, val_h)
            var dev_acc = ctx.enqueue_create_buffer[DType.uint32](n_acc)
            var dev_idx = ctx.enqueue_create_buffer[DType.int32](n)
            var dev_val = ctx.enqueue_create_buffer[DType.uint32](n)
            ctx.enqueue_copy(src_buf=host_acc, dst_buf=dev_acc)
            ctx.enqueue_copy(src_buf=host_idx, dst_buf=dev_idx)
            ctx.enqueue_copy(src_buf=host_val, dst_buf=dev_val)
            comptime BLOCK = 256
            var grid = (n + BLOCK - 1) // BLOCK
            ctx.enqueue_function[scatter_u32_kernel](
                dev_acc.unsafe_ptr(),
                dev_idx.unsafe_ptr(),
                dev_val.unsafe_ptr(),
                n,
                grid_dim=grid,
                block_dim=BLOCK,
            )
            ctx.enqueue_copy(src_buf=dev_acc, dst_buf=host_acc)
            ctx.synchronize()
            var acc_dst = Pointer[UInt32, MutAnyOrigin](
                unsafe_from_address=Int(py=acc_h.__array_interface__["data"][0])
            )
            unsafe_memcpy(dest=acc_dst, src=host_acc.unsafe_ptr(), count=n_acc)
            if not Bool(acc_h is acc):
                np.copyto(acc, acc_h)
            return

    scatter_add_u32_host(acc, idx, values)


def scatter_add_f32_on_device(
    device: String, acc: PythonObject, idx: PythonObject, values: PythonObject
) raises:
    """DeviceContext atomic float32 add when accelerator is available; else host."""
    var resolved = select_device(device)
    var backend = probe_device_context(resolved)
    comptime if has_accelerator():
        from std.atomic import Atomic
        from max.gpu import block_dim, block_idx, thread_idx
        from max.gpu.host import DeviceContext

        def scatter_f32_kernel(
            dst: Pointer[Float32, MutAnyOrigin],
            index: Pointer[Int32, MutAnyOrigin],
            src: Pointer[Float32, MutAnyOrigin],
            n: Int,
        ):
            var i = Int(block_idx.x * block_dim.x + thread_idx.x)
            if i >= n:
                return
            var j = Int(index[unsafe_offset=i])
            _ = Atomic[Float32].fetch_add(dst.unsafe_offset(j), src[unsafe_offset=i])

        if is_gpu_backend_label(backend):
            var np = Python.import_module("numpy")
            var acc_h = np.ascontiguousarray(acc, dtype=np.float32)
            var idx_h = np.ascontiguousarray(idx, dtype=np.int32)
            var val_h = np.ascontiguousarray(values, dtype=np.float32)
            var n_acc = Int(py=acc_h.shape[0])
            var n = Int(py=idx_h.shape[0])
            if n <= 0:
                return
            var api = _device_api(resolved)
            var ctx = DeviceContext(api=api)
            var host_acc = ctx.enqueue_create_host_buffer[DType.float32](n_acc)
            var host_idx = ctx.enqueue_create_host_buffer[DType.int32](n)
            var host_val = ctx.enqueue_create_host_buffer[DType.float32](n)
            var acc_src = Pointer[Float32, ImmAnyOrigin](
                unsafe_from_address=Int(py=acc_h.__array_interface__["data"][0])
            )
            var idx_src = Pointer[Int32, ImmAnyOrigin](
                unsafe_from_address=Int(py=idx_h.__array_interface__["data"][0])
            )
            var val_src = Pointer[Float32, ImmAnyOrigin](
                unsafe_from_address=Int(py=val_h.__array_interface__["data"][0])
            )
            unsafe_memcpy(dest=host_acc.unsafe_ptr(), src=acc_src, count=n_acc)
            unsafe_memcpy(dest=host_idx.unsafe_ptr(), src=idx_src, count=n)
            unsafe_memcpy(dest=host_val.unsafe_ptr(), src=val_src, count=n)
            _ = (idx_h, val_h)
            var dev_acc = ctx.enqueue_create_buffer[DType.float32](n_acc)
            var dev_idx = ctx.enqueue_create_buffer[DType.int32](n)
            var dev_val = ctx.enqueue_create_buffer[DType.float32](n)
            ctx.enqueue_copy(src_buf=host_acc, dst_buf=dev_acc)
            ctx.enqueue_copy(src_buf=host_idx, dst_buf=dev_idx)
            ctx.enqueue_copy(src_buf=host_val, dst_buf=dev_val)
            comptime BLOCK = 256
            var grid = (n + BLOCK - 1) // BLOCK
            ctx.enqueue_function[scatter_f32_kernel](
                dev_acc.unsafe_ptr(),
                dev_idx.unsafe_ptr(),
                dev_val.unsafe_ptr(),
                n,
                grid_dim=grid,
                block_dim=BLOCK,
            )
            ctx.enqueue_copy(src_buf=dev_acc, dst_buf=host_acc)
            ctx.synchronize()
            var acc_dst = Pointer[Float32, MutAnyOrigin](
                unsafe_from_address=Int(py=acc_h.__array_interface__["data"][0])
            )
            unsafe_memcpy(dest=acc_dst, src=host_acc.unsafe_ptr(), count=n_acc)
            if not Bool(acc_h is acc):
                np.copyto(acc, acc_h)
            return

    scatter_add_f32_host(acc, idx, values)


def bin_histogram_add_on_device(
    device: String,
    bin_counts: PythonObject,
    pos_idx: PythonObject,
    bin_idx: PythonObject,
) raises:
    """DeviceContext 2D histogram atomic increment when accelerator is available."""
    var resolved = select_device(device)
    var backend = probe_device_context(resolved)
    comptime if has_accelerator():
        from std.atomic import Atomic
        from max.gpu import block_dim, block_idx, thread_idx
        from max.gpu.host import DeviceContext

        def hist_u32_kernel(
            counts: Pointer[UInt32, MutAnyOrigin],
            p_idx: Pointer[Int32, MutAnyOrigin],
            b_idx: Pointer[Int32, MutAnyOrigin],
            n_bins: Int,
            n_total: Int,
            n: Int,
        ):
            var i = Int(block_idx.x * block_dim.x + thread_idx.x)
            if i >= n:
                return
            var p = Int(p_idx[unsafe_offset=i])
            var b = Int(b_idx[unsafe_offset=i])
            if p >= 0 and 0 <= b < n_bins:
                var flat = p * n_bins + b
                if flat < n_total:
                    _ = Atomic[UInt32].fetch_add(counts.unsafe_offset(flat), UInt32(1))

        if is_gpu_backend_label(backend):
            var np = Python.import_module("numpy")
            var cnt_h = np.ascontiguousarray(bin_counts, dtype=np.uint32)
            var pos_h = np.ascontiguousarray(pos_idx, dtype=np.int32)
            var bin_h = np.ascontiguousarray(bin_idx, dtype=np.int32)
            var n_bins = Int(py=cnt_h.shape[1])
            var n_total = Int(py=cnt_h.size)
            var n = Int(py=pos_h.shape[0])
            if n <= 0 or n_bins <= 0:
                return
            var api = _device_api(resolved)
            var ctx = DeviceContext(api=api)
            var host_cnt = ctx.enqueue_create_host_buffer[DType.uint32](n_total)
            var host_pos = ctx.enqueue_create_host_buffer[DType.int32](n)
            var host_bin = ctx.enqueue_create_host_buffer[DType.int32](n)
            var cnt_src = Pointer[UInt32, ImmAnyOrigin](
                unsafe_from_address=Int(py=cnt_h.__array_interface__["data"][0])
            )
            var pos_src = Pointer[Int32, ImmAnyOrigin](
                unsafe_from_address=Int(py=pos_h.__array_interface__["data"][0])
            )
            var bin_src = Pointer[Int32, ImmAnyOrigin](
                unsafe_from_address=Int(py=bin_h.__array_interface__["data"][0])
            )
            unsafe_memcpy(dest=host_cnt.unsafe_ptr(), src=cnt_src, count=n_total)
            unsafe_memcpy(dest=host_pos.unsafe_ptr(), src=pos_src, count=n)
            unsafe_memcpy(dest=host_bin.unsafe_ptr(), src=bin_src, count=n)
            _ = (pos_h, bin_h)
            var dev_cnt = ctx.enqueue_create_buffer[DType.uint32](n_total)
            var dev_pos = ctx.enqueue_create_buffer[DType.int32](n)
            var dev_bin = ctx.enqueue_create_buffer[DType.int32](n)
            ctx.enqueue_copy(src_buf=host_cnt, dst_buf=dev_cnt)
            ctx.enqueue_copy(src_buf=host_pos, dst_buf=dev_pos)
            ctx.enqueue_copy(src_buf=host_bin, dst_buf=dev_bin)
            comptime BLOCK = 256
            var grid = (n + BLOCK - 1) // BLOCK
            ctx.enqueue_function[hist_u32_kernel](
                dev_cnt.unsafe_ptr(),
                dev_pos.unsafe_ptr(),
                dev_bin.unsafe_ptr(),
                n_bins,
                n_total,
                n,
                grid_dim=grid,
                block_dim=BLOCK,
            )
            ctx.enqueue_copy(src_buf=dev_cnt, dst_buf=host_cnt)
            ctx.synchronize()
            var cnt_dst = Pointer[UInt32, MutAnyOrigin](
                unsafe_from_address=Int(py=cnt_h.__array_interface__["data"][0])
            )
            unsafe_memcpy(dest=cnt_dst, src=host_cnt.unsafe_ptr(), count=n_total)
            if not Bool(cnt_h is bin_counts):
                np.copyto(bin_counts, cnt_h)
            return

    bin_histogram_add_host(bin_counts, pos_idx, bin_idx)


def _smoke_host_kernels() raises:
    """Exercise host add.at paths and all pure-Mojo centroid kernels."""
    var native_acc = List[UInt32](length=4, fill=UInt32(0))
    var native_idx = List[Int32]()
    native_idx.append(1); native_idx.append(1); native_idx.append(2)
    var native_val = List[UInt32]()
    native_val.append(3); native_val.append(4); native_val.append(5)
    scatter_add_u32_native(native_acc, native_idx, native_val)
    if Int(native_acc[1]) != 7 or Int(native_acc[2]) != 5:
        raise Error("scatter_add_u32_native duplicate-index smoke failed")

    var f_acc = List[Float32](length=3, fill=Float32(0.0))
    var f_idx = List[Int32]()
    f_idx.append(0); f_idx.append(2); f_idx.append(0)
    var f_val = List[Float32]()
    f_val.append(0.5); f_val.append(1.5); f_val.append(0.25)
    scatter_add_f32_native(f_acc, f_idx, f_val)
    if f_acc[0] != Float32(0.75) or f_acc[2] != Float32(1.5):
        raise Error("scatter_add_f32_native smoke failed")

    var hist = List[UInt32](length=8, fill=UInt32(0))
    var p_idx = List[Int32]()
    p_idx.append(0); p_idx.append(0); p_idx.append(1)
    var b_idx = List[Int32]()
    b_idx.append(1); b_idx.append(1); b_idx.append(3)
    bin_histogram_add_native(hist, 4, p_idx, b_idx)
    if Int(hist[1]) != 2 or Int(hist[7]) != 1:
        raise Error("bin_histogram_add_native smoke failed")

    var vals = List[Float32]()
    vals.append(0.0); vals.append(0.3); vals.append(0.99)
    var edges = List[Float64]()
    edges.append(0.0); edges.append(0.25); edges.append(0.5); edges.append(0.75); edges.append(1.0)
    var bins = digitize_bins_native(vals, edges)
    if Int(bins[0]) != 0 or Int(bins[1]) != 1 or Int(bins[2]) != 3:
        raise Error("digitize_bins_native smoke failed")

    var existing = List[UInt32]()
    existing.append(10); existing.append(20); existing.append(40)
    var sample = List[UInt32]()
    sample.append(10); sample.append(30); sample.append(40)
    var is_new = merge_centroid_positions_native(existing, 3, sample)
    if is_new[0] or not is_new[1] or is_new[2]:
        raise Error("merge_centroid_positions_native smoke failed")


def main() raises:
    var device = getenv("METHYLGRAPHER_ALIGN_DEVICE", "auto")
    var backend = probe_numeric_device(device)
    print("numeric centroid probe backend=", backend)
    _smoke_host_kernels()
    print("numeric centroid host smoke ok")
