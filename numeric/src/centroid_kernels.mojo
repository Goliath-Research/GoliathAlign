# Centroid stream kernels (scatter-add + bin histogram) for MethylPipeline.
# Device select comes from gpu-common. Host loops match numeric/python/centroid_kernels.py.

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
    # Python.tuple(a, b) is Mojo's multi-arg constructor. builtins.tuple(a, b)
    # would call Python's tuple() which accepts only one iterable.
    np.add.at(
        bin_counts,
        Python.tuple(
            np.asarray(pos_idx, dtype=np.intp), np.asarray(bin_idx, dtype=np.intp)
        ),
        1,
    )


def scatter_add_u32_on_device(
    device: String, acc: PythonObject, idx: PythonObject, values: PythonObject
) raises:
    """DeviceContext add when an accelerator is present; else host add.at."""
    var resolved = select_device(device)
    var backend = probe_device_context(resolved)
    comptime if has_accelerator():
        from std.atomic import Atomic
        from max.gpu import block_dim, block_idx, thread_idx
        from max.gpu.host import DeviceContext
        from std.memory import Pointer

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
            # Duplicate indices must accumulate (np.add.at). A plain
            # load-add-store drops concurrent writes to the same j.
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


def scatter_add_u32_native(
    mut acc: List[UInt32], idx: List[Int32], values: List[UInt32]
):
    """Pure-Mojo host scatter-add (no Python interop)."""
    var n_acc = len(acc)
    var n = len(idx)
    if len(values) < n:
        n = len(values)
    for i in range(n):
        var j = Int(idx[i])
        if 0 <= j < n_acc:
            acc[j] += values[i]


def _smoke_host_kernels() raises:
    """Exercise host add.at paths and pure-Mojo scatter_add_u32_native."""
    var native_acc = List[UInt32](length=4, fill=UInt32(0))
    var native_idx = List[Int32]()
    native_idx.append(1); native_idx.append(1); native_idx.append(2)
    var native_val = List[UInt32]()
    native_val.append(3); native_val.append(4); native_val.append(5)
    scatter_add_u32_native(native_acc, native_idx, native_val)
    if Int(native_acc[1]) != 7 or Int(native_acc[2]) != 5:
        raise Error("scatter_add_u32_native duplicate-index smoke failed")
    var np = Python.import_module("numpy")
    var acc = np.zeros(4, dtype=np.uint32)
    scatter_add_u32_host(
        acc,
        np.array([1, 1, 2], dtype=np.intp),
        np.array([3, 4, 5], dtype=np.uint32),
    )
    if Int(py=acc[1]) != 7 or Int(py=acc[2]) != 5:
        raise Error("scatter_add_u32_host duplicate-index smoke failed")
    var counts = np.zeros(Python.tuple(2, 4), dtype=np.uint32)
    bin_histogram_add_host(
        counts,
        np.array([0, 0, 1], dtype=np.intp),
        np.array([1, 1, 3], dtype=np.intp),
    )
    if Int(py=counts[0][1]) != 2 or Int(py=counts[1][3]) != 1:
        raise Error("bin_histogram_add_host index-tuple smoke failed")


def main() raises:
    var device = getenv("METHYLGRAPHER_ALIGN_DEVICE", "auto")
    var backend = probe_numeric_device(device)
    print("numeric centroid probe backend=", backend)
    _smoke_host_kernels()
    print("numeric centroid host smoke ok")
