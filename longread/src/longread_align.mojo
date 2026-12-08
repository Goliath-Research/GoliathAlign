# Portable long-read linear k-mer encoding & minimizer DeviceContext kernels (MIT).
# Works identically across NVIDIA CUDA, AMD HIP (ROCm), and CPU via gpu-common.

from std.python import Python, PythonObject
from std.sys import has_accelerator

from gpu_device import require_device_or_raise, select_device
from gpu_kernels import _device_api, probe_device_context


def probe_longread_device(device: String) raises -> String:
    return probe_device_context(select_device(device))


def require_longread_device(device: String) raises -> String:
    return require_device_or_raise(device)


def _encode_kmers_host(seq_bytes: PythonObject, k: Int) raises -> PythonObject:
    """Host reference implementation matching the GPU k-mer encoding kernel."""
    var np = Python.import_module("numpy")
    var arr = np.asarray(seq_bytes, dtype=np.uint8)
    var n = Int(py=arr.shape[0])
    if n < k or k <= 0 or k > 15:
        return np.zeros(0, dtype=np.uint32)
    var out_len = n - k + 1
    var out = np.zeros(out_len, dtype=np.uint32)
    var mask = (UInt64(1) << UInt64(2 * k)) - 1
    var i = 0
    while i < out_len:
        var code: UInt64 = 0
        var valid = True
        var j = 0
        while j < k:
            var b = Int(py=arr[i + j])
            var base_bits: UInt64 = 0
            if b == 65 or b == 97:
                base_bits = 0
            elif b == 67 or b == 99:
                base_bits = 1
            elif b == 71 or b == 103:
                base_bits = 2
            elif b == 84 or b == 116:
                base_bits = 3
            else:
                valid = False
                break
            code = ((code << 2) | base_bits) & mask
            j += 1
        if valid:
            out[i] = Int(code)
        else:
            out[i] = 0xFFFFFFFF
        i += 1
    return out


def encode_kmers_on_device(
    device: String, seq_bytes: PythonObject, k: Int
) raises -> PythonObject:
    """Encode ASCII DNA sequence into packed 2-bit k-mers on NVIDIA/AMD/CPU."""
    if k <= 0 or k > 15:
        raise Error("k must be in 1..15 for UInt32 k-mer encoding")
    var resolved = select_device(device)
    var backend = probe_device_context(resolved)

    comptime if has_accelerator():
        from max.gpu import block_dim, block_idx, thread_idx
        from max.gpu.host import DeviceContext
        from std.memory import Pointer

        def encode_kmers_kernel(
            bases: Pointer[UInt8, MutAnyOrigin],
            out_codes: Pointer[UInt32, MutAnyOrigin],
            n_bases: Int64,
            k_len: Int64,
        ):
            var idx = Int64(block_idx.x * block_dim.x + thread_idx.x)
            if idx + k_len > n_bases:
                return
            var code: UInt32 = 0
            var j = Int64(0)
            while j < k_len:
                var b = bases[unsafe_offset=idx + j]
                var bits: UInt32 = 0
                if b == 65 or b == 97:
                    bits = 0
                elif b == 67 or b == 99:
                    bits = 1
                elif b == 71 or b == 103:
                    bits = 2
                elif b == 84 or b == 116:
                    bits = 3
                else:
                    out_codes[unsafe_offset=idx] = 0xFFFFFFFF
                    return
                code = (code << 2) | bits
                j += 1
            out_codes[unsafe_offset=idx] = code

        if backend.startswith("devicecontext-cuda") or backend.startswith(
            "devicecontext-hip"
        ):
            var np = Python.import_module("numpy")
            var arr = np.ascontiguousarray(seq_bytes, dtype=np.uint8)
            var n_bases = Int(py=arr.shape[0])
            if n_bases < k:
                return np.zeros(0, dtype=np.uint32)
            var out_len = n_bases - k + 1
            var api = _device_api(resolved)
            var ctx = DeviceContext(api=api)
            var host_bases = ctx.enqueue_create_host_buffer[DType.uint8](n_bases)
            var i = 0
            while i < n_bases:
                host_bases[i] = UInt8(Int(py=arr[i]))
                i += 1
            var dev_bases = ctx.enqueue_create_buffer[DType.uint8](n_bases)
            var dev_codes = ctx.enqueue_create_buffer[DType.uint32](out_len)
            ctx.enqueue_copy(src_buf=host_bases, dst_buf=dev_codes)
            ctx.enqueue_copy(src_buf=host_bases, dst_buf=dev_bases)
            comptime BLOCK = 256
            var grid = (out_len + BLOCK - 1) // BLOCK
            ctx.enqueue_function[encode_kmers_kernel](
                dev_bases.unsafe_ptr(),
                dev_codes.unsafe_ptr(),
                Int64(n_bases),
                Int64(k),
                grid_dim=grid,
                block_dim=BLOCK,
            )
            var host_codes = ctx.enqueue_create_host_buffer[DType.uint32](out_len)
            ctx.enqueue_copy(src_buf=dev_codes, dst_buf=host_codes)
            ctx.synchronize()
            var out = np.zeros(out_len, dtype=np.uint32)
            i = 0
            while i < out_len:
                out[i] = Int(host_codes[i])
                i += 1
            return out

    return _encode_kmers_host(seq_bytes, k)


def _smoke_longread_align() raises:
    var np = Python.import_module("numpy")
    var builtins = Python.import_module("builtins")
    var seq = builtins.bytearray(b"ACGATCGATC")
    var codes = encode_kmers_on_device("cpu", seq, 4)
    if Int(py=codes.shape[0]) != 7:
        raise Error("Expected 7 4-mers from 10bp input")
    # First 4-mer ACGA -> 0*64 + 1*16 + 2*4 + 0 = 24
    if Int(py=codes[0]) != 24:
        raise Error("Unexpected k-mer encoding for ACGA")
    _ = np


def main() raises:
    var os_mod = Python.import_module("os")
    var device = String(os_mod.environ.get("METHYLGRAPHER_ALIGN_DEVICE", "auto"))
    var backend = probe_longread_device(device)
    print("longread_align probe backend=", backend)
    _smoke_longread_align()
    print("longread_align smoke ok")
