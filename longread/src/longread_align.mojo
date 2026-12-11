# Portable long-read 2-bit k-mer encoding DeviceContext kernel (MIT).
# Runs on NVIDIA CUDA and AMD HIP through MAX DeviceContext, with a native
# Mojo host loop for CPU. Used by longread_mapper.mojo (MojoLongReadAlign engine).

from std.collections import List
from std.python import Python, PythonObject
from std.sys import has_accelerator

from gpu_device import require_device_or_raise, select_device
from gpu_kernels import _device_api, probe_device_context

comptime INVALID_KMER: UInt32 = 0xFFFFFFFF


def probe_longread_device(device: String) raises -> String:
    return probe_device_context(select_device(device))


def require_longread_device(device: String) raises -> String:
    return require_device_or_raise(device)


def is_gpu_backend(backend: String) -> Bool:
    return backend.startswith("devicecontext-cuda") or backend.startswith(
        "devicecontext-hip"
    )


@always_inline
def base_bits(b: UInt8) -> Int:
    """2-bit code for A/C/G/T (either case); -1 for anything else."""
    if b == 65 or b == 97:
        return 0
    if b == 67 or b == 99:
        return 1
    if b == 71 or b == 103:
        return 2
    if b == 84 or b == 116:
        return 3
    return -1


def encode_kmers_host(bases: List[UInt8], k: Int) raises -> List[UInt32]:
    """Native host reference of the GPU kernel: codes[i] packs bases[i:i+k].

    Windows containing a non-ACGT byte get INVALID_KMER. Rolling encoding,
    O(n) regardless of k.
    """
    if k <= 0 or k > 15:
        raise Error("k must be in 1..15 for UInt32 k-mer encoding")
    var n = len(bases)
    var out = List[UInt32]()
    if n < k:
        return out^
    var out_len = n - k + 1
    out.reserve(out_len)
    var mask = (UInt32(1) << UInt32(2 * k)) - 1
    var code: UInt32 = 0
    var valid_run = 0
    for i in range(n):
        var bits = base_bits(bases[i])
        if bits < 0:
            valid_run = 0
            code = 0
        else:
            code = ((code << 2) | UInt32(bits)) & mask
            valid_run += 1
        if i >= k - 1:
            if valid_run >= k:
                out.append(code)
            else:
                out.append(INVALID_KMER)
    return out^


def encode_kmers_device(
    resolved: String, backend: String, bases: List[UInt8], k: Int
) raises -> List[UInt32]:
    """Encode bases into packed 2-bit k-mers on the probed backend.

    ``resolved`` / ``backend`` come from ``select_device`` / ``probe_device_context``
    so callers probe once per run. GPU backends launch ``encode_kmers_kernel``;
    every other backend uses ``encode_kmers_host`` (identical output).
    """
    if k <= 0 or k > 15:
        raise Error("k must be in 1..15 for UInt32 k-mer encoding")

    comptime if has_accelerator():
        from max.gpu import block_dim, block_idx, thread_idx
        from max.gpu.host import DeviceContext
        from std.memory import Pointer

        def encode_kmers_kernel(
            bases_ptr: Pointer[UInt8, MutAnyOrigin],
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
                var b = bases_ptr[unsafe_offset=idx + j]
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

        if is_gpu_backend(backend):
            var n_bases = len(bases)
            if n_bases < k:
                return List[UInt32]()
            var out_len = n_bases - k + 1
            var ctx = DeviceContext(api=_device_api(resolved))
            var dev_bases = ctx.enqueue_create_buffer[DType.uint8](n_bases)
            var dev_codes = ctx.enqueue_create_buffer[DType.uint32](out_len)
            # Upload the uint8 bases into the uint8 device buffer. (The old
            # code also copied the uint8 host buffer into the uint32 codes
            # buffer, which does not type-check and never compiled.)
            ctx.enqueue_copy(dst_buf=dev_bases, src=Span(bases))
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
            ctx.enqueue_copy(dst_buf=host_codes, src_buf=dev_codes)
            ctx.synchronize()
            var out = List[UInt32]()
            out.reserve(out_len)
            for i in range(out_len):
                out.append(host_codes[i])
            return out^

    return encode_kmers_host(bases, k)


def _bytes_from_python(seq_bytes: PythonObject) raises -> List[UInt8]:
    var np = Python.import_module("numpy")
    var arr = np.ascontiguousarray(seq_bytes, dtype=np.uint8)
    var n = Int(py=arr.shape[0])
    var out = List[UInt8]()
    out.reserve(n)
    for i in range(n):
        out.append(UInt8(Int(py=arr[i])))
    return out^


def encode_kmers_on_device(
    device: String, seq_bytes: PythonObject, k: Int
) raises -> PythonObject:
    """Python-object wrapper kept for probes: returns a numpy uint32 array."""
    var resolved = select_device(device)
    var backend = probe_device_context(resolved)
    var codes = encode_kmers_device(resolved, backend, _bytes_from_python(seq_bytes), k)
    var np = Python.import_module("numpy")
    var out = np.zeros(len(codes), dtype=np.uint32)
    for i in range(len(codes)):
        out[i] = Int(codes[i])
    return out


def _smoke_longread_align() raises:
    var builtins = Python.import_module("builtins")
    var seq = builtins.bytearray(builtins.str("ACGATCGATN").encode("ascii"))
    var codes = encode_kmers_on_device("cpu", seq, 4)
    if Int(py=codes.shape[0]) != 7:
        raise Error("Expected 7 4-mers from 10bp input")
    # ACGA -> 0*64 + 1*16 + 2*4 + 0 = 24
    if Int(py=codes[0]) != 24:
        raise Error("Unexpected k-mer encoding for ACGA")
    # Last window GATN contains N -> invalid sentinel.
    if Int(py=codes[6]) != Int(INVALID_KMER):
        raise Error("Expected INVALID_KMER for a window containing N")


def main() raises:
    var os_mod = Python.import_module("os")
    var device = String(os_mod.environ.get("METHYLGRAPHER_ALIGN_DEVICE", "auto"))
    var resolved = select_device(device)
    var backend = probe_device_context(resolved)
    print("longread_align probe backend=", backend)
    _smoke_longread_align()
    # Exercise the probed backend (GPU kernel when a DeviceContext opens).
    var bases = List[UInt8]()
    var text = String("ACGTACGTTTGACNNACGGATCAGT")
    for b in text.as_bytes():
        bases.append(b)
    var dev = encode_kmers_device(resolved, backend, bases, 5)
    var host = encode_kmers_host(bases, 5)
    if len(dev) != len(host):
        raise Error("device/host k-mer length mismatch")
    for i in range(len(host)):
        if dev[i] != host[i]:
            raise Error("device/host k-mer mismatch at " + String(i))
    print("longread_align smoke ok")
