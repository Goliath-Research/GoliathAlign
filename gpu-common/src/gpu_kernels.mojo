# Portable GPU seed kernels (gpu-common). NVIDIA CUDA, AMD ROCm/HIP, and Apple Metal.
#
# Production Align must touch DeviceContext when device=nvidia|amd|apple. Older NVIDIA
# drivers (<580) need MODULAR_NVPTX_COMPILER_PATH pointing at host/system ptxas.
#
# Kernels are behind ``comptime if has_accelerator()`` so image build / smoke
# without ``--gpus`` can still compile ``methylGrapher help``.

from std.collections import List
from std.os import getenv, setenv
from std.sys import has_accelerator

from gpu_kmer import extract_kmers

comptime KERNEL_TARGET_NVIDIA_SM90 = "nvidia:sm_90"
comptime KERNEL_TARGET_AMDGPU = "amdgpu"
comptime KERNEL_TARGET_AMDGPU_GFX942 = "amdgpu:gfx942"
comptime KERNEL_TARGET_APPLE_DEFAULT = "apple-m"


def _strip_prefix_bytes(s: String, prefix_len: Int) -> String:
    var sb = s.as_bytes()
    var out = List[UInt8]()
    var i = prefix_len
    while i < len(sb):
        out.append(sb[i])
        i += 1
    return String(unsafe_from_utf8=Span(out))


def is_gpu_backend_label(backend: String) -> Bool:
    return (
        backend.startswith("devicecontext-")
        and backend != "devicecontext-cpu"
        and not backend.startswith("devicecontext-cpu+")
    )


def backend_engine_label(backend: String) -> String:
    """Map a probed DeviceContext label to an honest engine backend tag."""
    if backend == "devicecontext-cuda" or backend.startswith("devicecontext-cuda+"):
        return String("mojo-cuda")
    if backend == "devicecontext-hip" or backend.startswith("devicecontext-hip+"):
        return String("mojo-rocm")
    if backend == "devicecontext-metal" or backend.startswith("devicecontext-metal+"):
        return String("mojo-metal")
    if is_gpu_backend_label(backend):
        var sb = backend.as_bytes()
        var out = List[UInt8]()
        var i = 14  # len("devicecontext-")
        while i < len(sb):
            if sb[i] == 43:  # '+'
                break
            out.append(sb[i])
            i += 1
        var api = String(unsafe_from_utf8=Span(out))
        if api.byte_length() > 0:
            return String("mojo-" + api)
    return String("mojo-cpu")


def kernel_target_label(
    device: String, arch_override: String = ""
) raises -> String:
    var d = String(device.strip()).lower()
    var ov = String(arch_override.strip())
    if d == "nvidia" or d == "cuda":
        if ov != "":
            if ":" in ov:
                return ov
            return String("nvidia:" + ov)
        var target_accel = getenv("METHYLGRAPHER_TARGET_ACCELERATOR", "")
        if target_accel != "":
            if ":" in target_accel:
                return target_accel
            return String("nvidia:" + target_accel)
        var nv_sm = getenv("METHYLGRAPHER_NVIDIA_SM", "")
        if nv_sm != "":
            if nv_sm.startswith("sm_"):
                return String("nvidia:" + nv_sm)
            return String("nvidia:sm_" + nv_sm)
        return String(KERNEL_TARGET_NVIDIA_SM90)
    if d == "amd" or d == "hip" or d == "rocm":
        if ov != "":
            if ":" in ov:
                return ov
            return String("amdgpu:" + ov)
        var arch = getenv("METHYLGRAPHER_AMDGPU_ARCH", "")
        if arch != "":
            if ":" in arch:
                return arch
            return String("amdgpu:" + arch)
        return String(KERNEL_TARGET_AMDGPU)
    if d == "apple" or d == "metal":
        if ov != "":
            return ov
        return String(KERNEL_TARGET_APPLE_DEFAULT)
    if d == "" or d == "cpu" or d == "host" or d == "intel" or d == "x86" or d == "x86_64":
        return String("cpu")
    if d == "auto":
        if ov != "":
            return ov
        return String("cpu")
    if ov != "":
        return ov
    return _device_api(d)


def _device_api(device: String) -> String:
    var d = String(device.strip()).lower()
    if d.startswith("plugin:"):
        d = _strip_prefix_bytes(d, 7)
    if d == "" or d == "cpu" or d == "host" or d == "intel" or d == "x86" or d == "x86_64" or d == "auto":
        return String("cpu")
    if d == "nvidia" or d == "cuda":
        return String("cuda")
    if d == "amd" or d == "hip" or d == "rocm":
        return String("hip")
    if d == "apple" or d == "metal":
        return String("metal")
    return d


def probe_device_context(device: String, quiet: Bool = False) raises -> String:
    """Try DeviceContext for the selected API; return backend label used."""
    var api = _device_api(device)
    comptime if not has_accelerator():
        if api == "cpu":
            return String("devicecontext-cpu")
        return String("host-fallback-no-accelerator")
    else:
        from max.gpu.host import DeviceContext

        if api == "cpu":
            try:
                var ctx_cpu = DeviceContext(api="cpu")
                _ = ctx_cpu.api()
                return String("devicecontext-cpu")
            except e:
                return String("host-cpu")
        try:
            var ctx = DeviceContext(api=api)
            _ = ctx.api()
            return String("devicecontext-" + api)
        except e:
            if not quiet:
                print("DeviceContext(", api, ") unavailable: ", e)
            return String("host-fallback")


def seed_kmers_portable(seqs: List[String], k: Int) raises -> List[List[String]]:
    """CPU reference implementation of the GPU minimizer seed kernel."""
    var out = List[List[String]]()
    for s in seqs:
        out.append(extract_kmers(s, k))
    return out^


def last_gpu_backend() raises -> String:
    return getenv("METHYLGRAPHER_LAST_GPU_BACKEND", "unset")


def seed_kmers_on_device(
    device: String, seqs: List[String], k: Int
) raises -> List[List[String]]:
    """Run DeviceContext seed kernels when an accelerator is present."""
    var resolved = device.lower()
    var target = kernel_target_label(resolved)
    var backend = probe_device_context(resolved)
    _ = setenv("METHYLGRAPHER_LAST_GPU_BACKEND", backend)
    print(
        "MojoGiraffe GPU seed device=",
        resolved,
        " target=",
        target,
        " backend=",
        backend,
        " has_accel=",
        has_accelerator(),
    )

    comptime if has_accelerator():
        from max.gpu import block_dim, block_idx, thread_idx
        from max.gpu.host import DeviceContext
        from std.memory import Pointer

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

        def wang_hash_u64(key_in: UInt64) -> UInt64:
            var key = key_in
            key = (~key) + (key << 21)
            key = key ^ (key >> 24)
            key = (key + (key << 3)) + (key << 8)
            key = key ^ (key >> 14)
            key = (key + (key << 2)) + (key << 4)
            key = key ^ (key >> 28)
            key = key + (key << 31)
            return key

        def kmer_hash_kernel(
            codes: Pointer[UInt8, MutAnyOrigin],
            out_hash: Pointer[UInt64, MutAnyOrigin],
            n_bases: Int64,
            k_len: Int64,
            stride: Int64,
        ):
            var idx = Int64(block_idx.x * block_dim.x + thread_idx.x)
            if idx >= n_bases:
                return
            var pos = idx % stride
            if pos + k_len > stride:
                out_hash[unsafe_offset=idx] = 0
                return
            var base = (idx // stride) * stride + pos
            var key: UInt64 = 0
            var j = Int64(0)
            while j < k_len:
                var c = codes[unsafe_offset=base + j]
                if c > 3:
                    out_hash[unsafe_offset=idx] = 0
                    return
                key = (key << 2) | UInt64(c)
                j += 1
            key = (~key) + (key << 21)
            key = key ^ (key >> 24)
            key = (key + (key << 3)) + (key << 8)
            key = key ^ (key >> 14)
            key = (key + (key << 2)) + (key << 4)
            key = key ^ (key >> 28)
            key = key + (key << 31)
            out_hash[unsafe_offset=idx] = key

        if is_gpu_backend_label(backend):
            var api = _device_api(resolved)
            var ctx = DeviceContext(api=api)
            var n_reads = len(seqs)
            if n_reads == 0:
                return seed_kmers_portable(seqs, k)
            var max_len = 0
            for s in seqs:
                var L = s.byte_length()
                if L > max_len:
                    max_len = L
            if max_len <= 0:
                return seed_kmers_portable(seqs, k)
            var n_bases = n_reads * max_len
            var host_bases = ctx.enqueue_create_host_buffer[DType.uint8](n_bases)
            var i = 0
            while i < n_reads:
                var s = seqs[i]
                var sb = s.as_bytes()
                var L = len(sb)
                var base = i * max_len
                var p = 0
                while p < max_len:
                    if p < L:
                        host_bases[base + p] = sb[p]
                    else:
                        host_bases[base + p] = 78
                    p += 1
                i += 1
            var dev_bases = ctx.enqueue_create_buffer[DType.uint8](n_bases)
            var dev_codes = ctx.enqueue_create_buffer[DType.uint8](n_bases)
            var dev_hash = ctx.enqueue_create_buffer[DType.uint64](n_bases)
            ctx.enqueue_copy(src_buf=host_bases, dst_buf=dev_bases)
            comptime BLOCK = 256
            var grid = (n_bases + BLOCK - 1) // BLOCK
            ctx.enqueue_function[pack_bases_kernel](
                dev_bases.unsafe_ptr(),
                dev_codes.unsafe_ptr(),
                Int64(n_bases),
                grid_dim=grid,
                block_dim=BLOCK,
            )
            ctx.enqueue_function[kmer_hash_kernel](
                dev_codes.unsafe_ptr(),
                dev_hash.unsafe_ptr(),
                Int64(n_bases),
                Int64(k),
                Int64(max_len),
                grid_dim=grid,
                block_dim=BLOCK,
            )
            var host_hash = ctx.enqueue_create_host_buffer[DType.uint64](n_bases)
            var host_codes = ctx.enqueue_create_host_buffer[DType.uint8](n_bases)
            ctx.enqueue_copy(src_buf=dev_hash, dst_buf=host_hash)
            ctx.enqueue_copy(src_buf=dev_codes, dst_buf=host_codes)
            ctx.synchronize()
            var nonzero = 0
            var t = 0
            while t < n_bases:
                if host_hash[t] != 0:
                    nonzero += 1
                t += 1
            print("MojoGiraffe GPU hashed_positions=", nonzero)
            # Decode k-mers from GPU-packed codes using a reused byte buffer.
            # Optional stride cuts host rebuild (linear WGBS: METHYLGRAPHER_LINEAR_SEED_STRIDE).
            var seed_stride = 1
            var stride_raw = getenv("METHYLGRAPHER_LINEAR_SEED_STRIDE", "1")
            var stride_n = Int(stride_raw)
            if stride_n > 1:
                seed_stride = stride_n
            var acgt: List[UInt8] = [65, 67, 71, 84]
            var mer_buf = List[UInt8](length=k, fill=UInt8(65))
            var out = List[List[String]]()
            var ri = 0
            while ri < n_reads:
                var L = seqs[ri].byte_length()
                var mers = List[String]()
                if L >= k:
                    var pos = 0
                    var base = ri * max_len
                    while pos + k <= L:
                        var hidx = base + pos
                        if host_hash[hidx] != 0:
                            var j = 0
                            var ok = True
                            while j < k:
                                var code = Int(host_codes[base + pos + j])
                                if code < 0 or code > 3:
                                    ok = False
                                    break
                                mer_buf[j] = acgt[code]
                                j += 1
                            if ok:
                                mers.append(
                                    String(unsafe_from_utf8=Span(mer_buf))
                                )
                        pos += seed_stride
                if len(mers) == 0:
                    # Fallback host extract for this read if GPU produced nothing.
                    mers = extract_kmers(seqs[ri], k)
                out.append(mers^)
                ri += 1
            return out^

    return seed_kmers_portable(seqs, k)
