# Portable GPU seed surface for MojoFq2bamMeth (NVIDIA + AMD ROCm).
#
# One Mojo source; DeviceContext selects api="cuda" | "hip" | "cpu".
# Shares pack/hash kernels via gpu-common (gpu_device / gpu_kernels).

from std.collections import List

from align_errors import GpuBackendError
from gpu_device import extract_kmers_batch, select_device
from gpu_kernels import (
    kernel_target_label,
    probe_device_context,
    seed_kmers_on_device,
)
from linear_seed import extract_kmers


def linear_kernel_target(device: String) raises -> String:
    return kernel_target_label(device)


def probe_device_context_linear(device: String) raises -> String:
    return probe_device_context(device)


def seed_kmers_portable(
    device: String, seqs: List[String], k: Int
) raises -> List[List[String]]:
    """Seed k-mers on GPU when DeviceContext works; else host extract.

    When ``METHYLGRAPHER_GPU_REQUIRE=1`` and device is nvidia/amd, fail closed
    if DeviceContext cannot create (no silent CPU seed for Clara bakeoffs).
    """
    from std.python import Python

    var resolved = select_device(device)
    var target = linear_kernel_target(resolved)
    var backend = probe_device_context(resolved)
    print(
        "MojoLinear device=",
        resolved,
        " target=",
        target,
        " backend=",
        backend,
    )

    var os_mod = Python.import_module("os")
    var require = String(os_mod.environ.get("METHYLGRAPHER_GPU_REQUIRE", "")).lower()
    var require_on = (
        require == "" or require == "1" or require == "true" or require == "yes"
    )

    if backend.startswith("devicecontext-cuda") or backend.startswith(
        "devicecontext-hip"
    ):
        # seed_kmers_on_device returns k-mers decoded from GPU-packed codes.
        return seed_kmers_on_device(resolved, seqs, k)

    if resolved == "nvidia" or resolved == "amd":
        if require_on and not backend.startswith("devicecontext-"):
            raise GpuBackendError(
                resolved,
                backend,
                "MojoLinear GPU_REQUIRE active (need DeviceContext cuda/hip)",
            ).to_error()

    if resolved == "cpu" or backend.startswith("devicecontext-cpu"):
        var out = List[List[String]]()
        for s in seqs:
            out.append(extract_kmers(s, k))
        return out^

    try:
        return extract_kmers_batch(resolved, seqs, k)
    except e:
        if require_on and (resolved == "nvidia" or resolved == "amd"):
            raise GpuBackendError(resolved, backend, String(e)).to_error()
        print("linear GPU helper unavailable (GPU_REQUIRE off); CPU seeds: ", e)
        var out2 = List[List[String]]()
        for s in seqs:
            out2.append(extract_kmers(s, k))
        return out2^
