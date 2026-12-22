# Portable GPU seed surface for MojoFq2bamMeth (NVIDIA + AMD ROCm).
#
# One Mojo source; DeviceContext selects api="cuda" | "hip" | "cpu".
# Shares pack/hash kernels via gpu-common (gpu_device / gpu_kernels).

from std.collections import List
from std.os import getenv

from align_errors import GpuBackendError
from gpu_device import extract_kmers_batch, select_device
from gpu_kernels import (
    is_gpu_backend_label,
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

    When ``METHYLGRAPHER_GPU_REQUIRE=1`` and device is an accelerator, fail closed
    if DeviceContext cannot create (no silent CPU seed for Clara bakeoffs).
    """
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

    var require = getenv("METHYLGRAPHER_GPU_REQUIRE", "").lower()
    var require_on = (
        require == "" or require == "1" or require == "true" or require == "yes"
    )

    if is_gpu_backend_label(backend):
        # seed_kmers_on_device returns k-mers decoded from GPU-packed codes.
        return seed_kmers_on_device(resolved, seqs, k)

    if resolved != "cpu":
        if require_on and not is_gpu_backend_label(backend):
            raise GpuBackendError(
                resolved,
                backend,
                "MojoLinear GPU_REQUIRE active (need a DeviceContext accelerator backend)",
            ).to_error()

    if resolved == "cpu" or backend.startswith("devicecontext-cpu"):
        var out = List[List[String]]()
        for s in seqs:
            out.append(extract_kmers(s, k))
        return out^

    try:
        return extract_kmers_batch(resolved, seqs, k)
    except e:
        if require_on and resolved != "cpu":
            raise GpuBackendError(resolved, backend, String(e)).to_error()
        print("linear GPU helper unavailable (GPU_REQUIRE off); CPU seeds: ", e)
        var out2 = List[List[String]]()
        for s in seqs:
            out2.append(extract_kmers(s, k))
        return out2^
