# Portable device selection for Align seed kernels (gpu-common).

from std.collections import List
from std.os import getenv
from std.python import Python

from align_errors import GpuBackendError, validate_align_device_name
from gpu_kernels import (
    is_gpu_backend_label,
    kernel_target_label,
    probe_device_context,
    seed_kmers_on_device,
)
from gpu_kmer import extract_kmers


comptime DEVICE_CPU = "cpu"
comptime DEVICE_NVIDIA = "nvidia"
comptime DEVICE_AMD = "amd"
comptime DEVICE_APPLE = "apple"


def select_device(requested: String) raises -> String:
    var req = requested.lower()
    if req == "" or req == "auto":
        # align_device is the dual-Align contract alias; giraffe_device remains supported.
        var env = getenv("METHYLGRAPHER_GIRAFFE_DEVICE", "")
        if env == "":
            env = getenv("METHYLGRAPHER_ALIGN_DEVICE", "auto")
        req = env.lower()
        if req == "":
            req = String("auto")
    if req == "auto":
        # Prefer a built-in or MAX plugin DeviceContext that opens cleanly,
        # then fall back to nvidia-smi / rocm-smi / rocminfo before CPU.
        var candidates: List[String] = [
            String(DEVICE_NVIDIA),
            String(DEVICE_AMD),
            String(DEVICE_APPLE),
            String("qualcomm"),
            String("dragonfly"),
            String("opencl"),
            String("trainium"),
            String("tpu"),
            String("broadcom"),
        ]
        for cand in candidates:
            var probe = probe_device_context(cand, quiet=True)
            if is_gpu_backend_label(probe):
                return cand
        var sp = Python.import_module("subprocess")
        var shutil = Python.import_module("shutil")
        if shutil.which("nvidia-smi") is not None:
            var r = sp.run(["nvidia-smi", "-L"], capture_output=True, text=True)
            if String(r.returncode) == "0":
                return String(DEVICE_NVIDIA)
        if shutil.which("rocm-smi") is not None:
            var r2 = sp.run(
                ["rocm-smi", "--showproductname"], capture_output=True, text=True
            )
            if String(r2.returncode) == "0":
                return String(DEVICE_AMD)
        if shutil.which("rocminfo") is not None:
            var r3 = sp.run(["rocminfo"], capture_output=True, text=True)
            if String(r3.returncode) == "0":
                return String(DEVICE_AMD)
        return String(DEVICE_CPU)
    try:
        return validate_align_device_name(req)
    except e:
        raise e.to_error()


def require_device_or_raise(device: String) raises -> String:
    """Resolve device and optionally fail closed when GPU context is required."""
    var resolved = select_device(device)
    var require = getenv("METHYLGRAPHER_GPU_REQUIRE", "").lower()
    var backend = probe_device_context(resolved)
    print(
        "MojoGiraffe device=",
        resolved,
        " target=",
        kernel_target_label(resolved),
        " backend=",
        backend,
    )
    if resolved == DEVICE_CPU:
        return resolved
    if is_gpu_backend_label(backend):
        return resolved
    # Driver <580 without ptxas or missing MAX plugin → host-fallback. Fail closed
    # when required or when operator pins a non-CPU backend explicitly.
    if require == "" or require == "1" or require == "true" or require == "yes":
        if resolved != DEVICE_CPU:
            raise GpuBackendError(
                resolved,
                backend,
                "DeviceContext unavailable. Ensure the NVIDIA/AMD/Apple driver or MAX hardware plugin for '"
                + resolved
                + "' is installed (older NVIDIA drivers <580 need MODULAR_NVPTX_COMPILER_PATH=ptxas); "
                + "or set METHYLGRAPHER_GPU_REQUIRE=0 to allow host fallback.",
            ).to_error()
    print("WARNING: GPU DeviceContext unavailable; continuing on host kernels")
    return resolved


def extract_kmers_batch_cpu(seqs: List[String], k: Int) raises -> List[List[String]]:
    var out = List[List[String]]()
    for s in seqs:
        out.append(extract_kmers(s, k))
    return out^


def extract_kmers_batch(
    device: String, seqs: List[String], k: Int
) raises -> List[List[String]]:
    """Seed k-mers via Mojo DeviceContext only (no CuPy / giraffe_gpu_minimizer)."""
    var resolved = select_device(device)
    if resolved == DEVICE_CPU:
        return extract_kmers_batch_cpu(seqs, k)
    try:
        return seed_kmers_on_device(resolved, seqs, k)
    except e:
        var require = getenv("METHYLGRAPHER_GPU_REQUIRE", "").lower()
        if require == "" or require == "1" or require == "true" or require == "yes":
            raise GpuBackendError(
                resolved,
                "devicecontext",
                "seed failed: "
                + String(e)
                + " (CuPy fallback disabled on production path)",
            ).to_error()
        print("DeviceContext seed failed; host k-mers (GPU_REQUIRE off): ", e)
        return extract_kmers_batch_cpu(seqs, k)
