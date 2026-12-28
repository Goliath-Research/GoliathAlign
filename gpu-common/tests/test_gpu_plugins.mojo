# gpu-common/tests/test_gpu_plugins.mojo
# Unit tests for open MAX hardware plugin DeviceContext routing.
# Run: `pixi run mojo run -I gpu-common/src gpu-common/tests/test_gpu_plugins.mojo`

from std.os import setenv, unsetenv
from std.sys import exit
from std.testing import assert_equal, assert_false, assert_true

from gpu_kernels import (
    _device_api,
    backend_engine_label,
    is_gpu_backend_label,
    kernel_target_label,
    probe_device_context,
)


def test_device_api_and_backend_labels() raises:
    assert_equal(_device_api("cpu"), "cpu")
    assert_equal(_device_api("CUDA"), "cuda")
    assert_equal(_device_api("rocm"), "hip")
    assert_equal(_device_api("metal"), "metal")
    assert_equal(_device_api("opencl"), "opencl")
    assert_equal(_device_api("plugin:qualcomm"), "qualcomm")
    assert_equal(_device_api("tpu"), "tpu")
    assert_equal(_device_api("trainium"), "trainium")
    assert_equal(_device_api("broadcom"), "broadcom")

    assert_false(is_gpu_backend_label("devicecontext-cpu"))
    assert_false(is_gpu_backend_label("devicecontext-cpu+mojo_min"))
    assert_false(is_gpu_backend_label("host-fallback"))
    assert_true(is_gpu_backend_label("devicecontext-cuda"))
    assert_true(is_gpu_backend_label("devicecontext-hip"))
    assert_true(is_gpu_backend_label("devicecontext-metal"))
    assert_true(is_gpu_backend_label("devicecontext-opencl"))
    assert_true(is_gpu_backend_label("devicecontext-qualcomm+mojo_min"))

    assert_equal(backend_engine_label("devicecontext-cpu"), "mojo-cpu")
    assert_equal(backend_engine_label("host-fallback"), "mojo-cpu")
    assert_equal(backend_engine_label("devicecontext-cuda"), "mojo-cuda")
    assert_equal(backend_engine_label("devicecontext-hip"), "mojo-rocm")
    assert_equal(backend_engine_label("devicecontext-metal"), "mojo-metal")
    assert_equal(backend_engine_label("devicecontext-opencl"), "mojo-opencl")
    assert_equal(
        backend_engine_label("devicecontext-qualcomm+mojo_min"), "mojo-qualcomm"
    )
    assert_equal(backend_engine_label("devicecontext-tpu"), "mojo-tpu")

    assert_equal(kernel_target_label("apple"), "apple-m")
    assert_equal(kernel_target_label("opencl"), "opencl")
    assert_equal(kernel_target_label("tpu", "tpu-v5e"), "tpu-v5e")
    assert_equal(kernel_target_label("nvidia", "sm_100"), "nvidia:sm_100")
    _ = setenv("METHYLGRAPHER_TARGET_ACCELERATOR", "nvidia:sm_80")
    assert_equal(kernel_target_label("nvidia"), "nvidia:sm_80")
    _ = unsetenv("METHYLGRAPHER_TARGET_ACCELERATOR")
    _ = setenv("METHYLGRAPHER_NVIDIA_SM", "80")
    assert_equal(kernel_target_label("nvidia"), "nvidia:sm_80")
    _ = unsetenv("METHYLGRAPHER_NVIDIA_SM")


def test_probe_device_context_plugin_and_cpu() raises:
    var cpu_lbl = probe_device_context("cpu", quiet=True)
    assert_true(cpu_lbl == "devicecontext-cpu" or cpu_lbl == "host-cpu")
    var ocl_lbl = probe_device_context("opencl", quiet=True)
    assert_true(
        ocl_lbl == "devicecontext-opencl"
        or ocl_lbl == "host-fallback"
        or ocl_lbl == "host-fallback-no-accelerator"
    )


def main() raises:
    test_device_api_and_backend_labels()
    test_probe_device_context_plugin_and_cpu()
    print("test_gpu_plugins: OK")
    exit(0)
