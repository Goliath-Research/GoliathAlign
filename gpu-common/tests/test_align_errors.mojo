# gpu-common/tests/test_align_errors.mojo
# Unit tests for typed Mojo error structs and parsers in align_errors.mojo.
# Run: `pixi run mojo -I gpu-common/src gpu-common/tests/test_align_errors.mojo`

from std.sys import exit
from std.testing import assert_equal, assert_raises

from align_errors import (
    AlignConfigError,
    AlignIndexError,
    AlignIoError,
    CoordTranslationError,
    FastqFormatError,
    GpuBackendError,
    MethylCallError,
    parse_non_negative_int_field,
    parse_positive_int_config,
    validate_align_device_name,
)


def _check_bad_int(e: AlignConfigError) -> Bool:
    return (
        e.key == "GOLIATH_ALIGN_READ_BATCH"
        and e.value == "not_an_int"
        and String(e).startswith("[AlignConfigError]")
    )


def _check_corrupt_len(e: AlignIndexError) -> Bool:
    return (
        e.index_kind == "grch38_chroms"
        and e.path == "/tmp/chroms.tsv"
        and String(e).startswith("[AlignIndexError]")
    )


def test_parse_positive_int_config() raises:
    var ok_val: Int
    try:
        ok_val = parse_positive_int_config("GOLIATH_ALIGN_READ_BATCH", "4096")
    except AlignConfigError as e:
        raise e.to_error()
    assert_equal(ok_val, 4096)

    with assert_raises(check=_check_bad_int):
        _ = parse_positive_int_config("GOLIATH_ALIGN_READ_BATCH", "not_an_int")

    with assert_raises(
        check=lambda (e: AlignConfigError) -> Bool: e.value == "0"
        and e.detail == "must be >= 1"
    ):
        _ = parse_positive_int_config("GOLIATH_ALIGN_READ_BATCH", "0")


def test_parse_non_negative_int_field() raises:
    var ok_len: Int
    try:
        ok_len = parse_non_negative_int_field(
            "grch38_chroms", "/tmp/chroms.tsv", "chr1", "248956422"
        )
    except AlignIndexError as e:
        raise e.to_error()
    assert_equal(ok_len, 248956422)

    with assert_raises(check=_check_corrupt_len):
        _ = parse_non_negative_int_field(
            "grch38_chroms", "/tmp/chroms.tsv", "chr1", "corrupt"
        )


def test_validate_align_device_name() raises:
    var norm: String
    var apple_norm: String
    try:
        norm = validate_align_device_name("CUDA")
        apple_norm = validate_align_device_name("Metal")
    except AlignConfigError as e:
        raise e.to_error()
    assert_equal(norm, "nvidia")
    assert_equal(apple_norm, "apple")

    with assert_raises(
        check=lambda (e: AlignConfigError) -> Bool: e.key == "device"
        and e.value == "tpu"
    ):
        _ = validate_align_device_name("tpu")


def test_error_formatting() raises:
    var io_err = AlignIoError("flush_sam", "/tmp/out.sam", "ENOSPC")
    assert_equal(
        String(io_err),
        "[AlignIoError] op=flush_sam path=/tmp/out.sam: ENOSPC",
    )
    var fq_err = FastqFormatError("/tmp/r1.fq.gz", "R2 ended early")
    assert_equal(
        String(fq_err),
        "[FastqFormatError] path=/tmp/r1.fq.gz: R2 ended early",
    )
    var gpu_err = GpuBackendError("nvidia", "host-fallback", "GPU_REQUIRE active")
    assert_equal(
        String(gpu_err),
        "[GpuBackendError] device=nvidia backend=host-fallback: GPU_REQUIRE active",
    )
    var coord_err = CoordTranslationError("read1", ">1>2", "out of range")
    assert_equal(
        String(coord_err),
        "[CoordTranslationError] query=read1 path=>1>2: out of range",
    )
    var mc_err = MethylCallError("fragment_call", 7, "missing segment")
    assert_equal(
        String(mc_err),
        "[MethylCallError] stage=fragment_call fragment=7: missing segment",
    )
    var err_val = mc_err.to_error()
    assert_equal(
        String(err_val),
        "[MethylCallError] stage=fragment_call fragment=7: missing segment",
    )


def main() raises:
    test_parse_positive_int_config()
    test_parse_non_negative_int_field()
    test_validate_align_device_name()
    test_error_formatting()
    print("test_align_errors: OK")
    exit(0)
