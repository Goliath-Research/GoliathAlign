# gpu-common/tests/test_align_errors.mojo
# Unit tests for typed Mojo 1.2 error structs and parsers in align_errors.mojo.
# Run: `pixi run mojo -I gpu-common/src gpu-common/tests/test_align_errors.mojo`

from std.sys import exit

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


def expect(cond: Bool, msg: String) raises:
    if not cond:
        raise Error("ASSERT FAILED: " + msg)


def test_parse_positive_int_config() raises:
    var ok_val: Int
    try:
        ok_val = parse_positive_int_config("GOLIATH_ALIGN_READ_BATCH", "4096")
    except e:
        raise e.to_error()
    expect(ok_val == 4096, "valid positive int")

    var caught_bad = False
    try:
        _ = parse_positive_int_config("GOLIATH_ALIGN_READ_BATCH", "not_an_int")
    except e:
        caught_bad = True
        expect(e.key == "GOLIATH_ALIGN_READ_BATCH", "error key preserved")
        expect(e.value == "not_an_int", "error value preserved")
        expect(String(e).startswith("[AlignConfigError]"), "structured prefix")
    expect(caught_bad, "non-integer raises AlignConfigError")

    var caught_zero = False
    try:
        _ = parse_positive_int_config("GOLIATH_ALIGN_READ_BATCH", "0")
    except e:
        caught_zero = True
        expect(e.value == "0", "zero value preserved")
        expect(e.detail == "must be >= 1", "zero detail preserved")
    expect(caught_zero, "zero raises AlignConfigError")


def test_parse_non_negative_int_field() raises:
    var ok_len: Int
    try:
        ok_len = parse_non_negative_int_field(
            "grch38_chroms", "/tmp/chroms.tsv", "chr1", "248956422"
        )
    except e:
        raise e.to_error()
    expect(ok_len == 248956422, "valid contig len")

    var caught = False
    try:
        _ = parse_non_negative_int_field(
            "grch38_chroms", "/tmp/chroms.tsv", "chr1", "corrupt"
        )
    except e:
        caught = True
        expect(e.index_kind == "grch38_chroms", "index_kind preserved")
        expect(e.path == "/tmp/chroms.tsv", "path preserved")
        expect(String(e).startswith("[AlignIndexError]"), "structured prefix")
    expect(caught, "corrupt contig length raises AlignIndexError")


def test_validate_align_device_name() raises:
    var norm: String
    try:
        norm = validate_align_device_name("CUDA")
    except e:
        raise e.to_error()
    expect(norm == "nvidia", "cuda normalizes to nvidia")

    var caught = False
    try:
        _ = validate_align_device_name("tpu")
    except e:
        caught = True
        expect(e.key == "device", "device key preserved")
        expect(e.value == "tpu", "bad device value preserved")
    expect(caught, "unknown device raises AlignConfigError")


def test_error_formatting() raises:
    var io_err = AlignIoError("flush_sam", "/tmp/out.sam", "ENOSPC")
    expect(
        String(io_err) == "[AlignIoError] op=flush_sam path=/tmp/out.sam: ENOSPC",
        "AlignIoError format",
    )
    var fq_err = FastqFormatError("/tmp/r1.fq.gz", "R2 ended early")
    expect(
        String(fq_err) == "[FastqFormatError] path=/tmp/r1.fq.gz: R2 ended early",
        "FastqFormatError format",
    )
    var gpu_err = GpuBackendError("nvidia", "host-fallback", "GPU_REQUIRE active")
    expect(
        String(gpu_err)
        == "[GpuBackendError] device=nvidia backend=host-fallback: GPU_REQUIRE active",
        "GpuBackendError format",
    )
    var coord_err = CoordTranslationError("read1", ">1>2", "out of range")
    expect(
        String(coord_err)
        == "[CoordTranslationError] query=read1 path=>1>2: out of range",
        "CoordTranslationError format",
    )
    var mc_err = MethylCallError("fragment_call", 7, "missing segment")
    expect(
        String(mc_err)
        == "[MethylCallError] stage=fragment_call fragment=7: missing segment",
        "MethylCallError format",
    )
    var err_val = mc_err.to_error()
    expect(
        String(err_val)
        == "[MethylCallError] stage=fragment_call fragment=7: missing segment",
        "to_error preserves formatted text",
    )


def main() raises:
    test_parse_positive_int_config()
    test_parse_non_negative_int_field()
    test_validate_align_device_name()
    test_error_formatting()
    print("test_align_errors: OK")
    exit(0)
