# Shared structured error types for GoliathAlign (gpu-common).
#
# Prefer raising a known domain error struct (with structured fields and
# deterministic Writable formatting) over generic untyped string errors or
# silently swallowing failures.
#
# Pure-Mojo helpers declare `raises <SpecificError>` directly. Functions that
# also invoke Python interop (whose calls raise untyped `Error`) construct the
# known error struct and call `.to_error()` so callers and logs still receive a
# structured, unambiguous error header `[<ErrorType>] ...`.

from std.io import Writer


struct AlignConfigError(Copyable, Movable, Writable):
    """Invalid configuration value, CLI flag, or environment variable."""

    var key: String
    var value: String
    var detail: String

    def __init__(out self, key: String, value: String, detail: String):
        self.key = key
        self.value = value
        self.detail = detail

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "[AlignConfigError] key=",
            self.key,
            " value=",
            self.value,
            ": ",
            self.detail,
        )

    def to_error(self) -> Error:
        return Error(String(self))


struct AlignIoError(Copyable, Movable, Writable):
    """Stream, pipe, flush, fsync, or file I/O failure."""

    var operation: String
    var path: String
    var detail: String

    def __init__(out self, operation: String, path: String, detail: String):
        self.operation = operation
        self.path = path
        self.detail = detail

    def write_to(self, mut writer: Some[Writer]):
        writer.write("[AlignIoError] op=", self.operation)
        if self.path.byte_length() > 0:
            writer.write(" path=", self.path)
        writer.write(": ", self.detail)

    def to_error(self) -> Error:
        return Error(String(self))


struct AlignIndexError(Copyable, Movable, Writable):
    """Missing, corrupt, or inconsistent index / metadata artifact."""

    var index_kind: String
    var path: String
    var detail: String

    def __init__(out self, index_kind: String, path: String, detail: String):
        self.index_kind = index_kind
        self.path = path
        self.detail = detail

    def write_to(self, mut writer: Some[Writer]):
        writer.write("[AlignIndexError] kind=", self.index_kind)
        if self.path.byte_length() > 0:
            writer.write(" path=", self.path)
        writer.write(": ", self.detail)

    def to_error(self) -> Error:
        return Error(String(self))


struct FastqFormatError(Copyable, Movable, Writable):
    """Truncated FASTQ, paired R1/R2 length mismatch, or FASTQ reader failure."""

    var path: String
    var detail: String

    def __init__(out self, path: String, detail: String):
        self.path = path
        self.detail = detail

    def write_to(self, mut writer: Some[Writer]):
        writer.write("[FastqFormatError]")
        if self.path.byte_length() > 0:
            writer.write(" path=", self.path)
        writer.write(": ", self.detail)

    def to_error(self) -> Error:
        return Error(String(self))


struct GpuBackendError(Copyable, Movable, Writable):
    """GPU DeviceContext unavailable, capacity preflight failed, or kernel sync failed."""

    var device: String
    var backend: String
    var detail: String

    def __init__(out self, device: String, backend: String, detail: String):
        self.device = device
        self.backend = backend
        self.detail = detail

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "[GpuBackendError] device=",
            self.device,
            " backend=",
            self.backend,
            ": ",
            self.detail,
        )

    def to_error(self) -> Error:
        return Error(String(self))


struct CoordTranslationError(Copyable, Movable, Writable):
    """Failure translating graph node coordinates to named GFA segment coordinates."""

    var query_name: String
    var raw_path: String
    var detail: String

    def __init__(out self, query_name: String, raw_path: String, detail: String):
        self.query_name = query_name
        self.raw_path = raw_path
        self.detail = detail

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "[CoordTranslationError] query=",
            self.query_name,
            " path=",
            self.raw_path,
            ": ",
            self.detail,
        )

    def to_error(self) -> Error:
        return Error(String(self))


struct MethylCallError(Copyable, Movable, Writable):
    """Failure during native MethylCall batch iteration or fragment calling."""

    var stage: String
    var fragment_index: Int
    var detail: String

    def __init__(out self, stage: String, fragment_index: Int, detail: String):
        self.stage = stage
        self.fragment_index = fragment_index
        self.detail = detail

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "[MethylCallError] stage=",
            self.stage,
            " fragment=",
            self.fragment_index,
            ": ",
            self.detail,
        )

    def to_error(self) -> Error:
        return Error(String(self))


def parse_positive_int_config(key: String, raw: String) raises AlignConfigError -> Int:
    """Parse a strictly positive integer configuration value or raise AlignConfigError."""
    var n: Int
    try:
        n = Int(raw)
    except e:
        raise AlignConfigError(key, raw, "expected positive integer: " + String(e))
    if n < 1:
        raise AlignConfigError(key, raw, "must be >= 1")
    return n


def parse_non_negative_int_field(
    index_kind: String, path: String, field: String, raw: String
) raises AlignIndexError -> Int:
    """Parse a non-negative integer index metadata field or raise AlignIndexError."""
    var n: Int
    try:
        n = Int(raw)
    except e:
        raise AlignIndexError(
            index_kind,
            path,
            "invalid integer for " + field + " (" + raw + "): " + String(e),
        )
    if n < 0:
        raise AlignIndexError(
            index_kind,
            path,
            "negative integer for " + field + " (" + raw + ")",
        )
    return n


def validate_align_device_name(requested: String) raises AlignConfigError -> String:
    """Normalize an explicit align device string or raise AlignConfigError."""
    var req = requested.lower()
    if req == "cuda":
        return String("nvidia")
    if req == "hip" or req == "rocm":
        return String("amd")
    if req == "metal":
        return String("apple")
    if req == "cpu" or req == "nvidia" or req == "amd" or req == "apple":
        return req
    raise AlignConfigError(
        "device",
        requested,
        "unknown align device (expected auto|cpu|nvidia|cuda|amd|hip|rocm|apple|metal)",
    )
