# pod5/src/pod5_types.mojo
# Core POD5 signal calibration and QC primitives (Mojo 1.4).
# Commercially clean: implements only standard linear ADC-to-picoamp scaling
# and summary statistics over raw int16 nanopore signal arrays.


@fieldwise_init
struct Pod5Calibration(Copyable, Movable):
    """Per-read linear calibration parameters from a POD5 record."""

    var offset: Float32
    var scale: Float32

    def to_picoamps(self, raw_adc: Int16) -> Float32:
        """Convert a single raw ADC sample to picoamps."""
        return (Float32(raw_adc) + self.offset) * self.scale


@fieldwise_init
struct Pod5SignalStats(Copyable, Movable):
    """Summary QC statistics for a single raw nanopore read."""

    var num_samples: Int
    var min_pa: Float32
    var max_pa: Float32
    var mean_pa: Float32


def calibrate_signal(
    raw: List[Int16],
    cal: Pod5Calibration,
) -> List[Float32]:
    """Convert raw int16 ADC samples into calibrated float32 picoamps."""
    var n = len(raw)
    var out = List[Float32](capacity=n)
    for i in range(n):
        out.append(cal.to_picoamps(raw[i]))
    return out^


def compute_signal_stats(samples_pa: List[Float32]) -> Pod5SignalStats:
    """Compute basic QC summary stats over a calibrated signal array."""
    var n = len(samples_pa)
    if n == 0:
        return Pod5SignalStats(0, 0.0, 0.0, 0.0)

    var lo = samples_pa[0]
    var hi = samples_pa[0]
    var acc: Float64 = 0.0
    for i in range(n):
        var v = samples_pa[i]
        if v < lo:
            lo = v
        if v > hi:
            hi = v
        acc += Float64(v)
    return Pod5SignalStats(n, lo, hi, Float32(acc / Float64(n)))
