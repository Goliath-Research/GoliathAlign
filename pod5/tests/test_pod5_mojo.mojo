# pod5/tests/test_pod5_mojo.mojo
# Smoke test for POD5 calibration and signal QC primitives (Mojo 1.4).

from pod5_types import Pod5Calibration, calibrate_signal, compute_signal_stats


def main() raises:
    var raw = List[Int16]()
    raw.append(Int16(0))
    raw.append(Int16(100))
    raw.append(Int16(-50))

    var cal = Pod5Calibration(Float32(10.0), Float32(0.25))
    var pa = calibrate_signal(raw, cal)
    if len(pa) != 3:
        raise Error("expected 3 calibrated samples")
    if pa[0] != Float32(2.5) or pa[1] != Float32(27.5) or pa[2] != Float32(-10.0):
        raise Error("unexpected calibrated picoamp values")

    var st = compute_signal_stats(pa)
    if st.num_samples != 3 or st.min_pa != Float32(-10.0) or st.max_pa != Float32(27.5):
        raise Error("unexpected signal stats")

    var empty_st = compute_signal_stats(List[Float32]())
    if empty_st.num_samples != 0:
        raise Error("expected 0 samples for empty signal")

    print("pod5 mojo tests passed")
