"""Unit tests for the POD5 input scaffold."""

from __future__ import annotations

from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import pod5_io  # noqa: E402


def test_calibrate_adc_to_pa() -> None:
    pa = pod5_io.calibrate_adc_to_pa([0, 100, -50], offset=10.0, scale=0.25)
    assert pa == [2.5, 27.5, -10.0]


def test_summarize_signal_nonempty_and_empty() -> None:
    qc = pod5_io.summarize_signal("read-1", [0, 100, -50], offset=10.0, scale=0.25)
    assert qc.read_id == "read-1"
    assert qc.num_samples == 3
    assert qc.min_pa == -10.0
    assert qc.max_pa == 27.5
    assert qc.mean_pa == pytest.approx((2.5 + 27.5 - 10.0) / 3.0)

    empty = pod5_io.summarize_signal("read-empty", [], offset=0.0, scale=1.0)
    assert empty.num_samples == 0
    assert empty.mean_pa == 0.0


def test_discover_pod5_files(tmp_path: Path) -> None:
    a = tmp_path / "a.pod5"
    b = tmp_path / "sub" / "b.pod5"
    c = tmp_path / "ignore.fastq"
    b.parent.mkdir(parents=True)
    a.write_bytes(b"")
    b.write_bytes(b"")
    c.write_bytes(b"")

    assert pod5_io.discover_pod5_files(a) == [a]
    assert pod5_io.discover_pod5_files(tmp_path) == [a, b]

    with pytest.raises(ValueError, match=r"\.pod5"):
        pod5_io.discover_pod5_files(c)
    with pytest.raises(FileNotFoundError):
        pod5_io.discover_pod5_files(tmp_path / "missing.pod5")


def test_probe_pod5_runtime_shape() -> None:
    status = pod5_io.probe_pod5_runtime()
    assert isinstance(status.has_pod5_pkg, bool)
    assert isinstance(status.has_pyarrow, bool)
    assert status.can_read_pod5 == (status.has_pod5_pkg or status.has_pyarrow)
