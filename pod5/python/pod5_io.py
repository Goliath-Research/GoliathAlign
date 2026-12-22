"""POD5 input discovery, runtime probing, and signal calibration helpers.

Commercially clean scaffold (MPL-2.0 format spec; no bundled Dorado or ONT
Public License v1.0 code/weights). Uses `zstd` from the active deployment
environment when available.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import shutil
from typing import Iterable


@dataclass(frozen=True)
class Pod5RuntimeStatus:
    """Detected local capabilities for POD5 reading and decompression."""

    zstd_bin: str | None
    has_pod5_pkg: bool
    has_pyarrow: bool

    @property
    def can_read_pod5(self) -> bool:
        return self.has_pod5_pkg or self.has_pyarrow


@dataclass(frozen=True)
class Pod5ReadQC:
    """Lightweight QC summary for a single POD5 read."""

    read_id: str
    num_samples: int
    min_pa: float
    max_pa: float
    mean_pa: float


def probe_pod5_runtime() -> Pod5RuntimeStatus:
    """Auto-detect zstd and Python POD5/Arrow libraries without env vars."""
    return Pod5RuntimeStatus(
        zstd_bin=shutil.which("zstd"),
        has_pod5_pkg=importlib.util.find_spec("pod5") is not None,
        has_pyarrow=importlib.util.find_spec("pyarrow") is not None,
    )


def discover_pod5_files(path: str | Path) -> list[Path]:
    """Return sorted `.pod5` files from a single file path or directory."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"POD5 input path not found: {target}")
    if target.is_file():
        if target.suffix.lower() != ".pod5":
            raise ValueError(f"Expected a .pod5 file, got: {target}")
        return [target]
    return sorted(p for p in target.rglob("*.pod5") if p.is_file())


def calibrate_adc_to_pa(
    raw_samples: Iterable[int],
    offset: float,
    scale: float,
) -> list[float]:
    """Convert raw int16 ADC values to calibrated picoamps."""
    return [(float(s) + offset) * scale for s in raw_samples]


def summarize_signal(
    read_id: str,
    raw_samples: Iterable[int],
    offset: float,
    scale: float,
) -> Pod5ReadQC:
    """Compute basic QC statistics for a calibrated POD5 read signal."""
    pa = calibrate_adc_to_pa(raw_samples, offset, scale)
    if not pa:
        return Pod5ReadQC(read_id=read_id, num_samples=0, min_pa=0.0, max_pa=0.0, mean_pa=0.0)
    return Pod5ReadQC(
        read_id=read_id,
        num_samples=len(pa),
        min_pa=min(pa),
        max_pa=max(pa),
        mean_pa=sum(pa) / len(pa),
    )


def require_pod5_reader() -> Pod5RuntimeStatus:
    """Raise a clear error if no POD5/Arrow reader package is installed."""
    status = probe_pod5_runtime()
    if not status.can_read_pod5:
        raise RuntimeError(
            "POD5 reading requires the MPL-2.0 `pod5` or `pyarrow` package "
            "(install with `pip install pod5` or add to pixi dependencies). "
            "No Dorado/ONT Public License v1.0 component is required."
        )
    return status
