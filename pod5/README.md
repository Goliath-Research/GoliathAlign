# `pod5` — POD5 Raw Nanopore Signal Input (Scaffold)

Peer sub-package alongside `longread/` providing a **commercially clean** POD5
input specification and signal calibration/QC primitives for `GoliathAlign`.

## Licensing rationale

- **Format & compression (MPL-2.0, commercially usable):**
  - `nanoporetech/pod5-file-format` (Apache Arrow / Feather columnar container)
  - `nanoporetech/vbz_compression` (StreamVByte + Zstandard)
- **Not bundled:** `nanoporetech/dorado` and `nanoporetech/modkit` carry ONT
  Public License v1.0 restrictions and lack AMD ROCm support.

## Planned CLI integration

```text
goliath-align MojoLongReadAlign (-pod5 <file|dir> | -in_bam <uBAM> | -fq <fastq>) -ref <fa>
    -out_bam <bam> [-out_qc_dir <dir>] [-sample_id <id>]
    [-device auto|cpu|nvidia|amd] [-t <threads>]
```

## Two-layer architecture

1. **Container & decompression layer**
   - Uses `zstd` / `libzstd` shipped via `pixi.toml` (no mandatory env var).
   - Reads Arrow IPC metadata via `pod5` / `pyarrow` (or future `libpod5_format`
     C API binding via Mojo `external_call`).
2. **Compute layer (Mojo 1.4)**
   - `src/pod5_types.mojo`: `int16 -> float32` picoamp calibration
     (`(sample + offset) * scale`) and parallel signal QC statistics
     (`SignalStats`).
3. **Downstream handoff**
   - **Today:** Run pre-basecall signal QC and delegate basecalling to the
     operator-supplied `nanopore.basecall_plugin` hook (producing `MM`/`ML`
     `uBAM` consumed by `MojoLongReadAlign`).
   - **Option 3 (R&D):** Feed calibrated picoamp arrays directly into a
     MAX/Mojo basecaller targeting AMD ROCm/HIP, NVIDIA, and Apple GPUs once
     commercially licensed model weights are validated.
