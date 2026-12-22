# Platforms and engines

## Hosts

The pixi environment is solved for `linux-64`, `linux-aarch64`, and `osx-arm64`. The jammy release tarball is built on `ubuntu:22.04` and records `arch=amd64` in `HOST_RUNTIME.txt`. ARM64 and Apple Silicon machines use a pixi checkout rather than that tarball.

## Devices

Device strings accept `auto`, built-in accelerators (`cpu`, `nvidia`, `amd`, `apple`, or `cuda`/`hip`/`rocm`/`metal`), and MAX hardware plugin API names (`opencl`, `qualcomm`, `tpu`, `trainium`, `broadcom`, or `plugin:<api>`). Flags: `-device` and `-target_accelerator` across `MojoFq2bamMeth`, `MojoGiraffe`, `MojoLongReadAlign`, and `MojoMotifProfile`. Environment: `METHYLGRAPHER_ALIGN_DEVICE` (linear default) and `METHYLGRAPHER_GIRAFFE_DEVICE` (graph seed path).

`gpu-common/src/gpu_kernels.mojo` labels kernels as follows.

| Request | Label | API passed to `DeviceContext` |
|---------|-------|-------------------------------|
| `nvidia` or `cuda` | `nvidia:sm_90` | `cuda` |
| `amd`, `hip`, or `rocm` | `amdgpu:gfx942` | `hip` |
| `apple` or `metal` | `apple-m` | `metal` |
| `<plugin>` or `plugin:<plugin>` (e.g. `opencl`, `qualcomm`, `tpu`, `trainium`, `broadcom`) | `<plugin>` (or `-target_accelerator`) | `<plugin>` |
| `cpu` | `cpu` | `cpu` |

For AMD, a non-empty `METHYLGRAPHER_AMDGPU_ARCH` replaces `gfx942` (`amdgpu:` concatenated with that value).

`auto` (`gpu-common/src/gpu_device.mojo`) probes `DeviceContext` for `nvidia`, `amd`, `apple`, and installed MAX hardware plugins (`qualcomm`, `opencl`, `trainium`, `tpu`, `broadcom`), then falls back to `nvidia-smi -L`, `rocm-smi --showproductname`, and `rocminfo`, and otherwise selects CPU.

`METHYLGRAPHER_GPU_REQUIRE` empty or `1` fails the NVIDIA/AMD path when `DeviceContext` cannot be created. `0` allows a host seed extract. The value `1`, `true`, `yes`, or `on` also refuses the linear BWA fallback.

Drivers older than 580 need `MODULAR_NVPTX_COMPILER_PATH` pointing at `ptxas` before a CUDA `DeviceContext` is created. The jammy launcher searches `$ROOT/cuda/bin/ptxas`, `/usr/local/cuda/bin/ptxas`, and `/usr/bin/ptxas` when that variable is unset.

## Linear engines

`MojoFq2bamMeth` has two independent switches.

`METHYLGRAPHER_LINEAR_MAPPER` (`fq2bam-meth/python/fq2bam_meth.py`):

| Value | Behavior |
|-------|----------|
| empty, `auto`, or `mojo` | Mojo linear mapper, including when `-device cpu` |
| `bwa` | BWA-MEM on the converted reference |

`METHYLGRAPHER_LINEAR_ENGINE`, used when the mapper is `mojo`:

| Value | Module | Index |
|-------|--------|-------|
| empty, `fm`, `bwa-mem`, `bwamem`, `default` | `fq2bam-meth/src/linear_gpu_fm.mojo` | BWA `.bwt`, `.sa`, `.pac` on the C→T FASTA |
| `parity`, `science`, `kmer`, `k-mer` | `fq2bam-meth/src/linear_gpu_locate.mojo` | Dense k-mer pack (`kmers.bin`, `offsets.bin`, `postings.bin`, `meta.json`) |
| `speed`, `fast` | `fq2bam-meth/src/linear_gpu_speed.mojo` | Same dense pack |

The `fm` engine writes a BGZF BAM that is already coordinate-sorted and duplicate-marked. The other engines stream SAM into `samtools`. Any other string raises `RuntimeError`.

## Graph engines

`Align` selects a mapper with `-align_engine` or `METHYLGRAPHER_ALIGN_ENGINE`. The default when both are unset is `cpu_vg`.

| Value | Also accepted | Mapper |
|-------|---------------|--------|
| `cpu_vg` | `cpu`, `vg` | `vg giraffe -o gaf -M 2` with named coordinates |
| `mojo_giraffe` | `mojo` | Mojo Giraffe. GBZ quartet when those files exist, otherwise GFA |
| `gpu_giraffe` | `gpu`, `gh200` | Mojo GBZ/GFA. `METHYLGRAPHER_GPU_GIRAFFE_FALLBACK` is `mojo` (default), `vg`, or `error` |

`GOLIATH_ALIGN_GIRAFFE_READY` defaults to on. `0`, `false`, `no`, `off`, or `vg` keeps `align_engine=gpu_giraffe` but selects the `vg` path (`mojo_giraffe_ready` in `giraffe/python/quartet_map.py`). `MOJO_ALIGN_GIRAFFE_READY` and `METHYLGRAPHER_MOJO_GIRAFFE_READY` are the deprecated names of the same variable.

`MojoGiraffe` is its own command. It does not consult `-align_engine`. It takes `-device auto|cpu|nvidia|amd` and writes the GAF you name with `-out_gaf`.

## Long-read engines (MojoLongReadAlign, MojoMotifProfile)

Both long-read actions run their compute in Mojo by default:

| Action | Mojo entrypoint | What runs in Mojo |
|--------|-----------------|-------------------|
| `MojoLongReadAlign` | `longread/src/longread_mapper.mojo` | 2-bit k-mer encoding (DeviceContext kernel on CUDA / HIP, native loop on CPU), minimizer index, diagonal chaining, banded edit-distance CIGAR, MAPQ |
| `MojoMotifProfile` | `longread/src/motif_engine.mojo` | IUPAC motif scans on both strands, per-site methylation accumulation, oriented-window k-mer methylation histograms (atomic DeviceContext kernel on CUDA / HIP) |

`longread/python/longread_align.py` and `motif_profile.py` only do I/O (samtools, HDF5, JSON) and small candidate bookkeeping. MM:Z / ML:B:C tags are copied verbatim on both strands. The engine binary is built once per source hash into `GOLIATH_ALIGN_MOJO_CACHE` (default: system temp dir).

The executed backend is recorded honestly as `engine_backend` (`mojo-cpu`, `mojo-cuda`, `mojo-rocm`, `mojo-metal`, or `mojo-<plugin>`) plus a per-stage `engine_report` in `*.alignment_metrics.json` and `*.motifs_summary.json`. Pinning a non-CPU `-device` fails when no `DeviceContext` opens; there is no silent CPU or Python fallback. The pure-Python reference engines stay available only when asked for explicitly (`-mapper python`, `-engine python`) and are labelled `python_reference`.

### Hardware coverage

GoliathAlign's Mojo implementation targets every platform Modular supports via built-in `DeviceContext` (`cpu`, `cuda`, `hip`, `metal`) and Modular's MAX hardware plugin architecture (`opencl`, `qualcomm`, and upcoming AWS Trainium, Google TPU, Broadcom, and vendor plugins), using explicit `-device` / `-target_accelerator` flags and runtime `DeviceContext(api=...)` dispatch rather than vendor-specific host code. Direct hardware testing so far covers CPU, NVIDIA, and AMD, which is the hardware available to us; we make no benchmark claims for platforms we have not tested.
