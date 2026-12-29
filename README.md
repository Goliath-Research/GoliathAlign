# GoliathAlign

GoliathAlign is a standalone Mojo 1.4 / MAX 27.1 alignment toolkit. It runs on Linux x86-64, Linux ARM64, and macOS Apple Silicon across CPU, NVIDIA CUDA, AMD HIP, Apple Metal, and MAX hardware plugins through Mojo `DeviceContext`. The linear aligner, `MojoFq2bamMeth`, follows the directional C→T / G→A method used by [bwa-meth](https://github.com/brentp/bwa-meth) and by NVIDIA Clara Parabricks `fq2bam_meth` using SIMD-vectorized FASTQ conversion and a pure-Mojo parallel BGZF BAM writer. The same install aligns reads to converted genome graphs (`Align` / `MojoGiraffe`), calls methylation from GAF (`MethylCall`), and runs Nanopore long-read alignment and bacterial RM-motif profiling (`MojoLongReadAlign` / `MojoMotifProfile`).

The canonical command name is `goliath-align` (`methylGrapher` is preserved as a compatibility shim). Mojo is the implementation language. The pixi workspace in [`pixi.toml`](pixi.toml) is still named `mojo-align` and records version `0.1.0`. This tree was previously published as `mojo-align`. The GitHub repository is [Goliath-Research/GoliathAlign](https://github.com/Goliath-Research/GoliathAlign).

License: MIT ([`LICENSE`](LICENSE)). `methylgrapher/` is a methylGrapher derivative; see [`methylgrapher/LICENSE`](methylgrapher/LICENSE) and [`methylgrapher/NOTICE`](methylgrapher/NOTICE).

Longer notes live under [`docs/`](docs/index.md) and on the published site at <https://goliath-research.github.io/GoliathAlign/>. Pull requests build that MkDocs Material site in the CI docs job and do not deploy. Pushes to `main` publish it with GitHub Pages.

## Scope and ecosystem positioning

The Mojo bioinformatics ecosystem includes strong low-level kernels and building blocks — such as `karan` (CPU/GPU pairwise alignment, affine gaps, A*PA2 edit distance, and chaining work), `ish` (Bio-Rad SIMD/GPU score-threshold CLI filter, *Bioinformatics Advances*), `AffineGaps` (GPU Needleman–Wunsch / Smith–Waterman / Levenshtein DP with traceback), `sporos` (minimizers, syncmers, and seed indexes), and `BlazeSeq` (FASTQ parsing to GPU).

`GoliathAlign` occupies a different layer: it is an **end-to-end production read mapper and methylome toolkit**, not a standalone alignment kernel library. It provides:

- Reference-scale FM-index directional bisulfite alignment (`C→T` / `G→A`) in `MojoFq2bamMeth`
- Paired-end mate rescue, calibrated `MAPQ`, true `I`/`D` CIGAR operations, and unconverted `NM` tags
- GPU coordinate sorting, mate-consistent duplicate marking, WGBS-gated pairing/rescue (`-library_protocol wgbs`), pure-Mojo parallel `libdeflate` BGZF BAM emission (`zlib` fallback), and GIL-free Mojo k-way BAM merging (`0` errors under `GATK 4.6.1.0 STRICT` across A100 `f9c7c46` and `GATK 4.7.0.0 STRICT` across AMD `gfx1150`; `2026-12-29` A100 `dd9e7aa` prebuilt AOT container ran simulated GRCh38 WGBS in `15.5 s` vs. Clara `158.8 s`, CpG β RMSE `0.0782` matching Clara `0.0773`, `MAPQ 60` error `0.267%` vs. Clara `1.629%`, indel op `92.65%`, adapter clip `91.17%`, `100%` exact `NM`, canary `SRR28293403` in `93.4 s`, and full `53.3M` `parabricks_sample` `map_wall_s=346.0 s` / `sort_markdup_s=9.94 s` / `gather_bgzf_s=20.69 s` with cross-chr mates `78,698 / 55,364`)
- Pangenome graph mapping and methylation calling (`MojoGiraffe` / `Align` / `MethylCall`)
- Nanopore long-read alignment and bacterial RM-motif profiling (`MojoLongReadAlign` / `MojoMotifProfile`)
- Cross-vendor validation across CPU, NVIDIA CUDA (`sm_80`), and AMD ROCm/HIP (`gfx1150`) under MIT licensing

## Install

Pixi solves the Mojo / MAX toolchain, Python, pytest, and Pyrefly for `linux-64`, `linux-aarch64`, and `osx-arm64`:

```bash
curl -fsSL https://pixi.sh/install.sh | bash   # once, if pixi is not on PATH
pixi install
./bin/goliath-align help
```

`samtools` is required for `MojoFq2bamMeth` (it is not a pixi dependency). `bwa` is required only when `METHYLGRAPHER_LINEAR_MAPPER=bwa` or when the Mojo mapper fails and falls back. `vg` is required for `PrepareGenome` and for the `cpu_vg` graph aligner.

From a checkout, `./bin/goliath-align` is the canonical top-level CLI (`./bin/methylGrapher` forwards to it for compatibility). Set `METHYLGRAPHER_ENGINE=mojo` to compile and run `cli/main.mojo` instead. Both entry points accept `MojoFq2bamMeth` and call `engine.fq2bam_meth`.

```bash
METHYLGRAPHER_ENGINE=mojo ./bin/goliath-align help
pixi run typecheck
pixi run python -m pytest
```

The published host runtime is separate from a pixi checkout. See [Release 0.1.0-jammy](docs/release.md).

## Platforms and devices

| Host | How |
|------|-----|
| Linux x86-64 | pixi platform `linux-64` |
| Linux ARM64 | pixi platform `linux-aarch64` |
| macOS Apple Silicon | pixi platform `osx-arm64` |

Host architecture is independent of the compute device. `-device` and `METHYLGRAPHER_ALIGN_DEVICE` accept `auto`, `cpu`, `nvidia`, `amd`, `apple`, and MAX hardware plugin API names (`opencl`, `qualcomm`, `tpu`, `trainium`, `broadcom`, or `plugin:<api>`). GoliathAlign is ready and validated on CPU, NVIDIA, and AMD hardware, passes through Modular's `DeviceContext` plugin interface, and awaits hardware availability for testing on Apple Silicon, AWS Trainium, Google TPU, and Broadcom plugins.

| Device | Kernel label | `DeviceContext` API |
|--------|--------------|---------------------|
| `nvidia` | `nvidia:sm_90` (or `-target_accelerator`) | `cuda` |
| `amd` | `amdgpu:gfx942`, or `amdgpu:` plus `METHYLGRAPHER_AMDGPU_ARCH` | `hip` |
| `apple` | `apple-m` | `metal` |
| `<plugin>` / `plugin:<api>` | `<api>` (or `-target_accelerator`) | `<api>` |
| `cpu` | host | `cpu` |
| `auto` | NVIDIA, AMD, Apple, installed MAX plugins, then CPU | probed in that order |

`auto` tries `DeviceContext` across built-in (`cuda`, `hip`, `metal`) and MAX plugin APIs (`qualcomm`, `opencl`, `trainium`, `tpu`, `broadcom`), then falls back to `nvidia-smi`, `rocm-smi`, and `rocminfo`. A checkout compile with `METHYLGRAPHER_ENGINE=mojo` passes `--target-accelerator`, checking explicit `-target_accelerator` CLI flags first, then `METHYLGRAPHER_TARGET_ACCELERATOR`, then host autodetection (`apple-m` on Darwin arm64, `nvidia-smi` compute capability, `rocminfo` `gfx*` ISA, or `nvidia:sm_90`), and caches an AOT binary automatically when a C linker (`cc`/`gcc`/`clang`) is present.

Names this tree reads first are `GOLIATH_ALIGN_*` and the directory `/opt/goliath-align`. `MOJO_ALIGN_*`, `METHYLGRAPHER_MOJO_*`, `/opt/mojo-align`, and `/opt/methylgrapher-mojo` still resolve, and the process prints a deprecation warning.

## Packages

| Path | Role |
|------|------|
| `gpu-common/` | Device selection, MAX plugin dispatch, seed kernels, HBM preflight |
| `fq2bam-meth/` | Linear WGBS mapper (`MojoFq2bamMeth`), SIMD FASTQ, parallel BGZF BAM |
| `giraffe/` | Graph mapper (`MojoGiraffe`, GBZ stream map) |
| `longread/` | Nanopore long-read aligner (`MojoLongReadAlign`) & RM motif profiler (`MojoMotifProfile`) |
| `methylgrapher/` | `methylGrapher` CLI, `Align`, methylation calling |
| `numeric/` | DeviceContext centroid-stream kernels |

Mojo include paths, also set by `bin/goliath-align` (`bin/methylGrapher` shim):

```text
-I gpu-common/src -I fq2bam-meth/src -I giraffe/src -I longread/src -I methylgrapher/src -I numeric/src
```

## Linear alignment

`MojoFq2bamMeth` is the linear whole-genome bisulfite aligner. It is the same method class as bwa-meth and Clara Parabricks `fq2bam_meth`: convert read 1 C→T and read 2 G→A, map against a C→T reference (preferring a bwa-meth dual-strand FASTA, `${REF}.bwameth.c2t`), and emit a coordinate-sorted, duplicate-marked BAM.

```bash
./bin/goliath-align MojoFq2bamMeth \
  -fq1 R1.fastq.gz -fq2 R2.fastq.gz -ref GRCh38.fa \
  -out_bam sample.bam -out_qc_dir sample_qc -sample_id SAMPLE \
  -device auto -t 16 -k 15
```

The mapper writes:

| Output | Contents |
|--------|----------|
| `-out_bam` | BAM. The default `fm` engine writes coordinate-sorted, duplicate-marked BGZF directly in Mojo (`linear_bgzf.mojo`, `libdeflate` with automatic `zlib` fallback; tiled runs merge via GIL-free `linear_bam_merge.mojo`; switchable via `-bam_writer mojo|python`) and then runs `samtools index` (`.bai`). `parity`, `speed`, and `bwa` run `samtools fixmate`, `sort`, and `markdup` first. |
| `-out_bam` parent `/ <sample_id>.json` | Parabricks-shaped metrics (`engine` is `mojo_fq2bam_meth`) |
| `-out_qc_dir/alignment_summary.json` | `flagstat`, `samtools stats`, and the mapper name |
| `-out_qc_dir/<sample_id>.json` | Copy of the metrics JSON |
| `-work_dir/mojo_fq2bam_meth.log` | Command log. Without `-work_dir`, the log is under a temporary `mojo_fq2bam_*` directory |

`METHYLGRAPHER_LINEAR_ENGINE` selects the Mojo mapper: `fm` (default; BWA `.bwt` / `.sa` / `.pac` on the converted reference), `parity` (frozen k-mer pack), or `speed` (k-mer consensus). `METHYLGRAPHER_LINEAR_MAPPER=bwa` forces BWA-MEM on CPU. If the Mojo mapper fails, the orchestrator falls back to BWA-MEM unless `METHYLGRAPHER_GPU_REQUIRE` is `1`, `true`, `yes`, or `on`.

Set `-library_protocol wgbs` (or `METHYLGRAPHER_LIBRARY_PROTOCOL=wgbs`) to enable WGBS bisulfite-specific paired-end rescue while leaving EM-seq/enzymatic methylation protocols untouched. Set `METHYLGRAPHER_WRITE_METH_TAGS=1` to add `XM:Z` and `XG:Z` tags after alignment. Details: [`fq2bam-meth/docs/LINEAR_FQ2BAM_SPEC.md`](fq2bam-meth/docs/LINEAR_FQ2BAM_SPEC.md), [`fq2bam-meth/docs/LINEAR_ENGINES.md`](fq2bam-meth/docs/LINEAR_ENGINES.md).

A paired-end fixture lives at `fq2bam-meth/tests/data/fq2bam_fixture/`. Concordance against a Clara `fq2bam_meth` BAM is `fq2bam-meth/scripts/parity_linear_parabricks_vs_mojo.sh` (default gates: mapped-rate absolute delta ≤ 0.02, primary-contig idxstats Spearman ≥ 0.95).

## Graph alignment and methylation calls

`Align` converts the FASTQ pair, maps it to the C→T and G→A indexes under `-index_prefix`, and writes `alignment.gaf` in `-work_dir`. `-align_engine` (or `METHYLGRAPHER_ALIGN_ENGINE`) is `cpu_vg` (default; `vg giraffe` GAF with named coordinates), `mojo_giraffe`, or `gpu_giraffe`.

`MojoGiraffe` maps one graph (GFA, or a GBZ quartet `-gbz` / `-dist` / `-min` / `-zipcodes`) straight to `-out_gaf`. Optional `-out_sam` plus `-segment_offsets` writes a linear SAM file.

`MethylCall` reads `alignment.gaf` and writes `graph.methyl`. `MergeCpG` writes `graph.cpg.tsv`. `ConversionRate` prints a conversion-rate estimate. `PrepareGenome` builds the converted GFA pair, the CpG table, and the `vg giraffe` indexes those commands expect.

`METHYLGRAPHER_MCALL_ENGINE=python` forces the Mojo CLI to run `Align`, `MethylCall`, `MergeCpG`, and `ConversionRate` through the Python engine.

Command reference: [`docs/cli.md`](docs/cli.md). Graph contract: [`giraffe/docs/GIRAFFE_SPEC.md`](giraffe/docs/GIRAFFE_SPEC.md).

## Flat tree and host runtime

`scripts/stage_flat_image_tree.sh [DEST]` copies the packages into one tree (`engine/`, `src/`, `scripts/`, `tests/`, `bin/methylGrapher`). `DEST` defaults to `./_flat_image`.

`scripts/package_host_runtime.sh` builds `goliath-align-host-linux-amd64-resolute.tar.gz` and `goliath-align-host-linux-arm64-resolute.tar.gz` inside `ubuntu:26.04` (release `v2026.12.29`). Its `bin/methylGrapher` runs the bundled `mojo` on `src/main.mojo`. Set `METHYLGRAPHER_MCALL_ENGINE=python` to run `python -m engine.cli` instead. Production worker containers ship prebuilt AOT Mojo binaries inside `ghcr.io/goliath-research/goliath-worker:latest` with zero `pixi` or compiler at runtime.

Helper scripts under `fq2bam-meth/scripts/` such as `run_toy_fq2bam_meth.sh` treat the parent of `scripts/` as the root, which matches that flat tree (`bin/methylGrapher` beside `scripts/`). From this checkout, call `./bin/methylGrapher` with paths under `fq2bam-meth/tests/data/fq2bam_fixture/`. `fq2bam-meth/scripts/parity_linear_parabricks_vs_mojo.sh` walks two directories up and runs from this checkout.

## CI and type checking

GitHub Actions (`.github/workflows/ci.yml`) installs pixi, runs `methylGrapher help`, Pyrefly, a pytest subset, and the flat-tree stage. It also validates [`.goliath/product.json`](.goliath/product.json) and builds the MkDocs site. The docs job does not upload the site.

Python helpers are checked with [Pyrefly](https://pyrefly.org) using [`pyrefly.toml`](pyrefly.toml) and the Python 3.14 interpreter locked by pixi. Mojo sources are outside the check. `methylgrapher/python_reference/` is frozen upstream and is excluded.

```bash
pixi run typecheck
```

History of the Python-to-Mojo port and the repository rename is in [`MIGRATION_LOG.md`](MIGRATION_LOG.md).
