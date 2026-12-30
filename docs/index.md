# GoliathAlign

GoliathAlign is a standalone Mojo 1.4 / MAX 27.1 toolkit for bisulfite, pangenome graph, and Nanopore long-read methylome alignment. It runs on Linux x86-64, Linux ARM64, and macOS Apple Silicon across CPU, NVIDIA CUDA, AMD HIP, Apple Metal, and MAX hardware plugins through Mojo `DeviceContext`.

The linear command, `MojoFq2bamMeth`, maps a paired FASTQ against a C→T reference the way [bwa-meth](https://github.com/brentp/bwa-meth) and NVIDIA Clara Parabricks `fq2bam_meth` do, using SIMD FASTQ conversion and `bgzf=libdeflate` default parallel BGZF BAM writing (with pure-Mojo `linear_bgzf.mojo` fallback) plus a QC JSON report. `Align` and `MojoGiraffe` map reads onto C→T and G→A genome graphs and write GAF; `MethylCall` turns that GAF into per-cytosine methylation counts; `MojoLongReadAlign` and `MojoMotifProfile` handle Nanopore long-read alignment and bacterial RM motif discovery.

Install a checkout with pixi, run inside the unified Ubuntu 26.04 multi-arch container (`goliath-worker`), or unpack the historical Ubuntu 22.04 host runtime from release `0.1.0-jammy`. The canonical command is `goliath-align` (`methylGrapher` is preserved as a compatibility shim).

| Topic | Page |
|-------|------|
| Pixi install and external tools | [Install](install.md) |
| Hosts, devices, and aligner engines | [Platforms and engines](platforms.md) |
| Linear BAM aligner | [Linear alignment](linear.md) |
| Graph GAF aligner and methylation calls | [Graph alignment](graph.md) |
| Benchmarks and hardware parity | [Benchmarks and parity](benchmarks.md) |
| Every command, with inputs and outputs | [Command line](cli.md) |
| `v0.1.0-jammy` tarball | [Release 0.1.0-jammy](release.md) |

Package notes that sit next to the code:

| Path | Subject |
|------|---------|
| `fq2bam-meth/docs/LINEAR_FQ2BAM_SPEC.md` | Linear pipeline, devices, environment variables |
| `fq2bam-meth/docs/LINEAR_ENGINES.md` | `fm`, `parity`, and `speed` |
| `fq2bam-meth/docs/LINEAR_PARITY.md` | Clara `fq2bam_meth` concordance harness |
| `fq2bam-meth/docs/PARITY_REPORT_NVIDIA_A100_2026_12.md` | NVIDIA A100-SXM4-80GB parity evaluation (`dd9e7aa`) |
| `fq2bam-meth/docs/PARITY_REPORT_AMD_GFX1150_2026_12.md` | AMD Radeon 890M (`gfx1150`) parity evaluation |
| `fq2bam-meth/docs/BENCHMARK_FQ2BAM_METH.md` | Linear wall-clock notes |
| `giraffe/docs/GIRAFFE_SPEC.md` | GBZ / GFA GAF contract |
| `giraffe/docs/BENCHMARK_GIRAFFE.md` | Giraffe timing notes |
| `giraffe/docs/ROCM_GIRAFFE_GATES.md` | AMD device target |
| `giraffe/docs/PHASE0_GH200_ALIGN.md` | Why Parabricks `giraffe` is BAM-only |
| `methylgrapher/docs/BENCHMARK_MCALL.md` | MethylCall subset timing |
| `numeric/README.md` | Centroid-stream kernels |

This site is published at <https://goliath-research.github.io/GoliathAlign/>. From a checkout, `mkdocs build` writes `site/`. Pull requests run that build in the CI docs job and do not deploy. Pushes to `main` publish with GitHub Pages.
