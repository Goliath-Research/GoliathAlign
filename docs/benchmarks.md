# Benchmarks and parity

This page summarizes verified hardware parity evaluations for `GoliathAlign` (`MojoFq2bamMeth`, Mojo 1.4 / MAX 27.1). Full raw tables, commands, and artifact paths live in the repository under `fq2bam-meth/docs/`.

## NVIDIA A100-SXM4-80GB (`dd9e7aa`)

Evaluated inside the unified `ubuntu:26.04` multi-arch `goliath-worker` image (`nvidia-sm_80`, `bgzf=libdeflate` default) against NVIDIA Clara Parabricks `fq2bam_meth` using local scratch storage only.

| Benchmark | Metric | GoliathAlign (`dd9e7aa`) | Clara Parabricks |
|-----------|--------|-------------------------:|-----------------:|
| **Simulated GRCh38 WGBS** (`100k` pairs, `wgbs_mode=1`) | Wall time | **15.5 s** | 158.8 s |
| | `goliath-extractor` CpG β RMSE (`n=9,118`) | **0.0782** (`r=0.9763`, `ρ=0.9775`) | 0.0773 |
| | `MAPQ 60` error rate | **0.267%** (6.1× better) | 1.629% |
| | Indel op accuracy | **92.65%** | 93.47% |
| | Adapter clipping accuracy | **91.17%** | 75.39% |
| | ≤5 bp recall / precision | **93.14% / 98.00%** | — |
| | `NM` exact rate | **100.00%** | — |
| | GATK 4.6.1.0 `STRICT` errors | **0** | — |
| **Canary Real WGBS** (`SRR28293403`, `4M` reads) | Wall time | **93.4 s** | — |
| | Mapped / proper pair | **98.20% / 95.30%** | — |
| | `NM` exact rate | **100.00%** | — |
| **Full `parabricks_sample`** (`53.3M` reads, `wgbs_mode=0`) | Map wall time (`gpu_kernel_s`) | **346.0 s** (`248.9 s`) | 152.2–255.1 s |
| | Sort+markdup / gather BGZF (`libdeflate`) | **9.94 s / 20.69 s** | — |
| | Mapped / proper pair | **99.51% / 98.88%** | — |
| | Cross-chr pairs (R1 / R2) | **78,698 / 55,364** | 27,338 / 19,404 |

## AMD Radeon 890M (`gfx1150`)

Verified directly on AMD ROCm/HIP (`gfx1150`) for both linear WGBS and Nanopore long-read bacterial methylome engines (`MojoLongReadAlign`, `MojoMotifProfile` — byte-identical output with CPU).

## Full reports in repository

- [PARITY_REPORT_NVIDIA_A100_2026_12.md](https://github.com/Goliath-Research/GoliathAlign/blob/main/fq2bam-meth/docs/PARITY_REPORT_NVIDIA_A100_2026_12.md)
- [PARITY_REPORT_AMD_GFX1150_2026_12.md](https://github.com/Goliath-Research/GoliathAlign/blob/main/fq2bam-meth/docs/PARITY_REPORT_AMD_GFX1150_2026_12.md)
- [LINEAR_PARITY.md](https://github.com/Goliath-Research/GoliathAlign/blob/main/fq2bam-meth/docs/LINEAR_PARITY.md)
