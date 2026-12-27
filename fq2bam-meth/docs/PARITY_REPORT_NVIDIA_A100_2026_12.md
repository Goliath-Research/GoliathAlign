# GoliathAlign Linear Parity Report (NVIDIA A100 80 GB, December 2026)

**Status: GATK4 STRICT 0-error validation achieved; accuracy & cross-chromosome mate parity in active iteration.** The December 26 duplicate-marking UAF (`20,281,522` duplicates on `7ba3e707`) is **resolved** (`b829d92`+), gapped `I`/`D` CIGARs and unconverted `.pac` + `.amb` `NM` tags are implemented (`768a527`, `f34e947`), and **`f34e947` passed GATK 4.7.0.0 `ValidateSamFile --VALIDATION_STRINGENCY STRICT` with 0 errors across all 3 BAMs** (including the full 53.3M-read `parabricks_sample`). Commit **`f9c7c46`** (HEAD) fixes the `adbaa3b` compile error and addresses `f34e947`'s `eval_cap` starvation / cross-chromosome mate regression; an A100 re-run on `f9c7c46` has **not yet been executed**.

**Dates:** 2026-12-26 to 2026-12-27 (UTC)  
**Hardware:** RunPod Secure Cloud, NVIDIA A100-SXM4-80GB  
**Image:** `nvcr.io/nvidia/clara/clara-parabricks:4.7.0-1`  
**Reference:** GRCh38 `ensembl-116` primary assembly, bwa-meth dual-strand C→T index  
**Benchmarks:**
1. Full NVIDIA `parabricks_sample` (`53,317,838` reads / `26,658,919` paired-end pairs) — speed, sorting, markdup, and structural sanity check (non-bisulfite WGS).
2. Simulated GRCh38 WGBS truth benchmark (`benchmark_wgbs_truth.py`) — known placement, CIGAR indels, adapter clipping, `NM`, and CpG methylation truth.
3. Real WGBS subset (`GSE261315` / `SRR28293403`, `4,000,000` reads) — mapping, proper pairing, and GoliathExtractor concordance.

Companion AMD report: [`PARITY_REPORT_AMD_GFX1150_2026_12.md`](PARITY_REPORT_AMD_GFX1150_2026_12.md).

HIPAA note: the pipeline is built with HIPAA-aligned safeguards. Only text, JSON, CSV, and log artifacts were copied off the diagnostic pods. No BAM, BAI, SAM, or FASTQ left those pods.

---

## Executive Summary & Commit Progression

| Commit | Change Summary | Full 53.3M `parabricks_sample` Duplicates | `sort_markdup_s` | `map_wall_s` | Cross-Chr Mates | GATK 4.7.0.0 STRICT Errors |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `7ba3e707` (PR #24, Dec 26) | GPU sort restored; ASAP-destruction UAF still active | `20,281,522` | `7.22 s` | `472.52 s` | `320,174` | not re-run |
| `c229d92` / `c229005` (Dec 27) | Over-marking regression (`markdup_keys_canonical=26,276,329`) | `29,255,938` | `361 s` | `823 s` | — | — |
| `f79873b` (PR #29) | Restored valid sorted baseline | `10,997,554` | `418.23 s` | `880.16 s` | — | — |
| **`b829d92`** (Dec 27) | **Fixed Mojo ASAP-destruction UAF in GPU markdup** | **`11,246,880`** (`mate_key_mismatch=0`) | **`8.46 s`** | `414.34 s` | `55,420` | — |
| **`768a527`** (Dec 27) | Score-based hit/rescue ranking, gapped `I`/`D` CIGARs, unconverted `.pac` `NM` (stride 8) | `11,275,362` | — | **`105.10 s`** | `55,670` | `6` off-ref CIGAR + `208` invalid `NM` |
| **`f34e947`** (Dec 27) | `.amb` N-hole handling, contig-end clamping, backward BWT seeding, overlapping FR proper pairs (stride 3) | `11,311,191` (`mate_key_mismatch=0`) | **`9.01 s`** | `194.29 s` (wrapper `697.07 s` incl. index/QC) | `128,452` | **`0` across all 3 BAMs** |
| `adbaa3b` (Dec 27) | Refactor introduced indentation bug in `linear_gpu_fm.mojo` | failed to compile (`15.8 s`) | — | — | — | — |
| **`f9c7c46`** (HEAD, Dec 27) | Fixed `adbaa3b` syntax error, `e=17` `eval_cap` starvation / `best_unique` lock-out, deferred repeats, head/tail indel trigger | **pending A100 re-run** | pending | pending | pending | local AOT builds pass (`sm_80`, `sm_90`, `gfx1150`) |

Clara Parabricks `4.7.0-1` baseline on the full `parabricks_sample`:
- Mapped: `53,058,604` / `53,317,838` (`99.68%`)
- Duplicates: `11,250,496` QC-passed (`11,260,291` incl. QC-failed)
- Cross-chromosome mates: `27,338` (`18,744 + 8,594`)
- MAPQ 60 (primary non-dup): `49,602,159`
- Wall clock: `152 s` (initial run) / `265.57 s` (Dec 27 rerun)

*(Note: `map_wall_s` measures the alignment stage only and should not be compared directly to Clara's end-to-end wall clock without matching stages; the `697.07 s` wrapper clock on `f34e947` also included a `120.72 s` index upload, indexing, and QC.)*

---

## Full `parabricks_sample` Details (`b829d92` → `f34e947`)

- **Duplicate marking resolved:** `b829d92` eliminated the strand-split UAF bug (`20,281,522` → `11,246,880`, within `3,616` of Clara's `11,250,496`, `mate_key_mismatch=0`, coordinate-sorted BAM, `samtools index` + `quickcheck` pass). Singleton duplicates (`217,478` on `b829d92`, `180,081` on `f34e947`) remain above Clara's `113,451`.
- **Mapped rate:** `99.25%` (`768a527`, stride 8) → `99.43%` (`f34e947`, stride 3) vs. Clara `99.68%`.
- **GATK 4.7.0.0 STRICT validation:**
  - Dec 19 AMD `gfx1150` baseline had `3,880,994` `INVALID_TAG_NM` errors.
  - `768a527` reduced that to `6` off-reference CIGAR reads + `208` invalid `NM` tags.
  - **`f34e947` achieved `0` errors on all 3 BAMs** (full 53.3M `parabricks_sample`, focused-window simulated WGBS, and real `SRR28293403`).
- **Remaining gap addressed in `f9c7c46`:** On `f34e947` (stride 3), `MAPQ 60` fell from `37,667,685` (`768a527`) to `8,415,266`, and cross-chromosome mates rose from `55,670` to `128,452` (vs. Clara `27,338`). `f9c7c46` addresses the `eval_cap` starvation and `best_unique` lock-out behind that regression and awaits A100 verification.

---

## Simulated WGBS Truth Benchmark (`benchmark_wgbs_truth.py`)

### Whole-genome 100,000 simulated pairs (`768a527`, stride 8; no extractor bedGraph)

| Metric | Mojo `768a527` | Clara `4.7.0-1` |
| --- | ---: | ---: |
| Mapped | `99.20%` | `100.00%` |
| Recall within 5 bp | `95.88%` | `97.35%` |
| Indel CIGAR recovery | `86.67%` | `96.90%` |
| Adapter clipping recovery | `62.77%` | `91.70%` |
| `NM` tag exact match | exact | almost never exact |
| GATK 4.7.0.0 STRICT errors | **`0`** | — |

### Focused-window 100,000 simulated pairs (`f34e947`, stride 3; 20 × 50 kb windows + short fragments)

*(Different read set from `768a527`; do not compare the two simulated runs directly.)*

| Metric | Mojo `f34e947` | Clara `4.7.0-1` |
| --- | ---: | ---: |
| GoliathExtractor CpG β RMSE | `0.0891` | `0.0773` |
| Recall within 5 bp | `91.47%` | `92.00%` |
| Indel CIGAR recovery | `80.04%` | `93.47%` |
| Wrong-chromosome placements | `2.06%` | `0.23%` |
| Adapter clipping recovery | **`89.07%`** | `75.39%` |
| GATK 4.7.0.0 STRICT errors | **`0`** | — |

Most chromosomes were close on CpG β RMSE; the gap was concentrated on the `chr13` window (Mojo ~`0.20` vs. Clara ~`0.09`). Mojo outperformed Clara on adapter clipping (`89.07%` vs. `75.39%`) and short-fragment placement.

---

## Real WGBS Subset (`GSE261315` / `SRR28293403`, `4,000,000` reads)

| Metric | Mojo `768a527` (stride 8) | Mojo `f34e947` (stride 3) | Clara `4.7.0-1` |
| --- | ---: | ---: | ---: |
| Mapped | `94.43%` | **`96.24%`** | `99.96%` (QC-passed) |
| Properly paired | `71.16%` | **`93.56%`** | `99.34%` |
| Cross-chromosome mates | `67,970` | `66,552` | `21,388` |
| GATK 4.7.0.0 STRICT errors | — | **`0`** | — |

On `f34e947`, GoliathExtractor concordance (not methylation truth) at coverage ≥ 10 shared `20` CpG sites with β RMSE `0.0584`.

---

## Open Work

1. Run the three A100 benchmarks (`parabricks_sample`, focused-window simulated WGBS with GoliathExtractor bedGraphs, and `SRR28293403`) on **`f9c7c46`** (already verified locally with AOT builds on `sm_80`, `sm_90`, and `amdgpu:gfx1150`) to confirm cross-chromosome mate and `MAPQ 60` recovery and keep `0` GATK4 strict errors.
2. Close remaining wrong-chromosome placement (`2.06%` vs. `0.23%`), indel CIGAR recovery (`80.04%` vs. `93.47%`), and `chr13` CpG β RMSE gap against truth.
3. Align end-to-end wall-clock timing comparisons (same clock boundaries) between Mojo and Clara `pbrun fq2bam_meth`.
