# GoliathAlign Linear Parity Report (NVIDIA A100 80 GB, December 2026)

**Status: Prebuilt AOT `249c2ff` validated cleanly on NVIDIA A100 with zero host compilation (`x86-64-v3`, `nvidia-sm_80` on non-AVX-512 AMD EPYC 7763) — `94.0 s` vs. Clara `158.8 s` on simulated GRCh38 WGBS, `516.5 s` full `parabricks_sample` (down from `649.4 s`), and `-24.3%` / `-15.1%` / `-32.4%` cross-chromosome mates across the three benchmarks. `f9c7c46` / `249c2ff` lead Clara `4.7.0-1` on simulated WGBS recall, precision, clipping, `MAPQ 60` error rate, and exact `NM`. Top-K (`K=8`) joint PE pairing, GPU banded Gotoh SW (`5e56bb0`), WGBS-gated `-library_protocol wgbs` rescue, Mojo `libdeflate` parallel BGZF, and GIL-free Mojo k-way BAM merge are now implemented and verified locally on AMD `gfx1150` (see [`PARITY_REPORT_AMD_GFX1150_2026_12.md`](PARITY_REPORT_AMD_GFX1150_2026_12.md)); NVIDIA A100 wall-clock confirmation awaits real `goliath-gateway` + Neon execution.** Measured numbers only — no overall superiority or full-sample end-to-end speedup claim.

**Dates:** 2026-12-26 to 2026-12-28 (UTC)  
**Hardware:** RunPod Secure Cloud, NVIDIA A100-SXM4-80GB (`bizqpnkm72nv99`, `goliath-adbaa3b-a100`, `goliath-fecf854-a100` / `21ad40dr518akr` AMD EPYC 7763 with zero AVX-512 flags)  
**Images:** `nvcr.io/nvidia/clara/clara-parabricks:4.7.0-1` (baseline); public `ghcr.io/goliath-research/goliath-worker:latest` (`sha256:90d97717…`, `GoliathAlign` `249c2ff`, `x86-64-v3`, `nvidia-sm_80` selected, `nvidia-sm_89` present)  
**Toolchain:** Mojo `1.4.0.dev2026122109`, GATK `4.6.1.0`  
**Reference:** GRCh38 `ensembl-116` primary assembly, bwa-meth dual-strand C→T index  
**Benchmarks:**
1. Full NVIDIA `parabricks_sample` (`53,317,838` reads / `26,658,919` paired-end pairs) — speed, sorting, markdup, and structural sanity check (non-bisulfite WGS).
2. Focused-window simulated GRCh38 WGBS truth benchmark (`benchmark_wgbs_truth.py`, `100,000` pairs, `20 × 50 kb` windows) — known placement, CIGAR indels, adapter clipping, `NM`, and CpG methylation truth.
3. Real WGBS subset (`GSE261315` / `SRR28293403`, `4,000,000` reads) — mapping, proper pairing, and GoliathExtractor concordance.

Companion AMD report: [`PARITY_REPORT_AMD_GFX1150_2026_12.md`](PARITY_REPORT_AMD_GFX1150_2026_12.md).

HIPAA note: only logs, timing, text summaries, merged extractor bedGraphs, and `cpg_truth.tsv` were copied off the diagnostic pods. No BAM, BAI, SAM, or FASTQ left those pods.

---

## GATK `4.6.1.0` ValidateSamFile (STRICT, SUMMARY)

| Benchmark | `f34e947` Mojo (stride 3) | `f9c7c46` Mojo (stride 8) | Clara `4.7.0-1` |
| --- | --- | --- | --- |
| Step 1 `parabricks_sample` | `rc=0`: No errors found | **`rc=0`: No errors found** | `rc=4` (tool 3): 1 `INVALID_PLATFORM_VALUE`, `3,463,682` `INVALID_TAG_NM` |
| Step 2 simulated GRCh38 WGBS | `rc=0`: No errors found | **`rc=0`: No errors found** | `rc=4` (tool 3): 1 `INVALID_PLATFORM_VALUE`, `190,086` `INVALID_TAG_NM` |
| Step 3 real `SRR28293403` | `rc=0`: No errors found | **`rc=0`: No errors found** | `rc=4` (tool 3): 1 `INVALID_PLATFORM_VALUE`, `4,013,749` `INVALID_TAG_NM` |

---

## Step 1: Full `parabricks_sample` (`53,317,838` reads)

### Commit Progression

| Commit | Change Summary | Duplicates | `sort_markdup_s` | `map_wall_s` | Cross-Chr Mates | `MAPQ 60` (primary) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `7ba3e707` (PR #24, Dec 26) | GPU sort restored; ASAP-destruction UAF active | `20,281,522` | `7.22 s` | `472.52 s` | `320,174` | `42,702,389` |
| `c229005` (Dec 27) | Over-marking regression | `29,255,938` | `361 s` | `823 s` | — | — |
| `f79873b` (PR #29) | Valid sorted baseline | `10,997,554` | `418.23 s` | `880.16 s` | — | — |
| `b829d92` (Dec 27) | Fixed Mojo ASAP-destruction UAF in GPU markdup | `11,246,880` | `8.46 s` | `414.34 s` | `55,420` | `51,356,546` |
| `768a527` (stride 8) | Score ranking, gapped `I`/`D`, unconverted `.pac` `NM` | `11,275,362` | `11.72 s` | `105.10 s` | `55,670` | `37,667,685` |
| `f34e947` (stride 3) | `.amb` N-holes, contig clamp, backward BWT, FR overlap | `11,311,191` | `9.01 s` | `194.29 s` | `128,452` | `8,415,266` |
| `adbaa3b` (Dec 27) | Refactor indentation bug in `linear_gpu_fm.mojo` | compile fail | — | — | — | — |
| **`f9c7c46`** (stride 8) | Fixed syntax, split seed budgets, `best_unique`, head/tail indel | `11,311,823` | **`9.28 s`** | `180.49 s` | `130,410` | **`49,725,084`** |

### `f9c7c46` Full-Sample Timing & Parity Details
- Wrapper (`--skip-clara`, `rc=0`): `mojo_wall_s=649.382 s` (includes startup/compile, FM upload `109.430 s`, indexing, and QC; `f34e947`: `697.074 s`, `768a527`: `572.070 s`).
- Aligner breakdown (`stride=8`): `upload_wall_s=109.430 s`, `map_wall_s=180.494 s` (`gpu_kernel_s=26.079 s`, `emit_s=133.217 s`), `sort_markdup_s=9.283 s`, `gather_bgzf_s=21.957 s`, `fastq_s=33.487 s`.
- Clara rerun (`rc=0`): `clara_wall_s=255.094 s` (`f34e947` run: `265.571 s`). Wrapper wall time is not directly comparable to Clara end-to-end.
- `compare_linear_align_parity.py`: `rc=1`, `pass=false` (`mapped_rate=true`, `idxstats_spearman=true (0.99923)`, `duplicate_rate=true`, `cross_chr_mates=false`).

| Metric | `768a527` (stride 8) | `f34e947` (stride 3) | `f9c7c46` (stride 8) | Clara `4.7.0-1` (rerun) |
| --- | ---: | ---: | ---: | ---: |
| Mapped | `52,920,532` (`99.25%`) | `53,013,706` (`99.43%`) | **`53,066,641` (`99.53%`)** | `53,058,604` QC-pass (`99.68%`) |
| Abs Δ mapped rate vs Clara | `0.004301` | `0.002553` | **`0.001560`** | — |
| Properly paired | `52,526,122` (`98.52%`) | `52,585,702` (`98.63%`) | **`52,674,934` (`98.79%`)** | `52,878,216` (`99.36%`) |
| Duplicates (`-f 1024`) | `11,275,362` (`21.15%`) | `11,311,191` (`21.21%`) | `11,311,823` (`21.22%`) | `11,260,291` (`21.14%` QC-pass) |
| `pair_dups` / `singleton_dups` | `11,087,898` / `187,464` | `11,131,110` / `180,081` | `11,148,976` / `162,847` | — |
| `mate_key_mismatch` | `0` | `0` | `0` | — |
| Cross-chr mates (total / `MAPQ >= 5`) | `55,670` / `47,994` | `128,452` / `64,912` | `130,410` / `98,906` | `27,338` / `19,404` |
| `MAPQ` primary (`0` / `1–19` / `20–59` / `60`) | `1.27M` / `0.78M` / `13.60M` / `37.67M` | `1.34M` / `0.82M` / `42.75M` / `8.42M` | `1.19M` / `0.86M` / `1.54M` / **`49.73M`** | `MAPQ 60`: `49.60M` |
| Sort order / quickcheck | `0` dec, `0` rev | `0` dec, `0` rev, `rc=0` | `0` dec, `0` rev, `rc=0` | `rc=0` |

Mate consistency on `f9c7c46`: `mates_flagged_0=20,921,584`, `mates_flagged_1=162,847`, `mates_flagged_2=5,574,488`.

---

## Step 2: Focused-Window Simulated GRCh38 WGBS Truth Benchmark

Same read set as `f34e947`: `simulate --n-pairs 100000 --read-len 150 --seed 42`, `20 × 50 kb` windows (`cpg_truth.tsv` md5 `acddfdd9e0bc0b97d0aff8219c4b2a2b`).  
Timing: Mojo `wall_s=201.808 s` (`upload=188.903 s`, `map=1.604 s`, `gpu_kernel=0.163 s`, `emit=0.592 s`, `sort_markdup=0.030 s`, `stride=8`), Clara `wall_s=158.750 s`.

| Metric | `f34e947` Mojo (stride 3) | `f9c7c46` Mojo (stride 8) | Clara `4.7.0-1` |
| --- | ---: | ---: | ---: |
| Mapped | `0.9501` | `0.9505` | `0.9505` |
| Exact pos recall | `0.8806` | **`0.8964`** | `0.8915` |
| ≤5 bp recall / precision | `0.9147` / `0.9628` | **`0.9312` / `0.9797`** | `0.9200` / `0.9680` |
| Wrong chr rate | `0.0206` | `0.0047` | `0.0023` |
| Wrong strand rate | `0.00049` | **`0.00016`** | `0.00018` |
| Proper pair rate | `0.9433` | `0.9492` | `0.9502` |
| Indel op recovered | `0.8004` | `0.8903` | `0.9347` |
| Adapter softclip recovered | `0.8907` | **`0.9116`** | `0.7539` |
| Short-frag ≤5 bp / proper pair | `0.8971` / `0.8924` | **`0.9205` / `0.9171`** | `0.8355` / `0.8355` |
| Duplicate F1 | `0.7007` | **`0.7016`** | `0.6967` |
| `NM` exact match | `1.0000` | **`1.0000`** | `0.00004` |
| `MAPQ 60` count / error rate | `56,025` / `0.02834` | **`178,936` / `0.00941`** | `179,101` / `0.01629` |
| Cross-chr mates (total / `MAPQ >= 5`) | `1,062` / `193` | `74` / `49` | `0` / `0` |
| **Extractor CpG β RMSE** | `0.0891` (`n=9,232`) | `0.0871` (`n=9,251`, `r=0.9703`) | `0.0773` (`n=9,070`, `r=0.9768`) |
| Built-in pileup CpG β RMSE | `0.3193` | `0.3191` (`n=9,343`) | `0.3161` (`n=9,132`) |

Most of the extractor RMSE gap vs Clara remains concentrated on `chr13`: Mojo `n=457, RMSE=0.2017` vs Clara `n=237, RMSE=0.0876` (diagnostic per-chr recomputation).

---

## Step 3: Real WGBS Subset (`GSE261315` / `SRR28293403`, `4,000,000` reads)

Timing (`f9c7c46`, `stride=8`): `wall_s=155.961 s` (`upload=94.500 s`, `map=33.093 s`, `gpu_kernel=18.866 s`, `emit=11.560 s`, `sort_markdup=0.590 s`). Both BAMs coordinate-sorted (`0` decreases, `0` revisits).

| Metric | `768a527` (stride 8) | `f34e947` (stride 3) | `f9c7c46` (stride 8) | Clara `4.7.0-1` |
| --- | ---: | ---: | ---: | ---: |
| Mapped | `3,777,236` (`94.43%`) | `3,849,787` (`96.24%`) | **`3,936,759` (`98.42%`)** | `3,776,608` QC-pass (`99.96%`) |
| Properly paired | `2,846,538` (`71.16%`) | `3,742,276` (`93.56%`) | **`3,784,962` (`94.62%`)** | `3,750,528` (`99.34%`) |
| Duplicates (`-f 1024`) | `269,756` (`6.74%`) | `260,357` (`6.51%`) | `301,503` (`7.54%`) | `288,707` (`6.58%` QC-pass) |
| Cross-chr mates (total / `MAPQ >= 5`) | `67,970` / `46,243` | `66,552` / `34,297` | `121,952` / `66,580` | `21,388` / `5,114` |
| `indel_cigar_rate` (sampled 100k) | `0.01457` | `0.03134` | `0.02629` | `0.10169` |
| `nm_exact_match_rate` | `0.99998` | `1.00000` | **`1.00000`** | `0.00043` |
| GATK `4.6.1.0` STRICT | `rc=4` (3 off-ref, 82 NM) | `rc=0` | **`rc=0`** | `rc=4` (1 platform, `4,013,749` NM) |

Concordance at `min_cov=10` (not methylation truth): `6` shared CpGs, `RMSE=0.1221`, `r=0.9415` (`f34e947`: `20` shared, `RMSE=0.0584`, `r=0.9649`).

---

## `249c2ff` Prebuilt AOT Container Results (2026-12-28)

Ran on `goliath-fecf854-a100` (`21ad40dr518akr`, `US-WA-1`, A100-SXM4-80GB, AMD EPYC 7763 with zero AVX-512 flags) using public `goliath-worker:latest` (`sha256:90d97717…`, `GoliathAlign` `249c2ff`, `Mojo 1.4.0.dev2026122109`, host target `x86-64-v3`). Zero host compilation occurred, `nvidia-sm_80` was selected (`nvidia-sm_89` is present), and every binary ran cleanly with no `Illegal instruction`. Saved pod summary: `/workspace/parity-results/a100-249c2ff-container-2026-12-28-v2/SUMMARY.md` (pod duration `28m 48s`, `~$1.05`; no BAM/BAI/SAM/FASTQ left the pod).

### 1. Full `parabricks_sample` (`53,317,838` reads / `26,658,919` pairs, stride 8)

| Metric | `f9c7c46` Mojo | `249c2ff` Mojo AOT | Clara A100 baseline |
| --- | ---: | ---: | ---: |
| Wall time (s) | `649.4` | **`516.5`** | `152.2 / 153.5` (rerun `255.1`) |
| Mapped | `53,066,641` (`99.53%`) | `53,052,409` (`99.50%`) | `53,058,604` QC-pass (`99.68%`) |
| Properly paired | `52,674,934` (`98.79%`) | **`52,684,094` (`98.81%`)** | `52,878,216` (`99.36%`) |
| Duplicates (`-f 1024`) | `11,311,823` (`21.22%`) | `11,317,743` (`21.23%`) | `11,260,291` (`11,250,496` QC-pass) |
| `mates_flagged_1` | `162,847` | `169,281` | `113,451` |
| Cross-chr mates (all / `MAPQ>=5`) | `130,410 / 98,906` | **`98,736 / 69,239`** (`-24.3% / -30.0%`) | `27,338 / 19,404` |
| `MAPQ 60` (primary) | `49,725,084` | `49,531,982` | `49,602,159` |

### 2. Canary Real WGBS (`canary-SRR28293403-linear-subset`, `4M` reads, stride 8)

| Metric | `f9c7c46` Mojo | `249c2ff` Mojo AOT | Clara (existing BAM) |
| --- | ---: | ---: | ---: |
| Wall time (s) | `156.0` | **`150.7`** | — |
| Mapped | `3,936,759` (`98.42%`) | `3,927,547` (`98.19%`) | `3,776,608` QC-pass (`99.96%`) |
| Properly paired | `3,784,962` (`94.62%`) | **`3,791,772` (`94.79%`)** | `3,750,528` (`99.34%`) |
| Duplicates (`-f 1024`) | `301,503` (`7.54%`) | `302,999` (`7.57%`) | `288,707` (`248,779` QC-pass) |
| Cross-chr mates (all / `MAPQ>=5`) | `121,952 / 66,580` | **`103,598 / 48,454`** (`-15.1% / -27.2%`) | `21,388 / 5,114` |
| `goliath-extractor` CpGs (`chr1`+`chr21`) | `2,346` merged (`8.7 s`) | `2,274` merged (`10.9 s`) | `105` merged (`8.6 s`) |
| `real-wgbs` concordance (`>=10x`) | `6` shared, `RMSE 0.1221`, `r 0.9415` | `6` shared, `RMSE 0.1235`, `r 0.9398` | — |

### 3. Simulated Ground-Truth WGBS (`100k` pairs, `150 bp`, `seed 42`, `cpg_truth.tsv` md5 verified)

| Metric | `f9c7c46` Mojo | `249c2ff` Mojo AOT | `f9c7c46` Clara |
| --- | ---: | ---: | ---: |
| Wall time (s) | `201.8` | **`94.0`** | `158.8` |
| Mapped | `95.05%` | `95.05%` | `95.05%` |
| Exact / `<=5 bp` recall / `<=5 bp` prec | `0.8964 / 0.9312 / 0.9797` | `0.8963 / 0.9311 / 0.9796` | `0.8915 / 0.9200 / 0.9680` |
| Wrong chr / wrong strand | `0.0047 / 0.00016` | `0.0048 / 0.00015` | `0.0023 / 0.00018` |
| Cross-chr mates (all / `MAPQ>=5`) | `74 / 49` | **`50 / 34`** (`-32.4%`) | `0 / 0` |
| Indel op / adapter softclip / dup F1 | `0.8903 / 0.9116 / 0.7016` | `0.8898 / 0.9115 / 0.7016` | `0.9347 / 0.7539 / 0.6967` |
| `MAPQ 60` error rate / `NM` exact | `0.00941 / 1.0000` | **`0.00935`** / `1.0000` | `0.01629 / 0.00004` |
| `goliath-extractor` CpG β RMSE | `0.0871` (`r 0.9703`, `n=9,251`) | **`0.0872`** (`r 0.9702`, bias `+0.0003`, `n=9,250`) | `0.0773` (`r 0.9768`, `n=9,070`) |

---

## Next Engineering Targets (verified locally on AMD `gfx1150`, awaiting A100 run)

The following improvements are implemented and verified locally on AMD `gfx1150` (see [`PARITY_REPORT_AMD_GFX1150_2026_12.md`](PARITY_REPORT_AMD_GFX1150_2026_12.md#2026-12-28-validation-5e56bb0--wgbs-gated-rescue--libdeflate-bgzf--mojo-k-way-merge)); NVIDIA A100 wall-clock confirmation awaits real `goliath-gateway` + Neon execution:

1. **Top-K (`K=8`) joint paired-end pairing (`fm_pe_pair_kernel`, `5e56bb0`):** retain up to 8 candidate loci per mate inside `fm_seed_extend_kernel` and select the best proper-FR pair jointly before mate rescue. Local `gfx1150`: cross-chr mates cut to `79,428 / 56,775` (full 53.3M), `90,708 / 41,094` (real `SRR28293403` with `wgbs_mode=1`), and `20 / 13` (sim WGBS with `wgbs_mode=1`), with `chr13` CpG β RMSE `0.0908` (overall `0.0776` vs. Clara `0.0773`).
2. **GPU banded Gotoh affine-gap SW with traceback (`fm_banded_sw_kernel`, `5e56bb0`):** exact BWA-MEM `+1 / -4 / -6 / -1 / clip -5` scoring on reads with mismatches/clips/indels and mate rescue. Local `gfx1150`: simulated indel op recovery rose to `92.65%` (`MAPQ 60` error rate `0.266%`, `NM` exact `100%`, `GATK 4.7.0.0 STRICT: No errors found`).
3. **WGBS-gated rescue (`-library_protocol wgbs`), Mojo `libdeflate` parallel BGZF (`linear_bgzf.mojo`), and GIL-free Mojo k-way BAM merge (`linear_bam_merge.mojo`):** bisulfite-specific pairing/rescue is strictly gated away from EM-seq/enzymatic methylation protocols; `libdeflate` runs `2.6×` faster than `zlib` in unit tests; Mojo k-way merge cut forced `tile-merge` `gather_bgzf_s` from `0.697 s` to `0.076 s` (`9.14×` faster) on `sim_wgbs`.
