# Linear Align parity: `align.linear.parabricks` vs `align.linear.mojo`

> **Repository:** GoliathAlign (formerly `mojo-align`). `GOLIATH_ALIGN_*` is the environment family. `MOJO_ALIGN_*` and `/opt/mojo-align` remain one-cycle aliases of `GOLIATH_ALIGN_*` and `/opt/goliath-align`.

Prove concordance between Clara Parabricks `fq2bam_meth` and MojoFq2bamMeth
on the same inputs, using the per-path sample layout.

## Sample layout

```
/work/samples/<sampleId>/          # or /tmp/samples/...
  <sampleId>_R1.fastq.gz
  <sampleId>_R2.fastq.gz
  align.linear.parabricks/
    <sampleId>.bam
    <sampleId>.bam.bai
    <sampleId>.fq2bam_meth.log
  align.linear.mojo/
    <sampleId>.bam
    <sampleId>.bam.bai
    qc/
    <sampleId>.fq2bam_meth.log
  linear_parity_report.json
```

## NVIDIA Parabricks tutorial sample

Stage once under the fleet sample tree:

```bash
fq2bam-meth/scripts/fetch_parabricks_sample.sh
# → /work/samples/parabricks_sample/{Data,Ref,align.linear.*}
```

Inputs:

| Path | Role |
|------|------|
| `/work/samples/parabricks_sample/Data/sample_1.fq.gz` | R1 |
| `/work/samples/parabricks_sample/Data/sample_2.fq.gz` | R2 |
| `/work/samples/parabricks_sample/Ref/Homo_sapiens_assembly38.fasta` | tutorial ref (no `.bwameth.c2t`) |
| Fleet Ensembl GRCh38 (auto-fallback) | used when Clara index is missing |

## Reference indexes (under `/work/genomes`)

Fleet linear GRCh38 (default after assembly38 bwameth fallback):

`/work/genomes/linear/GRCh38/ensembl-114/Homo_sapiens.GRCh38.dna.primary_assembly.fa`

Sibling indexes (prebuild once; do not rebuild per sample):

| Sibling | Tool |
|---------|------|
| `${REF}.bwameth.c2t` (+ `.bwt` …) | Clara `fq2bam_meth` |
| `${REF}.C2T.fa` | Mojo C→T reference |
| `${REF}.mojo_linear_k15/` | Mojo dense-v1 pack (`meta.json`, `kmers.bin`, `offsets.bin`, `postings.bin`, `ref.fa`) |

```bash
# Clara (if missing)
fq2bam-meth/scripts/ensure_bwameth_index.sh "$REF"

# Mojo linear (if missing) — slow, once
fq2bam-meth/scripts/ensure_mojo_linear_index.sh "$REF" 15
```

MojoFq2bamMeth auto-uses `${REF}.mojo_linear_k${k}/` when the ref lives under
`/work/genomes` (override with `-cache_dir` / `METHYLGRAPHER_LINEAR_CACHE_DIR`).
If the dense pack is missing, the first worker builds it on the fly under an
exclusive flock on `${cache}.lock` (other workers wait, then reuse). Disable
with `METHYLGRAPHER_LINEAR_CACHE_BUILD=0`.

## Run both arms + score

```bash
# Defaults: sample-dir=/work/samples/parabricks_sample, first 100k PE pairs
# Uses fleet indexed GRCh38 if assembly38 lacks .bwameth.c2t
fq2bam-meth/scripts/parity_linear_parabricks_vs_mojo.sh --device nvidia

# Full sample:
fq2bam-meth/scripts/parity_linear_parabricks_vs_mojo.sh --max-pairs 0 --device nvidia

# Score only (BAMs already present)
fq2bam-meth/scripts/parity_linear_parabricks_vs_mojo.sh --compare-only
```

Clara runs via host `pbrun` when available, otherwise Docker
(`METHYL_PARABRICKS_IMAGE`, default `nvcr.io/nvidia/clara/clara-parabricks:4.5.1-1`).

## Gates (report JSON)

| Gate | Default | Meaning |
|------|---------|---------|
| `mapped_rate` | \|Δ\| ≤ 0.02 | `samtools flagstat` mapped / total |
| `idxstats_spearman` | ≥ 0.95 | Primary contigs (1–22, X, Y, MT) mapped-count Spearman |

Those defaults are `--max-delta` and `--min-idxstats-spearman` on `fq2bam-meth/scripts/compare_linear_align_parity.py`.

## GATK 4 / Picard metrics

Clara `fq2bam_meth` is positioned as GATK 4–compatible. Mojo must clear the
same consumer checks before cutover:

```bash
python3 fq2bam-meth/scripts/compare_gatk_picard_metrics.py \
  --clara-bam /work/samples/parabricks_sample/align.linear.parabricks/parabricks_sample.bam \
  --mojo-bam  /work/samples/parabricks_sample/align.linear.mojo/parabricks_sample.bam \
  --ref /work/genomes/linear/GRCh38/ensembl-114/Homo_sapiens.GRCh38.dna.primary_assembly.fa \
  --out-dir /tmp/gatk_parity_parabricks_sample
```

Requires `gatk` on PATH or `GATK_JAR` / `PICARD_JAR`. Gates include
`ValidateSamFile`, alignment summary `% aligned`, insert-size metrics, and
flagstat mapped/proper-pair deltas. Mojo BAMs emit `@RG`, restore
pre-conversion SEQ. Parity/speed run `samtools fixmate -m` → `sort` → `markdup`;
FM GPU-sorts and markdups in the mapper.

## Local smoke (no Clara sample / no GPU)

```bash
fq2bam-meth/scripts/parity_linear_parabricks_vs_mojo.sh --toy --skip-clara --device cpu
# Then copy Mojo BAM into the Clara folder only to exercise the comparator:
# (not a science parity claim — structural smoke)
```

Prefer the Parabricks sample on an NGC/GH200 host for the real gate.

## Frozen k-mer engine

The k-mer bakeoff uses **`METHYLGRAPHER_LINEAR_ENGINE=parity`**
(`src/linear_gpu_locate.mojo`). Do not retune vote/KEEP/occ there for
wall-clock. Default Align is **`fm`**. Speed work lives in
`src/linear_gpu_speed.mojo` and is documented in
[`LINEAR_ENGINES.md`](LINEAR_ENGINES.md).

## Latest recorded run

- **2026-12-29 (NVIDIA A100-SXM4-80GB, `dd9e7aa` prebuilt AOT container `goliath-worker@sha256:9e0d9d61…`):** [`PARITY_REPORT_NVIDIA_A100_2026_12.md`](PARITY_REPORT_NVIDIA_A100_2026_12.md) — **WGBS methylation accuracy parity + SamplePrep pros/cons evaluation complete.** Simulated GRCh38 WGBS (`100k` pairs, `wgbs_mode=1`): **`15.5 s`** (`map 3.28 s`, `bgzf 0.065 s`, `libdeflate`) vs Clara `158.8 s`, `goliath-extractor` CpG β RMSE **`0.0782`** (`r=0.9763`, `ρ=0.9775`, bias `+0.00034`, `n=9,118`, matching Clara `0.0773`), `MAPQ 60` err **`0.267%`** (**6.1× better than Clara `1.629%`**), indel op **`92.65%`** (`+3.67 pts` vs `249c2ff`, Clara `93.47%`), adapter clip **`91.17%`** (Clara `75.39%`), `≤5 bp` recall/prec **`93.14% / 98.00%`** (Clara `92.00% / 96.80%`), Dup F1 **`0.7021`** (`mates_flagged_1=0`), `NM` exact **`100.00%`** (Clara `0.004%`), cross-chr **`20 / 13`**. Canary `SRR28293403` (`4M` reads, `wgbs_mode=1`): **`93.4 s`** (down from `150.7 s`), `98.20%` mapped, `95.30%` proper pair, cross-chr **`90,760 / 41,016`**. Full `parabricks_sample` (`53.3M` reads, `wgbs_mode=0`): `map_wall_s=346.0 s`, `sort_markdup_s=9.94 s`, `gather_bgzf_s=20.69 s` (`516.6 s` wrapper incl. `~170.6 s` `samtools stats`), `99.51%` mapped, `98.88%` proper pair, `11,332,039` dups (`mate_key_mismatch=0`), cross-chr **`78,698 / 55,364`** (`-20.3%` vs `249c2ff`, `-39.7%` vs `f9c7c46`; Clara `27,338 / 19,404`).
- **2026-12-28 (AMD Radeon 890M `gfx1150`, `5e56bb0` + WGBS-gated rescue + Mojo `libdeflate` BGZF + GIL-free Mojo k-way merge):** [`PARITY_REPORT_AMD_GFX1150_2026_12.md`](PARITY_REPORT_AMD_GFX1150_2026_12.md) — **GATK `4.7.0.0` STRICT `rc=0` (0 errors) on all 3 benchmarks.** Full `parabricks_sample` (53.3M reads, `5e56bb0` `oneshot` + SSD `BamArena`): `99.51%` mapped, `98.87%` properly paired, `11,336,541` dups (`mate_key_mismatch=0`), cross-chr mates **`79,428 / 56,775`** (`-19.6% / -18.0%` vs `249c2ff`, `-39.1% / -42.6%` vs `f9c7c46`), `MAPQ 60=49,310,051`, `NM` exact `100%`, wall `2,297.18 s`. Simulated GRCh38 WGBS (`100k` pairs, `-library_protocol wgbs`, `wgbs_mode=1`): proper pair `94.96%`, cross-chr **`20 / 13`** (`-41% / -38%` vs `5e56bb0`, `-60% / -62%` vs `249c2ff`), `MAPQ 60` err **`0.266%`** (`471/177,065`), CpG β RMSE **`0.0776`** (`r=0.9767`, `chr13=0.0908` — matching Clara `0.0773`), indel op **`0.9265`**, adapter clip `0.9117`, `NM` exact `100%`; forced `tile-merge` (`tile=65536`, `runs=4`, `bgzf=libdeflate`, `dups_marked=19,080`) ran `gather_bgzf_s=0.076 s` (vs `0.697 s` Python merge, **9.14× faster**) with `GATK STRICT: No errors found`. Real `SRR28293403` (`4M` reads, `wgbs_mode=1`, `libdeflate`, `oneshot`): `98.18%` mapped, **`95.24%`** properly paired, cross-chr **`90,708 / 41,094`**, `NM` exact `100%`, `map_wall_s=402.37 s`.
- **2026-12-28 (NVIDIA A100 80 GB, `249c2ff` prebuilt AOT container `goliath-worker:latest`):** [`PARITY_REPORT_NVIDIA_A100_2026_12.md`](PARITY_REPORT_NVIDIA_A100_2026_12.md) — ran on non-AVX-512 AMD EPYC 7763 (`x86-64-v3`, `nvidia-sm_80` auto-selected, zero host compile, no `Illegal instruction`). Simulated GRCh38 WGBS: **`94.0 s` vs. Clara `158.8 s`** (`93.11%`/`97.96%` ≤5 bp recall/prec, `91.15%` adapter clipping, `0.935%` `MAPQ 60` error rate, `100.00%` `NM` exact, `50 / 34` cross-chr mates vs. `74 / 49`, `0.0872` CpG β RMSE, `88.98%` indel op). Full `parabricks_sample`: **`516.5 s`** (down from `649.4 s`), `99.50%` mapped, `98.81%` properly paired, **`98,736 / 69,239`** cross-chr mates (`-24.3% / -30.0%`). Real `SRR28293403`: **`150.7 s`**, `98.19%` mapped, **`94.79%`** properly paired, **`103,598 / 48,454`** cross-chr mates (`-15.1% / -27.2%`).
- **2026-12-27 (NVIDIA A100 80 GB, `f9c7c46` stride 8, `parabricks_sample` + simulated WGBS + `SRR28293403`):** [`PARITY_REPORT_NVIDIA_A100_2026_12.md`](PARITY_REPORT_NVIDIA_A100_2026_12.md) — **GATK `4.6.1.0` STRICT `rc=0` (0 errors) on all 3 Mojo BAMs** (Clara fails all 3 on `INVALID_TAG_NM`: `3.46M`, `190k`, `4.01M`). On focused-window simulated WGBS, `f9c7c46` leads Clara on exact pos recall (`89.64%` vs `89.15%`), ≤5 bp recall/precision (`93.12%`/`97.97%` vs `92.00%`/`96.80%`), adapter clipping (`91.16%` vs `75.39%`), short-frag (`92.05%` vs `83.55%`), Duplicate F1 (`0.7016` vs `0.6967`), `NM` exact (`100.00%` vs `0.004%`), and `MAPQ 60` error rate (`0.941%` vs `1.629%`); Extractor CpG β RMSE `0.0871` vs `0.0773` (`chr13` gap). Full `parabricks_sample`: `99.53%` mapped, `49.73M` `MAPQ 60`, `9.28 s` sort/markdup, `180.49 s` `map_wall_s` (`emit_s=133.22 s`), cross-chr mates `130,410` vs Clara `27,338` (open). Real `SRR28293403`: `98.42%` mapped, `94.62%` properly paired.
- **2026-12-19 (AMD Radeon 890M `gfx1150`, Mojo `1.4`, full 24-chr GRCh38 `primary24_200k`):** [`PARITY_REPORT_AMD_GFX1150_2026_12.md`](PARITY_REPORT_AMD_GFX1150_2026_12.md) — **PASS** (`99.14%` vs `99.67%`, `|Δ| = 0.00533`, `idxstats_spearman = 1.000`, `map_wall_s = 20.48 s` vs `31.21 s` 24-thread BWA-MEM).

