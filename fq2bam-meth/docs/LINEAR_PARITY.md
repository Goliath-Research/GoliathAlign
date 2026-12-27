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

- **2026-12-27 (NVIDIA A100 80 GB, `parabricks_sample` + simulated WGBS + `SRR28293403`):** [`PARITY_REPORT_NVIDIA_A100_2026_12.md`](PARITY_REPORT_NVIDIA_A100_2026_12.md) — Mojo duplicate UAF fixed (`b829d92`: `11,246,880` duplicates, `mate_key_mismatch=0`, `sort_markdup_s = 8.46 s`), gapped `I`/`D` CIGARs + `.pac`/`.amb` unconverted `NM` implemented, and **`f34e947` achieved `0` errors on GATK 4.7.0.0 `ValidateSamFile STRICT` across all 3 BAMs** (stride-8 `map_wall_s = 105.10 s` on `768a527`; stride-3 `194.29 s` + `9.01 s` sort/markdup on `f34e947`; `SRR28293403` `96.24%` mapped / `93.56%` properly paired). `f9c7c46` (HEAD) fixes the `adbaa3b` compile error and `eval_cap`/cross-chr regression and awaits A100 re-run.
- **2026-12-19 (AMD Radeon 890M `gfx1150`, Mojo `1.4`, full 24-chr GRCh38 `primary24_200k`):** [`PARITY_REPORT_AMD_GFX1150_2026_12.md`](PARITY_REPORT_AMD_GFX1150_2026_12.md) — **PASS** (`99.14%` vs `99.67%`, `|Δ| = 0.00533`, `idxstats_spearman = 1.000`, `map_wall_s = 20.48 s` vs `31.21 s` 24-thread BWA-MEM).

