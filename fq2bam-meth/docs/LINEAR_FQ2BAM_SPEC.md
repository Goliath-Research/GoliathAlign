# MojoFq2bamMeth — portable linear WGBS Align

> **Repository:** GoliathAlign (formerly `mojo-align`). `GOLIATH_ALIGN_*` is the environment family. `MOJO_ALIGN_*` and `/opt/mojo-align` remain one-cycle aliases of `GOLIATH_ALIGN_*` and `/opt/goliath-align`.

Science contract for **linear** (non-pangenome) WGBS Align as a Clara
Parabricks `fq2bam_meth` substitute on NVIDIA **and** AMD ROCm.

This path emits **BAM + QC JSON** for `methyl_alignment_qc`. It is separate
from dual-graph `Align` / MojoGiraffe (GAF → MethylCall).

## Pipeline

1. **Python orchestrator** ([`python/fq2bam_meth.py`](../python/fq2bam_meth.py)): directional convert (R1 C→T, R2 G→A; reference C→T), mapper select, postprocess, Parabricks-shaped QC JSON.
2. **Native Mojo linear mapper** ([`src/linear_mapper.mojo`](../src/linear_mapper.mojo)):
   - Streaming FASTQ batches (`METHYLGRAPHER_LINEAR_READ_BATCH`, default **16384**) — never full production FASTQ as Mojo rows
   - Fleet dense-v1 mmap pack (`kmers.bin` / `offsets.bin` / `postings.bin`) via `linear_index`; in-memory Dict only for tiny fixtures
   - Optional fused BS convert (`-bs_r1 C2T` / `-bs_r2 G2A`) in the mapper
   - Portable GPU/host seeds (`linear_gpu_kernels`) **wired into** `extend_read_with_seeds` (not discarded warmup)
   - Gapless extend + PE SAM flags
3. **Postprocess**
   - **fm**: native BGZF BAM, GPU coordinate sort + pair markdup, `samtools index` only
   - **parity/speed**: stream SAM through a FIFO into `samtools view -u`, then `fixmate` / `sort -l 1` / `markdup` / `index`

Mapping is **native Mojo** (index + seed → extend), not a BWA wrap.

### Fallback

- Default mapper: `mojo` (`METHYLGRAPHER_LINEAR_MAPPER` unset / `mojo` / `auto`).
- Explicit CPU path: `METHYLGRAPHER_LINEAR_MAPPER=bwa`.
- If the Mojo mapper subprocess fails, the orchestrator falls back to streamed BWA-MEM (`mapper=bwa_fallback`) **unless** `METHYLGRAPHER_GPU_REQUIRE` is explicitly `1`/`true`/`yes`/`on` (bakeoff fail-closed — no BWA).

## Device targets

| Device | Kernel target | API |
|--------|---------------|-----|
| `nvidia` / `cuda` | `nvidia:sm_90` (or `-target_accelerator`) | `DeviceContext(api="cuda")` |
| `amd` / `hip` / `rocm` | `amdgpu:gfx942` (or `METHYLGRAPHER_AMDGPU_ARCH` / `-target_accelerator`) | `DeviceContext(api="hip")` |
| `apple` / `metal` | `apple-m` | `DeviceContext(api="metal")` |
| `<plugin>` / `plugin:<api>` | `<api>` (or `-target_accelerator`) | `DeviceContext(api="<api>")` |
| `cpu` | host | `DeviceContext(api="cpu")` |
| `auto` | NVIDIA → AMD → Apple → installed MAX plugins → CPU | via `gpu_device.select_device` |

DeviceContext for non-CPU targets: empty/`1` `METHYLGRAPHER_GPU_REQUIRE` fails closed on create failure; set `=0` to allow host seed extract. BWA fallback is blocked only when REQUIRE is **explicitly** on (`1`/`true`/…).

## CLI

```bash
bin/methylGrapher MojoFq2bamMeth \
  -fq1 R1.fastq.gz -fq2 R2.fastq.gz -ref GRCh38.fa \
  -out_bam sample.bam -out_qc_dir sample_qc -sample_id SAMPLE \
  -device auto -t 16 -k 15 [-target_accelerator TARGET] [-bam_writer mojo|python] [--no-aot]
```

- Dual-ship: default Python engine and `METHYLGRAPHER_ENGINE=mojo` both call `engine.fq2bam_meth` (and reuse a cached AOT `linear_mapper` binary unless `--no-aot` is set or no C linker is available).
- `-bam_writer`: `mojo` (default pure-Mojo parallel BGZF via `linear_bgzf.mojo`) or `python` (`bam_emit.py`).
- `-t` applies to BWA fallback / `samtools sort` (Mojo mapper has no thread flag).
- `-k` sets Mojo linear k-mer size (default `METHYLGRAPHER_LINEAR_K` / 15).

## Env

| Variable | Effect |
|----------|--------|
| `METHYLGRAPHER_LINEAR_MAPPER` | `mojo` (default) \| `bwa` \| `auto` |
| `METHYLGRAPHER_LINEAR_ENGINE` | `fm` (default) \| `parity` \| `speed` (see [`LINEAR_ENGINES.md`](LINEAR_ENGINES.md)) |
| `METHYLGRAPHER_ALIGN_DEVICE` | default `-device` |
| `METHYLGRAPHER_AMDGPU_ARCH` | e.g. `gfx942` |
| `METHYLGRAPHER_LINEAR_K` | k-mer size (default 15) |
| `METHYLGRAPHER_LINEAR_CACHE_DIR` | override dense-v1 pack directory |
| `METHYLGRAPHER_LINEAR_CACHE_BUILD` | `1` (default) build missing pack under flock; `0` fail if missing |
| `METHYLGRAPHER_LINEAR_READ_BATCH` | streaming batch size (default 16384) |
| `METHYLGRAPHER_GPU_REQUIRE` | empty/`1` fail-closes DeviceContext for nvidia/amd; explicit `1` also blocks BWA fallback; `0` allows host seeds |
| `METHYLGRAPHER_BWA_THREADS` | threads for BWA fallback / sort |

## Modules

| Path | Role |
|------|------|
| `src/linear_index.mojo` | FASTA + dense-v1 mmap pack / `{cache_dir}` |
| `python/mojo_linear_pack.py` | Build dense-v1 pack (numpy sort → CSR bins) |
| `src/linear_seed.mojo` | k-mer extract / seed postings |
| `src/linear_gpu_kernels.mojo` | DeviceContext probe + portable seed (reuses Giraffe device helpers) |
| `src/linear_extend.mojo` | `extend_read_with_seeds` + PE SAM flags (`0x8` = mate unmapped) |
| `src/linear_gpu_locate.mojo` | **Parity** GPU engine (frozen science: locate + vote + extend) |
| `src/linear_gpu_speed.mojo` | **Speed** GPU engine (opt-in k-mer consensus) |
| `src/linear_fm_index.mojo` | BWA 0.7 FM-index mmap (`.bwt/.sa/.pac/.ann`) |
| `src/linear_gpu_fm.mojo` | **FM** GPU engine (default; BWA-MEM-style) |
| `src/linear_fastq.mojo` | FM BAM-path bulk FASTQ (pigz fd + libc `read` + SIMD C2T/G2A arena) |
| `src/linear_bgzf.mojo` | Pure-Mojo BAM header + parallel BGZF writer (`OwnedDLHandle("libz.so.1")`) |
| `src/linear_mapper.mojo` | streaming map; dispatches parity / speed / fm; emits BAM via `MojoBamWriter` or Python orchestrator |
| `engine/fq2bam_meth.py` | convert, invoke Mojo, BWA fallback, samtools, QC |

## Performance gates

See [`BENCHMARK_FQ2BAM_METH.md`](BENCHMARK_FQ2BAM_METH.md). Marking Complete requires NVIDIA Mojo wall **strictly &lt; Clara** `pbrun fq2bam_meth` on the same sample/SKU, plus concordance gates (flagstat / CpG), and AMD competitive with the NVIDIA Mojo twin.
