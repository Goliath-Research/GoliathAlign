# Install

GoliathAlign's toolchain is the pixi environment in the repository root. The lockfile covers three hosts:

| Platform | Machines |
|----------|----------|
| `linux-64` | Linux x86-64 |
| `linux-aarch64` | Linux ARM64 |
| `osx-arm64` | macOS Apple Silicon |

Pixi installs Mojo / MAX (`mojo` / `max` pinned in `pixi.toml`, resolved from Modular `max-nightly` in `pixi.lock`), Python (3.14), pytest, and Pyrefly. It does not install `samtools`, `bwa`, or `vg`.

```bash
curl -fsSL https://pixi.sh/install.sh | bash   # once, if pixi is not on PATH
cd /path/to/GoliathAlign
pixi install
./bin/goliath-align help
```

On Windows with Docker Desktop (WSL2 engine), you can run either `linux-64` in WSL2 Ubuntu (set `pixi config set detached-environments true --global` so conda environments stay on native ext4) or `linux-aarch64` directly in a Docker container:

```powershell
docker run --rm -it --platform linux/arm64 `
  -v C:\Work\GoliathAlign:/workspace `
  -v goliath-align-pixi-arm64:/workspace/.pixi `
  -w /workspace `
  ghcr.io/prefix-dev/pixi:latest bash
```

`pixi.toml` names the workspace `mojo-align` and sets `version = "0.1.0"`. That version is the project version. The published host-runtime label is `0.1.0-jammy` ([Release](release.md)).

## Which launcher you are running

A git checkout and the jammy tarball do not start the same way.

| Tree | Default process | Other process |
|------|-----------------|---------------|
| Checkout `bin/goliath-align` (`bin/methylGrapher` shim) | `pixi run python -m engine.cli` | `METHYLGRAPHER_ENGINE=mojo` runs cached AOT `mojo build --target-accelerator … cli/main.mojo` when a C linker is available, or falls back to `mojo run` |
| Jammy `goliath-align/bin/methylGrapher` | Bundled `mojo src/main.mojo` when `mojo-env/bin/mojo` exists | `METHYLGRAPHER_MCALL_ENGINE=python` runs `python -m engine.cli`. The same Python command is the fallback when `mojo` is absent |

`MojoFq2bamMeth` on either launcher ends in `fq2bam-meth/python/fq2bam_meth.py` (copied to `engine/fq2bam_meth.py` in a flat tree or in the tarball). The map kernel is still `linear_mapper.mojo`.

The checkout's Mojo launch picks `--target-accelerator` in order from explicit `-target_accelerator` CLI flags, `METHYLGRAPHER_TARGET_ACCELERATOR`, `amdgpu:$METHYLGRAPHER_AMDGPU_ARCH`, or host autodetection (`apple-m` on Darwin `arm64`, `nvidia-smi` compute capability, `rocminfo` `gfx*` ISA, defaulting to `nvidia:sm_90`). Set `-target_accelerator` on the CLI (or `METHYLGRAPHER_TARGET_ACCELERATOR` in automation) for explicit targets such as `nvidia:sm_90`, `amdgpu:gfx942`, `apple-m`, or a MAX plugin target (`opencl`, `qualcomm:aic100`, etc.).

## Tools the commands call

| Tool | When the code requires it |
|------|---------------------------|
| `samtools` | Every `MojoFq2bamMeth` run (`index`, and `flagstat` / `stats`; `fixmate` / `sort` / `markdup` for non-`fm` mappers) |
| `bwa` | `METHYLGRAPHER_LINEAR_MAPPER=bwa`, or Mojo failure when GPU require is off |
| `vg` | `PrepareGenome`, `vg_check`, and `align_engine=cpu_vg` |
| `pigz` or `gzip` | FM mapper, when `-fq1` / `-fq2` end in `.gz` (`linear_fastq.mojo` shells out to decompress) |

## Checks

```bash
pixi run typecheck          # Pyrefly, config in pyrefly.toml
pixi run python -m pytest   # full Python suite
pixi run help               # Mojo CLI help text
```

Python on `PYTHONPATH` for a checkout is `methylgrapher`, `giraffe/scripts`, `giraffe/python`, `fq2bam-meth/python`, `longread/python`, and `gpu-common/python`. `bin/goliath-align` (`bin/methylGrapher` shim) exports that path before it starts.

## Names the runtime still accepts

`gpu-common/src/mojo_align_env.mojo` and `methylgrapher/engine/mojo_align_env.py` read `GOLIATH_ALIGN_<SUFFIX>` first. If that variable is empty they read `MOJO_ALIGN_<SUFFIX>`, then `METHYLGRAPHER_MOJO_<SUFFIX>`, and print a deprecation warning.

Install-prefix probes, in order: `/opt/goliath-align`, `/opt/mojo-align`, `/opt/methylgrapher-mojo`. A missing directory does not create it; the fallback returns `/opt/goliath-align` as the prefix string.
