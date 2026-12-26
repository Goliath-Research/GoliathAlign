# GoliathAlign Linear Parity Report (NVIDIA A100 80 GB, December 2026)

**Status: open issue.** Duplicate marking on the A100 one-shot path still over-marks relative to Clara Parabricks. Full-sample Mojo marks **20,281,522** duplicates versus Clara about **11.25 million**. The runtime mechanism behind the strand-split marking is not identified. This report records the measured results and the diagnosis so far. It does not claim the duplicate gap is fixed.

**Date:** 2026-12-26 (UTC)  
**Hardware:** RunPod Secure Cloud, NVIDIA A100-SXM4-80GB  
**Image:** `nvcr.io/nvidia/clara/clara-parabricks:4.7.0-1`  
**Reference:** GRCh38 `ensembl-116` primary assembly, bwameth C2T index  
**Sample:** full NVIDIA `parabricks_sample`, `53,317,838` reads / `26,658,919` paired-end pairs  
**Code under diagnosis:** GoliathAlign `7ba3e707685a6f3c44571ca1d86d6de58758a7f4` (PR #24)

Companion AMD report: [`PARITY_REPORT_AMD_GFX1150_2026_12.md`](PARITY_REPORT_AMD_GFX1150_2026_12.md).

HIPAA note: the pipeline is built with HIPAA-aligned safeguards. Only text, JSON, CSV, and log artifacts were copied off the diagnostic pods. No BAM, BAI, SAM, or FASTQ left those pods.

---

## Executive Summary

Alignment parity against Clara Parabricks passed on the post-PR #23 A100 run: `compare_linear_align_parity` reported `pass=true`, absolute mapped-rate delta `0.004926`, and primary-contig Spearman `0.999231`. Mojo mapped `52,887,182` of `53,317,838` reads (`99.19%`). Clara mapped `53,058,604` (`99.68%`).

Duplicate marking did not reach parity. On GoliathAlign `7ba3e707`, the full-sample Mojo BAM still has **20,281,522** duplicates. Clara flagstat reports **11,250,496** QC-passed duplicates (**11,260,291** including QC-failed), about **11.25 million**. The earlier AMD `gfx1150` report recorded **11,022,352** duplicates on the same sample.

An independent `samtools markdup` on the full Mojo BAM produced about **11.21 million** duplicates, close to Clara. The alignments therefore carry essentially the same duplicate signal. The extra flags are produced by Mojo's internal marker.

PR #24 restored GPU sort and markdup. On the post-PR #24 full-sample run, `sort_markdup_s=7.220684461004566` and `dups_marked=20281522`. The `298 s` host-sort slowdown from PR #23 is gone. The duplicate count is unchanged. **Duplicate marking remains an open issue.**

---

## Runs

| Run | GoliathAlign | Duplicates (Mojo flagstat) | `dups_marked` | `sort_markdup_s` | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| 2026-12-25 baseline | before PR #21 | `20,292,191` | — | — | Already over-marked before discordant mate rescue |
| Post-fix v2 | `42b51032` (PR #22) | `20,281,522` | `0` | `9.03` | Log count wrong; BAM count high |
| Post-fix v3 | `9469f07a` (PR #23) | `20,281,522` | `20,281,522` | `298.38` | Log fixed; host Python sort slowed markdup |
| Duplicate diagnostic | `7ba3e707` (PR #24) | `20,281,522` | `20,281,522` | `7.22` | GPU sort restored; count unchanged |

Clara, post-fix v3: flagstat duplicates `11,250,496 + 9,795`, wall about `152 s`.

Post-fix v3 Mojo wall was `1,109.73 s`, including the one-time AOT build and samtools index/flagstat/stats. Post-fix v2 Mojo wall was `834.37 s`. The diagnostic full-sample Mojo map wall was `map_wall_s=472.5181298509997`.

---

## What the Extra Duplicates Look Like

Mate-level duplicate counts per pair on the full sample:

| Mates flagged | Mojo | Clara |
| --- | ---: | ---: |
| 0 | `11,876,174` | `20,972,048` |
| 1 | `9,283,968` | `113,451` |
| 2 | `5,498,777` | `5,573,420` |

The excess equals the `9,283,968` pairs with only one mate flagged: `5,498,777 * 2 + 9,283,968 = 20,281,522`.

Those one-mate flags follow strand, not read number. `9,115,295` of them have the marked mate on the forward strand and the other mate on the reverse strand. Reverse-strand reads are almost never marked unless the forward mate is also marked.

Half-mapped pairs do not explain the gap. The full sample has `331,094` singletons. The December 25 baseline, before PR #21, was already at `20,292,191` duplicates, so PR #21 did not cause the over-marking. GPU radix order is also not the cause of the count: PR #23's host argsort marked the same `20,281,522`.

---

## Small-Slice Diagnostic

The first `2,000,000` pairs (`4,000,000` reads) after PR #24 did **not** show over-marking:

| Source | Duplicates |
| --- | ---: |
| Mojo internal flagstat | `78,003` |
| Clara flagstat | `80,983 + 52` |
| `samtools markdup` on the Mojo slice BAM | `81,829` |
| `samtools markdup` on the Clara slice BAM | `80,969` |

The slice duplicate rate is about `2%`, far below the full sample. Slice disagreements were mostly representative swaps. A low-duplication slice does not disprove a strand-split key rule, because shared forward ends with different mate ends are rare there.

---

## Strand-Split Key Model

The observed full-sample flags match this rule almost record for record:

- A forward-strand mapped record is keyed by its own unclipped 5' end, with the second half of the key set to `0`.
- A reverse-strand record keeps the paired fragment key.
- Within a key group, the representative is the best score, then the lowest pair id.

Score-aware comparison against the observed flags:

- Hybrid marked: `20,312,158`
- Observed marked: `20,281,522`
- Records agreeing: `53,237,174` of `53,317,838`
- Records differing: `80,664`
- Groups: `32,512,280`
- Groups with the same marked count: `32,452,386`
- Groups with a different marked count: `59,894`
- Groups with identical marked sets: `32,451,504`

Ignoring score and keeping only the lowest pair id still marks `20,312,158`, but record agreement falls to `49,349,422` (difference `3,968,416`). Those extra differences are mostly which record in a group is kept.

A reconstruction of the intended Picard pair-key marking from the unsorted record arena marked `11,009,042` and was mate-consistent. That is close to Clara, and far from the `20,281,522` written to the BAM.

The source at `7ba3e707` assigns both mates the same pair key. The runtime mechanism that makes marking follow the strand-split rule has not been identified. **This duplicate issue remains open.**

---

## Other Remaining Gaps

These were left for follow-up and are not closed by this report:

- Mate mapped to a different chromosome: Mojo `320,174` versus Clara `18,744 + 8,594`.
- MAPQ distribution of primary non-duplicate reads: Mojo `MAPQ 20–59` is `8,388,242` and `MAPQ 60` is `42,702,389`; Clara is `1,847,695` and `49,602,159`.

---

## Open Work

1. Find why the A100 one-shot marker behaves like the strand-split key rule even though both mates are assigned the same pair key in source.
2. Fix that marking so full-sample duplicates land near the independent `samtools markdup` result and Clara, without giving back the restored GPU sort time.
3. Re-verify on the full `parabricks_sample` before treating duplicate parity as passed.
