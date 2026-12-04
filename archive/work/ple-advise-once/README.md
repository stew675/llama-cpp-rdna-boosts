# ple-advise-once — the qwen4exp host PLE gather hints each table page once (promoted, r423, block `0012`)

**Status: PROMOTED (r423, 2026-12-04) — the campaign is closed and its code is in `patches/`, not here.**
This record is the submission, the re-measurement and the reproduced/not-reproduced split. The shipped code is block
`0012`'s `llm_graph_input_ple::set_input()` host path (`src/models/qwen4exp.cpp`) plus the marks on
`llama_model_qwen4exp` (`src/models/models.h`); the gate is `scripts/gate-ple-advise-once.sh` (`MANIFESTS.md` gate
52); the variables are `DIAGNOSTIC.md` §4 (`LLAMA_PLE_ADVISE_ONCE`, `LLAMA_PLE_CENSUS`). No `wip/` stub is kept.

Submitted by `@overdoingism` as **PR #427** (`wip/ple-advise-once/`), cut against `v18-81a22ceb7-r421` and applying
cleanly to r422. `0001-ple-advise-once.patch` is the submitted patch verbatim; `SUBMITTED-README.md` is the
submitter's own record (their arms, their cgroup runs, what they did not cover).

## What it does

The host-table PLE gather calls `madvise(MADV_WILLNEED)` once per gathered row group. A 2048-token ubatch gathers
~33k rows of a 10-27 GiB table, and once those pages are resident the calls change nothing while costing 15-25 ms of
host time per ubatch — serial, ahead of the gather fan-out, i.e. while the GPUs idle between ubatches.

Prompt-sized batches (>= 4096 gathered rows) now keep **one bit per page** on the model and give each page to
`MADV_WILLNEED` once. The marks are forgotten whenever `/proc/vmstat` reports file-page reclaim (`pgsteal_file`, or
the `pgsteal_*` sum on an older kernel, plus `drop_pagecache`) since the previous batch, or cannot be read, so a box
short of RAM keeps the per-row path that `wip/ple-residency` measured as load-bearing (removing that loop costs 40 %
of prefill). Decode steps keep the per-row call.

## What the fold changed

1. **The marks are Linux-only now.** The submission enabled them on `__linux__ || __APPLE__`, but `ple_reclaim_count()`
   returns `UINT64_MAX` off Linux, so every prompt batch on macOS cleared the whole bitmap (336 KiB-856 KiB memset)
   and still hinted every row — a cost with no possible benefit there, and the one platform where a mark could never
   be forgotten (a reclaimed page would be faulted back one row at a time, the exact loss the hint avoids). The
   bitmap block is `#if defined(__linux__)` and the Apple arm keeps the per-row loop it shipped with.
2. **The census wording.** `rows skipped` counted page-aligned row *groups* (one `madvise` call each), not rows; the
   line and the member comments now say `calls skipped`.
3. Nothing else moved: the 4096-row cut, the reclaim reset, the `LLAMA_PLE_ADVISE_ONCE` / `LLAMA_PLE_CENSUS` switches,
   the atomic bitmap and the `call_once` sizing are the submission's.

## Reproduced / not reproduced

Measured here on r422 against r422 + the submission (Qwen4-35B-A3B **Q8_0**, 3×R9700, ROCm 10.2, pinned devices,
`ROCBLAS_USE_HIPBLASLT=0`, heat map pinned to `load`, the first run of each binary discarded as a page-cache warm-up).

| arm | stock prompt ms | patched | delta |
|---|---|---|---|
| 5 268-token prompt, warm, `-sm layer` | 1849.0 / 1843.6 / 1848.7 | 1837.3 / 1834.7 / 1831.8 | **−0.68 %** |
| 21k-token prompt, **cold** page cache | 6657.0 / 6642.4 | 6584.1 / 6584.1 | **−0.99 %** |
| + `draft-mtp n3` | 2028.9 / 2037.9 / 2040.1 | 2021.3 / 2019.5 / 2023.7 / 2025.0 | **−0.65 %** |
| Flash-Next GSQ-RCO-IQ3_S, one R9700 `-sm tensor` | 3755.3 / 3728.1 | 3778.1 / 3712.3 | ±0 (noise) |
| Flash-Next, 21k-token prompt, heat map pinned | 12769 / 12705 / 11862 | 12684 / 12755 / 11822 | ±0.4 % (bimodal) |
| decode, every arm | — | — | unchanged (by design) |

- **Reproduced:** the mechanism (32 704 calls in the first 2048-token ubatch; 34 % of the calls dropped — 84 848 ->
  55 772 on a 5 268-token prompt; one reset, the first batch), the bit-identity (one text, and one text against
  `LLAMA_PLE_ADVISE_ONCE=0`), the decode cut (496 calls / 0 skipped on a decode-shaped arm), and the reclaim reset's
  wiring. **The reset's counter does move for cgroup reclaim on this kernel**: a 1 GiB `--user` scope reading 8 GiB of
  file data moved `pgsteal_file` by 1 820 229 pages, which is consistent with the submitter's 5-8 resets per run under
  a 3.3-3.6 GB `MemoryMax`.
- **Not reproduced:** the size. Their 2.4 % (no draft) / 3.0-3.4 % (`draft-mtp`) on a 10.7 GiB Q4_K_XL arm is 4-5x
  what this box reads; per-call cost here is ~0.5 µs against their 0.73 µs. The 26.8 GiB Flash-Next arm — the delivery's
  documented PLE-on-CPU shape — reads **neutral** (a 3.7-12 s prefill hides the 15-90 ms saved). So the shipped claim is
  the direction and the measured deltas above, not their numbers.
- **Not run:** their cgroup arms in full (no pressure could be provoked at a limit that the 60 GB Q8_0 arm survives —
  the PLE pages a prompt touches are ~120 MB), Windows (the branch is untouched), and other models (only qwen4exp takes
  this path).

## Reach

The host gather is the **default** path for the family here: it runs with `-ngl 99` alone, without
`-ot per_layer_token_embd=CPU`, on both Qwen4-35B-A3B and Flash-Next GSQ-RCO-IQ3_S. The gate therefore fails loudly
(no `ple gather:` line) on a box that serves the table from VRAM instead of passing vacuously.

## Files

| file | what |
|---|---|
| `0001-ple-advise-once.patch` | the submitted patch, verbatim (a reproduction; it is not applied by anything) |
| `SUBMITTED-README.md` | the submitter's record: their arms, the cgroup runs, the census, what is not covered |
| `ab-qwen4-warm.txt`, `ab-qwen4-draftmtp.txt` | the A/B timings above, as run (`llama-cli` `-lv 4` timing lines) |

Gate output on the amended tree (`scripts/gate-ple-advise-once.sh`, r423): **13/13 PASS** — `ref` 29 076 of 84 352
calls skipped at a 32 768-row batch with 1 reset, `off` 84 352 / 0 skipped / 0 resets (1.53x), `dec` 496 / 0 skipped at
a 208-row batch and `decoff` identical, one text per prompt pair, no GPU fault; `--self-test` rejects the
pre-amendment census.
