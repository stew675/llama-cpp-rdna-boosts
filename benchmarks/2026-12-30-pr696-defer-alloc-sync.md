# PR #696 -- opt-in `-sm layer` multi-device alloc-sync deferral (r705, 2026-12-30)

**Change (block `0019`, `@briansp2020` PR #696, register, opt-in default OFF):**
`ggml/src/ggml-backend.cpp` adds `GGML_SCHED_DEFER_ALLOC_SYNC` (read once with `GGML_ENV_STR`; unset/`0` = off).
In `ggml_backend_sched_alloc_splits()` a non-growing re-point (`buffers_grown == false`, no Meta backend) skips
the full per-backend synchronize when more than one async device is present; a scheduler field
`defer_alloc_sync_active` records that the skip actually applied, and the two blocking split-input copy fallbacks
in `ggml_backend_sched_copy_input()` synchronize their whole destination backend only while that field is set
(stream-ordered copies keep their event ordering).  A one-time `-lv 4` INFO line names the async device count:
`ggml_backend_sched_alloc_splits: GGML_SCHED_DEFER_ALLOC_SYNC=1: skipped the multi-device sync on a non-growing
re-point (N async device(s))`.  No new block/option/`#define`; one new env var, one new `TODO` (#512).

## Measurements (gfx1201 `soar`, ROCm 10.2, pins `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`, interleaved)

### 2x R9700 `-sm layer` (the PR's target)

| shape | off | on | delta |
|---|---:|---:|---:|
| Flash-Next IQ3_XXS `-b/-ub 2048 -c 131072`, `llama-bench -p 8192 -n 128 -r 2` pp8192 | 2346.75 / 2361.59 t/s | **2921.67 / 2932.00 t/s** | **+24 %** |
| same, tg128 | 51.00 / 50.99 t/s | 49.88 / 49.85 t/s | -2.2 % |
| dense Qwen3.8-27B Q8_0 `-b/-ub 2048`, pp8192 | 1890.40 / 1878.21 t/s | **2492.83 / 2503.74 t/s** | **+32 %** |
| same, tg128 | 18.98 t/s | 18.85 t/s | -0.7 % |
| Qwen4-35B-A3B UD-Q4_K_XL `-ncmoe 40 -c 32768`, prompt | 3141.8 t/s | **3789.3 t/s** | **+21 %** |
| same, generation | 73.9 t/s | 74.6 t/s | flat |

Greedy text was identical off/on on the Flash-Next 8K/31K/100K llama-cli prompts
(`b2942a391920` / `4e8c5b3d4d89` / `acd9f217ea61`) and the Qwen4 host-expert hash
(`657 chars sha=d249a7c570df`); no GPU faults.

### 3x R9700 `-sm layer` (untested by the PR)

| shape | off | on | delta |
|---|---:|---:|---:|
| Flash-Next IQ3_XXS `-b/-ub 2048 -c 131072`, pp8192 | 2478.34 / 2495.70 t/s | 2560.39 / 2572.34 t/s | +3 % |
| same, tg128 | 48.27 t/s | **38.43 / 40.07 t/s** | **-17..-20 %** |
| same, `llama-cli` 8K generation | 46.2 t/s | 38.5 t/s | -17 % |
| dense Qwen3.8-27B Q8_0, pp8192 / tg128 | 1997.03 / 2020.00 ; 17.70 | 2163.00 / 2165.00 ; 17.55 | +8 % / -1 % |
| Qwen4-35B-A3B UD-Q4_K_XL `-ncmoe 40`, prompt / gen | 3571.6 ; 58.1 | 3691.5 ; 58.3 | +3 % / flat |

Greedy text was identical on 8K/31K/100K prompts and the GPU journal was clean over the runs.  The 3-GPU
Flash-Next decode regression is recorded as `TODO` #512 and reported to the contributor; the switch stays
opt-in default OFF.

### Inert arms

One-device and 2-device `-sm tensor` arms print no activation census and read one hash; the 2-device `-sm layer`
default/`=0` print none and `=1` prints exactly one `(2 async device(s))` census; the 3-device `=1` prints
`(3 async device(s))` (gate 95).

## Validation on tree `27d7f748d03a372ec548be28810d4a78ae0e2851` (derived tip `c02a23451`, release `v20-96585a55b-r705`)

Whole-set clean `~/bin/build-llama-rocm` (`CLEAN=1`) rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151
(`halo`); `check-shlib-symbols.sh` 16/16 on all three; `check-gen-docs.sh` OK;
`check-offline-tests.sh` PASS (4 environment-exempt); `check-credit.sh --strict` PASS (67 handles / 274 rows /
0 debt); `check-numeric-policy.py` OK (109 rows); `gate-optional-build.sh` SKIP (0 optional); `validate-set.sh`
PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73
within 76, rung 0 unexplained / 0 moved / 1 new env, hub churn 0); canonical `gate-prefill-logits.sh`
**0.000000 / 100.000 %**; coherence 4B Q8_0 `111 chars sha=7e6229b260f6` (1-GPU layer and 3-GPU tensor), 9B
`116 chars sha=0fcee4c7c9cb` on `fingon`; MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`,
bf16 KV, `-b/-ub 1024`, pins, draft-mtp n3 vs none) `none == draft-mtp` all axes (R `8910 2410a21f3f75`,
P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`); `llama-batched-bench -npp 16 -ntg 32
-npl 1,4,8` (Qwen3.8-27B Q8_0, 3-GPU tensor, q8_0 KV) rc 0 (TG 32.47 / 143.38 / 228.14 t/s); gate 95
`gate-sched-defer-alloc.sh` PASS on 3x R9700 and 1-device PASS on `fingon`/`halo`; `gate-sched-prefetch.sh`
PASS (all sections, journal clean); `gate-two-lane-prefill.sh` PASS 15/15 (engaged text `86b7f9b5aa80`, journal
clean); GPU journals clean on all three boxes.
