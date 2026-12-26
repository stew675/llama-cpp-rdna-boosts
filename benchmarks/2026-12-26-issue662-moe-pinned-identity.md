# Issue #662 -- mixed type-pinned host experts in a small arena (r651)

Date: 2026-12-26.  Tree: `0408db67dddcf4c9c552c142a50fc41fafd1fc0c` (release r651, block `0012`).
Box: gfx1201 (R9700, 32 GB), ROCm 10.2, `ROCBLAS_USE_HIPBLASLT=0`.

## Mechanism reproduction

The reporter's Q8_K_XL host set mixes four 546.8 MiB NVFP4 layers (16-19) with four 1944 MiB
BF16 layers (20-23): the BF16 tables are type-pinned (`need_full`, issue #471), so they are
identity or uncached, never partial.  The r627 non-cliff fallback deducted all pinned bytes from
the eligible layers' slab budget; when the pinned set dominated the slab the NVFP4 layers were
shrunk from full identity to a partial remap or 0 slots.

Reproduced on Inkling-2-Mini Q8_0 (`-ncmoe 8`, 16-token prompt) with the slab arena capped via
`GGML_CUDA_SLAB_RESERVE_MIB=9247` and layers 20-23 forced through the `need_full` path in a
scratch build (the production code change only moves the planner policy):

| arm | plan | decode t/s |
|---|---|---:|
| default (pre-fix) | `non-cliff ... slots min/max=0/0, zero_layers=4` | 17.9 |
| `MOE_EXPERT_CACHE_NONCLIFF=0` | `identity-aware placement: 3 of 4 layers FULL, 1 dropped` | 24.7 |
| default (r651 fix) | same 3 of 4 full identity plan | matches NONCLIFF=0 |

With `GGML_CUDA_SLAB_RESERVE_MIB=8500` (all four eligible layers full) default and NONCLIFF=0
both read the same full-identity plan after the fix (4.9 t/s in this synthetic all-host case);
they diverged pre-fix.

## Looped-layer alias fix

Inkling-2-Mini Q8_0 is `inkling2_loop` (24 physical layers, core 6..17 repeated 3 times); host
layers 16-17 are revisited at virtual cache slots 34-35/46-47.  Pre-fix `alias_find_checked`
compared the op's virtual layer 34 with the table's physical layer 16, refusing the alias and
running `moe_cache_repair_copy` (whole-table host refill) every prefill ubatch and decode fusion.

Config: `-ncmoe 8 -c 16384 -fa on`, explicit `MOE_EXPERT_CACHE_MIB=2187`,
`MOE_EXPERT_HEATMAP_DIR` fresh, 605-token prompt, 32 generated tokens:

| metric | pre-fix | r651 |
|---|---:|---:|
| `moe_cache_repair_copy` lines | 48 | 0 |
| take-over promises | `broken=48 repaired=48` | `broken=0 repaired=0` |
| prefill t/s | 353.9 | 413.1 |
| decode t/s (32 tokens) | 5.4 | 26.6 |

Greedy text cache-on vs cache-off: `68 chars sha=e7c281cdfdd9` both.

## Validation on r651

- `scripts/validate-set.sh` PASS; tree `0408db67dddcf4c9c552c142a50fc41fafd1fc0c`.
- Gate 78 `gate-moe-sizing.sh` PASS (`7a8734a9f1a6` across four arms).
- Gate 34 `gate-moe-promise.sh` PASS (`c16ca3874bc2`, 120/120 repaired).
- Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**, GPU journal clean.
- Coherence Qwen3.5-4B Q8_0 `100 chars sha=1c5d32ac537d` (1 GPU and 3-GPU `-sm tensor`);
  gfx1100 (`fingon`) 9B `101 chars sha=aa6691ba9089`; gfx1151 (`halo`) 4B `100 chars sha=1c5d32ac537d`.
- Whole-set `all` build rc 0 on gfx1201, gfx1100 and gfx1151.
