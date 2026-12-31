# slab-draft-aux-reserve — RESOLUTION (closed 2026-12-31, r711)

**Status: FIXED and archived.**  The campaign opened 2026-11-14 (the 2.4 GiB VRAM accounting error in the
movable-boundary slab's draft reserve) is fixed in the existing delivery block `0019`, folded by last-touch
with `scripts/fold-into-blocks.py --fix-whitespace` (no block added/renumbered/retired, `0300` unchanged, no
new env var, option, `#define`, TODO or numeric-default row).  Campaign record moved whole from
`wip/slab-draft-aux-reserve/` to this directory (no stub left).

## The defect

`ggml_cuda_slab_set_aux_reserve()` was written by *every* preflight that returned "cache on", so the slab's
reserve was whatever the LAST call carried.  The target model load and a separate draft model with
host-resident experts (`--spec-draft-cpu-moe`) both preflight with the flat, weights-inclusive
`LLAMA_MOE_CACHE_AUX_RESERVE_MIB_DEFAULT` (3 584 MiB), while `common` derives the correct target+draft
CONTEXT reserve (the draft's weights were loaded before the slab and are already measured from free VRAM).
Because the separate draft model loads after `common`'s derived call, its own preflight overwrote the derived
value with 3 584 MiB and the arena lost the difference.

## The fix (option a: writer identity, authoritative derived reserve)

- `llama_model_moe_cache_preflight_derived(model, aux)` (`src/llama-ext.h`, `src/llama-model.cpp`) is the
  derived/authoritative entry point; `common/common.cpp` now calls it with the target+draft context reserve.
  The existing `llama_model_moe_cache_preflight()` remains non-derived for the model-load fallback and API
  users.
- `ggml_backend_dev_moe_cache_preflight_derived()` (`ggml/include/ggml-ext.h`, `ggml/src/ggml-backend.cpp`)
  forwards to a new optional backend iface callback (`ggml/src/ggml-backend-impl.h`, APPENDED at the very end
  so existing positional initializers are zero-initialized); backends without it fall back to the plain
  preflight.
- `ggml/src/ggml-cuda/ggml-cuda.cu` passes `aux_derived` into
  `ggml_cuda_slab_set_aux_reserve(bytes, derived)` (`ggml/src/ggml-cuda/ggml-cuda-vmm.h`,
  `ggml-cuda-slab.cu`).  Once a derived value has been recorded (`g_slab_aux_reserve_derived`), a later
  non-derived write is ignored; a derived call always updates (a second load or server wake may derive a
  different reserve).
- The `moe_cache_preflight` latch and `g_preflight_aux` max are untouched: the floor re-check still re-runs
  when the aux grows, a `--spec-draft-kv-window`/smaller derived aux is still accepted, and the completeness
  gate's max is unchanged.

All nine changed files are owned by block `0019` (`common/common.cpp`, `ggml/include/ggml-ext.h`,
`ggml/src/ggml-backend-impl.h`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`,
`ggml/src/ggml-cuda/ggml-cuda-slab.cu`, `ggml/src/ggml-cuda/ggml-cuda-vmm.h`, `src/llama-ext.h`,
`src/llama-model.cpp`); `ggml-ext.h`, `ggml-cuda-slab.cu` and `ggml-cuda-vmm.h` were deferred to `0019`
explicitly so declaration, setter signature and call sites land in one rung.

## Measured result

| box / config | pre-fix | post-fix |
|---|---|---|
| gfx1201 (soar), 1× R9700, Qwen3.8-Flash-Next GSQ-RCO-IQ3_S + `mtp-...-Q4_K_M`, `-c 32768 -b/-ub 2048 --n-cpu-moe 48 --spec-draft-cpu-moe --spec-draft-n-max 3`, `GGML_CUDA_SLAB_HEADROOM_MIB=1280`, `MOE_EXPERT_HEATMAP=load`, 1 GPU | `SLAB_INIT aux=3.50 GiB` (derived line said 684 MiB), arena **21077.3 MiB** (43.9 %) | `SLAB_INIT aux=0.67 GiB`, arena **23887.6 MiB** (49.8 %) — exactly the `MOE_EXPERT_CACHE_AUX_RESERVE_MIB=684` workaround arm, +2810.3 MiB |
| gfx1100 (fingon), 1× 7900 XTX 24 GiB, Qwen3.8-Flash-Next GSQ-IQ3_XXS + `mtp-...-Q8_0`, `-c 80000 --n-cpu-moe 48 --spec-draft-cpu-moe`, headroom 1280 | (bug: flat 3584 MiB) | derived 967 MiB (263 kv + 512 compute + 192 slack; 2647 weights excluded), `SLAB_INIT aux=0.94 GiB`, arena **14867.3 MiB** (36.3 %) |
| gfx1201, no-draft / device-draft arms | — | no-draft `aux=0`; device-draft `aux=0.67 GiB`, arena 22201.4 MiB unchanged |

Purity: same-seed greedy text on `prompts/reasoning.txt`, 32 tokens, `--temp 0 --seed 42`, no `-lv`:
pre-fix no-draft / device-draft / host-draft = post-fix all **`668 chars sha=462259bcfbc8`**.  On the
gfx1100 box the host-draft start completed with the derived `aux=0.94 GiB` and no fault.  On halo (gfx1151
APU) the whole-set build, `check-shlib-symbols.sh` 16/16, 4B Q8_0 coherence (`100 chars sha=1c5d32ac537d`)
and `gate-uma-experts.sh --quick --no-ram` **55 checks / 0 failures** passed.

## Gates and placement

Folded onto r710 (`base` `96585a55b`, old tip `5bd421d39`) -> tree
`a0ae2727969025a4e8f4adddc2b3b0dce5614ce2`, derived tip `3fbdec9e1`, release `v20-96585a55b-r711`.
`validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within
ratchet 32, block syntax 73 within 76, rung reconciliation 0 unexplained / 0 moved / 0 new, hub-header
churn 0, credit 67 handles / 276 rows / 0 debt, numeric register 110 rows); `check-gen-docs.sh` OK;
`check-offline-tests.sh` PASS (4 environment-exempt); whole-set `all` builds rc 0 on gfx1201 (`soar`),
gfx1100 (`fingon`) and gfx1151 (`halo`); `check-shlib-symbols.sh` 16/16 on all three; canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-host-pool.sh` **64/64**
(`156 chars sha=83d058e8af9c`); `gate-host-expert-text.sh` 3/3 (`337 chars sha=bed4f0c88454`);
`gate-uma-experts.sh --quick --no-ram` 55/0 on halo; GPU journals clean.  The campaign harness's own
`results.jsonl` (21 pre-fix runs) is preserved here; its 2000-token throughput comparison was not
re-run on the fixed tree (the 32-token text/hash and the SLAB_INIT/arena census are the acceptance
instruments for an accounting fix).

## Records

`WORKLOG.md` 261231.008; `INVARIANTS.md` r711; `patches/README.md` 261231.008; `MANIFESTS.md` r711 row;
`wip/CAMPAIGNS.md` archived note; `wiki/QFN-Memory-Usage*.md` links updated.  Release actions
(tag/push, fork refresh, GitHub Release, container verify) are owed pending maintainer approval.
