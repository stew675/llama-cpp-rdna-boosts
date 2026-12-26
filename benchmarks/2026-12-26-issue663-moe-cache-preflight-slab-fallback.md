# Issue #663 -- auto MoE cache preflight re-run and AUTO slab creation-shortfall plain fallback

Date: 2026-12-26.  Blocks `0012`.  Release `v20-9c6a37dab-r652`, tree
`2969f5191612fd7475855990d8442451480469c4`.  No arithmetic change.

## Finding

Reporter `@zbldr`, 16 GiB `gfx1101` / RX 7800 XT, Qwen4-35B-A3B GSQ-RCO-IQ3_XXS with embedded
`draft-mtp` n_max=3, `-ncmoe 8 -lme auto` (no pinned host experts, no `--moe-cache-mib`).  Two stacked
checks disabled the expert cache and fell back to uncached host streaming:

1. **Load-time preflight vs derived draft reserve.**  `llama_model_load_from_file_impl()` charges the
   flat `LLAMA_MOE_CACHE_AUX_RESERVE_MIB_DEFAULT=3584` MiB when `load_mtp` is set, because the embedded
   MTP head's real reserve is only derived later by `common`.  Its decline set `g_enabled=false` and
   `g_preflight_disabled=true`; the `common` call with the real derived reserve then returned early on
   `if (!g_enabled)`, so the 3584 MiB decline survived.  The reporter saw the projected arena fail with
   `free 4666 - reserve 1024 - aux 3584 < floor 449.3` while the real reserve was `1501` MiB.
2. **Slab creation fit failure disabled the cache instead of a plain fallback.**  With the real aux,
   the slab could not be created (`free 3134 < reserve 1536 headroom + 1501 aux + 128 two chunks`,
   leaving 97 MiB); the AUTO path called `moe_cache_disable_streaming()` instead of taking the plain
   no-slab automatic arena.

## Fix (block `0012`)

* `moe_cache_preflight()` re-arms a decline it caused (`g_preflight_disabled`) when a later call has a
  strictly smaller aux reserve, and re-evaluates the floor; the accepting aux replaces the pessimistic
  high-water.  A same-aux call in the same preflight sweep (another device) and an operator or
  shared-pool disable still stay off.
* `ggml_cuda_slab` records `fit_failed` on the two creation-fit declines (reserve + two chunks, and the
  work buffer after the reserve), exposed as `ggml_cuda_slab_fit_failed()`.  The `declined` branch in
  `ggml-cuda.cu` lets an AUTO budget call `ggml_cuda_slab_plain_fallback_begin()` on `fit_failed` and
  run the plain no-slab automatic arena, logging `falling back to the plain (no-slab) path with the
  automatic raw expert-cache arena`.  `cache_unusable` (a creatable slab that cannot host work + the
  minimum arena, issue #136) still streams; explicit small budgets keep their bounded plain fallback.
* Gate 68 section G gains G6/G7 (`GGML_CUDA_SLAB_HEADROOM_MIB=999999`): the AUTO preflight stays on,
  the slab creation fit fails, and the run must log the plain fallback, keep `tables>0`, not stream, and
  read T0.

## Reproduction and measurement (gfx1201 / ROCm 10.2 unless noted)

Shape: Qwen3.6-35B-A3B UD-Q3_K_M (gfx1201) or IQ3_S (gfx1100), `gpu-ballast --leave-free 15.8`,
`-ngl 99 -c 65536 -b/-ub 512 -fa on -ncmoe 8 -lme auto --spec-type draft-mtp --spec-draft-n-max 3
--spec-draft-p-min 0`, pins `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`.

| arm | gfx1201 before fix | gfx1201 after fix |
|---|---|---|
| preflight | load-time `free 3076 - reserve 1024 - aux 3584` declines; derived 717 never re-runs | same warning, then `projected arena 1335.2 MiB (free 3076 - reserve 1024 - aux 716.8) >= floor 531.7; cache stays on` |
| slab | with `MOE_EXPERT_CACHE_AUX_RESERVE_MIB=717`: `FREE 1726 < reserve 2252` -> `moe_cache_disable_streaming` | `falling back to the plain (no-slab) path with the automatic raw expert-cache arena` |
| cache / text | cache off (`tables=0`), streaming | `tables=24`, arena 165.4 MiB; greedy `73 chars sha=86b7f9b5aa80` == `MOE_EXPERT_CACHE_MIB=0` |
| draft generation | 90.4 t/s (cache off) | 135.2 t/s (+49.5 %) |

On gfx1100 (`fingon`) the same shape confirms the derived-aux re-accept (`projected arena 2735.2 >=
floor 482.0`); `GGML_CUDA_SLAB_HEADROOM_MIB=999999` forces the AUTO plain fallback (`tables=120`) while
`GGML_CUDA_SLAB_MIN_ARENA_MIB=999999` still logs the streaming fallback.

## Validation

`scripts/validate-set.sh` PASS (strict 21/21, tree `2969f5191612fd7475855990d8442451480469c4`, rung 0
unexplained, closure 9 within ratchet 32, block syntax 74 within 76, hub churn 0, credit 0 debt); whole-set
`all` build rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); gate **68**
`gate-moe-cache-cli.sh` PASS including G6/G7; gate **78** `gate-moe-sizing.sh` PASS (`7a8734a9f1a6`);
canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, GPU journal clean);
`check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` PASS; `check-credit.sh` PASS; coherence Qwen3.5-4B
Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; gfx1100 9B coherence `116 chars
sha=0fcee4c7c9cb`; gfx1151 4B coherence `111 chars sha=7e6229b260f6`.
