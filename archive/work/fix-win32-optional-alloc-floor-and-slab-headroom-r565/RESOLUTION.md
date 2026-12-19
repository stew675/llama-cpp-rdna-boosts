# PR #569 — resolved: FOLDED into blocks `0001` + `0012` + `0019` at r572, widened to Linux slab-inactive at review

The submission (`wip/fix-win32-optional-alloc-floor-and-slab-headroom-r565/` in PR #569,
`@zhq445078388`) was assessed and **accepted**, with its slab-inactive free-VRAM floor and its H2D bound
accounting widened from Windows-only to every HIP build so Linux gains the same protection on dense models,
declined slabs and `GGML_CUDA_SLAB=0`; the scheduler `pipe_n_host` reset was already OS-independent.

| what | where |
|---|---|
| block note | `patches/README.md` 261219.015 amendment + blocks `0001`/`0012`/`0019` |
| contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #569, `register`) |
| docs | `ENVIRONMENT.md` §1.3 (`GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB`, updated `..._MAX_FREE_PCT`), `DIAGNOSTIC.md` §1.3 (`GGML_CUDA_WDDM_FREE`) |
| engineering facts | `INVARIANTS.md` r572 |
| release record | `WORKLOG.md` 261219.015 |

## What was submitted

1. `common-context.cuh`: `optional_alloc_within_free_cap()` takes the incremental request `alloc_bytes` and adds a
   free-VRAM floor when the slab is inactive (initially `_WIN32 && GGML_USE_HIP`): `GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB`
   (default 768 MiB, auto-raised by `GGML_CUDA_LOW_FREE_MIB + 256` / `GGML_CUDA_MIN_FREE_MIB`, disabled by `0` or
   `GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT=0`), covering `fattn_stage_try_get`, `h2d_stage_buffer` and `h2d_scratch`;
   `h2d_scratch` is routed through the cap.
2. `ggml-cuda.cu` and `ggml-cuda-moe-cache-hooks.cu`: both `--fit` slab hooks treat unset and explicit
   `GGML_CUDA_SLAB=0` identically on Windows HIP and use `ggml_cuda_slab_configured()` on Linux HIP (old values).
3. `ggml-backend.cpp`: reset `sched->pipe_n_host = 0` at `ggml_backend_sched_pipe_begin()` split-scan entry.

## Review widening (Linux benefit)

- **Slab-inactive floor now applies on all HIP**: guard changed from `_WIN32 && GGML_USE_HIP` to `GGML_USE_HIP`;
  helper renamed `optional_alloc_min_free_bytes`, warning text generic.  On Linux the slab is not armed for a
  dense model, can be declined, or is off with `GGML_CUDA_SLAB=0`; the same optional transients could drain VRAM
  there.  Verified with `GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB=999999999` on a dense `Qwen3.5-4B-Q8_0` prefill:
  the refusal line `... (slab-inactive free-VRAM floor ...). The caller falls back.` fires and the run completes
  with the same greedy text.
- **`h2d_stage_bound` static reserve omitted on Linux when the slab is inactive**: with the live floor covering
  H2D allocations the static worst-case reserve is redundant; `GGML_CUDA_SLAB=0` no longer adds the +6144 MiB/GPU
  compute-projection jump on Linux (`llama-fit-params` Qwen4 Q8_0 `-ncmoe 18`: compute 6625/8163 → 481/2019 MiB,
  matching unset; slab headroom still follows `ggml_cuda_slab_configured()`, so margins are 1024/3667 vs 1664/4307).
- **`pipe_n_host` reset** is OS-independent and already covers Linux slab-G4 refusals and consecutive wide graphs.
- `h2d_scratch` under the existing slab-active 50 % cap already applies on Linux.

**Block-placement correction:** the PR body named `0001` + `0007` + `0012` + `0019`.  All `common-context.cuh`
hunks land in block `0012` (the current lines and the changed signature callers stay in one rung), the two fit
hooks in block `0001`, the scheduler reset in block `0019`.  Closure stays 0, syntax 66 unchanged.

## What the fold did

- Folded into blocks `0001` + `0012` + `0019` with the Linux widening; blocks replayed strictly and tip tree
  verified.
- Docs: `GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB` added and `GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT` updated in
  `ENVIRONMENT.md` §1.3; `GGML_CUDA_WDDM_FREE` updated in `DIAGNOSTIC.md` §1.3 with the local-budget clamp.
- Linux verification: full `all` build, coherence (dense 4B `1c5d32ac537d`; host-expert pinned arms identical),
  `gate-host-pool` 61/61, `gate-stage-keepup` PASS (all sections incl. E/F/G), `gate-fit-staging` PASS,
  `gate-kv-window-split` PASS, `gate-two-lane-prefill` 15/15, `gate-host-expert-text --quick` PASS, canonical
  `gate-prefill-logits` 0.000017 / 99.922 %, `validate-set` PASS; Linux-enabled branch of `common-context.cuh`
  exercised; Windows-target parse checks: `ggml-cuda.cu` only the two pre-existing `_putenv_s` errors,
  `ggml-cuda-moe-cache-hooks.cu` rc 0, `wddm-mem.cu` rc 0 with minimal Windows stubs.  The contributor's
  Windows 11 / 2x R9700 arms remain theirs.
