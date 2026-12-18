# Issue #562: multi-arch / tensor-split draft graph-reuse regression

**Status: RESOLVED and released in `v20-c4b6890f8-r563` (2026-12-18).**
Tag `v20-c4b6890f8-r563`, tree `f497881ae5457e10fcedc0f1cc381b008ab26ca2`, fork tip `41ee00549`,
container images verified 6/6 (`sha256:ca513ceca109`, module covers all 11 image architectures),
issue #562 answered and closed.  Fix applies to both shape A fat multi-arch and shape B per-arch + multi-ar builds;
no configuration or build changes are needed.
Issue: <https://github.com/stew675/llama-cpp-rdna-boosts/issues/562>

## Symptom

`draft-mtp` + `ngram-mod` on a 2-device `-sm tensor` split regressed r545 -> r559 on both chat (~1.7x
ms/target-forward) and copy (~1.2x). The extra cost was a fixed ~12-13 ms per target forward pass,
independent of verify width, and the r555/r556 MMB/MOE opt-ins did not recover it.

## Root cause

1. HOP-11 (`d316259b1`, carried at r546) shares the target and draft compute-buffer pool:
   `llama_context::sched_shared_parent()` creates the draft scheduler with
   `ggml_backend_sched_new_child()`, and `ggml_gallocr_alloc_graph()` resets the shared buffers on every
   new allocation.
2. `ggml_vbuffer_has_reset()` treats any buffer `.reset` callback as state-freeing and increments
   `pool->gen`, invalidating every other scheduler's graph.
3. The **Meta** compute buffer used by `-sm tensor` always advertises `.reset =
   ggml_backend_meta_buffer_reset` (it clears runtime `partial_sync_state`). Simple CUDA buffers have
   `.reset = NULL`.
4. Target and draft alternately allocate, so each one always invalidates the other's graph.
   `graphs reused = 0`; the full graph build + scheduler split + allocation runs on every forward pass.

This affects **homogeneous** multi-GPU `-sm tensor` splits too (the test box is 2x gfx1201), not only
mixed-architecture pairs. Single GPU and `-sm layer` do not take this path.

## Fix

`llama_context::sched_shared_parent()` (block `0000`, `src/llama-context.cpp`) now declines HOP-11
compute-buffer sharing when any backend of the split is the Meta device type. The draft falls back to its
own compute buffer (the r545/unshared layout), and both contexts retain graph reuse. No new env var and no
block added or renumbered.

## Measured on gfx1201 (homogeneous 2x R9700, ROCm 10.2)

Model: Qwen4-35B-A3B UD-Q4_K_XL, `-sm tensor -fa on -c 8192 -b 2048 -ub 2048 -ctk q8_0 -ctv q8_0
--spec-type draft-mtp --spec-draft-n-max 3`, 128 generated tokens, `ROCBLAS_USE_HIPBLASLT=0`.

| arm | Generation | `-lv 4` |
|---|---:|---|
| r562 default (pre-fix) | 121.9 t/s | `graphs reused = 0` |
| r562 `LLAMA_SHARE_COMPUTE_BUFFERS=0` | 162.9 t/s | `graphs reused = 10` |
| fixed default | 162.6 t/s | `graphs reused = 10`, logs `the split uses the Meta backend, not sharing its compute buffers` |

Controls: 1 GPU pre-fix `graphs reused = 10`; `-sm layer` pre-fix `graphs reused = 10`.

## Validation on the fixed tree

- Coherence Qwen3.5-4B Q8_0 seed 42, 3 devices `-sm tensor`: n20 `1c5d32ac537d`, n24 `7e6229b260f6`.
- `gate-prefill-logits.sh`: PASS 0.000017 / 99.922 %.
- `gate-mtp-dev-rows.sh`: PASS (`ef279d67a708`, acceptance 84/126).
- `gate-spec-purity.sh`: PASS (plain == draft-mtp on both caches, 3-device `-sm tensor`, width probe maxdiff 0).
- `gate-meta-slot.sh`: PASS (plain == mtp == chain, role non-vacuity diverges).
- `check-shlib-symbols.sh`: 16/16 OK; `check-gen-docs.sh`: OK; whole-set `all` build: rc 0.
- Logs: `logs/` (including `fork-refresh-r563.log` and `verify-containers-r563.log`).

## Follow-ups (not code in this change)

- MMB per-arch env asymmetry (issue #562 section 1): per-device defaults already compose; env overrides are
  process-wide. Also `GGML_CUDA_MMB_DENSE=1` can route RDNA4 `IQ4_XS` through the generic BF16 dense tile;
  documentation says RDNA4's dense set is unaffected. Decide whether to gate that or add per-arch syntax.
- Shape B / true mixed-pair runtime validation needs a gfx1100 card or a remote box. Shape B builds can
  be exercised locally with `ARCHES="gfx1201"` or `ARCHES="gfx1201 gfx1100" SKIP_VERIFY=1`; the fix itself
  is in the shared `llama-context`/Meta path used by both shapes.
