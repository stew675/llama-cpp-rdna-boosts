# 2026-12-30 -- PR #692: scratch views must not rotate the Meta compute containers (r699)

Contributor PR #692 (`@briansp2020`, `register`) fixes a server abort (`GGML_ASSERT(bcj.nodes[i])`) under
`-sm tensor` with host experts when a KV move creates scratch views between graph evals.  Accepted and folded into
existing blocks `0019` + `0016` by last-touch ownership; no block added/renumbered; submission archived at
`archive/work/pr-692-park-views-r695/`.

## Claims and independent reproduction (gfx1201, ROCm 10.2)

| claim | contributor evidence | delivery reproduction / result |
|---|---|---|
| a scratch view's `init_tensor` rotated `stc_compute_index`, breaking a reused/rebuilt graph | r695 2 tries / 1 abort, +patch 6/6 clean; their r694 build 4/2 -> 4/0; log shows `moe_cache_evict_slab_range` before `GGML_ASSERT(bcj.nodes[i])` at `ggml-backend-meta.cpp:4806` | deterministic CPU-only case `scratch-view-keeps-graph-views` in `tests/test-backend-meta-plan.cpp`: **pre-fix r698 aborts at exactly line 4806 `GGML_ASSERT(bcj.nodes[i])`**; fixed tree PASS 33/33 with 0 failures.  No GPU/model required. |
| the fix is one condition in `ggml_backend_meta_buffer_init_tensor()` | `if (!g_meta_scratch_views) stc_compute_index[...] = stc_compute_index_next[...]` | applied with a corrected comment; scratch views register in `stc_scratch` without rotating the pair, while normal graph-build views keep the existing rotation |

The contributor's exact two-R9700 Flash-Next UD-IQ4_XS server arm was not re-run here: the local tree has the full
STEW675 IQ4_NL model but only shard 4 of the shared UD-IQ4_XS file.  The abort path is timing/eviction-dependent;
the unit case pins the container transition directly.

## Delivered changes (tree `cdcbf074a23b512195f097a2cd8611a6aee6c538`, tip `23e5d2065`)

* `ggml/src/ggml-backend-meta.cpp` (`0019`): do not advance `stc_compute_index[g_meta_view_slot]` when
  `g_meta_scratch_views` is set.
* `tests/test-backend-meta-plan.cpp` (`0016`): `scratch-view-keeps-graph-views` -- compute, create/reset one
  scratch view of a tensor in the graph's compute buffer, compute the same graph again; pre-fix aborts at
  `GGML_ASSERT(bcj.nodes[i])`, fixed passes.

## Release validation (tree `cdcbf074a23b512195f097a2cd8611a6aee6c538`)

`validate-set.sh` PASS (strict 21/21, whitespace, closure 17/32, syntax 73/76, rung 0 unexplained / 0 moved /
0 new, hub churn 0, credit 67 handles / 269 rows / 0 debt, numeric 97 rows, tree match); `check-credit.sh --strict`
PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt,
`test-backend-meta-plan` 33/33); `gate-optional-build.sh` SKIP; clean `~/bin/build-llama-rocm` (`CLEAN=1`) rc 0;
canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6`
(1 GPU and 3-GPU tensor); `gate-meta-slot.sh` PASS (plain/fused/chain `568 chars sha=50ef4385ff0b`, role control
`547 chars sha=a3165603391a`); `gate-park-idle-slots.sh` PASS (8 park + 6 unpark moves, solo compaction, A-D/E
text equality, journal clean); MTP four-axis Protocol A `none == draft-mtp` all axes (R `8910 2410a21f3f75`,
P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`); `llama-batched-bench -npl 1,4,8` rc 0;
GPU journal clean since 08:45.  Cross-arch gfx1100/gfx1151 builds/coherence not run (`fingon` and `halo`
unavailable).
