# PR #692 resolution -- Meta scratch views must not rotate the compute containers (r699, 2026-12-30)

**Outcome:** accepted and integrated into existing blocks `0019` + `0016` by last-touch ownership.
No block added, renumbered or retired; no new CLI option, `#define`, environment variable or `TODO`.  The PR is
merged into `main` for the formal merged-PR acknowledgement (`Merge pull request #692 from
briansp2020/wip/park-views-r695`), and the submission directory is preserved here whole (no stub).

## What the PR proposed

One condition in `ggml/src/ggml-backend-meta.cpp` (`ggml_backend_meta_buffer_init_tensor()`): a scratch-view
`init_tensor()` (the container `llama_kv_cache::park_move()` uses for its external KV views, issue #232) must not
advance `stc_compute_index[g_meta_view_slot] = stc_compute_index_next[g_meta_view_slot]`.

The reported failure: `-sm tensor` on two GPUs with host experts (`-n-cpu-moe 48 --host-experts pool`, Flash-Next
UD-IQ4_XS, `-c 262144 -b/-ub 4096`, q8_0 KV, MTP draft, 4 unified slots) aborts during concurrent long prompts with
`ggml/src/ggml-backend-meta.cpp:4806: GGML_ASSERT(bcj.nodes[i]) failed`.  Their framing: when a new request
launches, `compact_solo_slot()` / parking moves the KV of the still-reading request through `park_move`; the views
go to the scratch container, but `init_tensor` still advances the graph-generation index.  A graph reused afterwards
(its split uid renewed by the host-expert identity answer changing, e.g. a slab eviction) rebuilds from its views
in the new container and no longer finds the old nodes.

Contributor measurements: r695 2 tries / 1 abort, r695 + patch 6/6 clean; their r694-based build 4 tries / 2
aborts, + patch 4/4 clean; the patch applies to r697 tree `b8c71b8eebfc` and produces `96713e81b3d7`.

## Independent assessment

**The mechanism is exact and reproduced deterministically; the PR is sound and needed only small polish.**

The state machine in `ggml_backend_meta_buffer_init_tensor()` is: after a graph compute the pair reads
`index = 0, next = 1`; the next graph build enters `init_tensor`, copies `index = next`, and registers its views in
the new container; `graph_compute` then flips `next = index ^ 1` and resets the container it will use next time.
A scratch view created between computes is not part of any graph build, yet the unconditional copy rotated
`index` to `next`: the live graph's views stayed in the old container while the next `graph_compute` (whenever its
uid is renewed, or uid 0) reset that old container and resolved nodes in the empty one.

Reproduction here (tree `cdcbf074a23b512195f097a2cd8611a6aee6c538` candidate tree; pre-fix r698 tree
`c30d3940cdb851deff81baa6ac8f6ba10e88c308`): a new case `scratch-view-keeps-graph-views` in
`tests/test-backend-meta-plan.cpp` computes a small CPU-only Meta-over-CPU graph, creates an external scratch view
of a tensor in the graph's compute buffer with `ggml_backend_meta_set_scratch_views(true)` /
`ggml_backend_view_init()` / `ggml_backend_meta_reset_scratch_views()` / `false`, then computes the same graph
again.  On the pre-fix code it aborts at exactly
`ggml/src/ggml-backend-meta.cpp:4806: GGML_ASSERT(bcj.nodes[i]) failed`; with the PR condition it passes (33/33
cases, 0 failures).  No GPU or model is needed for the oracle.

The contributor's exact two-R9700 server arm was not re-run locally: the box has the full 94 GB STEW675 IQ4_NL
Flash-Next model but only shard 4 of the shared UD-IQ4_XS file, and the supplied server logs (`logs/abort-r695.txt`,
`logs/tries.txt`) already show the exact assert/backtrace and the timing-dependent eviction (`moe_cache_evict_slab_range:
evicted ... table(s) stood down`) immediately before it.  Local server attempts with the 33 GB Qwen4 Q4_K_M model
confirmed the parking/compaction path is reached under `-sm tensor --n-cpu-moe 40 --host-experts pool` (park moves,
solo compaction) but could not force the identity-answer toggle without real slab evictions; the deterministic unit
test covers the exact container transition instead.

**Adaptations made here:**

1. The PR's comment was rewritten to name the actual failure state (a live graph's registration dropped; a reused or
   uid-renewed graph resolves in the empty container and hits `GGML_ASSERT(bcj.nodes[i])`).
2. Added the `scratch-view-keeps-graph-views` regression case to `tests/test-backend-meta-plan.cpp` (owned by block
   `0016`; `test-backend-meta-plan` is already a required offline test).
3. Folded `ggml/src/ggml-backend-meta.cpp` into block `0019` (last official block touching it; the temporary `0300`
   was reversed before the fold and replayed unchanged on top, so no promoted line lands in `0300`).

## Integration

Merged PR #692 into `main` (`d46b21ba`), moved `wip/park-views-r695/` whole to this archive directory, and folded
the source changes with `scripts/fold-into-blocks.py --fix-whitespace` onto the official r698 chain (`base`
`96585a55b`, old official tip `8e5ee3251`, new official tree `d892de266764e9d8639800ba2481df82cf037176`), then
replayed `0300` unchanged on top to reach tree `cdcbf074a23b512195f097a2cd8611a6aee6c538` (derived tip
`23e5d2065`, matching the candidate tree byte for byte):

| block | file | change |
|---|---|---|
| `0016` | `tests/test-backend-meta-plan.cpp` | `scratch-view-keeps-graph-views` regression case (33/33) |
| `0019` | `ggml/src/ggml-backend-meta.cpp` | skip the `stc_compute_index` rotation for `g_meta_scratch_views` |

Patches regenerated with `make-patches.sh`; `release.json` derived as `v20-96585a55b-r699` (base `96585a55b`,
tree `cdcbf074a23b512195f097a2cd8611a6aee6c538`, derived tip `23e5d2065`, 20 official + `0300` = 21 default
blocks, 0 optional).

## Validation on tree `cdcbf074a23b512195f097a2cd8611a6aee6c538` (derived tip `23e5d2065`)

- `scripts/validate-set.sh` **PASS** -- strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17
  within ratchet 32, block syntax 73 within 76, rung reconciliation 0 unexplained / 0 moved / 0 new, hub churn 0,
  credit 67 handles / 269 rows / 0 debt, numeric register 97 rows.
- `check-credit.sh --strict` PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh`
  PASS (4 environment-exempt; `test-backend-meta-plan` 33/33 including the new case); `gate-optional-build.sh` SKIP.
- Whole-set clean `~/bin/build-llama-rocm` (`CLEAN=1`) rc 0 at the new tree.
- Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; coherence Qwen3.5-4B Q8_0 `111 chars
  sha=7e6229b260f6` (1 GPU and 3-GPU `-sm tensor`).
- `gate-meta-slot.sh` **PASS** -- plain / `draft-mtp` fused / `draft-mtp` chain all `568 chars
  sha=50ef4385ff0b`, pre-fix role-slot arm diverges (`547 chars sha=a3165603391a`), GPU journal clean.
- `gate-park-idle-slots.sh` **PASS** -- 8 park moves + 6 unpark moves traced, post-concurrency solo compaction
  traced, park == lazyoff on A/B/C/D/E, GPU journal clean.
- MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3
  vs none): `none == draft-mtp` all axes (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`,
  K `2167 5ebd156073f6`); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` (Qwen3.8-27B Q8_0, 3-GPU tensor,
  q8_0 KV) rc 0.
- `check-gpu-faults.sh --since "2026-12-30 08:45:00"` clean.
- Cross-arch gfx1100/gfx1151 builds/coherence were not run (`fingon` and `halo` unavailable); the change is
  host-side Meta-buffer bookkeeping plus a CPU-only test.

## Records

`patches/README.md` 261230.006; `INVARIANTS.md` r699; `CONTRIBUTORS.md` PR #692; `MANIFESTS.md` r699 row;
`WORKLOG.md` 261230.006/.007; `benchmarks/2026-12-30-pr692-park-views-meta.md`; this resolution and the PR's
original patch/logs preserved here.
