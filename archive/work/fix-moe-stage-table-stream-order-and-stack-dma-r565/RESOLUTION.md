# PR #568 — resolved: FOLDED into block `0012` at r575

The submission (`wip/fix-moe-stage-table-stream-order-and-stack-dma-r565/` in PR #568, `@zhq445078388`) was
assessed and **accepted** on its three-hazard diagnosis and fix: `B4a`, `B4b` and `D-STACK` in
`moe_cache_stage_table`.  No code adjustment was required; the fold corrects the block placement only.

| what | where |
|---|---|
| block note | `patches/README.md` 261219.021 amendment + block `0012` |
| contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #568, `register`) |
| engineering facts | `INVARIANTS.md` r575 |
| release record | `WORKLOG.md` 261219.021 |

## What was submitted

One file, +53 / -32 (`ggml/src/ggml-cuda/moe-expert-cache.cu`), patch SHA-256
`be0487d446d55df544a2e64a2874ced84191972ebde0d29ecb1cedeb7b752cc9` (byte-identical to the `.AS-SUBMITTED` file
here; applies cleanly to the r574 tree with a 76-line offset).

- `B4a` / `B4b`: the pooled hybrid and pooled two-tier staging branches read `t.arena` / the pool alias on
  `copy_stream` without recording and waiting on `order_event` against the compute stream, so a decode admission's
  arena fills or a `pool_sink` D2H demotion between prefill ubatches could race the staging copy.  The pinned branch
  already had the `g_write_seq`-gated barrier; the pooled branches returned without it.
- `D-STACK`: the pooled hybrid branch passed `prs_new.data()` (stack `std::vector`) to async
  `cudaMemcpyAsync(t.prs_dev, ...)` and destroyed the source on return; it also uploaded an all-`-1` map and launched
  a no-op staging kernel when `n_arena == 0`.

## Assessment and accuracy notes

The core diagnosis and fix are real and correct.  `ensure_ordered()` records `order_event` on `compute_stream` and
waits on `copy_stream` whenever `g_write_seq` has advanced, keeps the `ordered_valid[]`/`ordered_seq[]` fast path
under `g_mutex`, and returns `false` without advancing the cached seq on a CUDA error.  It is called before the
hybrid arena kernel (`if (n_arena > 0)`), before the two-tier per-expert loop/batch kernel (after
`stage_span_fill`'s H2D issues), and in the pinned branch in place of the inline check.

Accuracy notes from review (no code change needed):

- On a full-coverage pool mirror the hybrid branch's host-run DMAs read the mirror (`pool->base_dev`), which is
  host memory filled by CPU placement reads and whose exchange is inert (`pool_sink_active()` is false when
  `slots >= n_experts`).  The ordering is therefore required specifically before the arena kernel; the submission's
  wording is conservative rather than wrong.
- The stack-local async source is an API lifetime violation even where a driver stages pageable copies
  synchronously (no tear was reproduced on this Linux/ROCm line); the persistent `t.prs_host` is the correct shape
  and matches the two-tier/pinned branches.
- The submission's upstream-delta analysis ends at r565.  The hazard is still present on the r574 tree, and the
  r566/r567 folds in the same file did not change `moe_cache_stage_table`'s pooled paths; the patch applies cleanly
  (the only delta is a 76-line offset plus the three block-`0016` `t.prs_gen = g_write_seq.load()` lines inside the
  function, which the hoisted `seq` supersedes).

## Block-placement correction

The submission named blocks `0008` + `0012`.  The fold lands entirely in block `0012` (where the pooled staging
branches live, matching the PR #567 fold convention for `moe-expert-cache.cu`), and block `0016` drops the three
`t.prs_gen = g_write_seq.load()` lines that the hoisted `seq` replaces.  No block added or renumbered; closure stays
0, syntax stays 66 == ratchet, and rung reconciliation reports 0 unexplained / 0 new.

## Verification on the r575 tree (gfx1201, ROCm 10.2)

Whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, tree
`113879973a68a66ea3d823c691d81bafb13f08c7`, closure 0, syntax 66, credit OK, hub-header OK, Windows lints OK);
`check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `test-backend-ops -o MUL_MAT_ID` 1617/1617 (ROCm0);
`test-arg-parser` all tests OK; `gate-prefill-logits.sh` PASS 0.000017 / 99.922 %; `gate-host-expert-text.sh --quick`
PASS (2/2 `337 chars sha=bed4f0c88454`); `gate-host-pool.sh` 61/61 (ref `83d058e8af9c`, tsplit `e8e834bc572a`,
KLD 0.000000 / 100.000 %); `gate-stage-keepup.sh` PASS A-G (A/B/C text `bfe4242c6a53`, layer `4c86f56df048`,
in-place `e2dde701fc04`); GPU journal clean over the run window.  Remote builds on gfx1100 (`fingon`) and gfx1151
(`halo`) built the same tree `113879973a68a66ea3d823c691d81bafb13f08c7` rc 0.  The contributor's Windows 11 / 2x R9700
arms remain theirs.
