# PR #574: resolved: FOLDED into block `0000` at r578

The submission (`wip/shared-pool-realloc-r573/` in PR #574, `@katalystnord`) was assessed and **accepted** on
its diagnosis and fix: a shared compute-buffer pool's child allocator kept its own `layout_valid` bit when
another user of the pool dropped and re-reserved the buffers smaller, so `ggml_gallocr_needs_realloc()` reused
offsets that no longer fit and tripped `ggml_backend_tensor_alloc()`'s bounds assert.

| what | where |
|---|---|
| block note | `patches/README.md` 261219.028 amendment + block `0000` |
| contributor | `CONTRIBUTORS.md` (@katalystnord, PR #574, `register`) |
| engineering facts | `INVARIANTS.md` r578 |
| release record | `WORKLOG.md` 261219.028 |

## What was submitted

One patch file, `ggml/src/ggml-alloc.c` +15 lines, SHA-256
`31d2816b7881a3e50608c9b0eb97e3f333109878f43c67ea523bd963633ee821` (byte-identical to the `.AS-SUBMITTED` file
here; applies cleanly to the r577 tree with `git apply --check --whitespace=error`), plus the PR's README.

`ggml_gallocr_needs_realloc()` gains a check that every buffer chunk currently holds the allocator's recorded
layout: `ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c) > ggml_vbuffer_chunk_size(galloc->buffers[i], c)`
forces a re-reserve.  No environment variable, knob, kernel or arithmetic change.

## Assessment and accuracy notes

The root cause is accurate in the code: `ggml_gallocr_new_child()` shares `pool->buffers`, and
`ggml_gallocr_drop_buffers()` frees that shared pool and clears `layout_valid` only on the allocator that calls
it; a later re-reserve by that caller can allocate a smaller vbuffer for its own graph, leaving a child's layout
valid, its buffers non-NULL and its offsets past the new chunk end.  The generic `ggml_gallocr_needs_realloc()`
check is the right place for the guard (the child can be any shared-pool user, not only a DFlash draft
scheduler), and the chunk-size comparison is the exact invariant the allocator already uses when deciding
whether a reserve must grow a buffer.

Reproduced directly as an allocator unit case on the pre-fix r577 tree: a parent reserves 256 B, a child
reserves 64 B, the parent drops the shared buffers and re-reserves 16 B, then the child rebuilds the same 64 B
graph.  The pre-fix build aborts at `ggml_backend_tensor_alloc()`'s bounds assert (the same assertion the PR
reports); with the guard it re-reserves and passes.  The delivered regression test is
`tests/test-alloc.cpp::test_sched_share_buffers_parent_shrink`.

One wording nit in the PR's verification table, not a defect in the fix: `--spec-draft-n-max 7 (the drop never
fires)` is imprecise.  The post-prefill drop fires at `n_max 7` as well (our r577 Qwen3.6-35B-A3B + DFlash2
coherence run logged four drop/re-arm attempts at `n_max` clamped to 7).  What does not fire there is the
out-of-bounds reuse: the target's post-drop reservation is at least as large as the child's layout at that
width.  The crash needs the re-reserved pool to be smaller than the child's recorded layout, which is the class
the new unit test pins independently of the drafter's width.

## Block placement

The submission named block `0000`; that is where `ggml_gallocr_needs_realloc()` and `tests/test-alloc.cpp` are
owned (only block `0000` touches either region here).  The fold also adds the regression test in block `0000`,
so the pre-fix failure and the re-reserve path are covered by `test-alloc` and `check-offline-tests.sh`.
No block added, renumbered or removed; closure 0; block syntax 66 == ratchet; rung reconciliation 0
unexplained / 0 new.

## Verification on the r578 tree (gfx1201, ROCm 10.2 unless noted)

Tree `a3a3593e124da0a268aa9204b3b6b0159d003837`, derived tip `fe15904dd`, release
`v20-c4b6890f8-r578`; whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, closure 0, syntax 66,
rung 0 unexplained/new, credit OK, hub-header churn 0); `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16;
`check-offline-tests.sh` PASS (4 environment-exempt; `test-alloc` 40/40 including the new case);
`gate-glu-inplace.sh` PASS (test-alloc 40/40, non-vacuity fails with `GGML_GLU_INPLACE=0`, saving 149.60 MiB,
dense/moe text identical, GPU journal clean); coherence Qwen3.5-4B Q8_0 seed 42 n24 `111 chars
sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` PASS `0.000017 / 99.922 %`, GPU journal clean; gfx1100
(`fingon`) and gfx1151 (`halo`) applied the exact tree `a3a3593e124d`, built `all` rc 0, ran `test-alloc` rc 0,
and read coherent greedy text.
