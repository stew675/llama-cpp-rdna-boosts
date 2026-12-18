# meta-subgraph-boundary-r548

**Status:** FOLDED into block `0016` at r548 (release `v20-c4b6890f8-r548`); no new block.
**Submission:** contributor PR #546 (`@zhq445078388` / `yikuaier <445078388@qq.com>`), base
`v20-8e821c729-r542`; patch `0001-ggml-meta-fix-subgraph-boundary-collectives-and-async-set.patch`
(2 files: `ggml/src/ggml-backend-meta.cpp` +258/-72, `tests/test-backend-meta-plan.cpp` +704/-1;
sha256 `c30d93e14c6e9fbd24f1882a8f16dd12edf308fd46c39a20aa4da98c4194135d`).
**Archived files:** the submission's patch `.AS-SUBMITTED`, `SUBMISSION-README.md` (the final
in-PR description), and `PR-BODY.md` (the stale original PR body, which still names the earlier
1-file 14-hunk cut).

## What it fixes

Five Meta (`-sm tensor`) backend defects, all reproduced on the delivery's mixed GPU+CPU offload
and multi-sequence paths:

1. **Stale `#19378` host-leaf view early-continues.** After `#30217`,
   `get_split_state()` returns `SPLIT_AXIS_NONE` for host views, so skipping them in the subgraph
   split loop skipped trailing nodes and aborted at `GGML_ASSERT(i_start == cgraph->n_nodes)`
   (line 4616 on r542/r547); it also skipped `is_gather` before an `ALL_GATHER` and checked
   `ggml_backend_buffer_is_host` before `!ggml_backend_buffer_is_meta`.
2. **Final-subgraph AllReduce skipped.** The compute loop gated AllReduce on
   `i < n_subgraphs - 1`; a Meta split can end on a `PARTIAL`/delayed-partial node
   (`ffn_moe_out-l` at the graph tail under mixed offload), so rank 1's partial contribution was
   dropped (PR's +26.1 % PPL proof on Flash-Next). The fold records per-subgraph reduction
   endpoints (`reduce_nodes`), asserts `n_nodes > 0` in `comm_allreduce`/`allreduce_fallback`, and
   skips empty collective-only per-device subgraphs in both `graph_optimize` and `graph_compute`.
3. **Unscoped `assume_sync` on delayed-PARTIAL intermediates.** `get_i_delayed_branch()` /
   `get_i_delayed()` now never delay AllReduce past a multi-use node (`n_used != 1`) or a
   `GGML_TENSOR_FLAG_OUTPUT` node (the mandatory `PER_DEVICE` MoE amax rescale undo `MUL` stays
   absorbed). Runtime per-tensor sync state (`UNREDUCED`/`REDUCED` with an `nbtc` header snapshot,
   keyed on the Meta buffer context) marks delayed intermediates, reduce-scatter sources and
   pending endpoints `UNREDUCED` before execution and flips endpoints `REDUCED` only after their
   AllReduce completes; `split_plan()` and `all_gather()` allow `assume_sync = true` only for
   genuinely reduced tensors (and views thereof) and abort loudly on unreduced partials.
4. **`PARTIAL` + `ALL_GATHER` boundary collisions.** `skip_unrelated()` and `get_i_delayed()`
   stop at `GGML_OP_ALL_GATHER`; standalone / node-0 / consecutive gathers get a collective-only
   subgraph; `i_src < 0` sources resolve through `ggml_backend_meta_buffer_simple_tensor()`;
   `post_is_gather` is checked after `i = i_delayed`; and `all_gather()` runs AFTER the subgraph's
   reduction instead of skipping it. `all_gather()` also queries the runtime sync state.
5. **Over-strict contiguity assert in `set_tensor_async()`.** `size == 0` returns first and the
   assert matches `buffer_set_tensor()`/`split_plan()`:
   `ggml_is_contiguous(tensor) || split_axis == MIRRORED`, fixing the multi-sequence strided
   `MIRRORED` view copy (`n_seq=8`, tensor `ne=[4,512,1,1]`).
6. **Tests.** Six new CPU-Meta cases plus five subprocess abort probes in
   `tests/test-backend-meta-plan.cpp` (32/32): final non-delayed PARTIAL reduction, delayed-PARTIAL
   unreduced intermediates/views abort probes, `GGML_TENSOR_FLAG_OUTPUT` and multi-use delay
   guards, node-0/standalone/consecutive `ALL_GATHER`, and `PARTIAL` -> `ALL_GATHER`.

## Fold placement

The submission proposed splitting the r542 hunks between blocks `0000` and `0012`. On the r547
chain the Meta `ggml_backend_meta_context` definition and the sequence-parallel/collective graph
rung live in block `0016` (HOP-12 re-cut), and block `0300` owns the `PER_DEVICE` `absorb_muls`
branch those hunks edit. The fold therefore places all meta/test changes in block `0016` (its
commit message records the credit and amendment), and block `0300` is re-cut onto the new
`MIRRORED` guard so its `PER_DEVICE` absorption branch keeps exactly the pre-existing semantics in
the final combined form. No files, `#define`s, env vars or CLI options were added or removed
(`check-rung-file-sets`: 0 unexplained); closure stays 0, block syntax 66; blocks `0017`-`0019`
replayed strictly.

## Assessment corrections

- The submission README/PR claims for the greedy parity table (`Qwen4-35B-A3B`, `-ngl 20
  -ncmoe 40`, tensor == layer) did not reproduce as stated on the r547 Linux tree: the tensor
  partial-offload arm now matches the **full-offload** reference exactly (same 64/64 greedy text),
  while `-sm layer -ngl 20 -ncmoe 40` differs. That is the same pre-existing layer-split partial
  issue the submission itself reports for `llama-perplexity` (`PPL = 248320` on the layer arm);
  it is not caused by this patch and was already present without it.
- The PR body's stale 1-file/14-hunk header was superseded by the updated submission README
  (2 files, +962/-73, 27 meta hunks + 4 test hunks); the archived patch is the updated one.
- Its "untested: `ALL_GATHER` immediately after a `PARTIAL`" note is outdated for the non-delayed
  case: `partial-before-all-gather-2d` is one of the added tests. A *delayed*-partial node before
  an `ALL_GATHER` is prevented by the `next_is_gather` delay skip and is not separately tested.
- The submission's arms are Windows 11 / 2x R9700 and are theirs; the delivery verified Linux
  ROCm 10.2 / gfx1201 (1, 2 and 3 devices), gfx1100 (`fingon`) and gfx1151 (`halo`).

## Validation at the fold (tree `2b71fc210005a35646e1ebed5e6d0e194c702c56`)

- `test-backend-meta-plan` **32/32** on gfx1201, gfx1100 and gfx1151.
- Reproductions: Qwen4-35B-A3B Q4_K_M `-sm tensor -ngl 20 -ncmoe 40` aborted at
  `ggml_backend_meta_graph_compute` on r547 pre-fix; patched exits 0 and its greedy text matches
  the full-offload reference (`-sm tensor -ngl 99 -ncmoe 40`) exactly; `GGML_CUDA_ALLREDUCE=none`
  matches default; 3-GPU `Qwen4` full offload matches default vs `ALLREDUCE=none`; dense 4B
  Q8_0 reads `1c5d32ac537d` (n20) / `7e6229b260f6` (n24) on 1, 2 and 3 GPUs and with
  `ALLREDUCE=none`.
- Flash-Next GSQ-RCO-IQ3_S `-sm tensor -ngl 24 -ncmoe 48 -c 512 -b 512 --chunks 2` PPL
  **2.5063 +/- 0.22009** vs `-sm layer` **2.4778 +/- 0.21527** (within noise; pre-fix aborted).
- Qwen4 multi-sequence `llama-perplexity -sm tensor -ngl 20 -ncmoe 40 -c 256 --chunks 2`
  (`n_seq=8`): exits 0, PPL 6.7442 (no `set_tensor_async` contiguity abort).
- `LLAMA_SEQPAR=1` Qwen4 full offload (`T=715`/`T=1024`): reduce-scatter 1 and token all_gather 2
  executed via the comm backend's copy engine with no abort.
- gfx1100 (`fingon`): Flash-Next IQ3_XXS `-sm tensor -ngl 24 -ncmoe 48` exits 0 (the r547 crash
  reproduced there before the fold); build `all` rc 0. gfx1151 (`halo`): dense 4B tensor
  split reads `1c5d32ac537d`; Qwen4 Q8_0 full-offload tensor split exits 0 (its partial-offload
  pre-existing `ggml_backend_buft_is_cuda` abort is unrelated).
- Gates: `validate-set` PASS (strict 21/21, tree match, closure 0, syntax 66, rung 0 unexplained),
  `all` build clean, `check-shlib-symbols` 16/16, `check-gen-docs` OK, `check-offline-tests` PASS,
  `gate-optional-build` SKIP, module coverage (11 arches) OK, `gate-meta-slot` PASS,
  `gate-meta-seg-drain` PASS, `gate-prefill-logits` **0.000017 / 99.922 %** canonical and
  **0.000564 / 98.794 %** on the 3-GPU `-sm tensor` all-reduce arm, `gate-qsa-multiseq-purity`
  21/21, `gate-qwen4exp-quant-coherence` PASS, `gate-mtp-hnorm` PASS, coherence 4B Q8_0
  `7e6229b260f6`, GPU faults clean.
