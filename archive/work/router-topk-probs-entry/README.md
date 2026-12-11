# The fused top-k MoE router picks a different expert (`TODO` #464)

**RESOLVED at r487 (`TODO` #464 CLOSED, `WORKLOG.md` 261211.016) -- read this section first; the rest of this file is
the campaign's dated record and two of its conclusions are wrong (marked where they are).**

**The cause was NOT the softmax and NOT the selection.**  The fold's softmax, group mask, ids and weights are
BIT-EXACT to the chain on identical input (measured on layer 0, whose router input is the embedding, so the two arms
agree there: 258/258 rows over all 20 ubatches of the gate's shape).  What was wrong was the **gating-weight sum's
association order**: when the router normalizes, the chain's `sum_rows` takes `reduce_rows_f32_short` at
`n_expert_used <= 8` -- a SEQUENTIAL `sum = 0; for i: sum += x[i]` -- while `topk-moe.cu` summed the same values with a
warp butterfly.  Different tree, ~1 ULP in `wt_sum`, hence ~1 ULP in every gating weight; the top-k then turns that
into a different expert at the next near-tie (those are the 16 % "different expert SET" numbers below -- they are real,
but they are the AMPLIFIED symptom, not the fold mis-selecting).

**The fix is 4 lines in block `0006`** (not `0011`): read each selection's weight out of its lane in selection order
(`ggml_cuda_shfl`) and accumulate sequentially.  A.2 reads **0.000040 / 100.000 %** at the unchanged r340 limits, the
fold still fires (0 routed `ARGSORT` dispatches), and the cost is not measurable (pp512 5918-5962 vs 5921-5936,
tg128 124.10-124.53 vs 124.14-124.39, same session).  Above the short width nothing changed: at 9..32 used experts the
chain's `reduce_rows_f32` IS a 32-lane butterfly with zeros above `n_expert_used`.

**Two lessons this campaign paid for**, both in `INVARIANTS.md` r487: a fold that feeds a DISCRETE decision is not
judged by a KLD tolerance (1 ULP is a different branch), so the claim must be bit-identity at IDENTICAL input -- layer
0 is the only honest venue, because every layer >= 1 has already diverged; and "declining each fold individually leaves
0.002778" was a true measurement with the wrong conclusion.  The funnel that found it is worth reusing: dump every
layer-0 node and find the first that differs (`ffn_moe_logits`/`ffn_gate`/`ffn_up`/`ffn_swiglu`/`shared_expert_gate`
identical, `ffn_moe_down` identical, **`ffn_moe_weighted` = down x weights differs** -> the WEIGHTS -> with the ids
equal, only the normalization can separate them).

**The `probs_input` patch in this directory is NOT a fix and is NOT applied** (it makes the fold stop firing: 40 routed
`ARGSORT` dispatches, tg128 == the fold-off arm).  Kept only as the record of that false lead.

**Status: the bug is REAL and the fold is the only source of it, but the localisation moved during the session and the
cause is NOT the softmax.**  Read *Correction* first -- it invalidates the first two sections' conclusions.
`scripts/gate-fusion-alias-copy.sh` A.2 stays RED.  The patch in this directory is **not** a fix: it suppresses the
fold entirely (measured).  The next session starts at the *Correction* section's closing list.


## Correction (measured after the first write-up -- supersedes it)

Two claims in the sections below are **wrong** and are kept only so the record shows how they were reached:

1. **"The fused softmax is ULP-off `soft_max_f32`" -- FALSE.  It is bit-identical.**  Instrumented both sides and
   compared the same token, layer and expert indices (lane 0 holds experts `0,32,64,...`, so the chain's tensor must be
   read at that stride): all eight values match to every printed digit --
   `0.000322294014 0.000393317518 0.503611624 0.000578165753 0.000183292577 0.00013232496 5.13075429e-05 0.000868974021`
   on both arms.  The reduction trees do match on this arch: `block_reduce<SUM,256>` is a 32-lane butterfly per warp
   (one column per thread) then a butterfly over the 8 per-warp partials, and `softmax_warp_inplace` phase 1/phase 2 is
   exactly that; `ggml_cuda_get_physical_warp_size()` is 32 on gfx11/gfx12 (it returns 64 only for gfx9/gfx8), so the
   earlier "wave64 mixing" suspicion was wrong as well.
2. **"Fix (a) is verified and makes the gate green" -- it does not fuse.**  With the patch applied, a routed
   `ARGSORT` is dispatched **40 times** (one per MoE layer) -- the same count as with
   `GGML_CUDA_DISABLE_TOPK_MOE_FUSION=1`.  The fold never fires with a `RESHAPE` entry on this graph, so the
   `0.000040 / 100 %` it produced **is the fold-off number**, not a fix.  The tell was in the perf table and was
   misread: tg128 read **exactly** the disabled arm's value.

### What the measurements now say

| fact | measurement (prefill shape, `-ub 14`) |
|---|---|
| the fold is the only source | `GGML_CUDA_DISABLE_TOPK_MOE_FUSION=1` -> 0.000040 / 100.000 %; every other fold switch leaves 0.002778 |
| the fused softmax | **bit-identical** to the graph's `SOFT_MAX` (8/8 values, all digits) |
| the fused SELECTION | **identical** to the chain's `argsort_top_k` on the observed rows (row 0 of the first three MoE layers: `64 161 112 125 216 89 100 39`, `193 249 105 229 220 106 50 163`, `168 204 161 196 240 238 85 186` -- the same ids the chain's `ffn_moe_argsort` prints) |
| the gating WEIGHTS | **not yet compared cleanly.**  The chain's `ffn_moe_weights-<il>` is `[1, 8, n_tokens]`; a first read of it produced mixed-sign values summing to ~0 (a recycled/incorrectly-indexed read, not a result), so this is the open item |

So at prefill the fold feeds the same probabilities and selects the same experts, and the arm STILL reads 0.002778.
That leaves exactly two candidates, both in the fold's own weight path rather than in its selection:

* **the gating weights the fold writes** (`output_weights` -> `weights`, with `with_norm`'s `w / wt_sum` and
  `scale_val`), versus the chain's `GET_ROWS(probs, ids)` + `SUM_ROWS` + `DIV` + `SCALE` chain -- including the
  `wt_sum` reduction (`warp_reduce_sum` over `threadIdx.x < n_expert_used`) against `SUM_ROWS`' own order; and
* **the nodes the fold ELIDES** that the chain's arithmetic depends on: the `FILL`/`SET_ROWS` group mask and the
  `GET_ROWS` that re-reads `probs`.  The fold must reproduce the mask exactly for a group-limited router -- and it
  selects from its own masked copy.

**Next session, in this order:** (1) compare the weights properly -- both sides at row 0 with the chain read as the 8
contiguous `[1,8,T]` values and the fused as its `output_weights[0..7]`; (2) if they differ, walk `wt_sum` /
`output_weights` against `SUM_ROWS`+`DIV`; (3) if they MATCH, the difference is in what the fold elides (the mask or
the `probs` re-read) and the `DISABLE_TOP_K`-only arm is the A/B that keeps every other fold on; (4) at decode the
fold ALSO fuses the 1-token router MUL_MAT (`ggml_cuda_op_router_topk_moe`, `router=true`), which recomputes the
router GEMM in the kernel -- a *third* path that must reproduce `mul_mat_vec_f`, and it is reachable only at
`y->ne[1] == 1`, so it must be graded separately (the `-ub 1` ids dump showed 1 629 / 10 147 calls with a different
expert SET, and that arm has the router GEMM fused).

Do not re-derive the softmax: it is exact.  The instrument that produced these numbers is a host-side readback of the
chain's node plus a device `printf` of the fused kernel's row 0 -- and the readback must happen *at* the node's
dispatch (a whole-graph readback reads recycled memory).

---

## (superseded) The finding


`gate-fusion-alias-copy.sh` A.2 compares the default tree against the `GGML_CUDA_DISABLE_FUSION=1` chain at its own
shape (Qwen3.6-35B-A3B Q4_K_M, `-ub 14`, `-ncmoe 99`, 256 scored tokens).  It read **0.002778 mean KLD / 95.276 %
same-top-p** -- 12 top-1 flips in 255 tokens -- identically on r464, r465, r485 and r486.  One fold is the whole of it:

| arm | mean KLD | same top-p |
|---|---|---|
| default (all folds) | 0.002778 | 95.276 % |
| `GGML_CUDA_DISABLE_TOPK_MOE_FUSION=1` (twice, clean build) | **0.000040** | **100.000 %** |
| chain (`GGML_CUDA_DISABLE_FUSION=1`) | base | base |

The other fourteen folds together are rounding level (4e-5); **the fused top-k MoE router is the rest**.

**Mechanism.**  The fold is entered at the `GGML_OP_SOFT_MAX` node (`ggml_cuda_topk_moe_fusion`'s `args.softmax`
branch pushes `GGML_OP_SOFT_MAX` into its skip set) and computes the probabilities itself in
`softmax_warp_inplace` -- the graph's softmax is never dispatched.  Proof: the `ffn_moe_probs` node is dumped 10 152
times in the chain arm and **zero** times in the fused arm.  The top-k therefore selects on the kernel's own
probabilities, which are ULP-off the graph's, and a ULP at the top-k boundary flips which expert is chosen.  Measured
at the point the routed op CONSUMES the ids (`ggml_cuda_mul_mat_id`'s `src[2]`, `-ub 1`, 10 147 routed calls, both
arms, `GGML_CUDA_DISABLE_GRAPHS=1` -- the readback's sync is illegal in a capture):

* **5 576 identical**;
* **2 942 the same expert SET in a different ORDER** -- benign, the gating weights travel with the ids;
* **1 629 (16 %) a DIFFERENT EXPERT SET** -- e.g. layer 32, chain `{31,67,104,204,216,236,241,255}` vs fused
  `{31,67,104,204,233,236,241,255}`.  One expert swapped at the boundary.

The kernel's header claims "bit-identical to the generic softmax -> block_reduce chain ... both the softmax
reduction/normalization and the argsort tie-break are matched".  The ORDER differences falsify the tie-break half and
the SET differences falsify the claim.  The fold also had **no logit oracle** -- its switch was catalogued as a
diagnostic, never as an A/B with a comparison -- which is how a fold that changes the ROUTING DECISION shipped unseen.

## (superseded) "Fix (a)": keep the graph's softmax -- it SUPPRESSES the fold, it does not fix it

`router-topk-probs-entry.patch` (in this directory) does exactly that:

* `ggml_cuda_topk_moe_args`/`topk_moe_config`: a new `probs_input` flag ("the input tensor is already the
  probabilities"), distinct from `delayed_softmax` (which also drives the POST-top-k softmax).
* the matcher accepts a **`GGML_OP_RESHAPE`** entry (instead of `GGML_OP_SOFT_MAX`) and sets `probs_input`; both
  dispatchers (the delivery's in `ggml-cuda-try-fuse.cu` and the allocs-only copy in `ggml-cuda.cu`) follow.
* the kernel skips its pre-top-k softmax when `probs_input` is set -- the selection is made on the graph's `probs`
  bit-for-bit.

Measured (tree `75fc8e78` + the patch):

| check | before | after |
|---|---|---|
| A.2 fused vs chain | 0.002778 / 95.276 % | **0.000040 / 100.000 %** (== the fold-off arm) |
| A.2 limits (r340) | RED | **PASS at 0.001 / 99.9 %** |
| text anchor `3fab4da87774` | held | **held** (the routing change did not move a greedy token here) |
| pp512 (`-ncmoe 0`, 3x5 interleaved) | 5916 t/s | 5799 t/s |
| tg128 | 124.2 t/s | 112.0 t/s |

**The decode win was the softmax fusion**: tg128 112.0 with the patch is the fold-OFF number (111.8), i.e. the ~10 %
decode / ~2.9 % prefill advantage of this fold is almost entirely the one kernel launch per layer per step that this
patch gives back.  So (a) is correct but pays the whole decode cost; it is ~equal to disabling the fold, and only
marginally better on prefill.

## (SUPERSEDED -- the softmax was never the problem) What is left: fix (b), keep the win

Make `softmax_warp_inplace` produce the graph's `soft_max_f32` values **bit-for-bit** at the shapes this fold serves,
then the fold can take the `SOFT_MAX` node again and keep the 10 %.

**Prime suspect (not yet measured): the wave size.**  `block_reduce<SUM, 256>` on the chain side is
`warp_reduce_sum` over 32 columns per warp, then a cross-warp butterfly over the 8 per-warp partials.  The fused
`softmax_warp_inplace` maps columns as `idx = lane + i*WARP_SIZE` (the compile-time **32**) but reduces with
`warp_reduce_*<ggml_cuda_get_physical_warp_size()>` (**64** on gfx11/gfx12).  On wave64 hardware each phase-1 reduce
therefore spans 64 columns where the chain spans 32 -- a different summation tree, i.e. exactly the kind of ULP
difference that flips a top-k boundary.  If that is the mismatch, phase 1 must reduce per 32-column group (or the
column mapping must use the physical width consistently *and* the chain's tree be reproduced), and the fix is local to
`topk-moe.cu`.

**How to measure it** (the instrument the investigation used): dump the fused kernel's probabilities and diff them
against the chain's `ffn_moe_probs` -- a device-side `printf` of the first token's top-12 at the end of the softmax
phase, gated by an env, on both arms.  A device printf is the only view of the fused values, because the fold skips
the node that would carry them.

**Then** the routing must be re-diffed (the ids dump above): 0 set differences is the acceptance criterion, and A.2 at
`0.001 / 99.9 %` is the gate.

## Packaging (why this is not in `patches/` yet)

The hunks belong to different blocks and the surrounding code does not exist at the earlier ones:

| hunk | owner |
|---|---|
| `topk-moe.cuh` / `topk-moe.cu` (the flag + the kernel gate) | the block that introduces the router's config -- `0008`/`0000` carry `topk_moe_make_config` |
| `ggml-cuda-try-fuse.cu` (the matcher's `probs_input` entry + the delivery dispatcher's entry ops) | `0011` (the fusion extension: the ordering TU, the dispatcher matchers) |
| `ggml-cuda.cu` (the allocs-only copy's entry ops) | `0016` (the block that adds that copy) |

Applying the whole patch at `0011` conflicts: at that commit the matcher has **no entry-op guard at all** (it arrives
later), and the `ggml-cuda.cu` copy does not exist yet -- the hunks land in unrelated code.  So the fold is
`0011` (matcher + dispatcher) then `0016` (the allocs-only copy), each amended and the rest rebased, exactly as the
r485 `0010`/`0014` amendment was done -- with the final tree verified against this patch's result
(`git show <newtip>:<file>` == the patched file) because that is the only proof the split is complete.
