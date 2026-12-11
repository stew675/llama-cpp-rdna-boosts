# The fused top-k MoE router picks a different expert (`TODO` #464)

**Status: the cause is FOUND and a fix is VERIFIED but NOT packaged into `patches/`.**  The patch below is complete and
measured on tree `75fc8e78` (r486); what it still needs is its per-block split (see *Packaging*), which is the
maintainer's ownership call.  `scripts/gate-fusion-alias-copy.sh` A.2 stays RED until it lands.

## The finding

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

## The verified fix (a): keep the graph's softmax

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

## What is left: fix (b), keep the win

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
