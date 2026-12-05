# rdna3-iq-two-row-rpb -- the RDNA3_0 two-row verify policy extended to IQ3_S / IQ3_XXS / IQ2_S

Status: **WIP, unmeasured**.  Filed as a proposal to TEST, not a measured win -- see "What is not known" below.

## What it does

`calc_rows_per_block_weight()` (`ggml/src/ggml-cuda/mmvq-rdna-params.cuh`) gives the RDNA3_0 (gfx1100)
two-row verify policy to Q4_K, Q5_K, IQ4_XS and Q6_K, and leaves IQ3_S, IQ3_XXS and IQ2_S at one row.  The
patch adds those three to the same rule.  Six lines, one file.

Rows are a row-block decomposition over the dst (column) axis, so each row keeps its own dot product:
the argument is the one the Q4_K / Q5_K / Q6_K branches above already rest on, and W = 1..8 stay
bit-identical.  There is nothing model- or shape-specific in the patch.

## Why those three

The box that motivated it runs a 27B whose weights are mostly these types -- 172 IQ3_S (3981 MiB),
32 IQ3_XXS (1041 MiB) and 21 IQ2_S (572 MiB), ~5.6 GiB together -- so on that model the rule covers
everything except the type that actually matters.  That is why it was worth carrying at all.

## What is not known

**There is no A/B for this change.**  It has been carried locally on a 7900 XTX (gfx1100, ROCm 10.1,
Windows) since r235, across seven re-bases (r286, r308, r353, r368, r382, r420, r422); every one of those
was *reapplied and compiled*, never *measured on its own*.  Saying otherwise would be inventing a number.

Two reasons to expect a small effect, or none:

1. The comment on this rule up top says the two-row policy pairs with a **dense 32-element dot product**
   (`vec_dot_q4_K_q8_1_vdr4_dense`).  `vecdotq.cuh` has `_vdr4_dense` for **Q4_K, Q5_K and Q6_K only** --
   there is no dense counterpart for the three IQ types.  What the multi-row block gains from that kernel
   is not available here; what remains is the halved y loads and warp reductions per wave.
2. More rows is not monotonic -- the Q6_K comment above records 4 rows being slower than 2 on two of the
   three shapes it names.

## How to test it

A type-restricted `llama-bench` sweep on gfx1100, both arms from the same tree with only this hunk
reverted:

* IQ3_S first (it is the ordering a mostly-IQ3_S 27B actually uses), then IQ3_XXS and IQ2_S.
* `-p` / `-n` across 2..8 tokens, since the rule is gated on `ncols_dst >= 2`.
* Decode is the axis to watch: the gate only applies to multi-token (verify) launches.

If the sweep says it is a wash or a loss, the right outcome is to close this and leave the three types at
one row.  Deleting a local patch is better than carrying a number nobody has checked.

## Files

* `0001-rdna3-the-two-row-verify-policy-extended-to-IQ3_S-IQ.patch` -- applies to a clean llama.cpp
  checkout at the fork point in `release.json` (`81a22ceb7`), and to the r422 default tree.

## Provenance

gfx1100 (7900 XTX), Windows 10, ROCm 10.1 (TheRock), Clang 24, `GPU_TARGETS=gfx1100`, r422
(`v18-81a22ceb7-r422`, upstream tree `17c83014b5`).  Reported on issue #425, where the maintainer asked
for it as a PR rather than an issue.
