# `mmvq-rdna35-dense-band` — the RDNA3_5 dense MMVQ gate must cover the whole decode/verify band

**Cut against** `81a22ceb7` (`release.json.base` at r419, 2026-12-03).  `git apply --check` verified against that
commit.  **Not part of the delivery** — the same change ships as delivery block `0003` (`GREEDY-PURITY.md` §118,
`INVARIANTS.md` r419); this directory is the upstream-PR copy, because the defect is upstream's own code and every
consumer of unadulterated llama.cpp has it.

## What it is

One row of `ggml_cuda_should_use_mmvq()` (`ggml/src/ggml-cuda/mmvq.cu`):

```c
if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
    switch (type) { // tuned on Radeon 8060S (gfx1151)
        case GGML_TYPE_Q8_0:
            return ne11 <= 6;              // <-- MMVQ up to 6 columns, MMQ from 7
        default:
            return ne11 <= MMVQ_MAX_BATCH_SIZE;
    }
}
```

introduced by `c7518dbec` ("MMVQ: Tune ne11 Gate for RDNA3_5", PR #32308) as a throughput tune.  The patch makes the
band uniform (`return ne11 <= MMVQ_MAX_BATCH_SIZE;`), i.e. what every other arch's dense path already does.

## Why it is a correctness bug, not a tuning choice

`ne11` is the number of tokens in the batch (the decode width).  A cap **below** `MMVQ_MAX_BATCH_SIZE` splits the
matmul *family* inside the decode/verify band: `n <= 6` runs `mul_mat_vec_q`, `n = 7..8` runs `mul_mat_q`.  The two
reduce the K axis in different orders (MMQ tiles K across a block and reduces the tile accumulation; MMVQ is a per-row
vec-dot with its own K-split), so the same token's logits depend on **how many other tokens share its batch**.

That is exactly the property speculative decoding is built on: a `W`-token verify batch must produce, for its row 0,
the logits plain 1-token decode produced for the same position.  With the band split it does not, so:

* a speculator's output does not match the model's own greedy text on gfx1151 (measured on the delivery's tree:
  `plain` `2d33de66e433` vs `draft-mtp --spec-draft-n-max 7` `671a41dea0f2`, on Qwen3.5-4B-Q8_0), and
* any width-sensitive machinery keyed on the rollback depth loses two widths of its guarantee
  (`test-recurrent-state-depth` Phase A passed `n_rs_seq` 1..5 instead of 1..7 on gfx1151).

The class is arch-generic: gfx1201 (RDNA4) and gfx1100 (RDNA3_0) have no such row and read a worst logit difference
of exactly **0** across `W = 1..8` on the same instrument.

## Validation (gfx1151 = Radeon 8060S, ROCm 10.2)

Measured on the **delivery** tree, where the two library variants differ only in this row (one build, library swap,
box idle; `test-logits-width-probe` feeds one prefill then a `W`-token decode batch and compares row 0 across widths):

| model (Q8_0) | before | after |
|---|---|---|
| Qwen3.5-4B (hybrid), P=1024 / 256-cell boundary | FAIL **1.01122** / **0.188655** | **PASS 0 / 0** |
| Qwen3.8-27B (dense), same points | FAIL 2.5443 / 0.205616 | **PASS 0 / 0** |
| Qwen3.6-35B-A3B (MoE), same points | FAIL 0.796055 / 0.532269 | **PASS 0 / 0** |

`test-backend-ops -o MUL_MAT -p type_a=q8_0` stays **124/124** against the CPU reference (the new MMVQ columns are
checked against the same oracle), and the speculator arm becomes byte-identical to plain decode (3/3 runs).

**Throughput: measure it on your tree before quoting a number.**  On the delivery's tree the uniform band is also
*faster* at the cap's own tuning width — `MUL_MAT q8_0 m=4096 k=14336 n=8` **303.2-303.7 -> 286.2-286.5 us**
(-5.7 %), `pp8` 293.7 -> 312.9 t/s (+6.5 %), `llama-batched-bench -ntg 128 -npl 8` +6.3 %, `tg128` unmoved — so the
row is a pessimisation there.  But that comparison is against the **delivery's** MMVQ launch for RDNA3_5
(`nwarps = 2` for the whole Q8_0 band, a delivery-side policy in `mmvq-rdna.cuh`); upstream's own launch may rank
differently at 7..8 columns, and if it does, the fix is a band-**uniform** knob (`nwarps`, or `rows_per_block`, a
row-block decomposition that leaves each row's accumulation alone) — **not** a lower family boundary.  That is the
claim this PR makes: the boundary is arithmetic, so it is not available as a tuning surface.

## What was NOT validated

* **gfx1150** (RDNA3_5, same `GGML_CUDA_CC_IS_RDNA3_5` row) and **gfx1151 with other quant types**: the reasoning is
  type-independent, but only Q8_0 was measured — it is the only type the replaced row singled out.
* **NVIDIA / other backends**: untouched (the branch is AMD-only); behaviour there is out of scope for the author.
* The **throughput** claim on any tree other than the delivery's.
