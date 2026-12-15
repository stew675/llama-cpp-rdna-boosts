# PR #513 — resolved: ACCEPTED and folded into block `0006` at r537

Submission: `beta/fused-glu-q8-sum/` in PR #513 by `@ioctlLR` (`Andrew Ward
<1795310+ioctlLR@users.noreply.github.com>`), cut on r513 and applying cleanly on r536
(`v20-8e821c729-r536`).

## Assessment

The claim reproduces exactly on gfx1201 / ROCm 10.2.  `quantize_q8_1` stores
`ds.y = d * sum(q)` since upstream `8fc037672` (#31247); the 1-token fused MoE
gate/up+GLU kernel (`mmvq-moe.cu`) still wrote the raw float sum, so down
weights whose dot product reads the stored sum (Q4_0/Q5_0 family) saw a
different activation from the unfused path.

* Qwen3.8-Flash-Next UD-IQ4_XS has Q5_0 `ffn_down_exps.weight` in 33 of 48
  layers (verified from the GGUF tensor table).
* BETA-TESTING recipe (`-ncmoe 32 -c 512 -b 1 -ub 1 --chunks 2`, CPU-expert
  env, base = `GGML_CUDA_MOE_GLU_Q8=0`):
  * unpatched r536: mean KLD **0.014080**, max **0.316683**, same-top **94.118 %**
    (matches the submitted 0.014080 / 0.317 / 94.1 %);
  * with PR #513: mean KLD **0.000001**, max **0.000052**, same-top **100.000 %**
    (matches the submitted 0.000000 / max 0.00005 / 100 %).

## What the fold changed

PR #513 is the block `0006` hunk verbatim.  The same-class audit found the same
raw-float-sum Q8_1 block write at the other delivery sites and one upstream fix
the delivery had reverted; all were corrected in the same release:

* block `0003`: `quantize_mmq_q8_1` restored to upstream's `int sum_q` /
  `sum = d * float(sum_q)`; `fwht.cu` Q8_1 publish corrected.
* block `0004`: two `fattn-common.cuh` Q8_1 publishes corrected.
* block `0006`: `mmvq-moe.cu` (PR #513).
* block `0007`: `gdn-norm-gate.cuh`, `norm.cu` (`rms_norm_q8_1_f32`), `unary.cu`
  (`unary_gated_q8_1_op_kernel`).
* block `0010`: nine `hc-mix.cu` Q8_1 writers (the four already-correct sites
  were left as they were).
* block `0011`: `norm.cu` (`rms_norm3_f32`, `rms_norm_hub_f32`).

`scripts/gate-hc-fusions.sh`'s fused-mixer anchors were re-derived for both
split states on the new tree (the Q8_1 correction moves the class's text), with
the old rows kept in the header history.

## Trees and gates

Block amendments only; no new block.  Default tree
`4d96652f49af6b4b9699a6b3498e2927714c83eb`, deterministic tip `4928650e8`
(base `8e821c729`).  `validate-set.sh` OK; whole-set `all` build clean;
`check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` ok; `check-offline-tests.sh`
PASS; coherence 4B `1c5d32ac537d` / 3-GPU `7e6229b260f6`; canonical
`gate-prefill-logits.sh` 0.000000 / 100.000 %; `gate-gdn-norm-gate.sh --kld`
PASS; `gate-gemma4-decode-fusions.sh` PASS; `gate-lora-fusion.sh` PASS;
`gate-hc-fusions.sh` PASS local and `-sm tensor`; GPU journal clean.

| what | where |
|---|---|
| block note | `patches/README.md` 261215.019 amendment |
| engineering facts | `INVARIANTS.md` r537 |
| benchmark record | `benchmarks/2026-12-15-pr513-q8_1-sum.md` |
| contributor | `CONTRIBUTORS.md` (PR #513, `register`) |
| archived submission | this directory (`README.md`, `BETA-TESTING.md`, `fused-glu-q8-sum.patch.AS-SUBMITTED`) |
