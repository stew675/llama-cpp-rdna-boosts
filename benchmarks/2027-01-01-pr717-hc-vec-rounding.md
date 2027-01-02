# PR #717 -- vectorized DSV4 hyper-connection kernel rounding and BF16 side-copy guard (r733 -> r734)

**Date:** 2027-01-01 (r734).  **Contributor:** `@briansp2020` / `bsp2020 <bsp2020@gmail.com>` (PR #717,
`wip/hc-vec-rounding-r732`).  **Delivery tree:** r733 `509c9e29...` -> r734 `591e535c...`
(`v20-2836c22f3-r734`).  **Block:** `0012` (`ggml/src/ggml-cuda/dsv4-hc.cu`, last-touch owner; blocks
0000/0001/0010 touch earlier rungs of the same file).

## What the PR fixes

The delivery's base `2836c22f3` carries upstream's vectorized hyper-connection kernels
`dsv4_hc_pre_vec` / `dsv4_hc_post_vec` (`n_tokens >= 32`).  They used plain `a*b + c`, which HIP
clang contracts to FMA, while the scalar kernels and `norm.cu`'s `DSV4_HC_POST -> RMS_NORM -> MUL`
kernel round every multiply and add (`dsv4_mul_rn`/`dsv4_add_rn`, `norm_mul_rn`/`norm_add_rn`, r566).
The patch applies the same RN helpers in the same accumulation order as the scalar kernels (including
the affine/gated branches and the post sum) and adds the BF16 side-copy guard
`!x16 && !w16 && dst16 == nullptr && store_f32` to the 16-byte `dsv4_hc_pre_vec` path, which previously
neither filled the registered `dst16` copy nor honoured BF16-only inputs (`x16`/`w16`); the vec4 path
already handled `dst16`/`store_f32` and guarded `x16`/`w16`.

## Assessment and reproduction (local gfx1201, ROCm 10.2, Qwen4-35B-A3B models)

**Prepatch (r733) defects reproduced:**
- `Qwen4-35B-A3B-Q4_K_M` (2 devices `-sm tensor`, `-ctk/-ctv q8_0`, wikitext, ctx 512 / chunks 2 / ub 512):
  default vs `GGML_CUDA_HC_POST_RMS=0` reads max KLD 0.292650 / same-top-p 95.882 %.
- Isolated op arms vs true chain on the same model at ctx 128 / chunks 2 / ub 128 (1 GPU, `-ncmoe 40`,
  `ROCBLAS_USE_HIPBLASLT=0`): `post_op` mean KLD 0.022702 +- 0.008646 / 98.413 %, `post_vec` 0.018678
  +- 0.006505 / 97.619 %; `pre_op` was exact because the delivered vec4 path already rounded.
  After the patch all three read `-0.000000` / 100.000 % against the true chain, and default vs
  `GGML_CUDA_HC_POST_RMS=0` reads `-0.000000 +- 0.000001` / 100.000 %.
- Default output moves as expected for a rounding correction: Qwen4 Q4_K_M ctx 512 / chunks 2 / ub 512
  PPL 4.939621 (r733) -> 4.9176 (r734); the exact chain is unchanged.
- The numeric register row `A3-dsv4-hc-pre-post` (`Qwen4-35B-A3B-UD-Q4_K_XL`, ctx 2048 / chunks 8 /
  ub 2048, `--ab "LLAMA_FUSED_DSV4_HC_PRE=0 LLAMA_FUSED_DSV4_HC_POST=0"`) reads `-0.000000` / 100.000 %
  (base PPL 5.3055) on r734 and remains `exact`.

**Contributor results recorded as theirs (not re-run here; their model file is not on this host):**
r732 on 2x R9700 `-sm tensor`, Qwen3.8-Flash-Next UD-IQ4_XS, `--n-cpu-moe 48`, q8_0 KV, wikitext, 8K:
`GGML_CUDA_HC_POST_RMS=0` vs default read 0.015585 +- 0.000792 / 97.2 % same top token on r732 and
0.000000 / 100 % with the patch; half-depth IQ3_XXS detector 0.272700 / 51.5 % -> 0.000000 / 100 %.
Their prefill speed table (half-depth `llama-bench pp4096`, order r732/patch/patch/r732) was
6865/6928/7031/7044 t/s (no slowdown beyond ~2.6 % spread); `test-backend-ops` `DSV4_HC_PRE` 30/30 and
`DSV4_HC_POST` 34/34; no GPU faults.  Default PPL moved 2.0329 -> 2.0585 (one chunk +/-0.05).

**Our validation on r734:** `gate-hc-fusions.sh` PASS on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`)
with the new prefill-width KLD arms (all three arms bit-identical to chain) and every hard text arm
byte-identical to the true chain; `test-backend-ops` `DSV4_HC_PRE` 30/30 and `DSV4_HC_POST` 34/34 per
backend on gfx1201; canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; whole-set builds rc 0 all
three arches; coherence 4B `7e6229b260f6` (gfx1201/gfx1151), 9B `0fcee4c7c9cb` (gfx1100).

## Residuals (not caused by this PR, left as-is)

- `dsv4_hc_weights_f32` (`dsv4-hc.cu`) and `scale_f32` (`scale.cu`) still use plain `a*b + c`; both are
  token-count independent (noted by the contributor, recorded in `INVARIANTS.md` r734).
- BF16 side-copy path: no local model reaches the HC16 marking pass on the available Qwen4 files (the
  marking pass is keyed to the Flash-Next 320/10240 low-rank shape); `gate-mmb-hc16.sh` on halo reads
  default/on coherent and byte-identical (`234 chars sha=febc6b0b3f05`) but its fault/short controls are
  vacuous/failing on that file (`fault NOT CORRUPT`, short raw HTTP 400) -- a pre-existing gate/model
  baseline issue, recorded in `WORKLOG.md` 270101.029.
