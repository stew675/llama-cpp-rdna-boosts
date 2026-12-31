# R4b — gfx1151 routed Q4_K tile/occupancy tuning — candidate validated 2026-12-30 (not folded)

Release tree `1174918da9fd52e1664c9b64548d4e37985e3d44` (`v20-96585a55b-r707`), build `41c967993`.
Model: Qwen4-35B-A3B **UD-Q4_K_M** (`halo` gfx1151, `fingon` gfx1100 for the no-regression check), q8_0 KV,
`-b 2048 -ub <ub>`, `-ngt 0`/`-r 2`, `HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`.
Off arm = `GGML_CUDA_MMB_TYPES=iq4_nl,iq3_s,iq4_xs,iq3_xxs,q8_0,q5_1,q3_k,q4_0,q4_1,q5_0,mxfp4,nvfp4,iq2_s,iq2_xs,iq2_xxs`
(disables only the k-quant routed exact path; the other routed types stay on).

## Baseline on r707 (clock-stabilised interleaved, 3 pairs per arm)

The box wakes at 600 MHz; without a warm-up the first arms read ~1000-1200 t/s and the parent's relative
deltas were noise.  After a pp4096 warm-up (sclk 2488 MHz) the three pairs are tight:

| shape (T per ubatch) | pp512 | pp2048 | pp4096 |
|---|---:|---:|---:|
| `-ub 512` (T=512, every expert < 64 rows -> BM=64/BN=32 small tile) | **-0.86 %** | **-0.81 %** | **-0.32 %** |
| `-ub 1024` (T=1024) | pp1024 **+0.38 %** | pp2048 **+0.66 %** | pp4096 **+0.86 %** |
| `-ub 2048` (T=2048 -> BM=128/BN=128 big tiles) | pp512 (T=512) **-1.11 %** | pp2048 **+1.28 %** | pp4096 **+1.30 %** |

So the residual is **not** the big-tile path (parent's "pp4096 -1 %" did not reproduce once clocks settled):
on gfx1151 the routed k-quant exact path **loses 0.3-1.1 % in the T<=512 small-tile band** and **wins
0.4-1.3 % at T >= 1024** (small at 1024, big-tile at 2048).  The 512-token ubatch is the common
llama-cli/server prefill shape, so the loss matters more than the big-tile win.

## Candidate (campaign patch, not folded)

`patches/2026-12-30-r4b-kquant-routed-gfx1151-tmin.diff`
(sha256 `d84f774274e60f815ac752fff97b02043f6dfccaab10d66ac8fa246d9443510b`): in
`ggml_cuda_mmb_supported_mmid()` (`ggml/src/ggml-cuda/mmb.cu`, block `0016`), after the existing
`T < t_min` check:

```c
if (GGML_CUDA_CC_IS_RDNA3_5(cc) && T < 1024 &&
    (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K)) return false;
```

`ggml_cuda_mmb_supported_glu()` already ends in `ggml_cuda_mmb_supported_mmid(...)` for both weights, so the
fused routed GLU takes the same decision; no second site and no new env var.

## Verification (candidate build `41c967993` + patch)

* **halo timing** (same 3-pair protocol, after warm-up):
  * `-ub 512`: pp512 **-0.01 %**, pp2048 **+0.22 %**, pp4096 **-0.14 %** (the loss is gone; the small-tile
    band is stock routed-compact MMQ);
  * `-ub 2048`: pp512 **+0.21 %** (T=512, stock), pp2048 **+1.13 %**, pp4096 **+1.22 %** (big-tile win kept).
* `test-backend-ops` (halo): `MUL_MAT_ID` q4_K **181/181**, q5_K **24/24**, q6_K **24/24**,
  `MUL_MAT_FUSION -p type=q4_K` **170/170**.
* **greedy text** (halo, `-b 2048 -ub 2048 -c 8192 -f prose-rdna-boosts.txt -n 24 --seed 42 --temp 0`, no
  `-lv`): default (exact k-quant at T=2048) == off (`141 chars sha=fcd324065c6d`).
* **prefill-logit KLD** (halo, `gate-prefill-logits.sh --model Q4_K_M --ctx 2048 --chunks 4 --ub 2048 --kv
  q8_0 --ab "GGML_CUDA_MMB_TYPES=<off csv>" --pin "MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0"`):
  base PPL 6.9681, candidate **0.000000 / 100.000 %** PASS.
* `llama-batched-bench -npp 512 -ntg 32 -npl 1,4,8 -b 2048 -ub 512 -c 20480` rc 0 (S_PP 1517.95 / 1554.96 /
  673.40 t/s at B1/B4/B8; S_TG 41.66 / 60.70 / 182.25).
* **gfx1100 unaffected**: fingon build rc 0; Qwen4 UD-Q4_K_S at T≈650 still fires the exact routed k-quant
  census (`q4k=(glu_big=31,glu_small=31) q5k=(gemm_big=39,gemm_small=39)`) — the gate is RDNA3_5-only.
* Both boxes restored clean to r707 and rebuilt (rc 0); `check-shlib-symbols.sh` **16/16** and
  `check-gpu-faults.sh` **clean** on both after the runs.

## Decision / status

Candidate validated, **NOT folded** (fold is a maintainer decision; block `0016` owns `mmb.cu`; no new env,
option, block or `TODO`).  If folded it should carry the usual delivered set build + `validate-set.sh` +
`check-rung-file-sets.py` and the numeric-register check (it selects between the recorded-exact routed path
and stock MMQ — no new arithmetic mechanism).  Left as a campaign patch backup with the row/sha256 in
`patches/README.md`.
