# A1 resolution — the fused Q6_K hc mixer is exact (bit-identical to the chain) and default ON (r564, 2026-12-18)

**Item:** A1 of `AUDIT.md` / `AUDIT-r542.md` (`LLAMA_HC_MIX_Q6K`, the r514 Q6_K hc-up fused mixer, default-on at
0.0225-0.0239 mean KLD / ~93.8 % same-top-p against the unfused chain at `ub = 8`, over the 0.005 / 98.0 % limits).

**Finding.**  The r514 fused Q6_K mixer differed from the chain for three independent reasons: the down Q8_0 dot
split/reduction (the chain's `mul_mat_vec_q_ksplit` takes per-arch nwarps RDNA4=1 / RDNA3_5=2 / RDNA3_0=8 with its
own item mapping and reduction order), the Q6_K up dot entry point (`vec_dot_q6_K_q8_1` on RDNA3_5/generic/VDR1 vs
`_vdr2` on RDNA3_0/RDNA4), and the collapse's `DSV4_HC_PRE` FMA contraction.  Disabling the fusion restored
`-0.000000 / 100.000 %` on all three arches but cost ~30-45 % decode; the maintainer ruled that loss unacceptable
and directed an exact fused path instead while keeping the default ON.

**Fix (blocks `0010` + `0012`).**  `hc_mix_down_dots_exact<NT, NW, BPR>` replays the chain's down Q8_0 row
arithmetic per arch, with arithmetic-preserving speed work (hoisted weight block, compile-time `BPR=256` unrolled K
loop, `w_up` L2 prefetch blocks); `hc_mix_quant_v_exact` covers the `QV=false` silu+Q8_1 path; the rows8 kernel
selects the same Q6_K dot entry point as the chain dispatch; `ggml_hc_mix_set_dsv4_pre(dst_t,
cparams.fused_dsv4_hc_pre)` (op param 3, new setter in block `0010`, call in block `0012`) makes the collapse use
`__fmaf_rn` when the chain runs DSV4_HC_PRE.  `LLAMA_HC_MIX_Q6K` remains default ON and `=0` is the chain
kill-switch.  The Q8_0-up mixer is unchanged (A2 remains open).  No block was added or renumbered.

**Verification (tree `5ac4c796127e9cc16e07a71a816d18047348e6e1`, derived tip `4974c59d0`).**
* Reaching point Qwen4-35B-A3B `UD-IQ4_XS`, `-c 512 -b 512 -ub 8 --chunks 64 -ngl 99 -fa on -lzm on`,
  `ROCBLAS_USE_HIPBLASLT=0`: default vs chain base and `LLAMA_HC_MIX_Q6K=0` vs chain base both **0.000000 /
  100.000 %** on gfx1201 (3× R9700), gfx1100 (`fingon`) and gfx1151 (`halo`).
* Greedy 256-token default == off on all three (`1064 8e1cc9de1f6b`, `1140 1c3534fdf5f4`, `1186 c3cd95203ee5`);
  width probe W=1..8 PASS maxdiff 0 with identical logs; `test-backend-ops -o HC_MIX -o HC_COMBINE_MIX` 23/23
  per backend on all three; `gate-hc-fusions.sh` PASS on all three (`464 1dc9d7654a91`, `462 dd4b8b6abb62`,
  `442 121688d4cf5f`) with non-vacuous census.
* Canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh`
  OK; `check-gpu-faults.sh` clean; whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, tree match,
  closure 0, rung 0 unexplained / 3 new); `check-rung-file-sets.py --old v20-c4b6890f8-r563` 0 unexplained / 0 moved.
* Performance (`llama-bench --lazy-mode off`, interleaved): gfx1201 1× R9700 tg128 **110.65/110.54 vs 76.77/76.02
  (+44.8 %)**; gfx1100 **145.2 vs 112.7 (+28.8 %)**; gfx1151 **59.2 vs 55.9 (+5.8 %)**; pp128 flat on all three.
  Against a fresh old-divergent r563 build (interleaved, same flags; temporary remotes build dirs removed and source
  restored after): gfx1100 exact **145.80/145.76** vs old-divergent **145.60/145.56** (flat, +0.1 %); gfx1151 exact
  **59.14/59.16** vs old-divergent **61.71/61.74** (**-4.2 %**); local gfx1201 exact 110.6 vs ~111.6 (~-0.9 %).
  Exactness is free on gfx1100, ~1 % below on gfx1201 and ~4 % below on gfx1151 relative to the old divergent kernel.

**Carried-over finding for A3 (not shipped here).**  Adding `#pragma clang fp contract(off)` to `dsv4_hc_pre` /
`dsv4_hc_pre_f32_vec4` makes `LLAMA_FUSED_DSV4_HC_PRE=1` bit-identical to `=0` on gfx1201; it is not shipped here
because it moves every qwen4exp default text/anchor (A3 remains open).

Full record: `benchmarks/2026-12-18-hc-mix-q6k-exact.md`; `INVARIANTS.md` r564; `DIAGNOSTIC.md` §59;
`GREEDY-PURITY.md` §123; `ENVIRONMENT.md` §59; `patches/README.md` 261218.027; `WORKLOG.md` 261218.027.

**A2-A3 and A5-A6 and the policy/record work remain open** under `TODO` #474; this resolves A1 only.
