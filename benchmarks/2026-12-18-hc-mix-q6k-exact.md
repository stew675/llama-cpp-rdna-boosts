# r564 — correctness audit A1: the fused Q6_K hc mixer is exact (bit-identical to the chain) and default ON

**Date** 2026-12-18.  **Boxes** gfx1201 (3× Radeon AI PRO R9700, Ryzen 9 9950X3D, 91 GiB RAM, ROCm 10.2.0),
gfx1100 (`fingon`, 1× RX 7900 XTX, ROCm 10.2.0) and gfx1151 (`halo`, 1× Strix Halo, ROCm 10.2.0).
**Tree** `5ac4c796127e9cc16e07a71a816d18047348e6e1` (derived tip `4974c59d0`), `v20-c4b6890f8-r564`,
blocks `0010` + `0012` amended, all other blocks replayed strictly.

## 1. What A1 was and the chosen outcome

Item **A1** of `archive/work/correctness-audit-2026-12-15/AUDIT.md` / `AUDIT-r542.md`: the r514 Q6_K hc-up fused mixer
(`LLAMA_HC_MIX_Q6K`, Qwen4-35B-A3B UD-IQ4_XS) was default-on with a documented divergence of **0.0225-0.0239
mean KLD / ~93.8 % same-top-p** against the unfused chain at `ub = 8` (limits 0.005 / 98.0 %).  Making the mixer
opt-in restored `-0.000000 / 100.000 %` but cost ~30-45 % decode.  The maintainer's direction (2026-12-18): a
~30 % decode loss is not acceptable; implement an exact fused path instead.  The temporary default-off draft was
discarded; the resolution keeps the fused path **default ON** and makes it **bit-identical to the unfused chain**,
with `LLAMA_HC_MIX_Q6K=0` as the chain kill-switch.  The Q8_0-up mixer is unchanged (audit A2 remains open).

## 2. Root causes (three independent arithmetic differences)

1. **Down Q8_0 dot split/reduction.**  The chain's `mul_mat_vec_q_ksplit` / `calc_nwarps_weight(Q8_0, ...)`
   takes per-arch nwarps **RDNA4 = 1, RDNA3_5 = 2, RDNA3_0 = 8** with a fixed per-lane item mapping and
   cross-warp reduction order.  The r514 down kernel hardcoded 8 warps and reduced in another order; the changed
   association alone gave ~0.022 KLD after MoE routing amplification.
2. **Q6_K up dot entry point.**  The chain selects `vec_dot_q6_K_q8_1` on RDNA3_5, generic/CUDA builds and under
   `-DGGML_HIP_Q6K_DENSE_VDR1`, and `vec_dot_q6_K_q8_1_vdr2` on RDNA3_0/RDNA4.  The fused rows8 kernel always
   called `_vdr2`, giving ~0.024 KLD on gfx1151 only.
3. **DSV4_HC_PRE FMA contraction.**  With the default `LLAMA_FUSED_DSV4_HC_PRE=1`, the chain collapse contracts
   `sum += x*g` with an FMA; the fused collapse used `#pragma clang fp contract(off)`.  The fused path now reads
   `cparams.fused_dsv4_hc_pre` through op param 3 (`ggml_hc_mix_set_dsv4_pre`) and uses `__fmaf_rn` when the chain
   would run the DSV4_HC_PRE op.

## 3. Exact implementation (blocks `0010` + `0012`)

* **Block `0010` (`ggml/src/ggml-cuda/hc-mix.cu`, `ggml/include/ggml.h`, `ggml/src/ggml.c`).**
  - `hc_mix_down_dots_exact<NT, NW, BPR>`: chain-exact Q8_0 down/inject dots (one block per row, per-arch NW
    1/2/8, same item mapping / sequential K order / cross-warp reduction order).  Arithmetic-preserving speed
    work: hoist the weight block load out of the token loop; template `BPR = 256` for the `hc_dim = 8192` shape
    (compile-time unrolled K loop); prefetch-only leading blocks warm `w_up` into L2.  The per-thread additions
    and reductions are unchanged.
  - `hc_mix_quant_v_exact`: `silu(lo/hc)` + Q8_1 quantizer for the `QV=false` path (RDNA3_5 / `HC_MIX_PIPE=0`).
  - `hc_mix_up_collapse_q8_rows8<NT, QV, Q6K>`: Q6_K dot entry point selected per arch/build to match the chain
    dispatch; collapse takes `dsv4_fma` and uses `__fmaf_rn` when the chain runs DSV4_HC_PRE.
  - `ggml_hc_mix_set_dsv4_pre()` sets op param 3 (the setter declaration is in `ggml.h` and definition in
    `ggml.c`).
* **Block `0012` (`src/models/qwen4exp.cpp`).**  `LLAMA_HC_MIX_Q6K` default stays ON (`=0` kill-switch);
  `up_q6k` requires `w_inject_f` Q8_0 or null; `build_hc_mix` calls
  `ggml_hc_mix_set_dsv4_pre(dst_t, cparams.fused_dsv4_hc_pre)`.
* No block was added, renumbered or moved between block ranges.  `check-block-closure.py` reads 0 (CLOSED);
  `validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, closure 0, rung 0 unexplained / 3 new defines,
  block syntax 66 unchanged); `check-rung-file-sets.py --old v20-c4b6890f8-r563` 0 unexplained / 0 moved.

## 4. Exactness verification (folded tree, all three arches)

Reaching point: Qwen4-35B-A3B `UD-IQ4_XS`
(`/llm/models/Qwen4/35B-A3B/IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`),
`llama-perplexity -f /llm/models/wikitext-2-raw/wiki.test.raw -c 512 -b 512 -ub 8 --chunks 64 -ngl 99 -fa on
-lzm on --kl-divergence --kl-divergence-base <chain base>`, `ROCBLAS_USE_HIPBLASLT=0`.  Local gfx1201 used
`HIP_VISIBLE_DEVICES=0,1,2`; the remotes used `HIP_VISIBLE_DEVICES=0`.

| arch / box | default vs chain base | `LLAMA_HC_MIX_Q6K=0` vs chain base |
|---|---:|---:|
| gfx1201 local | **0.000000 ± 0.000000 / 100.000 %** | **0.000000 ± 0.000000 / 100.000 %** |
| gfx1100 `fingon` | **-0.000000 ± 0.000000 / 100.000 %** | **-0.000000 ± 0.000000 / 100.000 %** |
| gfx1151 `halo` | **-0.000000 ± 0.000000 / 100.000 %** | **-0.000000 ± 0.000000 / 100.000 %** |

On halo the default `DSV4_HC_PRE=1` matches chain pre1 exactly; the pre0-vs-pre1 gap is the pre-existing A3 numeric
arm (see §7).  Greedy 256-token text default == off on all three (`--seed 42 --temp 0 --single-turn
--no-display-prompt`, prose prompt, no `-lv`): local `1064 chars sha=8e1cc9de1f6b`, gfx1100 `1140
1c3534fdf5f4`, gfx1151 `1186 c3cd95203ee5`.  `test-logits-width-probe` W=1..8 (P=256 + boundary P=508,
`prose-rdna-boosts.txt`) PASS with worst maxdiff **0** on all three, and the default/off probe logs are
byte-identical.  `test-backend-ops -o HC_MIX -o HC_COMBINE_MIX`: 23/23 tests per backend, 4/4 backends on
gfx1201, 2/2 on both gfx11 boxes.  `gate-hc-fusions.sh` PASS on all three with non-vacuous census (`w_up=q6_K`
`lowrank256-rows8` default, no Q6_K line with `LLAMA_HC_MIX_Q6K=0`): gfx1201 `464 1dc9d7654a91`, gfx1100
`462 dd4b8b6abb62`, gfx1151 `442 121688d4cf5f`.  Canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**;
`check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-gpu-faults.sh` clean; whole-set `all` build rc 0.

## 5. Performance (exact path recovers the r514 kernel)

`llama-bench -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 128 -n 128 -r 2 --lazy-mode off`, interleaved
default / `LLAMA_HC_MIX_Q6K=0` / off / default, single device per box, `ROCBLAS_USE_HIPBLASLT=0`:

| box | default tg128 (t/s) | `LLAMA_HC_MIX_Q6K=0` tg128 (t/s) | decode delta | pp128 |
|---|---:|---:|---:|---|
| gfx1201 1× R9700 | **110.65 / 110.54** | 76.77 / 76.02 | **+44.8 %** | flat (2045-2052 vs 2056-2065) |
| gfx1100 `fingon` | **144.85 / 145.63** | 112.95 / 112.45 | **+28.8 %** | flat/noisy (~1850) |
| gfx1151 `halo` | **59.15 / 59.16** | 55.93 / 55.92 | **+5.8 %** | flat (1033.6/1015.2 vs 1032.6/1026.7) |

Against the **old divergent r563 tree** (`f497881ae5457e10fcedc0f1cc381b008ab26ca2`), built in a temporary
`build-rocm-olddiv` directory on each remote and measured interleaved with the exact default using the identical
command/model/flags:

| box | exact default tg128 (t/s) | old-divergent r563 tg128 (t/s) | exact vs old-divergent | pp128 |
|---|---:|---:|---:|---|
| gfx1201 1× R9700 | 110.65 / 110.54 | ~111.6 (prior-session checkpoint) | **~-0.9 %** | flat |
| gfx1100 `fingon` | **145.80 / 145.76** | 145.60 / 145.56 | **+0.1 % (flat)** | flat (~1826-1844 vs 1831-1858) |
| gfx1151 `halo` | **59.14 / 59.16** | 61.71 / 61.74 | **-4.2 %** | flat (~1006-1026 vs 1019-1031) |

So exactness is free on gfx1100, costs ~0.9 % on gfx1201 and ~4.2 % on gfx1151 relative to the old divergent
kernel; against the default-off revert it retains **+44.8 % / +28.8 % / +5.8 %** decode.  The arithmetic-preserving
optimizations (hoisted weight block, compile-time BPR=256 unrolled K loop, `w_up` prefetch blocks) took the WIP
exact path from ~97-104 tg128 to ~110.6 on the local R9700.

## 6. Records

`DIAGNOSTIC.md` §59, `GREEDY-PURITY.md` §123, `ENVIRONMENT.md` §59, `INVARIANTS.md` r564,
`patches/README.md` 261218.027 (and blocks `0010`/`0012` notes), `WORKLOG.md` 261218.027,
`archive/work/correctness-audit-2026-12-15/RESOLUTION-A1.md`; raw logs `~/gate-a1-local/` (local) and
`~/gate529/logs-a1/` (remotes, including `cmp-{exact,olddiv}-{1..4}.log` for the old-divergent
comparison; the temporary remote `build-rocm-olddiv` directories were removed and the exact source restored
byte-identically after measurement).

## 7. Carried-over finding for audit A3 (not shipped)

Adding `#pragma clang fp contract(off)` to `dsv4_hc_pre` and `dsv4_hc_pre_f32_vec4` makes
`LLAMA_FUSED_DSV4_HC_PRE=1` bit-identical to `=0` on gfx1201 (and the fused Q6_K mixer matches chain pre0 when
`LLAMA_FUSED_DSV4_HC_PRE=0`).  It is NOT shipped here because it moves every qwen4exp default text/anchor; audit
A3 remains open.
