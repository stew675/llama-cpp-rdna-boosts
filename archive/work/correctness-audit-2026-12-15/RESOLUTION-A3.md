# A3 resolution — DSV4_HC_PRE / _POST made bit-identical to the chain (r566, 2026-12-18)

**Item:** A3 of `AUDIT.md` / `AUDIT-r542.md` (`LLAMA_FUSED_DSV4_HC_PRE` / `_POST`, the DeepSeek-V4 hyper-connection
pre/post fused ops that qwen4exp also builds).  The recorded numeric-arm readings were 0.0132-0.0279 mean KLD /
~96 % same-top-p against the unfused chain, class- and point-dependent, over the 0.005 / 98.0 % limits.

**Finding.**  The fused ops and their fused consumers contracted a `MUL` and the following `ADD` into an FMA where
the model's unfused chain runs each `MUL` and `ADD` as its own kernel and rounds each product before the add.  The
affected paths were the PRE op's collapse (gated/affine/non-gated and the vec4 form), the POST op's
`x*p + residual/comb` sum, the POST+`RMS_NORM`+`MUL` fused kernel's post sum, the `hc_gate_mix` lowering of
`DSV4_HC_PRE` (it passed `use_fma=true`), and the fused hc-mixer collapse (A1 had added a `dsv4_fma` branch to
follow the PRE op's FMA).  Separately, the standalone `SCALE,UNARY,SCALE,DSV4_HC_POST` fold pre-empted the
`DSV4_HC_POST -> RMS_NORM -> MUL` (`GGML_CUDA_HC_POST_RMS`) matcher whenever a post+rms window followed, so the
combined post+norm pass was not actually reached on the default path.  The opt-in HC16 producer-slot arm
(`GGML_CUDA_MMB_HC16=1`, mean KLD 0.015575 / 95.259 % at its ctx-1024 point) is a separate BF16 producer-rounding
numerics arm, stays opt-in and is not part of the A3 F32-class claim.

**Fix (blocks `0010` + `0012`; no block added or renumbered; tree
`6b25d8f39592a9d51a65fc6c5163faa731e01133`, derived tip `e93e0195d`).**
* **Block `0010` (`hc-mix.cu`, `ggml.h`, `ggml.c`).**  `hc_mix_collapse_inject` and the BF16 up collapses take the
  chain's separate MUL/ADD roundings (`#pragma clang fp contract(off)` with the same term order); the A1
  `dsv4_fma` branch is removed from `hc_mix_up_collapse_q8_rows8`, and `ggml_hc_mix_set_dsv4_pre()` (op param 3)
  is retired from `ggml.h`/`ggml.c` (decision rows in `patches/FILE-SET-RETIREMENTS.tsv`, `v20-c4b6890f8-r565`,
  block `0010`).  The Q8_0-up mixer remains its own arithmetic (A2 open).
* **Block `0012` (`dsv4-hc.cu`, `norm.cu`, `hyperconn.cu`, `ggml-cuda-try-fuse.cu`, `qwen4exp.cpp`,
  `llama-context.cpp`).**  `dsv4_mul_rn`/`dsv4_add_rn` (HIP `v_mul_f32_e32`/`v_add_f32_e32`, CUDA `__fmul_rn`/
  `__fadd_rn`) implement explicit RN mul/add in `dsv4_hc_pre` (gated/affine/non-gated), `dsv4_hc_pre_f32_vec4`
  and `dsv4_hc_post`, with each sum starting at its first term and the affine/gated branches doing sigmoid then
  multiply instead of a divide; `norm.cu`'s `dsv4_hc_post_rms_f32` uses `norm_mul_rn`/`norm_add_rn` for the post
  sum (the RMS square-sum line keeps matching `rms_norm_f32`); `hyperconn.cu` stops passing `use_fma=true` to the
  DSV4_HC_PRE lowering; `qwen4exp.cpp` drops the setter call and updates `build_hc_mix`'s comment;
  `llama-context.cpp` records that the split-dependent `meta_split_active` POST default is now a historical
  choice, not a numerics difference.  `ggml-cuda-try-fuse.cu` gives the `DSV4_HC_POST -> RMS_NORM -> MUL`
  matcher priority over the standalone post fold when that window follows (both standalone matchers check
  `hc_post_rms_candidate()`), so the combined pass fires by default on prefill.

**Verification (final tree `6b25d8f39592a9d51a65fc6c5163faa731e01133`; local gfx1201 3× R9700,
`ROCBLAS_USE_HIPBLASLT=0`).**
* Qwen4-35B-A3B UD-Q4_K_XL in-domain (`ctx 2048`, `chunks 8`, `ub 2048`), 2-device `-sm layer` and 3-device
  `-sm tensor`: default, `PRE=1 POST=0`, `PRE=0 POST=1` and `GGML_CUDA_HC_POST_RMS=0` all vs their chain bases
  **-0.000000 / 0.000000, 100.000 % PASS** (the recorded pre-fix baseline was 0.0077-0.0079 / ~97.2-97.4 %).
* Qwen4-35B-A3B UD-IQ4_XS in-domain, 2-device `-sm layer` and `-sm tensor`: default/PRE/POST **0.000000 /
  100.000 % PASS** on both (pre-fix 0.0075-0.0082 / ~97.1-97.4 %).
* Flash-Next IQ4_NL PROJFIX (chain mixer, wikitext `ctx 512`, 3-device `-sm layer`): 10-chunk point (base PPL
  1.7875) default/PRE/POST **-0.000000 / 100.000 % PASS**; 40-chunk point (base PPL 2.7506, recorded on this
  tree) default/PRE/POST **0.000000 / 100.000 % PASS**.  The old pre-fix PRE arm read 0.023725 / 96.588 %.
* Flash-Next BF16-hc GSQ-IQ3_XXS (fused mixer, wikitext `ctx 512`, 10 chunks, 3-device `-sm layer`, base PPL
  1.9397): default/PRE/POST **-0.000000 / 100.000 % PASS** (old pre-fix PRE 0.016071 / 97.020 %, POST
  0.016490 / 97.255 %).  HC16 opt-in stays out of this table (its own 0.015575 / 95.259 % numerics arm).
* Greedy 256-token text: Qwen4 UD-IQ4_XS layer default == chain (`1041 00d61f199dcc`) and tensor
  (`864 2617db3429d7`); Flash-Next IQ4_NL PROJFIX layer (`577 2de031b19019`) and tensor
  (`560 446ff96dc209`) default == chain; BF16-hc GSQ-IQ3_XXS layer (`504 b7460d37f3d0`) and tensor
  (`506 a6cf1c915938`) default == chain.  Qwen4 UD-Q4_K_XL with `LLAMA_FUSED_HC_MIX=0` default == chain on
  layer (`1108 9cf3ea554a81`) and tensor (`971 ddf47480161c`), isolating A3; the remaining default-vs-chain
  residual (layer `1019 a5a711bf8bbd`, tensor `927 b0ff1b1b318a`) is A2 (Q8_0 mixer).
* Oracles and gates: `test-backend-ops -o DSV4_HC_PRE -o DSV4_HC_POST` **29/29**; `-o HC_MIX -o
  HC_COMBINE_MIX` **23/23**; `test-logits-width-probe` Q4_K_XL and IQ4_XS `P=1024 ub=512` **PASS maxdiff 0**
  (flat and boundary); canonical `gate-prefill-logits.sh` **0.000017 / 99.922 % PASS**; `gate-hc-fusions.sh`
  PASS on both split states (tensor: chain and every hard arm 438 `f346d80be400`, post+rms census 834 `fused=1`
  lines; layer: chain 436 `01e567764365`, mix/all 438 `f346d80be400` from A2, hard arms byte-identical, post+rms
  census 273 `fused=1` lines; `GGML_CUDA_HC_POST_RMS=0` silent in both).  Whole-set `all` build rc 0
  (`libggml-hip.so` sha256 `ab11b50e…`); `validate-set.sh` PASS (strict 21/21, applied tree matches, closure 0,
  block syntax 66 == ratchet); `check-rung-file-sets.py --old v20-c4b6890f8-r565` 0 unexplained / 2 retired
  setters allowed; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-gpu-faults.sh` clean.
* Remotes re-synced with the final `ggml-cuda-try-fuse.cu`, rebuilt rc 0: `fingon` (gfx1100) and `halo`
  (gfx1151) both `test-backend-ops` DSV4 **29/29**, `hc-post-rms: ... fused=1` **154** lines per run, and
  Qwen4 UD-IQ4_XS greedy 64-token default == chain (`fingon` 344 `352f02f0d76c`, `halo` 320
  `65d0c4d26999`).
* Performance (`--lazy-mode off`, interleaved old r565 vs new): Qwen4 UD-Q4_K_XL 2-device layer pp512
  4418/4430 vs 4424/4407, pp2048 4497/4469 vs 4481/4475, tg64 flat 77.4-78.1 vs 77.4-77.5; 3-device tensor
  pp512 4086/4128 vs 4103/4121, pp2048 3914/3895 vs 3914/3903, tg64 flat 103.6-104.1; 1-device Q4_K_M pp256 /
  pp512 3634/3561 and 4801/4789 vs old 3619/3593 and 4829/4801, tg64 ~102.2-102.6.  Exactness cost is within
  noise (<1 %).  With the matcher priority fix the POST default path is on par with / slightly better than the
  chain (3-device tensor pp512 ~4242 vs ~4245; pp2048 ~3986/3989 vs ~3951/3971); before the fix it was 2-3 %
  slower because the chain's combine+norm pass ran where the fused path had lost the combined pass.  PRE fusion is
  neutral.  `llama-batched-bench -npl 1,4,8` layer/tensor flat within noise (e.g. tensor B=8 PP
  3836.88/3865.92/3817.85, TG 510.64/511.88/510.63).

Full record: `benchmarks/2026-12-18-dsv4-hc-pre-post-exact.md`; `INVARIANTS.md` r566; `DIAGNOSTIC.md` §7.4/§59;
`GREEDY-PURITY.md` §61; `ENVIRONMENT.md` §7.4/§59; `patches/README.md` 261218.031; `WORKLOG.md` 261218.031.

**A2 and A5-A6 remain open** under `TODO` #474; this resolves A3 only.  The delivery tree carries the r566
patches/release.json/gate/destination updates and awaits maintainer sign-off before commit/tag/push.
