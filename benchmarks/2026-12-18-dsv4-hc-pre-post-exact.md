# r566 — correctness audit A3: DSV4_HC_PRE / _POST made bit-identical to the chain

**Date** 2026-12-18.  **Box** gfx1201, 3x Radeon AI PRO R9700, Ryzen 9 9950X3D, 91 GiB RAM, **ROCm 10.2.0**
(`-gfx120X`).  **Tree** `6b25d8f39592a9d51a65fc6c5163faa731e01133` (derived tip `e93e0195d`), blocks `0010` +
`0012` amended, all other blocks replayed strictly.  **Reaching classes** Qwen4-35B-A3B (Q8_0-up / Q6_K-up fused
mixer, chain and fused DSV4 ops), Flash-Next IQ4_NL PROJFIX (chain mixer), Flash-Next GSQ-IQ3_XXS with BF16-hc
(fused mixer).

## 1. What changed

The DSV4_HC_PRE / _POST fused ops and their fused consumers contracted `MUL` + `ADD` into an FMA where the chain
runs each op separately and rounds each product before the add.  Block `0012`'s `dsv4-hc.cu` / `norm.cu` now use
explicit RN mul/add helpers (`dsv4_mul_rn`/`dsv4_add_rn` — HIP `v_mul_f32_e32`/`v_add_f32_e32`, CUDA
`__fmul_rn`/`__fadd_rn`) in `dsv4_hc_pre` (gated/affine/non-gated), `dsv4_hc_pre_f32_vec4`, `dsv4_hc_post` and
`dsv4_hc_post_rms_f32` (`norm_mul_rn`/`norm_add_rn`), with each sum starting at its first term and the gated /
affine branches doing sigmoid then multiply.  Block `0010`'s `hc-mix.cu` collapse arithmetic is non-contracted
too (`hc_mix_collapse_inject`, the BF16 up collapses; the A1 `dsv4_fma` branch is removed and the
`ggml_hc_mix_set_dsv4_pre` setter is retired from `ggml.h`/`ggml.c`, recorded in `patches/FILE-SET-RETIREMENTS.tsv`).
Block `0012`'s `hyperconn.cu` stops passing `use_fma=true` to the `DSV4_HC_PRE` lowering, and
`ggml-cuda-try-fuse.cu` gives the `DSV4_HC_POST -> RMS_NORM -> MUL` matcher priority over the standalone
`SCALE,UNARY,SCALE,DSV4_HC_POST` / `UNARY,SCALE,DSV4_HC_POST` folds when that window follows, so
`GGML_CUDA_HC_POST_RMS` fires by default on prefill.  The split-dependent POST default (`meta_split_active`)
stays as a historical choice; both explicit states are now text-identical.  The opt-in HC16 producer-slot arm
(`GGML_CUDA_MMB_HC16=1`, 0.015575 / 95.259 % at its own ctx-1024 point) is a separate BF16 producer-rounding
numerics arm, is not part of this F32-class claim, and stays off by default.

## 2. Reconciled exactness table by class / point / arm (DSV4 §6.1)

All comparisons are `ROCBLAS_USE_HIPBLASLT=0` pinned.  "old" is the pre-r566 build (`build-rocm-old`, r565);
"new" is r566.  `PRE=1 POST=0` / `PRE=0 POST=1` isolate one op; `default` is the shipped default; `rms0` is
`GGML_CUDA_HC_POST_RMS=0`.  Base arm is the true chain (`PRE=0 POST=0`, chain mixer/combine).

| class / model | point | arm | old pre-fix mean KLD / same-top-p | new r566 mean KLD / same-top-p | verdict |
|---|---|---|---:|---:|---|
| Flash-Next IQ4_NL (chain mixer), historical r157/r148 record | 10 chunks | pre op | 0.027936 / 96.471 % | — | historical point, superseded |
| Flash-Next IQ4_NL (chain mixer), historical record | 40 chunks | pre op | 0.021542 / 95.814 % | — | historical point, superseded |
| Flash-Next IQ4_NL PROJFIX (chain mixer), base PPL 1.7875 | ctx 512, ch 10, 3 dev `-sm layer` | pre | 0.023725 / 96.588 % | **-0.000000 / 100.000 %** | **PASS** |
| same | same | default / post | not recorded | **-0.000000 / 100.000 %** | **PASS** |
| Flash-Next IQ4_NL PROJFIX, base PPL 2.7506 (recorded on r566) | ctx 512, ch 40, 3 dev `-sm layer` | default / pre / post | — | **0.000000 / 100.000 %** | **PASS** |
| Flash-Next BF16-hc GSQ-IQ3_XXS (fused mixer), base PPL 1.9397 | ctx 512, ch 10, 3 dev `-sm layer` | pre | 0.016071 / 97.020 % | **-0.000000 / 100.000 %** | **PASS** |
| same | same | post | 0.016490 / 97.255 % | **-0.000000 / 100.000 %** | **PASS** |
| Flash-Next BF16-hc (fused mixer), historical r236 record | ch 40 | pre | 0.013217 / 96.392 % | — | historical point, superseded |
| same | ch 40 | post | 0.013198 / 96.186 % | — | historical point, superseded |
| same, historical wikitext record | 20 × 512 | pre | 0.015568 / 96.451 % | — | historical point, superseded |
| Qwen4 UD-Q4_K_XL in-domain, base PPL 2.0112 | ctx 2048, ch 8, ub 2048, 2 dev `-sm layer` | pre | 0.007949 / 97.348 % | **-0.000000 / 100.000 %** | **PASS** |
| same | same | post | 0.007726 / 97.312 % | **-0.000000 / 100.000 %** | **PASS** |
| same | same | default / rms0 | — | **-0.000000 / 100.000 %** | **PASS** |
| Qwen4 UD-Q4_K_XL in-domain, base PPL 2.0075 | ctx 2048, ch 8, ub 2048, 3 dev `-sm tensor` | default | 0.007835 / 97.373 % | **-0.000000 / 100.000 %** | **PASS** |
| same | same | pre | 0.007944 / 97.214 % | **-0.000000 / 100.000 %** | **PASS** |
| same | same | post | 0.007878 / 97.202 % | **-0.000000 / 100.000 %** | **PASS** |
| same | same | rms0 | — | **-0.000000 / 100.000 %** | **PASS** |
| Qwen4 UD-IQ4_XS in-domain, base PPL 2.0125 | ctx 2048, ch 8, ub 2048, 2 dev `-sm layer` | pre | 0.007975 / 97.373 % | **0.000000 / 100.000 %** | **PASS** |
| same | same | post | 0.007704 / 97.361 % | **0.000000 / 100.000 %** | **PASS** |
| same | same | default | — | **0.000000 / 100.000 %** | **PASS** |
| Qwen4 UD-IQ4_XS in-domain, base PPL 2.0099 | ctx 2048, ch 8, ub 2048, 2 dev `-sm tensor` | default | 0.008047 / 97.080 % | **-0.000000 / 100.000 %** | **PASS** |
| same | same | pre | 0.008219 / 97.067 % | **-0.000000 / 100.000 %** | **PASS** |
| same | same | post | 0.007549 / 97.239 % | **-0.000000 / 100.000 %** | **PASS** |

The old per-class rows are **different points and different historical files**, which is what the §6.1
contradiction was: they are reconciled here as point-labelled rows, not interchangeable numbers.  The r566 result
is the same on every reaching class and split: **0.000000 / 100.000 %** against the chain.

## 3. Greedy 256-token text

Prompt `Write a short paragraph about the Eiffel Tower.`, `--seed 42 --temp 0 --single-turn`, no `-lv`.

| model / split | arm | chars / sha | equality |
|---|---|---|---|
| Qwen4 UD-IQ4_XS, 2 dev layer | default / chain | 1041 `00d61f199dcc` / 1041 `00d61f199dcc` | identical |
| Qwen4 UD-IQ4_XS, 2 dev tensor | default / chain | 864 `2617db3429d7` / 864 `2617db3429d7` | identical |
| Qwen4 UD-Q4_K_XL, 2 dev layer | `LLAMA_FUSED_HC_MIX=0` / chain | 1108 `9cf3ea554a81` / 1108 `9cf3ea554a81` | identical (A3 isolated) |
| Qwen4 UD-Q4_K_XL, 2 dev layer | default / chain | 1019 `a5a711bf8bbd` / 1108 `9cf3ea554a81` | A2 residual (Q8_0 mixer) |
| Qwen4 UD-Q4_K_XL, 3 dev tensor | `LLAMA_FUSED_HC_MIX=0` / chain | 971 `ddf47480161c` / 971 `ddf47480161c` | identical (A3 isolated) |
| Qwen4 UD-Q4_K_XL, 3 dev tensor | default / chain | 927 `b0ff1b1b318a` / 971 `ddf47480161c` | A2 residual (Q8_0 mixer) |
| Flash-Next IQ4_NL PROJFIX, 3 dev layer | default / chain | 577 `2de031b19019` / 577 `2de031b19019` | identical |
| Flash-Next IQ4_NL PROJFIX, 3 dev tensor | default / chain | 560 `446ff96dc209` / 560 `446ff96dc209` | identical |
| Flash-Next BF16-hc GSQ-IQ3_XXS, 3 dev layer | default / chain | 504 `b7460d37f3d0` / 504 `b7460d37f3d0` | identical |
| Flash-Next BF16-hc GSQ-IQ3_XXS, 3 dev tensor | default / chain | 506 `a6cf1c915938` / 506 `a6cf1c915938` | identical |

Remote quick check after re-syncing the final `ggml-cuda-try-fuse.cu`: Qwen4 UD-IQ4_XS layer 64-token greedy
default == chain on `fingon` gfx1100 (`344 352f02f0d76c`) and `halo` gfx1151 (`320 65d0c4d26999`).

## 4. Oracles, censuses and delivery gates

* `test-backend-ops -o DSV4_HC_PRE -o DSV4_HC_POST`: **29/29** on local ROCm0 and on both remotes; `-o HC_MIX -o
  HC_COMBINE_MIX`: **23/23**.
* `test-logits-width-probe` Qwen4 UD-Q4_K_XL and UD-IQ4_XS, `prompts/prose-rdna-boosts.txt`, `P=1024 ub=512`,
  `RS=0`, 2 devices: flat and boundary **width_purity=PASS**, worst maxdiff **0**.
* `GGML_CUDA_HC_POST_RMS_DEBUG=1` census: `hc-post-rms: ... fused=1` fires (gate-hc-fusions tensor **834** and
  layer **273** lines; remote probe **154** lines each), and `GGML_CUDA_HC_POST_RMS=0` silences it.
* `scripts/gate-hc-fusions.sh` (STEW675 Flash-Next IQ4_NL, 3 devices):
  * `-sm tensor`: state `meta` (`dsv4_hc_post` auto ON), true chain and every hard arm **438 `f346d80be400`**,
    `dsv4_pre_op` / `dsv4_post_op` hard and byte-identical, `defaults == all_ops`, 0 differing numeric arms.
  * `-sm layer`: state `local` (`dsv4_hc_post` auto OFF), true chain **436 `01e567764365`**, `comb_op`
    / `cuda_fuse_off` / `dsv4_pre_op` / `dsv4_post_op` byte-identical to it, `mix_op` / `all_ops` /
    `ops_no_post` / `defaults` **438 `f346d80be400`** (the A2 numeric residual, anchored), all hard arms pass.
* Canonical `scripts/gate-prefill-logits.sh`: **0.000017 / 99.922 % PASS**.
* Whole-set `all` build rc 0 (`libggml-hip.so` sha256 `ab11b50eb52c44f190ed31729f1e0fbb560ec5b419638f568e173318b6eaa4fc`);
  `validate-set.sh` PASS (strict 21/21, applied tree `6b25d8f39592a9d51a65fc6c5163faa731e01133`, closure 0,
  block syntax 66 == ratchet); `check-rung-file-sets.py --old v20-c4b6890f8-r565` 0 unexplained / 2 allowed
  (the retired `ggml_hc_mix_set_dsv4_pre` declaration/definition); `check-shlib-symbols.sh` 16/16;
  `check-gen-docs.sh` OK; `check-gpu-faults.sh` clean.
* Remotes (`fingon` gfx1100, `halo` gfx1151): `ggml-cuda-try-fuse.cu` re-synced (only source file that differed
  between the local final tree and the remote scratch A3 files), `cmake --build` rc 0, `test-backend-ops` DSV4
  29/29 both, post+rms census 154 `fused=1` lines both, greedy default == chain both (above).

## 5. Performance (`--lazy-mode off`, never parallel)

Interleaved old r565 (`build-rocm-old`) vs new r566 (`build-rocm`), `ROCBLAS_USE_HIPBLASLT=0`, Qwen4-35B-A3B:

| model / layout | arm | pp512 (or pp256) t/s | pp2048 (or pp512) t/s | tg64 t/s |
|---|---|---:|---:|---:|
| Qwen4 UD-Q4_K_XL, 2 dev `-sm layer` | old r565 | 4424 / 4407 | 4481 / 4475 | 77.4-77.5 |
| same | new r566 default | 4418 / 4430 | 4497 / 4469 | 77.4-78.1 |
| Qwen4 UD-Q4_K_XL, 3 dev `-sm tensor` | old r565 | 4103 / 4121 | 3914 / 3903 | 103.6-104.1 |
| same | new r566 default | 4086 / 4128 | 3914 / 3895 | flat |
| Qwen4 UD-Q4_K_M, 1 dev | old r565 | 3619/3593 (pp256) | 4829/4801 (pp512) | flat ~102.2 |
| same | new r566 default | 3634/3561 (pp256) | 4801/4789 (pp512) | ~102.2-102.6 |

The exactness cost is within noise (<1 %).  The POST default path with the matcher priority fix is on par or
slightly better than the chain (3-device tensor pp512 ~4242 vs ~4245, pp2048 ~3986/3989 vs ~3951/3971); before the
fix it was 2-3 % slower because the combined post+norm pass was lost.  PRE fusion is neutral.
`llama-batched-bench -npl 1,4,8` layer/tensor is flat within noise (e.g. tensor B=8 PP 3836.88/3865.92/3817.85,
TG 510.64/511.88/510.63 old/new/chain).

## Reproduce

```bash
# Qwen4 UD-Q4_K_XL in-domain exactness (correct --ub 2048: the gate does NOT compare ub in check_base_compat)
BASE=$HOME/gate-a3-local/bases/qwen4-q4kxl-indomain-dev01-layer.kld
./scripts/gate-prefill-logits.sh --base "$BASE" \
  --model /llm/models/Qwen4/35B-A3B/Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --corpus prompts/kld-corpus-35b-in-domain.txt --ctx 2048 --chunks 8 --ub 2048 \
  --device 0,1 --sm layer --pin "ROCBLAS_USE_HIPBLASLT=0" \
  --candidate-env "LLAMA_FUSED_DSV4_HC_PRE=1 LLAMA_FUSED_DSV4_HC_POST=0"
# Flash-Next BF16-hc ch10
./scripts/gate-prefill-logits.sh --base "$HOME/gate-a3-local/bases/flashnext-bf16hc-iq3xxs-wiki-ch10.kld" \
  --model /llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --corpus /llm/models/wikitext-2-raw/wiki.test.raw --ctx 512 --chunks 10 \
  --device 0,1,2 --sm layer --pin "ROCBLAS_USE_HIPBLASLT=0"
# gate and op oracles
HIP_VISIBLE_DEVICES=0,1,2 EXTRA_ARGS="-ngl 99 -fa on -sm tensor" ./scripts/gate-hc-fusions.sh
HIP_VISIBLE_DEVICES=0 ./build/bin/test-backend-ops -o DSV4_HC_PRE -o DSV4_HC_POST
```

Record: `INVARIANTS.md` r566; `DIAGNOSTIC.md` §7.4/§59; `ENVIRONMENT.md` §7.4/§59; `GREEDY-PURITY.md` §61;
`patches/README.md` 261218.031; `WORKLOG.md` 261218.031; `archive/work/correctness-audit-2026-12-15/RESOLUTION-A3.md`.
