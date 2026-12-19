# A3 (`LLAMA_FUSED_DSV4_HC_PRE` / `_POST`) checkpoint -- 2026-12-18 (handover to next session)

**Status: COMPLETE BUT NOT SHIPPED — implementation folded, all verification/gates/docs done; the delivery
working tree carries r566 and is NOT committed/tagged/pushed yet (awaiting maintainer sign-off).**  Source is in `~/llama.cpp` branch **`a3-exact-wip`**, tip **`5eb6a3396`**
(working chain; base `c4b6890f8`; tree `6b25d8f39592a9d51a65fc6c5163faa731e01133`).  The delivery repo working
tree is **dirty** (patches + release.json + gate script + retirement rows); do not lose those changes.

## What was changed (blocks `0010` + `0012`, no block added/renumbered)

`~/llama.cpp` `a3-exact-wip` amends the layer chain (rebased, all later blocks replayed cleanly):
- **block `0010`**: `hc-mix.cu` collapse arithmetic made non-contracted (the `hc_mix_collapse_inject` collapse,
  the BF16 up collapses, and removal of the A1 `dsv4_fma` FMA branch/op-param-3 plumbing); `ggml_hc_mix_set_dsv4_pre`
  declaration (`ggml.h`) + setter (`ggml.c`) removed (A1's op-param-3 flag is obsolete now that the PRE op is
  non-FMA).
- **block `0012`**: `dsv4-hc.cu` explicit RN mul/add (`dsv4_mul_rn`/`dsv4_add_rn`, HIP `v_mul_f32_e32` /
  `v_add_f32_e32`) in `dsv4_hc_pre` (gated/affine/non-gated), `dsv4_hc_pre_f32_vec4`, and `dsv4_hc_post`
  (gated p and x*p+residual/comb; sums start at the first term; affine now does sigmoid then multiply instead
  of divide); `norm.cu` `dsv4_hc_post_rms_f32` explicit `norm_mul_rn`/`norm_add_rn` for the post sum (left the
  RMS square-sum line matching `rms_norm_f32`); `hyperconn.cu` `hc_gate_mix_try_fuse` DSV4_HC_PRE lowering no
  longer passes `use_fma=true`; `qwen4exp.cpp` setter call removed/comment updated; `llama-context.cpp` comment
  updated (POST default remains `meta_split_active`); `ggml-cuda-try-fuse.cu` **matcher priority fix**:
  `hc_post_rms_candidate()` makes the DSV4 weight-chain matchers leave sigmoid/scale standalone when a
  `DSV4_HC_POST -> RMS_NORM -> MUL` window follows, so `GGML_CUDA_HC_POST_RMS` actually fires (it was being
  pre-empted by the `UNARY,SCALE,DSV4_HC_POST` fold, explaining the old post path's slower prefill).
- `ggml/include/ggml.h` and `ggml/src/ggml.c` setter retirement is recorded in
  `patches/FILE-SET-RETIREMENTS.tsv` (two rows scoped `v20-c4b6890f8-r565`, block `0010`).

## Delivery repo working-tree state (UNCOMMITTED -- do not commit/tag/push before sign-off)

- `scripts/gate-hc-fusions.sh` updated: `dsv4_pre_op`/`dsv4_post_op` moved to `HARD_ARMS`; split state is now
  read from the `-lv 4` resolve log (`fused DeepSeek V4 HC post enabled`), not a text hash (both explicit states
  are text-identical after r566); anchors for `fusedmixer` re-derived on r566 (meta:
  `chain_chain=mix_op=all_ops=ops_no_post=f346d80be400`; local: `chain_chain=01e567764365`, the rest
  `f346d80be400`); `iq4nl` anchors emptied; new **post+rms census section** (forces POST=1, asserts
  `hc-post-rms: ... fused=1` with debug on and silence under `GGML_CUDA_HC_POST_RMS=0`).
- `patches/` regenerated (20 official + 0300 = 21), `rdna-boosts-all.patch` updated.
- `release.json`: `release=v20-c4b6890f8-r566`, `base=c4b6890f8`, tree
  `6b25d8f39592a9d51a65fc6c5163faa731e01133`, derived tip `e93e0195d` (re-derive after any further source change).
- `patches/FILE-SET-RETIREMENTS.tsv`: two `v20-c4b6890f8-r565 / 0010 / file` rows for the retired setter
  declaration/definition.  `check-rung-file-sets.py --old v20-c4b6890f8-r565` = **PASS** (0 unexplained, 2 allowed).
- `validate-set.sh` passed once before the rung rows and before the try-fuse fold (re-run on final full tree).
- Docs are **NOT yet updated**: `WORKLOG.md` (next entry `261218.031`), `RESOLUTION-A3.md`,
  `benchmarks/2026-12-18-dsv4-hc-pre-post-exact.md`, `INVARIANTS.md` r566 (plus correct old r309/r328/GREEDY §61
  /MANIFESTS gate 7+9/DIAGNOSTIC §59/ENVIRONMENT §7/§59/patches README block notes + new dated amendment),
  `TODO.md` #474, `wip/CAMPAIGNS.md`, campaign `README.md`/`HANDOVER.md`.

## CRITICAL verification gotcha (resolved)

All local KLD bases in `~/gate-a3-local/bases/` were recorded with **`--ub 2048`** (or the point's stated
`--ub`).  `scripts/gate-prefill-logits.sh` does NOT compare `ub` in `check_base_compat`, so omitting `--ub 2048`
silently runs the default ubatch and returns a uniform **0.007653** KLD for every arm (including chain) -- this
was a harness omission in the last local suite, NOT a regression.  Always pass `--ub 2048` (and same
model/corpus/device/sm as the base) on the Qwen4 in-domain point.  Direct `llama-perplexity` with `-ub 2048`
and `--ub 2048` gate runs both read `-0.000000 / 100.000 %`.

## Verification already completed (final source, before any further edit)

- **Exactness (local gfx1201, 3x R9700, `ROCBLAS_USE_HIPBLASLT=0`):**
  - Qwen4 UD-Q4_K_XL in-domain (`ctx 2048, chunks 8, ub 2048`), 2-dev `-sm layer` and 3-dev `-sm tensor`:
    earlier post-fix runs read **0.000000 / 100.000 % PASS** for default, `PRE=1 POST=0`, `PRE=0 POST=1`,
    and `GGML_CUDA_HC_POST_RMS=0` (first fixes: `~/gate-a3-local/logs/fix1-qwen4-*.log`; direct runs after the
    priority fix read `-0.000000 / 100.000 %` for chain and PRE=1).
  - Qwen4 UD-IQ4_XS in-domain layer/tensor: **0.000000 / 100.000 %** default/pre/post (`fix1-iq4xs-*`).
  - Flash-Next IQ4_NL PROJFIX 10-chunk wikitext (base PPL 1.7875): pre/post **-0.000000 / 100.000 %**; old
    pre-fix PRE arm read **0.023725 / 96.588 % FAIL**.
  - BF16-hc Flash-Next GSQ-IQ3_XXS 10-chunk wikitext (base PPL 1.9397): pre/post **-0.000000 / 100.000 %**;
    old pre-fix PRE **0.016071 / 97.020 %**, POST **0.016490 / 97.255 %** (historical 40-chunk record:
    0.013217 / 96.392 % pre, 0.013198 / 96.186 % post; wikitext 0.015568 / 96.451 %).
  - Old pre-fix local baseline numbers: Q4_K_XL layer PRE=1 vs chain 0.007949 / 97.348 %, POST=1 vs chain
    0.007726 / 97.312 %; tensor default vs chain 0.007835 / 97.373 %, POST isolate 0.007878 / 97.202 %,
    PRE isolate 0.007944 / 97.214 %.
  - `dsv4_hc_post_rms_f32` verified: with the gating fold temporarily bypassed (`fused=1`, 462 lines) KLD
    vs chain **-0.000000 / 100.000 %**; the shipped priority fix now makes it fire by default on prefill.
  - Greedy 256-token Qwen4 UD-IQ4_XS default == all-four-off chain on layer (`1041 chars 00d61f199dcc`) and
    tensor (`864 chars 2617db3429d7`).  Q4_K_XL default differs from chain only via still-open **A2** (`Q8_0`
    mixer; layer default/pre0 `1019 a5a711bf8bbd` vs chain `1108 9cf3ea554a81`; tensor default
    `927 b0ff1b1b318a` vs chain `971 ddf47480161c`) -- isolate A3 with `LLAMA_FUSED_HC_MIX=0`.
- **Oracles:** `test-backend-ops -o DSV4_HC_PRE -o DSV4_HC_POST` 29/29 ROCm0 (and 29/29 on both remotes);
  `-o HC_MIX -o HC_COMBINE_MIX` 23/23 ROCm0; `test-logits-width-probe` Q4_K_XL and IQ4_XS P=1024 ub=512
  PASS worst maxdiff 0 (flat + boundary).
- **Performance (gfx1201, `--lazy-mode off`, interleaved old `build-rocm-old` r565 vs new `build-rocm`):**
  Qwen4 UD-Q4_K_XL 2-dev layer: new default pp512 4418/4430 vs old 4424/4407; pp2048 4497/4469 vs 4481/4475;
  tg64 flat 77.4-78.1 vs 77.4-77.5.  3-dev tensor: new default pp512 4086/4128 vs old 4103/4121; pp2048
  3914/3895 vs 3914/3903; tg64 flat 103.6-104.1.  1-dev Q4_K_M: default pp256/pp512 3634/3561, 4801/4789
  vs old 3619/3593, 4829/4801; tg64 flat ~102.2-102.6.  Exactness cost is within noise (~<1 %).
  POST default path with the priority fix: tensor 3-dev pp512 ~4242 vs chain ~4245, pp2048 ~3986/3989 vs
  chain ~3951/3971 (on par/slightly better); before the priority fix the post path was 2-3 % slower (chain
  faster on 1dev/layer too because the chain's combine+norm fusion was one pass).  PRE fusion is neutral.
  `llama-batched-bench -npl 1,4,8` layer/tensor: old/new/chain flat within noise (e.g. tensor B=8 PP
  3836.88/3865.92/3817.85, TG 510.64/511.88/510.63).
- **Remotes (before the try-fuse priority fix):** `fingon` gfx1100 and `halo` gfx1151 synced + built rc 0;
  `test-backend-ops` DSV4 29/29 both; halo Qwen4 IQ4_XS layer pre1/post1/default **-0.000000 / 100.000 %**
  (4 chunks ub512), Q4_K_M/Q8_0 default vs chain **0.000000 / 100.000 %**, Flash-Next BF16-hc GSQ-IQ3_XXS
  ch2 default/pre/post **0.000000 / 100.000 %**; fingon IQ4_XS ch4 all arms **-0.000009 / 100.000 %**, the
  same residual as its own chain-vs-base self-compare (rounding-level run nondeterminism, not A3).
  **Need re-sync `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu`** (the one file changed after that remote build),
  rebuild and re-run a quick check on both.

## Completed in the next session (2026-12-18 evening)

1. **Local final KLD rerun (with `--ub 2048`)** — done, all PASS: Qwen4 UD-Q4_K_XL and UD-IQ4_XS layer+tensor
   default/PRE/POST/`GGML_CUDA_HC_POST_RMS=0` all 0.000000 / 100.000 %; Flash-Next IQ4_NL PROJFIX 10-chunk
   default/PRE/POST -0.000000 / 100.000 %; new 40-chunk base recorded (`base PPL 2.7506`) and default/PRE/POST
   0.000000 / 100.000 %; BF16-hc GSQ-IQ3_XXS 10-chunk default/PRE/POST -0.000000 / 100.000 %.  Old r565
   baselines also measured for the reconciled table (IQ4_XS layer/tensor added).  HC16 kept out of the F32 table.
2. **Greedy 256 final** — Qwen4 IQ4_XS layer/tensor, Flash-Next PROJFIX layer/tensor and BF16-hc layer/tensor
   default == chain; Q4_K_XL with `LLAMA_FUSED_HC_MIX=0` default == chain (A3 isolated), A2 residual recorded.
3. **Oracles/checks** — DSV4 29/29, HC_MIX/COMBINE_MIX 23/23, width probe Q4_K_XL+IQ4_XS PASS maxdiff 0,
   canonical prefill-logit 0.000017 / 99.922 %, whole-set `all` build rc 0, GPU journal clean, shlib 16/16,
   gen-docs OK.
4. **`gate-hc-fusions.sh`** — PASS tensor (438 `f346d80be400`; post+rms census 834 `fused=1`) and layer (chain
   436 `01e567764365`, mix/all 438 `f346d80be400`; 273 `fused=1`), `GGML_CUDA_HC_POST_RMS=0` silent.
5. **Remotes** — `ggml-cuda-try-fuse.cu` synced to fingon/halo (only source file that differed for A3), rebuilt
   rc 0; DSV4 29/29 both, post+rms census 154 `fused=1` lines both, Qwen4 IQ4_XS greedy 64 default == chain
   (`fingon` 344 `352f02f0d76c`, `halo` 320 `65d0c4d26999`).
6. **Delivery gates** — `validate-set.sh` PASS (strict 21/21, tree 6b25d8f…, closure 0, syntax 66 == ratchet);
   `check-rung-file-sets.py --old v20-c4b6890f8-r565` 0 unexplained / 2 allowed.
7. **Records written** — WORKLOG `261218.031`, `RESOLUTION-A3.md`, `benchmarks/2026-12-18-dsv4-hc-pre-post-exact.md`,
   `INVARIANTS.md` r566 (+ r309/r311/r328/r564 corrections), `GREEDY-PURITY.md` §61/§123,
   `MANIFESTS.md` gate 9, `DIAGNOSTIC.md` §7.4/§59, `ENVIRONMENT.md` §7.4/§59, `patches/README.md` 261218.031 +
   block 0010/0012 notes, `TODO.md` #474, `wip/CAMPAIGNS.md`, campaign README/HANDOVER, this checkpoint.

## Remaining work (needs maintainer sign-off first)

1. **STOP and ask maintainer sign-off** before delivery commit/tag `v20-c4b6890f8-r566`, push, fork-refresh,
   container worker verify, and issue #558 comment (keep issue open while A2/A5/A6 remain).  Working tree has
   `patches/` + `release.json` + `scripts/gate-hc-fusions.sh` + `patches/FILE-SET-RETIREMENTS.tsv` + docs
   uncommitted by policy.
2. After approval: commit delivery tree, tag `v20-c4b6890f8-r566`, run release actions (push, fork-refresh,
   container worker verify, issue #558 A3 comment with no emdashes), and continue with A2 / A5 / A6.

## Useful paths
- Local bases: `~/gate-a3-local/bases/` (recorded `--ub 2048` for Qwen4 in-domain; check `.meta` for point flags).
- Local logs: `~/gate-a3-local/logs/`; old divergent binary: `~/llama.cpp/build-rocm-old` (r565), current
  final build: `~/llama.cpp/build-rocm` (`libggml-hip.so.1.3.0` sha256
  `ab11b50eb52c44f190ed31729f1e0fbb560ec5b419638f568e173318b6eaa4fc`); `~/llama.cpp/rdna-boosts` is still
  the old r565 branch -- the new chain is on `a3-exact-wip`.
- Remote dirs: `fingon`/`halo` `~/llama-scratch` (source+`build-rocm`), `~/gate529/a3*` test outputs.
