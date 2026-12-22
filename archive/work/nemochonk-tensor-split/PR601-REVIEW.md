# PR #601 review — NemoChonk `-sm tensor` + RDNA4 decode folds (2026-12-22)

**Status: PROMOTED at r591 (2026-12-22) — the review fixes and folded series ship in `v20-6a72ead81-r591` (tree `684c9009e93a15bfbb02af804057cadb9f427edb`; see `WORKLOG.md` 261222.007 and `benchmarks/2026-12-22-pr601-nemochonk.md`).  The original rejection was retracted; the original review comment ([#issuecomment-7947894262](https://github.com/stew675/llama-cpp-rdna-boosts/pull/601#issuecomment-7947894262))
was superseded by the retraction/plan comment
([#issuecomment-7948068588](https://github.com/stew675/llama-cpp-rdna-boosts/pull/601#issuecomment-7948068588)).**
Nothing in `patches/` or `release.json` has changed yet.

PR: <https://github.com/stew675/llama-cpp-rdna-boosts/pull/601> (`@briansp2020`, branch
`wip/nemochonk-tp-r586`, 11 patches on `wip/nemochonk-tp-r586/`, cut on stock r586).  Assessment on the
current release `v20-6a72ead81-r590` (base `6a72ead81`, tree `02583055faddabba762c6cfd6025ef18a80206bc`):
all 11 patches apply with plain `git am` and build `all` rc 0 on gfx1201 / ROCm 10.2.

## What reproduced and works

All arms on 3 × R9700 (gfx1201, ROCm 10.2), `HIP_VISIBLE_DEVICES=0,1,2`,
`/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf`
(UD-Q8_K_XL: all non-expert weights BF16, routed experts MXFP4) plus
`mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`.

* `-sm tensor` loads and runs on all three cards: 32-token greedy decode **62.3 t/s** vs **33.3 t/s** for
  `-sm layer` on the same prompt, coherent text.
* `test-llama-archs -a nemochonk`: **5/5 PASS** including the Meta (3-device tensor split) arm.
  `test-backend-meta-plan`: **32/32 PASS**.
* MTP-3 (`--spec-type draft-mtp -md ... --spec-draft-n-max 3`) and MTP-3 + ngram-mod give the same
  32-token text as plain (171 chars, `sha=5b900ba024a3` after stripping the census lines below).
  `--spec-draft-n-max 6` logs `NemoChonk under tensor split: recurrent rollback window 6 -> 4` and caps
  drafts at 4 (`mean len = 4.60`, same acceptance as n-max 4).
* Qwen4-35B-A3B Q4_K_M `-sm tensor` 2 GPUs short prompt: same greedy text from stock r590 and the series
  (`337 chars sha=70cc01a03a95`); `test-backend-meta-plan` 32/32.
* Switch A/B on UD-Q8_K_XL 3-GPU (default vs every switch off, `ROCBLAS_USE_HIPBLASLT=0` on both arms):
  generated text byte-identical for every switch that actually fires (`GGML_CUDA_TINY_K_MM`,
  `GGML_CUDA_HC_WRITE_FUSE`, `GGML_CUDA_NC_GDN_FRONT`, `GGML_CUDA_MMVF_STALL_PAD`,
  `GGML_CUDA_MOE_RED_RPB`, etc.).

## Why not accepted

1. **The RDNA4-gating claim is false.**  The README says "Folds 0005-0011 check for RDNA4 and do not fire
   there", but:
   * 0005 `ggml_cuda_nc_gdn_front_try_fuse` / `ggml_cuda_nc_gdn_tail_try_fuse` only decline
     `GGML_CUDA_CC_IS_RDNA2` and the vec norm form, so they fire on RDNA3/RDNA3_5 and CUDA;
   * 0005's `GGML_CUDA_GDN_EPI_DIRECT` direct form and `GGML_CUDA_MMVQ_ROW_CONCAT_CAT` have no RDNA4 guard
     (the row-concat path is enabled on RDNA3_0);
   * 0004 `ggml_cuda_mul_mat_tiny_k_ok` / `ggml_cuda_hc_write_try_fuse` and 0009's write-only fusion have no
     arch guard; tiny-K runs on CUDA/NVIDIA too.
   gfx1100/gfx1151 are in-scope validation targets; unguarded default-on paths not run there are not
   promotable.  Either gate every new fold/kernel explicitly to RDNA4 (and tiny-K/HC write to HIP/RDNA4 so
   CUDA and other backends stay unchanged) or validate on those boxes.
2. **Unconditional exit census lines break log-based text hashing.**  `ggml_cuda_tiny_k_report()` and
   `ggml_cuda_hc_write_report()` print to stderr on every run, and the lines do not match
   `scripts/extract-generated.py`'s log-line prefix filter.  Measured on UD-Q8_K_XL 3-GPU: default vs
   `GGML_CUDA_TINY_K_MM=0` extracts `e6cff83e2503` vs `5b900ba024a3`, while the generated text is
   byte-identical (171 chars, both `5b900ba024a3` once the `ggml_cuda_*` lines are stripped).  A gate that
   captures `2>&1` fails its hash whenever a switch changes a counter.  Gate these behind a diagnostic env
   or `GGML_LOG_INFO` (hidden at the default error threshold).
3. **Most folds never fire on the delivery's only NemoChonk model.**  With `GGML_CUDA_GDN_EPI_LOG=1` on UD-
   Q8_K_XL only `nc_gdn_front`, the tiny-K kernel and HC write fusion fire; no `row_concat_cat`, `gdn_epi`,
   `ffn_act_q8_1`, `nc_gdn_tail`, `hc_read_norm_q8_1` or `hc_write_read_norm_q8_1` line appears (the
   matchers require quantized MMVQ/Q8_1 types; this model's GDN/shared-expert/dense weights are BF16).  The
   PR's fold validation is on UD-Q4_K_XL, which is not present here.  Those default-on kernels have no
   reproducible oracle on this box; need a firing shape/gate/census or defer them to opt-in.
4. **Hub-header placement violates INVARIANTS r571.**  `ggml_set_split_hint` / `ggml_get_split_hint` were
   added to `ggml/include/ggml.h` and `llama_n_rs_seq_lowered` to `include/llama.h`; delivery-only
   declarations belong in `ggml-ext.h` (or a narrow meta header) and `src/llama-ext.h`, included only by
   their call sites.
5. **14 new env vars have no `ENVIRONMENT.md`/`DIAGNOSTIC.md` rows**, and `GGML_CUDA_MMVF_STALL_PAD` uses
   `atoi(e) < 1 ? 1 : atoi(e)`, so `=0` behaves like `=1` while the README says `=0` turns switches off
   (off is `GGML_CUDA_GRID_STALL_PAD=0`).
6. **`llama_n_rs_seq_lowered()` contradicts its own comment**: it is set for every NemoChonk Meta context
   with `n_rs_seq > 0`, even when the requested value was not lowered.  Set it only on an actual clamp (and
   have the server cap from `llama_n_rs_seq()`), or rename/document it.  The clamp-to-4 itself works in
   the 3-device arm but is a new behavioural limit vs the plan's D1 options; it needs explicit sign-off.
7. **No gates/tests for the new paths.**  Unlike the contributor's PR #534 (`gate-gdn-verify-folds.sh`),
   this series adds no gate script or test fixture.  Owed: a NemoChonk tensor-split gate (2/3 devices,
   shared-expert split on/off, plain == MTP/ngram text and draft clamp, no faults), NemoChonk
   `test-backend-meta-plan` fixtures, mechanism/census + kill-switch + text/KLD arms for each fold, and
   the existing gates for the global default changes: `gate-grid-stall-pad.sh` (0008 changes every RDNA4
   `mul_mat_vec_f` launch, not just the 512-row router) and `gate-mwr-exact.sh` (0010 changes the RPB
   heuristic for other RDNA4 MoE shapes), plus non-NemoChonk A/Bs for 0008/0010.
8. **Claim corrections:** README says "0001 and 0002 have no off switch" but 0001 is behind the existing
   `GGML_CUDA_FUSE_GDN_CONV_DECODE` (the logs' off arm sets it to 0); only 0002 has no switch.  And
   "everything after 0003 is a fold" understates 0008/0010, which change global RDNA4 defaults.

## Fixes applied at our end (branch `wip/nemochonk-tp-r591`)

The fixed tree is `~/llama.cpp` branch `pr601-fix` (`f050543b8` + fix commit `15d84bb16`), exported as
[`PR601-FIXES.diff`](PR601-FIXES.diff) (14 files, +46/-29) on top of the 11 PR patches.  Applied so far:

* explicit RDNA4 guards on the new GDN front/tail, GDN epi direct, row-concat cat, tiny-K, HC write and
  HC write-read-norm paths (the old RESHAPE-form GDN epi and RDNA3_0 row concat keep their existing policy);
* `ggml_cuda_tiny_k_report` / `ggml_cuda_hc_write_report` gated behind `GGML_CUDA_GDN_EPI_LOG` (verify mode 2
  still reports, as its own test result); default runs now have clean stderr and the text hash is identical
  across switches (checked on UD-Q8_K_XL 3-GPU: default == `GGML_CUDA_TINY_K_MM=0` == all-off, `7237543b6dda`);
* `ggml_set_split_hint` / `ggml_get_split_hint` moved to `ggml-ext.h` and `llama_n_rs_seq_lowered` renamed
  `llama_n_rs_seq_draft_cap` and moved to `src/llama-ext.h` (the flag's contract is now documented as a hard
  draft cap, which is what the NemoChonk Meta clamp actually implements);
* `GGML_CUDA_MMVF_STALL_PAD=0` now disables the site (`8` default, `1` old pad); `ENVIRONMENT.md`/`DIAGNOSTIC.md`
  §64 added for all 14 new variables.

**Validation complete on the downloaded UD-Q4_K_XL (2026-12-22).**  2 x gfx1201: every fold census fires
(`gdn_epi: decode q8_0`, `row_concat_cat: 1536 4608 2304`, `nc_gdn_front`, `nc_gdn_tail`, `ffn_act_q8_1`
MUL_MAT + MUL_MAT_ID, `hc_read_norm_q8_1`, `hc_write_read_norm_q8_1`, `ggml_cuda_tiny_k`,
`ggml_cuda_hc_write`); default == all-switches-off == each individual switch-off text (plain
`7237543b6dda`, MTP-3 `7c30b7613866`); `GGML_CUDA_NC_GDN_VERIFY=0` drops the verify-width lines; default stderr
is clean.  3-device UD-Q8_K_XL plain == MTP-3 `7237543b6dda`, `n-max 6` clamp warning present,
`test-llama-archs` 5/5, `test-backend-meta-plan` 32/32.  New gate
[`scripts/gate-nemochonk-tensor-split.sh`](../../scripts/gate-nemochonk-tensor-split.sh) (gate 74) **PASS**
16/16.  Still owed before promotion: `gate-grid-stall-pad.sh` / `gate-mwr-exact.sh` evidence, fold into the existing
delivery blocks (`0000/0001/0003/0005/0006/0007/0010/0012/0016`), the release gate ladder, credit register and release.

## Records

Original review comment: `#issuecomment-7947894262`; retraction/plan: `#issuecomment-7948068588`;
`WORKLOG.md` 261222.004 (rejection) and 261222.005 (retraction + fixes applied).  No delivery patch,
`release.json`, block, gate, knob or release moved yet.
