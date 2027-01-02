# PR #717 resolution -- vectorized DSV4 hyper-connection kernel rounding and BF16 side-copy guard (r734, 2027-01-01)

**Submission.** Contributor PR #717 (`@briansp2020` / `bsp2020 <bsp2020@gmail.com>`, branch
`wip/hc-vec-rounding-r732`), one commit adding the WIP campaign directory (README, logs, one `ggml/src/ggml-cuda/dsv4-hc.cu`
patch cut against the r732 tree).  Merged into `main` (`499e0947`) for merged-PR acknowledgement; the whole directory
moved here (no `wip/` stub).

**Outcome: accepted and adapted onto r733.**  All claims check out against the code and reproduce here:
- The upstream base `2836c22f3` added `dsv4_hc_pre_vec` / `dsv4_hc_post_vec` (used from `n_tokens >= 32`) using plain
  `a*b + c`, which HIP clang contracts to FMA; the scalar kernels and `norm.cu`'s `DSV4_HC_POST -> RMS_NORM -> MUL`
  kernel use explicit RN mul/add (`dsv4_mul_rn`/`dsv4_add_rn`, `norm_mul_rn`/`norm_add_rn`, r566).  Thus r566's
  exactness claim held only below 32 tokens (the gate's 13-token text prompt never reached the vector paths).
  Reproduced prepatch on local gfx1201, Qwen4-35B-A3B Q4_K_M, 2 devices `-sm tensor`, ctx 512 / chunks 2 / ub 512,
  wikitext: default vs `GGML_CUDA_HC_POST_RMS=0` read max KLD 0.292650 / same-top-p 95.882 %; the isolated prefill-width
  arms at ctx 128 / chunks 2 / ub 128 (1 GPU `-ncmoe 40`) read `post_op` mean KLD 0.022702 / 98.413 % and `post_vec`
  0.018678 / 97.619 % vs the true chain (pre-op `pre_vec4` path was already rounded).  After the patch all three arms
  read `-0.000000` / 100.000 % vs the chain and default vs `GGML_CUDA_HC_POST_RMS=0` read `-0.000000` / 100.000 %.
  The contributor's Flash-Next UD-IQ4_XS table (r732 0.015585 / 97.2 % -> patched 0.000000 / 100 %) is recorded as
  theirs; our point confirms the mechanism and both directions on a second qwen4exp model.
- **Default output changes** on qwen4exp models with these ops as the vector paths move to the scalar/chain rounding
  (Qwen4 Q4_K_M ctx 512 / chunks 2 / ub 512 default PPL 4.939621 -> 4.9176); this is a rounding correction toward the
  documented exact chain, not a quality claim (matches the contributor's reading).  The numeric register row
  `A3-dsv4-hc-pre-post` stays `exact`, and its recorded command (`Qwen4-35B-A3B-UD-Q4_K_XL`, ctx 2048 / chunks 8 /
  ub 2048, `--ab "LLAMA_FUSED_DSV4_HC_PRE=0 LLAMA_FUSED_DSV4_HC_POST=0"`) reads `-0.000000` / 100.000 % after patch
  (base PPL 5.3055).
- **BF16 copies:** `dsv4_hc_pre_cuda` sets `x16`/`w16` (BF16-only inputs) or `dst16`/`store_f32` (BF16 output copy);
  the 16-byte `dsv4_hc_pre_vec` path ignored all of them.  The patch adds `!x16 && !w16 && dst16 == nullptr &&
  store_f32` to that path (the vec4 path above already handles `dst16`/`store_f32` and guards `x16`/`w16`).  The PR
  had no failing run for this (reading only), and our environment also did not reach the HC16 marking path on the
  Qwen4 models (the marking pass is keyed to the 320/10240 Flash-Next low-rank shape), so this is code-review exactness
  plus `test-backend-ops` BF16 cases; `gate-mmb-hc16.sh` on halo (Qwen4 Q8_0) ran its default/on arms coherent and
  byte-identical (`234 chars sha=febc6b0b3f05`) but the gate itself is vacuous on that file (fault arm not corrupt,
  no HC16 marks; short raw control HTTP 400) -- a pre-existing gate/model baseline finding recorded in WORKLOG, not
  caused by this change.

**Polish and placement.**
- Adapted the patch into block `0012` (last-touch owner of `ggml/src/ggml-cuda/dsv4-hc.cu`; blocks 0000/0001/0010 also
  touch the file earlier) with the block message amended (`r734 (contributor PR #717, register @briansp2020)` note).
  Formatting polish: split the accumulated value expression in the affine branch and the gated post expression into
  the scalar kernels' `sig`/`wv` form, wrapped the long vec16 guard, and clarified the BF16 comment.  No arithmetic
  change beyond the submitted fix.  No block added/renumbered/retired, `0300` unchanged, no new env/option/`#define`/
  hub-header edit/TODO/numeric row.
- **Gate extension (non-vacuity):** `scripts/gate-hc-fusions.sh` gains a prefill-width KLD section
  (`prefill-width DSV4_HC_PRE/_POST exactness`, ctx 128 / ub 128 / chunks 2) comparing `pre_op`, `post_op` and
  `post_vec` against the true chain at <= 0.000005 mean KLD / >= 99.99 % same-top-p, with the base on disk under
  `~/.cache/rdna-boosts/gates` (never /tmp).  On the patched build all three arms PASS on gfx1201, gfx1100 and gfx1151;
  prepatch the post arms fail at the numbers above, so the extension closes the blind spot that let r566's claim pass.
- **Residual contractions left alone (as the PR notes):** `dsv4_hc_weights_f32` and `scale.cu`'s `scale*x+bias` still
  use plain arithmetic; they are token-count independent and outside this bug, recorded in `INVARIANTS.md` r734.

**Validation (tree `591e535cad704cf6b79ce342a2a78da0fa9212c6`, derived tip `4968273a0`, release `v20-2836c22f3-r734`, base `2836c22f3`).**
`validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 22 within ratchet 32,
block syntax 73 within 76, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit 68 handles / 293 rows / 0 debt,
numeric 119 rows, host-alloc 597 files clean); whole-set `all` builds rc 0 on gfx1201 (local), gfx1100 (`fingon`)
and gfx1151 (`halo`); `check-shlib-symbols.sh` 16/16 all three; `check-gen-docs.sh` OK; `check-offline-tests.sh`
PASS (4 environment-exempt); `test-backend-ops` `DSV4_HC_PRE` 30/30 and `DSV4_HC_POST` 34/34 per backend on gfx1201;
canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; numeric row A3 exact A/B **-0.000000 / 100.000 %**;
`gate-hc-fusions.sh` **PASS on all three arches** with the new prefill-width KLD arms (`pre_op`/`post_op`/`post_vec`
all `-0.000000` / 100.000 %; hard arms bytes-identical: gfx1201 Qwen4 Q4_K_M 1 GPU `488 de468f07e218`, gfx1100
UD-Q4_K_M `477 267ba0087c6a`, gfx1151 UD-Q4_K_M `463 b92169862adf`); coherence gfx1201 4B `111 chars sha=7e6229b260f6`,
gfx1151 4B `111 chars sha=7e6229b260f6`, gfx1100 9B `116 chars sha=0fcee4c7c9cb`; MTP four-axis Protocol A
(Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, draft-mtp n3 vs none) `none == draft-mtp` on all four axes
(R `9274 87870767ff66`, P `6226 83c8ddd5aac7`, C `12654 8a6a5dbf15cb`, K `2173 b99f18798b64`); `llama-batched-bench
-npp 16 -ntg 32 -npl 1,4,8` rc 0 (27B Q8_0 3-GPU tensor q8_0 KV, TG 32.97 / 143.95 / 231.30 t/s);
`gate-optional-build.sh` SKIP; GPU journals clean.
