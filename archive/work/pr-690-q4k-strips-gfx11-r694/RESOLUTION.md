# RESOLUTION: `q4k-strips-gfx11-r694` (PR #690) - DECLINED, closed as not planned (r700, 2026-12-30)

**Outcome:** not integrated; no delivery patch, `release.json`, block, environment variable or TODO change.
The submitter's files are preserved here whole (no `wip/` stub was created). The PR was closed with an
explanation and the re-entry conditions below.

## What the PR proposed

PR #690 (`@briansp2020`, branch `wip/q4k-strips-gfx11-r694`, commit `4be67426`) adds a `wip/` write-up, logs
and a one-commit patch cut against the r694 tree (`35b556206c97`) plus the PR #688 arena fix:

* opt-in `GGML_CUDA_Q4K_STRIPS=1` (default off) repacks large dense Q4_K matrices in place after loading into
  16-row strips, gated to one RDNA3_0 GPU, `K >= 4096` and `>= 16M` weights;
* only matrices whose Q4_K super-blocks have all 8 scales and all 8 mins equal are repacked (all 339 large
  matrices of Muse-Glimmer 1.5 30B UD-Q4_K_XL qualify); others keep the normal layout;
* new in-memory type `GGML_TYPE_Q4_K_STRIPS = 144` (`GGML_TYPE_COUNT = 145`), new `q4k-strips.cu/.cuh`, host
  hook in `src/llama-model.cpp`, mmb/mmvq/norm dispatch additions, and asserts on all non-`MUL_MAT` access;
* kernels: `sudot4` for 1 to 8 tokens, `v_wmma_i32_16x16x16_iu8` for 9 to 127 tokens, and the existing exact
  INT8 Q4_K tile with a loader for 128+ tokens;
* measured on r694, 7900 XTX (gfx1100), Glimmer + DFlash-2 drafter: writing pass -7..-8 %, `llama-bench`
  pp64 +10 %, pp512/2048/4096 +3 %, tg128 +1 %, same VRAM;
* numeric: not bit-identical to stock below 128 tokens (KLD at `-ub 8`: 0.000436 vs stock 0.000414);
* layout follows kazuho's MIT `citri-museglimmer15-rx7900xtx` (`muse_rows.comp`); kernels claimed as the
  submitter's own.

## Why declined

The mechanism extends the retired Q4KW repack design (Path A), which was replaced on 2026-12-29 (WORKLOG
261229.028) before PR #690 was opened:

* Q4KW session 4 briefly used an in-place 16-row repack (`q4kw_tile`, `sizeof == 16 * sizeof(block_q4_K)`) with
  pure-INT32-WMMA decode and a persistent activation cache. Session 5 evaluated Path A against Path B
  (layout-preserving prefill reading the original block layout directly, `T <= 32` stock exact decode) and
  selected Path B. The repack kernel/mutex/sets, `q4kw_tile`/`q8_g256_tile`, INT32 decode kernels, 4 MiB
  activation cache and `ggml-cuda.cu` free/prepare/invalidate hooks were removed.
* r695 (`a30a594d`) promoted Path B for RDNA4 dense Q4_K/Q5_K/Q6_K (`GGML_CUDA_Q4KW`, default ON, `=0` kill
  switch).
* r696 (`fc6cc953`) promoted the gfx11 I8 port: Q4KW gfx11 Q4_K prefill-only over the original layout, no
  repack, `T <= 32` stock exact decode, opt-in default OFF (`GGML_CUDA_Q4KW=1`). Measured gfx1100 prefill
  +14.7..15.6 % and gfx1151 +15.3..16.5 % with tg128 parity.
* r700 (`8ce2e457`) integrated PR #688's Q8_1 arena grow-and-copy fix into block `0014`, so PR #690's stated
  dependency is already satisfied.

PR #690 does not modify any live delivery code: the old repack mechanism no longer exists, and current
`q4kw-rdna4.cuh` is Path B only (no repack path). It re-implements the retired approach through a new
in-memory type and separate source files. It was cut against r694 and not measured against r700, with or
without `GGML_CUDA_Q4KW=1` on gfx11.

The stale opening paragraph of `wip/rdna4-to-rdna3/ITEMS.md` I8 still described the retired session-4 repack
design and its port task, while the progress notes below it already said gfx11 was prefill-only. That text was
corrected in the same change as this resolution.

The PR's genuinely distinct claims are decode/writing-pass gains on gfx1100 from the uniform-scale strip layout
(`sudot4` at 1 to 8 tokens, DFlash-2 writing pass, pp64). Those are separate from Path B, which only changes
`T > 32`. They are not taken now because the patch rests on the retired mechanism, applies only to uniform-scale
Q4_K files, adds a new ggml type, and lacks r700 measurements and the opt-in numeric-policy evidence.

## What would reopen it

1. Cut a fresh campaign against r700 or later (do not rebase the r694 patch blindly), keeping it separate from
   Q4KW Path B.
2. Measure against stock r700 and against r700 with `GGML_CUDA_Q4KW=1` on gfx1100 (and gfx1151 if claimed),
   with same-seed greedy text, prefill/decode KLD points, width probe, op-level oracle and GPU-fault checks.
3. Justify the new in-memory ggml type and its non-`MUL_MAT` assert surface; document any new env var in
   `ENVIRONMENT.md`/`DIAGNOSTIC.md`; keep it opt-in default OFF under the numeric policy with a cost-record
   gate.
4. Carry the kazuho MIT layout attribution (`third_party/` notice and `CONTRIBUTORS.md` row) with any code
   taken from it.

## Submission files preserved

* `README.md`, `0001-ggml-cuda-opt-in-Q4_K-weights-repacked-to-strips-of-16-rows.patch`
* `logs/measure.log`, `logs/width-P-256.log`, `logs/width-P-4096.log`
