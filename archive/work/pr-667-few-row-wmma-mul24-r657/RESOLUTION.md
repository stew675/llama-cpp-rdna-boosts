# PR #667 resolution -- few-row WMMA Q4_K/Q5_K scale multiply uses `ggml_cuda_mul_small` (r661, 2026-12-27)

**Outcome:** accepted and integrated into existing block `0007`.  No block added, renumbered or retired; no new
environment variable, CLI option, `#define` or numeric knob (the change is unconditional exact codegen, bit-identical
arithmetic).  The PR branch was merged into `main` (`faa9c55e`) for the formal merged-PR acknowledgement, then the
one-line change was folded into block `0007` (line ownership of `mmq-few.cu`) and the submission directory moved
whole here (no stub).

## What shipped

- `ggml/src/ggml-cuda/mmq-few.cu` (`mmq_few_wmma_vec_dot_q45_K()`, block `0007`):
  `float(C.x[v]*ls)` becomes `float(ggml_cuda_mul_small(C.x[v], ls))`.  `ggml_cuda_mul_small()` is the existing
  `quantize-unpack.cuh` helper (`__mul24` under `GGML_USE_HIP`, plain multiply on NVIDIA) already used by the MMVQ
  dot products.  The operands stay within the signed 24-bit range: `C.x[v]` is a 32-product int8 accumulator with
  weight magnitude <= 31 (Q5_K; 15 for Q4_K) and quantized src1 magnitude <= 128, so |C.x[v]| <= 126,976 < 2^17;
  the unpacked 6-bit block scale `ls` <= 63 < 2^6; the product magnitude is < 2^23, so the 24-bit multiply is exact
  and the GPU output is bit-for-bit unchanged.
- The block `0007` commit message carries the r661 note (PR #667, exactness bound, measurements, no new knob).
  Patches `0007`..`0300` and `rdna-boosts-all.patch` regenerated; `release.json` derived
  (`v20-9c6a37dab-r661`, tree `d43af4a86194377214d2a031c43d3793df15eb6e`, derived tip `c0df3ced6`).
- Records: `CONTRIBUTORS.md` PR #667 row (`register`), `patches/README.md` 261227.005, `INVARIANTS.md` r661,
  `scripts/numeric-defaults.tsv` row `r661-few-row-wmma-mul24` (exact, `--record`), `benchmarks/README.md`,
  `benchmarks/2026-12-27-pr667-few-row-wmma-mul24.md`, `wip/CAMPAIGNS.md` archived note, `WORKLOG.md` 261227.005.

## Assessment of the PR's claims

The mechanism and the exactness argument are correct.  Direct bit-identity was verified by hashing the GPU
`MUL_MAT` float output at 9 and 16 columns for Q4_K and Q5_K (`LLAMA_TEST_SEED=12345`, `GDN_DBG_SAVE=1`, final
output buffer): stock and patched hashes are identical on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`).
At LLM level, the reaching prefill-logit point (Glimmer 1.5 30B UD-Q4_K_XL, `--ctx 64 --chunks 4 --ub 16`, pin
`ROCBLAS_USE_HIPBLASLT=0`, base recorded from the pre-change build `7b94f9c5d`, base PPL 10.5448) reads
**0.000000 / 100.000 %** on the new tree, and the canonical prefill-logit gate (NemoChonk MXFP4 2-device tensor
q8_0) reads **-0.000000 / 100.000 %**.

The performance claim reproduces in direction and magnitude on gfx1201 and gfx1100, with a smaller per-launch
saving on gfx1100 under this box's ROCm 10.2 than the PR's ROCm 10.1 numbers; gfx1151 is flat and no arch
regresses.  `test-backend-ops perf` at 79872x6656 (m x k), columns 9/12/16 (single launch, stock -> patched):

| arch (box, ROCm) | type | n=9 | n=12 | n=16 | n=8 (unchanged path) |
|---|---|---|---|---|---|
| gfx1201 (local, 10.2) | Q4_K | 558.9 -> 527.3 us (-5.7 %) | 581.4 -> 549.3 (-5.5 %) | 589.7 -> 554.4 (-6.0 %) | 833.6 -> 838.1 (+0.5 % noise) |
| gfx1201 (local, 10.2) | Q5_K | 647.7 -> 622.5 us (-3.9 %) | 669.7 -> 640.7 (-4.3 %) | 674.1 -> 644.8 (-4.3 %) | 970.8 -> 977.5 (+0.7 % noise) |
| gfx1100 (`fingon`, 10.2) | Q4_K | 426.9 -> 410.2 us (-3.9 %) | 436.9 -> 419.2 (-4.1 %) | 443.9 -> 427.1 (-3.8 %) | 412.8 -> 412.5 (-0.1 %) |
| gfx1100 (`fingon`, 10.2) | Q5_K | 495.5 -> 487.6 us (-1.6 %) | 505.3 -> 495.8 (-1.9 %) | 514.4 -> 505.1 (-1.8 %) | 634.6 -> 634.8 (+0.0 %) |
| gfx1151 (`halo`, 10.2) | Q4_K | 1358.3 -> 1355.4 us (-0.2 %) | 1366.2 -> 1364.1 (-0.2 %) | 1378.3 -> 1374.3 (-0.3 %) | 2172.5 -> 2186.7 (+0.7 % noise) |
| gfx1151 (`halo`, 10.2) | Q5_K | 2082.7 -> 2081.5 us (-0.1 %) | 2068.2 -> 2074.9 (+0.3 %) | 2065.5 -> 2065.1 (0.0 %) | 2254.5 -> 2247.6 (-0.3 %) |

Q5_K above 8 columns does not take the few-row WMMA path on gfx1151 (`mmq_few_wmma_ncols_range` caps it at 8),
so its rows there are the unchanged path.  The contributor's gfx1100 ROCm 10.1 numbers were -7 % Q4_K and -4..-5 %
Q5_K; the absolute patched times here are close to theirs (their scaled stock Q4_K n9 was 112.3 us against our
106.7 us), so the delta difference is the box/ROCm line, not a contradiction of the mechanism.  Whole-model
`llama-bench -p 9,12,16 -n 0 -r 5` on Glimmer gfx1201 is noisy (stock 195/233 pp9, 282/324 pp12, 384/407 pp16 vs
patched 240/246, 332/331, 417/423 t/s across two interleaved rounds), directionally positive; the contributor
explicitly did not measure an end-to-end gain, and the single-launch measurement is the claim.

## Placement and adaptations

- The changed line is an upstream-base line in `mmq-few.cu` (blamed to upstream `8d19519d4`), so it was folded
  into block `0007`, the layer that owns `mmq-few.cu` and the few-row WMMA kernels, by amending block `0007`'s
  commit and replaying blocks `0008`..`0300` (clean; the tree delta against r660 is exactly the one line).
- No code comment was added at the call site: `quantize-unpack.cuh`'s helper comment already gives the operand
  bound argument, and every existing MMVQ call site is bare.  No test change was needed: the existing
  `tests/test-backend-ops` Q4_K/Q5_K 9/13/16-column cases cover the path, and full `MUL_MAT` passes.
- No new env var, CLI option, `#define`, numeric policy knob or `TODO.md` item; rung reconciliation reports
  0 unexplained (same file/define/env/option counts).

## Validation (tree `d43af4a86194377214d2a031c43d3793df15eb6e`, derived tip `c0df3ced6`, release `v20-9c6a37dab-r661`)

- `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace check 15, closure 17
  within ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 0 debt, numeric register
  63 rows with the new exact row).
- Whole-set `all` build rc 0 at tree `d43af4a8` on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`).
- Gates 80 and 85 PASS on gfx1201, gfx1100 and gfx1151 (few-row WMMA census/switch controls, `MUL_MAT`
  q4_K/q5_K/q6_K/iq4_nl and derived-FA op subsets on/off, width probe P=4096 identical arm hashes, DFlash2
  W=16 greedy text `9c7d38614880` identical on/off, GPU journal clean).
- Full `test-backend-ops test -b ROCm0 -o MUL_MAT` **3796/3796** on gfx1201; a full run on gfx1100 (contributor
  reported 3796/3796) is recorded in the benchmark record after the release check.
- Canonical `gate-prefill-logits.sh` **-0.000000 / 100.000 %** (NemoChonk MXFP4 2-device tensor q8_0 `--ctx 512
  --chunks 2 --ub 2048`, pinned, vs the r656 base); reaching ub16 point **0.000000 / 100.000 %** (base PPL
  10.5448 recorded from the pre-change build, pin `ROCBLAS_USE_HIPBLASLT=0`).
- Coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor on gfx1201); gfx1100 9B
  `116 chars sha=0fcee4c7c9cb`; gfx1151 4B `111 chars sha=7e6229b260f6`.
- `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4
  environment-exempt); `check-windows-paths.sh`, `check-windows-portability.sh`, `check-system-headers.py`,
  `check-macro-brace-init.py`, `check-tree-hygiene.sh`, `check-rung-file-sets.py` PASS; `build-containers.sh
  --check-module` covers all 11 image arches; `gate-optional-build.sh` SKIP (0 optional artifacts).
