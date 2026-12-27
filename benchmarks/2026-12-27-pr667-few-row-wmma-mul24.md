# PR #667 — few-row WMMA Q4_K/Q5_K scale multiply uses `ggml_cuda_mul_small` (r661)

Contributor PR #667 (`@briansp2020`, base r657): one line in `mmq_few_wmma_vec_dot_q45_K()`
(`ggml/src/ggml-cuda/mmq-few.cu`, block `0007`) replaces the plain 32-bit scale multiply
`float(C.x[v]*ls)` with `float(ggml_cuda_mul_small(C.x[v], ls))` (`__mul24` on HIP, plain multiply on
NVIDIA).  The helper is already used by the MMVQ dot products.  Default, unconditional and bit-identical;
no env var, CLI option or `#define`.

## Exactness

`C.x[v]` is a 32-product int8 WMMA accumulator: weight magnitudes are <= 31 (Q5_K; 15 for Q4_K) and
quantized src1 magnitudes are <= 128, so |C.x[v]| <= 126,976 < 2^17.  The unpacked 6-bit block scale `ls`
is <= 63 < 2^6.  The product magnitude is < 2^23, inside the signed 24-bit `__mul24` range, so the int32
product is identical to the 32-bit multiply.

Direct GPU-output hashes (`LLAMA_TEST_SEED=12345`, `GDN_DBG_SAVE=1`, eval case `m=17408, n=9/16, k=5120`,
Q4_K and Q5_K) are stock == patched on all three arches:

| case | gfx1201 / gfx1100 hash | gfx1151 hash |
|---|---|---|
| Q4_K n=9 | `2735ca404dfd6ba82f3dd74ad37267355d495e05f57636abec6ba2eeae5a4e6e` | same |
| Q4_K n=16 | `a90623c05b6dd27943e97036d1fd75179ef6a450371ee5ac599ab10323aebded` | same |
| Q5_K n=9 | `170852b5e9d0b7acc7c5435e62f39d1c20913319fa343b98b12a704eb4567ccf` | `24841f8ecfb0e680fddeb03b1f1c7db1e5d953cce061b9079485861fbda5003b` (same stock == patched) |
| Q5_K n=16 | `ac0669ae3b470bf2654ecb6c69ec8cd5369d27a4c33989cfe337ccde1c8f6e8a` | `87abf3c7c0684c4f97f62594867e2df54c72c086b10cd68dbd4ff97cd1cddab1` (same stock == patched) |

LLM-level: the reaching ub16 point (Glimmer 1.5 30B UD-Q4_K_XL, `--ctx 64 --chunks 4 --ub 16`, pin
`ROCBLAS_USE_HIPBLASLT=0`, base recorded from pre-change build `7b94f9c5d`, base PPL 10.5448) reads
**0.000000 / 100.000 %**; canonical `gate-prefill-logits.sh` (NemoChonk MXFP4 2-device tensor q8_0, ctx 512,
chunks 2, ub 2048, pinned) reads **-0.000000 / 100.000 %**.

## Per-launch performance (`test-backend-ops perf`, m=79872, k=6656, single launch, us)

| arch (box, ROCm) | type | n=8 | n=9 | n=12 | n=16 |
|---|---|---|---|---|---|
| gfx1201 (local, 10.2) | Q4_K | 833.6 -> 838.1 | 558.9 -> 527.3 (-5.7 %) | 581.4 -> 549.3 (-5.5 %) | 589.7 -> 554.4 (-6.0 %) |
| gfx1201 (local, 10.2) | Q5_K | 970.8 -> 977.5 | 647.7 -> 622.5 (-3.9 %) | 669.7 -> 640.7 (-4.3 %) | 674.1 -> 644.8 (-4.3 %) |
| gfx1100 (`fingon`, 10.2) | Q4_K | 412.8 -> 412.5 | 426.9 -> 410.2 (-3.9 %) | 436.9 -> 419.2 (-4.1 %) | 443.9 -> 427.1 (-3.8 %) |
| gfx1100 (`fingon`, 10.2) | Q5_K | 634.6 -> 634.8 | 495.5 -> 487.6 (-1.6 %) | 505.3 -> 495.8 (-1.9 %) | 514.4 -> 505.1 (-1.8 %) |
| gfx1151 (`halo`, 10.2) | Q4_K | 2172.5 -> 2186.7 | 1358.3 -> 1355.4 (-0.2 %) | 1366.2 -> 1364.1 (-0.2 %) | 1378.3 -> 1374.3 (-0.3 %) |
| gfx1151 (`halo`, 10.2) | Q5_K | 2254.5 -> 2247.6 | 2082.7 -> 2081.5 | 2068.2 -> 2074.9 | 2065.5 -> 2065.1 |

n=8 stays on the non-WMMA path and is unchanged within run noise on every arch.  On gfx1151 Q5_K > 8 columns
does not enter the WMMA path (`mmq_few_wmma_ncols_range` caps it at 8), so its rows are the unchanged path.
The contributor's 7900 XTX ROCm 10.1 numbers were -7 % Q4_K / -4..-5 % Q5_K; the direction and patched
absolute times reproduce on ROCm 10.2, with a smaller delta on gfx1100 there (stock was faster here).

Whole-model `llama-bench -p 9,12,16 -n 0 -r 5` on Glimmer 30B Q4_K_XL, gfx1201, two interleaved rounds
(stock -> patched, t/s; the short arms are noisy): pp9 194.68/233.45 -> 240.42/246.49, pp12
281.62/324.36 -> 331.79/330.96, pp16 384.49/407.25 -> 417.48/423.18.  Directionally positive; the
single-launch measurement is the claim (the contributor did not measure an end-to-end gain).

## Gates and validation (tree `d43af4a86194377214d2a031c43d3793df15eb6e`, derived tip `c0df3ced6`, release `v20-9c6a37dab-r661`)

- `scripts/validate-set.sh` PASS (strict 21/21, tree match, whitespace check 15, closure 17 within ratchet 32,
  block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 0 debt, numeric register 63 rows).
- Whole-set `all` build rc 0 at tree `d43af4a8` on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`).
- Gates 80 and 85 PASS on gfx1201, gfx1100 and gfx1151: few-row WMMA census/switch controls; `MUL_MAT`
  q4_K/q5_K/q6_K/iq4_nl and derived-FA subsets on/off; `test-logits-width-probe` P=4096 ub=512 KV=iq4_nl
  `width_purity=PASS` with identical `arm=` hashes on/off; DFlash2 `n_max 15` greedy text `9c7d38614880`
  identical on/off; GPU journal clean.
- Full `test-backend-ops test -b ROCm0 -o MUL_MAT`: **3796/3796** on gfx1201 (and **3796/3796** on gfx1100
  (`fingon`) in the release check).
- Canonical `gate-prefill-logits.sh` **-0.000000 / 100.000 %**; reaching ub16 point **0.000000 / 100.000 %**
  (base PPL 10.5448).
- Coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor on gfx1201); gfx1100 9B
  `116 chars sha=0fcee4c7c9cb`; gfx1151 4B `111 chars sha=7e6229b260f6`.
- `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4
  environment-exempt); `check-windows-paths.sh`, `check-windows-portability.sh`, `check-system-headers.py`,
  `check-macro-brace-init.py`, `check-tree-hygiene.sh`, `check-rung-file-sets.py` PASS; `build-containers.sh
  --check-module` covers all 11 image arches; `gate-optional-build.sh` SKIP (0 optional artifacts).

## Placement and records

Block `0007` lines only (`mmq-few.cu`); no block added, renumbered or retired; no hub header touched; no new
env var, CLI option, `#define` or numeric knob.  Records: `WORKLOG.md` 261227.005, `INVARIANTS.md` r661,
`patches/README.md` 261227.005, `CONTRIBUTORS.md` PR #667 (`@briansp2020`, `register`),
`scripts/numeric-defaults.tsv` `r661-few-row-wmma-mul24`,
`archive/work/pr-667-few-row-wmma-mul24-r657/RESOLUTION.md`.
