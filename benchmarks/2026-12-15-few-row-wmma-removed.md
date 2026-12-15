# r531 — the RDNA3_5 few-row MMQ WMMA exception removed, and the arm deleted

**Date** 2026-12-15 · **release** `v19-8e821c729-r531` · **boxes** primary (gfx1151, Radeon 8060S),
`fingon` (gfx1100, RX 7900 XTX), `radix` (192.168.50.105, gfx1201, R9700) · **build** `~/bin/build-llama-rocm`
(ROCm 10.2, per-arch trees) · **block** `0007`

## 1. What the exception was

Upstream `8d19519d4` (#32224) ports the few-row MMQ kernel to RDNA3/RDNA4 with int8 WMMA and enables it for a
per-type column window (Q4_K/Q5_K from 3, Q6_K from 5, IQ4_NL from 6, up to 16).  D112 restricted it to RDNA3_5
(gfx1151) as an accepted exception to `GREEDY-PURITY.md` invariant 1: W=1..5 decode took MMVQ and W=6..8 verify
took WMMA.  The canonical width probe runs on `Qwen3.8-27B-Q8_0`, which the arm cannot serve (Q4_K/Q5_K/Q6_K/IQ4_NL
only), and the r514 gfx1151 K-quant probe pinned `GGML_CUDA_MMQ_FEW_WMMA=0`, so the exception was hidden from the
routine gates.

## 2. Reproduced on the r530 tree (gfx1151, unpinned)

`test-logits-width-probe MODEL prompts/prose-rdna-boosts.txt 512 512`, `GGML_CUDA_MMB=0`:

| model | old default (arm on for RDNA3_5) | arm off / deleted |
|---|---|---|
| Qwen3.6-27B `Q6_K` | **FAIL** 0.172496 flat / 0.262796 boundary | **PASS maxdiff 0** |
| Qwen3.8-27B `UD-Q4_K_XL` | **FAIL** 0.621185 (forced `=1`) | **PASS maxdiff 0** |

## 3. The uniform extension was measured and rejected

Lowering the RDNA3_5 per-type minima to 1 makes the arm cover W=1..8 uniformly and the probe reads **PASS maxdiff 0**
on both K-quant models.  But the WMMA kernel computes an eight-column tile even when only one column is used:

* `test-backend-ops perf -o MUL_MAT -p 'type_a=q4_K'`, n=1: ~52 -> ~103 µs on the 27B `m`/`k` shapes (~2x).
* `llama-bench -m Qwen3.8-27B-UD-Q4_K_XL -p 0 -n 64`: **7.25 -> 5.39 t/s** (~25 %).

That pays a 2x decode loss for a verify-width win and fails invariant 5, so the arm is deleted rather than
shipped default-off.

## 4. The delivered state

`mmq-few.cu`'s RDNA WMMA device body, `mul_mat_q_few_wmma` kernel, launchers, `mmq_few_wmma_ncols_range`,
`mmq_few_use_wmma` and the three dispatch branches are deleted; `quantize.cu`/`quantize.cuh` lose the `wmma`
template arms, `quantize_mmq_few_wmma_q8_1_cuda` and the `MMQ_FEW_WMMA_*` constants/layout; and the
`GGML_CUDA_MMQ_FEW_WMMA` env variable is gone (a leftover export is ignored; its retirement is a decision row in
`patches/FILE-SET-RETIREMENTS.tsv`).  On AMD `ggml_cuda_mmq_few_min_ncols()` returns 0 at the
`ampere_mma_available` gate, so the band is the delivery's uniform MMVQ/MMQ family.  NVIDIA's non-WMMA few-row
MMQ and the MUSA stub are untouched.

## 5. Validated on all three architectures

| box / arch | model / check | result |
|---|---|---|
| gfx1151 (8060S) | width probe `Qwen3.6-27B-Q6_K` / `Qwen3.8-27B-UD-Q4_K_XL` | **PASS maxdiff 0** both |
| gfx1151 | `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl | **449/449** |
| gfx1151 | MTP `draft-mtp n_max 7`, 27B `UD-Q4_K_XL` | arm-on **24.3** -> arm-off **26.8-26.9 t/s**; Q6_K MTP neutral (14.7 vs 15.0) |
| gfx1100 (`fingon`) | width probe `Qwen3.8-27B-UD-Q4_K_M` | **PASS maxdiff 0**; retired env `=1` ignored: PASS 0 |
| gfx1100 | `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl | **449/449** |
| gfx1201 (`radix`) | width probe `Qwen3.8-27B-Q6_K` | **PASS maxdiff 0**; retired env `=1` ignored: PASS 0 |
| gfx1201 | `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl | **449/449** |

All three boxes were built and tested on the final r531 deletion tree; the remote checkouts were restored to clean
`415f9eaf8` afterwards.  A leftover `GGML_CUDA_MMQ_FEW_WMMA=1` is ignored.  On RDNA3_0/RDNA4 default behaviour was
already off, so it did not change.

## 6. Record

`WORKLOG.md` 261215.007; `INVARIANTS.md` r531; `DIAGNOSTIC.md` §34/§34.2; `ENVIRONMENT.md` §34/§37;
`patches/README.md` (261215.007 + block `0007`);
`patches/FILE-SET-RETIREMENTS.tsv` (r530 transition rows); `optional/two-lane-prefill/README.md` (r531 re-cut).
