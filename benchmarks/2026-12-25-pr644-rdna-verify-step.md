# PR #644 — RDNA3 verify-step savings and derived FA bitmap reuse (r640)

Contributor PR #644 (`@Radu0120`, rebased on r637): three bit-identical savings — one wide few-row WMMA launch for
neighbouring dense MUL_MATs sharing src1 at 9..16 columns (`GGML_CUDA_MMQ_FEW_MULTI`, RDNA3_0), a repacked-activation
Q4_K MMVQ kernel at 7..8 columns on large matrices (`GGML_CUDA_MMVQ_X2_HALF`, RDNA3_0), and the derived FA kq bitmap
built once per mask per graph evaluation (`GGML_CUDA_FA_KQ_DERIVED_REUSE`, all arches).  All three default on; the
two matmul arms are also disabled by `GGML_CUDA_RDNA_FEW_WAVES=0`.

## Assessment

Mechanisms are sound and bit-identical.  The submission applied cleanly to r639.  Adaptations in the release:
presence-only censuses added (`rdna-few-waves: mmq_few_multi`, `mmvq_q4k_x2_half`, `FA_KQ_DERIVED_CENSUS`), the
multi-matmul try-fuse gains the existing group fusion's node checks and memory-range check, and the Q8_1 cache
layout/dispatch hunks are placed in block `0012` so block `0007` stays closure-clean.  The PR's RDNA3_0 scope was
kept: a gfx1201 trial of the multi launch was not a win (noisy pp9/pp16 189/356 vs 237/398 t/s).

## Measurements — gfx1100 (`fingon`), Linux, ROCm 10.2, Glimmer 1.5 30B UD-Q4_K_XL, 1 GPU

`llama-bench -p 1,2,4,6,7,8,9,12,16 -n 0 -r 5` (on vs all switches off; t/s; one 5-rep run, noisy):

| | pp1 | pp2 | pp4 | pp6 | pp7 | pp8 | pp9 | pp12 | pp16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| on | 45.62 | 91.26 | 162.24 | 234.50 | 256.96 | 284.50 | 309.47 | 407.16 | 511.45 |
| off | 45.82 | 91.19 | 163.36 | 236.87 | 242.17 | 280.12 | 290.13 | 383.00 | 501.03 |

The gain is in the 7..16 column band (pp7 +6.1 %, pp9 +6.7 %, pp12 +6.3 %, pp16 +2.1 %), matching the submission's
3-7 % direction; pp1..6 are flat within noise.  Not a timing gate: the mechanism censuses and exactness are the gate.

Exactness on gfx1100: width probe P=4096 ub=512 KV=iq4_nl default vs all-off `width_purity=PASS` with identical
`arm=` hashes at flat and boundary arms; `MUL_MAT` q4_K 185/185, q5_K 116/116, q6_K 96/96, iq4_nl 98/98 both arms;
Glimmer + DFlash2 `n_max 15` greedy text `9c7d38614880` identical default / all-off / each single switch off;
prefill-logit A/B ctx64 ch4 ub16 pin `ROCBLAS_USE_HIPBLASLT=0`: `GGML_CUDA_MMQ_FEW_MULTI=0` mean KLD -0.000001 /
100.000 % (base PPL 10.4036); ctx64 ch4 ub8: `GGML_CUDA_MMVQ_X2_HALF=0` -0.000000 / 100.000 % (base PPL 10.4881).

## Measurements — gfx1201 (local), ROCm 10.2

Derived census on Qwen3.5-4B Q8_0: default `calls=8 built=1 reused=7`, `GGML_CUDA_FA_KQ_DERIVED_REUSE=0`
`reuse=off calls=8 built=0 reused=0 declined off=8`; Glimmer single-seq prefill `calls=156 built=6 reused=150`.
`FLASH_ATTN_EXT` 8047/8047 and `FLASH_ATTN_EXT -p derived=1` 34/34 on/off; prefill-logit A/B
`GGML_CUDA_FA_KQ_DERIVED_REUSE=0` ctx64 ch4 ub16 pin `ROCBLAS_USE_HIPBLASLT=0`: 0.000000 / 100.000 % (base PPL
10.5448); canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %.  The two RDNA3_0 arms are inert on gfx1201 (gate
85 checks the absence of their census lines).

## Cross-arch — gfx1151 (`halo`), ROCm 10.2

Gate 85 PASS (RDNA3_0 arms inert; derived census on Qwen3.5-4B Q8_0 `calls=8 built=1 reused=7`; op matrix/width probe/
DFlash `9c7d38614880` identical), build rc 0, coherence Qwen3.5-4B Q8_0 100 chars `1c5d32ac537d`.

## Gate and oracle

Gate **85** `scripts/gate-rdna-verify-step.sh`: W16/W8 presence censuses (gfx1100 arms + other-arch inertness +
per-switch controls + `GGML_CUDA_RDNA_FEW_WAVES=0`), derived census on/off, `MUL_MAT q4_K` and derived
`FLASH_ATTN_EXT` op matrix both arms, width probe identical arm hashes, DFlash greedy text identical default vs
all-off, GPU journal clean.  Numeric rows: `scripts/numeric-defaults.tsv` `r640-mmq-few-multi`,
`r640-mmvq-x2-half`, `r640-fa-kq-derived-reuse`.
