# 2026-12-25 -- PR #646: RDNA3_0 head-128 GQA-16 q8_0 attention + DFlash-2 conv fusion (r638)

Contributor PR #646 (`@briansp2020`, base `v20-9c6a37dab-r630`).  Integrated on r638 with review adaptations:
packed-mask finite F16 biases added as log2 score bias; fixed 96-part decode key partition for width purity;
DFlash-2 matcher rewritten for the post-#35371 direct-view graph; KV-staging exclusion added.

## Hardware / model

gfx1100 (RX 7900 XTX) and gfx1201, ROCm 10.2; Muse Glimmer 1.5 30B UD-Q4_K_XL (`Q4_K`) with
DFlash2 `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`; q8_0 K/V; greedy seed 42.

## Findings and corrections

* Packed mask: `test-backend-ops -o FLASH_ATTN_EXT` pre-fix failed 6 decode cases (`ERR 0.27..0.39`, finite mask
  biases); post-fix **7991/7991** including 5 added prefill/derived/multi-stream cases.
* Width purity: `test-logits-width-probe` P=4096 ub=512 KV=q8_0 pre-fix boundary failed `maxdiff 0.2251`
  between W=1..4 and W=5..8; fixed 96-part stride -> **PASS** maxdiff 0, flat and boundary.
* DFlash conv: pre-fix matcher matched pre-#35371 graph only; post-fix trace fires 20 convs/step, text
  `305 chars sha=82db501c54ab` identical plain / draft default / draft `FUSE_DFLASH_CONV=0`, acceptance
  `0.80392 (41/51)` mean len 2.86.  gfx1201 forced `=1` vs `=0`: `144 chars sha=b5c2b418ada4`.
* Stage eligibility exclusion added; `ggml_cuda_kv_is_windowed` in block 0014.

## Numeric family-switch points (gfx1100, gate-prefill-logits)

| arm | command | base PPL | control PPL | KLD | same-top-p | control |
|---|---|---|---|---|---|---|
| prefill | `--family-switch --ab "GGML_CUDA_PP_ATTN_RDNA3=0" --kv q8_0 --ctx 2048 --chunks 1 --ub 1024` | 6.2969 | 6.2939 | **0.000417** | 98.827 % | 0.000420 / 98.827 % |
| decode | `--family-switch --ab "GGML_CUDA_DEC_ATTN_RDNA3=0 GGML_CUDA_PP_ATTN_RDNA3=0" --kv q8_0 --ctx 512 --chunks 1 --ub 8` | 4.7927 | 4.7874 | **0.000439** | 98.824 % | 0.000517 / 98.824 % |

## Performance (gfx1100, interleaved llama-bench, Glimmer Q4_K_XL q8_0)

* `pp2048`: default **1211.33** vs `GGML_CUDA_PP_ATTN_RDNA3=0` 1170.19 t/s (**+3.5 %**).
* `tg64` d0: default **47.18** vs `GGML_CUDA_DEC_ATTN_RDNA3=0` 46.82 t/s (+0.8 %).
* The contributor's 8K/48K/108K server claims (+5/+11/+18 % prefill, -3/-9/-17 % verify step) were not
  re-measured at those depths here; the direction reproduces at 2K with the fixed 96-part split.
