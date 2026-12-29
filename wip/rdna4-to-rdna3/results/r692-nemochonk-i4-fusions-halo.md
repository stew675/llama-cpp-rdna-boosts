# r692 — NemoChonk I4 fusion ports on RDNA3.5 (`halo`, gfx1151)

Date: 2026-12-29.  Delivery tree: `v20-96585a55b-r692` (tree `527906a1f3115d23c46d4bb12416fec5a020eabd`,
derived tip `e0e7ee1df`); build `e0e7ee1df` on `halo` (`~/llama.cpp/build-rocm`, gfx1151, ROCm 10.2, 123 GiB
unified memory).  **Experimental only:** validated with the combined campaign diff
`../patches/2026-12-29-nc-i4-fusions-rdna3.diff` (sha256
`b7a3fb1e63f4c450cb5c8523592d7d74ed557af1a8410d0eb40a52d123e514ad`); nothing folded, committed or released.
`halo` `~/llama.cpp` was restored to clean r692 and rebuilt after the experiment.

## Setup

Both NemoChonk packs are staged on `halo` under the hyphenated directory
`/llm/models/NemoChonk-Nano/95B-A7B-Preview/`:

* MXFP4: `MXFP4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (49.70 GiB reported)
* GSQ-RCO-IQ3_S: `GSQ-RCO-IQ3_S/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` (37.20 GiB reported)
* also present (not run here): `Q8_K_XL/...UD-Q8_K_XL-00001/00002-of-00002.gguf`

GPU-resident shape on `halo`: `HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`,
`-ngl 99 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512` (no `-ncmoe` / host-expert streaming).  Text: `prompts/prose-rdna-boosts.txt
-n 16 --seed 42 --temp 0 --single-turn --no-display-prompt`, no `-lv`.  Benchmark: `llama-bench -p 512 -n 64 -r 1`,
2 interleaved rounds.

## Build and fidelity

* Combined patch applies cleanly to r692 on `halo` and `~/bin/build-llama-rocm` (gfx1151) builds rc 0.
* Greedy text (clean r692 baseline == combined default == all-group-switches-off):
  MXFP4 `86 chars sha=03538c6bf922`, GSQ-RCO-IQ3_S `86 chars sha=03538c6bf922`
  (`r692-halo-{mxfp4,gsq}-text-{base,on,off}.log`).  Same anchor as `fingon`.
* Mechanism census (`r692-halo-mxfp4-census-i4.log`, `-lv 4`): all four groups fire on gfx1151 —
  `nc_gdn_front ... 2 tokens` + `NEMOCHONK_STEP6 gdn_front_b128 nt=2 ...`,
  `NEMOCHONK_STEP6 conv_front_fused C=16896 T=512 nh=24 r=3 nv=64 qk_blocks=12 v_blocks=9 snaps=1`,
  `NEMOCHONK_STEP5 gdn_front_fold nt=224 ... form=prefill`,
  `hc_read_norm_q8_1: rows 1 x 3072`, `nc_gdn_front ... 1 tokens`, `nc_gdn_tail ... 1 tokens`,
  `NEMOCHONK_STEP6_TAIL_PREFILL dev=0 calls=320 bf16_writes=320`,
  `NEMOCHONK_STEP6_PREFILL_NORM dev=0 write_read_norm=0 read_norm=1010 bf16_writes=1010 elide_f32=0`,
  `ggml_cuda_tiny_k: device 0: 1385 tiny-K matmul launches`.  Baseline routed/dense/router censuses match
  `fingon` (MXFP4 exact 504/504, `MMB_Q80_CENSUS dense=3248`, `router_topk_moe ... plain topk`).
  The `write_read_norm=0` HC write+read reach residual is the same as on gfx1100 (decode and prefill read-norm
  folds fire; standalone write+read/write did not match).
* Prefill-logit KLD gate (`r692-halo-kld-i4.log`; GSQ, `--kv q8_0 --ctx 512 --chunks 4 --ub 512`,
  `--pin "MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0"`, `--ab "<all four groups' switches=0>"`):
  base PPL 5.3991, candidate **0.000000 mean KLD / 100.000 % same-top-p**, PASS; GPU kernel journal clean.
  Note: as on `fingon`, the all-off base arm leaves `GGML_CUDA_TINY_K_MM` at its default; the KLD point
  therefore measures the four fold groups (the tiny-K arch relaxation was separately exercised by the
  pre-patch baseline text matching and by the gfx1100 tiny-K-vs-`mm_small_k` KLD check).

## Performance (GPU-resident `halo`, gfx1151; off = all four groups disabled, on = combined default)

`r692-halo-i4-ab.txt`:

| pack | test | off (t/s) | on (t/s) | delta |
|---|---|---:|---:|---:|
| MXFP4 | pp512 | 1040.64 / 1042.83 | 1076.91 / 1088.79 | **+3.5..+4.4 %** |
| MXFP4 | tg64 | 31.59 / 31.59 | 32.57 / 32.56 | **+3.1 %** |
| GSQ-RCO-IQ3_S | pp512 | 914.18 / 917.94 | 983.24 / 978.48 | **+6.6..+7.6 %** |
| GSQ-RCO-IQ3_S | tg64 | 44.50 / 44.57 | 47.51 / 47.44 | **+6.4..+6.8 %** |

Unlike the `fingon` host-expert arm, the gfx1151 GPU-resident arm shows a measurable prefill gain as well as
decode.  (Tiny-K remains enabled in both timing arms, so the deltas are the four fold groups' contribution.)

## Answer

**Yes — the four RDNA3.0 I4 fusion ports also work on RDNA3.5 (gfx1151)**, with the same text/KLD exactness,
the same censuses firing, and measurable gains on the GPU-resident NemoChonk shape.  The shared patches change
`RDNA4` predicates to `RDNA3 || RDNA4` (`GGML_CUDA_CC_IS_RDNA3` covers RDNA3_0 + RDNA3_5) and the kernels are
plain warp32 HIP; no further gfx1151-specific adaptation was needed for these four groups.  The HC
`write_read_norm=0` reach residual is present on both arches and still owes a root-cause.
