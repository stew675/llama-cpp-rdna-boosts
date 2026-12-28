# PR #674 resolution -- Muse Glimmer sandwich norms fused into one launch (r674, 2026-12-27)

**Outcome:** accepted and integrated into existing block `0011`.  No block added, renumbered or retired; two new
diagnostic environment variables (`GGML_CUDA_FUSE_NORM_PP` kill switch and `GGML_CUDA_FUSE_NORM_PP_CENSUS=1`);
no CLI option, `#define` or `TODO.md` item.  The PR branch was merged into `main` for the formal merged-PR
acknowledgement, then its patch was folded into block `0011` (the fusion extension, which owns
`ggml-cuda-try-fuse.cu` and the norm fusion matchers/kernels in `norm.cu`/`norm.cuh`); the submission directory
moved whole here (no stub in `wip/`).

## What the PR proposed and what landed

The submission adds `rms_norm_post_pre_f32` and `ggml_cuda_rms_norm_post_pre_try_fuse` in `norm.cu`/`norm.cuh` plus
a four-line hook in `ggml-cuda-try-fuse.cu`: a Muse Glimmer layer's post-attention/post-FFN norm + residual
(`RMS_NORM MUL ADD`) and the next input norm (`RMS_NORM MUL`) with its Q8_1 rows run as ONE launch instead of the
two launches (`rms_norm_fused_add` + `rms_norm_q8_1`) the graph would otherwise take.  It matches 1..8 rows and
1024 <= ncols <= 8192 (ncols % Q8_1 == 0), behind the existing `RMS_NORM MUL ADD` arm and after
`norm_q8_1_match(i+3)` confirms the second norm really has a quantized-GEMV consumer.  `GGML_CUDA_FUSE_NORM_PP`:
unset = on for RDNA3_0 and RDNA4, `0` = off, `1` = every arch; `GGML_CUDA_FUSE_NORM_PP_CENSUS=1` logs each fused
or refused chain.

The patch applied cleanly to the r673 tree and needed no code correction.  Integration kept its matcher, kernel
and alias rule unchanged, updated block `0011`'s commit message with the r674 note, added gate 92
(`scripts/gate-glimmer-norms.sh`), `DIAGNOSTIC.md` / `ENVIRONMENT.md` §72, `GREEDY-PURITY.md` §136,
`INVARIANTS.md` r674, the `scripts/numeric-defaults.tsv` `r674-glimmer-sandwich-norms` exact row,
`patches/README.md` and records, and validated on gfx1201/gfx1100/gfx1151.

The default arch set stays the PR's: RDNA3_0 and RDNA4 ON; RDNA3_5 is NOT default-on.  The PR left RDNA3_5 off;
our forced `=1` measurement on gfx1151 read **-0.000002 KLD / 100.000 %** at ub8, i.e. not quite bit-identical
there, which is the same arch-gated position the sibling r428 gemma4 fusions took.  `ON_ENV="GGML_CUDA_FUSE_NORM_PP=1"`
is the gate's escape hatch for a gfx1151 arm.

## Independent assessment of the PR's claims (gfx1201 / ROCm 10.2 unless noted)

The PR's claims were accurate:

- **Applies cleanly** to the r673 tree (3 files, +206 lines) and builds.
- **Census**: `GGML_CUDA_FUSE_NORM_PP_CENSUS=1 -lv 4` on Muse-Glimmer-1.5-30B UD-Q4_K_XL single-token decode shows
  **103 unique `NORM_PP FUSE` chains** (`2*52-1`: the last layer's post-FFN norm has no next input norm) and
  `GGML_CUDA_FUSE_NORM_PP=0` prints **0** `NORM_PP` lines; multi-row graphs fuse too (`rows=2` on gfx1201/gfx1100;
  rows>1 refuse on gfx1151 because the verify-band Q8_1 match is RDNA3_0/RDNA4-gated).
- **Throughput**: `llama-bench -p 0 -n 128 -fa 1 -r 5`, Muse-Glimmer-1.5-30B UD-Q4_K_XL, 1x R9700, interleaved
  (on, off, off, on) with `ROCBLAS_USE_HIPBLASLT=0` and `GGML_CUDA_FUSE_NORM_PP=0` as the same-binary fallback:
  on **36.85 / 36.87 t/s** vs off **36.01 / 36.00 t/s** = **+2.35 %** (the PR reported 36.34/36.47 -> 37.15/37.18,
  +2 %).  gfx1100 (fingon, 7900 XTX): on **49.08** vs off **48.37 t/s** = **+1.47 %** (in line with their earlier
  +1.4..+2.3 % gfx1100 note).
- **Purity / bit-identity**: `gate-prefill-logits.sh --record --ab "GGML_CUDA_FUSE_NORM_PP=0"` on Glimmer:
  **0.000000 / 100.000 %** at both `--ub 1` and `--ub 8` (`--ctx 512 --chunks 2`), and the recorded logits sha256
  equals the PR's `af45164f2c5bc918...` on gfx1201; gfx1100 the same point reads **0.000000 / 100.000 %** at ub8.
  Greedy text (`-n 32`, no `-lv`) is identical on/off (`144 chars sha=b5c2b418ada4` on gfx1201; neutral control
  Qwen3.5-4B `147 chars sha=b065f37593b3`, no NORM_PP chain).  `test-logits-width-probe P=4096 ub=512 KV=q8_0`
  reads `width_purity=PASS` and identical W=1..8 arm hashes on/off.
- **Checks**: `test-backend-ops -o RMS_NORM` **121/121**, `-o MUL_MAT` **3796/3796** (matches the PR).
- **gfx1151**: with `GGML_CUDA_FUSE_NORM_PP=1` the ub8 point reads -0.000002 / 100.000 % -- not bit-identical, so
  default off there as the PR shipped.

## Validation

Key tree: `v20-9c6a37dab-r674`, base `9c6a37dab`, tree `3a418d240bc807831cc34eeebfbc3a6ee7e140e4`, derived tip
`6a7539b8c`.  Gate 92 `scripts/gate-glimmer-norms.sh` **PASS** (census 103 chains, kill switch silent, text
identical `144 chars sha=b5c2b418ada4`, neutral `147 chars sha=b065f37593b3`, KLD 0.000000 / 100.000 % at ub1 and
ub8, width probe PASS identical hashes, GPU journal clean); canonical `gate-prefill-logits.sh` 0.000000 /
100.000 %; coherence 4B `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor); Glimmer DFlash2 `n_max 7` text
`305 chars sha=82db501c54ab` default == off; `gate-lora-fusion.sh`, `gate-fusion-alias-copy.sh`,
`gate-norm-rows-alias.sh`, `gate-gemma4-decode-fusions.sh`, `validate-set.sh`, `check-gen-docs.sh`,
`check-credit.sh`, `check-shlib-symbols.sh` 16/16 and `check-offline-tests.sh` PASS; gfx1100 (`fingon`) KLD
0.000000 / 100.000 % at ub8 and tg128 +1.47 %; gfx1151 (`halo`) forced `=1` -0.000002 / 100.000 % at ub8, so it
stays default OFF there; full cross-arch `all` builds and coherence are in `WORKLOG.md` 261227.033/261227.034.
