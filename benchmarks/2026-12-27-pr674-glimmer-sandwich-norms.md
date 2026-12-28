# 2026-12-27 — PR #674 Muse Glimmer sandwich norms fused into one launch (r674)

**`WORKLOG.md` 261227.033** + `archive/work/pr-674-glimmer-sandwich-norms-r665/` — contributor PR #674
(`@briansp2020`, co-author) folded into block `0011`.  Muse Glimmer's post-attention and post-FFN norms
(`RMS_NORM MUL ADD`) are each followed by the next input norm (`RMS_NORM MUL`) whose output feeds a quantized GEMV;
the PR adds `rms_norm_post_pre_f32` / `ggml_cuda_rms_norm_post_pre_try_fuse` to run both in one launch for 1..8 rows
(`1024 <= ncols <= 8192`, `ncols % Q8_1 == 0`), each half repeating the arithmetic of the launch it replaces.
`GGML_CUDA_FUSE_NORM_PP`: unset = on for RDNA3_0 and RDNA4, `0` = off, `1` = every arch;
`GGML_CUDA_FUSE_NORM_PP_CENSUS=1` logs each fused/refused chain.

## Independent measurements (gfx1201, ROCm 10.2 unless noted)

Muse-Glimmer-1.5-30B UD-Q4_K_XL, 1x R9700, `llama-bench -p 0 -n 128 -fa 1 -r 5`, interleaved
`GGML_CUDA_FUSE_NORM_PP` default (on) vs `=0`, `ROCBLAS_USE_HIPBLASLT=0`:

| arm | run 1 | run 2 |
|---|---:|---:|
| default (on) | 36.85 t/s | 36.87 t/s |
| `GGML_CUDA_FUSE_NORM_PP=0` | 36.01 t/s | 36.00 t/s |

**+2.35 %** decode (the PR's own 36.34/36.47 -> 37.15/37.18 table, +2 %, reproduced).  gfx1100 (fingon, 7900 XTX):
on 49.08 vs off 48.37 t/s = **+1.47 %**.

- **Census** (`-lv 4`, `-n 8`): **103 unique `NORM_PP FUSE` chains** on Glimmer (`2*52-1`: the last layer's
  post-FFN norm has no next input norm), 103 single-row decode lines and 102 multi-row (`rows=2`) lines;
  `GGML_CUDA_FUSE_NORM_PP=0` prints 0 `NORM_PP` lines.  Qwen3.5-4B control takes no chain.
- **Purity**: `gate-prefill-logits.sh --record --ab "GGML_CUDA_FUSE_NORM_PP=0"` on Glimmer reads
  **0.000000 / 100.000 %** at both `--ub 1` and `--ub 8` (`--ctx 512 --chunks 2`); the logits sha256 equals the
  PR's `af45164f2c5bc918...` on gfx1201.  gfx1100 reads **0.000000 / 100.000 %** at ub8.  Text identical on/off
  (`144 chars sha=b5c2b418ada4`; neutral Qwen3.5-4B `147 chars sha=b065f37593b3`).
  `test-logits-width-probe P=4096 ub=512 KV=q8_0`: `width_purity=PASS`, identical W=1..8 hashes on/off.
- **gfx1151**: default OFF (as the PR shipped); forced `GGML_CUDA_FUSE_NORM_PP=1` at ub8 reads
  **-0.000002 / 100.000 %** (not bit-identical), so it stays opt-in via `=1` there.  Rows>1 refuse on gfx1151
  because the verify-band Q8_1 match is RDNA3_0/RDNA4-gated.
- **Op checks**: `test-backend-ops -o RMS_NORM` 121/121, `-o MUL_MAT` 3796/3796 (matches the PR).

## Gate and records

Gate 92 `scripts/gate-glimmer-norms.sh` (census / kill switch / text / neutral / KLD ub1+ub8 / width probe /
GPU journal) **PASS** on gfx1201; canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; coherence 4B
`111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor); Glimmer + DFlash2 `n_max 7` text `305 chars
sha=82db501c54ab` default == off; block-0011 gates (`gate-lora-fusion.sh`, `gate-fusion-alias-copy.sh`,
`gate-norm-rows-alias.sh`, `gate-gemma4-decode-fusions.sh`) PASS; `validate-set.sh`, `check-gen-docs.sh`,
`check-credit.sh`, `check-shlib-symbols.sh` 16/16 and `check-offline-tests.sh` PASS; gfx1100/gfx1151 arms as above.
Numeric register row `r674-glimmer-sandwich-norms` (`exact`, 0.000000 / 100.000 %);
`INVARIANTS.md` r674; `GREEDY-PURITY.md` §136; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §72; `CONTRIBUTORS.md` PR #674;
`patches/README.md` r674; `archive/work/pr-674-glimmer-sandwich-norms-r665/` with `RESOLUTION.md`.
