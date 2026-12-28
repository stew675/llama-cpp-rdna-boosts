# 2026-12-27 — PR #673: RDNA4 dense NVFP4 on the MMB BF16 dense tile, default ON (r672)

**`WORKLOG.md` 261227.030/261227.031** + [`archive/work/pr-673-mmb-nvfp4-dense-rdna4-r665/RESOLUTION.md`](../archive/work/pr-673-mmb-nvfp4-dense-rdna4-r665/RESOLUTION.md).
Contributor PR #673 (`@briansp2020`, `register`) folded into block `0006` (no block added or renumbered; new
kill-switch `GGML_CUDA_MMB_NVFP4`, default on RDNA4).  RDNA4's `mmb_wtype_mask` / `mmb_dense_tmask` admit NVFP4 via
`mmb_nvfp4_rdna4()`; routed MMB stays RDNA3-only so NVFP4 `MUL_MAT_ID` experts stay on MMQ; gfx11 masks unchanged.
The arm is a BF16/WMMA approximate numeric exception (BF16 activations vs MMQ q8_1), default ON on RDNA4 while
opt-in on RDNA3/3.5 — the maintainer approved the recorded cross-arch exception on 2026-12-27.

## Box and pinned state

1x Radeon AI PRO R9700 (`gfx1201`, 32 GiB), ROCm 10.2, `HIP_VISIBLE_DEVICES=0`, `ROCBLAS_USE_HIPBLASLT=0`,
model `Qwen3.8-27B-NVFP4-Q8_0` (different file from the contributor's `Qwen3.8-27B-NVFP4-QAD`),
`llama-bench -fa on -r 3`, two interleaved rounds.

## A/B: default (NVFP4 on MMB) vs `GGML_CUDA_MMB_NVFP4=0` (MMQ)

| ubatch | test | switch off (MMQ) | default (MMB) | delta |
|---|---|---:|---:|---:|
| 512 | pp512 | 1269.7 t/s | 1316.1 t/s | +3.7 % |
| 512 | pp2048 | 1218.0 t/s | 1260.6 t/s | +3.5 % |
| 2048 | pp512 | 1260.7 t/s | 1313.7 t/s | +4.2 % |
| 2048 | pp2048 | 1211.0 t/s | 1326.7 t/s | +9.6 % |
| 512 / 2048 | tg64 | 28.4 t/s | 28.4 t/s | flat |

Raw rounds (t/s on / off): round 1 ub512 pp512 1324.13 / 1268.64, pp2048 1269.54 / 1217.12; ub2048 pp512
1319.15 / 1258.98, pp2048 1331.74 / 1208.53; round 2 ub512 pp512 1308.14 / 1270.68, pp2048 1251.69 / 1218.86;
ub2048 pp512 1308.28 / 1262.43, pp2048 1321.69 / 1213.42.  `GGML_CUDA_MMB_LOG=1` shows `MMB_DENSE ... type=nvfp4`
on the default arm and none with the switch off.

The contributor's `Qwen3.8-27B-NVFP4-QAD` `llama-bench -fa 1 -r 3` table: pp512/pp2048 +7.1/+4.1 % at ub 512 and
+5.0/+10.5 % at ub 2048, tg64 flat.

## Numeric point and text anchors

- `gate-prefill-logits.sh --record --ab "GGML_CUDA_MMB_NVFP4=0"` on `Qwen3.8-27B-NVFP4-Q8_0`, `--ctx 2048
  --chunks 6 --pin ROCBLAS_USE_HIPBLASLT=0`: base PPL **5.4749**, candidate PPL **5.4758**, mean KLD **0.000960** /
  same-top-p **98.990 %** PASS (inside 0.005 / 98.0 %).  Contributor's r662 QAD point: 0.000440 / 99.299 %.
  Register row `r672-rdna4-dense-nvfp4` (class `exception`), `GREEDY-PURITY.md` §135.
- Canonical `gate-prefill-logits.sh` on the same tree (Qwen3.8-27B Q8_0): **0.000000 / 100.000 %** PASS.
- Greedy anchor (`Qwen3.8-27B-NVFP4-Q8_0`, `-n 24`, seed 42, temp 0, no `-lv`): default == switch off
  `110 chars sha=da2e2d192e21`.
- `test-backend-ops -o MUL_MAT`: **3796/3796** (an initial full run hit one pre-existing f8_e4m3 `offset_a=1`
  tolerance case at 3795/3796; isolated f8_e4m3 265/265 and the full rerun 3796/3796 passed).

## Validation (tree `61062a64c3131656829d3a5fe4930b1f434de42d`, derived tip `c401ca0d3`, release `v20-9c6a37dab-r672`)

`scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, closure 17 within ratchet 32, block
syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 66 handles / 256 rows / 0 debt, numeric register 66
rows); whole-set `all` build rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`), strict 21/21 apply and tree
match on both remote boxes; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor),
gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`; `test-kv-cache` rc 0 on all
three; `gate-park-idle-slots.sh`, `gate-ckpt-reuse.sh`, `gate-state-pipe.sh` PASS; `check-gen-docs.sh`,
`check-credit.sh`, `check-shlib-symbols.sh` 16/16, `check-offline-tests.sh` PASS (4 environment-exempt), Windows
path/portability lints clean, `build-containers.sh --check-module --force` covers all 11 image arches,
`gate-optional-build.sh` SKIP (no optional artifacts); GPU journal clean.
