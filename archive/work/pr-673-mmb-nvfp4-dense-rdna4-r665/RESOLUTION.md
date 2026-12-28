# PR #673 resolution -- RDNA4 dense NVFP4 on the MMB BF16 dense tile, default ON (r672, 2026-12-27)

**Outcome:** accepted and integrated into existing block `0006`.  No block added, renumbered or retired; one new
kill-switch environment variable `GGML_CUDA_MMB_NVFP4` (default on, RDNA4 only); no CLI option, `#define` or
`TODO.md` item.  The PR branch was merged into `main` for the formal merged-PR acknowledgement, then its change was
adapted onto the current r671 tree and folded into block `0006`; the submission directory moved whole here (no stub).

## What the PR proposed and what was adapted

The contributor's one-file patch (`ggml/src/ggml-cuda/mmb.cu`, +12/-2) added NVFP4 to RDNA4's two MMB weight-type
masks (`mmb_wtype_mask` and `mmb_dense_tmask`) behind a new default-on kill switch `GGML_CUDA_MMB_NVFP4=0`.  It
applied cleanly to the r671 tree.  Integration kept the mechanism and polished it:

- `mmb_nvfp4_rdna4()` caches the environment read and gates on the current device's cc (`GGML_CUDA_CC_IS_RDNA4`),
  so RDNA3/RDNA3_5 and mixed boxes behave per device.
- The routed MMB path remains RDNA3-only (`ggml_cuda_mmb_routed_weight_ok` / `ggml_cuda_mmb_supported_mmid`), so
  NVFP4 `MUL_MAT_ID` experts stay on MMQ on RDNA4 as the PR claimed.
- Stale `mmb.cu` comments that said NVFP4 was excluded on RDNA4 were corrected to name the new switch and the
  recorded numeric exception.
- **Policy decision:** the mechanism is a BF16/WMMA approximate numeric arm (BF16 activations vs MMQ's q8_1) and
  is default ON on RDNA4 while the generic dense NVFP4 path stays opt-in on RDNA3/RDNA3_5.  `AGENTS.md` requires
  a recorded exception for that cross-arch default; the maintainer approved promotion and default ON as the
  recorded numeric exception on 2026-12-27 (`scripts/numeric-defaults.tsv` row `r672-rdna4-dense-nvfp4`,
  `GREEDY-PURITY.md` §135, `INVARIANTS.md` r672).

## Independent assessment of the PR's claims (gfx1201, ROCm 10.2)

The PR's claims were accurate.  Independent measurements on a **different** NVFP4 file
(`Qwen3.8-27B-NVFP4-Q8_0`; the PR used `Qwen3.8-27B-NVFP4-QAD`), one R9700, `HIP_VISIBLE_DEVICES=0`,
`ROCBLAS_USE_HIPBLASLT=0`, `llama-bench -fa on -r 3`, two interleaved rounds:

| ubatch | test | `GGML_CUDA_MMB_NVFP4=0` | default (on) | delta |
|---|---|---:|---:|---:|
| 512 | pp512 | 1269.7 t/s | 1316.1 t/s | +3.7 % |
| 512 | pp2048 | 1218.0 t/s | 1260.6 t/s | +3.5 % |
| 2048 | pp512 | 1260.7 t/s | 1313.7 t/s | +4.2 % |
| 2048 | pp2048 | 1211.0 t/s | 1326.7 t/s | +9.6 % |
| 512 / 2048 | tg64 | 28.4 t/s | 28.4 t/s | flat |

The PR's QAD table was +7.1/+4.1 % at ub 512 and +5.0/+10.5 % at ub 2048 (decode flat).  `MMB_CUDA_MMB_LOG=1`
shows `MMB_DENSE ... type=nvfp4` on the default and none with the switch off.  `test-backend-ops -o MUL_MAT` reads
**3796/3796** (matches the PR).

## Numeric point, neutrality and text anchors

- `gate-prefill-logits.sh --record --ab "GGML_CUDA_MMB_NVFP4=0"` on `Qwen3.8-27B-NVFP4-Q8_0`, `--ctx 2048
  --chunks 6 --pin ROCBLAS_USE_HIPBLASLT=0`: base PPL **5.4749**, candidate PPL **5.4758**, mean KLD
  **0.000960** / same-top-p **98.990 %** PASS (inside 0.005 / 98.0 %).  The PR's r662 QAD measurement was
  **0.000440 / 99.299 %** (base vs switch-on), also inside the limits.
- Canonical Q8_0 gate on the same tree: **0.000000 / 100.000 %** PASS (the change only touches NVFP4).
- Greedy anchor (`Qwen3.8-27B-NVFP4-Q8_0`, `-n 24`, seed 42, temp 0, no `-lv`): default and switch off both
  `110 chars sha=da2e2d192e21`.

## Validation

Filled by the release record in `WORKLOG.md` 261227.030/261227.031.  Key tree:
`v20-9c6a37dab-r672`, base `9c6a37dab`, tree `61062a64c3131656829d3a5fe4930b1f434de42d`, derived tip `c401ca0d3`.
Whole-set `all` build rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`), strict 21/21 apply and tree match on
all three; `validate-set.sh` PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh`
PASS; Windows lints OK; `build-containers.sh --check-module --force` covers all 11 image arches; coherence 4B
`7e6229b260f6` (1 GPU and 3-GPU tensor), gfx1100 9B `0fcee4c7c9cb`, gfx1151 4B `7e6229b260f6`; GPU journal clean.
