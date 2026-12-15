# PR #530 — resolved: PROMOTED into block `0006` at r533, **RDNA4-scoped**

The submission (`wip/fix-mmb-bf16-iq3s-exact-i8-r527/` in PR #530, `@zhq445078388`) was assessed,
**accepted** and folded at release `v19-8e821c729-r533` (`base 8e821c729`, default tree
`c50a7e49690ba89bce74975834285ee070f22d6b`, optional tree `5845786d11ceff059f1657e3100587c448826628`).

| what | where |
|---|---|
| the block note | `patches/README.md` 261215.011 amendment + block `0006` |
| the switches / census | `DIAGNOSTIC.md` §10.9 (`GGML_CUDA_MMB_IQ3S_I8[_GLU|_MIN_T]`) |
| the catalogue row | `ENVIRONMENT.md` §10.8 |
| the measured record | `benchmarks/2026-12-15-pr530-iq3s-i8-dense.md` |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #530, `register`) |
| the engineering facts | `INVARIANTS.md` r533 |
| the deferred RDNA3/3.5 note | `wip/rdna3-mmb-bf16-precision/README.md` |

## What was submitted

A one-commit patch (`ggml/src/ggml-cuda/mmb.cu` `+549/-2`, `tests/test-backend-ops.cpp` `+1`) against the r527
tree (`11718c9d8415`), adding RDNA4 exact per-32 `Q8_1 x IQ3_S` INT8-WMMA dense GEMM
(`mmb_iq3s_exact_gemm_kernel<128,128>` / `<64,64>`) and fused `gate+up+SwiGLU` (`mmb_iq3s_exact_glu_kernel`),
reusing PR #501's exact per-32 `Q8_1` activation quantizer/cache; kill switches `GGML_CUDA_MMB_IQ3S_I8`
(default 1), `_IQ3S_I8_GLU` (default 1), `_IQ3S_I8_MIN_T` (default 128); census `MMB_IQ3S_CENSUS` under
`GGML_CUDA_MMB_LOG=1`.

## Assessment

The code needed **no functional correction** and its core claims reproduce on gfx1201 / ROCm 10.2 at the
contributor's own point (`ctx 2048 / chunks 8 / -ub 2048`, corpus `prompts/kld-corpus-35b-in-domain.txt`, our
own 12 008.30 MiB IQ3_S requant of `Qwen3.8-27B-Q8_0.gguf` = 440 IQ3_S + 65 Q4_K + `output.weight` Q6_K + F32,
sha256 `f104c1aa...`):

- **Premise**: r532 default (BF16 dense IQ3_S) vs `GGML_CUDA_MMB=0` = **mean KLD 0.031992 / same-top-p
  96.579 %** (base PPL 3.1250, base sha256 `c510fea7...`) — exactly the submitted numbers; FAIL against
  0.005 / 98.0 %.  On the local 27B UD-IQ3_S file the same point reads 0.011106.
- **Fix**: r533 default vs the same base **-0.000000 / same-top-p 99.988 %** (submitted: 99.988 ± 0.012 %);
  on UD-IQ3_S **-0.000000 / 100.000 %**; fused-vs-unfused (`IQ3S_I8_GLU=0`, chunks 4) **-0.000000 / 100.000 %**;
  `IQ3S_I8=0` (now MMQ) **-0.000000 / 100.000 %**.
- **Op oracle**: `MUL_MAT iq3_s` **60/60** default (`gemms=4 dense_128=1 dense_64=3`) and **60/60** at
  `MIN_T=16` (`gemms=10 dense_128=1 dense_64=9`), `MUL_MAT_FUSION iq3_s` 1/1 (`glu_pairs=1`).
- **Speed** (2 interleaved rounds, pp512/2048/4096, `-ub 2048`): r532 BF16 1136/1225/1203 t/s, MMQ
  1405/1406/1379 t/s, r533 exact **1453/1483/1458 t/s** = **+27.9 / +21.1 / +21.2 %** vs r532 and
  **+3.4 / +5.5 / +5.8 %** vs MMQ.  The vs-BF16 claim (+24..32 %) reproduces; the vs-MMQ row is smaller
  than the submission's (+5.4..7.3 %) because local ROCm 10.2 MMQ is faster than their ROCm 10.0 baseline.
- **Cross-arch**: compiled and 60/60 on gfx1100 (`fingon`) and gfx1151 (`halo`), exact path inert
  (`gemms=0 non_rdna4=3`).

## What the fold changed

The submission only **intercepted ahead of** the old path: it left `IQ3_S` in RDNA4's `mmb_dense_tmask()`, so
the known-failing 7-bit BF16 tile stayed reachable (`GGML_CUDA_MMB_IQ3S_I8=0`, the opt-in `MMB_I8`/`MMB_FP8`
arms, `M < 16`, a raised `MIN_T`, alignment declines).  Mirroring the r532 Q5_0 fold, this fold **removes
`IQ3_S` from RDNA4's `mmb_dense_tmask()`** and adds a `mmb_dense_type_ok()` RDNA4 guard: `IQ3S_I8=0` now
restores stock MMQ, not the BF16 tile, and every declined shape falls to MMQ.  `mmb_wtype_mask()` is not
touched (the routed IQ3_S path is a different, exact code path).  The submission's one test case
(`MUL_MAT_FUSION iq3_s`) was kept, and four `MUL_MAT type_a=iq3_s` cases were added with K a multiple of 256
(its 56/56 default never reached the new dense kernels, and the IQ4_NL/Q5_0 K=64/320 cases are not legal
IQ3_S shapes).

**RDNA3/RDNA3_5 are unchanged** (RDNA4-scoped per the r532 decision): their generic BF16 dense path still
covers IQ3_S; the follow-up note lives in `wip/rdna3-mmb-bf16-precision/`.

## What was verified

gfx1201 / ROCm 10.2 on the r533 tree (`c50a7e496...`): `validate-set.sh` OK; whole-set `all` build clean;
`check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); `check-gen-docs.sh` ok;
`check-windows-paths.sh` safe; `gate-optional-build.sh` gate 47 PASS on optional tree `5845786d...`;
coherence `111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits` 0.000000 / 100.000 %; IQ3_S point
-0.000000 / 99.988 % (UD-IQ3_S -0.000000 / 100.000 %); `gate-mmb-fp8.sh --skip-kld` and `gate-mmb-i8.sh
--skip-kld` PASS; GPU-fault scan clean.  The contributor's Windows/gfx1201 arms remain theirs.
