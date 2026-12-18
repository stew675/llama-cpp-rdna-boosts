# A7 resolution — exact gfx11 routed MMB for IQ4_NL/IQ4_XS (r558, 2026-12-18)

**Item:** A7 of `AUDIT.md` / `AUDIT-r542.md` (`GGML_CUDA_MMB_ROUTED`, conditional default: off on
RDNA3_0/RDNA4, on elsewhere/gfx1151).  The routed MMB path used the BF16 dequantising tile (A8's
arithmetic family) and its IQ4_XS MoE point read 0.007396 / 96.667 % (Ornith IQ4_XS record); the
delivery's gfx1151 regression point here read **0.017507 / 97.764 %**, over the 0.005 / 98.0 % limits.

**Fix (block `0006`; r558, extended to RDNA3_0 at r559).**  Exact per-32 `Q8_1 x IQ4_NL/IQ4_XS` INT8-WMMA routed GEMM and fused
`gate+up+SwiGLU` kernels on the gfx11 16-byte fragment shim, reusing the exact per-32 activation
quantiser/cache, with big `BM=128/BN=128` and small `BM=64/BN=32` descriptor tiles and register
prefetch.  On RDNA3/RDNA3_5 `ggml_cuda_mmb_supported_mmid` admits only `IQ4_NL`/`IQ4_XS` and RDNA3/RDNA3_5 default `c.routed` to 1 (including RDNA3_0 at r559); all other
routed types stand down to stock MMQ.  The divergent BF16 routed tile is never a default on gfx11
(RDNA4's opt-in routed row is unchanged and default off).  `GGML_CUDA_MMB_ROUTED=0` is the exact stock
fallback; RDNA3/RDNA3_5 defaults `routed_thresh`/`glu_thresh` to 64.  No new env var.

**Verification (r558 tree `d9f6759c548b332f2a87776b6473fb76ef2f6e39`, derived tip `186f10240`).**
On gfx1151 (`Qwen3.6-35B-A3B-IQ4_XS.gguf`, corpus `prompts/kld-corpus-35b-in-domain.txt`, ctx 2048 x
8 chunks, ub 2048, 1 device, `ROCBLAS_USE_HIPBLASLT=0`, base `GGML_CUDA_MMB_ROUTED=0`):
r557 default **0.017507 / 97.764 % FAIL**; r558 default **-0.000004 / 100.000 % PASS**; greedy text
default == fallback `5fe88dd55819...`; census `MMB_ROUTED_EXACT_CENSUS` non-vacuous (both types, big and
small tiles, fused GLU); `MUL_MAT_ID` **1617/1617** and targeted `MUL_MAT_ID`/`MUL_MAT_FUSION`
**16/16**.  Performance on gfx1151 (3 rounds, `--lazy-mode off`): r558 default vs r557 default
**+2.6 / -0.2 / +0.2 %** at pp512/2048/4096 (pp2048 parity inside noise); vs `MMB_ROUTED=0`
**+12.7 / +12.9 / +13.1 %**.  On gfx1100 (r559, exact routed vs stock): gate **-0.000004 / 100.000 % PASS**; pp2048 **7553.06 vs 7045.04 (+7.2 %)** and pp4096 **7375.29 vs 6862.37 (+7.5 %)**.  RDNA4: canonical prefill-logit **0.000017 / 99.922 %**, `gate-mmb-fp8`
PASS, `gate-mmb-i8` PASS (21/0/3), `check-shlib-symbols` 16/16, `check-gen-docs` OK, GPU journal
clean, whole-set `all` build rc 0, `validate-set.sh` PASS.

Full measurements: `benchmarks/2026-12-18-rdna3-mmb-exact-routed.md`;
`archive/work/rdna3-mmb-exact-routed/`; `INVARIANTS.md` r558; `WORKLOG.md` 261218.012;
`DIAGNOSTIC.md` §10.1; `ENVIRONMENT.md` §10; `patches/README.md` 261218.012.

**A1-A3, A5-A6 and the policy/record work remain open** under `TODO` #474; A7 is resolved.
