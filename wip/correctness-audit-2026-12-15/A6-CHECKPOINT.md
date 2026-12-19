# A6 checkpoint — baseline reproduced; redirected to an exact-order BF16 dense MMB fix

**Date** 2026-12-19.  **Base tree** `0808beb8a4b77cdc90955a557d5dc67ead85b4df` (`v20-c4b6890f8-r567`, derived tip
`a4a57ac91`).  **State:** no delivery source, patch, release or delivery-contract file changed in this baseline
session; `~/llama.cpp` was restored clean.  **Focus:** A6 is **not** being resolved by falling back to
default-off/infeasible — the redirect is to **fix the BF16 dense MMB path** so that its arithmetic reproduces the
pinned chain as closely as possible (goal: bit-identical) while keeping as much of the r336 performance gain as
possible.

## Baseline reproduced (RDNA4 gfx1201, ROCm 10.2.0, 2x R9700 `HIP_VISIBLE_DEVICES=0,2`)

Point: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` (qwen4exp, 484 BF16 dense tensors), `-sm tensor`, host experts
`-ncmoe 47 -lme 47 --load-mode dio`, `--ctx 8192 --chunks 3 --ub 4096`, corpus wikitext, pin
`ROCBLAS_USE_HIPBLASLT=0`, `MOE_HOST_POOL_RAM_PCT=0 LLAMA_KV_REGION_POOL=0 GGML_CUDA_SLAB_HEADROOM_MIB=1536
GGML_CUDA_ALLREDUCE=ce`.  Base recorded with `GGML_CUDA_MMB_BF16_DENSE=0` (pinned stock chain), PPL 2.7322,
base sha256 `9c06af094c01906cfa7ee85db8c6f0cfb1571c6b5cf61061051f181bb640342b` (base file
`~/a6-probe/bases/r336-pinned-stock.kld`).

| arm (all pinned `ROCBLAS_USE_HIPBLASLT=0`) | mean KLD vs pinned stock | same-top-p | verdict |
|---|---:|---:|---|
| default (BF16 dense MMB on) | 0.011824 | 96.638 % | FAIL |
| `GGML_CUDA_MMB_TINY_BF16_XH=0` | 0.012474 | 96.760 % | FAIL |
| `GGML_CUDA_MMB_TINY_M_BF16=0` | 0.012710 | 96.817 % | FAIL |
| `GGML_CUDA_MMB_PRODUCER_BF16=0` | 0.011824 | 96.638 % | bit-identical to default (as documented) |

The pinned stock PPL and KLD readings behave as the r336 record describes (its `0.013781 / 96.427 %` was a
different Flash-Next quant/point); the model's own hipBLASLt-vs-rocBLAS library gap is ~0.015 KLD (r334 record
`0.015033 / 96.24 %`, r336 `0.014772 / 96.41 %`), so any non-bit-identical BF16 GEMM order on this model reads
~0.012-0.015 KLD and flips near-ties.  Any subset left on MMB still reads ~0.012 KLD (skip router only
0.012119 / 96.565 %; skip small-M `1,4,24` 0.012282 / 96.557 %; skip hc mixer `320:10240,10240:320`
0.012647 / 96.923 %; skip all of those 0.012978 / 96.695 %), so **every** BF16 dense GEMM must match the pinned
stock chain to pass the 0.005 / 98.0 % limits.

Census (`GGML_CUDA_MMB_LOG=1`, 1024-token prompt, ub 512): `0` BF16 dense launches with hipBLASLt on, `80` (log
cap) with pin default, `0` with pin + `GGML_CUDA_MMB_BF16_DENSE=0` — the r336 census contract holds.

Greedy text (`prompts/code-python.txt`, seed 42, temp 0, n=24, `-c 2048`): all three arms
(hipBLASLt-on default, pinned default, pinned `BF16_DENSE=0`) read `638 chars sha=9bd5ee1fc23e` (text is blind to
this class; the KLD gate is the oracle).

## What the pinned chain actually computes (measured)

With `ROCBLAS_USE_HIPBLASLT=0`, rocBLAS/TensileLite selects:

* **Large-M shapes** (`M=512,K=2560` router; `M=320,K=10240` / `M=10240,K=320` hc mixer; PLE; indexer):
  `Cijk_Alik_Bljk_BSS_BH_MT64x32x8_SE_AMAS2_..._GSU1`, `sizeMapping` = `macroTile 64x32`,
  `depthU=8, staggerU=32, staggerStrideShift=4, workGroupMapping=8, globalSplitU=1`.  Its arithmetic is
  **FP32 FMA** (`v_fmac_f32`) with widened BF16 operands, and a deterministic tile-dependent K order:
  * `nb = K / 8` DepthU blocks; `P = largest power of two <= nb`;
  * for M tile `t = m / 64`, `offset_blocks = (t & (P/16 - 1)) * 16` (so e.g. `K=2560`: `P=256`, offsets
    `0,16,32,...`; `K=10240`: `P=1024`; `K=320`: `P=32`, offsets alternate `0,16`);
  * blocks are visited in **cyclic** order `(kb + offset_blocks) % nb` (`kb=0..nb-1`), and within each
    8-K block sequential FMA in ascending `j=0..7`, one accumulator per output starting from 0.
  Verified bit-identical to rocBLAS on all 8-16 tested outputs per tile for `M=512/10240 K=2560`,
  `M=320/512 K=10240`, `M=10240 K=320/640/1280`, and tiles up to 11.
* **Small-M shapes** (`M=1,4,24`, maybe `<128`): `Cijk_Alik_Bljk_BSS_BH_MT128x32x16_SE_AMAS0_..._GSU3` plus
  `Cijk_S_PostGSU3` (K split across 3 CTAs then reduced).  `M=128` at `N=128` matched the GSU1 row-0 sequential
  order, so the selection boundary needs one confirmation sweep at the real `T` (2048/4096) and `T=33..` before
  the exact kernel's admission predicate is fixed.

`__float2bfloat16`/`static_cast<__bf16>` on gfx1201 matches `mmb_f2bf` (RNE) bit-for-bit over 1M random values,
so activation conversion is already aligned and the divergence is purely summation order.

## The fix to implement (block `0006`, own `ggml/src/ggml-cuda/mmb.cu`; block `0003` owns `mm.cu` dispatch)

1. **Exact-order large-M BF16 dense kernel.**  Replace the BF16 dense WMMA/tiny path under the pin with a tiled
   FP32-FMA kernel that reproduces the `MT64x32x8_SE_AMAS2_GSU1` order above:
   * one workgroup handles a 64-row M tile (`m0/64` = tile index for the StaggerU offset) and a BN token block
     (e.g. 32 columns, 4x2 outputs/thread like Tensile, or a register-efficient layout);
   * iterate K blocks in the tile's cyclic StaggerU order, load the 64x8 BF16 weight panel and BNx8 BF16
     activation panel into LDS, widen via shift-16 and accumulate with explicit `fmaf` sequential `j=0..7` per
     output (no WMMA, no contraction reorder);
   * read activation as the RNE BF16 value (same conversion as stock / `mmb_bf16_activation` / producer cache),
     output F32.
2. **Small-M GSU3 shapes:** first **decline** them to stock rocBLAS (the normal dispatch path, which is the exact
   chain), or emulate GSU3+PostGSU3 if cheap and needed for the tiny-M performance.  Declining loses only the
   tiny-M win (r336 patch 3/4 was ~1-2 % prefill), while keeping the big hc mixer/router/PLE win.
3. **Admission:** use the exact path only for shapes where it is proven bit-identical to the pinned chain
   (`K % 8 == 0` and the confirmed GSU1 M/N/T region); everything else declines to stock rocBLAS so the default
   stays exact.  In particular keep `GGML_CUDA_MMB_BF16_DENSE=0` as the stock fallback and the hipBLASLt-on
   default untouched; keep the existing A/B switches (`TINY_M_BF16`, `TINY_BF16_XH`, `SMALL_TILE`,
   `PRODUCER_BF16`) documented and honest — the old divergent WMMA/tiny arm, if kept, must be behind an explicit
   opt-in switch, never the default.
4. **Dual goal:** bit-identical (or very close / rounding-level exact with a recorded reason if a small residual
   remains) **and** sustain as much of the r336 pinned prefill win as possible.  Measure exact-order FMA tile
   performance against the old WMMA arm and stock rocBLAS; optimize LDS/double-buffering/register tile until it
   is as close to the old +30 % as possible.  If the FMA tile cannot recover meaningful speed, report the cost
   honestly and consider emulating GSU3 for the remaining shapes whereas reverting to default-off is only a
   fallback requiring a maintainer decision.

## Gates / oracles required on the fix

* Pinned reaching point default vs exact pinned-stock base: **0.000000 / 100.000 %** (or rounding-level with a
  recorded reason and within <=0.005 / >=98.0 %); `GGML_CUDA_MMB_BF16_DENSE=0` remains stock; hipBLASLt-on
  default remains `-0.000000 / 100.000 %` against its old base.
* Census non-vacuity (`GGML_CUDA_MMB_LOG=1`: 0 hipBLASLt-on, >0 pinned exact path, 0 pinned + `BF16_DENSE=0`);
  switch arms (`TINY_*`, etc.) honest/inert-or-gated, bit-identical claims checked with `--ab`.
* Same-seed greedy text across hipBLASLt-on default, pinned default and pinned stock; width probe
  (`test-logits-width-probe`, pinned, `P>=4096` on the BF16-dense model: `PASS` maxdiff 0, width hashes equal);
  `test-backend-ops -o MUL_MAT` pinned; canonical `gate-prefill-logits.sh` on the relevant point; r336 gate row
  in `MANIFESTS.md` updated honestly.
* gfx1100 (`fingon`) / gfx1151 (`halo`): sync changed source, rebuild, verify A8 gfx11 exact defaults unchanged
  and greedy text unchanged.
* Performance with `--lazy-mode off`, interleaved old WMMA vs new exact FMA vs stock rocBLAS, never parallel;
  report prefill/decode exactness cost honestly.
* Whole-set `all` build, `validate-set.sh`, `check-rung-file-sets.py --old v20-c4b6890f8-r567`,
  `check-block-closure.py`, `check-block-syntax.py`, `check-shlib-symbols.sh`, `check-gen-docs.sh`,
  `check-gpu-faults.sh`.
* Records: `RESOLUTION-A6.md`, benchmark record with exactness table by class/point/arm, `INVARIANTS.md` new r,
  `GREEDY-PURITY.md` relevant sections, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §10.2, `MANIFESTS.md` r336 gate row,
  `patches/README.md`, `TODO.md` #474, `wip/CAMPAIGNS.md`, campaign README/HANDOVER.  Do not rewrite dated
  `AUDIT.md` / `AUDIT-r542.md`.  Regenerate `patches/` and `release.json` only after source changes, rerun
  `validate-set.sh`, then **stop for maintainer sign-off** before delivery commit/tag/push, fork refresh,
  container worker verification, and issue #558 comment (keep #558 open while A5/A6 remain open).

## Off-host r567 container verification (recorded)

`./scripts/build-containers.sh --verify-only` at 2026-12-19 03:52: **FAILED — 3/6 present**.
`full-rocm-10.2-v20-c4b6890f8-r567` and `rocm-10.2-v20-c4b6890f8-r567` are MISSING (manifest unknown); module
coverage has no image to grade.  Moving tags (`full-rocm-10.2`, `rocm-10.2`, `latest`) still point at pre-r567
sha256 `8b5885bcffeb`.  The watcher picked up r567 at 03:20; by 03:52 the new tags were not pushed.  Needs
worker-side inspection/retry.
