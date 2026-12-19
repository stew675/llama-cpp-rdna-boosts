# A6 checkpoint — baseline reproduced; redirected to an exact-order BF16 dense MMB fix

**STATUS:** **RESOLVED at r568 (exact-order GSU1+GSU3 + block-`0000` load-time hint; final tree `22c63e23e9cc4595624eac1f8581c36ef3354720`, tip `2601c33a0`)** — see the FINAL follow-up at the end of this file and `RESOLUTION-A6.md`.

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

## Progress checkpoint 2026-12-19 (handoff at 60% context; A6 still OPEN)

**Working tree state:** source work is in `~/llama.cpp/ggml/src/ggml-cuda/mmb.cu` (uncommitted; delivery
`patches/` and `release.json` are UNCHANGED at r567).  Full diff saved as
`archive/work/correctness-audit-2026-12-15/A6-exact-opt-wip.patch` (372 insertions).  It contains:
* **Exact-order GSU1 FP32-FMA kernel** (`mmb_bf16_exact_kernel<BN,BK>`, BM=64, BN=64, BK=32 for K<8192,
  BK=64 for K>=8192; `MMB_BF16_EXACT ... order=gsu1`) replacing the WMMA/tiny default for M>64, T>64.
* **Exact-order GSU3 small-M FP32-FMA kernel** (`mmb_bf16_exact_gsu3_kernel<BM,BN,BK>`, BM=16/32/64 by M,
  BN=32, BK=64; `order=gsu3`) for M<=64, K>=768, T>64.  Pinned GSU3 arithmetic was reverse-engineered and
  verified bit-identical across all M rows / token columns: K blocks of 16 are dealt to 3 partials by
  `block_index % 3`; each partial accumulates its blocks in increasing block order with sequential `fmaf`
  inside each 16-K block; `Cijk_S_PostGSU3` reduces `(p0 + p1) + p2` (verified via CPU probe on M=1/4/24/64,
  K=2560/10240, N=42/2048/2626/4096/5252, and model-shape standalone diff 0).  Selection boundary: M<=64
  & K>=768 -> GSU3 on this ROCm line; M>64 -> GSU1; K<768 small-M left declined to stock pending a boundary
  sweep.
* **Tiny-M gate fixed**: the old BF16 tiny-M branch in `ggml_cuda_mul_mat_mmb` now runs only when
  `!mmb_bf16_dense() || mmb_bf16_legacy()`; previously it preempted the new GSU3 path for M=1/4 and made the
  new exact arm read 0.012089 / 96.720 % FAIL.  After the fix the exact arm reads **0.000000 / 99.992 %
  PASS** vs `r336-pinned-stock.kld` (same stock-vs-stock reading — the 99.992 % is a uint16 base-file
  logprob quantization top-tie artifact; stock-vs-stock control on the same base also reads 0.000000 /
  99.992 %, and the candidate `.kld` file was byte-identical to the base (0 differing bytes) in the earlier
  exact run; record this honestly in the resolution).
* **Experimental A/B near-exact arms in the working tree only** (env-gated, default off; evaluate/remove
  before delivery and document if kept):
  * `GGML_CUDA_MMB_BF16_WMMA=1`: BM=64, BN=128 WMMA with the pinned StaggerU rotation applied per 64-row M
    tile.  KLD **0.013540 / 96.565 % FAIL** (worse than old default 0.011824 / 96.638 %), prefill 2881 t/s
    (vs stock 2139 / legacy 3109).  The WMMA 16-K accumulation tree is the divergence; rotation alone does
    not rescue it.
  * `GGML_CUDA_MMB_BF16_DOT2=1`: exact-order kernel using `v_dot2_f32_bf16` on consecutive K pairs.  KLD
    **0.012987 / 96.597 % FAIL**.  Pairing two products before the accumulator already moves the model over
    the limits; no near-exact BF16 arithmetic option tested so far is viable on this point.
  * `GGML_CUDA_MMB_BF16_LEGACY=1`: old divergent WMMA/tiny arm (A/B only); retains baseline behaviour.

**Measured performance (gfx1201, 2x R9700 `HIP_VISIBLE_DEVICES=0,2`, Flash-Next GSQ-RCO-IQ3_S, pinned
`ROCBLAS_USE_HIPBLASLT=0`, prose prompt 5246 tokens, `-c 8192 -b/-ub 6144 --lazy-mode off`, interleaved,
never parallel; 2 rounds):**

| arm | prompt t/s (r1 / r2) | mean | vs stock |
|---|---|---:|---:|
| stock (`GGML_CUDA_MMB_BF16_DENSE=0`) | 2121.0 / 2157.7 | 2139.4 | — |
| old WMMA (`GGML_CUDA_MMB_BF16_LEGACY=1`) | 3103.4 / 3115.6 | 3109.5 | +45.4 % |
| **new exact (GSU1+1 GSU3)** | 2468.7 / 2465.4 | **2467.1** | **+15.3 %** |
| rotated WMMA (`BF16_WMMA=1`, FAIL KLD) | 2873.6 / 2889.3 | 2881.5 | +34.7 % |

So the exact FMA path now recovers **+15.3 %** over stock pinned (was +6.8 % before the exact GSU3 kernel;
the GSU3 small-M/GSU3 path was ~13.7 % of prefill GPU time in the stock profile) — still **-20.7 % vs old
WMMA**.  Profile: exact large kernel 718 ms GPU-time (before tuning; standalone ~1.3–1.4x faster than
pinned rocBLAS, BK64 helps K=10240 M=320), stock GSU3 573 ms; exact GSU3 arm is 4–10x faster than rocBLAS on
the small-M shapes.  Scalar FP32 FMA peak on this box measured ~11.6 TMAC/s (16-acc microbench ~10.2, 64-acc
~11.6); old WMMA is faster than the FP32 FMA roofline, so matching legacy exactly requires WMMA/tensor cores,
and every non-bit-identical WMMA/dot2 option tested fails KLD.  Possible remaining exact tuning for next
session: reduce FMA-kernel instruction/LDS overhead (current ~54–61 % of measured FMA peak; variants with
higher register tiles hit 256 VGPR and lost occupancy; F32 LDS was slower; swizzle was neutral; BK64 helps
some shapes), double-buffered LDS/prefetch, and confirm the GSU3 selection threshold (K 512 vs 768) with a
boundary sweep.  Do NOT choose default-off as a fallback without maintainer sign-off.

**Already verified on the pre-GSU3 exact build (rerun on the new tree before delivery)**:
* pinned exact vs `r336-pinned-stock.kld`: 0.000000 / 99.992 % PASS (byte-identical `.kld`; stock-vs-stock
  control also 0.000000 / 99.992 % due base uint16 quantization top tie);
* hipBLASLt-on default vs old r567 hipBLASLt-on base: 0.000000 / 100.000 % PASS (base
  `~/a6-probe/bases/r567-hipblaslt-on.kld`, recorded from `~/a6-probe/bin-r567/llama-perplexity`);
* greedy text (`prompts/code-python.txt`, seed 42, temp 0, n=24, -c 2048): all four arms (hipBLASLt-on,
  pinned exact, pinned stock, pinned legacy) = `638 chars sha=9bd5ee1fc23e`;
* `test-logits-width-probe` pinned P=4096 ub=2048 on the BF16-dense model: `width_purity=PASS (worst maxdiff
  0)` on flat and boundary arms, row0/row1 hashes identical to pinned stock;
* `test-backend-ops -o MUL_MAT -b ROCm0` pinned: 3070/3071, only known `f16 n=2105344` failure;
* census with `GGML_CUDA_MMB_LOG=1`: hipBLASLt-on 0 exact, pinned >0 exact (large `order=gsu1` + small
  `order=gsu3`), pinned `BF16_DENSE=0` 0 exact, pinned `BF16_LEGACY=1` 0 exact / old `MMB_DENSE` 80;
* width probe etc after GSU3 integration should be rerun; exact KLD after GSU3 fix is 0.000000 / 99.992 %.

**Next actions for the next session (in order):**
1. Decide whether to keep the two experimental near-exact envs (`BF16_WMMA`, `BF16_DOT2`) as documented
   A/B switches or drop them; they fail KLD and must not be defaults.  If kept, catalogue them in
   `DIAGNOSTIC.md`/`ENVIRONMENT.md` §10.2; otherwise remove from the block 0006 patch.
2. Finish exact performance work if desired (FMA kernel occupancy/instruction tuning; consider whether a
   pure-FMA implementation can ever reach the old WMMA number — measurements say it cannot on large shapes;
   report to maintainer).
3. Run the full A6 gate set above on the final tree: interleaved perf (include exact vs old WMMA vs stock),
   pinned KLD, hipBLASLt-on KLD, census, greedy text, width probe, backend-ops MUL_MAT, canonical gate, gfx1100
   (`fingon`) / gfx1151 (`halo`) sync/rebuild/A8-default/greedy checks, whole-set `all` build, `validate-set.sh`,
   `check-rung-file-sets.py --old v20-c4b6890f8-r567`, `check-block-closure.py`, `check-block-syntax.py`,
   `check-shlib-symbols.sh`, `check-gen-docs.sh`, `check-gpu-faults.sh`.
4. Amend block `0006` (`mmb.cu` only; `mmb.cuh` unchanged) in `~/llama.cpp`, regenerate `patches/` and
   `release.json` only after source is final, rerun `validate-set.sh`, then STOP for maintainer sign-off before
   any delivery commit/tag/push, fork refresh, container worker verification, or issue #558 comment.
5. Keep A5 open and unchanged; keep the r567 container verify record (03:52 FAILED 3/6, r567 tags MISSING,
   worker inspection/retry needed) intact.


## FINAL checkpoint 2026-12-19 — A6 resolved (exact-order; hint follow-up below moved the final tree)

**State:** source is final in `~/llama.cpp` `ggml/src/ggml-cuda/mmb.cu` (and folded into block `0006` in the
working chain, tip `47d560b6e`); `mmb.cuh` unchanged; no block added/renumbered.  Delivery `patches/` and
`release.json` were regenerated locally: release `v20-c4b6890f8-r568`, derived tip `a8b632f9f`, tree
`799eb649e0413948021df022f75650e5aa17e15d`; **not committed, tagged or pushed** — maintainer sign-off owed before
any delivery commit/tag/push, fork refresh, container worker verification or issue #558 comment.

**Implementation.**  `mmb_bf16_exact_kernel<TM,TN,BK,BLOCK>` (exact GSU1 order; BM=64, flat cyclic panel loop;
64x128 128-thread TM=8/TN=8 64-acc tile with 203 VGPR/no spills when `grid >= 3*nsm`, else 64x64 256-thread 4x4
tile with 100 VGPR) and `mmb_bf16_exact_gsu3_kernel<BM,BN,BK>` (exact GSU3 + PostGSU3, BM 16/32/64 by M, BN=32,
BK=64).  Measured admission boundaries (`gsusel` sweep K=64..10240, M=1..140, N=33..4096): `T<=64` declined to
stock; `M>64` or `M==64 && T<128` or `K<768` -> GSU1; `M<=64 && K>=768` -> GSU3 (K=512 GSU1 vs K=768 GSU3
confirmed; M=64 T=65..127 GSU1 window fixed).  `GGML_CUDA_MMB_BF16_LEGACY=1` is the A/B-only restore of the old
divergent WMMA/tiny arm; `BF16_WMMA` and `BF16_DOT2` were removed (record `A6-exact-opt-wip.patch`).

**Track 1 closed:** rotated WMMA 0.013540 / 96.565 % and `v_dot2_f32_bf16` 0.012987 / 96.597 % fail KLD; a
bit-exact WMMA needs 1 nonzero product per 16-K lane (16x waste), ~13x slower than scalar FMA because old WMMA is
only 1.23x faster end-to-end than exact (3109.6 vs 2537.4 t/s).  No feasible exact/error-corrected WMMA path.

**Track 2:** exact FMA kernel raised large shapes from ~50-55 % to 63-70 % of measured 12.9 TMAC/s FP32 peak
(`vfmapeek`; 1:4 widen-ALU/FMA ratio caps ~80 %); 28-shape standalone sweep vs pinned rocBLAS all `diff=0`,
1.27-1.75x faster.  Rejected with measurements: 32-acc layouts, uint2 4-K loads, FP32/hybrid LDS panels,
double-buffering/prefetch, BK16/BK64, 256-VGPR super-tiles, higher min-blocks.

**Final gates (final tree):** pinned KLD **0.000000 / 99.992 % PASS** with candidate `.kld` **byte-identical** to
`r336-pinned-stock.kld` (`sha256 9c06af09...`; stock-vs-stock identical; 99.992 % is the base uint16 top-tie
artifact); hipBLASLt-on **0.000000 / 100.000 % PASS**; legacy arms reproduce 0.011824 / 96.638 % (and
`TINY_M_BF16=0` 0.012710 / `TINY_BF16_XH=0` 0.012474); census 0 hipBLASLt-on / 160 exact pinned (80 gsu1 + 80
gsu3) / 0 pinned `BF16_DENSE=0` / 0 exact + 80 old legacy; greedy all arms `638 chars sha=9bd5ee1fc23e`; width
probe `P=4096 ub=2048` PASS maxdiff 0 with hashes identical to stock; `test-backend-ops -o MUL_MAT` 3070/3071
(known `f16 n=2105344`); canonical `gate-prefill-logits.sh` 0.000017 / 99.922 % PASS; remotes `fingon`/`halo`
source synced + rebuilt, A8 Q5_0 -0.000005 / 100.000 % PASS and greedy `922 29c25dbc361b` / `1026 4166b4906a48`
unchanged; whole-set `all` build rc 0; `validate-set.sh` PASS; `check-rung-file-sets.py --old v20-c4b6890f8-r567`
0 unexplained / 1 new (`GGML_CUDA_MMB_BF16_LEGACY`); closure 0; syntax 66 == ratchet; shlib 16/16; gen-docs OK;
final gate windows GPU-journal clean (the session's only journal fault was the standalone `gsusel` sweep probe at
05:07 mis-sizing its buffer for M>64; fixed and rerun; not a delivery binary).

**Performance (pinned, prose 5246, `--lazy-mode off`, interleaved 2 rounds):** stock 2145.1 t/s, **exact 2537.4
t/s (+18.3 % vs stock; +2.8 % over the previous exact checkpoint 2467.1)**, legacy 3109.6 t/s (-18.4 %).

**r567 container verify at 03:52 remains FAILED 3/6 present** (r567 tags MISSING; worker inspection/retry needed;
no worker action taken).  **A5 remains open and unchanged.**  Records: `RESOLUTION-A6.md`,
`benchmarks/2026-12-19-mmb-bf16-exact-order.md`, `WORKLOG.md` 261219.004, `INVARIANTS.md` r568.


## FINAL follow-up 2026-12-19 — load-time hint implemented (final r568 tree, block `0000`)

Maintainer decision recorded in `HANDOVER.md`: exact-order GSU1+GSU3 stays the default; `GGML_CUDA_MMB_BF16_LEGACY=1`
stays the documented faster-but-divergent A/B arm.  The hint is now in `src/llama-model.cpp` (block `0000`): at
the end of `llama_model_base::load_tensors` (after a real load; `no_alloc` fit probes return before it), when
`ROCBLAS_USE_HIPBLASLT=0` on RDNA4 and the model has >= 8 MiB of eligible BF16 dense MMB weights in a non-host
device buffer (2-D BF16, `view_src == nullptr`, `K % 64 == 0`, `M >= 8`, `token_embd` skipped; Meta devices
unwrapped, `(gfxNNNN)` parsed from the backend description), print one `warn:` line to **stderr** with the
count/MiB (full 2-device Flash-Next pinned load 340 tensors / 1449.4 MiB), the exact default,
`GGML_CUDA_MMB_BF16_LEGACY=1`, the ~3110 vs ~2537 t/s benefit and the ~0.0118 / ~96.6 % KLD cost.  Why stderr:
`llama-cli`'s default verbosity (`LOG_LEVEL_ERROR`) filters `LLAMA_LOG_WARN`; this is the `common/arg.cpp` notice
channel and is visible in `llama-cli`, `llama-perplexity` and `llama-server` without `-lv`.

Tests: positive in all three tools and on a 2-device `-sm tensor` Meta setup; silent on hipBLASLt unset/`=1`,
`BF16_DENSE=0`, `BF16_LEGACY=0|1`, `GGML_CUDA_MMB=0`, `GGML_CUDA_MMB_BF16W=0`, `-ngl 0`, Qwen3.5-4B Q8_0 and both
gfx11 remotes (synced + rebuilt).  No arithmetic change: pinned KLD 0.000000 / 99.992 % PASS; canonical
0.000017 / 99.922 % PASS; greedy pinned local `638 chars sha=9bd5ee1fc23e` (extraction clean with the hint in the
log); remotes gfx1100/gfx1151 A8 -0.000005 / 100.000 % PASS and greedy `922 29c25dbc361b` / `1026 4166b4906a48`
unchanged.  Whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, tree
`22c63e23e9cc4595624eac1f8581c36ef3354720`, derived tip `2601c33a0`); rung 0 unexplained / 4 new env reads;
closure 0; syntax 66 == ratchet; shlib 16/16; gen-docs OK; GPU journal clean for the final windows.  Block
`0006`'s commit message also carries the r568 exact-order note.  Records: `patches/README.md` 261219.005,
`WORKLOG.md` 261219.005, `INVARIANTS.md` r568, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §10.2, `README.md`,
`MANIFESTS.md` gate 06, `GREEDY-PURITY.md` §44/§124, campaign `RESOLUTION-A6.md`/`README.md`/`HANDOVER.md`.
