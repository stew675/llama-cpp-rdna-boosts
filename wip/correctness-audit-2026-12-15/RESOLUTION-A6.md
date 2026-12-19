# A6 resolution — the RDNA4 pinned-mode BF16 dense MMB path is exact-order (GSU1 + GSU3) and bit-identical to the pinned chain (r568, 2026-12-19)

**Item:** A6 of `AUDIT.md` / `AUDIT-r542.md` (`GGML_CUDA_MMB_BF16_DENSE` / `GGML_CUDA_MMB_TINY_BF16_XH`):
default-on for RDNA4 while `ROCBLAS_USE_HIPBLASLT=0`, the BF16 dense GEMMs took MMB's BF16 WMMA tile and tiny-M
warp kernel, whose summation order differed from the pinned rocBLAS/TensileLite chain.  Flash-Next
`GSQ-RCO-IQ3_S` pinned baseline: default vs pinned stock (`BF16_DENSE=0`) **0.011824 / 96.638 % FAIL**;
`TINY_BF16_XH=0` 0.012474 / 96.760 %; `TINY_M_BF16=0` 0.012710 / 96.817 %; any subset left on MMB still ~0.012.

**Root cause.**  The pinned chain is not one kernel: with `ROCBLAS_USE_HIPBLASLT=0`, rocBLAS selects
`Cijk_..._MT64x32x8_SE_AMAS2_..._GSU1` for the general shapes (FP32 FMA on widened BF16 operands, per-64-row
M-tile cyclic StaggerU DepthU=8 block order `(kb+offset)%nb` + sequential `fmaf` `j=0..7`) and
`Cijk_..._MT128x32x16_SE_AMAS0_..._GSU3` + `Cijk_S_PostGSU3` for the small-M shapes (K blocks of 16 dealt to 3
partials by `block % 3`, increasing block order per partial, final `(p0+p1)+p2`).  MMB's WMMA tree and tiny-M
kernel are different summation orders; every non-bit-identical order tested reads ~0.013 KLD on this model.

**Fix (block `0006` amended, `ggml/src/ggml-cuda/mmb.cu` only; `mmb.cuh` unchanged; no block added or
renumbered).**  The default pinned path now calls two exact-order FP32-FMA kernels:
* `mmb_bf16_exact_kernel<TM,TN,BK,BLOCK>` — exact GSU1 order; 64×128 tile with 128 threads, TM=8/TN=8
  (64 accumulators, 203 VGPR, no spills, two blocks/SM) for large grids, and the 64×64 tile with 256 threads,
  TM=4/TN=4 (100 VGPR) when the 64×128 grid is below `3*nsm` workgroups; flat cyclic panel loop, BF16 LDS
  panels, register widen, sequential `fmaf`.
* `mmb_bf16_exact_gsu3_kernel<BM,BN,BK>` — exact GSU3 + PostGSU3 order (BM 16/32/64 by M, BN=32, BK=64).
* **Selection boundary measured** in-process against rocBLAS (`K=64..10240`, `M=1..140`, `N=33..4096`): decline
  `T<=64`; `M>64` -> GSU1 for all K/N>64; `M==64 && T<128` -> GSU1; `M<=64, K>=768` otherwise -> GSU3;
  `M<=64, K<768` -> GSU1 (K=512 GSU1 vs K=768 GSU3 confirmed; the `M=64, T=65..127` GSU1 window was a real
  boundary bug in the earlier candidate and is fixed).
* `GGML_CUDA_MMB_BF16_DENSE=0` remains the stock rocBLAS fallback; hipBLASLt-on default is untouched (0 launches).
* `GGML_CUDA_MMB_BF16_LEGACY=1` is the documented A/B-only restore of the old divergent WMMA/tiny family; it
  reproduces the baseline numbers exactly (`TINY_M_BF16=0` 0.012710 and `TINY_BF16_XH=0` 0.012474 remain live
  on that arm).  The experimental `GGML_CUDA_MMB_BF16_WMMA` and `_DOT2` arms were removed from the delivery;
  their record is `A6-exact-opt-wip.patch` and the benchmark record.

**Track 1 — fast lossy WMMA path: closed with the ceiling measured.**  A 16×16×16 BF16 WMMA computes a 16-term
dot in the hardware's own accumulation tree; products are exact but the rounding is not sequential `fmaf`.  The
only bit-exact WMMA emulation puts one product per 16-wide K dot (15 zero lanes) — a 16× waste; the old WMMA arm
is only 1.23× faster end-to-end than the exact kernel (3109.6 vs 2537.4 t/s), so the 16× scheme is ~13× slower
than the exact scalar FMA path.  Rotated WMMA (0.013540 / 96.565 %) and `v_dot2_f32_bf16` (0.012987 / 96.597 %)
both fail KLD, so no near-exact path is viable; the track was stopped rather than churning on more variants.

**Track 2 — exact FMA optimisation (bit-identical throughout).**  Standalone verification against pinned rocBLAS
on the 28-shape sweep (M=320/10240/2560/512/128 × K=10240/256/320/2560 × N=2048/2626/4096/5252) is `diff=0` for
every candidate.  The 8×8 64-acc tile raised the large kernel from ~50-55 % to **63-70 %** of the measured
12.9 TMAC/s FP32 FMA peak (`vfmapeek`; the earlier 11.6 figure was a scalarised loop); the 1:4 widen-ALU/FMA ratio
caps a perfectly packed loop near 80 %.  Rejected with measurements: 32-acc layouts (slower), `uint2` 4-K loads
(spills/slower), FP32 and hybrid LDS panels (slower: 2× LDS load instructions), double-buffered/prefetched panels
(slower; panel load is ~3 % of time), BK16/BK64 (slower), 256 VGPR super-tiles (spills), higher min-blocks.

**Verification (pre-hint tree `799eb649e0413948021df022f75650e5aa17e15d`, derived tip `a8b632f9f`; the final
r568 tree `22c63e23e9cc4595624eac1f8581c36ef3354720`, derived tip `2601c33a0`, adds only the block-`0000`
load-time hint of the follow-up below; `release.json` `v20-c4b6890f8-r568`).**
* Pinned default vs pinned stock base `r336-pinned-stock.kld`: **0.000000 / 99.992 % PASS**; candidate `.kld`
  is **byte-identical** to the base (sha256 `9c06af09...`), as is the stock-vs-stock control
  (`a6-self-pinned-stock.kld`); the 99.992 % is the gate's uint16 base-quantization top-tie artifact.
* hipBLASLt-on default vs r567 hipBLASLt-on base: **0.000000 / 100.000 % PASS**.
* Legacy A/B arms: default legacy 0.011824 / 96.638 %, `LEGACY+TINY_M_BF16=0` 0.012710 / 96.817 %,
  `LEGACY+TINY_BF16_XH=0` 0.012474 / 96.760 % — the old arm and its switches are honest.
* Census: hipBLASLt-on 0 exact; pinned default 160 exact lines (80 gsu1 + 80 gsu3 across two devices);
  pinned `BF16_DENSE=0` 0; pinned `LEGACY=1` 0 exact / old `MMB_DENSE` 80.
* Greedy text: all four arms `638 chars sha=9bd5ee1fc23e`; width probe pinned `P=4096 ub=2048` PASS worst
  maxdiff 0, flat + boundary row0/row1 hashes identical to pinned stock; `test-backend-ops -o MUL_MAT` 3070/3071
  (only known `f16 n=2105344`); canonical `gate-prefill-logits.sh` 0.000017 / 99.922 % PASS.
* Remotes synced/rebuild: `fingon` gfx1100 and `halo` gfx1151 A8 Q5_0 default **-0.000005 / 100.000 % PASS**,
  greedy 256 `922 29c25dbc361b` / `1026 4166b4906a48` unchanged.
* Whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21); `check-rung-file-sets.py --old
  v20-c4b6890f8-r567` 0 unexplained / 1 new; closure 0; block syntax 66 == ratchet; shlib 16/16; gen-docs OK;
  GPU journal clean for the final gate windows (the only session fault was the standalone `gsusel` sweep probe
  mis-sizing its buffer at 05:07, fixed and rerun).
* Performance (pinned, prose 5246, `--lazy-mode off`, interleaved 2 rounds / 4 runs each): stock 2145.1 t/s,
  **exact default 2537.4 t/s (+18.3 % vs stock; +2.8 % vs the old exact checkpoint 2467.1)**, legacy 3109.6 t/s
  (-18.4 % vs legacy; the exactness price of the scalar FMA roofline).

**r567 container verification (recorded, unchanged).**  `scripts/build-containers.sh --verify-only` at
2026-12-19 03:52 still **FAILED — 3/6 present**; r567 versioned tags MISSING (manifest unknown), worker
inspection/retry needed.  **A5 remains open and untouched** (`LLAMA_SEQPAR`); issue #558 stays open.

## r568 follow-up — load-time hint for the legacy arm (block `0000`)

The maintainer's A6 decision keeps exact-order GSU1+GSU3 as the default and `GGML_CUDA_MMB_BF16_LEGACY=1` as the
documented faster-but-divergent A/B arm.  `src/llama-model.cpp` (block `0000`) now ends `load_tensors` (after a
real load; `no_alloc` fit probes skip it) with a scan for eligible BF16 dense MMB weights on an RDNA4 device
buffer and prints one `warn:` line to **stderr** (the arg-notice channel; `llama-cli`'s default verbosity filters
`LLAMA_LOG_WARN`) naming the count/MiB (full 2-device Flash-Next pinned load 340 tensors / 1449.4 MiB), the exact
default, `GGML_CUDA_MMB_BF16_LEGACY=1`, the measured benefit (~3110 vs ~2537 t/s: +23 % over exact, +45 % over
pinned stock) and the fidelity cost (~0.0118 KLD / ~96.6 % same-top-p vs pinned stock, over 0.005 / 98.0 %).  It
is silent when an arm is already chosen (`BF16_LEGACY` set, `BF16_DENSE=0`), `GGML_CUDA_MMB=0`,
`GGML_CUDA_MMB_BF16W=0`, hipBLASLt not pinned off, `-ngl 0`/no GPU weights, no eligible weights or < 8 MiB, and
on gfx1100/gfx1151; a Meta tensor-split device is unwrapped and the arch parsed from `(gfxNNNN)`.  Verified:
hint present by default in `llama-cli`/`llama-perplexity`/`llama-server` and on a 2-device `-sm tensor` Meta
setup, absent on every negative arm above and on both gfx11 remotes; no arithmetic change (pinned KLD 0.000000 /
99.992 % PASS, canonical 0.000017 / 99.922 % PASS, greedy local `638 9bd5ee1fc23e`, remote `922 29c25dbc361b` /
`1026 4166b4906a48` unchanged, remote A8 -0.000005 / 100.000 % both); whole-set build rc 0, `validate-set.sh`
PASS (tree `22c63e23e9cc4595624eac1f8581c36ef3354720`, tip `2601c33a0`), rung 0 unexplained / 4 new, closure 0,
syntax 66, shlib 16/16, gen-docs OK.  Block `0006`'s commit message also carries the r568 exact-order note.

Full record: `benchmarks/2026-12-19-mmb-bf16-exact-order.md`; `INVARIANTS.md` r568; `GREEDY-PURITY.md` §44
addendum / §124; `DIAGNOSTIC.md` §10.2; `ENVIRONMENT.md` §10.2; `MANIFESTS.md` gate 06; `patches/README.md`
261219.004/261219.005; `WORKLOG.md` 261219.004/261219.005.  The r568 tree is the A6 resolution (exact-order
GSU1+GSU3 + the load-time hint); A5 remains open and issue #558 stays open.
