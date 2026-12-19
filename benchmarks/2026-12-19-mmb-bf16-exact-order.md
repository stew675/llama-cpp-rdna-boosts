# r568 — correctness audit A6: exact-order BF16 dense MMB (GSU1 + GSU3), bit-identical to the pinned rocBLAS chain

**Date** 2026-12-19.  **Boxes** gfx1201 (2× Radeon AI PRO R9700 `HIP_VISIBLE_DEVICES=0,2`, Ryzen 9 9950X3D,
ROCm 10.2.0), plus the gfx1100 (`fingon`) and gfx1151 (`halo`) remote boxes for the A8/GREEDY regression arm.
**Delivery tree** `799eb649e0413948021df022f75650e5aa17e15d`, derived tip `a8b632f9f` (local working chain tip
`47d560b6e`), `release.json` regenerated locally as `v20-c4b6890f8-r568` (block `0006` amended; no block added,
renumbered or moved; 20 official + 1 temporary = 21 default patches).  **Status:** source final and all gates
below run; delivery commit/tag/push, fork refresh, container worker verification and issue #558 comment are
held for the maintainer's sign-off.

## 1. What A6 was and the baseline

Item **A6** of `archive/work/correctness-audit-2026-12-15/AUDIT.md` / `AUDIT-r542.md`: on RDNA4 with
`ROCBLAS_USE_HIPBLASLT=0`, `GGML_CUDA_MMB_BF16_DENSE` (default on while the user pins hipBLASLt off) routed the
qwen4exp BF16 dense GEMMs to MMB's BF16/WMMA tile and tiny-M warp kernel, whose summation order differs from the
pinned rocBLAS/TensileLite chain.  Pinned reaching point: Flash-Next `GSQ-RCO-IQ3_S`, `--device 0,2 --sm tensor
--ctx 8192 --chunks 3 --ub 4096 --extra "-ncmoe 47 -lme 47 --load-mode dio" --pin "ROCBLAS_USE_HIPBLASLT=0"`,
corpus wikitext, `MOE_HOST_POOL_RAM_PCT=0 LLAMA_KV_REGION_POOL=0 GGML_CUDA_SLAB_HEADROOM_MIB=1536
GGML_CUDA_ALLREDUCE=ce`.  Base recorded with `GGML_CUDA_MMB_BF16_DENSE=0` (pinned stock): PPL 2.7322, sha256
`9c06af094c01906cfa7ee85db8c6f0cfb1571c6b5cf61061051f181bb640342b`
(`~/a6-probe/bases/r336-pinned-stock.kld`).

| arm (all pinned `ROCBLAS_USE_HIPBLASLT=0`) | mean KLD vs pinned stock | same-top-p | verdict |
|---|---:|---:|---|
| r567 default (old BF16 WMMA/tiny) | 0.011824 | 96.638 % | FAIL |
| `TINY_BF16_XH=0` | 0.012474 | 96.760 % | FAIL |
| `TINY_M_BF16=0` | 0.012710 | 96.817 % | FAIL |
| `PRODUCER_BF16=0` | 0.011824 | 96.638 % | bit-identical to default |

Any subset of the BF16 dense GEMMs left on a divergent order still reads ~0.012 KLD (skip router 0.012119;
skip small-M `1,4,24` 0.012282; skip hc mixer `320:10240,10240:320` 0.012647; skip all 0.012978), so every BF16
dense GEMM must match the pinned chain.  Greedy text (`prompts/code-python.txt`, seed 42, temp 0, n=24,
`-c 2048`) was identical on all arms (`638 chars sha=9bd5ee1fc23e`): the KLD gate is the oracle.  r567 census
(`GGML_CUDA_MMB_LOG=1`): `0` BF16 dense launches with hipBLASLt on, `80` (log cap) pinned, `0` pinned +
`BF16_DENSE=0`.

## 2. The pinned chain's arithmetic and selection boundaries

With `ROCBLAS_USE_HIPBLASLT=0`, rocBLAS/TensileLite selects two kernels:

* **GSU1** `Cijk_Alik_Bljk_BSS_BH_MT64x32x8_SE_AMAS2_..._GSU1` for the general shapes: FP32 FMA on widened BF16
  operands, one accumulator per output, `depthU=8`, `staggerU=32`, `staggerStrideShift=4`, `WGM=8`.  Per 64-row
  M tile `t`: `nb = K/8`, `P = largest pow2 <= nb`, `offset_blocks = (t & (P/16-1))*16`, blocks visited
  `(kb + offset_blocks) % nb`, sequential `fmaf` `j=0..7` inside each 8-K block.
* **GSU3** `Cijk_..._MT128x32x16_SE_AMAS0_..._GSU3` + `Cijk_S_PostGSU3` for the small-M shapes: K blocks of 16 are
  dealt to 3 partial accumulators by `block_index % 3`, each partial accumulates its blocks in increasing block
  order with sequential `fmaf` inside each 16-K block, and PostGSU3 reduces `(p0 + p1) + p2`.

The selection boundary was measured in-process against rocBLAS on `K=64..10240`, `M=1..140`, `N=33..4096`
(`~/a6-probe/gsusel`, raw `sel2560.txt`, `m_sweep_*.txt`):

* **K boundary for small M**: `M<=64` and `K<768` (64..704 tested) matches GSU1 bit for bit; `K>=768` matches
  GSU3.  The boundary is `K=512 -> GSU1`, `K=768 -> GSU3`.
* **M boundary**: `M>=65` takes GSU1 for every `N>64` and every `K` (64..10240 tested, including 128/129/192/
  255/256/257/320/384/511/512/513/640/1024/2048/2560/4096/10240).
* **M=64 special window**: `M=64` with `N=64..127` takes **GSU1** (checked at K=768/2560/10240); `N<64` and
  `N>=128` take GSU3.  `M<64` takes GSU3 at every `N` tested.
* `N<=64` matches neither dedicated kernel (a different pinned kernel) and is declined to stock rocBLAS.

So the admission is: decline `T<=64`; `M>64`, or `M==64 && T<128`, or `K<768` -> GSU1; otherwise (M<=64,
K>=768, T>64) -> GSU3.  This fixed a real boundary bug in the earlier candidate: with only `M<=64 -> GSU3` the
`M=64, T=65..127` shapes would have taken the wrong order.

## 3. The exact-order kernels (block `0006`, `ggml/src/ggml-cuda/mmb.cu`)

No block added/renumbered/moved; `mmb.cuh` is unchanged.  `ggml/src/ggml-cuda/mmb.cu` gains:

* **`mmb_bf16_exact_kernel<TM,TN,BK,BLOCK>`** — the exact-order GSU1 FP32-FMA kernel, BM=64 fixed (one StaggerU
  M tile), flat cyclic panel loop from `start_panel = start_k/BK` (so the K order is the pinned order exactly),
  BF16 panels in LDS, per-thread widen (`u<<16`, `u&0xFFFF0000`) and sequential `fmaf`.  Two thread tilings share
  the arithmetic: **64×128 tile, 128 threads, TM=8/TN=8** (64 accumulators, 203 VGPR, no spills, two blocks/SM)
  for enough workgroups, and the **64×64 tile, 256 threads, TM=4/TN=4** (16 accumulators, 100 VGPR) when the
  large tile's grid is below `3*nsm` workgroups (RDNA4 `nsm=32` WGPs -> 96 blocks; keeps short-token/small-M
  launches full).  Selection is shape-only and deterministic; both tilings were verified bit-identical.
* **`mmb_bf16_exact_gsu3_kernel<BM,BN,BK>`** — the exact-order GSU3 + PostGSU3 kernel (BM 16/32/64 by M, BN=32,
  BK=64) from the previous checkpoint, unchanged arithmetic.
* **Admission** is the measured boundary above; `T<=64` declines to stock rocBLAS.  `GGML_CUDA_MMB_BF16_DENSE=0`
  remains the stock rocBLAS fallback; hipBLASLt-on still takes 0 BF16 MMB launches.
* **`GGML_CUDA_MMB_BF16_LEGACY=1`** restores the pre-r568 divergent BF16 WMMA/tiny-M family (diagnostic A/B
  only; the old `TINY_M_BF16`, `TINY_BF16_XH`, `SMALL_TILE`, `PRODUCER_BF16` switches still govern that arm).
  It reproduces the baseline table above exactly.
* The two experimental near-exact arms from the checkpoint (`GGML_CUDA_MMB_BF16_WMMA`, `GGML_CUDA_MMB_BF16_DOT2`)
  and their kernels were **removed** from the delivery; their evidence lives in the checkpoint and in
  `archive/work/correctness-audit-2026-12-15/A6-exact-opt-wip.patch`.

## 4. Track 1 — "fix correctness of the fast lossy path": stopped early, with the ceiling measured

A BF16 WMMA instruction computes a 16×16×16 dot product in the hardware's own accumulation tree.  BF16×BF16
products are exact in FP32, but the rounding of the 16-term sum + accumulator is not the sequential `fmaf`
order the pinned chain uses; any non-bit-identical order measured on this model reads ~0.013 KLD:

| near-exact arm (now removed) | mean KLD vs pinned stock | same-top-p | prefill (prose 5246) |
|---|---:|---:|---:|
| rotated WMMA (BM64/BN128, pinned StaggerU rotation) | 0.013540 | 96.565 % | 2881 t/s |
| `v_dot2_f32_bf16` pair-dot on consecutive K pairs | 0.012987 | 96.597 % | — |
| old WMMA/legacy default | 0.011824 | 96.638 % | 3110 t/s |
| exact GSU1+GSU3 (this work) | **0.000000** | **99.992 %** | **2537 t/s** |

An error-corrected exact scheme would have to reproduce the sequential rounding of every partial sum.  The
only bit-exact use of WMMA is to place one product per 16-wide K dot (15 of 16 lanes zero) — a 16× waste of
WMMA throughput — or to recompute every sequential partial with scalar FMA, which is the exact kernel itself.
The measured ceiling shows the 16× waste cannot compete: the old WMMA arm is only **1.23×** faster end-to-end
than the exact kernel (3109.6 / 2537.4), so 1/16 of WMMA throughput is **~0.077×** the exact scalar FMA path
(≈13× slower).  No cheaper exact/error-corrected WMMA scheme exists, so the track was closed here rather than
churning on more ~0.013 variants; the old divergent arm is retained only as `GGML_CUDA_MMB_BF16_LEGACY=1` for
A/B evidence.

## 5. Track 2 — exact FMA optimisations (bit-identical throughout)

All kernel candidates below were verified `diff=0` against pinned rocBLAS in the standalone probe
(`~/a6-probe/optprobe*.cpp`, `optprobe6`, full 28-shape sweep in `~/a6-probe/shape-bench.txt`; shapes
`M=320/10240/2560/512/128 × K=10240/256/320/2560 × N=2048/2626/4096/5252`).  Measured FP32 FMA peak on one
R9700 with a proper vector microbenchmark (`~/a6-probe/vfmapeek.cpp`, 32..128 accumulators): **~12.9 TMAC/s**
(23-25 TFLOPS); the earlier 11.6 figure was a scalarised 64-acc loop.

Variants measured (representative `M=2560 K=2560 N=4096`; `M=10240 K=2560 N=2048` in parentheses):

| layout / change | VGPR | no spills | relative time | verdict |
|---|---:|---|---:|---|
| baseline 64×64 TM4×TN4 256 thr BK32 (old exact) | 100 | yes | 1.000 (1.000) | reference |
| **64×128 TM8×TN8 128 thr BK32 (new default large)** | 203 | yes | **0.84 (0.75)** | **selected** |
| TM4×TN8 256 thr / TM8×TN4 (32 accum) | 141 | yes | 0.94 (0.97) | slower |
| `uint2` 4-K loads | 207/256 | some spill / no gain | 0.95 (0.92) | slower |
| FP32 LDS panels (removes all widen ALU) | 169 | yes | 1.08 (1.11) | slower (2× LDS load instr) |
| hybrid W-only or X-only FP32 LDS | 169-207 | yes | 1.04-1.16 | slower |
| double-buffered panels / explicit prefetch | 241 | yes | 1.22 | slower (panel load is ~3 % of time) |
| BK16 / BK64 | 100-169 | yes | 1.01 / 1.10 | BK32 kept |
| super-accumulator tiles (TM8/TN8 variants) | 256 | spills | 1.5-2.4× | rejected |
| `__launch_bounds__(...,3/4)` | — | — | ~same / slightly worse | MINB=2 kept |

ISA inspection (`--save-temps`, `.amdhsa_next_free_vgpr`): the 8×8 kernel's inner loop is 512 FMA + 128 widen
ALU instructions per 8-K block (16 values/K against 64 FMAs/K); the compiler emits VOPD pairs
(`v_dual_fmac_f32 :: v_dual_fmac_f32` majority, remainder `:: v_dual_lshlrev/and_b32`).  The 1:4 ALU/FMA ratio
caps a perfectly packed loop at ~80 % of the FMA peak; the kernel reaches **63-70 %** of the measured 12.9 TMAC/s
peak on the large shapes (was ~50-55 %), and the panel-load + two-barrier overhead is only ~3-7 % (measured by a
compute-only/load-only diagnostic).  The best standalone large shape is `8.63 -> 8.72 TMAC/s` on
`M=10240 K=2560 N=4096` (107.4 GMAC / 12.31 ms = **~70 %** of peak) versus the old 6.44 TMAC/s (~50 %).

Representative standalone pinned-rocBLAS comparison (best of 8 interleaved, from `~/a6-probe/shape-bench.txt`;
`v0` = old 4×4, `v1` = new 8×8, all `diff=0`):

| shape | rocBLAS ms | old exact ms | new exact ms | new / rocBLAS speed-up |
|---|---:|---:|---:|---:|
| M=10240 K=2560 N=4096 | 21.45 | 16.66 | **12.31** | 1.74× |
| M=10240 K=2560 N=2048 | 10.59 | 8.37 | **6.26** | 1.69× |
| M=320 K=10240 N=4096 | 2.66 | 1.99 | **1.70** | 1.57× |
| M=320 K=10240 N=2626 | 1.71 | 1.43 | **1.35** | 1.27× |
| M=10240 K=320 N=4096 | 2.71 | 2.17 | **1.55** | 1.75× |
| M=10240 K=256 N=2048 | 1.07 | 0.86 | **0.61** | 1.73× |
| M=512 K=2560 N=4096 | 1.06 | 0.79 | **0.67** | 1.58× |
| M=128 K=2560 N=2048 (small-grid 4×4 selected) | 0.147 | **0.129** | 0.129 | 1.14× |

The entire 28-shape sweep (4 tilings plus rocBLAS) reads `diff=0`; the new 8×8 tile wins every shape except
the small-grid `M=128` / `M=320 K=10240 T=2048` cases where the `3*nsm` threshold keeps the 4×4 tile.

## 6. Exactness, switch and oracle gates (final tree)

All pinned point options are those of §1 unless stated.

| gate / arm | result |
|---|---|
| pinned default vs pinned stock base `r336-pinned-stock.kld` | **0.000000 / 99.992 % PASS** (limit 0.005 / 98.0 %) |
| candidate `.kld` vs base file (`~/a6-probe/bases/new-exact-final.kld`) | **byte-identical**, sha256 `9c06af09...` == base; stock-vs-stock control `a6-self-pinned-stock.kld` also `9c06af09...` |
| hipBLASLt-on default vs r567 hipBLASLt-on base | **0.000000 / 100.000 % PASS** |
| `GGML_CUDA_MMB_BF16_LEGACY=1` vs pinned stock | 0.011824 / 96.638 % **FAIL** (old arm reproduced) |
| `LEGACY=1 TINY_M_BF16=0` | 0.012710 / 96.817 % FAIL (switch still live) |
| `LEGACY=1 TINY_BF16_XH=0` | 0.012474 / 96.760 % FAIL (switch still live) |
| census `GGML_CUDA_MMB_LOG=1` (prose, pinned point) | hipBLASLt-on **0** exact / pinned default **160** exact lines (`80 order=gsu1`, `80 order=gsu3` across the two devices) / pinned `BF16_DENSE=0` **0** / pinned `LEGACY=1` **0** exact + 80 old `MMB_DENSE` |
| greedy `code-python.txt` seed 42 temp 0 n=24 `-c 2048` | all four arms (hipBLASLt-on, pinned exact, pinned stock, pinned legacy) **638 chars sha=9bd5ee1fc23e** |
| `test-logits-width-probe` pinned `P=4096 ub=2048`, Flash-Next | **PASS worst maxdiff 0** on flat (P=4096) and boundary (P=4348), row0/row1 hashes **identical to pinned stock** (`b6c61e2d...`, `703f41ce...`) |
| `test-backend-ops -o MUL_MAT -b ROCm0` pinned | **3070/3071**, only known `f16 n=2105344` case |
| canonical `gate-prefill-logits.sh` (27B Q8_0 default point) | **0.000017 / 99.922 % PASS** |
| gfx1100 `fingon` A8 Q5_0 point (synced source + rebuild) | **-0.000005 / 100.000 % PASS**; greedy 256 `922 chars sha=29c25dbc361b` == previous |
| gfx1151 `halo` A8 Q5_0 point (synced source + rebuild) | **-0.000005 / 100.000 % PASS**; greedy 256 `1026 chars sha=4166b4906a48` == previous |
| whole-set `all` build / `validate-set.sh` | **rc 0** / **PASS** (strict 21/21, tree `799eb649...`) |
| `check-rung-file-sets.py --old v20-c4b6890f8-r567` | 0 unexplained / 1 new (`GGML_CUDA_MMB_BF16_LEGACY`), closure **0** |
| `check-block-syntax.py --ratchet 66` | **66 == ratchet** (0 new) |
| `check-shlib-symbols.sh` / `check-gen-docs.sh` | **16/16** / **OK** (`llama-gen-docs`, `47d560b6e`) |
| GPU journal | final gate windows clean; the only journal fault in the session was the standalone `gsusel` sweep probe at 05:07 (its sweep-mode buffer was sized for M<=64 while walking M=1..140; fixed and rerun; not a delivery binary) |

**The 99.992 % reading is an artifact, not a divergence.**  The candidate `.kld` is byte-identical to the
uint16 base file, and a stock-vs-stock recording (`a6-self-pinned-stock.kld`, and the earlier `exact-test.kld`)
also hashes `9c06af09...`.  `llama-perplexity` compares the current run's f32 logits against the quantized
uint16 logprobs stored in the base file; a top-token tie in the uint16 encoding makes 0.008 % of positions read
as a different top token even for identical logits.  Mean KLD is 0.000000, and the file comparison is exact.

## 7. End-to-end performance (`--lazy-mode off`, interleaved, never parallel)

Pinned point, Flash-Next `GSQ-RCO-IQ3_S`, prose prompt `prompts/prose-rdna-boosts.txt` (5246 tokens), `-c 8192
-b 6144 -ub 6144 --lazy-mode off`, `-n 0`, 2 rounds, order `stock, exact, legacy, legacy, exact, stock` each round:

| arm | prompt t/s (four runs) | mean | vs stock | vs old exact (r567 checkpoint 2467.1) |
|---|---|---:|---:|---:|
| stock (`BF16_DENSE=0`) | 2133.4 / 2149.5 / 2150.8 / 2146.7 | 2145.1 | — | — |
| **exact GSU1+GSU3 (new default)** | 2532.6 / 2542.0 / 2533.5 / 2541.4 | **2537.4** | **+18.3 %** | **+2.8 %** |
| old WMMA/legacy (`LEGACY=1`, divergent) | 3103.1 / 3111.1 / 3110.3 / 3113.8 | 3109.6 | +45.0 % | — |

The exact default recovers **+18.3 %** of stock pinned prefill (the pre-Track-2 exact kernel was +15.3 % in the
checkpoint; the standalone large-tile gains are partly diluted by the model's shape mix and by the fixed cost of
the other kernels).  It remains **-18.4 %** below the divergent WMMA arm, which is the price of bit-exactness on
a scalar FP32 FMA roofline (WMMA is faster than the FP32 FMA roofline; Track 1 shows no feasible exact WMMA
path).  The ceiling is reported honestly rather than choosing a default-off fallback.

## 8. Reproduce / raw logs

* Pinned KLD: `./scripts/gate-prefill-logits.sh --model
  /llm/models/Qwen3.8/Flash-Next/GSQ-RCO-IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --base
  ~/a6-probe/bases/r336-pinned-stock.kld --device 0,2 --sm tensor --ctx 8192 --chunks 3 --ub 4096 --extra
  "-ncmoe 47 -lme 47 --load-mode dio" --pin "ROCBLAS_USE_HIPBLASLT=0"` with the §1 env vars.
* Raw logs: `~/a6-probe/logs/gate-pinned-new.log`, `gate-hipblaslt-new.log`, `gate-legacy*.log`,
  `gate-canonical-new.log`, `census-*.log`, `greedy-new-*.log`, `width-new-{exact,stock}.log`,
  `backend-ops-mulmat-pinned.log`, `remote-a8-{fingon,halo}.log`; standalone probes `~/a6-probe/optprobe*.cpp`,
  `gsusel.cpp`, `vfmapeek.cpp`, sweep `~/a6-probe/shape-bench.txt`.
* r567 container verify at 03:52 remains **FAILED 3/6 present** (r567 tags missing, worker inspection/retry
  needed); not re-run here because the release pipeline is held for sign-off.

## 9. r568 follow-up: load-time hint for the legacy arm (block `0000`, no arithmetic change)

The maintainer's A6 decision keeps exact-order GSU1+GSU3 as the default and `GGML_CUDA_MMB_BF16_LEGACY=1` as the
documented faster-but-divergent A/B arm.  A load-time `warn:` hint on **stderr** (the arg-notice channel, so
`llama-cli`'s default `LOG_LEVEL_ERROR` verbosity shows it too) fires when the pinned exact default is active on
RDNA4 with >= 8 MiB of eligible BF16 dense MMB weights on a non-host device buffer (2-D BF16, `view_src ==
nullptr`, `K % 64 == 0`, `M >= 8`, `token_embd` skipped; Meta tensor-split devices unwrapped, `(gfxNNNN)` parsed
from the backend device description `>= gfx1200`).  It prints the tensor count/MiB (full 2-device Flash-Next
pinned load: **340 tensors / 1449.4 MiB**; `-ngl 1`: 2 / 12.5 MiB), the exact default, `GGML_CUDA_MMB_BF16_LEGACY=1`,
the measured benefit (~3110 vs ~2537 t/s: +23 % over exact, +45 % over pinned stock) and the cost (~0.0118 KLD /
~96.6 % same-top-p vs pinned stock, over 0.005 / 98.0 %).

| hint test (final tree `22c63e23e9cc4595624eac1f8581c36ef3354720`, derived tip `2601c33a0`) | result |
|---|---|
| `llama-cli` default verbosity, Flash-Next pinned point | **1 line** (no `-lv` needed) |
| `llama-perplexity` default, Flash-Next pinned point | **1 line** in the log |
| `llama-server` default, Flash-Next pinned point | **1 line** in the log |
| 2-device `-sm tensor` Meta device (pinned) | **1 line** (Meta children unwrapped) |
| `-ngl 0` (eligible weights on CPU) | **0** |
| hipBLASLt unset / `ROCBLAS_USE_HIPBLASLT=1` | **0 / 0** |
| `GGML_CUDA_MMB_BF16_DENSE=0` | **0** |
| `GGML_CUDA_MMB_BF16_LEGACY=0` / `=1` | **0 / 0** |
| `GGML_CUDA_MMB=0` / `GGML_CUDA_MMB_BF16W=0` | **0 / 0** |
| non-BF16-dense model (Qwen3.5-4B Q8_0) | **0** |
| gfx1100 `fingon` / gfx1151 `halo` (synced + rebuilt) | **0 / 0** |
| pinned KLD vs `r336-pinned-stock.kld` (final tree) | **0.000000 / 99.992 % PASS** |
| canonical `gate-prefill-logits.sh` (final tree) | **0.000017 / 99.922 % PASS** |
| greedy pinned local `code-python.txt` n=24 | **638 chars sha=9bd5ee1fc23e** (hint present in log, extraction clean) |
| remotes gfx1100/gfx1151 A8 Q5_0 + greedy | **-0.000005 / 100.000 % PASS** both; `922 29c25dbc361b` / `1026 4166b4906a48` unchanged |
| whole-set `all` build / `validate-set.sh` | **rc 0** / **PASS** (strict 21/21, tree `22c63e23...`) |
| rung reconciliation (old r567) | 0 unexplained / 4 new env reads (3 in block `0000`, `BF16_LEGACY` in block `0006`) |
| closure / block syntax / shlib / gen-docs | **0** / **66 == ratchet** / **16/16** / **OK** |
| GPU journal for the final windows | clean (the only journal fault is the previous session's 05:07 `gsusel` probe) |

Record: `RESOLUTION-A6.md`, `WORKLOG.md` 261219.004/261219.005, `INVARIANTS.md` r568, `GREEDY-PURITY.md` §44
addendum / §124, `DIAGNOSTIC.md` §10.2, `ENVIRONMENT.md` §10.2, `MANIFESTS.md` gate 06, `patches/README.md`
261219.004/261219.005.
