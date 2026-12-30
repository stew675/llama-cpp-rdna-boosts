# Gemma4 26B-A4B QAT — RDNA4 ROCm vs Vulkan parity (2026-12-30)

Model: `/llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`
(25.23 B params, **all weights Q4_0**, 30 layers: 25 SWA head 256 / GQA 2 + 5 global
head 512 / GQA 8, 128 experts / 8 used). Single R9700 / gfx1201, ROCm 10.2.
Baseline comparison: stock upstream Vulkan build `96585a55b` (`~/vanilla/llama.cpp/build-vulkan`).

The investigation lives on `llama-cpp-rdna-boosts` branch `gemma4-26b-perf-investigation`;
the experimental function changes live on `~/llama.cpp` branch `gemma4-perf-exp`
(commit `914251a19`; patch snapshot `gemma4-26b-perf.patch` in this directory, sha256
`5951ad75f960a9722aaff9d774b661d6cd544d1a323602ab433cb15e1992a5cd`).
**Nothing in this directory is in `patches/` yet**; no block was created and no `TODO`
handle was taken (both need maintainer sign-off). Full release gates are still owed.

**Status (2026-12-30): promotion CANCELLED pending maintainer review — exact numeric fix candidate ready.**
The original prototype is NOT exact (see Session 4); the current exact candidate is `gemma4-exact-candidate`
(`bc5712624`, snapshot `exact-decode-r695.patch`). The remaining structural head-512 long-KV prefill work is
a separate parked campaign: [`../fa-longkv-prefill/`](../fa-longkv-prefill/README.md).

## Baseline finding

The delivery was **already faster than upstream ROCm at the same base**, so this was not
a regression against the fork's own base:

| arm (1 GPU, `-fa 1 -ctk q8_0 -ctv q8_0 -ub 2048`, `-p 8192 -n 1024 -r 2`) | upstream ROCm `96585a55b` | delivery `c1bc3f069` | upstream Vulkan |
|---|---:|---:|---:|
| pp8192 @ d0 | 4381.6 | 4332.1 | 5634.1 |
| pp8192 @ d16384 | 2150.0 | 2419.3 | 4126.2 |
| pp8192 @ d65536 | 783.1 | 1068.5 | 2312.1 |
| tg1024 @ d0 | 110.7 | 138.8 | 170.1 |
| tg1024 @ d65536 | 92.0 | 110.9 | 124.8 |

The catastrophic part was therefore a **delivery/ROCm FA-kernel inefficiency** plus an
under-tuned Q4_0 decode path, not a single "we broke upstream ROCm" bug.

## 1. Prefill depth: head-512 WMMA kernel was spilling

`--print` trace (`GGML_CUDA_FA_STAGE_PROBE=1`) shows the 5 global layers use the RDNA4
WMMA path with `DKQ=DV=512`, GQA 8, `ncols1=4, ncols2=8` (32 output columns), which is
the only AMD head-512 row that matters (AMD forces `32/ncols2` columns for `DKQ > 256`).

The shipped RDNA4 row was:

```
GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 32, 128, 2, 32, 128, 128, 64, 1, true)
```

`Q_in_reg = true` exhausted the 256-VGPR budget on gfx1201:

| kernel (f16-f16, head 512, ncols 4x8) | VGPR | spills | private |
|---|---:|---:|---:|
| old `Q_in_reg=true`, 128 thr, `nbatch_fa=32` | 256 | **482** | 1024 B |
| new `Q_in_reg=false`, 256 thr, `nbatch_fa=64`, K2=96/V2=64 | 256 | **41** | 176 B |

(q8_0-q8_0 was 942 spills / 1296 B private before, 73 spills / 304 B after.)

`test-backend-ops perf` on the exact head-512 / GQA-8 / f16 shape
(`hsk=hsv=512, nh=8, nr23=[8,1], kv=16384, nb=4096`):
**20.87 -> 41.59 TFLOPS** (Vulkan 42.95). The new row is:

```c
if (is_rdna4 && DKQ == 512 && DV == 512 && ncols == 32) {
    return fattn_mma_config(256, 1, 64, 96, 64, 64, 1, false);
}
```

Full user bench after this fix (default derived mask, `-p 512,8192 -n 1024 -d 0,4096,16384,65536`):

| test | before | after fix | Vulkan |
|---|---:|---:|---:|
| pp512 | 4989 | 4992 | 5260 |
| pp8192 | 4332 | 4947 | 5634 |
| pp512 @ d4096 | 3831 | 4281 | 4522 |
| pp8192 @ d4096 | 3612 | 4477 | 5017 |
| pp512 @ d16384 | 2559 | 3532 | 3738 |
| pp8192 @ d16384 | 2419 | 3629 | 4126 |
| pp512 @ d65536 | 1077 | 1942 | 2190 |
| pp8192 @ d65536 | 1069 | 1919 | 2312 |

With `LLAMA_KQ_MASK_DERIVED=0` (packed mask) the same fix reads pp8192 d0 **5807**,
d16384 **3921**, d65536 **2012** — the derived-mask path is ~10-17 % slower at shallow
depths because it cannot use `cp_async` for the mask tile. It is still the memory-saving
default (`issue #238`), so it was not flipped here; improving/overriding it is a follow-up.

## 2. Decode: Q4_0 (QAT) paths were under-tuned

This model is unusual in being **all Q4_0**; most delivery filters were tuned on
Q4_K/Q8_0/IQ. `test-backend-ops perf` isolated two gaps:

- Dense Q4_0 MUL_MAT (`m=4096,n=1,k=14336`): ROCm 41.78 us vs Vulkan 35.58 us.
  `mmvq_rdna_nwarps` forced `nwarps=1` for the whole RDNA4 band; changing Q4_0 to
  `nwarps=8` (band-uniform for widths 1..8) gives **30.70 us**, faster than Vulkan.
- MoE Q4_0 MUL_MAT_ID (`n_mats=128,n_used=8,m=768,n=1,k=2048`): ROCm 11.58 us vs
  Vulkan 5.87 us. Added a Q4_0 MOE VDR=4 vec-dot and enabled the existing
  `rows_abreast` path on RDNA4 (it avoids the per-item integer divide and dynamic
  `tmp[i]` indexing that the item loop uses): op **8.55 us** (rpb=2). Still ~45 %
  behind Vulkan, so more kernel work is needed.

Combined decode result with these experimental changes:
`tg1024 @ d0` **138.8 -> 148.4 t/s** (Vulkan 170.1, still ~13 % behind);
`tg1024 @ d65536` **110.9 -> 115.3 t/s** (Vulkan 124.8, ~8 % behind).

## Next work (to reach the <=2 % / ahead-of-Vulkan target)

1. **MoE Q4_0 MUL_MAT_ID** still has a ~1.45x gap to Vulkan (`5.87` vs `8.55 us`).
   Likely needs a workgroup/subgroup layout with shared activation loads and the
   `mul_mat_vec_q_moe` one-warp-per-token block shape revisited (Vulkan's
   `mul_mat_vec_moe.comp` uses multiple subgroups / `ROWS` per workgroup).
2. **Dense short-K Q4_0 decode** (`K=2816`, blocks=88): `nwarps=8` wastes 31 % of the
   128 groups on the last iteration; per-K nwarps/rows shaping and a row-loop grid for
   the 262144-row lm_head are the obvious next probes.
3. **Derived kq mask** overhead for prefill (~10-17 % shallow, shrinking with depth):
   either optimize the derived mask tile path or gate packed-mask preference for
   Gemma4/no-shared-KV when VRAM permits.
4. **Head-512 depth prefill** still trails Vulkan by ~13 % at d65536 with packed mask;
   the Q-in-LDS row closes most of the compute gap at d16384, and the residual is the
   long-KV re-read / memory side. Do not flatten the kernel without op-level A/B.

## Validation state (owed before this can become a delivery patch)

- Targeted `test-backend-ops test -o FLASH_ATTN_EXT -p 'hsk=512.*derived=1'` PASS on the
  Q-in-LDS f16 instance (before the full object rebuild; full set build still owed).
- The Q4_0 decode changes have op perf + end-to-end bench only; a full
  `test-backend-ops` Q4_0 MUL_MAT / MUL_MAT_ID correctness sweep, `test-logits-width-probe`
  (Q4_0 band uniformity), and the whole-set build / `validate-set.sh` are still owed.
- No TODO item was filed (maintainer approval needed); no delivery block was touched.

## Session 2 continuation (2026-12-29)

Changes added on `~/llama.cpp` branch `gemma4-perf-exp` (amended experimental commit; snapshot
regenerated in this directory):

1. **MoE Q4_0 (`mmvq-moe.cu`)** — VDR=4 retained, **rows-abreast shared-kbx path for Q4_0 now
   applies for every block count** (not only `blocks_per_row % n_groups == 0`), and the activation
   q8_1 block is loaded once per K block and reused across the row block. Added a lean Q4_0
   no-fusion F32 resident-table kernel (`mul_mat_vec_q_moe_q4_0_lean`) and an experimental
   `GGML_CUDA_MOE_Q4_0_RPB=2|4|8` launch override. Fixed a real correctness bug in the first
   cut: `u[]` must be loaded in the vec-dot's interleaved `(2*i, 2*i+1)` order, not sequentially.
   `MUL_MAT_ID` Q4_0 correctness **146/146** PASS; width probe PASS (maxdiff 0).
2. **Dense Q4_0 (`mmvq-rdna.cuh`, `mmvq-rdna-params.cuh`, `mmvq.cu`)** — RDNA4 Q4_0 dense
   nwarps is **6 for short K (`long_k=false`, K < 4096), 8 for long K** (shape/tensor-scoped,
   width-uniform over W=1..8), plus a Q4_0 short-K rows-per-block=4 launch when M is a multiple of
   4 and >= 4*512 rows. `MUL_MAT` Q4_0 correctness **131/131** PASS;
   `test-logits-width-probe` on the Gemma4 Q4_0 model **PASS worst maxdiff 0** (flat and boundary
   arms, f16 KV).
3. **No prefill kernel change in this session.** The mask-head512 findings below are measured,
   not patched.

### New op-level results (`test-backend-ops perf`, `m=..., n=1`, ROCm gfx1201 / ROCm 10.2)

| op / shape | ROCm before | ROCm now | Vulkan |
|---|---:|---:|---:|
| `MUL_MAT_ID q4_0` m=768,k=2048,n_mats=128,n_used=8 | 8.50 us | 7.44 us (rpb4; rpb2 8.17) | 5.86 us |
| `MUL_MAT q4_0` m=262144,k=2816 (lm_head) | 753.7 us | **665.8 us** | 666.6 us |
| `MUL_MAT q4_0` m=8192,k=2816 | 22.6 us | **12.35 us** | 12.49 us |
| `MUL_MAT q4_0` m=4096,k=2816 | 11.86 us | 7.83 us | 6.80 us |
| `MUL_MAT q4_0` m=2816,k=2816 | 9.28 us | 5.86 us | 5.07 us |
| `MUL_MAT q4_0` m=2112,k=2816 | 7.74 us | 5.00 us | 4.25 us |
| `MUL_MAT_ID q4_0` m=1408,k=2816 (gate_up) | -- | 15.96 us | 13.68 us |
| `MUL_MAT_ID q4_0` m=2816,k=704 (down) | -- | **9.31 us** | 16.55 us |

Exact-shape `MUL_MAT_ID` (gate_up/down) and dense `MUL_MAT` cases were added temporarily to
both `test-backend-ops` trees for the probes and reverted; the binary was rebuilt after reverting.
Long-K Q4_0 (`m=4096,k=14336`) still takes the `long_k` nwarps=8 path (handover's 30.7 us number
was not re-measured after the short-K split; nwarps=2 gave 99 us, so the long-K band is essential).

### End-to-end user command (default derived mask, `-r 1`, 1x R9700)

| test | ROCm now | Vulkan | delta |
|---|---:|---:|---:|
| pp512 | 5072.7 | 5306.1 | -4.4 % |
| pp8192 | 4948.4 | 5559.0 | -11.0 % |
| tg1024 @ d0 | **151.56** | 170.22 | -11.0 % |
| pp512 @ d4096 | 4088.0 | 4395.9 | -7.0 % |
| pp8192 @ d4096 | 4515.6 | 5096.7 | -11.4 % |
| tg1024 @ d4096 | 141.94 | 160.41 | -11.5 % |
| pp512 @ d16384 | 3337.6 | 3630.9 | -8.1 % |
| pp8192 @ d16384 | 3622.2 | 4124.1 | -12.2 % |
| tg1024 @ d16384 | 136.49 | 151.12 | -9.7 % |
| pp512 @ d65536 | 1893.9 | 2168.2 | -12.6 % |
| pp8192 @ d65536 | 1915.7 | 2292.8 | -16.4 % |
| tg1024 @ d65536 | 118.40 | 124.85 | -5.2 % |

With `LLAMA_KQ_MASK_DERIVED=0` (packed mask), prefill (measured before the dense-decode edits;
prefill kernels unchanged) reads pp8192 **5534 / 4097 / 2046** at d0 / d16384 / d65536 vs Vulkan
**5559 / 4124 / 2293** — i.e. **-0.5 % / -0.7 % at shallow/mid depth**, but still -10.8 % at
d65536. So the derived-mask overhead is the pp8192 shallow-depth gap; the deep residual is NOT
the mask.

### Perf trace of one ROCm decode token (`llama-cli`, short prompt, 30 MoE layers)

Kernel durations sum to ~5.9 ms of a ~6.6 ms llama-bench token (577 kernels/token; ~0.7 ms
dispatch gap); active weight bytes/token ~2.09 GiB (dense 1.29 GiB incl. tied lm_head 396 MiB,
MoE gate_up 536 MiB, MoE down 268 MiB) => ~355 GB/s kernel-time average.

- Dense `mul_mat_vec_q_ksplit` 121 calls: **2656 us** (lm_head ~666 us, other dense ~1990 us).
- MoE gate_up `lean<2>` 30 calls: **1058 us** (~507 GB/s on 536 MiB).
- MoE down fused `mul_mat_vec_q_moe<Q4_0,2,true>` 30 calls: **699 us** (~383 GB/s on 268 MiB);
  `GGML_CUDA_MWR_FOLD=0` was flat (151.0 vs 151.6 t/s), so the down gap is not the fold itself.
- topk/norms/rope/attention make up the rest.

## Next work (urgent, in priority order)

1. **Prefill derived mask**: hoist `tok_lo`/`tok_hi` out of the per-KV-tile loop in the MMA
   mask loader (shared-memory or register preload per CTA), and ideally skip the mask-add loop
   for fully-visible causal tiles. Packed mask already proves the target (-0.5 % at pp8192 d0);
   if the derived path cannot be made within 2 %, consider a narrowly gated packed-mask
   preference for Gemma4/no-shared-KV while preserving the issue #238 memory policy. Ask the
   maintainer before changing a default/memory policy.
2. **Head-512 long-KV prefill (pp512 @ d16384/d65536, pp8192 @ d65536)**: ~8-13 % behind even
   with packed mask; op compute is near Vulkan (41.6 vs 43 TFLOPS). Profile the head-512
   q8_0-q8_0 FLASH_ATTN_EXT op at kv=16384/65536 and investigate long-KV block order/L2 reuse
   and mask-add skip for fully visible tiles. Do not flatten kernels without op-level A/B.
3. **Decode remaining ~11 %**: dense kernels are now at Vulkan parity hot on lm_head/m8192 but
   still ~15-18 % off hot on m2112/2816/4096 and cold-model dense+MoE bandwidth is ~355 GB/s
   kernel average; the down MoE shape (K=704, 22 K-blocks, 69 % warp lane utilisation) is the
   clearest MoE target (Vulkan's fused down uses 64-wide subgroups / 8-expert workgroup).
   Also quantify the ~0.7 ms per-token dispatch gap against Vulkan before chasing more kernel
   micro-optimisation.

## Still owed before ANY delivery fold

- Full **clean** `~/bin/build-llama-rocm` of the final experimental tree (this session built
  clean at the start, then incrementally after edits; latest incremental build is green).
- Whole-set `validate-set.sh`, `gate-prefill-logits.sh`, `gate-hc-fusions`/FA head-512
  `test-backend-ops` correctness, greedy text identity, `test-logits-width-probe` (done PASS on
  Gemma4 for current decode changes), and targeted Q4_0 `MUL_MAT`/`MUL_MAT_ID` (done 131/131,
  146/146).
- Maintainer approval before any new block/TODO/default-policy change; no delivery `patches/`
  file, block or TODO handle was touched in this session.


## Session 3 continuation (2026-12-29)

Experimental commit amended to **`914251a19`** on `~/llama.cpp` branch `gemma4-perf-exp` (on top of
`rdna-boosts` `c1bc3f069`); snapshot `gemma4-26b-perf.patch` sha256
`5951ad75f960a9722aaff9d774b661d6cd544d1a323602ab433cb15e1992a5cd`.

### 1. Derived-mask prefill overhead fixed (the shallow/mid gap is closed)

Root cause found by per-kernel profiling (rocprofv3): the derived `kq_blocks` bitmap is **batch-wide**,
whereas the packed-mask bitmap is per `(stream, query tile, KV group)`.  For single-sequence prefill the
derived path therefore processed the whole causal square (and out-of-window SWA tiles) for every query tile,
while the packed path skipped the masked upper triangle / SWA outside-window tiles.  At pp8192 d0 the
head-256 SWA kernel alone was 467.6 ms derived vs 223.2 ms packed (+109 %); head-512 was 343.7 vs 290.7 ms
(+18 %).

`fattn-mma-f16.cuh` changes:
- preload `tok_lo`/`tok_hi` once per CTA into shared memory beside `tile_mask` (new shared tail
  `2*ncols1 + 5` ints, added to the host shared-size calculation);
- load `cell_pos` pairs as `int2` in the derived mask loader;
- on RDNA4, classify every KV tile against the CTA's own query-row bounds
  (`min/max tok_lo`, `min/max tok_hi`): **all-visible** tiles skip mask loading and the mask-add loop
  (and dead-row zeroing), **all-masked** tiles skip the whole iteration.  Both skips are bit-identical
  to processing the tile.
- RDNA4 head-512 config row changed from `(256,1,64,96,64,64,1,false)` to
  `(256,1,64,64,64,64,1,false)`: cuts q8_0 scratch 336 -> 272 B/thread; op fullmask head-512
  q8_0 28.05 -> 29.13 TFLOPS (a K-reduction-order change, so it needs the greedy/logit gate before any
  delivery fold).

Effect on the exact user command (`-fa 1 -ctk q8_0 -ctv q8_0 -ub 2048`, 1x R9700; Vulkan current build):

| test | Session 2 | Session 3 | Vulkan now | delta vs Vulkan |
|---|---:|---:|---:|---:|
| pp512 | 5072.7 | 5202.8 | 5463.5 | -4.8 % |
| pp8192 | 4948.4 | **5732.2** | 5558.4 | **+3.1 %** |
| pp512 @ d4096 | 4088.0 | 4164.6 | 4400.2 | -5.4 % |
| pp8192 @ d4096 | 4515.6 | **5155.7** | 5094.2 | **+1.2 %** |
| pp512 @ d16384 | 3337.6 | 3352.4 | 3622.4 | -7.5 % |
| pp8192 @ d16384 | 3622.2 | **4064.0** | 4098.7 | **-0.8 %** |
| pp512 @ d65536 | 1893.9 | 1918.1 | 2143.4 | -10.5 % |
| pp8192 @ d65536 | 1915.7 | 1988.7 | 2290.3 | -13.2 % |
| tg1024 @ d0 | 151.56 | 151.67 | 170.15 | -10.9 % |
| tg1024 @ d4096 | 141.94 | 141.88 | 159.96 | -11.3 % |
| tg1024 @ d16384 | 136.49 | 136.07 | 151.18 | -10.0 % |
| tg1024 @ d65536 | 118.40 | 118.06 | 124.85 | -5.4 % |

Prefill pp8192 is now at/ahead of Vulkan at d0/d4096/d16384 (within the 2 % goal at d16384, +3.1 % at d0);
pp512 and the d65536 residual remain.  Decode is unchanged this session (no decode commit in this pass).

### 2. Head-512 long-KV residual root-caused (not mask, not simple config)

Op-level fullmask probes (head 512, GQA 8, 2 KV heads, nb=2048, q8_0, model layout `permute={0,2,1,3}`,
Vulkan `test-backend-ops` temp cases, since removed):

| shape | ROCm | Vulkan |
|---|---:|---:|
| kv=16384, fullmask | 44.5 TFLOPS | (model-layout ~same as Vulkan op) |
| kv=65536, fullmask | **29.1 TFLOPS** | **42.5 TFLOPS** |

ROCm's kernel loses ~35 % throughput when the KV working set outgrows L2, while Vulkan sustains ~45 TFLOPS
at every depth.  The kernel's q8_0 K/V loads are synchronous (`nstages=0` on HIP), so the deep shape is
load-latency bound; the 256-VGPR / 128-half2-`VKQ_C` design already spills ~68 registers.

Tried and rejected (keep the K2=V2=64 row):
- `K2=32,V2=64` -> 28.4 TFLOPS; `K2=64,V2=32` -> 26.1 TFLOPS; `K2=V2=32` -> 25.7 TFLOPS;
- `128 threads, occupancy=2` -> 12.7 TFLOPS (launch-bounds cap forces huge spills / LDS limits);
- extending the existing band q8_0 register fetch-ahead to head-512 prefill (new
  `fattn-mma-f16-band-q8_0-q8_0-fetch-ahead-...-dkq512-dv512` TU, K2=V2=64 depth 1) -> 25.7 TFLOPS
  (worse: +12 VGPR spills); K2=V2=32 depth 1 -> 24.3 TFLOPS.  All reverted.
- tile kernel (`GGML_CUDA_FA_WMMA_256=0`) at pp8192 d65536: 799.8 t/s (far worse).

A structural fix is needed for the deep head-512 gap: larger query blocking / K/V reuse without
exceeding the 64 KiB LDS Q budget, more occupancy by reducing the 128-VGPR `VKQ_C` accumulator, or an
async/prefetched loader that hides DRAM latency without extra spills.  Note Vulkan's model-level log
shows ~45 TFLOPS sustained at k=73728, matching its fullmask op; the current ROCm row cannot reach that
without a kernel redesign.

### 3. Validation this session

- `test-backend-ops test -o FLASH_ATTN_EXT -p 'derived=1'`: **47/47 PASS** (ROCm0).
- `test-backend-ops test -o FLASH_ATTN_EXT -p 'hsk=512,hsv=512.*type_K=q8_0,type_V=q8_0'`: **3/3 PASS**.
- Greedy text derived vs packed (`LLAMA_KQ_MASK_DERIVED=0`): identical generated text at 16 tokens on
  `prompts/prose-rdna-boosts.txt` (the naive stdout sha differs only by the loader spinner/timing line).
- Q4_0 `MUL_MAT`/`MUL_MAT_ID` and `test-logits-width-probe` were validated in Session 2 and are
  untouched in this session.
- Final **clean** rebuild of the exact final tree is still owed before any delivery fold; a full
  incremental rebuild + tests were green after the final revert.
- Nothing in delivery `patches/`, no block or TODO handle created; no maintainer policy/default decision
  taken.  The K2=64/V2=64 row is a numeric-order change and must pass the greedy-text + prefill-logit
  gates if it is ever folded.

### Next work (priority order)

1. **Head-512 deep prefill** (pp8192 d65536 -13 %, pp512 d65536 -10 %): the kernel must hide DRAM
   latency / increase K/V reuse at k>L2.  Candidate directions: a dedicated head-512 RDNA4 prefill
   kernel with larger query blocking (the existing `fattn-prefill-rdna4.cu` is hardcoded D=256/GQA6 and
   would need a split-accumulator or D-chunk design for D=512), higher occupancy via reducing `VKQ_C`
   VGPRs, or an async/multistage loader for q8_0 K/V.  Measure with fullmask head-512 q8_0 at kv=16384
   and 65536 (fullmask is the right op oracle: causal/random test masks hide the gap).
2. **pp512 short-query gap** (-5 % at d4096, -7.5 % at d16384, -10 % at d65536): head-256/head-512
   launch/kernel overhead at nb=512 versus Vulkan; check mask-skip heuristics and kernel grid at small
   query counts.
3. **Decode still ~10-11 % behind** at d0-d16384 (unchanged this session): the down-MoE K=704 lane
   utilization, dense short-K band shaping, and the ~0.7 ms/token dispatch gap remain open from Session 2.

### Still owed before ANY delivery fold

- Full clean `~/bin/build-llama-rocm` of the final experimental tree.
- Whole-set `validate-set.sh`, `gate-prefill-logits.sh` (especially for the K2 change), greedy text
  identity, FA head-512 correctness, Q4_0 `MUL_MAT`/`MUL_MAT_ID`, `test-logits-width-probe`.
- Maintainer approval for any new block/TODO/default-policy change; no delivery `patches/` file, block or
  TODO handle was touched.


## Session 4 continuation (2026-12-30) — exact numeric fix; promotion aborted

Branch state: delivery `gemma4-26b-perf-investigation` unchanged delivery-wise; no delivery block, patch,
release, tag or fork push was made. Fork `/home/stew675/llama.cpp` has:
- `gemma4-exact-r695` at `bff1c03e4`: the original exact combo (`7e4906f71` + dead-rpb4 cleanup); its
  head-512 row `(128,2,32,128,128,64,1,false)` is exact but **45 % slower than r695 at d65536** (see below).
- `gemma4-exact-fa-base-row` at `9afee9854`: experiments with dense/MoE decode knobs.
- `gemma4-exact-candidate` at `bc5712624`: the final exact candidate; snapshot
  `exact-decode-r695.patch` sha256 `7f3e3c6706590c881a2e4cb1e742bd4e9fc66f14410bc7850bb0358b5761a928`
  (r695 tip `6a9d56576` is the parent).

### Root causes found

1. **The derived-mask shared preload was writing into `tile_Q` before `Q_B` was loaded whenever
   `Q_in_reg=true`.**  For Q_in_reg rows `tile_K` aliases `tile_Q`, and `tile_mask` / the new derived
   `tok_lo`/`tok_hi`/`bounds` shared tail follows the K/V extent *inside* the `tile_Q` allocation.  The
   original exact combo hid this because its head-512 row had `Q_in_reg=false`, where the Q tile is a
   separate region before K/V; that same row change caused the deep-prefill cliff (original exact combo
   pp8192 @ d65536 **666.8** vs r695 **1061.9**).  Restoring the baseline `Q_in_reg=true` row exposed the
   overlap (prefill KLD 0.011733 / 97.198 %).  Fix: load `Q_B` first, sync, then preload
   `s_tok_lo`/`s_tok_hi` and compute/`sync` `s_bounds`; all derived kernels now pass the calibrated
   prefill point **0.000000 / 100.000 %** with the baseline head-512 row (`Q_in_reg=true`).
2. **Dense Q4_0 large-row decode**: the two-row launch is exact; using 8 rows per block for
   `nrows >= 4096` (the Gemma4 attn_q/k/v row concat, 8192+ rows) adds ~1.2 % tg1024 without any arithmetic
   change.  The dead Q4_0 rpb4 launch after the two_rows path was removed.
3. **MoE Q4_0 decode**: enabling the existing `rows_abreast` path on RDNA4 is exact; a dedicated exact
   VDR-2 lean kernel (`mul_mat_vec_q_moe_q4_0_lean<2,false|true>`) for the resident F32 no-fusion
   (gate_up) and `red_dst`-fold (down) cases drops the generic kernel's cold/CPU-pool/fusion branches and
   measured: down kernel 48.3 -> 46.2 ms over 65 decode tokens (rocprof), end-to-end tg1024 +~1.2 %.
4. **FA head-512 exact knobs**: occupancy-only (`occupancy=1`, same `Q_in_reg=true` row, arithmetic
   unchanged) measured mixed within ±1.5 % (pp512/8192 d16384 +1.2..1.5 %, d65536 -1 %) and was not kept.
   The fast prototype row `(256,1,64,64,64,64,1,false)` remains a numeric-order change (family switch /
   numeric exception) — do NOT default it ON without a maintainer decision.
5. **Rejected exact variants (measured, not kept)**: a row-per-warp dense Q4_0 kernel (4/8 warps each
   keeping the one-warp K order) gave 142.5 t/s tg1024, essentially the same as row-grouped rpb=8
   (142.6-142.9), so the simpler rpb=8 change was kept; MoE activation-reuse via warp shuffle in the
   generic rows-abreast branch was neutral within noise (~+0.3 %) and removed; channel-packed MoE
   blocks (2/4/8 expert channels per block) regressed 2-3 %; `GGML_CUDA_MOE_Q4_0_RPB=4|8` regressed the
   non-divisible down projection (different per-row group assignment).

### Candidate full benchmark (`gemma4-exact-candidate` bc5712624, Google Q4_0, 1×R9700, r2)

Command: `llama-bench -fa 1 -m <Google model> -d 0,4096,16384,65536 -p 512,8192 -n 1024 -b 4096 -ub 2048
-ctk q8_0 -ctv q8_0 -r 2` (`HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`; Vulkan
`GGML_VK_VISIBLE_DEVICES=1` same command, same model).

| arm | pp512 | pp8192 | tg @d0 | pp512/8192 @d4096 | tg @d4096 | pp512/8192 @d16384 | tg @d16384 | pp512/8192 @d65536 | tg @d65536 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r695 baseline (`6a9d56576`) | 5008.9 | 4317.2 | 136.54 | 3756.2 / 3616.1 | 126.61 | 2517.7 / 2412.9 | 124.75 | 1069.8 / 1061.9 | 109.90 |
| prototype (`a4a1eda6c`) | 5153.5 | 5712.4 | 147.13 | 4301.6 / 5125.6 | 141.39 | 3531.3 / 4069.1 | 133.50 | 1913.6 / 1999.2 | 115.28 |
| original exact combo (`bff1c03e4`) | 5123.6 | 5146.4 | 140.14 | 3988.7 / 4293.2 | 128.40 | 2666.7 / 2731.0 | 124.82 | **803.3 / 666.8** | 110.90 |
| **exact candidate (`bc5712624`)** | **5169.0** | **5044.8** | **142.85** | **3926.8 / 4154.8** | **135.31** | **2610.6 / 2740.0** | **129.25** | **1119.7 / 1146.8** | **111.92** |
| Vulkan reference (`96585a55b`) | 5332.5 | 5614.1 | 168.84 | 4365.8 / 5108.7 | 154.87 | 3670.3 / 4133.3 | 146.17 | 2170.8 / 2315.0 | 124.83 |

The exact candidate beats r695 baseline at every measured point (d0 tg +4.6 %, d4096 +6.9 %, d16384
+3.6 %, d65536 +1.8 %; pp8192 +8..17 %).  It is still behind Vulkan (decode ~15 % at d0; prefill ~10 % at
d0 and ~50 % at d65536 because the exact baseline head-512 row is the slow `Q_in_reg=true` one).  The
prototype's remaining decode edge is its non-exact dense split-K nwarps and FA head-512 row; the
non-exact arms were not adopted.

### Validation of candidate (`bc5712624`)

- Calibrated prefill gate Google `r695-google-indomain-prefill-q8.kld`: **0.000000 / 100.000 % PASS**.
- Calibrated decode-width gate Google `r695-google-indomain-decode-q8-ub8.kld` (`--ctx 2048 --chunks 2
  --ub 8`): **-0.000000 / 100.000 % PASS**.
- Unsloth moved path (`Unsloth-do-not-use/`, `--allow-base-mismatch`): prefill and decode-width both
  **-0.000000 / 100.000 % PASS**.
- `test-backend-ops test -o MUL_MAT -p type_a=q4_0`: **131/131 PASS**;
  `-o MUL_MAT_ID -p type_a=q4_0`: **146/146 PASS**.
- `test-backend-ops test -o FLASH_ATTN_EXT -p 'derived=1'`: **47/47 PASS**;
  `-p 'hsk=512,hsv=512'`: **73/73 PASS**.
- `test-logits-width-probe <Gemma4 Google> <prompt> 32 512`: **width_purity=PASS, worst maxdiff 0**
  (flat + boundary arms).
- Greedy text `llama-cli -p "The capital of France is" -n 64 --seed 42 --temp 0 --no-display-prompt
  --single-turn`: r695 baseline == candidate, 149 chars sha=`f6d00647c9c7`.
- Full clean `validate-set.sh` / release ladder is NOT owed yet: nothing in `patches/`, `release.json` or
  the delivery artifacts changed; the campaign is not being promoted (promotion/release/archive stay
  cancelled pending the maintainer).
