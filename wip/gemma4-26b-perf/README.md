# Gemma4 26B-A4B QAT — RDNA4 ROCm vs Vulkan parity (2026-12-30)

Model: `/llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`
(25.23 B params, **all weights Q4_0**, 30 layers: 25 SWA head 256 / GQA 2 + 5 global
head 512 / GQA 8, 128 experts / 8 used). Single R9700 / gfx1201, ROCm 10.2.
Baseline comparison: stock upstream Vulkan build `96585a55b` (`~/vanilla/llama.cpp/build-vulkan`).

The investigation lives on `llama-cpp-rdna-boosts` branch `gemma4-26b-perf-investigation`;
the experimental function changes live on `~/llama.cpp` branch `gemma4-perf-exp`
(commit `a44914752`; patch snapshot `gemma4-26b-perf.patch` in this directory).
**Nothing in this directory is in `patches/` yet**; no block was created and no `TODO`
handle was taken (both need maintainer sign-off). Full release gates are still owed.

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
