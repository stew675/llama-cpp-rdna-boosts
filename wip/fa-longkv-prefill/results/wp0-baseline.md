# WP0 — Gemma4 26B-A4B op-level baseline (r697 vs Vulkan, 2026-12-30)

Box: `radix`, 1× R9700 / gfx1201, ROCm 10.2, idle box, runs sequential.
ROCm: `/home/stew675/llama.cpp/build-rocm` at r697 `1dce914f4` (pre-WP1.1), `HIP_VISIBLE_DEVICES=0
ROCBLAS_USE_HIPBLASLT=0`.
Vulkan: `/home/stew675/vanilla/llama.cpp/build-vulkan` at upstream `96585a55b`,
`GGML_VK_VISIBLE_DEVICES=1`.

Temporary WIP harness (not delivery tests):
- ROCm: `patches/wp0-test-cases-rocm.patch` (on WIP branch `fa-longkv-exp`, commit `4635fe3fb`).
- Vulkan: `patches/wp0-test-cases-vulkan.patch` (applied to the reference tree only for the
  baseline, then reverted; the reference tree is clean again).
- Raw logs: `results/raw/rocm-*.log`, `results/raw/vk-*.log`.

Model shapes from the GGUF metadata (`gemma4.attention.*`):
- 5 global layers: head 512, 16 Q heads, 2 KV heads (GQA 8), packed/derived causal mask.
- 25 SWA layers: head 256, 16 Q heads, 8 KV heads (GQA 2), packed/derived causal mask.
- MoE: 128 experts / 8 used, expert FF width 704 (gate_up 2816→1408 broadcast input, down 704→2816);
  dense/shared FF width 2112.
- Model layout for all cases: `permute={0,2,1,3}`, `kv_view=0` (matches the model's KV-cache strides).

## FLASH_ATTN_EXT — global head 512 / GQA 8 / q8_0 KV

Fullmask control = packed all-zero mask (`fullmask=1`), model layout.
r697 pre-WP1.1 default = staged whole-prefix F16 arena; `native` = `GGML_CUDA_FA_STAGE_MAX_MB=1`
(forces the native in-kernel q8_0 read, WP1.1).

| point | r697 staged | r697 native env | Vulkan | r697 staged vs Vulkan |
|---|---:|---:|---:|---:|
| kv=16384, nb=512  | 15.80 ms / 17.40 TF | 13.33 ms / 20.62 TF | 5.54 ms / 49.65 TF | -65.0 % |
| kv=16384, nb=2048 | 60.16 ms / 18.28 TF | 50.77 ms / 21.66 TF | 21.25 ms / 51.74 TF | -64.7 % |
| kv=65536, nb=512  | 64.35 ms / 17.09 TF | 56.51 ms / 19.46 TF | 21.95 ms / 50.08 TF | -65.9 % |
| kv=65536, nb=2048 | 246.41 ms / 17.85 TF | 219.12 ms / 20.07 TF | 86.02 ms / 51.13 TF | -65.1 % |

**Reconciliation with the archived predecessor numbers.** The predecessor's 44.5 TF @ kv16K /
29.1 TF @ kv65K were measured on its Q-in-LDS prototype row, *not* on the r697 exact spilling row
`(128,2,32,128,128,64,1,true)`.  The r697 exact baseline is ~17-18 TF flat staged (~19-22 TF
native); the deep end-to-end collapse is the r697 row being ~2.8× behind Vulkan at the op level,
and the native q8_0 read recovers +17.7 % at kv16K and +13.9 % at kv65K on this op (the end-to-end
recovery is +6.8..8.5 % @ d16384 and +12.3..13.7 % @ d65536 because attention is one part of the
pass).  Vulkan sustains ~50 TF at both depths.

### Causal packed and derived masks (r697 pre-WP1.1, staged)

ROCm log `rocm-attn-causal-perf.log` was taken before the harness switched to model-layout
strides (`permute={0,1,2,3}, kv_view=1`; the fullmask layout control measured ≤ 0.6 % difference,
`18.28` vs `18.34/18.23` TF).  Vulkan log `vk-attn-causal-perf.log` uses model layout.

| shape | mask | r697 staged TFLOPS | Vulkan TFLOPS |
|---|---|---:|---:|
| h512, kv=16384, nb=512  | packed causal  | 17.67 | 50.51 |
| h512, kv=16384, nb=512  | derived causal | 18.58 | — |
| h512, kv=16384, nb=2048 | packed causal  | 19.93 | 54.02 |
| h512, kv=16384, nb=2048 | derived causal | 20.97 | — |
| h512, kv=65536, nb=512  | packed causal  | 17.22 | 50.24 |
| h512, kv=65536, nb=512  | derived causal | 18.28 | — |
| h512, kv=65536, nb=2048 | packed causal  | 18.20 | 50.59 |
| h512, kv=65536, nb=2048 | derived causal | 19.36 | — |
| h512, kv=16384, nb=1    | packed / derived | 6.85 / 6.80 | 5.88 |
| h512, kv=16384, nb=4    | packed / derived | 7.82 / 7.80 | 14.17 |
| h512, kv=65536, nb=1    | packed / derived | 6.92 / 6.89 | 5.59 |
| h512, kv=65536, nb=4    | packed / derived | 8.01 / 7.97 | 13.83 |
| h256 SWA, kv=1024, nb=512  | packed / derived | 25.76 / 31.26 | 50.09 |
| h256 SWA, kv=16384, nb=512 | packed / derived | 36.19 / 40.38 | 48.53 |

Derived is ~1-5 % faster than packed at prefill in the pre-change kernel; decode uses the tile
kernel and is ~7-8 TF vs Vulkan ~5.6-14 TF depending on width (decode is dominated by other ops).

## GEMM — Gemma4 model shapes

Commands: `test-backend-ops perf -o 'MUL_MAT|MUL_MAT_ID' -p ...` (full filters in raw logs).
`MUL_MAT_ID` gate_up is broadcast input (`b=1`), down is per-expert input (`b=0`).

### MUL_MAT_ID Q4_0, 128 experts / 8 used

| shape | n | ROCm r697 | Vulkan | delta |
|---|---:|---:|---:|---:|
| gate_up m=1408, k=2816 | 1 | 37.58 µs | 35.89 µs | +4.7 % (slower) |
| gate_up m=1408, k=2816 | 8 | 192.53 µs | 173.81 µs | +10.8 % |
| gate_up m=1408, k=2816 | 512 | 725.91 µs / 44.74 TF | 894.90 µs / 36.30 TF | **ROCm faster** |
| down m=2816, k=704 | 1 | 23.44 µs | 21.00 µs | +11.6 % |
| down m=2816, k=704 | 8 | 94.71 µs | 73.91 µs | +28.1 % |
| down m=2816, k=704 | 512 | 491.37 µs / 33.05 TF | 514.45 µs / 31.57 TF | **ROCm faster** |

### MUL_MAT Q4_0 dense and Q6_K lm_head

| shape (m × k) | n | ROCm r697 | Vulkan | delta |
|---|---:|---:|---:|---:|
| 2816 × 2816 | 1 | 12.93 µs | 10.36 µs | +24.8 % |
| 2816 × 2816 | 512 | 98.44 µs / 82.49 TF | 145.71 µs / 55.73 TF | **ROCm faster** |
| 8192 × 2816 | 1 | 33.20 µs | 25.96 µs | +27.9 % |
| 8192 × 2816 | 512 | 248.36 µs / 95.11 TF | 315.98 µs / 74.76 TF | **ROCm faster** |
| 2048 × 2816 | 1 | 10.50 µs | 7.73 µs | +35.8 % |
| 2048 × 2816 | 512 | 70.47 µs / 83.80 TF | 87.90 µs / 67.19 TF | **ROCm faster** |
| 2112 × 2816 | 1 | 10.72 µs | 8.34 µs | +28.5 % |
| 2112 × 2816 | 512 | 96.83 µs / 62.90 TF | 117.12 µs / 52.00 TF | **ROCm faster** |
| 2816 × 2112 | 1 | 10.83 µs | 7.44 µs | +45.6 % |
| 2816 × 2112 | 512 | 81.51 µs / 74.72 TF | 115.07 µs / 52.92 TF | **ROCm faster** |
| Q6_K 262144 × 2816 | 1 | 965.79 µs / 1.53 TF | 963.41 µs / 1.53 TF | parity (bandwidth floor) |

So prefill GEMM is already ahead of Vulkan ~15-30 % at the model shapes; decode short-K dense and
MoE (n=1/8) and the dp4a/lm_head path carry the shallow/decode gap, consistent with DESIGN §2.2/2.5.
