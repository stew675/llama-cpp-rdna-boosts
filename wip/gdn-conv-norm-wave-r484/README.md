# wip/gdn-conv-norm-wave-r484: cuda -- GDN conv prefill: the fused conv + q / k l2 norm pair as one wave per 128-channel group (bit-identical)

*Written by Claude (an AI model).*

One `git am` file, made and measured on **`v19-8e821c729-r484`** (applied tree `ae106da30`). It touches one file,
`ggml/src/ggml-cuda/gdn-conv.cu` (+223). r485 changes no block that touches `gdn-conv.cu`, so it applies there unchanged.

As a `wip/` item it is **off by default**: `GGML_CUDA_GDN_CONV_NORM_WAVE=1` turns it on. Flipping the default (and making
`=0` the kill switch) belongs to the promotion change.

| file | sha256 | tree after `git am` on r484 |
|---|---|---|
| `0001-cuda-GDN-conv-prefill-the-fused-conv-q-k-l2-norm-pai.patch` | `2aa5bcd4299864c4aa2ddf2333842116c2ccfad60aade789e679a5bb1288e38d` | `e72fc745c` |

## What it does

In a prefill ubatch the direct GDN conv folds the q / k l2 norm pair (`gdn_conv_norm_match`), and `gdn_conv_direct_kernel`
writes the conv output and the two normalized `SCALE` outputs: one thread per channel, two block barriers per token for the
norm. `gdn_conv_norm_wave_kernel` does the same work with one wave per 128-channel group and no block barrier.

- **The arithmetic** is `gdn_conv_direct_kernel`'s: the same taps in the same order, the same silu, the same expression. A
  q / k group's sums are the same butterflies and second stage as the fused norm. So every output is bit-identical.
- **The outputs** are the fused kernel's: the conv output and the two `SCALE` outputs (`[128, nk, T]`). The
  `GATED_DELTA_NET` reads q / k as it always did; nothing outside `gdn-conv.cu` changes.
- **The conv output's q / k channels are not written** when nothing but the folded norm pair reads them: the one
  `GATED_DELTA_NET` reads q / k from the `SCALE` outputs and only its v from the conv output (`gdn_conv_qk_consumer`,
  `gdn_conv_v_only_gdn`, decided by the match at execution). Otherwise they are written, as before.
- x is read with its row stride, so a row view of a wider projection (Qwen4's merged qkv + z) takes it too.
- **When it is taken** (`gdn_conv_norm_wave_ok`, in `ggml_cuda_gdn_conv_direct`, so for every graph shape the fold
  matches): T > 16, C a multiple of 128, RDNA (`GGML_CUDA_CC_IS_RDNA`; the kernel puts a 128-channel group on a 32-lane
  wave). The fold's overlap checks are unchanged. Decode and verify ubatches (T ≤ 16) are unchanged, so the deferred state
  gather of the direct kernel (`state_ids` / `state_row`, taken only at 1..16 tokens) and the decode conv + gate / beta fold
  are never on this path. Ubatches that hold several sequences are unchanged too: the direct conv's match takes one sequence
  per ubatch, on stock as well.
- **Other backends.** CUDA and MUSA never take it (the RDNA gate). The kernel is compiled for every target, and its
  `static_assert(WARP_SIZE == 32)` holds in all of them. Non-RDNA AMD targets (CDNA, GCN) are excluded by the same gate.

## Switch and census

- `GGML_CUDA_GDN_CONV_NORM_WAVE=1`: on. Unset or `0`: off (the stock path).
- `GGML_CUDA_GDN_CONV_NORM_WAVE_CENSUS=1`, at `-lv 4`: one INFO line per shape it takes, with whether it wrote the conv
  output's q / k channels. Without the switch nothing is printed. On the three models below:

  ```
  GDN_CONV_NORM_WAVE taken, the conv output's q / k channels not written (no other reader) C=10240 T=2048 x=contiguous   (Qwen3.8-27B)
  GDN_CONV_NORM_WAVE taken, the conv output's q / k channels not written (no other reader) C=8192 T=2048 x=contiguous    (Qwen3.6-35B-A3B)
  GDN_CONV_NORM_WAVE taken, the conv output's q / k channels not written (no other reader) C=8192 T=2048 x=row view      (Qwen4-35B-A3B)
  ```

## Measured

1 × Radeon AI PRO R9700 (gfx1201, 32 GiB), Linux, ROCm 10.0.0. Stock r484 against r484 + this patch, both full builds in
the same tree. Every arm runs in a fresh process with `ROCBLAS_USE_HIPBLASLT=0`. Models: Qwen3.8-27B UD-Q4_K_XL,
Qwen3.6-35B-A3B UD-Q4_K_M, Qwen4-35B-A3B UD-Q4_K_XL (PLE table on the host); q8_0 KV, `-fa on`.

**Text and log-probs, bit for bit.** `llama-server`, 1 slot, `-c 40960`, ub 2048, no draft. Four prompts (8K Chinese, 8K
English, 2.5K Chinese, 1.2K English), 48 greedy tokens each, top-5 log-probs compared as returned. The wave form runs in
every GDN layer of every prefill ubatch, so a one-bit difference anywhere in the prefill would show up in the log-probs.

| model | `=1` vs stock | unset vs stock |
|---|---|---|
| Qwen3.8-27B | identical (4 / 4 prompts) | identical |
| Qwen3.6-35B-A3B | identical | identical |
| Qwen4-35B-A3B | identical | identical |

**Several sequences** (Qwen3.8-27B; one `/completion` with four prompts of 3K, 3K, 1.5K and 2K tokens, 96 greedy tokens,
default ub / b): on `-np 2` and on `-np 4 --kv-unified` the four texts and tokens are identical to stock, with the switch on
and unset.

**Kernel census** (`rocprofv3 --kernel-trace`, one 8K prefill, ms per kernel inside the request; rounds stock / patch /
patch / stock, the two runs of each arm shown):

| kernel | Qwen3.8-27B stock | this patch | Qwen4-35B-A3B stock | this patch |
|---|---|---|---|---|
| `gdn_conv_direct_kernel<true, 128, true>` (stock) / `gdn_conv_norm_wave_kernel<64>` | 75.0, 74.4 | 55.8, 56.0 | 37.8, 37.8 | 32.9, 32.9 |
| `gdn_bf16_kkt_cuda` | 14.5, 14.3 | 15.0, 14.9 | 8.0, 8.1 | 7.7, 7.7 |
| `gdn_bf16_scan_cuda` | 79.3, 78.3 | 78.2, 78.3 | 25.8, 25.8 | 25.6, 25.6 |
| `gated_delta_net_cuda` | 4.3, 4.3 | 4.3, 4.3 | 2.4, 2.4 | 2.4, 2.4 |

The conv is 25 % faster on Qwen3.8-27B and 13 % on Qwen4 (about 19 ms and 5 ms per 8K prefill); the GATED_DELTA_NET's
kernels are unchanged within 1 ms.

**Prefill speed** (`/completion`, 1 slot, ub 2048, `n_predict` 1, fresh prompts from one Chinese text; per start one
discarded 8K warm-up, then 3 × 8K and 2 × 32K; rounds stock / patch / patch / stock / stock / patch; t/s, mean per round):

| model | prompt | stock rounds | this patch rounds | patch vs stock (all rounds) | without stock's first round |
|---|---|---|---|---|---|
| Qwen3.8-27B UD-Q4_K_XL | 8K | 1439.0, 1410.3, 1409.6 | 1415.8, 1413.9, 1411.3 | -0.42 % | +0.26 % |
| Qwen3.8-27B UD-Q4_K_XL | 32K | 1279.2, 1273.6, 1273.8 | 1276.8, 1277.0, 1276.3 | +0.09 % | +0.24 % |
| Qwen3.6-35B-A3B UD-Q4_K_M | 8K | 7362.5, 7426.8, 7429.3 | 7474.4, 7465.1, 7479.9 | +0.90 % | +0.61 % |
| Qwen3.6-35B-A3B UD-Q4_K_M | 32K | 6066.1, 6076.5, 6078.1 | 6104.9, 6104.9, 6112.2 | +0.56 % | +0.49 % |
| Qwen4-35B-A3B UD-Q4_K_XL | 8K | 4642.0, 4804.5, 4813.9 | 4834.5, 4825.1, 4833.6 | +1.63 % | +0.46 % |
| Qwen4-35B-A3B UD-Q4_K_XL | 32K | 4684.6, 4685.6, 4681.1 | 4692.7, 4688.6, 4697.5 | +0.20 % | +0.20 % |

Stock's first round is the one that differs most from the rest (Qwen3.8-27B 8K 1439 against 1410 / 1410, Qwen4 8K 4642
against 4805 / 4814), so the last column leaves it out. End to end the change is small, as the kernel census says it
should be: the conv is a few ms of a prefill.

## Not tested

- RDNA3 / RDNA3.5 (gfx1100, gfx1151). The gate admits them (`GGML_CUDA_CC_IS_RDNA`), but we have only gfx1201.
- `-sm tensor`, several GPUs, Windows.
- GDN models other than the three above.
- `test-backend-ops`: its single-op cases do not reach a graph-level fold, so it says nothing about this kernel.
