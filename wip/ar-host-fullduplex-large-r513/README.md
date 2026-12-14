# wip/ar-host-fullduplex-large-r513

Host-staged N-GPU (`2..GGML_CUDA_MAX_DEVICES`, e.g. 2/3/4+ GPUs) large-tensor AllReduce (`>= copy_threshold`, default 1 MiB, `!p->p2p_large && !p->fused`) via a single-launch, 256-byte-aligned, full-duplex pipelined direct-mapped HIP kernel (`ggml_cuda_ar_large_kernel`).

## Why
On non-P2P multi-GPU setups (Windows WDDM, cross-root-complex PCIe):
- **vs stock default (`copy_impl`, `COPY_THRESHOLD=1 MiB`)**: for `n_devices == 2`, `ggml_cuda_ar_allreduce_copy_impl` converts `F32 -> bf16_tmp`, queues all Stage 1 D2H chunks and Stage 2 H2D chunks on the **same** `p->streams[i]` (half-duplex serialization + per-chunk cross-stream WDDM event stalls), copies into `dev_tmp`, and launches an add kernel.
- **vs existing workaround (`GGML_CUDA_AR_COPY_THRESHOLD=0`, 8-block x 1 MiB chunked kernel)**: bypassing `copy_impl` via `COPY_THRESHOLD=0` already recovers a large share of the Windows copy-engine gap, but still launches 20 sequential 8-block 1 MiB kernels/barriers for a 20 MiB tensor, runs half-duplex Phase 1 -> Phase 3 within each chunk, and allocates unused `n_devices x 32 MiB` `dev_tmp` VRAM.

`ggml_cuda_ar_large_kernel`:
- Reuses `host_large[rank].dev` split into `POOL_SIZE` (2) x `16 MiB` ring slots (**0 extra host RAM**), and skips allocating `dev_tmp` (**saves `n_devices x 32 MiB` VRAM**: 64 MiB on 2-GPU, 96 MiB on 3-GPU, 128 MiB on 4-GPU) and per-call `bf16_tmp`.
- Uses adaptive block sizing (**8 blocks** for `chunk_wire_bytes <= 6 MiB` to halve CU-wide L2 fence contention, **16 blocks** for `> 6 MiB`; overridable via `GGML_CUDA_AR_LARGE_BLOCKS`) with 256-byte-aligned contiguous slices and `~2 MiB` aggregate stages (`K = clamp(ceil(wire_bytes / 2 MiB), 2, 16)`), running **full-duplex** in stages `1..K-1` (lower warps D2H stage `s` while upper warps H2D+reduce stage `s-1`).
- **Multi-GPU (3/4+ GPU) bit-identity**: `n_devices == 2` uses the dedicated 128-bit `float4` fast path; `n_devices >= 3` sums all ranks in **canonical rank order (`0, 1, ..., n_devices-1`)**, guaranteeing bit-identical outputs across all ranks with zero cross-rank FP32 drift.
- Portable HIP (`WARP_SIZE`, `__shfl`, `__threadfence_system`, `wall_clock64`, `__builtin_amdgcn_s_sleep`); Wave32 (RDNA) + Wave64 (CDNA), all quantizations, all model architectures.
- Opt-out: `GGML_CUDA_AR_LARGE_KERNEL=0` restores the untouched fallback path.

## Verification (2x AMD Radeon AI PRO R9700, gfx1201, Windows WDDM, `-sm tensor -fa 1 -ctk q8_0 -ctv q8_0 -ub 2048`)

### Correctness, Register Spill & Multi-Rank (2/3/4-GPU) Gate
- ELF notes (`llvm-readobj --notes`): `.private_segment_fixed_size: 0` (**0 B scratch spill**, `23..50` VGPRs) on all 4 instantiations (`F32/BF16`, `F32/F32`, `F16/F16`, `BF16/BF16`).
- **2-GPU `llama-perplexity --kl-divergence`** (`-c 2048 -b 2048 -ub 2048`, vs `GGML_CUDA_AR_LARGE_KERNEL=0`):
  - `Qwen3.8-27B Q4_K_M`: `Mean PPL = 6.654325` vs `6.654325`, `Mean KLD = -0.000000 ± 0.000000`, `Same top p = 100.000%` (N-rank build: `Mean KLD = -0.000001`, `Same top p = 100.000%`)
  - `Qwen4-35B-A3B Q4_K_M`: `Mean PPL = 6.716374` vs `6.716374`, `Mean KLD = 0.000001 ± 0.000000`, `Same top p = 100.000%`
- **2-GPU Greedy generation** (`--temp 0 --top-k 1 -n 48` on >1024-token prompt): **100% identical SHA-256** on both `27B` (`8966ab86c1e26765`) and `35B-A3B` (`addb19cc00d9ca59`).
- **3-Rank & 4-Rank real-hardware concurrency stress test** (3 & 4 concurrent non-blocking HIP streams across dual R9700 GPUs exercising real cross-GPU PCIe barriers, 4-stage full-duplex, multi-chunk 16+4 MiB, ring wraparound, and non-aligned tail):
  - `n_ranks=3` (`4,194,304` x3 iters, `10,485,760` x2 iters, `1,048,579` x2 iters): `cross_rank_diff=0`, `cpu_bit_diff=0`, `max_err=0.000e+00`
  - `n_ranks=4` (`4,194,304` x3 iters, `10,485,760` x2 iters, `1,048,579` x2 iters): `cross_rank_diff=0`, `cpu_bit_diff=0`, `max_err=0.000e+00`

### 3-Way Speed Comparison (`llama-bench`, `-r 3`, isolated `LLAMA_HC_GATEMIX=0`)
All three arms measured on the same build to cleanly separate bypassing Windows `copy_impl` (A -> B) from the net gain of `ggml_cuda_ar_large_kernel` over the existing 8-block 1 MiB chunked kernel (B -> C):

| Model / Config | Test | A: Stock default (`copy_impl`) | B: Existing 8-blk kernel (`COPY_THRESHOLD=0`) | **C: PR #514 (`LARGE_KERNEL=1`, auto `B=8/16`)** | C vs A (default) | **C vs B (net kernel)** |
|---|---|---:|---:|---:|---:|---:|
| `Qwen3.8-27B Q4_K_M` (BF16) | `pp512` | `785.83 ± 29.54` | `1021.50 ± 41.77` | **`1289.59 ± 89.46`** | **+64.1%** | **+26.2%** |
| `Qwen3.8-27B Q4_K_M` (BF16) | `pp2048` | `1392.52 ± 19.39` | `1969.96 ± 31.35` | **`2149.27 ± 59.72`** | **+54.3%** | **+9.1%** |
| `Qwen3.8-27B Q4_K_M` (`MMB_I8=1`) | `pp512` | `856.73 ± 17.86` | `1205.66 ± 71.45` | **`1276.79 ± 25.37`** | **+49.0%** | **+5.9%** |
| `Qwen3.8-27B Q4_K_M` (`MMB_I8=1`) | `pp2048` | `1474.18 ± 30.79` | `2298.58 ± 60.25` | **`2443.79 ± 58.49`** | **+65.8%** | **+6.3%** |
| `Qwen4-35B-A3B Q4_K_M` (MoE) | `pp512` | `2129.48 ± 39.15` | `3401.76 ± 263.81` | **`3776.13 ± 72.70`** | **+77.3%** | **+11.0%** |
| `Qwen4-35B-A3B Q4_K_M` (MoE) | `pp2048` | `3450.75 ± 75.89` | `4401.87 ± 213.86` | **`4478.81 ± 17.68`** | **+29.8%** | **+1.7%** (12x lower jitter) |

Additional quantizations vs stock default (`copy_impl`, `-r 2`):
- `Qwen3.8-27B Q6_K`: `pp512` `706.8 -> 1107.0` (+56.6%), `pp2048` `1397.3 -> 2102.7` (+50.5%), `tg64` `44.20 -> 44.99` (+1.8%)
- `Qwen3.8-27B Q8_0`: `pp512` `821.9 -> 1248.4` (+51.9%), `pp2048` `1323.4 -> 2192.1` (+65.6%), `tg64` `35.68 -> 36.09` (+1.1%)
- `27B Q4_K_M` decode `tg128`: `57.34 -> 57.33` (0.0%, untouched); `35B-A3B` decode `tg128`: `110.07 -> 128.21` (+16.5%)
