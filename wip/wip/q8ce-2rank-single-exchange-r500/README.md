# PR B Follow-Up (PR #488 Split / WORKLOG 261212.009): `fp8ce`+Hadamard Head-to-Head & `q8ce` 2-Rank Single-Exchange Fast Path

Target baseline: **`v19-8e821c729-r500`** (`origin/main` `9e332b96`, default tree `bd83e431aa35c5b175fe3701c53d7555a986abf9`).  
Single `git format-patch` (`0001-comm-add-2-rank-single-exchange-fast-path-to-GGML_CU.patch`, ~60 lines in `ggml/src/ggml-cuda/ggml-cuda.cu`), verified strict `git am` + `git apply --whitespace=error` (`rc=0`, zero fuzz, zero offset) on `v19-8e821c729-r500`.

---

## 1. Answering WORKLOG 261212.009: `fp8ce` (+ Hadamard) vs `q8ce` Head-to-Head

Per the PR #488 split plan (`WORKLOG 261212.009`), we implemented `GGML_CUDA_ALLREDUCE=fp8ce` on the copy-engine chain using the same 32-point Walsh-Hadamard transform (`ggml_cuda_ce_fwht32`) and 32-element block (`34 B / 32 = 1.0625 B/elem`, native RDNA4 `v_cvt_pk_fp8_f32`/`v_cvt_f32_fp8`) and ran a controlled head-to-head against `q8ce` and `ce` on `2× AMD Radeon AI PRO R9700 (gfx1201)`, `Qwen3.8-27B Q4_K_M`, `-sm tensor`, `-b 2048 -ub 2048 -fa 1` (KLD at `c=512, chunks=10` against `GGML_CUDA_ALLREDUCE=ce` BF16 reference):

| AllReduce Wire / Form | `pp2048` (`MMB_FP8=0`) | `pp2048` (`+ MMB_FP8=1`) | `tg32` | Mean KLD | 99.0% KLD | Same top-p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ce` (bf16 single-exchange, ref) | `1,484.8 t/s` | `1,662.9 t/s` | `54.31` | `0.000000` | `0.000036` | `99.961%` |
| `q8ce` 2-phase RS+AG (upstream `r500`) | `1,568.6 t/s` | `1,762.5 t/s` | `55.29` | `0.001047` | `0.014343` | `97.804%` |
| `fp8ce` Hadamard RS+AG (`CE_SINGLE=0`) | `1,568.6 t/s` | — | `54.90` | `0.005115` | `0.036322` | `96.196%` |
| `fp8ce` Hadamard 2-rank single-exchange | `1,812.7 t/s` | `2,094.0 t/s` | `55.00` | `0.002718` | `0.026877` | `96.431%` |
| **`q8ce` 2-rank single-exchange (this patch)** | **`1,778.6 t/s`** | **`2,130.9 t/s`** | **`55.29`** | **`0.000970`** | **`0.011412`** | **`98.118%`** |

### Two Clear Conclusions

1. **Negative result on `fp8ce` (even with 32-point Hadamard)**: Once `fwht32` spreads energy uniformly across the 32 elements into a near-Gaussian distribution without isolated outliers, `q8_0`'s 7-bit uniform mantissa beats FP8 E4M3FN's 3-bit mantissa by **4.9× on KLD** at equal RS+AG (`0.001047` vs `0.005115`) and **2.8× on KLD** at equal single-exchange (`0.000970` vs `0.002718`), for the exact same `34 B / 32` wire bytes and identical compute speed. Shipping a separate `fp8ce` wire is therefore strictly dominated by `q8ce`.
2. **Real root win discovered**: Upstream `q8ce` still runs the 2-phase reduce-scatter + all-gather even for `n == 2` ranks, whereas `ce` (BF16) already gained the 2-rank single-exchange fast path in TODO #461. Giving `q8ce` the same **2-rank single-exchange** fast path (`ggml_cuda_ce_q8_single_add_dequant`, gated by `ggml_cuda_ar_ce_single_applies`, respecting `GGML_CUDA_AR_CE_SINGLE=0`):
   - Transfers the exact same `1.0 × nblk_q8 × 34 B` per direction as 2-rank RS+AG, but in **ONE peer exchange** instead of two (halving PCIe/WDDM event sync round-trips): **`+13.4%` (`1,568.6 -> 1,778.6 t/s`) standalone**, **`+20.9%` (`1,762.5 -> 2,130.9 t/s`) stacked with `MMB_FP8=1`** (and `+28.1%` over `ce + MMB_FP8=1`).
   - Performs **ONE `q8_0` quantization rounding per element** instead of two: cuts Mean KLD (`0.001047 -> 0.000970`), cuts 99th-percentile KLD by **`-20.4%`** (`0.01434 -> 0.01141`), cuts median KLD by **`-16.8%`** (`0.000279 -> 0.000232`), and pushes `Same top-p` from `97.804%` to **`98.118%`**!
   - Both ranks dequantize the exact same `own` and `peer` `block_q8_0` buffers and sum in FP32 (commutative `+`), preserving **100% bit-identity across both ranks**.
   - Adds **zero new algorithm names / env vars**, leaves default / `ce` / `>= 3` ranks / `GGML_CUDA_AR_CE_SINGLE=0` untouched.

## 2. Verification

- **Multi-arch compile (`gfx1100`, `gfx1151`, `gfx1201`)**: `ggml-cuda.cu` compiled cleanly (`rc=0`) on all three architectures (zero architecture `#ifdef`s).
- **Kill switch**: `GGML_CUDA_AR_CE_SINGLE=0` restores the exact 2-phase RS+AG `q8ce` path.
- *Not run on this Windows `gfx1201` host*: Linux 2-GPU / 3-GPU `q8ce` regression & `scripts/validate-set.sh`.
