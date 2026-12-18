# todo-476-ple-direct-conv

**Status:** CLOSED at r552 (TODO #476 removed; block `0007` amended; release `v20-c4b6890f8-r552`); recorded
2026-12-17.

## What was measured

Upstream `d820375bd` (`qwen4exp: use ggml_conv_2d_dw_direct for the PLE conv`, PR #34164) was carried at HOP-5
as a generic capability (`GGML_OP_CONV_2D_DW` BF16 CPU/Metal, `LLM_FUSED_OP_CONV_2D_DW`, the probe struct and
`cparams` fields) with the qwen4exp graph branch left off (D303 HOP-5 amendment).  This closes the measurement
owed by that amendment and by TODO #476.

The A/B was run on the delivery shape: Qwen4-35B-A3B Q8_0, 3 x R9700 (gfx1201), `-sm tensor`, `-ngl 99`,
`ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`, ROCm 10.2.  The direct-conv arm is upstream's graph branch
in `src/models/qwen4exp.cpp` (`ggml_conv_2d_dw_direct`), selected by a temporary env arm in the working tree
(not committed); the fallback was the delivery's r441 PLE fold.  `llama-bench -b 2048 -ub 2048 -p 512,2048
-n 1000 -r 5`, two interleaved rounds.

## Results

### 1. Upstream's direct depthwise conv as carried (FMA) is NOT admissible

`ggml/src/ggml-cuda/conv2d-dw.cu`'s kernel accumulates `accumulator += input_val * kernel_val`, which the HIP
compiler contracts to FMA.  The r441 fold (and the unfused graph reference) uses explicit unfused RN mul/add.
The numerical difference is not rounding-only on this model:

* Greedy text moves: `-n 64`, one prompt: fold = unfused reference `fce19c208691` (330 chars), direct
  `d5e0e7c4056a` (336 chars); `-n 1000 -ub 2048` prose: fold/reference `e7fed8579088` (3106 chars), direct
  `2c8cbae773e3` (3300 chars).
* `gate-prefill-logits.sh` on Qwen4-35B-A3B Q8_0, 3-GPU `-sm tensor`:
  * default ubatch (`--ctx 512 --chunks 4`): mean KLD **0.020829** / same-top-p **95.784 %** (base PPL 5.4582
    direct vs 5.4501 fold; limits 0.005 / 98.0 %);
  * `--ub 2048` (`--ctx 2048 --chunks 2`): mean KLD **0.019780** / same-top-p **94.673 %**.

A control with the conv2d-dw kernel's accumulation rewritten to unfused RN mul/add (`v_mul_f32_e32` +
`v_add_f32_e32` on HIP) reads the same greedy hash as the fold/reference at `-n 1000 -ub 2048`
(`e7fed8579088`), proving the divergence is the FMA contraction, not the layout or indexing.

### 2. End-to-end A/B (bit-identical unfused-RN direct arm, and the delivered fold fix)

`llama-bench` Qwen4-35B-A3B Q8_0, 3 GPUs `-sm tensor`, `-ub 2048 -b 2048`:

| arm | round | pp512 (t/s) | pp2048 (t/s) | tg1000 (t/s) |
|---|---|---:|---:|---:|
| r441 fold (r551) | 1 | 3257.74 ± 63.08 | 5516.26 ± 22.86 | 100.17 ± 0.10 |
| r441 fold (r551) | 2 | 3302.59 ± 45.02 | 5578.56 ± 42.23 | 100.15 ± 0.11 |
| upstream direct, FMA as carried | 1 | 3256.91 ± 27.19 | 5453.92 ± 26.21 | 99.92 ± 0.10 |
| upstream direct, FMA as carried | 2 | 3283.31 ± 21.35 | 5564.84 ± 27.71 | 100.18 ± 0.13 |
| upstream direct, unfused-RN kernel | 1 | 3271.96 ± 37.57 | 5646.58 ± 49.39 | 100.12 ± 0.08 |
| upstream direct, unfused-RN kernel | 2 | 3314.46 ± 56.72 | 5703.58 ± 8.38 | 100.21 ± 0.12 |
| delivered r552 fold (CONCAT runs normally) | 1 | 3300.67 ± 33.79 | 5657.96 ± 20.28 | 100.29 ± 0.12 |
| delivered r552 fold (CONCAT runs normally) | 2 | 3325.65 ± 78.82 | 5768.70 ± 28.94 | 100.31 ± 0.11 |

At the default `-ub 512` (`-p 512,2048 -n 64`), the delivered fold is +0.7-1.0 % pp512 and +0.7-0.9 % pp2048
over the old fold; decode flat (~98.2 t/s both).  The unfused-RN direct arm is within ~0.5-1.5 % of the
delivered fold on pp2048 (within the run-to-run spread) and slightly lower on tg1000, while requiring a second
graph path whose unavailable-backend fallback must be reworked to keep the r441 fold and `gate-ple-conv.sh`
non-vacuous.

### 3. Op-level instrument (`rocprofv3 --kernel-trace`, prose prompt 5.2K tokens, `-ub 2048`)

The old fold's dominant cost was not the conv kernel but the `from_concat` path's interception of the CONCAT
node: `ple_concat_tail` (scalar, one thread per element) wrote the whole concat window.

| arm | kernel(s) | calls | total device time |
|---|---|---:|---:|
| old r441 fold | `ple_concat_tail` | 21 | 43.30 ms |
| old r441 fold | `ple_conv_kernel` | 21 | 17.81 ms |
| old r441 fold | **PLE conv subsystem total** | | **61.10 ms** |
| upstream direct (unfused kernel) | `conv2d_dw_kernel` + concat + transpose copy + silu | 21 each | 15.14 ms |
| delivered r552 fold | `concat_transposed_src1_dim0` | 21 | 2.59 ms |
| delivered r552 fold | `ple_conv_kernel` | 21 | 16.63 ms |
| delivered r552 fold | **PLE conv subsystem total** | | **19.23 ms** |

So the delivered fix (let the graph's vectorized CONCAT op run instead of the scalar tail writer) removes
~42 ms of the PLE conv subsystem over a 5.2K-token prefill, with the fold's fused conv kernel and bit-identity
unchanged.  The fold no longer intercepts CONCAT at all; `ggml_cuda_ple_conv_write_tail` remains declared for the
block-0012 `from_concat` support and is now unused by the CUDA fusion.

## Decision (D303)

* **Upstream `d820375bd`'s direct conv is NOT adopted.**  As carried (FMA) it fails both the prefill-logit gate
  and greedy-text identity; with the unfused-RN kernel it is admissible numerically but offers no clear win over
  the improved r441 fold (within noise on prefill, slightly lower decode), and adopting it would displace the
  delivery's r441 PLE fold and require reworking `gate-ple-conv.sh`.  The generic `CONV_2D_DW` capability stays
  carried; the qwen4exp direct branch stays off (`cparams.fused_conv_2d_dw` / `auto_fcdw` false).
* **The r441 fold is kept and improved (block `0007`, r552):** the fold no longer intercepts the graph's
  `CONCAT` node; the regular vectorized CUDA CONCAT computes the window (the fused tap kernel reads it in
  `from_concat` mode, `state`/`x` otherwise, and the state-tail CPY reads the concat's tail view).  Bit-identical
  to the unfused reference: same greedy hash `e7fed8579088` at `-n 1000 -ub 2048`, `gate-prefill-logits.sh
  --ab GGML_CUDA_DISABLE_CONV_FUSION=1` **-0.000001 / 100.000 %**.
* Re-run `scripts/gate-ple-conv.sh` on the r552 tree: **PASS** on all three device arms x 3 repeats, both r441
  switches inert, GPU faults clean.

## Records

* `WORKLOG.md` 261217.027; `patches/README.md` 261217.027; `INVARIANTS.md` r552;
  `benchmarks/2026-12-17-ple-conv-concat-ab.md`.
* `archive/work/upstream-rebase-261216/DECISIONS.md` D303 amendment (r552); `LEDGER.md` HOP-5 row.
* `TODO.md` #476 removed.
