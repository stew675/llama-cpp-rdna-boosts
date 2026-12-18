# 2026-12-17 — qwen4exp PLE conv: upstream direct depthwise conv vs the r441 fold, and the fold's CONCAT fix (TODO #476, r552)

**The question.**  D303 HOP-5 carried upstream `d820375bd`'s `ggml_conv_2d_dw_direct` capability but left the
qwen4exp branch off (it displaced the delivery r441 PLE fold and broke `gate-ple-conv.sh`).  TODO #476 owed the
op-level and end-to-end A/B against the r441 fold, to be adopted only on a measured win.

**Shape.**  Qwen4-35B-A3B Q8_0, 3 x R9700 (gfx1201), `-sm tensor`, `-ngl 99`, `ROCBLAS_USE_HIPBLASLT=0`,
`MOE_EXPERT_HEATMAP=load`, ROCm 10.2.  Direct arm: upstream's `ggml_conv_2d_dw_direct` branch in
`src/models/qwen4exp.cpp`; worktree-only A/B arm (not committed).  Fold arm: delivery r441 PLE fold, then the
delivered r552 fold (CONCAT node runs normally).

**1. Upstream's direct conv as carried is a numerics regression.**  `conv2d_dw_kernel` accumulates
`accumulator += input_val * kernel_val` (FMA), whereas the r441 fold and the unfused graph reference use
explicit unfused RN mul/add.  Qwen4 greedy text moves (64 tokens: fold/reference `fce19c208691` vs direct
`d5e0e7c4056a`; 1000 tokens `-ub 2048`: `e7fed8579088` vs `2c8cbae773e3`).  `gate-prefill-logits.sh` against
the fold/default build on Qwen4 Q8_0 3-GPU `-sm tensor`:

| point | mean KLD | same-top-p | limits |
|---|---:|---:|---|
| `--ctx 512 --chunks 4` (default ubatch) | **0.020829** | **95.784 %** | 0.005 / 98.0 % |
| `--ctx 2048 --chunks 2 --ub 2048` | **0.019780** | **94.673 %** | 0.005 / 98.0 % |

Base PPL 5.4582 (direct) vs 5.4501 (fold) at the default point.  Rewriting the conv2d-dw accumulation to
unfused RN (`v_mul_f32_e32` + `v_add_f32_e32` on HIP) reads the same greedy hash as the fold/reference
(`e7fed8579088`) at `-n 1000 -ub 2048`, isolating the divergence to FMA contraction.

**2. End-to-end (`llama-bench -b 2048 -ub 2048 -p 512,2048 -n 1000 -r 5`, two interleaved rounds).**

| arm | round | pp512 (t/s) | pp2048 (t/s) | tg1000 (t/s) |
|---|---|---:|---:|---:|
| r441 fold (r551) | 1 | 3257.74 ± 63.08 | 5516.26 ± 22.86 | 100.17 ± 0.10 |
| r441 fold (r551) | 2 | 3302.59 ± 45.02 | 5578.56 ± 42.23 | 100.15 ± 0.11 |
| upstream direct (FMA as carried) | 1 | 3256.91 ± 27.19 | 5453.92 ± 26.21 | 99.92 ± 0.10 |
| upstream direct (FMA as carried) | 2 | 3283.31 ± 21.35 | 5564.84 ± 27.71 | 100.18 ± 0.13 |
| upstream direct (unfused-RN kernel) | 1 | 3271.96 ± 37.57 | 5646.58 ± 49.39 | 100.12 ± 0.08 |
| upstream direct (unfused-RN kernel) | 2 | 3314.46 ± 56.72 | 5703.58 ± 8.38 | 100.21 ± 0.12 |
| delivered r552 fold (CONCAT runs normally) | 1 | 3300.67 ± 33.79 | 5657.96 ± 20.28 | 100.29 ± 0.12 |
| delivered r552 fold (CONCAT runs normally) | 2 | 3325.65 ± 78.82 | 5768.70 ± 28.94 | 100.31 ± 0.11 |

At `-ub 512` (`-p 512,2048 -n 64 -r 8`, three interleaved rounds), delivered fold vs old fold: pp512 +0.7-1.0 %,
pp2048 +0.7-0.9 %, tg64 flat (~98.2 t/s).

**3. Op-level (`rocprofv3 --kernel-trace`, 5.2K-token prose prompt, `-ub 2048`, 21 calls each kernel).**

| arm | PLE kernels | time |
|---|---|---:|
| old r441 fold | `ple_concat_tail` 43.30 ms + `ple_conv_kernel` 17.81 ms | **61.10 ms** |
| upstream direct (unfused kernel) | `conv2d_dw_kernel` 8.06 + concat 2.85 + transpose copy 2.60 + silu 1.62 ms | **15.14 ms** |
| delivered r552 fold | `concat_transposed_src1_dim0` 2.59 ms + `ple_conv_kernel` 16.63 ms | **19.23 ms** |

The old fold's `from_concat` CONCAT interception (scalar one-thread-per-element tail writer, writing the whole
window) cost 43.3 ms of a 5.2K-token prefill; the graph's normal CUDA CONCAT costs 2.6 ms.  Letting the CONCAT
node run normally recovers the same prefill win as upstream's direct conv with the fold's fused kernel intact
and no arithmetic change.

**4. Bit-identity of the delivered fix.**

* Greedy text `-n 1000 -ub 2048` prose: `3106 chars sha=e7fed8579088` == old fold == unfused reference
  (`GGML_CUDA_DISABLE_CONV_FUSION=1`).
* `gate-prefill-logits.sh --ab GGML_CUDA_DISABLE_CONV_FUSION=1` (Qwen4 Q8_0, 3-GPU `-sm tensor`, ctx 512,
  chunks 4, pins `ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_HEATMAP=load`): **mean KLD -0.000001 / same-top-p
  100.000 %**.
* `gate-ple-conv.sh`: **PASS** on arms `0,1:tensor`, `0,1,2:tensor`, `0,1,2:layer`, 3 repeats each, fused ==
  reference (`2e6b365265dc`, `fce19c208691`, `280a88179609` per split), both r441 switches inert, GPU journal
  clean.

**Decision.**  Keep the r441 fold; do not adopt upstream's qwen4exp direct-conv branch (as-carried fails
numerics; unfused-RN version is within noise of the improved fold and would displace the fold / require reworking
`gate-ple-conv.sh`).  Block `0007` amended to stop intercepting the CONCAT node; `TODO` #476 removed; release
`v20-c4b6890f8-r552` tree `90df49dea1d9a77210e7ea8c5842f9049a85e36e`.

Commands:

```sh
# direct arm was a worktree-only env arm on the r551 tree (not committed); the fold fix is in block 0007.
HIP_VISIBLE_DEVICES=0,1,2 ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load \
  ~/llama.cpp/build-rocm/bin/llama-bench \
  -m /llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  -p 512,2048 -n 1000 -r 5 -b 2048 -ub 2048 -sm tensor -ngl 99
./scripts/gate-prefill-logits.sh --model /llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --ctx 512 --chunks 4 --device 0,1,2 --sm tensor \
  --pin "ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_HEATMAP=load" --ab "GGML_CUDA_DISABLE_CONV_FUSION=1"
./scripts/gate-ple-conv.sh
```

Record: `WORKLOG.md` 261217.027; `INVARIANTS.md` r552; `archive/work/todo-476-ple-direct-conv/README.md`.
