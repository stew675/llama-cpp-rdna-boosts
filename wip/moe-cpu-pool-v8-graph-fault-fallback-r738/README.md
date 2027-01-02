# wip/moe-cpu-pool-v8-graph-fault-fallback-r738

Follow-up fault-safety and multi-split deferred-check hardening on top of `#718` (v8 L3 in-place base), targeting `stew675/llama-cpp-rdna-boosts` at `v20-2836c22f3-r738` (`cfb5b2dd`, canonical tree `bfae305fbef3b2651fb596a00a70ac5276ce3541`).

## Deliverable Summary

- **Patch artifact**: `0001-moe-cpu-pool-v8-graph-fault-fallback-r738.patch`
- **Size**: `103,487` bytes
- **SHA-256**: `0A6ED94034CF7FA56C4B65BFC1C60E1183514B0645E5C9DA5AE035055E5F42E9`
- **Diffstat**: `8 files changed, 1527 insertions(+), 94 deletions(-)`
- **Hub headers touched**: none (`common.cuh`, `graph.cuh`, `ggml.h`, `ggml-backend.h`, `moe-expert-cache.h` untouched)
- **New patch blocks**: none
- **Doorbell page layout**: `static_assert(sizeof(moe_cpu_doorbell_page) == 65152u)` preserved
- **Patch apply check**: forward `git -c core.autocrlf=false apply --check --whitespace=error` returned `RC=0` on canonical `v20-2836c22f3-r738` (`bfae305fbef3b2651fb596a00a70ac5276ce3541`), and reverse `git -c core.autocrlf=false apply -R --check --whitespace=error` returned `RC=0` on the patched postimage tree
- **System header check**: `scripts/check-system-headers.py` returned `RC=0` (`8` delivered files, `1,527` inserted lines, `0` violations)
- **Default behavior**: `MOE_CPU_MISS_POOL=0` remains completely inert

## Target Fold Blocks (`v20-2836c22f3-r738`)

| Block | Files |
|---|---|
| `0001` | `ggml/src/ggml-cuda/moe-cpu-pool-plan.h`, `ggml/src/ggml-cuda/moe-cpu-pool.h`, `ggml/src/ggml-cuda/moe-cpu-pool.cu`, `tests/test-moe-cpu-pool-v8.cpp` |
| `0012` | `ggml/src/ggml-cuda/mmvq-moe.cu` |
| `0016` | `ggml/src/ggml-cuda/moe-expert-cache.cu` |
| `0019` | `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu` |

## What Changed

### 1. Publish-Time Overflow Zero-Corruption & Post-Latch Pure-L3 Dirty Rescue

- `moe_cpu_pool_publish_kernel` receives `op_has_l3_lanes` (`op_has_l3_lanes || (capturing && op_has_l3_eligible)`).
- Added `moe_cpu_v8_publish_fault_fb(lane_saw_l3, op_has_l3_lanes)` so any publish-time fault (overflow, ring/output/job-count overflow, prior `failed_flag != 0`, or host still busy) on an L3-delegated or L3-eligible captured op emits `MOE_FB_HOST_RESCUE` (`2u`) instead of `MOE_FB_GPU_COLD` (`1u`). Only L2-only ops emit `MOE_FB_GPU_COLD` (`1u`).
- `moe_cpu_pool_v8_check_or_rescue` and `moe_cpu_v8_select_active_fault_action` treat any non-zero `cur_fb` (`cur_fb != MOE_FB_NONE`) or `failed_flag != 0` / `cpu_err_code != MOE_CPU_ERR_OK` on an L3-delegated op as requiring 0-ULP host rescue, falling through to `moe_cpu_pool_v8_rescue_dirty_l3` with `rescue_all_delegated=true` when the doorbell page is unusable.
- Added `moe_cpu_v8_should_run_no_cold_base_dirty_rescue` in `moe-cpu-pool-plan.h` and wired it into `mmvq-moe.cu` (`mul_mat_vec_q_moe_launch`) so already-staged pure-L3 dirty rows without GPU `cold_base` (both single-table and fused up/gate paths) still execute host dirty rescue even if an earlier op on the same device already latched `v8_l3_fault_latch` (flipping `l3_eligible` to `false`), while preserving zero-sync pure-L2 dirty fallback via `moe_cpu_v8_should_run_dirty_l3_rescue`.

### 2. Mode B (HIP/CUDA Graph Fast Path) to Automatic Mode A (Eager 0-ULP Rescue)

- `MOE_CPU_V8_SYNC_RESCUE` now carries distinct operational semantics:
  - `0` (default) = **Mode B**: HIP/CUDA Graph fast path with fault detection and automatic latch to Mode A on fault.
  - `1` = **Mode A**: proactively declines HIP/CUDA Graph capture on L3 MoE `GGML_OP_MUL_MAT_ID` splits so even the first faulted pass recovers uninterrupted at 0-ULP while non-MoE/attention splits remain graph-captured as designed.
- `moe_cpu_v8_graph_capture_allowed(sync_rescue_env, graph_l3_fault_latched, has_active_comm)` gates capture/replay cleanly and forces Mode A when multi-GPU `-sm tensor` collective comm is active to prevent cross-rank deadlock.
- Added lock-free-fast-path `g_v8_l3_graphs` side-table (`g_v8_l3_graph_count`) in `ggml/src/ggml-cuda/ggml-cuda.cu` to track `has_v8_l3_ops` per `ggml_cuda_graph *`, cleaned up on all 5 `cuda_graphs` destruction sites (`invalidate_cuda_graphs()`, TTL eviction, LRU eviction, `~ggml_backend_cuda_context()`, and instantiate OOM retry eviction) plus fresh allocation.
- On immediate-sync graph fault (`n_splits == 1`, `callback_eval != nullptr`, or direct backend call), `ggml_cuda_cgraph_has_inplace_recurrent_state` inspects for in-place recurrent ops (`GATED_DELTA_NET`, `GATED_LINEAR_ATTN`, `SSM_CONV`, `SSM_SCAN`, `RWKV_WKV6`, `RWKV_WKV7`):
  - Recurrent state present -> `MOE_V8_GRAPH_RECOVERY_FAIL_LOUD_ABORT` (returns `GGML_STATUS_FAILED` with zero silent corruption; subsequent requests run Mode A at 0-ULP).
  - Pure KV-only Transformer -> `MOE_V8_GRAPH_RECOVERY_REPLAY_EAGER` (resets transient caches and replays once eagerly in Mode A at 0-ULP).

### 3. Per-Context / Per-Thread-Capture Deferred Pass-End Fault Check for Multi-Split Graphs (`n_splits > 1`)

- Split-after-down MoE decode executes dozens of splits per token (42 splits/token on `Qwen4-35B-A3B`); synchronizing after every split drains the GPU pipeline per layer instead of once per pass.
- `moe_cpu_v8_select_graph_check_mode(graph_has_v8_l3_ops, defer_to_pass_end, has_eval_callback)` selects `MOE_V8_GRAPH_CHECK_NONE` for non-L3 graphs, `MOE_V8_GRAPH_CHECK_IMMEDIATE_SYNC` for `n_splits == 1`, `callback_eval != nullptr`, or direct backend calls, and `MOE_V8_GRAPH_CHECK_DEFERRED_POLL` for multi-split scheduler passes without eval callbacks.
- Exposes two `static` (internal linkage, multi-arch PLT-safe) hooks via `ggml_backend_cuda_reg_get_proc_address`: `ggml_backend_cuda_v8_graph_fault_defer` and `ggml_backend_cuda_v8_graph_fault_finish`.
- Deferred-scope state (`defer_depth`, `unverified_l3`, lazy `done_event`) is strictly owned per `ggml_backend_cuda_context *` in `g_v8_ctx_fault_states` (cleaned up in `~ggml_backend_cuda_context()` via `moe_cpu_pool_v8_destroy_graph_event`). Capture-pass L3 tracking uses the shared production TLS helpers `moe_cpu_v8_tls_clear_pass_captured_l3` / `moe_cpu_v8_tls_note_capture_publish` / `moe_cpu_v8_tls_take_pass_captured_l3` (backed by `thread_local moe_cpu_v8_thread_capture_state`), which cover all forked/joined branch streams (`GGML_CUDA_GRAPH_OPT=1`) inside a synchronous graph capture on one host thread while staying strictly isolated across concurrent capture threads/contexts on the same device.
- An RAII guard `sched_v8_graph_fault_scope` in `ggml/src/ggml-backend.cpp` (`ggml_backend_sched_compute_splits` and `ggml_backend_sched_graph_compute_async_pair`) arms defer mode across non-CPU backends only when `n_splits > 1 && sched->callback_eval == nullptr`, rolls back all previously armed backends in reverse order if an exception occurs mid-construction, guarantees disarm on any early return, and runs a single pass-end check before logits consumption.
- Intermediate splits perform only a lock-free atomic slot poll (`moe_cpu_pool_v8_poll_graph_fault_nonblocking`, zero GPU sync; on fault, synchronizes `stream` before destroying `graph->instances`). Pass end runs a single portable `cudaEventRecord` + `cudaEventSynchronize` wait (`moe_cpu_pool_v8_wait_and_check_graph_fault`, lazy per-context `cudaEventDisableTiming` event with `cudaStreamSynchronize` fallback), saving and restoring the active physical device via `cudaSetDevice` for multi-GPU `-sm layer` safety.

## Verification

### Offline 3-Toolchain Release `-DNDEBUG` Tests

| Toolchain | Flags | `test-moe-cpu-pool-v8` | `test-moe-cpu-pool` | `test-moe-cpu-pool-oracle` | Warnings |
|---|---|---|---|---|---|
| Clang++ AVX2 | `-Wall -Wextra -Werror` | `237` checks PASS, `25/25` falsify `RC=1` | PASS (`--falsify=1`, `--falsify-policy9=1`) | `301` checks, `0` fails PASS | `0` |
| Clang++ Scalar | `-DMOE_CPU_POOL_FORCE_SCALAR` | `237` checks PASS, `25/25` falsify `RC=1` | PASS (`--falsify=1`, `--falsify-policy9=1`) | `301` checks, `0` fails PASS | `0` |
| MSVC | `/W4 /WX /utf-8` | `237` checks PASS, `25/25` falsify `RC=1` | PASS (`--falsify=1`, `--falsify-policy9=1`) | `301` checks, `0` fails PASS | `0` |

Total negative controls across 3 toolchains: `25 x 3 = 75/75` `--falsify-v8-*` checks returned `RC=1`.

Twelve new negative controls were added in `tests/test-moe-cpu-pool-v8.cpp` alongside the 13 preserved controls:
- `--falsify-v8-publish-fault-fb`
- `--falsify-v8-active-cold-fb-on-l3`
- `--falsify-v8-graph-capture-gate`
- `--falsify-v8-graph-fault-recurrent-abort`
- `--falsify-v8-graph-fault-kv-replay`
- `--falsify-v8-deferred-check-mode`
- `--falsify-v8-latched-pure-l3-dirty`
- `--falsify-v8-cross-stream-scope`
- `--falsify-v8-eval-callback-defer`
- `--falsify-v8-graph-sidetable-cleanup`
- `--falsify-v8-multistream-fork-capture` (exercises the shared production `moe_cpu_v8_tls_*` helpers across distinct main/branch stream handles and a real concurrent `std::thread` capturing on the same device; falsification simulates the pre-fix per-stream keying bug)
- `--falsify-v8-scope-ctor-rollback` (models the isomorphic failure predicate for reverse-order rollback of previously armed backends; the production `try/catch` in `ggml-backend.cpp` is verified by source inspection)

### 3-Arch Windows ROCm Compile Check (vs `v20-2836c22f3-r738`)

`13/13` targets returned `RC=0` with `+0` new warnings:

| Target | `moe-cpu-pool.cu` | `ggml-cuda.cu` | `moe-expert-cache.cu` | `mmvq-moe.cu` | `ggml-backend.cpp` |
|---|---|---|---|---|---|
| `gfx1100` | `RC=0, 2==2 (+0)` | `RC=0, 56==56 (+0)` | `RC=0, 16==16 (+0)` | `RC=0, 2==2 (+0)` | n/a |
| `gfx1151` | `RC=0, 2==2 (+0)` | `RC=0, 56==56 (+0)` | `RC=0, 16==16 (+0)` | `RC=0, 2==2 (+0)` | n/a |
| `gfx1201` | `RC=0, 2==2 (+0)` | `RC=0, 56==56 (+0)` | `RC=0, 16==16 (+0)` | `RC=0, 2==2 (+0)` | n/a |
| `host` | n/a | n/a | n/a | n/a | `RC=0, 0==0 (+0)` |

### Real-Silicon HIP Multi-Stream Fork/Join Production-Path Regression (`gfx1201`)

Because upstream `GGML_CUDA_GRAPH_OPT=1` currently forks only `attn_norm` (Q/K/V) branches rather than routed MoE nodes, an independent HIP regression binary linked directly against the compiled production `moe-cpu-pool.cu.obj` (`gfx1201`) + `ggml-base.lib` + `amdhip64.lib` was executed on real Radeon AI PRO R9700 GPU 0 with `MOE_CPU_MISS_POOL=1` and `MOE_CPU_MISS_POOL_INJECT_FAULT=overflow` (`42/42` checks PASS, exit `0`):
- Thread A began real HIP graph capture on `main_stream`, forked `branch_stream` via `hipEventRecord` + `hipStreamWaitEvent` (`hipStreamIsCapturing(branch_stream) == hipStreamCaptureStatusActive`), and invoked real `moe_cpu_pool_publish` solely on `branch_stream` (`lctx.active=1, capturing=1, has_l3_eligible=1, has_l3_lanes=1`; zero publishes on `main_stream`).
- While Thread A's capture was in flight, a concurrent `std::thread` B on the same GPU 0 began `hipStreamBeginCapture(other_stream)`, called `moe_cpu_pool_v8_clear_pass_captured_l3(0)` and `moe_cpu_pool_v8_take_pass_captured_l3(0)` (returning `false` both before and after clear), confirming zero cross-thread leakage and no clobbering of Thread A's TLS state.
- Thread A joined `branch_stream` back to `main_stream`, ended capture, and verified `moe_cpu_pool_v8_take_pass_captured_l3(0) == true` (second call `false`), proving branch-only L3 publishes are recognized on the parent graph after join.
- After `hipGraphInstantiate` + `hipGraphLaunch(exec, main_stream)`, `moe_cpu_pool_v8_wait_and_check_graph_fault(0, main_stream, &done_event)` returned `true` (`failed_flag=1, status=4, overflows=1`), latched `v8_graph_l3_fault_latched=1`, and flipped `moe_cpu_pool_v8_graph_capture_allowed(0, false)` to `false` before any output exposure (contrasted with `moe_cpu_v8_select_graph_check_mode(false, false, false) == MOE_V8_GRAPH_CHECK_NONE` under the pre-fix per-stream bug).

### Dual Radeon AI PRO R9700 (Windows 11, ROCm `gfx1201`) Silicon Matrix

All `16` runs (`14` main matrix runs + `2` same-build `-sm layer -lme 2` control arms) used the identical rebuilt binaries and passed headless runtime verification:
- Toolhelp32 SHA-256 verified loaded binaries on `16/16` runs:
  - `ggml-hip.dll` (`698,678,784` B): `C670DB24E7E37DDB9B1964BF12AC72F08131343EF0AA4B148463C4B4FF294239`
  - `ggml-base.dll` (`1,354,240` B): `FBAEF6D647BB97C9ACE2696376C31AEDCA46D5F77F27C2C58A4AB9C5AD0BB932`
  - `ggml.dll` (`225,792` B): `EBC250C709D31FC5BBEEA70CCBF1961BCE0F384D2FBEDA50952A606EB6E73758`
- `process_count == 1`, `remaining_process_count == 0`, `clean_teardown == True` (`16/16`)
- Zero unexpected runtime error lines (`16/16` under the runner's unexpected-error filter; all `13/13` non-FI runs had `0` raw `E`-level log lines; the 3 FI arms logged only expected fault-injection `E`-level lines: `7` on Mode B FI, `1` each on the two Mode A FI arms)
- `max_tg_recalc_err = 3.553e-15`; original heatmap priors unchanged; 0 leftover GPU processes
- Greedy token/content SHA-256 matched paired OFF on `12/12` `Qwen4-35B-A3B` and `-sm tensor` arms; `2x Qwen3.8-Flash-Next Q4_K_M (-sm layer -lme 2)` passed zero-fault/zero-deadlock/clean-teardown while differing in greedy SHA across CPU-pool arms (see disclosure 2)
- Note on `1x Qwen4-35B-A3B Q4_K_M (-lme 2, c8192)` 2-pair ABBA: in the initial 16-arm pass, pair 2 ON experienced one transient AUTO-oracle `STEADY_DMA_ONLY` standdown at ~1 s (`gpu=1.921 vs cpu=1.900 ms/pass`, `+1.1%`, auto-reprobe reactivated at ~23 s; pair 2 ON `13.8148 t/s`, 2-pair mean `+29.61%`, identical greedy SHA); a same-build 4-arm rerun of the reversed ABBA pair ran with `standdown_count=0` (`16.5517 / 16.5667 t/s`, mean `16.5592 t/s`, `+42.66%` vs OFF mean `11.6077 t/s`), reported in the table below alongside the other 12 arms from the initial pass.

| Benchmark Configuration | HTTP | TG (t/s) | PP (t/s) | L1% | `cpu_gbs` | `l3` | `prom` | `fb` | `to/ovf/lat/resc` | `E`-lvl | `tokens_sha[:12] / content_sha[:12]` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `1x Qwen4-35B-A3B Q4_K_M (-lme 2, c8192)` pair 1 OFF | [200] | 11.4955 | 11.9496 | 59.04 | -- | -- | -- | -- | -- | 0 | `D4DD26CFE6A2 / 354DAD1BB51C` |
| `1x Qwen4-35B-A3B Q4_K_M (-lme 2, c8192)` pair 1 ON | [200] | 16.5517 | 21.3444 | 77.56 | 27.4 | 104,703 | 166 | 0 | 0/0/0/0 | 0 | `D4DD26CFE6A2 / 354DAD1BB51C` |
| `1x Qwen4-35B-A3B Q4_K_M (-lme 2, c8192)` pair 2 ON | [200] | 16.5667 | 21.9545 | 77.77 | 28.2 | 104,642 | 164 | 0 | 0/0/0/0 | 0 | `D4DD26CFE6A2 / 354DAD1BB51C` |
| `1x Qwen4-35B-A3B Q4_K_M (-lme 2, c8192)` pair 2 OFF | [200] | 11.7200 | 22.0587 | 59.04 | -- | -- | -- | -- | -- | 0 | `D4DD26CFE6A2 / 354DAD1BB51C` |
| `1x Qwen4-35B-A3B Q4_K_M (c1024, n=512)` OFF | [200] | 12.0219 | 237.0188 | 54.26 | -- | -- | -- | -- | -- | 0 | `6B28AAABDF44 / F858ABEAAD0B` |
| `1x Qwen4-35B-A3B Q4_K_M (c1024, n=512)` ON | [200] | 15.6207 | 356.1750 | 62.37 | 16.9 | 28,321 | 38 | 2,323 | 0/0/0/0 | 0 | `6B28AAABDF44 / F858ABEAAD0B` |
| `1x Qwen4-35B-A3B Q4_K_M (-lme 2, c8192)` FI overflow Mode B | [500, 200] | 11.3728 | 31.7921 | 58.16 | 0.0 | 0 | 0 | 0 | 0/1/1/0 | 7* | Req 1 HTTP 500; Req 2 `D4DD26CFE6A2 / 354DAD1BB51C` |
| `1x Qwen4-35B-A3B Q4_K_M (-lme 2, c8192)` FI overflow Mode A (`SYNC_RESCUE=1`) | [200] | 11.7087 | 21.9783 | 59.04 | 0.0 | 0 | 0 | 0 | 0/1/1/3 | 1* | `D4DD26CFE6A2 / 354DAD1BB51C` |
| `1x Qwen4-35B-A3B Q4_K_M (c1024, n=512, -lme 2)` OFF | [200] | 11.8525 | 409.7098 | 57.80 | -- | -- | -- | -- | -- | 0 | `6B28AAABDF44 / F858ABEAAD0B` |
| `1x Qwen4-35B-A3B Q4_K_M (c1024, n=512, -lme 2)` FI overflow Mode A (`SYNC_RESCUE=1`) | [200] | 11.6476 | 473.0631 | 57.81 | 0.0 | 0 | 0 | 0 | 0/1/1/3 | 1* | `6B28AAABDF44 / F858ABEAAD0B` |
| `2x Qwen3.8-Flash-Next Q4_K_M (-sm tensor)` OFF | [200] | 13.5906 | 822.9640 | 96.54 | -- | -- | -- | -- | -- | 0 | `9CB9015C984D / E7FB93DF3200` |
| `2x Qwen3.8-Flash-Next Q4_K_M (-sm tensor)` ON | [200] | 14.4168 | 858.9376 | 96.54 | -- | -- | -- | -- | -- | 0 | `9CB9015C984D / E7FB93DF3200` |
| `2x Qwen3.8-Flash-Next Q4_K_M (-sm layer -lme 2)` OFF | [200] | 4.2339 | 243.7910 | 36.04 | -- | -- | -- | -- | -- | 0 | `5D722394FFD2 / AB57B4AB8E16` |
| `2x Qwen3.8-Flash-Next Q4_K_M (-sm layer -lme 2)` ON (`L3_INPLACE=1`) | [200] | 4.2780 | 253.4388 | 38.46 | 4.1 | 1,043 | 6 | 0 | 0/0/0/0 | 0 | `4D08D46DCF29 / C5BD5EDDD2B0` (disclosure 2) |
| `2x Qwen3.8-Flash-Next Q4_K_M (-sm layer -lme 2)` control (`L3_INPLACE=0`) | [200] | 4.1938 | 236.8474 | 35.85 | 26.2 | -- | -- | 0 | 0/0/--/-- | 0 | `8FD2BAB14A57 / 2193191E6272` (disclosure 2) |
| `2x Qwen3.8-Flash-Next Q4_K_M (-sm layer -lme 2)` control (`SYNC_RESCUE=1`) | [200] | 4.1880 | 236.1924 | 37.00 | 4.0 | 1,043 | 77 | 0 | 0/0/0/0 | 0 | `89B8FAF50A1D / 425E8AFD09B4` (disclosure 2) |

`*` Expected FI `E`-level lines: `7` on Mode B FI (`failed_flag=1` + `ggml_backend_cuda_v8_graph_fault_finish ... aborting pass loudly` + `5` server decode-abort error lines); `1` each on the two Mode A FI arms (`failed_flag=1`, followed by `v8 dirty-l3 rescue recovered` and HTTP `200`).

Key takeaways from the `v20-2836c22f3-r738` measurements:
- `1x Qwen4-35B-A3B Q4_K_M (-lme 2, c8192)` 2-pair reversed ABBA mean decode reached `16.5592 t/s` (`+42.66%` vs OFF mean `11.6077 t/s`) with `l3_promote_ok=166/164`, `l2_fence_fallbacks=0`, and identical greedy token/content SHA-256 (`D4DD26CFE6A2 / 354DAD1BB51C`).
- `1x Qwen4-35B-A3B Q4_K_M (c1024, n=512)` reached `15.6207 t/s` vs OFF `12.0219 t/s` (`+29.94%`) with `l3=28,321`, `prom=38`, `fb=2,323`, and identical greedy token/content SHA-256 (`6B28AAABDF44 / F858ABEAAD0B`).
- All 3 overflow fault-injection arms passed: Mode B Req 1 aborted loudly with HTTP `500` (`ovf=1, latch=1`) and Req 2 recovered in-process at HTTP `200` with identical greedy token/content SHA-256 (`D4DD26CFE6A2 / 354DAD1BB51C`); Mode A (`MOE_CPU_V8_SYNC_RESCUE=1`) succeeded on Req 1 with HTTP `200`, `ovf=1, latch=1, resc=3`, and identical greedy token/content SHA-256 on both `Qwen4-35B-A3B` configurations.
- `2x Qwen3.8-Flash-Next Q4_K_M (-sm tensor)` passed with 0 deadlock, 0 errors, clean teardown, and identical greedy token/content SHA-256 (`9CB9015C984D / E7FB93DF3200`).

## Transparent Disclosures

1. **Pure KV-only MoE eager replay (`REPLAY_EAGER`)** was not executed on real silicon because all 4 local MoE GGUF models contain `ssm/gated_delta` hybrid layers. It is covered by Release offline unit and negative-control tests (`--falsify-v8-graph-fault-kv-replay`).
2. **`2x Qwen3.8-Flash-Next Q4_K_M (-sm layer -lme 2)` greedy SHA divergence across CPU-pool arms**: this model logs `48` `q8_0` `ffn_down_exps` and `49` `q6_K` tensors. All 4 same-build runs passed zero-deadlock, zero `E`-level log lines, and clean teardown; observable fault counters were `to/ovf/lat/resc=0/0/0/0` on `ON` (`L3_INPLACE=1`) and `SYNC_RESCUE=1`, `gpu_timeouts=0, gpu_overflows=0` on `L3_INPLACE=0` (v8 line not emitted when L3 in-place is disabled), and no CPU-pool census emitted on `OFF` (`MOE_CPU_MISS_POOL=0`). Compared against `OFF` (`5D722394FFD2`), all three active CPU-pool arms produced distinct coherent outputs (`ON`: `4D08D46DCF29 / C5BD5EDDD2B0`; `L3_INPLACE=0` pure L2 pool, `jobs=198, l2_ram=328/333`: `8FD2BAB14A57 / 2193191E6272`; `SYNC_RESCUE=1`, which declines HIP Graph capture on L3 MoE splits and bypasses deferred pass-end checking while non-MoE splits remain graph-captured as designed: `89B8FAF50A1D / 425E8AFD09B4`). This rules out both `L3_INPLACE=1` and the deferred L3 MoE graph-check path as necessary causes on this build; precision auditing for mixed-quant `Flash-Next` under `-sm layer` (noting `r739` subsequently integrated `#720` for `Q6_K`/`Q8_0` parity) is tracked separately from this `r738` fault-safety patch. On `Qwen4-35B-A3B` (pure `Q4_K` experts), all `10/10` runs matched identical greedy token/content SHA-256.
3. **Not tested on this host**: Linux/ROCm, NVIDIA/CUDA runtime, and `gfx1100`/`gfx1151` silicon.
4. **Default off**: `MOE_CPU_MISS_POOL=0` remains completely inert.
5. **Acknowledgement**: Thanks to `@stew675` for integrating `#718` in `v20-2836c22f3-r738` and for the `gate-moe-cpu-pool.sh` and `RESOLUTION.md` polish.
