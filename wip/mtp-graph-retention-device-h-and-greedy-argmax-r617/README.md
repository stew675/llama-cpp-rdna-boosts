# Wave 1 PR-3: Decode Graph Cache Retention, M4-D Ping-Pong, and MTP-CHAIN Phase 1 (incl. `-sm tensor` Multi-Lane)

Base: `v20-6a72ead81-r617` (`6a72ead81` + `rdna-boosts-all.patch` @ `a9dbc1af`, `tree d29c824d681e15d79e8c58552b49c83586ee690f`, `all_patch` SHA-256 `dad868e4c5ad3977cfd61b30979604f5a5ed02a4ed4f7848a976943ea0480292`)

Patches (3-commit series, pure LF, no BOM, 100% ASCII, `git diff --check` clean):
- `0001-ggml-cuda-keep-captured-decode-graphs-across-compute.patch` (`20,171` B, SHA-256 `A663092E54BC4962E1E2CFEC9231F9D4266A3DF8F65A0D83955C546D6ECDA44B`)
- `0002-mtp-M4-D-device-resident-2-slot-ping-pong-h_nextn-ch.patch` (`33,637` B, SHA-256 `7E500DDC6D99FEAE7B89993A68252BC7E4EB2FE8268679ADE6D8C4EE5E4A2F37`)
- `0003-mtp-MTP-CHAIN-phase-1-exact-greedy-device-argmax-WDD.patch` (`65,446` B, SHA-256 `3DA94644A961270C33091A23DE0DBA97EDCD86401AD0BA1C1BBA95A6767FF058`)

Rebased mechanically onto `r615` with zero logic drift vs the silicon-verified `r604` series:
- `0001`: kept `r607`'s `&& moe_cache_capture_safe(cuda_ctx->device, cgraph);` inside `graph_compatible`.
- `0002`: kept `#611`'s `nextn_tail_skip` field/init/equality lines alongside `h_nextn_draft_*`.
- `0003`: reused `r615`'s existing `#include <atomic>` and placed `skip_samplers` in `llama_context::graph_params`.

## Commit 1: `ggml-cuda` Decode Graph Cache Retention

### Problem
Two replay-guard false positives forced full recapture of every MTP verify graph split on each request:
1. `ggml_cuda_graph_props_match` compared the `ggml_backend_buffer*` pointer handle even when `ggml_backend_sched_drop_buffers` re-created buffer objects over identical tensor addresses and geometry.
2. `ggml_cuda_graph_shape_sig` only mixed the first and last node geometry, causing cache collisions across `n_kv` 256-cell pad boundaries.

### Mechanism & Safety
- Compare tensor header without the buffer handle while still checking buffer-type object, usage, and nullness (`GGML_CUDA_GRAPH_IGNORE_BUFFER=0` disables).
- Mix all node/source data pointers and geometry into the shape signature (`GGML_CUDA_GRAPH_KEY_SHAPE=0` disables).
- Check `ggml_cuda_graph_is_multi_token(cgraph)` before computing the graph key so prefill splits skip the walk.
- Cap `cuda_graphs` at 256 entries with LRU eviction via pure helper `ggml/src/ggml-cuda/graph-cache-lru.h` (`GGML_CUDA_GRAPH_MAX_ENTRIES`).
- Bump `ggml_cuda_graph_mem_freed()` on plain `cudaFree`.

## Commit 2: `M4-D` Device-Resident 2-Slot Ping-Pong `h_nextn` Chaining

### Problem
Chained MTP draft steps copied `h_nextn` rows through the host between steps. Under `-sm tensor`, `ctx_dft` and `ctx_tgt` each hold a separate Meta device wrapper over `[ROCm0, ROCm1]`, so pointer comparison (`model.dev_output() != ctx_tgt->model.dev_output()`) falsely rejected `M4-D`.

### Mechanism & Safety
- Adds a 2-row-per-seq device ping-pong buffer (`h_nextn_draft_dev`) chained by `SET_ROWS`/`GET_ROWS` with alternating write slots (`LLAMA_MTP_DRAFT_DEV_H=0` disables).
- Pure helper `mtp_draft_dev_h_devices_compatible()` in `src/llama-mtp-helpers.h` accepts identical handles or two Meta wrappers over equal ordered simple-device lists.
- Reuses the same `MIRRORED` Meta buffer path as target `h_nextn_dev`.

## Commit 3: `MTP-CHAIN` Phase 1 Exact Greedy Device Argmax + Multi-Lane `-sm tensor`

### Problem
Reading full F32 draft logits back to the host for greedy argmax stalls WDDM decode. Under `-sm tensor`, the Meta device has `reg == nullptr` and splits logits along the vocabulary (`AXIS_0`, e.g. `[124160 | 124160]` for 248,320 vocab).

### Mechanism & Safety
- Launches `ggml/src/ggml-cuda/mtp-greedy.cu` (`0 B` scratch, `0` spills on `gfx1100`/`gfx1151`/`gfx1201`) producing `{id, max_val, any_bad}` per lane, fenced with `__threadfence()` and `__threadfence_system()` plus WDDM `hipStreamQuery` flush (`LLAMA_MTP_DEV_GREEDY=0` disables).
- Multi-lane `-sm tensor` support resolves per-simple-device proc addresses via `ggml_backend_meta_dev_simple_dev()`, validates split plans with `mtp_greedy_lane_spans()`, launches each lane on its own stream with global `col_base`, and merges `{id, max_val, any_bad}` on host with `mtp_greedy_merge_lanes()` (0-ULP exact, strict lowest global id tie-break, NaN/+Inf poisoning).
- Unsupported shapes (views such as `--spec-draft-mtp-vocab`, multi-row, gaps/overlaps, >16 lanes) and `p_min > 0` / `temp > 0` / `suppress_tokens > 0` keep the existing host fallback.

## Real-Silicon Verification (2x AMD Radeon AI PRO R9700, `gfx1201`)

Verified on `v20-6a72ead81-r604` on Windows 11 / 64 GiB RAM (Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` gates were not run on this host):
- `2x IQ3_S -sm layer -ub 2048` MTP (combined decode verification arm vs stock `r604`): draft median `6.332 -> 5.581 ms` (`-11.86%`), verify median `28.586 -> 27.465 ms` (`-3.92%`), PP `2739.69 -> 2825.18 t/s` (`+3.12%`), `4/4` `0-ULP` SHA-256 exact. (isolated without unrelated experiments: `4/4` exact parity, `TG 95.23 -> 98.76 t/s`, peak `105.44 t/s`.)
- `2x IQ3_S -sm tensor -ub 2048` MTP (pristine idle ON vs OFF A/B on the same binary; zero concurrent compiles, zero PDH polling):
  - `S5` ON (`M4-D: yes`, `MTP-CHAIN Ph1: yes (2 lanes)`, `raw_fb=0`, `L2=0.0 MiB`): `PP 3142.55 t/s`, `TG 100.90 t/s`, `d_med 5.684 ms`, `dur_g/call 5.7741 ms`, `v_med 27.102 ms`.
  - `S6` OFF (`M4-D: no`, `MTP-CHAIN Ph1: no`, `L2=0.0 MiB`): `PP 3138.65 t/s`, `TG 100.92 t/s`, `d_med 5.978 ms`, `dur_g/call 6.0458 ms`, `v_med 26.377 ms`.
  - Delta (`ON - OFF`): `dur_g/call -0.2717 ms (-4.49%)`, `d_med -0.294 ms (-4.92%)`, `PP +3.90 t/s (+0.12%)`, `TG -0.02 t/s (-0.02%, tied)`, `4/4` `0-ULP` SHA-256 exact (`cab9.../c2b9.../055d.../97dd...`). Both env kill switches remain available.
- `2x Q4_K_M -sm tensor -b 6144 -ub 6144` MTP (2x `Q4_K_M` `-sm tensor` MTP arm): `OK / RC=0`, `M4-D: yes`, `MTP-CHAIN Ph1: yes (2 lanes)`, `raw_fb=0`, TG `34.48 t/s` (peak `43.82`, `1.67x` vs No-MTP arm No-MTP `20.69 t/s`).

## CPU-Only Verification on Pure `base-r615`

- Standalone MSVC `/W4 /WX` `test_pr3.cpp`: `9,253/9,253` checks passed (`RC=0`), `--falsify` `RC=1`.
- ROCm `clang++` `mtp-greedy.cu` device compile: `gfx1100`, `gfx1151`, `gfx1201` all `RC=0`, `0` errors, `0` warnings, `0 B` scratch, `0` SGPR/VGPR spills.
- Forward + reverse apply matrix on pure `v20-6a72ead81-r617` (and `r615`): `PASS` solo and combined with the sibling prefill-merge and balanced-vocab PRs in any order.
