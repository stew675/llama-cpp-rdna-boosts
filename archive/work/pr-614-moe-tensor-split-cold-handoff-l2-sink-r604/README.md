# moe-tensor-split-cold-handoff-and-l2-sink-r604

Two standalone, bisectable commits on top of pure `v20-6a72ead81-r604` (zero prerequisites; applies in either order).

- **Upstream release**: `v20-6a72ead81-r604` (`origin/main` `648f270d0e107c4dafa9172ecffd30f173942fba`, base `6a72ead81`, `base_tree` `ad1374cb99ebff22069537737abc469c39f47fc1`, release `tree` `81d773e329b5db177e24f4b66b87197ae3dfedb8`).
- **`rdna-boosts-all.patch` SHA-256**: `117b9badcd89bbada992f7e245b17838e164ff209acf8b4b4a5060402f64f658`.
- **Branch / Campaign**: `wip/moe-tensor-split-cold-handoff-and-l2-sink-r604`.
- **Live PR**: `#614`.
- **Minimal prerequisites**: None (2/2 commits apply solo on pure `r604` with `git apply --check --whitespace=error`).

## 7-PR Series Map (`#611` - `#617`)

| PR | Focus | Prereqs |
|---|---|---|
| `#611` | H1 telemetry denominator, heatmap hygiene, MTP tail-skip | none |
| `#612` | MoE host-lane safety guards + opt-in identity no-split | none |
| `#613` | Split-aware coalesced prefill spans + meta zero-copy L1 staging | none |
| **`#614` (this PR)** | Split decode cold-miss peer handoff + split-aware shared L2 eviction sink | none |
| `#615` | Overflow-only L2 sizing, `qd=8` parallel startup, direct L2 fill | `#613` + `#614` |
| `#616` | Two-tier span ring (`16L+64c`) + cross-device peer reuse | `#613` + `#614` |
| `#617` | Parallel `qd=12` decode-miss waves + sub-mirror batch repair | `#614` (co-applies with `#613`) |

> **Platform validation note**: Validated on Windows 11 + 2x AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB each, AMD PRO driver `32.0.31036.5004`, 64 GiB RAM, fast NVMe `F:`); Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` delivery gates have not been run yet (no native Linux host) -- ready for maintainer Linux validation and adaptation.

## Commit Manifest

| # | Patch file | `+ins / -del` | Bytes | SHA-256 | Target fold block(s) | Switch / default |
|---|---|---:|---:|---|---|---|
| `0001` | `0001-ggml-cuda-split-decode-cold-miss-peer-handoff.patch` | `+578 / -87` | 39,728 | `55c8860c0dc674c65c892774f5502c20f336bfcf7c9910a45aab2e5213ce87bf` | `0008` | Default ON (`MOE_DEVREMAP_SPLIT_COLD_SHARE=1`; 32-slot portable cold-miss handoff ring) |
| `0002` | `0002-ggml-cuda-split-aware-shared-L2-eviction-sink.patch` | `+1,423 / -28` | 85,752 | `9650240fcaeb51316923be7ae6a5cf06274f8e68281b0f34cbb07f44c8fc7b19` | `0000`, `0001`, `0008`, `0012` | `MOE_HOST_POOL_SINK_SPLIT=1` (default ON); meta `moe_cache_split_scope` |

Net diff across 9 files (`ggml/src/ggml-cuda/moe-expert-cache.cu`, `ggml/src/ggml-cuda/moe-expert-cache.h`, `ggml/src/ggml-cuda/moe-split-cold-plan.h`, `ggml/src/ggml-cuda/moe-split-sink-plan.h`, `ggml/src/ggml-backend-impl.h`, `ggml/src/ggml-backend-meta.cpp`, `ggml/src/ggml-cpu/ggml-cpu.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-rpc/ggml-rpc.cpp`): `+2,001 / -115`.

## 0001 -- Split decode cold-miss peer handoff

- **Why / stock bottleneck**: Under `-sm tensor`, when one GPU missed both L1 and L2 for a sliced expert, the peer GPU independently read the same expert bytes from NVMe. The stock bounce/cold path had no cross-device handoff for split-decode misses, duplicating disk traffic and serializing cold starts.
- **Mechanism**: Adds pure-C++ `moe-split-cold-plan.h` with `moe_split_cold_popcount32_plan()`, `moe_split_cold_geom_ok_plan()`, `moe_split_cold_use_h2d_plan()`, `moe_split_cold_byte_cap_plan()`, `moe_split_cold_can_grow_plan()`, `moe_split_cold_record_alloc_fail_plan()`, and `moe_split_cold_should_reset_global_plan()`. `moe-expert-cache.cu` adds `split_cold_geom_ok()`, `split_cold_want_mask_locked()`, `split_cold_slot_drained_locked()`, `split_cold_release_host_locked()`, `split_cold_free_locked()`, `split_cold_acquire_locked()`, and `read_expert_bytes_locked()`. The first GPU reads the full expert once and publishes it into a portable pinned ring of up to 32 slots; the peer takes its own slices from that ring. 2D copies are chunked at `MOE_MAX_SDMA_2D_HEIGHT = 16384` rows.
- **Invariants / safety**: `MOE_DEVREMAP_SPLIT_COLD_SHARE=0` disables the handoff; `MOE_DEVREMAP_SPLIT_COLD_SLOTS` defaults to `32`; `MOE_SPLIT_COLD_MAX_BYTES` caps the ring at `128 MiB`; `split_cold_slot_drained_locked()` refuses live slots; `moe_stream_is_capturing()` guards capture; the global reset is gated by `moe_split_cold_should_reset_global_plan()`. `split_cold_acquire_locked()` lazily calls `cudaHostAlloc` + the WDDM headroom query on first misses under `g_mutex` (up to 32 slots), matching the pre-existing bounce-ring pattern: a bounded one-time stall, not steady state.
- **Env switches**: `MOE_DEVREMAP_SPLIT_COLD_SHARE` (default `1`, `0` kill), `MOE_DEVREMAP_SPLIT_COLD_SLOTS` (default `32`), `MOE_HOST_POOL_H2D` (existing diagnostic).

## 0002 -- Split-aware shared L2 eviction sink

- **Why / stock bottleneck**: The shared full-expert host pool assumed an unsplit demotion path. Under `-sm tensor`, each device holds only a slice, so demoting a slice into the shared L2 pool needed split-aware slice geometry, per-device stream ordering, and a way to know when every partial of a Meta split has completed before reuse/eviction. Without that, split decode could either stall on over-conservative syncs or race stale partials.
- **Mechanism**: Adds pure-C++ `moe-split-sink-plan.h` (`moe_sink_slice_geom_ok_plan()`, `moe_sink_partial_cap_plan()`, `moe_sink_stale_age_plan()`, `moe_sink_retire_blocks_lru_plan()`, `moe_sink_ring_pick_slot_plan()`, `moe_sink_stream_ring_drained_plan()`, `moe_sink_dev_post_compute_drained_plan()`, `moe_sink_post_compute_drained_plan()`, `moe_sink_can_release_on_copy_fail_plan()`, `moe_sink_should_reset_global_plan()`). Appends `moe_cache_split_scope` to `ggml_backend_i` (`NULL` in CPU/RPC backends, CUDA + meta export it). `ggml-backend-meta.cpp` adds an RAII `ggml_backend_meta_split_scope_guard` around `ggml_backend_meta_graph_compute()` covering all subgraphs, `reduce_scatter`, `allreduce_fallback`, and `all_gather`; `meta_depth` skips epoch/count updates for nested subgraphs and records only when the full Meta split exits. `moe-expert-cache.cu` moves event state to device-global `g_sink_dev_state[GGML_CUDA_MAX_DEVICES]` (up to `MOE_SINK_MAX_DEV_STREAMS = 8` streams, `MOE_SINK_POST_EV_RING = 8` slots per stream), gates all event recording on atomic `g_sink_split_pending_partials`, and adds `pool_sink_demote_split_locked()`, `pool_sink_register_table_locked()`, `pool_sink_sync_table_counts_locked()`, `pool_sink_reap_partials_locked()`, `pool_sink_partial_post_compute_drained_locked()`, `sink_dev_note_split_compute_end_locked()`, `pool_fence_cold_streams_on_slot_locked()`, `pool_cold_touch_and_fence_locked()`, `pool_record_cold_stream_locked()`, `pool_sink_on_table_standdown_locked()`, `moe_cache_split_scope()`, and `moe_cache_pass_end()`.
- **Invariants / safety**: With no pending partials there are **zero** `cudaEventRecord` calls and zero pool scans; with partials, at most one event per device/stream per complete Meta split. `moe_sink_ring_pick_slot_plan()` never overwrites an unsignaled event; if all 8 slots are in flight it returns `-1` (conservative block). `n_streams <= 0` or a null stream returns `false` / marks `dirty`; stream overflow (`> 8`) sets `stream_overflow=1` and blocks until sync. `moe_cache_shrink_arena()` passes `synced=true` and `stand_down_table_locked()` calls it after `moe_cache_sync_devices_locked()`. `pool_record_cold_stream_locked()` early exit sets `cold_stream_dirty[dev] = true`. `MOE_HOST_POOL_SINK_SPLIT=0` is the kill switch; `MOE_HOST_POOL_SINK_SPLIT_SPARE` keeps `P2a` reserve parity.
- **Env switches**: `MOE_HOST_POOL_SINK_SPLIT` (default `1`, `0` kill), `MOE_HOST_POOL_SINK_SPLIT_SPARE` (default `-1` = auto parity).

### Env Switches

| Env var | Default | Kill switch / legacy | Behavior |
|---|---|---|---|
| `MOE_DEVREMAP_SPLIT_COLD_SHARE` | `1` (ON) | `0` disables handoff | Cross-device split decode cold-miss peer handoff |
| `MOE_DEVREMAP_SPLIT_COLD_SLOTS` | `32` | lower/higher slot count | Portable cold-miss handoff ring slots |
| `MOE_HOST_POOL_SINK_SPLIT` | `1` (ON) | `0` disables split sink | Split-aware multi-device D2H assembly into shared L2 pool |
| `MOE_HOST_POOL_SINK_SPLIT_SPARE` | `-1` (auto) | explicit slot reserve | Split-sink spare slots for `P2a` reserve parity |

## Cross-PR Sequencing & Compatibility

- **`#614` <-> `#612`**: Both append one trailing function pointer to `ggml_backend_i` across the same five files (`ggml/src/ggml-backend-impl.h`, `ggml/src/ggml-backend-meta.cpp`, `ggml/src/ggml-cpu/ggml-cpu.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-rpc/ggml-rpc.cpp`). Whichever PR lands second keeps **both** fields (`moe_cache_identity_nosplit` then `moe_cache_split_scope`). Zero runtime overlap: `#612` is inert under the meta backend and `#614`'s `split_scope` is meta-only.
- **`#613` + `#614`** are the minimal pair for the measured `-sm tensor` prefill arm. **`#615` and `#616`** require `#613` + `#614`; **`#617`** requires only `#614` and co-applies cleanly with `#613`. `#611` has no overlap.

## Verification & Silicon Evidence

- **Apply**: `git apply --check --whitespace=error` PASS 2/2 on pure `r604` (tree `81d773e329b5db177e24f4b66b87197ae3dfedb8`); also verified co-applied with `#613`.
- **Syntax / unit**: ROCm LLVM `clang++ --cuda-host-only -fsyntax-only`: 0 errors, 7 baseline warnings (`+0` new); MSVC `/std:c++17 /O2 /DNDEBUG /W4 /WX` external `test-moe-split-plan.cpp`: 89/89 CHECKs PASS, negative falsification `RC=1` (harness external to the patch).

### Combined `#613` + `#614` Silicon (`2x R9700 Q4_K_M -sm tensor -ub 2048`, `DEDUP=0`, frozen heatmap prior, 1 warm-up + 2 reps)

| Arm | Status | Load (s) | PP (t/s) | TG (t/s) | Peak WS / Priv (GiB) | Greedy SHA-256 / notes |
|---|---|---:|---:|---:|---|---|
| Stock `r604` `-sm tensor -ub 2048 MTP` | **CRASH** | `54.93` | -- | -- | `16.35 / 21.04` | `bad allocation` + `GGML_ASSERT` at tok 4281 |
| `#613` + `#614` `-sm tensor -ub 2048 MTP` | `rc=0` | `53.48` | `168.66` | `32.60` (peak `43.82`) | `19.95 / 23.36` | rep1 exact `d90c1b7535656da7`; fix is combined-stack |
| `#613` + `#614` `-sm tensor -ub 2048 No-MTP` | `rc=0` | `51.41` | `728.85` | `21.62` | `19.34 / 20.72` | 2/2 exact `53e96a1ed4464ff0`, `d90c1b7535656da7` |

| Telemetry (`#613` + `#614`, `-ub 2048 No-MTP`) | Stock `r604` | Combined stack |
|---|---|---|
| `submirror_hits` / `submirror_repairs` | `103,830` / `7,050` (`hit=93.64%`) | `106,839` / **`4,041` (`-42.7%`)** (`hit=96.36%`) |
| `submirror_fallbacks` / `sync_free` | `0` / `100.00%` | `0` / `100.00%`; `hit=96.36%`, `timeouts=0` |
| Zero-copy L1 | `zc_hits=376`, `57,585.9 MiB` (`56.2 GiB`) saved | `zc_hits=3,384`, `383,260.7 MiB` (`374.3 GiB`) saved |
| Coalesced prefill | `0` | `86,045` reads, `131,794.5 MiB` (`1.53 MiB/read`), `4.9 ms` ring wait |

- **Attribution**: the stock `-sm tensor -ub 2048 MTP` crash fix, the `-42.7%` `submirror_repairs` drop, and the prefill numbers come from the combined `P1 + P2b + P2a` run (`#613` + `#614`); no isolated `#614`-only silicon arm was measured. `#614` also depends on the `#612` iface tail ordering when both are in one tree (see Sequencing).

## Reproduction Commands (Windows 11, 2x R9700)

```bat
set MOE_EXPERT_CACHE_STATS=1
set MOE_EXPERT_HEATMAP=load
set MOE_EXPERT_HEATMAP_DIR=%TEMP%\rdna4_prior_readonly
set HIP_VISIBLE_DEVICES=0,1
llama-server.exe -m F:\Qwen-Next\MoeModule\Qwen3.8-Flash-Next\Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf ^
  --load-mode dio --lazy-mode on --lazy-size 512 -c 32768 -ctk q8_0 -ctv q8_0 -fa on ^
  -b 2048 -ub 2048 -cmoe -lme auto -np 1 -sm tensor --seed 42
```
- Request: greedy `temperature=0, top_k=1, top_p=1.0, seed=42, ignore_eos=true, cache_prompt=false`, `n_predict=128`, 1 warm-up + 2 measured reps, `-lv 4` for `report_locked:` telemetry, clean `CTRL_BREAK_EVENT` stop. Apply `#613` alongside `#614` for the measured prefill arm; MTP arm adds `-md mtp-Qwen3.8-Flash-Next-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 4`.

*All measurements were captured on the Windows 11 2x R9700 host above. Full per-arm raw JSON and logs remain in the local ORCA evidence tree; every patch byte size, `--numstat`, and SHA-256 matches the staged manifest exactly.*
