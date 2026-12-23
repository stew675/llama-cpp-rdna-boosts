# moe-two-tier-span-ring-and-peer-reuse-r604

Two standalone, bisectable commits on top of `v20-6a72ead81-r604` + `#613` + `#614`.

- **Upstream release**: `v20-6a72ead81-r604` (`origin/main` `648f270d0e107c4dafa9172ecffd30f173942fba`, base `6a72ead81`, `base_tree` `ad1374cb99ebff22069537737abc469c39f47fc1`, release `tree` `81d773e329b5db177e24f4b66b87197ae3dfedb8`).
- **`rdna-boosts-all.patch` SHA-256**: `117b9badcd89bbada992f7e245b17838e164ff209acf8b4b4a5060402f64f658`.
- **Branch / Campaign**: `wip/moe-two-tier-span-ring-and-peer-reuse-r604`.
- **Live PR**: `#616`.
- **Minimal prerequisites**: `#613` (`moe-tensor-split-prefill-staging-r604`) + `#614` (`moe-tensor-split-cold-handoff-and-l2-sink-r604`). Zero dependency on `#615` or `#617`.

## 7-PR Series Map (`#611` - `#617`)

| PR | Focus | Prereqs |
|---|---|---|
| `#611` | H1 telemetry denominator, heatmap hygiene, MTP tail-skip | none |
| `#612` | MoE host-lane safety guards + opt-in identity no-split | none |
| `#613` | Split-aware coalesced prefill spans + meta zero-copy L1 staging | none |
| `#614` | Split decode cold-miss peer handoff + shared L2 eviction sink | none |
| `#615` | Overflow-only L2 sizing, `qd=8` parallel startup, direct L2 fill | `#613` + `#614` |
| **`#616` (this PR)** | Two-tier span ring (`16L+64c`) + cross-device peer reuse | `#613` + `#614` |
| `#617` | Parallel `qd=12` decode-miss waves + sub-mirror batch repair | `#614` (co-applies with `#613`) |

> **Platform validation note**: Validated on Windows 11 + 2x AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB each, AMD PRO driver `32.0.31036.5004`, 64 GiB RAM, fast NVMe `F:`); Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` delivery gates have not been run yet (no native Linux host) -- ready for maintainer Linux validation and adaptation.

## Commit Manifest

| # | Patch file | `+ins / -del` | Bytes | SHA-256 | Target fold block(s) | Switch / default |
|---|---|---:|---:|---|---|---|
| `0001` | `0001-ggml-cuda-split-aware-two-tier-span-ring-sizing.patch` | `+448 / -64` | 38,755 | `c827fdf17176ee68599e3f9f862abbcb5eb3d7f23fcb882a5bea752f31a65d9f` | `0008` | `MOE_HOST_POOL_SPAN_TWO_TIER=1` (default ON; `=0` legacy 32 uniform); includes `[F1]` |
| `0002` | `0002-ggml-cuda-cross-device-portable-span-ring-peer-reuse.patch` | `+469 / -189` | 53,384 | `861692e810eeb4d8f0c3b332e3ee3fe235793e66a32228c4b341bdc7c582ebcd` | `0008` | `MOE_HOST_POOL_SPAN_PEER_REUSE=1` (default ON; `=0` disables peer reuse) |

Net diff across 2 files (`ggml/src/ggml-cuda/moe-expert-cache.cu`, `ggml/src/ggml-cuda/moe-span-ring-plan.h` [new, 77 lines]): `+917 / -253`.

## 0001 -- Split-aware two-tier span-ring sizing (`[F1]` included: `16L + 64c = 80`)

- **Why / stock bottleneck**: In split mode (`-sm tensor`) the `#613` two-tier layout was `8L+96c`. But `stage_span_fill_parallel()` deliberately keeps two `qd=8` batches in flight (`2 * 8 = 16` large buffers) and each window is the FULL host expert (`len = w.n * t.host_bytes`, not a slice stride). With only 8 large entries, batch 2 could not acquire: all 8 were `reading`, tier growth was refused by the 8-large cap, and `find_drainable_tier()` fell into `span_buf_drain_all_readers(b, true)` -> blocking `cudaEventSynchronize` under `g_mutex`. Measured on `2x Q4_K_M -sm tensor -ub 6144 MTP` (`DEDUP=0`): `ring=97 (96c+1L)`, `664.5 MiB` pinned, **`ring_wait=387.4 ms` (`387,415 us`)**, PP `900.02`, TG `33.70` (`peak 45.00`).
- **Mechanism**: Adds pure-C++ `moe-span-ring-plan.h`: `MOE_SPAN_RING_MAX = 32`, `MOE_SPAN_RING_SPLIT_LARGE = 16`, `MOE_SPAN_RING_SPLIT_COMPACT = 64`, `MOE_SPAN_RING_UNSPLIT_LARGE = 16`, `MOE_SPAN_RING_UNSPLIT_COMPACT = 64`, `MOE_SPAN_RING_CAP = 80`, with `static_assert`s proving `16*4 + 64 == 128 == 32*4`. Plan helpers: `moe_span_ring_budget_bytes_plan()`, `moe_span_ring_reclassify_compact_plan()`, `moe_span_ring_budget_allows_plan()`, `moe_span_ring_can_grow_tier_plan()`, `moe_span_ring_can_promote_compact_plan()`. `moe-expert-cache.cu` adds `span_ring_layout_invalidate_locked()` and `span_ring_reset_tiers_locked()`; `span_buf_ensure()` reclassifies `b.compact` strictly from `b.raw_bytes <= lo.compact_alloc` on every two-tier acquire instead of clearing it on live buffers; `g_pool_stage_span_two_tier` switches the layout.
- **Invariants / safety**: The pinned-byte ceiling is unchanged: every reachable growth, regrow (`first_idle`/`best_idle_any`), non-fitting drain, and reload promotion is checked against `<= 32 * full_alloc` (`128` units). If a model reload shrinks the layout, existing buffers may remain live but all growth and promotion are refused whenever total raw bytes exceed the new budget (`moe_span_ring_reclassify_compact_plan()` is the single source of truth). `MOE_HOST_POOL_SPAN_TWO_TIER=0` restores the legacy 32-entry uniform ring; `MOE_HOST_POOL_PIN_FAULT` diagnostic remains. `[F1]` adds zero extra pinned RAM: measured pinned stays `664.5 MiB` (`-ub 6144`) or `850.5 MiB` (`-ub 2048` / No-MTP).
- **Env switches**: `MOE_HOST_POOL_SPAN_TWO_TIER` (default `1`, `0` legacy uniform); `MOE_HOST_POOL_SHARED_SPAN_RING` (existing shared vs per-device ring); `MOE_HOST_POOL_PIN_FAULT` (existing diagnostic).

## 0002 -- Cross-device portable span-ring peer reuse

- **Why / stock bottleneck**: Under `-sm tensor`, sibling GPUs independently read the same expert spans from NVMe even when a peer already had the full expert in the portable pinned span ring. Stock staging had no cross-device reader tracking, so the same bytes were fetched repeatedly.
- **Mechanism**: `span_peer_reuse_on()`, `span_buf_bind_ev()`, `span_buf_record_reader()`, `span_buf_poll_drained()`, `span_buf_drain_all_readers()`, and `span_ring_forget_locked()`. Sibling GPUs are served directly from the portable pinned `g_span_buf[0]` with zero extra storage reads. Per-device event masks (`ev_dev[]` / `ev_mask`) track multiple readers of a span buffer; a buffer is only reused after all recorded readers are drained. Telemetry adds `peer_span_hits`, peer experts, and saved MiB.
- **Invariants / safety**: `MOE_HOST_POOL_SPAN_PEER_REUSE=0` disables the path. Readers are recorded before H2D and polled/drained before reuse; `span_buf_drain_all_readers()` handles peer streams under ring saturation. `span_ring_forget_locked()` preserves live buffers and reclassifies compact entries from actual `raw_bytes` on the next acquire with the same budget guard. The `MOE_SPAN_RING_CAP` / `32 * full_alloc` ceiling is unchanged. `MOE_HOST_POOL_SHARED_SPAN_RING=0` restores per-device rings; `MOE_HOST_POOL_PIN_FAULT` remains diagnostic.
- **Env switches**: `MOE_HOST_POOL_SPAN_PEER_REUSE` (default `1`, `0` disables), `MOE_HOST_POOL_SPAN_TWO_TIER` (as above).

### Env Switches

| Env var | Default | Kill switch / legacy | Behavior |
|---|---|---|---|
| `MOE_HOST_POOL_SPAN_TWO_TIER` | `1` (ON) | `0` = legacy 32 uniform | Split-aware two-tier span ring (`16L+64c`) |
| `MOE_HOST_POOL_SPAN_PEER_REUSE` | `1` (ON) | `0` disables peer reuse | Serve sibling GPUs from the portable pinned ring |
| `MOE_HOST_POOL_SHARED_SPAN_RING` | `1` (ON) | `0` = per-device rings | Existing shared vs per-device span ring |
| `MOE_HOST_POOL_PIN_FAULT` | unset | diagnostic | Existing pin-fault diagnostic |

## Cross-PR Sequencing & Compatibility

- **Prerequisites**: `#613` + `#614` in either order. Zero dependency on `#615` or `#617`. `#613`'s `split_span` and `#614`'s `split_cold`/`split_sink` APIs are the only cross-PR interfaces used; no shared hunks with `#611`/`#612`/`#615`/`#617`.
- **Budget parity**: `moe_span_ring_budget_allows_plan()` keeps the ring within `<= 32 * full_alloc` bytes, matching the historical ring ceiling and `#614`'s eviction-sink reserve accounting.

## Verification & Silicon Evidence

- **Apply**: `git apply --check --whitespace=error` PASS 2/2 on `r604 + #613 + #614` (tree `81d773e329b5db177e24f4b66b87197ae3dfedb8`).
- **Syntax / unit**: ROCm LLVM `clang++ --cuda-host-only -fsyntax-only`: 0 errors, 7 baseline warnings (`+0` new); MSVC `/std:c++17 /O2 /DNDEBUG /W4 /WX` external `test-moe-p4-p3-plan.cpp`: 211/211 CHECKs PASS, negative falsification (`16/64 -> 8/96`) exits `RC=1` (harness external to the patch).

### `[F1]` A/B on `2x R9700 Q4_K_M -sm tensor` (`DEDUP=0`, frozen heatmap prior, 1 warm-up + 2 reps; pre-`F1` `8L+96c` vs post-`F1` `16L+64c`)

| Arm | Pre-`F1` (`8L+96c`) | Post-`F1` (`16L+64c`) | Delta / parity |
|---|---|---|---|
| `-ub 6144 MTP` ring / pinned | `97 (96c+1L)`, `664.5 MiB` | `73 (64c+9L)`, **`664.5 MiB`** | same pinned budget |
| `-ub 6144 MTP` `ring_wait` | **`387.4 ms` (`387,415 us`)** | **`0.6 ms` (`634 us`)** | **`611x` lower** |
| `-ub 6144 MTP` PP / TG (t/s) | `900.02` / `33.70` (peak `45.00`) | **`944.22` (`+4.9%`)** / **`36.46` (`+8.2%`, peak `49.29`)** | coalesced rate `5,153.9 -> 5,272.6 MiB/s` |
| `-ub 6144 MTP` peer reuse | `25,335` hits / `37,471.2 MiB` | `25,336` hits / **`38,293.8 MiB`** (**`37.4 GiB`**) saved | 2/2 hashes non-deterministic pre-existing (`ub6144` note below) |
| `-ub 6144 No-MTP` ring / pinned / wait | `104 (96c+8L)`, `850.5 MiB`, `0.0 ms` | `80 (64c+16L)`, `850.5 MiB`, `0.0 ms` | flat |
| `-ub 6144 No-MTP` PP / TG (t/s) | `1,112.05` / `21.51` | `1,100.25` (`-1.1%`) / `21.66` (`+0.7%`) | 2/2 exact SHA vs Batch 1 (`a6d26435dba1b433`, `3671efb3d8f990e8`) |
| `-ub 2048 No-MTP` (warm paired) ring / pinned | `104`, `850.5 MiB` | `80`, `850.5 MiB` | `ring_wait=0.0 ms` both |
| `-ub 2048 No-MTP` PP / TG (t/s) | `706.00` / `22.90` | `692.21` / `22.63` | noise band; 2/2 exact `53e96a1ed4464ff0`, `d90c1b7535656da7` |

- **SHA-256 detail**: `-ub 6144 MTP` pre-`F1` reps `95a87cbcf7460f90`, `5842f60d9bcbd51e`; post-`F1` reps `dc7a74e8f76fce41`, `3671efb3d8f990e8`. Stock `r604` `-ub 6144` has a pre-existing cross-run non-determinism (stock itself varies between `2193191e6272bb7b`/`338848667e4591e1` and `3dd00a2e55c1e6fd`/`5842f60d9bcbd51e`); `-ub 2048 No-MTP` matches stock and Batch 1 bit-exactly.
- **Diagnostic arm**: `-ub 2048 MTP` still shows `ring=0, fallbacks ~26.9k` under both `8L+96c` and `16L+64c`; `#616` is not claimed to cure that arm. At `-ub 6144`, `peer_span_hits` stays `25.3k-25.6k` and saves `37.5-38.1 GiB` of duplicate NVMe reads.

## Reproduction Commands (Windows 11, 2x R9700)

```bat
set MOE_EXPERT_CACHE_STATS=1
set MOE_EXPERT_HEATMAP=load
set MOE_EXPERT_HEATMAP_DIR=%TEMP%\rdna4_prior_readonly
set HIP_VISIBLE_DEVICES=0,1
llama-server.exe -m F:\Qwen-Next\MoeModule\Qwen3.8-Flash-Next\Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf ^
  --load-mode dio --lazy-mode on --lazy-size 512 -c 32768 -ctk q8_0 -ctv q8_0 -fa on ^
  -b 2048 -ub 6144 -cmoe -lme auto -np 1 -sm tensor --seed 42
```
- Request: greedy `temperature=0, top_k=1, top_p=1.0, seed=42, ignore_eos=true, cache_prompt=false`, `n_predict=128`, 1 warm-up + 2 measured reps, `-lv 4` for `report_locked:` telemetry, clean `CTRL_BREAK_EVENT` stop. MTP arm adds `-md mtp-Qwen3.8-Flash-Next-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 4`; `-ub 2048` arms set `-ub 2048`. `MOE_EXPERT_CACHE_DEDUP=0` is the `r604` default; the A/B above is `DEDUP=0`.

*All measurements were captured on the Windows 11 2x R9700 host above. Full per-arm raw JSON and logs remain in the local ORCA evidence tree; every patch byte size, `--numstat`, and SHA-256 matches the staged manifest exactly.*
