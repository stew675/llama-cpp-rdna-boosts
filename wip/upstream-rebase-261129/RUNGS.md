# The ladder — 19 rungs from `919794500` onto `db1165480`

One rung per delivery block, in release order.  Each rung is **one `git cherry-pick`** of the block commit
onto `rebase-r383` in `~/llama.cpp`, its conflicts resolved by hand, then `~/bin/build-llama-rocm`, then the
coherence run, then the rung's log line written **here** before the next rung starts.

Method and exit criteria: [`README.md`](README.md) §1.  Decision points: [`DECISIONS.md`](DECISIONS.md).

**Reference points**

| what | value |
|---|---|
| ladder branch | `rebase-r383` in `~/llama.cpp`, created at `db1165480` |
| r382 binaries (the shipping reference / A/B baseline) | `~/llama.cpp/build-rocm/bin-r382` |
| coherence reference text | **`100 chars sha=1c5d32ac537d`** (`Qwen3.5-4B-Q8_0`, 1 GPU, `-sm layer`, `--seed 42 --temp 0 -n 20`) |
| the ladder's own build | `cd ~/llama.cpp && ~/bin/build-llama-rocm` (`build-rocm`, ROCm 10.2.0, VMM off) |
| pre-R05 FA instance set | `EXTRA_CMAKE_FLAGS='-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q4_1-q4_1;q5_0-q5_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;f8_e4m3-f8_e4m3'` (the r382 cache names `iq4_nl-iq4_nl`, which block 05 legalises) |

## Ledger

| rung | blk | source commit | conflicts | decisions | status |
|---|---|---|---|---|---|
| R00 | 00 | `a46ca023c` | 5 files (6 regions) | — | **DONE 2026-11-29** — `c147e520d`; text `1c5d32ac537d` == bin-r382; `test-alloc` PASS (GLU-inplace + upstream's scratch test); `MUL_MAT_ID` **1097/1097** |
| R01 | 01 | `0196c6949` | 0 | — | **DONE 2026-11-29** — `7291568bd`, clean apply; 3-GPU `-sm tensor` text `1c5d32ac537d` == bin-r382; pipeline census: `3 GPUs, 1024 KB chunked kernel staging + 32 MB copy-engine staging per GPU` |
| R02 | 02 | `c6fa98a0e` | 2 | | **DONE 2026-11-29** — `ab0f471aa`; unions (`rs_replay` + `n_rs_batch` in `llama-cparams.h`, both new tests in `tests/CMakeLists.txt`); text `1c5d32ac537d`; `test-speculative-adaptive` PASS |
| R03 | 03 | `b12e00817` | 16 files / 23 regions | **D4 OPEN**, D5 | **DONE 2026-11-29** — `160543524`; text `1c5d32ac537d`; `GATED_DELTA_NET` op matrix PASS (one test-tolerance amendment, §R03.4); build green.  With MTP the target now reports `n_rs_seq=3`, **`rs_replay=true`**, `n_rs_batch=4`: upstream replay is the live rollback path and the delivery's snapshot path is a fallback — D4 |
| R04 | 04 | `a81c2620b` | 3 | D1 | not started |
| R05 | 05 | `015b1fb31` | 13 + rename/delete | D1 | not started |
| R06 | 06 | `e36c79674` | 1 | D8 | not started |
| R07 | 07 | `255178d60` | 3 | D8 | not started |
| R08 | 08 | `388c0b282` | 8 | D2, D9, D10 | not started |
| R09 | 09 | `e66f6c5fd` | 11 | D7 | not started |
| R10 | 10 | `a83d0b580` | 12 | D2 | not started |
| R11 | 11 | `3d0e343ec` | 8 | D3 | not started |
| R12 | 12 | `c235b3b22` | 6 | D9 | not started |
| R13 | 13 | `d8f1008af` | 3 | — | not started |
| R14 | 14 | `6a16fbbe1` | 3 | D4 | not started |
| R15 | 15 | `03b79645e` | 0 | D7 | not started |
| R16 | 16 | `85881b01b` | 1 | — | not started |
| R17 | 17 | `b9a3c9b6e` | 1 | — | not started |
| R18 | 0300 | `a3ca9de0a` | 1 | D6 | not started |

---

# R00 — block 00, foundation  ·  **DONE 2026-11-29** — `c147e520d`

```
git cherry-pick a46ca023c        # 36 files, +1068/-259
```

| exit criterion | result |
|---|---|
| conflicts | 5 files / 6 regions (below) |
| markers | clean |
| build | green (`all`), with the pre-R05 FA instance set above |
| coherence | **`100 chars sha=1c5d32ac537d`** == bin-r382 |
| `test-alloc` | PASS (incl. the delivery's `test_glu_inplace` and upstream's new `test_graph_optimize_scratch`) |
| `test-backend-ops -o MUL_MAT_ID` | **1097/1097** (upstream added 19 cases; the delivery's `mm_ids_helper_512_10` re-ported cleanly) |

## R00.1 The five resolutions

| path | ours | upstream | resolution |
|---|---|---|---|
| `ggml/src/ggml-backend-meta.cpp` | `TAG_META_UNALLOC_ALIAS` cold-helper dispatcher (issue #170/#184); a non-meta view/host tensor returns `SPLIT_AXIS_NONE` | `dc8e7ebf5` "TP: can assign data to single device" changed the host-view return to `SPLIT_AXIS_UNKNOWN` and made `NONE` a *positive* "all data on one device" state | **upstream's semantics, our structure**: keep the cold helper + chain resolution, return `UNKNOWN` at all three "not in a meta buffer" sites (the two chain branches and the host-view branch).  `NONE` now means "split state known, one device" — a host view has no such state.  **D6** |
| `src/llama-memory-recurrent.cpp` | `this->n_rs_seq` (-Wshadow sweep) | `d35dc4d9e` "GDN: replay instead of rollback" added `rs_replay` and a `%2u rs_seq%s` log field | **union**: `this->n_rs_seq = 0; rs_replay = false;` and upstream's log format with `this->n_rs_seq` |
| `src/llama-quant.cpp` | renamed a shadowing lambda parameter to `name_l` | upstream renamed the lambda parameter to `tname` (also de-shadows) | **take upstream's** — the shadow fix is upstream's own now |
| `src/models/kimi-linear.cpp` | `-Wshadow` rename `d_inner` → `d_inner_qkv` | upstream moved to `build_lora_mm` (LoRA support) and dropped `q_w`/`k_w`/`v_w` | **upstream's structure + our rename** (`d_inner_qkv`) |
| `tests/test-alloc.cpp` | the delivery's `test_glu_inplace` (r323) | upstream's new `test_graph_optimize_scratch` + `test_backend_graph_optimize_scratch` | **union**: both tests, both `run()` lines.  The first union attempt put the `run()` union through the wrong branch and broke `main()`; repaired in the same rung (`git commit --amend`) |


---

# R01 — block 01, hybrid HIP all-reduce  ·  **DONE 2026-11-29** — `7291568bd`

Clean apply (4 files, +2901/−49, incl. the new `ggml/src/ggml-cuda/allreduce-hip.cu`).  No conflict: upstream's
new `ec3dac264` (HIP DPP/swizzle `warp_reduce_sum`) is a **warp reduction**, not the cross-device all-reduce
this block owns, so the two coexist in `common.cuh`.

Verified: 3-GPU `-sm tensor` text `1c5d32ac537d` == bin-r382; `-lv 4` census
`ggml_cuda_ar_pipeline_init: initialized HIP AllReduce pipeline: 3 GPUs, 1024 KB chunked kernel staging + 32 MB
copy-engine staging per GPU`.

# R02 — block 02, adaptive MTP draft depth  ·  **DONE 2026-11-29** — `ab0f471aa`

Two conflicts, both unions:

| path | ours | upstream | resolution |
|---|---|---|---|
| `src/llama-cparams.h` | `n_rs_batch` | `rs_replay` (from `d35dc4d9e`) | keep **both** fields |
| `tests/CMakeLists.txt` | `test-speculative-adaptive`, `test-spec-type-exclusion` | `test-quantize-target` | keep **all three** registrations |

Verified: text `1c5d32ac537d`; `test-speculative-adaptive: all tests OK`.

# R03 — block 03, chunked gated-delta-net prefill  ·  **DONE 2026-11-29** — `160543524`

**This is the rung upstream's replay rewrite collided with.**  `d35dc4d9e` (*GDN: use replay instead of
rollback*, 52 files) replaced the K-snapshot GDN API with `ggml_gated_delta_net_ext(..., pend_k, pend_v,
pend_gb, n_rep, keep)` (K == 1 only), deprecated `ggml_gated_delta_net(..., K)`, and made `rs_replay` the
automatic rollback mode for every delta-net/KDA arch when `n_rs_seq > 0`.  `7b74cb92d` (*graph: read recurrent
states in place*) added `in_place`/`from_cache` to `build_rs` and `get_rs_snapshots()`/`get_rs_rep()`.

## R03.1 The two API models, and how they were unioned

The delivery's block 03 is a **K-snapshot rollback**: `ggml_gated_delta_net(..., K, n_rs_batch)` writes up to
K per-token state snapshots and the chunked prefill kernel may skip them when the batch exceeds `n_rs_batch`.
Upstream's is a **replay**: keep one state plus the pending inputs of the last ubatch and replay them on
rollback.

Resolution: **keep both, with our bound moved off upstream's op-param slots.**

| path | resolution |
|---|---|
| `ggml/include/ggml.h` | both declarations: upstream's `ggml_gated_delta_net_ext(...)` unchanged, and the delivery's `ggml_gated_delta_net(ctx, ..., K, n_rs_batch)` kept **non-deprecated** (upstream's `ext` is K == 1; the delivery needs K > 1).  The `GGML_DEPRECATED` wrapper is removed. |
| `ggml/src/ggml.c` | `ggml_gated_delta_net_impl` gains the trailing `n_rs_batch`; `ext` passes `0`; the K form passes it through.  **`n_rs_batch` moves from op param 1 to op param 3** — upstream uses 1 = `n_pend` and 2 = `keep`.  This was a real silent collision the auto-merge created: the merged `gated_delta_net.cu` read param 1 as *both* `n_rs_batch` (block 03) and `n_pend` (replay). |
| `ggml/src/ggml-cuda/gated_delta_net.cu` | the chunked dispatch reads `op_params_i32(dst, 3)` for `n_rs_batch`; `rep.n_pend` keeps param 1. |
| `ggml/src/ggml-vulkan/ggml-vulkan-debug.cpp` | clone branches on `K > 1` → the K form (bound = param 3), else `ext` (keep = param 2). |
| `src/models/delta-net-base.cpp` | `build_recurrent_attn` keeps upstream's `rs_replay` dispatch first, then the delivery's `if (!keep) { upstream K=1 path }` + the K-snapshot path (`keep = n_rs_seq > 0`).  `build_delta_net()` uses upstream's `ext` (K=1). |
| `src/llama-memory-*` | ctor/forwarding union: `bool rs_replay, uint32_t n_rs_batch` in that order; `llama-memory-hybrid-iswa` passes `false, n_rs_batch`; the recurrent accessors keep upstream's `get_rs_replay`/`get_rs_snapshots`/`get_rs_rep` **and** the delivery's `get_n_rs_seq`/`s_src`. |
| `src/llama-memory-recurrent.cpp` | moved-cell resolution: the common `std::swap(dst_cell.rs_max, src_cell.rs_max)` stays (both sides added it); upstream's `if (!rs_replay) src_cell.rs_max = 0;` is kept.  `cell.rs_max = n_seq_tokens <= n_rs_seq + 1 ? ...` is **upstream's own bound** and identical to the delivery's (the delivery's `n_rs_batch` is the *GDN-op* bound, which can be larger because a verify batch decodes the draft too). |
| `src/llama-context.cpp` | set **both** `cparams.rs_replay` (upstream) and `cparams.n_rs_batch = max(n_rs_seq + 1, params.n_rs_batch)`; log both. |
| `src/llama-model.cpp` | four ctor call sites: union `rs_replay, n_rs_batch` (the pure-recurrent path keeps upstream's hardcoded `false` for replay). |
| `src/llama-graph.cpp/.h` | upstream's new `build_rs(..., in_place, from_cache)` call + the delivery's `s_copy_extra` gather and `set_extra_input` input (the r195 moved-cell snapshot fix).  The first union left a duplicate `get_state_rows);` line, removed. |

## R03.2 D4 — upstream replay now subsumes the delivery's snapshot rollback  ·  **OPEN**

Measured on the R03 build (`-lv 4`, Qwen3.5-4B, `--spec-type draft-mtp`):

```
llama_context: n_rs_seq = 3
llama_context: rs_replay = true      <-- upstream replay
llama_context: n_rs_batch = 4
```

`rs_replay` is selected in `llama-context.cpp` for every delta-net/KDA arch whenever `n_rs_seq > 0`, i.e. in
exactly the speculative/MTP configuration where the delivery's snapshot rollback used to run.  The delivery's
K-snapshot path is therefore a **fallback** (only reachable if replay is off with `n_rs_seq > 0`), and
`n_rs_batch` is inert under replay (K == 1, no snapshots to skip).  The chunked prefill kernel itself is
unaffected — it runs in both modes.  Full options/evidence: `DECISIONS.md` D4.

## R03.3 What the chunked kernel still does

`gated_delta_net.cu`'s dispatch is unchanged in substance: `K == 1`, non-KDA, S_v == 128, prefill > 16 takes
the chunked path (fp32 or the bf16/WMMA arm on gfx1201/gfx11).  Under replay that is the only path, so the
delivery's prefill win survives; only the snapshot-bound plumbing is idle.  `GDN_CHUNKED_MIN_TOKENS` still
takes the `max(K, 16, n_rs_batch)` floor.

## R03.4 The one test amendment

`test_gated_delta_net_replay` (upstream's new replay op cases) uses the default `1e-7` NMSE, but its S_v ==
128 cases now reach the delivery's **bf16/WMMA chunked kernel** (the default for that shape), which is
~1e-4 against the fp32 CPU reference.  Added the same guarded `max_nmse_err()` relaxation the delivery's own
`test_gated_delta_net` class already carries (`GGML_CUDA_GDN_CHUNKED[_BF16]=0` opts out; 2e-4, the measured
maximum 1.46e-4).  This is a test tolerance, not a behaviour change; the gate for the kernel is the prefill
KLD, not this op tolerance.

## R03.5 Perf note (attribution pending)

`bin-r03` vs `bin-r382` on the 4B (`-p 2048 -n 128`, `-r 3`, 1 GPU): pp2048 8075 → 7629 t/s, tg128 104.4 →
93.2 t/s.  **This is not attributable to block 03**: r382 is 247 upstream commits behind.  A pristine
`db1165480` GPU baseline is impossible on this box (the VMM base blocker — block 00's revert is what makes any
rung run), so the honest baseline for rung deltas is the previous rung.  From R03 on, each rung snapshots its
`bin/` as `bin-rNN`.


---

# R04 — block 04, BF16 KV cache + native-BF16 flash attention  ·  **PAUSED 2026-11-29 (structural; D1)**

`git cherry-pick a81c2620b` conflicts: **3 files / 29 regions** — `fattn-tile.cuh` **26**, `fattn-tile.cu` 2,
`ggml-cuda.cu` 1.  `fattn-mma-f16.cuh` (the gfx11 signed-zero leak fix) and `rope.cu` auto-merged.  The
cherry-pick was **aborted**, so the ladder is clean at R03 (`160543524`); no partial work is carried.

## Why this is not a text merge

Upstream `94a1e4b72` (*refactor & deduplicate FA data loading*, 75 files) rewrote the tile kernel around a
shared loader and K/V-type template parameters:

| upstream (master) | delivery (block 04/05) |
|---|---|
| `flash_attn_load_tile_impl<..., T_src, T_dst>` in `fattn-common.cuh`, specialisations only `(half2, half2)` and `(half2, float)` (`fattn-common.cuh:705-936`) | its own `flash_attn_tile_load_tile` overloads: `half2` and a **BF16→F16 converting** load, plus (block 05) quantized K/V loaders |
| `flash_attn_tile_iter_KQ<..., T_vec_dot, T_K>` / `flash_attn_tile_iter<..., T_vec_dot, T_KQ, T_acc, T_K, T_V>` | `type_KV` single-parameter kernel |
| `ggml_cuda_fattn_kv_dtype<type>()` — **only the `F16` arm** (`fattn-common.cuh:941-947`) | `type_KV` switch over f16/bf16/quantized in the delivery's tile kernel |
| tile/mma instances are `{type_K}-{type_V}` files, `TYPES_KV_TILE_MMA = ["GGML_TYPE_F16"]` only | hand-instantiated by `DECL_FATTN_TILE_CASE(DKQ, DV)` |

So upstream **built the mechanism but instantiates only F16/F16**; the vec kernel keeps its full type matrix
(bf16 vec predates the base, so upstream's bf16 FA is decode-only).  The delivery's native-BF16/quantized
**prefill** tile path is still the delivery's and is not subsumed.  Resolution is a re-port, not a drop:

1. Extend `ggml_cuda_fattn_kv_dtype` with the delivery's types (`BF16`; block 05's quantized K/V) and add the
   matching `flash_attn_load_tile_impl` specialisations (the delivery's converting/native loaders move there).
2. Make `stride_tile_K`/the `FAST_FP16_AVAILABLE` paths handle a 2-byte bf16 `T_vec_dot` the way they handle
   `half2` (`fattn-tile.cuh:391` `std::is_same_v<T_vec_dot, half2>` needs an is-16-bit test).
3. Re-express the delivery's `type_KV` kernel/instances as `type_K`/`type_V` combos; add the `bf16-bf16` tile
   (and block 05's quantized) instance rows to `generate_cu_files.py`, then restore
   `GGML_CUDA_FA_QUANTS` to `iq4_nl-iq4_nl` once block 05 legalises it.
4. Keep upstream's `indexed_bias` and `use_kv_rows` parameters — the delivery's old kernel has neither, so
   taking "ours" would delete two upstream features and every later block's FA path.
5. The mma `signed-zero leak` fix (gfx11) auto-merged; verify it survives the tile re-port.

**This is the campaign's largest rung and needs a dedicated session.**  `DECISIONS.md` D1 carries the analysis;
the maintainer's confirmation is requested before the re-port (it is a large change to the delivery's FA
surface, though it deletes nothing).
