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
| R04 | 04 | `a81c2620b` | 3 files / 29 regions | **D1 (re-port)** | **DONE 2026-11-29** — `511b7a360`; upstream's typed tile loader taken wholesale, BF16 added as a `bf16-bf16` instance (+ converting loader + `rms_norm_mul_rope` bf16 arm); text `1c5d32ac537d` at f16 and bf16 KV; `FLASH_ATTN_EXT` bf16 matrix PASS; `ROPE` PASS; bf16==f16 perf (7564.8/92.28 vs 7567.1/92.26) |
| R05 | 05 | `015b1fb31` | 12 files / 73 regions + template-instance noise | D1, **D11, D12, D13** | **DONE 2026-11-29 (second session)** — `9ed4ac768` + rung repairs `329216db3`, `6d2965dff`, `5a44ce409`; 306 files / +6397/−837 (32 non-instance files); text `1c5d32ac537d` at f16, bf16, q8_0 and q5_1, `aa6691ba9089` at iq4_nl and q4_0 (== bin-r04 and bin-r382); 3-GPU `-sm tensor` q8_0 `1c5d32ac537d`; `FLASH_ATTN_EXT` **7700/7700**; prefill KLD **0.000000 / 100.000 %** vs an R04-recorded base; gate 50 **PASS** (fold census absent on gfx1201); pp2048 7455 vs 7500 and tg128 91.4 vs 91.5 vs bin-r04 (noise).  Two port bugs found and fixed (quant base pointers, `kv_rows` in the mma) — see §R05.6 |
| R06 | 06 | `e36c79674` | 1 file / 4 regions | D8 → decided, D16 | **DONE 2026-11-29 (with an open purity item)** — `3b9b04d35` + rung repair `f44aedc73`; build green; 4B `1c5d32ac537d`, 35B-A3B 2-GPU tensor `923e256a18a4` (== bin-r05), `MUL_MAT_ID` **1097/1097**, prefill KLD **0.000000 / 100.000 %** vs a bin-r05 base, MMB census live (`MMB_CFG` + 79 `MMB_DENSE`), MMB on/off +0.7..1.2 %.  **B2 is FIXED in-rung** (`9fab4961e`: upstream's AMD few-row MMQ WMMA gated off inside the band, `GGML_CUDA_MMQ_FEW_WMMA=1` keeps it as an A/B arm — it is worth up to 2.9x at n=8, so `TODO` #398 keeps the band-pure question alive); **B1 is the maintainer's call of 2026-11-29 — leave it and hoist in a follow-up campaign (`TODO` #397)**, so R06-R09 run UD-quant shapes with `GGML_CUDA_MMB=0` and the MMB dense/routed validation is owed at R10.  **Open item: the width probe still reads FAIL 0.176501 with the arm off** — a second, unattributed width dependence in the not-yet-applied band work; re-run it every rung.  See §R06 |
| R07 | 07 | `255178d60` | 3 files / 8 regions | D8 (settled by R06's decision) | **DONE 2026-11-29** — `6f80f82f9`; 14 files / +1633/−137; no markers; build green.  Two real port fixes: the vb kernel reads F32 activations so the `T_y`-typed src1 (upstream's BF16-src1 support) needed a `std::is_same_v<T_y, float>` guard, and the two batched-reduce hits of `warp_reduce_sum` needed upstream's new `only_lane0_is_used` slot set to `false`.  Text `1c5d32ac537d` (4B) / `923e256a18a4` (35B-A3B, 2-GPU tensor); prefill KLD **0.000000 / 100.000 %**; `MUL_MAT_ID` **1097/1097**; decode A/B vs bin-r06: 30B-A3B Q4_K_M pp2048 **4014.9 -> 4071.8** (+1.4 %), tg128 116.83 -> 117.04 (+0.2 %), 4B Q8_0 pp2048 7584.7 -> 7564.6 / tg128 91.96 -> 91.43 (both inside noise).  **Width probe still FAIL (0.208482) — see §R07.4: not fixed by block 07, and now with a mechanism.** |
| R08 | 08 | `388c0b282` | **21 regions / 8 files** (the trial pick's estimate held exactly) | **D2 decided+landed, D9, D10 (premise corrected), D17** | **DONE 2026-11-29** — `1b90ef968` + rung repair `7a4213350`; **D2 = ONE dispatcher in upstream's `fusion.cu`** (maintainer's directive), `ggml-cuda-try-fuse.cu` never created.  Build green; 4B `1c5d32ac537d`, 35B-A3B 2-GPU tensor `923e256a18a4` (== bin-r07); `MUL_MAT_ID` **1097/1097**; prefill KLD **0.000521 / 98.804 %** vs a bin-r07-recorded base (PASS, not bit-identical — block 08 changes prefill kernels).  **Width probe FAIL 0.3292 — the §7.7 hypothesis is REFUTED: block 08 is not the block that owns the band's uniformity.**  Five findings incl. a **false premise in D10** and a **numerics change block 08 carries** (§R08.4).  See §R08 |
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

# R04 — block 04, BF16 KV cache + native-BF16 flash attention  ·  **DONE 2026-11-29** — `511b7a360`

`git cherry-pick a81c2620b` conflicted in `fattn-tile.cuh` (26 regions), `fattn-tile.cu` (2) and
`ggml-cuda.cu` (1).  **The delivery's pre-refactor tile kernel was not merged**: upstream `94a1e4b72`
rewrote it around a shared, K/V-typed loader, so the rung is a **re-port** (`DECISIONS.md` D1) that took
upstream's files wholesale and added BF16 as a type specialisation.

## R04.1 What upstream built, and the two gaps a BF16 cache hits

Upstream's `94a1e4b72` parameterised the tile/mma instances by `type_K`/`type_V` and factored the loads into
`flash_attn_load_tile_impl` — but implements **only F16** (`ggml_cuda_fattn_kv_dtype` has one arm), and its
launcher hardcodes `launch_fattn(..., need_f16_K=true, need_f16_V=true, ...)` because the only instance is
F16/F16.  A BF16 cache therefore had no instance *and* was converted to F16 behind the kernel's back.  Two
other new upstream code paths also assume F32/F16:

| gap | fix |
|---|---|
| no `ggml_cuda_fattn_kv_dtype<BF16>` arm / no loader | added `nv_bfloat162`, plus `flash_attn_load_tile_impl` specialisations BF16->half2 (used) and BF16->float (compile-only), mirroring upstream's half2 loaders |
| launcher converts BF16->F16 unconditionally | `need_f16_K/V` are now `type_K == GGML_TYPE_F16` / `type_V == GGML_TYPE_F16` |
| `rms_norm_mul_rope` (upstream's new fused norm+mul+rope) aborts on a BF16 destination | added the `nv_bfloat16` destination arm |
| `ggml_cuda.cu`'s rope SET_ROWS guard moved to `fusion.cu` | dropped the non-BF16-into-BF16 guard there (the delivery's F32/F16->BF16 rope arms make it valid) |

Instances: `generate_cu_files.py` now has `TYPES_KV_TILE_PAIRS = [(F16,F16), (BF16,BF16)]` (the mma list stays
F16), the 12 `fattn-tile-instance-bf16-bf16-*.cu` files are generated and committed, and the header gets the
matching `extern DECL_FATTN_TILE_CASE` rows.  `ggml/CMakeLists.txt`'s default `GGML_CUDA_FA_QUANTS` already
contains `bf16-bf16`, so this is default-on.

## R04.2 The two bugs the first build exposed (both real)

1. **`need_f16_K/V` hardcoded true** made the BF16 instance read an F16-converted buffer as BF16: huge sentinel
   mismatches, then a GPU memory fault inside `convert_unary<bf16,half>`.  Fixed as above; the bf16 op matrix
   is green.
2. **`rms_norm_mul_rope` BF16 abort** — `rope.cu:1046: fatal error` at model load with `-ctk bf16 -ctv bf16`.
   Fixed with the BF16 destination arm (the kernel is `ggml_cuda_cast<D>`-templated, so this is one launch
   branch).

## R04.3 The native `v_dot2_f32_bf16` path — carried (a correctness requirement)

The delivery's native BF16 arithmetic is **kept** as the same kernel's BF16 math instantiation.  With
`T_vec_dot = nv_bfloat162` the KQ phase keeps BF16 K/Q registers, and the PV phase keeps BF16 V/KQ with
`v_perm_b32` row pairing and `v_dot2_f32_bf16` (FP32 accumulation).  The converting F16 path remains the
fallback for a BF16 cache on a target without the instruction.

The first cut of this rung did **not** carry it, on a perf measurement alone.  The maintainer corrected the
premise: BF16's 8-bit exponent holds logit/K-V outliers that an F16 conversion clamps or denormalises, so the
native path exists for **correctness**, and matching greedy text at ordinary magnitudes is not evidence that
the range is safe (`DECISIONS.md` **D1a**).  The measurement after the port, Qwen3.5-4B Q8_0, 1 GPU, `-r 3`:

| arm | pp2048 (t/s) | tg128 (t/s) |
|---|---|---|
| R04 F16 KV | 7581.5 ± 36.2 | 92.50 ± 0.32 |
| R04 BF16 KV (native) | 7573.3 ± 29.5 | 92.60 ± 0.17 |

The cross-build difference to r382 (7939.4 / 102.9) is the 247-commit upstream delta, not block 04 (R03's F16
was already 7628.8 / 93.16).  The dynamic-range behaviour is not exercised by the op matrix (its values are
ordinary); the BF16 instance's `(bf16,bf16)` loader and `nv_bfloat162` registers are the mechanism that keeps
it.  A dedicated outlier arm is worth adding when the FA gate is next revised.

## R04.4 Verification

- build green; `fattn-tile-instance-bf16-bf16-*` compiled (25 TUs).
- 4B coherence: **`100 chars sha=1c5d32ac537d`** at F16 and at BF16 KV, == `bin-r382`.
- `test-backend-ops -o FLASH_ATTN_EXT -p 'type_K=bf16,type_V=bf16'` **PASS** (0 fails; r382 also PASS, so the
  oracle is valid).
- `test-backend-ops -o ROPE` **PASS**.
- snapshot: `~/llama.cpp/build-rocm/bin-r04` (commit `511b7a360`).

## R04.5 Next: R05 (block 05, quantized K/V tile) is the same pattern

`015b1fb31` adds native quantized K/V to the tile kernel.  Re-express it the same way: add the quantized arms to
`ggml_cuda_fattn_kv_dtype` and `flash_attn_load_tile_impl` (the vec path's `dequantize_V_*` helpers show the
dequant maths), add the `{q8_0,q4_0,...}` same-type tile pairs to `generate_cu_files.py`, restore
`iq4_nl-iq4_nl` to the build's FA_QUANTS, and port block 05's non-FA parts (band predicates, `derived kq mask`,
CPU/Vulkan consistency) against the new dispatch.  R05 is also where the gqa6 fold (block 05, r376) must be
re-synced to the new tile kernel.

---

# R05 — block 05, FA band + native quantized K/V + derived kq mask  ·  **DONE 2026-11-29** — `9ed4ac768` + `329216db3`

`git cherry-pick 015b1fb31` conflicted in **12 files / 73 regions** plus the usual
`template-instances/` rename noise (all generated — resolved by fixing the generator and regenerating).
The rung is a **re-port onto upstream's typed FA loader**, exactly like R04: upstream's kernel text is the
base, the delivery's additions are re-expressed as type instances / loaders.  The delivery's pre-refactor
loader text is **not** merged.

**State.** 8 of the 12 files are resolved and staged; the whole ported tree is preserved in a WIP commit
(`refs/wip/r05-port` = branch `wip-r05-port` = `8e8f68eca`, parent `511b7a360`) and the ladder branch is back
at **`511b7a360` (R04)**, clean.  Resume with:

```bash
cd ~/llama.cpp && git status --short && git log --oneline -1        # expect clean, 511b7a360
git cherry-pick 015b1fb31
git checkout wip-r05-port -- \
  ggml/src/ggml-cuda/fattn-common.cuh ggml/src/ggml-cuda/fattn-tile.cuh \
  ggml/src/ggml-cuda/fattn-tile.cu   ggml/src/ggml-cuda/fattn-vec.cuh \
  ggml/src/ggml-cuda/fattn.cu        ggml/src/ggml-cuda/template-instances/generate_cu_files.py \
  ggml/cmake/common.cmake ggml/src/ggml-cuda/CMakeLists.txt ggml/src/ggml-hip/CMakeLists.txt \
  ggml/include/ggml.h ggml/src/ggml-cpu/ops.cpp \
  src/llama-graph.cpp src/llama-graph.h src/llama-cparams.h src/llama-context.cpp
# then finish fattn-mma-f16.cuh (see §R05.4) and the gqa6 fold, regenerate, build, verify
```

## R05.1 The design the port settled on (this is the shape the rest of the rung assumes)

| piece | decision |
|---|---|
| **K/V type** | a **compile-time template parameter** on every instance (upstream's model). The delivery's runtime `kv_native_K/V` kernel ABI is **gone** — `launch_fattn` no longer takes `kv_native_kernel`, and the kernels no longer take `kv_native_K/V`. `GGML_CUDA_FA_KV_NATIVE` therefore becomes a **dispatch** decision (pick the F16 instance, which stages) instead of a runtime kernel argument |
| **tile** | one instance per **same-type pair**: `f16-f16`, `bf16-bf16`, `q4_0-q4_0`, `q4_1-q4_1`, `q5_0-q5_0`, `q5_1-q5_1`, `q8_0-q8_0`, `iq4_nl-iq4_nl`, `f8_e4m3-f8_e4m3` — 9 pairs × 12 heads = 108 TUs (the delivery's own per-type file count).  The chunked `template-instances/` globbing is kept (the delivery's CMake layout: `ggml_cuda_fattn_vec_instances` + `fattn-tile*.cu` / `fattn-mma*.cu` globs) rather than upstream's consolidated `ggml_cuda_fattn_instances` |
| **quantized tile read** | `ggml_cuda_fattn_kv_dtype<type>()` gains Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/IQ4_NL arms (the block types), `ggml_cuda_fattn_kv_is_quant<type>()`, `flash_attn_load_tile_impl<..., block_qNN, half2|float>` specialisations that **dequantize while staging** (via the file's own `dequantize_V_*` helpers, which is the reference maths the plan named), and `T_K_stride = char` for a quantized operand so the row stride is **bytes** (head 40/72/112 rows are not a whole number of blocks) plus `ggml_cuda_fattn_kv_advance<T>()` for the block-granular pointer advance |
| **mma TUs** | **stay untyped at file level** (one TU per head/ncols1/ncols2, the delivery's structure): the case function becomes a thin **runtime dispatch over the K/V pair** that calls upstream's *typed* kernel (`..._case_typed<DKQ,DV,ncols1,ncols2,type_K,type_V,band_wide>`).  Instantiating one TU per pair instead would multiply the ~158 mma TUs by 9, and the mma TUs dominate the backend build.  **D11** |
| **gqa6 fold** | re-expressed as a **dedicated instantiation** (`template<..., bool gqa6_fold>`, one generated TU) rather than a 1200-line kernel copy: HANDOVER §5 explicitly allows this, and a compile-time bool in its own TU cannot move the ordinary instances' register allocation (the reason the copy existed) |

## R05.2 Resolved files (8) — what each resolution was

| path | resolution |
|---|---|
| `ggml/cmake/common.cmake` | `ggml_cuda_fattn_vec_instances()` (the delivery's name) with `iq4_nl` in `FA_TYPES`; the tile/mma source selection moved back into the backend `CMakeLists.txt` globs (delivery layout) |
| `ggml/src/ggml-cuda/CMakeLists.txt`, `ggml/src/ggml-hip/CMakeLists.txt` | glob `template-instances/fattn-tile*.cu` + `fattn-mma*.cu`, then `ggml_cuda_fattn_vec_instances(...)`; `-Wno-pass-failed` kept |
| `template-instances/generate_cu_files.py` | rewritten: `TYPES_KV` gains IQ4_NL, `TYPES_KV_TILE_PAIRS` = the 9 same-type pairs, `TYPES_KV_MMA = [F16]` (the mma TU is untyped), plus the 4 band TUs, 2 band-wide TUs and the gqa6-fold TU.  Regenerated → 391 files (108 tile, 158 mma, 81 vec, 6 band, 1 fold, 23 mmq, 16 mmf) |
| `ggml/include/ggml.h` | union: upstream's `has_indexed_bias`/`add_indexed_bias` **and** the delivery's `ggml_set_fa_tensor_parallel`/`ggml_flash_attn_ext_add_kq_derived` |
| `ggml/src/ggml-cpu/ops.cpp` | union: upstream's indexed-bias add + derived `kq_derived_mask_value()` in both mask sites (the derived branch only when the packed row pointer is null) |
| `src/llama-cparams.h` | union: the delivery's four `kq_mask_*`/`fused_lid` fields added |
| `src/llama-graph.{h,cpp}` | `build_attn_inp_kq_mask` is the delivery's **graph-context member** (it must add the derived input) with upstream's `force_f16` added *after* `allow_derived` so every existing 4-arg call keeps its meaning; `build_attn_inp_attn_mask`/`build_attn_inp_kv_impl`/`build_attn_inp_k_impl` are members; the lid site passes `(allow_derived=false, force_f16=true)`; `LLM_FUSED_OP_FLASH_ATTN_DERIVED` + `LLM_FUSED_OP_LIGHTNING_INDEXER` kept |
| `src/llama-context.cpp` | take the delivery's three additions verbatim (the HEAD side of each conflict is empty): the inert lightning-indexer probe descriptor, the `kq_mask_derived`/`kq_mask_packed_reserve`/`fused_lid` init block, and the post-FA-probe `auto_kq_mask_derived` resolve block |
| `ggml/src/ggml-cuda/fattn-vec.cuh` | signature union (`Q_h2`, `kq_blocks`, the derived placeholders, `fattn_indexed_bias`); the vec kernel implements neither compact form |
| `ggml/src/ggml-cuda/fattn-tile.cu` | upstream's `switch_head_size<type_K,type_V>` + the delivery's **runtime same-type dispatch** from `ggml_cuda_fattn_tile_type()` (bf16/q8_0/q4_0/q4_1/q5_0/q5_1/iq4_nl, F16 fallback) |
| `ggml/src/ggml-cuda/fattn-common.cuh` | the typedef union (`float2 * Q` + `Q_h2` + `kq_blocks` + `cell_pos/tok_lo/tok_hi` + `fattn_indexed_bias`), the mask-skip/derived/band helpers, upstream's `launch_fattn` with the delivery's `kq_blocks` classification, `guard_tail`, `q_h2` and `force_split`, the iq4_nl vec arms, and the new quantized `_impl` loaders. **The runtime native-KV plumbing was deleted** (see R05.1) |
| `ggml/src/ggml-cuda/fattn-tile.cuh` | rebuilt from upstream's file + `kq_derived_t` in `flash_attn_tile_iter`, the `kq_blocks` group skip in the main loop (both branches) + the RDNA2 checked tail, `Q_h2`/`q_global` (with the RDNA2-only `GGML_CUDA_FATTN_TILE_Q_GLOBAL` gate), `T_KS`/`T_VS` stride types and the `q_h2` launch argument. `DECL_FATTN_TILE_CASE` is upstream's |
| `ggml/src/ggml-cuda/fattn.cu` | `get_ncols2`: the delivery's split-aware policy folded into the runtime rule (`tensor_parallel`, `GGML_CUDA_FA_RDNA4_GQA_STOCK`); `switch_ncols2`: the band branches (128-dim and 256-dim, incl. the band's own `band_wide` geometry) ahead of the generic rule; the chooser: the delivery's per-arch WMMA head caps + band condition; `get_alloc_size`: the tile pair from `ggml_cuda_fattn_tile_type`, the mma pair from `ggml_cuda_fattn_mma_kv_type` (TODO 71) |

## R05.3 Findings raised by the port (report before shipping)

1. **`src[6..8]` is contested.**  Upstream's FA **indexed bias** uses `src[6]` (table) and `src[7]`
   (indices); the delivery's derived kq mask uses `src[6..8]` (`cell_pos`, `tok_lo`, `tok_hi`) — block 05 had
   already moved it once, when upstream's kv_rows took `src[5]`.  `GGML_MAX_SRC` is 10, so there is no free
   slot.  Resolution taken: the two forms **share** `src[6..8]`, disambiguated by the op's indexed-bias flag
   (`ggml_flash_attn_ext_has_indexed_bias`, op param 5) — a biased op always carries the packed mask, so the
   derived slots are never read on that path, and a derived op has no mask/bias.  Called out in the code at the
   launcher and in `ops.cpp`.
2. **The delivery's `q_global` tile path narrows BF16 to F16.**  `flash_attn_q_to_half2` always converts Q to
   `half2`, and the delivery's `q_global` branch read it as `half2` **unconditionally**, while a BF16 cache's
   tile holds `nv_bfloat162` in the same kernel (`use_bf16`) — i.e. the wide-kernel prefill path would
   reinterpret BF16 tile bits as F16.  It is RDNA2-only in practice (`GGML_CUDA_FATTN_TILE_Q_GLOBAL` is 1 only
   under `GGML_USE_HIP && RDNA2`, and there is no RDNA2 device in the fleet, which is why nobody saw it), and
   the port therefore **excludes BF16 from `q_global`** (the BF16 wide kernel keeps the LDS path), with a
   widening arm left in `iter_KQ` for whoever enables it later.  Related to D1a.
3. **`iq4_nl` is back in the tile set** (the delivery's `--kv iq4_nl` pair).  The build cache's
   `GGML_CUDA_FA_QUANTS` must include `iq4_nl-iq4_nl` again; `ggml/CMakeLists.txt`'s default list already does
   (block 05's line).

## R05.3a `GGML_MAX_SRC` 10 -> 11 (D12, decided in-rung)

The first cut shared `src[6..8]` between the derived kq mask and upstream's indexed bias.  The maintainer
rejected the sharing; the bump is now implemented **in the ported tree**: `GGML_MAX_SRC = 11`,
`padding[8] -> padding[16]` (so `sizeof(ggml_tensor)` stays a multiple of `GGML_MEM_ALIGN`: 336 -> 352),
derived = `src[8]/src[9]/src[10]`, bias unchanged at `src[6]/src[7]`, hexagon's `HTP_OP_MAX_INPUTS` mirror
bumped.  Sites updated: `ggml.c` (setter + asserts), `ggml-cpu/ops.cpp` (2), `fattn-common.cuh`
(`has_mask` + `launch_fattn`).  **Why it is not cosmetic:** `ggml-cpu`'s `supports_op` calls
`ggml_validate_flash_attn_ext_indexed_bias()`, which requires `!src[6] && !src[7]` for a non-biased op — a
derived op holding `cell_pos` in `src[6]` would have been *refused by the CPU backend*.  That validator
post-dates the delivery's base, so block 05 never met it.  Full reasoning: `DECISIONS.md` D12.

## R05.3b D13 closed — BF16 `q_global` is unreachable on RDNA2 (verified)

`V_DOT2_F32_BF16_AVAILABLE` covers gfx110x/gfx115x/gfx120x only and `bf16_mma_hardware_available()` is
`cc >= RDNA3` on AMD, so `ggml_cuda_fattn_tile_type()` gives a BF16 cache the **F16** tile instance on RDNA2 —
which is the only arch where `GGML_CUDA_FATTN_TILE_Q_GLOBAL` is 1.  `use_bf16` is therefore always false where
the wide-Q path compiles, and the delivery's unconditional `half2` read is correct there.  **Non-issue, no
block-05 amendment.**  The port keeps `&& !use_bf16` as a local invariant guard with a comment saying so.
Full table: `DECISIONS.md` D13.

## R05.4 What is outstanding — and why it is smaller than it looked

**Scoping discovery (2026-11-29, second pass).**  The mma file's 25 conflict regions made it look like a
~1500-line re-port from upstream's file.  It is not: **exactly two upstream commits touched
`fattn-mma-f16.cuh` in the 247-commit re-base**, and only one of them is substantial —

```
git log --oneline 919794500..db1165480 -- ggml/src/ggml-cuda/fattn-mma-f16.cuh
2a335259c  Flash Attention with indexed bias            # 5 insertions / 3 deletions in this file
94a1e4b72  CUDA: refactor & deduplicate FA data loading  # 400 lines: delete the loader family, thread T_K/T_V
```

(`fattn-common.cuh` was touched by the same two, which the R05 port already resolved.)  So the right
direction for the mma is the **opposite** of the tile: **start from the delivery's file** (`015b1fb31`), where
the band geometry, the tuned RDNA config rows, the derived mask and the `kq_blocks` skip are all intact and
verified, and port the two upstream deltas onto it.  The delivery's band code is then never re-derived — which
is the risk that made this file look expensive.

### The port recipe for `fattn-mma-f16.cuh` (25 conflicts, all now classified)

| conflict | what it is | resolution |
|---|---|---|
| 1 (541) | the delivery's loader family (`load_tile_native`, `…_bf16`, `…_impl`, `…_rows`, `…_tile`), 338 lines | **delete** — `94a1e4b72` replaced it with the shared typed `flash_attn_load_tile`; the quantized/bf16 cases are now `ggml_cuda_fattn_kv_dtype` + `flash_attn_load_tile_impl` specialisations (already in the ported `fattn-common.cuh`) |
| 2, 7, 9-13 | template parameter lists (`iter`, `process_tile`, `flash_attn_ext_f16`) | **union**: HEAD's `typename T_K, typename T_V` **and** the delivery's `bool band_fetch_ahead = false, bool band_wide = false` |
| 3, 5 | plain K/V tile loads | **take HEAD** (`flash_attn_load_tile<…>` with the typed source; the delivery's extra `kv_native.*` arguments have no meaning now) |
| 4, 6, 8 | K/V loads **interleaved with the band ring staging** (`flash_attn_ext_f16_band_stage`, `band_advance`, `band_q8`) | **union — the remaining real work**: HEAD's `flash_attn_load_tile<…, T_K, half2>` call *plus* the delivery's `if constexpr (band_fetch)` staging branch, with `flash_attn_ext_f16_band_stage` re-expressed over the typed loader |
| 14 | kernel signature tail | HEAD's (`s31/s32/s33`, `fattn_indexed_bias bias`, `GGML_UNUSED(bias)`) **+** the delivery's `cell_pos_ptr/tok_lo_ptr/tok_hi_ptr` (derived kq mask); **drop** `kv_native_K/V` |
| 15, 17 | `V_h2` typed pointer + the `fattn_kv_native_t` local | **take HEAD** (typed `T_V *`); drop the `kv_native` struct |
| 16, 18 | `process_tile` call sites | **union**: HEAD's typed args + the delivery's `kq_blocks_tile`, `derived`, `stride_Q1/2`, `stride_mask` |
| 19, 25 | the case function + `DECL_FATTN_MMA_F16_CASE`/band macros | the **untyped pair dispatch** (`…_case` → switch over `ggml_cuda_fattn_mma_kv_type()` → `…_case_typed<..., type_K, type_V, band_wide>`), `DECL_…` instantiating the dispatcher (D11) |
| 20-23 | `flash_attn_ext_f16<…>` kernel instantiation argument lists + the band fetch-ahead kernel selection | **union** (HEAD's list + `band_fetch_ahead, band_wide`) |
| 24 | `launch_fattn` arguments | **take HEAD's** typed call (`T_K, T_V`, `async_kv_preload`); drop `FATTN_KV_NATIVE_PER_OPERAND` |

Then, in order:

1. **`ggml_cuda_fattn_mma_kv_type(K, V)`** in `fattn-rdna.cuh` (mirrors `ggml_cuda_fattn_tile_type`, returns
   F16 when the policy is off or the operands disagree) — already referenced by `fattn.cu`'s
   `get_alloc_size`, so it must exist before the tree links.
2. **`fattn-tile-gqa6-fold.cuh`** — replace the 1233-line copy with the dedicated `gqa6_fold` instantiation of
   the ported tile kernel (R05.1), keep its one-shot `-lv 4` census and the `force_split` argument, and keep
   `DECL_FATTN_TILE_GQA6_FOLD_CASE()` as the TU's entry point.
3. Regenerate the instances, build, then the verification ladder: coherence at F16 / BF16 /
   `-ctk q8_0 -ctv q8_0` / `-ctk iq4_nl`, `test-backend-ops -o FLASH_ATTN_EXT` (full matrix),
   `scripts/gate-prefill-logits.sh`, `scripts/gate-gqa6-fold.sh`, an A/B against `bin-r04` (pp2048/tg128,
   `-r 3`), snapshot `bin-r05`.

**Estimated remaining work:** the union in conflicts 4/6/8 (band ring staging over the typed loader) is the
only piece that needs invention rather than transcription; everything else is mechanical.  Roughly one
focused session plus the build/verify cycle.

## R05.6 What the second session actually had to invent or fix (read this before R06)

The rung landed as **two** commits: `9ed4ac768` (block 05's own port) and `329216db3` (the rung repair).
Both are squashed into block 05 at R18.  The last session's estimate ("conflicts 4/6/8 are the only piece
that needs invention") was right about the *mma conflicts* and wrong about everything else: the ported
WIP tree did not build, and two of the failures were correctness bugs in the port, not typos.

**Landed as designed.**  `ggml_cuda_fattn_mma_kv_type()` in `fattn-rdna.cuh`; the 25 mma conflicts
resolved by the §R05.4 table (the delivery's file as the base, upstream's two deltas ported on, the band
ring staging unioned with the typed loader, the `fattn_kv_native_t` struct dropped — the typed K/V pointer
*is* the operand); the D11 untyped-TU + runtime-pair dispatch (`..._case` → `..._case_typed`, the
`DECL_*` macros untyped); the D12 slots; the fold re-expressed as `flash_attn_tile<..., gqa6_fold = true>`
in its own TU with the launcher reduced to ~90 lines.

**Findings, in the order they bit (all fixed in `329216db3`).**

1. **A quantized K/V base pointer was off by 17x.**  `launch_fattn` hands the kernel its row strides in the
   instance's *stride unit*: T elements for a 2-byte operand (`nb[1]/sizeof(half2)`), **BYTES** for a
   quantized one (its `T_K_stride` is `char`, because a row is not a whole number of blocks for heads
   40/72/112).  Both kernels added those strides to a **typed** pointer (`K_h2 = K + s13*seq + s12*z`), so
   a q8_0 instance walked 34/2 = 17 rows too far per sequence/head step: the tile kernel **faulted**
   (`FLASH_ATTN_EXT` q8_0 → `Memory access fault`, kernel `flash_attn_tile<128,128,2,1,…>`), and the mma
   read the wrong head (q8_0 decode text differed from every other build).  Fix:
   `ggml_cuda_fattn_kv_stride_unit<type, T>()` (%1 for a quantized operand, `sizeof(T)` otherwise), applied
   to `K_h2`/`V_h2` in the tile kernel, the mma kernel (3 sites) and the mma's band block.
   **The 2-byte arithmetic is unchanged**, which is why only quantized caches were affected.
2. **A head-dim offset cannot be a pointer advance through a block row.**  `flash_attn_load_tile` advanced
   `K_h2` by `k_KQ_0` elements; for a block type that is only valid when the offset is block-aligned, and
   it is not in general (`nbatch_K` is 40 for head 80, 24 for some rows).  The offset is now a parameter
   (`el_off`, default 0) that the *quantized* loader consumes and hands to the dequantiser
   (`fattn_dequantize_el(row, tmp, el_off + el)`); a 2-byte operand keeps the pointer advance
   (`KV + el_off/2`), so every existing call site reads as before.  After 1+2, native quantized K/V is
   **text-identical to the staged F16 path and to bin-r04 / bin-r382**.
3. **The `kv_rows` row-list form was silently ignored on AMD** (42 FAIL on the matrix, all `type_KV=f16`,
   `n_cells`/`n_slices`).  Upstream gates the indirect row fetch to Turing with a `FIXME` ("causing
   performance regressions on AMD/V100"), but this tree **dispatches** the rows form to the mma on AMD too
   (block 05's own chooser block, byte-identical to the delivery), and the delivery's row reader — which the
   port deleted — used to read the list.  **First cut: `KV_indirection = true` unconditionally.**  That was
   correct and looked free, and it was neither free nor measured: see §R05.8, where the delivery's
   two-instantiation loader (dense arm inline and select-free, rows arm `__noinline__`) turns out to be worth
   up to **8x** on attention-heavy prefill.  It is restored in `6d2965dff`.
4. **The fold needed its launcher written, not just its kernel re-expressed.**  The WIP tree's
   `fattn-tile-gqa6-fold.cuh` was still the 1233-line copy (referencing loaders that no longer exist), and
   nothing dispatched the fold at all.  Both are in `329216db3`: the copy is gone, the launcher is
   `flash_attn_tile<256,256,1,8,…,Q8_0,Q8_0,…,gqa6_fold=true>` + `launch_fattn<…, force_split=true>` with
   the unfolded ncols2=2 split pinned, and `launch_fattn_tile_switch_ncols2` dispatches it.  The copy's
   `fold_defer_rescale` (an F16-accumulator rounding-order tweak) was **not** carried, and *that is
   unverified on this box*: gfx1201 has no RDNA3_0, so the fold never runs here — gate 50 on RDNA4 proves
   only the arch refusal (census 0 in both arms, i.e. both arms are the *same* unfolded kernel, which the
   gate itself says).  Everything the gate reports about "both arms" is therefore silent about the fold's
   own arithmetic; that needs a gfx1100/gfx1151 box (§R05.7 item 4).
5. **The r268 `has_mask` amendment was missing** from the ported tile ncols2 dispatch (`mask &&` instead of
   `ggml_cuda_flash_attn_ext_has_mask(KQV) && (mask == nullptr || mask->ne[2] == 1)`).  Restored: a derived
   op was taking the `ncols2 = 1` variants, which on the 320/576 rows is a `GGML_ABORT`.
6. **`ggml_cuda_fattn_kv_advance` / `_block_elems` never existed.**  The WIP tree referenced them from
   `fattn-tile.cuh`; the HANDOVER claimed they were in `fattn-common.cuh`.  They were written, then
   *removed* again once finding 2 replaced the advance with `el_off`.
7. **The `f8_e4m3` tile instances are unreachable** — `ggml_cuda_fattn_tile_type()` maps an f8_e4m3 cache to
   the F16 instance (the launcher stages it) and upstream's typed loader has no f8_e4m3 arm.  Dropped from
   `TYPES_KV_TILE_PAIRS` (−12 TUs); the vec kernel keeps the type.  Also dropped: the dead
   `fattn_kv_native_t` struct and `FATTN_KV_NATIVE_PER_OPERAND` the deleted loader family left behind.
8. Port gaps in files the previous session "resolved": a missing closing brace for the `!q_global` Q-staging
   branch in `fattn-tile.cuh` (the file did not compile at all), `build_rs_inp_impl`'s
   `hparams`/`cparams` arguments in `llama-graph.cpp`, and `gqa_ratio_eff` (gone from upstream — the
   chooser keeps upstream's `ncols2`, which is the same quantity on a power-of-two GQA ratio and the
   delivery's own divisor rule on RDNA4 with GQA 6).
9. **The delivery's `#32407` rotation is dropped**, as the delivery itself decided at r268 (`patches/README.md`
   block-05 row, "D16: the delivery's FA iteration model wins over upstream's #32407 rotation").  The merge
   took the delivery's iteration model, so `rotate` / `kb0_max` / `kbc_tile` are absent — that is intended,
   not a lost hunk.  The multi-stage K preload uses `k_VKQ_0 + nbatch_fa` (no wraparound without rotation).

**Verification (all of it green).**  Text at f16 / bf16 / q8_0 / q5_1 = `1c5d32ac537d`, iq4_nl / q4_0 =
`aa6691ba9089` (both equal bin-r04's and bin-r382's own numbers for those arms); 3-GPU `-sm tensor` with
q8_0 = `1c5d32ac537d`; `test-backend-ops -o FLASH_ATTN_EXT` **7700 OK / 0 FAIL, 2/2 backends**;
`gate-prefill-logits.sh` against a base **recorded from bin-r04**: mean KLD **0.000000**, same-top-p
**100.000 %**; `gate-gqa6-fold.sh` **PASS** — which on gfx1201 means exactly one thing: **the fold is refused** (no census
in either arm, identical text and FA matrix, arm C 0.000428 / 99.804 % in both arms against an
r382-recorded base, because both arms are the unfolded kernel here).  The fold's own numerics are **not**
covered on this box; see §R05.7 item 4;
pp2048 7455.2 ± 45.1 vs 7499.6 ± 51.4 and tg128 91.39 ± 0.08 vs 91.54 ± 0.41 (bin-r04).  Snapshot
`build-rocm/bin-r05`.

## R05.7 Open questions for the maintainer (NOT fixed, deliberately)

1. **`KV_indirection = true` unconditionally** (finding 3).  Correctness-first, and measured free on this
   box, but upstream disabled it on AMD for a reason.  The alternative is a `use_kv_rows` kernel template
   parameter (double the mma instantiations) or refusing the rows form on AMD (which turns a
   `LLAMA_KV_ROWS_DISABLE=0` user into a CPU fallback).  Decide before the final cut.
2. **`ggml_cuda_fattn_native_type_from_kernel<type_KV>()`** (`fattn-rdna.cuh`) now has no users — its only
   caller was the deleted fold copy.  Kept for the maintainer's call (it is the natural companion of the
   `FATTN_KV_NATIVE_*` enum, which IS still live).
3. **`TODO` #396** (typed vs untyped mma TUs, and whether the fold stays an instantiation) now has its
   answer for the fold: the `gqa6_fold` instantiation is in its own TU with 256 threads, i.e. its VGPR
   allocation cannot move the ordinary instances.  That is the measurement #396 wanted; the *tile* count
   is unchanged (96 instances, −12 for f8_e4m3).
4. **The GQA-6 fold's arithmetic has NOT been validated in this campaign.**  The fold is RDNA3_0-only and
   this box has only a gfx1201, so gate 50 passes by proving the *refusal*; every "both arms" number it
   prints compares the unfolded kernel to itself.  Two things therefore ride on an RDNA3_0 run (gfx1100 or
   the Strix Halo gfx1151): the census firing on a real launch, and the fold-vs-kill-switch text/KLD point
   now that the kernel is an instantiation with the ordinary rescale instead of the copy with
   `fold_defer_rescale`.  Do this before the final cut, and while there also re-check `INVARIANTS.md` r376's
   VGPR claim (the instantiation is in its own TU, which is the argument it does not move).
## R05.8 The deviation that nearly cost the delivery its biggest FA win (read this before R06)

**What happened.**  Block 05's mma carries its own K/V tile loader in two instantiations: the dense arm
inline and select-free, and the `kv_rows` row-list arm as a `__noinline__` device function (with the
delivery's own comment: *"`__noinline__` on purpose … letting the compiler inline BOTH specialisations into
one loop costs 16 B/thread of scratch and 25 % of the kernel"*, `TODO` #302, 19.6 → 14.6 ms on 30B-A3B
pp512).  The port replaced both with upstream's single implementation plus an unconditional
`indices ? indices[k] : k`, which is *correct* and looks free.  It is not: with a data-dependent row index
the addressing stops being affine and the compiler gives up the unrolled/prefetched load ladder
(`ggml_cuda_unroll<6>`).  The delivery's structure is restored, `__noinline__` included.

**Op-level A/B** (`test-backend-ops perf -o FLASH_ATTN_EXT`, gfx1201, full 134-shape matrix; the delivery
structure against the unconditional-indirection version):

| | |
|---|---|
| faster with the delivery structure | **38** shapes (86 within ±2 %, 6 slower by 2.6-6.7 %) |
| best | **8.0x** — hsk 128, GQA 4, kv 65536, nb 4096, f16: 1560 → 196 ms |
| q8_0 deep prefill | **2.15x** — kv 45056, nb 16: 1557 → 725 us |
| f16 pp4096 | **1.33x** — 6540 → 4914 us |
| every decode shape (nb 1) | unchanged |

**Why the gate ladder did not catch it.**  Same-seed text, the FA op *matrix* (correctness), the prefill-KLD
gate and gate 50 all pass on either version — they test values, not speed.  `llama-bench pp2048` on the 4B
moved −0.6 % (inside noise) because FA is a small fraction of that step; the 8x is visible only on
attention-heavy shapes.  **An end-to-end benchmark cannot audit a kernel swap.**  The residual 6 losses are
the call-site cost of the row-list arm existing in the same kernel (caller-saved state around a real device
call) — the trade the delivery shipped; removing them needs the rows form to be its own kernel
instantiation, which is `TODO` #396.

**The second deviation, same class, measured and kept.**  The port had also replaced the delivery's
`gqa_ratio_eff` with upstream's `ncols2` in the four mma-vs-tile thresholds (they differ for GQA
5/6/7/12/20: `ncols2` is the box — 8 for GQA 5 — where `gqa_ratio_eff` is the largest power of two dividing
the ratio, i.e. 1).  Restored (`5a44ce409`) after an op-level A/B: **neutral** (median ratio 1.000, 122/134
shapes within ±2 %, the extremes re-measure inside run-to-run variance).  It stays as the delivery has it
because nothing measurable argued for the deviation — which is the rule, not a preference.

**The rule, and where it now lives.**  `AGENTS.md` rule 13 ("never drop or re-express delivery code without
a measured A/B of that code", with the op-level-instrument requirement and the explicit warning that an
end-to-end benchmark is blind) and `INVARIANTS.md` r383 (the table above plus the three mechanisms).  It
applies to **every remaining rung**: R06-R18 each replace delivery kernels, and each must carry its own
measurement, on the shapes that code serves, before the delivery's version goes.

**Still owed from R05** (cannot be measured on this box — no RDNA3_0, no NVIDIA):

| item | why it is owed |
|---|---|
| the GQA-6 fold (instantiation vs the 1233-line copy, `fold_defer_rescale` dropped) | RDNA3_0-only; gate 50 on gfx1201 proves only the refusal.  Needs `ssh fingon` (gfx1100): the census firing, fold-vs-kill-switch text + decode-width KLD, and the `INVARIANTS.md` r376 VGPR claim |
| ~~quantized mma instances run `nstages = 0`, `swz = false`~~ | **CLOSED BY POLICY (maintainer, 2026-11-29): NVIDIA-only work is out of scope — keep upstream's behaviour.**  Inert on AMD (no cp_async, swizzle is Turing-only), so this stays as is and is not owed |
| `KV_indirection`'s residual six losses | `TODO` #396 (per-rows kernel instantiation), after the release |

---

# R06 — block 06, the MMB (quantized prefill GEMM) · **PORT LANDED, RUNG BLOCKED 2026-11-29** — `3b9b04d35` + rung repair `f44aedc73`

```
git cherry-pick e36c79674        # 11 files, +3216/-17 (mmb.cu is 2648 new lines)
```

## R06.1 The four conflict regions (1 file: `ggml-cuda.cu`)

| region | what | resolution |
|---|---|---|
| includes | block 06 adds `mmb.cuh`, `mmf32.cuh` **and** `moe-weighted-reduction.cuh`; upstream moved every user of the last one into `fusion.cu` | keep `mmf32.cuh` only (the MWR include is dead here; `fusion.cu` already has it) |
| `ggml_cuda_mul_mat` | the delivery's MMB dispatch + `ne11_mmvf` verify-band rule vs upstream's **new `ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, mul_mat_id)` signature** | union: MMB first, then upstream's new call with `ne11_mmvf = ne11 <= MMVF_MAX_BATCH_SIZE ? 1 : ne11` (the delivery's rule that a verify batch takes decode's kernel) |
| the fusion dispatcher | ~1800 lines: `ggml_cuda_should_fuse_rope_set_rows` … `ggml_cuda_try_fuse` sat in `ggml-cuda.cu` at the delivery base and **upstream moved the whole family to `fusion.cu`** (D2); the rung's `try_fuse` hunk (the MMB GLU arm) dragged the pre-move text into the conflict | **drop the whole region** (all ten functions are defined in `fusion.cu` at R05 — verified one by one) and insert block 06's one real hunk — the MMB fused gate+up+GLU arm — into `fusion.cu`'s `ggml_cuda_try_fuse` at the `GGML_OP_MUL_MAT_ID` MoE site, before `ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)` |
| `ggml_backend_cuda_graph_optimize` | block 06 adds `ggml_cuda_set_device(cuda_ctx->device)` for the arch-keyed MMB predicates; upstream restructured the alloc-dep hook into `ggml_cuda_fusion_add_alloc_deps()` | keep HEAD's structure, add block 06's `set_device` + comment |

**Auto-merge defect (trap 3, found by reading, not by the build).** `ggml_cuda_mul_mat_id` is `static void`
at the delivery base and `static bool` upstream (it reports a scale fold); block 06's MMB-mmid arm merged as
`return;` in a `bool` function. Fixed to `return false;` (the MMB path folds no scale).

## R06.2 Rung repair `f44aedc73` — the delivery's blocks are not dependency-closed

Two symbols block 06's own files use are **defined by block 10**:

| symbol | where block 06 uses it | where it is defined |
|---|---|---|
| `MMVF_MAX_BATCH_SIZE_FLAT` (`= MMVF_MAX_BATCH_SIZE * 4`) | `mmb.cu`'s `bf16_min_t`, `ggml_cuda_mmb_supported_mm` | block 10's `mmvf.cuh` |
| `bf16_src1_cache` + `ggml_cuda_bf16_src1_cache_on()` | `mmb.cu`'s `mmb_bf16_activation()` producer lookup | block 10's `common.cuh` (writers: `bf16_src1_cache_put()`, pool-stack bookkeeping) |

Both are hoisted **verbatim** in the rung repair (the cache as the member + the predicate only, no writers —
they arrive with block 10). The repair commit belongs to **block 10** in the final re-cut, not to block 06.
This is a property of the delivery's layering, not of the rung: the applied set always builds, a single
block does not (r332 says that is fine; the ladder is the first thing that needs it).

## R06.3 What is green (the rung's default configuration on gfx1201)

| check | result |
|---|---|
| build | green, 9 m 35 s (`mmb.cu` is new and large) |
| 4B Q8_0, 1 GPU, `-sm layer`, f16 KV | **`100 chars sha=1c5d32ac537d`** == the campaign reference |
| 35B-A3B Q8_0, 2-GPU `-sm tensor`, 5246-token prose prompt, `-n 20` | **`82 chars sha=923e256a18a4`** == bin-r05 (both arms `-sm tensor`, so the per-device-count caveat holds) |
| `test-backend-ops -o MUL_MAT_ID` (exercises the merged `mm_ids_helper`, `expert_bounds = nullptr`) | **1097/1097 PASS** |
| `gate-prefill-logits.sh` (27B Q8_0, wikitext, ctx 512 × 40, f16) | base **recorded from bin-r05** (PPL 5.9301, build `5a44ce409`) → candidate `3b9b04d35`: **mean KLD 0.000000, same-top-p 100.000 %** — PASS |
| MMB census, `GGML_CUDA_MMB_LOG=1`, 35B-A3B | `MMB_CFG` (the RDNA4 row: `dense_geom=1 min_t=512 routed=0 f32split=1 tiny_m=1/1 bf16w=1`) + **79 `MMB_DENSE`** — `ffn_gate_inp` `type=f32 M=256 K=2048` and `ffn_gate_inp_shexp M=1`.  The MMB path is live on gfx1201 (non-vacuous) |
| `llama-bench` MMB on → off, 35B-A3B Q8_0 2-GPU tensor, `-r 3` | pp512 **5269.6/5214.2**, pp2048 **4760.6/4725.9**, pp8192 **4672.5/4616.6** t/s → +1.06 / +0.73 / +1.21 % (the F32 GEMM field; the routed arm is off on RDNA4) |

Snapshot: `build-rocm/bin-r06` (after the repair commit, so the `--version` stamp names it — trap 2).

## R06.4 BLOCKER B1 — the IQ3_S MMB dense prefill aborts (the delivery's own block-06 layer)

```
27B UD-Q4_K_M (IQ3_S ffn_down), 1 GPU -sm layer, 5246-token prompt:
  bin-r382 : 29 x MMB_DENSE blk.*.ffn_down.weight type=iq3_s M=5120 K=17408 T=512, clean,
             text 147 chars sha=d19c050fd2d6
  R06      : 3 x MMB_DENSE, then
             ggml-cuda.cu:812: GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used)) failed
             (ggml_cuda_pool_vmm::free <- ggml_cuda_mmb_begin_graph <- graph_compute)
```

`GGML_CUDA_MMB=0` is clean; `MMB_F32SPLIT=0 MMB_TINY_M=0` still aborts, and the census shows the only MMB arm
in play is the **IQ3_S dense tile** (RDNA4's one enabled dense type, `mmb_dense_type_ok`), whose activation
conversion evicts from the MMB cache.  The eviction frees a pool block that is not on top of the VMM pool's
stack — and **block 10 is the fix**: `a83d0b580` replaces the global cache with a per-context
`mmb_ctx_state` (pinned slots, marks) and routes every eviction through `ctx.pool_stack_kill()`
("a killed LIFO pool block cannot be freed under a newer one").  So R06 reproduces the delivery's block-06
layer exactly; the layer is only valid in combination with block 10.  **Decision owed:** leave it (documented,
workaround `GGML_CUDA_MMB=0` until R10) or hoist block 10's MMB cache + `pool_stack` forward into R06.

Same class on the non-default routed arm: `GGML_CUDA_MMB_TYPES=q8_0 GGML_CUDA_MMB_ROUTED=1` on 35B-A3B
aborts on the same assert at R06, where bin-r382 is clean and text-identical to the non-MMB path
(`82 chars sha=923e256a18a4`, 2 x `MMB_GLU`).  **Routed-MMB validation is owed at R10.**

## R06.5 B2 / D8 — upstream's AMD few-row MMQ WMMA, gated off inside the band (`9fab4961e`)

`test-logits-width-probe` (block 06's own probe: row 0 of a W-token batch must hash the same for W = 1..8),
27B UD-Q4_K_M, `P=4096`, `ubatch=512`, `GGML_CUDA_MMB=0` (so only the `MUL_MAT` band is under test):

| build / arm | `width_purity` | worst `maxdiff_vs_W8` |
|---|---|---|
| **bin-r382** (delivery) | **PASS**, flat and boundary arms | 0 |
| R06, upstream's arm on | **FAIL** | 0.189196 (W=1..5 differ individually) |
| R06, arm off (`9fab4961e`, the delivery) | **FAIL** | 0.176501 (W=1, W=2, W=3-4, W=5-8) |

Mechanism (verified in both bases): `8d19519d4` (#32224) makes `ggml_cuda_should_use_mmq_few()` live on
RDNA3/RDNA4 — at the delivery's base it required `ampere_mma_available(cc)`, i.e. NVIDIA only — with a
**per-type column window** (`mmq_few_wmma_ncols_range`: Q4_K/Q5_K **3**..16, Q6_K **5**..16, IQ4_NL **6**..16,
dense `MUL_MAT` only: `has_ids` forces 0).  A W=1..2 decode therefore keeps MMVQ while a W>=3 verify takes
`mmq_few_wmma`: a width-dependent arm inside the band, `GREEDY-PURITY.md` invariant 1 verbatim.  It arrived with
the base, so every rung from R00 carried it and r383 would have shipped it.

**Maintainer (2026-11-29): "if upstream's solution breaks the greedy purity invariant, then it's invalid … keep
what the delivery campaign does since that's correct."**  So the arm is gated **off** at the two selection sites
(`mmq_few_wmma_arm_enabled()` in `ggml_cuda_mmq_few_min_ncols()` / `ggml_cuda_should_use_mmq_few()`; the launch
dispatch still keys on `mmq_few_use_wmma()`), reachable only via `GGML_CUDA_MMQ_FEW_WMMA=1` as an A/B arm
(`DIAGNOSTIC.md` §34, `INVARIANTS.md` r383 (R06)).  NVIDIA keeps upstream's behaviour (out of scope).
`ENVIRONMENT.md` §34 is the pointer.  The hunk has **no owning delivery block** today (no block touches
`mmq-few.cu`): it belongs to **block 07** in the final re-cut.

**Why the arm was kept rather than deleted — it is worth a lot.**  Op-level A/B, `test-backend-ops perf -o
MUL_MAT -p 'type_a=q4_K'`, gfx1201, µs/run, arm off -> on:

| n | m 14336 k 4096 | m 4096 k 14336 | m 4096/6144/6272 k 4096 |
|---|---|---|---|
| 1-2 | unchanged | unchanged | unchanged (window starts at 3) |
| 3 | 74.9 -> 54.7 | 72.0 -> 62.0 | 27.9 -> 22.5 |
| 4 | 91.6 -> 54.9 | 89.9 -> 62.2 | 31.0 -> 22.6 |
| 6 | 126.1 -> 55.5 | 124.9 -> 62.8 | - |
| 8 | 164.4 -> **56.2** | 162.5 -> **63.4** | 49.9 -> 23.1 (**2.16-2.93x**) |
| 16 | 68.4 -> 58.6 | 84.0 -> 65.1 | - |
| 17 | unchanged | unchanged | - (window ends at 16) |

i.e. **2-3x on exactly the widths a draft/verify batch uses** (n = n_draft + 1 = 4..8).  `TODO` #398 is
therefore not "delete the arm": it asks whether the arm can be the band's **single** arm (selected from W=1 too,
so decode and verify share it — invariant 1 satisfied by the uniform choice), which would convert the violation
into the band's win.  Until it answers, the delivery's own band is what ships.

**The residual.**  The arm-off row is *not* proof that gating the arm made the band pure: the re-based **rung**
tree still reads 0.176501.  The arm's removal changes the magnitude and the grouping (so the switch is live),
and the remainder is a second width dependence in the rung tree — most plausibly the delivery's own
band-uniformity work (the mmvq per-type `calc_nwarps`/VDR and MMQ `J` selection that makes W=1..8 one arm), which
lives in block 07 and later and is **not applied at R06**.  `bin-r382` reading PASS on the same model is the
evidence the shipped *set* is pure.  **Attribution is owed: re-run this probe at every rung** and name the rung
that restores it; if R18 does not, it is a delivery-code loss in the port and rule 13 applies.

## R06.6 Owed

| item | why |
|---|---|
| routed-MMB (`MMB_ROUTED=1`) arm on an IQ-family MoE | aborts at R06 (B1, `TODO` #397); owed at R10, and default-off on RDNA4 |
| the IQ3_S dense prefill on gfx1201 | aborts at R06 (B1) until block 10 lands; `GGML_CUDA_MMB=0` is the workaround |
| **the residual width impurity** (`test-logits-width-probe` FAIL 0.176501 with the few-row arm off) | unattributed; re-run at **every** rung and name the one that restores it (bin-r382 is PASS 0).  If R18 does not, it is a delivery-code loss in the port |
| whether the few-row MMQ WMMA can be the band's single arm | `TODO` #398; the op-level curve is already recorded in §R06.5 (2-3x at n=4..8) |

---

# R07 — block 07, the k-quant decode/prefill band (mmvq VDR, Q6_K MMQ, Q1_0, grid pad) · **DONE 2026-11-29** — `6f80f82f9`

```
git cherry-pick 255178d60        # 14 files, +1633/-137 (mmvq-wmma.cu/.cuh are new: 454 lines)
```

## R07.1 The eight conflict regions (3 files)

| file / region | what | resolution |
|---|---|---|
| `ggml-cuda.cu` (1) | block 07 adds `mmvq-wmma.cuh` **and** `moe-weighted-reduction.cuh` | keep `mmvq-wmma.cuh`; the MWR include is dead here (upstream moved its users into `fusion.cu` at #33087) |
| `mmvq.cu` (1, device table id) | upstream added an **RDNA1** table and maps `RDNA3_5`/`RDNA4_M` to the RDNA2 table; block 07 splits `RDNA3_5` into its own table and `RDNA2` into a `NAVI21` table | union: `RDNA4`, `RDNA3_0`, **`RDNA1`** (upstream), `RDNA3_5` (delivery), `RDNA2 -> NAVI21` (delivery), `RDNA4_M -> RDNA2` |
| `mmvq.cu` (2, host table id) | the same mapping, host side | the same union |
| `mmvq.cu` (3, `calc_nwarps`) | upstream adds an RDNA1 branch (4/2 warps by `ncols_dst`); block 07 adds an RDNA3_5 branch (2 warps for Q8_0 over the whole 1..8 range, 1 otherwise — the delivery's band-uniformity rule for Strix Halo) | union: both branches (disjoint `table_id`s) |
| `mmvq.cu` (4, `calc_rows_per_block`) | upstream adds `MMVQ_PARAMETERS_RDNA1` to the generic switch; block 07 adds a `NAVI21` branch (1/2/4 rows by `ncols_dst`) | union: the NAVI21 branch first, then the generic switch **including** `RDNA1` |
| `mmvf.cu` (1, `mul_mat_vec_f` signature) | upstream typed the src1 (`T_y`, BF16-src1 support from #32533) and added a `static_assert` + `T_y2` alias; block 07 added the `nrows` parameter and the row guard | union: block 07's `(ids_stride, nrows)` signature **+** upstream's assert/alias |
| `mmvf.cu` (2, the reduction) | **the rung's real union.** Upstream rewrote `warp_reduce_sum` (HIP DPP/swizzle, #32215) and added an `only_lane0_is_used` template flag, using it in the main loop; block 07 added a `batched_reduce` (one cross-warp exchange for all columns instead of two barriers per column) that needs **every** lane's value | keep block 07's `batched_reduce` **and** upstream's flag form: the batched block calls `warp_reduce_sum<warp_size, false>` (it writes every thread's warp slot), the non-batched loop and the gate reduce take upstream's `(block_size > warp_size \|\| ncols_dst == 1)` flag |
| `mmvf.cu` (3, `mul_mat_vec_f_vb`) | block 07 inserts a whole new short-row kernel between `mul_mat_vec_f` and `mul_mat_vec_f_switch_fusion`; upstream's side is the template header of `switch_fusion`, which gained `typename T_y = float` | union: the `vb` kernel first, then upstream's template header |

## R07.2 What the build found (both real, one a numerics trap)

1. **The new `mul_mat_vec_f_vb` kernel reads F32 activations.**  Block 07's launcher guard was
   `(T == float || T == nv_bfloat16) && type_acc == float` — written when the src1 was always `const float *`.
   With upstream's typed src1, a **BF16 src1** (which #32533 now routes to MMVF for BF16 weights) would have
   been handed to a kernel that reads it as F32: the compile error (`cannot initialize a parameter of type
   'const float *' with an lvalue of type 'const __hip_bfloat16 *'`) is what stopped a silent misread.
   Resolution: `&& std::is_same_v<T_y, float>` — the `vb` path is the delivery's F32-activation fast path and a
   BF16 src1 keeps upstream's `mul_mat_vec_f`.  **This is exactly the class trap 3 warns about**: the delivery's
   guard was correct for its own base and *silently wrong* one upstream commit later.
2. The two batched-reduce hits needed `warp_reduce_sum<warp_size, false>`: `only_lane0_is_used = true` (upstream's
   default in the band) leaves only lane 0 correct, and `batched_reduce` writes every thread's warp slot.  Getting
   this wrong would have been a wrong-value bug with no compile error, on the multi-token shapes only.

Nothing else moved: the block's other 12 files applied verbatim (checked line by line: every added line of the
block's own delta is present in the merged file, and `mmq.cu` / `mmq-load-tiles.cuh` / `mmq-vec-dot.cuh` /
`vecdotq.cuh` / `common/common.cpp` are byte-identical to the block's delta because upstream never touched them in
the 247 commits).

## R07.3 Verification

| check | result |
|---|---|
| build | green (no markers; `mmvq-wmma` TUs compiled) |
| 4B Q8_0 f16, 1 GPU | **`100 chars sha=1c5d32ac537d`** == reference |
| 35B-A3B Q8_0, 2-GPU `-sm tensor`, 5246-token prompt | **`82 chars sha=923e256a18a4`** == bin-r06 |
| prefill-logit KLD (27B Q8_0, wikitext, ctx 512 × 40) | **0.000000 / 100.000 %** vs the base recorded from bin-r05 (== bin-r06's logits) — PASS |
| `test-backend-ops -o MUL_MAT_ID` | **1097/1097** |
| decode/prefill A/B vs **bin-r06** | 30B-A3B Q4_K_M: pp2048 **4014.9 -> 4071.8** (+1.4 %), tg128 116.83 -> 117.04 (+0.2 %).  4B Q8_0: pp2048 7584.7 -> 7564.6, tg128 91.96 -> 91.43 (−0.3 / −0.6 %, both inside the ±0.2/±47 noise).  **No regression; the delivery's block-07 wins were measured on larger-K dense shapes and Strix Halo, so this box reads them as noise.** |

## R07.4 The width probe is still FAIL — and now it has a mechanism

`test-logits-width-probe`, 27B UD-Q4_K_M, `P=4096`, `ubatch=512`, `GGML_CUDA_MMB=0`:

| rung | `width_purity` | worst maxdiff |
|---|---|---|
| bin-r382 (delivery) | **PASS** (flat + boundary) | 0 |
| R06 | FAIL | 0.176501 |
| R07 | FAIL | 0.208482 |

**The maxdiff is not a damage meter and "more" is not the reading**: it is the worst per-logit gap between a W=1
and a W=8 decode of the same state, and each rung puts a different kernel mix in the band, so the number moves for
reasons that have nothing to do with the change under test (R07 *lowers* the number on some widths and raises it on
others).  What matters is PASS/FAIL, and it is still FAIL — so block 07 is **not** the block that restores
uniformity.  Scope tests run on this rung's build (each is one probe run, and all of them FAIL):

| arm | reading | what it rules out |
|---|---|---|
| default (band on MMVQ) | 0.208482 | — |
| `FA=0` | 0.124605 | flash attention is not the cause (its own width dependence is a separate, known delta) |
| band forced to MMQ (temporary `should_use_mmvq -> false` build) | 0.192109 | the MMVQ per-`ncols_dst` kernels are not the *only* cause |
| `GGML_CUDA_MMQ_J_MAX=16` / `=32` | 0.208482 (unchanged) | MMQ's `J` selection is not it either (J does not move on these shapes) |
| 4B Q8_0 (dense) | 0.170814 | not a hybrid/GDN effect |
| 27B Q8_0 (hybrid) | 0.226492 | (same) |

A temporary dispatch trace (`GGML_CUDA_MM_TRACE=1`, reverted) shows what the band actually runs on gfx1201: `mmvq`
for every quantized type at n = 1..8, `mmvf` for the f16 tensors — i.e. the divergence is inside the per-width
matvec family itself, in whichever kernel each width picks.

**Hypothesis (with a mechanism, to be confirmed at R08):** the delivery does not make upstream's per-width kernels
uniform — it serves the band through **row-generic fused paths** that block 08 onward add, and those say so in
their own comments ("*Their kernels are row-generic, so on RDNA4 and RDNA3_0 the verify band (2..8 tokens) takes
them too; the quantized values are the ones `quantize_q8_1` would write, so W = 1..8 stay bit-identical*",
`0008-...patch` line 756).  If that holds, R08 (the fusion kernel set) is where the probe should turn green, and
the rung that makes it green is the block that owns the band's uniformity.  **Run the probe at R08 before and
after the rung.**  If it is still red at R18, the port lost the delivery's band work and rule 13 applies.

## R08 — block 08, the fusion kernel set  ·  `388c0b282`

### R08.1 The shape (the trial pick's map held exactly)

21 conflict regions across 8 files, as `HANDOVER-R08.md` §7.1 predicted; two port rounds of build errors on
top.  38 files, +5858/−461.

| file | regions | resolution |
|---|---|---|
| `ggml-cuda.cu` | 4 (incl. the 2301-line dispatcher region) | **the D2 relocation**: the dispatcher + matchers are DELETED here and live in `fusion.cu`; region 3 union (block 08's `op_timing` bracket **+** upstream's `ggml_cuda_fusion_disabled()` guard); region 4 take upstream's factored `ggml_cuda_fusion_add_alloc_deps()` call (block 08's rules move INTO it, §R08.4 item 4) |
| `quantize.cu` | 5 | **two-way API union**: upstream templated the kernel on `src_t` (BF16-src1: `void*` + `type_src1` + `quantize_load4`), block 08 added `n_chunks` + `glu`/`swiglu`.  Template `<typename src_t, ds_layout, scatter, bool glu = false>`, both param sets, block 08's chunk loop with upstream's typed loader inside it |
| `quantize.cuh` | 1 | union: block 08's `n_chunks`/`ggml_cuda_quantize_mmq_q8_1_n_chunks()` + upstream's `x`/`type_src1` comment; **`quantize_cuda_t` dropped** (unused in all three versions — upstream deleted it as dead, block 08 kept it) |
| `mmvq.cu` | 3 | **keep upstream's new RDNA1 nwarps table, drop the inline RDNA3_5 branch** (it is owned by `mmvq_rdna_nwarps()` in `mmvq-rdna.cuh`, which block 08 introduced and which already calls it), upstream's `i == 0 ? <warp_size,true> : <warp_size>` lane-0 form inside block 08's recursive-halving fast path, and block 08's **src1 Q8_1 cache** (over upstream's plain pool buffer) with `type_src1` added |
| `mmq.cu` | 3 | `swiglu`/`swiglu_dense` params + upstream's widened `F32\|BF16` src1 assert (plus a new guarded assert, §R08.4 item 3) and `src1_d`/`q8_1_chunks` at every call site |
| `norm.cu` / `norm.cuh` | 1 / 1 | **D17 = plain union** (`l2_clip` + `l2_norm_pair`/`rms_norm_q8_1`/`add_rms_norm_q8_1`) — different ops, no matcher collision |
| `topk-moe.cu` | 3 | **D9 union**: upstream's matcher (+`norm_bias`/SCALE denominator) **plus** block 08's `sorted` field/`GGML_CUDA_TOPK_SORTED`; the reduce keeps block 08's k-lane selection **and** upstream's `+ config.norm_bias` |

### R08.2 D2, decided and executed: ONE dispatcher, in upstream's `fusion.cu`

The maintainer's directive, in substance (not quoted — see `AGENTS.md` → *Editing the docs*): one dispatcher
that future upstream updates can be mapped onto, which carries every expectation of the delivery repo, breaks
neither existing functionality nor correctness, and regresses no performance.  The evidence that made this a real
decision and not a
preference is in `DECISIONS.md` D2: **neither dispatcher is a superset.**  Both sides independently moved
the same `static int ggml_cuda_try_fuse` out of `ggml-cuda.cu` (base: `ggml-cuda.cu:4469`, no `fusion.cu`),
the 17 inherited `ggml_cuda_can_fuse` op-sequences are identical, and then they diverge — upstream has 0
Q8_1 arms (block 08 has 25) and 5 Inkling-2 arms (block 08 has 0).

**Executed:** the delivery's arms are re-expressed inside `fusion.cu` in upstream's idiom
(`static int ggml_cuda_try_fuse_<name>` + one call line per arm), `ggml-cuda-try-fuse.cu`/`.cuh` are never
created (`CMakeLists.txt:118` is `file(GLOB *.cu)` so nothing else is needed), and block 10 becomes "add
these arms" at R10.  This is a relocation **within** blocks: block 08's arms stay block 08's, block 10 still
delivers its arms and its `cache_blocks_fusion` pre-pass.  `fusion.cu` grew 2602 → 3093 lines.

### R08.3 How the relocation was done (and why it was not a 26-hunk hand port)

Block 08's own delta to `ggml-cuda.cu` is **652 added lines / 37 hunks** — not the 2652 lines that appear in
the conflict regions (most of those are unchanged upstream code already present in `fusion.cu`).  Of the
652, **508 belong in `fusion.cu`**: `should_fuse_rope_set_rows` 76, `ggml_cuda_try_fuse` 404,
`should_fuse_mul_mat` 18, `should_fuse_mul_mat_vec_f` 5, `should_fuse_mul_mat_vec_q` 5.  The other ~144
(`buffer_get_tensor` 74, graph capture 16, `graph_optimize` 26, the context dtor 6, `device_supports_op` 3)
stay in `ggml-cuda.cu` and auto-merged.

Because base, the delivery and upstream are three edited versions of **the same text**, the port was done
with `git merge-file` on the two contiguous dispatcher regions (matchers; `try_fuse`) instead of by hand: it
turned 26 hunks into **3 conflicts**, of which two resolved to "take upstream's" and one to a union.  That is
the technique to reuse at R10 — it is much cheaper and more faithful than a manual port.  Note the two
regions are **non-contiguous in `ggml-cuda.cu`** (`should_fuse_mul_mat` … `mul_mat`; `try_fuse` much later)
but contiguous in `fusion.cu`.

### R08.4 Findings (all reported to the maintainer before the commit, per `AGENTS.md` rule 12)

1. **D10's premise was FALSE.**  `HANDOVER-R08.md` §7.4 and `DECISIONS.md` D10 both said the delivery's
   `ggml_cuda_should_fuse_rms_norm_mul_rope` is "the pre-MROPE version (NORMAL/NEOX only)".  It is not: it
   already accepts `GGML_ROPE_TYPE_MROPE`/`IMROPE` behind `GGML_CUDA_DISABLE_ROPE_MROPE_FUSE`, plus
   `GGML_CUDA_DISABLE_RMS_NORM_MUL_ROPE`.  So D10 is a **line-level 3-way merge**, not "take upstream's
   superset"; upstream's genuine additions are the `sections[]` validation and the ncols<=256 block tuning.
2. **Block 08 carries a numerics change.**  `quantize.cu`'s kernel moves `sum` before `d_inv` **and**
   changes the DS4/D2S6 `s` field from upstream's `d*sum(q)` to a plain `sum(x)`.  Preserved **verbatim**
   (validated delivery code, rule 13), but it is an arithmetic claim the patch carries: the prefill KLD and
   the text arms are its oracle (§R08.5).
3. **A latent BF16 misread closed.**  Upstream now allows a BF16 `src1` into fused `mul_mat_q`; the
   delivery's glu/swiglu quantizers read `const float *` only.  The assert is now
   `GGML_ASSERT(!swiglu || src1->type == GGML_TYPE_F32)` — it fails loudly instead of computing garbage
   (R07's `T_y` trap in predicate form).  **The fusion predicate must also refuse BF16 for those arms** —
   owed, §R08.7.
4. **`ggml_cuda_fusion_add_alloc_deps` is NOT a superset.**  Upstream's function has the shared-expert
   rotate and the gate/up/GLU rule; block 08 contributes five more.  **Three moved in**
   (`ple_conv_match_at_concat`, `gdn_conv_match_at_concat`, `norm_gated_match_at`) — these are the
   delivery's own arms' aliasing protection, the exact silent-corruption class `gate-fusion-alias-copy.sh`
   (issue #287) exists for, so dropping them was not an option.  **Two were judged superseded** (NVFP4
   per-tensor and per-expert scale rules): they protect a fusion of *explicit `MUL` scale nodes*, the
   representation upstream replaced with `ggml_get_src_scale` — and upstream's `try_fuse` returns 0 for any
   `scaled_mm` before those arms can run.
5. **A superseded mechanism was taken from upstream, not from the delivery.**  Block 08's gate/up/GLU arm
   matched `{op, MUL, bias, op, MUL, bias, GLU}` with explicit scale nodes; upstream restructured it to
   `{op, bias_op, op, bias_op, GLU}` + tensor scales.  Upstream's form was taken (the ladder's graph is
   upstream's) and **block 08's whole surviving delta in that block is the
   `ggml_cuda_rdna3_5_dense_glu_disabled()` guard** — which was re-applied to all four sites (the no-bias
   `mul_mat_vec_q` site was missed by the merge and restored in `7a4213350`).

Two mechanical notes for the next rung: `git merge-file` **silently dropped** three delivery helper
*definitions* whose call sites survived (`ggml_cuda_should_fuse_mul_q8_1`, `ggml_cuda_find_mul_q8_1_matmul`,
`ggml_cuda_topk_moe_fusion_disabled`) — a build catches an undefined function, but **always grep the
relocated names back in** after a text-level merge.  And a dropped `src1_d` alias broke two files: it is just
`(const float *) src1->data`, so prefer the tensor when the new API takes `const void *`.

### R08.5 Verification

| check | result |
|---|---|
| build (whole set, `all`) | **green** — 4 rounds of port errors fixed, no markers tree-wide |
| 4B Q8_0 f16, 1 GPU, `-sm layer` | **`100 chars sha=1c5d32ac537d`** == reference |
| 35B-A3B Q8_0, 2-GPU `-sm tensor`, 5246-token prose | **`82 chars sha=923e256a18a4`** == bin-r07 (measured on both) |
| prefill-logit KLD (27B Q8_0, wikitext, ctx 512 x 40) | **0.000521 / 98.804 %** vs a **bin-r07-recorded** base — PASS (limit 0.005 / 98 %).  **Not** bit-identical, and correctly so: block 08 changes prefill kernels (quantize/norm/mmq) |
| `test-backend-ops -o MUL_MAT_ID` | **1097/1097** |
| `--version` of `bin-r08` | `commit 7a4213350` (rebuilt after the repair, per trap 2) |
| GPU faults | `gate-prefill-logits.sh` reports the kernel journal and every run log clean |

### R08.6 The width probe: the §7.7 hypothesis is REFUTED

`test-logits-width-probe`, 27B UD-Q4_K_M, `P=4096`, `ubatch=512`, `GGML_CUDA_MMB=0`:

| rung | `width_purity` | worst maxdiff |
|---|---|---|
| bin-r382 (delivery) | **PASS** | 0 |
| R06 | FAIL | 0.176501 |
| R07 | FAIL | 0.208482 |
| **R08 (before the rung)** | FAIL | **0.208482** (identical to R07 — the ladder was in the expected state) |
| **R08 (after the rung)** | **FAIL** | **0.3292** |

The handover hypothesised that block 08's row-generic fused Q8_1 paths
(`should_fuse_mul_mat_vec_q(..., verify_band=true)` + `should_fuse_mul_q8_1`, whose own comment claims the
bit-identity) are what makes W = 1..8 uniform.  **They are present in the re-based tree and the probe still
fails**, so the hypothesis does not hold — block 08 is **not** the block that owns the band.  The pattern is
the same as R06/R07: only W = 1..4 differ from W = 8, W = 5..8 agree.  Carried to R09/R10 per §7.7; if it is
still red at R18 it is a delivery-code loss in the port and rule 13 applies.  (Per §R07.4 the maxdiff is not
a damage meter: each rung puts a different kernel mix in the band.)

### R08.7 Owed / carried forward

| item | why |
|---|---|
| the §7.6 gate ladder | **three run, three read, all vacuous-by-construction — none is a defect in this rung** (each is evidenced by which patch creates the arm/option): `gate-norm-rows-alias.sh` section A **FAIL** with `fused=0 declined=0` — `ggml_cuda_norm_rows_try_fuse` is created by patch **0010** (block 10), so the kernel is present (`norm-gated.cu`, with `norm_rows_alias_conflict()`) but nothing dispatches it: **waits on R10**.  `gate-gdn-epi.sh` **text identity green on every arm** (`both 22bfcf93c0ab` / `79923d9ceb5e` / `fd36876910c2` at -ub 2/4/8/512, on-vs-off throughput within noise) but **the mechanism is vacuous** (`no 'gate_beta decode/verify'`, `no 'gdn_epi: decode/verify'`): `ggml_cuda_gate_beta_{bf16,verify}_try_fuse` come from patches 0009/0010 and `gdn_epi_verify_try_fuse` from 0010: **waits on R10**.  `gate-glu-inplace.sh` **A PASS (34 cases, non-vacuity confirmed)**, **C dense identical (`ad1333a99867`)**; the host-expert MoE arm cannot run — `error: invalid argument: --host-experts`, an option patch 0009 adds: **waits on R09**.  **Not yet run: `gate-fusion-alias-copy.sh`** (the heavyweight KLD gate, and the one §R08.4 item 4 makes most relevant), `gate-lora-fusion.sh` |
| the swiglu/glu BF16 predicate rule | the assert is in place (§R08.4 item 3); the *predicate* (`ggml_cuda_should_fuse_mul_mat_q` and the delivery's swiglu arm) must refuse a BF16 src1 so the assert is a net and not the mechanism |
| **rule 13 read on the gate/GLU arm** | block 08's explicit-MUL-scale form was replaced by upstream's tensor-scale form (§R08.4 item 5).  Text and KLD are green, but rule 13 wants an **op-level** read on the shapes it serves (and block 08's form is the one the width-probe hypothesis implicated) |
| width purity | FAIL 0.3292 → R09/R10 (§R08.6) |
| the delivery arms block 10 still owns | `cache_blocks_fusion` (the pre-pass), the `gdn_norm_pending` state machine, the 41st-arm families (`hc_*`, `cpy_batch`, `ple_conv`, `gdn_conv/store`, `indexer_relu_sum`, `mul_mat_dual_output/q_pair/row_concat/id_weighted_down`, `fwht`/`fa_had`, `tq`) — all R10's delta, none created here |

## R07.5 Owed / carried forward

| item | why |
|---|---|
| width purity | still FAIL; mechanism hypothesis in §R07.4 — re-run at R08 (before and after), and at every rung |
| `--wmma-verify` (the block's opt-in WMMA verify band, default OFF) | untouched by this rung and inert by default; its own gate (`ENVIRONMENT.md` §17, `GREEDY-PURITY.md` §25) is unchanged.  Note it is the *same mechanism* as upstream's gated-off few-row arm (`TODO` #398) |
| the IQ3_S MMB dense arm / routed MMB (`TODO` #397) | still owed at R10 |
| decode-band wins on this box | block 07 reads as noise here (4B/30B Q4_K_M); the delivery's own numbers came from larger-K dense shapes and gfx1151 |
