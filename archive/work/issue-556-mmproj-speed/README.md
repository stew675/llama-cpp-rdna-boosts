# archive/work/issue-556-mmproj-speed — the 3-mode decode-speed cliff (`--mmproj` vs no `--mmproj`, Qwen4-35B-A3B Q8_0)

**Status: FIXED AND RELEASED IN r562 (`v20-c4b6890f8-r562`, 2026-12-18, §12) — block `0012` amendment (KFD re-arm watchdog + 2 MiB host-pool VMAs); validated and gated.**
Tracking issue: [#556](https://github.com/stew675/llama-cpp-rdna-boosts/issues/556).
The fix is in `patches/` on the working tree (block `0012`); no new block, no renumbering, no `TODO` row.
---

## 0. One line

On Qwen4-35B-A3B Q8_0 with the Qwen4 `runme` MoE/host-pool config (`-ncmoe 48 -lme mirror --kv-unified`),
decode speed is **not one number** — it lands in one of **three modes (~48 / ~68 / ~85 t/s)**, and the mode is
flipped by the **free VRAM on the card at decode time**, not by the multimodal code path.  The whole
difference is carried by two default-on MoE-expert-cache features: the **sync-free decode device remap**
(`GGML_MOE_DEVREMAP=1`) reading **admission-rejected ("cold") experts in place through the pinned host pool's
device alias over PCIe** (`MOE_HOST_POOL_COLD=1`).  Turn either off and both arms collapse to the middle mode
(~68 t/s) deterministically.

---

## 1. The three modes

Box: 1× R9700 (gfx1201, 32 GiB) + Raphael iGPU, Ryzen 7 9800X3D, 96 GiB RAM, ROCm 10.2,
model `/llm/models/Qwen4/35B-A3B/Q8_0` (Qwen4-35B-A3B Q8_0, arch `qwen4exp`, 41 blocks, 256 experts / 8 used,
60 GB across 2 shards, `mmproj-F16.gguf` 857.6 MiB).
Request: the issue #556 JavaScript-gen prompt, greedy (`temperature 0`, `seed 42`), `max_tokens` 200-300,
`cache_prompt:false`; server flags = the `runme` set with `--ctx-size 32768`, `--spec-type` omitted unless
noted.  Numbers are `predicted_per_second` from the server, and the same three modes show with
`--spec-type draft-mtp` (slow ~65-68, mid ~68, fast ~86-100 t/s).

| mode | decode | how you get it | notes |
|---|---|---|---|
| **A: slow** | **47.6–48.6 t/s** (21 ms/tok) | default, **no `--mmproj`** — also `--mmproj … --no-mmproj-offload` (projector on CPU: identical GPU memory to no-mmproj) — also the ~1-in-4 unlucky `--mmproj` (GPU) fresh process | been slow in **15/15** no-mmproj runs |
| **B: middle** | **67.8–68.7 t/s** (14.7 ms/tok) | `GGML_MOE_DEVREMAP=0` **or** `MOE_HOST_POOL_COLD=0`, on **either** arm | deterministic, identical in both arms |
| **C: fast** | **85.0–85.4 t/s** (11.6 ms/tok, no spec) | default with `--mmproj` **on GPU**, **or** no-mmproj plus **600–860 MiB of VRAM held by another process** | reproducible 3/3 with the ballast; `--mmproj` GPU arm is **bimodal**: 3/4 fast, 1/4 falls to mode A (~25 runs) |

Everything else that was measured is identical across the modes (see §3): same prompt/template/tokens,
same greedy text, same op inventory and kernel launch configs, same graph replay census, same MoE-cache
census, same H2D copy count/median duration.

---

## 2. Ruled out (measured, do not re-derive)

* **Not the multimodal code path.**  `--mmproj mmproj-F16.gguf --no-mmproj-offload` (projector on the CPU,
  857.6 MiB file-mapped + 248 MiB CPU compute buffer, **free VRAM 1780 MiB — identical to no-mmproj**) reads
  **47.75 t/s**, i.e. mode A.  So `pos_2d`, `has_mtmd`, `mtmd` warmup etc. are all inert.
* **Not `pos_2d` / the packed kq-mask reserve.**  `LLAMA_KQ_MASK_PACKED_RESERVE=1` on the no-mmproj arm does
  nothing (48.6 t/s no spec; 70 vs 65 t/s in the earlier spec-on pair).
* **Not the prompt/tokens/template.**  `/apply-template` and `/tokenize` return identical output in both arms;
  greedy text (temp 0, seed 42) is byte-identical.
* **Not the H2D buffer types / copy speed.**  `rocprofv3 --memory-copy-trace`: 27 330 (no-mmproj) vs 27 484
  (mmproj) H2D copies, identical median 35.8 µs and p90 42.7 µs, same bytes; and the speed gap survives that
  trace (47.0 vs 79.8 t/s under it).
* **Not the KV/attention/QSA path, not spec decoding.**  The gap is present with `--spec-type none`;
  `LLAMA_QSA_SPARSE_FA=0`, `LLAMA_QSA_OFF=1`, `LLAMA_QSA_DENSE_DECODE_UNTIL=0` do not equalise the arms.
* **Not the arena/slab size.**  The slab is created **before** `--mmproj` loads, so the arena is identical in
  both arms (26 520 MiB sizing, 25 837.9 MiB settled, identical evict/rearm lines) — the observation that
  started this.  What differs is the **free VRAM left over** (see §3).
* **Not host CPU / sampling / the server loop.**  CPU-time and GPU clocks (~3.5 GHz sclk) match; the GPU reads
  98–100 % "busy" in both.

---

## 3. What is established

### 3.1 The extra VRAM *is* the switch — proven with an external holder

`marm` arm: `arm.py <tag> nomm` with a separate process holding VRAM (`hold.cpp` here, or the maintained
`wip/bench-56gb/gpu-ballast`):

| held VRAM (other process, plain `hipMalloc`+`memset`) | no-mmproj decode |
|---|---|
| 0 | 47.7 t/s |
| 600 MiB | **85.1 t/s** |
| 860 MiB | **85.3 t/s** (×2) |

And the reverse: `--mmproj` on the **CPU** (no GPU allocation) is 47.75 t/s; on the **GPU** it holds 857.6 MiB
of weights (+ its 512 MiB mtmd compute buffer from the slab work region at warmup, released) and is 85 t/s.
Free VRAM at teardown: **1782 MiB** (no-mmproj) vs **920 MiB** (mmproj); from `GGML_CUDA_SLAB_STATS=1` during
decode: **1122–1278 MiB free** (no-mmproj) vs **262–418 MiB free** (mmproj), `outside_max=857.6 MiB` (the
projector weights, the only outside-the-slab allocation that differs).

### 3.2 The mode is carried by `GGML_MOE_DEVREMAP` + `MOE_HOST_POOL_COLD`

| arm | no-mmproj | mmproj (GPU) |
|---|---|---|
| default | 47.8 | 85.0 (sometimes 47.6) |
| `GGML_MOE_DEVREMAP=0` | **68.5** | **68.7** |
| `MOE_HOST_POOL_COLD=0` | **67.8** | **68.0** |

i.e. **mode B** is the baseline with the device remap *or* the in-place cold read disabled; **mode A** is the
DR+COLD path performing *worse* than that baseline (~+9 ms/token); **mode C** is DR+COLD performing *better*
(~-3 ms/token).  `MOE_HOST_POOL_ALLOC=portable|thp` makes no difference.

### 3.3 Things that are byte-for-byte identical across modes

From `GGML_CUDA_GCDBG=1`, `GGML_CUDA_GRAPH_TRACE=1`, `-lv 4` census and the kernel/copy traces:
`calls=8360 nodes=791011` with the same per-op counts (`MUL_MAT 1852`, `MUL_MAT_ID 672`, `FLASH_ATTN_EXT 70`, …);
graphs `direct=362 replay=8001 capture=79 properties_changed=44`; MoE cache `h=0.975`, `fills`, `evictions`,
tables/slots (120 / 24 318), `device remap: 120705 tables served, 0 declined`, `takeover`, `cold admission=…
admission-rejected (served cold)=8547` — all equal to the digit; kernel names/grids/blocks/LDS and counts
identical (`rocprofv3 --kernel-trace`).

### 3.4 It is a timing/overlap effect, not a raw kernel-cost effect

Any serialisation erases the difference: `rocprofv3 --kernel-trace` (both 43 t/s), `GGML_CUDA_OP_TIMING=1`
(per-graph `cudaStreamSynchronize`; both 36.4 t/s) and `gdb` attach all level the arms.  The DR path exists to
remove a per-routed-op `cudaDeviceSynchronize`; the COLD path replaces an H2D fill with an **in-place PCIe read
of the pinned host pool from inside the MoE kernel**.  So the working hypothesis is that the mode is the
*overlap* (or the PCIe read latency/throughput) of that cold path against the rest of the step — which is why
mode C can be *faster* than an arena fill and mode A *much slower*.

### 3.5 The one free-VRAM read on the decode path (candidate, not proven)

`ggml_cuda_pool_floor_refuses()` (`ggml/src/ggml-cuda/ggml-cuda.cu`, ~line 1141) keeps a **512 MiB free-VRAM
floor** while the MoE cache is active (`moe_cache_floor_active()`, `GGML_CUDA_POOL_MIN_FREE_MIB`) on the legacy
workspace pool's `alloc`: a refusal is resolved by `cudaDeviceSynchronize()` + `clear_pool()` +
`invalidate_cuda_graphs()` + a retry through `ggml_cuda_device_malloc`.  With 262–418 MiB free (mmproj) any
≥1 MiB pool alloc is refused; with ~1200 MiB free it is not.  Caveats: the pool's whole high-water is only
2.9 MiB, and a forced high floor on the no-mmproj arm (`GGML_CUDA_POOL_MIN_FREE_MIB=600…2000`) did **not**
flip it to mode C while `=0` on the mmproj arm read 47.6 once (could be the 1-in-4 bimodality).  So this is a
candidate, not the answer.

### 3.6 The 1-in-4 slow `--mmproj` process

Fresh processes with the same command line land mode C ~75 % and mode A ~25 %, with identical logs and census.
The maintainer's hypothesis to test: the model's `mmap` / page cache / driver state from the previous run
not being released fast enough (e.g. the file-backed mapping or the freed VRAM not yet reclaimed when the next
process sizes/loads).  Untested.  Note `--load-mode mmap` and `-lme mirror` (32.6 GiB pinned host mirror, 32 GiB
THP-backed pool — same AnonHugePages in both arms).

---

## 4. Reproduction

```sh
# the arm runner (this directory).  Usage: arm.py LABEL {mm|nomm} [KEY=VALUE ...] [--cli-flag ...]
python3 archive/work/issue-556-mmproj-speed/arm.py a_nomm  nomm
python3 archive/work/issue-556-mmproj-speed/arm.py a_mm    mm
python3 archive/work/issue-556-mmproj-speed/arm.py b_nomm  nomm  GGML_MOE_DEVREMAP=0
python3 archive/work/issue-556-mmproj-speed/arm.py c_mm    mm    MOE_HOST_POOL_COLD=0
python3 archive/work/issue-556-mmproj-speed/arm.py c_cpu   mm    --no-mmproj-offload

# the VRAM holder (this directory; or the maintained wip/bench-56gb/gpu-ballast)
gcc -O2 -o /tmp/hold archive/work/issue-556-mmproj-speed/hold.cpp -I/opt/rocm/include -L/opt/rocm/lib -lamdhip64
# or: HIP_VISIBLE_DEVICES=0 wip/bench-56gb/gpu-ballast 0.375     (384 MiB)
HIP_VISIBLE_DEVICES=0 /tmp/hold 860 &   # start AFTER the server is healthy, before the request
python3 archive/work/issue-556-mmproj-speed/arm.py a_nomm_held nomm
```

`arm.py` assumes the model dir `/llm/models/Qwen4/35B-A3B/Q8_0` and the built server
`~/llama.cpp/build-rocm/bin/llama-server`; both are overridable via `MODEL_DIR=` / `SERVER=` env.
It polls `/health` (bounded), sends one request, prints the server's `timings`.  One arm ≈ 25 s warm.

**Before any cross-process comparison** pin `MOE_EXPERT_HEATMAP=load` (the sidecar is rewritten at teardown) and
note the first request is the one that does the arena sizing and heat seed.

---

## 5. Open questions — the next session's work

1. **Which free-VRAM read actually flips a flag?**  The only decode-path reader found is
   `ggml_cuda_pool_floor_refuses()`.  Instrument: add a one-line census (or use `wip/vram-headroom-audit`'s
   `hipalloc-trace.so` LD_PRELOAD interposer) to log every `hipMemGetInfo`/`cudaMemGetInfo` caller and the
   `pool_floor_refuses` verdicts during a request, and compare mode A/B/C.  If the floor never fires, the
   trigger is not in llama.cpp's code at all (see 2).
2. **Is it the driver/hardware rather than a code flag?**  Measure the throughput of a GPU kernel reading the
   pinned host pool's device alias (`cudaHostRegisterMapped` + `cudaHostGetDevicePointer`) on a nearly-full
   card vs a roomy one — e.g. a tiny HIP kernel that reads 1 MiB from the mapped host pointer in a loop,
   under `wip/bench-56gb/gpu-ballast` at 0 / 600 / 860 MiB.  If the read itself halves, the "flag" is the
   card's/driver's host-access path under VRAM pressure and the delivery side is a placement/bandwidth fix.
3. **Pin the DR+COLD slow/fast mechanism.**  Does the DR lag policy run when the host is ahead
   (`devremap_prep_locked` drops the lag if `dr_lag_host[cap] != dr_lag_seq`)?  Add a counter for
   lag-skips / policy runs / fills / "served cold" and compare the three modes (the aggregate census is
   identical, so look at per-token timing: is the cold read *in* the MoE kernel slower, or are the H2D fills
   overlapping differently?).
4. **The 1-in-4 slow mmproj process.**  Run N=20 fresh processes per arm and record the distribution; then
   test the maintainer's mmap-release hypothesis: `--load-mode none` vs `mmap`, `echo 3 > drop_caches` between
   runs, `sleep` between runs, sequential vs interleaved, and whether a `gpu-ballast` holder (which has no
   mmap at all) is also bimodal or stable.
5. **Make mode C deterministic and available without `--mmproj`.**  Target: no-mmproj at ~85 t/s always (not
   the 68 t/s mode B floor).  Decide whether the fix is (a) making the cold/DR path fast by construction
   (prefetch/async read, or fill instead of cold when it is cheaper — `COLD=0` costs 68), or (b) a
   placement/policy change so the arena + pool path itself reaches 85, or (c) accepting mode B as the floor
   and removing the mode-A cliff.  Any change here is a block amendment (`0008`/`0009`/`0015`/`0006` lines)
   and needs the maintainer's go-ahead before it is cut.
6. **Re-measure on r554** — every number here was taken on the r552 tree (`~/llama.cpp` build-rocm at
   `64d51e24a`); r553/r554 changed blocks `0003`–`0005` + `0012`/`0014` glue (RDNA4 WMMA/MMQ/GQA-6/`mm.cuh`).

Gates any delivery change owes: `scripts/gate-host-pool.sh`, `scripts/gate-moe-promise.sh`,
`scripts/gate-moe-residency-repro.sh`, `scripts/gate-prefill-logits.sh`, same-seed greedy text with
`MOE_EXPERT_HEATMAP=load` (`GREEDY-PURITY.md` §89), `test-logits-width-probe`, and `validate-set.sh` if a patch
is re-cut.

---

## 6. Files

| file | what |
|---|---|
| `arm.py` | one measurement arm: starts `llama-server` with the `runme` flags, `mm` adds `--mmproj mmproj-F16.gguf`, `nomm` omits it; extra `KEY=VALUE` are env, `--flag` are appended to the server command; prints `timings` |
| `hold.cpp` | the 15-line VRAM holder used for the ballast A/B (`hipMalloc` + `hipMemset` + sleep); `wip/bench-56gb/gpu-ballast` is the maintained tool with `--leave-free` and eviction re-touch |
| `HANDOVER.md` | the cold-session prompt for this campaign |

## 7. Code pointers

| where | what |
|---|---|
| `ggml/src/ggml-cuda/moe-expert-cache.cu` | `moe_cache_remap_dev` / `devremap_prep_locked` / `devremap_ok_locked` (~13 800–14 170): the sync-free device remap and its one-call-late host policy; `access_locked` (~5 745): admission (`admit=touch`) and the fill / cold decision; `moe_cache_get_cold` (~14 172): the cold base (`p->base_dev`, pool cold id = `slots + pool_slot`); `fill_slot_from_host` (~5 694); `moe_cache_floor_active` / `g_floor_active` (~7 415 / 8 317); `moe_cache_preflight` (~8 490, the load-time `cudaMemGetInfo`) |
| `ggml/src/ggml-cuda/mmvq-moe.cu` | ~115–124: the in-kernel `cold` branch (`cold_base`, `n_res_cold`); ~413–510: `moe_cache_get_cold` wiring |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_cuda_pool_floor_refuses()` ~1141 (`GGML_CUDA_POOL_MIN_FREE_MIB`, 512 MiB while `moe_cache_floor_active()`); `ggml_cuda_pool_leg::alloc` ~1 335; `ggml_cuda_device_malloc` ~511; `ggml_cuda_min_free_refuses` ~331 |
| `ggml/src/ggml-cuda/ggml-cuda-slab.cu` | slab init/extend sizing reads `cudaMemGetInfo` (load time only) |
| `ENVIRONMENT.md` / `DIAGNOSTIC.md` | §1.2: `GGML_MOE_DEVREMAP`, `MOE_HOST_POOL_COLD`, `MOE_HOST_POOL_ALLOC`, `GGML_CUDA_POOL_MIN_FREE_MIB`, `GGML_MOE_DEVREMAP_BATCH` |

---

## 8. Session 2026-12-18 (r554 tree) — what changed in the model of the defect

The r554 tree was rebuilt cleanly (`release.json.base` `c4b6890f8` + `scripts/apply-all.sh`, applied
tree `70a759df`, `~/llama.cpp/build-rocm`).  Raw run output is in `r554-matrix-raw.txt`.

### 8.1 Re-measured distribution (N=6 per arm, fresh process, `MOE_EXPERT_HEATMAP=load`)

| arm | t/s per run | conclusion |
|---|---|---|
| `nomm` | 47.56, 47.65, 47.65, 47.77, 47.87, 47.56 | mode A 6/6 |
| `mm` | 85.04, 85.26, 85.06, **47.62**, 84.98, 85.31 | mode C 5/6, one mode A |
| `mm --no-mmproj-offload` | 47.61-47.90 | mode A 6/6 |
| `nomm GGML_MOE_DEVREMAP=0` | 68.35-68.52 | mode B 6/6 |
| `nomm MOE_HOST_POOL_COLD=0` | 67.81-68.01 | mode B 6/6 |
| `nomm` + holder 600 MiB | 85.15-85.31 | mode C 6/6 |
| `nomm` + holder 860 MiB | 85.00-85.30 | mode C 6/6 |

### 8.2 The simple free-VRAM trigger is ruled out

* **`ggml_cuda_pool_floor_refuses` never fires.**  With the scratch census, its one `>= 1 MiB`
  call per request is `size=1.07 MiB`, `floor=512 MiB`, threshold `513.1 MiB`, and the observed
  free VRAM is **1326 MiB (nomm) / 546 MiB (mm) / 538 MiB (holder 860)** -> `refuse=0` in every
  mode.  `GGML_CUDA_POOL_MIN_FREE_MIB=2000` on nomm is still mode A; `=0` on mm is still fast.
* **`optional_alloc_within_free_cap` does not decide the mode.**  It allows 16 MiB against both
  free levels (50% cap); `GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT=1` on nomm does not flip it, and
  `=100` on mm does not flip it.
* **No per-token free-VRAM read exists.**  `hipalloc-trace.so` (extended with
  `HIPALLOC_TRACE_INFO=1`, which logs every `hipMemGetInfo` caller) sees 19-25 calls per run,
  all at load/prefill/teardown except the one optional-cap and one pool-floor check at the first
  request.  None during decode.
* **Raw host-alias access and copy throughput do not change with 860 MiB of internal ballast.**
  `alias_read.cpp` reads a pinned mapped host buffer (THP + `hipHostRegister`, the pool's shape):
  `55.7 GB/s` sequential / `1.8 GB/s` mixed, VRAM control `388 GB/s`; 2 MiB `cudaMemcpyAsync`
  D2D from the alias `50.1 GB/s`, H2D `50.0 GB/s`; identical with 0, 860 MiB and after free.
* **Clocks do not differ** (busy-window `sclk` median 3412 vs 3360 MHz, max 3531 vs 3433 MHz;
  `mclk` 1258 MHz both); **host THP does not differ** (`AnonHugePages` ~32.42 GiB both).
* **DR/COLD host policy counters are identical to the digit** (slow nomm vs fast mm): `prep=36822`,
  `notready=384/382`, `max_streak=71`, `policy_runs=35732/35734`, `policy_experts=290904/290960`,
  `policy_colds=2497/2498`, `map_uploads~3223`, `prep_ms=40.5/40.8`, `remap_calls=72594`,
  `remap_ms=60.0/60.8`.  The full per-table census has 120 identical tables (256 experts,
  `expert_bytes=1 114 112`, `slots=208` except layer 0 at 187 and layer 7 re-armed at 15); all
  admission-rejected colds in 100 tokens were layer 7 (901) plus layer 0 (1).

### 8.3 The difference is **CUDA graph replay**, and it is not the MoE kernel

* **Device-side counters in `mul_mat_vec_q_moe` (the MoE kernel) are identical.**  Using both
  `clock64()` and `wall_clock64()` per block, over 100 decode tokens: slow nomm `cold_blk=2214144
  cold_cyc=266e9 cold_wall=8.70e9 hot_blk=33304320 hot_cyc=1377e9 hot_wall=38.69e9`; fast mm
  `cold_blk=2216192 cold_cyc=260e9 cold_wall=8.85e9 hot_blk=33302272 hot_cyc=1353e9
  hot_wall=38.58e9`.  So the MoE kernel itself is the same wall cost in both modes (and per-table
  cold blocks exist in every layer, including layers 2/38/39).
* **Copy events are ~the same.**  Event pairs around `copy_slot_from_src` over 100 tokens:
  slow `d2d=3375 copies, 136.1 ms`; fast `d2d=3382 copies, 99.9 ms` — a 0.36 ms/token delta,
  not the 9 ms/token gap.
* **Events around `ggml_cuda_graph_evaluate_and_capture` show the 9 ms/token.**  Over 100 tokens,
  4263 graph evaluations: slow `total=2587.5 ms, med=0.440 ms`; fast `total=1801.9 ms,
  med=0.247 ms`.  Split by whether the call was a **direct** evaluation or a **replay**:
  direct slow `570 ms/441`, fast `564 ms/441` (identical); **replay slow `1777 ms/3901`, fast
  `1046 ms/3901` (1.70x)**.  Host time around the graph call is the same (`~5 us/call` replay).
  The extra time is therefore inside GPU graph replay, not host dispatch and not the direct path.
* **`GGML_CUDA_OP_TIMING=1` disables graphs and erases the gap** (both 32.2 / 32.35 t/s, and
  per-op GPU event sums are identical for every op: `MUL_MAT 466.8/462.6 ms`, `MUL_MAT_ID
  105.1/104.3`, `FLASH_ATTN_EXT 60.4/61.1`, `FUSED RMS_NORM 26.3/26.1`, ...).  A CPU poll/background
  process also pushes `--mmproj` from mode C into mode A, and one run switched mid-request
  (`r_h1b`: first 256 tokens ~84.9 t/s, last 44 tokens slower, overall 79.2 t/s).  The mode is
  therefore not a pure static property of the process.
* **Per-layer replay anomaly:** every layer graph except `ffn_moe_gate-2`, `-38`, `-39` replays
  ~1.7-2.0x slower in mode A (e.g. layer 6 slow med `0.508 ms` vs fast `0.257 ms`; layer 2
  `0.260` vs `0.257`; layer 39 `0.970` vs `0.969`).  A layer graph starts at MoE layer N and runs
  through attention/dense of layer N+1 (layer 39 is MoE39+norm+output); layers 2/38/39 have the
  same op sequence and the same 30/32/10 CUDA kernel nodes as their affected peers, and all layers
  have cold blocks, so this is not explained by node count or cold count.  This is the sharpest
  remaining clue.
* **Not a captured event-node artefact, and no memset nodes:** `hipGraphGetNodes` on captured
  layer graphs shows 22/30/32/10 kernel nodes, 0 memset/event/wait nodes (one memcpy on layer 0).
  The attempt to place host `hipEventRecord` nodes inside capture for per-node replay timing gave
  `hipErrorInvalidResourceHandle` on elapsed query and is abandoned in `scratch-instrumentation.patch`.
* **Hints that survived:** `MOE_HOST_POOL_H2D=1` (forcing H2D copy kind instead of D2D from the
  pool alias) makes **both** arms slow (~47.8 t/s), i.e. fast mode requires the default D2D fill
  kind.  The holder arm is not automatically stable at all sizes: 600/860 MiB were 12/12 fast, but
  1/10/25/50/100 MiB holders were bimodal in repeated runs (e.g. 100 MiB: 85.38, 85.26, 48.46,
  78.03; 1 MiB no-memset: 52.94 then 85.27/79.20), consistent with a stochastic graph/capture
  state rather than a clean free-VRAM threshold.  `HOLD_FREE=1` (free after alloc+memset) still
  gave fast, while `hipInit` only or alloc+free with no memset gave slow.

### 8.4 What is left to answer

1. **Which GPU node or inter-node gap inside a replayed layer graph pays the 0.19-0.25 ms?**  The
   MoE kernel, copy engine, remap kernel and direct op times are all accounted for; remaining
   suspects are another kernel in the layer graph (attention/dense/HC/indexer/memset kernels) or
   a per-node replay gap.  Instrument the other kernel families' block cycles/wall the same way,
   or find a supported way to time nodes inside a HIP graph (event-record nodes failed as above;
   check ROCp/ROCt or a minimal HIP graph reproduction).
2. **Why are layer graphs 2, 38, 39 immune?**  Since the op sequence, node count and cold-block
   presence are the same as affected layers (and coldtbl shows nonzero cold blocks for layer 2),
   test whether the slow node is in MoE-N or in the N+1 attention/dense half of the split (e.g.,
   force one layer's op path or swap a layer-2 graph build), and inspect the captured CUDA graph
   kernel names per layer.
3. **What makes the state stochastic / what flips it mid-request?**  Test a minimal HIP graph
   benchmark (a host-alias-reading kernel followed by several dense kernels, replayed thousands
   of times) with 0 / 1 / 100 / 860 MiB holders, and check whether graph executable/memory
   placement or a stream/graph state differs between a fast and a slow capture.  Stream per-token
   arrival times to locate the exact switch token in a mixed run.
4. **Fix direction (still open, no block proposed):** once the slow node is named, decide between
   fixing the replay/capture state (e.g. choose a graph layout/placement that does not hit the
   slow path), removing the mode-A cliff via the DR policy, or falling back to mode B as the
   documented floor.  Any delivery code change is a block amendment and needs the maintainer's
   approval first.

### 8.5 Files from this session

| file | what |
|---|---|
| `r554-matrix-raw.txt` | raw console output of every r554 arm/holder run from this session |
| `alias_read.cpp` | pinned-host-alias read and copy throughput probe (0 vs internal ballast; binary build line in the file) |
| `scratch-instrumentation.patch` | `git diff` against the r554 tree of the temporary instrumentation (DR counters, floor census, copy events, graph replay/signature timing, mmvq cycle/wall/coldtbl counters, failed per-node event attempt).  **Not applied to `~/llama.cpp`** (the checkout was restored and rebuilt clean after the session). |
| `arm.py` / `hold.cpp` | extended: holder lifecycle, `HOLDER_MIB`/`HOLDER_WAIT_S`/`PRE_REQUEST_SLEEP_S`, `VERBOSITY`, CPU/thread/time, sysfs VRAM, AnonHugePages, optional `SAMPLE_CLOCKS`; holder `HOLD_NOMEMSET`/`HOLD_FREE`/`HOLD_DELAY_S` |
| `wip/vram-headroom-audit/hipalloc-trace.c` | added optional `HIPALLOC_TRACE_INFO=1` hook that logs `I` lines for every `hipMemGetInfo` caller |

---

## 9. Session 2026-12-18 (continued) — the replay penalty is a per-node stall, it needs DR+COLD, and the fast state is a ~4 s runtime window

### 9.1 Named what the ~9 ms/token is — and is not

* **It is not a kernel's arithmetic.**  `rocprofv3 --kernel-trace` on a clean decode token shows the mode-A
  graph penalty as a **fixed ~20 µs per affected graph node**, split by the profiler as ~+10 µs on the
  kernel's recorded duration plus ~+10 µs on the following inter-node gap (a few nodes show ~+11 µs duration
  only, a few ~+6/+11; cumulative start/end offsets confirm the stall is at the node boundary, not inside
  its work).  The MoE kernel's own `clock64`/`wall_clock64` block counters were already identical, and the
  arithmetic durations do not scale with kernel size: a 1.2 µs quantize stays 1.2 µs, a 5 µs hc_mix_down
  becomes 14 µs, a 25 µs MoE kernel 36 µs, a 68 µs MoE kernel 78 µs.
* **It is node-specific, not kernel-specific.**  In layer graph 6 the slow node list is identical in two
  independent slow processes (`S.SS..S.S..SS.S..S.S..S.S.S..S...` at kernel positions 0..32, and the same
  for layer 20); the same kernel template and grid can be slow at one graph node and fast at the next
  (layer 6: `mul_mat_vec_q_ksplit` grid 16416x8 node 13 slow, node 15 fast; their captured parameter blocks
  differ only in the weight pointer).  Inserting the temporary stamp kernels at capture time moved which
  nodes pay the stall, i.e. it tracks graph node layout/slot, not a kernel family.
* **Graph-event census immunity is 2/38/39**; in the kernel-trace clean token graphs 2, 3, 38 and 39 show
  no slow node, while the graph-event census still reports graph 3 slow in slow runs — layer 3's immunity
  is unresolved and is probably an event-attribution difference, not a second mechanism.

### 9.2 The penalty needs the DR+COLD path active

Comparing `--kernel-trace` tokens for the four configurations (`A` default, `B` `GGML_MOE_DEVREMAP=0`,
`B` `MOE_HOST_POOL_COLD=0`, `C` `--mmproj`):

| arm | graph kernel medians | `copyBuffer`/token | token span |
|---|---|---|---|
| A: default (`nomm`) | slow (+~10-20 µs/node as above) | 44 | 26.8 ms |
| B: `GGML_MOE_DEVREMAP=0` | **all fast** (same as C) | **161** | 19.8 ms |
| B: `MOE_HOST_POOL_COLD=0` | **all fast** (same as C) | **161** | 19.9 ms |
| C: `--mmproj` | **all fast** | 45 | 17.2 ms |

So **the mode-A cliff is inside replayed graphs and is absent whenever the DR+COLD in-place path is off**;
mode B's ~68 t/s floor is *not* slow graph replay — it is ~116 extra host-side `copyBuffer` fills per token
(the eager fill path) on top of fast graphs.  In this build `MOE_HOST_POOL_COLD=0` also stands the device
remap down completely (`remap_k blk=0`); `GGML_MOE_DEVREMAP=0` already has `remap_k blk=0` and leaves only
~9 k cold blocks vs 1.39 M in mode A.  A scratch A/B forcing the DR lag path off its mapped host-flag fence
onto the existing event path (`use_flag=false` in `moe_cache_remap_dev`) did not recover mode C
(43.4 t/s), so `__threadfence_system`/the host-mapped lag flag is not the trigger.

### 9.3 What the mode switch actually is

* **Runtime state, not capture state.**  Forcing all graphs to recapture inside a fast window (`ISSUE556_BUMP_FILE`
  bumps `g_cuda_graph_mem_gen`) leaves them fast for that request, but after the window expires (5 s) the
  same process is slow again (`47.9 t/s`); recapturing in a slow window stays slow.  Graph executables are
  one ~136-143 KB VRAM allocation each at `hipGraphInstantiate` (the same size/address pattern in nomm and
  mm, and layer 2's 138 752-byte graph is immune alongside layer 6's identical-size graph), so placement of
  graph exec memory is not the switch.
* **Any process calling `hipInit` after the server has started arms fast for ~4 s wall time, even if it only
  calls `hipInit` and exits** (`hip_trig init`, 48 KB VRAM, no queue, no kernel).  The window is re-armable;
  it decays with wall time even while requests continue (fast requests every 0.65 s switched back to slow at
  ~3.8 s in one run; two CPU busy loops can flip fast back to slow); a trigger before the server starts does
  nothing (the ~11 s model load outlives the window).  `true`, `sleep`, opening `/dev/kfd` or `/dev/dri/*`,
  and a plain `open`/`close` do not arm it; `strace` of `hipInit` shows KFD `ACQUIRE_VM` / map / event +
  `DRM_IOCTL_AMDGPU_INFO` bootstrapping, no queue creation.  The mechanism of the ~4 s decay is not
  identified.
* **Ruled out as the switch:** clocks during busy decode (sclk ~3.42 vs 3.50 GHz, mclk 1258 MHz both,
  fclk/socclk modes slightly different but not proportional to the 2x kernel-duration change), CPU
  frequency (max ~5.25 GHz both), runtime-PM status (`active` throughout), free VRAM alone (an in-process
  600 MiB `hipMalloc` at first graph compute does **not** flip; a holder started before the server does
  not flip; a holder started after server health does), and host-alias read/copy throughput
  (`alias_read` before/after a 6 s sleep: 26.7 GB/s host-seq both).

### 9.4 Minimal HIP graph repro (negative)

`hipgraph_repro.cpp` (new, this directory) captures a 30-node graph of dense kernels plus host-alias-reading
kernels and replays it thousands of times under 0/1/100/600/860 MiB internal ballast and after a 6 s sleep
before warmup.  `hipGraphLaunch` of the 30-node graph returns in **2.7 µs host wall** (one hardware/batched
capture, not a host node loop; the apparent CPU-per-node scaling in a tight unsynced loop is the runtime
busy-waiting on a full queue while a second HSA thread spins).  Its replay is flat (~0.758 ms/graph) in every
arm — no ballast effect, no sleep effect, no slow/fast mode.  The missing ingredient is llama-specific (the
~31 GiB model/slab footprint and/or the DR+COLD host-pool path); the minimal repro does not reproduce the
stall.

### 9.4.1 Long-request correction: `--mmproj` fast is transient; a live companion HIP context makes mode C persistent

The 30-token arms above hid a critical distinction.  On a **600-token** greedy request (`MOE_EXPERT_HEATMAP=load`,
same prompt/config):

| arm | t/s | ms/tok |
|---|---|---|
| `nomm` (mode A) | 48.47 | 20.63 |
| `mm` (mode C, same process) | **53.03** | 18.86 |
| `nomm` + external `HOLD600` alive after health | **86.25** | 11.59 |
| `nomm` + external `HOLD1` alive after health (1 MiB alloc, context ~210 MiB) | **86.14** | 11.61 |
| `nomm` + `HOLD50` alive after health | **86.18** | 11.60 |
| `nomm` + `HOLD600 FREE=1` alive after health | **86.20** | 11.60 |

So **`--mmproj` is not a persistent fast state on a long request** — it runs fast for the first ~2-3 s of decode
and then decays to mode A, averaging 53 t/s; the earlier 85 t/s r554 arms were 30-300 token runs that finished
inside the fast window.  An **external HIP process that stays alive** after the server's context is initialized
keeps the server in mode C for the full 600 tokens (~7 s) at ~86 t/s (cpu 12.8 s, no mmproj).  Creation timing is
load-bearing: starting the companion 0.1 s after the server process (before the server's HIP context exists) gives
**48.65 t/s**; starting it at 2 s or 6 s into server load gives **86.98 / 82.64 t/s**; creating it after health and
killing it before the request gives **55.27 t/s** (only the ~4 s transient survives).  `hold 1`'s HIP context itself
accounts for ~210 MiB VRAM and `FREE=1` in `hold.cpp` also leaves that runtime/allocator footprint alive, so whether
the keeper is the live secondary KFD context/VM or its ~210 MiB runtime allocation is not yet separated; an
in-process 600 MiB ballast in the server did **not** flip it, so a second context/VMID is the likely carrier.
This is the first repeatable route to ~86 t/s without `--mmproj` (a companion HIP process), but it is a workaround
for an unnamed ROCm/driver state and needs maintainer approval before any helper-process delivery code.

### 9.5 Fix options (no block proposed; maintainer decision required)

1. **Remove the mode-A cliff, fall back to deterministic mode B (~68 t/s):** disable the in-place COLD/DR
   path by default for this shape (or gate it to configurations where it is measured fast).  This is a
   behavioural loss of the mode-C gain without understanding the GPU state; not yet proposed as a block.
2. **Kill the in-graph host reads while keeping the remap:** make the graph's MoE read from the arena/fill
   instead of the pinned host pool when the graph is being replayed (mode B's graph kernels are fast, but
   its fills cost ~116 extra copies/token; the target is to keep the DR sync-free routing while moving the
   cold data by a faster/batched fill or prefetch, or to make the cold path not trigger the per-node
   stall).  The exact side effect of the DR+COLD path that causes the graph-node stall is still unnamed;
   this option needs that mechanism (likely a ROCm/driver or GPU-MMU/host-memory-path question, not a
   delivery kernel bug).
3. **Make mode C deterministic / automatic:** two routes now exist.  (a) **Companion live HIP context**:
   a tiny helper process started after the server's HIP context exists keeps the server at ~86 t/s for a
   600-token request (§9.4.1); this is the only measured route to the mmproj speed without `--mmproj`, but it
   is a workaround (extra process, ~210 MiB context VRAM, Linux/HIP-only guard, lifecycle, full gates/text
   neutrality owed) and needs the maintainer's approval before being added as block code or a default.
   (b) **Root-cause path**: identify what the second KFD process/context changes (VMID/MES queue scheduling /
   GPU TLB state) and reproduce it with a supported HIP setting or in-process API; a `hipInit`-only process
   does not keep fast past ~6 s, while a process that created a full HIP context does.  An automatic
   detector could then start the companion (or choose mode B) only when the fast state is absent.

### 9.6 Files added / changed this session

| file | what |
|---|---|
| `hipgraph_repro.cpp` | minimal 30-node HIP graph replay repro (dense + host-alias kernels; ballast, pre-replay sleep, host-wall launch timing) |
| `hip_trig.cpp` | tiny `hipInit`/getdev/setdev/stream/malloc trigger used to prove the ~4 s fast window |
| `scratch-instrumentation.patch` | extended r554 scratch diff: GPU `wall_clock64` stamp kernels captured at graph node boundaries (`ISSUE556_STAMP`, `ISSUE556_DUMP_GRAPH`), per-node pointer memory-type census (`ISSUE556_PARAMS`), instantiate timing/log (`ISSUE556_INST_LOG`), graph upload test (`ISSUE556_GRAPH_UPLOAD`), mem_gen bump via file (`ISSUE556_BUMP_FILE`), in-process ballast (`ISSUE556_ALLOC_MIB`), plus the retained DR/floor/copy graph/mmvq instrumentation.  `~/llama.cpp` restored and rebuilt clean at r554 after these experiments. |
| `alias_read.cpp` | extended with optional `SLEEP_AFTER_S` re-report (host-alias throughput unchanged after 6 s) |

---

## 10. Session 2026-12-18 (continued #2) — the arming action is the KFD/MES debug-context op; an in-process KFD poll gives deterministic mode C

### 10.1 What arms mode C (and what does not)

All arms below are against a warm slow server (`nomm`, khugepaged paused unless noted), with the
kernel-side trace of `kfd_dbg_set_mes_debug_mode` / `amdgpu_mes_set_shader_debugger` / `amdgpu_gart_invalidate_tlb` / `add_queue_mes`:

| action (second process unless noted) | trace | warm/req t/s | arms? |
|---|---|---|---|
| `ACQUIRE_VM` only (`rawk acquire`) | none | 47.70 | no |
| `keeper stream` with `RUNTIME_ENABLE` suppressed (`LD_PRELOAD=/tmp/no_rt.so`): 2 KFD queues, 3x `alloc_kernel_mem`, 5x `gart_invalidate_tlb`, MES `ADD_QUEUE` | akm/gart/addq, no kdbg/msd | 47.49 | no |
| `keeper stream` with `RUNTIME_ENABLE` (control) | + kdbg/akm/gart/msd | 81.83 | **yes** |
| `rawk runtime 0` / `runtime1` / `acq_runtime0` / `acq_runtime1` | kdbg -> akm -> gart -> msd(addr=fresh BO, cntl=8, flags=0, trap=1) | 81.5-81.9 | **yes** |
| in-process `RUNTIME_ENABLE` on the server's primary pdd (existing `proc_ctx`, addr=2961408) | kdbg -> msd (same args, no akm/gart) | 47.88 | no |
| in-process `hipStreamCreate` after arming | akm/gart -> addq | 81.55 (stays fast) | (a queue add does not undo it) |
| in-process `CREATE_PROCESS` only (`kfdsec_create`), no `RUNTIME_ENABLE` | none | 47.85 | no |
| in-process `open(/dev/kfd)` + `AMDKFD_IOC_CREATE_PROCESS` + `AMDKFD_IOC_RUNTIME_ENABLE` (mask 0 or 1) | kdbg -> akm -> gart -> msd(addr=fresh secondary BO) | **81.5-81.6** | **yes** |
| same secondary, `RUNTIME_ENABLE` repeated on the now-existing `proc_ctx` (`kfdsec_again`) after decay | kdbg -> msd (no akm/gart) | 47.82 | no |
| a **new** secondary after decay (second `kfdsec`) | fresh BO again | 80.96 (47.68 -> fast) | **yes** |
| `CREATE_PROCESS` + `ACQUIRE_VM` + `RUNTIME_ENABLE` | fresh BO | 81.47 | **yes** |
| `kfdsec_close` (arm then `close(fd)`) | fresh BO | 81.75, 81.39 after 6 s idle | **yes** (no live context needed) |

So the arming action is the **first MES `SET_SHADER_DEBUGGER` for a fresh KFD process context** (a fresh
`pdd->proc_ctx_bo`): `kfd_dbg_set_mes_debug_mode` allocates the 4 KiB GTT proc-ctx BO and calls
`amdgpu_mes_set_shader_debugger(adev, addr, cntl=8, watch=0, flags=0, trap_en=1, xcc=0)`, which returns 0.
Nothing else tested arms: not the GART/HDP/VMID-0 TLB flush of the BO alloc (the no-`RUNTIME_ENABLE` keeper
does five of them), not `ADD_QUEUE`, not a second `SET_SHADER_DEBUGGER` on an existing proc ctx.
The kernel source comment in `runtime_enable()` explains the first-call semantics: "the first call to
SET_SHADER_DEBUGGER clears any stale process context data saved in MES".  `kfd_dbg_is_per_vmid_supported` is
gfx11+, so the iGPU (gfx1036) is not involved.  On gfx12 `kfd_dbg_has_cwsr_workaround` is false, so
`sq_trap_en = true` for every call; the gfx11/gfx12 `SPI_GDBG_PER_VMID_CNTL` value is the constant 8
(`TRAP_EN=1`, `EXCP_EN=0`, `EXCP_REPLACE=0`) and the MES `trap_en` field is 1 in both the arming and the
non-arming calls — the per-VMID register contents are identical, so the state the arming creates is MES-side.

Two kernel-side observations (not delivered, reported): this 7.3.8 tree carries the new MES RS64 proc-ctx-array
code (`use_rs64mem`, `amdgpu_mes_alloc_proc_ctx_index`), and `kfd_dbg_set_mes_debug_mode` allocates
`proc_ctx_bo` **without** allocating `proc_ctx_array_index` (zeroed to 0), while `pqm_create_queue` only
allocates the index when `proc_ctx_cpu_ptr` was NULL — so every debug-first process aliases slot 0.  And the
`amdgpu_mes_set_shader_debugger` packet carries only the GPU address (no array index), so MES must resolve the
addressed BO itself; the firmware's handling of an address it has no ADD_QUEUE for is what arms.

### 10.2 The decay, the ~0.6-0.8 s startup transient, and the mmproj question

* **Decay = khugepaged SVM invalidation -> KFD queue evict/restore.**  The fast state is lost at a
  `kfd_process_evict_queues` / `kfd_process_restore_queues` cycle (trace: `evq` then `rsq` + 5x `add_queue_mes`,
  no `kdbg`/`msd`).  With `khugepaged/scan_sleep_millisecs=600000` it persists: 6 s idle kept 81.39 t/s, and
  an 8 s idle with SCLK sampled at 0 MHz for 7.3 s (GFXOFF power-gate) still read 81.26 t/s afterwards — so
  **GFXOFF does not lose the state** (also rules out "GPU idle wipes it").
* **The startup transient (~0.6-0.8 s):** an arm before roughly server-progress RSS ~0.5-0.6 GiB (t ~0.5-0.6 s)
  is undone and the warm request is slow; an arm at RSS >= ~0.84 GiB (t >= 0.8, 1.0, 1.5, 2.0, 5.0, 9.5 s)
  sticks and the warm request is fast.  It tracks *startup progress*, not wall time: the boundary moved
  between runs and moved with tracing enabled.  At the boundary the server has just logged
  `heat_map_load_locked` (0.687 s) and starts the 120 host-pool mmaps/memsets (the 32.6 GiB fill, CPU only;
  no KFD ioctl between 0.3 s and 4.4 s, no amdgpu trace event between 0.6 s and 3.0 s, no SMU burst; the only
  register traffic is kernel-idle/btop polling, and llama-server's userspace HDP flushes via MMIO remap stop
  at 0.318 s).  What the transient *is* remains unnamed; it is not GFXOFF, not an eviction, not an HDP flush,
  not a kprobe-visible call.
* **`--mmproj`:** GPU `--mmproj` is fast 4/5 in this session with a clean 246-entry trace showing **no**
  `kdbg`/`msd` after the 0.077 s startup call, and it is slow 1/5 (the known bimodality).  `--mmproj
  --no-mmproj-offload` (same 857.6 MiB file load, CPU projector) is slow 47.83, so the file-load/startup
  **delay alone is not the fix**.  `--mmproj` GPU + our arm at T=0.5 is slow 2/2, while T=0.8/2.0 are fast —
  the transient exists with mmproj too.  Its GPU path differs at ~8.89-9.03 s (vision warmup `get_dummy_batch`
  1472x1472, `moe_cache_evict_slab_range` evicts 222 MiB, 512 MiB + 1280 MiB compute buffers from the slab work
  region, table re-arm) — that is after the transient, and no `SET_SHADER_DEBUGGER` fires there.  Why mmproj
  often leaves fast (and why 1/5 stays slow) is the remaining open question; it is **bimodal**, not
  deterministic.
* **Interrupts:** `amdgpu_iv` histogram slow vs fast identical: `(client 10, src 50)` 1789 vs 1803 on vmid 8,
  `(10, 49)` 83 both — no trap/debug interrupts.
* **Register read blocked:** EFI Secure Boot lockdown blocks `resource5` mmap (`/dev/mem`/`amdgpu_iomem`
  restricted; amdgpu HW debugfs nodes disabled), so `SPI_GDBG_PER_VMID_CNTL` could not be read.  `gpu_reg.c`
  is the BAR5 reader for an unlocked box (`(0x1260 + 0x1f72)*4 = 0xc748` byte offset).

### 10.3 In-process workaround (validated; a delivery change needs the maintainer's approval)

A background poll in the server process, every 0.5 s:
`open("/dev/kfd")` -> `AMDKFD_IOC_CREATE_PROCESS` -> `AMDKFD_IOC_RUNTIME_ENABLE(mode_mask=0)` -> `close()`.
Harness: `preload_act.so` with `I556_EARLY=watchdog I556_DELAY_MS=0 I556_PERIOD_MS=500` (thread started in the
loader constructor; also works with a 2000 ms initial delay).  Measured, **default khugepaged**
(`scan_sleep_millisecs=10000`, no `--mmproj`, no external process):
* warm 300 tokens: 85.13 / 85.18 / 85.24 / 85.25 / 85.32 t/s;
* 600 tokens: **85.40 / 85.58 / 86.57 t/s** (11.5-11.7 ms/tok; 3 fresh runs);
* GTT usage unchanged across 40+ cycles (12 472 320 B before and after) — no leak; a cycle is ~1 ms;
* greedy text identical slow vs armed (`HASH_TEXT=1`, 300 + 150 tokens): warm sha256 prefix
  `6995c0ac22918f50`, req `6d8e92f7eb613b1a` (slow 47.85/48.49 vs armed 85.24/86.29 t/s);
* `--spec-type draft-mtp --spec-draft-mtp-vocab 65535` armed: warm 121.43, 600 tokens 126.08 t/s
  (an unarmed spec-mtp control is inconsistent — 78.85 / 121.63 — so use the no-spec arms as the oracle);
* no explicit wait is needed: polls before the transient are simply undone, and the first poll after it
  sticks; the 0.5 s poll then repairs each khugepaged evict/restore within 0.5 s.
* The transient secondary `kfd_process` shares the server's `mm`, but `find_process_by_mm()` filters
  `context_id == PRIMARY`, so primary lookups are not shadowed.

Delivery shape proposed to the maintainer (no patch edited): a guarded background re-arm thread in the
ggml-cuda/HIP backend, started only when the MoE host pool is active (Linux + `GGML_USE_HIP`), with an
opt-out env kill-switch (default-on per the default-on policy); on kernels without
`AMDKFD_IOC_CREATE_PROCESS` (ENOTTY) it is a no-op.  Optional companion: 2 MiB-align the host-pool mmaps
(handover §2.3) to stop the khugepaged invalidations at the source.  Caveat: this leans on a MES firmware
side effect, not a documented API — the real long-term fix is kernel-side.

**Maintainer decision (2026-12-18):** both changes above — the guarded background re-arm thread in the
ggml-cuda/HIP backend and the 2 MiB host-pool mmap allocation/alignment — are **approved for
implementation as a block amendment** (scope: these two changes; a new block or a renumbering is not
approved and a `TODO.md` item still needs to be asked for first; the block owning each hunk is confirmed
against `patches/README.md` and the change is cut per the normal re-cut flow).

### 10.4 Files added / changed this session

| file | what |
|---|---|
| `rawk_kfd.c` | extended: `mmio` (MMIO_REMAP alloc), `gtt` (GTT alloc+map), `runtime1` (mode_mask=1), `acq_runtime0/1` |
| `preload_act.cpp` | added actions: `kfdsec` (open+CREATE_PROCESS+RUNTIME_ENABLE), `kfdsec_create`, `kfdsec_acq`, `kfdsec_close`, `kfdsec_again`, `kfdrt2`, `watchdog` (in-process 0.5 s poll); `I556_EARLY` constructor action; `I556_IOLOG` KFD ioctl log; RSS logging; `I556_ACT2` for SIGUSR2 |
| `no_rt.c` | LD_PRELOAD that suppresses `AMDKFD_IOC_RUNTIME_ENABLE` in a helper process (proves the no-debug-op keeper does not arm) |
| `gpu_reg.c` | BAR5 register reader (blocked by lockdown here; offsets for an unlocked box in README §10.2) |
| `timeline.py` | added steps `trace on/off/clr/dump`, `iv on/off/clr/count`, `SIG_AT_S` scheduled signals (pre-health), `EXTRA_ARGS`, `HASH_TEXT`; kprobe dump includes addq/remq |
| `kfd_ioctl_log.c` | (earlier) used to confirm `hipInit` issues `RUNTIME_ENABLE(mask=1)` + GTT allocs |

### 10.5 AMD upstream references (the reports that unlocked this)

* **[PATCH 16/29] drm/amdkfd: add runtime enable operation** (Jonathan Kim, amd-gfx) — the CP overhead
  motive for `AMDKFD_IOC_RUNTIME_ENABLE` ("CP performance overhead when enabling trap temporaries via
  SPI_GDBG_PER_VMID_CNTL.Trap_en ... unacceptable for microbench performance in normal mode") and the
  per-VMID debug-state inheritance hazards. <https://www.mail-archive.com/amd-gfx@lists.freedesktop.org/msg84728.html>
* **[PATCH] drm/amdkfd: fix and enable debugging for gfx11** (Jonathan Kim, amd-gfx) —
  `ADD_QUEUE.trap_en` -> `SET_SHADER_DEBUGGER.trap_en`, and MES cleaning up SPI debug registers when
  queues are unmapped. <https://www.mail-archive.com/amd-gfx@lists.freedesktop.org/msg92891.html>
* **drm/amdgpu: add RS64 local memory context array init/fini** (amd-gfx, 2026-07) — the new MES
  proc/gang context-array code (`use_rs64mem`, `amdgpu_mes_alloc_proc_ctx_index`,
  `process_context_array_index`) behind the "first `SET_SHADER_DEBUGGER` clears stale process context data
  saved in MES" behaviour. <https://lists.freedesktop.org/archives/amd-gfx/2026-July/148354.html>
* **drm/amdgpu: enable traps for kernel queue VMIDs on GFX9** (amd-gfx, 2026-11) — per-VMID trap
  enablement and the VMID-0 exclusion. <https://lists.freedesktop.org/archives/amd-gfx/2026-November/158440.html>
* **drm/amdgpu: Program trap TBA/TMA for kernel-managed VMIDs** (v4 6/7, amd-gfx, 2026-11) — TRAP_EN
  handling and trap workaround context. <https://lists.freedesktop.org/archives/amd-gfx/2026-November/156826.html>

---

## 11. Session 2026-12-18 (continued #3) — approved fix implemented and validated on r554 (block ownership corrected to `0012` at the r561 rebase, §12)

**What was implemented (validation branch on r554 tip `75439d071`).**  Only
`ggml/src/ggml-cuda/moe-expert-cache.cu`.  At r554 this was recorded as block `0008`; on r561 the context these
hunks edit first exists cleanly at the block `0012` rung, so the final amendment landed in block `0012` (§12):
1. `pool_mmap_thp_alloc` returns a VMA whose start is 2 MiB aligned and whose length is a whole 2 MiB
   multiple (`POOL_MMAP_ALIGN`; map an extra alignment unit then `munmap` the head/tail), and the caller
   registers/munmaps the rounded `alloc_bytes`; the placement/O_DIRECT congruence logic is unchanged.
2. The validated in-process 0.5 s KFD poll is a detached background thread in the same TU, started once a
   host pool is actually built: `open("/dev/kfd")` -> `AMDKFD_IOC_CREATE_PROCESS` ->
   `AMDKFD_IOC_RUNTIME_ENABLE(mode_mask=0)` -> `close()`.  It is guarded by
   `#if defined(__linux__) && defined(GGML_USE_HIP)`, a compile-time no-op where the ioctls are absent, a
   runtime no-op where they return ENOTTY/EINVAL/ENOSYS, and it stops silently where `/dev/kfd` is
   missing/unpermitted.  `MOE_HOST_POOL_KFD_REARM=0` is the opt-out kill-switch (default on; documented in
   `DIAGNOSTIC.md` §1.2.1 with the MES-firmware-side-effect caveat and the kernel-side durable fix).

The diff was saved as `issue-556-fix-0008.patch` on r554 and is now `issue-556-fix.patch`; it was re-applied
and amended into block `0012` on r561 (§12).

**Validated combination (validation tree `10d00fb2f454c253d626c56524ead9fe6705d706`, 1x R9700, ROCm 10.2,
default khugepaged `scan_sleep_millisecs=10000`, `MOE_EXPERT_HEATMAP=load`, whole-set `all` build rc 0).**
- 600-token `nomm` runs: **86.26 / 86.23 / 84.21 t/s** (three fresh processes); warm 300 tokens 85.13 t/s;
  `--spec-type draft-mtp` 600 tokens **123.10 t/s**.
- Greedy text (`HASH_TEXT=1`, no `--mmproj`) identical slow vs armed: warm `6995c0ac22918f50`, request
  `6d8e92f7eb613b1a`.  `MOE_HOST_POOL_KFD_REARM=0`: 47.83 / 48.49 t/s and no watchdog; armed: 85.13 /
  86.24 t/s.
- Alignment / decay: all 120 host-pool VMAs are 2 MiB-aligned in start and end, length 274.0 MiB, and fully
  huge (`AnonHugePages == Rss`); `evicted_ms` stayed 0 across a 14 s idle (past the 10.24 s khugepaged grid)
  plus a request; GTT read 34,619,392 B identically at health, after the idle (>= 28 re-arm cycles) and
  after the request (no leak).
- Gates on the validation tree: `gate-host-pool.sh` **60/60 PASS**; `gate-moe-residency-repro.sh`
  **PASS** (8/8 claim one text `86b796d314e3`, controls agree, evictions 9766, draft acceptance 0.68836);
  `gate-prefill-logits.sh` **PASS 0.000017 / 99.922 %**; `gate-moe-promise.sh` `seq` arm **PASS**
  (stale=2304), its `fault` arm **not runnable here** (needs >= 2 R9700s; one card is not an identity
  arena, `FAULT_DEVS=0` read broken=0); `check-windows-portability.sh` **OK**; `check-system-headers.py`
  **OK**; `check-shlib-symbols.sh` **16/16**; `check-gpu-faults.sh` **clean**.
- Deferred until the rebase/re-cut (release preparations paused while origin/main carries r555/r556):
  `validate-set.sh`, `check-rung-file-sets.py`, the `patches/README.md` block note, `release.json`.
  `~/llama.cpp` restored to clean r554 (`75439d071`, tree `70a759df`) and rebuilt; khugepaged 10000,
  tracefs untouched, no leftover processes.  README §10.2's two optional open questions were not pursued.

| file | what |
|---|---|
| `issue-556-fix.patch` | the validated `moe-expert-cache.cu` diff (KFD re-arm watchdog + 2 MiB pool VMAs), applied into block `0012` on r561 |


---

## 12. Session 2026-12-18 (continued #4) — rebased onto r561, amended into block `0012`, re-cut to `v20-c4b6890f8-r562`

**What happened.**  `main` was fast-forwarded to origin/main r561 (`984e6a4d`) and the uncommitted campaign records were replayed (the earlier campaign WORKLOG entries renumbered `261218.017`-`.022` because r561 owns `.006`-`.016`).  The validated diff was applied to the r561 applied chain and amended into **block `0012`** by fixup + `git rebase --autosquash c4b6890f8`: on r561 the host-pool allocation/placement context the hunks edit first exists cleanly at the block `0012` rung (not `0008`), and blocks `0013`-`0019`/`0300` replayed with no conflicts.  No block was added, renumbered or removed; `recut-chain.py` was not used.  `make-patches.sh` exported the set and `make-release.sh` derived `tip 91bc74788`, `tree 2e206a2fa60e1228d15a6e05f8439ade373e76cc`, `release.json` `v20-c4b6890f8-r562` (20 official + 1 temporary = 21 default, 0 optional).

**Validation on the r561+fix tree (gfx1201, ROCm 10.2, 1x R9700, default khugepaged 10000, `MOE_EXPERT_HEATMAP=load`).**
- 600-token `nomm`: **86.18 / 86.20 / 86.19 t/s** (three fresh processes, 11.60 ms/tok).
- Armed warm 300 / req 150: 83.73 / 80.37 t/s; `MOE_HOST_POOL_KFD_REARM=0`: 47.68 / 48.45 t/s.
- Greedy text identical slow vs armed: warm `6995c0ac22918f50`, req `6d8e92f7eb613b1a`.
- `--spec-type draft-mtp`, 600 tokens: **127.90 t/s**, hash `ab81eb194c3922c3`.
- All 120 host-pool VMAs 2 MiB aligned in start/end and length, fully huge; `evicted_ms` 0 across a 14 s idle (past the khugepaged grid) plus a request; GTT 34,619,392 B unchanged across health/idle/request.

**Gates.**  `validate-set.sh` **PASS** (strict 21/21 fresh tarball, tree match, closure 0, syntax 66, rung 0 unexplained / 1 new env, credit clean, Windows portability, system headers, macro-brace, tree hygiene); `check-rung-file-sets.py --old v20-c4b6890f8-r561` **OK** (0 unexplained / 0 moved / 1 new env); `gate-host-pool.sh` **60/60 PASS**; `gate-moe-residency-repro.sh` **PASS** (8/8 claim `86b796d314e3`, rows-host 4/4, controls agree); `gate-prefill-logits.sh` **PASS 0.000017 / 99.922 %**; `gate-moe-promise.sh --seq-only` **PASS** (`stale=2304`; its `fault` arm is hardware-blocked on this single-R9700 box — identity arena needs >= 2 R9700s); `check-shlib-symbols.sh` **16/16**; `check-gen-docs.sh` **OK**; `check-gpu-faults.sh` **clean**; whole-set `all` build rc 0.

**State.**  `patches/` and `release.json` carry the r562 amendment, committed and tagged `v20-c4b6890f8-r562`; release actions are recorded in `WORKLOG.md` 261218.024.  Records updated: `WORKLOG.md` 261218.023-.024, `INVARIANTS.md` r562, `patches/README.md` 261218.023, `DIAGNOSTIC.md` §1.2.1, `HANDOVER.md`, `wip/CAMPAIGNS.md`.
