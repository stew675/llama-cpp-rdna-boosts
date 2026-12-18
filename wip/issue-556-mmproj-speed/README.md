# wip/issue-556-mmproj-speed — the 3-mode decode-speed cliff (`--mmproj` vs no `--mmproj`, Qwen4-35B-A3B Q8_0)

**Status: OPEN — investigation in progress (opened 2026-12-18, on the r554 tree `6912d7df`).
Tracking issue: [#556](https://github.com/stew675/llama-cpp-rdna-boosts/issues/556).
Nothing here is in `patches/`, nothing is applied to the fork, no block is proposed, and there is no
`TODO.md` row (issue #556 is the handle).**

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
python3 wip/issue-556-mmproj-speed/arm.py a_nomm  nomm
python3 wip/issue-556-mmproj-speed/arm.py a_mm    mm
python3 wip/issue-556-mmproj-speed/arm.py b_nomm  nomm  GGML_MOE_DEVREMAP=0
python3 wip/issue-556-mmproj-speed/arm.py c_mm    mm    MOE_HOST_POOL_COLD=0
python3 wip/issue-556-mmproj-speed/arm.py c_cpu   mm    --no-mmproj-offload

# the VRAM holder (this directory; or the maintained wip/bench-56gb/gpu-ballast)
gcc -O2 -o /tmp/hold wip/issue-556-mmproj-speed/hold.cpp -I/opt/rocm/include -L/opt/rocm/lib -lamdhip64
# or: HIP_VISIBLE_DEVICES=0 wip/bench-56gb/gpu-ballast 0.375     (384 MiB)
HIP_VISIBLE_DEVICES=0 /tmp/hold 860 &   # start AFTER the server is healthy, before the request
python3 wip/issue-556-mmproj-speed/arm.py a_nomm_held nomm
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
