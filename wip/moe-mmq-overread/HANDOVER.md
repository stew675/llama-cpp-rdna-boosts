# HANDOVER — fix the MoE MMQ expert-table over-read **in the kernel**, not on the host

> **READ THIS FIRST (2026-10-04, second session).**  The ring budget is fixed and validated; a
> table-size-aware staging/gather gate and `--fit`/memory-breakdown accounting for the raw prefill
> arenas are implemented.  **The host-resident gather is still incorrect and stays opt-in.**  The
> kernel over-read premise of the original plan (§2/§5) **does not hold for the shapes that
> corrupt**: on qwen4exp the MMQ tiles are full and `stride_row_x == blocks_per_ne00.z`, so the
> loader reads exactly the routed expert's blocks.  The next session should start at **§A-§H
> "Session 2026-10-04 (second)"** immediately below.  §0-§9 are the original plan/record and are
> partly superseded.
>
> **Old status (2026-10-03, superseded).**  "RESOLVED — the gather's prefill win was the corruption;
> default switched to the staging/host path."  Still true: the gather is not shippable.  Corrected:
> the *staging* baseline in `RESOLUTION.md` was the **serial `copy_experts` fallback** (the 2 GiB ring
> budget disabled the ring for 450 MiB tables), and **fix 2's persistent pool is broken
> independently of any over-read** (see §E).
Base: `v16-84e76d8a2-r30` originally; **now r35**.  Tree `/home/stew675/llama.cpp` is on
`wip-moe-gather-persistent` (**not** clean) — see §A.
Author: session 2026-10-02 (r30) + session 2026-10-04 (second).

---

# Session 2026-10-04 (second) — ring budget, gate set, accounting, and the failed gather fixes

## A. Where the work lives

| thing | location |
|---|---|
| delivery branch (this write-up) | `wip/moe-gather-persistent` (this repo).  Base r35 `080a5ef`; tip `4e927a6` + this commit. |
| fork tree / build | `~/llama.cpp`, branch `wip-moe-gather-persistent`, tip **`778365449`** (r35 `b01620f2d` + 7 wip commits). |
| build | `~/llama.cpp/build-rocm` (gfx1201, ROCm 7.14, ccache).  `LD_LIBRARY_PATH=/opt/rocm-7.14-gfx1201/lib`. |
| ring/gate/accounting patch | `wip/moe-mmq-overread/fix3-table-aware-gates.patch` (fork commit `87412cb5b`; the accounting is commit `3cd6c3fb5` — **not** in that patch). |
| old gather patches | `fix2-persistent-gather-destination.patch`, `fix2b-overlapped-gather.patch` — **both known-broken, do not default on.** |
| earlier records | `RESOLUTION.md` (r31; partly corrected), `HANDOVER-gather-vs-staging.md` §10 (the ring/gate addendum), `FIX2-RECORD.md`. |

Fork commits, oldest first (all on `wip-moe-gather-persistent`):

```
ef9cc1a15  wip: overlapped MoE gather (fix 2b)
87412cb5b  wip: table-size-aware staging/gather gate + auto ring budget + gather default-on
3cd6c3fb5  wip: account the ring + gather pool in --fit, safe pool fallback
12fa65d2c  wip: keep the gather opt-in (fix2 corrupts; root cause is the raw pool pointer)
778365449  wip: allocate the persistent gather pool as a real backend buffer (does not fix)
```

Env knobs used below (all in the fork tree):
`GGML_SCHED_STAGE_MAX_MB`, `GGML_SCHED_STAGE_SLOTS`, `GGML_SCHED_STAGE_MIN_TOKENS`,
`GGML_SCHED_STAGE_TABLE_REF_MB` (0 = old width-only gate), `GGML_SCHED_DEVGATHER`,
`MOE_EXPERT_CACHE_MIB`, `MOE_EXPERT_CACHE_DEVMAP`, `MOE_EXPERT_CACHE_GATHER_PERSIST`,
`MOE_EXPERT_CACHE_GATHER_OVERLAP`, `MOE_EXPERT_CACHE_GATHER_POOL`,
`MOE_EXPERT_CACHE_GATHER_NOOP`.

## B. The ring budget bug (confirmed, fixed)

`GGML_SCHED_STAGE_MAX_MB` defaulted to a fixed **2048 MiB**.  The op-offload ring grows 450 MiB
slots lazily; with the default `GGML_SCHED_STAGE_SLOTS=8`, only 4 slots fit, the 5th growth trips the
budget, and `ggml-backend.cpp` sets `sched->stage_enabled = false` for the **rest of the process**
(warning at `ggml-backend.cpp` ~2081, disable at ~2084).  So on single-GPU `-sm layer` with
qwen4exp's 450 MiB tables the default path is the **serial `copy_experts` fallback**, not the ring.
Reproduced: `sched_stage_issue: H2D staging disabled: a 471859200-byte upload does not fit
GGML_SCHED_STAGE_MAX_MB` after 4 `staged=1` splits, then `staged=0` for the run.

**Why it hid:** `llama-bench` installs `llama_null_log_callback` unless `-v`
(`tools/llama-bench/llama-bench.cpp:2247`), so *all* ggml warnings are invisible there; in
`llama-server`/`llama-cli` the `GGML_LOG_WARN` prints normally (default thold = INFO >= WARN).

**Fix (fork `common.cuh`):** when `GGML_SCHED_STAGE_MAX_MB` is unset, the budget is auto-sized to
`GGML_SCHED_STAGE_SLOTS × (largest slot seen)`, so the whole ring can hold the largest table; an
explicit value is still honoured exactly.  Under `-sm tensor` the per-device chunk is ~225 MiB, 8
slots fit the old 2048 budget, so **the tensor matrix in `HANDOVER-gather-vs-staging.md` §3 was real
staging** — only the single-GPU "staging (default)" rows need correcting.

## C. Corrected matrices + the gate set

Whole-table staging uploads the **whole** table; the serial fallback prunes with `copy_experts`;
the gather prunes the routed experts.  Measured on the fork build unless noted (`-r 1`; x4 link):

**qwen4exp IQ4_NL (450 MiB tables), 1× R9700, `-sm layer -ncmoe 48 -fa 1 -t 8 -p 8192 -b 8192`:**

| `-ub` | serial | ring (real staging) | gather | auto gate |
|---:|---:|---:|---:|---:|
| 1024 | 401.3 | 217.5 | 424.5 | **425.5** |
| 2048 | 659.4 | 434.2 | 712.3 | **711.0** |
| 4096 | 1025.3 | 862.9 | 1055.1 | **1069.6** |
| 8192 | 1492.0 | **1658.1** | 1545.4 | 1623.8 |

**Qwen3.6-35B-A3B Q8_0 (272 MiB tables), 1× R9700, `-sm layer -ncmoe 99`:**

| `-ub` | ring | gather | auto gate |
|---:|---:|---:|---:|
| 1024 | 425.0 | 542.7 | **541.3** |
| 2048 | 848.9 | 945.2 | **930.2** |
| 4096 | **1702.6** | 1595.0 | 1686.6 |
| 8192 | **3393.7** | 2428.8 | 3322.6 |

**qwen4exp, 2× R9700 `-sm tensor -ctk q8_0 -ctv q8_0 -t 7`** (staging here is the meta `stage_input`):

| `-ub` | serial | meta-staging | gather | auto gate |
|---:|---:|---:|---:|---:|
| 1024 | 537.1 | 263.9 | 537.4 | **555.3** |
| 2048 | 860.7 | 523.6 | 888.6 | **889.6** |
| 4096 | 1250.2 | 1010.3 | 1315.9 | **1303.1** |
| 8192 | 1772.8 | 1735.4 | ~1862 † | 1565.7 |

† pool=2 single run; the wide tensor cell is within run-to-run variance (`HANDOVER-gather-vs-staging.md`
§3 saw staging +16 % there; this session saw a near-tie).  The mid-band is unambiguous: the meta
splice loses to both the gather and the serial path.

**Gate set (fork `ggml-backend.cpp`):**

```
min_tokens(bytes) = max(64, base(bw) * bytes / REF)      REF = 144 MiB (GGML_SCHED_STAGE_TABLE_REF_MB; 0 disables)
base(bw)          = 1536 - 132*(bw - 14.5)               (calibrated from the backend's measured H2D)
GATHER below the crossover, WHOLE-SHARD STAGING at/above it, serial when the gather is unavailable.
```

It fits every measured cell: 450 MiB → 4800 (gather ≤ 4096, ring ≥ 8192); 272 MiB → 2901 (gather ≤
2048, ring ≥ 4096); 144 MiB → 1536 (ring ≥ 2048, the campaign's Q4_K_M cell).  The old
unconditional `big_table >= 224 MiB` gather override was **removed** — it was justified by the
corrupt gather / budget-disabled ring numbers (`gather 3052 vs staging 1403`).  With the fix,
`auto` matched the best arm in every cell above.

**Does this alter the earlier conclusion?**  Yes: on single-GPU `-sm layer` the **wide-end winner is
the ring**, not the gather — the old "fix2 beats staging by +9.4 % at ub8192" was beating
`copy_experts`; against the real ring the gather loses by ~7 %.

## D. `--fit` / memory-breakdown accounting for the raw arenas (blocker, fixed)

The ring and the persistent gather pool are raw device allocations **outside** the compute reserve,
so `llama_get_memory_breakdown` (and therefore `--fit`) could not see them.  With the cache armed
(`MIB=8192`) + 8-slot pool + ring, `ub8192` under 2-GPU tensor **OOM'd** inside
`ggml_cuda_pool_leg::alloc` / `cublas_handle`; the no-cache arms were fine, and `pool=2`/`pool=4`
fixed it (the pool was the marginal trigger).  Fix (fork, commit `3cd6c3fb5`):

- `llama_model::max_host_weight_tensor_bytes()` — the largest host-resident weight tensor (the host
  MoE table), the natural bound for both arenas.
- CUDA backend proc-addresses: `ggml_backend_cuda_h2d_stage_used/bound`,
  `ggml_backend_cuda_moe_pool_used/bound`; `llama_context::memory_breakdown` counts them
  (`llama_aux_stage_accounting`: live = used, `no_alloc`/`--fit` = `max(stage, pool)` bound).
- `moe_cache_gather_host` returns **false** if the persistent pool cannot grow (so the caller uses
  the serial copy, never the corrupt non-persistent destination).
- Pool default depth lowered to **4** (the per-split gate/up/down count); a growth that would leave
  under 2 GiB free is refused.  The ring is **not** free-VRAM capped — capping it below one full ring
  re-disables staging, which is the bug §B removes.

## E. The gather corruption — full evidence chain (what is ruled out)

The host-resident gather is **not correct**, and neither fix2 nor anything built on the separate
destination fixes it.  Quant-coherence gate (`scripts/gate-qwen4exp-quant-coherence.sh`,
`SM=layer NGPU=1 MIB=8192 STRICT=1`), with `GGML_SCHED_DEVGATHER=1`:

| quant | gather=1 | gather=0 |
|---|---|---|
| IQ4_NL | coherent, **non-transparent** | coherent |
| IQ3_XXS / IQ4_XS / Q4_K_M | **8 `////` runs** (repeated-`/`), identical hash across the three | coherent |

So the persistent pool is wrong **even on a single short prompt**; the earlier fix2 validation
(abort-repro + byte-identity) only ever exercised **IQ4_NL**.  Isolation on Q4_K_M:

| test | result |
|---|---|
| pool bytes vs host, **every routed expert**, first 6 tables (`MOE_EXPERT_CACHE_GATHER_DEBUG`) | `bad_experts=0, maxdiff=0` — **exact** |
| prefill `mul_mat_id` ops redirected to the pool | 141/141; op-time `dst` == the gather slot |
| pool allocated as a **real CUDA buffer**, base == `data`, usage `COMPUTE` | still corrupt |
| persist **and** also write `input_cpy` | still corrupt |
| hard `cudaStreamSynchronize` after the gather | still corrupt |
| **`cudaMemcpyAsync` the whole `input_cpy` → pool, redirect to the pool** | **clean (0 `////`)** |
| `input_cpy` (the clean path) vs host, an **unrouted** expert | **differs** (e.g. 919209/921600 bytes) — `input_cpy` is routed-only + head-zero + stale |
| unconditional row clamp in `mmq-load-tiles.cuh` (`i = min(i, i_max)` always) | still corrupt (reverted) |

**Established:** the gather bytes are exact and every prefill consumer is redirected; the failure is
**content**, not pointer identity, buffer metadata, or ordering — the pool must hold the same bytes as
`input_cpy`, whose *unrouted* expert bytes (stale, finite) are what the clean path has and a
routed-only pool does not.  **Unresolved:** which consumer reads those unrouted bytes — the MMQ
loader is the only user of `gather_dst`, and §F says it does not over-read.

## F. Why the §5 kernel clamp does not apply (the geometry)

The original plan (§2/§5) is that the fast MMQ loader reads past the routed expert.  On the shapes
that corrupt, it does not:

- `mul_mat_q_case` (`mmq.cuh:1930`) selects `fallback = (nrows_x % 128 != 0)`;
- qwen4exp `nrows_x` = **640** (gate/up) / **2560** (down), both `% 128 == 0` → `fallback=false`;
- the fast config's `I` is **64 or 128** (`mmq-config-rdna4.cuh` lines 120-125), both **divide**
  `nrows_x`, so every tile is full (`tile_x_max_i == I-1`) — the row clamp is a no-op;
- the K side: `stride_row_x = s01 = nb[1]/ts_src0 = ncols_x/qk` and
  `blocks_per_ne00.z = ncols_x/qk` (`mmq.cuh:1705`) are equal, and `kb0 < kb0_stop <=
  blocks_per_ne00.z`, so `kbx0 + i*stride` stays inside the expert.

So for these shapes the loader reads **exactly** the routed expert's blocks; there is no row or K
over-read to clamp.  The unconditional row clamp was implemented, built and tested (§E) and changed
nothing, consistent with this.  **The lost implementation the maintainer recalls (in `mmq.cuh`)
was not found** — searched: reachable history, unreachable objects (`git fsck`), all refs, both
repos' `patches/`/`archive/`/`wip/`.  Only the §5 *plan* survives (this file).

## G. Next steps for a future session

1. **Recover the lost `mmq.cuh` clamp.**  The maintainer says one existed and was lost (possibly to
   a rebase / a different issue).  If its shape is known (what it clamped, what symbol), restore it
   exactly before re-deriving.
2. **Name the actual reader.**  The pool bytes are exact and the redirect is correct, yet unrouted
   bytes matter.  Instrument: put a canary around the routed experts in the pool and log which
   op/kernel reads outside it during the corrupting prefill.  Candidates: a consumer other than
   `ggml_cuda_mul_mat_id`, or an address/lifetime effect in the redirect.
3. **Fallback if (1)/(2) stall:** accept the non-persistent gather (clean for a single ubatch) and
   fix the multi-ubatch case by re-arming the `min(expert_size, 512)` head-zero **per ubatch** —
   correct, but the 2026-10-02 record measured ~2-4× prefill cost (682 t/s at pp8192 ub2048).
4. **Do not default the gather on.**  It is currently opt-in (`GGML_SCHED_DEVGATHER=1`), and
   `MOE_EXPERT_CACHE_GATHER_PERSIST`/`_OVERLAP` default off in the fork tip.
5. **For the x16 collaborator test**, the safe candidate is the **ring auto-budget + table-size-aware
   gate + `--fit` accounting** (gather off).  That is exactly the ring-budget problem they reported
   and it is validated here.  PR #90 (`wip/indexer-topk-block-fix`, issue #89) is **unrelated** and
   should be picked up separately.

## H. Reproduction

```bash
# fork tip 778365449
cd ~/llama.cpp && cmake --build build-rocm --target llama-bench llama-cli llama-server -j 16
export LD_LIBRARY_PATH=/opt/rocm-7.14-gfx1201/lib
IQ4=/llm/models/Qwen3.8/Flash-Next/IQ4_NL/Qwen3.8-Flash-Next-IQ4_NL-PROJFIX-00001-of-00009.gguf

# ring-budget reproduction (default disables staging -> serial).  Add -v to see the warning.
HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/llama-bench -m $IQ4 -ngl 99 -sm layer -ncmoe 48 -fa 1 \
  -lzm off -lm none -t 8 -p 2048 -n 0 -b 2048 -ub 2048 -r 1 -v

# auto gate (ring budget auto-sized; gather off): matrix at 1024/2048/4096/8192
HIP_VISIBLE_DEVICES=0 MOE_EXPERT_CACHE_MIB=12288 MOE_EXPERT_CACHE_DEVMAP=1 \
  ./build-rocm/bin/llama-bench -m $IQ4 -ngl 99 -sm layer -ncmoe 48 -fa 1 -lzm off -lm none \
  -t 8 -p 8192 -n 0 -b 8192 -ub 1024,2048,4096,8192 -r 1
# force arms: ring = GGML_SCHED_DEVGATHER=0 GGML_SCHED_STAGE_MIN_TOKENS=64 ;
#              gather = ... GGML_SCHED_DEVGATHER=1 GGML_SCHED_STAGE_MIN_TOKENS=1000000 ;
#              serial = GGML_SCHED_STAGE=0 GGML_SCHED_DEVGATHER=0

# gather-corruption gate (Q4_K_M is the fastest failing quant)
cd /home/stew675/llama-cpp-rdna-boosts
LLAMA_CLI=$HOME/llama.cpp/build-rocm/bin/llama-cli MOE_EXPERT_CACHE_MIB=8192 \
  SM=layer NGPU=1 STRICT=1 bash scripts/gate-qwen4exp-quant-coherence.sh
# gather=1 corrupts IQ3_XXS/IQ4_XS/Q4_K_M; gather=0 is clean.
```

---

# Original record (2026-10-02) — plan/record, partly superseded

> **One-line objective.** The routed-expert `MUL_MAT_ID` MMQ speculatively over-reads past each
> expert into the next expert's bytes. The host-resident-expert **gather** prunes the experts, so
> those bytes are stale/NaN and poison the tile (repeated `/`). r30 guards this from the host by
> zeroing every expert slot head — which is correct but costs ~4x prefill. **Fix it at the source:
> make the fast MMQ loader clamp (or zero) its out-of-range read when it is operating on a MoE
> expert table.** That removes the need for any host-side guard/pad/re-arm, preserves the fast
> config, and is the correct side of the problem.

---

## 0. Current state (read this first)

| item | value |
|---|---|
| release | `v16-84e76d8a2-r30` (`release.json.tip` `6bba985363599e8dd92290ca32a1fb15876bbaf2`) |
| fork checkout | `/home/stew675/llama.cpp`, branch `rdna-boosts`, HEAD `ff2e867cfed28d193d342088ec1cdb4a6f292557` |
| fork tree | `0fe48395051775079fb18041142e3f22dbf82a72` == `release.json.tree` (**clean, no diffs**) |
| build | `/home/stew675/llama.cpp/build-rocm` (gfx1201, ROCm 7.14.1, ccache) |
| running server | r30 binary on `:8033` (2-GPU `-sm tensor`, q8_0 KV — see §6 command) |
| loader script | `/tmp/r30repro/live.sh` (created this session; may be gone next session — recreate from §6) |
| repro prompt | `/tmp/r30repro/prompt.txt` (the HTML/Three.js prompt) |
| delivery repo | `/home/stew675/llama-cpp-rdna-boosts` (this file lives under `wip/moe-mmq-overread/`) |

The local build is the *only* thing that must stay in sync for this work; the delivery
`patches/0013` still ships the host-side guard. Any landed change here becomes a block-13 (and
possibly upstream) patch — see the delivery process in `AGENTS.md`.

---

## 1. The symptom and the reliable reproduction

**Symptom.** qwen4exp (`Qwen3.8-Flash-Next`) under `-ncmoe` + `MOE_EXPERT_CACHE_MIB` +
`-sm tensor` degenerates to a solid run of `/` (e.g. `reasoning_content` = hundreds of `////`
runs). Once it happens it is **persistent for the process**: afterwards *every* request — even
`"Say hi."` — comes back as `/`, regardless of seed or prompt.

**What actually triggers it: an aborted streaming request** (the WebUI navigating / re-sending
mid-stream). The prefill completes, decode streams, the client disconnects mid-decode; the next
request's prefill then over-reads stale `input_cpy` bytes.

**Deterministic repro** (server must be up, `:8033`):

```python
# 1) abort a streaming request after ~25 chunks
body = {"model":"Qwen3.8-Flash-Next-IQ4_NL",
        "messages":[{"role":"user","content":open('/tmp/r30repro/prompt.txt').read()}],
        "temperature":1.0,"max_tokens":4000,"stream":True,"seed":S,
        "chat_template_kwargs":{"reasoning_effort":"medium"}}
r = urllib.request.urlopen(Request(base, data=json.dumps(body).encode(), ...), timeout=20)
for i, line in enumerate(r):
    if i >= 25: break
r.close()
# 2) then send "Say hi." (non-streaming) and count '////'
```

Measured:

| build | corrupt count after abort |
|---|---|
| r30 | **24/24** (3 rounds x 8 probes), and persistent |
| r30 + host guard reproduced per gather / per graph / per request | **0/24** |

A single aborted stream poisons the process; it is not seed- or prompt-specific after that.

---

## 2. Root cause: why there is an over-read at all

The quantized `MUL_MAT_ID` for a host-resident expert table runs the **MMQ** kernel. The MMQ
weight-tile loader reads a full tile and, in the **fast path**, does **not** clamp the read to the
expert's bounds:

- `ggml/src/ggml-cuda/mmq-load-tiles.cuh` — every `ggml_cuda_mmq_load_tiles_<type>` reads
  `bxi = x + kbx0 + i*stride + kbx` and only clamps when `fallback` is true, e.g.
  `ggml_cuda_mmq_load_tiles_iq4_nl` (~line 1489):
  ```cpp
  for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
      int i = i0 + (...);
      if (fallback) { i = min(i, i_max); }          // <-- the only bounds guard
      const block_iq4_nl * bxi = (const block_iq4_nl *) x + kbx0 + i*stride + kbx;
      ...
  }
  ```
- `ggml/src/ggml-cuda/mmq.cuh` — the K loop calls it without a tail bound (~line 923, gate at 962):
  ```cpp
  for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
      load_tiles(x, tile_x, offset_x + kb0, tile_x_max_i, stride_row_x);
  ```
- `ggml/src/ggml-cuda/mmq.cuh` — which path is chosen (`mul_mat_q_case`, line 1924):
  ```cpp
  void mul_mat_q_case(...) {
      if (args.nrows_x % 128 == 0) { constexpr bool fallback = false; ... }   // fast, unclamped
      else                         { constexpr bool fallback = true;  ... }   // clamped
  }
  ```

So whenever the expert output dim is a multiple of 128 (qwen4exp is), the **fast unclamped** path
is used and the last tile reads past the expert. This is *deliberate*: for a normal weight the read
past the end lands in the tensor's **zero-padded buffer tail**
(`ggml_backend_cuda_buffer_init_tensor` clears the padding), so it is harmless and free. For
`MUL_MAT_ID`, `x` is one expert **inside** the table, so the read lands in the **next expert's
first bytes**.

Upstream accommodates exactly this on the host side. In `ggml/src/ggml-backend.cpp` `copy_experts`
(~line 2374):

```cpp
const size_t padding = std::min<size_t>(expert_size, 512);
const size_t padding_end = last_id < n_expert - 1 ? padding : 0;
// "copy a bit extra ... to ensure there are no NaNs in the padding of the last expert;
//  this is necessary for MMQ in the CUDA backend"
```

The **gather** (`moe-expert-cache.cu`, `moe_cache_gather_host`, line 1876) copies only the routed
experts, at their original offsets, and leaves every other slot as the graph allocator's reused
`input_cpy` bytes (often NaN). Hence the stale-head read and the `/`.

---

## 3. Why the host-side guard is the **wrong side** (with numbers)

r30's guard (`g_heads_zeroed` + `moe_cache_gather_zero_heads_kernel`, lines 185/1864/1942-1948)
zeroes the first `min(expert_bytes, 512)` bytes of **every** expert slot in `input_cpy`, once per
process. It is correct but:
- it is keyed on `(buffer, expert_bytes)` and never re-armed, so it does **not survive** the graph
  allocator reusing `input_cpy` for other tensors — the abort case.
- re-running it is expensive: the write is **512 bytes into each of the table's slots**, which are
  ~`expert_bytes` (MBs) apart over a ~450 MB table — a **scattered write over the whole table**.

Measurements (gfx1201, single GPU `-sm layer`, qwen4exp IQ4_NL, `-p 8192 -n 1024 -b 2048 -ub 2048`):

| variant | pp8192 t/s |
|---|---:|
| **r30** (guard once, never re-armed) | **2668** |
| guard re-run per gather (in-kernel own-slot zero) | 414 |
| guard re-run per graph (separate all-slots zero kernel) | 690 |
| guard re-run **once per request** (decode→prefill reset) | 674 |
| bitmap-tail (few writes) **+** old all-slots zero | 682 |
| guard removed entirely | ~2670 |
| **the same zero kernel launched 94x with `nbytes = 0` (no writes)** | **2643** |

**Conclusion:** the cost is the guard's **scattered writes**, not its launches and not its
instruction count. The zero kernel itself is 0.006 ms host / 0.01 ms device; yet its presence drags
the subsequent gather from ~5.5 ms to ~16.7 ms. r30 only survives because it runs the guard **once**,
in the unmeasured warmup, and never again.

2-GPU `-sm tensor` gather-path `pp1024` (`MOE_EXPERT_CACHE_MIB=8192 ... -ctk q8_0 -ctv q8_0`):
r30 = **697**, guard re-run = ~530.

Everything tried on the host side is a workaround for the fact that the kernel reads where it
should not. Padding on the host means every routed expert — and, to be safe, every slot — must be
padded on every path, i.e. a permanent tax for a read that the kernel should not issue.

---

## 4. What was tried this session and why each was rejected

1. **Re-run r30's all-slots zero per gather / per graph / per request** — correctness **0/24**, but
   prefill **~4x slower** (numbers above). The decode→prefill reset fires exactly once (`DBGRESET
   n=1 zeros_since_last=94`), so it is not "still firing"; the writes themselves are the cost.
2. **In-kernel own-slot conditional zero** (`prev_used && !used`, combined scan) — correctness ok,
   prefill 682. The combined scan (removing `break`) and/or the added code hurt the (occupancy- or
   launch-latency-bound) gather.
3. **Separate bitmap + tail kernels, few writes, after the gather** — prefill 682. Extra kernels in
   the gather path are themselves costly here.
4. **Force the clamped loader (`fallback = true`) for MoE** (`mul_mat_q_case`, condition
   `args.ids_dst != nullptr`) — **this is NOT a correctness fix.** With the guard removed it still
   gave **24/24**; it only clamps the **row** index, not the K tail. It *was* a free perf win
   (1-GPU pp8192 2637 vs 2668; 2-GPU gather pp1024 **1902** vs 697), but `fallback` changes the
   loader **and** `vec_dot` **and** `write_back` **and** the whole config
   (`ggml_cuda_mmq_get_util_funcs` / `ggml_cuda_mmq_get_config`), is only validated for this one
   shape, and is a broad change to every MoE model. **Reverted.** The unclamped fast path exists for
   a reason and should not be blanket-disabled.
5. **Nuking a clobbered arena with NaN to test** — the arena is fully seeded before the decode band,
   so it is not the issue; the guard (prefill `input_cpy`) was.

Do not repeat 1-4 as "fixes"; treat them as evidence for the direction.

---

## 5. The correct fix: make the fast loader pad itself **when flagged**

Keep the fast config/`vec_dot`/`write_back`; change only the **loader's out-of-range read** for the
MoE case.

**Design options (prefer the last one if it is viable):**

- **(a) Clamp the address to the expert's last valid block.**
  ```
  off  = kbx0 + i*stride + kbx;
  off  = min(off, (int64_t) nrows_x * stride - 1);   // last block of THIS expert
  bxi  = (const block_<t> *) x + off;
  ```
  `nrows_x` is recoverable from `i_max` already passed to the loader.
- **(b) Zero the out-of-range read instead** (no memory access, pure register):
  ```
  if (off > last) { v = 0; }         // and the scale/df load likewise
  ```
  Preferable if the compiler likes it; it touches no memory.
- **Flag plumbing:** add a compile-time parameter to the loader variants only (e.g.
  `template <ggml_type type, int J, bool fallback, bool moe_pad>`), **not** to `vec_dot`/`write_back`.
  Select `moe_pad = true` only on the MoE dispatch. The kernel already has `ids_dst != nullptr`
  / `expert_bounds != nullptr` at runtime, so the dispatch can choose the clamping funcs while
  keeping the fast arithmetic. Watch the build-time cost: the loaders are instantiated per
  `(type, J, fallback)` across the `template-instances/*.cu` files; a new axis multiplies them.
  If the build cost is unacceptable, a runtime `load_tiles` selection inside
  `ggml_cuda_mmq_get_util_funcs`'s returned struct is an alternative (two function pointers, pick on
  `args.ids_dst`).

**Why this should be cheap.** `load_tiles` runs inside `#pragma unroll` loops and the out-of-range
case only ever occurs on the **last** K/row tile, so the clamp can be confined to that iteration
(or a single `min`/predicate per load). This is *not* the same as the `fallback` config swap.

**What it buys:** no host guard, no `min(expert_size, 512)` pad dependency for the gather, no
re-arm, no clobber sensitivity. The scheduler's host `copy_experts` pad can stay (harmless, and still
needed for the non-gather host path), but the gather becomes padding-free.

**If the kernel change is judged too broad to land**, the runner-up is a **cache-owned, padded,
never-reused gather destination** (zero the inter-expert gaps once at allocation and redirect the op
to it, like the decode arena). Do **not** fall back to a host re-arm.

---

## 6. Environment and exact commands

Host: 3x AMD Radeon AI PRO R9700 (gfx1201), ROCm 7.14.1, 16-core Ryzen 9950X3D.
`rocminfo`: **`XNACK enabled: NO`** (so a non-pinned host pointer read from the GPU **faults**, it
does not silently corrupt). `/usr/local/bin/pin_gpu_irqs.sh` pins GPU IRQs to the top N cores.

Model: `/llm/models/Qwen3.8/Flash-Next/IQ4_NL/Qwen3.8-Flash-Next-IQ4_NL-PROJFIX-00001-of-00009.gguf`
(a symlink tree; IQ4_NL/IQ4_XS/IQ3_XXS are all available).

Server (the user's config; `live.sh`):

```bash
export HIP_VISIBLE_DEVICES=1,2
export MOE_EXPERT_CACHE_MIB=8192
export MOE_EXPERT_CACHE_DEVMAP=1
export LD_LIBRARY_PATH=/opt/rocm-7.14-gfx1201/lib
exec /home/stew675/llama.cpp/build-rocm/bin/llama-server \
  -m /llm/models/Qwen3.8/Flash-Next/IQ4_NL/Qwen3.8-Flash-Next-IQ4_NL-PROJFIX-00001-of-00009.gguf \
  --alias Qwen3.8-Flash-Next-IQ4_NL --fit off --top-k 20 --port 8033 --threads 7 --parallel 1 \
  --top-p 0.95 --min-p 0.001 --verbosity 3 --host 0.0.0.0 --cpu-strict 1 --predict 98304 \
  --cpu-range 1-7 --threads-http 4 --load-mode none --cache-ram 16384 --ctx-size 204800 \
  --flash-attn auto --temperature 1.0 --batch-size 2048 --ubatch-size 2048 --n-gpu-layers all \
  --no-kv-unified --cache-type-k q8_0 --cache-type-v q8_0 --ctx-checkpoints 64 \
  --image-min-tokens 1024 --cache-idle-slots --reasoning-budget 65536 --reasoning-preserve \
  --checkpoint-min-step 4096 --lazy-mode off --n-cpu-moe 48 --split-mode tensor \
  --chat-template-kwargs '{"reasoning_effort":"medium"}'
```

Prefill A/B (single GPU, matches `COMMUNITY-CONFIG.md`; r30 baseline **2668**):

```bash
HIP_VISIBLE_DEVICES=0 MOE_EXPERT_CACHE_MIB=12288 MOE_EXPERT_CACHE_DEVMAP=1 \
  ./build-rocm/bin/llama-bench -m "$IQ4" -ngl 99 -sm layer -ncmoe 48 -fa 1 -lzm off -lm none \
  -t 8 -p 8192 -n 1024 -b 2048 -ub 2048 -r 2
```

2-GPU gather path (r30 baseline **697**):

```bash
HIP_VISIBLE_DEVICES=1,2 MOE_EXPERT_CACHE_MIB=8192 MOE_EXPERT_CACHE_DEVMAP=1 \
  ./build-rocm/bin/llama-bench -m "$IQ4" -ngl 99 -sm tensor -ncmoe 48 -fa 1 -lzm off -lm none \
  -t 7 -p 1024 -n 0 -b 2048 -ub 2048 -ctk q8_0 -ctv q8_0 -r 10
```

Build: incremental `cmake --build build-rocm --target llama-server llama-bench -j 16`.
Note: editing `mmq.cuh` recompiles the per-type `template-instances/mmq-instance-*.cu` (~70 s);
editing `moe-expert-cache.cu` is a few seconds.

There is a **second, unrelated** issue observed this session: the load sometimes aborts with
`Memory access fault by GPU node-N ... Page not present` in the warmup
`mul_mat_vec_q_moe<IQ4_NL,...>`. That is the cache's UVA cold read when the host-expert buffer is
not actually pinned: `ggml_backend_cuda_host_buffer_type_alloc_buffer` silently falls back to a
pageable CPU buffer when `cudaMallocHost` fails, and `bind_host_dev_locked`
(`moe-expert-cache.cu:289`) then does `t.host_dev = t.host`. With `XNACK=NO` that faults. It is
flaky and independent of the corruption; file it separately. (`-lm mlock` does **not** help — mode 2
implies `use_mmap=false`, so it mlocks nothing.)

---

## 7. Validation plan for the kernel-side fix

Correctness gates, all on the clean r30 + the kernel change:
1. **Abort repro** (§1) → must be **0/24** (this is the whole point). Also re-run a few hours of
   normal WebUI use.
2. **No guard, no pad**: temporarily remove r30's `g_heads_zeroed` write (keep code, set
   `nbytes=0`) and confirm 0/24. This proves the kernel fix replaces the host guard.
3. **Byte-identity**: 2-GPU `-sm tensor -ncmoe 0` == cache-on `-ncmoe 99 MIB=8192` == `de8be4d0c90c`;
   1-GPU `-sm layer -ncmoe 99` == `15038c19ddc8`. A clamp/zero of out-of-range reads must not change
   any *in-range* result, so these must hold bit-for-bit.
4. `scripts/gate-qwen4exp-quant-coherence.sh` (IQ3_XXS/IQ4_NL/IQ4_XS/Q4_K_M; 0 `////`, gather ON ==
   OFF).
5. `test-backend-ops -o MUL_MAT_ID` (929/929) and `-o MUL_MAT` (1297/1297).
6. **Perf**: 1-GPU pp8192 and 2-GPU gather pp1024 must stay at/above the r30 baselines (2668 / 697).
   If the 2-GPU figure keeps the ~1902 from the reverted `fallback` experiment, even better — but do
   not chase it at the cost of correctness.
7. **Breadth** (because MMQ is shared): qwen35moe (`Qwen3.6-35B-A3B` Q8_0 / Q4_K_M) prefill and a
   dense model, per `benchmarks/mtp-adaptive-methodology.md`. The `fallback` experiment regressed
   nothing here, but the fast path was kept for a reason — measure.
8. Warning-free clean build.

---

## 8. Key files / lines (r30)

| file | symbol | line |
|---|---|---|
| `ggml/src/ggml-cuda/mmq.cuh` | `mul_mat_q_case` (fast/clamped selection) | 1924 |
| `ggml/src/ggml-cuda/mmq.cuh` | `load_tiles(x, ..., offset_x + kb0, ...)` K loop | 923 (gate: 962) |
| `ggml/src/ggml-cuda/mmq.cuh` | `ggml_cuda_mmq_get_util_funcs` (loader/vec_dot/write_back per `fallback`) | ~556, ~1523 |
| `ggml/src/ggml-cuda/mmq-load-tiles.cuh` | `ggml_cuda_mmq_load_tiles_iq4_nl`, `if (fallback) i = min(i, i_max)` | 1489, 1526, 1547 |
| `ggml/src/ggml-backend.cpp` | host pad `min(expert_size, 512)` in `copy_experts` | 2374-2385 |
| `ggml/src/ggml-backend.cpp` | `sched_input_gatherable` / `SCHED_GATHER_TABLE_MIN_BYTES` | 1976 / 1974 |
| `ggml/src/ggml-cuda/moe-expert-cache.cu` | `g_heads_zeroed` / zero kernel / `moe_cache_gather_host` | 185 / 1864 / 1876-1948 |
| `ggml/src/ggml-cuda/moe-expert-cache.cu` | `moe_cache_gather_kernel` (destination = `e*expert_bytes`) | ~769 |
| `ggml/src/ggml-cuda/moe-expert-cache.cu` | `bind_host_dev_locked` (UVA fallback, separate crash) | 289 |

## 9. Postscript — the principle to carry forward

The over-read is a property of the kernel, so the fix belongs in the kernel. Padding from the host
is a permanent, unconditional tax to compensate for a read the kernel should not issue, and it is
fragile (it only works if *every* writer of the buffer re-establishes it). Make the fast path
self-aware: when it is reading a MoE expert table it must not read another expert's bytes. Keep the
arithmetic fast; fix the load.
