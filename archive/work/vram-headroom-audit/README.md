# wip/vram-headroom-audit — *who* allocates the VRAM that the headroom has to keep free

**Status: CLOSED and ARCHIVED (r710, 2026-12-31).**  Originally opened 2026-12-09 as an investigation-only
campaign.  Its two code findings shipped separately: **F2/F4 at r496** (bounding rocBLAS device memory and
llama.cpp's per-context cuBLAS workspace) and **F1 at r710** (running the 512 MiB H2D link calibration before
the priming sizing fills the slab arena; block `0012`).  The campaign record lives here; the consolidated
summary is [`../../../VRAM-AUDIT.md`](../../../VRAM-AUDIT.md), and the closure table is in
[`RESOLUTION.md`](RESOLUTION.md).  It exists because the delivery's own census (`GGML_CUDA_SLAB_STATS`) reports
*sizes* (`outside_max`, `outside_failed`, `free_min`) but never the **caller**, and because a growing share of
the outside-the-slab demand is allocated *inside* the HIP libraries (rocBLAS, hipBLASLt), where no llama.cpp
instrument can see it at all.

> **One line:** the ~1 GiB is not one mystery reservation.  It is (a) `--fit`'s `--fit-target`
> **1024 MiB/device** margin when the model has no expert cache, and (b) the slab's
> `GGML_CUDA_SLAB_HEADROOM_MIB` of **1408 + 128 × n_gpu** MiB when it has one.  Both are deliberate accounts,
> and the measured demand on a 1-card host-expert 35B-A3B is **~600 MiB** — dominated by one 512 MiB
> one-shot bandwidth probe that is *supposed* to be served from the slab arena and, on the default sizing,
> is not.  The library-internal GEMM workspaces are 65-97 MiB, one-shot, and one of the three is bounded by
> `ROCBLAS_DEVICE_MEMORY_SIZE`.

Box for every number below: **1× R9700 (gfx1201, 32 GiB) + the Raphael iGPU**, Ryzen 7 9800X3D, ROCm 10.2.0,
build `b13054-721dd1680` (`~/bin/build-llama-rocm`).  The box has **one** dGPU; anything multi-device is
cited from `INVARIANTS.md`, not measured here (see §7).

---

## 1. What the reserve actually is (three separate accounts)

| account | default | who consumes it | where it is documented |
|---|---|---|---|
| `--fit-target` | **1024 MiB per device** (`common/common.h:586`) | `--fit` sizes `-c`/`-ngl` so that this much stays *genuinely free*.  On a `-ncmoe` shape the margin is raised by the slab headroom **plus** the expert-cache arena estimate (`common/fit.cpp`, `common_params_fit_impl`) — measured **7411 MiB** on the 35B-A3B Q8_0 `-ncmoe 40` fit, of which the arena then actually takes its share | `ENVIRONMENT.md` §1.3, `--fit` |
| `GGML_CUDA_SLAB_HEADROOM_MIB` | **1408 + 128 × n_gpu** → 1536 / 1664 / 1792 MiB | `slab_extend` maps the arena **from** it, so it is a *withheld account*, not free bytes: whatever the arena does not need stays unmapped, and every post-slab allocation that cannot be redirected draws on it | `ENVIRONMENT.md` §1.3 |
| `MOE_EXPERT_CACHE_AUX_RESERVE_MIB` / transport region | derived | a speculative (draft/borrowed) context's compute+KV, and the H2D staging ring | `ENVIRONMENT.md` §1.3.1 |

So "llama.cpp keeps 1.0-1.5 GiB free" is true in one of two different senses depending on the run:
**dense → real free VRAM (`--fit-target`); host-expert MoE → a withheld slab account.**  In both cases the
question "is that the right number?" is the question "what is the peak of the allocations that must land
outside it?" — which is what this campaign measures.

## 2. The instrument

Two pieces, both WIP-only:

* **`hipalloc-trace.c` → `hipalloc-trace.so`** — an `LD_PRELOAD` interposer over every HIP runtime and
  CUDA-driver entry point that can take memory: `hipMalloc`, `hipMallocManaged`, `hipMallocPitch`,
  `hipMallocAsync`, `hipExtMallocWithFlags`, `hipHostMalloc`, `hipMemCreate`, `hipFree`, and the driver API
  `cuMemAlloc`, `cuMemAllocManaged`, `cuMemAllocPitch`, `cuMemCreate`, `cuMemMap`.  For every call at or
  above a byte threshold it records size, pointer, `free`/`total` **after**, the thread's selected device,
  and the caller's stack as `module+offset` frames.  Because the interposer sits *under* rocBLAS/hipBLASLt,
  the stack still contains the llama.cpp frame that issued the GEMM — that is the whole point.  It also
  tracks the device selection (`hipSetDevice`/`hipGetDevice`) so an event can be attributed to a device, and
  it can sample free VRAM on every visible device from a detached thread (`HIPALLOC_TRACE_FREE_HZ`).
  Writes are `write(2)` to a pre-opened `O_APPEND` fd: no stdio, no malloc, no HIP calls on the hook path.
* **`symbolize.py`** — turns `module+0xOFF` into `function [file:line]` with `addr2line` against the build's
  own binaries (the `all` build keeps `.symtab`, so a static function inside `libggml-hip.so` resolves even
  though `dladdr()` in-process could not name it).  Filters to the run's own pid, aggregates by the first
  frame **outside the libraries** (i.e. the llama.cpp/ggml frame that initiated the call), and reports the
  free-VRAM timeline's dip per device.

```bash
make -C wip/vram-headroom-audit                      # -> hipalloc-trace.so
HIP_VISIBLE_DEVICES=0 MIN_KIB=512 FREE_HZ=25 \
  wip/vram-headroom-audit/run-audit.sh arm-name -- \
  -m MODEL.gguf -ngl 99 -sm layer -ncmoe 40 -fa 1 -ctk q8_0 -ctv q8_0 \
  -c 20480 -b 4096 -ub 4096 -t 8 -lv 4 -f prompts/prose-rdna-boosts.txt -n 8 --temp 0 --single-turn
wip/vram-headroom-audit/symbolize.py ~/.cache/rdna-boosts/allocaudit/arm-name.trace.tsv --min-mib 4 --stacks
```

Trace line format (`--stacks` prints the whole caller chain of each top event):

```
A <mono_ms> <epoch_ms> <op> <size> <ptr> <ok> <dev> <free_after_MiB> <total_MiB> <pid>.<tid> <frames>
F <mono_ms> <epoch_ms> <dev> <free_MiB> <total_MiB>          # the free-VRAM sampler
#HIPALLOC-TRACE v1 ...   /   #END logged=N alloc_calls=M peak_live_MiB=X
```

Caveats: the sampler calls `hipMemGetInfo` from another thread, so a **timing** arm must run with
`FREE_HZ=0`; the trace is append-only, so `run-audit.sh` deletes it first, and any wrapper that inherits the
preload (`timeout`, `env`, a launcher) leaves its own header and an empty `#END` in the file — the symbolizer
therefore keys on the pid that actually logged allocations, not on the first header.  A library frame itself symbolizes to `module+offset` only when that library is stripped
(rocBLAS/hipBLASLt are), which is fine: the *llama.cpp* frame in the same stack is the attribution.

## 3. Measured: a 1-card host-expert MoE (the shape the headroom exists for)

`Qwen3.6-35B-A3B Q8_0` (37.8 GB), `-ngl 99 -sm layer -ncmoe 40 -fa 1 -ctk q8_0 -ctv q8_0`, 15 748-token
prompt, defaults otherwise (expert cache auto → slab armed, headroom 1536 MiB).

| t (ms) | what | size | caller (innermost llama.cpp frame) | free after |
|---:|---|---:|---|---:|
| 791 | `hipMalloc` | **2027.78 MiB** | `ggml_cuda_device_malloc` ← `buffer_type_alloc_buffer` ← `load_tensors` (**weights**, pre-slab) | 30380 |
| 1559 | `hipMemCreate` | **28544 MiB** | `ggml_cuda_vmm_map_phys` ← `slab_init_locked` ← `slab_work_alloc` ← `ggml_backend_sched_reserve` ← `llama_context::sched_reserve` (**the slab: one mapping**) | 1550 |
| **5357** | `hipMalloc` | **512.00 MiB** | **`ggml_backend_cuda_stage_h2d_gbps`** ← `sched_stage_min_tokens` ← `sched_pipe_split_set` (the H2D bandwidth calibration, first prefill) | **1036** |
| 5569 | `hipMalloc` | 32.00 MiB | `ggml_cuda_device_malloc` (pool / graph scratch) | 1514 |
| 11336 | `hipMalloc` | 32.00 MiB | `librocblas` ← `libhipblas` ← `cublas_handle()` (**rocBLAS's internal device memory**, F2) | 1308 |
| 11337 | `hipMalloc` | 25.00 MiB | `libhipblaslt` ← `librocblas` ← `cublas_handle()` (**hipBLASLt internal**, F3) | 1282 |
| 11337 | `hipMalloc` | 8.00 MiB | `libhipblaslt` ← `librocblas` ← `cublas_handle()` (**hipBLASLt internal**, F3) | 1274 |
| 11338 | `hipMalloc` | 32.00 MiB | `cublas_handle()` (**llama's own `cublasSetWorkspace`, raw `cudaMalloc`**, F4) | 1242 |
| 12069 | `hipMalloc` | 6.30 MiB | `ggml_cuda_device_malloc` | 1264 |

Palette: 19 × `hipHostMalloc` 32 MiB from `host_buffer_type_alloc_buffer` (the pinned host-expert staging —
**host RAM**, shown here only so it is not mistaken for VRAM), and one 16 MiB `hip_cuda_async_input_set`
pinned input.

The delivery's own census from the same run: `outside_max=32.0 MiB`, `outside_failed=0`, `free_min=1036 MiB`,
`pool=0.4 MiB` (the workspace pool's outside high-water, i.e. the r366 pool redirect works).

## 4. Measured: the dense shape (no slab, so `--fit-target` is the reserve)

`Qwen3.8-27B Q4_K_M` (16.4 GB), `-fa 1 -ctk/ctv q8_0 -c 20480 -ub 1024`: `slab=0` in the census, **16 230 MiB
free** at the low-water, and the only device transients are
`ggml_cuda_device_malloc` (weights/scratch) and the **FA staging arena** through `fattn_stage_try_get`
(68 MiB + 16 MiB).  With no slab there is no `optional_alloc` cap either — `GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT`
is documented as inert unless the slab is active.

## 5. Findings

**F1 — the 512 MiB H2D calibration probe is the low-water driver of every host-expert arm, it falls *outside*
the slab on the default sizing, and the delivery's census cannot see it.**  `cuda_h2d_gbps()`
(`ggml-cuda-moe-cache-hooks.cu`) allocates 512 MiB and *asks the slab arena for it first*
(`ggml_cuda_slab_arena_alloc`) — but by the time the scheduler forces the probe (the first staged split of the
first prefill, not at load), `MOE_EXPERT_CACHE_SIZE_AT_PRIME=1` has already sized the cache against the whole
arena: the probe's `ggml_cuda_slab_arena_alloc` finds no free run left in a region the priming sizing has already
taken, gets `nullptr`, and falls back to a raw `cudaMalloc`.  Measured: `H2D bandwidth calibration: 51.5 GB/s (512 MiB x3 in 31.26 ms, **from cudaMalloc**)`,
free 1548 → **1036 MiB**, which is the run's lowest reading.  Proof it is the arena and not the code path:
`MOE_EXPERT_CACHE_MIB=4096` (an arena with room) reads **`from the slab arena`** on the same shape and
prefill.  The probe is invisible to `outside_max`/`outside_failed`/`GGML_CUDA_MIN_FREE_MIB` because those
read `ggml_cuda_device_malloc`, and this one calls `cudaMalloc` directly.  *This is the single most
actionable item in the record:* either run the probe before the priming sizing, or keep a permanent
one-chunk transient hole in the arena, or route it through the choke point (a raw `cudaMalloc` also bypasses
the min-free floor).

**F2 — rocBLAS's own device memory is real, one-shot, and *boundable*.**  On the `-ub 1024` shape the first
GEMM allocates **32 MiB inside librocblas** (stack: `librocblas` ← `libhipblas` ← `cublas_handle()`), in
addition to the 32 MiB workspace llama.cpp hands rocBLAS via `cublasSetWorkspace`.  Setting
`ROCBLAS_DEVICE_MEMORY_SIZE=8388608` (8 MiB) moves it **32 → 8 MiB with the same text and the same speed**
(1682.3 vs 1684.5 t/s prefill on the 15 748-token prompt): the library's transient is a *managed* quantity,
not a leap of faith.  (rocBLAS also exposes `rocblas_set_device_memory_size` /
`rocblas_start_device_memory_size_query` if the delivery ever wanted to bound it programmatically instead of
via the environment.)

**F3 — hipBLASLt's internal 25 MiB + 8 MiB are not controllable, but they are one-shot and shape-gated.**
They appear on the first GEMM of the `-ub 1024` arm and **not at all** on `-ub 4096` (that shape's
dispatch never reaches the library).  65-97 MiB in total, allocated once per process, never grown afterwards
in any arm.

**F4 — llama.cpp's *own* per-(device, stream) rocBLAS workspace bypasses the choke point.**
`ggml_backend_cuda_context::cublas_handle()` allocates 32 MiB with a raw `cudaMalloc`
(`common.cuh:2988`), per stream, and `GGML_CUDA_MAX_STREAMS` is 8 — so the worst case is 256 MiB/device that
is outside the slab, outside `GGML_CUDA_MIN_FREE_MIB` and outside every census line the delivery prints.
One stream was live in the measured arm (the workspace is created lazily per stream).  Same class as
F1: correct, but unaccounted.

**F5 — the headroom default is ~2-3x the measured demand on this shape, and the sweep says so.**  Re-running
the same arm with `GGML_CUDA_SLAB_HEADROOM_MIB` = 1536 / 1024 / 768 / 512 / **256** MiB: every arm completed,
`outside_failed=0`, prefill `4887-4899 t/s` in all of them; the slab simply extends further into
the reserve (`mapped` 28544 → 29056 MiB) and the cache ends at 99 % residency either way.  The demand that
the default is sized for is therefore *not* this shape: it is the recorded ones — a second context's graph
reserve, **741 MiB in ONE allocation** (`INVARIANTS.md` r343), the **400 MiB** Meta all-reduce temp at a
70k-token prefill, and the draft/aux region.  A default can only be lowered with those shapes measured, which
this 1-card box cannot do.

**F6 — the slab-transient campaign's work holds up.**  Post-slab the workspace pool's outside high-water is
**0.4-8 MiB** (`pool=` in `SLAB_STATS`), the FA staging arena reports `FA_STAGE ... slab=1`, and
the wide band served 1660 pops at `-ub 4096` (`wide[n_pop=1660 ... aux_refused=0]`).  What is still outside is
F1 (512 MiB), F3/F4 (97 MiB) and the pinned *host* tables.

**F7 — `--fit`'s margin, not the slab headroom, is what a dense user sees.**  On the same host-expert model
with `-c`/`-ngl` unset, `--fit` logs
`reserving the slab headroom plus the expert-cache arena ... (6387 MiB this pass ...)`, then
`will leave 26740 >= 7411 MiB of free device memory, no changes needed` and picks `n_ctx = 262144` (the
training context).  The 1 GiB the docs call `--fit-target` is only the *base*; the host-expert branch adds the
arena estimate to it.  So a user who reads "1 GiB kept free" from the dense case is reading a different
account than the slab's 1536 MiB.

## 5b. The 80k-token prefill — the shape a low headroom is reported to break (measured, **not** reproduced)

The maintainer's report: a ~80 000-token prompt (a large source file for review) "always fails and crashes
out" at anything much below the 1536 MiB headroom.  Arms run on the box above, 83 936-token prompt
(`prompts/prose-rdna-boosts.txt` × 16), `-ncmoe 40`, `-fa 1 -ctk/ctv q8_0`, `-lv 4`, `GGML_CUDA_SLAB_STATS=1`:

| `-c` | `-ub` | headroom | result | prefill | `free` at wide-drop | `outside_failed` |
|---:|---:|---:|---|---:|---:|---:|
| 90 112 | 512 | 1536 | **pass** | 1418.8 t/s | 1318 MiB | 0 |
| 90 112 | 512 | 1024 | **pass** | 811.8 t/s | 808 MiB | 0 |
| 90 112 | 512 | 768 | **pass** | 812.2 t/s | 808 MiB | 0 |
| 90 112 | 4096 | 1536 | **pass** | 3331.9 t/s | 1386 MiB | 0 |
| 90 112 | 4096 | 1024 | **pass** | 3340.9 t/s | 874 MiB | 0 |
| 90 112 | 4096 | 768 | **pass** | 3347.2 t/s | 874 MiB | 0 |
| 90 112 | 4096 | 512 | **pass** | 3342.7 t/s | 874 MiB | 0 |
| 262 144 | 4096 | 1536 | **pass** | 3360.9 t/s | 1330 MiB | 0 |
| 262 144 | 4096 | 1024 | **pass** | 3359.9 t/s | 818 MiB | 0 |

(The `-ub 512` prefill rates are not a timing record — two arms differ by 1.7× with the text and every memory
number unmoved, so something other than the headroom is in that rate.)

**What this says.**  The headroom knob alone does **not** reproduce the failure on this shape: at or below
1024 MiB the reserve is simply mapped into the arena (`mapped` 27 776 → 28 288 MiB) and the post-slab free
lands at **874 MiB** — where the largest outside allocation is still the 512 MiB probe (+97 MiB of library
workspaces), so it fits.  The 1536 arm only differs by leaving that 512 MiB reserve unmapped longer.

**Therefore the failing shape must contain something these arms do not.**  Candidates, in the order worth
testing (each is a *bigger* outside or reserved consumer, not a bigger prompt):

1. **a second context** — a `-md` draft / MTP head or the two-arm server: `reserve = headroom + aux`, and
   `INVARIANTS.md` r343 records the draft graph reserve asking **741 MiB in ONE allocation**;
2. **`llama-server` with `np > 1`** — several contexts and slots, so several graphs and compute buffers;
3. **`-ub 8192`** — the compute buffer and the FA staging widen with the ubatch (the arms here never exceed
   `wide_aux` 704 MiB);
4. **an f16 KV cache** instead of `q8_0` — 2× the KV, so less slack for everything else;
5. **a bigger/smaller quant than Q8_0** — the arena and the weights both move, and the free left over is what
   the probe draws on;
6. **`--fit` picking a large `-c`** with no explicit `-c` (measured: it picks `n_ctx = 262144`), which changes
   the KV and the reserve graph at once.

**What a failing run must capture** (so the next session starts with the answer, not a re-run):

```bash
make -C wip/vram-headroom-audit                 # once; needs gcc + the HIP headers are NOT needed
HIP_VISIBLE_DEVICES=0 MIN_KIB=512 FREE_HZ=25 \
  wip/vram-headroom-audit/run-audit.sh repro -- <the exact failing llama-cli/llama-server args> \
  > /tmp/repro.out 2>&1
wip/vram-headroom-audit/symbolize.py ~/.cache/rdna-boosts/allocaudit/repro.trace.tsv --min-mib 4 --stacks
grep -a 'ok=0' ~/.cache/rdna-boosts/allocaudit/repro.trace.tsv        # the allocation that was refused
tail -40 ~/.cache/rdna-boosts/allocaudit/repro.log                    # the abort's own message
```

The one line that matters is the **`ok=0` event**: it carries the size and the caller of the allocation the
driver refused.  If the run dies without any `ok=0` (an abort inside a graph capture, a kernel fault), then
`tail` of the `-lv 4` log plus the last few trace events is the evidence.

## 5c. The per-session growth question, on the real shape (`llama-server`, Flash-Next + MTP draft)

The maintainer's second report: with the current build, `GSQ-RCO-IQ3_S/runme` (Flash-Next 71 GiB, `-ncmoe 48`,
`-ub 8192`, `-c 204800`, `--spec-type draft-mtp`) runs at `GGML_CUDA_SLAB_HEADROOM_MIB=512` without crashing,
free VRAM falling to ~50 MiB as new prompts arrive — and the question is whether **that per-session
allocation is bounded**.  `run-server-audit.sh` (new, server mode) reproduces the shape and drives a request
series with `cache_prompt: false` so every request is a genuinely new session:

| req | tokens | free before | free after | wall |
|---:|---:|---:|---:|---:|
| 1 | 80 000 | 1212 MiB | **108** | 38 s |
| 2 | 8 192 | 108 | **42** | 4 s |
| 3 | 80 000 | 42 | **36** | 34 s |
| 4 | 16 384 | 36 | **36** | 6 s |

`ok=0` events: **none**.  A second series at headroom **256** MiB (8k/16k/32k/8k/16k/8k) also completed, ending
at **4 MiB free**.

**Answer: it is grow-to-max-then-flat, not a per-session leak — and the instrument names every step.**

* **VRAM, the two ratchets** (both one-shot, both retained, both outside the slab):
  * the workspace pool's high-water, **615.7 MiB**, built on the *first* prefill by
    `ggml_cuda_pool_leg::alloc`: `mul_mat_q` **236.3** MiB, `bf16_src1_cache_put` **168.0** MiB,
    `hc_combine_norm` **84.0** MiB, chunked-GDN **50.4** MiB, `qsa3_scratch` **67.3 + 33.6** MiB,
    `indexer_top_k` 8.7 MiB;
  * the FA staging arena, **16 → 66 MiB** in `fattn_stage_try_get`, then in ~2 MiB steps as `n_kv` grows.
* **Pinned HOST, which is what "eaten each new prompt" mostly was**: `llama_context::output_reserve`
  (~321 MiB), the gallocr's per-graph reservation (~400 MiB on a new `n_tokens`), and
  `llama_context::state_stage` (128 MiB per checkpoint save, `common_prompt_checkpoint::update_tgt`).
  Each is a **replace**, not an accumulation: `ggml_gallocr_reserve_n_impl` frees the existing buffer
  before reallocating it (`ggml/src/ggml-alloc.c`, the `realloc` branch) and `output_reserve` frees the
  previous output buffer.  The bound is therefore "the largest request this process has seen", not
  "the number of sessions".
* **Additive per SLOT (not per request)**, fixed at `--parallel 1`: the checkpoint set (32/slot, host),
  one `state_stage` buffer per slot, `--cache-ram`.

**Why 512 MiB now succeeds where it crashed a week ago — the ordering, and it is F1.**  On this shape the
512 MiB probe lands at t≈12.2 s while free is still 2078 MiB, and the arena/pool growth lands at
t≈13.1-13.5 s; everything after that runs on **~40 MiB** of slack.  Move the probe (or the priming
sizing) after the extension and the same run needs 512 MiB with 40 MiB available — a hard OOM with no
retry.  That is a *sequencing* difference, not a new leak, and it is consistent with "the rebase moved
something"; proving it needs the older build bisected (`TODO` if we take it).

**Two more measured items on this shape:**

* `SLAB_INIT ... reserve=2.34 GiB headroom=0.50 aux=1.85 size(VA)=22.25 mapped=20.38 va_spare=1.88` —
  the reserve is not lost, the arena extends into the VA spare (`mapped` 20.38 → 22.25 GiB).  A run that
  ends at **36 MiB** free is that extension having eaten everything; the headroom value only decides how
  much of it is available *earlier*.
* **The pool's 615.7 MiB is outside the slab even with `GGML_CUDA_POOL_WIDE` on**, because every one of
  those allocations happens **inside a graph capture** and the wide-band redirect refuses while a capture
  is active (a captured pointer must stay valid).  The census reads `pool_wide=0.0 MiB/0` — that is the
  fact, not a counter failure.  This is the largest identified, not-yet-slab-served consumer *we* own, and
  the design analogue of `narrow2` (a pinned region charged to the arena) is its home.
* `SLAB_WIDE_AUX dev=0 req=16.0 MiB refused: slab=1 wide_armed=0` — the first FA staging request of the
  first prefill runs before the band is armed, so it lands outside too.  Small, same class.

**Harness note:** a prompt body cannot be passed to `curl -d` above ~44k tokens — a single `argv` entry is
capped at 128 KiB (`MAX_ARG_STRLEN`), so `execve` fails and the request never reaches the server (it looks
like a fast "curl 126" in the series).  `run-server-audit.sh` writes the JSON body to a file and uses
`--data-binary @file`.

## 5d. The crash at 256 MiB + 80k, reproduced — the QSA3 scratch is the late allocation with no decline

The maintainer's gdb stack (`ggml_cuda_pool_leg::alloc` ← `qsa3_scratch<unsigned short>` ←
`ggml_cuda_flash_attn_qsa3` ← `ggml_cuda_graph_evaluate_and_capture`, `33.60 MiB`, aborted at
`ggml-cuda.cu:155` "ROCm error / out of memory") reproduces **deterministically** with the runme shape at
`GGML_CUDA_SLAB_HEADROOM_MIB=256` and an 80 000-token request:

| arm | result | failing allocation | prefill |
|---|---|---|---|
| h **256**, 80k | **ABORT** (`curl 52`, free → **0 MiB**) | **4.21 MiB** `hipMalloc` ← `pool_leg::alloc` ← `qsa3_scratch<int>` ← `flash_attn_qsa3` | 22 s (died) |
| h **256**, 80k, `GGML_CUDA_QSA3=0` | **pass** (free 58 MiB) | — | 45 s |
| h 512, 80k (earlier arm) | pass (free 36 MiB) | — | 38 s |

The refused size is irrelevant (4.21 MiB here, 33.60 MiB in theirs): once the slab has mapped the last byte
there is **no fail-soft at all** for an outside allocation. `ggml_cuda_device_malloc`'s error path says why —
"the arena cannot yield physical back to the driver" — and `pool_leg::alloc` `CUDA_CHECK`s the result, so
`ggml_abort`. The slab's own `SLAB_INIT` for that run: `mapped=20.62 GiB`, `va_spare=1.88 GiB`, and by the
time the first QSA3 prefill ran, `mapped` had reached the whole VA (`23040 MiB`) at `free=0`.

**The causal chain, in order:**

1. `GGML_CUDA_SLAB_HEADROOM_MIB` decides how much VA the slab leaves **unmapped** (`va_spare`) and how much
   it maps up front. Smaller headroom → more mapped up front → less slack left for anything that arrives
   late.
2. The QSA3 packed-prefill workspace (`qsa3_scratch<T>`, ~101 MiB across its two blocks on this shape) first
   asks the slab's **wide band** (`ggml_cuda_slab_wide_aux_alloc`), and the band answers
   `refused: slab=1 wide_armed=0` at the first prefill — the band arms *after* the first wide view exists.
3. So it falls back to `pool.alloc()`, i.e. a **pool growth**. The pool is a cache, so this only happens the
   first time a shape needs that block — but that first time is exactly a prefill after the slab extended.
4. A pool growth with 0 free bytes is a hard abort. There is no decline, no retry, no band.

**Why "the rebase moved it": the outcome is an ORDERING property, not a size property.**  At h=512 the same
80k request lives with **36 MiB** spare because the 33.6+67.3 MiB pool growths happened while 348/280 MiB were
still free; at h=256 the same growths arrive when free is 0. Any change that moves *when* the slab extends,
*when* the band arms, or *when* the first QSA3 op runs flips crash ↔ pass with no size change at all. That is
also why the crash felt "prompt-size dependent": a longer prompt is a later, larger QSA3 scratch.

**And the default is not arbitrary — this shape's outside demand is the default.** Measured on it:
`512 MiB probe + 97 MiB libraries (32 rocBLAS + 25 + 8 hipBLASLt + 32 llama's own workspace) + 615.7 MiB
pool high-water ≈ 1.22 GiB`, against the `free` the 1536 arm actually holds (~1.3 GiB). **The 1536 MiB
default is right-sized for this workload; 512 MiB works only while the ordering is lucky.**

**The pattern this violates is the delivery's own.** The FA staging arena declines when it cannot be served
(`fattn_stage_try_get` returns `nullptr` inside a capture and the caller takes the native K/V read). The
QSA3 RAII wrapper has no such hole; its comment (`fattn-qsa3.cu:793-800`) argues safety from *"requires
`q->ne[1] >= 128`, so this never runs in a captured decode or verify graph"* — but the stack shows it running
inside `ggml_cuda_graph_evaluate_and_capture`, and capture was never the real hazard: **a pool growth outside
the slab is**, and it has no decline path either way.

**Fix options (a delivery change; none written):**

1. *Surgical:* give `qsa3_scratch` the FA staging treatment — a null result rather than a forced pool growth,
   with `ggml_cuda_flash_attn_qsa3` declining to the generic `FLASH_ATTN_QSA` path
   (`GGML_CUDA_QSA3=0` is exactly that path, measured +18 % on the 80k prefill: 45 s vs 38 s).
2. *Design:* pre-reserve the wide-phase pool high-water inside the slab as a **pinned** region charged to the
   arena (the `narrow2` pattern), so the pool never needs the driver after the extension.  This also fixes
   the `pool_wide=0 MiB/0` finding in §5c — a capture or an unarmed band is not a reason to leave 615 MiB
   outside the slab.
3. *Blunt:* make `pool_leg::alloc` return `nullptr` instead of aborting under the slab — every caller would
   have to handle it, so it is the largest of the three.

**Workaround for a user today** (both measured): keep `GGML_CUDA_SLAB_HEADROOM_MIB >= 1024` on this shape
(1536 is the default and is what the demand actually is), or pair a low headroom with `GGML_CUDA_QSA3=0`.

## 6. So can it be managed instead of trusted?

Yes for everything llama.cpp allocates, and the answer splits cleanly:

| consumer | owner | managed today? | lever |
|---|---|---|---|
| weights, KV, compute buffer, expert arena | ours | **yes** — one `hipMemCreate` slab, movable boundary | `GGML_CUDA_SLAB_RESERVE_MIB`, `GGML_CUDA_SLAB_MIN_ARENA_MIB` |
| workspace pool (prefill temporaries) | ours | **yes** — wide-band redirect | `GGML_CUDA_POOL_WIDE`, `GGML_CUDA_POOL_CACHE_MB` |
| FA prefill staging arena | ours | **yes** (slab wide band), capped when the slab is active | `GGML_CUDA_FA_STAGE_MAX_MB`, `GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT` |
| H2D staging ring | ours | **yes** — derived region inside the slab | `GGML_SCHED_STAGE*` |
| 512 MiB H2D calibration probe | ours | **partly** — asks the slab, loses to the priming sizing (F1) | — (fix owed) |
| llama's rocBLAS workspace (32 MiB × streams) | ours | **no** — raw `cudaMalloc` (F4) | — (fix owed) |
| rocBLAS internal device memory | library | **yes, via the environment** (F2) | `ROCBLAS_DEVICE_MEMORY_SIZE`, `rocblas_set_device_memory_size` |
| hipBLASLt internals (25 + 8 MiB) | library | **no** (F3) — one-shot, bounded by shape | `HIPBLASLT_*` (no size knob) |
| any outside allocation | ours | **yes** — a floor at the choke point | `GGML_CUDA_MIN_FREE_MIB`, `GGML_CUDA_LOW_FREE_MIB` |

The honest summary: **no unbounded dependency remains** — the biggest unmanaged transient is a fixed 512 MiB
one-shot (F1) and the library's own is a fixed 65-97 MiB one-shot (F2/F3).  The number to trust is not
"1024-1536 MiB free" but "the largest outside allocation this shape makes", and that is now measurable per
configuration with the instrument in §2 rather than assumed.

## 7. Not done here (and why)

* **No fix.**  F1 and F4 are candidates; both touch code a block owns (`ggml-cuda-moe-cache-hooks.cu`,
  `common.cuh`) and a headroom/probe change is a delivery change with its own gate ladder.  Reported, not
  written.
* **No multi-device arm.**  This box has one dGPU (`hipGetDeviceCount` reads 1 under
  `HIP_VISIBLE_DEVICES=0`, 2 under `0,1` where device 1 is the iGPU).  The Meta all-reduce temp, the
  per-device headroom and the second-context 741 MiB allocation are cited from `INVARIANTS.md` r343 and
  `archive/work/slab-transient-absorption/`, not re-measured.  `run-audit.sh` and the sampler support N
  devices (per-device `F` lines and a `dev` field on every event) but that path is unexercised.
* **No timing claims.**  `FREE_HZ>0` adds a sampling thread; every number quoted is a prefill/decode rate
  from a run that had it on, so treat them as "within noise of each other", not as benchmarks.

## 8. Files

| file | what |
|---|---|
| `hipalloc-trace.c` / `Makefile` | the interposer (build: `make`) |
| `symbolize.py` | trace → named call sites, free-VRAM dip, per-op totals |
| `run-audit.sh` | one audited arm: preload + `GGML_CUDA_SLAB_STATS=1` + log + trace, prints the census |
| `run-server-audit.sh` | the same for `llama-server`, plus a request series (`PROMPTS="8192 16384 ..."`, `cache_prompt:false`) with the free-VRAM level before/after each request — the per-session ratchet test |
| `README.md` | this record |

Traces and logs live outside the repo (`~/.cache/rdna-boosts/allocaudit/`) because a `-lv 4` log is tens of
MiB; `run-audit.sh` recreates them.

## 9. Close-out (r710, 2026-12-31)

**Disposition of the findings.**

| finding | disposition |
|---|---|
| **F1** — 512 MiB H2D calibration probe outside the slab | **FIXED r710, block `0012`.** `ggml_backend_cuda_moe_cache_register()` now runs the cached probe while the slab exists and `moe_cache_pending()` is true — i.e. at table registration, before the priming sizing fills the arena free runs.  On the 35B-A3B Q8_0 `-ncmoe 40` arm the calibration line changes from `from cudaMalloc` to `from the slab arena`, the probe no longer appears as an outside `hipMalloc`, and the census `free_min` rises from 1036 MiB to 1312/1408 MiB; no arithmetic or text change (coherence `7e6229b260f6`, prefill-logit KLD 0.000000 / 100.000 %). |
| **F2** — rocBLAS internal device memory | **SHIPPED r496** as `GGML_CUDA_ROCBLAS_DEVMEM_MIB` (default 8, exported as `ROCBLAS_DEVICE_MEMORY_SIZE`; user export wins) plus `GGML_CUDA_CUBLAS_WS_MIB` for llama's own workspace. |
| **F3** — hipBLASLt internal 25 + 8 MiB | **ACCEPTED LIMITATION** — library-owned, one-shot, shape-gated, no size knob; bounded by the headroom default. |
| **F4** — llama's 32 MiB-per-stream rocBLAS workspace raw `cudaMalloc` | **SHIPPED r496** (`GGML_CUDA_CUBLAS_WS_MIB` default 8, `=0` restores 32). |
| **F5** — headroom default vs measured demand | **KEEP 1536/1664/1792 MiB default.** The sweep 1536→256 completed on the 1-card shape, but the default is sized for the recorded late transients (741 MiB second-context graph allocation, 400 MiB Meta all-reduce temp, draft/aux region), not for the 1-card staging probe. |
| **F6** — slab-transient campaign's pool/FA-staging work | **HOLDS** (pool high-water 0.4-8 MiB; FA staging slab-served; wide band pops observed). |
| **F7** — `--fit` margin vs slab headroom | **DOCUMENTED, no code change** — dense runs use `--fit-target` (1024 MiB base); host-expert runs add the arena estimate, so the two accounts are distinct. |

**§5c per-session growth (llama-server, Flash-Next + MTP).** The request series remains grow-to-max-then-flat,
not a per-session leak: the workspace pool's high-water and the FA staging arena grow once and stay flat; the
host-side pinned allocations (`output_reserve`, gallocr per-graph reservation, per-checkpoint `state_stage`)
replace rather than accumulate, so the bound is the largest request seen, not the number of sessions.

**§5d QSA3 scratch at headroom 256 + 80k.** Re-tested on the **r709** default-VMM build: a 1-device Flash-Next
GSQ-RCO-IQ3_S `-ncmoe 48 -c 204800 -b/-ub 4096 --spec-type draft-mtp` server request of 83 936 tokens
**completes** with `SLAB_STATS` `free_min=124 MiB` and `wide[... aux_refused=0]`; the wide band is armed before
the QSA3 workspace request and the VMM pool's failed growths fall back to the slab wide band rather than
aborting (`ggml_cuda_pool_vmm::alloc`'s fail-soft path).  The earlier `pool_leg` hard abort was not re-tested
on a legacy-pool build: `ggml_cuda_pool_leg::alloc` still has no OOM fail-soft, so on a non-VMM/pool-leg build
a low headroom still relies on `GGML_CUDA_SLAB_HEADROOM_MIB >= 1024` or `GGML_CUDA_QSA3=0`.  The small
first-prefill FA-staging refusal (`SLAB_WIDE_AUX ... req=16.0 MiB refused: slab=1 wide_armed=0`) remains a
16 MiB transient before the band is armed and is not the failure driver.
