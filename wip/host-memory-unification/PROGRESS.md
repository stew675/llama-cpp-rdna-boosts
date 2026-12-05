# `host-memory-unification` — dated progress record

The campaign's scope, rung order and hazards are in [`README.md`](README.md).  This file is the dated record
(newest first) of what was actually built and measured.  Nothing here is in `patches/`; every arm is a wip arm on
its own fork branch (see *Branches* below).

Revision track: `-wip`, its own (`AGENTS.md` → *Revisions*).  A delivery revision is only taken when this lands in
`patches/`, which is a block decision and is asked, never assumed.

## 261205.003 (r434-wip) — issue #434's follow-up: a real `-ncmoe 0` gains **+4.0 %** (not +6.5 %), the gain scales with hosted layers, and a qwen4 `-ncmoe 0` arm is **not** a zero-host-traffic arm — the PLE gather is the floor

The reporter retracted his own bisect: his launcher re-sized the expert offload at spawn and overrode `--n-cpu-moe`, so
the arms he reported as `-ncmoe 0` ran at **5** (MTP) and **2** (no MTP).  At a real 0, with the launched argv checked
per arm and one greedy hash across all 17 runs: the two-knob pair gains **+4.0 % warm** (144.0 -> 149.7 t/s, two
all-off passes within 0.6 t/s) and **+3.5 %** without MTP; single knobs are flat (`ZC=1` +0.9 % is the only one above
his noise); and the gain **scales with the hosted layers — +4.0 % / ~+6.5 % / ~+11 % at `-ncmoe` 0 / 2 / 5**.  He
withdraws the MTP-vs-no-MTP inference, so `README.md` §8's "one open question" is now answered in the direction of the
confound §8 itself named, and the commit message's `122 -> 129` is unverified.

**Why zero hosted experts is still not zero host traffic (the campaign's own angle, and it fits better than "a second
mechanism").**  A qwen4 model reads its `per_layer_token_embd` (**PLE** / Engram) table **on demand from host memory**,
and decode steps keep the per-row path — `gate-ple-advise-once.sh`'s default arm exists precisely because a box that
serves that table from VRAM makes the arm vacuous.  So the reporter's `-ncmoe 0` arm still pays a per-token host read
whose gathered rows must reach the device: a **constant floor** under the per-hosted-layer **slope**.  That is the same
mechanism this campaign's §8 wedge is about (the host-memory *shape*, and the D2H read direction that has no policy at
all today — U7), and it makes the residual a *placement* question rather than a new patch: repeat the A/B with
`-ot per_layer_token_embd.weight=ROCm0` (if the +4 % collapses, it is the PLE host read), or run the pair at
`-ncmoe 0` on a plain MoE with no PLE table as the negative control.  Neither arm has been run yet — it is owed, and it
is cheap.

**What this changes here: nothing technical, and one pin.**  The next rung order is unchanged (the `dio`+off baseline
distribution, the quantised ~65 us decode wait, the other boxes, and the PLE discriminator above, which is now the
cheapest open question in the campaign).  The pin: on any hosted-expert shape **pin `-ncmoe` and echo the launched argv
per arm** — a launcher, a router preset or `--fit`'s auto-sizing is a placement variable.  Records corrected in the same
change: `CONTRIBUTORS.md`'s @Radu0120 row (which also still claimed the diff was not staged), `README.md` §8 and §4, the
beta candidate's `README.md`/`BETA-TESTING.md` (they gain the PLE control arm), `INVARIANTS.md`'s issue-#434 entry
(item 6) and `WORKLOG.md` 261205.007.

## 261205.002 (r434-wip) — the pair is a DISTRIBUTION, not a pair: under a buffered read the lever is the ASYNC SUBMISSION (not the slot page's provenance), every driver-level probe is identical, and only the small latency-bound decode kernels move

Two jobs in this pass: name the mechanism on the "cleanest pair this campaign has produced" (`-lm dio` +
`LLAMA_LOAD_RING=owned` 15.1 versus `-lm dio` + `bounced` 12.2), and take the shape numbers to the other boxes.
The first job's **premise failed**: those two arms are not separated by a repeatable 2.9 t/s.  Re-running each
arm N times on the same box gives two overlapping distributions, and the pair the campaign should have quoted is a
different one — `-lm none` + `pool` (10.8, 9/9) against `-lm none` + `sync` (15.1, 5/5), which is deterministic
and differs in ONE thing: whether the loader's uploads are submitted asynchronously.

### The distribution (one arm per process, `/proc` + sysfs sampled, no `-lv` on a rate arm)

Dense 27B `Qwen3.8-27B-UD-Q4_K_XL`, `prose12.txt` (63 015 tokens), `--kv-window 8192`, `-n 64`, `-ub/-b 1024`,
`HIP_VISIBLE_DEVICES=0`, greedy, **text `sha=b9fb42a81e6f` in every arm of this table**.  `n` counts runs; a run is
"healthy" at >= 14.5 t/s (the two classes are 15.1 and 10.8-13.5, never in between).

| `-lm` | ring pages / upload | n | runs (t/s) | healthy |
|---|---|---|---:|---:|
| `dio` | — no ring (blocking, whole tensor) | 2 | 15.1, 15.1 | 2/2 |
| `dio` | owned / blocking per chunk (`sync`) | 1 | 15.1 | 1/1 |
| `dio` | **driver pool / async** | 5 | 10.8, 10.8, 10.8, 10.8, 10.9 | **0/5** |
| `dio` | pageable / async | 4 | 10.8, 10.8, 12.4, 13.1 | **0/4** |
| `dio` | **owned / async (U1)** | 8 | 10.8, 13.5, 15.1, 15.1, 15.1, 15.1, 15.1, 15.1 | 6/8 |
| `dio` | owned / async, CPU-bounced slot (`bounced`) | 7 | 12.2, 12.7, 13.2, 15.1, 15.1, 15.1, 15.1 | 4/7 |
| `none` | — no ring (blocking, whole tensor) | 3 | 15.1, 15.1, 15.1 | 3/3 |
| `none` | owned / **blocking** per chunk (`sync`) | 5 | 15.1 x 5 | **5/5** |
| `none` | owned / async → **waited immediately** (`syncstream`) | 3 | 10.8, 10.8, 10.9 | **0/3** |
| `none` | **owned / async** | 3 | 10.8, 10.8, 10.9 | **0/3** |
| `none` | driver pool / async | 9 | 10.8 x 7, 10.9 x 2 | **0/9** |
| `none` | pageable / async | 3 | 10.8 x 3 | **0/3** |
| `none` | owned / async, CPU-bounced slot | 2 | 10.8, 10.8 | **0/2** |
| `none` | ring built and freed unused (`spare`) | 1 | 15.1 | 1/1 |
| `none` | **default staging (CPU buft) + no ring** (`LLAMA_LOAD_ANON_MLOCK=0`, the pre-r421 path) | 1 | 10.8 | **0/1** |

### What it says (and what it corrects)

1. **The `dio` owned-vs-bounced pair is not a measurement.**  6/8 against 4/7 healthy is not a difference
   (Fisher p ~ 0.6): the archived "15.1 versus 12.2" was one sample from each of two overlapping distributions.
   Quote `n` and the class counts for these arms, or the number is noise.  **`261205.001` item 3 is withdrawn**:
   a userspace memcpy into the slot does not, by itself, cost the rate — see item 3 below for what does.
2. **Under `-lm dio` the SHAPE is still a real axis**, and it is the part of `261205.001` that survives: a ring
   from the driver's pool is **0/5**, a pageable ring **0/4**, and an owned registered ring **6/8** healthy, i.e.
   the driver pool is not merely "worse on average", it is never healthy in this configuration.  So the promotion
   target (an owned ring, windowed `-lm dio` only) keeps its justification, and it gains a better one than "the
   pages win": the shapes the delivery could otherwise use for a ring are the ones that lose.
3. **Under a buffered read the lever is the ASYNCHRONOUS SUBMISSION, not the pages.**
   `sync` (our owned pages, **blocking** `ggml_backend_tensor_set` per chunk) reads **15.1 five times out of five**
   while `owned` (the same pages, `set_tensor_async` + event) reads **10.8 three times out of three**, and
   `syncstream` (same pages, async but waited for immediately) is also **0/3**.  So under `-lm none` the trigger is
   the ring's async submit path itself — its pages, its overlap and its API asynchrony are all excluded as the
   variable — and page provenance is not the separator there.  Under `dio` a buffered-read artefact cannot be the
   explanation either (the reads are O_DIRECT); what separates `dio` shapes is the *allocation* (item 2).
   The pre-r421 default staging (`LLAMA_LOAD_ANON_MLOCK=0`: a pageable CPU-buft staging block, no ring, blocking
   whole-tensor upload) reads 10.8 as well, so "blocking" alone is not the cure — blocking **over locked pages** is.
   So the rule is a pair, not a single variable: *pageable source pages* OR an *async submit* each cost the staged
   decode ~28 %, and neither is the transport's speed (see item 5).
4. **The r434 re-base changes none of it.**  After rebasing the fork tree onto r434 (base `81a22ceb7`, canonical tip
   `79a21bc99`, tree `8e6694368`, blocks `0012`/`0015` amended by issue #435's residency fit check) the key arms
   re-read: `dio`+owned 13.4 / 15.1, `dio`+off 15.1, `none`+pool 10.8, `none`+off 15.1, `none`+sync 15.1, and the
   text is still `sha=b9fb42a81e6f`.  The loader's new residency rule does not touch this path.
5. **The transport is NOT slower in the penalised arm** (this is the copy engine's own answer, and it refutes the
   coherency/DMA-source hypothesis outright).  `rocprofv3 --kernel-trace --memory-copy-trace` on the deterministic
   buffered pair (`none`+pool, 10.5 t/s under the profiler, against `none`+sync, 14.2): **8 262 memory copies in
   both arms**, mean 613 us (pool) against 619 us (sync), median 148 against 156 — the same copies, the same
   durations, load phase and decode phase alike.  What moves is the **compute** side, decode only: kernel busy over
   the decode window 3 823 ms against 2 822 ms, and the *copy engine's* busy time is identical (4 203 against
   4 212 ms), so the archived engine-level "hidden fraction" moves as a **consequence** (54.3 % hidden against
   64.6 %) and must not be read as the cause.

### The mechanism is not in the driver's command stream — every probe is identical

| probe | result |
|---|---|
| `strace -f -tt -e trace=ioctl`, whole run, both arms (`logs/strace-none-{pool,sync}.txt`) | **the request set is identical and so are the per-unit-of-work counts** — `AMDGEM_CS` 575/448/448/446 in both, `ALLOC_MEMORY_OF_GPU` 2185 against 2179, `MAP_MEMORY_TO_GPU` 1154 against 1148.  The only difference is the *number* of `WAIT_EVENTS`/`SET_EVENT` calls, which scales with how many tokens fit in the window (30-32 per token in both).  The load phase (seconds 0-2) is line-for-line the same shape.  **The ioctl diff is empty of any qualitative difference.** |
| KFD per-process (`/sys/kernel/debug/kfd/proc/<pid>/`, `sudo`, sampled during decode) | still only `pasid_*` queue ids — no `stats`, no faults, no `evicted_ms` on this kernel.  Reproduces §S3.8; there is no KFD-side evidence to read here. |
| the kernel journal (`dmesg`) over a penalised run | **no GPU page fault, no retry, no new line at all** (+0 lines).  The 28801 s fault burst in the log is hours old and unrelated. |
| clocks (`amdgpu_pm_info`, 1 s sampling, `CLOCK_PCI=0000:03:00.0`) | **not a clock state**: at decode the penalised arm reads mclk 1258 / sclk 3451 and the healthy one mclk 1258 / sclk 3245 — the *faster* arm has the lower sclk. |
| placement (`/proc` + sysfs every 1-2 s, `amdgpu_gem_info`, `amdgpu_vm_info`) | identical: anonhuge 2 162 688 kB and VmLck 2 162 688 kB, GTT 1 918 906 368 B, VRAM ~18.5 GB, the same BO census to within one 4 KiB BO. |
| `GGML_CUDA_ASYNC_INPUT=0` (the delivery's async graph-input ring, the second stream) | **8-9 → 10.8 / 15.1: it moves nothing in either arm**, so the extra stream/queue topology is not the lever. |

So the mechanism is below the call line in a way that leaves **no** driver-visible trace here: same ioctls, same
copies, same extents, same clocks, same page fingerprint.  The one thing that does move is the shape of the kernel
time, and it is sharply localised:

| kernel family (decode window, median us per dispatch) | pool (10.5) | sync (14.2) | ratio |
|---|---:|---:|---:|
| `quantize_q8_1<float>` gx=17408 | 64.0 | 4.6 | **13.9x** |
| `fwht_cuda<64,float,false>` gx=768 | 63.4 | 4.4 | **14.4x** |
| `unary_gated_q8_1_op_kernel` gx=6144 | 65.7 | 4.7 | **13.9x** |
| `gdn_conv_direct_kernel<true,128,true>` | 65.6 | 5.5 | **12.0x** |
| `ssm_gate_beta_fused_q8_0<1,1>` | 65.5 | 9.8 | **6.7x** |
| `gated_delta_net_cuda<128,...>` | 65.4 | 15.6 | **4.2x** |
| `mul_mat_vec_q_ksplit< gx=557088` (the GEMV band) | 183.2 | 160.1 | 1.14 |
| `flash_attn_ext_f16<256,256,4,8,...>` | 266.6 | 284.7 | 0.94 |

**A whole class of small, latency-bound kernels takes a quantised ~64-66 us instead of its natural 4-16 us, while
the GEMV band and attention are untouched and the prefill is identical in both arms** (28 t/s of prefill rate
difference: 969 against 966).  A fixed duration that lands on every instance of a *small-grid* kernel is a wait,
not work — and it is the decode-only, small-kernel class the archived §S3.7 localised the loss to from the other
direction.  Naming what the wait is on is the next arm, and the profiles in `logs/traces-*.txt` are the instrument
that can see it (`arms/compare-decode.py`, `arms/trace-arm.sh`).

**One fingerprint, not a cause:** the two arms also assign the decode stream to different KFD `Queue_Id`s (compute
on queue 1 against queue 3/4) and in the *healthy* arm the ~65 us quantum lands on the other stream's
`ggml_cuda_ain_batch_kernel` instead (65.2 against 6.5 us).  The quantised stall exists in both arms; which stream
it is attributed to moves.  Do not read the queue id as the lever — `GGML_CUDA_ASYNC_INPUT=0` above tests exactly
that and moves nothing.

### The other boxes

| box | arch / link | result |
|---|---|---|
| this box | gfx1201, PCIe 5.0 **x8**, 1 card | the table above |
| `radix` | gfx1201, **x16** | **not measurable — a production `llama-server` is resident on the card** (slot proxy on :8033, Qwen4-35B-A3B, `--kv-window 102400`).  A second session also re-cut its `rdna-boosts` chain to r434 at 10:04 while a build of ours was running, so that build failed on a tree that moved under it; the tree was left on the canonical r434 chain and nothing was measured.  A rate taken beside a live server would be meaningless anyway. |
| `fingon` | gfx1100 | **not measured — another session was mid-experiment on the same checkout and build dir** (an IQ3_S MMVQ row patch, uncommitted, plus its own `cmake --build`).  Its build was racing ours in one build dir, so **our build was stopped** rather than corrupt it; the branch it left there is `wip/host-mem-own-ring` (r433-based at that point, the patch applied, unbuilt) and its working tree still carries that session's own edit — untangle before measuring, and re-cut it on r434 first. |
| `halo` | gfx1151 (Strix Halo APU) | **measured, and the loader shape is INERT: `dio`+owned 10.4, `dio`+bounced 10.4, `dio`+off 10.4 t/s, one text (`sha=5148c69c094d`, 282 chars) in all three.**  There is no PCIe link and no separate VRAM, so the question this campaign asks does not exist on the APU — a per-platform answer, and it is the answer that says "do not gate anything on an APU".  The box then dropped off the network mid-batch, so the `none` anchors there are still owed. |

### U2 — load wall time, buffered modes (owed item 3 of `261205.001`)

Cold file cache per arm (`sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`), `-lv 4` (a load-time arm, not a
rate arm), `-n 1`, the same 17.5 GB read.  `load_s` is the `server_run_i: model loaded` timestamp, the only clock in
the log — a **rate** arm has no timestamps at all (it is a `-lv`-less run), which is why the harness's `load_s=`
reads `?` there; that is a harness limit, not a missing measurement.

| `-lm none` (buffered), 2 runs each | load_s |
|---|---:|
| `off` — no ring, blocking whole tensor | 4.61 / 5.79 |
| `pool` — driver pool / async | 4.81 / 4.81 |
| `owned` — our pages / async | 4.78 / 4.81 |
| `pageable` — malloc / async | 4.93 / 4.92 |
| `sync` — our pages / blocking per chunk | 4.93 / 4.95 |
| `bounced` — our pages, CPU-copied / async | 4.85 / 4.83 |
| `spare` — ring built and **freed unused** | **5.82 / 5.78** |

and, with the same yardstick, `-lm dio` re-measured for calibration: owned **4.70 / 4.72**, no ring **5.71 / 5.72**.

1. **Buffered: the ring buys nothing.**  4.8 s against 4.6-5.8 s of no-ring spread, with a *decode* penalty
   attached to every async shape: the buffered read is the bottleneck and the uploads hide behind it.  So there is
   no trade to make here — no ring, blocking, is right on both axes, which is what today's windowed default
   already does.
2. **The ring's construction is not free**: `spare` (built and freed unused, then the ordinary whole-tensor path)
   is **~1.1 s slower than no ring at all**, reproducing the "`hipHostMalloc` is not free" comment in the tree.
3. **The `dio` numbers in `261205.001` are on a different clock, not a different result.**  The same arms read
   4.70/5.71 here against the recorded 3.30/4.35 — a constant **+1.40 s** offset (context + KV stage-mirror setup,
   which the `model loaded` timestamp includes and a pure `t_load_ms` would not), while the ring's **~1.0 s** win
   reproduces exactly.  Quote the delta, not the absolute.

### Owed (next session, in order)

1. **The baseline distribution under `dio`**: `dio`+off is n=2, both 15.1.  Until it is n>=8 the *intermittent*
   penalty (`owned` dips to 10.8/13.5) cannot be attributed to the ring or to the tree — and the promotion target's
   "no decode risk" line depends on that answer.
2. **What the ~65 us wait is on.**  The instrument that can see it is the one that produced the table above; the
   next arm should read *which resource* the small kernels wait for (an instruction-trace or a `rocprofv3
   --kernel-trace` with the `SPI`/wave counters, or a `test-backend-ops perf` on one of the six kernels at its
   decode shape, which is an op-level instrument and does not need the 63 k prompt).
3. **`fingon` (gfx1100) and `radix` (x16) when they are free** — the shape conclusion is per platform and per link
   and has exactly one cross-box point so far (`halo`, where it is inert).
4. **The `none` anchors on `halo`** when the box is back: the APU answer above is a three-arm `dio` one.
5. `LLAMA_LOAD_RING` stays wip-only (`ENVIRONMENT.md`/`DIAGNOSTIC.md` owe nothing until something lands).

Record: this entry; the runs are `logs/27b-*` and `logs/r434-*` (one log + one sample file per arm), the traced
pairs are `logs/trace-none-{pool,sync}.log` with their summaries in `logs/traces-*.txt` (the CSVs are ~75 MB and
were pruned from `~/.cache/rdna-boosts/hmu-traces`, reproducible from `arms/trace-arm.sh`), the ioctl logs are
`logs/strace-none-{pool,sync}.txt`, the KFD sample is `logs/kfd-none-pool.kfd`, the clock series are
`logs/*-clk1.clocks`, the placement dumps are `logs/{gem,vm}-{pool,sync}.txt`.  The `halo` arm logs are on that
box (`~/hmu-root/wip/host-memory-unification/logs/halo-*`) and were not copied here — it went off the network
between the third and fourth arm; the three values are in the table above.  The wip patch
(`arms/0001-own-ring.patch`) applies **strictly to the r434 tree** (`81a22ceb7` + the 20 default blocks) and that is
the tree every number in this entry was measured on.

## 261205.001 (r433-wip) — U1 built: the async-upload ring on pages WE own. **It passes under `-lm dio` and fails under `-lm none`, and the difference is the SLOT PAGE'S PROVENANCE, not its shape**

> **Superseded in part by 261205.002** (same day, next pass): this entry quotes ONE run per arm, and the
> `-lm dio` owned/bounced pair it rests on turned out to be two overlapping distributions (6/8 against 4/7
> healthy — not a difference).  What survives: the buffered (`-lm none`) class split and the driver-pool/pageable
> vs owned split under `dio`.  What does not: **item 3's "the slot page's provenance is the separating variable"**
> — under a buffered read the variable is the *asynchronous submission* (`sync` on the same owned pages reads
> 15.1 five times out of five).  Read 261205.002 for the distributions and the driver-level probes.

### What was built

The r421 seed arm (`LLAMA_LOAD_ANON_MLOCK`, block `0012`) proves *"own the pages, upload synchronously"* — it
drops the loader's async-upload ring because the ring came from the driver's pinned pool, which is the shape the
arm exists to avoid.  U1's question was the one the seed leaves open: *"own the pages AND keep the async upload"*.
If that keeps the healthy decode, one host allocator is real; if it does not, the registration itself is poison.

The design is **the shape is a buffer type, not a new allocation API** (the delivery already expresses "where does
this memory live" that way):

```
ggml-backend.h
    enum ggml_backend_host_shape { GGML_BACKEND_HOST_SHAPE_DRIVER, GGML_BACKEND_HOST_SHAPE_OWNED };
    ggml_backend_dev_host_buffer_type_shape(dev, shape)   // one policy entry point
    ggml_backend_dev_host_buffer_type_owned(dev)          // == shape(dev, OWNED)
ggml-backend-impl.h
    /* (optional) */ ggml_backend_buffer_type_t (*get_host_buffer_type_owned)(ggml_backend_dev_t dev);
ggml-cuda.cu
    ROCm_HostOwned: anon mmap + MADV_HUGEPAGE + mlock + cudaHostRegister(Portable|Mapped), per device,
                   wrapped in `ggml_backend_cpu_buffer_from_ptr` exactly like `ROCm_Host`, freed by
                   cudaHostUnregister + munlock + munmap.  POSIX only (Windows answers NULL).
                   An allocation whose `cudaHostGetDevicePointer` ALIAS differs from the host pointer is REFUSED
                   (this type publishes one address; a second one must not appear silently).
src/llama-model-loader.cpp
    LLAMA_LOAD_RING = off | pool | owned | pageable | sync | syncstream | bounced | spare   (wip arm)
```

`DRIVER` is `get_host_buffer_type` (today's shape) and `OWNED` is the new one, so a backend without it answers NULL
and the caller keeps today's path.  The default is **today's shipped behaviour in both directions**: `off` when
`LLAMA_LOAD_ANON_MLOCK` is on (which a windowed run implies), `pool` otherwise.

The `LLAMA_LOAD_RING` values past `owned` are the *diagnostic* arms this session needed to tell the candidate
mechanisms apart, and they are the reason the result below is readable at all:

| arm | reads into | uploads with | isolates |
|---|---|---|---|
| `off` | whole-tensor staging | blocking `ggml_backend_tensor_set` | the r421 seed (no ring) |
| `pool` | driver-pool slot | `set_tensor_async` + event | the shipped pre-r421 ring |
| `owned` | our anon+mlock+registered slot | `set_tensor_async` + event | **U1** |
| `pageable` | `malloc` slot | `set_tensor_async` + event | pages vs transport |
| `sync` | our owned slot | **blocking** per chunk | asynchronous submission vs everything else |
| `syncstream` | our owned slot | async, waited **immediately** | the API's asynchrony vs its overlap |
| `bounced` | our owned slot, **CPU-copied** into it | async | the slot page's **provenance** (CPU-written vs device-written) |
| `spare` | driver-pool ring built and **freed unused** | nothing | the ring's construction vs its copies |

### The measurement (the §4 recipe; one arm per process, never two at once)

Dense 27B `Qwen3.8-27B-UD-Q4_K_XL`, `prose12.txt` (63 015 tokens), `--kv-window 8192`, `-n 64`, `-ub/-b 1024`,
`HIP_VISIBLE_DEVICES=0` (one R9700, gfx1201, PCIe 5.0 **x8** on this box), greedy, no `-lv` on a rate arm.
**Text `sha=b9fb42a81e6f` (246 chars) in every arm below** — a loader change alters which bytes reach the GPU, so
this is the arm that says it altered none.

| `-lm` | ring pages | upload | decode t/s | run 2 |
|---|---|---|---:|---:|
| `mmap` | — (no ring) | — | **15.1** | 15.1 |
| `none` | — (`off`) | blocking, whole tensor | **15.1** | 15.1 |
| `none` | driver pool | async | 10.8 | 10.9 |
| `none` | **owned** | async | **10.9** | 10.9 |
| `none` | pageable | async | 10.8 | |
| `none` | owned, 64 MiB slots (`LLAMA_LOAD_STAGE_MB=64`) | async | 10.8 | |
| `none` | owned | blocking per chunk | **15.1** | |
| `none` | owned | async, waited immediately | 10.9 | |
| `none` | driver pool built+freed, unused (`spare`) | — | **15.1** | |
| `dio` | — (`off`) | blocking, whole tensor | **15.1** | |
| `dio` | **owned** | async | **15.1** | |
| `dio` | owned | blocking per chunk | **15.1** | |
| `dio` | pageable | async | 13.1 | |
| `dio` | driver pool | async | 10.9 | |
| `dio` | owned, **CPU-bounced slot** | async | **12.2** | |

Resident control (no `--kv-window`, so no stage at all): `-lm none` + async pool ring **27.6**, `-lm none` + no
ring **27.7**.  So the penalty needs the staged window; with the KV resident the load shape does not matter, which
reproduces the archive's stage-off 2x2 (`PROGRESS.md` §S3.8: 539.8 vs 539.7 ms).

### What it says

1. **U1 PASSES in the shipping windowed configuration (`-lm dio`).**  Owned + async reads **15.1**, the same as
   the seed arm and `mmap`, while the driver's pool reads 10.9 and a pageable ring 13.1.  So "own the pages AND
   keep the async upload" is real, and one host allocator is not refuted.
2. **It FAILS under a buffered read (`-lm none`).**  There, every async shape reads 10.8-10.9 — driver pool,
   pageable, owned, and owned with 16x larger slots.  Only *blocking* uploads recover the rate (15.1), and so does
   merely constructing and freeing the ring without using it.  So the trigger under `-lm none` is the asynchronous
   submission itself, on any pages.
3. **The variable that separates the two configurations is the slot page's PROVENANCE.**  `dio` + owned + a
   userspace `memcpy` into the slot (so the CPU, not the device, wrote the pages being DMA'd) reads **12.2** —
   between healthy and worst, with the same pages, the same `O_DIRECT` read, the same async API, and one extra
   `memcpy`.  A **buffered `pread` makes the kernel write every slot page**, which is why `-lm none` sits at the
   saturated end for all three shapes.  This is the campaign's first *named* variable below the call line
   (README §6 said the cause was unnamed; it is now named one level down: **a CPU-dirtied host page used as the
   source of an asynchronous H2D copy**).
4. **The shape is a second, independent axis under `dio`**: device-written slots read 15.1 (owned) against 10.9
   (driver pool) with pageable at 13.1.  The driver's pinned pool is the worst of the three — which is the one
   part of the archived §S3.9 conclusion that survives intact.
5. **Load wall time** (`-lm dio`, 17.5 GB, the `load_s` in the logs; 3 runs each where marked): owned **3.30 /
   3.30 / 3.30 s**, driver pool 3.33 / 3.33 / 3.37, pageable 3.88 / 3.89, blocking-on-owned 3.89 / 3.90 / 3.89,
   no ring 4.35 / 4.36 / 4.35, `mmap` 1.91.  So the async ring is worth **~0.6 s** over blocking and **~1.05 s**
   over no-ring on this box, and the owned shape keeps all of it.
6. **What the delivery should do with it.**  Today's windowed run implies `LLAMA_LOAD_ANON_MLOCK=1`, i.e. no ring:
   healthy decode, 4.35 s load.  `LLAMA_LOAD_RING=owned` under `-lm dio` gives the **same 15.1 decode and 3.30 s
   load** — a free 1.05 s, no decode risk on this configuration.  That is the promotion candidate, and it is a
   block-`0012` amendment, i.e. the maintainer's decision (README §7).  It must NOT be turned on for a *buffered*
   `-lm none` run: there it is a 28 % staged-decode loss (item 2).
7. **Not the lever**: the campaign's §0 sentence attributed the 50 % to "the loader's host staging allocation".
   The staging *shape* is now measured not to be the cause under either read mode; the r421 seed arm changed two
   things at once (staging pages AND dropped the ring) and the archive credited the pages.  U3-U5 (the allocator,
   the `ROCm_Host` tensors, the lazy reader) keep their other reasons — load cost, consistency, one census — but
   they are not this defect's fix, and README §0/§5 have been corrected to say so.

### Decision recorded (the maintainer, 2026-12-05) — the promotion TARGET, not a promotion

**The target is confirmed: the windowed `-lm dio` path is where the owned ring ships** (`LLAMA_LOAD_RING=owned`, i.e.
`GGML_BACKEND_HOST_SHAPE_OWNED` for the loader's upload ring, default-on for that configuration and nowhere else).
It is recorded here as the campaign's promotion target; **nothing is cut, applied or moved into `patches/` until the
campaign's investigations finish** — the follow-up sessions (the mechanism, the other two boxes, the buffered load
times) are what say whether the target survives contact with `fingon`/`gfx1151`/the x16 box, and a promotion is a
release with its own gate ladder.  When it comes, its home is **a block-`0012` amendment** (folded into the loader
block, no new block number): the change spans files the layer set already owns — `src/llama-model-loader.cpp`
(block `0012`'s own), `ggml/src/ggml-cuda/ggml-cuda.cu` (first added by `0001`), and
`ggml/include/ggml-backend.h` / `ggml/src/ggml-backend-impl.h` / `ggml/src/ggml-backend.cpp` (`0000`/`0001`) — so it
is a set of hunks added to files earlier blocks own, which is what a LAYER block is allowed to do (`AGENTS.md` →
*Block numbering*; the closure check reads 0 as long as no earlier block's symbol is used).

### What is owed (next session, in order)

1. **Name the mechanism at the driver level**, on the cleanest pair this session produced: `-lm dio` + owned
   (15.1) against `-lm dio` + bounced (12.2).  One userspace `memcpy` separates them, with no API, page-shape or
   read-pattern difference — a far better instrument than the archive's `mmap` vs `none` pair.  Tools: the
   archived `lm/overlap.py` engine-level point (expect the copy engine's hidden fraction to move), `strace -f -e
   trace=ioctl` over the load, and the KFD per-process dir (which exposes no `evicted_ms` here —
   `adaptive-kv-stream-comparison/PROGRESS.md` §S3.8).
2. **The windowed `-lm dio` arms on `fingon` (gfx1100) and `halo` (gfx1151)**, because a shape number is per
   platform and per link and this box is x8 (the x16 box `radix` exists for comparison).  Kill switch: none needed
   — the arm is an env var.
3. **U2 completed for the remaining modes** (a buffered load's wall time per shape; the O_DIRECT numbers above are
   the ones the shipping windowed config uses).
4. The `LLAMA_LOAD_RING` string becomes `DIAGNOSTIC.md` §… rows only if the promotion lands; today it is wip-only
   (`ENVIRONMENT.md`/`DIAGNOSTIC.md` owe nothing while this is not in `patches/`).

### Branches

| what | where |
|---|---|
| the wip tree | fork `~/llama.cpp`, branch `wip/host-mem-own-ring` — **re-cut on the r434 tree** (`81a22ceb7` + the 20 default blocks = canonical tip `79a21bc99`, tree `8e6694368`) + `arms/0001-own-ring.patch`.  The r433-based chain it replaced is kept as `wip/host-mem-own-ring-r433`; the fork's `rdna-boosts` was **not** touched (the r434 chain was built on a wip branch, `RDNA_BRANCH=wip/host-mem-own-ring scripts/apply-all.sh`) |
| the campaign record | this repo, branch `wip/host-memory-unification` (rebased onto `origin/main` `099194c9`) |
| the harness | [`arms/run-arm.sh`](arms/run-arm.sh) (one arm per process, /proc + sysfs + optional clock sampling, rates + text hash + `load_s`), [`arms/trace-arm.sh`](arms/trace-arm.sh) (the same arm under `rocprofv3 --kernel-trace --memory-copy-trace`), [`arms/compare-decode.py`](arms/compare-decode.py) (two traces, per-kernel count/median/ratio over the decode window), [`arms/kfdstat.sh`](arms/kfdstat.sh) (the archived KFD sampler, log path redirected) |

Never applied to `patches/` and never to the fork's `rdna-boosts` from here (README §7).
