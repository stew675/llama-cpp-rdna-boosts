# `beta/host-moe-doorbell`: CPU-expert decode without the per-layer round trip, with expert placement in VRAM

**In one sentence:** with `GGML_CUDA_HOST_MOE=1`, a routed `MUL_MAT_ID` whose expert bank sits in a plain CPU buffer
stays on the GPU stream.  A captured kernel stages the activations in pinned memory and rings a doorbell, a CPU
thread computes the misses, and a second captured kernel waits for the result on the GPU.  The decode token is
**one GPU graph with no host synchronize**.  With a placement map (`GGML_CUDA_HOST_MOE_RESIDENT`), the hottest experts
of every host layer also get a VRAM copy that follows the routing (dynamic placement), so most expert reads never
reach the CPU.

> **2026-12-14: prompt-read fix** (cold-start page faults; see *A/B*): QFN cold 2048-token read 412 -> 834 t/s, logits
> identical at widths 1/4/256/512.
>
> **Status (2026-12-13): beta candidate, RE-CUT against r513** (`v19-8e821c729-r513`, tree `ba30d475`; r513 smoke 2026-12-13 vs the r509 cut: identical decode text, draft acceptance and image fingerprint, same speed; r509 checks 2026-12-13, all seven candidates stacked, QFN: KLD gate vs the r473 cut 0 at widths 1/4/256/512 (placement and doorbell-only arms, explicit and companion defaults; run on `752d4ccb9`, before the guard-only audit fixups), then on the final tree: decode text md5 `b315f659`, wide-read fingerprint `bc428b8b` and image fingerprint `e4590df507bd` all equal to the r473 cut; no agentic pass on r509; this candidate is what those checks exercise).  Earlier: re-cut against r473 on 2026-12-10 (`v19-8e821c729-r473`, tree `857a9298`).  **KLD
> gate and decode A/B passed on r473 (2026-12-11), and so did an agentic pass on r473 (2026-12-11, below).**  Unless a number says
> r473, it was measured on the dev commits named next to it (r419/r437/r462 cuts of the same code).  r473 gate (QFN,
> fixed map, vs the r462 dev build `6d259ecad`): KLD 0 and the same top token at widths 1/4/256/512, static placement
> and doorbell-only, with every variable explicit and with the companion defaults (bit-identical PPL).  Decode, MTP
> verify: 34.3 vs 35.4 ms/step; prompt reads 32-8192 equal within noise.  Greedy text with MTP off is identical; with
> MTP on it differs, because r473's block 0013 turns `LLAMA_MTP_DEV_ROWS` on by default (an upstream correctness fix for the
> host-row ingest; why different drafts change the text was not measured; `=0` reproduces r462's text and drafts exactly).  Since the
> r419 cut, this candidate also carries expert placement (static and dynamic), the RAM tier, the shared expert
> inside the CPU wait, the companion defaults, and the Linux-only guard (HIP on Windows compiled none of this before).  Default **off**: with the switch unset, the doorbell code is
> inert (two exceptions, both outside the switch, are listed under *Not behind the switch*).  Contributed by
> Andrew Ward (GitHub `ioctlLR`), the patches' author.  Nothing here is part of `patches/`, `release.json` or
> `rdna-boosts-all.patch`.  Where it lands on promotion is the maintainer's decision; it is not asked for here.

## Files

| file | what | sha256 |
|---|---|---|
| `host-moe-doorbell.patch` | **the candidate**: doorbell path, scheduler hook, gate+up pair, stall fix, host-expert preload, static and dynamic placement, RAM tier, many-block staging copy, routed-only bank fills, skip-empty posts, thread pinning, shared expert inside the CPU wait + single poller, MWAITX dispatcher wait, companion defaults (now incl. `GPU_PINNED_MIN_XFER_SIZE`).  16 files, +2760/−5 | `d5a26c2adde78934274e954fdc8d95331ff8067c8a42b6115632f799295b587c` |
| `loader-host-buft-0.patch` | **a delivery-level fix it carries** (sorts after the candidate): `LLAMA_TENSOR_HOST_BUFT=0` also skips the `-sm layer` host-expert redirect.  1 file, +7/−5.  At promotion it goes to the loader's owning block, or is dropped if the maintainer prefers another spelling | `8528cd795340493898261f94ab594f59488038100f99f38d93be6054bf409f2a` |
| `doorbell_test.hip` | standalone probe for `BETA-TESTING.md` step 0 | — |

`git am` of both files on the r513 tip (`4dcf295bd`) gives tree **`5db3626ce6c9791994d9405a72452b6db8fef0df`**
(candidate alone: `0a2a7c5b`).  `apply-all.sh --include-beta` on base `8e821c729` applies all seven candidates and
gives **`30dae08e1db5dcff7e6bf977da57ed6d8eb72d9b`** (verified on a fresh checkout, 2026-12-14, after the prompt-read fix).  Each candidate
also applies on its own.

## Why

`-ncmoe N` with experts in RAM is how a model larger than VRAM runs without a 36 GiB pinned arena.  At decode
widths the delivery runs those `MUL_MAT_ID`s as a **CPU split**: per host layer the host synchronizes the GPU,
copies activations out, computes, copies back and launches the next split (~68 splits per token on
Qwen3.8-Flash-Next).  The doorbell keeps the graph whole.  The CPU side then runs at its DRAM bandwidth floor
(~60-64 GB/s of a measured 67-71 GB/s on the reference box), so the remaining lever is fewer bytes from RAM.
Placement provides that: VRAM that `-ncmoe` would leave idle holds the experts the routing actually uses.

## How it works

* **Scheduler hook.**  A new backend iface member `host_moe_serves(backend, node)` (appended to `ggml_backend_i`,
  NULL for every other backend).  `ggml_backend_sched_split_graph` asks it at the weight-on-another-backend split
  cut, the issue-#129 cut and the `j == 0` input-copy creation.  For a served node the weight stays the real host
  tensor: no copy, no cut.
* **Which nodes.**  `ggml_backend_cuda_device_offload_op` approves a `MUL_MAT_ID` with a plain CPU-buffer weight
  (not the delivery's pinned host-expert buffers), width <= `GGML_CUDA_HOST_MOE_MAX_TOK`, F32 src1/dst, I32 ids,
  contiguous dst, no src[3] or weight scale.
* **The round trip.**  `k_hm_post` copies src1 into coherent pinned staging with up to 64 blocks.  The last block
  to arrive stages the ids and does a system-scope release store of the request number.  A detached CPU thread
  owns its own ggml CPU backend (handed over by `llama_context` through the reg proc
  `ggml_backend_cuda_host_moe_init`).  It runs a cached CPU graph for the op and stores `done`.  `k_hm_wait` spins
  on `done`, then copies the result with system-scope loads.  Both kernels are captured, so a graph replay needs no
  host code.  gate+up of one layer go out as one CPU job.  A post whose experts are all resident does not wait for
  the CPU at all (`_SKIP_EMPTY`).
* **Shared expert inside the CPU wait.**  With `DEFER_WAIT`, the wait kernel is launched just before the first node
  that reads the expert result.  `LLAMA_SHEXP_IN_WAIT=N` moves qwen4exp's shared-expert branch between the routed
  gate/up and their GLU, for ubatches up to N tokens, so it runs on the GPU while the CPU computes the misses.  The
  flush is fusion-aware: a later node flushes the wait only if it reads the pending result and a node in between.
  Every fusion is checked afterwards, and the process aborts if one read a pending result (never seen).  With
  `POLL1`, only block 0 polls the host over PCIe; the other blocks poll its note in VRAM.
* **Placement** (`GGML_CUDA_HOST_MOE_RESIDENT=FILE`, one line per layer: `<layer> <expert> <expert> ...`, hottest
  first).  The hottest `k` experts of every host layer get a VRAM copy: in `llama-server` after its last context and
  the slots exist (so free VRAM is measured after startup), elsewhere at the first graph compute.  `k` is the same
  for every layer and comes from free VRAM minus `GGML_CUDA_HOST_MOE_FREE_GIB`.  The doorbell computes resident
  experts on the GPU from their slots and only the misses on the CPU.  Widths 9-511 also go through the doorbell
  with placement (`MAX_TOK` 511).  Wider batches fill a device copy of the bank with only the routed experts:
  non-resident ones from host memory, resident ones from VRAM.
* **Dynamic placement** (`_ADAPT=1`).  The dispatcher counts routed ids per layer at decode widths.  An adapter
  thread pairs the hottest non-resident expert of a layer with its coldest resident one while the gain holds, and
  copies the candidates' host bytes into a pinned bounce buffer.  The main thread applies the batch before its next
  graph, on the doorbell's stream.  The swap rate is per verified position and adaptive: fast after a change of
  work, `_ADAPT_RATE_LO` when steady.  `_RESIDENT_SAVE=FILE` writes the learned map in the `RESIDENT` format, so the
  next start begins from it.
* **RAM tier** (on when every placed bank is a file mapping).  Admitted experts' host pages are paged out.  The
  non-resident set is kept within `MemAvailable` − `_RAM_FLOOR_GIB` by paging out the least recently read experts.
  At start a background thread reads the non-resident experts in.  Needs `GPU_PINNED_MIN_XFER_SIZE=4096` (a
  companion default since the r509 cut): without it, HIP pins the pages behind every pageable copy of >= 1 MiB for
  good, and nothing can be paged out.
* **Companion defaults.**  `GGML_CUDA_HOST_MOE=1` sets the variables in the table below that the user left unset,
  first thing in `ggml_backend_cuda_reg()`, before any reader caches them.  It prints one
  `host-moe: defaults set (unset by the user): ...` line.  An explicit value always wins.

### Not behind the switch

* **Host-expert preload.**  After the load's final unmap, the ranges that stay mapped (host weights) are read in on
  a background thread (`MADV_POPULATE_READ`, 64 MiB steps).  The budget is 90% of `MemAvailable`, process-wide; a
  mapping past it is skipped and logged.  At unmap those ranges get `MADV_COLD`.  Changes no output.
* **PLE rows `MADV_COLD`** (qwen4exp only, `LLAMA_PLE_COLD=0` = off).  After the per-layer embedding rows are read,
  they move to the tail of the LRU, so memory pressure takes them before the host experts.  Changes no output.

## Variables (catalogue here until promotion; `ENVIRONMENT.md`/`DIAGNOSTIC.md` are not touched)

**Set by `GGML_CUDA_HOST_MOE=1` when unset** (D = always, P = only with `GGML_CUDA_HOST_MOE_RESIDENT`):

| variable | value | when | why |
|---|---|---|---|
| `MOE_EXPERT_CACHE_MIB`, `MOE_HOST_POOL_MIB` | `0` | D | the delivery's expert arena and host pool would take the experts away from the doorbell |
| `LLAMA_TENSOR_HOST_BUFT` | `0` | D | experts must sit in a plain CPU buffer, not a pinned host buffer |
| `GGML_CUDA_HOST_MOE_DEFER_WAIT`, `_POLL1` | `1` | D | −2.7% per verify step, output identical |
| `LLAMA_SHEXP_IN_WAIT` | = `MAX_TOK` | D, if `DEFER_WAIT` is on | above `MAX_TOK` the reorder would move the CPU split path's routed SwiGLU to the GPU (an extra hop per layer and a last-bit SiLU rounding change) |
| `GGML_OP_OFFLOAD_MIN_BATCH` | max(512, `MAX_TOK`+1) | D | whole-bank uploads start right after the doorbell's width: 512 with placement (no gap, no overlap); 512 without it, so 9-511 tokens take the CPU split path as in every doorbell-only run |
| `GPU_PINNED_MIN_XFER_SIZE` | `4096` | D | HIP runtime variable, set before HIP init (`ggml_cuda_info()` runs right after the hook).  Without it HIP keeps the pages behind pageable copies >= 1 MiB pinned: 4.8-4.9 GiB of expert copies stayed pinned after page-out, vs 0.1-0.6 GiB with it (2026-12-13).  Cost: without a map, whole-bank uploads of 2048+-token reads are ~7% slower than with HIP's own pinning (`=1`: QFN doorbell only, 861 vs 800 t/s); with a map `=1` is slower (2048: 842 vs 873).  `=1` is an opt-in only without placement, and pins the host experts for the life of the process |
| `GGML_CUDA_HOST_MOE_MAX_TOK` | `511` | P | 9-511-token reads through the doorbell with the resident experts |
| `GGML_SCHED_STAGE` | `0` | P | all fills pruned to routed experts: 1024-token reads +26%, 2-4K +5%, 120K +5%, −550 MiB VRAM |
| `GGML_CUDA_HOST_MOE_ADAPT`, `_ADAPT_RATE_LO`, `_ADAPT_RATE_HI` | `1`, `1.0`, `10` | P | dynamic placement with the adaptive swap rate |

**Not set by default; machine- or user-specific:**

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_HOST_MOE` | `0` | opt-in | the feature switch |
| `ROCBLAS_USE_HIPBLASLT` | unset (upstream: hipBLASLt on) | **recommended `0` for this path** | Not a companion default since the r509 cut (upstream's default stands), but **set it to `0` with `GGML_CUDA_HOST_MOE=1`**.  Why: (1) on r509 it is also the off switch of block 0003's dense `Q4_K`/`Q6_K` -> hipBLASLt BF16 prefill route (`ne11 >= 1536`, r483).  On QFN (215 dense Q6_K tensors, `-ub 2048`) that route moved prompt reads of 1536-8192 tokens by −1.9..+5.2% (no consistent gain; 2 rounds), decode +0.4%, and the prefill logits by mean KLD 0.0040 / 98.88% same top (ub 2048, reproducible) against MMQ; all of it from the route (with only the route off, KLD 0).  (2) With hipBLASLt on, `llama-perplexity` reads of 128-256 tokens with the doorbell flipped between two fixed outputs about 1 run in 4-7 (r419/r437, 2026-12-05; none in 32 server requests); with `=0`, 0 in 24.  (3) Every gate and number in this README ran with `=0`.  Models with more dense Q6_K weight may gain from leaving it on; measure first.  Must be set before the process starts |
| `GGML_CUDA_HOST_MOE_RESIDENT` | unset | opt-in | placement map file (aborts if unreadable).  To start without a trace, list every expert per host layer in index order and let `_ADAPT` learn |
| `GGML_CUDA_HOST_MOE_RESIDENT_SAVE` | unset | option | write the learned map here (every `_RESIDENT_SAVE_STEPS`, 2000, and at exit).  Point it at the `RESIDENT` file to carry the map across restarts; leave it unset for benches |
| `GGML_CUDA_HOST_MOE_FREE_GIB` | `2.15` | tuning (machine) | VRAM left free after placement (default 1.5 before the r509 cut; 2.15 is the only value validated).  It depends on card, context, KV type and workspaces.  Reference: 2.15 at `-c 131072`, q8_0 KV, MTP draft, mmproj on the CPU (peak ~32.2 of 32 GiB in agentic use) |
| `GGML_CUDA_HOST_MOE_TEAM_CPUS`, `_OTHER_CPUS` | unset | tuning (machine) | pin the expert team (and keep other threads off those cores).  Reference (9950X3D): `0-5,8-13` / `6,7,14,15,22,23,30,31`, decode ~1.5-2%.  `_OTHER_CPUS` is ignored (with a warning) while some widths run the CPU split, i.e. without a placement map (9-511 tokens): it moved the CPU backend's threads onto those CPUs (QFN 32-token read 17 vs 105 t/s) |
| `GGML_CUDA_HOST_MOE_MWAITX` | on where the CPU has MONITORX | kill switch / tuning | the armed dispatcher waits in `MONITORX`/`MWAITX` on its request line (C0, timer `100000` TSC ticks) instead of a pause spin; the GPU's write wakes it.  `=0` = pause spin; `=N` = timer.  CPUID-gated at run time (AMD, `0x80000001` ECX bit 29); other CPUs keep the spin.  x86-64 only |
| `GGML_CUDA_HOST_MOE_THREADS` | 3/4 of `hardware_concurrency / 2` | tuning | the dispatcher's CPU team.  The default assumes 2-way SMT (3/4 of the physical cores there); with SMT off or absent it is 3/8 of the cores, so set it.  Measured on a 16-core 9950X3D only (12 beat 16 by ~7%) |
| `GGML_CUDA_HOST_MOE_SPIN_US` | `200000` | tuning | dispatcher spin before it sleeps |
| `_ADAPT_EVERY`, `_SWAPS`, `_GAIN`, `_DECAY`, `_MINC`, `_MAX_TOK`, `_RATE`, `_HIT_POS`, `_FAST_ENTER`, `_FAST_EXIT`, `_BEST_DECAY`, `_PLATEAU`, `_DROP` | see `host-moe.cu` | tuning | dynamic-placement controller |
| `_RAM_FLOOR_GIB` (6), `_RAM_PRELOAD` (1), `_RAM_READAHEAD` (2), `_FILL_SLOT_MIB` (64), `_FILL_THREADS` (8), `_RESIDENT_K`, `_RESIDENT_DROP` | | tuning / A/B | RAM tier and bank fill.  `_RAM_PRELOAD`: with a placement map, read the non-resident experts into RAM (up to `_RAM_FLOOR_GIB` of headroom) and map the cached ones, in the background after placement, with or without `_ADAPT` |
| `_PAIR`, `_SKIP_EMPTY`, `_DEFER_LOOK` (8), `_POLL_BACKOFF` (0), `_FILL_BOUNCE`, `_FILL_ALLRES`, `_FILL_NOPAD`, `_FILL_POISON`, `_ADAPT_CHECK` | | A/B / test hook | kill switches and gate hooks |
| `_STATS`, `_ADAPT_LOG`, `_FILL_TIME`, `_DUMP`, `_CACHE_DBG` | | diagnostic | stderr statistics |
| `LLAMA_PLE_COLD` | on | kill switch | see *Not behind the switch* |

All `_X` names are `GGML_CUDA_HOST_MOE_X`.  Recommended server flags on the reference box (QFN UD-IQ4_XS, 60 GB RAM):
`-ngl 99 -ncmoe 48 --no-repack --no-host -fa on -b 4096 -ub 2048 -c 131072 -ctk q8_0 -ctv q8_0 --ctx-checkpoints 4
--cache-ram 4096` with the shared MTP head (`--spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.5`).
Running without swap (a `MemorySwapMax=0` scope) made squeezed 25K-token reads 30-50% faster.

## A/B (2026-12-13, all candidates stacked, r509 cut; the r513 cut gives the same text and speed)

1 x R9700 (gfx1201, 32 GiB), Ryzen 9 9950X3D, 60 GB RAM, ROCm 10.1.0.  Fresh server per arm per round, medians of the
warm rounds (first dropped), `ROCBLAS_USE_HIPBLASLT=0` on every arm, fixed expert map with `GGML_CUDA_HOST_MOE_ADAPT=0`
where placement is on.  QFN = Qwen3.8-Flash-Next UD-IQ4_XS (`-c 131072`, shared Q4_K_M MTP head); Qwen4 =
Qwen4-35B-A3B (unsloth Q8_0 / UD-Q4_K_XL, Q8_0 MTP head).

| model | baseline | result |
|---|---|---|
| QFN | plain r509, CPU experts `-ncmoe 32`, `MOE_EXPERT_CACHE_MIB=0 MOE_HOST_POOL_MIB=0 LLAMA_TENSOR_HOST_BUFT=0 GGML_MOE_HOST_OFFLOAD=0` (r509's default offload: 22.4 t/s); stack `-ncmoe 48` + map | decode **72.5 vs 44.8 t/s (+62%)**; prompt reads 32: 89 vs 127, 128: 151 vs 75, 512: 255 vs 276, 2048: 512 vs 861 (−41%), 8192: 751 vs 884 (−15%) t/s; VRAM peak 31,264 vs 29,109 MiB (placement fills to `FREE_GIB`) |
| Qwen4 Q8_0 (60 GB) | plain r509 `-ncmoe 12` (30.0 GB peak; 14 also tried), same env as the QFN row; stack `-ncmoe 41` + map (186/256 experts per layer in VRAM) | decode **132.2 vs 96.5 t/s (+37%)**; reads 32: 352 vs 260, 128: 980 vs 256, 512: 1,698 vs 896, 2048: 1,457 vs 2,353 (−38%), 8192: 2,066 vs 2,470 (−16%) |
| Qwen4 UD-Q4_K_XL, `-c 1048576` | plain `-ncmoe 22` (31.0 GB peak; 20 hit 32.0 GB), same env; stack `-ncmoe 41` + map (104/256 in VRAM) | decode **123.0 vs 100.7 t/s (+22%)**; reads 32: 315 vs 252, 128: 739 vs 234, 512: 1,171 vs 803, 2048: 1,713 vs 2,226 (−23%), 8192: 2,077 vs 2,332 (−11%) |
| Qwen4 Q8_0, accuracy | KLD vs the plain `-ncmoe 12` CPU split, widths 1 and 4 | doorbell only 0.00097 (99.3% same top); doorbell + placement 0.0113 / 0.0119 (97.2% / 96.3%), about the same as plain upstream with 24 more expert layers on the CPU (0.0116, 96.7%) |
| Qwen4 Q8_0, MTP draft acceptance on the 3000-token bench text | plain upstream at `-ncmoe 12` / `20` / `36` | plain 96.4% / 98.9% / 92.6%; doorbell only (`-ncmoe 12`) 90.9%, doorbell + placement 92.3%.  On one text, any change of CPU/GPU split moves acceptance by points; the doorbell arms sit at or just below plain's range |

**The prompt-read losses above (2048+ tokens) were first-touch page faults, fixed in this cut (2026-12-14).**  The
doorbell only ever reads *routed* experts, so a freshly started server paged its host experts in during its first
prompts: from disk, and with one minor fault per 4 KiB page even when the page cache held them (QFN 2048-token read:
4,500 major + ~170K minor faults, 2.4 GiB from disk; the same read repeated on the same server: none, and as fast as
plain).  Plain uploads every host bank whole for any batch at or above the op-offload threshold (its 300-token warm-up is),
so it pays the same cost in its warm-up and never in the reads.  The RAM tier's preload, which would have read them in, ran only with dynamic placement
(`ADAPT=1`), and the A/B above ran `ADAPT=0` with plain and stack servers alternating (every stack server started
cold).  Now the preload runs whenever a placement map is loaded and also maps the experts already in the page cache.
Without a map (doorbell only) there is no preload: its first wide read still pages the banks in (QFN `-ncmoe 32`
cold 2048: 253 vs plain 852 t/s; warm 800).
Same rules, every server started from an evicted page cache, reads from text no warm-up touched (QFN, t/s):

| arm | cold 2048 | cold 8192 | warm 32 | warm 128 | warm 512 | warm 2048 | warm 8192 |
|---|---|---|---|---|---|---|---|
| plain r509 `-ncmoe 32`, CPU experts | 852 | 875 | 111-113 | 74 | 273 | 855-857 | 877 |
| this candidate before the fix, `ADAPT=0` | 412 | 704 | 102 | 155 | 256 | 826-827 | 829-834 |
| this candidate before the fix, `ADAPT=1` (the defaults) | 817 | 834 | 104 | 157 | 264 | 865 | 849 |
| this candidate, `ADAPT=0` | **834** | **842** | 104 | 159 | 264 | **871-875** | 855-862 |
| this candidate, `ADAPT=1` (the defaults) | 831 | 845 | 105-107 | 158 | 267 | 865-870 | 856-862 |

cold = a 300-token warm-up, then the reads; warm = after an 8192-token warm-up on other text.  Rerun of the A/B row above
on the fixed code (same method: no eviction, reads right after the start, rounds 2-3): decode **73.8 vs 44.9 t/s
(+64%)**, reads 32: 113-122 vs 106-131, 128: 180 vs 75, 512: 293 vs 276, 2048: 793 vs 863 (−8%; was −41%), 8192:
825 vs 886 (−7%; was −15%); those reads start before the ~10 s preload is done (likely the rest of the gap; not
separately measured).  Logits are identical with
and without the fix at widths 1/4/256/512.  What is left: a cold start still costs more in total (QFN: 22 s load,
because placement reads the resident experts, + 5.6 s warm-up + 15.8 s of reads, vs plain 8 + 8 + 16 s), and the
first reads race the ~10 s preload (36.6 GiB on QFN); warm 512/8192 reads are 2-3% slower than plain at `-ncmoe 48`
(48 routed-expert fills instead of plain's 32 whole-bank uploads), at the same split (`-ncmoe 32` + map) they are level
or faster.  Plain at `-ncmoe 48` (every expert on the host, no placement) did not finish a 300-token warm-up in 20
minutes on this 60 GB box (cause not diagnosed).  Qwen4-35B-A3B, same method, before -> after the
fix, plain alongside: Q8_0 cold 2048 1,624 -> 2,269 (plain 2,393), warm 2048 2,381-2,434 -> 2,485-2,532 (plain
2,415-2,423); UD-Q4_K_XL cold 2048 1,602-1,619 -> 2,197-2,259 (plain 2,242-2,252), warm 2,302-2,311 -> 2,341-2,351
(plain 2,266-2,270).  Warm 8192 stays 7-8% below plain at `-ncmoe 41` (Q8_0 2,299-2,340 vs 2,512-2,530; UD-Q4
2,195-2,207 vs 2,362-2,364): that is the layout, not the doorbell: at plain's split (`-ncmoe 12` + map) it is −2%
(2,461-2,484), and per 2048-token ubatch the 41 placed banks cost ~410 ms of fills (timed with `_FILL_TIME`, which serialises them) (6.3 GiB host -> device at ~19 GB/s
plus 21.5 GiB of resident copies on the device).  Warm 32-512-token reads on Qwen4 swing ~20% between runs of the same
build (two modes, e.g. Q8_0 128 tokens ~810 or ~950 t/s); both modes are 3x plain at 128.

**Placement A/Bs need `GGML_CUDA_HOST_MOE_RESIDENT_K` pinned:** k = (free VRAM − `FREE_GIB`) / bytes per expert, so a few MiB
of difference between two builds can move k by one and change the greedy text (the
graph-width-slots A/B on QFN: unpinned, its two builds placed 178 vs 179 experts per layer).

## Measured (1 x R9700 gfx1201, Ryzen 9 9950X3D, 60 GB RAM, ROCm 10.1.0; QFN = Qwen3.8-Flash-Next)

The numbers below are from dev commits or earlier cuts, as named (the per-beta A/B above ran on the r509 cut).

| what | result | dev commit (base) |
|---|---|---|
| doorbell vs CPU split, QFN `-ncmoe 33` + MTP, server | 43.5/44.8 -> 49.8/51.6 t/s; A3B 68 -> 77 | r416 cut |
| static placement, `-ncmoe 48`, 159 experts/layer from an agentic trace, vs doorbell `-ncmoe 32` (same VRAM) | decode 53.3 -> 71.1 t/s (coding prompt, MTP) | tier-r419, 2026-12-04 |
| dynamic placement, `-ncmoe 48` | prose 61-64, code 88-89 t/s (doorbell `-ncmoe 32`: 43 / 56) | tier-r419 `0787c054e` |
| shared expert in the wait + single poller | 36.47 -> 35.47 ms per verify step (−2.7%), text identical | `6d259ecad` (r462) |
| skip-empty posts / routed-only resident copy / pinning | exact; ~0.6% est. / ~0.5% wide reads / ~1.5-2% decode | `e94d9eb04` / `de451a1bc` / `24927b31d` (r437) |
| agentic pass with items 5+6 + companion env (r473 cut) | decode 69.3 t/s, 12 screenshots OK, server clean | r473 cut, 2026-12-11 |
| MWAITX dispatcher wait vs pause spin | CPU package 136.7 -> 130.5 W, same ms/step (33.78/33.77) and text | `5493cbe4f` (r473), 2026-12-11 |

**KLD** (`llama-perplexity --kl-divergence`, QFN UD-IQ4_XS, 8 x 512 tokens):

* Placement machinery is exact: reference R = `-ncmoe 32`, doorbell, nothing placed; arm = `-ncmoe 48` with all
  experts of the 16 layers R keeps on the GPU placed and none elsewhere: **0.000000** (R vs R rerun: 0.000000).
  Static placement of 159/512 experts per layer vs R: 0.0055, and `-ncmoe 48` with nothing placed: 0.0052.  That
  is the CPU/GPU rounding band (an expert computed on the GPU in one arm and the CPU in the other).  The SiLU part
  of it (~0.0017) was proven by a probe that moves only that op.  Dynamic (5,292 swaps): 0.0052.  Width 4, 8 x 512
  tokens; widths 1 and 512 passed the same way.  tier-r419 `0590fc70f`.
* The r462 port: every static arm equals r437 to every printed digit.
* Items 5+6: KLD 0 at widths 1/4/256 (placement and doorbell-only arms).  Dynamic placement stays in the same band
  (0.0057 vs 0.0059).  `6d259ecad`.
* With the static map (adapt off), output was identical in 16 of 16 runs at widths 4 and 64.  **Dynamic placement
  is not reproducible by design**: the async adapter decides when swaps land.

## Limits

* **Cold start:** the first prompts after a start can still be slower than plain's while the preload (~10 s for
  36.6 GiB on QFN) is running; without a placement map there is no preload and the first wide read pages the banks in; and placement itself reads the resident experts at load (QFN: 22 vs 8 s).  With a page
  cache smaller than the non-resident experts the preload stops at `_RAM_FLOOR_GIB` and the rest are read on first use.
* **HIP on Linux only** (fine-grained coherent host memory, system-scope atomics, `/proc`, `madvise`, `mincore`).
  CUDA and HIP on Windows compile stubs (`scripts/check-windows-portability.sh` and `check-system-headers.py` clean
  on the r509 cut; neither build was run).  MWAITX needs no `-march`: the functions carry `target("mwaitx")` (checked
  with `GGML_NATIVE=OFF`).
* One dispatcher for all devices; `-sm tensor` and multi-GPU are untested.  Width slots and placement were run on
  one device only.
* Aborts if a doorbell node lands on a branch stream (concurrency is off by default).
* `k_hm_wait` times out after ~4-8 s (estimated) and the next graph compute aborts, so a CPU job stalled that long
  (swap, cold mmap under pressure) ends the process rather than giving wrong output.
* VRAM ratchets to a high-water mark during long sessions (~0.4 GiB headroom at wide-read spikes with
  `FREE_GIB` 2.15); choose `FREE_GIB` with that in mind.
* The companion defaults passed the r473 and r509 gates: with only `GGML_CUDA_HOST_MOE=1` + the map, pinning and
  `FREE_GIB` variables set (and, since the r509 cut, `ROCBLAS_USE_HIPBLASLT=0`, no longer a default), perplexity output
  is bit-identical to the run with every variable explicit.  Note that
  with `GGML_CUDA_HOST_MOE_RESIDENT` set they turn on dynamic placement (`ADAPT=1`), whose swaps are timing-dependent:
  set `GGML_CUDA_HOST_MOE_ADAPT=0` for any reproducible A/B or KLD run.
* `llama-perplexity` KLD between runs with identical output still shows max KLD ~0.00005 (the base file stores
  log-probs as 16-bit values) and, at width 512, one top-token mismatch in 2,048 positions (most likely a near-tie that
  storage rounds); a second base is byte-identical to the first and every comparison run is identical to the others,
  so this is the tool's floor, not a difference in the model's output.

## Credit

Patch author: Andrew Ward `<1795310+ioctlLR@users.noreply.github.com>` (the `From:` line of both files), with
`Co-Authored-By: Claude Opus 5.5` in the messages.  The `CONTRIBUTORS.md` row is for the maintainer to add at
promotion.
