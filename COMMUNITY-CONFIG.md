# Community configurations — running an oversized MoE on one card, reproducibly

**Audience:** someone with one RDNA card (the measurements are from a single R9700 / gfx1201, ROCm 10.2 for
the Inkling 2 Mini section and 7.14.1 for the older Qwen tables) and a model + KV cache that does **not** fit
in VRAM, so some MoE layers must be offloaded.

**Scope:** the decode-side MoE expert cache (campaign record: `archive/work/moe-expert-cache/`).  `MOE_EXPERT_CACHE_MIB` arms a
persistent per-device VRAM cache of the hot experts; `-ncmoe N` decides how many MoE layers' experts
live in the host pool.

**That arena is THE MoE cache, and it is the only one.**  It predates upstream's `llama_moe_cache`, which is dormant
when these patches are applied, so `--moe-cache-mib` is a spelling for this arena's **total** budget (divided across the
devices, `ENVIRONMENT.md` §1.2) and `--moe-cache-cpu-share` is accepted and ignored.  Every table below is
`MOE_EXPERT_CACHE_MIB`; do not reach for the upstream options, and do not combine the two engines.  All numbers below are single-GPU unless stated.  The sections are per SHAPE:
the oversized dense-stack MoEs (Qwen3.6-35B-A3B, qwen4exp), and
[the looping MoE](#a-looping-moe-on-a-small-card--inkling-2-mini-gsq-rco-iq3_s-106-gib) (Inkling 2 Mini),
whose shared repeat layers change which layers are cheap to host.

**Building it:** which KV cache types (`-ctk`/`-ctv`) your build reads natively is a **compile-time** choice,
and it changes decode speed at depth by up to 22 % on the small quants.  See
[Build configuration](#build-configuration-which-kv-cache-types-your-build-reads-natively) at the end of this
file before you quote a `q4_0`/`q4_1`/`q5_0`/`iq4_nl` result.

## The method (read this before comparing numbers)

* **One process, both sides.**  Measure prefill and decode in the **same** `llama-bench` invocation
  (`-p 8192 -n 1024`).  A warm cache from the prefill is part of the result; a standalone `-p 0 -n 1024`
  run reports a different decode.
* **Warm the model.**  Repeat (`-r 2+`) and quote the **last** rep.  qwen4exp has a 26.8 GiB
  `per_layer_token_embd.weight` (PLE) that is mmap-lazy by default; it warms with every pass.
* **`--lazy-mode off` for qwen4exp.**  This loads the PLE into host RAM and removes the warm-up: prefill
  becomes **flat** (~2650 t/s at `-p8192 -ub2048` instead of a cold ~1600 climbing to ~1790).  Every
  qwen4exp prefill comparison must use it.  qwen35moe/Q4_K_M have no lazy tensor.
  (`--lazy-size N` bounds the unified PLE manager's managed row pool; `--load-mode dio` is the unbuffered read arm.)
* **Assess at the real context.**  The target is **>= 131072 tokens with a q8_0 KV cache** (`-ctk q8_0
  -ctv q8_0`, which needs `-fa 1`).  `llama-bench` has no `-c`; it uses `-d <depth>`
  (`n_ctx = -p + -n + -d`), and `tg@depth` is the deep decode.  A shallow f16 run leaves far more VRAM
  for the expert arena and reports numbers that do not apply.
* **Pin threads:** `-t 8`.  The GPU IRQs on this host live on the top cores; a default `-t` starves the
  cards.
* **Never run two benches at once.**
* **`-f`/`--single-turn --no-display-prompt`** for `llama-cli`; `-v` only for diagnostics (it corrupts
  the hash extractor).

## The axes

| axis | what it does | notes |
|---|---|---|
| `-ncmoe N` | host-resident MoE layers | higher N = more experts in RAM; prefill falls, decode is capped by residency |
| `MOE_EXPERT_CACHE_MIB=<MiB>` | per-device VRAM cache budget | the decode win; `≥ slots×expert_bytes` = full residency (`h=1`) |
| `-b` / `-ub` | batch / ubatch | `-ub 4096` is the sweet spot here; `-ub 8192` is usually too big (VRAM/OOM) |
| `-sm layer` vs `-sm tensor` | split | 1 GPU: `layer`.  Multi-GPU: `tensor` beats `layer` at every offload level (the r16 record), and the gap is large at low residency: 2x R9700 on the **PCIe 5.0 x8** root ports, Flash-Next IQ4_NL, `-ncmoe 48`, 2000-token decode — **35.5 t/s (`tensor`) vs 25.7 (`layer`)**, i.e. +38 %, at the *same* expert hit rate (99.74 % vs 99.48 %, so it is the per-layer cross-device split and its split/event/handoff cost, not residency).  `layer` is the CLI default, so pass `-sm tensor` explicitly.  **Those numbers are a HOMOGENEOUS deployment (two identical R9700, equal VRAM, equal links), and that is the scope of this row; a heterogeneous set (different architectures, an x8 card beside an x16 one, one card with less VRAM) or a run stacking several multi-device features is where the criterion has to be RE-MEASURED rather than assumed: a mixed `gfx1100` + `gfx1201` pair with `-ts 24/16` reports `tensor` still ahead by +14-25 % prefill and +63-70 % decode at every depth to 65 536 (issue #314, r289/r292), so A/B the two on your own set** -- see `README.md` → *Picking a split mode* (r289).  (`GGML_CUDA_DISABLE_GRAPHS=1` measured within noise of `tensor` here until r149, because the decode graph was captured but never replayed on this shape — `TODO #107`, closed by the r149 graph-cache key; the `tensor` arm is **37.7 -> 42.8 t/s** with it, so re-measure `DISABLE_GRAPHS` as the *control* now, not as an equal.) |
| gather vs staging | how the used experts are uploaded | **staging is the default.**  The device gather is OFF by default (2026-10-03): its one-time expert-head zero does not survive a multi-ubatch prefill, so its benchmarks were corrupt (NaN routing skips work — measured 2650-3060 t/s, above the PCIe limit for the bytes copied).  The staging/host path copies the MMQ guard pad every pass and is correct at ~655-1400.  `GGML_SCHED_DEVGATHER=1` re-enables the gather for A/B only. |

## The headline config — Qwen3.6-35B-A3B Q8_0 (37.8 GB) on one R9700 (32 GiB)

This is the representative case: the weights **do not fit** the 32 GiB card, so `-ncmoe` is mandatory and
the expert cache is what makes decode usable.  The realistic target is a **131072-token context with a
q8_0 KV cache** — that KV is what the model + arena must leave VRAM for, and it changes the tuning
versus a shallow f16 setup.

### 128K context, q8_0 KV (the assessment target)

`-ngl 99 -sm layer -fa 1 -ctk q8_0 -ctv q8_0 -b 4096 -ub 4096 -t 8`, `MOE_EXPERT_CACHE_DEVMAP=1`,
measured with `llama-bench -p 8192 -n 1024 -d 131072 -r 1` (`n_ctx = p + n + d` = 140288; `tg128k` is
1024-token decode at depth 131072):

| `-ncmoe` | `MIB` | pp8192 (t/s) | tg128k (t/s) | note |
|---:|---:|---:|---:|---|
| 12 | 8192 | **967** | 39.3 | max prefill |
| 16 | 8192 | 919 | 53.3 | |
| **20** | **8192** | **884** | **57.1** | **recommended balanced default** |
| 24 | 12288 | 843 | **57.7** | best decode |
| 40 | 12288 | 732 | 48.7 | |

The arena beyond 8192 does not help at `-ncmoe 16-20` (MIB 12288 gives the same 920/53.4 and
884/57.1), and `-ub 8192` trades deep decode for prefill (986 / 45.2).  `-ncmoe 8` does not fit at this
context.  Deep decode at 128K (~53-58 t/s) is naturally below the shallow number (~81).

**Recommendation:** `-ncmoe 20 MOE_EXPERT_CACHE_MIB=8192 -sm layer -fa 1 -ctk q8_0 -ctv q8_0 -b 4096 -ub 4096 -t 8`
→ **884 prefill / 57.1 deep decode**.  `-ncmoe 12` if prefill matters more (967/39.3); `-ncmoe 24` for
the last bit of decode (843/57.7).

**Coherence verified at this setting**: a ~110K-token reference prompt + the essay task at `-c 131072`
q8_0 KV produced all 12 requested sections plus a conclusion (6253 words, fluent, zero `////`, rc=0) -
the model stays coherent at deep context with the cache active.

### Shallow reference — `-c 8192`, f16 KV (older records)

`-ngl 99 -sm layer -fa 1 -b 4096 -ub 4096 -t 8 -p 8192 -n 1024 -r 2`:

| `-ncmoe` | `MIB` | pp8192 | tg1024 |
|---:|---:|---:|---:|
| 12 | 8192 | **3122** | 79.9 |
| **16** | **8192** | **2706** | 81.1 |
| 20 | 12288 | 2404 | 81.8 |
| 24 | 12288 | 2139 | 78.6 |
| 32 | 12288 | 1786 | 70.5 |
| 40 | 12288 | 1554 | 61.8 |

These are **not** representative of the 128K+q8_0 use case (the small f16 KV leaves much more VRAM for
the arena); they are kept only to compare against older records.  `-ub 4096` still lifts prefill a lot
versus `-ub 2048` at the same `-ncmoe`/`MIB` (e.g. `-ncmoe 16 MIB=8192`: 2706 vs 1751) with the same
decode.  The gather is neutral for Q8_0 at every width (272 MiB tables, above the 224 MiB gate).

### ub 2048 reference

| `-ncmoe` | `MIB` | pp8192 | tg1024 |
|---:|---:|---:|---:|
| 8 | 4096 | 2635 | 72.1 |
| 16 | 8192 | 1751 | 81.0 |
| 16 | 16384 | 1753 | 81.8 |
| 24 | 12288 | 1326 | 78.1 |

## A looping MoE on a small card — Inkling 2 Mini GSQ-RCO IQ3_S (10.6 GiB)

Measured 2026-12-04 on **one R9700 (gfx1201, 32 GiB)**, ROCm 10.2, `-t 8`, `-b 2048 -ub 2048`,
`llama-bench -p 512 -n 128 -r 2`.  The model is
`ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF:IQ3_S` (26.07 B params, **10.63 GiB**), arch `inkling2_loop`.

**The shape is what makes this model different:** it has **24 weight layers** but 48 attention-cache
slots, because layers **6-17 run three times each** over their shared weights.  A weight layer that is
hosted in the first group (0-5) or the last group (18-23) is visited once per token; one in 6-17 is
visited **three times**.  That single fact decides this model's configuration.

### Use `-ncmoe`, not `-ot ...=CPU`, for the expert bank

Same six layers (18-23), same bytes, two placements -- and a **5.8x** decode difference:

| placement | tg128 | note |
|---|---:|---|
| resident (no offload) | 56.9 | the model fits the 32 GiB card |
| `-ncmoe 6` | **53.2** | the host-expert tier: the device reads the tier, the op stays on the GPU |
| `-ot '[18\|19\|20-24].ffn_(up\|down\|gate)_exps=CPU'` | 9.2 | `-ot ...=CPU` hands the routed op to the **CPU backend**, so every token's MoE is computed on the host |

`-ncmoe` engages the delivery's host-expert tier (pinned pool + device gather + expert-cache arena,
`ENVIRONMENT.md` §1); an `-ot ...=CPU` override lands the table in host memory **without** it.  An expert
bank belongs on `-ncmoe`, `-cmoe` or `-lme`.

### `-ncmoe` counts weight layers and takes the LAST N (N <= 6 here)

`-ncmoe N` hosts the experts of the last N **weight** layers (`LLAMA_HOST_EXPERTS_FROM_END=0` restores
upstream's first-N placement; both count weight layers, not cache slots -- issue #420).  Non-looping
layers are 0-5 and **18-23**, so `N <= 6` stays inside one non-looping group and `N = 7` reaches looped
weight layer 17:

| arm | device weights (ctx 4096) | host experts | pp512 | tg128 | pp512 @ d16k | tg128 @ d16k |
|---|---:|---:|---:|---:|---:|---:|
| resident | 10001 MiB | 0 | 1817 | 56.9 | 1225 | 51.7 |
| `-ncmoe 2` | 9181 MiB | 820 MiB | 1785 | 53.3 | | |
| `-ncmoe 4` | 8290 MiB | 1711 MiB | 1774 | 53.2 | | |
| **`-ncmoe 6`** | **7591 MiB** | **2410 MiB** | **1783** | **53.2** | **1197** | **48.3** |
| `LLAMA_HOST_EXPERTS_FROM_END=0 -ncmoe 6` (first 6) | 8300 MiB | 1701 MiB | 1779 | 53.3 | 1206 | 43.1 |
| `-ncmoe 7` | 7161 MiB | 2840 MiB | 1590 | **18.3** | | |
| `-ncmoe 8` | 6771 MiB | 3230 MiB | 1460 | 11.7 | | |
| `-ncmoe 12` | 5141 MiB | 4860 MiB | 1065 | 4.7 | | |

**`-ncmoe 6` is the maximum worth using, and the CLI default placement (the last 6) is the better half**:
it frees 2.4 GiB of the card and keeps 93 % of the resident decode, while the first 6 frees 1.7 GiB and
costs 17 % of the deep decode (43.1 against 48.3).  Past 6 the looped layers land on the host and decode
falls off a cliff -- 18.3 t/s at 7, because those weights are read three times per token.  If you need
more than 2.4 GiB back, take it from the context or the quant, not from layers 6-17.

**So:** a card that holds 10.0 GiB of weights (plus KV and compute) runs the file resident; a card that
cannot runs it at **`-ncmoe 6`**, which is **8325 MiB of device memory in total at `-c 4096`** (7591 model
+ 371 KV + 362 compute) at ~53 t/s decode -- an 8 GiB card is ~130 MiB short at that context and fits at a
smaller one, a 12 GiB card is comfortable.  That is the point of this section.  `--fit` reserves the host
set before it sizes the context (946 MiB of margin over the 2410 MiB of host experts on this arm), so
`-c`/`--fit` and the tier do not fight.

### The `-ot` pattern trap (this pattern family over-matches)

`-ot` patterns are **`std::regex_search`, i.e. unanchored substring matches**.  `[0-5]` is a
*character class*, not a range of layer numbers, so
`[0-5].ffn_(up|down|gate)_exps=CPU` also matches `blk.10`, `blk.15`, `blk.20`...  Measured on this file:

| pattern | layers actually matched | host bytes | tg128 |
|---|---|---:|---:|
| `[0-5].ffn_(up\|down\|gate)_exps` | **0-5, 10-15, 20-23** (16 layers) | 2642 MiB | 9.2 |
| `[0]` (one character!) | 0, 10, 20 (3 layers) | 456 MiB | |
| `[0-9].ffn_(up\|down\|gate)_exps` | **all 24** | 4100 MiB | 5.1 (`tg64`) |
| `[18\|19\|20-24].ffn_(up\|down\|gate)_exps` | 18-23 (6 layers) | 2551 MiB | 9.2 |
| `blk\.(0\|1)\.ffn_(up\|down\|gate)_exps` | 0-1 (2 layers) | 182 MiB | |

Anchor the pattern (`blk\.(0|1)\.`) if you must use `-ot` at all -- and remember the CPU-backend cost
above.  The `[0-5]` arm is what produced a reported "first six layers" decode of 5.2 t/s: it hosted
16 layers, six of them looped.

## The qwen4exp point — Qwen3.8-Flash-Next IQ4_NL (100 GB) on one R9700

`-ngl 99 -ncmoe 48 -sm layer -fa 1 --lazy-mode off --load-mode none -t 8`, `MIB=12288`:

| `-b`/`-ub` | pp8192 | tg1024 |
|---:|---:|---:|
| 2048 | 659 | 39.7 |
| 4096 | 1018 | 40.3 |
| 8192 | 1396 | 35.9 |

**These are staging/host-copy numbers (the default).**  The previously-recorded gather numbers
(2650-3060 t/s) were **corrupt**: the device gather's one-time expert-head zero does not survive a
multi-ubatch prefill, so the MMQ tail over-read read stale NaN, and NaN MoE routing short-circuited
experts.  A bandwidth check confirms it — ~68 GB is read from host RAM per ubatch, so 3086 t/s at
`-ub 8192` would need ~25.6 GB/s, above this box's PCIe link, while 1396 t/s needs ~11.6 GB/s.  The
gather is now OFF by default; `GGML_SCHED_DEVGATHER=1` re-enables it for A/B.  The correct gather
(persistent destination, gate-verified) is ~683/1532, i.e. about the same as staging — so the
long-claimed "2-4x gather prefill win" was the corruption.  Full record: `archive/work/moe-mmq-overread/RESOLUTION.md`.

The prefill is PCIe-bound (~11-12 GB/s effective); the realistic target is a >= 131072-token context
with a q8_0 KV cache, and `-b 4096 -ub 4096` (1018) is the sweet spot on this box.

## Qwen4-35B-A3B on a 16 GiB card: let the host-expert cache manage the whole set (issue #653 follow-up)

Measured on one gfx1100 (16 GiB emulated with `utilities/ballast/gpu-ballast --leave-free 15.8`), ROCm 10.2,
Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, `llama-server`, 192k `q4_0` KV, `draft-mtp n_max=3`,
`MOE_EXPERT_HEATMAP=load`: 1024-token warm generation, then five 512-token sustained decode requests (short), and
separately two 58.7k-token prefill + 256-token decode requests (long).  The model's host expert set is
11548 MiB; at `-ncmoe 40` the auto arena is 7849 MiB (68.0 % residency) and the default per-expert pool mirrors
the whole host set (h=1.0000, 10648 MiB pinned; 12 full-VRAM tables are skipped by the overflow-only pool).

| config | short sustained tg (t/s) | 64k tg (t/s, 2nd pass) | note |
|---|---:|---:|---|
| `-ncmoe 7 --host-experts pinned --moe-cache-mib 576` | 155.1 / 154.6 | 126.2 | old forced-resident shape; slab declines |
| **`-ncmoe 40 -lme auto`** | **159.5 / 159.6** | 123.2 | default per-expert pool, full host mirror |
| **`-ncmoe 40 -lme auto` + `MOE_EXPERT_CACHE_SIZE_AT_PRIME=0`** | **162.7** | **127.3** | arena 9292.5 MiB (80.5 %), reclaims the 1472 MiB withheld reserve |
| `-ncmoe 40 -lme 12` | 158.6 | | resolves to full host mirror (h=1.0000) |
| `-ncmoe 40 -lme mirror` | 159.0 | | explicit full host mirror |
| `-ncmoe 40 -lme 10` | 155.2 | | L2 hit h=0.9983 |
| `-ncmoe 40 -lme 8` | 150.3 | | L2 hit h=0.9863 |
| `-ncmoe 40 -lme 6` | 149.5 | | L2 hit h=0.9705; combined arena+host ~121 % but misses still go pageable |
| `-ncmoe 40 -lme 4` | 144.3 | | L2 hit h=0.9344 |
| `-ncmoe 40 --host-experts pinned` | 153.2 | | whole-tensor master, slower than the default pool |
| `-ncmoe 40 -lme auto --moe-cache-mib 576` | 55.5 | | an explicit tiny arena cap starves the cache |
| `-ncmoe 28 -lme auto` | 155.3 | | keeps 12 layers resident on the card |
| `-ncmoe 32 -lme auto` | 156.6 | | keeps 8 layers resident on the card |
| `-ncmoe 36 -lme auto` | 157.4 | | keeps 4 layers resident on the card |

**Recommendation:** for a model whose host expert set fits in RAM, set `-ncmoe` to all MoE layers
(`-ncmoe 40` here), leave `-lme` at `auto` (or force `-lme mirror` / `-lme 12`), drop the deprecated
`--host-experts pinned`, and do not cap the arena with a tiny `--moe-cache-mib`.  The host pool hit rate tracked
`-lme` nearly linearly and every L2 miss below the full pin fell through to the pageable mapping, costing 3-6 %
sustained even when nominal arena + host bytes exceeded 120 %.  `MOE_EXPERT_CACHE_SIZE_AT_PRIME=0` is an optional
one-time first-request sizing trade that recovers the withheld slab reserve.  `-ncmoe 28`/`32`/`36` slightly help
cold start but lose a little once the warm cache is measured.  (`-ncmoe 0 --kv-window 8192` fit the short requests
but OOM'd in the 58.7k prefill on this 16 GiB budget.)

## Adding a speculator to a host-expert config: the draft reserve comes out of the expert arena

A speculator (`--spec-type draft-mtp`, or a `-md` draft) creates its context **after** the slab, so the slab holds
VRAM back for it before it maps the arena.  That reserve is `headroom + the draft context`, and **the draft context
is a term in the arena's budget**: on a card where the model's experts already overflow, whether the expert cache
exists at all can depend on the speculator.  Issue #440 is that story from a 24 GiB card: `-ncmoe 7` + MTP went
85.6 -> 37-49 t/s because the reserve left too little for the slab, and the log did not connect the two facts.

Since r440:

* the slab's decline message **names the draft reserve** with its size and prints the `GGML_CUDA_SLAB_MIN_ARENA_MIB`
  value that would have fitted, so a `-ncmoe` sweep is not the way to find out;
* an **embedded MTP head** (no `-md`: Qwen3.5/3.6/3.8-style `nextn_predict_layers`) is charged its *context*, not
  the flat 3584 MiB constant that includes a separate draft's weights (measured +2.5 GiB of arena, +9.8 % decode);
* the **transport region** (the prefill staging ring) is dropped rather than the cache when only the region does not
  fit (`GGML_SCHED_STAGE=0` makes the same trade by hand);
* `MOE_EXPERT_CACHE_SIZE_AT_PRIME=1` (the default) leaves the reserve's unused part unmapped: it says so, with the
  size, and `0` reclaims it for the arena at the cost of sizing + seeding on the first request.

### Before you host ANY layer: make it fit, and window the KV

**`-ncmoe` is the expensive lever, not the cheap one.**  Hosting expert layers buys device VRAM at the price of
streaming those layers' experts on every routed op, and the arena only softens that: it caches what fits and streams
the rest.  If the overflow is a couple of GiB, putting the weights back on the card and paying for it out of the KV
is strictly better, because the KV can be WINDOWED and expert weights cannot.  Measured on one RX 7900 XTX (24 GiB),
Qwen4-35B-A3B `UD-Q4_K_M` (22 224 MiB of device weights + a 10 986 MiB host-mapped PLE table), MTP n2, `-c 32768`,
q8_0 KV, greedy, one text (`1fd947851197`) in every arm:

| arm | prefill t/s | decode t/s | what the VRAM went to |
|---|---:|---:|---|
| **`-ncmoe 0`** (all experts resident) | **2294** | **143.6** | weights; no slab, no arena, no cache |
| **`-ncmoe 0 --kv-window 32768`**, `-c 131072` | **2306** | **144.5** | nothing: 32 768 of 131 072 cells resident, 1150 MiB spilled, and this cache attends at most 2048 entries per step, so a full-depth token reads ~21 MiB of spill (about 2.2 ms) |
| `-ncmoe 7` | 1615 | 119.0 | arena 2259 MiB, 57.4 % of a 3934 MiB host set |
| `-ncmoe 14` | 1390 | 110.2 | arena 5545 MiB, 76.2 % of a 7280 MiB host set |
| `-ncmoe 4` + a speculator (slab declines) | 1416 | 84.5 | STREAMING those 4 layers |

So the order is:

0. **`-ncmoe 0` and `--kv-window W`** (or a smaller `-c`, or a smaller KV type).  The window is opt-in
   (`ENVIRONMENT.md` section 27) and it is the one term that can give back GiB without moving a single weight.  If the
   model fits this way, nothing else on this page applies: there is no arena, no slab, no floor, no streaming.
1. **`MOE_EXPERT_CACHE_SIZE_AT_PRIME=0`** -- recovers the slab reserve the draft did not need (the log names the size).
2. **`--spec-draft-kv-window <cells>`** -- shrinks the draft's KV term; opt-in for a reason (`README.md` block
   `0014`), so check the text on your own model.
3. **`GGML_CUDA_SLAB_MIN_ARENA_MIB=<the printed value>`** -- takes a smaller arena.  It is **below the shipped
   floor** for a reason: a small arena measured slower than streaming on some shapes, so A/B it against
   `GGML_CUDA_SLAB=0` on your own config before keeping it.
4. **`-ncmoe N`** -- moves whole layers' experts to the host, which frees device VRAM for the reserve.  On a
   RAM-tight box this is a *range to probe*, not a value (pinned host experts = `N / n_layer_moe` x the expert
   bytes, and the Windows pinned ceiling moves with free RAM -- `Gotchas`), and every layer you move also has to
   fit in the arena to be served fast.  **A partial arena is the worst place to be**: the `-ncmoe 7` row above is
   57 % resident and loses to BOTH neighbours on both axes, which is why the floor exists and why the cache is worth
   having only when the host set fits it.
5. **`GGML_CUDA_SLAB_HEADROOM_MIB`** last: the headroom is the cushion every later outside-the-slab allocation
   draws on, so spending it on the arena is what r343's `hipGraphInstantiate` abort looks like.

What is *not* a lever: `MOE_EXPERT_CACHE_SIZE_AT_PRIME` does not help when the slab was never created (there is
nothing to extend), and `MOE_EXPERT_CACHE_MIB` only moves the floor.

`-ncmoe 0` is exactly the same as omitting the flag, **unless** `LLAMA_ARG_N_CPU_MOE` or a `preset.ini` sets it, in
which case `-ncmoe 0` is how you force nothing hosted.

## Repeat it yourself

```bash
export LD_LIBRARY_PATH=/opt/rocm-7.14.1-gfx120X/lib
BIN=./build-rocm-b3/bin/llama-bench
MQ8=/llm/models/Qwen3.6/35B-A3B/Q8_0/Qwen3.6-35B-A3B-Q8_0.gguf
# the assessment target: 128K context, q8_0 KV (n_ctx = 8192 + 1024 + 131072)
HIP_VISIBLE_DEVICES=0 MOE_EXPERT_CACHE_MIB=8192 MOE_EXPERT_CACHE_DEVMAP=1 \
  $BIN -m "$MQ8" -ngl 99 -ncmoe 20 -sm layer -fa 1 -ctk q8_0 -ctv q8_0 -t 8 \
       -p 8192 -n 1024 -d 131072 -b 4096 -ub 4096 -r 1

# Inkling 2 Mini IQ3_S on a card that does not hold it (the looping MoE; -ncmoe 6 = the non-looping tail):
INK=/llm/models/Inkling-2-Mini/GSQ-RCO/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
HIP_VISIBLE_DEVICES=0 $BIN -m "$INK" -ngl 99 -ncmoe 6 -fa 1 -t 8 \
     -b 2048 -ub 2048 -p 512 -n 128 -d 0,16384 -r 2

# qwen4exp (PLE fully in RAM, gather automatic):
IQ4=/llm/models/Qwen3.8/Flash-Next/IQ4_NL/Qwen3.8-Flash-Next-IQ4_NL-PROJFIX-00001-of-00009.gguf
HIP_VISIBLE_DEVICES=0 MOE_EXPERT_CACHE_MIB=12288 MOE_EXPERT_CACHE_DEVMAP=1 \
  $BIN -m "$IQ4" -ngl 99 -ncmoe 48 -sm layer -fa 1 --lazy-mode off --load-mode none \
       -t 8 -p 8192 -n 1024 -b 2048 -ub 2048 -r 2
```

## Gotchas

* `-ncmoe 8` on the Q8_0 35B fits at `-ub 2048` but **OOMs at `-ub 4096`** - fewer offloaded layers
  means more expert bytes on the card.  Use `-ncmoe >= 12` with `-ub 4096`, or `-ub 2048`.
* `-ncmoe` and `MOE_EXPERT_CACHE_MIB` are independent: `-ncmoe` is a static placement, the arena is a
  persistent decode cache over the same host pool.  Set `MIB` large enough and the arena *is* `-ncmoe 0`
  for decode while prefill still streams from host.
* `--fit` knows nothing about the arena (it is allocated from free VRAM after `--fit`), so `-c`/`--fit`
  and a large `MIB` can both claim the same headroom.
* **A big MoE on 2 cards: pick `-ncmoe` from the RAM budget, not from the card.**  Flash-Next
  GSQ-RCO IQ3_XXS (71 GB) on 2x R9700, 4 slots / unified KV at `-c 40960`: **`-ncmoe 44`** keeps four
  layers' experts on the cards and pins **37.8 GB** of host experts (the arena then holds 100 % of them,
  22.1 + 21.2 GiB of slab per device), which leaves headroom on a 91 GB box; `-ncmoe 48` pins ~85 GB and
  the OOM killer takes the run (measured 2026-10-26, `WORKLOG.md` 261026.004).  Same rule for any quant:
  pinned host experts = (n_cpu_moe / n_layer_moe) x the expert bytes, and the arena needs them resident.
* **Windows: check which HIP runtime is loaded before you trust a pinned-host number.**  If the startup
  line says `HIP runtime ... from C:\Windows\System32`, that is the **display driver's** copy, not the
  ROCm/TheRock runtime, and its pinned host tier stops at ~9.3 GiB of adapter shared usage (issue #278)
  regardless of RAM -- so the pool caps out or latches off.  Put the ROCm/TheRock `amdhip64_7.dll` (and
  the rest of its runtime DLLs) beside the executable; the same binary then pins 16-40 GiB.  If you cannot
  switch runtimes, `MOE_HOST_POOL_PIN=0` closes the pinned tier (correct, slower).  See `README.md` →
  "Windows: use the ROCm (TheRock) HIP runtime".

## Build configuration: which KV cache types your build reads natively

`-ctk` / `-ctv` pick the KV cache type, and the flash-attention kernels for a `(type_K, type_V)` pair are
compiled in or they are not.  **A pair that is not compiled is not a refusal:** both operands are staged to
f16 for that op and the attention runs on the f16 path, on every layer and every step.  That is correct, and
it is slower at depth.

The list is the CMake option `GGML_CUDA_FA_QUANTS` (documented in `docs/build.md`).

| set | pairs | who ships it |
|---|---|---|
| **seven** (the delivery's source default since r433) | `f16`, `bf16`, `q8_0`, `q5_1`, `q4_0`, `iq4_nl`, `f8_e4m3` | a build straight from the patch set, no flag needed |
| **five** (the image set) | `f16`, `bf16`, `q8_0`, `q5_1`, `f8_e4m3` | the published containers (`CONTAINERS.md`), and any build that opts in |
| `all` | every one of the 81 combinations | opt-in, a long build |

Build with a set explicitly by adding the flag to your `cmake` line (or to `EXTRA_CMAKE_FLAGS` if you use a
build wrapper):

```bash
# the five-pair set: drop native support for q4_0, q4_1, q5_0, iq4_nl (what this project's images ship)
-DGGML_CUDA_FA_QUANTS='q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;f8_e4m3-f8_e4m3'

# the seven-pair set: the delivery's source default, every KV cache type this tree has kernels for, read natively
-DGGML_CUDA_FA_QUANTS='q4_0-q4_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3'
```

**Drop the small quants only if you do not use them.**  `q8_0` (`-ctk q8_0 -ctv q8_0`) is the usual
long-context choice and `q5_1` is nearly as small; if every run of yours is one of the five, the four
dropped pairs are dead weight: **422 against 267 HIP TUs** in a cold build (the FA instances are the build's
critical path) and proportionally more in a per-arch container library.

**Keep them if a `q4_0`, `q4_1`, `q5_0` or `iq4_nl` cache is in your rotation.**  The fallback is not a small
loss, and it is invisible at a shallow context:

| KV | d0 | d32768 | d98304 |
|---|---:|---:|---:|
| `q4_0`, pair compiled | 50.98 | 45.93 | 41.47 |
| `q4_0`, pair dropped | 50.10 | 41.24 | **32.16** |
| `f16`, either | 51.01 | 45.10 | 38.72 |

Measured 2026-12-02 (issue #412), 2 x R9700, `-sm tensor`, 27B Q4_K_M, `llama-bench -p 512 -n 128 -r 2`:
**-1.7 % at d0, -10.2 % at 32K, -22.4 % at 98K** for a `q4_0` cache, while f16 and q8_0 are flat.  A `q4_0`
cache with its pair compiled is *faster at depth than f16*, so there is no accuracy or VRAM trade here,
only speed.  `INVARIANTS.md` r404 has the rule.

**A dropped pair costs VRAM as well as speed, which is the other direction from what you would expect.**
The f16 staging path needs scratch in the compute buffer, and that scratch is reserved for the whole graph:
measured on 1 GPU with Qwen3.5-4B Q8_0, `-c 65536`, `-ctk/-ctv q4_0`, the compute buffer reads **69.70 MiB** with
`q4_0-q4_0` compiled and **342.40 MiB** without it (**+272.7 MiB**, and the run's peak VRAM 5.59 against 5.87 GiB).
The compiled pair set itself adds nothing VRAM-resident: the extra instances live in the `.so`'s device bundle
(401.9 MB at five pairs, 505.6 MB at the seven-pair default, 641.0 MB at the nine-pair set r404-r432 shipped) and are loaded on demand, so a 4B run at `-c 4096` reads the
same peak VRAM within 12 KiB.

**Check what a build actually compiled** before you trust a number, because a pair set is a `CMakeCache`
value and a stale build dir keeps the old one:

```bash
grep GGML_CUDA_FA_QUANTS build/CMakeCache.txt        # the set this dir was configured with
# or, at runtime (a missing pair says so once per type, at WARN, so -lv 2 on llama-cli shows it;
# llama-server's default threshold already does):
#   no FlashAttention tile/MMA kernel compiled for K/V type q4_0, converting K and V to f16 instead (slow).
#   Add "q4_0-q4_0" to GGML_CUDA_FA_QUANTS to compile it.
```

Note that `--fit` sizes the prefill staging arena for a fallback type too (the f16 copy is real memory), so
a small-quant cache on a five-pair build can also change the placement `--fit` picks.  Build the pairs you
run and the question does not arise.

## Verify your build (recommended)

The always-on expert **gather** must not corrupt the tile: the r29 regression was an under-sized gather
head pad that only bit IQ4_XS (the gate set had used IQ4_NL).  The r30 gate checks, for **every** qwen4exp
quant present, that the gather-ON output is coherent (no `////`) and matches the gather-OFF output:

```bash
# both runs per quant (IQ3_XXS/IQ4_NL/IQ4_XS/Q4_K_M by default)
QUANTS="IQ4_NL IQ4_XS" ./scripts/gate-qwen4exp-quant-coherence.sh
```

It needs no `MOE_EXPERT_CACHE_MIB` (the gather is the always-on half) and exits non-zero on a corrupted
or non-transparent quant.  A `////` in the gather-ON output is a hard failure; a hash mismatch is a WARN
by default (qwen4exp `-sm tensor` is run-to-run nondeterministic at temp 0) and `STRICT=1` makes it a
hard failure.  See `WORKLOG.md` 2026-10-02 (r30).
