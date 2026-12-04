# `gpu-multi/` — the 2- and 3-device arm harness (`HANDOVER-3GPU.md` §2's arms, both split modes)

The multi-GPU continuation of `s3/`. **Read this before quoting a number here**: every arm carries the six pins of
`s3/README.md` (applied by `arm.sh`) plus an explicit device set and `--split-mode`, because every campaign number
before 2026-12-04 was a single-device one.

**Qwen3.8-27B: `-ub`/`-b` 1024, never more** (the maintainer's ruling, 2026-12-04).  The pins' `-ub 4096` is the
**Flash-Next** prefill pin of `s3/README.md` (its prefill is 938 t/s at `ub 512` and 2 321 at 8192); on the dense
27B a wider ubatch buys nothing and only eats VRAM.  The 2026-12-04 matrix below was taken at `-ub/-b 4096` -- its
decode figures stand (they are VRAM/link bound, not prefill bound), but a 27B arm run from here uses 1024.

```bash
./build.sh                                   # build + FAIL LOUDLY (never leaves a stale binary)
M=/llm/models/Qwen3.8/27B/Q4_K_XL/Qwen3.8-27B-UD-Q4_K_XL.gguf      # the campaign's dense model
P12=$HOME/.cache/rdna-boosts/s3prompts/prose12.txt                 # 63 015 tokens (63 004 after tokenising)

# arm.sh LABEL MODEL CTX WINDOW NTOK UB B DEVICES SM [ENV=VAL ...] [-- extra cli args]
#   the dense 27B takes UB=B=1024 (see above); the Flash-Next arms of s3/ take 4096
./arm.sh d27-4k-2gL-stage  "$M" 131072 8192 64 4096 4096 0,2 layer
./arm.sh d27-4k-2gL-nostage "$M" 131072 8192 64 4096 4096 0,2 layer LLAMA_KV_STAGE=0
./arm.sh d27-4k-2gT-stage   "$M" 131072 8192 64 4096 4096 0,2 tensor LLAMA_KV_STAGE_META=1
./arm.sh d27-4k-3gL-stage   "$M" 131072 8192 64 4096 4096 0,1,2 layer -- -ts 2,1,2
# a census arm: no rate claim, RATE_LV='-lv 4' + LLAMA_KV_STAGE_DEBUG=1 (the mirror/ring lines are INFO)
RATE_LV='-lv 4' ./arm.sh census ... layer LLAMA_KV_STAGE_DEBUG=1
```

`arm.sh` prints one TSV row (label, model, devices, split, window, n, prefill, decode, prompt tokens, text hash,
log). `build.sh` exists because `cmake --build … | grep | tail` returns `tail`'s status: on 2026-12-04 a compile
error was read as success and an arm silently measured the previous binary. `arm.sh` now refuses a stale binary.

## The box, measured (this is why several conclusions below are lane-width ones)

| | dev 0 | dev 1 | dev 2 |
|---|---|---|---|
| physical link | PCIe 5.0 **x8** (shared x16 bifurcation with dev 2) | PCIe 5.0 **x4** (M.2 riser) | PCIe 5.0 **x8** |
| H2D ceiling alone (`hipmulti-h2d.cpp`) | 28.7 GB/s | **14.5 GB/s** | 28.7 GB/s |
| H2D under contention | 23.5 | 14.5 (never moves — it is at its ceiling) | 23.4 |

`LnkSta` reports x16 for all three (the logical presentation); the achievable copy rate is the physical one.
Aggregate H2D: **57.3 GB/s for 0+2, 61.4 GB/s for all three** — adding the x4 card to the x8 pair buys **+4 GB/s**
while taking 5 GB/s from each of the others. Consequence: **for a windowed KV, devices 0,2 is the configuration;
the x4 card is a net loss** (2 gT staged 18.5 → 3 gT 14.8, or 17.4 with `-ts 2,1,2`).

## The matrix (Q4_K_XL, 63 k, `-ub/-b 4096`, `-n 64`, greedy, `-c 131072`, `-lm mmap`)

**Text is `sha=b9fb42a81e6f` in every single arm below** — the stage, the fan-out, the partition and the split mode
are all text-neutral. Decode t/s:

| config | resident (W 0) | windowed staged | windowed `LLAMA_KV_STAGE=0` |
|---|---:|---:|---:|
| 1 GPU (layer) | 27.6 | **15.1** | 10.4 |
| 2 GPU 0,2 (layer) | 23.0 | 12.5 | 9.4 |
| 3 GPU (layer, `-ts 2,1,2`) | 21.9 | 11.8 | 7.8 |
| 2 GPU 0,2 (tensor) | 42.3 | 18.4 in place / 15.7 fan-out | 18.4 |
| 3 GPU (tensor, even) | **50.3** | 14.8 in place / 14.1 fan-out | — |
| 3 GPU (tensor, `-ts 2,1,2`) | 46.2 | 17.4 in place / 14.1 fan-out | — |

Prefill is **flat across device counts in a layer split** (1 002 / 1 006 / 1 008 t/s at `ub 4096`) and scales only
under a tensor split (1 012 → 1 667 → 1 679 t/s). A layer split here is a serial chain with host-staged handoffs
(the boot log: *"the driver refused peer access … copies between those two devices stage through host memory"*):
resident decode **degrades** 27.6 → 17.2 → 15.9 going 1 → 2 → 3 devices.

Read the two tensor rows that differ only in the ratio: **resident wants an even split** (parallel compute, the
step is the largest share: 50.3 vs 46.2) and **a windowed run wants the bandwidth-proportional `2:1:2`**
(17.4 vs 14.8). So `-ts` is mode-dependent, not a fixed policy.

## The lane-width scaling law (1 GPU, vs the campaign's x16 1-GPU box)

| arm | here (x8) | `PROGRESS.md` §S3.4 (x16) | ratio |
|---|---:|---:|---:|
| resident | 27.6 | 28.0 | 0.99 |
| `LLAMA_KV_STAGE=0` | 10.4 | 15.3 | 0.68 |
| staged | 15.1 | 24.7 | 0.61 |

Resident is VRAM-only and unchanged; **both link-bound arms scale with the lanes**. The load-mode interaction of
§S3.9 reproduces with the same factor: `-lm mmap` 14.3, `mmap`+`LLAMA_LOAD_ANON_MLOCK` 14.3, `-lm dio` **9.4**
(0.66), `dio`+the adapter 14.3. So `mmap` is already the adapted-equivalent path; the absolute numbers on this box
are lane-limited, not loader-limited.

## Six findings this harness produced (details in `PROGRESS.md` → *the multi-GPU box*)

1. **Two process-global event sets aborted every ≥2-device staged run** (`invalid resource handle`): the fill-rate
   samples in `ggml_cuda_kv_stage_fill` and the wait-exposure samples in `ggml_cuda_kv_stage_begin`. Both are now
   per device, and created only under their diagnostic (the census that reads them is itself debug-gated).
2. **The per-cache layer registry had to be per REGION** (`g_kv_stage_caches` keyed by `(cache, region)`): in a
   layer split both devices declared into one entry and the second child erased the first's pointers — 44 of 176
   launches declined, and the stage measured 11.0 instead of 12.5 t/s (2 devices) / 8.9 instead of 11.8 (3).
3. **The tensor-split "decline" was dead code**: `ggml_backend_dev_is_meta(buft->device)` is false because a Meta
   buffer *type* carries no device, so the §6.2 branch never ran and the decline it was credited with was the range
   resolver failing on the Meta VA. The predicate is `ggml_backend_buffer_is_meta(buf)`.
4. **A Meta KV's per-graph K/V views are unallocated at declare time** (`k->data = 0x2000…`, `k->buffer = NULL`),
   so a fan-out cannot take the children from them; the `view_src` **root** (the cache tensor) is allocated and is
   what `ggml_backend_meta_buffer_simple_tensor()` is keyed on. With that, the stage engages per child:
   `declare 336/672 ok`, `begin 1056/0 declined`, `RING: 2 slot(s) of 60.00 MiB, staged 463/464`, `bad 0` under
   `LLAMA_KV_STAGE_VERIFY=1`. **It is opt-in (`LLAMA_KV_STAGE_META=1`) because it is a 15 % LOSS**: 18.4 → 15.7
   t/s at 63 k and a wash at 136 k (10.0 vs 10.0), because a tensor split already reads the spill in place on
   every card in parallel, so the fill only adds a second consumer of the same host budget. Graph capture is not
   the cause (`LLAMA_KV_STAGE=0 GGML_CUDA_DISABLE_GRAPHS=1` = 18.5 = with graphs).
5. **A declined stage still builds and maintains the mirror**: 1 344 MiB pinned per device plus 224 mirror fills
   per run, read by nobody. It should be declined together with the ring.
6. `-ts 2,1,2` is worth **+18…+33 %** on the link-bound arms and is neutral/negative on the resident ones.

## Owed

The Flash-Next host-expert arms of `HANDOVER-3GPU.md` (arms 3-6: resident-experts, host-experts, window+pool, and
the 1 M-cell ceiling pair) at 2 and 3 devices — the window's VALUE axis is measured there, and its stage is inert
on that model by construction (`PROGRESS.md` §S3.5: its prefill attention is `ggml_flash_attn_qsa`). Also owed:
`scripts/gate-prefill-logits.sh --ab "LLAMA_KV_STAGE=0"` at one multi-device point, `gate-kv-residency.sh`, and
`check-gpu-faults.sh` over every quoted log.

## Flash-Next (the host-expert / QSA shape) — decode is solid, prefill is NOT readable yet

`-ncmoe 48 -lme mirror`, `-ub/-b 4096`, 63 k prompt, `-n 2000`, `MOE_EXPERT_HEATMAP=load` + the sidecar
`chmod 444` (the prior is `56fe9519aa23a227…` on this box, unchanged across the session), `-lm mmap`.

| config | prefill t/s | decode t/s |
|---|---:|---:|
| 1 GPU layer, resident | 1 898 | 44.7 |
| 1 GPU layer, W 8192 | 1 549 | **40.8 (−8.7 %)** |
| 2 GPU 0,2 layer, resident | 2 212 | 27.6 |
| 2 GPU 0,2 layer, W 8192 | 1 722 | **27.4 (−0.7 %)** |
| 2 GPU 0,2 tensor, resident | 2 993 | **53.2** |
| 2 GPU 0,2 tensor, W 8192 | 2 473 | **45.0 (−15.4 %)** |
| 3 GPU tensor even, resident | 2 974 | **54.2** |
| 3 GPU tensor even, W 8192 | **not readable** (577 / 2 585 / 1 815 / 1 754) | 42.9-44.5 (−18…−21 %) |
| 3 GPU tensor even, W 8192, `-n 8` census arm | 1 754 (one run) | **not a rate** (`-n 8`) |
| 3 GPU tensor `2:1:2`, W 8192 | 731 (one run) | 42.9 |
| 3 GPU layer `2:1:2`, W 8192 | 1 063 (one run) | 24.2 |

* **Decode**: tensor split is the only mode that scales on this shape (44.7 → 53.2 → 54.2), a layer split *loses*
  (27.6 at 2 devices, i.e. the serial chain plus the expert arena halving per device).  The window's decode cost
  grows with device count under tensor split (−8.7 % → −15.4 % → −18…−21 %), which is the opposite of what "the
  read is now parallel on every card" predicts and is **not explained** — it is the open item below.
* **Prefill is NOT a number here yet.**  The same command, same text (`sha=79d5910c0fd9`), same warm/cold state
  control, reads 576.7 / 2 585.4 / 1 815.2 t/s on three runs (and 1 753.7 at `-n 8`).  Decode is stable ±3 % and the
  text is identical, so it is a prefill-side transient, not a wrong answer.  **§S3's transport flip does not
  explain it**: this configuration prints no `transport: fill` decision at all (the expert cache holds the whole
  40 925 MiB set at 100 % residency, so the host-read selector never runs).  Next instrument: `lm/probe.sh`
  (the `/proc` + sysfs sampler) across the prefill, and `rocm-smi` clocks — do not quote an FM multi-GPU prefill
  rate until it is stable, per `s3/README.md` rule 1.
* **Flash-Next decode is only a rate at `-n 2000`** (`PROGRESS.md` §S3.4: expert-streaming dominated; the same 1 M
  cell arm read 37.6 t/s at `-n 8` and 61.9 at `-n 2000`).  Every decode column above is `-n 2000`; the `-n 8` row
  is a census arm and its decode figure must not be quoted.  The trace comparison in `PROGRESS.md` §S4 is the
  *dense 27B*, where `-n 64` is the campaign anchor and `-n 8` is too short (graph realloc + spill growth).
* **`-n 2000` text is not an oracle** (`TODO` #412): every FM arm above has a different `sha`, which is expected.
  Exactness on this shape owes a `-n 20`/KLD arm, not a hash at 2 000 tokens.

## Why the tensor-split stage LOSES: the transport wins, the system loses (measured 2026-12-04)

The question this answers: staging moves the same bytes faster than the in-place read, so how can it be slower?
`rocprofv3 --kernel-trace --memory-copy-trace`, **dense 27B, `-n 64` (its steady state), 63 k, 2 devices (0,2),
tensor split, W 8192**, last 1 s of the trace as the window (~500 FA launches sampled).  Both raw traces are kept
as the last 2.0 s of each run, gzipped, with their `rocprofv3` stdout (the exact command line) — see
[`logs/README.md`](logs/README.md):

| per launch, steady state | in-place | staged | change |
|---|---:|---:|---:|
| FA decode `flash_attn_ext_f16<256,256,4,8>` | 2.052 ms | **0.190 ms** | **10.8× faster** |
| `ggml_cuda_ar_kernel` (all-reduce) | 0.0113 ms | 0.0555 ms | 5× slower |
| `mul_mat_vec_q_ksplit<q?,1,false>` | 0.043 ms | 0.061 ms | 1.4× slower |
| copy-engine busy per 1 000 ms | **0.4 ms** | **528 ms** (73 % hidden, 145 ms exposed) | the fills |
| kernel-busy per 1 000 ms | 951 ms | 792 ms | starved |
| decode | 17.8-18.4 t/s | 15.3-15.7 t/s | −12…−15 % |

Per token: FA **−30 ms**, every other kernel class **+27 ms**, exposed fill **+9 ms** → net **−7 ms/token**.
**Staging does exactly what it was built to do** (the attention read stops waiting on PCIe) and the win is eaten by
a broad inflation of the rest of the graph while the copy engine runs.  That is `PROGRESS.md` §S3.7/§S3.8's
signature (small kernels 1.5-6.6× slower, equal dispatch counts, identical copy volume), whose cause was never
named on this box (`/sys/kernel/debug/kfd/proc/<pid>/` exposes only `pasid_*`, so rocm #12528's `evicted_ms` is
unreadable).

### Hypotheses tested and REFUTED (do not repeat these)

| hypothesis | arm | result |
|---|---|---|
| the fills lack slack to hide in | `LLAMA_KV_STAGE_SLOTS/AHEAD` = 2/1, 4/3, **8/7** | 15.7 / 15.7 / 15.7 — no effect |
| the mirror is not really pinned (so the copy is host-synchronous) | `LLAMA_KV_STAGE_HOSTALLOC=1` (`cudaMallocHost`) | 15.6 — no effect |
| the registered alias is the slow addressing | `LLAMA_KV_STAGE_ALIAS=1` | 15.7 — no effect |
| graph capture is declined in the staged arm | `STAGE=0 GGML_CUDA_DISABLE_GRAPHS=1` on the in-place arm | 18.5 ≡ 18.4, and both traces show ~17.5 k launches per 700 ms (capture declined in BOTH arms) |
| **the all-reduce shares the copy engine** (peer access is refused here: `rocm-smi --showtopo` = PCIE, 2 hops) | **all five AR arms**: default, `nccl`, `ce`, `hybrid`, `q8ce` | in-place 18.4/17.8/18.4/–/18.4, staged 15.7/15.3/15.6/15.7/15.7 — **invariant**, so the AR transport is exonerated |
| the KV transport itself | the per-launch numbers above | **exonerated**: the FA is 10.8× faster with the stage |

### The window ladder under a tensor split — the staged penalty is PER BYTE and does not reorder away

| 2 devices (0,2) tensor, 63 k, `-n 64` | resident (W 0) | W 32 768 | W 8 192 |
|---|---:|---:|---:|
| in-place (stage declined) | 42.3 | **27.6** | 18.4 |
| staged (fan-out) | 42.3 (no-op) | 21.1 | 15.7 |

Halving the fill did NOT flip it: the in-place arm gained +50 % and the staged arm +34 %, so the gap widened
(−15 % → −24 %).  Per step (compute alone is 24 ms, from the W 0 row): in-place ≈ **17 ms/GiB** of streamed read
falling to **13** at a quarter of the bytes; staged ≈ **22** and **25**.  The staged path therefore carries a
**fixed per-byte penalty about twice the in-place read, and it does not shrink with the transfer** — which is why
ring depth, pinning, the alias, all five AR arms and any reordering cannot touch it.  Consequence: **do not
serialise the fill against the all-reduce** (the AR-free compute span, ~1 ms per block, is shorter than one fill,
~2 ms, so gating it there only converts hidden copy into exposed copy; ceiling ≈ the in-place rate, not better).

### The closing selection rule (both boxes, all splits measured)

| configuration | in-place | staged | resident | staged % of resident |
|---|---:|---:|---:|---:|
| 1 GPU x16, W 8192 | 15.3 | **24.7 (+61 %)** | 28.0 | 88 % |
| 1 GPU x8, W 8192 | 10.4 | **15.1 (+45 %)** | 27.6 | 55 % |
| 2 GPU 0,2 layer, W 8192 | 9.4 | **12.5 (+33 %)** | 23.0 | 54 % |
| 2 GPU 0,2 layer, **W 32768** | 16.2 | **20.5 (+27 %)** | 23.4 | **88 %** |
| 3 GPU layer 2:1:2, W 8192 | 7.8 | **11.8 (+51 %)** | 21.9 | 54 % |
| 2 GPU 0,2 tensor, W 8192 | **18.4** | 15.7 (−15 %) | 42.3 | — |
| 2 GPU 0,2 tensor, W 32768 | **27.6** | 21.1 (−24 %) | 42.3 | — |
| 1 GPU `-sm tensor` (1 rank, no AR), W 8192 | 10.4 | **15.1 (+45 %)** | 27.6 | 55 % |
| 2 GPU 0,2 tensor, Flash-Next (QSA), W 8192 | **44.0** | 39.9 (−9 %) | 53.2 | — |

**A 1-device `-sm tensor` is NOT a tensor split for this rule** (measured 2026-12-04): it creates no Meta KV and no
AR, the stage stays enabled by default, and it reads the plain single-GPU staged rate (15.1 vs 10.4 in place).
So the rule must be expressed on the AR, not on the split-mode enum — there are four spellings now
(`layer`, `tensor`, `relaxed-tensor` from block 0300, `row`), and a "disable on tensor" test would miss
`relaxed-tensor`.  The local predicate the code already has is `ggml_backend_buffer_is_meta(KV buffer) &&
n_children >= 2`, which is exactly "this graph owes an all-reduce".  Flash-Next confirms the direction on a
different mechanism: 2 devices tensor, `-n 2000`, in-place **44.0** vs fan-out **39.9 (−9 %)**, text identical.

**Staging is selected iff the KV is per-device** — a single GPU or a LAYER split, i.e. exactly the configurations whose
graph has no all-reduce.  A row-split (tensor) KV runs **in-place**: every layer owes an AR, the staged path carries a
per-byte penalty about twice the in-place read, and it is invariant across ring depth, pinning, the alias, all five
all-reduce arms and the window ladder.  The predicate is local and safe: `ggml_backend_buffer_is_meta()` on the KV
buffer (which is also what the fan-out gate uses — the default is already correct).

**And size W as large as the VRAM allows**: at W 8192 staging reaches 54 % of resident, at W 32 768 **88 %** — the
earlier "x8 lane cap" was really the fill size, not the lanes.  The delivery's own WARN ("judge W against the depth
you actually run") is the load-bearing advice, not an aside.

Practical verdict for a tensor split on a multi-GPU box: `W 0` if the KV fits (42.3), else the **largest W that
fits with the in-place read** (27.6 at W 32 768 = 65 % of resident), and staging opt-in only.

The one lever nobody has tried, and the one the evidence points at: the interference arrives with **the copy engine
running**, not with any buffer or queue we control.  A fill that is a **device pull** (a copy kernel reading the
pinned mirror through the aperture, on the compute stream, no SDMA) would test that directly — it is also the only
variant that matches how the *winning* arms move their bytes.  Not built; it is a design decision for the
maintainer, and the `-n 2000`/P2P confounds above have to be settled first.
