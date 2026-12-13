# Diagnosis: `--moe-cache-cpu-share > 0` aborts in the delivery's scheduler

Companion to [`README.md`](README.md).  This file is the *finding*: what the reporter saw, the mechanism, the
reproduction on this box, and the open question the campaign must answer before it changes code.  The option
semantics are in [`OPTION-MAP.md`](OPTION-MAP.md); the steps are in [`PLAN.md`](PLAN.md).

All line references are the r506 tree (`release.json.tree` = `982c1796b`, fork chain tip `c9ea36152`); the 2x2 and
§3.2/§3.3 were measured at r501 and re-confirmed at r506, §3.4 and §4 were measured at r506.

---

## 1. The report (issue #494)

`@geekyjackson`, RX 7900 XTX (gfx1100, 24 GiB), Ryzen 9 9950X, 62 GiB RAM, Qwen4-35B-A3B UD-Q6_K_XL plus the BF16
engram file (`--ple`), `-c 65536`, `--cpu-moe --load-mode none`, and:

```yaml
environment:
  MOE_EXPERT_CACHE_MIB: 0        # the delivery's cache OFF
command: ...
  --moe-cache-mib 5000           # upstream's cache ON, 5 GiB total
  --moe-cache-cpu-share 1.0      # 100 % of upstream's misses on the CPU
```

`llama-server` aborts during warmup.  Their log's last lines before the abort:

```
0.00.785.692 I impl: 24.61 GiB of mmap'd host experts, 56.78 GiB of memory available, direct I/O off
0.00.785.694 I impl:      ROCm0 MoE cache size =  4998.16 MiB for 25200.00 MiB of host experts, 100% of the misses on the CPU
0.00.785.695 I impl: 40 layers, q6_K:  2022 slots (19.7%, 6.3 tokens worth)
0.00.801.192 I cmn  common_init_: warming up the model with an empty run - please wait ... (--no-warmup to disable)
/app/ggml/src/ggml-backend.cpp:3904: GGML_ASSERT(id >= 0 && id < n_expert) failed
```

The backtrace is `llama_context::graph_compute` -> `process_ubatch` -> `decode` -> `common_init_from_params`, i.e. the
warmup decode, and the assert site is the delivery's scheduler, not a kernel.

Their `--cpu-moe` produced `ROCm0` 2441.78 MiB of device weights, `ROCm_Host` 515.31 MiB, `ROCm_HostMap` 25200.00 MiB
and `CPU_Mapped` 39063.38 MiB, with one `moe_cache_set_host_pool: host pool enabled: the loader's explicit budget
(-lme N)` line: the delivery's host tier (a mirror pool) was doing its job.  So the tier, the placement and
`--load-mode none` are all normal; only the cache state and upstream's CPU share are unusual.

---

## 2. The mechanism

Three pieces meet, and each one is correct on its own.

**(a) The delivery's host-expert offload relaxation.**  `ggml_backend_cuda_device_offload_op`
(`ggml/src/ggml-cuda/ggml-cuda.cu:16096`) answers two ways for a routed op:

* `:16104` a cache-band clause: `moe_cache_enabled() && op->op == GGML_OP_MUL_MAT_ID && op->ne[2] <= ...` -> GPU;
* `:16130` the **#323 host-expert clause**: `ggml_cuda_moe_host_offload() && op->op == GGML_OP_MUL_MAT_ID` and the
  weight's buffer type is the host-expert tier -> GPU, at **any** width;
* otherwise `:16137` the generic `get_op_batch_size(op) >= GGML_OP_OFFLOAD_MIN_BATCH` (default 32) decides.

The #323 clause exists because the delivery's host tier is not a plain host weight: the GPU reads it through the
arena/pool/transport, so the CPU arm is dominated on both counts (recorded in the comment at `:16112-16127`).

**(b) Upstream's CPU-share graph.**  With `cpu_share > 0`, `build_lookup` (`src/llama-moe-cache.cpp:1497-1516`)
allocates `cpu_map` (`I32 [1, n_expert]`, host) and builds a second `MUL_MAT_ID` chain whose ids are
`GET_ROWS(cpu_map, ids)`, reshaped to the router's shape.  `plan()` writes `-1` into every expert the CPU arm does not
compute (`:1369-1375`) and leaves the current pass's CPU misses as their real ids.  `build_experts` (`:1518-1532`)
builds the cached chain and the CPU chain and adds them.

So the CPU chain is a host-resident routed table (the model's expert weights) whose routing ids are **mostly -1**.
Its weight has exactly one `MUL_MAT_ID` consumer (the cached chain reads the arena bank, not the host table).

**(c) The delivery's scheduler readback.**  `ggml_backend_sched_copy_input` (`ggml/src/ggml-backend.cpp:3690-...`)
sees that host-resident routed input, finds its single consumer (`:3816-3830`), reads the routing ids to build the
used-expert set, and asserts:

```c++
GGML_ASSERT(id >= 0 && id < n_expert);      // ggml/src/ggml-backend.cpp:3904
```

`-1` is outside the table, so it aborts.  This is the delivery's assumption stated in D208 (**"no graph in this tree
emits an `id == -1`"**, `archive/work/upstream-rebase-261206/DECISIONS.md`), meeting the graph that falsifies it.

**The kernel side is not the problem.**  The delivery's and upstream's routed kernels are built for -1:
`mmid.cu:336,355` sort a negative id into a skipped bucket, `mmvq-moe.cu:96` returns before reading an expert (that
guard was landed by HOP-11's carry fix for exactly these op-matrix cases), and the delivery's fused chains never emit
-1 themselves (D208).  Only the host-side readback refuses it.

---

## 3. The reproduction (gfx1201)

Setup: one R9700, ROCm 10.2, `HIP_VISIBLE_DEVICES=0`, Qwen3.6-35B-A3B UD-Q4_K_M (37 `q5_K` + 3 `q6_K` expert
tables, 18662 MiB of host experts under `-ncmoe 40` / `--cpu-moe`), `--moe-cache-mib 5000`, `--load-mode none`,
`--ctx-size 65536`, `-p "The capital of France is" -n 8 --seed 42 --temp 0 --no-display-prompt --single-turn`,
`-lv 4` where a census was wanted.

### 3.1 The 2x2 (`--moe-cache-cpu-share 1.0` in every arm)

| `MOE_EXPERT_CACHE_MIB` | placement | verdict |
|---|---|---|
| `0` | `--cpu-moe` | **abort**, `ggml-backend.cpp:3904`, identical to the reporter's |
| `0` | `-ncmoe 40` | **abort** (core dumped) |
| unset (`auto`) | `--cpu-moe` | runs |
| unset (`auto`) | `-ncmoe 40` | runs |

The failing arm is byte-for-byte the reporter's failure (same file, same line, same assert) on a different arch, a
different model family and a different quant.  The trigger is the delivery's cache being **off**; the placement
spelling and the arch do not matter.  `--moe-cache-cpu-share 0.0` runs in every cell (control).

The verbatim commands:

```bash
M=/llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
COMMON="-ngl 99 -m $M --load-mode none --moe-cache-mib 5000 --moe-cache-cpu-share 1.0 \
        --ctx-size 65536 -p 'The capital of France is' -n 8 --seed 42 --temp 0 \
        --no-display-prompt --single-turn -lv 4"

# abort
HIP_VISIBLE_DEVICES=0 MOE_EXPERT_CACHE_MIB=0  ./build-rocm/bin/llama-cli $COMMON --cpu-moe
HIP_VISIBLE_DEVICES=0 MOE_EXPERT_CACHE_MIB=0  ./build-rocm/bin/llama-cli $COMMON -ncmoe 40
# runs
HIP_VISIBLE_DEVICES=0                         ./build-rocm/bin/llama-cli $COMMON --cpu-moe
HIP_VISIBLE_DEVICES=0                         ./build-rocm/bin/llama-cli $COMMON -ncmoe 40
```

### 3.2 The upstream option is INERT when the delivery's cache is on

Same shape, `--ctx-size 8192`, `-n 24`, hashed with `scripts/extract-generated.py` (the delivery's text extractor,
because a naive slice does not reproduce a llama-cli text):

| arm | text |
|---|---|
| `--moe-cache-cpu-share 1.0` | `110 chars sha=461ca8cd0e88` |
| `--moe-cache-cpu-share 0.0` | `110 chars sha=461ca8cd0e88` |

One text.  Either upstream's cache never reached `n_filled == n_slots` on this width (so `share_q` stayed 0, §2(b) of
`OPTION-MAP.md`), or the delivery's copy path consumed the input before the CPU arm's ids could be read.  Either way,
with the arena on, `--moe-cache-cpu-share` is **not** a semantic win or a hazard: it is absorbed.  That is
"accidentally safe, semantically confusing", and it is not a state to recommend to anyone until P1 names why.

### 3.3 What each engine actually was doing

| arm | census |
|---|---|
| delivery's engine alone (`-ncmoe 40`, no `--moe-cache-mib`) | `arena 18662.0 MiB of 18662.0 MiB host experts (100.0 % residency)`, `tables=120, slots=30720`, `fills=30720 evictions=0`, 136 t/s prompt / 111 t/s generation |
| upstream's engine on, share 0 (`--moe-cache-mib 1024 -ncmoe 40`) | delivery census `tables=0, slots=0, resident=0.0 MiB total (budget auto MiB/device)`; upstream `1022.39 MiB ... 518 slots (5.5 %) + 41 slots (5.3 %)`, 8.6 t/s prompt / 19.2 t/s generation |

Both are smoke figures from a 9-token prompt, not benchmarks; the residency difference is the point, not the ratio,
and the second row is the "both engines on" state that no gate covers: the delivery's engine registered **no tables**
while upstream held the bytes.  (§3.4 names why that second row is not two engines sharing the work.)

### 3.4 P1's arms: what the mask is, and the one configuration that honours the share

One shape throughout, r506, `--moe-cache-mib 5000`, `-p "The capital of France is"`, `-n 8|24`, `--cpu-moe`,
`--load-mode none`, `HIP_VISIBLE_DEVICES=0`:

| arm | `MOE_EXPERT_CACHE_MIB` | `GGML_MOE_HOST_OFFLOAD` | verdict |
|---|---|---|---|
| share via the **env form** (`LLAMA_ARG_MOE_CACHE_CPU_SHARE=1.0`) | `0` | default | **abort**, same site |
| share `1.0`, relaxation stood down | `0` | `0` | **runs**, and the CPU arm *computes*: `ubatch <= 8: hits = 2338, misses = 1811 (431 on the CPU)` |
| share `0.0`, same | `0` | `0` | runs, `(0 on the CPU)` |
| share `1.0`, arena enabled | unset | default | runs, `(0 on the CPU)` |
| `MOE_EXPERT_CACHE_MIB=auto_` (an unparseable value), share `1.0` | `auto_` | default | **abort** -- `atoll` reads it as `0` |

Text, all four running arms, `-n 24`, pinned (`MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`, no `-lv`):
`110 chars sha=461ca8cd0e88`, i.e. **one text**, including the arm where the CPU really computed 431 misses.  So no text
arm can see this class even when the option is honoured -- the census is the only oracle, as the campaign warned.

---

## 4. The masking path, named (P1, 2026-12-13): the CPU arm is never BUILT while the arena is enabled

It is not a copy-path early-out.  With the arena enabled the scheduler never sees a host expert table at all: the only
host weights it copies are upstream's slot maps (`in=moe_cache.slot_map-N`, no `MUL_MAT_ID` consumer, i.e. the `else`
branch), and the exit census reads `takeover=0 decline_all=0 get_ok=0`, `staged in-place: set=0 served=0 declined=0`,
`fills=0`.  None of the four early-outs the campaign listed fires, because the *graph* has no CPU chain in it.

**The mechanism.**  Upstream builds that chain only when `get_cpu_map()` returns a map, and it deliberately refuses to
when "the scheduler would run the CPU part on a device that offloads such batches from host weights"
(`src/llama-moe-cache.cpp:1236-1255`): it builds a bare `MUL_MAT_ID` **probe** -- `probe.op`, `.type`, `.ne[0..3]` set,
**no `src[0]`** -- and asks every device `ggml_backend_offload_op(dev, &probe)`.  Block `0008`'s cache-band clause
(`ggml/src/ggml-cuda/ggml-cuda.cu:16170`: `moe_cache_enabled() && op->op == GGML_OP_MUL_MAT_ID && op->ne[2] <=
MOE_EXPERT_CACHE_MAX_TOK`) answers **true** for that probe, so `get_cpu_map` returns `nullptr`, `build_lookup` never
creates `cpu_ids` (`:1468`, `:1510`) and `build_experts` adds no CPU chain.  No CPU chain, no `-1` ids, nothing for the
readback to assert on.

With the arena off the same probe falls to the generic rule, `get_op_batch_size(op) = op->ne[2] = n_tokens >=
GGML_OP_OFFLOAD_MIN_BATCH` (32): at a 2-token width it answers **false**, the map is built -- and the *real* op, which
carries its `src[0]` host-expert weight and therefore matches the #323 clause at any width (`:16196-16203`), is placed
on the GPU, where the readback meets `-1`.

**Measurement.**  `-lv 5 GGML_SCHED_DEBUG=2` on both arms (r506): every `MUL_MAT_ID` node in both graphs is on
`ROCm0` -- the CPU arm was never a *placement* question; the cache-off arm puts it on the GPU too, which is the bug.
Per layer the cache-off decode graph carries **six** routed ops (cached chain + CPU chain) against **three** with the
arena on, and the reserve counts read `nodes 3833 / 4340, splits 123 / 162` off against `3826 / 4060, splits 120 / 42`
on.  A temporary `LLAMA_LOG_INFO` in `build_lookup` (reverted; no delivery change) reads `cpu_share=1.000 n_zero=8` in
both arms and `cpu_map=no` **441/441** times with the arena on, `cpu_map=yes` **242/242** with it off.

**So the absorption in §3.2 is a graph upstream declined to build, not a copy the cache consumed.**  While the
arena is enabled, `--moe-cache-cpu-share` is not "honoured badly" -- it is not reachable, and that is why the two
share values read one text.  The `arena` cell is genuinely safe *for this class*: with the chain absent there is no
negative id to meet.  It is safe by construction, not by luck, and the construction is the delivery's offload
predicate.

**The contradiction is the defect.**  One predicate answers two questions with two clauses, and they disagree exactly
where upstream relies on the probe: the probe has no `src[0]`, so the #323 host-expert clause (which reads
`op->src[0]->buffer`) can never fire for it, while the cache-band clause fires only while the arena is enabled.  So a
host-expert routed op that the delivery will put on the GPU **whatever the width** (the #323 rule) is measured by
upstream as "not offloaded at 2 tokens", and a CPU arm is built for it.

**The mask's radius is `moe_cache_enabled()`, not an explicit `0`.**  It is also cleared at run time by the
non-slot-uniform check (`moe-expert-cache.cu:7694`), the GTT cap refusal (`:7722`) and the shared-pool/APU guard
(`:8014`, `:8026`), and the budget is parsed with `atoll` (`:1764`) -- so a plausible spelling like
`MOE_EXPERT_CACHE_MIB=auto` **is** `0`, and reaches the crash (§3.4).  The crash therefore sits on a **supported**
delivery configuration (the "no VRAM for an arena" arm this repo recommends), not on an unreachable foreign one.

**The honoured arm exists, and it is the configuration the delivery does not recommend.**  With the arena off **and**
`GGML_MOE_HOST_OFFLOAD=0` (the #323 relaxation stood down), upstream's CPU arm stays on the CPU and computes its
share -- `431` misses in the 8-token ubatch of §3.4.  So the option is not inert by nature on this tree and the
report's shape has a working configuration today; what makes it inert is the delivery's host-expert offload
relaxation, which is ON by default.

---

## 5. The constraint any fix must respect

* **D208 stays.**  The delivery's own `MUL_MAT_ID` consumers pass no `dst`, so no zeroing blocks launch; that is
  accepted *because* no delivery graph emits `-1`.  A fix must not make the delivery emit or accept -1 ids on its own
  paths.  What changed is only the premise's radius: a **foreign** graph (upstream's cache with a CPU share) can carry
  them.
* **The #323 relaxation has its own reason** (the host tier is not a plain host weight; the CPU arm measured 3.0 ->
  17.2 t/s on the cache-off shape, 2.2 -> 102.5 on the pool tier).  A fix that simply drops it would regress the
  short-prompt MoE case it was landed for.  The decline must be *specific to an op whose routing is a host map's
  lookup*, not to "host-expert routed op".
* **`GGML_OP_OFFLOAD_MIN_BATCH` is not enough on its own**: above 32 rows the generic rule offloads the op again, so
  "never offload this one" is the shape of the semantic fix, not "do not apply the relaxation".  And it is the *only*
  CPU arm the delivery has for a routed op: **this delivery decides CPU-vs-device by WORKLOAD SIZE** (that threshold),
  never by expert.  The #323 relaxation is the single thing that overrides the width rule for a host-expert routed op,
  so a fix that restores a CPU arm has to restore a *width* decision, not invent an expert selection.
* **The probe and the real op must be answered consistently** (§4).  Any fix that keeps the #323 clause must also make
  the bare probe answer the way the real op will, or upstream keeps building a CPU arm for an op the delivery then
  offloads.  Conversely, a fix that makes the real op decline has to answer the probe `false` too, or the two halves
  disagree in the other direction.
* **The crash is on a supported configuration**, `MOE_EXPERT_CACHE_MIB=0` (the documented no-VRAM arm) -- not on a
  foreign graph alone.  A fix is therefore graded on that arm first; the "foreign graph" framing is what made the
  earlier reading look cheaper than it is.
* **A text hash cannot prove which arm ran**, and here the two engines read the same text when the option is inert.
  The non-vacuity instruments are upstream's `impl:` line, the delivery's `tables=`/`takeover=` census, and (for a
  fix) a census that counts the negative ids a declined/staged op skipped.

---

## 6. Open questions (to close before or during the cut)

1. **Which early-out masks it with the arena on?**  **Answered (§4):** none -- the CPU chain is not built, because
   upstream's `get_cpu_map` probe is answered by the delivery's cache-band offload clause.
2. **On a shape where upstream's cache really fills**, does `--moe-cache-cpu-share` with the delivery's cache on
   change the text, abort, or stay inert?  **Answered by construction (§4):** with the arena enabled the chain does
   not exist in any pass, so no fill state can make the share reach the graph.  The filling-shape arm is no longer
   owed; the `(0 on the CPU)` census in every arena-on arm is the check that it stays that way.
3. **Does the crash reproduce with `--moe-cache-cpu-share` via its env form** (`LLAMA_ARG_MOE_CACHE_CPU_SHARE`)?
   **Yes**, measured (§3.4), same site.  `LLAMA_ARG_MOE_CACHE_MIB` behaves like the flag.
4. **Is the `cpu_ids` graph the only source of a negative id in a delivery run?**  **Yes** for a routed op's ids:
   `cpu_map[e] = -1` (`llama-moe-cache.cpp:1371`) is the tree's only writer of a negative routing id, and
   `build_lookup` builds its only reader.  The slot maps carry `0xff` (`-1`) too, but they resolve through
   `GET_ROWS` into the cache's *device* banks, i.e. never into a host table the readback inspects.
5. **What does the fix do at the boundaries**: a pass whose ids are *all* -1 (must stage nothing, not the whole
   table), and a table that serves both a cached and a CPU arm (two consumers: the existing
   `node_n_consumers == 1` guard already declines, which is why the readback is only reached for the CPU arm).
6. **Does the reporter's gfx1100 box behave the same** on the cache-off arm?  The campaign has gfx1201 evidence and
   the reporter's own log; an independent gfx1100 arm is worth asking for only if a fix is being tested, never as a
   precondition for the diagnosis.

---

## 7. Evidence rules for this class (carried from `GREEDY-PURITY.md` / `AGENTS.md`)

* A text arm on `llama-cli` takes **no** `-lv`; a census arm takes `-lv 4`.  The abort above needs neither.
* A cross-process text comparison pins the residency prior (`MOE_EXPERT_HEATMAP=load`) and disables the per-start
  hipBLASLt lottery (`ROCBLAS_USE_HIPBLASLT=0`) when the arms are fresh processes.
* Multi-device arms pin `HIP_VISIBLE_DEVICES` (`0,1,2` on this box; the iGPU is a load hazard only when the split
  enumerates every device, but the pin is unconditional policy).
* A gate that grades this class must FAIL on the pre-fix build (the reporter's shape is a ready-made negative
  control) or it is vacuous.

---

## 8. Where the code lives (block ownership)

| site | block | file |
|---|---|---|
| the used-expert readback and its assert | `0000` | `ggml/src/ggml-backend.cpp` |
| the host-expert offload clause (`GGML_MOE_HOST_OFFLOAD`) | `0007` | `ggml/src/ggml-cuda/ggml-cuda.cu` |
| the cache-band offload sibling | `0008` | same file |
| `sched_copy_experts` (the upstream slot-map consult), the `llama-moe-cache.cpp` adaptations | `0012` | `src/llama-context.cpp`, `src/llama-moe-cache.cpp` |
| the CLI surface and the generated docs | `0017` | `common/arg.cpp`, `tools/*/README.md` |
| upstream's engine itself | upstream, kept whole (D202) | `src/llama-moe-cache.{cpp,h}` |

A readback-only fix is one block (`0000`).  A semantic fix that keeps upstream's CPU arm on the CPU touches `0000`
and `0007`, i.e. two blocks and a re-cut, which is why the decision comes before the code.
