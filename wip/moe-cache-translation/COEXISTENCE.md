# What actually works: the two engines measured side by side (2026-12-13, r506)

Companion to [`README.md`](README.md).  [`DIAGNOSIS.md`](DIAGNOSIS.md) is the crash; this file is the answer to the
question the crash raised: **is upstream's MoE cache legitimately functional with this delivery applied, which engine
serves when both are on, and what does turning it on cost the delivery?**  Measured, not argued -- P0's surface
decision now has numbers under it.

Every arm: r506 build (tip `c9ea36152`), Qwen3.6-35B-A3B UD-Q4_K_M (37 `q5_K` + 3 `q6_K` expert tables, 18 662 MiB of
host experts), `-ngl 99 --cpu-moe --load-mode none`, `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`, one R9700
(`HIP_VISIBLE_DEVICES=0`) unless the row says otherwise, a 318-word prompt and `-n 64`, one arm at a time (no parallel
runs).  Raw logs: `/tmp/mct/arm-*.log` at the time of writing; the numbers below are the durable record.

---

## 1. The matrix

| arm | upstream `--moe-cache-mib` | delivery `MOE_EXPERT_CACHE_MIB` | prompt t/s | gen t/s | who served the routed ops |
|---|---|---|---|---|---|
| `deliv` | -- | unset (`auto`) | **1133.5 / 1059.9** | **117.5 / 117.7** | the delivery: `get_ok=1234`, `tables=120`, `slots=30720`, 100 % residency, `mmvq_glu` **317/0** in-place |
| `cpu` | -- | `0` | 313.6 | 22.7 | nobody (every expert on the CPU) |
| `upstr` | 5000 | `0` | 370.4 | 51.7 | upstream: 16 129 hits / 5 864 misses (**73.34 %**), `(0 on the CPU)` |
| `both` | 5000 | unset (`auto`) | **68.8 / 78.4** | 40.1 / 40.0 | upstream (`get_ok=117`); the delivery's arena still registers 120 tables, fills 30 720 slots, pins the pool -- and serves **nothing** |
| `bothX` | 5000 | `12000` (explicit) | 61.8 | 39.6 | upstream; delivery `get_ok=0` |
| 2 dev, `-sm layer`, delivery only | -- | unset | 93.2 | 98.4 | the delivery |
| 2 dev, `-sm layer`, upstream only | 5000 | `0` | **28.3** | **29.8** | upstream (3.3x slower than the row above) |
| 2 dev, `-sm tensor`, upstream on | 5000 | unset | -- | -- | **context init FAILS**: `MoE cache requires a GPU backend` |

Coherence, `-n 24`, three arms (`deliv`, `upstr`, `both`): **one text**, `96 chars sha=04041e572377`.  So upstream's
engine is not producing garbage in this binary; it is slow and it disagrees with the delivery about where work runs.

GPU faults: `scripts/check-gpu-faults.sh --since "3 minutes ago"` after re-running the abort reads **clean**, and the
three `both`/`layer` logs scan clean.  The abort is a host-side assert, not a device fault -- nothing to repair on the
card when it is fixed.

---

## 2. Is upstream's engine functional here?

**Yes, in exactly one configuration: the delivery's arena off (`MOE_EXPERT_CACHE_MIB=0`).**  It loads, serves routed
ops at a 73 % hit rate, reads the same greedy text as the delivery's engine, and beats the pure-CPU arm on both axes
(prompt 370.4 against 313.6, generation 51.7 against 22.7 -- the cache is a decode lever, as upstream documents).

It is **not** functional on `-sm tensor`: `llama_moe_cache`'s constructor throws
`MoE cache requires a GPU backend` (`src/llama-moe-cache.cpp:818-819`) because a tensor split is served by the Meta
device, which is not a GPU backend, and `llama_context` reports it as a model-load failure.  So the delivery's primary
multi-GPU configuration cannot carry it at all, before any question of speed.

---

## 3. What decides which engine serves? Nothing in policy -- the graph does, and upstream wins

There is no precedence rule in the code: `llama_context` constructs upstream's cache whenever
`cparams.moe_cache_size > 0` (`src/llama-context.cpp:1175-1176`) and the delivery's arena is sized independently at
slab settle.  Neither checks the other.

What actually happens with both on is visible in the censuses:

* the layer's routed op reads **upstream's** bank through its slot map (`moe_cache.blk.N.ffn_*`, upstream's naming),
  which is the graph upstream builds -- so the delivery's op hooks see almost nothing: `get_ok` **1234 -> 117** (auto)
  and **-> 0** (explicit arena), against 1234 when it owns the tables;
* the delivery's arena nevertheless registers its **120 tables**, fills **all 30 720 slots**, and keeps the
  **18 662 MiB host pool pinned** (`host pool (L2): 120 tensors, 30720 slots, h=1.0000`);
* both engines report the **same device footprint** (`7435 MiB self` in `common_memory_breakdown_print` for `upstr`
  and for `both`), so this is **not** VRAM competition and not the arena's auto sizing: the explicit-arena arm
  (`bothX`, `get_ok=0`) loses even more.

In one sentence: with both requested the delivery pays for its cache in memory and in load time and gets no reads,
while every routed op takes upstream's slower path.  That is a state no delivery gate covers, as `ENVIRONMENT.md`
already warned -- and it is now measured rather than suspected.

---

## 4. What turning it on costs the delivery (measured)

1. **Throughput.**  One card: prompt **1059-1133 -> 69-78 t/s** (about 14x) and generation **117.7 -> 40** (about 3x).
   Two devices `-sm layer`: **93.2 -> 28.3** prompt and **98.4 -> 29.8** generation (3.3x each).
2. **The fused decode chain loses its in-place arm.**  `decode MoE fusions: mmvf_glu=0/0 mmvq_glu=317/0` on `deliv`
   becomes `mmvq_glu=0/119` in every both-arm; the same chain runs *staged*.  (The prefill fusions read 0/0 on every
   arm of this shape, so they are not evidence either way here.)
3. **`-sm tensor` is refused outright** (above) -- the delivery's multi-GPU path is gone, not slowed.
4. **Pipeline parallelism is refused by construction** when upstream is on (`src/llama-context.cpp:1147`,
   `cparams.moe_cache_size == 0` is one of its conditions).  **Inert on every shape measured here**: a host-expert
   model already sets tensor-buffer overrides, which is another condition, so the gate cannot be demonstrated on a
   `--cpu-moe`/`-ncmoe` arm and must not be quoted as a measured regression -- it matters for a fully-resident MoE
   model on `-sm layer`, which was not arm'd.
5. **The `-1` abort** whenever the arena is off (`DIAGNOSIS.md`), i.e. exactly the configuration in which upstream's
   engine is the functional one.
6. **`--moe-cache-cpu-share` is inert while the arena is on** and aborts while it is off (`DIAGNOSIS.md` §4): there is
   no configuration of the two engines together in which that option does anything useful and safe.

**Not yet named: why the 14x prefill collapse happens.**  It survives the two obvious candidates -- `MOE_HOST_POOL_MIB=0`
(79/40, unchanged) and `GGML_MOE_HOST_OFFLOAD=0` (79/40, unchanged) -- so it is neither the pinned host pool nor the #323
relaxation.  What is left is the per-op work the delivery does when `moe_cache_enabled()` is true while upstream owns
the op: the prefill heat tally (`ggml/src/ggml-cuda/ggml-cuda.cu:11554`), `moe_cache_get_table` on every dispatch
(`:11564`), and the fusion stand-downs gated on the same flag (`mmvq.cu:3025`, `ggml-cuda-try-fuse.cu:1882`).  **Owed
before any answer that keeps both surfaces** (`PLAN.md` P0 option C/D): attribute the collapse, or the surface ships
with "both on is 3-14x slower and we do not know exactly why".

---

## 5. What this settled for P0 (decided 2026-12-13)

**The maintainer's direction, recorded in `PLAN.md` P0:** this delivery's cache is the only supported engine and upstream's
is dormant with no CLI path; `--moe-cache-mib` is translated into the delivery's cache as a **total divided by the
split**; `--moe-cache-cpu-share` is accepted and ignored with a WARN that names `GGML_OP_OFFLOAD_MIN_BATCH`.  Two of the
observations below were load-bearing in that decision (the delivery's engine is faster on every axis, and upstream's is
only functional in a configuration that costs the delivery 2.3-3.3x), and one of them stopped mattering (the 14x
attribution: the state it described becomes unreachable from the command line).



* **`--moe-cache-mib` has a functional configuration here, and it is the one that costs the delivery everything**:
  arena off, no tensor split, 3.3x slower on two devices and 2.3x on one -- against the delivery's cache, which is
  faster than the CPU arms by a wide margin on both axes.
* **"Keep both surfaces and only fix the crash" (option D) is now the worst-measured surface**, not the safe one: the
  state it legitimises is the one with the delivery's cache inert and the process 3-14x slower.
* **Translate (A) or refuse (B) both have a measured basis now.**  A has to state the per-device semantics
  (`OPTION-MAP.md` §4.1) and that upstream's engine refuses tensor splits, which is why its tables would have to come
  from the delivery's arena; B has a fact to print instead of an opinion.
* **Warn-only (C) would need the numbers in the WARN**: with both on, the delivery's census reads `get_ok=0..117` and
  the run is 3-14x slower -- a WARN that does not say that is not a warning.

Nothing in this file changes the delivery: no patch, no block, no `TODO` item.  It is the evidence P0 was missing.
