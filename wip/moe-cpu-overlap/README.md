# Overlapping the CPU expert pool with the GPU (the Strata shape)

**Status: OPEN / ACTIVE (reopened by implementation at r642, 2026-12-25).**
This campaign was retired on 2026-10-26 after the O0 measurement; the `wip/` copy was kept deliberately as
the record.  **On 2026-12-25 (r642) contributor PR #645 landed an implementation of the CPU-miss pool
overlay as an OPT-IN, DEFAULT-OFF arm**, so the campaign is active again for its remaining work (the
original archived refutation is still at [`archive/work/moe-cpu-overlap/`](../archive/work/moe-cpu-overlap/RESOLUTION.md)).

**Implementation status (r642, PR #645, `@zhq445078388`, register):**
- PR: https://github.com/stew675/llama-cpp-rdna-boosts/pull/645 (integrated, not merged; closed completed).
- Release: `v20-9c6a37dab-r642`, tree `963235beaf1575c7381f72df42a633e616219c54`, derived tip `66a9fa776`.
- Blocks: `0001` (new `moe-cpu-pool-plan.h`, `moe-cpu-pool-kernels.h`, `moe-cpu-pool.{h,cu}`,
  `tests/test-moe-cpu-pool.cpp` + CMake), `0012` (`moe-expert-cache.{cu,h}`, `mmvq-moe.cu` wiring),
  `0016` (`ggml-cuda.cu` pass hooks).  No block added, renumbered or retired.
- Switch: **`MOE_CPU_MISS_POOL` is opt-in, default OFF** (`auto`/`1` enables; `0`/unset inert).  Tuning
  variables `MOE_CPU_MISS_POOL_PCIE_FRAC`, `_THREADS`, `_MIN_COMMIT_MIB`, `_L2_ONLY`, `_DEVREMAP` are in
  [`ENVIRONMENT.md`](../ENVIRONMENT.md) §69 and [`DIAGNOSTIC.md`](../DIAGNOSTIC.md) §69.
- Gate: **87** `scripts/gate-moe-cpu-pool.sh` (discrete-GPU only; default/off inertness + opt-in
  armed/batches/jobs/timeouts/census).  Docs: `GREEDY-PURITY.md` §130, `INVARIANTS.md` r642,
  `scripts/numeric-defaults.tsv` `r642-moe-cpu-miss-pool`, `MANIFESTS.md` gate 87, `patches/README.md`
  261225.026, `WORKLOG.md` 261225.026/.027.
- Assessment and evidence: [`benchmarks/2026-12-25-pr645-moe-cpu-miss-pool.md`](../benchmarks/2026-12-25-pr645-moe-cpu-miss-pool.md);
  archived submission + `RESOLUTION.md`: [`archive/work/pr-645-moe-cpu-miss-pool-r635/`](../archive/work/pr-645-moe-cpu-miss-pool-r635/README.md).
- Measured: real-text 1024-token greedy (`code-python`, Qwen3.6 35B Q4_K_M, 1 GiB arena, 1 GPU): opt-in
  44.9 t/s vs off 36.9 t/s (+21.7 %) with different greedy text; 2/4/8 GiB arenas neutral; synthetic
  random-token `llama-bench -p 512 -n 1024` regressed -26 % and was timing-dependent; opt-in prefill-logit
  KLD 0.001368 / 98.413 % (base PPL 7.7226).  Active CPU/GPU arithmetic intentionally breaks greedy purity
  while active (`GREEDY-PURITY.md` §130).
- **Remaining work (campaign still open; invited from the submitter):** a benefit oracle for auto
  (periodic CPU/GPU sampling or startup CPU benchmark with a GPU-time threshold; include wait latency;
  never freeze from prefill), graph-capture invalidation + timeout/fault fallback, per-stream doorbell
  reentrancy, host-pool slot lifetime fencing, the `-sm layer`/`-sm tensor` and server-concurrency
  matrix, long-horizon coherence at 32K/128K, acceptance/two-slot purity, the prefill-side role, and
  upstream applicability.  Do not propose default-on until those land.

**Original scoping (2026-10-05).** Maintainer: yes, keen — Strata demonstrates it works. The
previous statement that it "cannot be done effectively" was about the shape we tried (an interleaved
CPU branch inside llama.cpp's serial scheduler). Strata does not use that shape; it has a custom
pipeline that runs the CPU miss compute *beside* the GPU resident compute. This note scopes doing that
in the fork.

Related: `archive/work/moe-cache-autosize/` (the other half), `archive/work/moe-expert-cache/WORKLOG.md`
§"CPU-COMPUTES-THE-MISSES ARM" (the prior negative result), `archive/work/tensor-split-expert-split/README.md`
§26 (the Strata read), `~Strata` `src/core/expert_source.cpp`, `src/program/generate.cpp`,
`src/kernels/cpu/pool.cpp`.  Current implementation: PR #645,
[`archive/work/pr-645-moe-cpu-miss-pool-r635/`](../archive/work/pr-645-moe-cpu-miss-pool-r635/README.md),
[`benchmarks/2026-12-25-pr645-moe-cpu-miss-pool.md`](../benchmarks/2026-12-25-pr645-moe-cpu-miss-pool.md),
`scripts/gate-moe-cpu-pool.sh` (gate 87), [`ENVIRONMENT.md`](../ENVIRONMENT.md) §69.

## The prior result (why the first attempt failed)

Built, correct, and **negative above a ~1.2 GiB arena**. Q4_K_M, 1 GPU, `-ncmoe 99 -fa 1 -sm layer -t 8`,
`tg1024`:

| arena | `h` | no split | C=2 | C=4 | C=6 |
|---|---:|---:|---:|---:|---:|
| 8192 MiB | .95 | **58.27** | 40.57 | 36.96 | - |
| 2048 MiB | .73 | **39.10** | 36.04 | 35.53 | - |
| 1024 MiB | .55 | 31.17 | 30.68 | **32.00** | 29.38 |
| 512 MiB | .35 | 26.37 | - | **28.55** (+8.3 %) | - |

Mechanism (the finding worth keeping): the loss is **identical at `-t 1` and `-t 8`**, so it is not
CPU compute and not the thread-pool wake. It is that the interleaved CPU branch is **serialised with
the GPU splits**: ~15 ops x 40 layers = ~600 scheduler dispatches plus ~3 cross-backend copies per
layer per token = ~8-10 ms/token, an order of magnitude larger than the CPU compute it enables. The
modelled advantage was real (UVA PCIe ~79 us/cold expert vs CPU ~27 us/expert; ~2.9x at the time,
1.5-2.2x when re-measured on r19), and the routing is genuinely concentrated (profile `h_expert ≈
0.645` at 4,105 slots, ten-fold leave-one-out). The campaign's own verdict:
> "The real prize is **overlap** - cached runs leave ~14 of 16 cores idle (measured: cache 1.90 cores
> busy vs 8.94 for the delivered CPU MoE), and concurrent execution would give +17 %/+40 % instead of
> +12 %/+29 %. That is a scheduler change."

## What Strata actually does (current source, 2026-10-04)

* Experts pinned in host RAM; a **VRAM `ExpertCache`** (`src/core/expert_cache.hpp`) holds the hot
  `(layer, expert)` slots (static profile + adaptive, per-layer ranges).
* `ExpertDispatch` splits **by router index**: of the K routed experts, the resident ones run on the
  **GPU**, the rest on the **CPU** (`moe_combine` sums by router index, so the halves rejoin without a
  scatter).
* The engine's own pipeline (`session_loop` -> `ExpertPool::run`) runs the CPU pool **at the same time
  as the GPU works on the cached experts** (`docs/DETAILS.md` "How it works"). `--shared-late` is an
  A/B for whether the shared expert runs after the CPU pool or *overlapped with it* — i.e. the overlap
  is explicit and tuned.
* Their measured context: CPU expert pool 663.6 MB/token at ~40 GB/s = 16.2 ms of a ~53 ms token,
  with only 1.055 ms of 19.035 hidden by the old pipeline (96 % exposed) — their fix was a custom
  overlapped loop plus the cache, not a faster copy.

## Design space for the fork

The moat is that llama.cpp's `ggml_backend_sched_compute_splits` runs splits one at a time. Options,
cheapest first:

1. **Fused multi-backend MoE op.** One graph node owns the whole MoE: it launches the GPU kernel for
   the resident experts and, in the same node, has a host-side CPU worker pool compute the cold experts
   on a side thread, then joins and combines. Avoids the ~600 dispatches entirely (one node per layer).
   Requires a new op + a CPU implementation reachable from the CUDA backend, and a way to hold the
   router ids host-side. This is closest to Strata's shape.
2. **Dedicated CPU miss pool + per-layer ring.** Keep the graph as-is, but instead of a CPU *split* per
   layer, enqueue the cold work to a persistent pool thread that runs on pinned host memory while the
   GPU graph runs, with an event/ring handoff. Needs the scheduler to expose "don't wait for this
   backend" for that op.
3. **Split-graph concurrency.** Split the decode graph into a GPU subgraph and a CPU subgraph with
   `GGML_SCHED_PRIO_HIGH`/`LOW`, and teach the scheduler to overlap a CPU split with a GPU split on
   different sides of a dependency. Highest leverage if it works, but touches core scheduling, the
   CUDA-graph capture path (block 11 keeps verify widths captured), and the block-06 events.
4. **Hybrid of the delivered paths.** Cache-on currently sends **all** cold misses to the GPU over UVA;
   cache-off computes all experts on the CPU. A partial split (e.g. CPU takes the experts whose blobs
   are cheapest for it) is option 1/2 with a policy.

**Do not** re-build the old interleaved per-op CPU branch (option 2 of the prior campaign): measured
negative, and its cost is structural.

## Why it is hard here (and not for Strata)

* **Scheduling**: the ~600 dispatches are llama.cpp's; a custom engine has none.
* **Purity**: the delivery's `W = 1..8` width purity and the `none == draft-mtp` guarantee; mixing CPU
  and GPU arithmetic for the same layer is not bit-identical (the prior arm documented this), so the
  gate has to be acceptance + long-horizon coherence, not a hash.
* **CUDA graphs**: decode/verify widths are captured (block 11); a side host thread that must
  synchronise per layer can break capture or serialise.
* **Cross-backend consistency**: the delivery keeps CUDA/HIP/MUSA/SYCL predicates consistent; a new op
  needs a CPU path on every backend that can host experts.
* **The win is bounded by residency.** With a 20 GiB arena on a 32 GiB card we already hold ~43 % of
  the experts, so the overlap only helps the ~57 % cold fraction. The bigger prize is on small cards
  (Strata's 12 GB / 62 t/s case, <10 % resident), which are *less* interesting to this repo's RDNA4
  validation boxes. Frame the campaign accordingly: a 32 GiB card gains less than a 12 GiB card.

## Milestones (status after PR #645, r642)

* **O0 — Re-measure the ceiling.** **Done, with the caveat that the answer is residency-dependent.** The
  original 2026-10-26 measurement found cold traffic small at ~85 % residency; PR #645 re-measured at a
  1 GiB arena / 41 % hit rate on real text, where the CPU path gave +21.7 % TG over 1024 tokens (off
  36.9 -> opt-in 44.9 t/s) and was neutral at 2/4/8 GiB.  Synthetic random-token runs (off ~50 vs auto
  36.8 t/s) showed the current auto heuristic can lose when it mispicks the share.
* **O1 — Pick the shape.** **Chosen: option 2 (dedicated persistent CPU-miss pool + per-op mapping
  overlay) in PR #645**, with the doorbell/publish/wait design rather than the fused multi-backend op
  (option 1).  A written design/correctness argument is the PR README + RESOLUTION; the remaining
  graph-capture/fault/doorbell-lifetime hazards are listed there.
* **O2 — Prototype.** **Delivered opt-in, default OFF** at r642: `MOE_CPU_MISS_POOL` with a `< 64 KiB`
  mapped doorbell, AVX2/scalar kernels, `devremap` L2-miss partition, fused `glu_q8`/`red_dst` delegation,
  and an auto calibrator.  One GPU and `-sm layer` exercised on gfx1201/gfx1100.
* **O3 — Gates.** **Partial.** Gate 87 pins default-off inertness and the opt-in mechanism/census on
  gfx1201 and gfx1100; opt-in prefill-logit KLD 0.001368 / 98.413 %.  Still open: long-horizon coherence
  at 32K/128K q8_0, no `////`, the full `-sm layer`/`-sm tensor` matrix, CUDA-graph capture integrity
  under stand-down/fault, acceptance/two-slot purity, and the `-ncmoe 0` oracles.
* **O4 — Decide.** **Opt-in land, not default-on** (maintainer decision 2026-12-25).  The feature is
  useful in the right regime and is accepted as an opt-in implementation; default-on is deferred until
  the auto policy, graph/fault safety, concurrency and campaign gates above land (a future block decision
  would still be asked first).

## Open questions (updated r642)

1. **Scheduler overlap:** the delivered PR #645 takes the per-op doorbell overlay route rather than a
   scheduler change; a scheduler-level overlap (option 3) remains unexplored.
2. **Purity:** active CPU/GPU arithmetic is intentionally not greedy-identical while the opt-in is
   active, accepted and documented in `GREEDY-PURITY.md` §130; the shipped default is inert and
   bit-identical.
3. **Prefill:** the overlay's prefill-side role remains open (PR #645 mainly targets decode/host-expert
   misses; prefill CPU jobs are capped by `max_jobs` and need measurement at long prompts).
4. **Upstream applicability:** still open; a generic CPU-miss pool for `-ncmoe` remains a candidate
   `upstream/` artifact once the opt-in policy matures.  Additional open items: auto-calibration oracle,
   graph-capture/fault fallback, per-stream doorbell reentrancy, host-pool slot lifetime fencing,
   32K/128K coherence and two-slot acceptance.
