**Status: CLOSED / ARCHIVED (r662, 2026-12-27).**  The Linux validation matrix for TODO #501 is
complete and the maintainer's decision keeps `MOE_CPU_MISS_POOL` **permanently opt-in, default OFF**
(CPU and GPU arithmetic are not bit-identical; reaching prefill-logit 0.001368 / 98.413 %, active
greedy/MTP text differs on some shapes).  Full results:
`benchmarks/2026-12-27-todo501-moe-cpu-pool-linux-validation.md`, `INVARIANTS.md` r662,
`WORKLOG.md` 261227.007.  The earlier original-campaign refutation record stays in
`archive/work/moe-cpu-overlap/`.

# Overlapping the CPU expert pool with the GPU (the Strata shape)

**Status: OPEN / ACTIVE (reopened by implementation at r642, 2026-12-25; hardened at r648, 2026-12-26).**
This campaign was retired on 2026-10-26 after the O0 measurement; the `wip/` copy was kept deliberately as
the record.  **On 2026-12-25 (r642) contributor PR #645 landed an implementation of the CPU-miss pool
overlay as an OPT-IN, DEFAULT-OFF arm**, so the campaign is active again for its remaining work (the
original archived refutation is still at [`archive/work/moe-cpu-overlap/`](../archive/work/moe-cpu-overlap/RESOLUTION.md)).
**On 2026-12-26 (r648) contributor PR #657 landed the invited hardening** (wall-step ABBA auto-policy
oracle, graph-capture invalidation, per-stream doorbell pool, host-pool eviction fencing, true GPU
fallback on timeout/fault) into blocks `0001`/`0012`/`0016`; the feature remains opt-in, default OFF.

**Implementation status (r642, PR #645, `@zhq445078388`, register):**
- PR: https://github.com/stew675/llama-cpp-rdna-boosts/pull/645 (integrated, not merged; closed completed).
- Hardening PR: https://github.com/stew675/llama-cpp-rdna-boosts/pull/657 (integrated, closed completed; release `v20-9c6a37dab-r648`, tree `508e9488310edcfae0b9c97e51d5e534a04b7bef`, derived tip `a2d3e5a0d`).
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
- **Hardening landed at r648 (PR #657, `@zhq445078388`, register; blocks `0001`/`0012`/`0016`):**
  wall-step `us_per_pass` ABBA auto-policy oracle + 48 MiB startup CPU micro-bench (decode-only
  calibrator, live mapped `pcie_q16`, high-hit-rate stand-down); graph-capture invalidation on
  `STEADY_DMA_ONLY` enter/exit, dormancy, fault and teardown; 4-slot per-stream doorbell pool with
  single-slot fault isolation; Dekker host-pool slot eviction fencing + deferred async-D2H promotion +
  multi-GPU shared-pool lifetime guard; true GPU fallback (0-ULP) on timeout/invalid/overflow via a
  16 B VRAM flag + shared lane resolver + fail-closed `mmvq-moe.cu`; diagnostic
  `MOE_CPU_MISS_POOL_INJECT_FAULT`.  Gate 87 extended (`auto` oracle arm + `timeout`/`invalid`/
  `overflow` 0-ULP arms); Linux gfx1201 validated (unit 12/12 + falsify, gate 87 PASS, gate-host-pool
  56/56, gate 88 PASS, 3-arch compile rc 0).  Records:
  [`archive/work/pr-657-moe-cpu-overlap-hardening-r646/`](../archive/work/pr-657-moe-cpu-overlap-hardening-r646/RESOLUTION.md),
  `benchmarks/2026-12-26-pr657-moe-cpu-overlap-hardening.md`, `INVARIANTS.md` r648.
- **Remaining work (campaign still open):** see the default-on checklist below.

## Before promoting to default on (remaining after r648)

The feature stays **opt-in, default OFF** until the items below are landed and validated.  The Linux-side validation items are handled here; the Windows-side re-validation is with the submitter (ownership split recorded on PR #657: https://github.com/stew675/llama-cpp-rdna-boosts/pull/657#issuecomment-8095716005), and the results combine before the default-on decision.  Already done at
r648 (PR #657, blocks `0001`/`0012`/`0016`): wall-step ABBA auto oracle + startup micro-bench, graph-capture
invalidation, 4-slot per-stream doorbell pool with single-slot fault isolation, Dekker host-pool eviction
fencing + deferred async-D2H promotion + multi-GPU shared-pool lifetime guard, 0-ULP GPU fallback on
timeout/invalid/overflow, `MOE_CPU_MISS_POOL_INJECT_FAULT`; unit `test-moe-cpu-pool` 12/12 + falsify; gate 87
PASS on gfx1201 (all new auto/fault arms) and gfx1100 (`fingon`); gfx1151 (`halo`) build + unit + 4B
coherence + APU-dormant check; 3-arch compile rc 0; canonical prefill-logit 0.000000 / 100.000 %; default
path coherence 4B `7e6229b260f6` and `gate-host-pool` 56/56 / gate 88 PASS / gate-moe-promise PASS /
gate-moe-residency-repro --quick PASS / gate-mwr-exact PASS.

### Gate and policy items
- [ ] Decide the default-on mode and API surface: unset/`auto` meaning active-on-overflow (with which
  initial share/oracle behaviour), keep `MOE_CPU_MISS_POOL=0` as the kill switch, and keep
  `MOE_CPU_MISS_POOL=1` force semantics documented; update `moe_cpu_pool_parse_config()` and
  `ENVIRONMENT.md`/`DIAGNOSTIC.md` §69 in the same change.
- [ ] Add the default-on number record per `AGENTS.md` *Default-on numeric policy*: a
  `scripts/numeric-defaults.tsv` row (class and recorded base/control PPL, mean KLD, same-top-p, gate
  command) for the opt-in-to-default arithmetic point (the r642 opt-in point is 0.001368 / 98.413 %,
  base PPL 7.7226; re-record at the default-on reaching point) and the matching `GREEDY-PURITY.md` §130 /
  `INVARIANTS.md` update.
- [ ] Extend gate 87 for the default-on contract: unset must arm/run (or the chosen default mode must be
  observable), `MOE_CPU_MISS_POOL=0` must remain the inert kill switch with one hash, and keep the explicit
  `MOE_CPU_MISS_POOL_PCIE_FRAC=0.2` deterministic arm plus the auto-oracle and all three fault-injection
  arms.  Default-off inertness assertions become default-on armed assertions in the same change.
- [ ] Run the full release gate ladder on the default-on tree: whole-set `all` build, `validate-set.sh`,
  `check-shlib-symbols.sh`, `check-gen-docs.sh`, `check-offline-tests.sh`, `gate-prefill-logits.sh`
  canonical + reaching point, coherence, MTP adaptive four-axis Protocol A + `llama-batched-bench
  -npl 1,4,8`, `gate-host-pool.sh`, `gate-moe-promise.sh`, `gate-moe-residency-repro.sh --quick`,
  `gate-mwr-exact.sh`, and cross-arch builds/coherence on gfx1201/gfx1100/gfx1151.

### Correctness and runtime matrix items
- [ ] **Long-horizon 128K coherence** (and 32K) on Linux gfx1201 and gfx1100 with `MOE_CPU_MISS_POOL=auto`
  on a host-expert MoE shape (`-ncmoe`, `q8_0` KV), checking coherent output / no garble, `gpu_timeouts=0`,
  `gpu_overflows=0`, `gpu_fallbacks=0` on healthy tokens, and the `-lv 4` census (`graph_invalidations`,
  `l2_fence_fallbacks`); the contributor's 32K `q8_0` arm remains theirs.
- [ ] **Two-slot acceptance purity and server concurrency on Linux**: sequential two-slot server arms (one
  slot parked/prefilled while the other decodes) and `llama-server -np 4` concurrency on 1 GPU and 2+ GPUs
  with `MOE_CPU_MISS_POOL=auto`; do not use a co-batched two-slot text diff as the oracle
  (`GREEDY-PURITY.md` §38/§82); include the contributor's Windows 11 2x R9700 `-np 4` / 2-device results
  as theirs.
- [ ] **Full `-sm layer` / `-sm tensor` acceptance matrix on Linux** at 1, 2 and 3 devices, short (~256
  token) and long decode: confirm no regression from probe/ABBA amortization on short runs (the
  contributor's r648 arm read -10.8 % on 2x `-sm tensor` 256-token decode before backing off cleanly;
  measure whether that is acceptable under default-on or whether the oracle warmup/backoff needs a
  short-run guard), and confirm `MOE_CPU_MISS_POOL=0` reproduces the pre-default tree.
- [ ] **MTP / speculative acceptance parity** with `MOE_CPU_MISS_POOL=auto` (draft acceptance counts/mean
  length and exact text parity versus `MOE_CPU_MISS_POOL=0`) on the embedded-MTP shape and a sidecar MTP
  head, at 1 and 2+ devices; active CPU/GPU arithmetic is not greedy-identical, so parity must be measured
  on the default-on arm, not assumed.
- [ ] **Prefill-side role**: measure the CPU pool at long prompts with default-on (currently prefill CPU
  jobs are capped by `max_jobs` and the oracle excludes prefill windows from calibration); decide and
  document whether prefill delegation needs a separate policy/cap or should stay as-is, and confirm no
  prefill-logit regression on the default-on path.
- [ ] **Cross-arch/Tier confirmation**: gfx1100 (`fingon`) gate 87 done at r648; repeat the default-on
  gate 87 and a coherence arm there on the default-on tree, add a gfx1151 (`halo`) default-on dormant check
  (the APU/GTT arena must stay dormant with no `moe_cpu_pool:` census), and keep the 3-arch compile.
- [ ] **Windows arms re-validation**: the contributor's Windows 11 / 2x R9700 matrix (4/4 fault-injection
  0-ULP, 32K `q8_0` coherence, `IQ3_S` MTP acceptance parity, `-np 4`, `-sm layer` / `-sm tensor`,
  MSVC host tests) should be re-run against the default-on tree, with the Linux validation recorded here.

### Decision and records
- [ ] Confirm with the maintainer that the default-on promotion is wanted (a default flip is a delivery
  decision, not a gate outcome), then land the default change in the existing blocks `0001`/`0012`/`0016`
  (no new block needed) with `WORKLOG.md`, `patches/README.md`, `INVARIANTS.md`, `ENVIRONMENT.md` §69,
  `GREEDY-PURITY.md` §130, `MANIFESTS.md` gate 87, benchmark record and contributor credit updated together.
- [ ] Optional upstream applicability artifact (`upstream/`) once the default-on policy is settled: the
  generic CPU-miss pool for `-ncmoe` is a candidate upstream PR; revisit after the campaign gates above.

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
