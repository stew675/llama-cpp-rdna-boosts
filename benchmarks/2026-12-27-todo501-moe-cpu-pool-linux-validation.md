# TODO #501 — CPU-miss MoE expert pool Linux validation and permanent opt-in decision (2026-12-27, r662)

**Tree:** r661/r662 patch tree `d43af4a86194377214d2a031c43d3793df15eb6e` (derived tip `c0df3ced6`,
release `v20-9c6a37dab-r662` carries the same patch set; no delivery patch changed).  Local gfx1201 /
ROCm 10.2 unless a cross-arch arm is named.  The feature is PR #645 / PR #657 (`@zhq445078388`),
blocks `0001`/`0012`/`0016`, gate 87 `scripts/gate-moe-cpu-pool.sh`.

**Decision.**  The maintainer's decision, 2026-12-27: the CPU-miss MoE expert pool stays **opt-in,
default OFF** (`MOE_CPU_MISS_POOL` unset/`0` inert; `auto`/`1` opt-in).  The Linux validation matrix
confirms the mechanism is sound, fast and fault-free when active, but CPU and GPU arithmetic are not
bit-identical: active greedy text differs from the GPU path (gate 87 default/off `e378db26a5fb` vs
opt-in `0cc705e2ff62` on gfx1100; gfx1201 default/off `e378db26a5fb` and the reaching KLD point
`0.001368 / 98.413 %` at base PPL 7.7226), and MTP verify/plain and auto/off texts can differ on some
shapes.  The default-on promotion is declined; the campaign and TODO #501 are retired.

## Gate and release ladder (r661 tree)

- `test-moe-cpu-pool` 12/12 PASS; `--falsify` RC=1.
- `gate-moe-cpu-pool.sh` (gate 87) PASS on gfx1201 (default/off `e378db26a5fb`, opt-in armed,
  batches/jobs > 0, `gpu_timeouts=0`, `gpu_overflows=0`, auto-oracle CPU micro-bench, timeout/invalid/
  overflow fault arms 0-ULP to off, GPU journal clean) and gfx1100 (`fingon`, default/off
  `0cc705e2ff62`, opt-in `e378db26a5fb`, same arms PASS).
- `gate-host-pool.sh` 60/60 (`ref`/`dio`/`nodisk`/`fail`/`late`/`pinlate`/`pin0`/`tsplit`/`tsplitnosink`
  one text `156 chars sha=83d058e8af9c`, GPU journal clean).
- `gate-moe-devremap-partial.sh` PASS (`16c01822b96f`, `submirror_repairs=445`,
  `submirror_fallbacks=0`, GPU journal clean).
- `gate-moe-promise.sh` PASS (`seq`: `broken=0 repaired=0 stale=2598`, short prompts byte-identical;
  `fault`: `broken=120 repaired=120`, text `c595 chars sha=c16ca3874bc2`).
- `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, pressure/trigger
  agree, `evictions=9185`, acceptance `0.68836`, journal clean).
- `gate-mwr-exact.sh` PASS (default == unfused chain `175fec3fe943`, scaled arm
  `6aa9a8265ab2`, journal clean).
- Canonical `gate-prefill-logits.sh --record` PASS **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0,
  base PPL 5.9322, build `c0df3ced6`).
- Reaching point `gate-prefill-logits.sh --model Qwen3.6-35B-A3B-UD-Q4_K_M --extra "-ncmoe 40" --pin
  "MOE_EXPERT_CACHE_MIB=1024,MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0" --ctx 128 --chunks 4
  --ub 8 --candidate-env "MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2" --ab ""` PASS
  **0.001368 / 98.413 %** (base PPL 7.7226, build `c0df3ced6`, journal clean).
- `check-offline-tests.sh` PASS (4 environment-exempt tests); `check-shlib-symbols.sh` 16/16 PASS;
  `check-gen-docs.sh` PASS.
- Cross-arch: gfx1100 (`fingon`) gate 87 PASS; gfx1151 (`halo`) `test-moe-cpu-pool` 12/12 + falsify
  RC=1, Qwen3.5-4B coherence `111 chars sha=7e6229b260f6`, and `MOE_CPU_MISS_POOL=auto` on the 35B MoE
  stays dormant (zero `moe_cpu_pool:` lines, APU/GTT).  Whole-set `all` builds were rc 0 on all three
  boxes at the tree.

## Long-horizon coherence (host-expert Qwen3.6-35B-A3B, `-ncmoe 40`, q8_0 K/V)

| arm | prompt | output | prompt / gen | census | faults |
|---|---|---|---|---|---|
| gfx1201 32K auto | 29,736 tok | 1282 chars `c09a5aea57a2`, coherent summary | 2181.1 / 40.4 t/s | batches 10025, jobs 38532, to/ov 0, graph_invalidations 1 | none |
| gfx1201 128K auto | 117,323 tok | 1286 chars `50e795eaf2b0`, coherent summary | 1644.5 / 38.9 t/s | batches 9987, jobs 37101, to/ov 0, graph_invalidations 1 | none |
| gfx1201 128K off | 117,323 tok | 1198 chars `cb2a683b7762` | 1637.3 / 33.5 t/s | no census (kill switch) | none |
| gfx1100 32K auto | 29,736 tok | 651 chars `8c1344310039` (n=128) | 1738.4 / 41.1 t/s | batches 4480, jobs 16111, to/ov 0, graph_invalidations 1 | none |
| gfx1100 128K auto | 117,323 tok | 633 chars `986be89d8cc3` (n=128) | 1350.9 / 38.7 t/s | batches 4576, jobs 14799, to/ov 0, graph_invalidations 1, refined pcie_frac=0.35 | none |

`gpu_fallbacks=0` on every healthy arm (no line printed); no `l2_fence_fallbacks`.

## `-sm layer` / `-sm tensor` matrix (Qwen3.6-35B-A3B, `-ncmoe 40`, code-python prompt)

Eval ms: auto vs `MOE_CPU_MISS_POOL=0`; all arms exited 0 with `gpu_timeouts=0 gpu_overflows=0`.

| devices / mode | model | n | auto ms | off ms | auto gain | auto batches/jobs |
|---|---|---:|---:|---:|---:|---|
| 1 GPU layer | Q4_K_M | 256 | 5934.91 | 6973.01 | +14.9 % | 9960 / 39468 |
| 1 GPU layer | Q4_K_M | 1024 | 23427.73 | 27681.02 | +15.4 % | 42775 / 165816 |
| 2 GPU layer | Q4_K_M | 256 | 7269.63 | 8648.18 | +15.9 % | 9596 / 31344 |
| 2 GPU layer | Q4_K_M | 1024 | 27486.56 | 34049.58 | +19.3 % | 41759 / 135029 |
| 2 GPU tensor | Q4_K_M | 256 | 6268.51 | 6696.48 | +6.4 % | 19394 / 55038 |
| 2 GPU tensor | Q4_K_M | 1024 | 25838.28 | 25953.33 | +0.4 % | 4115 / 11345 |
| 3 GPU layer | Q4_K_M | 256 | 7797.90 | 8210.72 | +5.0 % | 6881 / 18102 |
| 3 GPU layer | Q4_K_M | 1024 | 29396.55 | 32016.78 | +8.2 % | 39193 / 108311 |
| 3 GPU tensor | Q8_0 | 256 | 7099.26 | 7825.61 | +9.3 % | 56292 / 117639 |
| 3 GPU tensor | Q8_0 | 1024 | 29624.65 | 30718.09 | +3.6 % | 160572 / 356306 |

The 2x `-sm tensor` 256-token arm is faster with auto (+6.4 %), so no short-run guard is needed; the
ABBA oracle settled `STEADY_ACTIVE` on every arm (and the 2 GPU tensor 1024-token arm's small gain
backed off cleanly).

## Two-slot / server concurrency

- `gate-park-idle-slots.sh` PASS on 1 GPU layer and 2 GPU tensor with `MOE_CPU_MISS_POOL=auto`: all
  four park/unpark requests and the post-concurrency solo follow-up match the lazy-off reference; GPU
  journal clean.
- `llama-server -np 4` on 1 GPU layer, 2 GPU tensor and 3 GPU layer with `MOE_CPU_MISS_POOL=auto`:
  four concurrent `/completion` requests (128 tokens each) all returned non-empty coherent text; each
  arm exited cleanly, logged armed + `batches/jobs` with `gpu_timeouts=0 gpu_overflows=0`
  (`1gl` 5257/26093, `2gt` 10588/52333, `3gl` 5322/26236), no abort/assert, GPU journal clean.
- Sequential two-slot text oracle (`gate-park-idle-slots` park == lazyoff) is byte-identical in both
  1 GPU and 2 GPU arms.  No co-batched two-slot text diff was used.

## MTP / speculative acceptance (auto vs `MOE_CPU_MISS_POOL=0`)

| shape | arm | text | eval t/s | acceptance / mean len |
|---|---|---|---|---|
| embedded MTP, Qwen3.6 UD-Q4_K_M, 1 GPU layer | auto | 1560 chars `e048d3e5a9c9` | 50.81 | 0.83871 / 3.49 |
| same | off | 1560 chars `e048d3e5a9c9` | 46.91 | 0.80717 / 3.40 |
| same, 2 GPU tensor | auto | 1549 chars `16fa4f15b3b8` | 51.95 | 0.81532 / 3.45 |
| same | off | 1549 chars `16fa4f15b3b8` | 50.51 | 0.83105 / 3.49 |
| sidecar MTP (Qwen4 Q4_K_M + Q4_0 head), 1 GPU layer | auto | 1669 chars `00240c9e2924` | 53.84 | 0.79204 / 3.36 |
| same | off | 1666 chars `93a17e8693c7` | 50.34 | 0.81081 / 3.43 |
| same, 2 GPU tensor | auto | 1658 chars `2fa5c790ecf8` | 63.62 | 0.83871 / 3.49 |
| same | off | 1641 chars `2afd1e38b5dc` | 59.44 | 0.77056 / 3.31 |

Embedded-MTP auto == off text on both device counts; the sidecar shape moves a few tokens because the
active CPU/GPU arithmetic is its own numeric arm (expected under `GREEDY-PURITY.md` §130).  Plain auto
on the embedded shape read `16fa4f15b3b8` vs draft-mtp auto `e048d3e5a9c9` on 1 GPU -- the verify
batch changes the partition, another reason the feature stays opt-in rather than default-on.

## Prefill-side role

Long-prompt (128K) prefill with auto was 71.34 s / 1644.5 t/s vs 71.66 s / 1637.3 t/s with the kill
switch on gfx1201 (~+0.4 %), and 32K auto 13.63 s vs off 13.69 s; no prefill regression.  `max_jobs`
already caps CPU work per split, and prefill windows are excluded from the ABBA calibration, so no
separate prefill cap/policy is added.  Canonical prefill-logit is 0.000000 / 100.000 % and the
reaching point is 0.001368 / 98.413 % (both recorded above).

## Records

`TODO.md` #501 retired; `WORKLOG.md` 261227.007; `INVARIANTS.md` r662; `GREEDY-PURITY.md` §130;
`ENVIRONMENT.md`/`DIAGNOSTIC.md` §69; `MANIFESTS.md` gate 87; `scripts/numeric-defaults.tsv`
`r642-moe-cpu-miss-pool`; `archive/work/moe-cpu-overlap-r662/`.  The submitter's Windows arms remain
their own record and are not re-run here; the permanent opt-in decision does not depend on them.
