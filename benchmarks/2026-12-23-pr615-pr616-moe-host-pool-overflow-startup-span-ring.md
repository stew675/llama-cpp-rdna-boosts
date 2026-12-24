# PR #615 + PR #616 — overflow-only MoE host-pool sizing, parallel qd=8 startup, direct L2 fill, two-tier span ring and span-ring peer reuse (r616)

**Change.**  Paired contributor PRs #615/#616 (`@zhq445078388`, base r604, folded on the r615 tree into
block `0012`).  New pure-C++ plan headers `moe-host-pool-overflow-plan.h` and `moe-span-ring-plan.h` (tests
appended to `tests/test-moe-cache-plan.cpp`).  Default-on mechanisms with `=0` kill switches:
`MOE_HOST_POOL_OVERFLOW_ONLY` (full-VRAM host tensors get 0 L2 slots; the budget water-fills overflowing
tensors up to a full mirror), `MOE_STARTUP_FILL_PARALLEL` (one coalesced `qd=8` read per unique host tensor
with double-buffered async H2D and a temporary pinned staging ring freed before return),
`MOE_HOST_POOL_SPAN_TWO_TIER` (`16 large + 64 compact` entries in the same `<= 32 * full_alloc` pinned
ceiling) and `MOE_HOST_POOL_SPAN_PEER_REUSE` (split span reads leave a read-only full-expert tag in the
shared portable ring so sibling GPUs serve hits with zero storage reads).  Direct L2 prefill fill and dead
startup bounce-ring release follow `MOE_HOST_POOL_OVERFLOW_ONLY=1`.

**Platform and methodology.**  Linux gfx1201 (R9700), ROCm 10.2.0, never run in parallel.  Baseline =
r615 tree (`f1336c880cc9d439679d451f097cc0a50e419e3d`, commit `95418d22a`) saved beside the patched build at
the same source path (`$ORIGIN` libraries).  Patched = r616 tree
`574505690d33f305f88b351b7f99a1676c91cc` (derived tip `20efca187`; working build commit `31a45db27`).
Pins unless stated: `ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`.

**Adaptation (submission `max_useful` cap).**  The submitted overflow-only planner capped an overflowing
tensor at the minimal slot count whose `sl - reserve(sl)` covered the bare overflow count
(`n_experts - arena_slots`).  On the delivery's partial-pool host-expert split shape that removed the L2
pool's complement and sink-exchange headroom: the fixed pool shrank from 40,032 slots / 33,881 MiB to
11,499 slots / 9,732 MiB (h 0.97 -> 0.29) and prefill dropped from the r615 baseline **720.3 t/s** to
**632.7 t/s** (-12 %), and its own `MOE_HOST_POOL_OVERFLOW_ONLY=0` control read **825.2 t/s** (-23 %), all
text identical.  The integrated code keeps the full-VRAM skip and the budget water-fill, but caps an
overflowing tensor at `n_experts` (a full mirror is allowed; the derived/explicit byte budget still bounds
total pinned bytes).  Re-measured on the same arm: **818.1 t/s**, pinned budget restored to 40,160 slots /
33,989.6 MiB.  The full-VRAM arm below is unchanged by the adaptation.

**Full-VRAM overflow arm — Qwen3.6-35B-A3B UD-Q4_K_M, 2 devices (`0,2`), `-sm layer -cmoe -lme auto`,
`--load-mode mmap --lazy-mode on`, `-c 4096 -ctk q8_0 -ctv q8_0 -fa on -b 1024 -ub 1024 -t 8`, `-p "The
capital of France is" -n 32 --temp 0 --seed 42`.**

| arm | startup identity fill | pinned L2 host pool | greedy text | wall / RSS |
|---|---|---|---:|---|
| default (`MOE_HOST_POOL_OVERFLOW_ONLY=1`) | 120 tables / 120 unique, 18,662.0 MiB @ `qd=8` in 2.87 s (6,500.9 MiB/s), 63.9 MiB temp freed | **0 tensors, 0 slots, 0.0 MiB pinned, 120 full-VRAM skipped** | `150 chars sha=4ac3a523160f` | 5.65 s / 1.85 GB |
| `MOE_HOST_POOL_OVERFLOW_ONLY=0` | same parallel fill | 120 tensors, 30,720 slots, **18,662.0 MiB pinned**, fills=30,720 | `150 chars sha=4ac3a523160f` | 8.47 s / 21.2 GB |

`MOE_STARTUP_FILL_PARALLEL=0` restores the serial identity path with the same greedy text
(`150 chars sha=4ac3a523160f`); `gate-host-pool.sh`'s `fail`/`late` fault arms confirm the parallel path
falls back to serial without changing text.

**Partial-pool split prefill A/B — Flash-Next STEW675-IQ4_NL (93.23 GiB), 2 devices (`0,1`), `-sm tensor
-ncmoe 48 --load-mode dio --lazy-mode on --lazy-size 512`, `MOE_HOST_LIMIT_FRAC=40`, `-c 8192 -ctk q8_0 -ctv
q8_0 -fa on -b 2048 -ub 2048 -t 8`, `prompts/prose-rdna-boosts.txt` (5246 tokens), `-n 2 --temp 0 --seed 42`.**

| arm | prompt t/s | greedy text | mechanism (`-lv 4`) |
|---|---:|---|---|
| r615 baseline | 720.3 | `25 chars sha=6145e62c557a` | 32-entry uniform span ring, 450.5 MiB pinned; host pool 38,736 slots / 32,784.4 MiB pinned, h 0.9714; bounce 392 ms, ring_wait 0.0 ms |
| r616 default | **818.1** (+13.6 %) | `25 chars sha=6145e62c557a` | 80 entries (64 compact + 16 large), 450.5 MiB pinned; host pool 40,160 slots / 33,989.6 MiB pinned, h 0.8049; peer reuse 3677 hits / 6730 experts / **5685.8 MiB saved**; direct L2 fill + dead bounce rings released; ring_wait 76.0 ms |
| r616 `MOE_HOST_POOL_SPAN_TWO_TIER=0` | 770.0 | `25 chars sha=6145e62c557a` | legacy 32-entry uniform ring, peer reuse on |
| r616 `MOE_HOST_POOL_SPAN_PEER_REUSE=0` | 731.2 | `25 chars sha=6145e62c557a` | two-tier ring, no peer reuse |
| r616 both switches off | 726.2 | `25 chars sha=6145e62c557a` | legacy ring, no peer reuse |

**MTP `-ub 6144` arm — same model/devices/load flags, `-c 32768 -b 2048 -ub 6144 --spec-type draft-mtp
--spec-draft-n-max 4`, prose prompt, `-n 16`.**

| arm | prompt t/s | greedy text | mechanism |
|---|---:|---|---|
| r615 baseline | 658.4 | `82 chars sha=2ef992dd5ec6` | 32 uniform entries; ring_wait 17.2 ms, draining 44.0 ms; host pool 38,016 slots / 32,175.0 MiB pinned, h 0.9745 |
| r616 default | **720.6** (+9.5 %) | `82 chars sha=2ef992dd5ec6` | 80 entries (64c+16L), 450.5 MiB pinned; ring_wait 77.5 ms, draining 0.2 ms; peer reuse 3584 hits / 6486 experts / 5493.0 MiB saved; host pool 40,139 slots / 33,971.8 MiB pinned, h 0.8874; draft acceptance 0.50000 (9/18) both |

(On the adapted source before the closure-ratchet local-name cleanup, the same MTP arm's switch combos
measured `TWO_TIER=0/PEER=1` 669.3, `TWO_TIER=1/PEER=0` 637.9, both off 634.9 t/s, all `82 chars
sha=2ef992dd5ec6`; local-variable names in a pure plan header do not change the arithmetic or path.)

**Claim accuracy.**  (1) #616's premise that "#613's split layout was 8L+96c" is not true of the delivered
r615 tree: #613/#614 shipped the legacy 32-entry uniform ring; the two-tier layout is new here.  (2) The
submission's `387.4 ms -> 0.6 ms` `ring_wait` A/B is not reproduced as an absolute number on Linux r615
(baseline read 17.2 ms on the MTP arm and 0.0 ms on the `-ub 2048` arm; r616 reads 77.5 / 76.0 ms), yet the
two-tier + peer-reuse combination is a measured +9.5 % / +13.6 % prefill gain over the r615 baseline and
every switch arm is greedy-identical.  (3) #615's full-VRAM skip and parallel `qd=8` startup reproduce;
its bare-overflow `max_useful` cap was adapted as described above.  (4) The submission notes its arms are
Windows 11 / 2x R9700 and that Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` gates were not run; those are run here
and recorded below.  Its Windows arms remain theirs.

**Logit identity.**  Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, ctx 512,
chunks 40).  Host-expert `-sm tensor` exact-fallback point (Flash-Next STEW675-IQ4_NL, `--extra "-ncmoe 48
--load-mode dio --lazy-mode on --lazy-size 512" --sm tensor --device 0,1 --ctx 512 --chunks 2`, pins
`MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0,MOE_HOST_LIMIT_FRAC=40`) with the base arm all eight
r615/r616 switches `=0`: **0.000000 / 100.000 %** (base PPL 3.0101).

**Gates (r616 tree `574505690d33f305f88b351b7f99a1676c91cc`).**  Whole-set build rc 0; `validate-set.sh` PASS
(strict 21/21, tree match, closure 4 within ratchet 32, rung 0 unexplained / 0 moved / 0 new, hub churn 0,
credit 0 debt, check 14 OK); `test-moe-cache-plan` extended PASS; `check-shlib-symbols.sh` 16/16;
`check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); `gate-host-pool.sh` 60/60
(`ref`/`tsplit` `156 chars sha=83d058e8af9c`, `pinlate` KLD 0.000000 / 100.000 %); `gate-moe-promise.sh` PASS
(seq + fault `595 chars sha=c16ca3874bc2`); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4
`86b796d314e3`, rows-host 4/4, evictions 9177, acceptance 0.68836); `gate-spec-purity.sh --no-probe
--no-four-axis` PASS (`7faa30b876f7` / `9fde951db8b9`); `gate-meta-slot.sh` PASS (`568 chars
sha=50ef4385ff0b`); `gate-gather-mask.sh` 10/10; `gate-fusion-alias-copy.sh` PASS; `gate-host-expert-text.sh
--quick` PASS (`337 chars sha=bed4f0c88454`); `test-backend-ops -o MUL_MAT_ID` 1793/1793; coherence
Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor; cross-arch carrier builds rc 0
on gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `111 chars
sha=7e6229b260f6`); GPU journal clean over the gate windows.
