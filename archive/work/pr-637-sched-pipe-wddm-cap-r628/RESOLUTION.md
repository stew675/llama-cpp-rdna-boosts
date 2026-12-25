# RESOLUTION — PR #637 integrated in r632

Accepted and folded into existing block `0019` only; no block added, renumbered or retired.
Released as `v20-9c6a37dab-r632` (tree `4c925912ef959e8c7d46f21feed03486f260be7d`, derived tip `a6cfc1e9f`).

**Assessment.**  The mechanism is sound and the submitted patch applied cleanly to the r631 tree and built on Linux
ROCm 10.2 and MSVC.  One premise in the submission is overstated and is corrected in the delivery record: since
r572 the backend's `optional_alloc_within_free_cap()` (`GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB`, default 768 MiB,
auto-raised by `GGML_CUDA_LOW_FREE_MIB + 256` / `GGML_CUDA_MIN_FREE_MIB`) already refused the actual
over-headroom staging allocation on a slab-inactive device; a 3 x 850 MiB ring was not allocated on 0.0 MiB free.
What remained was the scheduler planning a non-zero depth (`sched_pipe_free_vram_rule()` treated `fr == 0 &&
tot > 0` as unknown -> depth 3) and retrying futile `stage_buffer()` calls on every host-weight split.  The PR
makes the scheduler's non-slab depth read the same live-headroom floor ladder, degrade cleanly to depth 0
(serial/gather), re-enable on recovery, and re-cap/release dropped slots when a held ring's `pipe_size` grows;
slab-active devices return before any live memory query.  The contributor's Windows WDDM arms
(MUL_MAT_ID 1793/1793, MOE_SELFTEST 180/180, 0-ULP text parity, P1/P2 near-identical throughput) remain theirs.

**Adaptations.**
1. Folded into block `0019` only (the layer owning the scheduler `pipe_begin`/`compute_split` lines; the older
   `sched_pipe_free_vram_rule`/`sched_pipe_choose_bufs` lines are amended as later-layer lines).  No new block,
   `#define`, option or numeric change.
2. Gated the growth-while-held re-cap on `sched_pipe_wddm_cap_enabled()` so `GGML_SCHED_PIPE_WDDM_CAP=0` restores
   the exact pre-patch path (the submission's kill switch left the growth re-cap active).
3. Documented the new kill switch in `DIAGNOSTIC.md` §31 (default on) and recorded the r632 facts in
   `INVARIANTS.md`, `CONTRIBUTORS.md`, `patches/README.md`, this archive and the benchmark record.
4. Extended `scripts/gate-stage-keepup.sh` with section **H** (slab-inactive `GGML_CUDA_SLAB=0` + partial cache):
   uncapped stages `78 host-weight split(s), 1 buffer(s) of 288.0 MiB`; a forced
   `GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB=30000` caps `1 -> 0` with `falling back to serial/gather path` and no
   staging census; `GGML_SCHED_PIPE_WDDM_CAP=0` restores the legacy staging census while `optional device
   allocation refused` still shows the pre-existing floor refusing the fill; all three arms read one greedy hash
   `49bf8044ec4b`.
5. Corrected the submission's 3 x 850 MiB allocation wording in the delivery records (the optional floor was
   already the allocation oracle; the PR fixes the scheduler depth decision and its futile retries).

**Validation on the integrated tree (`4c925912ef959e8c7d46f21feed03486f260be7d`).**  Whole-set `all` build rc 0;
`validate-set.sh` PASS; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS;
`test-kv-cache` PASS; `gate-stage-keepup.sh` PASS A-H; `gate-host-pool.sh` 60/60 (KLD `0.000000 / 100.000 %`);
canonical `gate-prefill-logits.sh` `0.000000 / 100.000 %`; `gate-two-lane-prefill.sh` 15/15;
`test-backend-ops -o MUL_MAT_ID` 1793/1793 and `MOE_EXPERT_CACHE_SELFTEST=1 -o ADD` 180/180; coherence 4B
`1c5d32ac537d` (1 GPU and 3-GPU tensor); cross-arch gfx1100 (`fingon`) and gfx1151 (`halo`) builds rc 0 with
coherence `aa6691ba9089` / `1c5d32ac537d`.  Full record: `WORKLOG.md` 261225.005,
`benchmarks/2026-12-25-pr637-sched-pipe-cap.md`.
