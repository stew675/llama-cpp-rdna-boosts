# RESOLUTION — PR #629 promoted in r628

Accepted and folded into existing blocks `0000` + `0006` + `0008` + `0011`; no block added,
renumbered or retired.  Released as `v20-6a72ead81-r628` (tree
`523331c40f47e59252ccacf4182fab4dba511169`, derived tip `a2671bea9`).

**Assessment.**  Sound in mechanism and direction, and accurate in its claims.  A partial expert
arena with a published slot remap no longer stands the decode gate+up+GLU fusion down: each lane's
own remap is threaded through the fused kernel (`gate_ids`/`gate_ids_stride`), the gate lane's cold
geometry is resolved independently of the up lane, and the `raw_gate_id < 0` guard mirrors the up
lane.  P7b host-master and `need_full` MMVF identity guards stay; prefill MMB/MMQ callers pass no
`gate_ids_cpy` and now stand down `MIXED` for any remap; biased pair arms stand down when either
lane carries a remapped ids buffer.  `GGML_CUDA_MOE_NONID_GLU=0` restores the identity-only guard.

**Adaptations.**  (1) Folded by line ownership into `0000` (`mm.cuh` fusion-args fields +
`mmvq.cu` plumbing/shared-expert call), `0006` (`mmvq-moe.cu` gate-lane id/cold/negative guard),
`0008` (`moe-glu-fuse.h`, `moe_cache_*` query/redirect/classify and header declarations) and `0011`
(`ggml-cuda-try-fuse.cu` guard/args/stand-down and the `mmvf.cu` assertion); no block
added/renumbered/retired.  (2) Added gate **79** `scripts/gate-moe-nonid-glu.sh` (default vs
`GGML_CUDA_MOE_NONID_GLU=0` `mmvq_glu` in-place delta, `mixed_lanes=0`, one greedy hash, journal).
(3) Fixed `scripts/gate-host-pool.sh`'s `pinlate` per-table-ring branch: a valid latched arm can
serve every remaining fill from the pre-latch pool and read 0 `FAILED fills`; the latch line and
`pool_after_latch > 0` (both HARD checks above it) already prove the arm live.  (4) Documented
`GGML_CUDA_MOE_NONID_GLU` in `DIAGNOSTIC.md` §1.2 and added the exact-fallback numeric register row
`r628-moe-nonid-glu`.  (5) Credit: `CONTRIBUTORS.md` (`@zhq445078388`, `register`).

**Validation.**  Linux gfx1201 / ROCm 10.2: gate 79 **PASS** (default `mmvq_glu 94` > kill 46,
one hash `6541eadb9041`, journal clean); gate 79 also PASS on gfx1100 (`fingon`) with the same
counts/hash; canonical and reaching `--ub 1` / `--ub 4` prefill-logit A/B vs the kill switch
**0.000000 / 100.000 %**; `llama-bench tg1024` on the gate shape 90.4 -> 95.3 t/s (+5.4 %, kill
90.3); full ladder PASS (see `benchmarks/2026-12-24-pr629-moe-nonid-glu.md`, `WORKLOG.md`
261224.015).  The submission's Windows 11 / 2x R9700 arms remain theirs.
