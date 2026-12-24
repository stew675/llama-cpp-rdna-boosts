# RESOLUTION — PR #615, overflow-only MoE host-pool sizing, parallel qd=8 startup identity fill and direct L2 prefill fill, promoted r616 (paired with #616)

**Status: PROMOTED (2026-12-23, r616).**  Contributor PR #615 (`@zhq445078388`) carries three standalone
commits on r604 + #613 + #614: overflow-only L2 host-pool sizing with water-filling (`moe-host-pool-overflow-plan.h`;
`MOE_HOST_POOL_OVERFLOW_ONLY=1` default ON, `=0` restores legacy uniform/cov sizing), coalesced `qd=8`
parallel startup identity placement (`MOE_STARTUP_FILL_PARALLEL=1` default ON, `=0` restores serial), and
direct L2 prefill fill with dead startup bounce-ring release (follows `MOE_HOST_POOL_OVERFLOW_ONLY=1`).

**Assessment.**  The mechanisms are real and reproduce on Linux gfx1201 / ROCm 10.2: full-VRAM host tensors
are skipped (0 slots / 0.0 MiB pinned; Qwen3.6-35B-A3B UD-Q4_K_M 2 devices `-sm layer -cmoe -lme auto` read
`0 tensors, 0 slots, 0.0 MiB pinned, 120 full-VRAM skipped` vs `120 tensors, 30720 slots, 18662.0 MiB pinned`
under `MOE_HOST_POOL_OVERFLOW_ONLY=0`; greedy text identical `150 chars sha=4ac3a523160f`), the parallel startup
fill reads 120 host tensors once at `qd=8` (18662.0 MiB in 2.87 s, 6.5 GiB/s, 63.9 MiB temp staging freed) and
falls back to the serial path identically under `MOE_STARTUP_FILL_PARALLEL=0` or the fault hooks, and the
direct L2 fill / dead bounce-ring release fires when every overflowing tensor is 100 % L2-covered.  One
submission mechanism required adaptation and one claimed premise was wrong:
(1) the submission's `max_useful` cap (the minimal slot count whose `sl - reserve(sl)` covers the bare
`overflow_experts` count) removed the L2 pool's complement/exchange headroom.  On the delivery's partial-pool
host-expert split arm (Flash-Next STEW675-IQ4_NL 2 devices `-sm tensor -ncmoe 48
MOE_HOST_LIMIT_FRAC=40`, `-ub 2048`, prose 5246 tokens) the unmodified PR measured **632.7 t/s** vs the
r615 baseline **720.3 t/s** (-12 %) and its own `OVERFLOW_ONLY=0` arm **825.2 t/s** (-23 %), because the
fixed pool shrank from 40,032 slots / 33,881 MiB to 11,499 slots / 9,732 MiB and lost the sink headroom.
The integrated code therefore keeps the full-VRAM skip and budget water-fill but caps an overflowing tensor
at `n_experts` (full mirror) instead of the bare overflow count; the same arm then reads **818.1 t/s** with
identical text (`25 chars sha=6145e62c557a`) and identical pinned-budget behaviour when every tensor is
full-VRAM.  (2) The submission notes Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` gates were not run on its host;
they were run here and pass (below).  Its Windows arms remain theirs.

**Integration adaptations.**  Folded into block `0012` (no block added/renumbered/retired): the new pure-C++
`moe-host-pool-overflow-plan.h` (adapted: `max_useful = n_experts` for overflowing tensors, reserve config
removed), all `moe-expert-cache.{cu,h}` changes, and tests appended to `tests/test-moe-cache-plan.cpp`
(overflow max-useful, late budget cap, water-fill, reset).  The two kill switches are documented in
`DIAGNOSTIC.md` §1.2.1 and the `MOE_HOST_POOL_MIB` / `MOE_HOST_POOL_FRAC` rows in `ENVIRONMENT.md` §1.2.1
were corrected for overflow-only sizing.  The submission's three patch files and README are preserved
verbatim here.

**Validation (r616 tree `574505690d33f305fcf88b351b7f99a1676c91cc`, derived tip `20efca187`, release
`v20-6a72ead81-r616`).**  `validate-set.sh` PASS (closure 4 within ratchet 32, rung 0 unexplained, hub
churn 0, credit 0 debt, check 14 OK); `test-moe-cache-plan` extended PASS; canonical `gate-prefill-logits.sh`
0.000000 / 100.000 %; host-expert `-sm tensor` all-8-switches-off exact-fallback 0.000000 / 100.000 %
(base PPL 3.0101); `gate-host-pool.sh` 60/60; `gate-moe-promise.sh` PASS; `gate-moe-residency-repro.sh
--quick` PASS; `gate-spec-purity.sh --no-probe --no-four-axis` PASS; `gate-meta-slot.sh` PASS;
`gate-gather-mask.sh` 10/10; `gate-fusion-alias-copy.sh` PASS; `gate-host-expert-text.sh --quick` PASS;
`test-backend-ops -o MUL_MAT_ID` 1793/1793; coherence 4B `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU
tensor); cross-arch builds gfx1100 (`fingon`) / gfx1151 (`halo`) + coherence; GPU journal clean.  Full
measurement record: `benchmarks/2026-12-23-pr615-pr616-moe-host-pool-overflow-startup-span-ring.md`.

Submission files: `README.md`, `0001-ggml-cuda-overflow-only-host-pool-L2-sizing-with-water.patch`,
`0002-ggml-cuda-coalesced-qd8-parallel-startup-identity-place.patch`,
`0003-ggml-cuda-direct-L2-prefill-fill-and-dead-startup-bounc.patch`.

Record: `WORKLOG.md` 261223.024; `patches/README.md` 261223.024; `INVARIANTS.md` r616; `CONTRIBUTORS.md`;
`ENVIRONMENT.md` §1.2.1; `DIAGNOSTIC.md` §1.2.1; block `0012`; release `v20-6a72ead81-r616`.
