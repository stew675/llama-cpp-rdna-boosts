# PR #703 resolution -- STEP3 tail-gather honors `sched_input_gatherable()` at the decode/verify band (r714, 2026-12-31)

**Submission.** Contributor PR #703 (`@zhq445078388` / `yikuaier`,
branch `wip/fix-sched-step3-tail-gather-band-r711`), one patch
`0001-fix-sched-step3-tail-gather-band-r711.patch` (sha256 `6713e6c51131a4f928478ec321ce85f3c98fe809998675745625b73c6bd51810`,
17 653 B, 3 files, +418), cut against r711 tree `a0ae2727...`, applying unchanged to the r713 tree
`9a1316a3...`.  The submission merged into `main` (`a287e694`) for the formal merged-PR acknowledgement and the
whole directory was moved here (no stub).

**What it does.**  `ggml/src/ggml-backend.cpp` (`ggml_backend_sched_copy_input()`, block `0019`) had two device
gather sites for a host-expert table: the main branch guarded by `sched_input_gatherable()`, and the STEP3
bit-1 tail-gather branch reached only after `moe_cache_update()` declined, which called
`moe_cache_gather()` unconditionally.  The PR adds the same `sched_input_gatherable(sched, split, input,
input_cpy)` guard to the STEP3 branch.  Without it, a decode/verify-band update decline (e.g. a tight arena on
a partial host master) took the gather over the routed op, which also kept the deferred arena sizing from
latching; the routed op then never reached the arena slot-remap path and every decode step gathered from the
host set.  Reproduced on Linux gfx1201 (`soar`, one R9700, Flash-Next GSQ-RCO-IQ3_S + shared Q4_K_M MTP,
`MOE_EXPERT_CACHE_MIB=1024`, `MOE_CPU_MISS_POOL=0`, `-ncmoe 40 -lme 2`, `-n 16`, greedy): pre-fix `1.4 t/s`
(`device gather: 717 calls`, STEP3 tail-gather at `n_tok=2`) vs fixed `15.6 t/s` (STEP3 tail-gather absent,
`device remap: 123 tables served`), both reading `88 chars sha=0cf24a38e3c3`; the fix restores the scheduler
copy path at the decode/verify band.

**Assessment -- accepted; the bug and the guard are sound.**  The guard matches the main gather branch and the
predicate's documented policy (at or below the decode/verify band the arena's slot-remap path owns the routed
op).  Polish added during integration:
- The STEP3 bit-1 comment and the branch comment now state that the branch honors `sched_input_gatherable()`,
  so a decode/verify-band decline uses the scheduler copy path and does not hold off the deferred arena sizing
  (removing the old "inside the decode/verify band" claim).  Prefill tails above the band and below the staging
  width gate (or mode 2 above the band) still gather, as measured by the NemoChonk campaign; the change
  deliberately removes the decode-band bypass.
- Added `test-sched-step3-gather` (5/5 PASS; pre-fix 3/5 FAIL on the three band cases, above-band cases PASS;
  adjacent `test-sched-nosplit` 8/8 PASS) as a required offline ctest in `scripts/check-offline-tests.sh`
  (seven delivery tests) and listed it in `scripts/README.md`.
- No new block, env var, CLI option or `#define`; no TODO or numeric register row (transport/correctness only,
  bit-identical text).

**Integration (no block added/renumbered/retired; `0300` unchanged).**  Folded by
`scripts/fold-into-blocks.py` onto r713 (`base` `96585a55b`, old tip `8441ddc85`): `0018`
`tests/CMakeLists.txt` + new `tests/test-sched-step3-gather.cpp`; `0019` `ggml/src/ggml-backend.cpp`.
Release `v20-96585a55b-r714`, tree `d8d48964f843e018a18d6cba4810703daaf08de1`, derived tip `b45b1a552`.

**Validation (tree `d8d48964f843e018a18d6cba4810703daaf08de1`, derived tip `b45b1a552`).**
`validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet
32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit 67 handles / 279 rows /
0 debt, numeric register 112 rows); whole-set `all` builds rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`) and
gfx1151 (`halo`); `test-sched-step3-gather` 5/5 on all three; `check-shlib-symbols.sh` 16/16 all three;
`check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt, new test required); canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-host-pool.sh` **64/64** (`156 chars sha=83d058e8af9c`);
`gate-host-expert-text.sh` 3/3 (`337 chars sha=bed4f0c88454`); gate 88
`gate-moe-devremap-partial.sh` PASS (`f3de03cd510f`, `submirror_repairs=470`, `devremap-off` / `cold-off`
identical, GPU journal clean); `gate-two-lane-prefill.sh` PASS 15/15 (text `86b7f9b5aa80`);
`gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, evictions 9189,
acceptance 0.68836); MTP four-axis Protocol A `none == draft-mtp` all axes (R `9274 87870767ff66`,
P `6226 83c8ddd5aac7`, C `12654 8a6a5dbf15cb`, K `2173 b99f18798b64`); `llama-batched-bench -npp 16 -ntg 32
-npl 1,4,8` rc 0 (TG 30.80 / 130.88 / 222.12 t/s); host-expert hook kill-switch arms (Qwen3.6-35B-A3B Q4_K_M,
1 GPU, `-ncmoe 24 --host-experts pool --moe-cache-mib 2048`, pins) default / `MOE_HOST_POOL_COLD=0` /
`GGML_MOE_DEVREMAP=0` all `150 chars sha=4ac3a523160f`, census `device remap: 360 tables served, 69 of 429
offers declined`, sequential 2-slot `llama-server -np 2` replies both `107 chars sha=ffe5048f3f82`; coherence
4B `111 chars sha=7e6229b260f6` (1-GPU layer and 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151
4B `111 chars sha=7e6229b260f6`; PR repro arms on the r714 tree: default / `LLAMA_NEMOCHONK_STEP3=0` /
`GGML_SCHED_DEVGATHER=0` / `GGML_SCHED_DEVGATHER=force` all `88 chars sha=0cf24a38e3c3`; `gate-optional-build.sh`
SKIP (0 optional); GPU journals clean on all three boxes.  The contributor's Windows 1x R9700 table
(`0.571 -> 4.314 t/s`, 7.56x, identical output hash `af8837e7748dc2fb`) is recorded as theirs in
`benchmarks/2026-12-31-pr703-step3-tail-gather.md`.

**Records.** `benchmarks/2026-12-31-pr703-step3-tail-gather.md`; `patches/README.md` 261231.018;
`INVARIANTS.md` r714; `CONTRIBUTORS.md` PR #703; `WORKLOG.md` 261231.018; `MANIFESTS.md` block `0018`/`0019`
row; `DIAGNOSTIC.md` §70 note; `scripts/check-offline-tests.sh` + `scripts/README.md`; `wip/CAMPAIGNS.md`.
