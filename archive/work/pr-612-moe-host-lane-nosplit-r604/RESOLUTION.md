# RESOLUTION — PR #612, MoE host-lane safety guards and identity no-split, promoted r611

**Status: PROMOTED (2026-12-23, r611).**  Contributor PR #612 (`@zhq445078388`) carries two standalone
commits on r604: the MoE host-lane safety guards (raw-host-lane fusion stand-down, host-master lookup,
per-op last-resort staging with a zeroed quantized tail, graph-capture refusal) and the scheduler identity
no-split collapse for decode-band routed host-expert tables (`moe_cache_identity_nosplit` on the backend
iface, `sched_moe_identity_nosplit` / `ns_src` / `sched_moe_nosplit_prepare`, the `-sm layer` collapse of
the split input copy and per-layer boundaries, and `tests/test-sched-nosplit.cpp`).

**Assessment.**  Sound and accurate.  Both commits apply cleanly on r610; the CPU mock test passes 5/5;
the mechanism is non-vacuous on Linux gfx1201 / ROCm 10.2.  On Qwen3.6-35B-A3B UD-Q4_K_M (`-sm layer
-cmoe -lme auto`, 2 devices, pins `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`): the `-lv 4` line
reads `MoE identity no-split: 120 routed host weight(s) uncopied, graph has 3 splits` versus 43 splits
when disabled, with the same greedy text (`4ac3a523160f`) and `llama-bench -p 512 -n 128 -r 3`
TG 78.86 -> 84.56 t/s (+7.2 %) / PP 5276.86 -> 5306.31 t/s.  On Qwen4-35B-A3B Q4_K_M + MTP on 2 devices
`-sm layer -cmoe`: TG 90.4 -> 112.6 t/s, PP 112.9 -> 131.3 t/s, same text (`8ea3b0c3a4dc`).  On
Flash-Next STEW675-IQ4_NL with MTP on 3 devices `-sm layer -ncmoe 47 -lme auto` (`--load-mode mmap
--lazy-mode on --lazy-size 2048`): TG 70.6 -> 78.5 t/s, PP 78.5 -> 83.7 t/s, same text
(`156 chars sha=83d058e8af9c`); the no-MTP arm is flat/slightly up (TG 38.2 -> 39.1 t/s, PP 91.9 -> 90.9
t/s, same text).  The contributor's Windows 11 / 2x R9700 arms remain theirs: isolated `2x IQ3_S -sm layer`
PP +5.61 % / TG +5.40 % identical text, MTP +0.95 %; the negative `-4.3 %` TG / `-0.47 GiB` peak-WS figure
in their README is the combined `#611`-`#617` full-stack MTP arm, not #612 alone.

**Integration adaptations.**  (1) The maintainer's default-on decision: `GGML_SCHED_MOE_IDENTITY_NOSPLIT`
ships **default ON**, with `=0` as the documented kill switch (the submission shipped default OFF; the
`tests/test-sched-nosplit` arms were inverted to cover kill-switch `=0` and default-on unset).  (2) Folded
by current line ownership into existing blocks with no block added/renumbered/retired: block `0011`
(`ggml-cuda-try-fuse.cu` raw-host-lane stand-down, `mmvq.cu` `MOE_CACHE_SERVE_MIXED` down-fold stand-down),
block `0012` (the iface field, CPU/RPC/CUDA/Meta initializers, scheduler struct/hooks/`ns_src`/`ns_push`,
all `moe-expert-cache.cu/.h` P7b guards and `moe_cache_nosplit_ok`, hooks.cu/.cuh, `mm.cu` last-resort
staging, `tests/CMakeLists.txt` + `tests/test-sched-nosplit.cpp`), block `0016` (`ggml-cuda.cu` graph
compatibility check, debug host-src assertion helper + acceptance), and block `0019`
(`ggml-backend.cpp` `sched_moe_nosplit_prepare` + pre-compute re-check calls in `compute_splits` and
`graph_compute_async_pair`, whose context lines are block-0019-owned).  (3) The new kill switch and the
`GGML_SCHED_MOE_NOSPLIT_FORCE_FALLBACK` diagnostic are documented in `DIAGNOSTIC.md` §65 with an
`ENVIRONMENT.md` §65 pointer.  (4) The new test is added to `scripts/check-offline-tests.sh` `REQUIRED`.
(5) `-sm tensor` remains inert by design; the follow-up extension is
`wip/moe-identity-nosplit-tensor-split/`.

**Validation (tree `9b4f11ac66c9e08ace64896b35e82760d9e54705`, derived tip `db82202f3`, release
`v20-6a72ead81-r611`; local gfx1201 / ROCm 10.2 unless noted).**  `validate-set.sh` PASS (strict 21/21,
rung 0 unexplained / 4 new env, closure 4 within ratchet 32, block syntax 63, hub churn 0, credit 0 debt,
check 14 OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK;
`test-sched-nosplit` 5/5; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-moe-promise.sh
--seq-only` PASS (`broken=0 repaired=0 stale=2304`); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4
`86b796d314e3`, rows-host 4/4, pressure/trigger agree, evictions 9169, acceptance 0.68836);
`gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`,
3-device tensor); `gate-host-pool.sh` **61/61**; `test-backend-ops -o MUL_MAT_ID` 1793/1793; coherence
Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor; GPU journal clean over the
gate windows.  `check-offline-tests.sh` PASS (4 environment-exempt; includes `test-sched-nosplit`); cross-arch builds rc 0 + coherence gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`); GPU journal clean.

Record: `WORKLOG.md` 261223.015; `patches/README.md` 261223.015; `INVARIANTS.md` r611;
`benchmarks/2026-12-23-pr612-moe-host-lane-nosplit.md`; `CONTRIBUTORS.md`; `DIAGNOSTIC.md` §65 /
`ENVIRONMENT.md` §65; `scripts/check-offline-tests.sh`; blocks `0011` + `0012` + `0016` + `0019`.
