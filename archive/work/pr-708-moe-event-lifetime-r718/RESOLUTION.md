# PR #708 resolution -- MoE expert-cache cross-context event lifetime (r718, 2026-12-31)

**Submission.** Contributor PR #708 (`@zhq445078388` / `yikuaier <445078388@qq.com>`, branch
`wip/fix-moe-cache-event-lifetime-r715`), one patch `0001-fix-moe-cache-event-lifetime-r715.patch` (8 files,
+2696/-360, cut against r715 and applying cleanly to r716/r717), plus the campaign `README.md` and a
`wip/CAMPAIGNS.md` row.  The PR was merged into `main` (`484c44da`) for the formal merged-PR acknowledgement and
the whole directory moved here (no stub).

**What it does.**  Long-lived `cudaEvent_t` handles in the process-global MoE expert cache are recorded on a
backend context's streams but outlive that context.  The submission wraps them in `moe_stream_event`
(`ggml/src/ggml-cuda/moe-event-lifetime.h`: last recording stream, `ensure`/`record`/`query`/`retire`/`destroy_now`),
retires only the events a dying stream owns from `moe_cache_stream_destroyed()` inside
`~ggml_backend_cuda_context()` before `cudaStreamDestroy`, and covers every retained MoE event class:
`dr_map`/`dr_lag`, `g_gather_read_ev`, shared and per-table bounce rings, the shared-row-0 span ring,
`host_pool_t::slot_ev` and per-stream double-buffered `cold_fences[dev][8]` with bounded dirty-stream tracking,
the split-sink post-compute ring and `g_split_cold`, plus `slot_need_cold_drain` / orphan unrecorded handle
cleanup.  `moe_stage_order_ev` / `_seq` / `_valid` move from function-static per-device globals to the
`ggml_backend_cuda_context` (`common-context.cuh`) so ordering state and the event belong to one context.  The
retirement summary is a `GGML_LOG_DEBUG` line behind the existing `GGML_MOE_STAGE_DEBUG` env var; there is no new
env var, CLI option, `#define` or block.

**Assessment -- accepted; idea and claims are sound, with Linux build polish.**  The contributor's Windows arm
(2x R9700 gfx1201, Windows 11 / ROCm HIP, same-process 3-round `llama_init_from_model -> 96-tok greedy ->
llama_free(ctx)`, Qwen4-35B-A3B Q4_K_M, `-sm tensor`, `MOE_EXPERT_CACHE_MIB=1024`, 7/7 modes, 21/21 rounds rc0,
identical text, 89,136 retired items; unpatched r715 control crashed `0xC0000005` in round 3 init) is recorded as
theirs in `benchmarks/2026-12-31-pr708-moe-event-lifetime.md`.  On Linux (ROCm 10.2, gfx1201) the same
`0xC0000005` does **not** reproduce: a direct probe creates/records an event, destroys the stream, then
queries/syncs/destroys the event with every HIP call returning success; the unpatched r717 build completes the
3-round Qwen4 turnover with rc0 3/3 and identical text and emits no stale-event warnings.  That is a Windows/HIP
runtime difference, not evidence the invariant is sound: a process-global event recorded on a destroyed stream is
still a dangling stream reference by contract, the staging order event/sequence was shared across contexts, and
re-recording a pending event from another stream discards its previous drain guard (a real race independent of
the runtime's tolerance).  The patch is arithmetic-neutral (no kernel change; Linux greedy text identical) and
defensive on Linux.

**Polish and placement.**  The submitted test file used `uint32_t`/`uint64_t` without `<cstdint>` and failed to
compile with Linux clang++/libstdc++ (`uint32_t` undeclared); the integrated patch adds `#include <cstdint>`.
`tests/test-moe-event-lifetime.cpp` was added to the required offline ctest list in
`scripts/check-offline-tests.sh` and `scripts/README.md` (nine delivery tests).  The submission named block `0012`
for `ggml-cuda-moe-cache-hooks.cu`, but the new hook arguments and `common-context.cuh` fields belong to `0014`
and the new `moe_cache_stage_table()` signature/definition to `0016`, so the hook file was deferred to `0016`
(owner override) to keep the layer closure (still 17 within ratchet 32); `common-context.cuh` landed in `0014`,
`moe-expert-cache.cu`/`.h` and the new header in `0016`, `tests/CMakeLists.txt`/new test in `0018`, and the
`ggml-cuda.cu` destructor call in `0019`.  `0012` is untouched.  No block added/renumbered/retired, `0300`
unchanged, no new env/option/`#define`/TODO/numeric row; `DIAGNOSTIC.md`'s existing `GGML_MOE_STAGE_DEBUG` row
notes the new retirement summary.  Fold command: `scripts/fold-into-blocks.py --fix-whitespace` onto r717 (`base`
`96585a55b`, old tip `9899f94a9`) with `--owner ggml/src/ggml-cuda/moe-event-lifetime.h=0016 --owner
tests/test-moe-event-lifetime.cpp=0018 --owner ggml/src/ggml-cuda/ggml-cuda-moe-cache-hooks.cu=0016`.  Release
`v20-96585a55b-r718` prepared (tree `dcd9d45e22993e887e604f96fd47d02781231639`, derived tip `03bdaed44`).

**Validation.**  `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17
within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 1 new, hub churn code-only for
`common-context.cuh`, credit 67 handles / 282 rows / 0 debt, numeric register 114 rows); whole-set `all` builds
rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`) and gfx1151 (`halo`); `check-shlib-symbols.sh` 16/16 all three;
`check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); `test-moe-event-lifetime` PASS
(default) and all 12 `--legacy*` counterexamples exit 1, also PASS on `fingon`/`halo`; canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-host-pool.sh` **64/64** (`156 chars
sha=83d058e8af9c`, tsplit identical); `gate-moe-promise.sh` PASS; `gate-host-expert-text.sh` 3/3 (`337 chars
sha=bed4f0c88454`); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4,
evictions 9196, acceptance 0.68836); `gate-two-lane-prefill.sh` 15/15 (`86b7f9b5aa80`); `gate-fusion-alias-copy.sh`
PASS; `gate-moe-cache-cli.sh --no-prefix` PASS; MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU,
`-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3 vs none) `none == draft-mtp` all axes (R `9274 87870767ff66`,
P `6226 83c8ddd5aac7`, C `12654 8a6a5dbf15cb`, K `2173 b99f18798b64`; rates 114.4->209.4 / 112.2->201.1 /
114.9->233.1 / 115.4->248.6 t/s); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (27B Q8_0, 3-GPU tensor,
q8_0 KV, TG 31.03 / 130.82 / 222.58 t/s); coherence 4B `111 chars sha=7e6229b260f6` (1-GPU layer and 3-GPU
tensor), 9B `116 chars sha=0fcee4c7c9cb` (primary and fingon), halo 4B `7e6229b260f6`; Linux context-rotation
turnover (Qwen4-35B-A3B Q4_K_M, 2 devices `-sm tensor`, cache 1024, lme 1, ncmoe 24, sink/split-cold/span ring)
3/3 rounds identical text, and a two-context probe (free context A while B survives) rc0 no faults; GPU journals
clean.  Windows real-silicon arms remain the contributor's.
