> **ARCHIVED (2027-01-02, r742): PR #723 `draft-head-r735` landed in blocks `0012` + `0019`** --
> contributor PR #723 (`@briansp2020` `register`) merged into `main` and folded: opt-in `LLAMA_NC_DRAFT_HEAD=q3_K|q4_K|q5_K|q6_K`
> requantizes a separate NemoChonk MTP draft file's Q8_0 `output.weight` in memory at load (GGUF untouched, target/embedded
> head untouched, greedy text identical); narrow loader seam `src/llama-loader-convert.h`; default OFF (lossy by
> construction); gate 102 `scripts/gate-nc-draft-head.sh`; submission archived at
> `archive/work/pr-723-nc-draft-head-r742/RESOLUTION.md`.

> **ARCHIVED (2027-01-02, r740): PR #722 `q80-gemm-r735` landed in block `0016`** --
> contributor PR #722 (`@briansp2020` `register`) merged into `main` (`94298aae`) and folded: the RDNA4
> branch of `mmb_q80_exact_gemm_kernel` now uses two LDS buffers by step parity (one LDS-only barrier per
> 64-K step, overlapped loads), exact int32-to-float via integer bias `0x3E22F983` and `d*2^26` scales
> (no `v_cvt_f32_i32`), grouped LDS rows, scalar loader role and 16-byte write-back inside M; bit-identical
> prefill logits, +4.1-8.0 % prefill on 1/2/3 GPUs; submission archived at
> `archive/work/pr-722-q80-gemm-rdna4-r740/RESOLUTION.md`.

> **ARCHIVED (2027-01-02, r739): PR #720 `moe-cpu-pool-rdna4-q6k-q80-r732` landed in block `0001`** --
> contributor PR #720 (`@zhq445078388` `register`) merged into `main` and folded: RDNA4 (`gfx1200`/`gfx1201`
> wave32) exact CPU-vs-GPU parity for `MOE_CPU_MISS_POOL`'s `Q6_K` (VDR2, n_groups=2) and `Q8_0` (VDR4,
> n_groups=16) vec-dot kernels (new `moe-cpu-pool-q6k-q80-rdna4.h`), route selection/order plumbing and
> 0-ULP tests with `--falsify-q6k-order` / `--falsify-q80-order`; default `MOE_CPU_MISS_POOL=0` unchanged
> (inert), no new environment variable, hub header or block; live gfx1201 parity Q6_K 0.000001 / 100.000 %
> (was 0.001158 / 96.825 %) and Q8_0 -0.000001 / 100.000 % (was 0.005188 / 98.413 %); submission archived at
> `archive/work/pr-720-moe-cpu-pool-rdna4-q6k-q80-r739/RESOLUTION.md`.

> **ARCHIVED (2027-01-02, r738): PR #718 `moe-cpu-pool-v8-l3-inplace-r732` landed in blocks `0001` + `0012` + `0016` + `0018`** --
> contributor PR #718 (`@zhq445078388` `register`) merged into `main` and folded: the opt-in `MOE_CPU_MISS_POOL` gains
> v8 L3 in-place CPU reads of the pageable host master (Scheme C 15-bit sentinel), a real `wall_clock64()` `4/8/150 ms`
> two-stage heartbeat watchdog with page-fault lease, fail-closed host sync-rescue + dirty-L3 rescue, and post-DONE
> async L3->L2 promotion (2-bit 2-hit sketch + bandwidth/per-token budget, deferred commit queue); default
> `MOE_CPU_MISS_POOL=0` unchanged (inert), the dead `MOE_CPU_V8_SYNC_RESCUE` no-op knob was dropped; new test
> `test-moe-cpu-pool-v8` (141 checks, 13 `--falsify-v8-*` RC=1) required offline ctest (thirteen delivery tests);
> gate 87 extended with v8 L3 jobs/promotion, kill-switch and timeout-rescue arms; submission archived at
> `archive/work/pr-718-moe-cpu-pool-v8-l3-inplace-r738/RESOLUTION.md`.

> **ARCHIVED (2027-01-01, r734): PR #717 `hc-vec-rounding-r732` landed in block `0012`** --
> contributor PR #717 (`@briansp2020` `register`) merged into `main` (`499e0947`) and folded: the vectorized
> DSV4 hyper-connection kernels (`dsv4_hc_pre_vec` / `dsv4_hc_post_vec`, n_tokens >= 32) now use the explicit
> RN mul/add helpers in the same order as the scalar kernels and the 16-byte pre path leaves the BF16 side-copy
> cases (`x16`/`w16` in, `dst16` out) to the scalar kernel, restoring exactness of the DSV4_HC_PRE/_POST ops and
> the `DSV4_HC_POST -> RMS_NORM -> MUL` fuse against the unfused chain at prefill width; `scripts/gate-hc-fusions.sh`
> gains prefill-width KLD arms; submission archived at `archive/work/pr-717-hc-vec-rounding-r732/RESOLUTION.md`.

> **ARCHIVED (2027-01-01, r731): PR #716 `moe-cpu-pool-v71-pregate-r722` landed in blocks `0001` + `0012` + `0016` + `0018` + `0019`** --
> contributor PR #716 (`@zhq445078388` `register`) merged into `main` and folded: the opt-in `MOE_CPU_MISS_POOL=auto`
> policy gains a lazy `PREGATE_DORMANT` startup (no startup micro-bench, no worker wake until sustained decode-band
> cold traffic passes the L2/L3 bounded-influence winsorized Page CUSUM gates), OS idle-core thread budgeting,
> low-priority immutable worker-pool dynamic limits, dual-GPU lockstep cohort coordination, exact `n_tok`/prefill
> isolation, and the full DMA-only dirty-clear guard + `fast_skip` oracle; default `MOE_CPU_MISS_POOL=0` unchanged
> (inert, no pool init); new test `test-moe-cpu-pool-oracle` (301 checks, 11 `--falsify*`); gate 87 updated
> (auto pregate dormant + legacy `MOE_CPU_PREGATE_DISABLE=1` + low-threshold pregate admission arms); submission
> archived at `archive/work/pr-716-moe-cpu-pool-pregate-r731/RESOLUTION.md`.

> **ARCHIVED (2027-01-01, r730): PR #715 `q4k-strips-r722` landed in blocks `0012` + `0014` + `0016` + `0018` + `0019`** --
> contributor PR #715 (`@briansp2020` `register`; layout credit `@kazuho` MIT) merged into `main` (`c93ba3a5`) and
> folded: opt-in `GGML_CUDA_Q4K_STRIPS=1` (default OFF, RDNA3_0 single GPU, K>=4096, >=16M weights) repacks
> uniform-scale dense Q4_K matrices into 16-row strips (`sudot4` 1..8, INT8-WMMA 9..127, exact tile >=128),
> inert on other arches; new in-memory `GGML_TYPE_Q4_K_STRIPS`; gate 99 `scripts/gate-q4k-strips.sh`; numeric
> row `r730-q4k-strips` (`opt-in`); submission archived at `archive/work/pr-715-q4k-strips-r729/RESOLUTION.md`.

> **ARCHIVED (2027-01-01, r729): PR #713 `fix-server-utf8-token-obs-r722` landed in blocks `0018` + `0019`** --
> contributor PR #713 (`@zhq445078388` `register`) merged into `main` (`251b9442`) and folded by last-touch:
> `0019` (`tools/server/server-context.cpp`, `tools/server/server-task.cpp`) keeps every raw per-token
> observation with O(1)/O(log N) cumulative byte cursors, makes the streaming flush UTF-8-safe across
> partial-stop/termination boundaries, searches complete stop words on the valid UTF-8 prefix while an
> incomplete tail is pending, preserves `STOP_TYPE_WORD` against context/indent/EOG overwrites, trims
> non-stream stop-word observations to the exact kept complete tokens, and emits an OpenAI chat empty-content
> delta when a chunk carries logprobs without a text delta; `0018` (`tests/CMakeLists.txt` +
> `tests/test-server-utf8-token-obs.cpp`) adds the Release-active 211-check state-machine contract (seven
> `--legacy*` RC=1), required offline ctest (eleven delivery tests).  No new env/option/`#define`/block/TODO/
> numeric row; no logit/content change.  Live r728-vs-r729 server arms confirm the observation deficit is
> fixed (Chinese 128 tokens 126 vs 128 probs; mixed-script 85 vs 77 -> 85/85) with byte-identical content;
> whole-set builds/unit/falsify pass on gfx1201/gfx1100/gfx1151, full release ladder PASS; submission archived
> at `archive/work/pr-713-server-utf8-token-obs-r729/RESOLUTION.md`; record `WORKLOG.md` 270101.017,
> `INVARIANTS.md` r729, `patches/README.md` 270101.017,
> `benchmarks/2027-01-01-pr713-server-utf8-token-obs.md`.

> **ARCHIVED (2027-01-01, r728): PR #712 `moe-cpu-pool-rdna4-parity-r722` landed in blocks `0001` + `0016`** --
> contributor PR #712 (`@zhq445078388` `register`) merged into `main` (`e1de1527`) and folded by last-touch:
> `0001` (`ggml/src/ggml-cuda/moe-cpu-pool-{plan,kernels}.h`, `moe-cpu-pool.{h,cu}`,
> `tests/test-moe-cpu-pool.cpp`, new `moe-cpu-pool-q4k-rdna4.h` + `moe-cpu-pool-iq-rdna4.h`) adds RDNA4
> (concrete `gfx1200`/`gfx1201`) exact parity for the opt-in pool's `Q4_K` (VDR4), `IQ3_S` and `IQ2_S`
> (VDR2) CPU kernels, multi-wave fail-closed GPU GLU handoff (doorbell 65152 B, out_buf 9984 floats),
> route-scoped legacy 8192-float capacity isolation for non-`RDNA4_V1` routes and the concrete
> `gcnArchName` guard rejecting `gfx12-generic`; `0016` (`moe-expert-cache.cu`) passes the per-device
> route flag to the planner.  **Still opt-in, default `MOE_CPU_MISS_POOL=0`** (maintainer decision
> 2027-01-01; Q6_K/Q8_0 and gfx1100/gfx1151 parity gaps remain for follow-up PRs; `gfx1200` allowlisted,
> not validated on silicon here).  No new env/option/`#define`/block/TODO/numeric row; live parity verified
> on RDNA4 for Q4_K (Qwen4 Q4_K_M), IQ3_S (Qwen4 IQ3_S, 1 and 2-device tensor) and IQ3_S/IQ2_S
> (Flash-Next IQ3_S); gate 87 PASS on gfx1201, unit suite + six `--falsify*` RC=1 and whole-set builds on
> gfx1201/gfx1100/gfx1151; submission archived at
> `archive/work/pr-712-moe-cpu-pool-rdna4-parity-r728/RESOLUTION.md`; record `WORKLOG.md` 270101.015,
> `INVARIANTS.md` r728, `patches/README.md` 270101.015,
> `benchmarks/2027-01-01-pr712-moe-cpu-pool-rdna4-parity.md`.

> **ARCHIVED (2027-01-01, r727): PR #711 `fix-moe-cpu-ids-init-order-r722` landed in blocks `0016` + `0018`** --
> contributor PR #711 (`@zhq445078388` `register`) merged into `main` (`b8cfe90b`) and folded by last-touch:
> `0016` (`ggml/src/ggml-cuda/moe-expert-cache.cu`) makes the cold `alloc_all_locked()` `cpu_ids_dev` init
> fail-soft and cross-stream ordered (host buffer pre-allocated before `cudaMalloc`, RAII rollback on any
> failure/exception, one default-stream sync per device before the `noexcept` publish commit; default
> `MOE_CPU_MISS_POOL=0` path unchanged); `0018` (`tests/CMakeLists.txt` + `tests/test-moe-cpu-ids-init.cpp`)
> adds the Release-active 64-check mock state-machine contract with three `--legacy*` counterexamples (all
> RC=1), added to the required offline ctest list (ten delivery tests).  No new env/option/`#define`/block;
> `validate-set.sh` PASS (strict 21/21, tree `0f963bf8ac692213fb4e761732601ce89c8f44d7`, derived tip
> `fdfde7b`), whole-set builds gfx1201/gfx1100/gfx1151, canonical prefill-logits **0.000000 / 100.000 %**,
> gate 87 PASS on gfx1201 and gfx1100, MTP four-axis, `llama-batched-bench`, coherence and release ladder PASS;
> submission archived at `archive/work/pr-711-moe-cpu-ids-init-r727/RESOLUTION.md`; record `WORKLOG.md`
> 270101.013, `INVARIANTS.md` r727, `patches/README.md` 270101.013,
> `benchmarks/2027-01-01-pr711-moe-cpu-ids-init.md`.

> **ARCHIVED (2027-01-01, r726): issue #714 host-allocation mlock fallback landed in block `0001`** --
> contributor report `@zbldr` (issue #714, `register`) was reproduced on r725 under a finite `RLIMIT_MEMLOCK`
> (29 `could not mlock` warnings: `cuda-host` 24.58 MiB + host-pool tables under `ulimit -l 8192`).  The unified
> allocator (`ggml/src/ggml-host-alloc.{cpp,h}`, block `0001`) now preflights a finite `RLIMIT_MEMLOCK` for
> non-growable DEVICE/DEVICE_RO allocations and selects the driver pinned pool up front, retries a failed fixed
> mapping lock through the driver pool, and makes the deferred-pin path decline instead of serving an unlocked
> device range (LOCKED/growable keep best-effort).  New gate 98 `scripts/gate-host-alloc-mlock.sh` PASS on
> gfx1201/gfx1100/gfx1151; canonical prefill-logits **0.000000 / 100.000 %**; release
> `v20-2836c22f3-r726` (tree `8ac8d684755bd1f192c350e31b86b8ed9e7dd20c`, derived tip `d4d3a0e23`).  Campaign
> record archived at
> [`archive/work/issue-714/`](../archive/work/issue-714/README.md); release actions in `WORKLOG.md`
> 270101.010-270101.011.

> **ARCHIVED (2027-01-01, r725): upstream re-base campaign `upstream-rebase-261231` released** -- the delivery
> moved from `v20-96585a55b-r722` (base `96585a55b`) to the 2027-01-01 upstream snapshot `2836c22f3` (139 commits,
> 87 shared files, 8 hops, 139/139 carried) as release `v20-2836c22f3-r725` (tree
> `4c27995eb666de006e3956bfe732075322ccb84c`, derived tip `2331f310a`, 20 official + `0300` = 21 default, 0
> optional); two re-base union defects (graph-arena `sched_owner`, `MUL_MAT_ID` AMD MMVF dispatch) were found by
> the release ladder and fixed before tagging.  Tracked by issue #710 (closed); `TODO` #513 holds three
> Q2-deferred upstream capabilities.  Campaign record archived at
> [`archive/work/upstream-rebase-261231/`](../archive/work/upstream-rebase-261231/); release actions in
> `WORKLOG.md` 270101.006-270101.009.

> **ARCHIVED (2026-12-31, r722): PR #709 `low-memory-r720` landed in blocks `0014` + `0019`** --
> contributor PR #709 (`@briansp2020` `register`) merged into `main` (`db64fab3`) and folded by last-touch with
> explicit QSA owners: `0014` (`common-context.cuh`, `fattn-qsa.{cu,cuh}`, `fattn-qsa3.cu`) adds the QSA3
> scratch-failure fallback to the VEC kernel with a 1024-launch retry and the context fields; `0019`
> (`ggml-cuda.cu`) adds graph-instantiation OOM retry (drop other captured graphs + legacy cached blocks not used
> by the current capture) and the legacy pool's cross-context cached-block release (`GGML_CUDA_GRAPH_MEM_GEN=0`
> or capture disables; VMM unchanged).  No new switch/env/option/`#define`; `validate-set.sh` PASS (strict 21/21,
> tree `dde18b77f21fffd1aec52ec9963cb477419cd3c7`, derived tip `42ffd8504`), whole-set builds on
> gfx1201/gfx1100/gfx1151, canonical prefill-logits **0.000000 / 100.000 %**, `FLASH_ATTN_QSA` 59/59 all three,
> `test-thread-safety`, `gate-graph-replay-width`, `gate-spec-purity`, `gate-host-pool` 64/64, MTP four-axis,
> `llama-batched-bench`, coherence PASS; low-memory fallback reproduced on gfx1201 VMM and legacy builds with the
> residual runtime/`try_fuse` OOM and `HSA_NO_SCRATCH_RECLAIM=1` caveat recorded; release `v20-96585a55b-r722`
> prepared; submission archived at `archive/work/pr-709-low-memory-r722/RESOLUTION.md`; record `WORKLOG.md`
> 261231.034, `INVARIANTS.md` r722, `patches/README.md` 261231.034,
> `benchmarks/2026-12-31-pr709-low-memory-fallback.md`.

> **ARCHIVED (2026-12-31, r720): PR #707 `ckpt-short-tail-r713` landed in block `0019`** --
> contributor PR #707 (`@briansp2020` `register`) merged into `main` (`1e6f8fdb`) and folded by last-touch:
> `tools/server/server-context.cpp` (`0019`, feature layer `0016`) adds the opt-in `LLAMA_SERVER_CKPT_SHORT_TAIL=K`
> (default unset/`0` = off; maintainer decision: opt-in because short-prompt chunking then equals
> `--ctx-checkpoints 0` and greedy text can move), skipping the `n - 4` checkpoint break when a prompt batch starts
> with at most K prompt tokens left (short prompt one pass, no fresh checkpoint; cached prefix + short tail
> checkpoints at the tail start; over-threshold prompt unchanged).  New gate **97** `scripts/gate-ckpt-short-tail.sh`
> PASS on gfx1201/gfx1100/gfx1151 (2.30x / 2.15x / 1.92x short-prompt speedup, default == `=0`, `=64` short text ==
> `--ctx-checkpoints 0`, over-threshold text/checkpoint unchanged); `gate-ckpt-reuse.sh`, server gates, MTP
> four-axis, `llama-batched-bench`, canonical prefill-logits and coherence all PASS; numeric row
> `r720-ckpt-short-tail` (`opt-in`, server probe 0.000503 / 100.000 % over 12 short prompts).  Release
> `v20-96585a55b-r720` prepared (tree `ee521a90307f4ad5ff54811cfc36ea1d8a8a613f`, derived tip `31760a518`);
> submission archived at `archive/work/pr-707-ckpt-short-tail-r720/RESOLUTION.md`; record `WORKLOG.md` 261231.030,
> `INVARIANTS.md` r720, `patches/README.md` 261231.030, `benchmarks/2026-12-31-pr707-ckpt-short-tail.md`.

> **ARCHIVED (2026-12-31, r719): PR #706 `qk-rotate-verify-r713` landed in blocks `0007` + `0019`** --
> contributor PR #706 (`@briansp2020` `register`) merged into `main` (`a2d4c02a`) and folded by last-touch:
> `ggml-cuda.cu` (`0019`, feature layer `0016`) accepts a strided `VIEW` Q at the projection (<= 8 tokens) and
> defers the quantized-KV Hadamard rotation at 2..8 tokens under `GGML_CUDA_QK_ROTATE_VERIFY` (default ON, `=0`
> restores pre-change), with a `QK_ROTATE_VERIFY ARM` census under `GGML_CUDA_QK_PAIR_CENSUS`; `concat.cu` (`0007`)
> bounds the tiled transposed CONCAT fast path at `src1->ne[2] <= 65535` (grid z).  Exact: -0.000000 / 100.000 %
> KLD at Qwen4 q8_0 ub8, text identical (MTP `266 chars sha=9d1f19ec133e`), CONCAT 254/254 on all three arches,
> rocprofv3 launch counts 210 pair/210 fwht -> 0/420 + 420 singles.  Release `v20-96585a55b-r719` prepared (tree
> `79fac28074a50735c6ddce158910d418eb685602`, derived tip `d962316b2`); submission archived at
> `archive/work/pr-706-qk-rotate-verify-r719/RESOLUTION.md`; record `WORKLOG.md` 261231.028, `INVARIANTS.md` r719,
> `patches/README.md` 261231.028, `benchmarks/2026-12-31-pr706-qk-rotate-verify.md`.

> **ARCHIVED (2026-12-31, r718): PR #708 `fix-moe-cache-event-lifetime-r715` landed in blocks `0014` + `0016` + `0018` + `0019`** --
> contributor PR #708 (`@zhq445078388` `register`, Windows 2x R9700 report) retires every long-lived cross-context
> MoE expert-cache event at stream destruction (`moe_stream_event` / `moe_cache_stream_destroyed`), moves the staging
> order event to per-context lifetime, adds the `dr_map`/`dr_lag`, gather, bounce, span, pool-slot, cold-fence
> (per-stream double-buffered), sink-ring and split-cold coverage plus `slot_need_cold_drain` and orphan-handle
> cleanup; folded hooks into `0016` (deferred from the submission's `0012` target so the new `moe_cache_stage_table`
> signature and `0014` fields share one rung; closure stays 17) and added the CPU-only `test-moe-event-lifetime` mock
> contract (`0018`) with the missing `#include <cstdint>` Linux build fix; no new env/option/`#define`/block.
> Linux: the contributor's Windows `0xC0000005` crash was not reproduced (ROCm 10.2 accepts a live event after
> `hipStreamDestroy`; unpatched r717 3-round Qwen4-35B-A3B `-sm tensor` turnover rc0 3/3 identical text; patched
> build one text on the same turnover and a two-context isolation probe), but the cross-context lifetime/ordering
> defect is platform-independent; `validate-set.sh` PASS, whole-set builds gfx1201/gfx1100/gfx1151,
> `check-shlib-symbols.sh` 16/16 all three, `check-offline-tests.sh` PASS, `gate-prefill-logits.sh` 0.000000 /
> 100.000 %, `gate-host-pool.sh` 64/64, `gate-moe-promise.sh`, `gate-host-expert-text.sh` 3/3,
> `gate-moe-residency-repro.sh --quick`, `gate-two-lane-prefill.sh` 15/15, `gate-fusion-alias-copy.sh`,
> `gate-moe-cache-cli.sh --no-prefix`, MTP four-axis and `llama-batched-bench` PASS; release
> `v20-96585a55b-r718` prepared (tree `dcd9d45e22993e887e604f96fd47d02781231639`, derived tip `03bdaed44`);
> submission archived at `archive/work/pr-708-moe-event-lifetime-r718/`; record `WORKLOG.md` 261231.026,
> `INVARIANTS.md` r718, `patches/README.md` 261231.026, `benchmarks/2026-12-31-pr708-moe-event-lifetime.md`.

> **ARCHIVED (2026-12-31, r717): PR #705 `bitmap-lists-384k-r713` landed in blocks `0004` + `0016`** --
> contributor PR #705 (`@briansp2020` `register`) merged into `main` (`6064de65`) and folded by last-touch:
> sparse top-k attention union lists use the shared-memory bitmap up to 393216 cells under `GGML_USE_HIP` (was
> 262144; CUDA/MUSA keep 262144), 10 bytes/64 cells + ~1 KiB static = ~61 KiB of AMD's 64 KiB LDS, same dense/1A
> accumulation order so exact; comment in `fattn.cu` updated.  Extended `fah384k` harness 42/42 output hashes
> identical pre/post on gfx1201/gfx1100/gfx1151 incl. the changed 262145..393216 path and 393217 byte-plane
> control; no new env/option/define/block; release `v20-96585a55b-r717` prepared (tree
> `377425b94bc1b0439ee4fec8ce639cdfe58dba0c`, derived tip `9899f94a9`); submission archived at
> `archive/work/pr-705-sparse-list-bitmap-384k-r717/RESOLUTION.md`; record `WORKLOG.md` 261231.024, `INVARIANTS.md`
> r717, `patches/README.md` 261231.024, `benchmarks/2026-12-31-pr705-sparse-list-bitmap-384k.md`.

> **ARCHIVED (2026-12-31, r715): `host-memory-unification/` landed and moved to [`../archive/work/host-memory-unification/`](../archive/work/host-memory-unification/README.md)** --
> the campaign implemented the unified host-allocation scope `ggml/src/ggml-host-alloc.{h,cpp}`
> (PAGEABLE/LOCKED/DEVICE/DEVICE_RO, `GGML_HOST_ALLOC_DRIVER=1` diagnostic, real lock-range helper), migrated
> every census-M site (loader staging/ring, `ROCm_Host`, KV stage + growable pool mirror, host-expert pool
> with deferred pin, GTT store, all CUDA staging/bounce/rings, MoE cache rings, allreduce/control pages,
> lazy-reader arena LOCKED, `emb_scratch` DEVICE), added the U7 D2H destination-shape policy and the
> `set_tensor_async_snapshots` scheduler contract, resolved the file-backed `moe_cache_pins` finding as a real
> mlock/VirtualLock pin, and wired `scripts/check-host-alloc.py` into `validate-set.sh`.  Rebased onto r714 and
> folded by last-touch into existing blocks `0001`/`0002`/`0012`/`0013`/`0014`/`0016`/`0019` (no block
> added/renumbered, `0300` unchanged, retired `LLAMA_LOAD_ANON_MLOCK`, new diagnostic `GGML_HOST_ALLOC_DRIVER`,
> no numeric register row); release `v20-96585a55b-r715` prepared (tree
> `b6599f4b591c2d27c4bbe70d8f13845c1e24967c`, derived tip `3119cddc6`); validated on the multi-GPU box plus
> gfx1100/gfx1151 builds/coherence and `gate-uma-experts --quick --no-ram` on gfx1151; U1 all load modes one
> text + mode parity (host-limited absolute rate on PCIe5 x8 lanes, r714 baseline identical); Windows validation
> and the optional gfx1151 `--kld` arm remain owed; record `WORKLOG.md` 261231.020, `INVARIANTS.md` r715,
> `patches/README.md` 261231.020.

> **ARCHIVED (2026-12-31, r713): PR #702 `dec8-gfx11-r711` landed in block `0016`** --
> contributor PR #702 (`@briansp2020` `register`) was merged into `main` (`d47ef24d`) and folded by last-touch
> into block `0016`: the RDNA3_0 head-128 GQA-16 q8_0 decode/verify `p3_attn` kernel handles 8 tokens per block
> for 5..48 tokens on gfx1100/gfx1101 (gfx1102/1103 stay 4), skips fully masked tiles up to 12K cells, and uses
> `p3_combine` (same part order as `flash_attn_combine_results`) for the sparse stored rows; bit-identical
> (0.000000 / 100.000 % KLD points, op perf Q=8 -15.5 %, Q=32 -11.8 %, real prompts/tg flat), with wide-band
> Q=5..8 op-matrix cases added.  Release `v20-96585a55b-r713` prepared (tree
> `9a1316a342a01b194d143c42a09b082df5e00893`, derived tip `8441ddc85`); submission archived at
> `archive/work/pr-702-decode-8tok-r713/RESOLUTION.md`; record `WORKLOG.md` 261231.016, `INVARIANTS.md` r713,
> `patches/README.md` 261231.016, `benchmarks/2026-12-31-pr702-decode-8tok.md`.

> **ARCHIVED (2026-12-31, r712): PR #700 `verify-folds-wide-r707` landed in blocks `0007` + `0014` + `0016`** --
> contributor PR #700 (`@briansp2020` `register`) was merged into `main` (`c134a0f7`) and folded by last-touch
> (`mmvq.cuh`/`topk-moe.cu` deferred to `0014` for closure): the RDNA4 verify-width folds that stopped at 4 tokens
> (Q8_0 row concat + GDN epilogue/elision, NemoChonk GDN tail, router + top-k) now take 5..8 tokens behind
> `GGML_CUDA_VERIFY_FOLDS_WIDE` (default on RDNA4, `=0` restores 4; RDNA3 keeps 2..4), with a per-token-width
> `GGML_CUDA_GDN_EPI_LOG` census and extended gates 74/76.  Release `v20-96585a55b-r712` prepared (tree
> `15e297af2471ac981360b1306ee44ad9f9d57480`, derived tip `c6e07529b`); submission archived at
> `archive/work/pr-700-verify-folds-wide-r711/RESOLUTION.md`; record `WORKLOG.md` 261231.014, `INVARIANTS.md` r712,
> `patches/README.md` 261231.014, `benchmarks/2026-12-31-pr700-verify-folds-wide.md`.

> **ARCHIVED (2026-12-31, r709): PR #699 `kv-seq-index-r707` landed in blocks `0012` + `0014`** --
> contributor PR #699 (`@briansp2020` `register`) was merged into `main` (`067f350b`) and folded by last-touch:
> `seq_rm_scan()` walks the per-sequence position index under the parked-region bound and the first mask row of
> a sequence comes from the cell bitmap plus near-batch cells (`LLAMA_KV_MASK_BITS=0` restores the old loop;
> removal has no switch), with `tests/test-kv-cache.cpp` coverage added for `seq_bits` and bounded `seq_rm`.
> Release `v20-96585a55b-r709` prepared (tree `6d3e07980646863e8a42be5a175772c59ba995ed`, derived tip
> `505e56edf`); submission archived at `archive/work/pr-699-kv-seq-index-r708/RESOLUTION.md`; record
> `WORKLOG.md` 261231.004, `INVARIANTS.md` r709, `patches/README.md` 261231.004.

> **ARCHIVED (2026-12-31, r707): `rdna3-residuals/` closed and moved to [`../archive/work/rdna3-residuals/RESOLUTION.md`](../archive/work/rdna3-residuals/RESOLUTION.md)** --
> the residual-cleanup campaign seeded 2026-12-30 after the `rdna4-to-rdna3` promotion closed all items: R1
> gfx1151 dense-Q4_K/Q6_K hipBLASLt route **shape predicate validated** (`K % 1024 == 512`, RDNA3_5 only;
> Glimmer halo pp2048/4096 +15.4/+14.4 %, Flash-Next +0.6/+1.1 %, Qwen4 neutral; KLD 0.000453/99.055 %
> PASS, text identical, width probe maxdiff 0, MUL_MAT 4132/4132; candidate patch not folded); R2 closed
> (R2a NemoChonk co-launch graph-order unreached both packs; R2b gfx1100 MTP draft Q8_0 T=1 `small_m=1`
> decline closed by a 2-line candidate with exact `SHEXP_CHECK` and identical text, no measurable timing win;
> R2c gfx1151 co-launch never arms on available configs; R2d cat2 reached Flash-Next halo and qkvz Q6_K now
> reached Flash-Next fingon, `mmid` mark unreached, F32-mix HC write+read fires vs MXFP4 BF16 decline; R2e
> closed/not justified); R3a/R3c deferred, R3b/R3d closed, R4a closed/R4b candidate, R5/R6/R7 closed, R8
> record done (`TODO` #507 left OPEN pending maintainer and has since closed at `WORKLOG.md` 261231.012).  No delivery block/option/env/TODO was taken; no
> `wip/` stub left.  Two candidates remain under `archive/work/rdna3-residuals/patches/` for the maintainer's
> fold decision (R1 `01c0e8f2…`, R2b `e7176406…`, plus R4b `d84f7742…`).  Records:
> `archive/work/rdna3-residuals/RESOLUTION.md`, `results/r1-kquant-cublas-gfx1151-shape.md`,
> `results/r2-moe-reach-residuals.md`; `WORKLOG.md` 261231.001.

> **ARCHIVED (2026-12-30, r707): PR #697 `kv-window-credits-r705` landed in blocks `0016` + `0019`** --
> contributor PR #697 (`@briansp2020` `register`) was merged into `main` (`6fc91cb8`) for the formal merged-PR
> acknowledgement, then folded into existing blocks `0016` + `0019` by last-touch: a windowed-KV device->host
> flip keeps its released VRAM as a VMM physical allocation handle (`cuMemCreate`/`cuMemRelease`) instead of a
> plain `cudaMalloc` block, `vmm_map` spends credits oldest-first before a device create, `grow_cells` spills every
> tensor first then maps, and `ggml_cuda_vmm_region_reclaim_credits()` lets the VMM workspace pool reclaim credits
> when its own `cuMemCreate` fails (retry once) so the retained footprint cannot starve a pool growth.  Added
> `LLAMA_KV_REGION_DEBUG` credit lines, selftest take/spend checks and `gate-kv-residency.sh --window-only`
> non-vacuity assertions (`wspill` 16 credits taken/freed, `wres` none; restore at 64 MiB free logs `reclaimed
> 8 MiB for a 6 MiB request` and reads `605ada875848`/`6cdf9720a759` on gfx1201/gfx1100).  No block
> added/renumbered, no new env/option/define/TODO; release `v20-96585a55b-r707` prepared (tree
> `1174918da9fd52e1664c9b64548d4e37985e3d44`, derived tip `41c967993`); submission moved whole to
> `archive/work/kv-window-credits-r705/RESOLUTION.md`; record `WORKLOG.md` 261230.022, `INVARIANTS.md` r707,
> `patches/README.md` 261230.022, `benchmarks/2026-12-30-pr697-kv-window-credits.md`.
>
> **ARCHIVED (2026-12-30, r705): PR #696 `defer-alloc-sync-r701` landed in block `0019` (opt-in, default OFF)** --
> contributor PR #696 (`@briansp2020` `register`) was merged into `main` (`b4e71d35`) for the formal merged-PR
> acknowledgement, then folded into existing block `0019` by last-touch: `ggml_backend_sched_alloc_splits()`
> skips the full multi-device sync on a non-growing re-point under opt-in `GGML_SCHED_DEFER_ALLOC_SYNC=1`
> (`-sm layer`, >1 async device, non-Meta; default OFF), and the two blocking `ggml_backend_sched_copy_input()`
> fallbacks synchronize their whole destination backend only while the skip is active; a one-time `-lv 4`
> census names the async device count.  2x R9700 gfx1201 prefill +21..+32 % (Flash-Next +24 %, dense 27B +32 %,
> Qwen4 host experts +21 %) with bit-identical greedy text; 3x R9700 Flash-Next decode -17..-20 %
> (tg128 48.27 -> 38.43/40.07) recorded as `TODO` #512.  Release `v20-96585a55b-r705` prepared (tree
> `27d7f748d03a372ec548be28810d4a78ae0e2851`, derived tip `c02a23451`); submission moved whole to
> `archive/work/pr-696-defer-alloc-sync-r701/RESOLUTION.md`; record `WORKLOG.md` 261230.018,
> `INVARIANTS.md` r705, `ENVIRONMENT.md`/`DIAGNOSTIC.md` §84, `patches/README.md` 261230.018,
> `benchmarks/2026-12-30-pr696-defer-alloc-sync.md`.
>
> **ARCHIVED (2026-12-30, r704): PR #695 `attn-24w-gfx11-r700` landed in block `0016`** --
> contributor PR #695 (`@briansp2020` `register`) was merged into `main` for the formal merged-PR
> acknowledgement, then folded into existing block `0016` by last-touch: `ggml/src/ggml-cuda/fattn-prefill-rdna3.cu`
> prefill uses 24-wave blocks staging three 32-key K/V tiles between two barriers (one block per WGP on a 48-WGP
> round, rest blocks of 8/12/16/24 active waves; one tile dequantized per 24 tokens instead of 8), with
> fully-visible mask skip, ahead-loaded scales/cell positions and a rearranged softmax; decode/verify/short-read
> and switches unchanged.  Bit-identical to the prior p3_attn kernel (two-tree KLD 0.000000 / 100.000 % at ub
> 192/256/320/448/1024 prefill and ub 8/16/48 decode, plus iq4_nl opt-in prefill; the four recorded family-switch
> points reproduce exactly), `llama-bench` gfx1100 +0.6..+5.4 % at depth (2048@82K +4.8 %); added op-matrix
> prefill dispatch-width cases 192/320/448/576 (+16 cases; FLASH_ATTN_EXT 8157/8157 gfx1100, 8221/8221 gfx1201);
> gate 84 PASS gfx1100 and inert gfx1201/gfx1151; no new env/option/define/block.  Release `v20-96585a55b-r704`
> prepared (tree `6c5d50b81d8c510cc4e7e08ca73dddf87fcf6c94`, derived tip `51967c036`); submission moved whole to
> `archive/work/pr-695-attn-24w-gfx11-r700/RESOLUTION.md`; record `WORKLOG.md` 261230.016, `INVARIANTS.md` r704,
> `GREEDY-PURITY.md` §155, `patches/README.md` 261230.016, `benchmarks/2026-12-30-pr695-attn-24w-gfx11.md`.
>
> **ARCHIVED (2026-12-30, r702): `rdna4-to-rdna3/` promoted and moved to [`../archive/work/rdna4-to-rdna3/`](../archive/work/rdna4-to-rdna3/RESOLUTION.md)** -- the completed RDNA4-to-RDNA3 port campaign folded by last-touch into existing blocks `0000` + `0003` + `0007` + `0012` + `0014` + `0016` (no block added/renumbered/retired, `0300` untouched, no CLI option/define/TODO, one new kill-switch env var `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB`): I2 Qwen4/Flash-Next QSA/indexer parity (RDNA3/RDNA3.5 always-QSA default, auto fused-indexer threshold 0 on RDNA3_0, relu_sum matcher/root fix RDNA3_5-only, NemoChonk q8 dense decode/verify indexer on RDNA3/RDNA3.5), I6 MoE plumbing (routed-compact MMQ RDNA3_0 + IQ bands, `mm_ids_helper_512_10` RDNA3_0, BF16-router 512-expert topk-moe verify fold RDNA3), I7 RDNA3_5 verify-width row-block rule (`ncols_dst 5..8` except Q8_0; width probe PASS maxdiff 0, npl=8 Glimmer +35 % / NemoChonk GSQ +4 %), and I9 closed with no new code; I5 C and all refuted instruments stay archived, not promoted. Release `v20-96585a55b-r702` prepared (tree `115d4012fcba75285ce564fff159e22376ce2bbf`, derived tip `4606b46ef`, 20 official + `0300` = 21 default blocks, 0 optional); campaign moved whole with snapshots/results (no stub); residual cleanup stays in `wip/rdna3-residuals/`. Records: `WORKLOG.md` 261230.012, `patches/README.md` 261230.012, `INVARIANTS.md` r702, `GREEDY-PURITY.md` §153, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §83, `scripts/numeric-defaults.tsv` rows `r702-*`, `archive/work/rdna4-to-rdna3/RESOLUTION.md`.
>
> **ARCHIVED (2026-12-30, r701): `fa-longkv-prefill/` promoted and moved to [`../archive/work/fa-longkv-prefill/`](../archive/work/fa-longkv-prefill/README.md)** -- the completed FA long-KV prefill + Gemma4 decode campaign folded by last-touch into existing blocks `0003` + `0004` + `0006` + `0007` + `0012` + `0014` + `0016` (no block added/renumbered/retired, `0300` untouched, no CLI option/define/TODO, one new kill-switch env var `GGML_CUDA_Q4_0_VDR4`): WP1.1 exact RDNA4 head>256 native q8_0 prefill read (`ggml_cuda_fa_prefill_stages`, shared by `launch_fattn` and `stage_eligible`), WP2 head-512/GQA-8 dedicated prefill kernel `pp_attn_q512` behind `GGML_CUDA_PP_ATTN` (approved prefill family-switch exception 0.007057 / 98.110 % vs control 0.012379 / 97.198 %, base PPL 2.1436), WP4/WP5/WP6 exact decode (flattened MoE lean schedule, single-warp weighted down fold, dead `mul_mat_scale_id` skip, GLU->Q8_1 for MoE and dense shared-FFN down), WP0 Gemma4 op cases, and dense RDNA4 Q4_0 VDR-4 at calibrated P1 (`--ctx 4096 --chunks 1 --ub 4 --kv q8_0`: base/control PPL 1.5824, true control 0.000000 / 100.000 %, candidate **0.001863 / 98.730 %** PASS; archived ub4 point 0.003554 / 97.801 % documented FAIL). Release `v20-96585a55b-r701` prepared (tree `7ed5b6cbe27d723fe8076ea728c25735cc11c617`, derived tip `4331694f2`); campaign moved whole with snapshots/results (no stub). Records: `WORKLOG.md` 261230.011, `patches/README.md` 261230.011, `INVARIANTS.md` r701, `GREEDY-PURITY.md` §151/§152, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §7.4/§8, `scripts/numeric-defaults.tsv` rows `r701-fa-prefill-native-q8`/`r701-fa-pp-attn-head512`/`r701-wp5-wp6-decode-exact`/`r701-q4-0-vdr4-rdna4`.
>
> **ARCHIVED (2026-12-30, r700): PR #688 `q8-arena-copy-r692` landed in block `0014`** --
> contributor PR #688 (`@briansp2020` `register`) was merged into `main` for the formal merged-PR
> acknowledgement, then folded into existing block `0014` by last-touch: `q8_1_cache_get()` brackets its Q8_1
> arena grow-and-copy `cudaMemcpy` with `cudaDeviceSynchronize()` before (writers into the old arena on
> non-blocking streams) and after (a device-to-device copy may return before completion on HIP), so a grown
> arena no longer serves corrupted activations for that pass; `GGML_CUDA_Q8_1_ARENA_MIB` (default 32;
> `DIAGNOSTIC.md`/`ENVIRONMENT.md` §82) is a diagnostic minimum and gate 82 gained the arena-grow width-probe
> arm (pre-fix 1 MiB `width_purity=FAIL`, fixed PASS with default-identical hashes).  Release
> `v20-96585a55b-r700` prepared (tree `f2f159bce894043d547a86c224d77160bc9eef59`, derived tip `d3d092784`);
> no block added/renumbered, no CLI option/define/TODO, no stub.  Submission archived at
> `archive/work/pr-688-q8-arena-copy-r692/RESOLUTION.md`; record `WORKLOG.md` 261230.008, `INVARIANTS.md` r700,
> `patches/README.md` 261230.008, `benchmarks/2026-12-30-pr688-q8-arena-copy.md`.

> **ARCHIVED (2026-12-30, r699): PR #692 `park-views-r695` landed in blocks `0016` + `0019`** --
> contributor PR #692 (`@briansp2020` `register`) was merged into `main` for the formal merged-PR
> acknowledgement, then folded into existing blocks: `ggml_backend_meta_buffer_init_tensor()` no longer rotates
> the `stc_compute_index` pair for scratch views (`g_meta_scratch_views`), so a KV park/compaction move does not
> drop a live graph's container and a reused graph whose split uid is renewed no longer aborts at
> `GGML_ASSERT(bcj.nodes[i])` under `-sm tensor` with host experts; `tests/test-backend-meta-plan.cpp` gains the
> deterministic CPU-only `scratch-view-keeps-graph-views` case (pre-fix asserts line 4806, fixed 33/33).  Release
> `v20-96585a55b-r699` prepared (tree `cdcbf074a23b512195f097a2cd8611a6aee6c538`, derived tip `23e5d2065`); no
> block added/renumbered, no new env/option/define, no stub.  Submission archived at
> `archive/work/pr-692-park-views-r695/RESOLUTION.md`; record `WORKLOG.md` 261230.006, `INVARIANTS.md` r699,
> `patches/README.md` 261230.006, `benchmarks/2026-12-30-pr692-park-views-meta.md`.

> **ARCHIVED (2026-12-30, r698): PR #689 two-fixes landed in blocks `0006` + `0016` + `0019`** --
> contributor PR #689 (`@briansp2020` `register`) was merged into `main` for the formal merged-PR
> acknowledgement, then folded into existing blocks: the few-row WMMA Q8_1 cache key now carries the DS layout
> (Q4_K/Q5_K DS4 vs Q6_K/IQ4_NL D4; pre-fix Qwen4/Qwen3.8 mixed-layer short prompts read `3333...`), the
> 2-rank seqpar all_gather no longer grows the single-round scratch it never reads (`n > 2` only; no 3 x 64 MiB
> retired buffers), and `tests/test-moe-kq-i8-q50-q80.cpp` uses `std::exp`.  Release `v20-96585a55b-r698`
> prepared (tree `c30d3940cdb851deff81baa6ac8f6ba10e88c308`, derived tip `6bf43c317`); gate 85 and gate 12
> extended with the two regression arms; no block added/renumbered, no new env/option/define, no stub.
> Submission archived at `archive/work/pr-689-two-fixes-r690-r694/RESOLUTION.md`; record `WORKLOG.md`
> 261230.003, `INVARIANTS.md` r698, `GREEDY-PURITY.md` §150, `patches/README.md` 261230.003,
> `benchmarks/2026-12-30-pr689-few-row-cache-gather-scratch.md`.

> **ARCHIVED (2026-12-30, r697): `gemma4-26b-perf/` promoted as the exact Gemma4 26B-A4B QAT RDNA4 candidate and moved to [`../archive/work/gemma4-26b-perf/`](../archive/work/gemma4-26b-perf/README.md)** -- folded by last-touch into existing blocks `0004` + `0012` + `0014` (no block added/renumbered/retired, `0300` untouched, no new env/option/define/TODO): FA derived-mask per-CTA `tok_lo`/`tok_hi` preload + `int2 cell_pos` + per-query-tile skip with the shared preload/bounds after `Q_B` load (the `Q_in_reg=true` baseline head-512 row is kept; pre-fix Q-tile overlap read KLD 0.011733 / 97.198 %), dense Q4_0 `ncols_dst == 1` rpb=8 large-row launch, and MoE Q4_0 RDNA4 `rows_abreast` + exact VDR-2 lean decode for resident F32 no-fusion gate_up/`red_dst`-fold down. Release `v20-96585a55b-r697` prepared (tree `b8c71b8eebfc65c81845091591bf8d7c2a23c5a3`, derived tip `1dce914f4`, tag object `640df947e0648459d0d4d9ac53cd61d23e8b95b2`); all changes arithmetic-exact: calibrated in-domain Google prefill **0.000000 / 100.000 %** and decode-width ub8 **-0.000000 / 100.000 %**, Unsloth moved path both **-0.000000 / 100.000 %** (`--allow-base-mismatch`), canonical gate **0.000000 / 100.000 %**, Q4_0 `MUL_MAT` 131/131 and `MUL_MAT_ID` 146/146, FA derived 47/47 and hsk=512 73/73, width probe PASS maxdiff 0, greedy Google `f6d00647c9c7` == r695, coherence 4B `7e6229b260f6`, MTP four-axis `none == draft-mtp` all axes, batched-bench rc 0; fresh Google llama-bench beats r695 at every point (still behind Vulkan, deep head-512 long-KV gap structural in parked `archive/work/fa-longkv-prefill/`, left untouched); non-exact fast FA row / dense split-K `nwarps` rejected. Campaign moved whole (no stub, snapshots preserved). Records: `WORKLOG.md` 261230.001/.002, `patches/README.md` 261230.001, `INVARIANTS.md` r697, `GREEDY-PURITY.md` §149, `patches/README.md`, `scripts/numeric-defaults.tsv` row `r697-gemma4-exact`.

> **ARCHIVED (2026-12-29, r695): `q4kw-rdna4-general/` promoted as RDNA4 dense Q4_K/Q5_K/Q6_K layout-preserving prefill (default ON, `GGML_CUDA_Q4KW=0`) and moved to [`../archive/work/q4kw-rdna4-general/`](../archive/work/q4kw-rdna4-general/RESOLUTION.md)** -- Path B reads the original Q4_K/Q5_K/Q6_K blocks directly at `T > 32` (no repack/cache; fused SwiGLU/multi-projection; T<=32 stock decode bit-identical; narrow-width performance guard; Q8_0/IQ4_XS dropped and remaining types screened/closed), folded by last-touch into existing blocks `0006` + `0007` + `0012` + `0016` (no block added/renumbered/retired, `0300` untouched), credit `@ruuts` (MIT, `third_party/ruuts/` + `NOTICE`) extended. Release `v20-96585a55b-r695` prepared (tree `2baf972f658761236768066fd3b0f4f12f4fea1e`, derived tip `6a9d56576`); Q4KW family-switch KLD PASS UD-Q4_K_M 0.000288/99.218 % (control 0.000433/99.088 %), Q6_K 0.000127/99.479 %, decode ub4 0.000000/100.000 %, width probe PASS, weighted fixture 3/3 + census, op matrix 528/528, greedy near-tie flips recorded; llama-bench UD-M +8.1/+8.7/+8.0 %, Q6_K +5.9/+5.6/+5.5 %, Swift Q4_K_S +16.5/+16.3/+16.2 %, tg parity; MTP Protocol A all axes identical; no stub left.  Records: `archive/work/q4kw-rdna4-general/RESOLUTION.md`, `WORKLOG.md` 261229.034, `patches/README.md` 261229.034, `ENVIRONMENT.md`/`DIAGNOSTIC.md` §81, `INVARIANTS.md` r695, `GREEDY-PURITY.md` §147.

> **ARCHIVED (2026-12-29, r694): PR #687 short-prompt-first whole-ubatch admission landed in block `0019` (feature layer `0016`)** --
> contributor PR #687 (`@briansp2020` `register`, corrected head `4becefb8`) was adapted and folded into existing
> block `0019` by last-touch ownership (`tools/server/server-context.cpp`; feature layer `0016`) in
> `v20-96585a55b-r694` (tree `00593a14e7c250b55e5d43f3732f18f10d619186`, derived tip `c1bc3f069`): when a
> recurrent / hybrid model has more prompts waiting than the step has whole ubatches, whole ubatches go to the
> prompt with the fewest tokens left, with a 4-step wait promotion for a starved prompt; default-on
> `LLAMA_SERVER_PREFILL_SHORT_FIRST=0` kill switch, startup census `short_first = on|off`, gate 94
> `scripts/gate-prefill-short-first.sh`; no block added/renumbered, no CLI option/define, no stub.  Submission
> archived at `archive/work/pr-687-prompt-order-r692/RESOLUTION.md`; record `WORKLOG.md` 261229.025,
> `INVARIANTS.md` r694, `GREEDY-PURITY.md` §146, `patches/README.md` 261229.025, `DIAGNOSTIC.md`/`ENVIRONMENT.md`
> §80, `benchmarks/2026-12-29-pr687-prompt-order.md`.

> **ARCHIVED (2026-12-29, r693): `bimodal-slab/` promoted as `--bimodal on|off` (default off, single discrete GPU) and moved to [`../archive/work/bimodal-slab/`](../archive/work/bimodal-slab/RESOLUTION.md)** -- the 2026-11-15 assessment had already shipped S (arena sizing) at r292; this session promoted the opt-in complete-layer prefill arena (`--bimodal`, `LLAMA_ARG_BIMODAL`) into existing blocks `0012` + `0016` + `0019` (no block added/renumbered/retired, `0300` untouched): on a multi-batch prefill, evict partial tables, keep complete identity layers, pack complete layers above `seed_floor + 256 MiB` in ascending byte order, cap by explicit `MOE_EXPERT_CACHE_MIB`/`_TOTAL`, prefer staged prefill (respecting `GGML_SCHED_STAGE/PIPELINE/STAGE_SELECT=0`) while active, and rebuild the heat-seeded arena at the prefill drop; guard: MTP draft silently disables, splits/integrated/non-discrete WARN and disable. Release `v20-96585a55b-r693` prepared (tree `6d1dd00bac8e31e4749c21b87814b84873a41c24`, derived tip `2596623e1`); Qwen4-35B-A3B GSQ `-ub 8192` +6.7 % (4945 -> 5277 t/s, 8 layers pinned, 870 staged fills, 0 gathers), `-ub 4096` within box spread, `-ub 2048` flat, `-ub 512` -13 % (documented trade); prefill-logit off vs on -0.000001 / 100.000 %; no stub left.  Records: `archive/work/bimodal-slab/RESOLUTION.md`, `WORKLOG.md` 261229.023, `patches/README.md` 261229.023, `ENVIRONMENT.md`/`DIAGNOSTIC.md` §79, `INVARIANTS.md` r693.

> **ARCHIVED (2026-12-29, r691): `seqpar-gather-overlap/` folded into blocks `0016` + `0019` and moved to [`../archive/work/seqpar-gather-overlap/`](../archive/work/seqpar-gather-overlap/RESOLUTION.md)** -- comm-stream overlap was prototyped and refuted (~4 % cross-stream event handoff vs <1 % hideable shared-expert compute, plus a gather src/dst buffer-alias race); the exact 2-rank direct-write F32 gather and single-round gather scratch (3+ ranks) shipped instead (`GGML_SEQPAR_GATHER_DIRECT=0`, `GGML_SEQPAR_GATHER_FULL_SCRATCH=0`), bit-identical, +0.5-1.0 % Flash-Next prefill and +1.7-2.9 % Qwen4-35B-A3B 2-dev; direct write is gated to 2 ranks (3-rank trial regressed ~12 % and faulted SDMA).  Release `v20-96585a55b-r691` prepared (tree `1359f80812c4031c73dd35a1143ca085b7c787fe`, derived tip `e1581863d`); no block added/renumbered; no stub left.  Records: `archive/work/seqpar-gather-overlap/RESOLUTION.md`, `WORKLOG.md` 261229.016/.017, `patches/README.md` 261229.017, `INVARIANTS.md` r691.

> **ARCHIVED (2026-12-29, r690): `glimmer-30b-rdna4-opt/` archived to [`../archive/work/glimmer-30b-rdna4-opt/`](../archive/work/glimmer-30b-rdna4-opt/README.md)** -- seeded 2026-12-21 for Muse-Glimmer 1.5 30B + DFlash2 on RDNA4; session 2026-12-29 on r686 produced two bit-identical `mmq-few` candidates (`0001` Q4_K RDNA4 `2xint2` + `q8_1_cache`; `0002` RDNA4 `MMQ_FEW_MULTI`) which were folded into existing block `0007` in r690, plus the Q4KW prefill opt-in numeric arm (default OFF, `GGML_CUDA_Q4KW=1`, pp512 +21 %, plain tg128 -3.2 %, prefill KLD PASS) which stayed WIP under `wip/q4kw-rdna4-general/` (now promoted at r695 and archived at [`../archive/work/q4kw-rdna4-general/README.md`](../archive/work/q4kw-rdna4-general/README.md)).  No block added or renumbered; no stub left.  Records: `archive/work/glimmer-30b-rdna4-opt/RESOLUTION.md`, `WORKLOG.md` 261229.008-.011 and the r690 release entry, `patches/README.md`, `INVARIANTS.md` r690.

> **ARCHIVED (2026-12-29, r689): PR #685 equal-length non-causal ubatch merge landed in block `0012`** --
> contributor PR #685 (`@briansp2020` `register`) was merged into `main` (`1d826546`) for the formal
> merged-PR acknowledgement, then folded into existing block `0012` in
> `v20-96585a55b-r689` (tree `50c5574817dd1be6fc22eb97dcdbe73907f8d0ba`, derived tip `236bc7cb9`): `seqs_equal()` +
> `llama_kv_cache_iswa::init_batch()` share one `split_equal` ubatch across equal-length singleton sequences of an
> `embd_all` batch, so `-np N --no-kv-unified` DFlash/DFlash2 draft blocks take one drafter pass; default-on
> `LLAMA_KV_ISWA_EQUAL_BATCH=0` kill switch, `test-batch-alloc` predicate cases, no new option/define, no block
> added/renumbered, no stub.  Submission archived at `archive/work/pr-685-drafts-one-pass-r684/RESOLUTION.md`;
> record `WORKLOG.md` 261229.006, `INVARIANTS.md` r689, `GREEDY-PURITY.md` §145, `patches/README.md` 261229.006,
> `DIAGNOSTIC.md`/`ENVIRONMENT.md` §78, `benchmarks/2026-12-29-pr685-drafts-one-pass.md`.

> **ARCHIVED (2026-12-29, r688): PR #684 Q8_0 K/V tile v_perm int8 -> f16 loader landed in block `0000`** --
> contributor PR #684 (`@briansp2020` `register`) was merged into `main` (`e4856a2a`) for the formal merged-PR
> acknowledgement, then folded into existing block `0000` in `v20-96585a55b-r688` (tree
> `7a8a6e42f4c54b09d4b8a3eeda640139fbbcafae`, derived tip `a466447e2`): `GGML_CUDA_FA_TILE_PERM` (default on, `=0`
> kill switch) converts the Q8_0 tile K/V chunk through `v_perm_b32` + packed subtract 1152 on HIP
> RDNA3/RDNA3.5/RDNA4, bit-identical to the old conversion.  No block added/renumbered; no new option/define; no
> stub.  Submission archived at `archive/work/pr-684-q8-tile-vperm-r683/RESOLUTION.md`; record `WORKLOG.md`
> 261229.004, `INVARIANTS.md` r688, `GREEDY-PURITY.md` §144, `patches/README.md` 261229.004.

> **ARCHIVED (2026-12-29, r687): PR #683 RDNA3_0 short-read split-key attention (up to 48 tokens) landed in block `0016`** --
> contributor PR #683 (`@briansp2020` `register`) was merged into `main` (`7eca3b4e`) for the formal merged-PR
> acknowledgement, then folded into existing block `0016` in `v20-96585a55b-r687` (tree
> `c4ed3ea7f53dcf2842bccda232ea7fe383247636`, derived tip `ee902e039`): `P3_MAXQ_DEC` 8 -> 48 (kernel unchanged),
> plus op-matrix cases for widths 9/16/32/48 packed/derived and ub16/ub48 KLD family-switch points.  No block
> added/renumbered; no new env/option/define; no stub.  Submission archived at
> `archive/work/pr-683-attn-dec48-gfx11-r682/RESOLUTION.md`; record `WORKLOG.md` 261229.002, `INVARIANTS.md` r687,
> `GREEDY-PURITY.md` §143, `patches/README.md` 261229.002.

> **ARCHIVED (2026-12-28, r686): `nemochonk-followup/` promoted and moved to [`../archive/work/nemochonk-followup/`](../archive/work/nemochonk-followup/README.md)** --
> the remaining NemoChonk campaign (opened 2026-12-27) was squashed and folded into existing blocks `0007`/`0011`/`0012`/`0016`
> and released as `v20-96585a55b-r686` (tree `018ea339f5ad3ca5cbe64a345e356daf2dcb45a5`, derived tip `8ae973615`): exact
> top-k filter sample/gather tuning, balanced indexer concat tree, uint4 `concat_cont`, and HC-norm / ffn-act F32-store
> elisions on the BF16 producer copy; paired `llama-bench` pp32768 +3.14 % / +2.77 %, pp131072 +3.16 %.  No block
> added/renumbered; no stub.  Records: `WORKLOG.md` 261228.035 + 261229.001, `INVARIANTS.md` r686, `GREEDY-PURITY.md` §142,
> `patches/README.md` 261228.035, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §77, `archive/work/nemochonk-followup/RESOLUTION.md`;
> residual: gate 93's 2-device tensor arms SKIP on the 1-GPU radix box (single-GPU arms + W2 censuses + KLD PASS);
> cross-arch builds/coherence on `fingon` (gfx1100, `0fcee4c7c9cb`) and `halo` (gfx1151, `7e6229b260f6`) PASS on tree `018ea339`.

> **ARCHIVED (2026-12-28, r685): `bf16-activation-perf/` promoted and moved to [`../archive/work/bf16-activation-perf/`](../archive/work/bf16-activation-perf/README.md)** --
> the BF16 activation fast-path campaign (opened 2026-12-28 for the r679 `--act-type bf16` 40-50 % slowdown) was
> folded into existing blocks `0000`/`0003`/`0006`/`0007`/`0010`/`0011`/`0012`/`0014`/`0016`/`0019` and released as
> `v20-96585a55b-r685` (tree `0ac6a157766c866bd56583ba288fa3faea4924d6`, derived tip `618f3e75a`): native BF16
> result stores/fusions, BF16 GDN/HC/MoE paths, chain-exact BF16 `hc_gate_mix` (`LLAMA_HC_GATEMIX_BF16`), and the
> `MUL_MAT_ID` sync gate fix; default F32 unchanged.  No block added/renumbered; no stub.  Records: `WORKLOG.md`
> 261228.031/032, `INVARIANTS.md` r685, `GREEDY-PURITY.md` §141, `patches/README.md` 261228.031,
> `DIAGNOSTIC.md`/`ENVIRONMENT.md` §76, `archive/work/bf16-activation-perf/RESOLUTION.md`; residuals `TODO` #507
> (cross-arch gfx1100/gfx1151 builds/tests), #508 (BF16 server-MTP short-arm regression vs F32), #509 (BF16-weight HC
> gates stay on cuBLAS/`DSV4_HC_PRE`).

> **ARCHIVED (2026-12-28, r684): PR #682 NemoChonk prefill series landed in blocks `0000` + `0001` + `0004` + `0007` + `0012` + `0016`** --
> contributor PR #682 (`@briansp2020` `register`) was merged into `main` (`d3f5a02b`) for the formal merged-PR
> acknowledgement, then its seven patches were folded into existing layer blocks (no block added/renumbered) in
> `v20-96585a55b-r684` (tree `f4c5770791f208be505f9009efb1f0f67ad87397`, derived tip `dc4e2bfc4`): top-k filter
> (`0007`), derived-mask prefill indexer + per-device token slices (`0000`/`0001`/`0004`/`0012`), bitmap sparse lists
> (`0004`), 8-head sparse-tile threshold gated on `GGML_CUDA_FA_TILE_Q8_SPARSE` (`0016`), query-head tensor split and
> prefill Q8_0 WMMA indexer (`0012`), plus the `LLAMA_NC_TP_CENSUS` diagnostic and `llama-kv-region.cpp` warning text.
> The submission dir moved whole here (no stub) to `archive/work/pr-682-nemochonk-prefill-r680/` with
> `RESOLUTION.md`; record `WORKLOG.md` 261228.016/017, `INVARIANTS.md` r684, `GREEDY-PURITY.md` §140,
> `patches/README.md` 261228.016, `CONTRIBUTORS.md` PR #682, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §75, gate 93
> `scripts/gate-nemochonk-prefill.sh`, `benchmarks/2026-12-28-pr682-nemochonk-prefill.md`.

> **ARCHIVED (2026-12-28, r680): PR #679 RDNA4 4-head lightning-indexer fast kernels and Q8_0 KV/indexer decode paths landed in blocks `0000` + `0012`** --
> contributor PR #679 (`@briansp2020` `register`) was merged into `main` (`6112f8f5`) for the formal merged-PR
> acknowledgement, then folded into existing blocks `0000` (FA sparse tile loader + op matrix) and `0012` (RDNA4
> indexer kernels, NemoChonk Q8_0 graph/indexer routing, helper declaration) in `v20-96585a55b-r680` (tree
> `8feb78a5c185846a912417c360a360beda3e5d58`, derived tip `517be8f3f`): 0001 is bit-identical (110/110 harness
> hashes); 0002 adds Q8_0 K/V sparse tile at decode/verify width on RDNA4; 0003's Q8_0 indexer WMMA path was
> **adapted to decode/verify width only** (`tokens <= 8`) because the PR's prefill dense score matrix cost
> +1.7 GiB VRAM and OOM'd the 2x R9700 262144-context `-ub 2048` shape.  The submission dir is preserved (no
> stub) under `archive/work/pr-679-indexer-gfx12-q8-r674/` with `RESOLUTION.md`; record `WORKLOG.md`
> 261228.008/009, `INVARIANTS.md` r680, `patches/README.md` 261228.008, `CONTRIBUTORS.md` PR #679,
> `benchmarks/2026-12-28-pr679-rdna4-indexer-q8-decode.md`.

> **ARCHIVED (2026-12-28, r678): PR #678 RDNA3_0 Q4_K `x2_half` floor lowered at 8 columns only -- landed in block `0007`** --
> contributor PR #678 (`@briansp2020` `register`) was merged into `main` (`6bc88737`) for the formal merged-PR
> acknowledgement, then folded into existing block `0007` (`mmvq_use_x2_half`, `ggml/src/ggml-cuda/mmvq.cu`) in
> `v20-96585a55b-r678` (tree `143be6d643b8bca6df0fe7140f0cb9b96f9e9de5`, derived tip `cc27ff39a`): the 27M-weight
> floor applies at 8 columns only, while 7 columns keep the 48M floor (the 7-token 8192x5120 shape regressed
> +4.4..6 % when both widths moved).  The submission dir is preserved (no stub) under
> `archive/work/pr-678-q4k-x2half-27m-r674/` with `RESOLUTION.md`; record `WORKLOG.md` 261228.003,
> `INVARIANTS.md` r678, `patches/README.md` 261228.003, `CONTRIBUTORS.md` PR #678,
> `benchmarks/2026-12-28-pr678-q4k-x2half-27m.md`.

> **ARCHIVED (2026-12-27): `nemochonk-prefill/` closed and moved to
> [`../archive/work/nemochonk-prefill/`](../archive/work/nemochonk-prefill/README.md)** -- the NemoChonk prefill +
> decode campaign (opened 2026-12-25).  Promoted and released: the prefill subset in `v20-9c6a37dab-r656`
> (blocks `0000`/`0004`/`0005`/`0006`/`0007`/`0010`/`0012`/`0016`, `DIAGNOSTIC.md` §70, rows `r656-nemochonk-*`),
> the r657 decode-indexer fallback fix, and the decode promotion in `v20-9c6a37dab-r667` (covering host-pool
> partial repair `0008`+`0012`, decode-width fused lightning indexer `0010`+`0012`, decode/verify-width `kv_rows`
> sparse attention `0012`; `DIAGNOSTIC.md` §71, rows `r667-*`, `GREEDY-PURITY.md` §132/§133, gates 88 `pool-*` and
> 91).  Refuted and excluded: STEP 4 bits 2/3, STEP 5 bit 1, `FP4-L1`.  The campaign branch was rebased onto and
> merged into `main`; the maintainer's close/archive instruction (2026-12-27) opened the continuation campaign
> [`nemochonk-followup/`](../archive/work/nemochonk-followup/README.md) for STEP 6 leftovers + STEP 7 + FP4 leads L2-L6 + the
> r667 deep-context MTP follow-up.  No stub; resolution [`RESOLUTION.md`](../archive/work/nemochonk-prefill/RESOLUTION.md),
> record `WORKLOG.md` 261227.020/.021 and the archive entry.

> **ARCHIVED (2026-12-27, r670): PR #671 unified-KV scattered compaction reads cells in windows landed in block `0012`** --
> contributor PR #671 (`@briansp2020` `register`) was merged into `main` for the formal merged-PR acknowledgement,
> then folded into existing block `0012` in `v20-9c6a37dab-r670` (tree `f415707fb23657526116e97435e3bfabcad4edc9`,
> derived tip `c71283b2f`): `cells_move()` drops the 2x read-ahead cap, reads through gaps up to 256 cells, and
> bounds a window at `max(n, 4096)` rows (host buffer by largest window; write side unchanged); the next solo
> compaction after four interleaved slots fell from 0.70 -> 0.30 s (400 tokens) and 1.45 -> 0.43 s (1,000) on a
> local 2-GPU tensor 4B.  The submission dir is preserved (no stub) under
> `archive/work/pr-671-kv-park-windowed-reads-r665/`; record `WORKLOG.md` 261227.025, `INVARIANTS.md` r670,
> `patches/README.md` 261227.025, `CONTRIBUTORS.md` PR #671,
> `benchmarks/2026-12-27-pr671-kv-park-windowed-reads.md`.

> **ARCHIVED (2026-12-27, r668): `mtp-vocab-oracle/` closed and moved to
> [`../archive/work/mtp-vocab-oracle/`](../archive/work/mtp-vocab-oracle/README.md)** -- the r464 oracle campaign:
> Phase 1 analyser in `utilities/mtp-vocab-oracle/` and Phase 2 `--spec-draft-mtp-vocab auto` in existing blocks
> `0012` + `0013` + `0014` + `0017` + `0019` (opt-in: `0`/omitted off, explicit `N` wins), validated on tree
> `364d7b91` (four-axis, r464 matrix 1/2/3 devices, gemma4 refusal, cross-arch builds/coherence, release gates and
> GPU journal clean).  The maintainer approved the close/archive; no stub, record `WORKLOG.md` 261227.023 and the r668
> release-actions entry, `INVARIANTS.md` r668/r668 follow-up, `RESOLUTION.md`.

> **ARCHIVED (2026-12-27, r666 close-out): `bench-56gb/` closed and moved to
> [`../archive/work/bench-56gb/`](../archive/work/bench-56gb/README.md)** -- the 56 GiB cgroup rig and its
> 2026-11-05 matrix.  The two memory-control utilities moved to [`utilities/ballast/`](../utilities/ballast/README.md)
> (`ballast.c`, `gpu-ballast.c`); `scripts/gate-host-read-transport.sh`'s default `BALLAST` path/build hint and the
> active docs were repointed.  r666 cgroup-rig runs recorded: the placement line reports **55.7-55.9 GiB** inside
> the 56 GiB scope instead of the host's ~78 GiB; default `-lme auto` at `MOE_HOST_LIMIT_FRAC=80` still lands
> partial (44.6 GiB < 46.84 GiB set, `COMPLEMENT 488/512`), `MOE_HOST_LIMIT_FRAC=90` gives `NEAR-MIRROR 510/512`,
> explicit `-lme 47`/`-lme 52` gives `MIRROR 512/512`, and `-lme 52` prints the set-size/coverage/mirror-value/
> available guard WARN (`benchmarks/2026-12-27-host-expert-coverage-cgroup.md`, `INVARIANTS.md` r666).  Owed-run
> audit: the `-sm tensor` mirror, KV-pool 32k/64k and H2D/ALLOC rows closed/moot in their campaigns; the 93 GiB
> control (no cgroup, no ballast) was measured as a placement/verdict control (available **81 994.4 MiB = 80.1 GiB**,
> auto budget the whole set, `MIRROR 512/512`).  Remaining unmeasured: the explicit split-sweep `(40, 26)`/`(34, 32)`
> arms and the cold-page-cache mirror arm (reported, not run).  No stub; record `WORKLOG.md` 261227.018.

> **ARCHIVED (2026-12-27, r666): `host-expert-coverage/` closed — steps 1-4 landed in blocks `0016` + `0019`** --
> cgroup-aware available memory (`min(MemAvailable, memory.max - memory.current)` ancestor walk) in both
> `host_experts_available_bytes()` and `pool_available_ram_bytes()`, the visible RESOLVED verdict line
> (`MIRROR` / `NEAR-MIRROR` / `COMPLEMENT` + coverage + fill mode, plus `NONE`) mirroring `GET /props`
> `host_experts`, and the explicit `-lme N` loader WARN naming set size/coverage/mirror value/available
> memory.  The 56 GiB rig reports 55.7-55.9 GiB (host ~78 GiB); the shipped `MOE_HOST_LIMIT_FRAC=80` still
> lands partial (95.3 %, 44.6 GiB < 46.84 GiB set), so a mirror needs `>=86` or explicit `-lme 47`/`mirror`
> (`INVARIANTS.md` r666).  Record moved to [`../archive/work/host-expert-coverage/`](../archive/work/host-expert-coverage/README.md),
> no stub; `WORKLOG.md` 261227.017; `patches/README.md` 261227.017;
> `benchmarks/2026-12-27-host-expert-coverage-cgroup.md`.

> **ARCHIVED (2026-12-27, no delivery revision): `fa-rdna3-head256-noncausal/` moved to
> [`../archive/work/fa-rdna3-head256-noncausal/`](../archive/work/fa-rdna3-head256-noncausal/README.md)** --
> the campaign was already **FIXED and released in r588** (block `0000`: RDNA3/RDNA3_5 mask-selected diagonal
> scalar VKQ path plus the permanent `tests/test-fa-causal.cpp` regression test), so no work remained.  The
> directory moved whole (README + `repro/`, no stub) after the 2026-12-27 `wip/` audit.  The separate gfx1151
> default reference-band issue is `TODO.md` #491.  Records: `WORKLOG.md` 261221.034/.035/.036, `INVARIANTS.md`
> r588, `patches/README.md` 261221.035; closure record `WORKLOG.md` 261227.015.  The dated r588 `INVARIANTS.md`
> entry keeps its historical `wip/` path per the move rule.

> **ARCHIVED (2026-12-27, r665): PR #670 prompt-cache kept entry is the last to be evicted landed in block `0016`** --
> contributor PR #670 (`@briansp2020` `register`) was merged into `main` (`33e16984`) for the formal
> merged-PR acknowledgement, then folded into existing block `0016` in `v20-9c6a37dab-r665` (tree
> `0fe53d25116996fc944bab6c54f8cc39840997c0`, derived tip `f610b2f7c`): the kept prompt-cache entry is spliced to
> `states.end()` (the last to be evicted) so the full-cache `update()` after a restore evicts an older
> conversation instead of the entry that just served it; gate 62 gains the `keepfull` arm.  The submission dir is
> preserved (no stub) under `archive/work/pr-670-prompt-cache-keep-last-r662/`; record `WORKLOG.md` 261227.013,
> `INVARIANTS.md` r665, `patches/README.md` 261227.013, `CONTRIBUTORS.md` PR #670,
> `benchmarks/2026-12-27-pr670-prompt-cache-keep-last.md`.

> **ARCHIVED (2026-12-27, r662): `moe-cpu-overlap` Linux validation complete; stays permanently opt-in** --
> TODO #501 retired; 128K/32K coherence, 1/2/3-device `-sm layer`/`-sm tensor`, server `-np 4`/parking,
> embedded/sidecar MTP and prefill role validated; the maintainer's decision keeps `MOE_CPU_MISS_POOL`
> opt-in default OFF because CPU/GPU arithmetic is not bit-identical.  Record moved to
> [`../archive/work/moe-cpu-overlap-r662/`](../archive/work/moe-cpu-overlap-r662/README.md), no stub;
> full matrix in `benchmarks/2026-12-27-todo501-moe-cpu-pool-linux-validation.md`, `INVARIANTS.md` r662,
> `WORKLOG.md` 261227.007.

> **ARCHIVED (2026-12-27, r661): PR #667 few-row WMMA Q4_K/Q5_K scale multiply landed in block `0007`** --
> contributor PR #667 (`@briansp2020` `register`) was merged into `main` (`faa9c55e`) for the formal
> merged-PR acknowledgement, then folded into existing block `0007` in `v20-9c6a37dab-r661` (tree
> `d43af4a86194377214d2a031c43d3793df15eb6e`, derived tip `c0df3ced6`): `mmq_few_wmma_vec_dot_q45_K` uses
> `ggml_cuda_mul_small(C.x[v], ls)` (signed 24-bit `__mul24` on HIP, exact and bit-identical) instead of a plain
> 32-bit scale multiply.  The submission dir is preserved (no stub) under
> `archive/work/pr-667-few-row-wmma-mul24-r657/`; record `WORKLOG.md` 261227.005, `INVARIANTS.md` r661,
> `patches/README.md` 261227.005, `CONTRIBUTORS.md` PR #667, `benchmarks/2026-12-27-pr667-few-row-wmma-mul24.md`.

> **ARCHIVED (2026-12-27, r660): PR #666 restored-prompt prompt-cache keep landed in block `0016`** --
> contributor PR #666 (`@briansp2020` `register`) was merged into `main` (`4fd34f19`) for the formal
> merged-PR acknowledgement, then folded into existing block `0016` in `v20-9c6a37dab-r660` (tree
> `dd3dec988ebb718113901efdf5326fbc885f6e81`, derived tip `7b94f9c5d`): a restored prompt-cache entry stays
> in the cache at the front of the eviction list while its slot runs (`LLAMA_SERVER_CACHE_KEEP`, default on,
> `=0` restores consume-on-restore).  Gate 62 gains `keep`/`keepoff` arms and the take() reuse census.  The
> submission dir is preserved (no stub) under `archive/work/pr-666-prompt-cache-keep-restored-r657/`; record
> `WORKLOG.md` 261227.003, `INVARIANTS.md` r660, `patches/README.md` 261227.003,
> `benchmarks/2026-12-27-pr666-prompt-cache-keep.md`.

> **ARCHIVED (2026-12-26, r654): PR #661 Q8_1 cache offset-view key walk landed in blocks `0000` + `0012`** --
> contributor PR #661 (`@overdoingism` `register`) was merged into `main` (`00e2d5d8`) for the formal
> merged-PR acknowledgement, then folded by line ownership into existing blocks `0000` (six of seven sites plus
> the new `MUL_MAT_OFFSET_VIEWS` op case) and `0012` (the RDNA3_0 `x2_half` site) in `v20-9c6a37dab-r654`
> (tree `0141444df7d464456b47c98cbd132e0107782031`, derived tip `e5ee0d7c2`).  The walk now compares with the
> next tensor before stepping, so an offset view is keyed on itself instead of its parent; gate 82 gains the
> offset-view arm and `GREEDY-PURITY.md` §55 carries the corrected expression.  The submission dir is preserved
> (no stub) under `archive/work/pr-661-q8-1-key-offset-view-r647/`; record `WORKLOG.md` 261226.018,
> `INVARIANTS.md` r654, `patches/README.md` 261226.018,
> `benchmarks/2026-12-26-pr661-q8-1-key-offset-view.md`.

> **ARCHIVED (2026-12-26, r653): PR #660 fused-op probe fixes landed in block `0012`** --
> contributor PR #660 (`@overdoingism` `register`) was merged into `main` (`b62af57f`) for the formal
> merged-PR acknowledgement, then folded into existing block `0012` in `v20-9c6a37dab-r653`
> (tree `e7c9736c7d2ef6f0f177712317d8572eb8104676`, derived tip `4a2123bae`): Gemma 4 with KV-shared
> layers keeps the packed kq mask (TODO #498 retired, option c), and a fused-op probe graph is capped at
> `n_ubatch` tokens a sequence (fixes `test-llama-archs -a deepseek2`'s MoE-cache non-host row).  The
> submission dir is preserved (no stub) under `archive/work/pr-660-fused-op-probes-r647/`; record
> `WORKLOG.md` 261226.016, `INVARIANTS.md` r653, `patches/README.md` 261226.016,
> `benchmarks/2026-12-26-pr660-fused-op-probes.md`.

> **ARCHIVED (2026-12-26, r650): PR #658 RDNA3_0 head-128 GQA-16 attention for iq4_nl K/V landed as opt-in DEFAULT OFF** --
> contributor PR #658 (`@Radu0120` `register`) was merged into `main` for the formal merged-PR acknowledgement
> (`1194421c`), then adapted and folded into existing block `0016` in `v20-9c6a37dab-r650`
> (tree `25f593e5d5885204cd6e305477eaa4ca7798f058`, derived tip `bcc335615`).  The iq4_nl K/V extension of the
> r638 head-128 GQA-16 WMMA kernel is **opt-in, default OFF** (`GGML_CUDA_ATTN_RDNA3_IQ4NL=1`) because its
> reproduced gfx1100 points move logits past the 0.005 / 98.0 % fidelity limits (prefill 0.011273 / 95.601 %,
> decode 0.010155 / 94.608 %); documented in `HIGH-SPEED.md`, numeric rows `r650-pp-attn-rdna3-iq4nl` /
> `r650-dec-attn-rdna3-iq4nl` (`opt-in`, `reported`).  Gate 84 gained the default-off/opt-in/other-arch arms.
> The submission dir is preserved (no stub) under `archive/work/pr-658-gfx1100-head128-iq4nl-r641/`; record
> `WORKLOG.md` 261226.010, `INVARIANTS.md` r650, `patches/README.md` 261226.010,
> `benchmarks/2026-12-26-pr658-rdna3-gqa16-iq4nl.md`.

> **ARCHIVED (2026-12-25, r645): PR #649 exact INT8-WMMA routed Q5_0 / Q8_0 promoted to `archive/work/`** --
> contributor PR #649 (`@zhq445078388` `register`) was folded into existing blocks `0006` + `0012` + `0013`
> in `v20-9c6a37dab-r645`.  Default ON on RDNA4 (`GGML_CUDA_MOE_KQ_I8_Q50_Q80=0` kill switch); exact-integer
> INT8-WMMA `MUL_MAT_ID` and fused gate+up+SwiGLU for Q5_0 (22 B/block) and Q8_0 (34 B/block), bit-identical
> to stock MMQ (KLD 0.000000 / 100.000 %), host oracle `test-moe-kq-i8-q50-q80` and routed `test-backend-ops`
> cases, numeric rows `r645-moe-kq-i8-q80`/`r645-moe-kq-i8-q50`.  The submission dir is preserved (no stub)
> under `archive/work/pr-649-moe-kq-i8-q50-q80-r635/`; record `WORKLOG.md` 261225.033, `INVARIANTS.md` r645,
> `patches/README.md` 261225.033, `benchmarks/2026-12-25-pr649-moe-kq-i8-q50-q80.md`.

> **ARCHIVED (2026-12-25, r644): PR #648 V3 derived KQ mask for non-unified multi-stream KV caches promoted to `archive/work/`** --
> contributor PR #648 (`@zhq445078388` `register`) was folded into existing blocks `0000` + `0004` + `0007` + `0012`
> in `v20-9c6a37dab-r644` (tree `9fb31398b55bbca427550f899860226bde93f4b8`, derived tip `a20a3e4ed`).
> Default ON (`LLAMA_KQ_MASK_DERIVED_MULTISTREAM=0` kill switch); exact derived per-stream mask, gate 89
> `scripts/gate-kq-mask-derived-multistream.sh`, numeric row `r644-kq-derived-multistream`.  The submission dir is
> preserved (no stub) under `archive/work/pr-648-kq-mask-derived-multistream-r635/`; record `WORKLOG.md` 261225.031,
> `INVARIANTS.md` r644, `patches/README.md` 261225.031, `benchmarks/2026-12-25-pr648-kq-derived-multistream.md`.

> **ARCHIVED (2026-12-25, r642): PR #645 CPU-miss MoE expert pool landed opt-in DEFAULT OFF** --
> contributor PR #645 (`@zhq445078388` `register`) was folded into blocks `0001` + `0012` + `0016` in
> `v20-9c6a37dab-r642` (tree `963235beaf1575c7381f72df42a633e616219c54`, derived tip `66a9fa776`).
> It implements the `wip/moe-cpu-overlap/` direction as an opt-in arm (`MOE_CPU_MISS_POOL`; unset/0 =
> OFF): default-off inertness, explicit-share activation, census and GPU journal are gated by gate 87
> `scripts/gate-moe-cpu-pool.sh`.  The `wip/moe-cpu-overlap/` campaign is reopened/active for the
> auto-policy, graph/fault/concurrency and long-context follow-ups.  Active CPU/GPU arithmetic is intentionally not greedy-identical
> (`GREEDY-PURITY.md` §130); the auto-calibration policy, graph/fault/doorbell concurrency, host-pool
> lifetime and the campaign's long-context/acceptance items remain follow-up work documented in
> `archive/work/pr-645-moe-cpu-miss-pool-r635/RESOLUTION.md`.  The submission dir is preserved under
> that path; record `WORKLOG.md` 261225.026, `INVARIANTS.md` r642,
> `benchmarks/2026-12-25-pr645-moe-cpu-miss-pool.md`.

> **ARCHIVED (2026-12-25, r641): PR #647 multimodal-projector host weights promoted to `archive/work/`** --
> contributor PR #647 (`@Radu0120` `register`) was folded into existing blocks `0012` (scheduler-owner staging gate
> and `offload_all` controls) + `0018` (`--mmproj-host-weights` / `LLAMA_ARG_MMPROJ_HOST_WEIGHTS`, mtmd loader and
> wiring) in `v20-9c6a37dab-r641` (tree `e442d7e0471545b9507a96eae3b81db015035fbd`, derived tip `5d8b508e0`).  An
> opt-in option (off by default; `--no-mmproj-offload` no-op) keeping projector weights >= 256 KiB in pinned host
> memory while the encoder runs on the GPU.  Review adaptations: scheduler settings gated on host weights, null
> `model.buf` guard, `mtmd-debug`/`tts` wiring, load/device-class censuses, host memory accounting, generated docs.
> The submission dir is preserved under `archive/work/pr-647-mmproj-host-weights-r636/`; record `WORKLOG.md`
> 261225.023, `INVARIANTS.md` r641, `benchmarks/2026-12-25-pr647-mmproj-host-weights.md`.

> **ARCHIVED (2026-12-25, r638): PR #646 RDNA3_0 head-128 GQA-16 q8_0 attention + DFlash-2 conv fusion promoted to `archive/work/`** --
> contributor PR #646 (`@briansp2020` `register`) was folded by line ownership into existing blocks `0004` + `0012` + `0014` + `0016`
> in `v20-9c6a37dab-r638` (tree `e479d8147877c2fb2f0be05aff11dc3ea8a1fc11`, derived tip `c03e3458a`).  Review adaptations:
> packed-mask finite F16 bias added, fixed 96-part decode key partition for width purity, DFlash-2 matcher rewritten for the
> post-#35371 direct-view graph, KV-staging exclusion.  The submission dir is preserved under
> `archive/work/pr-646-rdna3-gqa16-attn-dflash-conv-r630/`; record `WORKLOG.md` 261225.017, `INVARIANTS.md` r638,
> `benchmarks/2026-12-25-pr646-rdna3-gqa16-attn-dflash-conv.md`.

> **ARCHIVED (2026-12-24, r623): PR #624 script-balanced multilingual `--spec-draft-mtp-vocab` subset promoted to `archive/work/`** --
> contributor PR #624 (`@zhq445078388` `register`) was folded by line ownership into existing blocks `0012` + `0013` + `0017` + `0019`
> in `v20-6a72ead81-r623` (tree `099216eaa4720b28f0ccb8eb922aa979c7df0688`, derived tip `197522eae`).  The submission
> dir is preserved (no stub) under `archive/work/pr-624-mtp-balanced-multilingual-draft-vocab-r617/`; record `WORKLOG.md`
> 261224.005, `INVARIANTS.md` r623, `benchmarks/2026-12-24-pr624-mtp-balanced-vocab.md`.

> **ARCHIVED (2026-12-23, r619): PR #622 prefill MoE up+gate split merge promoted to `archive/work/`** --
> contributor PR #622 (`@zhq445078388` `register`) was folded into existing block `0012` in
> `v20-6a72ead81-r619` (tree `2427045b597f715a356cdbf7bc5dad911cac6b92`, derived tip `56ec7dbf8`).  The submission
> dir is preserved (no stub) under `archive/work/pr-622-prefill-moe-up-gate-merge-r617/`; record `WORKLOG.md`
> 261223.030, `INVARIANTS.md` r619, `benchmarks/2026-12-23-pr622-prefill-moe-up-gate-merge.md`.

> **ARCHIVED (2026-12-23, r618): PR #617 parallel decode-miss NVMe wave engine + sub-mirror batch repair promoted to `archive/work/`** --
> contributor PR #617 (`@zhq445078388` `register`) was folded into existing block `0012` in `v20-6a72ead81-r618` (tree `ec98f22db0c683f13a4085b0e85fb6941bcbd368`, derived tip `62ae90672`).  The submission dir is preserved (no stub) under `archive/work/pr-617-moe-parallel-decode-miss-waves-and-submirror-batch-r604/`; record `WORKLOG.md` 261223.028, `INVARIANTS.md` r618, `benchmarks/2026-12-23-pr617-moe-parallel-decode-miss-waves.md`.

> **ARCHIVED (2026-12-23, r615): PR #613 + PR #614 MoE `-sm tensor` prefill/cold-handoff/L2-sink pair promoted to `archive/work/`** --
> contributor PRs #613 (split-aware coalesced prefill spans + Meta zero-copy L1 staging) and #614 (split decode cold-miss peer handoff + split-aware shared L2 eviction sink), both `@zhq445078388` `register`, were folded by layer into existing blocks `0012` + `0016` in `v20-6a72ead81-r615` (tree `f1336c880cc9d439679d451f097cc0a50e419e3d`, derived tip `95418d22a`).  Their submission dirs are preserved (no stub) under `archive/work/pr-613-moe-tensor-split-prefill-staging-r604/` and `archive/work/pr-614-moe-tensor-split-cold-handoff-l2-sink-r604/`; record `WORKLOG.md` 261223.022, `INVARIANTS.md` r615, `benchmarks/2026-12-23-pr613-pr614-moe-tensor-split-staging.md`.

> **ARCHIVED (2026-12-23, r614): `glimmer-30b-rdna4-boosts/` retired to [`../archive/work/glimmer-30b-rdna4-boosts/`](../archive/work/glimmer-30b-rdna4-boosts/README.md)** -- the campaign named non-existent Glimmer quantisations (`GSQ-RCO-IQ3_S`, `Q5_K_XL`); the real local Glimmer files are all-Q4_K (`Q4_K_XL`) and all-Q8_0 (`Q4_K_M/Q8_0`) with no Q6_K, so W1 is a no-op there and measured flat/-2.1 %/-0.95 % on Qwen3.8-27B against its +6 %/+7.8 % claims.  Nothing entered `patches/`; record `benchmarks/2026-12-23-glimmer-w1-refuted.md`, `WORKLOG.md` 261223.020.

> **ARCHIVED (2026-12-23, r612): `moe-identity-nosplit-tensor-split/` promoted to `archive/work/moe-identity-nosplit-tensor-split-r612/`** --
> the Meta `-sm tensor` extension of #612's scheduler identity no-split collapse shipped in existing blocks
> `0012` + `0016` + `0019` (default ON under `GGML_SCHED_MOE_IDENTITY_NOSPLIT`, `=0` kill switch; no new block/env).
> Measured flat-to-positive on Flash-Next 3 devices and Qwen3.6 2/3 devices with identical text and canonical KLD
> 0.000000 / 100.000 %.  Record: `WORKLOG.md` 261223.017, `INVARIANTS.md` r612, `benchmarks/2026-12-23-r612-moe-identity-nosplit-tensor-split.md`.
>
> **ARCHIVED (2026-12-23): `moe-static-hot-tier/` retired to
> [`../archive/work/moe-static-hot-tier/`](../archive/work/moe-static-hot-tier/README.md)** --
> Stage 1 per-expert pinned VRAM mode (`--pinned-vram-experts N`, combined historical heat, same
> per-layer set, pinned slots skipped by LFRU) was built on the r604 tree and measured on the available
> 1-GPU short-arena shape (Flash-Next GSQ-RCO-IQ3_S, 49.8 % residency): **negative** — text identical,
> hit rate 94.75 % → 93.89 % → 92.89 % at 10/20 % pinned, H2D traffic up, generation -0.6..-1.5 %, TTFT
> flat on the 58 742-token prompt, and the slab still stood down 27/144 tables at long prefill (1 141 of
> 7 371 pinned slots lost).  Static cross-run pinning loses to adaptive LFRU at equal residency (r74
> reproduced); the delivery already ships heat-based L1 sizing/seeding (r595) and zero-copy L1 (r599).
> Retired on the maintainer's decision (2026-12-23) with `archive/work/moe-static-hot-tier/RESOLUTION.md`;
> the portable Stage 1 patch and both results records moved whole (no stub), the `~/llama.cpp` prototype
> branch `wip/pinned-vram-experts` was removed, and nothing entered `patches/` or `TODO.md`.
> Record: `WORKLOG.md` 261223.003/.004.

> **ARCHIVED (2026-12-22, r599): PR #580/#585/#587 MoE prefill stack under `archive/work/`** --
> contributor PRs #580 (parallel prefill span reads/upload), #585 (whole-table used-expert prefill staging +
> zero-copy L1 hot experts) and #587 (conditional prefill pool-gather delegation), all `@zhq445078388` `register`,
> were folded by line ownership into existing blocks `0006` + `0012` in `v20-6a72ead81-r599` (tree
> `26c88d9fccdab307fad642c1ef60daaa14900bac`, derived tip `69cb5b593`).  `wip/pr-580-585-587-stack/` moved whole
> to [`../archive/work/pr-580-585-587-stack-review-r599/`](../archive/work/pr-580-585-587-stack-review-r599/README.md)
> (no stub); the three PR records with `RESOLUTION.md` are under
> [`../archive/work/pr-580-moe-prefill-span-parallel-r599/`](../archive/work/pr-580-moe-prefill-span-parallel-r599/README.md),
> [`../archive/work/pr-585-moe-prefill-stage-used-zero-copy-l1-r599/`](../archive/work/pr-585-moe-prefill-stage-used-zero-copy-l1-r599/README.md)
> and [`../archive/work/pr-587-moe-prefill-gather-delegate-r599/`](../archive/work/pr-587-moe-prefill-gather-delegate-r599/README.md).
> Record: `WORKLOG.md` 261222.033, `INVARIANTS.md` r599, `patches/README.md` 261222.033.

> **ARCHIVED (2026-12-22, r597): `ngram-v2-replay-r593/` and `rs-depth-reference-r593/`** --
> contributor PRs #576 (`@MrLordCat` design/code, `@katalystnord` port) and #589 (`@katalystnord` test reference) were
> folded by line ownership into existing blocks `0000` + `0005` + `0012` + `0014` + `0016` + `0017` + `0019` in
> `v20-6a72ead81-r597` (tree `eb8ae20d9c8f22cca5c2b41c119cdf35f778a198`, derived tip `05281540c`): the exact suffix
> `ngram-v2` drafter with re-anchoring, `LLAMA_NGRAM_V2_REPLAY=1` deep replay rollback (opt-in default off, maintainer
> decision), the verify-only keep rule, the `LLAMA_TEST_RS_*` deep sweep and same-width reference (default `all`), and
> the NemoChonk tensor-split hard-cap ordering fix.  Neither directory was ever a `wip/` entry on `main` (they lived on
> the PR branches); the archive records are under
> [`../archive/work/ngram-v2-replay-r593/`](../archive/work/ngram-v2-replay-r593/README.md) and
> [`../archive/work/rs-depth-reference-r593/`](../archive/work/rs-depth-reference-r593/README.md), no stub was created
> or removed.  Record: `WORKLOG.md` 261222.028, `INVARIANTS.md` r597, `patches/README.md` 261222.028.

> **ARCHIVED (2026-12-22, r596): `moe-submirror-devremap-fastpath-r576/` and `moe-submirror-decode-dedup-synergy-r578/`** --
> contributor PRs #579 + #584 (`@zhq445078388`, `register`) folded by line ownership into existing blocks `0008` + `0012`
> in `v20-6a72ead81-r596` (tree `8bc179090863b24c9587c5b43caec30d347f0ad6`, derived tip `582a894aa`):
> `GGML_MOE_DEVREMAP_SUBMIRROR` default ON with `=0` kill switch (reachable on Linux sub-mirror / partial host-pool
> tables too, not only WDDM) and `MOE_EXPERT_CACHE_DEDUP` wired into `devremap_prep_locked` lag replay and
> `devremap_submirror_miss_repair_locked` (still opt-in default `0`, no new env).  Neither directory was ever a `wip/`
> entry on `main` (they lived on the PR branches); the archive records are under
> [`../archive/work/moe-submirror-devremap-fastpath-r576/`](../archive/work/moe-submirror-devremap-fastpath-r576/README.md)
> and [`../archive/work/moe-submirror-decode-dedup-synergy-r578/`](../archive/work/moe-submirror-decode-dedup-synergy-r578/README.md),
> no stub was created or removed.  Record: `WORKLOG.md` 261222.026/.027, `INVARIANTS.md` r596,
> `patches/README.md` 261222.026; Linux gates `gate-host-pool` 61/61, `gate-moe-residency-repro` PASS,
> `gate-gather-mask` 10/10, `gate-fusion-alias-copy` PASS, prefill-logit 0.000000 / 100.000 %.

> **ARCHIVED (2026-12-22): `upstream-rebase-261220/` left `wip/` for
> [`../archive/work/upstream-rebase-261220/`](../archive/work/upstream-rebase-261220/README.md)** --
> the r578 re-base was released as `v20-6a72ead81-r579` on 2026-12-21 (HOP-0…HOP-13, final tree
> `075df07dfd9a080c06ada295992aed934ce84937`, tag and fork refresh done, container publish verified).  The
> only follow-ups were extracted into `TODO` `#483` (D403 qwen4exp strided-gate op-level A/B) and `#484`
> (D407 sparse-tile FA on RDNA/CDNA versus the GCN-only invariant); nothing else in the campaign is open.
> Record: `WORKLOG.md` 261221.001–.003; the record moved whole (no stub).

> **ARCHIVED (2026-12-22): `kv-window-parity/` left `wip/` for
> [`../archive/work/kv-window-parity/`](../archive/work/kv-window-parity/README.md)** --
> the campaign's main finding shipped in **r587** as a block `0014` amendment (direct ROCr/HSA SDMA
> async-copy KV stage fills, default on, `LLAMA_KV_STAGE_HSA=0` kill switch, lossless, +33–37 % decode at
> 96K–240K), with the multi-host validation closeout in r590 and the related issue #603 capture-first-fill
> fix in r592 (block `0016`).  PR #598 was rejected as a delivery change and `--kv-stream` was not adopted.
> Residual leads (Qwen3.8 q4_0 stage-dead/native pair, `--fit` shortfall attribution, prefill path, the
> remaining exact gap to `--kv-stream` at deep spill) stay recorded in `results/RESULTS.md`; no `TODO`
> handle was taken.  Record: `WORKLOG.md` 261221.033, 261222.001/.002 and 261222.009; the record moved
> whole (no stub).

> **ARCHIVED (2026-12-22, r591): `nemochonk-tensor-split/` left `wip/` for
> [`../archive/work/nemochonk-tensor-split/`](../archive/work/nemochonk-tensor-split/README.md)** --
> NemoChonk true `-sm tensor` (HIP-gated householder-GDN head split, Meta split-axis CONCAT/split hints,
> shared-expert split, rollback window 4 + hard draft cap) and the RDNA4 decode folds from contributor PR #601
> (`@briansp2020`, `register`) are folded into existing blocks `0000`/`0003`/`0005`/`0006`/`0007`/`0010`/`0011`/`0012`/`0016`
> in `v20-6a72ead81-r591` (tree `684c9009e93a15bfbb02af804057cadb9f427edb`); gate 74 PASS 16/16 with journal
> clean, `gate-grid-stall-pad` and `gate-mwr-exact` PASS, `validate-set` PASS.  Record: `WORKLOG.md`
> 261222.007, `INVARIANTS.md` r591, `patches/README.md` 261222.007,
> `benchmarks/2026-12-22-pr601-nemochonk.md`.

> **ARCHIVED (2026-12-21, r584): `issue-592/` left `wip/` for
> [`../archive/work/issue-592/`](../archive/work/issue-592/README.md)** --
> issue #592 resolved in `v20-6a72ead81-r584`: iSWA subcache resolution for derived-mask reuse (block `0012`),
> RDNA few-row WMMA restored for the 9..16-column class only (block `0007`), and dense pair fusion stands down
> when few-row claims a node (block `0003`). Record: `WORKLOG.md` 261221.015/.016, `INVARIANTS.md` r584,
> `patches/README.md` 261221.015.

> **ARCHIVED (2026-12-21, r581): `load-lazy-mode-unification/` left `wip/` for
> [`../archive/work/load-lazy-mode-unification/`](../archive/work/load-lazy-mode-unification/README.md)** --
> promoted under the maintainer-approved Option A (no new/renumbered block; folded into existing layer blocks):
> one transport axis (`--load-mode`), one lazy-policy axis (`--lazy-mode off|auto|on`), one bounded-pool cap
> (`--lazy-size`), one `--lazy-threshold`, and the unified row-granular PLE manager; `--lazy-mode mlock`/`mlockr`,
> `LLAMA_LAZY_BUF_MB` and `LLAMA_LAZY_MLOCK_RESERVE_MIB` are retired.  The record moved whole (no stub).  Record:
> `WORKLOG.md` 261221.008/.009, `INVARIANTS.md` r581, `patches/README.md` 261221.008.

> **ARCHIVED (2026-12-19, r570): `issue-563-rdna2-image-hang/` left `wip/` for
> [`../archive/work/issue-563-rdna2-image-hang/`](../archive/work/issue-563-rdna2-image-hang/README.md)** --
> issue #563 resolved in `v20-c4b6890f8-r570`: RDNA2/no-bidirectional-P2P cross-device copies stage through host
> memory (block `0016`) and the staging pipeline declines a backend whose `caps.events` is false (block `0000`,
> the `GGML_CUDA_NO_PEER_COPY` segfault).  The record moved whole and the issue was answered and closed.
> Record: `WORKLOG.md` 261219.011/.012, `INVARIANTS.md` r570, `patches/README.md` 261219.011.

> **ARCHIVED (2026-12-19, r569): `correctness-audit-2026-12-15/` left `wip/` for
> [`../archive/work/correctness-audit-2026-12-15/`](../archive/work/correctness-audit-2026-12-15/README.md)** --
> all Tier A items A1-A8 are resolved and released: A5, the last one, ships the exact F32 seqpar gather wire
> default ON with the Qwen4 shared-expert full-batch MMB dispatch hint in `v20-c4b6890f8-r569` (tag on
> `f7469e21`, derived tip `617e05cec`, tree `416d7fddd6d26a52b2faab1138f8a5f9c68ac614`); issue #558 closed.
> Remaining `TODO` #474 items are record/policy work; the exact-wire overlap campaign was promoted and
> archived at `../archive/work/seqpar-gather-overlap/` (r691).  The record moved whole; it is not kept here as a
> stub.  Record: `WORKLOG.md`
> 261219.008/.009.

> **ARCHIVED (2026-12-18, r563): `issue-562-multiar-spec-decode/` left `wip/` for
> [`../archive/work/issue-562-multiar-spec-decode/`](../archive/work/issue-562-multiar-spec-decode/README.md)** --
> fixed as a block `0000` amendment in `v20-c4b6890f8-r563`: HOP-11 compute-buffer sharing now declines Meta
> (`-sm tensor`) splits because the Meta buffer reset callback bumped `pool->gen` on every allocation and disabled
> draft/target graph reuse. Homogeneous 2x R9700 Qwen4-35B-A3B UD-Q4_K_XL `draft-mtp n3`: 121.9 t/s
> (`graphs reused = 0`) -> 162.6 t/s (`graphs reused = 10`). Applies to both shape A fat multi-arch and shape B
> per-arch + multi-ar builds; no configuration or build changes needed. Issue #562 answered and closed.
> Record: `WORKLOG.md` 261218.025-.026, `INVARIANTS.md` r563, `patches/README.md` 261218.025.

> **ARCHIVED (2026-12-18, r562): `issue-556-mmproj-speed/` left `wip/` for
> [`../archive/work/issue-556-mmproj-speed/`](../archive/work/issue-556-mmproj-speed/README.md)** -- fixed as a
> block `0012` amendment in the r562 release: the MES fresh-KFD-process-context state is armed by a guarded
> in-process 0.5 s KFD poll (`MOE_HOST_POOL_KFD_REARM`, default on) and the 120 host-pool VMAs are 2 MiB aligned/
> rounded so khugepaged no longer invalidates the KFD SVM range (`evicted_ms` 0 across a 14 s idle).  Qwen4-35B-A3B
> Q8_0 600-token decode reads 86.18-86.20 t/s with identical greedy text (`6995c0ac22918f50` warm /
> `6d8e92f7eb613b1a` req) and spec-mtp 127.90 t/s.  Record: `WORKLOG.md` 261218.022-.023, `INVARIANTS.md` r562,
> `patches/README.md` 261218.023, `DIAGNOSTIC.md` §1.2.1.

> **ARCHIVED (2026-12-18, r556): `rdna3-mmb-bf16-precision/` left `wip/` for
> [`../archive/work/rdna3-mmb-bf16-precision/`](../archive/work/rdna3-mmb-bf16-precision/README.md)** -- A8 was
> resolved by reverting the non-RDNA4 generic BF16 MMB dense default to opt-in (`GGML_CUDA_MMB_DENSE=1`):
> the confident-point exact-fallback A/B now reads -0.000005 / 100.000 % PASS on both gfx1100 and gfx1151,
> the opt-in arm preserves the recorded 0.015982 / 96.848 % failure as its cost, and the campaign record
> moved whole with its raw logs (`RESOLUTION-A8.md`, `benchmarks/2026-12-18-rdna3-mmb-bf16-dense-default-off.md`,
> `WORKLOG.md` 261218.008).

> **ARCHIVED (2026-12-18, r557): `rdna3-mmb-exact-dense/` resolved Option B and left `wip/` for
> [`../archive/work/rdna3-mmb-exact-dense/`](../archive/work/rdna3-mmb-exact-dense/README.md)** -- the exact
> per-32 `Q8_1 x INT8-WMMA` dense path (`Q5_0`/`Q8_0`/`IQ4_NL`/`IQ3_S`, standalone + fused GLU) is default ON
> on gfx1100/gfx1151 using the first-gen 16-byte WMMA fragment: -0.000005 / 100.000 % vs `MMB=0` on both
> boxes with non-vacuous `MMB_Q50_CENSUS` (496 gemms), prefill +3.9/+6.6/+6.6 % on gfx1100 and
> +37.5/+16.9/+16.2 % on gfx1151 vs r556 default (and +3.5/+3.2/+3.0 % / +8.6/+7.7/+6.8 % vs the old BF16
> opt-in).  `GGML_CUDA_MMB_DENSE=1` still restores the old BF16 tile (0.015982 / 96.848 %).  The same block
> `0006` amendment fixed routed MMB skipped-slot zeroing (`MUL_MAT_ID` 1609/1609 on gfx1151).  Record:
> `benchmarks/2026-12-18-rdna3-mmb-exact-dense.md`, `WORKLOG.md` 261218.010-.011, `INVARIANTS.md` r557.

> **ARCHIVED (2026-12-13): `prefill-decode-arms/` left `wip/` for
> [`../archive/work/prefill-decode-arms/artifact-r382/`](../archive/work/prefill-decode-arms/artifact-r382/README.md)**
> -- the maintainer's decision: the two-arm server's work is `prefill-decode-arms-v2/`, which is self-contained, so the
> frozen r382 artifact was not doing anything in `wip/` except sitting beside the campaign that re-ports from it.  It
> went into the r346 promotion record's own directory rather than replacing its `README.md` (the two same-named things
> stay separate), the artifact is still **frozen as a code reproduction and never applied**, and every live pointer
> moved with it (the v2 project's reading rules, `AGENTS.md`, `MANIFESTS.md`, `patches/README.md`, `TODO.md` #378,
> `ENVIRONMENT.md` §23, `GREEDY-PURITY.md`, `beta/README.md`).  This corrects the 2026-12-03 pass that put it back in
> `wip/` on a classification argument: the classification is unchanged, the location is `archive/work/`, and `wip/`
> now carries one entry for this feature.  Dated records that name the old path are historical locations.  Record:
> `WORKLOG.md` 261213.001.
>
> **ARCHIVED (2026-12-13, same pass): two more directories left `wip/`**, both the maintainer's decision:
> **`issue-388-389/`** -> [`../archive/work/issue-388-389/`](../archive/work/issue-388-389/README.md) (closed at r381
> and retained only for its harness and five visit arms; the benchmark that uses them,
> `benchmarks/2026-11-29-stage-fill-keepup.md`, now names the archived path) and **`spec-draft-mtp-vocab-relaunch/`**
> -> [`../archive/work/spec-draft-mtp-vocab-relaunch/`](../archive/work/spec-draft-mtp-vocab-relaunch/README.md)
> (closed at r447, and it held one survivor - the `d2t` fixture generator - which travels with it).  The same pass
> **corrected the table**: `mtp-vocab-oracle/` (OPEN, r464; its `#461` handle citation belonged to the closed `mixed-split-boundary` campaign and was corrected 2026-12-27) had **no row at all**, and `bimodal-slab/`'s
> row still called its r292-shipped sizing fix a "beta candidate" (it now says what shipped and what is left, and
> that the campaign is deprioritised, not abandoned).  The same pass **re-issued `TODO` `#472`** for
> `fp8-support/`, whose `#116` had been deleted from `TODO.md` on 2026-12-11 with no record: the subject is parked
> and low priority, not dead.  **`batch-composition-determinism/`** followed later the same day ->
> [`../archive/work/batch-composition-determinism/`](../archive/work/batch-composition-determinism/README.md):
> CLOSED (PR #383 rejected as superseded by r373, measured inert; issue #384 answered as the delivery's documented
> trade, `GREEDY-PURITY.md` §11/§63), and kept as the retained record a revived submission would be judged with.
> Record: `WORKLOG.md` 261213.002 and 261213.003.

> **ARCHIVED (2026-12-13, r509): `fa-tu-decoupling/` left `wip/` for
> [`../archive/work/fa-tu-decoupling/`](../archive/work/fa-tu-decoupling/README.md)** -- the campaign's own exit
> criterion (`REBASE.md` §R6: a policy edit at <= 8 objects) is met and the maintainer's decision is to stop at
> `S2`.  `S1` (r508) and `S2` (r509) are shipped in `patches/` as pure code moves: a policy *body* edit rebuilds
> **1 object / 1.3 s** (was 178 / 4 m 54 s) and an edit to a narrowed `common.cuh` helper **14 objects / 1 m 32 s**
> (was 318).  `S3`/`S4` (the kernel/launcher TU split) were **not** taken -- that is `D2`, still the maintainer's
> decision to reopen -- so the campaign's seam register is still empty: `S1`/`S2` touched no file the delivery does
> not own.  Dated records that name the old `wip/` path are historical locations; the mention inside a shipped
> patch's source comment is a frozen artifact and was not edited.  Record: `WORKLOG.md` 261213.017.

> **PROMOTED (r489, 2026-12-11): contributor PR #480 (`@overdoingism`) became an amendment to block `0005`** -- the GDN
> prefill conv + q / k l2 norm pair as ONE wave per 128-channel group with no block barrier (`gdn_conv_norm_wave_kernel`),
> bit-identical by construction and proved so (**mean KLD 0.000000 / 100.000 % top-p** against an r488 base, one greedy hash
> across `default == kill switch == r488` on 27B Q4_K_XL, 35B-A3B UD-Q4_K_M, Qwen4 Q4_K_XL's row-view `x`, 3 GPU
> `-sm tensor`, and gfx1100), default ON with `GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE=0` as the kill switch: the conv is
> **128.7 -> 70.7 ms** of an 8 K prefill at 512-token ubatches (-45 %) and `llama-bench pp8192` reads **+0.47 %** on one card
> and **+0.74 %** on three.  The delivery's part: the default flip, the T-keyed census (the submitted key dropped `T`), the
> deferred conv-state-gather assertion, and **dropping the submission's q / k channel-skip** -- rebuilt with it disabled it
> measured at ~6 % of the kernel's own gain (74.9 vs ~79.8 ms), i.e. under 0.1 % of a prefill, which does not buy an
> unwritten-memory rule (`INVARIANTS.md` r489).  **gfx1151 is inert**: the prefill conv + norm fold itself declines there
> (the SCALE outputs overlap `x`), so no wave form is taken -- new gate 66 (`gate-gdn-conv-norm-wave.sh`) SKIPs with its
> reason and exit 2 rather than passing an arm that never launched the kernel.  The PR's record moved WHOLE to
> [`../archive/work/gdn-conv-norm-wave-r484/`](../archive/work/gdn-conv-norm-wave-r484/README.md); it is not kept here as a
> stub.  Facts: `INVARIANTS.md` r489; knobs and the census: `DIAGNOSTIC.md` §55; notes: `patches/README.md` block `0005`.

> **PROMOTED (r476, 2026-12-11): `mtp-host-ingest/` became an amendment to block `0013`** -- the MTP host h-rows
> ingest is reproducible.  The carrier was never the copy path: the target and the in-model drafter are two contexts
> over ONE process-wide expert cache (one table entry per (layer, role)), the DEVICE h-rows path orders them with
> `ev_h_nextn_written`/`ev_h_nextn_read` and the HOST path had no hand-over, so the target's next ubatch was issued
> while the drafter's catch-up ingest was still in flight and a slot the ingest refilled was read by the target's own
> MoE.  `mtp_ingest_sync_enabled()` drains the drafter once per ingest (host path only, `LLAMA_MTP_INGEST_SYNC=0` is
> the kill switch): host arm 8/8 `92021e56ee6e`, `gate-moe-residency-repro.sh` PASSES on that path with a census
> digit-identical to the device arm, the main 2-device `-sm tensor` split 3/3, and the cost is 2238.5 -> 2233.1 t/s
> prompt / 91.1 -> 90.8 generation.  The gate also gained the `rows-host` arm it never had.  The campaign's record
> moved WHOLE to [`../archive/work/mtp-host-ingest/`](../archive/work/mtp-host-ingest/README.md); it is not kept here
> as a stub.  Facts: `INVARIANTS.md` 261210.023; notes: `patches/README.md` block `0013`; knob: `DIAGNOSTIC.md` §3.

> **PROMOTED (r479, 2026-12-11): contributor PR #473 (`@zhq445078388`) became an amendment to block `0002`** -- the
> *second half* of the same class: the SINGLE-chunk all-reduce, which r466 left queueing nothing.  The `_WIN32`
> queueing site now also queues every rank at a prefill-sized (`ne > 65536`) or transitioned shape and at the first
> 256 AR calls of each small shape, so steady-state decode and `<=` 6-token MTP verify stay flush-free (`~95 us` per
> per-AR query on WDDM, `~36 %` of steady-state decode).  It is a **heuristic**: the invariant the barrier needs is
> "every rank submitted before the host can block", which this establishes at shape boundaries only, so a mid-graph
> block in flush-free steady state is still uncovered (`INVARIANTS.md` r479 item 2).  The delivery added
> `GGML_CUDA_AR_WIN32_FLUSH=0` (restores the r466 rule exactly) and the `-lv 4` flush census.  Verification here is
> neutrality **by construction** -- the TU's preprocessed token stream is identical in both passes, so no Linux gate
> can see the change at all -- plus a `-D_WIN32` syntax check of the branch; the behavioural arms are the
> contributor's.  The PR's record moved WHOLE to
> [`../archive/work/win32-wddm-ar-single-chunk-flush-r474/`](../archive/work/win32-wddm-ar-single-chunk-flush-r474/README.md)
> (with a `RESOLUTION.md`); it is not kept here as a stub.

> **PROMOTED (r466, 2026-12-09): contributor PR #465 (`@zhq445078388`) became amendments to blocks `0000`, `0002`
> and `0007`** -- the Windows WDDM multi-GPU `-sm tensor` all-reduce deadlock: an optional `ggml_backend_comm_flush`
> comm proc (one non-blocking `hipStreamQuery` per rank, `_WIN32 && GGML_USE_HIP` only) called at the end of the Meta
> backend's `graph_compute` and at the top of its `synchronize`, plus the same queueing at the end of a multi-chunk
> AR.  Linux is bit-identical to r465 in text (2- and 3-device `-sm tensor`, 2-device `-sm layer`) and in prefill
> logits; the Windows arms are the contributor's (2x2 runtime cross-swap, a release bisection, then 0 AR warnings and
> 4/4 greedy sha parity against the copy-engine reference).  The PR's record moved WHOLE to
> [`../archive/work/win32-wddm-ar-comm-flush/`](../archive/work/win32-wddm-ar-comm-flush/README.md); it is not kept
> here as a stub.  Facts: `INVARIANTS.md` r466; gates: `gate-prefill-logits.sh` and the coherence arms; notes:
> `patches/README.md` blocks `0000`/`0002`/`0007`.

> **PROMOTED (r441, 2026-12-06): contributor PR #437 (`@briansp2020`) became amendments to blocks `0010`, `0012`, `0011`
> and `0016`** — four bit-identical Qwen4-35B-A3B decode items: the BF16 hc mixer's low rank-**256** admission
> (`GGML_OP_HC_MIX`, `up=bf16-lowrank256` in the census), the PLE conv reading its window from the CONCAT with decode
> taking the fold (`GGML_CUDA_PLE_CONV_FROM_CONCAT`, `GGML_CUDA_PLE_CONV_MIN_T`), the shared-expert gate recomputed
> inside the `HC_COMBINE` + `HC_MIX` that reads its ADD (`GGML_CUDA_FUSE_HC_SHEXP_GATE`, `GGML_CUDA_HC_SHEXP_LOG`), and
> the merged `ssm_beta_alpha` gate/beta fold (`GGML_CUDA_FUSE_GATE_BETA_MERGED`, `GGML_CUDA_GDN_EPI_LOG`).  Verified
> byte-identical in text and prefill logits on three model classes (Qwen4 Q8_0, a rank-256 all-BF16-hc requant and a
> merged-BF16-`ssm_beta_alpha` requant), `-0.000000` mean KLD at `--ub 1/4/8` with each max at that model's own
> run-to-run floor, and the delivery default's text unmoved on gfx1200/gfx1100/gfx1151 (the r432 anchors).  Wins:
> Qwen4 Q8_0 +3.1 % tg128 (3x gfx1201 `-sm tensor`), the all-BF16-hc class +14.3 % (3x gfx1201) and +25.0 % (one
> gfx1100 card, `-ncmoe 24`), Flash-Next rank 320 flat.  The PR's `wip/qwen4-decode-r434/` record moved WHOLE to
> [`../archive/work/qwen4-decode-r434/`](../archive/work/qwen4-decode-r434/README.md) with its own PR banner; it is not
> kept here as a stub.  Knobs and censuses: `DIAGNOSTIC.md` §45.  Gates: `gate-ple-conv.sh` (gate 57), the new arms of
> `gate-hc-fusions.sh` (both hc classes, the shared-expert section) and `gate-gdn-epi.sh` (its `merged` arm),
> `gate-lora-fusion.sh`, `gate-fusion-alias-copy.sh`, `gate-prefill-logits.sh`, `test-fusion-gate-beta-multiseq`,
> `check-shlib-symbols.sh`, `gate-optional-build.sh` and `validate-set.sh`.

> **PROMOTED (r437, 2026-12-05): `gdn-replay-decode-r434/` became amendments to blocks `0012`, `0011` and `0001`** —
> contributor PR #436 (`@briansp2020`): the GDN conv fold takes the r417 replay CONCAT form, the direct conv takes
> `x` as a row view of a merged qkv+z projection (qwen4exp), and up to four consecutive F32 `GET_ROWS` on one index
> tensor run as one launch.  Bit-identical everywhere it was measured; gfx1201 3-dev Qwen4 Q8_0 tg128 +2.4 % /
> MTP-3 +2.6 %, gfx1100 Qwen4 Q4_K_M tg128 +4.9 %, gfx1151 flat, prefill flat.  The PR's **part 1b** (the
> beta-sigmoid fold's second-reader relaxation) was **dropped** — it never fires on the delivery's graphs
> (`INVARIANTS.md` r437 fact 2).  The record moved whole to
> [`../archive/work/gdn-replay-decode-r434/`](../archive/work/gdn-replay-decode-r434/README.md); it is not kept here
> as a stub.  Knobs and censuses: `DIAGNOSTIC.md` §44.  Gates: `gate-lora-fusion.sh`,
> `gate-fusion-alias-copy.sh`, `gate-prefill-logits.sh` (ub 1, ub 4, merged-qkvz 3-device point),
> `test-logits-width-probe`, the MTP four-axis protocol, `llama-batched-bench -npl 1,4,8`, `check-gen-docs.sh`,
> `check-shlib-symbols.sh`, `gate-optional-build.sh`, `validate-set.sh`.

> **PROMOTED (r463, 2026-12-09): `mixed-ce-allreduce/` became an amendment to block `0016`** — the
> **cross-architecture collective module** (`libggml-multi-ar.so`), which serves a `-sm tensor` split that spans
> per-arch backend libraries with ONE launch per rank, and **DELETES r454's mixed RCCL branch** in the same change
> (its init, its bootstrap probe, its integrated-rank refusal, its FP32 wire and `GGML_CUDA_AR_MIXED_ALL_SIZES`; no
> tombstone).  Measured: 2 x R9700 9B Q8_0 module-forced **89.64** tg64 against the fused chain's **89.96**
> (-0.4 %), prefill +0.3 %, same text; the per-rank exchange (`mixedce`) stays as the FALLBACK and reads 7.80 against
> the module's 7.99 on the mixed R9700+iGPU pair.  The module is 168 KiB for one arch / 700 KiB for eleven, it is
> 0.13 % of one per-arch library, and the loader never opens it (0 references in the shipped image).  The record
> moved WHOLE to [`../archive/work/mixed-ce-allreduce/`](../archive/work/mixed-ce-allreduce/README.md) with a
> promotion banner; it is not kept here as a stub.  Knobs and censuses: `DIAGNOSTIC.md` §46; build shapes
> (`BUILDING.md`); the image's copy of the module (`CONTAINERS.md`); facts: `INVARIANTS.md` r463.

# Open WIP campaigns (index)

> **PROMOTED (r421, 2026-12-04): `adaptive-kv-stream-comparison/` became a block-`0014` amendment** (+ block
> `0012` for the loader's `LLAMA_LOAD_ANON_MLOCK` path) — the **overlapped KV stage**: a pinned `thp` mirror of a
> windowed cache's spill, a per-device ring filled one KV layer ahead by the copy engine, and the FA launcher handing
> the kernel the staged prefix, so the row fetch is a device read.  The selection rule it settled is the delivery's:
> **stage iff the graph owes no all-reduce** (a single GPU or a `-sm layer` split); under a row (`-sm tensor`) split
> the spill is read in place on every card in parallel and the stage is a measured loss, invariant across ring depth,
> mirror pinning, the address alias and all five all-reduce arms.  Measured where it applies: the dense 27B at 63 k
> reads **15.3 -> 24.7 t/s** (x16, +61 %, 88 % of resident) and 9.4 -> 12.5 / 7.8 -> 11.8 at 2 / 3 devices on the x8
> box; exact (`LLAMA_KV_STAGE=0` is KLD 0.000000, one text on every arm).  **Not shipped, both rejected by the
> maintainer on this record's measurements:** the tensor-split per-child fan-out (exact, a loss everywhere an AR is
> active) and S3-b's two-span prefill convert (−0.05 %/−0.1 %, a wash).  The record moved **whole** — the dated
> phases (`PROGRESS.md` S2-S5), the harnesses (`gpu-multi/`, `s3/`, `lm/`, `probes/`) and the travel patch — to
> [`../archive/work/adaptive-kv-stream-comparison/`](../archive/work/adaptive-kv-stream-comparison/README.md), with
> the records' relative paths fixed for the deeper location; it is not kept here as a stub.  Knobs and switches:
> `ENVIRONMENT.md` §17.0 (the ring depth and look-ahead) and `DIAGNOSTIC.md` §17.0 (the kill switch, the oracle, the
> test hooks and the loader arm).  Gates: `gate-kv-residency.sh`, `gate-prefill-logits.sh` (`--ab "LLAMA_KV_STAGE=0"`
> on a multi-device point), `gate-kv-admit.sh`, the `all` build, `check-shlib-symbols.sh` on both VMM configurations,
> `check-gpu-faults.sh`.  The wider host-allocation policy `host-memory-unification/` was subsequently promoted
> at r715 (`archive/work/host-memory-unification/`); this adaptive promotion did not activate it (the loader
> arm shipped synchronously, ring dropped).

> **Archived (2026-12-03): five finished campaigns left `wip/` in one pass**, each with no open work of its own.
> **`expert-transfer-engine/`** — the transport question is answered (bytes and first-completion latency, not
> the engine), its remaining lever is `bimodal-slab/`'s promoted S, and both parked patches are evidence, not
> candidates.  **`patch-restructure/`** — the restructure itself: the 19 LAYER blocks, the closure check now in
> `scripts/`, and the `LAYER-MAP.md` §7 block-numbering decision that `AGENTS.md` and `patches/README.md` cite.
> **`upstream-rebase-261129/`** — parked after R08, its branches deleted; kept for its trap lists and its
> measured mechanism facts.  **`upstream-rebase-261130/`** — the ping-pong ladder, carried to `A262` and then
> superseded by the r400 re-cut, which is the artifact it existed to produce.  **`upstream-rebase-r383-restructured/`**
> — closed unstarted (superseded by that same climb).  The five records are
> [`../archive/work/expert-transfer-engine/`](../archive/work/expert-transfer-engine/README.md),
> [`../archive/work/patch-restructure/`](../archive/work/patch-restructure/README.md),
> [`../archive/work/upstream-rebase-261129/`](../archive/work/upstream-rebase-261129/README.md),
> [`../archive/work/upstream-rebase-261130/`](../archive/work/upstream-rebase-261130/README.md) and
> [`../archive/work/upstream-rebase-r383-restructured/`](../archive/work/upstream-rebase-r383-restructured/README.md);
> a `wip/` path to any of them inside a record written before this date is a historical location.  None of the
> five is kept here as a stub.  **`prefill-decode-arms/` left `wip/` on 2026-12-13** for the promotion record's
> directory (`archive/work/prefill-decode-arms/artifact-r382/`): it is frozen, not finished, and the campaign it was
> kept beside (`prefill-decode-arms-v2/`) is self-contained.  It was archived for part of 2026-12-03 and put back on
> the maintainer's correction the same day (`WORKLOG.md` 261203.014); the 2026-12-13 decision supersedes that
> (`WORKLOG.md` 261213.001).

> **Promoted (r369, 2026-11-27):** `flash-next-prefill` became a **cross-cutting layer over blocks 09/10/12/15**
> — the H2D staging transport is a 1-3 buffer PIPELINE in a DERIVED slab region, with the stage-vs-gather
> decision taken from measured host exposure (the selector), the Meta (`-sm tensor`) `stage_input` transport made
> eligible, and the VMM pool's fail-soft growth.  It was the campaign's own "why is our Flash-Next prefill
> 2108-2262 t/s where other engines read 2900-3500" question, answered in two halves: the op set (~2725 t/s
> ceiling) and the transport (~10-14 %) — the transport half is what ships.  Its record moved to
> [`../archive/work/flash-next-prefill/`](../archive/work/flash-next-prefill/README.md) with the promotion's
> attribution rule, the fold's measurements and the ladder named there, and its harnesses' relative paths fixed
> for the deeper location.  Gates: the prefill-logit KLD on three points, `gate-host-pool`, `gate-kv-residency`,
> `gate-fused-probe-splits`, `gate-moe-promise`, the MTP four-axis protocol on f16 and q8_0, and the text identity
> on gfx1100/gfx1151; knobs `ENVIRONMENT.md` §31 / `DIAGNOSTIC.md` §31.  It is not an open campaign and it is not
> kept here as a stub.  Its follow-ups were `TODO` #385-#388: #385/#386 closed as the plumbing rows, #387 closed at
> r497 (the crossover belongs to the staging FORM) and **#388 closed at r501** (the tensor split consumes its staged
> slots in place -- the campaign was [`../archive/work/tensor-split-stage-overlap/`](../archive/work/tensor-split-stage-overlap/README.md)).
>
> **Promoted (r365, 2026-11-26):** `kv-admit` became a **block-16 amendment** (the server's KV admission:
> `server_slot_sched::admit`, a reply reserve of `min(n_ctx / n_parallel, n_ctx_slot())` cells, `LLAMA_SERVER_KV_ADMIT`
> as the kill switch).  It was submitted as `wip/kv-admit-r362/` by contributor PR #370 (`@briansp2020`) and never had
> a row in this index; its record moved to [`../archive/work/kv-admit/`](../archive/work/kv-admit/README.md) with the
> integration changes named there (the decision moved from a post-selection veto in `process_single_task` to the
> scheduler's injected oracle, so a refusal travels the stock defer path; the per-sequence reserve; the answer for a
> never-launched task at `terminate()`, which fixed a pre-existing SIGTERM hang; and the audio-wait slot skipped in the
> accounting and in the wake, which is what makes the wake provably spin-free) and the submitted patch kept as the
> reproduction.  Gate: `scripts/gate-kv-admit.sh` (`MANIFESTS.md` gate 46); knobs `ENVIRONMENT.md` §29 /
> `DIAGNOSTIC.md` §29.  It is not an open campaign and it is not kept here as a stub.  The Gemma4 two-sequence abort
> found while stress-testing it is `TODO` #384 (upstream's, not this delivery's).
>
> **Promoted (r363, 2026-11-26):** `kv-pool-drop` became a **block-14 amendment** (`LLAMA_KV_POOL_DROP` kill
> switch; the attendance pool drops the pool pages a batch wrote without resolving through it, so a re-prefill over
> resident cells no longer reads the previous request's K/V).  It was submitted as `wip/kv-pool-drop-r361/` by
> contributor PR #369 (`@briansp2020`) and never had a row in this index; its record moved to
> [`../archive/work/kv-pool-drop/`](../archive/work/kv-pool-drop/README.md) with the integration work named there
> (the `gate-kv-residency.sh` two-request section, because every existing arm was ONE `llama-cli` request and the
> gate was blind to the class; the sparse reference the comparison needs; the docs) and the submitted patch kept as
> the reproduction.  Gate: `scripts/gate-kv-residency.sh` (`MANIFESTS.md` gate 19); knob `DIAGNOSTIC.md` §17.1.  It
> is not an open campaign and it is not kept here as a stub.  `TODO` #378 (the two-arm server's corruption) now
> names the pool as suspect 1 for the same reason, with the closing run recorded there.
>
> **Promoted (r357, 2026-11-24):** `tool-text` became a **block-12 amendment** (`LLAMA_SERVER_TOOL_TEXT` kill switch,
> default-on; the server keeps a tool result's, a tool call's arguments' and an assistant text's special-token
> strings as TEXT).  It was submitted as `wip/tool-text/` by contributor PR #360 (`@overdoingism`) and never had a row
> in this index; its record moved to [`../archive/work/tool-text/`](../archive/work/tool-text/README.md) with the
> three integration fixes named there (the space fallback keyed on the request's media rather than the server's mmproj
> capability, the mark strip armed with the feature so the kill switch restores stock, and a detokenize-and-compare
> check on the piecewise re-tokenization), the submitted patch kept as the reproduction, and the measurements.
> Gate: `scripts/gate-tool-text.sh` (`MANIFESTS.md` gate 43); knobs `DIAGNOSTIC.md` §26; the parked redesign (tokenize
> the prompt's `is_input` parts instead of the mark scheme) is `TODO.md` #383.  It is not an open campaign and it is
> not kept here as a stub.
>
> **Promoted (r356, 2026-11-24):** `tq-hip` became **official block 17**, now block `0009` after the r383 layer
> restructure (`GGML_CUDA_TQ` kill switch, the ternary
> types on the GPU, default-on).  Its record moved to [`../archive/work/tq-hip/`](../archive/work/tq-hip/README.md)
> with the three integration changes named there (the unfused accumulation that restores the bit-identity the patch
> claimed, the TQ1_0 contiguity decline, and the restated claims), the submitted pre-fix patch kept as the
> reproduction, and the campaign's own measurements.  It is not an open campaign and it is not kept here as a stub.
> Its gate is `scripts/gate-tq.sh` (`MANIFESTS.md` gate 42); the CUDA/nvcc build it left open is `TODO` #380,
> CLOSED at r400 as out of scope for an AMD-only delivery, and the accepted limitations (`MUL_MAT_ID`, draft decoding, a non-AVX2 CPU
> reference) are in `TODO.md` and `patches/README.md` block 17.
>
> **Retired (2026-11-23):** `prefill-decode-arms-followups` is **closed** and its record moved to
> [`archive/work/prefill-decode-arms-followups/`](../archive/work/prefill-decode-arms-followups/README.md).  Its plan
> was replaced by a **clean-slate redesign** (`prefill-decode-arms-v2/`, the first row below), because the design it
> was repairing — a second context that *views* and *co-owns* the first context's cells, with the recurrent state
> copied between two memory modules — is the defect, not the platform.  Every `TODO.md` row that pointed at it
> (`#364`-`#372`, `#374`) was **retracted** on the same date, and the artifact (then `wip/prefill-decode-arms/`, now
> `archive/work/prefill-decode-arms/artifact-r382/`) is **frozen** — kept as a reproduction of the r346-r351 code,
> never a development target and never a design reference.  **It was in `wip/`
> from r383 (2026-11-29) to 2026-12-13** — first put back from `beta/` with a re-port owed, because its r382 cut no
> longer applies to the layer tree (six files conflict, the six the restructure moved code out of), and then archived
> to `archive/work/prefill-decode-arms/artifact-r382/` once v2 was the feature's only live entry; read that README's
> STATUS block first.  The new campaign is
> deliberately self-contained: its `README.md` §0 forbids reading the archived material, because an agent that
> reads it reproduces the assumptions v2 exists to delete.  It is not an open campaign and it is not kept here as a
> stub.
>
> **Retired (2026-11-20):** `prefill-transfer-overlap` **answered its question** and is closed: the window
> is real on a residency-deficient host-expert arena, and the mechanism that spends it is **two independent
> contexts on two threads**, not any host-side interleave (a rate gate, a per-gather yield and a stream
> priority were all measured neutral or worse).  The result is a Pareto win over both shipping rows (decoder
> p95 50 ms against 519-568 ms, for 11 % of the prefill the duty cycle charges 30 % for).  Its record moved to
> [`archive/work/prefill-transfer-overlap/`](../archive/work/prefill-transfer-overlap/README.md), and the
> **product work it identified is now the open campaign `prefill-decode-arms-v2/`** (the row below), which took
> its enabling patch.  It is not an open campaign and it is not kept here as a stub.
>
> **Promoted (r346, 2026-11-22):** `prefill-decode-arms` became **official block 17** (`--prefill-decode-arms`,
> `--prefill-decode-arms-mode off|on|auto`, **default OFF / opt-in only**, the maintainer's decision).  Its record
> moved to [`archive/work/prefill-decode-arms/`](../archive/work/prefill-decode-arms/README.md): the campaign
> `README.md`, the technical `HANDOVER.md`, the promotion ticket, both results files (passes 1-18) and the `arms/`
> and `runs/` instruments.  The two measured losers (`3f2768131`, `540d442a8`) are **not** in the block and are
> kept in that record only.  What ships: `patches/README.md` → block 17, `ENVIRONMENT.md` §23,
> `INVARIANTS.md` r346, `GREEDY-PURITY.md` §105, `MANIFESTS.md`'s block-17 row, `TODO` #364-#368 for the work that
> deliberately did not ship (spec decoding with the arms, the meta-aware device copy, a derived decode reserve,
> GLM5-Next, a recurrent-only memory).  It is not an open campaign and it is not kept here as a stub.
>
> **Promoted (r306, 2026-11-17):** `prefill-chunk-adaptive` is folded into **block 16** (the maintainer's decision
> at r306).  Its record moved to [`archive/work/prefill-chunk-adaptive/`](../archive/work/prefill-chunk-adaptive/README.md),
> the knob is `-ib` / `--interactive-batch-size` (`ENVIRONMENT.md` §22), the gates are 30/31, and the one open
> coverage gap it left (`TODO` #344, the host-expert shape's text) was **closed at r310**: the shape has an oracle
> again with `MOE_EXPERT_HEATMAP=load` + `ROCBLAS_USE_HIPBLASLT=0` and its altered `-b 2048 -ub 512` case reads
> identical text on the r305 and r309 builds (`INVARIANTS.md` r310,
> `benchmarks/2026-11-18-host-expert-prefill-oracle.md`).  It is not an open campaign and it is not kept here as a
> stub.
>
> **Promoted (r300, 2026-11-16):** `session-scheduling` is folded into **block 12** (the maintainer's decision:
> a new block was declined "for now"; block 12 is the campaign-remainder block and already owns the server
> prompt/idle-slot code).  Its record moved to [`archive/work/session-scheduling/`](../archive/work/session-scheduling/README.md),
> the gate is `scripts/gate-prefill-fairness.sh`, and the knobs are `ENVIRONMENT.md` §22.  Two items stay open
> in `TODO` **#338** (the fairness ratio is shape-dependent) and **#339** (block 12 now carries two features
> and should be split).  It is not an open campaign and it is not kept here as a stub.
>
> **Promoted:** `apu-expert-gtt` is now **block 16** of the delivery (r263, `v17-a691b2345-r263`); its record moved to [`archive/work/apu-expert-gtt/`](../archive/work/apu-expert-gtt/README.md) and its gate is `scripts/gate-uma-experts.sh`.  It is no longer an open campaign.
>
> **Closed (r298, 2026-11-16):** the in-place-prefill-read campaign (`TODO` #335 + #336) is **finished**: the read was
> never the carrier — a stale expert-cache ALIAS resolved a sibling ROLE's arena — and the fix is folded into blocks
> 09/10/15.  Its record moved to [`archive/work/prefill-in-place-read/`](../archive/work/prefill-in-place-read/README.md)
> (`benchmarks/2026-11-16-in-place-read-alias-role.md`, `WORKLOG.md` 261116.005, `INVARIANTS.md` r298); it is not an
> open campaign and it is not kept here as a stub.
>
> **Archived (2026-11-13):** the `4f9dfa0e3` re-base campaign (`upstream-rebase-261113`) is **complete** — the delivery is re-cut at `v17-4f9dfa0e3-r278` and has moved on since (r279/#307+#308, r280/#310, r281/#311); the campaign record's own tree values are historical and its record moved to [`archive/work/upstream-rebase-261113/`](../archive/work/upstream-rebase-261113/README.md).  It is not an open campaign and it is not kept here as a stub; what it left open is `TODO` #322-#326.

This is the index `AGENTS.md` refers to.  `wip/` holds **active exploration only** — nothing here is part
of the delivery, and nothing here may be applied to the fork without the maintainer's explicit go-ahead
(see the WIP and promotion rules in `AGENTS.md`).  Each campaign is a self-contained handover under its own
`README.md` (there is no `wip/README.md`).

**A closed or promoted campaign does not live here — not even as a redirect stub.**  Its record moves to
`archive/work/<campaign>/` and `WORKLOG.md`; the history in dated records refers to the path that was
correct at the time.  Keeping finished work under `wip/` (or leaving a "MOVED — see archive" placeholder)
makes the directory lie about what is in flight, so the stub habit is retired.  See
`archive/work/lightning-indexer-fusion/README.md` for the resolution pattern
(investigate -> fold into the owning block -> regenerate + validate -> record -> archive -> ship).

An entry below is one of exactly two things: a campaign with **work in flight**, or a **scoping note for
work not yet started** (a plan, not a result).  Both stay.  The distinction matters when tidying: a
"MOVED — archived/closed/promoted" redirect is finished work and is deleted, while an unstarted scoping
note is open work and stays.  When in doubt, look for the word MOVED at the top of the `README.md` — that
is the signature of a stub, not of a campaign.

> **Promoted (r417, 2026-12-03):** `gdn-arming-boundary` became a **block-`0012` amendment** — the GDN replay conv
> path read the recurrent cache row it stored into in the same pass, so arming a rollback depth moved the model's own
> row-0 logits (`n_rs_seq 0 -> 1`, worst maxdiff 6.40) and `gate-spec-gdn-split.sh` failed.  The fix is one line of
> policy and 11 lines of code: read the history as a copy (`build_rs(..., gathered=true)`), never the live cache view
> its declaration warns about.  Its record moved to
> [`../archive/work/gdn-arming-boundary/`](../archive/work/gdn-arming-boundary/README.md) (with the fix kept as
> `gdn-conv-history-read-isolation.patch`), it is not an open campaign and it is not kept here as a stub.  Rule:
> `GREEDY-PURITY.md` §117; facts: `INVARIANTS.md` r417 (cont.); `TODO` #423 closed.  Two findings it uncovered are
> open as `TODO` #424 (gfx1151, the campaign below) and #425 (a flaky REQUIRED offline test).

> **Closed (r418, 2026-12-03):** `gfx1151-width-purity` is **fixed, not promoted** — nothing new was cut.  The
> width dependence the campaign was opened for was not in a kernel at all: `ggml_cuda_should_use_mmvq()` carried
> upstream's RDNA3_5 row (`c7518dbec`, PR #32308) capping **Q8_0** MMVQ at `ne11 <= 6`, so on gfx1151 a dense Q8_0
> weight ran `mul_mat_vec_q` at 1..6 columns and `mul_mat_q` from 7 and a row's own logits moved with the batch width
> (worst maxdiff **1.01122** at P=1024; **2.5443** on the dense 27B, **0.796055** on the MoE 35B-A3B).  That broke
> invariant 1 at the base configuration: a `draft-mtp n_max 7` verify batch could not reproduce plain decode's text,
> and `test-recurrent-state-depth` Phase A's pass band stopped at `n_rs_seq = 5`.  The band is now uniform for RDNA3_5
> (block `0003`), which also removed a **-5.7 %** op-level / **+6.3 %** batched-throughput pessimisation at 8 columns.
> Its record moved to [`../archive/work/gfx1151-width-purity/`](../archive/work/gfx1151-width-purity/README.md) with
> the fix as `mmvq-rdna35-dense-band.patch`; it is not an open campaign and it is not kept here as a stub.  Rule:
> `GREEDY-PURITY.md` §118; facts: `INVARIANTS.md` r418; `TODO` #424 closed.  One follower is owed: the
> gfx1201/gfx1100 no-movement run (both boxes were off-limits; the branch is RDNA3_5-guarded, so it is zero by
> construction).

| directory | what | status |
|---|---|---|
| [`expert-bundles/`](expert-bundles/README.md) | **GGUF-compatible runtime expert bundles and row-aware MoE offload (Caldera-inspired)** — seeded 2027-01-01 on delivery branch `wip/expert-bundles` (code branch `wip/expert-bundles` in `~/llama.cpp`).  Adopts the useful Caldera ideas without changing GGUF on disk: bind sibling expert tables of a layer (`ffn_up_exps` + `ffn_down_exps`, gate where present) into one runtime bundle with shared residency/slots/fill/eviction/remap, lay out the runtime host tier (pinned master / host pool / GTT store) and optionally VRAM arena per expert as `[up | down]`, make decode scheduling bundle- and row-aware (dedup/row priority, whole-expert CPU-vs-PCIe decision where the opt-in CPU pool is active), and optionally add an opt-in next-layer router prediction prefetch for disk/pool-bound shapes.  Static co-activation clustering/reordering and a new pack format are out of scope.  `PLAN.md` = stages 0–7 (baseline first); `MEASUREMENTS.md` = scoreboard; `HANDOVER.md` = cold-start prompt; `backup-session.sh` = per-session patch-set export to `patches/` plus commit/push of the campaign branch and the personal fork branch.  Nothing here is in `patches/`, nothing is applied by `apply-all.sh`, no block is proposed. | **PARKED (2027-01-01, maintainer decision) — campaign record merged into `main`; NOT promoted/folded into the delivery** (no block, patch, env, option or release change; `patches/` is the campaign backup only).  Stages 0–5 complete; Stage 6 (`MOE_EXPERT_PREDICT*` default-OFF next-layer prediction lookahead diagnostics, temporal/heat predictors) complete and CLOSED as neutral/vacuous to regressive on the spill arms (`MEASUREMENTS.md` §3f; drop/no-fold candidate).  Code stays on the personal-fork campaign branch `wip/expert-bundles` @ `d4ea115b7` tree `6e9e6740d129a60daf711012b29180dedae0a7d0` (r731/r732 base; not merged into the delivery).  The concept needs a rethink before any promotion attempt; re-open/rebase and reconsider the mechanism before Stage 7 validation/fold/archive.** |

| [`fp8-support/`](fp8-support/README.md) | native FP8 E4M3 for RDNA4 — an FP8 **weight type** (`GGML_TYPE_F8_E4M3`), the WMMA GEMM, and the HF `safetensors` conversion path (`TODO` **#472**, re-issued 2026-12-13; the old `#116` was deleted from `TODO.md` on 2026-12-11 with no record) | PARKED (2026-09-26; handle re-issued 2026-12-13) — **not dead, just low priority** — rebased and building, fully RDNA4-gated, but **gate 2 failed** (the fp8 4B is 0.69x Q8_0 where cllm had 1.16x, because the delivery's MMB/GEMM work made Q8_0 +32 % and the fp8 WMMA path did not follow).  Resume actions are in `PLAN.md`.  Not closed — paused behind the delivery work |
| [`rdna3-prefill-270102/`](rdna3-prefill-270102/README.md) | **closing the residual long-prefill gap on RDNA3 / 7900 XTX (gfx1100) after issue #719 and the PCIe clarification** — seeded 2027-01-02 on delivery r745 (`v20-2836c22f3-r745`, tree `41253b24fa0e30aa77cf01f96af8065b3056202e`).  The seed matched the 32K NemoChonk MXFP4 prompt on gfx1100 (2,470 t/s) and gfx1201 (2,826 t/s) and profiled both: the earlier ~3,750 R9700 reading was largely PCIe5 x16 host-expert streaming (an apples-to-apples 24 GiB / PCIe5 x8 RDNA4 arm reads ~2,850 t/s), while the remaining ~14 % is spread across sparse attention partial-mask scalar VKQ (`flash_attn_ext_f16`, 1.91x), gfx11 GDN KKT/scan (1.86x aggregate), dense `mmb_q80` (1.67x, wholesale RDNA4 rewrite port refuted: 2,840 -> 3,043 ms), routed MXFP4/tail tiling, FWHT DPP candidate, GDN tail-prefill grouping and host staging (`moe_cache_stage_kernel` ~2.3-2.6 s, 156 GB host fills).  `MEASUREMENTS.md` = seed profile/commands/failed experiment/budget; `PLAN.md` = stages 0-7 (baseline/harness, knob/staging analysis, bit-identical micro-fixes, sparse attention, GDN, indexer, host staging, validation/fold); `HANDOVER.md` = cold-start brief; `tools/profile_kernel_summary.py` + `results/r745-32k-kernel-compare.tsv` = profile seed.  Nothing here is in `patches/`, nothing is applied by `apply-all.sh`, no block or `TODO` is proposed. | **OPEN — docs-only campaign seed (2027-01-02); no code branch yet, no delivery change.**  Target: earn back the ~1.9 s matched kernel gap toward the ~2,850 t/s apples-to-apples point, plus reduce the host-staging term independently; every code item stays WIP until validated and approved by the maintainer. |
| [`rdna4-decode-survey/`](rdna4-decode-survey/README.md) | **a backlog of independently derived decode items**, seeded 2026-12-08 by *reading* an independent RDNA4 fork (branch `qwen4-decode`, 65 commits by one author, 43 files / +8348, on an upstream 50 commits ahead of our base).  The fork targets the two families the delivery already ships work on (Inkling 2, qwen4exp) and shares nothing with us, so its *questions* are inheritable and its *code* is not: the maintainer's rule (2026-12-08) is **inspiration, never a source**.  Ten items in three tiers.  **Instruments:** `I1` a whole-graph CPU-reference *value* oracle per fused pattern (we add 5 `test-backend-ops` structs against its 17; `GREEDY-PURITY.md` §116 says a census proves a fusion RAN, not what it COMPUTED); `I2` a recorded, diffable fusion-liveness census table over the delivery's 74 `GGML_CUDA_{FUSE,DISABLE}_*` switches; `I6` one family `_OFF` expression so an A/B arm or a bisect need not name 74; `I8` a long-prompt graph-update robustness arm at depth (the fork hit a `hipGraphExecUpdate` fault inside `libamdhip64` on ROCm 7.2.4 and stopped capturing multi-token graphs — we run 10.2/10.1 and capture them **by design**).  **Fusion/launch exploration:** `I3` Inkling 2 — rank the remaining per-token launches *before* folding anything, which is where the headroom is (block `0011` ships three; the fork's cluster goes ~3.6k -> ~1.2k kernels a token); `I7` re-derive the RDNA4 small-K matvec table at the shapes our own fusions now create, band-uniform per §118; `I9` the qwen4exp QSA k-pool write chain, whose real oracle is byte-identical *pool contents* and whose trap is hipcc folding the f16 rotation conversion (`~1 in 2.5k` keys, one ulp); `I10` a MoE layer census that most likely closes as "already done in a different shape" by r441's shared-expert fold.  **Decisions:** `I4` the **QSA dense-decode crossover** — the delivery already ships sparse attention at head 256 on RDNA4 (its own `qwen4exp_qsa_sparse` path, default on, with the fused `INDEXER_SCORE`/`INDEXER_TOPK` kernels behind it), so the stale thing is the **policy over it**: `qsa_dense_decode_until` pins gfx1201 to dense at *every* depth (`gfx1151 -> 32K`, else `1<<62`) from a constant measured **2026-09-07**, and the gfx1151 arm of that same table was already revised 64K -> 32K when the derived indexer cache landed; both sides have been reworked since a flat ~8 % gap was recorded, it was measured on 3x R9700 only, and a gap that is flat in depth is a per-step constant (exactly what a per-step kernel win on either side moves), so the item re-runs the crossover in the original comparable shape on 1/2/3 devices and the change it might produce is **one constant plus its record** — while the upstream GCN tile-sparse arm's RDNA-inertness is a reachability/purity doctrine (`TODO` #409) and a *different* question, not evidence about speed; `I5` the long-context relative-position-bias chain's compute-buffer reservation, priced in our own slab model, allocator-side saving preferred over a new ggml op | **OPEN — a scoping campaign: nothing in `patches/`, nothing applied, no block proposed, no `TODO` handle taken** (the record is the directory, as for `prefill-decode-arms-v2/`).  `README.md` = the method and the refusals (bit-exact or gated-and-priced; a census always; a kill switch that only turns things off; an oracle declared before the code).  `SOURCE.md` = the reading itself: what the fork is, its per-commit discipline, the mechanisms it claims as a **reading index only**, the six mechanisms we independently already ship (its q8_1 cross-matmul cache; the hc mix q8_1+dp4a rounding, where its f32 arm measured *worse* than unfused and ours already rounds; the `mul_mat_vec_f` 256-block grid pad, which our `ggml_cuda_grid_stall_pad` already covers more broadly; the RDNA4 mmvq shape rules; the depth-mix/loop-controller fusions; per-arch gating), and the five things that do **not** transfer (its two numeric-moving fusions, its relaxed test tolerance, a new ggml op with no capability gate, a runtime-bug workaround taken as a design, its own vocabulary for a graph our builder does not produce).  `ITEMS.md` = the register, each item with its Step 1 measurement, its oracle and its definition of done.  **Two deliberate non-actions:** the fork's base is 50 upstream commits ahead and the survey surfaced an allocator interaction that will matter at the next climb — the maintainer's call is that **the next re-base campaign owns it**, and this campaign only supplies `I2` so a re-base can *see* that class at all; and no number in the fork is a delivery result (its base, its box, its arches and its first commit's numerics all differ) |
| [`server-prefill-ttft-srtf-r735/`](server-prefill-ttft-srtf-r735/README.md) | **`llama-server` concurrent prefill TTFT scheduler (SRTF completion-first budget, completion-step duty exemption, descending-`wait_steps` anti-starvation, and opt-in checkpoint tail-cut skip)**, rebased cleanly onto `v20-2836c22f3-r735` (target fold blocks `0016`+`0019`+`0018`, 4 files, 0 hub headers, disjoint from `#713`, `LLAMA_SERVER_PREFILL_SRTF=0` kill-switch restores exact `r735` path). Cross-family final sign-off PASS (`0/0/0/0`); `check-system-headers.py` RC=0 (3,400 lines, 0 violations); Windows 3-toolchain offline Release 0 warnings (`435/435` RC=0 across Clang++/Scalar/MSVC, `16x3=48/48` `--falsify-ttft-*` RC=1); ROCm `gfx1201` build `llama-server-impl.dll` only (`1==1` warning, +0 delta); dual-R9700 silicon (`c=4`, `n=256`, 10/10 Toolhelp32-verified): `M4b-1` (`2x IQ3_S -sm tensor`, `4x2K`) `SRTF1` med `-17.7%` / max `-18.5%` / wall `-8.9%` / span `-9.3%` / agg dec sum `200.88 -> 205.31`, `SRTF1_SKIP` min `-47.4%` / med `-27.6%` / max `-21.1%` / wall `-4.8%` / agg dec sum `-13.6%`, `SRTF1_ctxcp0` (`-ctxcp 0` tested on `M4b-1` only) med `-39.7%` / wall `-11.2%` / agg dec sum `-7.3%`; `M4b-2` (`2x Q4_K_M -sm layer`, `4x2K`) `SRTF1` max `-30.8%` / wall `-2.5%` / agg dec sum `-6.8%`, `SRTF1_SKIP` min `-48.7%` / med `-42.1%` / max `-44.4%` / wall `-14.5%` / span `-14.8%` / agg dec sum `-3.6%` (4x256 full); anti-starvation (`1x4096 + 3x512`) `SRTF1_SKIP` short `-19.3%` / long `-16.9%` / wall `-7.2%` / span `-8.1%` / agg dec sum `+2.96%` (0 deadlocks, long-request decode `56.17 -> 56.14 t/s`; default `SRTF1` keeping checkpoint tail cut trades short-3 median `+83.94%` [all-4 median `+97.4%`] for long `max -11.3%`, span `-3.4%`, and agg dec sum `+20.0%`). Batch-order shifts change per-request `text_sha256` across arms. | **PROPOSED (PR-13 submission, `LLAMA_SERVER_PREFILL_SRTF=0` kill-switch, `SKIP_TAIL=0` default; Windows-only host & R9700 silicon)** |


**Absorbed (2026-12-19).**  `ple-residency/` left `wip/`: its row-granular PLE store, measurements and
read-ahead lessons were integrated into [`load-lazy-mode-unification/`](../archive/work/load-lazy-mode-unification/README.md)
§2.5/W3 as the fundamental unit of the unified PLE management system, and its record/patches/tools moved to
[`../archive/work/ple-residency/`](../archive/work/ple-residency/README.md) (reference only; its r229 patches
are not applied — port the design to the current tree).  The park reason was revisited: the unresolved
lookahead runway and r230's whole-table `mlock` pin that dominated it are both obsolete now that
`--lazy-mode mlock`/`mlockr` are deprecated/removed.  See `WORKLOG.md` 261219.035.

**Shipped (2026-12-10, r467) — `mixed-split-boundary/` is no longer a campaign: it is blocks `0001` and `0016`.**
The buft name, the arch-probe line and the loader's device order are `0001`; the rank-stream bracket, the
cross-library copy fix, the shared `ce` single-exchange form, the module's arch decline and the ABI-2
sequence-parallel serve are `0016`.  The register closed empty, the record moved to
[`../archive/work/mixed-split-boundary/`](../archive/work/mixed-split-boundary/README.md), and its two gates
(`gate-module-decline.sh`, `gate-module-bytes.sh`) live in `scripts/` from that release on.  Note that the campaign's
own `TODO` numbers (`#461`-`#466`) are CAMPAIGN handles: `#464` was re-issued in the delivery as the
`gate-fusion-alias-copy.sh` KLD item at r465, so read a campaign `#46x` as a campaign handle, not a delivery one.
Read the promotion's measurements, the parity table and the mapping argument in `patches/README.md` -> *261210.001
amendment*.

**Shipped (2026-11-29, r379) — `state-stage-per-device/` is no longer a campaign: it is blocks `0009` / `0012` /
`0014`.**  The split plan and the appended iface member are block 09, the per-device packed pinned state stage and
its census are block 12, and the `d2h:` census is block 14; the record moved to
[`../archive/work/state-stage-per-device/`](../archive/work/state-stage-per-device/README.md).  It came out of
contributor PR #375 (a `reported` row in `CONTRIBUTORS.md`), and the review round that shipped it found a real
latent bug in the bargain (a mid-row window wrote the wrong rows — `INVARIANTS.md` r379).

**Closed (2026-11-09 — issue #281 resolved and the campaign archived; superseded in r262, artifact archived in
r285).**  Its two halves are both delivered: `A` (the *buffered* coalesced prefill read,
`MOE_HOST_POOL_STAGE_SPAN` no longer gated on `MOE_HOST_POOL_DIO`) shipped as a **block-12 amendment in r232**,
and `B` (the fill source) was staged as an **optional artifact** — +38 % *on top of* `A` and −41 % on its own, a
page-cache-headroom bet that could not be a default.  **`B` is no longer an artifact:** r262 promoted the wider
question into the delivery as `MOE_HOST_POOL_TRANSPORT` / `--load-mode buffered|auto` (`TODO` #306 retired), so
the artifact lost its premise and was archived at r285 (`TODO` #324) —
[`archive/work/host-pool-fill-src/`](../archive/work/host-pool-fill-src/README.md) keeps its cut and the r241
numbers.  The campaign record is
[`archive/work/host-pool-fill-transport/`](../archive/work/host-pool-fill-transport/README.md).

**Closed (2026-11-07, r234 — `TODO` #271 resolved and #272 closed; one visibility line ships).**  The
prefill expert transport's two questions, measured on 1 x R9700 (gpu0, a Gen5 **x8** slot) with the
Flash-Next mirror/pinned configs:
[`archive/work/host-expert-transport/RESOLUTION.md`](../archive/work/host-expert-transport/RESOLUTION.md).
**#271**: the 50 declined tables are a *transient, designed* state (the prefill's compute layout takes the
slab chunks their arenas lived in; the drop re-arms them before decode) and the fallback is **free** —
1826 t/s declined against 1824 t/s staged, because the scheduler's own upload is one bulk copy on the
same copy stream.  Both "fixes" are worse (staging them through the pinned tier's kernel: **-10 %**;
one bulk copy each: ±0 %), so what shipped is the decision line + the census split.  **#272**: the
archived band's **upper edge does not exist** on the current tree (the copy-engine arm beat the gather in
4/4 runs at `-ub 8192` and ties at 16384; the gather still wins by 20 % at 2048), and the "8192 stall" is
the box's **period-2 bimodality** (identical runs 1873/2177/1865/2180 t/s, amplitude 16 %, cause
unidentified; `GGML_SCHED_STAGE_SLOTS=16` changes nothing).  On the **pinned** tier the shipped staging
kernel is the slowest engine (+12.8 % for not staging at all, -16 % for forcing the gather) — recorded,
**not defaulted**: the winning arms are bimodal, the 2048-5120 crossover is unmeasured, and the ranking is
tier-shaped.  Every arm is now documented with its prefill effect in `ENVIRONMENT.md`.

**Closed (2026-11-06, `soar`, second pass — `TODO` #276, #277 and #278; nothing ships, no stub created).**  On the
3 × R9700 box (three PCIe 5.0 x16 links, the **canonical** prior `6195152358e1…`, tree `622d017f…` = r229) the three
transport handles closed together:
[`archive/work/host-expert-parity/RESULTS-2026-11-06-soar.md`](../archive/work/host-expert-parity/RESULTS-2026-11-06-soar.md).

* **#276 (the demote's copy submission) — unreachable by construction.**  PR #267's hazard needs a small pinned copy
  *and* a paired all-reduce; the delivery never has both.  On `-sm tensor` — the only layout with an intra-token
  all-reduce (`all-reduce: … RCCL ring` in the log) — the demote declines **100 %** of offers, `0 demoted /
  14 480 geometry (structural)`, because a split table has no contiguous pool image (`t.n_slices != 0`); on
  `-sm layer`, where it does fire (**7 862** copies, 4 771.4 MiB), there is no all-reduce to poison.  Re-entry: only
  if the demote is ever extended to a split table (a strided 2-D D2H — r113 measured that class as a 2× decode loss).
* **#277 (precopy) — retired with it**, by its own condition ("only if #276 leaves a residual on a multi-device arm").
* **#278 (the arena across a decode→prefill transition) — measured, not worth a code change.**  The drop is real:
  Flash-Next, one GPU, `-c 204800 -ub 6144` gives 3 `moe_cache_evict_slab_range` events (1 062 MiB) and one
  `re-armed 12 stood-down expert-cache tables`.  The cost is bounded by the evicted bytes — 37-56 ms, i.e.
  **≤0.2-1.2 % of the prompt** — and invisible where it matters: three identical 4 096-token rows measure the
  post-transition one **+15.8 %** over its predecessor.  On the 3-GPU `-sm tensor` field shape there are **zero**
  events.  The cheap reproduction is **Q8_0** 35B-A3B (2 events, 380 MiB, `re-armed 3 stood-down` twice, the
  post-transition row **+2.0 %**) — `Q4_K_M` cannot show it, because its whole set is 18 662 MiB, the arena clamps
  at `n_experts` and its priming pass reserves the work region at the width the real prefills need; that clamp is
  the trap to know.  Re-entry: an arena *exactly* slab-full with short (≤4k) prompts, or the 56 GiB rig measured
  directly.

**The closes correct the r228 frame** (`PR-267-REMAINDER.md` §3.0/§3): 0003b is not "the field prefill's main
residual" — that residual at `auto` is the near-mirror **miss path**, which `SINK=0` already takes.  What remains of
the PR is `#279` (narrow-2, an A/B), `#280` (the crossover table + P0.2/P0.3's DIO-buffered and span-reach pairs) and
the handle-less touch sweep.  No delivery change, `release.json` and `patches/` untouched.

**Closed (2026-11-07, `radix` + `soar` — `TODO` #280 and #279; nothing ships, no stub created).**
[`archive/work/host-expert-parity/RESULTS-2026-11-07-radix.md`](../archive/work/host-expert-parity/RESULTS-2026-11-07-radix.md) is the
crossover table (mirror 83.8 t/s / 1 895 prefill at 46.8 GiB pinned, `auto` 97.9 % 75.6 / 1 431, `-lme 44`
93.8 % 76.2 / 735, `-lme 36` 76.8 % 76.1 / 1 037 — **decode-parity down to 77 %, prefill-parity nowhere**) and
it shipped its own defect (the band-transition tail: the pool's re-layout fill order, r231).
[`archive/work/host-expert-parity/RESULTS-2026-11-07-narrow2.md`](../archive/work/host-expert-parity/RESULTS-2026-11-07-narrow2.md) closes the
last PR #267 mechanism: **#279 (0003a, the narrow-2 `cudaMalloc` preference) is a measured "do not implement"**.
The pin's eviction branch is **unreachable on every shipping shape** — the pin's VA spare *is* the draft context's
own reserve (kv + compute + slack) minus the headroom, because the MoE preflight skips `slab_extend` at the
priming sizing, so it exceeds the compute region by construction (four probes on two boxes, all `unmapped VA
spare`); forced with `GGML_CUDA_SLAB_RESERVE_MIB`, the eviction is bounded by the region and **re-absorbed**
(identical final arena MiB, identical decode hit rate, decode/prefill within noise across six interleaved arms);
and the preference cannot avoid it — its fallback eats the free VRAM its own guard checks, so the pin is retried
13 ms later with the same eviction, while a latched version would spend the evicted bytes of cushion permanently
to save one ~20 ms re-fill.  The reference implementation is kept as a diff beside the record and is **not** an
`optional/` artifact (it is inert by arithmetic on any hardware, not merely unvalidated here).  What remains of
PR #267 is the handle-less `MOE_EXPERT_CACHE_TOUCH` sweep and the policy half in `host-expert-coverage/`.
`release.json`, `patches/` and the fork branch are untouched (still r231).

**The same day's fifth pass closed the campaign's LAST open item — PLAN P1.3** — and with it the PR's 0002
([`archive/work/host-expert-parity/RESULTS-2026-11-07-touch.md`](../archive/work/host-expert-parity/RESULTS-2026-11-07-touch.md)).
`MOE_EXPERT_CACHE_TOUCH=3` damps churn exactly as PR 0008 claimed (**-17.3 %/-18.3 %** demotions, **-27 %** sink
uses) and buys nothing measurable: decode **+1.3 to +2.2 %** at 93.8 % coverage over six interleaved reps (inside
this box's spread), prefill flat, for **0.78/0.81 pt** of arena hit rate and **+35 %** cold-served misses, so the
**default stays 2** and the knob is documented with its trade.  **Sparse registration (0002) closes as not needed**:
the cold path it would have registered for is live in the tier itself and served **3.27-4.58 %** of all reaches
(15 147-21 206 misses) with **zero** declines.  Text identical across the knob (`0e3ed3d279f6`).  **The campaign
therefore has no open measurement left** — every mechanism in PR #267 now has a verdict, and the only outstanding
thing is the external close of the PR itself (posted as *integrated rather than merged*).

**ARCHIVED (2026-11-07) — `wip/host-expert-parity/` moved to
[`archive/work/host-expert-parity/`](../archive/work/host-expert-parity/README.md), and PR #267 is CLOSED as
*integrated rather than merged*.**  The five measurement passes, the per-patch verdicts and the arm harnesses went
with it; there is no stub here and nothing of the campaign is in flight.  Every patch of the PR has a verdict
(0001/0005/0010 absorbed, superseded or rejected with a number; 0002 closed as not needed; 0003a/0003b/0004/0006/0007
closed by measurement or construction; 0008 measured with its default unchanged; 0009's policy half lives in
`host-expert-coverage/`).  The status reply is
[PR #267 comment 6707697957](https://github.com/stew675/llama-cpp-rdna-boosts/pull/267#issuecomment-6707697957).

**Opened (2026-11-06, r224 tree) — `host-expert-parity/` (now `archive/work/host-expert-parity/`)**, the two questions the r224 promotion left.  (1) **Parity on a fast host link:** r224's demote economics were measured on a box whose link its own calibration puts at ~26 GB/s; `radix` (Ryzen 7 9800X3D, 93 GiB, one R9700) negotiates **PCIe 5.0 x16** (`32.0 GT/s`, width 16) and is much closer to `briansp2020`'s rig, so the exchange rate, the break-even reuse and the mirror-vs-partial gap are re-measured rather than inherited — and on this box (86 GiB available) `-lme auto` mirrors, so every parity question lives inside the `archive/work/bench-56gb/` 56 GiB rig, which *is* the "middle band" the r224 fill-mode code's own comment calls unmeasured.  (2) **PR #267's remainder:** the per-patch re-assessment is in its `PR-267-REMAINDER.md` — 0001/0005 absorbed, 0010 rejected with a number (a bounce-ring cap costs 8-25 % of prefill, and r224's span coalescing addresses its premise instead), 0009's registration half moot and its policy half owned by `host-expert-coverage/`, and four mechanisms still open as `TODO` #276-#278/#279 with #280 as the measurement.  Two reproducibility gaps found while opening it: the frozen heat prior the record quotes (`sha256 6195152358e1…`) is **not on this box** (the model-dir sidecar is mode 644 and hashes `a07822d3…`), and no prefill-logit base here matches the r224 tip (they are r191-era, `50d9e90ee` / `561696677`), so both must be re-frozen/re-recorded before any number is comparable.  No delivery change.

**Opened (2026-11-05, block 15 tip `790686b53`) - three host-expert campaigns and one rig, from reproducing
`briansp2020`'s 56 GB-container numbers**
([PR #267 comment](https://github.com/stew675/llama-cpp-rdna-boosts/pull/267#issuecomment-6644149816); the config
handed back is `archive/work/bench-56gb/runme-56gb-mirror.sh`; **one of the three has since closed**
([`archive/work/host-expert-mirror/`](../archive/work/host-expert-mirror/RESOLUTION.md), 2026-11-05 -- the
transport question was measured and capped, `WORKLOG.md` 261105.008)).  The measured base is
[`bench-56gb/RESULTS.md`](../archive/work/bench-56gb/RESULTS.md): host expert set 46.84 GiB, so the budget that buys a mirror is
`-lme 47`; a mirror gives 78.5 t/s decode and 1802 t/s prefill with **0 MiB of drive reads**, against his 82.7 /
1949, and every partial tier measured is a cliff (97.7 % coverage costs 25 % of the first prefill, 92.4 % costs
half of it).  The tier's own campaign is archived and its shape questions are answered, so what came back is
policy (`host-expert-coverage/`) and the split
(`host-expert-split/`).  The KV pool's share of the same session went into
[`kv-residency-cleanup/` §2.4](../archive/work/kv-residency-cleanup/README.md) (a **4.27 %** hit rate at `-c 204800`, to be
reconciled with A17's 86.0 % at 102 800 before any default moves) rather than a new campaign, because that one
already owns the pool-size policy.  Cross-arm numbers land in `ENVIRONMENT.md` and `INVARIANTS.md` when the code
lands, not before.

**Retired (2026-11-04, r213 audit) — two campaigns left `wip/` for `archive/work/`, and four `TODO` items retired with
them.**  `host-pool-speed/` is
[`archive/work/host-pool-speed/`](../archive/work/host-pool-speed/RESOLUTION.md): its results shipped in r207 and its
remaining tier question was answered by its own successor, so `archive/work/host-expert-eager-push/` **subsumed and
obsoleted** it — which also killed the two items that existed only to make its `push` transport viable (`TODO` #137,
#138), while #139 (closed by r211) and #140 (the read-ahead, **built and measured as a loss in both bands**) went with
it.  `no-xnack-and-avalon/` (never in the table above — an analysis note, not a campaign) is
[`archive/work/no-xnack-and-avalon/`](../archive/work/no-xnack-and-avalon/RESOLUTION.md): the question is answered, the
techniques it recommended are shipped or superseded, and the mode it was written against (`--host-experts window`)
never shipped.  Both archived directories carry a `RESOLUTION.md`; no stub was left here.  `TODO` #131/#132/#133/#136
stay open (they describe the **shipped** modes) with their record paths repointed at the archive.  See `WORKLOG.md`
261104.005.

**Promoted (r224, 2026-11-06, block 12) — `host-expert-split/`**, now
[`archive/work/host-expert-split/`](../archive/work/host-expert-split/HANDOVER.md).  Three things shipped from it: the
pool's content is ranked by the **DECODE** counter (`MOE_HOST_POOL_RANK=decode`, `combined` = the parallel-slot
workaround, `TODO` #275), an admitted miss **demotes** its arena victim into in-budget pool headroom
(`MOE_HOST_POOL_SINK=1`), and the prefill's per-expert `O_DIRECT` reads are **coalesced** into one read per run of
missing experts (`MOE_HOST_POOL_STAGE_SPAN=1`, prefill **+81 % at `-lme` 12, +14 % at 36`).  Two findings went with it
as `INVARIANTS.md` facts: the heat prior is an **adaptive measurement input** (a writable map learns the benchmark
prompt, so the frozen real-world map is the reference and the campaign's original "+21.7 %" was prior leakage), and
every ggml `INFO` counter line needs **`-lv 4`**.  A third outcome was a bug fix, not a feature: the exit-time heat
flush ran after the tables were dropped, so a run shorter than the 60 s debounce rewrote a curated map as a 32-byte
stub.  No stub was left in `wip/`; the record moved whole.  See `WORKLOG.md` 261106.012 and the r224 entry.

**Promoted (r209, 2026-11-03, blocks 09/11/12/15).**  PR #269 (`@overdoingism`, `wip/windows-host-memory/`) was
folded into the blocks that own each concern and shipped as **`v16-6050b467c-r209`**: the WDDM free-VRAM figure
behind `cudaMemGetInfo` (`GGML_CUDA_WDDM_FREE`, block 09, with the new `ggml-cuda/wddm-mem.cu`), the Windows
working-set release in `llama_mmap::unmap_fragment` (block 09, so `LLAMA_LOAD_RELEASE_MMAP` stops being a no-op
there), `GlobalMemoryStatusEx` as the available-RAM figure for the host pool's fill mode and both RAM ceilings
(blocks 12 and 15), and the qwen4exp PLE prefetch through `llama_prefetch_rows` (block 11).  It is **Windows-only
and provably inert on Linux**: the four changed TUs preprocess to identical token streams apart from
`__FILE__`/`__LINE__`, the one header edit is inside `#if defined(_WIN32)`, and the new `.cu` is an empty TU
elsewhere -- which is why it could ship with coherence text byte-identical to r208 (1 GPU `897 a77fa8c1107a`, 3 GPU
`964 eab86065e67e`), prefill-logit KLD 0.000000 / 100.000 %, per-block 4/4 and no GPU faults.  **The Windows arms
are the submitter's numbers** (one R9700, one model, one run per arm; the exact four-commit combination was never
built by them either, commits 3+4 were measured together, and commit 1 is ~2 t/s *slower* on their headless card);
the re-entry conditions are in [`../archive/work/windows-host-memory/RESOLUTION.md`](../archive/work/windows-host-memory/RESOLUTION.md).
The campaign directory moved there with a `RESOLUTION.md` and no stub was left.  See `WORKLOG.md` 261103.014.

**Promoted (r301, 2026-11-17, block 16).**  `prefill-duty-cycle/` left `wip/` for
[`archive/work/prefill-duty-cycle/`](../archive/work/prefill-duty-cycle/README.md) and ships as the **new
official block `0016`**, together with the r300 fair-share prompt admission that block 12 had been carrying as an
amendment (`TODO` #339: the maintainer deferred that structure call to this session, which chose `0016` over a
`03xx` because the policy is settled and gated).  `LLAMA_SERVER_PREFILL_DUTY` is **default 16**: up to `K-1`
decode-only steps before a prefill step, and the burst is capped in TIME by the last prefill step's own measured
duration, which is what makes one number safe across shapes whose per-step fixed cost spans 2 ms to 196 ms.  The
same session closed `TODO` #338 (the fairness gate's ratio bound is now derived from the short prompt's own
measured step count and per-step cost, and the attendance-pool arm's "2.6x against a 5.7x ceiling" was shown to
be the pool's 1.30x per-step read with the short prompt admitted on its first step, not a scheduler defect).
`v17-4f9dfa0e3-r301`; record `WORKLOG.md` 261117.001.

**Shipped (2026-10-26, r149, block 09 — `TODO #107` closed).**  `graph-replay-placement/` left `wip/` for
[`archive/work/graph-replay-placement/`](../archive/work/graph-replay-placement/README.md) and its fix
shipped: the graph-cache key now carries the subgraph's weight identity, so a split graph's per-layer
subgraphs stop sharing one entry and decode replays.  **+13.5 %** on 2x R9700 x8 Flash-Next IQ4_NL
`-sm tensor -ncmoe 48` (37.7 -> 42.8 t/s), +12.0 % on the same shape at 3 devices, +1.4-2.0 % with a
`draft-mtp` draft, flat on 1/2/3-device dense, `-sm layer` and `llama-bench tg128`; a 3-device
tensor-split **dense plain** decode still loses 6-9 % (carried as `TODO #109`, with the
`GGML_CUDA_ALLREDUCE=internal` lead).  The campaign record — including the assessment of
`briansp2020`'s PR #230, which found the diagnosis, and the reasoning for dropping its identity-free
compare half — is [`archive/work/graph-replay-keys/`](../archive/work/graph-replay-keys/README.md).
  **r158** then removed that compare's *cost* without touching what it compares (in-place compare over a
  source-packed store; the graph key built once per call), and declined the identity-free compare a second
  time when the submitter re-offered it as an opt-in: `archive/work/graph-replay-keys/README.md` §6,
  `benchmarks/2026-10-27-graph-replay-props.md`.

**Retired (2026-10-26, r144 — `TODO #36`, no delivery feature).**  `moe-cpu-overlap/` left `wip/` for
[`archive/work/moe-cpu-overlap/`](../archive/work/moe-cpu-overlap/RESOLUTION.md) at the maintainer's call:
O0 (the campaign's own gate, "< 20 % of the token, park it") measured the MoE miss traffic at **0.1-0.4 %
of a decode token** at the delivered arena (2x R9700 x8 + Flash-Next IQ4_NL, `-ncmoe 48`, 85 % residency,
2000-token decode) and **7 %** at the 2 048 MiB/device floor — 3.3 vs 55 MiB/token of H2D, i.e. 0.12 ms to
2.0 ms of a 28.4 ms token — so a CPU worker computing the cold experts beside the GPU would recover ~1 %,
for a change that must break graph capture at every `MUL_MAT_ID` and mix CPU numerics into the layer.  The
item was **retired outright, not parked**, and the CPU/GPU overlap was not implemented.  The profile's own
findings became `TODO #107` (above) and shipped as two r144 diagnostics (the cache's traffic-report
denominator and the `GGML_CUDA_GRAPH_TRACE` graph-call census).  Evidence:
[`archive/work/moe-cpu-overlap/FINDINGS-2026-10-26.md`](../archive/work/moe-cpu-overlap/FINDINGS-2026-10-26.md).
**Addendum (2026-10-29):** a copy of that campaign's `README.md` is kept back **in `wip/moe-cpu-overlap/`**
on the maintainer's instruction — it is there as the record that this was investigated and rejected, so it is
not re-investigated.  It is listed in the table above as RETAINED; it is the one intentional exception to the
"no finished campaign in `wip/`, not even a stub" rule, and a future `wip/` audit must not delete it.
**Reopened (2026-12-25, r642, PR #645):** the campaign is active again.  Contributor PR #645 landed an
opt-in, default-OFF implementation of the CPU-miss pool overlay in blocks `0001` + `0012` + `0016`
(`MOE_CPU_MISS_POOL`, gate 87 `scripts/gate-moe-cpu-pool.sh`, docs §69, `GREEDY-PURITY.md` §130,
`INVARIANTS.md` r642, `benchmarks/2026-12-25-pr645-moe-cpu-miss-pool.md`, submission preserved in
`archive/work/pr-645-moe-cpu-miss-pool-r635/`).  The README carries the implementation status and the
remaining auto-policy/graph/fault/concurrency/long-context work; the directory is no longer byte-identical
to the archived record.  Do not delete it and do not propose default-on until those items land.

**Closed (r501, 2026-12-12).**  `tensor-split-stage-overlap/` -- the Meta (tensor-split) staged transport's drain
-- is done and moved to [`archive/work/tensor-split-stage-overlap/`](../archive/work/tensor-split-stage-overlap/README.md):
the split now consumes its staged slots **in place** through the expert cache's identity view of the table
(`moe_cache_pass_view`, block `0012`), after the finding that the drain and its guard were scoped inside the meta
backend's `needs_rebuild` block and therefore ended before the launches they protect.  Measured +1.5 % / +2.9 % at
40 / 60 % coverage, crossover unmoved (≈62.7 µs), the fill-ahead half closed at 0.0 %; gate
`scripts/gate-stage-keepup.sh` section G.  `TODO` #388 retired.  See `WORKLOG.md` 261212.017 and
`INVARIANTS.md` r501.

**Shipped (r138, 2026-10-25, no block renumbered — the whole set re-based).**  The campaign record (it never
needed a `wip/` staging area: it ran as one session against the released chain) is
[`archive/work/rebase-2026-10b/`](../archive/work/rebase-2026-10b/README.md): the 15-block set was
replayed from `3f03b1772` (2026-10-24) onto **`6050b467c`** (2026-10-25, 21 upstream commits) and shipped as
**`v15-6050b467c-r138`**.  It is small but semantic: upstream #29948's fused FFN gate/up+GLU MMQ duplicates
block 08's RDNA fused gate path (both now ship, arch-disjoint, on one dispatch) and #31028's merged-tensor
qwen4exp HC layout subsumes block 11's two-GEMM down/inject pair.  Prefill-logit KLD 0.000531 / top-p
98.863 %, per-block build gate 15/15, `plain == draft-mtp` byte-identical on the dense/MoE/Flash-Next arms.
The per-collision table and the two process lessons are in that directory's `README.md` / `DECISIONS.md`;
see `WORKLOG.md` 261025.008.

**Shipped (r127, 2026-10-24, no block renumbered — the whole set re-based).**  `rebase-2026-10/` left
`wip/` for [`archive/work/rebase-2026-10/`](../archive/work/rebase-2026-10/README.md): the 14-block set was
replayed from `097cf33d9` (2026-10-12) onto **`3f03b1772`** (2026-10-24, 261 upstream commits) and shipped as
**`v14-3f03b1772-r127`**.  Every block kept its number; the chain is 14 commits with no fixup commits
(the four rung fixups were folded into the blocks that own them), `scripts/gate-per-block-build.sh` is
**14/14**, and `validate-set.sh` is green on a fresh tarball.  Conflicts were resolved semantically, not
mechanically: upstream's chunked GDN kernel stays *behind* ours (gfx1151 A/B: ours +3.2 %, KLD 0.000074),
upstream's fused QSA mask op exists but qwen4exp keeps the delivery's derived-visibility selection
(CORDON, twice — #30640 and #30965), upstream's `hc_stream_mean()` subsumed our `build_hc_mean()`, the
chunked CUDA graphs moved our AR-stage hook to the last chunk's capture, and the op count was recomputed
(109 at the tip).  RDNA3.5 was validated on `halo` for the first time (GDN A/B, QSA sparse-vs-dense PPL
2.2399/2.2429, Flash-Next `plain == draft-mtp`, DFlash2 `plain == draft-dflash`, op tests).  The campaign
record (`README.md`, `STATE.md`, `DECISIONS.md`, `GOTCHAS.md`, the surveys) is preserved under
`archive/work/rebase-2026-10/`; see `WORKLOG.md` 261024.008.

**Promoted (r136, 2026-10-25, block 12).**  PR #225 (`@overdoingism`, `wip/server-park-idle-slots/`) left
`wip/` for [`archive/work/server-park-idle-slots/`](../archive/work/server-park-idle-slots/RESOLUTION.md):
`llama_memory_seq_park()` parks the resident idle slots at the top of a unified KV cache and moves the
running slot to the low cells, so a request that runs alone sees the same `n_kv` and cell indices as with
`LLAMA_SERVER_LAZY_IDLE_SLOTS=0` (27B + DFlash2, 4 slots, `cache_prompt: false`: 16/16 rounds and 32/32
equal to lazy-off, against 13/16 and 13/32 for #210).  `LLAMA_SERVER_PARK_IDLE_SLOTS` is on unless `0`;
a cache that cannot park keeps #210.  The delivery added the `--no-cache-idle-slots` fallback (leave the
slot resident instead of clearing it).  `GREEDY-PURITY.md` §57, `WORKLOG.md` 261025.006.

**Promoted (r133, 2026-10-25, block 05).**  PR #223 (`@overdoingism`, `wip/fa-band-skip/`) left `wip/` for
[`archive/work/fa-band-skip/`](../archive/work/fa-band-skip/README.md): the fully-masked KV-group skip now
reaches the **decode/verify band** as well as prefill, so a resident idle conversation no longer taxes the
active one's decode (`GGML_CUDA_FA_BAND_SKIP`, default on, band predicate only).  Measured on the r130
`--kv-unified` shape: 50.8 -> 41.7 ms/step (-18 %, token ids identical; -20 % with a DFlash2 draft), and
-0.6 % (not a tax) with nothing to skip.  The band's skip loops existed but had never been reached, so the
delivery added the decode-width packed-hole op cases that are its oracle.  See `GREEDY-PURITY.md` §37,
`WORKLOG.md` 261025.003.

**Promoted (r123, 2026-10-24, block 09).**  `ngram-mod-host-experts/` left `wip/` for
[`archive/work/ngram-mod-host-experts/`](../archive/work/ngram-mod-host-experts/EVIDENCE-2026-10-24.md):
the "`ngram-mod` halves decode with host-resident experts" report (TODO #59) is the **expert-cache verify
band** — the draftless n-gram speculators default to a 48-64 token draft, so every verify batch was wider
than the 16-token RDNA4 band and the routed experts streamed from host memory on every step.  `common` now
clamps an enabled n-gram speculator to `band - 1` (block 09, kill switch
`LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP=0`); the documented combo went 73.9 -> 168.3 t/s on the measured cell.

**Promoted (r121, 2026-10-23, blocks 11 + 10).**  `qwen4exp-dflash2/` left `wip/` for
[`archive/work/qwen4exp-dflash2/`](../archive/work/qwen4exp-dflash2/RESOLUTION.md): the qwen4exp graph now
exports the **HC-averaged** layer input that a DFlash2 drafter taps (`build_hc_mean()`, gated on
`cparams.embeddings_layer_inp[il]`, no new knob), so `--spec-type draft-dflash` attaches to
Qwen3.8-Flash-Next: +40 % (code) / +91 % (recall) decode over plain at 3 GPU tensor + `-ncmoe 48`, six
`plain == draft-dflash` text-identical arm pairs, prefill logits unchanged.  **TODO #94 is retired.**  The
validation also found and fixed a slab defect (a peer copy into an ungranted slab range aborted
`-sm layer` + `-ncmoe` at warm-up; block 10).  See `WORKLOG.md` 261023.006.

**Promoted (r119, 2026-10-23, block 12).**  `state-restore-batch/` left `wip/` for
[`archive/work/state-restore-batch/`](../archive/work/state-restore-batch/RESOLUTION.md): PR #209
(briansp2020) batches the device writes of a context state restore through the save path's pinned
`state_stage`; `LLAMA_STATE_ASYNC_READ` is the A/B kill-switch.  On 2 GPU `-sm tensor` a 1571-token
restore measured 35B-A3B 49 -> 40 ms, Flash-Next 89 -> 75 ms and the DFlash2 draft arm 68 -> 58 ms;
one GPU is about 2 ms slower, accepted for the multi-device win.  Restored 48-token text equals a
fresh run, and the four-axis MTP text/acceptance and the prefill-logit KLD are unchanged.  See
`WORKLOG.md` 261023.004.

**Closed (2026-10-23, r116/r117).**  `three-gpu-performance/` left `wip/` for
[`archive/work/three-gpu-performance/`](../archive/work/three-gpu-performance/RESOLUTION.md) with a
`RESOLUTION.md`, and **`TODO #51` is retired** (its remaining plain-decode residual is an accepted
limitation in `TODO.md`): the 2026-10-16 field/MoE headline (2 GPU
84.4 vs 3 GPU 56.9 t/s) does not reproduce — the same config measures **2 GPU 93.4 vs 3 GPU 131.2 t/s
(+40.5 %)** on r116, and every speculative arm of the 24-cell `{2,3} x {none,mtp,adaptive} x
{partial,resident} x {tensor,layer}` matrix is at least as fast at 3 devices once the expert arena is
100 % resident (+14 % / +23 % tensor, flat `-sm layer`).  The dominant residual is the **identity cliff**:
an arena one arena unit per table short of 100 % drops *every* table off the identity fast path
(40845 vs 40925 MiB = 46.7 vs 65.0 t/s), **fixed in r117** (block 09, `MOE_EXPERT_CACHE_IDENTITY_PREF`,
`TODO #93` closed: 46.7 -> 59.5 t/s, shipped in **r117**); the all-reduce is retired for throughput
(2.9 % of decode at 3 devices, `nccl` is 9 % worse); the remaining `-sm layer` loss is a pipeline-stage
property (reproduced on dense 27B at depth, −6.1 %).  Cross-device-count greedy text is **not** a valid
purity gate on the MoE tensor split (PPL is 0.16 % apart; dense and `-sm layer` are text-identical).  See
`WORKLOG.md` 261023.001.

**Closed (2026-10-22, no delivery change).**  `decode-warmup-stall/` left `wip/` for
[`archive/work/decode-warmup-stall/`](../archive/work/decode-warmup-stall/README.md) and **TODO #89 is
retired**: the "residual ~70 ms per-device decode stall" is a **one-time** lazy HIP code-object load per
(module, device), paid inside `common_init_from_params`'s existing warm-up (~300 ms of *cold start* at 3
devices, 0 % of decode, identical count at 300 / 1000 / 1500 tokens).  The same passes resolved the two old
leads: `hipFuncGetAttributes` at ~1.5 ms/call is **librccl** (NCCL init), and the `hipHostMalloc` churn is
the loader's per-tensor pinned staging (`set_tensor_2d`), not decode — that one is a real win (**27B Q8_0
3-GPU load 12.7 -> 9.5 s**) and shipped in **r116** as the block-08 amendment (TODO #90 closed).
See `WORKLOG.md` 261022.011 and 261022.012.

**Closed (r114, 2026-10-22, block 12).**  Two campaigns left `wip/` for `archive/work/` with a
`RESOLUTION.md` each, and both TODO items are retired.  **`#87`** (`host-pool-swap-and-prefill/`):
`MOE_HOST_POOL_DIO` is now **`auto`** (per-box, from `MemAvailable` at the first pool build), the
pool-backed prefill staging fills both tiers with **one kernel launch** (+34 % prefill; the pool now stages
within 0.3 % of `pinned`), and long-session adaptation was **measured and declined** (the oracle-layout
ceiling is ~6 % of the L3 traffic per topic shift; every churning policy costs several times that).
**`#86`** (`moe-admission-quality/`): the 11-pt gap to a static oracle is **foreknowledge**, not admission
and not churn — with the heat map on (the default) the delivered policy measures `h=0.8718` against the
oracle's 0.8765 at the same slot count, and the campaign's number came from an `MOE_EXPERT_HEATMAP=0` run.
The remaining lever was the persisted prior's *band mixing*, which the same release then implemented (`#88`,
band-split heat prior: `h` 0.8747 -> 0.8862 and 0.8698 -> 0.8948 on two prompts, and 48.1 -> 17.6 MiB of L3
per token on the long one, i.e. ~26 -> ~9.5 ms/token at the SSD's 1.8 GB/s).  The same
release fixes two replayer defects that had produced published numbers (the sidecar role-name mismatch, which made
`--pool-init sidecar` silently measure the oracle, and `--mass-band` not reaching the pass loop).  See
`WORKLOG.md` 261022.009.

**Closed (r113, 2026-10-22, block 12).**  The ad-hoc reproduction campaign for TODO #65/#87's disk-I/O half
(`wip/iq4nl-field-pool-decode/`, a harness + logs, never listed in the table above) left `wip/` for
`archive/work/host-pool-layout/` with a `README.md` and a `RESOLUTION.md`: the host pool is now a **layout**
(the arena's complement, ranked by the persisted heat prior), the demand path never evicts or copies the
arena victim into it, the prefill staging reads the pool, and `MOE_HOST_POOL_RAM_PCT` (80 % of
`MemAvailable`) bounds the pinned total.  `MOE_HOST_POOL_BGFETCH` (and the background worker whose SIGSEGV
was #87(a)) was removed.  **TODO #65 is retired** (it did not reproduce) and **#87 is re-scoped** to the three
follow-ups in `archive/work/host-pool-swap-and-prefill/` §7, which r114 then closed.  See `WORKLOG.md` 261022.008.

**Promoted (r111, 2026-10-22, block 12).**  `host-expert-master-drop/` left `wip/` for
`archive/work/host-expert-master-drop/` (with a `RESOLUTION.md`) and **TODO #55 is closed**.  `--host-experts
pool` no longer keeps a full pinned `ROCm_Host` master: the host expert tensors live in the read-only model
mapping (a new device-carrying `ROCm_HostMap` host buft) and every GPU read of them is staged through the
bounded pinned pool -- or a per-table pinned bounce ring when the pool declines -- so the non-swappable
footprint is `MOE_HOST_POOL_FRAC` of the host expert set (18.6 GiB -> **6.8 GiB** at 25 % on 35B-A3B
`-ncmoe 40`; 40.8 -> 11.2 GiB on the 100 GB Flash-Next), the rest being reclaimable page cache / disk.
**A 12 GiB or 8 GiB cgroup that OOM-kills the `pinned` arm runs this one at ~93 t/s**, which is the
larger-than-RAM case the item existed for.  Text identical to `pinned` on 1/2/3-GPU tensor, gemma4 (fused),
Flash-Next and MTP; prefill-logit KLD -0.000000 / same-top-p 100.000 %; `MUL_MAT_ID` 947/947; decode parity,
prefill -1..-6 % (one extra host memcpy per staged byte; a single-ubatch `pp512` on 2-GPU tensor -34 %,
accepted as a known trade of the mode).  Three pre-existing pool bugs were fixed with it: the DIO bounce
race, the worker-vs-static-map use-after-free at exit, and the 3x/order-dependent AUTO budget.  Folded into
**block 12** rather than 09 (the fold needs block 11's fused-slice geometry; blocks 00-11 are byte-identical
to r110).  `patches/` + `release.json` regenerated, `validate-set.sh` and a clean per-block build gate green.
See `WORKLOG.md` 261022.006.

**Closed (r110, 2026-10-22).**  `moe-cache-coverage/` left `wip/` for
`archive/work/moe-cache-coverage/` (with a `RESOLUTION.md`).  **TODO #61** shipped P1 (the offline
routing-trace replayer: `MOE_EXPERT_TRACE` + `scripts/moe-trace-replay.py`) and P3 (metric parity:
covered mass + the global-top-f static bound beside `h` and expert MiB/token), and **closed P2
unshipped**: the per-layer capacity quota measures **+0.0025 h / −1.6 % traffic** on a real 35B-A3B
trace, because per-layer routed mass is flat in the decode band — the campaign's own 0.3-0.5 pt
prediction, for a sizing change that would have to preserve the layer-uniform re-size, the re-arm slot
table and the `slots >= n_used*n_tok` decline bound.  **TODO #64** closed in the same block-09
amendment (host-pool warm order from the device prefill tally, sampled identity decode tally, dead
`moe_cache_observe` removed).  The replayer also quantifies the *real* gap: the shipped policy is
~11 pts of hit rate below an oracle static placement, which is an admission-quality question, not a
slot-allocation one.  See `archive/work/moe-cache-coverage/RESOLUTION.md` and `WORKLOG.md` 261022.005.

**Promoted (r107, 2026-10-22, block 12).**  `spec-draft-mtp-vocab/` left `wip/` for
`archive/work/spec-draft-mtp-vocab/` (with a `RESOLUTION.md`) and ships as **block 12**:
`--spec-draft-mtp-vocab N` (opt-in, default off) makes the MTP draft score a row subset of the LM head.  Four-axis
`-n 3000` on Qwen3.8-27B Q8_0 / 2 GPU `-sm tensor` at `--spec-draft-n-max 7 --spec-draft-mtp-vocab 98304`:
R +1.3 %, P +1.7 %, C +2.4 %, K +0.8 %; greedy purity inside `n_max <= 7` verified with the trim on; the
`-sm tensor` blocker was a `ggml` limitation (a 2-D vocabulary-split tensor could only be read whole) and its fix
is in the block; gemma4 is supported but not beneficial.  PR #205 (martino2k6) is archived verbatim in
`archive/work/pr205-spec-draft-mtp-vocab/`; record `WORKLOG.md` 261022.001.

**Promoted (r106, 2026-10-21).**  `dflash-meta-split-impl/` left `wip/` for
`archive/work/dflash-meta-split-impl/` with a `RESOLUTION.md`; **TODO #78 is closed**.  `-sm tensor` +
DFlash2 now works: the selector's logits are all-gathered on the Meta backend by a new general ggml
collective `GGML_OP_ALL_GATHER`, so its `ggml_top_k`/`ggml_get_rows` over the target's vocabulary-split
`output.weight` projection run locally instead of aborting, and the r54 clean rejection is gone.  Folded
into **block 11** (blocks 00-10 are byte-identical to r105; `ggml-cuda-slab.cu` does not exist before block
10, so re-cutting the chain for an additive last-block change would have rebuilt it for no delivery
difference — recorded in `patches/README.md`).  The same fold fixes the slab's narrow-2 pin (a tensor-split
draft's 1280 MiB compute buffer could not use the unmapped VA spare, so `-sm tensor` + draft + `-ncmoe`
aborted in `graph_reserve`; the pin now yields from the arena) and the pre-existing
`extract_layer_inputs` aborts for any DFlash drafter under `-sm tensor`.  Measured: 2-GPU 27B + DFlash2
`-sm tensor` **84.5 t/s vs 63.4** for the old `-sm layer` config (+33 %), acceptance identical to
`-sm layer`, 3-GPU 61.1, `--parallel 2` green, `test-backend-ops` 3/3, prefill-logit KLD 0.000000 /
100.000 %, dense greedy text byte-identical to r105.  No new environment variable.  See `WORKLOG.md`
261021.016.

**Closed (2026-10-21, r105).**  `async-input-per-origin` (`TODO` #84, issue #201) shipped in
**v12-097cf33d9-r105** as two block amendments: **block 10** keys the ring's ordering state on the host thread
(`std::this_thread::get_id()`) instead of the `cudaStreamPerThread` sentinel — which is `2` in every thread, so
r101's "per-origin" state held exactly one origin — and, with it, owner-only state consumption, the
`has_flush` wait before the empty-queue early-out, and a wrap that issues every origin's queue before the head
is reused (a fourth gap only a correct key exposes).  **Block 06** extends `mmf32`'s default to **RDNA3_5**
(validated on `halo`: 2444/2444, 12/12 deterministic, +1.24 %/+1.42 % prefill, family-switch PASS);
RDNA3 stays opt-in.  The campaign also **withdrew** the r101 credit to this ring for the gemma4 MTP 0 -> 8/10
step: that step is the hipBLASLt solution lottery, pinned by `ROCBLAS_USE_HIPBLASLT=0` at r101 and removed by
r104's `mmf32` (`WORKLOG.md` 261021.014).  Record: `archive/work/async-input-per-origin/` (`RESOLUTION.md`,
`repro/` with the two-thread origin proof); `GGML_CUDA_ASYNC_INPUT_DEBUG` is the new instrument.

**Closed (2026-10-21, r104).**  `hipblaslt-bypass` (`TODO` #82) shipped as **block 06's `mmf32`**: our own
F32 SIMT prefill GEMM for the shapes that used to reach hipBLASLt, so the 35B-A3B/gemma4 F32 prefill is
deterministic by construction instead of by a per-start library lottery — **one logits class in 12/12 fresh
starts** (4/4 at 2 GPU on the release build) and **+5.2 % pp512 / +4.6 % pp2048** with decode flat, because the heuristic's
solution was the slowest in the pool.  The campaign also measured and refuted the two cheap alternatives
(pinning via `TENSILE_SOLUTION_INDEX`/`HIPBLASLT_TUNING_OVERRIDE_FILE`, raising `mmf`'s 16-column cap) and one
in-code prototype that was *better but not worth shipping* (a direct `hipblasLtMatmul` with a pinned solution:
+5.2 % but owes a per-ROCm solution index table).  The false lead worth remembering: the prefill-logit gate's
**self-KLD control is not exact** — the base file stores uint16-quantised log-probs (step ≈ 2.4e-4 nats), so
99.951 % same-top-p is the instrument's floor, not a kernel; judge determinism on the dump hash.  Record:
`archive/work/hipblaslt-bypass/` (`README.md`, `evidence/p0`..`p4`, the standalone kernel oracle);
`GREEDY-PURITY.md` §47.

**Closed (2026-10-21).**  `fa-rdna3-head512-purity` (the r102 gfx1100 head-512 WMMA FA purity question,
`TODO` #81) closed with a *measurement* result: at a point inside the prefill-logit gate's calibrated domain
the promoted rows measure mean KLD **0.001778 / same-top-p 98.967 %** (inside the absolute limits) and are
8x more faithful than a same-kernel ubatch control, while at the wikitext point even that control measures
0.105 / 85.0 % — the point, not the kernel, was the problem.  No row parameter, accumulator precision or
block size moves the number (an fp32 PV accumulator costs -32 % for nothing; `Q_in_reg=true` is
bit-identical at -29 %).  The gate gained a `--family-switch` mode (calibrated point + same-kernel control +
the `FA_DBG_NMSE` op-level accuracy reference); `patches/` and `release.json` are unchanged.  Record:
`archive/work/fa-rdna3-head512-purity/` (`RESOLUTION.md`, `MEASUREMENTS-2026-10-21.md`); see
`WORKLOG.md` 261021.005.

**Promoted (r99, 2026-10-20).**  PR #198 (`@slavap`, `rdna2-fa-followups-todo71-72`) was promoted into
**block 05**: one shared tile K/V type selection (the instantiation and the F16 scratch sizing can no longer
disagree, TODO 71) and an RDNA2-gated checked tail for the last unchecked tile (TODO 72).  Folded rather
than accepted as the PR's proposed `patches-rdma2/` add-on channel, which `release.json`, `apply-all.sh`, CI
and the container images would none of them see.  The non-RDNA2 reach was proven inert before folding (the
checked tail is inside `#if defined(RDNA2)`, the comment hunk is comment-only, the host selection is 1:1 with
the previous order, the tile instantiation set is unchanged and four tile TUs compile to identical gfx1201
ISA).  Record: `archive/work/rdna2-fa-followups-todo71-72/`.  See `WORKLOG.md` 261020.011.

**Promoted (r99, 2026-10-20).**  `todo-56-moe-cache-callback/` left `wip/` and is archived at
`archive/work/todo-56-moe-cache-callback/` with a `RESOLUTION.md`; **TODO #56 is closed**.  The delivery's
rewritten `ggml_backend_sched_copy_input` never called `sched->callback_copy`, the only driver of the
upstream `llama_moe_cache` (`--moe-cache-mib`), so its slot map stayed -1 and the cached layer's
`MUL_MAT_ID` indexed the bank one expert below it (silent wrong values on gfx1201, an HSA fault on gfx1151).
Folded into **block 09**: base's callback call restored in the no-`MUL_MAT_ID`-consumer branch, and the
dead duplicate pruning in `sched_copy_experts` deleted.  `test-llama-archs -s 42` **375/375** (was 373/375),
host-expert greedy text byte-identical, prefill-logit unchanged.  The PR #198 review for the same release is
recorded below.  See `WORKLOG.md` 261020.011.
**Promoted (r98, 2026-10-20).**  PR #195 (`@overdoingism`, `rdna4-band-fetch-ahead`) was promoted into
**block 05**: with q8_0 K and V read in place (decode/verify, head 256) the RDNA4 band runs a kernel
variant that fetches the next K/V batches into registers ahead of use and orders only shared memory at
its barriers.  Default-on (`GGML_HIP_FA_BAND_FETCH_AHEAD=0` is the kill switch), bit-identical everywhere
it fires, two generated translation units of its own so the non-variant kernels keep their compiled code.
Measured +0.7 % decode at 8K and +2.4 % at 110K context, prefill unchanged.  The PR arrived as a branch
under its own `wip/rdna4-band-fetch-ahead/`, and that branch is now merged onto `main` for authorship
(commit `b950be14f`) with the directory moved to `archive/work/rdna4-band-fetch-ahead/` (its
`RESOLUTION.md` records the promotion), so nothing was ever listed here and no stub was created or
removed.  See `WORKLOG.md` 261020.010.

**Closed as not planned (2026-10-31, r186 re-assessment).**  PR #194 (`@briansp2020`,
`set-tensor-async-ring`) was **not** promoted, and the submitter never replied to the r98 review (no
comment, no new commit).  Re-cut on the r186 tree it is still **-1.5 %** (Flash-Next 2 GPU tensor
`-ncmoe 10`, MTP n3, 101.12 -> 99.65 t/s) and -0.3 % (35B-A3B `-ncmoe 10`, MTP n3), neutral on dense 27B;
correctness is intact (greedy text byte-identical on all three cells).  **The r98 attribution is corrected
here: the drain is the trigger, not the cost.**  The r98 re-entry condition was implemented (drain scoped to
a destination overlap, with the copy fenced on the issued batch) and does **not** recover it (99.27, and
196.95 on the 35B-A3B cell, i.e. worse than the unconditional drain): the cost is that these uploads leave
the graph-input ring's batched path (r89 / PR #182) and become one `cudaMemcpyAsync` per upload.  Isolated
with `GGML_CUDA_ASYNC_INPUT_BATCH=0` on the Flash-Next cell: base 101.12, PR 99.65, **base per-copy path
96.96**, PR + `BATCH=0` 98.91 — so the submitter's +2.7 % is real against a *drained* queue, which no
delivery config has.  Also found in the patch: the pinned ring can be freed under an in-flight copy (the
current half's event is only recorded when the ring *leaves* it), and the per-context ring takes no lock.
Record: `archive/work/set-tensor-async-ring/` (`RESOLUTION.md`, "Final assessment").

**Declined (r98, 2026-10-20).**  PR #194 (`@briansp2020`, `set-tensor-async-ring`) was reviewed and **not**
promoted.  It keeps r90's `set_tensor_async` snapshot guarantee (verified: 100.000 % on the FINDINGS-2026-10-
19b self-KLD control at `-ub 8` and `-ub 1`), but its per-context ring drains the graph-input upload queue
(`ggml_cuda_async_input_drain`) before every direct copy, which turns the batched upload kernel
(`GGML_CUDA_ASYNC_INPUT_BATCH`, PR #182) back into per-copy uploads.  On this tree that is **-1.2 %**
(Flash-Next 2 GPU tensor `-ncmoe 10`, MTP n3) and **-2.3 %** (35B-A3B 2 GPU tensor `-ncmoe 10`, MTP n3),
neutral on dense 27B; with `GGML_CUDA_ASYNC_INPUT_BATCH=0` both builds measure identically, which
confirms the mechanism.  The reply on the PR asks for the drain to be scoped to the destination-overlap
case (as `ggml_cuda_async_input_set` already does); re-measure on resubmission.  Record:
`archive/work/set-tensor-async-ring/`.

**Closed (2026-10-19, no delivery change).**  `kv-cell-offset-nondeterminism/` left `wip/` and is
archived at `archive/work/kv-cell-offset-nondeterminism/` with a `RESOLUTION.md`; **TODO #52 part C is
CLOSED** and no stub remains here.  The mechanism is now exact: a sequence's FA result depends on its
cells' KV-tile indices **modulo the per-launch KV-split period** (`pb × nbatch_fa`; a shift by one period
is bit-identical, any smaller shift can flip a near-tie), and under `--kv-unified` every new **decode**
token takes the shared head, so that residue follows the co-resident session's history.  The proposed
band-boundary chunking fix is refuted (the quantum is the period, not the tile, and prompt-start
alignment cannot pin the decode head).  A sufficient fix — period-granular per-sequence cell *ownership* —
was identified and costed (~one period of reserved cells per live session: 960 cells = 30 MiB on the 4B,
1920 = 37.5 MiB on the 35B-A3B) but deliberately not implemented: an upstream allocator redesign with no
throughput win.  Workaround stands: `--no-kv-unified`.  Issue #134 stays upstream-inherent.

**Promoted (r95, 2026-10-20).**  `rdna3-verify-fusions/` left `wip/` for `archive/work/rdna3-verify-fusions/`
with a `RESOLUTION.md`.  PR #192 + PR #193 (`@briansp2020`) grant **RDNA3_0 (gfx1100-1102)** the
verify-band fusions that were RDNA4-only: the 2..8-token Q8_1 pre-quantize fusions and the direct GDN
conv verify path go to **block 10**, the batched f32 `GGML_OP_CPY` run to **block 09**.  Default-on; the
three existing kill switches (`GGML_CUDA_FUSE_Q8_1_VERIFY`, `_GDN_CONV_VERIFY`, `_CPY_BATCH`) turn them
off and no new variable was added.  Measured on gfx1100 against the r94 path: `W = 1..8` probe maxdiff 0
on six model/prefix cells with the same-binary kill-switch identity, `none == draft-mtp n3` text
identical, 4-axis adaptive MTP at `-n 3000` **R +3.6 % / P +3.3 % / C +3.8 % / K +3.7 % / phase-switching
+3.9 %**, batched B=1 flat with B=4 +3.2 % / B=8 +2.2 %, prefill-logit KLD -0.000000 / 100.000 %,
`test-backend-ops` 3130/3130.  gfx1201 is byte-identical to r94 and gfx1151 is inert (verified).  Two
accepted gaps ship with it: RDNA3_0 **multi-device** is unmeasured (the batched CPY is not
single-device restricted and fires ~450/1350 times per MTP run under `-sm layer`/`-sm tensor` on RDNA4),
and **gfx1101-gfx1102 are inside the arch predicate but not explicitly validated** — `TODO.md` #79.
That campaign was the only `wip/` entry added by the review branch, so the open set here is otherwise
unchanged (no stub was created or removed).  See `WORKLOG.md` 261020.006.

**Promoted (r79, 2026-10-17).**  PR #167 (`rdna3-mmvq-moe-q4k-vdr4`) was promoted into **blocks
07/10**: the MoE expert kernel takes `vec_dot_q4_K_q8_1_vdr4_dense`, **default on RDNA3_0**
(+0.83 % tg256, +1.4/+1.9/+2.7 % batched B=1/4/8, 4-axis MTP R/C/K/phase-switching
+1.2-3.0 %; the P axis is -2.7 % acceptance-driven content drift, plain decode on the same prompt
+0.7 %) and an **RDNA4 build-time opt-in** (`-DGGML_HIP_RDNA4_Q4K_MOE_VDR4`, default off: 2-GPU
tg flat, +0.5-1.5 % at the verify widths, mixed MTP).  The same release flips the PR #168 KV prefill
pad to **default-on (8192) on a multi-device split** and inactive on one GPU (3-GPU tensor +2.5 % MoE
/ +0.8 % dense, 3-GPU layer +42 % / +49 %, 1-GPU unchanged).  The PR was never a `wip/` entry on
`main` (it arrived as a PR branch), so the open set was not touched; the record is
`archive/work/rdna3-mmvq-moe-q4k-vdr4/` with a `RESOLUTION.md`.  The P-axis finding is cross-referenced
in `archive/work/three-gpu-performance/README.md` §0.1 (it is not 3-GPU-specific).  See `WORKLOG.md` 261017.002.

**Promoted and rejected (r78, 2026-10-17).**  Three contributor PRs were reviewed; **none of them was
ever a `wip/` entry on `main`** (they arrived as PR branches under their own `wip/<name>/`, so the open
set here was not touched and no stub was created or removed).  **#172 `kv-rot-fwht-fusion`** promoted
into **block 10** (the KV rotation's FWHT runs in the fused rope kernel, and the attention-output FWHT
also fills the projection's Q8_1 cache -- both bit-identical; +1.5 % Gemma4 12B decode).  **#174
`add-rms-norm-q8-decode`** promoted into **block 10** (the residual ADD + `rms_norm_q8_1` fusion now
covers one token, +1.7 % dense 27B decode; bit-identical).  Both are reachable only where the graph
matches: #172 needs NORMAL/NEOX rope, so it is **inert on every Qwen3.x model here** (`rope_multi`), and
#174 is inert where the shared-expert epilogue already eats the residual add.  **#173
`kv-cache-q8-write` rejected**: it folds the q8_0 K/V cache `SET_ROWS` into the #172 kernel, but its
matcher cannot fire on this tree (the ISWA builder interposes the V block between the K rotation and the
K write, and every other model here is `rope_multi`), so it would ship unmeasurable -- re-entry
conditions in `archive/work/kv-cache-q8-write/RESOLUTION.md`.  All three records are under
`archive/work/` with a `RESOLUTION.md`; see `WORKLOG.md` 261017.001 (r78).

**Promoted and rejected (r77, 2026-10-16).**  Three contributor PRs were reviewed; **none of them was ever
a `wip/` entry on `main`** (they arrived as PR branches under their own `wip/<name>/`, so the open set
here was not touched and no stub was created or removed).  **#171 `q8-decode-small-kernels`** promoted
into **block 08** (q8_0 `SET_ROWS` one 32-lane group per block; `rms_norm_q8_1` quantizes from
registers -- bit-identical, MTP decode +0.6-0.7 %, no regression at the verify widths).  **#168
`kv-pad-prefill`** promoted into **block 10** as an **opt-in** tuning value (`LLAMA_KV_N_PAD_PREFILL`,
default off: +2.0 % prefill on 35B-A3B at 2 GPUs and +1.0 % on the dense 27B at 3 GPUs, but -0.35 % at
1 GPU, so it is not default-on).  **#169 `spec-batch-budget` rejected** (its cap-to-1 arm is -16 % on the
MoE at 3 GPUs, -2.7 % in the reporter's own 2-GPU topology, -12 % on the dense 27B; plus the adaptive
controller is fed the uncapped depth, so a burst drains it).  All three records are under
`archive/work/` with a `RESOLUTION.md`; see `WORKLOG.md` 261016.012 (r77).

**Promoted (r75, 2026-10-16).**  `first-prefill-latency/` left `wip/`: the MoE arena is now sized at the
warmup (the priming pass), with the arena sized to the **full** region and the seed capped at the prefill
reclaim boundary (`narrow_floor + ring + wide`) via the shared `ggml_cuda_slab_ring_layout` helper.  Folded
into **blocks 09/10/11** and default-on (`MOE_EXPERT_CACHE_SIZE_AT_PRIME=0` is the kill switch); measured
on the maintainer's GSQ command (1 GPU, 13.8K prompt): arena 15666.6 MiB at load, 97/144 tables seeded,
first-prefill eviction ~6.1 GiB (the band, reclaimed cheaply and re-armed to full), decode 75.0 t/s.  An
earlier persistent-reservation draft (eviction 84 MiB) shrank the arena permanently and was reverted.  r75
then fixed a placement regression this work exposed (the wide compute view aliasing the carved H2D ring;
blocks 10/11).  The `keep-survivors` prototype was inert in this config and stays un-promoted.  Record
moved to `archive/work/first-prefill-latency/` (with a `RESOLUTION.md`).  The 3-GPU decode deficit it
surfaced is revived as `archive/work/three-gpu-performance/`.  See `WORKLOG.md` 261016.009 (r74) and 261016.010 (r75).

**Promoted (r69, 2026-10-16).**  Two contributor PRs from `@briansp2020` (#162, #163) were merged and
folded into their owner blocks (07/08/10; the delivery stays a 12-block set), then archived with a
`RESOLUTION.md` each under `archive/work/`: `rdna3-mmvq-q4k-vdr4/` (gfx1100 dense Q4_K VDR-4 plus the
Q6_K/Q4_K verify row rules; +2.1 % MTP on the 7900 XTX; the RDNA4 arm is a build-time opt-in
`-DGGML_HIP_RDNA4_Q4K_DENSE_VDR4`, default off) and `q8-quantize-fusion/` (fewer `quantize_q8_1`
launches in `-sm tensor` decode; output bit-identical, accepted as a no-regression cleanup).  The same
release reverts `GGML_CUDA_ASYNC_INPUT` to opt-in (`=1`, default off) after a `-ub 8` perplexity
self-comparison exposed r68 run-to-run logits divergence.  See `WORKLOG.md` 261016.001.

**Promoted (r68, 2026-10-15).**  `issue-151-host-path-regression/` left `wip/`: both candidate patches
plus a log-hygiene change shipped in `v12-097cf33d9-r68` (canonical tip `fc6dcad9f`, net tree
`ffe832696698786865f4adf18216a019b61b160e`).  `GGML_CUDA_ASYNC_INPUT` is now **default-on** (`=0`
restores the synchronous path; the reporter measured +1.4 % decode on their slow host), the `O(gathers x
nodes)` GDN state-gather walk is replaced by a per-graph index built lazily on the first candidate
(`GGML_CUDA_GDN_GATHER_INDEX`; local **-0.63 ms host/graph, -13 %**, +0.23 % tg128, reporter +0.3 %), and
the two per-table arena seed notices (`apply_prefill_seed_locked`, `apply_heat_seed_locked`) moved from
`WARN` to the `-lv 4`-only `INFO` level.  Folded into **blocks 09/10**; the record moved to
`archive/work/issue-151-host-path-regression/` (with a `RESOLUTION.md`).  See `WORKLOG.md` 261015.006.

**Promoted (r67, 2026-10-15).**  `block09-cache-ring-arming/` left `wip/`: all three r63..r66 host-expert
regressions (the cache completeness gate on an uneven split, the pageable `-lm none` weight source, and
the carved-but-unarmed H2D ring) are fixed and folded into blocks 09/10/11, together with a fourth,
larger regression the ring work surfaced -- the r66 MUL_MAT_ID helper had regressed the prefill by
~20-23 % (fixed in block 10 `mmid.cu`).  Released as `v12-097cf33d9-r67`; the record moved to
`archive/work/block09-cache-ring-arming/` (with a `RESOLUTION.md`).  The one residual (IQ4_NL field
`--host-experts pool` decode) is parked as TODO #65.  See `WORKLOG.md` 261015.005.

**Closed as refuted (2026-10-15).**  `moe-layer-stagger/` (TODO #63) — with the page-cache confound removed, four disjoint host-layer sets (`0..23`, even, odd, `24..47`) are identical to 0.1 % at `-ncmoe 24`; partial-offload prefill is H2D-bound, so the upload schedule cannot matter.  The wished-for speedup is already the delivery's tail-set host residency (r63 rear-fill: `-ncmoe N` hosts the last N trunk layers).  The record moved to `archive/work/moe-layer-stagger/` (with a `RESOLUTION.md`); the `wip/` entry is deleted with no stub.  Nothing was promoted; no release change.

**Promoted (r65, 2026-10-15).**  Five contributor PRs from `@briansp2020` (#154, #155, #156, #157,
#159) were merged and folded into their owner blocks (06/07/08/09/10; the delivery stays a 12-block
set), then archived with a
`RESOLUTION.md` each under `archive/work/`: `draft-sched2/` (second scheduler for the MTP draft's output
graphs, `LLAMA_DRAFT_SCHED2=0`), `output-pinned/` (pinned output buffer under `-sm tensor`,
`LLAMA_OUTPUT_PINNED=0`), `rdna3-mmvq-vecdot-alu/` (Q4_K/Q6_K mmvq vecdot instruction reductions),
`rdna3-mmb-tile-spill/` (Q4_K-only 128x256 MMB dense tile on gfx1100) and `rdna3-mmvq-q4k-rpb/` (4 rows
per block for a Q4_K verify batch on gfx1100).  None was ever listed in this index (they arrived as
PRs, not as `wip/` seeds).  See `WORKLOG.md` 261015.002 (r65).

**Promoted (r63, 2026-10-14).**  `moe-upload-overlap/` left `wip/`: the campaign's premise (make the
host-expert H2D upload overlap compute) was refuted, but the pivot finding — `-ncmoe N` should host the
**last N** trunk layers, not the first N — is folded into **blocks 09 and 10** and shipped as
`v12-097cf33d9-r63` (real `llama_model_params.n_cpu_moe_from_end`; `LLAMA_HOST_EXPERTS_FROM_END=0` kill
switch).  The same release carries the block-09 cache/preflight fixes (universal preflight, robust
deferred arena sizing, whole-tensor Meta upload for `-lm none`) that fixed the tail-placement decode
collapse.  The record moved to `archive/work/moe-upload-overlap/` (with a `RESOLUTION.md`); the two
residuals (Gemma4 front/tail near-tie drift, the `ggml_backend_meta_set_tensor_async` segmented mid-row
fast path) were investigated and resolved in r64 (see below).

**Promoted / closed (r64, 2026-10-15).**  `gemma4-drift-and-meta-async/` (the r63 residuals) is moved
to `archive/work/gemma4-drift-and-meta-async/` (`FINDINGS-2026-10-15.md`): the Gemma4 front/tail drift
is a proven logits near-tie (accepted as MoE drift, no code), the segmented `set_tensor_async` write is
folded into **block 09**, and the CUDA splice-gather ring ownership bug into **block 10**.  The external
`qwen4exp-mtmd-mtp-assert` candidate (PR #160) is folded into **block 10** (the PR was merged to
`main` for authorship) and its record archived at `archive/work/qwen4exp-mtmd-mtp-assert/`.  Released as
`v12-097cf33d9-r64`.

**Promoted (r62, 2026-10-14).**  `meta-split-copy-splice-race/` (seeded and fixed the same day) was
folded into **block 10** and released as `v12-097cf33d9-r62`: the CUDA compact splice-gather issued its
1-D H2D on `copy_stream()`, but the scheduler's `wait_before_overwrite()` (which guards the graph
allocator's reuse of the split-input buffer across splits) is on the **main** stream, so the H2D raced
the previous split's read and corrupted the `-sm tensor` + `-ncmoe` below-gate path (garbage/NaN on
35B-A3B, gemma4 26B-A4B, Flash-Next GSQ).  One line: gather H2D on the main stream.  The record moved to
`archive/work/meta-split-copy-splice-race/` (with a `RESOLUTION.md`); the residual is the pre-existing
upstream `MUL_MAT_ID` `f16 dup=1` fails/spin already tracked in `MANIFESTS.md`.

**Promoted (r60, 2026-10-14).**  `moe-heatmap-persistence/` left `wip/`: the persistent cross-run expert
heat map (device-side routing tally + on-disk sidecar + seed-at-sizing + heat-ordered layer placement)
was folded into **block 09** and is **default-on** (`MOE_EXPERT_HEATMAP=0` is the kill switch).  Measured
on `MOE_EXPERT_CACHE_MIB=4096`: **+34 % decode over a 48-token turn** (38.15 -> 51.30 t/s, hit 0.767 ->
0.940, fills 11748 -> 2976) and **+10.3 % over 256 tokens** (48.53 -> 53.55 t/s); prefill unchanged.
Gates: same-seed coherence byte-identical, prefill-logit KLD 0.000707 / 98.755 %, MTP `none == n3`,
`MUL_MAT_ID` no regression, `validate-set.sh` green.  The record moved to
`archive/work/moe-heatmap-persistence/` (with a `RESOLUTION.md`); the residuals
(`MOE_EXPERT_CACHE_PREFILL_SEED` repair, the decode-identity tally gap, the dead `moe_cache_observe`)
are in `TODO.md`.  See `WORKLOG.md` 261014.005.

**Resolved (r59, 2026-10-14).**  Issue #139 (`@briansp2020`, the internal all-reduce spin timeout) was
fixed in **block 01**: the spin budget is now wall-clock time (`wall_clock64()` sized by
`hipDeviceAttributeWallClockRate`, because the `clock64()` counter steps backwards on gfx1201 while a
queue is stopped), `GGML_CUDA_AR_SPIN_TIMEOUT_MS` (default 2000 ms) is a soft deadline that reports a
late peer and keeps waiting, and `GGML_CUDA_AR_SPIN_HARD_MS` (default 20000 ms) alone poisons and falls
back to the butterfly.  A same-call butterfly re-run was measured at -20-25 % decode and rejected.  The
record moved to `archive/work/issue-139-ar-spin-timeout/` with a `RESOLUTION.md`; the memory-pressure
half stayed in `wip/host-expert-master-drop/` (promoted in r111: `archive/work/host-expert-master-drop/`).  See `WORKLOG.md` 261014.004.

**Resolved (r58, 2026-10-14).**  Contributor PR #150 (`@overdoingism`, `dflash-layer-inp-preset`) was
merged and folded into the blocks that own each concern, then archived with a `RESOLUTION.md` under
`archive/work/dflash-layer-inp-preset/`: the draft-setup half reads the draft GGUF's
`<arch>.target_layers` and presets them before the target context exists (**block 02**), and the
context half adds the preset API/storage, applies it before the first reserve and skips a no-op
`set_embeddings_layer_inp()` reserve (**block 11**).  A DFlash draft no longer frees and reallocates the
target's compute buffers at the first request (5 -> 4 reserves).  See `WORKLOG.md` 261014.003.

**Resolved (r56, 2026-10-13).**  Four contributor PRs (#146-#149) were merged and folded into the
blocks that own each concern, then archived with a `RESOLUTION.md` each under `archive/work/`:
`rdna4-mmq-select-j/` (block 08), `pageable-bounce/` (block 09), `hc-mix-bf16-16/` (block 10) and
`state-save-merged-reads/` (block 11).  None was ever listed in the table below (they arrived as PRs, not as `wip/`
seeds).  See `WORKLOG.md` 261013.007.

**Resolved (2026-10-13, no code change).**  `moe-topk-fusion/` (TODO item 5(a)) was investigated and
closed: the fused `topk_moe` router already fires at every prefill width on r55 — on gfx1201 (3x R9700)
**and** gfx1151 (Strix Halo, the discovery's own device) — so the campaign's ~188 MB logits-pin unlock
is a no-op and the ~0.5-1.2 % prefill is already in the tree.  Nothing was promoted and no release was
cut.  The record moved to `archive/work/moe-topk-fusion/` with a `RESOLUTION.md`; TODO #5(a) is removed.
See `WORKLOG.md` 261013.006.

**Resolved (r55, 2026-10-13).**  Three campaigns left `wip/`, none of them as a new block -- the
changes were folded into the blocks that own the code (see `WORKLOG.md` 261013.005):
`wshadow-cleanup/` (all 139 `src/` `-Wshadow` sites fixed and `-Wshadow` enabled on the `llama` C++
target; 138 upstream sites -> block 00, the one feature-introduced site -> block 05; two real upstream
bugs found) and `mmvq-rpb-retune/` (`q5_1` rows-per-block now width-dependent -> block 08; `iq4_xs`
closed as a no-win) moved to `archive/work/` with a `RESOLUTION.md` each; `mtp-3gpu-decode/` was
**closed with no code change** (the r38 3-GPU MTP deficit is gone on r54: MTP 74.3 vs plain 55.2 t/s),
its record also moved to `archive/work/`.  TODO #15, #28 and #51 are closed.

> **Reopened (2026-10-16).**  `mtp-3gpu-decode/` was **revived** from `archive/work/` as
> [`archive/work/three-gpu-performance/`](../archive/work/three-gpu-performance/README.md) after a fresh measurement found 3-GPU
> decode *slower* than 2-GPU (56.9 vs 84.4 t/s) at 100 % residency.  The r55 closure is kept as
> `archive/work/three-gpu-performance/RESOLUTION-2026-10-13-closed.md`; TODO #51 is live again.


**Resolved (r54, 2026-10-13).**  Three campaigns left `wip/`, all with a `RESOLUTION.md` under
`archive/work/`: `dflash-meta-split/` (root-caused; a clean `-sm layer` rejection folded into **block
11**, the real fix re-seeded as `wip/dflash-meta-split-impl/`), `meta-segmented-expert-upload/`
(fixed and folded into **block 09**; rejection lifted; perf follow-up re-seeded as
`wip/meta-segmented-upload-async/`, later absorbed into the gemma4 umbrella and promoted in r101 —
`archive/work/fix-gemma-4/RESOLUTION.md`) and `ssm-alpha-beta-fusion/` (re-measured and **closed below the
adoption bar**).  The four-campaign cleanup handover moved to
`archive/docs/HANDOVER-2026-10-13-wip-cleanup.md`.  See `WORKLOG.md` 261013.004 (r54).

**TODO #29 is closed and needs no campaign.** The address-selected `ROPE -> VIEW -> SET_ROWS` fusion was made
bit-transparent in **r25** (`#pragma clang fp contract(off)` in `ggml/src/ggml-cuda/rope.cu`): the W=1 hash is now
the same with and without `GGML_CUDA_DISABLE_ROPE_SET_ROWS`, and issue #67's residual cross-start flip was
localized to hipBLASLt solution selection (external, ROCm/rocm-libraries#12126). The stale `TODO.md` #29 entry was
removed 2026-10-11 (see `GREEDY-PURITY.md` §41 and `WORKLOG.md` 261011.015).

**Promoted (r49, 2026-10-11).**  Three campaigns were folded into the delivery and their records moved to
`archive/work/`: `gdn-conv-device-idiom/` and `q1-0-byte-perm/` into **block 15**, and
`host-memory-reclaim/` into **block 06** (TODO #32 and #54 closed).  The reclaim's fix differs from its
plan: the loader now unmaps each tensor's mapping right after its device upload instead of the moot
steady-state `madvise` (measured: 122.5 -> 55.4 GiB peak on the 100 GB Flash-Next IQ4_NL).  Its
remaining `--host-experts pool` half is re-seeded as the new
[`host-expert-master-drop/`](../archive/work/host-expert-master-drop/README.md) (promoted in r111).  Record: `WORKLOG.md` 261011.017 (r49).

**Closed on seeding (2026-10-11).** Two campaigns seeded earlier the same day were closed at the maintainer's
call and removed from `wip/`: `sched-cross-backend-events/` (TODO #33 — dropped; the reporter files PRs often and
would have raised it if it still mattered) and `lfru-host-weight-migration/` (delivered/integrated in a different
form) plus `rdna-boosts-all-patch-hygiene/` (already resolved). The last two have a resolution record under
`archive/work/<name>/`; the first was dropped outright. `TODO.md` #33 and the parked LFRU / patch-hygiene entries
are removed.

**Note on the `PARKED` rows.** These are open TODO items that the maintainer has explicitly marked "not planned
now". They are seeded here as scoping notes (per the `TODO.md` header, which counts parked ideas as still open)
so a cold session can pick one up without re-deriving it — they are **not** active work.  `vram-resident-slots/`
(**`TODO` #112**) joined them on 2026-10-28 and left `TODO.md` at the same time; it was closed as **NOT PLANNED**
and moved to `archive/work/vram-resident-slots/` on 2026-12-31 (the handle stays permanent; see its
`RESOLUTION.md`).

**Recently archived (2026-10-11 wip audit).**  `mmvq-verify-rows/` (integrated in r21 as PR #57 —
block-10 + block-13; only the `q5_1`/`iq4_xs` retune remains, now `mmvq-rpb-retune/`),
`cache-split-admission/` (superseded — r35 folded the pool-aware device policy and r40 removed the whole
`-sm tensor` device-policy/remap family, so `MOE_EXPERT_CACHE_DEVPOLICY_SPLIT` no longer exists), and
`host-memory-footprint/` (partially overtaken by r33/r35; remainder re-seeded as `host-memory-reclaim/`, promoted in r49 -- record now `archive/work/host-memory-reclaim/`).
All three now live under `archive/work/`.

**Closed as refuted (2026-10-11).**  `strata-amd-kernels/` (TODO #35) — K0 (six-candidate source diff +
K1 measurement) found nothing to port: `#262` is already delivered, the router / carveout /
IQ-grid-staging / verify items are no-deltas, and the one survivor (arena THP) was measured and refuted.
The record moved to `archive/work/strata-amd-kernels/` (with a resolution banner) and the `wip/` entry was
deleted with no stub; its lone residual was re-seeded as `q1-0-byte-perm/` (promoted in r49 -- record now
`archive/work/q1-0-byte-perm/`).

**Promoted (r53, 2026-10-13).** Three campaigns left `wip/`/`beta/`:
`dflash-multiseq/` (PR #144) was folded into the delivery (blocks 00/10/11) and `fa-stage-prealloc/`
(issue #138, from `beta/`) into blocks 09/10; their records now live under
`archive/work/dflash-multiseq/` and `archive/work/fa-stage-prealloc/`. The upstream `MUL_MAT_ID`
duplicate-ids fix was completed and published as `upstream/mul-mat-id-dup/`
(the delivery ships pure on it), with its record under `archive/work/upstream-mul-mat-id-dup/`.
See `WORKLOG.md` 261013.003 (r53).

**Promoted (r159, 2026-10-27).** Two campaigns left `wip/`/`beta/` as **opt-in** bounds on the FA prefill
staging arena (`GGML_CUDA_FA_STAGE_CHUNK=<rows>` and `GGML_CUDA_FA_STAGE_PREALLOC=2`, both folded into block
10): `fa-stage-chunking/` (issues #138/#237, `TODO` #114) and `fa-stage-peak/` (the issue #237 follow-up,
`TODO` #113).  Their records now live under `archive/work/fa-stage-chunking/` and
`archive/work/fa-stage-peak/`; the one piece of the beta that did not survive (`DRAFT_MB`, which was not a
cap) was dropped rather than shipped.  See `WORKLOG.md` 261027.011 (r159).
**Closed (r329, 2026-11-21).**  `r328-followups/` — the r328 release's six follow-up rows (`TODO` #352, #354,
#356, #357, R06.2's routed half and the phi-4 gate) — is done: `gate-uma-experts` **49/49** on gfx1151 after the
stale-binary anchor was found, the `>RAM` two-slot arm **3/0** at `-lme 85`, per-box prefill-logit bases recorded
on both gfx11 boxes, `gate-spec-align` PASS on gfx1100, `gate-node-budget` PASS on a freshly fetched phi-4, and
the routed-MMB A/B reads the control hash.  The record moved to `archive/work/r328-followups/` (its `HANDOVER.md`
carries a closure banner per row); the `wip/` entry was deleted with no stub.  See `WORKLOG.md` 261121.007.

**Closed (r328/r329, 2026-11-21).**  `upstream-rebase-261120/` — the r328 re-base — released as
**`v17-919794500-r328`** and left `wip/`: all 18 rungs landed, R11.2 was refuted (stale gate anchors), R06.2's
routed arm closed, block 15's APU gates passed on `halo`, both gfx11 arches were validated, `gate-node-budget` passed
on a freshly fetched phi-4, and the two arch follow-ups (`TODO` #352/#354/#356/#357) closed in the r329 session.  Its
record — `README.md` with a per-obligation closure banner, `RUNGS.md`, `DECISIONS.md`, `COLD-START.md`,
`CONFLICT-MAP.md`, `REMOTE-VALIDATION.md`, the probe scripts — moved to `archive/work/upstream-rebase-261120/`.  The
one obligation it did NOT close (regenerate the generated docs) and one item it named but never gave a handle (two
test TUs on the deprecated batch API) became `TODO` #358/#359; the docs fold is still `#358`, and the batch-API
TUs closed at r329 (as did the later `#359` the table carried, the fusion-alias gate oracle, at r340).  See
`WORKLOG.md` 261121.005, 261121.007 and 261121.020.

**Closed (r450, 2026-12-07).**  `upstream-rebase-261206/` — the r442 re-base onto `8e821c729` — released as
**`v18-8e821c729-r450`** and left `wip/`: 169/169 upstream commits carried, the set re-cut (19 default patches, tree
`a82e836ba`, deterministic tip `6e5dcba03`), all four closeout rows closed (`#450` fairness criterion, `#449`
capability-narrowing gate row, `#445` the PLE three-arm A/B, `#446` the mask-less many-query WMMA `% 16 == 8` head
defect — whose fix turned out to be block `0004`'s `VKQ_C` bound using `DV` where the loops iterate to `DVp`,
`INVARIANTS.md` r450), the delivery ladder green on the final tree on **all three validated arches**, and the release
cut (fork `rdna-boosts` = `6e5dcba03`, tag `v18-8e821c729-r450`).  Two items it hands over rather than closes: lifting
the GQA rule's by-name `40`/`72` exclusion, which is now arithmetically unnecessary and needs a dispatch decision
(`DECISIONS.md` D209), and `TODO` #414 (`test-quant-type-selection`, red since before this re-base and assessed NOT a
release blocker).  The record moved whole to
[`../archive/work/upstream-rebase-261206/`](../archive/work/upstream-rebase-261206/README.md) — `README.md`,
`PROCEDURE.md`, `HOP-PLAN.md`/`.tsv`, `CONFLICT-MAP.tsv`, `TRAPS.md`, `DECISIONS.md`, `LEDGER.md`, `HANDOFF.md`,
`CLOSEOUT.md`, `HANDOVER-RDNA3-MASKLESS-WMMA.md`, `work/` and `tools/` — and is not kept here as a stub.  See
`WORKLOG.md` 261207.017 (the `#446` fix) and 261207.018 (the release).

**Closed (r540, 2026-12-15).**  `issue-538/` — interleaved server request placement, recurrent-state impurity and
`--spec-type none` reset — folded into blocks `0012` + `0014` + `0016` + `0017` (release `v20-8e821c729-r540`, tree
`6935cc46f6d60f42d039581075101a354f4891d9`, tip `18cce9c3a`): unified-KV solo compaction, hybrid/GDN mixed-batch
ubatch isolation, and the arg reset; `scripts/gate-park-idle-slots.sh` now drives the concurrent/solo-compaction
arm.  Record moved whole to [`../archive/work/issue-538/`](../archive/work/issue-538/README.md), no stub left.
See `WORKLOG.md` 261215.026/.027.

**Closed (r546, 2026-12-17).**  `upstream-rebase-261216/` — the re-base of the r545 delivery onto `c4b6890f8`
(348 upstream commits across 12 hops, HOP-0..HOP-12) — was released as **`v20-c4b6890f8-r546`** and left `wip/`:
the 21-block set was re-cut at `c4b6890f8` (20 official `0000`-`0019` + temporary `0300`, tree
`823d2080b8ee66c26d271090a3b601591092d192`, deterministic tip `e21971323`), `0301` stayed retired (D301/D201/D203),
upstream's MoE cache stayed separate/dormant (D302), qwen4exp kept the delivery graph with upstream additions
unioned on measurement (D303), the final ladder was green on gfx1201/gfx1151/gfx1100, the personal fork's
`rdna-boosts` branch was re-cut to `e21971323` and pushed, and the campaign record moved whole to
[`../archive/work/upstream-rebase-261216/`](../archive/work/upstream-rebase-261216/README.md) — it is not kept
here as a stub.  Follow-up open item: `TODO` #443 (`gate-arch-variants.sh` at the final tree, `build-dl` done,
foreign gfx1100 library/gate owed).  See `WORKLOG.md` 261217.008-.011.

**Closed (r629, 2026-12-24).**  `upstream-rebase-261224/` - the re-base of the r628 delivery onto the 2026-12-24 upstream snapshot `9c6a37dab` (143 commits, 10 hops) - was released as **`v20-9c6a37dab-r629`** and left `wip/`: the 21-block set (20 official `0000`-`0019` + temporary `0300`, 0 optional) was re-cut on `9c6a37dab`, tree `f7b4958ebb9bc15328dc0fa6a525715943ec60ee`, derived tip `6e4e396d6`; `validate-set.sh`, `check-gen-docs.sh`, `check-offline-tests.sh`, `check-credit.sh`, `check-rung-file-sets.py`, `check-shlib-symbols.sh` (16/16) and `preserve.py` (LOST 0, FA 7742) all PASS; the full HOP-10/op/cross-arch ladder is recorded on tree `f7b4958eb`; the personal fork `rdna-boosts` branch was re-cut and pushed; the campaign record moved whole to [`../archive/work/upstream-rebase-261224/`](../archive/work/upstream-rebase-261224/README.md) and is not kept here as a stub.  Follow-ups: `TODO` #498 (pre-existing gemma4 prune null-buffer abort), #499 (APU `gate-uma-experts.sh` on `halo`), #500 (`pool_groups` server unit test).  See `WORKLOG.md` 261224.017-.027.

**Archived (r658, 2026-12-26).**  `pr-665-kv-park-bulk-move-r656/` — contributor PR #665 (base r656) — folded
into blocks `0012` + `0014` (bulk `cells_move()`/`mv()` for out-of-order unified-KV compaction) and moved whole
to [`../archive/work/pr-665-kv-park-bulk-move-r656/`](../archive/work/pr-665-kv-park-bulk-move-r656/RESOLUTION.md),
no stub left.  See `WORKLOG.md` 261226.028.


**Closed (r677, 2026-12-28).**  `upstream-rebase-261227/` -- the re-base of the r674 delivery onto the 2026-12-27
upstream snapshot `96585a55b` (39 commits, 4 hops; ping-pong re-cut at `fa786e7e9` for `--act-type bf16` and at
`96585a55b` for the final set) -- was released as **`v20-96585a55b-r677`** and left `wip/`: final 21-block set
(20 official `0000`-`0019` + temporary `0300`, 0 optional) on `96585a55b`, tree
`83bb8dc837e473ca18a4c1e861b620f4b2fc17fc`, derived tip `b72faa48b`; blockers resolved (`gate-hc-base-copy` with the
block `0006` MMB cache zombie-reuse fix and attributed anchor `a6aa7c878368`; `gate-gdn-epi` `GPU_MERGED=0,1,2`;
`gate-hc-fusions`, `gate-kv-residency`, `gate-prefill-fairness`/`duty`, `gate-fast-topk-penalties` with the
hipBLASLt pin); HOP-3 `a83f1919f`/`fd36a77cf` and HOP-4 carried; the HOP-4 GDN test-case signature drift fixed in
block `0000`; `main` merged/tagged/pushed, fork `rdna-boosts` refreshed, off-host container build on `radiance` in progress (`--verify-only` owed once
the worker reports).  Campaign
record moved whole to [`../../archive/work/upstream-rebase-261227/`](../../archive/work/upstream-rebase-261227/README.md)
and is not kept here as a stub.  See `WORKLOG.md` 261228.001/.002, `INVARIANTS.md` r676/r677,
`GREEDY-PURITY.md` §138/§139.

**Archived (r710, 2026-12-31).**  `vram-headroom-audit/` — the VRAM-headroom allocation audit — closed and
moved whole to [`../archive/work/vram-headroom-audit/`](../archive/work/vram-headroom-audit/README.md) with a
`RESOLUTION.md` (no stub left).  Consolidated summary: [`../VRAM-AUDIT.md`](../VRAM-AUDIT.md).  Its two code
findings shipped separately: F2/F4 at **r496** (bounded rocBLAS device memory + llama.cpp's per-context cuBLAS
workspace) and F1 at **r710**, block `0012` (run the 512 MiB H2D link calibration from table registration,
before the priming sizing fills the slab arena, so it is served from the slab rather than raw `cudaMalloc`).
The §5d QSA3-at-256-MiB crash did not reproduce on the r709 default-VMM build (server arm completes,
`free_min=124 MiB`); the legacy `pool_leg` path's lack of OOM fail-soft is recorded as an accepted limitation
in the record.  See `WORKLOG.md` 261231.006.

**Archived (r711, 2026-12-31).**  `slab-draft-aux-reserve/` — the slab's draft (aux) reserve accounting
error — FIXED in existing block `0019` and moved whole to [`../archive/work/slab-draft-aux-reserve/`](../archive/work/slab-draft-aux-reserve/README.md) with a
`RESOLUTION.md` (no stub left).  The `common` derived target+draft context reserve is now authoritative
(`llama_model_moe_cache_preflight_derived` -> `ggml_backend_dev_moe_cache_preflight_derived` ->
`ggml_cuda_slab_set_aux_reserve(bytes, derived)`), so a separate draft model's own model-load preflight can
no longer overwrite it with the flat weights-inclusive 3 584 MiB default; the `moe_cache_preflight` latch/max
is unchanged.  Measured one-card gfx1201 host-draft `SLAB_INIT aux` 3.50 -> 0.67 GiB and arena 21077.3 ->
23887.6 MiB (exactly the `MOE_EXPERT_CACHE_AUX_RESERVE_MIB=684` workaround), greedy text `668 chars
sha=462259bcfbc8` across no-draft/device-draft/host-draft, and gfx1100 `aux` 0.94 GiB derived / arena
14867.3 MiB.  No block added/renumbered/retired, `0300` unchanged, no new env/option/`#define`/TODO/numeric
row.  See `WORKLOG.md` 261231.008, `INVARIANTS.md` r711, `patches/README.md` 261231.008.

**Archived (2026-12-31, no delivery revision).**  `kv-residency-cleanup/` — the residue of the KV-residency
campaign — closed and moved whole to [`../archive/work/kv-residency-cleanup/`](../archive/work/kv-residency-cleanup/README.md)
with a `RESOLUTION.md` (no stub left).  Docs-only close-out, no delivery patch/block/release/env/option/`#define`
change: the residency gate (P0) had shipped at r206 and the derived pool size closed at r247; O1 (`--kv-grow`)
closed as **not offered** (its runtime path is only `--fit`'s probe and its known refusal mode on slab-armed MoE
shapes is worse than the OOM it avoids; the lossless `--kv-window` is shipped); the separate non-MTP draft
window closed as **already satisfied** by the draft models' own `attention.sliding_window` iswa caches
(measured r711: 27B DFlash2 draft 2560 cells / 26.56 MiB at `-c 32768`); O6, the target context and the
per-cache window exemption recorded; k-quant indexer keys added to `TODO.md`'s accepted limitations.  See
`WORKLOG.md` 261231.010.

**Archived (2026-12-31, no delivery revision) — NOT PLANNED.**  `vram-resident-slots/` — VRAM-resident slot
snapshots for `llama-server` (`TODO` #112, parked 2026-10-28, nothing implemented) — closed as **Not Planned**
and moved whole to [`../archive/work/vram-resident-slots/RESOLUTION.md`](../archive/work/vram-resident-slots/RESOLUTION.md)
(no stub left).  Maintainer decision: the risk vs benefit tradeoff is not worth it — the corner-case surface
(no snapshot handle/budget/accounting, OOM chain vs expert arena, hybrid/recurrent interleaved slots,
unified-cell state ambiguity, live-context-only lifetime, first-touch spike) is large, there is no measured
significant speed-up over the shipped r157 device-state path / host path, and the target VRAM-plentiful /
RAM-scarce case is already served by writing prompts/states to disk and by the host prompt cache and context
checkpoints.  Docs-only close-out: no delivery patch/block/release/env/option/`#define`/TODO open item change.
See `WORKLOG.md` 261231.011.

**Archived (r714, 2026-12-31).**  `fix-sched-step3-tail-gather-band-r711/` -- contributor PR #703
(`@zhq445078388`), the STEP3 tail-gather gate -- ACCEPTED and folded into existing blocks `0018`
(`tests/test-sched-step3-gather.cpp` + `tests/CMakeLists.txt`) and `0019` (`ggml/src/ggml-backend.cpp`), and
moved whole to [`../archive/work/pr-703-step3-tail-gather-r714/`](../archive/work/pr-703-step3-tail-gather-r714/RESOLUTION.md)
(no stub left).  The STEP3 tail-gather branch now honors `sched_input_gatherable()` like the main gather branch,
so a decode/verify-band update decline uses the scheduler copy path instead of letting the device gather take
over the routed op and hold off the deferred arena sizing (`1.4 -> 15.6 t/s` on the gfx1201 repro with `-lme 2`,
same `88 chars sha=0cf24a38e3c3`); prefill tails above the band still gather.  No block
added/renumbered/retired, no new env/option/`#define`/TODO/numeric row.  See `WORKLOG.md` 261231.018,
`INVARIANTS.md` r714, `patches/README.md` 261231.018.

**Archived (r716, 2026-12-31).**  `qsa-multistream-strip-r711/` -- contributor PR #704
(`@zhq445078388`), QSA multi-stream prefill query stripping -- ACCEPTED and folded into existing
blocks `0012` (`ops.cpp` + `indexer-topk.cu` + `tests/test-backend-ops/fusion.cpp` strided cases),
`0016` (`qwen4exp.cpp`: `LLAMA_QSA_SCORE_STRIP_MULTISTREAM`, single-stream-only causal trim,
per-strip `lightning_indexer_op_supported`, `QSA query strip:` debug census) and `0018`
(`tests/CMakeLists.txt` + `tests/test-qsa-multistream-strip.cpp`, required offline ctest), and moved
whole to [`../archive/work/pr-704-qsa-multistream-strip-r716/`](../archive/work/pr-704-qsa-multistream-strip-r716/RESOLUTION.md)
(no stub left).  The non-contiguous view strides are pinned by a real CPU op oracle and three
`test-backend-ops` cases; gate **96** `scripts/gate-qsa-multistream-strip.sh` proves the KLD is exact
on both the main multi-strip (2048 -> 2x1024) and the 1-token-tail (1025 -> 1024+1) shapes with the
kill-switch census.  No block added/renumbered/retired; new kill switch/diagnostic documented; numeric
row `r716-qsa-multistream-strip` (`exact`).  See `WORKLOG.md` 261231.022, `INVARIANTS.md` r716,
`patches/README.md` 261231.022.

**Archived (r743, 2027-01-02).**  `pr-724-win-ple-prefetch-r743/` -- contributor PR #724 (`@zhq445078388`),
Windows PLE `PrefetchVirtualMemory` page deduplication, contiguous-range coalescing, two-phase epoch-checked bitmap
commit and page-unit `LLAMA_PLE_CENSUS` accounting -- ACCEPTED and folded into existing blocks `0012`
(`src/llama-ple-prefetch-plan.h` + narrow `src/llama-host-prefetch.h` + `src/llama-mmap.cpp`), `0016`
(`src/models/qwen4exp.cpp`, last-touch Windows gather arm) and `0018` (`tests/CMakeLists.txt` +
`tests/test-ple-prefetch-plan.cpp`, required offline ctest), and moved whole here with a `RESOLUTION.md` (no stub
left).  The submission's `src/llama-mmap.h` additions were reworked to a narrow header so hub-header churn stays 0;
no block added/renumbered/retired; no new env/option/`#define`/`TODO`/numeric row.  The contributor's Windows 11 /
dual-R9700 arms remain theirs; local Linux/gfx1201 and gfx1100 (`fingon`) validation plus the Windows-target parse
are recorded in `WORKLOG.md` 270102.015, `INVARIANTS.md` r743 and `benchmarks/2027-01-02-pr724-win-ple-prefetch.md`.

**Archived (r744, 2027-01-02).**  `pr-726-wddm-remap-r744/` -- contributor PR #726 (`@zhq445078388`), Windows HIP WDDM
device-remap event kick (`GGML_MOE_DEVREMAP_WDDM_EVENT_KICK=1`), lock-free per-domain AR-dirty epoch skip
(`GGML_CUDA_WIN32_COMM_EPOCH_SKIP=1`), honest poll telemetry and cross-platform opt-in `n_tok == 1` async bypass
(`GGML_MOE_DEVREMAP_ASYNC_1TOK=0`) -- ACCEPTED and folded into existing blocks `0016` (`moe-expert-cache.cu`
last-touch + new `moe-wddm-remap-plan.h`), `0018` (`tests/CMakeLists.txt` + `tests/test-moe-wddm-remap-plan.cpp`)
and `0019` (`ggml-cuda.cu` last-touch), moved whole here with a `RESOLUTION.md` (no stub left).  No block
added/renumbered/retired; no new CLI option/`#define`/hub header/`TODO`/numeric row; one new opt-in end-user variable
plus three Windows kill-switches documented.  The contributor's Windows 11 / dual-R9700 arms remain theirs; local
Linux/gfx1201 and gfx1100 (`fingon`) validation is recorded in `WORKLOG.md` 270102.018, `INVARIANTS.md` r744 and
`benchmarks/2027-01-02-pr726-wddm-remap.md`.
