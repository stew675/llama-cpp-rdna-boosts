# PR #711 resolution -- MoE `cpu_ids_dev` cross-stream init ordering and rollback (r727, 2027-01-01)

**Submission.** Contributor PR #711 (`@zhq445078388` / `yikuaier <445078388@qq.com>`, branch
`wip/fix-moe-cpu-ids-init-order-r722`), one patch `0001-fix-moe-cpu-ids-init-order-r722.patch` (3 files,
+664/-10, cut against r722 and applying cleanly to the r726 tree), plus the campaign `README.md` and a
`wip/CAMPAIGNS.md` row.  Merged into `main` (`b8cfe90b`) for formal merged-PR acknowledgement and the whole
directory moved here (no stub).

**Assessment -- accepted; sound correctness/robustness fix, with test-integration polish.**  In
`ggml/src/ggml-cuda/moe-expert-cache.cu` `alloc_all_locked()`, the opt-in CPU-miss pool's cold sizing loop
published `t.cpu_ids_dev` / `cpu_ids_cap` / `cpu_ids_host` immediately after `cudaMemset(..., 0xFF)` was
enqueued asynchronously on the legacy default stream (stream 0).  ggml-cuda's compute streams are created
with `cudaStreamNonBlocking`, so they are not implicitly ordered with stream 0; a compute stream could read
the pointer before the `-1` fill completed.  The original loop also published `cpu_ids_dev`/`cap` before
`cpu_ids_host.assign()` (a `std::bad_alloc` there left a half-initialised table and an exception escaping
the C API), ignored the `cudaMemset` result, and had no rollback for a sync failure.  All claims in the PR
body/README check out against the code.  The fix:
1. counts eligible tables and reserves `init_pending` before any GPU allocation;
2. pre-allocates each table's host shadow before `cudaMalloc`, with fail-soft rollback on `bad_alloc`;
3. protects uncommitted device allocations with a local RAII guard (frees and clears all four table fields
   on any failure or exception);
4. synchronises the legacy default stream once per device on this cold path only, then commits the
   pre-allocated host buffers and device pointers in a `noexcept` swap;
5. leaves the default path untouched (`MOE_CPU_MISS_POOL` unset/`0` -> `moe_cpu_pool_disabled_by_env()`
   skips the whole block), with no new env var, CLI option, `#define`, hub-header edit or block.

**Polish and placement.**  The submitted test (`tests/test-moe-cpu-ids-init.cpp`) passes 64/64 under
Release/`-DNDEBUG` with `g++`/`clang++` `-Wall -Wextra -Werror` and all three `--legacy*` counterexamples
exit 1.  It is a mock state-machine mirror of the production loop rather than linked production code, so it
documents the intended contract; the production-path oracle is gate 87 (`scripts/gate-moe-cpu-pool.sh`, run
here on gfx1201 and gfx1100) plus the three-arch builds.  The delivery adds the test to the required offline
ctest list (`scripts/check-offline-tests.sh`, `scripts/README.md`, ten delivery tests).  Last-touch
ownership matches the PR's target: `ggml/src/ggml-cuda/moe-expert-cache.cu` -> block `0016`; `tests/CMakeLists.txt`
+ the new test -> block `0018` (explicit owner for the new file).  No block added/renumbered/retired, `0300`
unchanged, no new env/option/`#define`/TODO/numeric row.

**Integration.**  PR #711 merged into `main` (`b8cfe90b`), submission archived here.  Adapted patch committed
on the fork (`7fb59c577`, tree `0f963bf8ac692213fb4e761732601ce89c8f44d7`) and folded by
`scripts/fold-into-blocks.py --fix-whitespace` onto r726 (`base` `2836c22f3`, old tip `d4d3a0e23`):
`0016` `ggml/src/ggml-cuda/moe-expert-cache.cu`, `0018` `tests/CMakeLists.txt` + `tests/test-moe-cpu-ids-init.cpp`.
Release `v20-2836c22f3-r727`, tree `0f963bf8ac692213fb4e761732601ce89c8f44d7`, derived tip `fdfde7b`.

**Validation (tree `0f963bf8ac692213fb4e761732601ce89c8f44d7`, derived tip `fdfde7b`).**
`validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, rung 0 unexplained /
0 moved / 1 new, closure 22 within ratchet 32, block syntax 73 within 76, hub churn 0, credit 0 debt,
numeric 118 rows); whole-set `all` builds rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`) and gfx1151 (`halo`);
`check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt,
`test-moe-cpu-ids-init` required); `test-moe-cpu-ids-init` 64/64 + all three `--legacy*` RC=1 on all three
arches; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** against the r725 base; gate 87
`gate-moe-cpu-pool.sh` **PASS** on gfx1201 and gfx1100 (default/off silent and hash-equal, opt-in auto/fault
arms armed, `gpu_timeouts=0 gpu_overflows=0`, 0-ULP fault fallbacks, clean GPU journal), and a 2-device
`-sm layer` opt-in arm armed both devices and completed (`batches=460 jobs=1311`); `gate-host-pool.sh`
**64/64** (`83d058e8af9c`, tsplit `e8e834bc572a`); `gate-moe-promise.sh` PASS; `gate-host-expert-text.sh` 3/3
(`6081bf0ddec4`); `gate-moe-residency-repro.sh --quick` PASS (claim text `5b864cccc2a1`, evictions 9341,
acceptance 0.67568); `gate-fusion-alias-copy.sh` PASS; `gate-state-pipe.sh` PASS; `gate-spec-purity.sh
--no-probe --no-four-axis` PASS (q8_0 `0fc94bf844e5`, bf16 `9fde951db8b9`); `gate-moe-cache-cli.sh
--no-prefix` PASS; MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub
1024`, draft-mtp n3 vs none) `none == draft-mtp` all axes (R `9274 87870767ff66`, P `6226 83c8ddd5aac7`,
C `12654 8a6a5dbf15cb`, K `2173 b99f18798b64`); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (27B
Q8_0, 3-GPU tensor, q8_0 KV, TG 31.33 / 133.46 / 224.31 t/s); coherence 4B `111 chars sha=7e6229b260f6`
(1-GPU layer and 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars
sha=7e6229b260f6`; gfx1151 `MOE_CPU_MISS_POOL=auto` 35B arm dormant (0 armed lines, rc 0); `gate-optional-build.sh`
SKIP (0 optional); GPU journals clean on all three boxes.  The contributor's Windows 11 / 2x R9700 arms
(clang++/MSVC/Ninja UT, 3-arch warning audit, dual-card `MOE_CPU_MISS_POOL=0` parity and `=1` 2-round
`batches=27862 jobs=42165` run; `pool1_rounds_sha_equal=False` without their separate numeric-parity PR) are
recorded as theirs in `benchmarks/2027-01-01-pr711-moe-cpu-ids-init.md`; not reproduced on Windows here.
