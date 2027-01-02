# PR #726 resolution -- Windows HIP WDDM device-remap event kick, AR-dirty epoch skip, honest poll telemetry and opt-in async bypass (r744, 2027-01-02)

**Submission.** Contributor PR #726 (`@zhq445078388` / `yikuaier <445078388@qq.com>`, branch
`wip/opt-wddm-remap-r735`), one commit adding the WIP campaign directory (`README.md` and
`0001-opt-wddm-remap-r735.patch`, 5 files / +2017 -70, cut against r735/r737).  Merged into `main` for merged-PR
acknowledgement (`ca26e3ae`); the whole directory moved here (no `wip/` stub).

**Outcome: accepted and integrated into existing blocks (`0016` + `0018` + `0019`), with the polish below.**  The
submitted offline suite and planner contract reproduced on Linux/g++/clang++ (180/180 checks, 16/16
`--falsify-wddm-remap-*` RC=1, built and passing in the whole-set build on gfx1201 and gfx1100); the cross-platform
opt-in arm was smoke-tested on gfx1201 with identical greedy text.  The Windows 11 / dual-R9700 silicon and MSVC /
3-arch Windows compile arms remain the contributor's (recorded in `benchmarks/2027-01-02-pr726-wddm-remap.md`).

## What shipped

- `ggml/src/ggml-cuda/moe-wddm-remap-plan.h` *(new, block 0016)*: pure C++17 `wddm_comm_epoch_state` /
  `wddm_comm_epoch_registry<MaxSlots>` (per-domain monotonic pending/flushed Snapshot-Flush-Advance, lock-free
  active/dirty scan) and the device-remap/poll-telemetry decision helpers (`wddm_remap_should_partial_repair`,
  `wddm_remap_map_needs_upload` with `mode_dirty`, cross-stream overwrite/reuse guards, event-kick/force-flush
  predicates).
- `ggml/src/ggml-cuda/ggml-cuda.cu` *(0019, last-touch)*: `GGML_CUDA_WIN32_COMM_EPOCH_SKIP=1` default-on lock-free
  dirty-domain skip at blocking-site `comm_flush`, `bool`-returning `ggml_cuda_win32_flush_active_comm_ex`/`_force`,
  caller-stream flush merge and `>= 1 ms` poll force flush, per-domain census fields (`epoch_skip`, `skipped_clean`,
  `stream_merged`), and marking of internal + non-internal all-reduce arms.
- `ggml/src/ggml-cuda/moe-expert-cache.cu` *(0016, last-touch)*: single pre-flush `cudaEventDisableTiming`
  `hipEventRecord` kick (`GGML_MOE_DEVREMAP_WDDM_EVENT_KICK=1` default, Windows HIP), honest poll telemetry
  (`poll_ge1ms_waits` vs `poll_force_comm_flushes`), and cross-platform opt-in `GGML_MOE_DEVREMAP_ASYNC_1TOK=0`
  (`n_tok == 1` async bypass + `dr_remap_ev`/`dr_map_stream` cross-stream guards; default 0 creates no `dr_remap_ev`),
  plus the always-on `mode_dirty` map re-upload check.
- `tests/test-moe-wddm-remap-plan.cpp` + `tests/CMakeLists.txt` *(0018)*: Release-active 180-check contract and 16
  `--falsify-wddm-remap-*` negative controls; added to the required offline ctest list (fifteen delivery tests).
- Docs: `DIAGNOSTIC.md` §1.2/§6 (`GGML_MOE_DEVREMAP_WDDM_EVENT_KICK`, `GGML_MOE_DEVREMAP_ASYNC_1TOK` pointer,
  `GGML_CUDA_WIN32_COMM_EPOCH_SKIP`, updated `GGML_CUDA_WIN32_SITE_FLUSH` census), `ENVIRONMENT.md` §1.2
  (`GGML_MOE_DEVREMAP_ASYNC_1TOK` opt-in), `CONTRIBUTORS.md` PR #726 `register`, `scripts/README.md` +
  `scripts/check-offline-tests.sh`.

## Polish on integration

1. Rebased the `tests/CMakeLists.txt` hunk onto r743's `test-ple-prefetch-plan` entry.
2. Gated the new `device remap WDDM opt` teardown line on non-Windows: default Linux `-lv 4` output is unchanged, and
   when the cross-platform async arm runs there it reports `event_kick=0`/`epoch_skip=0` rather than Windows defaults.
3. Marked successful non-internal Windows all-reduce arms (CE/NCCL/mixed/multi-ar) in
   `ggml_cuda_win32_comm_mark_ar_launched()` so the epoch skip cannot treat an explicit hybrid/ce/nccl launch as clean.
4. Folded by `scripts/fold-into-blocks.py --fix-whitespace` onto r743 (`base` `2836c22f3`, old tip `14230e4af`):
   `0016` (`moe-expert-cache.cu` last-touch + new header explicit), `0018` (`tests/CMakeLists.txt` + new test
   explicit), `0019` (`ggml-cuda.cu` last-touch; the submission named `0008`/`0001`/`0014`/`0016`, a layer fold keeps
   whole-file last-touch).  No block added/renumbered/retired, `0300` unchanged, no block message amendment, no new
   CLI option/`#define`/hub header/`TODO`/numeric row.

## Placement and validation

Release `v20-2836c22f3-r744`, base `2836c22f3`, derived tree `ebf5a1c3ebd395852f1e08503f1d4a574f428c1d`, derived tip
`8816c1cd13f6d04299ed38149fcbab12e71e617e`.

`scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 22 within ratchet
32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 5 new, hub churn 0, credit 69/301/0, numeric 120 rows,
host-alloc clean); whole-set `all` builds rc 0 on gfx1201 and gfx1100 (`fingon`); `check-shlib-symbols.sh` 16/16 both;
`check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt, fifteen delivery tests);
`test-moe-wddm-remap-plan` 180/180 + 16/16 falsify RC=1 both (Windows-target parse rc 0); `test-ple-prefetch-plan`
464/0 both; `gate-moe-devremap-partial.sh` PASS (`f3de03cd510f`, repairs 470/468); `GGML_MOE_DEVREMAP_ASYNC_1TOK=1`
smoke identical text `9ef48570a10a` (`async_1tok_bypass=153`); canonical `gate-prefill-logits.sh` **0.000000 /
100.000 %**; `gate-moe-promise.sh` PASS (`c16ca3874bc2`); `gate-host-pool.sh` 60/60 (`83d058e8af9c`);
`gate-host-expert-text.sh --quick` 2/2 (`6081bf0ddec4`); `gate-moe-residency-repro.sh --quick` PASS
(`5b864cccc2a1`, evictions 9342, acceptance 0.67568); `gate-optional-build.sh` SKIP; coherence 4B `111 chars
sha=7e6229b260f6` (1 GPU and 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`.  Not run / theirs: Windows 11 /
MSVC / dual-R9700 silicon and Windows 3-arch compile (contributor's), NVIDIA/CUDA compile, gfx1151 (`halo`
off-limits this session), gfx1200 silicon.
