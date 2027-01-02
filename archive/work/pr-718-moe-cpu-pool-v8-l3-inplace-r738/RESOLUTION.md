# PR #718 resolution -- CPU-miss MoE pool v8 L3 in-place CPU execution, watchdog, sync-rescue and async L3->L2 promotion (r738, 2027-01-02)

**Submission.** Contributor PR #718 (`@zhq445078388` / `yikuaier <445078388@qq.com>`, branch
`wip/moe-cpu-pool-v8-l3-inplace-r732`), one commit adding `wip/moe-cpu-pool-v8-l3-inplace-r732/` (README +
a 3,604-line patch cut against r732).  Merged into `main` for merged-PR acknowledgement; the whole directory
moved here (no `wip/` stub).

**Outcome:** accepted and adapted onto r737 as an **opt-in improvement, default `MOE_CPU_MISS_POOL=0`
unchanged**.  No block was added, renumbered or retired; no hub header, TODO or numeric class row was added.
The submission's core claims check out against the code and reproduce on Linux/gfx1201: the default/off arms
remain inert, the v8 L3 in-place path runs and promotes on a partial pinned-L2 shape (`-lme 2`), the
`wall_clock64()` watchdog and host sync-rescue/dirty-L3 rescue recover a timeout with the off greedy hash,
and the `MOE_CPU_V8_L3_INPLACE=0` kill switch restores the L2-only path.  The contributor's Windows 11 /
dual-R9700 silicon arms remain theirs; this box validated the Linux/gfx1201 tree and whole-set builds on
gfx1100 (`fingon`) and gfx1151 (`halo`).

## What shipped

- **Block `0001`** (`ggml/src/ggml-cuda/moe-cpu-pool-{plan.h,h,cu}`, new `tests/test-moe-cpu-pool-v8.cpp`):
  Scheme C 15-bit `[15..29]` `0x7FFF` L3 sentinel (`moe_cpu_id_encode_l3` / `moe_cpu_id_is_l3_sentinel` /
  `moe_cpu_id_l2_pool_slot`), unified `fb_flag` semantics (`NONE`/`GPU_COLD`/`HOST_RESCUE`) with
  `cpu_err_code` in the mapped doorbell page (zero page growth, 65152 B), real `wall_clock64()` `4/8/150 ms`
  two-stage watchdog with page-fault lease and calibrated spin fallback (`hipDeviceAttributeWallClockRate`),
  `moe_cpu_pool_v8_check_or_rescue` (same-safety-point 4 B D2H check into a lazy `ggml_host_alloc_new`
  pinned mirror, direct mapped-doorbell fallback, 0-ULP host rescue post kernel, dirty-L3 rescue via
  `cpu_ids_dev`, device fault latch), v8 L3 pre-gate defaults (`8.0` MiB/tok, `512.0` MiB excess) overridable
  by the existing `MOE_CPU_PREGATE_L3_*` knobs, and the pure-C++17 v8 policy helpers (2-bit 2-hit sketch,
  bandwidth/per-token token bucket, fault action selector, dirty-L3 rescue gate).
- **Block `0012`** (`ggml/src/ggml-cuda/mmvq-moe.cu`): conditional GPU fallback is launched only when
  `cold_base`/`cold_gate_base` are non-null; the GPU fallback kernels return for `MOE_FB_GPU_COLD` only
  (`!= 2` fail-closed); active L3 ops call `moe_cpu_pool_v8_check_or_rescue` and fall through to
  `moe_cpu_pool_v8_rescue_dirty_l3` when needed (pure-L2 dirty fallback skips host sync).
- **Block `0016`** (`ggml/src/ggml-cuda/moe-expert-cache.cu`): graph/DIO/`n_slices>0` fail-closed L3
  eligibility; `cpu_ids_has_l3` tracking through the host/partition/remap paths; post-DONE
  `slot_state == 5` full-`[0, host_bytes)` async promotion with try-lock `g_mutex` + leaf `g_promote_mu`
  deferred commit queue and full-pool cold-victim drain; `MOE_CPU_V8_PROMOTE` kill switch; preserves #711
  RAII init, #712 route/order isolation and #716 dirty-count API.
- **Block `0018`** (`tests/CMakeLists.txt`, `tests/test-moe-cpu-pool-v8.cpp`): Release-active pure-C++17
  contract (141 checks, 13 `--falsify-v8-*` RC=1), added to the required offline ctest list (thirteen
  delivery tests).

## Polish made here

1. **Rebased onto r737** (the submission was cut against r732 and the r737 release claimed that revision);
   new release is `v20-2836c22f3-r738`, old tip `5a8dd6590` / tree `940717c0...`, new tree
   `bfae305f...` / derived tip `7381cefbc`.  Folded by `scripts/fold-into-blocks.py --fix-whitespace` onto
   r737 with last-touch owners: `0001` (three pool files + explicit new test `tests/test-moe-cpu-pool-v8.cpp`),
   `0012` (`mmvq-moe.cu`), `0016` (`moe-expert-cache.cu`), `0018` (`tests/CMakeLists.txt`).
2. **Dropped the dead `MOE_CPU_V8_SYNC_RESCUE` knob**: the submission's README admitted it selected the
   same branch for `0` and `1` (`sync_rescue_env` was discarded), so the config field, parser argument,
   helper parameter and test assertions were removed.  The same-safety-point sync/rescue is unconditional
   for active L3 ops as designed.  Test count 143 -> 141 checks; all 13 falsify modes still RC=1.
3. **Documented the new variables**: tuning values in `ENVIRONMENT.md` §69
   (`MOE_V8_PROMOTE_MAX_GBPS`, `MOE_V8_PROMOTE_MAX_EXPERTS_PER_TOK`,
   `MOE_CPU_PREGATE_V8_L3_MIN_MIB_PER_TOK`, `MOE_CPU_PREGATE_V8_L3_EXCESS_MIB`), default-on kill switches in
   `DIAGNOSTIC.md` §69 (`MOE_CPU_V8_L3_INPLACE`, `MOE_CPU_V8_PROMOTE`) and the new `v8 l3_inplace_jobs=...`
   census/`status=7`; numeric row `r642-moe-cpu-miss-pool` note updated (class stays `opt-in`; no new row).
4. **Gate 87 extended** (`scripts/gate-moe-cpu-pool.sh`): three new arms on the partial-L2 shape (`-lme 2`):
   the v8 L3 arm must run `l3_inplace_jobs` and promote `l3_promote_ok > 0` with no fault; the
   `MOE_CPU_V8_L3_INPLACE=0` arm must suppress the `v8 l3_inplace_jobs=` line; the timeout-injection arm must
   latch and execute host rescue (`l3_host_rescues > 0`, `l3_fault_latched=1`).  Two no-`-lv` text arms were
   added and all new logs are included in the GPU-journal check.
5. **Required offline ctest**: `test-moe-cpu-pool-v8` added to `scripts/check-offline-tests.sh` and
   `scripts/README.md` (thirteen delivery tests).
6. **Records**: `CONTRIBUTORS.md` row (PR #718, `register`), `WORKLOG.md` 270102.005, `INVARIANTS.md` r738,
   `patches/README.md` 270102.005 amendment, `MANIFESTS.md` current delivery + gate 87/r738 row,
   `benchmarks/2027-01-02-pr718-moe-cpu-pool-v8-l3-inplace.md`, `wip/CAMPAIGNS.md`.

## Validation (tree `bfae305fbef3b2651fb596a00a70ac5276ce3541`, derived tip `7381cefbc`, release `v20-2836c22f3-r738`, base `2836c22f3`)

`validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 22 within
ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 6 new, hub churn 0, credit OK, numeric
119 rows); whole-set `all` builds rc 0 on gfx1201 (local), gfx1100 (`fingon`) and gfx1151 (`halo`);
`check-shlib-symbols.sh` 16/16 all three; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4
environment-exempt, thirteen delivery tests); `test-moe-cpu-pool-v8` 141/141 + 13/13 `--falsify-v8-*` RC=1,
`test-moe-cpu-pool-oracle` 301/0, `test-moe-cpu-pool` PASS, `test-moe-cpu-ids-init` 64/0 on all three
boxes; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; gate 87 `gate-moe-cpu-pool.sh` **PASS**
on gfx1201 (default/off/opt-in `e378db26a5fb`; v8 L3 jobs/promote >0, kill switch suppresses, timeout
latch+rescue, fault arms 0-ULP, journal clean) and gfx1100 (`default/off 0cc705e2ff62`, opt-in
`e378db26a5fb` non-exact expected, v8 arms PASS), gfx1151 APU `MOE_CPU_MISS_POOL=auto` dormant rc 0;
`gate-host-pool.sh` **64/64** (`83d058e8af9c`, tsplit `e8e834bc572a`); `gate-moe-promise.sh` PASS
(`c16ca3874bc2`); `gate-host-expert-text.sh` 3/3 (`6081bf0ddec4`, pin `bed4f0c88454`);
`gate-moe-residency-repro.sh --quick` PASS (`5b864cccc2a1`, evictions 9362, acceptance 0.67568);
`gate-fusion-alias-copy.sh`, `gate-state-pipe.sh`, `gate-spec-purity.sh --no-probe --no-four-axis`
(q8_0 `0fc94bf844e5`, bf16 `9fde951db8b9`), `gate-moe-cache-cli.sh --no-prefix`, `gate-optional-build.sh`
SKIP PASS; MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`,
draft-mtp n3 vs none) `none == draft-mtp` all axes (R `9274 87870767ff66`, P `6585 b396207c29ef`, C `11008`
`3d5a6d29dc55`, K `11615 89f78f64986c`; R generation 115.2 -> 208.4 t/s); `llama-batched-bench -npp 16 -ntg 32
-npl 1,4,8` rc 0 (27B Q8_0 3-GPU tensor q8_0 KV, TG 32.55 / 139.44 / 230.16 t/s); coherence 4B
`111 chars sha=7e6229b260f6` (1-GPU and 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb` (`fingon`),
gfx1151 4B `111 chars sha=7e6229b260f6` (`halo`); GPU journals clean all three.  Local perf spot-check on
Qwen4-35B-A3B Q4_K_M `-lme 2` `MOE_EXPERT_CACHE_MIB=1024` `-n 128`: off 31.2 t/s, v8 L3 off 29.2 t/s,
v8 default 36.3 t/s (+16.3 % vs off / +24.3 % vs L2-only), same greedy hash `c8295112decf`.
Not run: Windows/MSVC/dual-R9700 silicon arms (the contributor's), NVIDIA/CUDA compile (no NVIDIA host),
gfx1200 silicon.
