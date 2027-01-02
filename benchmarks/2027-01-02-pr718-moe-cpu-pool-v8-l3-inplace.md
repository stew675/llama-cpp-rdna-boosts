# PR #718 — CPU-miss MoE pool v8 L3 in-place, watchdog, sync-rescue and async L3->L2 promotion (r738, 2027-01-02)

**Submission:** contributor PR #718 (`@zhq445078388`).  **Outcome:** accepted and adapted onto r737 as an
opt-in sub-mode of `MOE_CPU_MISS_POOL` (default `MOE_CPU_MISS_POOL=0` unchanged); dead
`MOE_CPU_V8_SYNC_RESCUE` no-op knob dropped; records in
`archive/work/pr-718-moe-cpu-pool-v8-l3-inplace-r738/RESOLUTION.md`.

**Tree:** `bfae305fbef3b2651fb596a00a70ac5276ce3541`, derived tip `7381cefbc`, release
`v20-2836c22f3-r738`, base `2836c22f3`.  Blocks `0001` (pool plan/header/impl + new
`tests/test-moe-cpu-pool-v8.cpp`), `0012` (`mmvq-moe.cu`), `0016` (`moe-expert-cache.cu`), `0018`
(`tests/CMakeLists.txt`); no block added/renumbered/retired.

## What the contributor claimed (Windows 11 / dual R9700 gfx1201)

- Default OFF conservation: 0 pool log lines, equal token CSV/content UTF-8 SHA.
- `-lme 2` L3 arm (+ `-lme 2`, 2 GiB L2): +36.75 % / +35.30 % TG (`-75.1 %` / `-75.8 %` bounce), equal
  hashes; timeout injection recovered on L3 (`to=1 latch=1 rescues=2`) with equal hashes.
- Mixed L2/L3 arm geomean +12.68 %; `-sm tensor` dormant `t2048` 0.99714; AUTO protects vs FORCE at `t64`.
- Offline Release 143 checks + 13 falsify RC=1, 3-arch Windows compile 0 warnings, patch hygiene clean.
- Linux builds/tests not run by contributor (`gfx1100`/`gfx1151` compile-checked only).

## Independent validation here (Linux, ROCm 10.2)

- `test-moe-cpu-pool-v8` 141/141 checks (after dropping the dead sync-rescue knob assertions) + all 13
  `--falsify-v8-*` RC=1; `test-moe-cpu-pool-oracle` 301/0, `test-moe-cpu-pool` PASS,
  `test-moe-cpu-ids-init` 64/0 on gfx1201/gfx1100/gfx1151.
- Whole-set `all` build rc 0 on gfx1201 (local), gfx1100 (`fingon`), gfx1151 (`halo`);
  `check-shlib-symbols.sh` 16/16 all three; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS
  (4 environment-exempt; thirteen delivery tests).
- Gate 87 extended with v8 arms and PASS on gfx1201 and gfx1100: L3 jobs/promotions > 0 on `-lme 2`,
  `MOE_CPU_V8_L3_INPLACE=0` suppresses the v8 census, timeout injection latches + rescues; gfx1151 APU
  `MOE_CPU_MISS_POOL=auto` dormant rc 0.  gfx1201 hashes default=off=opt-in `e378db26a5fb`; gfx1100
  default/off `0cc705e2ff62`, opt-in `e378db26a5fb` (non-exact CPU arithmetic expected there).
- Fault arms on the v8 L3 shape: on Qwen4 Q4_K_M with `-lme 2` and `MOE_EXPERT_CACHE_MIB=1024` (64-token
  no-`-lv` probe, hash `4aa8ab0e0f1d`) `timeout`/`invalid`/`overflow` all match off; in gate 87 the
  `-lme 2` L3 arms show `timeout` latching and executing `v8 sync-rescue recovered` plus
  `dirty-l3 rescue recovered`, `invalid` latching plus sync-rescue, `overflow` dirty-l3 rescue, all on
  `e378db26a5fb` on gfx1201.
- Local perf spot-check, Qwen4-35B-A3B Q4_K_M `-lme 2`, `MOE_EXPERT_CACHE_MIB=1024`, 1 GPU `-n 128`:
  lib = off 31.2 t/s / L2-only (`MOE_CPU_V8_L3_INPLACE=0`) 29.2 t/s / v8 default 36.3 t/s (+16.3 % vs
  off, +24.3 % vs L2-only), same greedy hash `c8295112decf`.  This is a short spot-check, not a timing
  record; it supports the direction of the contributor's +35 % claim on this box.
- Standard release gates: `gate-prefill-logits.sh` 0.000000 / 100.000 %; `gate-host-pool.sh` 64/64;
  `gate-moe-promise.sh` PASS; `gate-host-expert-text.sh` 3/3; `gate-moe-residency-repro.sh --quick` PASS;
  `gate-fusion-alias-copy.sh`, `gate-state-pipe.sh`, `gate-spec-purity.sh --no-probe --no-four-axis`,
  `gate-moe-cache-cli.sh --no-prefix`, `gate-optional-build.sh` SKIP PASS; MTP four-axis Protocol A on
  Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU `-n 3000` bf16 KV `-b/-ub 1024` n-max 3: `none == draft-mtp` on all
  axes (R `9274 87870767ff66`, P `6585 b396207c29ef`, C `11008 3d5a6d29dc55`, K `11615 89f78f64986c`);
  `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (TG 32.55 / 139.44 / 230.16 t/s); coherence
  local 4B `111 chars sha=7e6229b260f6`, fingon 9B `116 chars sha=0fcee4c7c9cb`, halo 4B
  `111 chars sha=7e6229b260f6`.
- Not run: Windows/MSVC/dual-R9700 silicon (contributor's), NVIDIA/CUDA compile, gfx1200 silicon.
