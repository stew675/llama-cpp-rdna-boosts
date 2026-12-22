# wip/moe-l1-marginal-sizing-and-decode-dedup-r589

> **Status: PROMOTED (r595, 2026-12-22) -- folded into existing blocks `0008` + `0012`; `MOE_EXPERT_CACHE_SIZING` default ON (kill switch `=0`), `MOE_EXPERT_CACHE_DEDUP` opt-in default `0`; archived record only, NOT WIP.**
> **Base**: `v20-6a72ead81-r594` (`origin/main` `1914bf59`; llama.cpp base `6a72ead81`, release tree `214c8860def24c9cecad7f71194b4ddc725faa3b`). The campaign path keeps its original `-r589` name; the patch is re-cut against the r594 tree.
> **Patch**: single `0001-ggml-cuda-moe-l1-marginal-sizing-and-decode-dedup-r589.patch` (SHA-256 `93a17adcab43cee3d9293e73b14642eb15cb28280d9afa9ac1e06c49c9b1236a`; two switches, tests included; no patch 0002 and no `MOE_EXPERT_SEED` change).
> **Defaults**: both `MOE_EXPERT_CACHE_SIZING` and `MOE_EXPERT_CACHE_DEDUP` default to `0` (opt-in) on every platform on purpose -- see "Performance scope and defaults" below.
> **Documentation**: the switch rows live in this WIP README only; the delivery `DIAGNOSTIC.md` / `ENVIRONMENT.md` are not edited until promotion (the variables do not exist in a delivery build).
> **Linux gate**: maintainer validation pass + re-arm shortfall fix recorded under "Maintainer Linux validation" below; SIZING now wins on both tested Linux shapes; still opt-in `0` in WIP pending promotion decision.

This branch carries the revised `#573-0001` patch after the cross-family review fixes. Patch `0002`
(Windows heat-map persistence and the former Windows-only `MOE_EXPERT_SEED=lazy` default) landed separately in
r586; its Windows functionality is preserved unchanged and is not part of this patch.

## What this changes

- **`MOE_EXPERT_CACHE_SIZING` (default `0`, opt-in)**: when identity placement did not fire,
  `MOE_EXPERT_CACHE_SLOTS=0`, and a decode-band heat prior exists, redistributes each device's L1 budget across
  layers by deterministic greedy marginal prior mass per slot byte. Keeps gate/up/down and multi-GPU split slot
  counts uniform per layer, preserves the decode/verify representability floor, and falls back to uniform when no
  prior / fewer than 2 layers / infeasible floors.
  - Initial sizing and the movable-boundary slab steady re-arm growth are both covered.
  - The shadow `SIZING=0` state tracks legacy slot/settle/availability state so `t.identity` / shared-expert
    dispatch follow `SIZING=0` while the modeled capacity and stood-down trajectory stay in sync. This parity is
    conditional, not "by construction".
  - Re-arm shortfall now clamps the shadow targets to the achieved count; the settle gate matches stood-down bytes
    per `(device, expert_bytes)` class; initial allocation shortfall also syncs the shadow estimate.
  - Greedy is optimal for the relaxed single per-device budget; with integer slots/floors/heterogeneous per-slot
    bytes it is deterministic greedy, and under `-sm tensor` multi-device budgets it is a multi-dimensional
    knapsack heuristic. Docs comments were narrowed accordingly.
- **`MOE_EXPERT_CACHE_DEDUP` (default `0`, opt-in)**: collapses the `n_used * n_tok` routing IDs in eager
  `moe_cache_update_host` to first-appearance unique IDs before driving `access_locked` (the full `used` vector
  still drives `t.heat` / `t.heat_dec`). The default device-remap lag-replay path (`devremap_prep_locked`) is
  not deduplicated by this patch; that wiring is the separate synergy follow-up in `#584`.
- **Review fixes included**: re-arm shortfall shadow state, per-table / per-`expert_bytes` settle-gate matching,
  initial-allocation shortfall shadow sync, teardown census now prints `L1 sizing=uniform` whenever the planner
  did not apply (`marginal` only when applied), and over-claiming comments/docs removed.

## Tests (CPU-only and Windows 11 Release build)

- Added `tests/test-moe-cache-plan.cpp` and registered it in `tests/CMakeLists.txt`.
- Covers the existing 14 planner/legacy-parity checks and 2,400 randomized transitions plus new checks for:
  - opt-in defaults and `SIZING=0` / `DEDUP=0` baseline behavior;
  - re-arm shortfall shadow (including the observed `want=387 -> got=95` case and untouched-layer preservation);
  - per-`(device, expert_bytes)` stood-down byte matching (no cross-size credit; insufficient remainder
    discarded);
  - initial-allocation shortfall shadow sync;
  - no-op plan reporting (`applied=false` when the greedy pass cannot move a slot).
- The checks use a Release-active `CHECK()` macro (it prints the failing condition and aborts), not `assert()`,
  so the suite is non-vacuous with `-DNDEBUG`; verified with `g++ -O2 -DNDEBUG -Wall -Wextra` (19 `[PASS]`
  lines, 0 warnings) and through the CMake target.
- CPU-only build/run (no HIP/CUDA):
  ```
  cmake -S . -B <build> -DLLAMA_BUILD_TESTS=ON -DGGML_HIP=OFF -DGGML_CUDA=OFF
  cmake --build <build> --target test-moe-cache-plan -j 4
  ctest --test-dir <build> -R '^test-moe-cache-plan$' --output-on-failure
  ```
  Result: target built, ctest `1/1 Passed`; the check harness is now active in Release builds.

## Windows 11 real-silicon verification (r589 baseline + this patch)

Host: Windows 11 WDDM, AMD Adrenalin 26.12.1, 1x AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB) selected with
`HIP_VISIBLE_DEVICES=1`, Core Ultra 7 270K Plus, 64 GiB RAM. Model: Qwen3.8-Flash-Next GSQ-RCO IQ3_S. Release
build with TheRock runtime DLLs copied from the existing r589 build: `BUILD_SHARED_LIBS=ON`, `GGML_BACKEND_DL=ON`,
`GGML_HIP=ON`, `AMDGPU_TARGETS=gfx1201`, `LLAMA_BUILD_TESTS=ON`, `LLAMA_BUILD_SERVER=ON`, Clang 23.0.0
(the first link attempt needed the Windows SDK `mt.exe` directory on `PATH`; after that the build linked rc=0).

### Build and unit gates

| Check | Result |
|---|---|
| `test-moe-cache-plan.exe` | contributor run: **18/18 [PASS]** on the original assert harness; the merged harness is `CHECK()`-based and was re-verified on Linux Release (19/19) |
| `test-arg-parser.exe` | **all tests OK**, rc=0 |
| `test-llama-archs.exe -a qwen4exp` | **all 5 test(s) passed**, rc=0 |
| `test-backend-ops.exe test -o MUL_MAT_ID -b ROCm0` | **1793/1793 tests passed**, rc=0 |
| `MOE_EXPERT_CACHE_SELFTEST=1 test-backend-ops.exe test -o ADD -b ROCm0` | **180/180 tests passed**, rc=0 |

All Windows server runs loaded the frozen IQ3_S prior from a read-only temp copy
(`%TEMP%\rdna4_p573_ab_prior\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S.moe-heatmap`, original SHA-256
`1f4256a704c547cb523e70ec334f21ce74a843857410d5d64b27c48b49178942`), with `MOE_EXPERT_HEATMAP=1`,
`MOE_EXPERT_HEATMAP_DIR` pointing at that directory, `MOE_EXPERT_SEED=eager`, and
`--load-mode dio --lazy-mode on --lazy-size 512`. Every run logged:

```
heat_map_open_locked: heat map ...\rdna4_p573_ab_prior/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S.moe-heatmap is read-only; loading and seeding from it, not updating it
heat_map_load_locked: loaded 144 heat entries from ...\rdna4_p573_ab_prior/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S.moe-heatmap
```

Greedy completion settings for every case: `temperature=0`, `top_k=1`, `top_p=1`, `seed=42`,
`ignore_eos=true`, `cache_prompt=false`, `n_predict=256`; prompt was a non-repeating 850-token English technical
prompt. All 15 successful runs (8 Config 1 + 6 Config 2 + 1 slab diagnostic) produced the **same full output
SHA-256**:
`c961f979d66662122e9c89701633d61eed75f6e99d1b2b8ab8f488003b1f914a`.

### Config 1: Linux -3% shape (draft-mtp, c=8192, 2x2 A/B)

Flags: `-c 8192 -ctk q8_0 -ctv q8_0 -fa on -b 1024 -ub 1024 -cmoe -lme auto -np 1`, draft-mtp
(`-md mtp-Qwen3.8-Flash-Next-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 4`). Two reps per arm in
mirrored ABBA order: `00, 10, 01, 11, 11, 01, 10, 00`. Draft acceptance was identical in all 8 runs:
`173/326` accepted drafts.

| Arm (SIZING/DEDUP) | PP t/s mean [min-max] | TG t/s mean [min-max] | dPP vs 0/0 | dTG vs 0/0 | L0 slots | L1 teardown line |
|---|---:|---:|---:|---:|---:|---|
| `0/0` | 72.81 [68.21-77.42] | 29.34 [29.18-29.51] | -- | -- | 246 | `uniform` (`applied=0 layers=0`) |
| `1/0` | 77.09 [76.88-77.29] | **30.66** [30.59-30.74] | +5.88% | **+4.50%** | **385** | `marginal` (`applied=1 layers=48 min/med/max=192/240/385`, prior `96.01%->96.79%`) |
| `0/1` | 76.38 [76.18-76.58] | 29.01 [28.60-29.42] | +4.90% | -1.12% | 246 | `uniform` (`applied=0 layers=0`), `decode_dedup=on (raw=596160 uniq=383844 skipped=35.6%)` |
| `1/1` | 77.67 [77.28-78.06] | **30.84** [30.71-30.98] | +6.67% | **+5.11%** | **385** | `marginal` (`applied=1 layers=48 min/med/max=192/240/385`, prior `96.01%->96.79%`), `decode_dedup=on` |

- Main effect of SIZING (arms `1/0` + `1/1` vs `0/0` + `0/1`): **TG +5.40%**, PP +3.73%.
- Main effect of DEDUP (arms `0/1` + `1/1` vs `0/0` + `1/0`): TG -0.25%, PP +2.77% (PP has a visible
  first-run cold effect; TG is the primary signal).
- Cache telemetry (representative runs): `0/0` hit `95.69%`, fills `54646`, H2D `16503.1 MiB`; `1/0` hit
  `96.41%`, fills `53437`, H2D `13980.7 MiB`; `1/1` hit `94.45%`, fills `53145`, H2D `13922.6 MiB`.
  DEDUP changes per-expert admission/LFRU bookkeeping and lowers the reported hit rate in this eager shape
  (denominator becomes unique per call); outputs stay bit-exact.
- Device-remap telemetry in every Config 1 run: `device remap: 0 tables served, 11955 of 11955 offers declined`,
  so the eager host hook is actually exercised on this Windows r589 baseline and DEDUP is not inert here.
- Required `applied=0 -> uniform` assertion is met. Raw teardown lines:
  ```
  L1 sizing=uniform (applied=0 layers=0 min/med/max=0/0/0 identity=0 prior=0.00%->0.00%) decode_dedup=off (raw=0 uniq=0 skipped=0.0%)
  L1 sizing=marginal (applied=1 layers=48 min/med/max=192/240/385 identity=0 prior=96.01%->96.79%) decode_dedup=off (raw=0 uniq=0 skipped=0.0%)
  L1 sizing=uniform (applied=0 layers=0 min/med/max=0/0/0 identity=0 prior=0.00%->0.00%) decode_dedup=on (raw=596160 uniq=383844 skipped=35.6%)
  L1 sizing=marginal (applied=1 layers=48 min/med/max=192/240/385 identity=0 prior=96.01%->96.79%) decode_dedup=on (raw=596160 uniq=383844 skipped=35.6%)
  ```
- Standard Windows slab is OFF by default, so **no re-arm happened**: L0 stayed `385->385` in both marginal arms,
  `arena alloc failures=0`, no `re-armed uniformly at` warnings, PLE census `0 fallbacks, 0 errors`, clean teardown.

### Config 2: standard 1-GPU shape (no-MTP, c=32768)

Flags: `-c 32768 -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 2048 -cmoe -lme auto -np 1`, No-MTP, same DIO/prior/env.
Two reps per arm in mirrored order: `00, 10, 11, 11, 10, 00`.

| Arm (SIZING/DEDUP) | PP t/s mean [min-max] | TG t/s mean [min-max] | dPP vs 0/0 | dTG vs 0/0 | L0 slots | L1 teardown line |
|---|---:|---:|---:|---:|---:|---|
| `0/0` | 126.20 [125.75-126.66] | 22.80 [22.60-23.00] | -- | -- | 260 | `uniform` (`applied=0 layers=0`) |
| `1/0` | 126.57 [123.44-129.70] | 23.26 [23.01-23.51] | +0.29% | +2.02% | **399** | `marginal` (`applied=1 layers=48 min/med/max=192/260/399`, prior `96.87%->97.59%`) |
| `1/1` | 129.17 [128.56-129.77] | 23.89 [23.74-24.04] | +2.35% | +4.78% | **399** | `marginal` (`applied=1 layers=48 min/med/max=192/260/399`, prior `96.87%->97.59%`), `decode_dedup=on` |

- SIZING lowers H2D traffic from `14923.3 MiB` to `12771.7 MiB` and raises hit rate `93.86% -> 94.81%`,
  while L0 goes `260 -> 399`. All 6 runs had `arena alloc failures=0`, PLE `0 fallbacks, 0 errors`, clean exits,
  identical greedy output and `device remap: 0 tables served, 37008 of 37008 offers declined`.
- DEDUP only skipped `0.6%` of IDs in single-token decode (`378570 -> 376359`), so the `1/1` vs `1/0` difference
  is small/noise-dominated and not attributable to DEDUP from two reps.
- PP had one lower `1/0` run (`123.44`); mean PP deltas are therefore modest (+0.29% / +2.35%), while the
  TG direction (+2.02% for `1/0`) is consistent with the Linux 1-GPU observation (~+0.9% PP / +2.6% TG).

### Optional slab diagnostic (Config 1, SIZING=1, DEDUP=0, slab ON)

One safe diagnostic run with `GGML_CUDA_SLAB=1 GGML_CUDA_SLAB_STATS=1`: output SHA unchanged, clean exit rc=0,
PLE `0 fallbacks, 0 errors`, no severity-E errors, no hang, no high-commit warning
(`SLAB_INIT ... avail commit 84.75 GiB`). PP `97.89 t/s`, TG `23.40 t/s` (slab overhead, single diagnostic rep).
It reproduced the same **fail-soft re-arm shrink class** described in `linux-slowdown-analysis.md`:

```
alloc_table_locked: layer=47 role=blk.47.ffn_gate_exps.weight: 197 slots requested, only 27 fit; sizing the arena to 27 slots
alloc_table_locked: arena alloc failed for layer=47 role=blk.47.ffn_up_exps.weight (197 slots x 870400 B); cache disabled for this table
alloc_table_locked: layer=47 role=blk.47.ffn_up_exps.weight: 98 slots requested, only 34 fit; sizing the arena to 34 slots
moe_cache_rearm_layer_locked: layer 47 re-armed uniformly at 34 slots (the sizing pass had 197): the arena is smaller than it was then
report_locked: VRAM budget: requested=auto MiB/device, free-clamped=1, arena alloc failures=1 (fail-soft)
report_locked: L1 sizing=marginal (applied=1 layers=48 min/med/max=192/224/333 identity=0 prior=94.40%->95.28%) decode_dedup=off (raw=0 uniq=0 skipped=0.0%)
```

The slab run started with a 22.12 GiB WDDM VMM slab, dropped to a smaller steady arena
(`SLAB_STATS wide-drop ... arena_resident=16984.4 MiB`), then re-armed 30 stood-down tables; L0 stayed at 333,
while layer 47 fell from the sizing target of 197 to 34 slots via the allocator retry chain. The `arena alloc
failures=1 (fail-soft)` is the diagnostic event being probed, not a process crash. This is the same mechanism as
the Linux `layer 0 re-armed uniformly at 95 slots (the sizing pass had 387)`, with different Windows slab geometry.

## Maintainer Linux validation (gfx1201 / ROCm 10.2, r594 tree)

Validation run by the maintainer on 2026-12-22 after the campaign merge:

- **Build and unit checks.** Patch applies cleanly to the r594 tree (`git apply --check --whitespace=error`);
  incremental whole-set build of the affected TU and clients succeeds; `test-moe-cache-plan` passes 19/19 with
  `-DNDEBUG` active (19 `[PASS]` lines, no compiler warnings); `check-windows-portability`,
  `check-macro-brace-init` and `check-system-headers` are clean on the added lines (Windows functionality of
  the r586 heat-map persistence is untouched).
- **Default path (opt-in off).** Same-seed coherence on Qwen3.5-4B Q8_0 (1 GPU) unchanged; MoE host-expert
  coherence on Qwen3.6-35B-A3B Q8_0 (1 GPU `-sm layer` and 3 GPU `-sm tensor`, `-ncmoe 24 -lme 8`) gives one
  text (`d0b51bbdaadb`, 1010 chars) with the switches off and on; canonical `gate-prefill-logits.sh` PASS
  `0.000000 / 100.000 %`; `gate-host-pool.sh --no-faults` PASS 57/57; `gate-moe-residency-repro.sh --quick
  --no-faults` PASS 4/4 claim `86b796d314e3` plus rows-host/pressure/trigger controls.
- **Regression source found and fixed (re-arm shortfall).** On the 1x R9700 Flash-Next MTP shape the
  prefill->decode drop left the slab arena with ~92-93% of the sizing bytes.  `moe_cache_rearm()` re-armed
  stood-down layers one at a time in layer order, so the highest-numbered layers absorbed the whole deficit:
  uniform sizing made layer 47 go `235 -> 74` slots; `SIZING=1` gave earlier layers more slots and made layer
  47 go `192 -> 4` slots (a 98% collapse), which caused the cold-read regression (colds 3427 -> 5503,
  cold-reads 2372 -> 4538 MiB, TG -1.3%).  The fix computes the actual post-drop budget per device (`cap -
  g_size_hold - intact resident bytes`) and scales every stood-down layer's re-arm target by the shortfall
  before allocation, so the deficit is shared instead of starving the last layers.  It is guarded by
  `ggml_cuda_slab_enabled()` (Windows slab-off default behavior unchanged).  After the fix there are no
  `re-armed uniformly` / alloc shortfalls, text is unchanged (`508 chars sha=eb2d066d918d` across all arms),
  and the MTP ABBA gives `0/0` TG 51.18, `1/0` 52.12 (+1.8%), `1/1` 51.52 (one noisy run), `0/1` 51.10; PP
  +0.2..0.4%.  No-MTP mirrored gives `0/0` TG 32.90, `1/0` 33.29 (+1.2%), `1/1` 33.36 (+1.4%); PP ~flat.
- **DEDUP** remains neutral on Linux: `device remap` serves most tables and only ~9-10% of eager IDs are
  skipped; wiring it into the devremap lag path is the separate #584 follow-up.
- **Conclusion.** The cold-read regression was the re-arm starvation bug, and the fix turns `SIZING` into a
  consistent small Linux win on both tested shapes (plus a better baseline: uniform-sizing layer 47 also
  improves, colds 3699 -> 2700).  Both switches stay opt-in `0` in WIP pending the promotion decision.

## Performance scope and defaults (read this before enabling)

This PR deliberately does **not** claim cross-platform speedups; both switches stay opt-in (`0`) until a Linux
gate and shape-specific A/B confirm a win:

- **Windows 11 here (r589, slab OFF for Config 1/2)**: marginal sizing is positive on both tested shapes
  (+4.50% TG for Config 1 `1/0`, +5.40% main effect; +2.02% TG for Config 2 `1/0`), with lower fills/H2D and
  bit-exact output. The Linux -3% slowdown was **not** reproduced on Windows default when no re-arm shortfall
  occurs.
- **Windows 11 slab ON diagnostic**: enabling `GGML_CUDA_SLAB=1` reproduced the shrink/re-arm fallback
  (`197 -> 34` slots on layer 47, one fail-soft allocation failure) while staying safe and bit-exact. This
  supports the analysis that the Linux regression is tied to re-arm/allocator shrink, not to the initial marginal
  plan when it fits; Linux's `95 vs 387` was not reproduced numerically on Windows.
- **Earlier Windows table (r571)**: the previously reported +2.12% No-MTP TG, +14.50% MTP TG, +9.70% No-MTP PP
  and +7.43% MTP PP combined **0001 + patch 0002** (Windows heat-map persistence and a Windows-only lazy seed
  default, later rejected and removed in r586) against a base without a persisted Windows prior. It is not a clean
  measurement of 0001 alone.
- **Linux ROCm 10.2, 1x gfx1201, GSQ-RCO-IQ3_S, frozen prior** (maintainer's review evidence):
  - on the 1-GPU shape: about +0.9% PP / +2.6% TG;
  - in `-c 8192 -b/-ub 1024 draft-mtp`: the default path was about 3% slower in TG, with
    `layer 0 re-armed uniformly at 95 slots (the sizing pass had 387)`.
- Root-cause analysis (CPU offline replay + allocator simulation) found the fat L0 tail and 5% allocator
  descent; the Windows slab diagnostic now confirms the same class of live re-arm shrink on this host.
- Consequently both switches remain **opt-in (default 0) on all platforms** until a Linux gate and shape-specific
  A/B confirm a win.

## Compatibility notes

- Does not include patch 0002 (landed in r586); no Windows `MOE_EXPERT_SEED` default change; no frozen prior files
  touched. Original prior SHA-256 values were verified unchanged after every run.
- Keeps `moe_cache_dedup_ids(const std::vector<int32_t> & ...)`, `g_decode_dedup`, and
  `t.dedup_seen / dedup_gen / dedup_used` for the follow-up synergy PR. `#584` carries the devremap wiring on top
  of this patch and `#579`; its dependency numbering should point at this new PR when submitted.
- Patch applies to the clean r594 tree with `git apply --check --whitespace=error` (LF, no trailing whitespace).

## Files

- `ggml/src/ggml-cuda/moe-expert-cache-plan.h` (new)
- `ggml/src/ggml-cuda/moe-expert-cache.cu`
- `tests/test-moe-cache-plan.cpp` (new)
- `tests/CMakeLists.txt`
- This WIP README registers the two opt-in switches and their scope; no delivery `DIAGNOSTIC.md` /
  `ENVIRONMENT.md` edit is carried by the WIP merge.
