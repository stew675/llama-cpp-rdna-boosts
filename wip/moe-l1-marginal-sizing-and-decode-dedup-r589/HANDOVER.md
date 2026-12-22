# HANDOVER — PR #602 promotion (2026-12-22)

## State

- **Campaign merged as WIP** on `main` (`cbfe5e90`, PR #602 reopened/updated by maintainer; contributor `@zhq445078388`).
- **Re-arm shortfall fix applied** in `main` `736a326f`; WIP patch is `0001-ggml-cuda-moe-l1-marginal-sizing-and-decode-dedup-r589.patch`
  with **SHA-256 `93a17adcab43cee3d9293e73b14642eb15cb28280d9afa9ac1e06c49c9b1236a`**.
- **Nothing is in `patches/`, `release.json`, or a release tag.** Current release remains `v20-6a72ead81-r594`
  (`base 6a72ead81`, tree `214c8860def24c9cecad7f71194b4ddc725faa3b`, tip `50d9d8055`).
- `~/llama.cpp` is clean on `rdna-boosts` @ `50d9d8055` (original r594 build); no test branch remains.
- Windows functionality preserved: r586 `MOE_EXPERT_HEATMAP_WIN32` / heat-map persistence unchanged;
  `MOE_EXPERT_SEED=eager` stays the default on every platform; the new re-arm scaling is guarded by
  `ggml_cuda_slab_enabled()` (Windows slab-off default path untouched).

## What the patch adds

- `MOE_EXPERT_CACHE_SIZING` (currently opt-in `0`): per-layer L1 slot sizing from the decode heat prior
  (`moe-expert-cache-plan.h` + `alloc_all_locked`/`settle_decide_locked`/`moe_cache_rearm` integration,
  shadow `SIZING=0` state, slab re-arm deficit sharing fix).
- `MOE_EXPERT_CACHE_DEDUP` (currently opt-in `0`): eager `moe_cache_update_host` routing-ID dedup; not wired
  into `devremap_prep_locked` (follow-up PR #584 still open).
- `tests/test-moe-cache-plan.cpp` Release-active `CHECK()` suite (19/19 with `-DNDEBUG`).

## Regression found and fixed

Root cause of the Linux draft-mtp cold-read regression:
at the prefill->decode drop the slab arena returns ~92-93% of sizing bytes; `moe_cache_rearm()` re-armed
stood-down layers sequentially and starved the last layer. Uniform sizing collapsed layer 47 `235 -> 74`
slots; `SIZING=1` collapsed it `192 -> 4`, raising colds `3427 -> 5503` and cold-reads `2372 -> 4538 MiB`.
Fix: compute the actual post-drop per-device budget (`cap - g_size_hold - intact resident bytes`) and scale
every stood-down layer target before allocation (guarded by `ggml_cuda_slab_enabled()`).

## Validation already done (gfx1201 / ROCm 10.2, r594 tree)

- `git apply --check --whitespace=error` clean; `test-moe-cache-plan` 19/19 Release (`-DNDEBUG`, 0 warnings).
- Windows portability / macro-brace-init / system-headers clean on added lines.
- Coherence: Qwen3.6-35B-A3B Q8_0 host-expert, 1 GPU `-sm layer` and 3 GPU `-sm tensor`, switches off/on:
  one text `d0b51bbdaadb` (1010 chars); Qwen3.5-4B Q8_0 default coherence unchanged.
- `gate-prefill-logits.sh`: PASS `0.000000 / 100.000 %`.
- `gate-host-pool.sh --no-faults`: PASS 57/57.
- `gate-moe-residency-repro.sh --quick --no-faults`: PASS (4/4 claim `86b796d314e3`, controls agree).
- Post-fix Flash-Next GSQ-RCO-IQ3_S (1x R9700, `ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`):
  - draft-mtp ABBA `00,10,11,01,01,11,10,00`: `0/0` TG 51.18, `1/0` 52.12 (+1.8%), `1/1` 51.52 (one noisy
    run 50.94), `0/1` 51.10; PP +0.2..0.4%; text `508 chars sha=eb2d066d918d` identical all arms.
  - no-MTP `00,10,11,11,10,00`: `0/0` TG 32.90, `1/0` 33.29 (+1.2%), `1/1` 33.36 (+1.4%); PP ~flat.
  - Uniform baseline improved too (colds 3699 -> 2700, TG 50.96 -> 51.13).

## Still owed before promotion (do not tag yet)

1. **Maintainer decision on defaults / scope** (default-on policy):
   - `SIZING` is now a small validated Linux win on both tested 1-GPU shapes and the earlier Windows A/B was
     +4.5% TG / +5.4% main effect; likely default ON with `MOE_EXPERT_CACHE_SIZING=0` kill switch.
   - `DEDUP` is neutral on Linux (`device remap` serves most tables; only ~10% eager IDs skipped) and its
     Windows effect is mixed/noise; decide default ON or keep opt-in (needs a documented decision).
   - Confirm block placement: recent `moe-expert-cache.cu` amendments landed in **block `0012`** (last toucher
     of the file; PR #573 patch 0002 and #588 did); the PR's original body named 0008. Derive line ownership
     with `git log --oneline -S'<symbol>' --reverse 6a72ead81..50d9d8055`, and use the MANIFESTS.md
     "Promotion re-cut" recipe. Do not create/renumber a block.
2. **Fold the WIP patch into the owning block** (likely `0012`; split hunks by line ownership, amend block
   commit with deterministic committer date, replay later blocks, regenerate `patches/` with
   `scripts/make-patches.sh`, re-cut optional artifacts — none today — update `release.json` via
   `scripts/make-release.sh`).
3. **Delivery records/docs for the shipped feature**:
   - add the `DIAGNOSTIC.md` §1.2 rows for `MOE_EXPERT_CACHE_SIZING` / `MOE_EXPERT_CACHE_DEDUP` with final
     defaults and scope (and `ENVIRONMENT.md` `MOE_EXPERT_CACHE_SLOTS` note);
   - update `patches/README.md` block note, `CONTRIBUTORS.md` row for `@zhq445078388` (PR #602; preserve any
     credit/trailer choice per `AGENTS.md`), `INVARIANTS.md` if appropriate, `WORKLOG.md`;
   - remove the WIP campaign from `wip/` (archive record under `archive/work/` per no-stub policy) and update
     `wip/CAMPAIGNS.md`, unless maintainer wants it retained.
4. **Full promotion gate ladder on the folded tree** (some were run on the WIP tree only):
   - `scripts/validate-set.sh`, whole-set `all` build, `check-shlib-symbols.sh`, `check-gen-docs.sh` (no CLI
     options changed), `check-credit.sh`, `check-rung-file-sets.py --old v20-6a72ead81-r594` (expect 0
     unexplained / N new), `check-windows-portability.sh`, `check-system-headers.py`,
     `check-macro-brace-init.py`, `check-tree-hygiene.sh`;
   - coherence 1 and 3-device tensor, `gate-prefill-logits.sh`, full `gate-host-pool.sh` (without
     `--no-faults`), full `gate-moe-residency-repro.sh`, MTP four-axis protocol,
     `llama-batched-bench -npl 1,4,8`;
   - cross-arch builds/coherence on `fingon` (gfx1100) and `halo` (gfx1151) if required by the release
     record, plus `check-gpu-faults.sh`.
5. **Release / fork refresh / containers** only after review and maintainer sign-off:
   tag `v20-<base>-r595` (or next revision), push delivery tag, `scripts/fork-refresh.sh --build --gates
   --push`, verify container tags on `radiance` per CONTAINERS.md.

## Quick resume

Repo is clean `main` @ `736a326f`; latest WIP handover/fix records are in `WORKLOG.md` 261222.021/.022 and
this file. `~/llama.cpp` has the canonical r594 build, not the WIP patch applied.
