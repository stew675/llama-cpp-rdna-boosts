# PR #637 — slab-inactive pipeline staging depth capped against live free-VRAM headroom (r632)

Contribution: `@zhq445078388`, PR #637, base `v20-6a72ead81-r628`; submission archived under
`archive/work/pr-637-sched-pipe-wddm-cap-r628/`.  Folded into block `0019` only.

## Claim assessment

The submission's mechanism is sound: `sched_pipe_free_vram_rule()` treated a live `fr == 0 && tot > 0` reading as
unknown and returned depth 3, so the scheduler planned a non-slab ring at a live reading of 0 and retried
`stage_buffer()` on every host-weight split.

The "attempting a 3 x 850 MiB = 2,550 MiB allocation on 0.0 MiB free" premise is corrected: the backend's
`optional_alloc_within_free_cap()` floor (`GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB`, default 768 MiB, from r572)
already refused the actual over-headroom allocation on every HIP build with an inactive slab.  The scheduler's
depth decision was inconsistent with that floor; the PR aligns it, degrades to depth 0 cleanly, re-enables on
recovery, and re-caps/releases dropped slots when a held ring grows.  The contributor's Windows WDDM A/B showed
near-identical throughput (within noise) and exact text parity, which is expected: the allocation was already
refused; the change removes the futile scheduler planning/retries.

## Adaptations

- Growth-while-held re-cap gated on `sched_pipe_wddm_cap_enabled()` so the kill switch `GGML_SCHED_PIPE_WDDM_CAP=0`
  restores the exact pre-patch path.
- `DIAGNOSTIC.md` §31 documents the kill switch; `INVARIANTS.md` r632, `CONTRIBUTORS.md`, `patches/README.md`.
- `scripts/gate-stage-keepup.sh` section H added (slab-inactive `GGML_CUDA_SLAB=0` + partial cache):
  uncapped stages, forced floor caps `1 -> 0` with the serial/gather fallback and no staging census, kill switch
  restores the legacy staging census with the optional floor still refusing the fill, one text hash across all
  three arms.

## Linux gfx1201 / ROCm 10.2 evidence (tree `4c925912ef959e8c7d46f21feed03486f260be7d`, derived tip `a6cfc1e9f`)

`scripts/gate-stage-keepup.sh` section H (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-c 12288 -b/-ub 2048`,
`MOE_EXPERT_CACHE_MIB=2048`, `MOE_EXPERT_HEATMAP=0`, prompt `prose-rdna-boosts.txt`):

| arm | env | scheduler census | optional floor | text |
|---|---|---|---|---|
| uncapped | `GGML_CUDA_SLAB=0` | `78 host-weight split(s), 1 buffer(s) of 288.0 MiB` | not hit | `49bf8044ec4b` |
| capped | + `GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB=30000` | `pipeline staging depth capped 1 -> 0 ... falling back to serial/gather path` (no staging census) | not hit (stage skipped) | `49bf8044ec4b` |
| cap-off | + `...=30000 GGML_SCHED_PIPE_WDDM_CAP=0` | `78 host-weight split(s), 1 buffer(s) of 288.0 MiB` | `optional device allocation refused: 288 MiB requested against 27410 MiB free` | `49bf8044ec4b` |

The full gate passed A-H on the same tree: A-C text `bfe4242c6a53`; E layer-split depth 3 `78 host-weight
split(s), 3 buffer(s)` text `4c86f56df048`; F mixed pair floor/text `bfe4242c6a53`; G `set=468 served=468
declined=0` text `e2dde701fc04`.

Other validation on the same tree: `gate-host-pool.sh` **60/60** (text `156 chars sha=83d058e8af9c`, KLD
`0.000000 / 100.000 %`); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (device 1 against the same
base with `--allow-base-mismatch` also **0.000000 / 100.000 %**); `gate-two-lane-prefill.sh` **15/15** (text
`86b7f9b5aa80`); `test-backend-ops -o MUL_MAT_ID` **1793/1793**; `MOE_EXPERT_CACHE_SELFTEST=1 -o ADD`
**180/180**; `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, closure 9 within ratchet 32,
syntax 74 within ratchet 76, rung 0 unexplained / 1 new env, hub churn 0, credit 0 debt); whole-set `all` build rc
0; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 env-exempt);
`test-kv-cache` PASS; `gate-optional-build.sh` SKIP (0 artifacts).  The submission's Windows WDDM arms remain
theirs and are not repeated here.
