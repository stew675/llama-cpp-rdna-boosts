# PR #588 assessment — shared per-device MoE bounce ring and portable span ring (r589, tree 02583055faddabba762c6cfd6025ef18a80206bc)

## The submission

PR #588 (`@zhq445078388` / `yikuaier <445078388@qq.com>`, `wip/moe-host-pool-shared-bounce-and-span-ring-r578/`) changes
`ggml/src/ggml-cuda/moe-expert-cache.cu`: (1) one bounded pinned bounce ring per **device** shared by every table on it
(`MOE_HOST_POOL_SHARED_BOUNCE`, default 1; `MOE_HOST_POOL_BOUNCE_SLOTS`, default 32) instead of one grow-only ring
per table; (2) one `cudaHostAllocPortable` coalesced span ring shared across all **devices**
(`MOE_HOST_POOL_SHARED_SPAN_RING`, default 1) with per-device events and a hand-over drain on the previous owner
device, pre-sized to the largest eligible table chunk; (3) `g_pinned_tier_bytes` now tracks **live held** bytes
(`pinned_tier_release` on a regrow and on teardown; report line `pinned tier: X MiB held`), and two always-on exit
census lines for the bounce and span rings.  All three are default-on with a `0` kill switch that restores the old
layout.

The contributor's real-silicon arms are Windows 11 WDDM / Adrenalin 26.12.1 / 1x and 2x R9700 gfx1201 (their numbers,
not claimed as run here); they report the bounce ring `339.8 -> 7.0 MiB` (1x IQ3_S) and `445.0 -> 13.3 MiB`
(2x Q4_K_M `-sm layer`), span ring `1,701.0 -> 850.5 MiB` on 2x, and WDDM `Non Local Usage -512 MiB` / `-3,025 MiB`.
Linux ROCm 10.2 gates were not run by them.

## Corrections to the submission's claims

* **`g_pinned_tier_bytes` was not leaking.**  The pre-change comment says explicitly it is **monotone** ("a freed
  ring entry is not subtracted, because the question is 'how big did the tier get', not 'what is live now'").  A
  span regrow therefore kept both the old and new allocation in the counter by design (visible on Windows because
  their ring regrew 225 -> 306 -> 450 MiB; on the Linux arms here the ring grew once and the old value equalled
  the live sum).  The change to **live held** accounting is a census improvement, not a bug fix; it renamed the
  report field `allocated in total` -> `held` and `scripts/gate-host-read-transport.sh` was updated to match.
* **The shared span ring is a multi-device saving, not a single-GPU change.**  On one device the ring is unchanged
  (32 entries, 420.5 MiB on 35B-A3B / 1260.5 MiB on 122B, identical to the per-device arm); pre-sizing did not move
  the live figure on these Linux arms.  The cross-device hand-over and halving are only reachable on 2+ devices.
* **The per-table ring is the `MOE_HOST_POOL_SHARED_BOUNCE=0` arm, and it is still uncapped.**  The historical
  "cap 8/4/2 costs 8-25 % of prefill" comment is retained on that arm; the shared default's cap 32 plus cross-table
  reuse measured neutral-to-faster on Linux below.

## Linux verification (gfx1201, ROCm 10.2, 1x R9700, release tree 02583055fadd…)

The implementation was folded into block `0012` (last-toucher of the host-pool ring lines; the patch does not apply
at the block `0008` rung), with the code-comment/census corrections above.  Greedy text is byte-identical ON vs OFF
in every arm (`scripts/extract-generated.py`).

### Qwen3.6-35B-A3B Q4_K_M (`-ncmoe 32 -lme 4`, 2 GiB arena, `-c 4096 -b/-ub 2048 -fa on`, q8_0 KV, 1450-token prompt, n=16)

| arm | bounce ring | pinned tier | prompt t/s | gen t/s | text |
|---|---:|---:|---:|---:|---|
| `SHARED_BOUNCE=0 SHARED_SPAN_RING=0` (3 interleaved) | 192.3-197.3 MiB (317 entries) | 4702.6-4705.7 MiB | 1614.8-1628.5 | 52.2-53.1 | `588 chars sha=03dbf8ec17b8` |
| default shared (3 interleaved) | 5.7-7.4 MiB (9 entries) | 4514.1-4515.8 MiB | 1656.0-1690.3 | 56.2-57.0 | `588 chars sha=03dbf8ec17b8` |

`MOE_HOST_POOL_STAGE_SPAN=0` (bounce path alone): bounce `991.0 MiB -> 26.2 MiB` (peak 32 entries, 41 waits
96 ms, 0 regrows), prompt `1726/1695 -> 1782/1786 t/s`, gen `55.4/55.6 -> 59.3/59.1 t/s`, same text.
Stress arms all read the same `588 chars sha=03dbf8ec17b8`: `MOE_HOST_POOL_BOUNCE_SLOTS=1` (1 entry, 0.8 MiB,
3540 reuses, 2835 waits 145 ms), `MOE_HOST_POOL_PIN_FAULT=late` (tier latches off, 1137 failed fills rolled back),
`MOE_HOST_POOL_STAGE_SPAN=0`.

### Qwen3.5-122B-A10B UD-Q4_K_XL (`-ncmoe 48 -lme 4`, 2 GiB arena, 1450-token prompt, n=8, page cache warm)

| arm | bounce ring | pinned tier | prompt t/s | gen t/s | text |
|---|---:|---:|---:|---:|---|
| OFF | 1322.6-1331.4 MiB (727 entries) | 6515.3 MiB | 182.0-182.6 | 6.2 | `558 chars sha=fe50cb709b03` |
| default shared | 22.1-24.6 MiB (10 entries) | 5217.3 MiB | 182.8-184.2 | 8.4-8.5 | `558 chars sha=fe50cb709b03` |

The 122B span ring is unchanged ON vs OFF (`32 entries, 1260.5 MiB`); the bounce ring saves **1.27 GiB**
(`-98 %`) and the decode arm is faster, not slower.

### Gates and checks (tree `02583055faddabba762c6cfd6025ef18a80206bc`)

* `validate-set.sh` PASS (strict 21/21, rung 0 unexplained / 3 new env vars, closure 3/32 unchanged, block syntax 63,
  hub churn 0, credit OK, Windows portability/macro-brace/paths/tree hygiene OK).
* Whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS
  (4 environment-exempt); `gate-optional-build.sh` SKIP (0 optional); GPU journal clean.
* Coherence: Qwen3.5-4B Q8_0 1 GPU `111 chars sha=7e6229b260f6`; Qwen3.8-27B UD-Q4_K_XL `116 chars
  sha=e4d13878fef4` (both identical to the r588 build); 35B-A3B host-expert `150 chars sha=4ac3a523160f` (same).
* `gate-prefill-logits.sh` canonical PASS **mean KLD 0.000017 / same-top-p 99.922 %**.
* `gate-host-expert-text.sh --quick` PASS 2/2 `334 chars sha=bd6b7b26eac9` (pins
  `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`, Flash-Next GSQ-IQ3_XXS).
* `gate-host-pool.sh` **60/60** (Flash-Next GSQ-IQ3_XXS).  The two `pinlate` checks were updated for the shared
  default: the latch refuses the shared grow, and the pre-latch shared bounce entries serve every table, so the
  arm legitimately reports **0 FAILED fills** instead of the per-table ring's mixture; the latch line, pre-latch
  pool fills (`8341`) and identical text (`171 chars sha=8c39335bbceb`) are the non-vacuity checks.
* `gate-host-read-transport.sh` **30/30 PASS** (default Flash-Next GSQ-RCO-IQ3_S model, `NGEN=200`): every
text/transport/pool/census check passes including the updated `pinned tier: X MiB held` assertion, and the
mlock-hole arm reads `322 MiB pinned of 47962 MiB holes`.

**Not verified here:** Linux multi-device (`-sm tensor`/`-sm layer`) use of the shared span ring — this box has one
R9700 plus a filtered iGPU, so the 2+ GPU hand-over is the contributor's 2x R9700 Windows arm and code review only
(owed on a real multi-GPU Linux box).  Windows runtime/build arms are the contributor's.

Record: `WORKLOG.md` 261221.037/.038; `patches/README.md` 261221.037; `INVARIANTS.md` r589; `CONTRIBUTORS.md`
PR #588; archived submission `archive/work/moe-host-pool-shared-bounce-span-ring-r588/`.
