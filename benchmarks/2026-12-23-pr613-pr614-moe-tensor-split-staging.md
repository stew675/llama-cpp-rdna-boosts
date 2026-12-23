# PR #613 + PR #614 — split-aware `-sm tensor` MoE prefill staging, zero-copy L1, cold handoff and shared L2 sink (r615)

**Change.**  Paired contributor PRs #613/#614 (`@zhq445078388`, base r604), folded into blocks `0012` + `0016`
on the r614 tree.  Pure-C++ plan headers `moe-split-prefill-plan.h`, `moe-split-cold-plan.h` and
`moe-split-sink-plan.h` (tests appended to `tests/test-moe-cache-plan.cpp`).  Default-on mechanisms with `=0`
kill switches: `MOE_HOST_POOL_STAGE_SPAN_SPLIT` (split-aware coalesced prefill spans + zero-copy-L1 eligibility),
`MOE_PREFILL_SPLIT_STREAM` (Meta forwarding of `moe_cache_prefill_stream` to child devices, all-or-nothing L1
invalidation), `MOE_DEVREMAP_SPLIT_COLD_SHARE` (32-slot portable pinned split cold-miss handoff,
`MOE_DEVREMAP_SPLIT_COLD_SLOTS` tuning) and `MOE_HOST_POOL_SINK_SPLIT` (shared L2 sink assembled from per-device
D2H slices when they tile 100 % of `host_bytes`, `MOE_HOST_POOL_SINK_SPLIT_SPARE` tuning).

**Platform and methodology.**  Linux gfx1201 (2 × R9700), ROCm 10.2.0.  Baseline = r614 tree (`713560882`,
tree `3be8e910...`) built at the same source path and saved beside the patched build (`$ORIGIN` libraries).
Patched = r615 tree `f1336c880cc9d439679d451f097cc0a50e419e3d`.  Never run in parallel; pins
`ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`, `MOE_HOST_LIMIT_FRAC=40`.  Model: Flash-Next
`STEW675-IQ4_NL` (93.23 GiB), 2 devices `-sm tensor -ncmoe 48 --load-mode dio --lazy-mode on --lazy-size 512`,
`-c 8192 -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 2048 -t 8`, prompt `prompts/prose-rdna-boosts.txt`
(sha256 `fabdec65…`, 5246 tokens), `-n 2 --temp 0 --seed 42`.

**Prefill (partial host pool, `MOE_HOST_LIMIT_FRAC=40`).**

| arm | `-lv 4` mechanism | prompt t/s | greedy text |
|---|---|---:|---|
| r614 baseline | per-expert bounce: 35,617 reads, 8,591 ms | 420.1 | `25 chars sha=6145e62c557a` |
| r615 all four switches `=0` | per-expert fallback | 412.8 | `25 chars sha=6145e62c557a` |
| r615 default | 12,968 coalesced split spans (19,584 experts, 598 pool fills), 2,705 ms read; sink split 144 tables, 6/6 promoted; split cold share 426 fills / 409 peer hits / 214.5 MiB saved; zero-copy L1 active | **727.8** | `25 chars sha=6145e62c557a` |
| r615 `MOE_HOST_POOL_STAGE_SPAN_SPLIT=0` | legacy per-expert path, `prefill_stage_used` 5,020 ms | 568.5 | `25 chars sha=6145e62c557a` |
| r615 `MOE_PREFILL_SPLIT_STREAM=0` | coalesced split spans 17,379 reads / 35,596 experts | 577.6 | `25 chars sha=6145e62c557a` |

The patched absolute figure matches the submission's `728.85 t/s`.  **The submission's relative `35.6x`
does not reproduce on this Linux r614 baseline**: the r614 baseline already reads 420.1 t/s (+73.2 % is the
measured improvement here; the submission's `20.49 t/s` stock arm was captured on Windows 11 / 64 GiB RAM
against a 94 GiB model, a different baseline regime).  A fully resident `-lme auto` mirror pool shows no
regression and no gain (`llama-bench -p 512 -n 64`: pp512 606.57 -> 620.00 t/s, tg64 42.35 -> 41.47), as
expected when the split staging path has no storage reads to coalesce.

**Decode (partial pool, `llama-bench -p 16 -n 128 -r 2 -b 2048 -ub 2048`).**  tg128 50.64 ± 2.61 (r614 base)
-> 51.51 ± 1.37 (r615 default); `MOE_DEVREMAP_SPLIT_COLD_SHARE=0` 51.04 ± 1.94; `MOE_HOST_POOL_SINK_SPLIT=0`
51.15 ± 1.79 — flat-to-small-positive within run noise.  The submission measured no isolated `#614`-only
silicon arm either.

**MTP arm.**  Flash-Next STEW675-IQ4_NL 2 devices partial pool `-sm tensor -ncmoe 48 --spec-type draft-mtp
--spec-draft-n-max 3 --ignore-eos -n 4500 --temp 0 --seed 42`: r614 baseline and r615 both exit 0 with
identical `1867 chars sha=f3686563fcbc`, generation 109.2 vs 110.4 t/s.  The submission's "stock r604 MTP
crash at tok 4281" is not reproduced on r614 Linux (r607's capture-safety fix is already in the baseline).

**Logit identity.**  Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**.  Host-expert `-sm tensor`
exact-fallback point (`--extra "-ncmoe 48 --load-mode dio --lazy-mode on --lazy-size 512" --sm tensor
--device 0,1 --ctx 512 --chunks 2`, pin `MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0,MOE_HOST_LIMIT_FRAC=40`,
`--ab` all four switches off): **0.000000 / 100.000 %** (base PPL 3.0101).

**Gates.**  `test-moe-cache-plan` extended PASS; `validate-set.sh` PASS; whole-set build rc 0;
`check-shlib-symbols.sh` 16/16; `check-windows-portability.sh` clean; `gate-host-pool.sh` 60/60 (split arms
active: `tsplit`/`tsplitnosink` text `156 chars sha=83d058e8af9c`, `pinlate` KLD 0.000000 / 100.000 %);
`gate-moe-promise.sh` PASS (seq + fault, `595 chars sha=c16ca3874bc2`); `gate-moe-residency-repro.sh --quick`
PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, evictions 9180, acceptance 0.68836); `gate-spec-purity.sh
--no-probe --no-four-axis` PASS (`7faa30b876f7` / `9fde951db8b9`); `gate-meta-slot.sh` PASS (plain ==
mtp_fused == plain_chain `568 chars sha=50ef4385ff0b`); `gate-gather-mask.sh` 10/10; `gate-fusion-alias-copy.sh`
PASS; `gate-host-expert-text.sh --quick` PASS (`337 chars sha=bed4f0c88454`); `test-backend-ops -o MUL_MAT_ID`
1793/1793; canonical coherence 4B `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor); cross-arch carrier
builds on gfx1100 (`fingon`) and gfx1151 (`halo`); GPU journal clean over every gate window.

**Contributor arms (not claimed as run here).**  Windows 11, 2x R9700 gfx1201, 64 GiB, driver 32.0.31036.5004:
`#613` + `#614` combined `-sm tensor -ub 2048 No-MTP` load `67.21 -> 51.41 s`, PP `20.49 -> 728.85 t/s`,
`-ub 6144` `920.09 t/s`, TG `22.21 -> 21.62 t/s`, peak WS `40.89 -> 19.34 GiB`, zero-copy L1 `zc_hits`
`376 -> 3,384`, submirror repairs `-42.7 %` (all combined-stack; attribution is the pair, not isolated arms).
External CPU plan-test harness 89/89 CHECKs with negative falsification (not shipped in the patch; the
delivery's tests in `tests/test-moe-cache-plan.cpp` cover the production plan headers).
