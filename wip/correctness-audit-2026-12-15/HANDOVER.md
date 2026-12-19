# Correctness-audit campaign handover (next session)

**State after r566 release (2026-12-18, tag `v20-c4b6890f8-r566`, fix commit `24e00f71`, tree
`6b25d8f39592a9d51a65fc6c5163faa731e01133`, derived tip `e93e0195d`; release published, fork refreshed, container
image build still running on the off-host worker):**
A1 (r564), A2 (r567: Q8_0-up fused hc mixer bit-identical to the chain, default ON; `RESOLUTION-A2.md` /
`benchmarks/2026-12-19-hc-mix-q8-exact.md`), A3 (r566: DSV4_HC_PRE/_POST and the post+rms kernel made bit-identical
to the chain, both ops HARD in `gate-hc-fusions.sh`; record `RESOLUTION-A3.md` /
`benchmarks/2026-12-18-dsv4-hc-pre-post-exact.md`), A4 (r565 exact path; the r555 opt-in revert was a holding
action), A7 (r558/r559) and A8 (r556, with Option B exact gfx11 dense landing at r557) are resolved.  A5-A6, the
remaining record contradictions and the policy/instrumentation work remain open under `TODO.md` #474; r567 is
released as `v20-c4b6890f8-r567` (tag on `d0230968`, fork refreshed to `a4a57ac91`, issue #558 comment posted; r567 container image building on the off-host worker).  `README.md` carries the per-item status table and the active list;
`AUDIT.md` and `AUDIT-r542.md` are dated snapshots (do not rewrite them).

## Resolution approach -- high-fidelity replacement, not disable-by-default

**The preferred resolution for a divergent item is a performant, high-fidelity exact replacement of the
divergent mechanism, made default ON when it is bit-identical (or within rounding) and beneficial.**  A revert to
opt-in/default-off is a holding action only, not the goal: it costs the feature's speed and leaves the default
path poorer.  The template is set by A1 (r564 exact fused Q6_K hc mixer, bit-identical to the chain and default
ON), A4 (r565 exact INT8-WMMA k-quant routed-expert path, 0.000000 / 100.000 % vs the chain, +5.3 % / +4.9 %
pp512/pp2048 over r564 and within ~3.5 % of the old divergent f16 arm), A7 (r558/r559 exact gfx11 routed MMB,
0.000000 / 100.000 % vs the chain, faster than the fallback) and A8 Option B (r557 exact gfx11 dense paths,
default ON).  Reuse the delivery's existing exact arithmetic, fragment shims, quantizers and census/correlation
structure; keep the old divergent arm behind its documented opt-in switch if it remains useful for A/B or
direction evidence, and keep an exact fallback switch.  Report the exactness delta and the performance cost of
exactness honestly; do not hide a regression behind an unconfident point or a text-only oracle.

**For the remaining items (A5, A6):** first identify the exact chain arithmetic the fused/alternate
mechanism replaces, build a bit-identical (or rounding-level exact) replacement that keeps the mechanism's
performance, and gate it on a confident-point exact-fallback KLD/PPL table plus the mechanism census and any
op-level oracle.  If exact replacement is not feasible on the available hardware, record the reason and the
exception explicitly; do not silently accept a default over the 0.005 / 98.0 % limits.

**Follow-up cleanup requested 2026-12-18 (after A7):** the old divergent BF16 routed MMB path
(`mmb_routed_kernel` / `mmb_routed_glu_kernel` and their dispatchers) is superseded on gfx11 by the exact routed
path; drop it in a later block `0006` amendment without tombstones once the release is cut and sign-off allows.

**Files to read first:** `AGENTS.md`, `TODO.md` #474, this campaign's `README.md`, `AUDIT-r542.md` (item details
and §5/§6), the resolution records (`RESOLUTION-A1.md`, `RESOLUTION-A3.md`, `RESOLUTION-A4.md` +
`RESOLUTION-A4-EXACT.md`, `RESOLUTION-A7.md`, `RESOLUTION-A8.md`), and the benchmark records
(`benchmarks/2026-12-18-hc-mix-q6k-exact.md`,
`benchmarks/2026-12-18-dsv4-hc-pre-post-exact.md`,
`benchmarks/2026-12-18-moe-kq-f16-exact-default.md`,
`benchmarks/2026-12-18-rdna3-mmb-exact-routed.md`,
`benchmarks/2026-12-18-rdna3-mmb-exact-dense.md`).

**Environment:** this repo (`~/llama-cpp-rdna-boosts`) holds `patches/` and the records; `~/llama.cpp`
(`rdna-boosts` branch, build with `~/bin/build-llama-rocm`, ROCm 10.2) is where blocks are amended and rebuilt;
local models live under `/llm/models/` (including the Qwen4-35B-A3B BF16 baseline at
`/llm/models/Qwen4/35B-A3B/BF16/`).  Remote gfx11 boxes: `fingon` (gfx1100) and `halo` (gfx1151), each with
`~/llama-scratch` (`build-rocm`) and `~/gate529`; sync source with `rsync -a --no-times` (or touch changed
sources), never overwrite remote build dirs.  Always pin `HIP_VISIBLE_DEVICES` / `ROCBLAS_USE_HIPBLASLT=0` and
use `--lazy-mode off` for performance arms; never run benchmarks in parallel; never push from `~/llama.cpp` or
to upstream.

## Continuation prompt

```
Continue the correctness-divergence campaign in ~/llama-cpp-rdna-boosts/wip/correctness-audit-2026-12-15/
at the r566 checkpoint (tree 6b25d8f39592a9d51a65fc6c5163faa731e01133, derived tip e93e0195d; working tree
is released as r566 (container image verify pending); A1 resolved r564, A3 resolved r566, A4 exact path resolved
r565, A7 resolved r558/r559, A8 resolved r556 + Option B r557, A2 resolved r567 and released)); A5-A6 remain open).

Read first: AGENTS.md, TODO.md #474, wip/correctness-audit-2026-12-15/README.md and HANDOVER.md,
AUDIT-r542.md, RESOLUTION-A1.md, RESOLUTION-A3.md, RESOLUTION-A4-EXACT.md, RESOLUTION-A7.md,
RESOLUTION-A8.md.

Goal: for the next open item, prefer a performant high-fidelity exact replacement of the divergent mechanism --
bit-identical (or rounding-level exact) to its chain, default ON when it is exact and beneficial, with the old
divergent arm kept behind its documented opt-in switch if still useful.  Reuse existing exact kernels,
quantizers, fragment shims, censuses and op oracles; do not settle for a revert-to-opt-in holding action when an
exact path is feasible, and do not accept a default over the 0.005 / 98.0 % prefill-logit limits.  If an exact
replacement is infeasible on the available hardware, say so, record the concrete blocker, and ask the maintainer
before choosing a fallback.

Workflow: reproduce the item's baseline first, implement in the owning block (check closure before cross-block
hunks), amend the block chain in ~/llama.cpp, regenerate patches/ and release.json, run validate-set.sh, the
whole-set all build and the gate named by AGENTS.md for the changed code, with a confident-point exact-fallback
KLD/PPL table, mechanism census non-vacuity, op/width oracles and greedy text, plus performance with
--lazy-mode off (never parallel).  Update WORKLOG.md, INVARIANTS.md, DIAGNOSTIC.md/ENVIRONMENT.md,
patches/README.md, TODO.md #474, wip/CAMPAIGNS.md, the campaign README and a benchmark record.  Post an issue
#558 follow-up comment (no emdashes) only after the release is published and verified, and stop for sign-off
before committing/tagging/pushing a release or creating/renumbering a block.
```
