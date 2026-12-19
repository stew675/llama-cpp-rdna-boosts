# A2 (`LLAMA_FUSED_HC_MIX`, Q8_0-up fused hc mixer) checkpoint -- 2026-12-19

**Status: RELEASED as `v20-c4b6890f8-r567`** (tag object `8662cd67` on commit
`d023096807662b6716812e28908c1af462952ba0`; applied tree
`0808beb8a4b77cdc90955a557d5dc67ead85b4df`; derived fork tip `a4a57ac91`; release-actions record commit
`df6a73eb`).  Blocks `0010` + `0012` amended in place; no block added or renumbered.  CI `Release patch set` and
both `Validate delivery set` runs green; personal fork `rdna-boosts` refreshed to `a4a57ac91`; issue #558 A2
comment posted (`#issuecomment-7864556193`).

**What shipped.**  `hc_mix_down_dots_exact` shared by Q8_0-up/Q6_K-up with the chain's per-arch ksplit nwarps,
optional per-group `y_v` finisher and `BPR = 320` template; `hc_mix_up_collapse_q8_exact<NT,QV,Q6K,BPR>` (BPR
8/10) with the chain's two-warp `x[a] = d[a] + (a<2 ? d[8+a] : 0)` reduction at BPR 10; exact Q8_0 default path
with old Q8_0 A/B knobs as evidence-only fallbacks and `LLAMA_FUSED_HC_MIX=0` the chain fallback; census
`band320-rows-exact`; `gate-hc-fusions.sh` `mix_op` HARD on exact Q8_0/Q6_K classes and STEW675 anchors re-derived
(`fusedmixer/local` 436 `01e567764365`, `fusedmixer/meta` 438 `f346d80be400`).

**Verified.**  Qwen4 UD-Q4_K_XL in-domain ub 8 layer/tensor and STEW675 lowrank-320 0.000000 / 100.000 %;
remotes gfx1100/gfx1151 0.000000 / 100.000 %; greedy text identical on all arms; width probe maxdiff 0; HC_MIX/
HC_COMBINE_MIX 23/23 on all three arches; canonical prefill-logit 0.000017 / 99.922 %; `validate-set.sh` PASS;
whole-set `all` build rc 0; rung 0 unexplained / 1 new (`HC_UP_ROWS10`); shlib 16/16; gen-docs OK; GPU journal
clean.  Records: `WORKLOG.md` 261219.001-.002; `benchmarks/2026-12-19-hc-mix-q8-exact.md`; `RESOLUTION-A2.md`;
`INVARIANTS.md` r567; `DIAGNOSTIC.md` §7.4/§59; `ENVIRONMENT.md` §7.4/§59; `GREEDY-PURITY.md` §61/§123;
`patches/README.md` 261219.001; `TODO.md` #474; `wip/CAMPAIGNS.md`.

**Remaining / next session.**
1. **r567 container image** -- the `radiance` watcher picked up `v20-c4b6890f8-r567` at 03:20
   (`~/.cache/rdna-containers/watch.log`; building ROCm 10.2 `full`, attempt 1/3).  Once it reports pushed, run
   `./scripts/build-containers.sh --verify-only` and record the result (expect all 6 tags present + module
   coverage); r566's earlier 3/6 check was before its worker build completed at 00:08 and was not re-verified
   after `release.json` moved to r567.
2. Continue `TODO` #474 with A5 / A6, the remaining record contradictions (q8ce wording, `MMB_TINY_BF16_XH` vs
   `MMB_HC16`, `MOE_KQ_F16` reach), the default-on numeric policy and the gate/evidence instrumentation check.
   Issue #558 stays open.
