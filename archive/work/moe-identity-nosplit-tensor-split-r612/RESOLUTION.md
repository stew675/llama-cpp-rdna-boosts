# RESOLUTION — moe-identity-nosplit-tensor-split, promoted r612

**Status: PROMOTED (2026-12-23, r612).**  Follow-up to PR #612 / r611, folded by line ownership into existing
blocks `0012` + `0016` + `0019`; no new block, env var or option.  `GGML_SCHED_MOE_IDENTITY_NOSPLIT` remains
default ON with `=0` the kill switch and now also covers `-sm tensor` (maintainer decision, 2026-12-23: flat-to-
positive is a general win with no measured harm).

The prototype generalized `moe_cache_nosplit_ok` to exact slice geometry (fused explicitly declined), added the
Meta all-devices identity-nosplit hook with cached per-device geometry and stable zero-copy metadata descriptors,
registered collapsed tables outside `split->inputs`, made the `mm.cu` P7b fallback slice-aware, propagated host-
master `MUL_MAT_ID` output split state, and extended `tests/test-sched-nosplit` with a Meta-mock all-agree/decline
test.  Measured flat-to-positive (Flash-Next 3-device `-ncmoe 47` tg 62.52 -> 62.54 flat / `-ncmoe 10` +6.7 % /
MTP n3 +3.8 %; Qwen3.6 2-device +7.1 % / 3-device Q8_0 +0.65 %) with identical greedy text and canonical
prefill-logit KLD 0.000000 / 100.000 %.

Record: `WORKLOG.md` 261223.017; `INVARIANTS.md` r612; `patches/README.md` 261223.017;
`benchmarks/2026-12-23-r612-moe-identity-nosplit-tensor-split.md`; release `v20-6a72ead81-r612` (prepared, not
tagged/pushed).
