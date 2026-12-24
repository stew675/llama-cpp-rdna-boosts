# RESOLUTION — PR #627 promoted in r627

Accepted and folded into existing blocks `0012` + `0013` + `0014` (helper `moe-arena-fit-plan.h` in `0008`);
no block added, renumbered or retired.  Released as `v20-6a72ead81-r627`
(tree `b740b1f88d5e39e9bc0b13d4dc711c1209f199ee`, derived tip `aeeb51012`).

**Assessment.**  Sound in mechanism and direction: preflight teardown reset fixes a real stale-state defect,
non-cliff fitting removes the drop-to-0 cliff, and the narrow-ubatch MTP reserve tier reduces an over-reserve.
The `--fit` balance commit needed two corrections for portability: the kill switch name in code
(`LLAMA_FIT_DRAFT_RESERVE`) disagreed with the README/PR body (`LLAMA_FIT_DRAFT_BALANCE`) and was unified to
`LLAMA_FIT_DRAFT_BALANCE`; and the submitted gate `(extra->shares_model || draft_has_geom)` skipped a separate
`-md` MTP head whose `--fit` context creation fails (qwen4exp needs `ctx_other`), because draft geometry was
only captured after context creation and the locality check demanded draft output == target output.  Draft
geometry is now captured before context creation and a separate draft keeps its own probe-device locality
(shared/embedded MTP still must match target output); the MTP compute cap uses the target ubatch.

**Validation.**  Linux gfx1201 / ROCm 10.2: `gate-moe-sizing.sh` (gate 78) PASS; MTP draft reserve estimate
`717 MiB (kv 141 + compute 384 + slack 192)` at `-c 32768 -ub 6144`; non-cliff `zero_layers=0` vs legacy
`46 of 48 ... 2 dropped to 0`; one greedy hash across all four arms `7a8734a9f1a6`; full gate ladder PASS
(see `benchmarks/2026-12-24-pr627-pr628-moe-sizing.md`, `WORKLOG.md` 261224.013).  Credit:
`CONTRIBUTORS.md` (`@zhq445078388`, `register`).
