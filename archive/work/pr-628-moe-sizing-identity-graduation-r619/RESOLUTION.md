# RESOLUTION — PR #628 promoted in r627

Accepted with PR #627 and folded into existing blocks `0008` + `0012`; no block added, renumbered or retired.
Released as `v20-6a72ead81-r627` (tree `b740b1f88d5e39e9bc0b13d4dc711c1209f199ee`, derived tip `aeeb51012`).

**Assessment.**  Sound and accurate in mechanism/direction: the deterministic graduation pass lifts the
legacy `n_experts - 1` cap for near-full layers (`>= 80 %`), donates coldest tail slots only from layers with
useful bytes on deficit devices, bounds prior loss (`0.15 pp` default), and keeps promoted identity layers
consistent through shadow re-arm.  The kill switch restores the legacy cap bit for bit.  No code changes were
required beyond folding by line ownership; the production wiring and census live in block `0012` with the pure
planner in `0008`.

**Validation.**  Linux gfx1201 / ROCm 10.2, Flash-Next GSQ-RCO-IQ3_S 2 x R9700 `-sm layer -c 32768 -ub 6144`
MTP: default `identity=44 promote_id=on promoted=19 loss=0.1358pp` vs `MOE_EXPERT_CACHE_SIZING_PROMOTE_ID=0`
`identity=25 promoted=0`; same greedy text `7a8734a9f1a6`; gate 78 PASS; full release ladder PASS
(`benchmarks/2026-12-24-pr627-pr628-moe-sizing.md`, `WORKLOG.md` 261224.013).  Credit:
`CONTRIBUTORS.md` (`@zhq445078388`, `register`).
