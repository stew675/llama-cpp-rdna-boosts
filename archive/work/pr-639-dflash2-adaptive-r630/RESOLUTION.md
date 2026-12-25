# RESOLUTION — PR #639 integrated in r635

Accepted and folded into existing block `0013` (`common/speculative.cpp`) only; no block added, renumbered or retired.
Released as `v20-9c6a37dab-r635` (tree `4fb9fb23bb5d1a52baf1f95f815add802a99836e`, derived tip `0c9afaa15`).

**Assessment.** The mechanism is sound: probabilistic DFlash2 only (`--spec-draft-sampling probabilistic`, finite
`temp > 0`, `--spec-draft-n-max 7`), depth 3 or 7 chosen before sampling from a per-sequence recent-acceptance score
(`+2` for `n>=3`, `-1` for `n<=1`, clamp `[0,6]`, short while `<3`, reset in `begin()`), never from the current block's
draws, so rejection sampling stays unbiased; greedy drafting is untouched. The submission applied cleanly on r634.

**Adaptations / claim corrections.**
1. **Default-on, Meta-split off.** Changed from opt-in `=1` to default on with `=0` kill switch (repo default-on
   policy) and default off under a Meta tensor split, matching `LLAMA_DFLASH2_P_CUM`; an explicit non-zero value
   overrides. The submission's claim that two widths avoid graph-cache churn does not hold there: 3-GPU `-sm tensor`
   reads 42 graph reallocs vs 15 fixed 7, -6.3 % prose / -3.2 % code vs fixed 7.
2. **Multi-sequence width.** The submitted per-sequence width corrupts a mixed-depth `draft()` batch: the DFlash2
   graph reshapes `tokens_per_block = n_tokens / n_blocks` equal blocks and `split_equal()` splits a mixed verify
   batch at the shorter sequence (`TODO #234`). All sequences in one call now share one width (short only when every
   drafting sequence is at the short score); single-sequence behaviour is identical.
3. **n_max 7 guard kept** after n_max 15 measured -9.1 % code / -3.0 % prose vs fixed 15 here with the same thresholds.
4. **Missing A/B corrected.** The submission compared adaptive with fixed 3 and native, not with the current default
   fixed 7. On gfx1201 single GPU (Glimmer 1.5 30B Q4_K_XL + DFlash2 Q4_K_M, sampled temp 1, seed 42, `-n 512`):
   mixed-phase `code-reasoning-mixed` +30.7 % over fixed 7 (89.05 vs 68.15 t/s), recall +0.8 %, code tie, reasoning
   -2.4 %, prose roughly flat at this seed (earlier runs +1.2 % / +7.4 % on other seeds/lengths).
5. **Docs/tests/records.** Added gate 81 `scripts/gate-dflash2-adaptive.sh`, `DIAGNOSTIC.md` §3 + `ENVIRONMENT.md` §3,
   `CONTRIBUTORS.md` (`register`), `patches/README.md` 261225.011, `INVARIANTS.md` r635,
   `benchmarks/2026-12-25-pr639-dflash2-adaptive.md`; archived submission README + patch here.

**Validation.** Gate 81 PASS on gfx1201 (census depth 3 + 7, kill switch silent, greedy `178f9fae450f` identical,
sampled mixed 89.3 vs 67.8 t/s = 1.317x, 3-GPU tensor default silent / `=1` logs, two-slot concurrent code+prose
completes with draft acceptance, journal clean); cross-arch gfx1100 (`fingon`) / gfx1151 (`halo`) builds rc 0,
coherence anchors unchanged (`0fcee4c7c9cb` / `7e6229b260f6`), gate 81 smoke PASS (halo 1.436x; fingon neutral 0.995x
with `MIN_GAIN=0.95`); full release validation in `WORKLOG.md` 261225.011.  Note: `gate-spec-align.sh`'s host-expert
ncmoe recovery threshold read borderline on both the final tree and the r634 baseline (see WORKLOG / benchmark record).
