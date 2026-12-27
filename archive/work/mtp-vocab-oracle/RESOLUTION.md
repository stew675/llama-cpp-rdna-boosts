# RESOLUTION — `mtp-vocab-oracle` closed and archived at r668

**Status: CLOSED and ARCHIVED (2026-12-27, r668).**  The maintainer approved the close/archive after the full
validation on tree `364d7b91410a0654af02ce933303a2a29085cca6` (release `v20-9c6a37dab-r668` prepared).

**What shipped.**  Phase 1 (read-only analyser [`utilities/mtp-vocab-oracle/`](../../../utilities/mtp-vocab-oracle/README.md))
and Phase 2 (`--spec-draft-mtp-vocab auto` in existing layer blocks `0012` + `0013` + `0014` + `0017` + `0019`)
are complete.  `auto` is opt-in: `0`/omitted remains off (full LM head), explicit `N` wins, and `auto` resolves the
model-derived `N` (98304 at 1/2 devices on the Qwen shapes, no subset at 3 devices, gemma4 refused) and charges the
subset to `--fit` and the slab reserve.

**Validation (2026-12-27, tree `364d7b91...`).**  MTP four-axis Protocol A (`Qwen3.5-4B Q8_0`, 1 GPU, `-n 3000`,
`--spec-draft-n-max 7`): `none` == default `draft-mtp` == `auto` == explicit `98304` == `auto+FALLBACK=0` ==
`auto+BALANCED=0` text on all four axes; MTP >= plain everywhere; `auto` matches explicit `98304` at 1/2 devices and
declines the subset at 3; gemma4 auto refusal confirmed; r464 matrix across 1/2/3 devices on Qwen3.5-4B Q8_0,
Qwen4-35B-A3B Q8_0 (1-device via host experts `-ncmoe 40 -lme mirror`) and Qwen3.8-27B Q8_0 2-device; release gates
PASS (`gate-mtp-dev-rows`, `gate-spec-purity`, `gate-moe-residency-repro --quick`, canonical `gate-prefill-logits`
0.000000 / 100.000 %, coherence, `llama-batched-bench`, `validate-set`, `check-gen-docs`, `check-credit`,
`check-offline-tests`, `check-shlib-symbols`, GPU journal clean); cross-arch builds/coherence green on `fingon`
(gfx1100) and `halo` (gfx1151).  Full tables: [`RESULTS.md`](RESULTS.md) -> *r668 validation*.

**Decision.**  The maintainer's decision, 2026-12-27: accept and archive the campaign after the validation above.
The off-vs-enabled deltas on Qwen4-35B-A3B Q8_0 1/2 GPU and Qwen3.8-27B Q8_0 2 GPU are the r623 balanced-subset
tradeoff shared with explicit `98304`, not an `auto` regression; the option default remains `0`/off.

**Records.**  `WORKLOG.md` 261227.022 (Phase 2 implementation), 261227.023 (validation), and the release-actions
entry for r668; `INVARIANTS.md` r668 + r668 follow-up; `patches/README.md` 261227.022; `ENVIRONMENT.md` §3;
`DIAGNOSTIC.md` §3; `wip/CAMPAIGNS.md` archive note.  No stub is left in `wip/`.
