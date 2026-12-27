# mtp-vocab-oracle -- pick `--spec-draft-mtp-vocab N` from the MODEL, not from a guess

**Status: OPEN (opened r464, 2026-12-09) — Phase 1 (the standalone analyser) and Phase 2 (the load-time `auto`
hook, landed in existing layer blocks at r668, prepared locally, not tagged) are COMPLETE and validated.
`auto` is opt-in (`0`/omitted remains off, explicit `N` wins); the four-axis, r464 matrix, gemma4 refusal and
cross-arch evidence ran on 2026-12-27 (`RESULTS.md` -> *r668 validation*): text is identical across the subset arms
and `none` on all four axes, `draft-mtp` >= plain everywhere, `auto` resolves 98304 at 1/2 devices and no subset at 3
(matching explicit 98304 at 1/2 and declining it at 3), gemma4 is refused, and all release gates/cross-arch pass.
The campaign is ready for the maintainer's close/archive decision; it is not archived yet.**  Nothing here is in
the delivery: `wip/` is never applied, nothing in this directory reaches `patches/`, no gate covers it, and a
promotion is a maintainer decision (`AGENTS.md` -> *WIP and promotion rules*).  There is no open `TODO.md`
handle for this campaign: the earlier `#461` citation was wrong — `#461` belonged to the closed
`mixed-split-boundary` campaign.  A `TODO.md` row needs the maintainer's approval first.

**Phase 1 record:** [`RESULTS.md`](RESULTS.md) — tool, commands, measured recommendations and the Phase 2
proposal/questions.  The analyser is
[`utilities/mtp-vocab-oracle/`](../../utilities/mtp-vocab-oracle/README.md) (read-only, no root, no model load;
self-test with `./selftest.py [--real-models]`).

## What it is

`--spec-draft-mtp-vocab N` makes the MTP draft head score only the LM-head rows of the ids the subset covers.  Choosing
`N` is guesswork today: the delivery's only rule is **`N * n_devices < the head's row count`** (past that the subset is
not a win at all), and r464 added a per-request fallback to the full head for text the subset cannot draft, which
corrects a bad `N` at run time instead of choosing a good one.

The oracle would analyse the model at load time and answer `N` itself:

* the LM head's row count and quant type, and the per-device bytes each kept row costs (`N * n_devices` vs rows);
* the tokenizer's merge ranks, which the subset builder already requires to be monotonic (`mtp_draft_vocab_ids_follow_merge_order`);
* which script each covered id decodes to, so the boundary between "English + code" and the rest is a measured fact of
  THAT tokenizer and not a number copied from Qwen4;
* a `d2t`-trimmed head's mapped ids, where `N` is a row count and the ids are the file's own (`INVARIANTS.md` r464).

## First steps

1. **DONE (2026-12-27):** the `utilities/mtp-vocab-oracle/` read-only analyser — reads the GGUF, prints the LM head
   (rows/quant/bytes per row), the tokenizer merge-order guard and script buckets, `d2t` mapped ids, candidate `N`
   values with coverage/fallback risk and per-device MiB saved, the width rule, and the recommendation for
   `--devices N` (or `UNKNOWN`).  Validated on Qwen4-35B-A3B Q8_0 (N=98304 at 1/2 devices, no subset at 3),
   Qwen3.8-27B Q8_0 and Qwen3.5-4B Q8_0, plus the generated `d2t` fixture; see `RESULTS.md`.
2. **DONE (approved, 2026-12-27):** the load-time `--spec-draft-mtp-vocab auto` hook landed in blocks `0012` + `0013` + `0014` + `0017` + `0019`: `auto` is an opt-in value (default `0` unchanged, explicit `N` wins), resolves the model-derived N with `n_devices_split()` as the physical split count, preserves `d2t`/full fallback and the balanced/fallback kill switches, and charges the subset to `--fit` and the slab reserve.  Record: `RESULTS.md` -> *Phase 2 landed*, `WORKLOG.md` 261227.020, `INVARIANTS.md` r667.  The full four-axis / r464 matrix / cross-arch evidence is still owed; the real gemma4 26B-A4B pair is checked (auto refuses gemma4, explicit N overrides).  Ask before closing/archiving the campaign.

## Acceptance criteria (before any promotion)

* the analyser's recommendation reproduces the measured optimum on the models this repo benchmarks (`N = 98304` for
  Qwen4-35B-A3B on one device, "no subset" at 3 devices), and says `UNKNOWN` rather than guessing on a file it cannot
  analyse;
* the recommended `N` is never a regression against the delivery's default on any arm of the r464 matrix
  (`WORKLOG.md` 261209.005); met in the agreed opt-in framing (2026-12-27): `auto` equals explicit `98304` at 1/2
  devices and declines the subset at 3; the option default stays `0`/off, and the off-vs-enabled differences are the
  r623 balanced-subset tradeoff shared with explicit `98304` (`RESULTS.md` -> *r668 validation*);
* the fallback stays the safety net, and `LLAMA_MTP_VOCAB_FALLBACK=0` still reproduces the pre-r464 subset behaviour.
