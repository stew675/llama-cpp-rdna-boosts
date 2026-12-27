# mtp-vocab-oracle -- pick `--spec-draft-mtp-vocab N` from the MODEL, not from a guess

**Status: OPEN (opened r464, 2026-12-09).**  Nothing here is in the delivery: `wip/` is never applied, nothing in this
directory reaches `patches/`, no gate covers it, and a promotion is a maintainer decision (`AGENTS.md` -> *WIP and
promotion rules*).  There is no open `TODO.md` handle for this campaign: the earlier `#461` citation was
wrong — `#461` belonged to the closed `mixed-split-boundary` campaign.  A `TODO.md` row needs the
maintainer's approval first.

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

1. A `utilities/` analyser first (a tool that measures and reports, changes nothing -- `utilities/README.md`): read the
   GGUF, print the candidate `N` values with the acceptance risk each carries, the head MiB they save per device, and
   the script coverage of the ids they include.  A tool is not a block and needs no approval to exist.
2. Only then the load-time hook: a `llama_context_params` default derived from the model, with the explicit flag still
   winning.  That is a block amendment and is asked first.

## Acceptance criteria (before any promotion)

* the analyser's recommendation reproduces the measured optimum on the models this repo benchmarks (`N = 98304` for
  Qwen4-35B-A3B on one device, "no subset" at 3 devices), and says `UNKNOWN` rather than guessing on a file it cannot
  analyse;
* the recommended `N` is never a regression against the delivery's default on any arm of the r464 matrix
  (`WORKLOG.md` 261209.005);
* the fallback stays the safety net, and `LLAMA_MTP_VOCAB_FALLBACK=0` still reproduces the pre-r464 subset behaviour.
