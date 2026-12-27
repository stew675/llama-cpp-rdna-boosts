# mtp-vocab-oracle — derive `--spec-draft-mtp-vocab` from the model, not a guess

Read-only analyser for the delivery's MTP draft-vocabulary subset
(`--spec-draft-mtp-vocab N`, blocks `0013`/`0017`; `d2t` precedence and the r623
script-balanced default / r464 per-request fallback).  It reads the GGUF header,
tensor table and tokenizer metadata directly — no model load, no GPU, no model
execution — and prints the measurements behind every verdict.

**Not part of the delivery set** (`utilities/README.md`): nothing here is in
`patches/`, nothing here is applied by `scripts/apply-all.sh`, and nothing here
is covered by a release gate.  The tool is read-only, needs no root and leaves
the machine as it found it.

## Usage

```bash
# what should --spec-draft-mtp-vocab be for this file on 1 device?
utilities/mtp-vocab-oracle/mtp-vocab-oracle MODEL.gguf --devices 1

# the 3-device tensor split (where N * n_devices must stay below the head rows)
utilities/mtp-vocab-oracle/mtp-vocab-oracle MODEL.gguf --devices 3

# evaluate explicit candidates (marked *) and the legacy prefix arm
utilities/mtp-vocab-oracle/mtp-vocab-oracle MODEL.gguf --devices 1 \
    --target 65536 --target 98304 --mode balanced

# machine-readable output (full candidates, coverage counts, d2t mapped ids)
utilities/mtp-vocab-oracle/mtp-vocab-oracle MODEL.gguf --devices 1 --json
```

Options: `--devices N` (the device count is a fact of the run, not of the file;
omitting it gives an `UNKNOWN` recommendation, exit 3), `--mode balanced|legacy`
(`balanced` is the delivery default; `legacy` is `LLAMA_MTP_VOCAB_BALANCED=0`),
`--candidates a,b,c` (override the default candidate grid; mostly for tests),
`--target N` (repeatable; adds and marks an explicit `N`), `--json`.

Exit codes: `0` analysed (including an explicit no-subset recommendation),
`3` `UNKNOWN` (missing/unrecognised tokenizer or head, unknown quant type,
unreadable `d2t`, omitted `--devices`), `2` usage / IO error.

`./selftest.py` builds temporary GGUF fixtures (no committed binaries) and checks
the parser, GPT-2 byte-level decoder, r623 script classifier, 50/45/5
water-fill planner, scaled 248320-token recommendation, d2t mapped-id and
monotonic fixtures, unknown-tokenizer/non-GGUF `UNKNOWN` exits, and legacy arm.
`./selftest.py --real-models` additionally checks the campaign's local models
when present and skips absent ones.  `EXAMPLE-REPORT.md` is a committed example
of the real Qwen4-35B-A3B Q8_0 one-device and three-device outputs.

## What it reports

* **LM head** — the tensor the MTP graph scores with (`output.weight`, or the
  tied `token_embd.weight` when absent; `gemma4-assistant` uses its own tied
  token embedding), row count, quant type, `n_embd`, bytes/row, total bytes, and
  the per-device share.  The subset head is **mirrored per device** while the
  untrimmed head is split, so the width rule is `N * n_devices < head_rows`
  (also checked conservatively on the selected rows: `n_sel * n_devices <
  head_rows`, and `n_sel < head_rows` as the runtime builder requires).
* **`d2t` trim** — when a file carries a `d2t` I64 table whose width equals the
  trimmed `output` rows, it reports the draft row count and reads the mapped
  token ids from the tensor data (the full list in `--json`).  `N` is a **draft
  row count** there, not a token-id prefix; each candidate is graded by the
  runtime mapped-prefix merge-rank check (`mtp_draft_vocab_ids_ranks_monotonic`).
* **Tokenizer** — `n_vocab`, model/pre, merge count, the global merge-order
  guard (`mtp_draft_vocab_ids_follow_merge_order`: `n_first/out_of_order`), and
  the r623 script buckets: control/user-defined and byte/single-byte tokens are
  fixed, ordinary UNUSED are skipped, and ordinary pieces are classified
  ASCII/Latin, CJK or other with the exact codepoint ranges of
  `src/llama-mtp-vocab-plan.h`.  On the Qwen 248,320-token tokenizer this
  reproduces the r623 bucket counts exactly: `ascii=140071 cjk=55571
  other=52146 fixed=289 (special=33 byte/single=256) unused=243`.
* **Candidates** — for each `N` in the default grid (multiples of 8192 above
  65536 rows, else `head_rows/32`; at most 64 entries) or `--candidates`: the
  selected row count, script coverage counts/percentages under the exact 50/45/5
  water-fill (or the legacy prefix rule), a coverage-calibrated fallback-risk
  label per script, subset MiB mirrored per device, per-device MiB saved versus
  the head it replaces, width-rule and (d2t) merge-monotonic pass/fail.
* **Recommendation** — the smallest width-feasible candidate clearing the
  script-coverage floors, or `NO-SUBSET` with the reason (no feasible N clears
  the floors, unsupported architecture, `nextn.shared_head_head` present, no
  embedded MTP head, merge-order guard rejection), or `UNKNOWN` when the file
  cannot be analysed or the device count was not requested.

### Coverage floors and risk (calibrated, not frequency)

A GGUF carries no token frequency, so the tool never pretends to measure prompt
OOV directly.  The floors are calibrated to the recorded r623/r464 measurements
on the 248,320-token Qwen tokenizer and are printed with every run:

| bucket | floor | recorded calibration |
|---|---|---|
| ASCII/Latin | 30 % of vocab ids | N=98304 balanced: 35.0% (49,009 rows), prose OOV 5.1%; N=65536 balanced: 23.3%, prose last-64 OOV 12.5% (8/64) trips the r464 fallback |
| CJK | 75 % of vocab ids | N=98304 balanced: 79.4% (44,106 rows), Chinese OOV 0/52; N=65536: 52.8% |
| other (kana/Hangul/Cyrillic/...) | not a balanced-mode floor; only used when a vocabulary has no ASCII/CJK | r623: these remain >39 % OOV in both arms at N=98304; the r464 fallback is their designed path, so the recommendation notes fallback is expected there |

`--mode legacy` (and the `d2t` arm, whose table order is fixed) does not apply
the CJK floor: a prefix cannot reach the high-id CJK rows, so the ASCII floor
drives the recommendation and CJK relies on the fallback.

## Known limitations

* The recommendation is a **policy over tokenizer-id coverage**, not a throughput
  measurement.  It reproduces the measured optima on the campaign models
  (`N=98304` for Qwen4-35B-A3B Q8_0 at 1 and 2 devices, `NO-SUBSET` at 3; same
  for Qwen3.8-27B Q8_0 and Qwen3.5-4B Q8_0), but every new payload still needs
  the MTP adaptive protocol before a default-on decision.
* Decoding of token pieces covers BPE models (`gpt2`, `gemma4`, `hybriddna`,
  `whitespace`) with the GPT-2 byte-level map or SPM-style `▁` escape, and SPM
  models (`llama`, `t5`, ...).  Any other tokenizer model, a missing
  `tokenizer.ggml.token_type`, a missing tokens/merges array, or an unknown
  quant type returns `UNKNOWN` rather than guessing.  No local `gemma4` /
  `gemma4-assistant` MTP file or `d2t` file was present for a real-model check;
  the d2t arm was checked on synthetic fixtures and a generated 32,768-row
  Qwen3.5-4B d2t fixture.
* Split GGUFs must have their sibling shards present; a missing shard is warned
  about and any tensor data in it is `UNKNOWN`.
* No device count is inferred from the file; `--devices` must be supplied.
* Embedded-MTP detection uses `*.nextn_predict_layers` metadata / `*.nextn.*`
  tensor names; `nextn.shared_head_head.weight` present means the delivery
  declines the subset (r447 item 4), which the analyser reports as `NO-SUBSET`.
