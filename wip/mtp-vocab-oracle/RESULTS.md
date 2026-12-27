# mtp-vocab-oracle — Phase 1 results and Phase 2 proposal

Date: 2026-12-27.  Branch `main` at `9e96e1bd` (after r666 and the bench-56gb
archive).  Nothing in `patches/`, `release.json`, any delivery option/default
or any gate was changed by this phase; the delivery tree and block structure
are untouched.  Phase 2 (the load-time `auto` hook) is **awaiting maintainer
approval** — see the bottom of this file.

## What was built (Phase 1, allowed without approval)

| path | what |
|---|---|
| `utilities/mtp-vocab-oracle/mtp-vocab-oracle` | read-only GGUF analyser: head/quant/row bytes, `d2t` mapped ids, tokenizer merge guard, r623 script classification, candidates with coverage/risk/MiB-per-device, width rule, recommendation for `--devices N` |
| `utilities/mtp-vocab-oracle/selftest.py` | generated temporary GGUF fixtures + unit checks; `--real-models` checks the local campaign models |
| `utilities/mtp-vocab-oracle/README.md` | tool contract, calibrated floors, limitations |
| `utilities/mtp-vocab-oracle/EXAMPLE-REPORT.md` | committed example output (Qwen4-35B-A3B Q8_0, 1 and 3 devices) |
| `utilities/README.md` | tool row added |

The analyser never executes a model, never writes to the model file, needs no
root, and prints `UNKNOWN` (exit 3) for a file it cannot analyse or when
`--devices` is omitted.  It mirrors the delivery's exact arithmetic:
`src/llama-mtp-vocab-plan.h`'s UTF-8/CJK/Latin ranges, the 50/45/5 water-fill
and legacy prefix rule, `mtp_draft_vocab_ids_follow_merge_order` and
`mtp_draft_vocab_ids_ranks_monotonic`'s rank table, and
`mtp_draft_vocab_get`'s `d2t_trimmed` / row-limit conditions.

## Verification on the local models (2026-12-27)

All three campaign models are present; no number below is invented.  Commands:

```bash
utilities/mtp-vocab-oracle/selftest.py
utilities/mtp-vocab-oracle/selftest.py --real-models
utilities/mtp-vocab-oracle/mtp-vocab-oracle MODEL.gguf --devices 1|2|3
```

`selftest.py` (fixtures + unit checks): **OK** (`OK: mtp-vocab-oracle selftest`).
`selftest.py --real-models`: **OK**, 8/8 real-model checks:

```
real model OK: Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf devices=1 -> RECOMMEND 98304
real model OK: Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf devices=2 -> RECOMMEND 98304
real model OK: Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf devices=3 -> NO-SUBSET None
real model OK: Qwen3.8-27B-Q8_0.gguf devices=1 -> RECOMMEND 98304
real model OK: Qwen3.8-27B-Q8_0.gguf devices=2 -> RECOMMEND 98304
real model OK: Qwen3.8-27B-Q8_0.gguf devices=3 -> NO-SUBSET None
real model OK: Qwen3.5-4B-Q8_0.gguf devices=1 -> RECOMMEND 98304
real model OK: Qwen3.5-4B-Q8_0.gguf devices=3 -> NO-SUBSET None
```

Measured shape and recommendation table (values from the tool output):

| model | arch | LM head | rows | quant | bytes/row | head MiB | tokenizer | merge guard | 1 dev | 2 dev | 3 dev |
|---|---|---|---:|---|---:|---:|---|---|---|---|---|
| Qwen4-35B-A3B Q8_0 (2 shards) | qwen4exp | `output.weight` | 248,320 | q8_0 | 2,176 | 515.31 | ascii 140,071 / cjk 55,571 / other 52,146 / fixed 289 / unused 243 | PASS, 247,587/248,320, 0 out of order | **RECOMMEND 98304** (204.00 MiB subset, 311.31 MiB/dev saved, 60.4 %) | **RECOMMEND 98304** (53.66 MiB/dev saved, 20.8 %) | **NO-SUBSET** — largest width-feasible N=81920 has ascii 29.1 %, cjk 66.1 % (< 30 %/75 % floors) |
| Qwen3.8-27B Q8_0 | qwen35 | `output.weight` | 248,320 | q8_0 | 5,440 | 1,288.28 | same counts | PASS | **RECOMMEND 98304** (510.00 MiB subset, 778.28 MiB/dev saved) | **RECOMMEND 98304** (644.14 MiB share, 134.14 MiB/dev saved) | **NO-SUBSET** (same N=81920 coverage shortfall) |
| Qwen3.5-4B Q8_0 | qwen35 | tied `token_embd.weight` | 248,320 | q8_0 | 2,720 | 644.14 | same counts | PASS | **RECOMMEND 98304** (255.00 MiB subset, 389.14 MiB/dev saved) | — | **NO-SUBSET** (same N=81920 coverage shortfall) |

Spot-check: Qwen3.8-27B UD-Q4_K_XL (qwen35, head q4_K, 2 devices) also
recommends **98304** (subset 393.75 MiB/dev, full-head share 497.31 MiB/dev,
saved 103.56 MiB/dev); the tokenizer and row count are the same as the Q8_0
file.

### Known-optimum agreement

* **Qwen4-35B-A3B Q8_0, 1 device -> N = 98304** — matches the campaign README's
  measured optimum.  The selected balanced subset is 98,304 rows: `ascii =
  49,009/140,071 (35.0 %)`, `cjk = 44,106/55,571 (79.4 %)`, `other =
  4,900/52,146 (9.4 %)`, fixed 289 included in the cap.
* **Qwen4-35B-A3B Q8_0, 3 devices -> no subset** — matches the campaign: the
  width rule caps N below 82,773; every grid candidate that fits (up to 81,920 =
  ascii 29.1 %, cjk 66.1 %) is below the coverage floors, so the recommendation
  is `NO-SUBSET`.  (The r464/validation record's 3-GPU finding is that no
  profitable N exists there; 64,000 was measured at −9.4 % from acceptance loss.)
* **Qwen3.8-27B Q8_0 / Qwen3.5-4B Q8_0 -> N = 98304 at 1/2 devices, no subset
  at 3** — same 248,320-token tokenizer and head row count; the r107/r623
  measured recommendation is 98304 on the dense 27B (and r447 used 98304 on the
  4B), and 3 devices has the same width/coverage arithmetic.  **No new
  throughput measurement was taken in Phase 1**; the existing r107/r623/r464
  records are the evidence and a Phase 2 gate run re-measures the matrix.

### `d2t`-trimmed head validation

No `d2t` file existed in `~/.cache/rdna-boosts/fixtures`; the campaign's
generator `archive/work/spec-draft-mtp-vocab-relaunch/make-d2t-fixture.py` was
used to build a temporary fixture from Qwen3.5-4B Q8_0:
`--rows 32768 --offset 1000` (863 MiB, deleted after the measurement; recreate
with the archive script).  The tool reported:

```
d2t trim:
  d2t tensor: rows=32768  output rows=32768  trimmed=True  type_id=27
  N is a DRAFT ROW COUNT on this file; row i maps to token id d2t[i]
  mapped ids (32768 entries): first [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007] ... [33764, 33765, 33766, 33767]  (full list in --json; same as token-id prefix: NO)
```

At `--candidates 16384,32767,32768 --devices 1`: N=32767/32768 monotonic PASS
(mapped ids follow merge rank), N=32768 `rows_ok`/width FAIL (`N < head rows`
is 32768 < 32768 false), N=16384 PASS; all three are below the coverage floors
(ascii 11.6–23.1 %, cjk 0.0–0.1 %) so it recommends `NO-SUBSET` (leave the
file's own `d2t` trim in charge).  This reproduces the r447/r464 fixture's
mapped-id semantics (`--rows 65536 --offset 1000` at N=32768 covers ids
1000..33767; the first 32768 mapped ids here are the same 1000..33767).

The selftest fixtures additionally cover: a reversed `d2t` table (monotonic
FAIL, recommendation `NO-SUBSET`), a missing-tokenizer file (`UNKNOWN`,
exit 3), a non-GGUF file (`UNKNOWN`, exit 3), a 300-token unsupported-arch file
(`NO-SUBSET`), an omitted `--devices` (`UNKNOWN`, exit 3), `--target` marking,
the legacy prefix arm, and the scaled 248,320-token Qwen proportions (983 at 1
device, no subset at 3).

## What remains owed / known limitations

* **gemma4 real file checked (2026-12-27)**: `Gemma4/26B-A4B/Q8_0/gemma-4-26B-A4B-it-Q8_0.gguf` + `mtp-gemma-4-26B-A4B-it.gguf` (arch `gemma4-assistant`, tied `token_embd.weight`, rows 262144, q8_0, 1088 B/row, 272 MiB head).  The analyser decoder was fixed for the gemma4 forced whitespace-escape pre-type (buckets now match runtime: ascii=162041 / cjk=20950 / other=78764 / fixed=389; merge guard PASS 236339/262144, 30 inversions).  The pre-guard auto arm picked 81920 and measured draft acceptance **0.55401 (159/287)** vs full head **0.61338 (165/269)** on 2-device `-sm layer`, 256-token prose, 1200-char prompt (`-c 4096 -b/-ub 512 -n 256 --seed 42 --temp 0 --spec-draft-n-max 3`), so `auto` now refuses `gemma4`/`gemma4-assistant` and leaves the full vocabulary (explicit N still overrides); this matches the r107 record in `archive/work/spec-draft-mtp-vocab/README.md` §3.3.
* The coverage floors are calibrated on the Qwen 248,320-token tokenizer and
  the recorded r623/r464 prompts; coverage is a proxy for prompt OOV, not a
  frequency measurement.  Phase 2's gate run must verify the recommendation
  against the r464 matrix (English, Chinese, Russian, mixed, code, and the 4B
  1-device cases).
* Qwen3.5-4B was previously measured with N=65536 (+7.6 % over plain MTP in
  the r447 relaunch note) and with N=98304 in the r447/r464 purity/acceptance
  arms (acceptance 0.86667, text identical); its N=98304 throughput on the
  current tree is owed before any default-on decision.
* Device count is not discoverable from the GGUF; the tool requires
  `--devices`, and at load time the engine must supply the number of devices
  the draft head is split across (see the Phase 2 open questions).

## Phase 2 — load-time `auto` hook (proposal; approval gate)

**UX.** `--spec-draft-mtp-vocab` accepts `auto` alongside `0` (off) and explicit
`N` (which still wins, for A/B, bisection and compatibility).  `auto` is a
model-derived resolution, not a magic integer: the analyser's policy ported to
C++ (candidate grid, 50/45/5 water-fill / legacy prefix, ASCII 30 % / CJK 75 %
coverage floors, `N * n_devices < head rows` width rule, row limit, d2t
monotonic check, runtime merge-order guard).  It resolves once from the loaded
model's tokenizer/head/`d2t` and the device count, then runs the existing
subset builder.  If it cannot resolve a paying subset it behaves as no subset
request (so `d2t` if present, else full vocabulary — the documented three-way
precedence is preserved) and explains the choice in the `-lv 4` census.

**Interaction rules.**
* explicit `N > 0` wins over everything (unchanged);
* `0` = off (unchanged; no subset, no auto);
* `auto` resolves `N` if a candidate clears the floors and width rule; else
  behaves as `0` (falls through to `d2t` if the file has one, else full);
* `LLAMA_MTP_VOCAB_BALANCED=0`: auto evaluates the legacy prefix arm (ASCII
  floor only, CJK fallback by design), not the balanced stats;
* `LLAMA_MTP_VOCAB_FALLBACK=0`: auto never disables the r464 fallback; the
  env var remains the per-request safety-net kill switch;
* multi-device: the width rule uses the device count; 3 devices on a 248k-vocab
  Qwen resolves no subset (as the analyser shows);
* unsupported arch, `nextn.shared_head_head`, non-BPE tokenizer, merge-guard
  failure, unknown/incomplete tokenizer metadata, unreadable `d2t`: warn at
  `-lv 4` and fall back to no subset (`d2t`/full), never crash or regress;
* `--fit`/probe contexts: auto must not allocate the subset during a probe;
  whether the resolved subset bytes enter the `--fit` estimate is an open
  question (the existing subset is documented as outside the fit estimate:
  510 MiB at 98304 on the 27B).

**Block ownership and files to touch (verify at implementation time).**
Current tree ownership of the relevant lines: `0000` foundational interface
(`src/llama-model.cpp`'s `mtp_draft_vocab_get` and merge guards,
`src/llama-model.h`'s `llama_mtp_draft_vocab` struct); `0012` the model/loader/
graph/context layer (`src/llama-mtp-vocab-plan.h`, `src/llama-context.cpp`'s
MTP-arm ctor block, `src/llama-cparams.h`, `include/llama.h`'s
`mtp_draft_vocab`, `src/llama-model.h` declaration, `qwen4exp`/
`gemma4-assistant` subset hook lines); `0013` the MTP draft family
(`common/speculative.cpp` fallback and `cparams.mtp_draft_vocab` copies,
`common/common.h` `mtp_vocab`, `src/models/qwen35{mo,e}.cpp` hooks,
`tests/test-mtp-vocab-plan.cpp`, `tests/test-mtp-draft-vocab.cpp`,
`tests/CMakeLists.txt`); `0014` carries `common/common.cpp`'s sidecar
`cparams_dft.mtp_draft_vocab` propagation line; `0017` the CLI/args surface
(`common/arg.cpp` parser/help); `0019` the generated docs
(`tools/{cli,server,completion}/README.md`), plus `ENVIRONMENT.md`/`DIAGNOSTIC.md`
§3 and `patches/README.md` notes (delivery docs, not patch artifacts).

**No new block and no new block renumbering.**  A new env var is not needed:
`LLAMA_ARG_SPEC_DRAFT_MTP_VOCAB` already carries the value string; its help
text and generated docs change to document `0 | N | auto`.  No `TODO.md` item
will be created or closed without approval.

**Approval questions for the maintainer:**
1. **opt-in vs default-on.**  Should `auto` remain an opt-in flag value (default
   `0` unchanged) until the full r464 matrix is re-measured, or be default-on?
   Evidence for keeping opt-in first: existing r107/r623 records say the
   option stays opt-in because the gain is payload-specific (+1.4 % dense 27B
   2 GPU, 3 GPU negative at N=98304, gemma4 no-op, MoE neutral; r623 balanced
   English/code acceptance down vs legacy).  `auto` removes the 3-GPU negative
   (it picks no subset) and reproduces 98304 on the campaign shapes, but
   Qwen3.5-4B N=98304 throughput and every r464 matrix arm must still be
   measured before changing a default.
2. **Device count source / split mode.**  Use `model.devices.size()` (or the
   number of devices the draft head's buffer is split across?) — and does the
   width rule apply under `-sm layer` as well as `-sm tensor`?  The measured
   rule comes from tensor-split mirroring; layer-split head placement should
   be verified before `auto` applies the cap there.
3. **`d2t` files.**  Should `auto` be allowed to choose a runtime subset below
   the file's own `d2t` trim (if the mapped prefix passes rank/coverage/width),
   or should `auto` leave a `d2t` file on upstream's trim (no explicit subset)?
   The analyser currently recommends no subset on the generated fixture
   because its mapped prefix fails the coverage floors, but the policy choice
   for a mapped prefix that does clear them is the maintainer's.
4. **`--fit` reserve** for the resolved subset (existing behaviour excludes
   the subset from the fit estimate; keep or charge it?).
5. **Block ownership** confirmation if the implementation touches `0000` /
   `0014` lines as listed above (only existing layer blocks; no new block).
6. **gemma4 real-file coverage** (none local today).

**Verification plan after approval** (AGENTS.md change-to-gate table):
model-free unit tests for auto parsing/selection, device threshold, d2t mapped
ids, unknown-file fallback, explicit-N precedence and balanced/legacy arms;
`test-mtp-vocab-plan` and `test-mtp-draft-vocab`; same-seed greedy text
(`plain == draft-mtp` where required) and the MTP four-axis protocol
(`benchmarks/mtp-adaptive-methodology.md`); the r464 matrix arms and
Qwen4-35B-A3B 1-/3-device cases with `LLAMA_MTP_VOCAB_FALLBACK` and
`LLAMA_MTP_VOCAB_BALANCED` kill switches exercised; `scripts/check-offline-tests.sh`,
`scripts/check-gen-docs.sh`, `scripts/check-credit.sh`, `scripts/validate-set.sh`
(patch artifacts change), `scripts/check-rung-file-sets.py` for the re-cut,
`check-numeric-policy` only if a default-on decision requires a row, and the
whole-set build + coherence on the arches/configurations the current tree
requires.  No tag, release, fork push or container publish without explicit
approval.

## Phase 2 landed (2026-12-27, r667 prepared)

Maintainer approval was given after Q1-Q4: default `0` (off) never changes, `auto` is opt-in, device count is the physical devices the model is split across, and the subset space is part of the `--fit` estimate.

Implemented in the existing layer blocks (`0012` + `0013` + `0014` + `0017` + `0019`); `release.json` was re-derived as `v20-9c6a37dab-r667` (tree `4d9eaeb53ffe6564f77bf6ff4b7d5c8882c8372e`, derived tip `166c1706e`) **without a tag/release/push**.  See `WORKLOG.md` 261227.020, `INVARIANTS.md` r667 and `patches/README.md` 261227.020 for the implementation, the `llama_model::n_devices_split()` / `mtp_draft_vocab_auto_resolve()` / `mtp_draft_vocab_estimate()` details and the verification record.  `ENVIRONMENT.md` §3 and `DIAGNOSTIC.md` §3 document `auto`, the census lines and the fit/slab charge.

Verified in this session: `validate-set.sh` PASS, whole-set `all` build rc 0, `test-mtp-vocab-plan` OK, `test-arg-parser` OK, `test-mtp-draft-vocab` PASS, `check-gen-docs.sh` OK, `check-credit.sh` OK, `check-offline-tests.sh` PASS; CLI auto/legacy/explicit/d2t/fallback census on Qwen3.5-4B Q8_0 (1 and 3 devices), Qwen4-35B-A3B Q8_0 (2 and 3 tensor devices), a generated 32,768-row d2t fixture, and same-seed greedy text identity `none == auto == explicit 98304 == auto+FALLBACK=0` (`280 chars sha=7386359e5dac`).

Also verified after the gemma4 guard: `mtp_draft_vocab_auto_resolve` refuses gemma4 with a census reason and `common_mtp_vocab_subset_for` charges 0; the analyser selftest `--real-models` now covers the gemma4 assistant file (`NO-SUBSET` at 1 and 2 devices) and its bucket counts.

Still owed before any default-on or campaign-close decision: the full MTP four-axis protocol at `-n 3000`, the complete r464 matrix (English/Chinese/Russian/mixed/code across device counts and the 4B N=98304 throughput row), a GPU journal scan, and cross-arch (gfx1100/gfx1151) builds/coherence.  `wip/mtp-vocab-oracle/` therefore remains in `wip/` until that evidence and the maintainer's close/archive decision exist.
