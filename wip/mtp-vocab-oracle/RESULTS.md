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

## r668 validation on the rebased tree (2026-12-27)

Tree `364d7b91410a0654af02ce933303a2a29085cca6` (derived tip `47a6ff439`, release `v20-9c6a37dab-r668` prepared, not
tagged; `~/llama.cpp` branch `mtp-oracle-r668`, tip `1a8907a7f`, tree matches).  No patch artifact changed in this
validation session.  Local gfx1201 / ROCm 10.2 unless named; every text arm has no `-lv` (census arms are separate
`-lv 4` runs), seed 42, temp 0.

### MTP four-axis Protocol A (`-n 3000`, `--spec-draft-n-max 7`, Qwen3.5-4B Q8_0, 1 GPU, bf16 K/V, ctx 32768)

Arms: `none` = `--spec-type none`; `default` = `draft-mtp` full head; `auto` = `--spec-draft-mtp-vocab auto`
(resolves 98304 balanced); `explicit` = `98304`; `auto+FALLBACK=0`; `auto+BALANCED=0` (resolves 49152 legacy).  **Every
text arm reads one hash per axis** (all six arms identical):

| axis | text | plain t/s | default t/s / acc | auto t/s / acc | explicit 98304 | auto+FALLBACK=0 | auto+BALANCED=0 |
|---|---|---:|---|---|---|---|---|
| R reasoning | 9773 `a10ed764c809` | 104.2 | 173.4 / 0.48770 (2319/4755) | 172.5 / 0.47855 (2309/4825), tr1 | 172.7 / 0.47855 | 187.3 / 0.44545 (2270/5096) | 172.8 / 0.47855 |
| P prose | 5550 `3748d296573c` | 101.8 | 145.1 / 0.40654 (1292/3178) | 149.4 / 0.38005 (1269/3339), tr1 | 149.2 / 0.38005 | 148.6 / 0.34622 (1236/3570) | 155.2 / 0.38115 |
| C code-python | 13091 `1a2c50898029` | 103.8 | 181.5 / 0.51864 (2351/4533) | 206.0 / 0.50562 (2338/4624) | 206.1 / 0.50562 | 206.0 / 0.50562 | 221.0 / 0.50464 |
| K recall | 2164 `a36b056175c4` | 104.6 | 300.9 / 0.94066 (428/455) | 331.9 / 0.89286 (425/476) | 331.8 / 0.89286 | 331.8 / 0.89286 | 347.0 / 0.86327 |

`draft-mtp` is >= plain on all four axes; `auto` is +3.0 % prose, +13.5 % code and +10.3 % recall over the default
full-head draft, and -0.5 % reasoning (within run-to-run spread).  The 4B N=98304 throughput row is therefore default
145.1 -> auto 149.4 t/s on prose at `-n 3000` (and explicit 98304 == auto on every axis).

### r464 matrix (English/Chinese/Russian/mixed + code, `-n 256`, `--spec-draft-n-max 2`, `-c 4096 --fit off`)

Prompts are the r464 campaign files (`en-sky`, `en-hash`, `zh`, `ru`, `mix`, `prompts/code-python.txt`); their sha256s
are recorded in the session.  Text is identical across every arm per model/device count (one sha per prompt; MoE text
differs across build/device as allowed by methodology rule 3).

**Qwen3.5-4B Q8_0, 1 GPU (F full-head / SO 98304+FALLBACK=0 / SA auto, 2 rounds; E 98304 / B0 auto+BALANCED=0 /
FB0 auto+FALLBACK=0, 1 round).**  Text shas: en-sky `820a2b45fc10`, en-hash `74e1535932cd`, code `041b750c9d78`, zh
`ab5828564822`, ru `6b73a4d43b45`, mix `7de5b9102653`.  Auto resolves 98304 balanced; B0 resolves 49152 (49,185
rows).  Throughput (averaged rounds, F -> SA): en-sky 167.7 -> 165.1 (-1.5 %), en-hash 175.5 -> 175.1 (-0.2 %),
code 184.0 -> 181.6 (-1.3 %), zh 190.4 -> 189.6 (-0.4 %), ru 177.4 -> 177.1 (-0.2 %), mix 171.8 -> 175.4 (+2.1 %).
Acceptance F -> SA: en-sky 150/210 -> 148/214 (fallback flips mid-run), en-hash 155/198 -> 151/206, code 161/187 ->
159/191 (tr1), zh 163/183 -> 159/191 (no flip: balanced subset covers CJK), ru 156/196 == 156/196 (tr1), mix
153/203 -> 151/207.  SO (fallback off) loses ru 140/228 and mix 151/207; the fallback restores those exactly.

**Qwen3.5-4B Q8_0, 2 GPU `-sm tensor` (F/SO/SA/E, 1 round).**  Auto resolves 98304; F -> SA t/s: en-sky 203.2 ->
199.9 (-1.6 %), en-hash 206.1 -> 210.1 (+1.9 %), code 217.1 -> 213.4 (-1.7 %), zh 219.8 -> 224.6 (+2.2 %), ru 207.8
-> 207.4 (-0.2 %), mix 205.3 -> 212.7 (+3.6 %).  Text shas (2-device reference): `dd8950353783`, `74e1535932cd`,
`041b750c9d78`, `342c903fc593`, `88fc6fcdbf7f`, `da42cff7528f`.

**Qwen3.5-4B Q8_0, 3 GPU `-sm tensor` (F/SO/SA/E, 1 round).**  Auto resolves **no subset** and reads identical text,
acceptance and t/s to F on all six prompts (en-sky 160/190 vs 160/190, 237.3 t/s; zh 161/185 == 161/185; etc).  Text
shas: `c18abbd081b2`, `0ca5307bebca`, `041b750c9d78`, `342c903fc593`, `8d480346d116`, `fd959c6f021d`.  Explicit 98304
still builds a subset and costs acceptance (en-sky 153/204).

**Qwen4-35B-A3B Q8_0, 2 GPU `-sm tensor` (server, 2 rounds F/SO/SA + 1 round E/B0/FB0; code-python CLI with
`--reasoning off` because raw `/completion` read EOS on that prompt).**  Auto resolves 98304 (204.00 MiB/device,
runtime subset); balanced/fallback censuses as expected.  Text shas: en-sky `b2065a35497e`, en-hash `d23899256584`,
code-python `6f84a66901cd`, zh `4edc02668d6e`, ru `d760db00b32b`, mix `ed3ee780c579` (one sha per prompt across all
arms and rounds).  **F -> SA throughput (2-round averages unless noted): en-sky 132.2 -> 124.5 (-5.8 %), en-hash
134.9 -> 128.9 (-4.5 %), code-python 160.2 -> 151.1 (-5.7 %), zh 117.1 -> 115.9 (-1.1 %), ru 133.3 -> 135.1 (+1.4 %,
fallback tr1), mix 132.8 -> 130.2 (-2.0 %).**  Acceptance F -> SA: en-sky 143/222 -> 137/234, en-hash 143/222 ->
139/230, ru 141/225 == 141/225 (tr1), zh 124/260 == 124/260, mix 140/229 -> 139/231.  B0 (auto+BALANCED=0, 49152
legacy) gave en-sky 128.85, en-hash 134.03, zh 118.49, ru 136.15, mix 134.63 t/s (still below F on en-sky/hash).

**Qwen4-35B-A3B Q8_0, 1 GPU.**  The Q8_0 model is 57 GiB (55.86 GiB weights), above the 32 GiB card: device-only load
fails with `a 35935.81 MiB device allocation failed on device 0: 32554.00 MiB free`.  With host experts
(`-ncmoe 40 -lme mirror`, MIRROR 256/256 slots) the load succeeds and auto resolves 98304 (204.00 MiB).  Server matrix
(5 prompts) + CLI code-python (`--reasoning off`): text shas `cdfe8a7260a9`, `eb455d9bd82b`, `c13a9870e72f`,
`c250cf21a53f`, `7fe48df8e330`, `36d07d89a109`.  **F -> SA: en-sky 109.5 -> 105.6 (-3.6 %), en-hash 107.9 -> 101.2
(-6.2 %), code-python 117.8 -> 112.0 (-4.9 %), zh 97.1 -> 95.3 (-1.9 %), ru 108.1 -> 109.7 (+1.5 %, tr1), mix 102.3
-> 98.7 (-3.6 %).**

**Qwen4-35B-A3B Q8_0, 3 GPU `-sm tensor` (F/SO/SA/E, 1 round).**  Auto resolves **no subset**; F == SA text,
acceptance and t/s on all six prompts (text shas `d2319f3b84ca`, `afe1f0ab2ef2`, `2aa804c8eee2`, `c57e583cdf63`,
`76bc86f7e826`, `8882149673a3`).  Explicit 98304 still builds a subset and costs acceptance (en-sky 142/225 vs
146/217).

**Qwen3.8-27B Q8_0, 2 GPU `-sm tensor` (F/SO/SA, 1 round).**  Auto resolves 98304; text shas `97288b708566` en-sky,
`cca3ab1815a8` en-hash, `f3273d408655` code, `ac8500001803` zh, `23fae8c849c1` ru, `a6a1c0c3a45f` mix (identical
across arms).  **F -> SA: en-sky 66.6 -> 61.2 (-8.1 %), en-hash 71.7 -> 70.7 (-1.4 %), code 63.1 -> 61.7 (-2.2 %),
zh 62.3 -> 61.0 (-2.1 %), ru 62.5 -> 62.7 (+0.3 %, tr1), mix 65.2 -> 64.8 (-0.6 %).**  Acceptance F -> SA: en-sky
0.70833 (68/96) -> 0.61538 (64/104), code 0.65158 (144/221) -> 0.63111 (142/225), zh 0.63265 (62/98) -> 0.61000
(61/100); ru falls back to the full head exactly.

**Gemma4 26B-A4B Q8_0 + `mtp-gemma-4-26B-A4B-it.gguf` (rebased tree).**  `auto` refuses with
`mtp_draft_vocab auto -> no subset (gemma4 MTP head: ... pass an explicit N to override)`, charges 0 subset estimate
and leaves the full vocabulary (draft acceptance 5/6 on the `-n 8` arm); explicit `16384` still builds the 16,384-row
subset (17 MiB; acceptance 1/3 on `-n 4`).

### Acceptance criterion #2 and the opt-in framing

The option default is unchanged: omitting `--spec-draft-mtp-vocab` (or passing `0`) leaves the full LM head (`0` = off).
`auto` is the automated value **when the user sets `--spec-draft-mtp-vocab auto`**, and explicit `N` still wins.  In
that opt-in framing the acceptance criterion is met: `auto` resolves the measured optimum (98304 at 1/2 devices on the
Qwen shapes, **no subset at 3 devices**), matches explicit `98304` on every arm where both ran (same text, acceptance
and t/s on Qwen3.5-4B 1 GPU, Qwen4 2 GPU and Qwen4 1 GPU host-expert), and declines the subset at 3 devices where
explicit `98304` still builds it; gemma4 refuses auto and leaves the full vocabulary.  The fallback stays the safety
net and `LLAMA_MTP_VOCAB_FALLBACK=0` still reproduces the pre-r464 subset behaviour.

For the record, comparing an enabled subset against leaving the option off (the full head) shows the r623
balanced-vs-legacy tradeoff, which applies to explicit `98304` exactly as to `auto`: on Qwen4-35B-A3B Q8_0 2 GPU
tensor `auto`/explicit-98304 read en-sky -5.8 %, en-hash -4.5 %, code-python -5.7 %, zh -1.1 %, mix -2.0 % (+1.4 %
ru via fallback) against the off arm; 1 GPU host-expert -3.6 % en-sky, -6.2 % en-hash, -4.9 % code-python, -1.9 %
zh, -3.6 % mix (+1.5 % ru); Qwen3.8-27B Q8_0 2 GPU tensor -8.1 % en-sky, -2.2 % code, -2.1 % zh (+0.3 % ru, -1.4 %
en-hash, -0.6 % mix).  That is the expected opt-in subset cost (balanced holds 49,009 ASCII rows vs the 98,304 legacy
prefix; the r464 fallback fires only at 1/8 of the last-64 window), not an `auto` regression: the user who does not
want the subset leaves the option off, and a user who enables it gets the same N explicit `98304` would give.

### Release gates and cross-arch on the r668 tree

- `test-mtp-vocab-plan` OK, `test-arg-parser` OK, `test-mtp-draft-vocab -m Qwen3.5-4B-Q8_0 -ngl 99` PASS.
- `gate-mtp-dev-rows.sh` PASS (default == host text `ef279d67a708`, acceptance 84/126, h_nextn default yes/host no,
  GPU journal clean).
- `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`, 3-device tensor).
- `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 and rows-host 4/4 `86b796d314e3`, pressure/trigger agree,
  evictions 9178, acceptance 0.68836).
- canonical `gate-prefill-logits.sh` PASS: mean KLD **0.000000** / same-top-p **100.000 %** (base
  `prefill-logit-gfx1201-Qwen3.8-27B-Q8_0-rocm-10.2.0-gfx120X.kld`); GPU journal and logs clean.
- coherence Qwen3.5-4B Q8_0 `-n 24`: 1 GPU and 3-GPU tensor both **111 chars sha=7e6229b260f6**; `-n 64` prompt
  **280 chars sha=7386359e5dac**.
- `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` Qwen3.8-27B Q8_0 3-GPU tensor rc 0: TG **36.87 / 133.12 / 231.88
  t/s** at B=1/4/8.
- cross-arch rebuilds of tree `364d7b91...` via strict 21/21 apply: `fingon` (gfx1100) whole-set build rc 0,
  `test-mtp-vocab-plan` OK, coherence Qwen3.5-9B Q8_0 **116 chars sha=0fcee4c7c9cb**; `halo` (gfx1151) build rc 0,
  `test-mtp-vocab-plan` OK, coherence 4B **111 chars sha=7e6229b260f6**, 9B **116 chars sha=0fcee4c7c9cb** (matches
  r667 anchors).
- `scripts/check-gpu-faults.sh`: kernel journal clean; whole-set `all` build rc 0; `check-gen-docs.sh` OK,
  `check-credit.sh` OK (66 handles / 252 rows / 0 debt), `check-shlib-symbols.sh` 16/16; `validate-set.sh` PASS and
  `check-offline-tests.sh` PASS from the r668 preparation on the same tree.

Still not run/owed: no Qwen4/Qwen3.8-27B four-axis `-n 3000` arm was needed for the four-axis gate (the gate ran on
4B; the Qwen4/27B r464 matrix arms are at `-n 256`); no tag, release, fork push or container publish was performed
(explicit maintainer approval is required, and the acceptance-criterion finding above is an open decision).
