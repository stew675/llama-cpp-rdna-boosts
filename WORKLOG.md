# WORKLOG — the dated delivery record

**Today's entries are here, newest first.  Every earlier day is in [`archive/worklog/`](archive/worklog/), one
file per day (`WORKLOG-YYYYMMDD.md`, newest first inside the file), and the table at the end of this file indexes
them.**  That keeps the current day in front of you without a second place to look for it, and the record still
has exactly one entry point.

**Recording work.**  Add the entry at the top of this file with the id `YYMMDD.VVV`: `YYMMDD` is the real local
calendar date, and `VVV` is a per-date sequence that increases in file order, so the topmost entry of a day
carries the highest number.  Never invent or extrapolate a future date, and never reuse an id.

**At the first entry of a new day**, move the previous day's entries into
`archive/worklog/WORKLOG-<that day>.md` (file header in the same form as its neighbours) and add its row to the
index below.  That is the whole roll-over: one move, one row.

A reference written `WORKLOG.md` 261124.012 means entry `261124.012` — it is in this file if it is today's,
otherwise look its day up in the index.

## 261202.020 (no release) -- issue #416 answered and closed: Inkling 2 Mini answers on r412 with and without the DSpark head, symptom 1 was r400/r401's MoE down fold (#410, fixed at r402), and symptom 2 is the model's own thinking budget, not a delivery defect

**What was reported** (a comment in discussion #394, moved into the tracker).  Two symptoms on r400: (1) Inkling 2
Mini produces **no output unless the DSpark draft is loaded**; (2) the model occasionally answers with an **empty
response and `finish_reason=stop`** in an Excel MCP tool-use flow, with unexpected characters ahead of the first
reasoning block in the raw output, and rarely ends a Qwen3.8-27B benchmark run early.  The report also asks whether
the tool-use half can be fixed; that half stays model-side (the answer already given in #394).

**The local shape.**  `Inkling-2-Mini Q8_0` (`inkling2_loop`, 24 blocks, 128 experts, `loop 6..18 x3`,
`expert_weights_scale 8.0`) with its matching `dspark-Inkling-2-Mini-Q8_0` drafter (`dflash` + the DSpark markov
head, rank 256, 3 blocks, window pattern `[T,F,T]`, `block_size 8`, `target_layers [5,23,41,48]` in the UNROLLED
space).  gfx1201, ROCm 10.2, the r412 tree, one R9700 at 32 k context with f16 KV.

**Symptom 1 was already fixed at r402 and does not reproduce.**  Both arms answer, and the no-draft arm's first
tokens are identical to a pure-CPU arm (`-ngl 0`), which is the check r402's fix is judged by:

| arm | result |
|---|---|
| no draft, `llama-cli` | `The capital of France is` -> reasoning then `Paris.`; byte-identical to the CPU arm over the first 12 tokens |
| no draft, `llama-server` | 8/8 varied prompts answered, `finish=stop`, zero control-token strings in `content`, 40.4 t/s decode |
| DSpark head (`-md`, `--spec-type draft-dflash`) | same answers, 67.1-71.0 t/s decode, draft acceptance 187/335 and 71/117 |
| DSpark head, 2 devices `-sm layer` | same answers, 31.1 t/s (the layer split is the split Inkling accepts; it is refused under `-sm tensor` here **and** upstream) |

The reported garbage was the r400/r401 **MoE down + weighted-reduction fold** that read the matmul's output
in-register and dropped its weight scale (#410/#408, fixed at r402 by `024bc3bd`) -- a model with a per-expert
scale tensor is garbage from the first token, which an app turns into "no answer".  This Q8_0 GGUF carries no such
scale tensor, so the exact garbage cannot be reproduced here; the class is #410's own reproduction, confirmed by
its reporter on r402.

**Symptom 2 is the thinking budget, and it is measurable** (`max_tokens 1200`, temp 0, one prompt, r412):

| arm | out tokens | reasoning chars | content |
|---|---:|---:|---|
| default (effort 0.9) | 464 | 1685 | `Jupiter, Saturn, Uranus` |
| `reasoning_effort: high` | 464 | 1685 | same |
| `reasoning_effort: low` (0.2) | 226 | 749 | same |
| `reasoning_effort: minimal` (0.1) | 256 | 958 | same |
| `reasoning_effort: none` (0.0) | 217 | 822 | same |
| `reasoning_budget_tokens: 2048` / `1024` | 464 | 1685 | same |
| `reasoning_budget_tokens: 128` | 141 | 460 | same |
| `reasoning_budget_tokens: 0` | 1200 (all) | 0 | `<|message_model|><|content_thinking|><|end_message|>` repeated |

* **`--reasoning off` is INERT on this template.**  `/props` reports `supports_reasoning_effort` and the six levels,
  but no enable-thinking capability, so `-rea off` cannot reach it: the run reads the same 464 tokens / 1685
  reasoning chars as the default.  An app's "thinking off" switch therefore does not turn this model's thinking off.
* **A minimum effort does not disable thinking either** (822 chars still, and 1685 at the default).  The model
  card says the same in its own limitations section and recommends limiting output tokens and agent turns.
* **A small `max_tokens` is the empty answer.**  At `max_tokens 300` the model spends the whole budget inside the
  reasoning block: `content` is `""` with `finish_reason=length`, which a client shows as an empty stop.  That is
  the reported symptom, and it needs no corruption to produce it.
* **`reasoning_budget_tokens: 0` is the "unexpected characters" arm** and is the natural mapping of "disable
  thinking": the forced end-of-thinking marker makes the model emit `<|message_model|><|content_thinking|><|end_message|>`
  over and over, so `content` is 100 % control-token text and `reasoning_content` is empty.  Any positive budget is
  clean, so the advice is a positive budget or a generous `max_tokens`, never 0.
* The DSpark head is not the carrier: both arms answer, and the only text difference seen is one near tie (` I`
  against ` Need`, 0.019 nats apart) in a 64-token run, i.e. the documented verify-width class, not a defect.

**Tool use is the model, verified rather than assumed.**  `POST /apply-template` renders the tool declaration in
the template's own `tool_declare` form with the right JSON, and the model still calls tools that were **never
declared** (`excel_list_sheets`, `excel_read_range` against a two-tool list).  The model card's limitation section
admits the agentic reliability, so nothing in the build is owed here.

**The vision half is verified too, once the projector is present.**  `mmproj-F16.gguf` (639 MB) was added to the
model directory after the first pass, and with `--mmproj` the screenshot step works: a 1.9 MB PNG sent as a base64
`image_url` part is described accurately (a winged armoured figure with a halo, golden wings and a long sword above
rocky terrain with castles), a follow-up detail question answers correctly (white/grey feathers with golden edges,
holding a sword), and the DSpark head runs alongside it (52.3 t/s, `draft_n` 144 / accepted 51).  Without the
projector the same request is an explicit HTTP 500 `image input is not supported - ... you may need to provide the
mmproj`, not an empty answer, so a client that swallows the error is the only way that arm looks empty.  The model
is image-text-to-text upstream, and the reporter's "inspect the chart screenshot" step is this path.

**No delivery change and no release.**  Nothing in `patches/` moves and `release.json` stays at r412; the issue
carries the verified working configuration (server command, `-md` + `--spec-type draft-dflash` for the DSpark head,
`-sm layer` for a split, a positive `--reasoning-budget` or a generous `max_tokens`) and is closed.

**Found on the way and closed: `TODO` #422 was a wrong command line, not a broken tool.**  `llama-batched-bench`
takes `-npp`/`-ntg`/`-npl` (its own README and usage); the row's repro passed `-p 512 -n 128`, which set the unused
prompt and predict lengths, so `n_pp`/`n_tg` stayed empty and the row loop never ran: header, zero rows, exit 0.
With the right flags the same 4B model prints rows here -- B=1/4/8 at `-npp 512 -ntg 128 -npl 1,4,8` read TG
99.43 / 360.14 / 540.80 t/s -- so the row and its section are removed and nothing is owed.  The silent no-op is
still worth knowing about: an empty `n_pp`/`n_tg` is not diagnosed by the tool itself.

**`TODO.md`'s `Current state` fork point was stale** (`919794500` against `release.json.base` `81a22ceb7`); the
literal is gone and the line points at `release.json` only, which is the file's own rule.

**Contract change: a docs-only change owes no gate.**  `scripts/validate-set.sh` was being run after an entry like
this one, which costs a fresh-tarball strict apply for a change that cannot reach `patches/` or a build.  The
contract now says so in both places it is stated: `AGENTS.md` -> *Verify* and its gate table, and `MANIFESTS.md` ->
*Where the gates run*.  The exemption is bounded by what the delivery SHIPS or a check READS (`patches/`, including
`patches/README.md` and `FILE-SET-RETIREMENTS.tsv`, plus `CONTRIBUTORS.md`, `release.json`,
`rdna-boosts-all.patch`, `scripts/`, `optional/`, `beta/`, `prompts/`, `utilities/`, `third_party/` and `.github/`),
and a mixed commit is judged by its most demanding file.  Tier 1 still runs on every push, so a wrong reading of the
boundary is caught by the set and not by review.

## 261202.019 (release `v18-81a22ceb7-r412`, publication) — what the tag published, the fork read back, and the images still owed by the worker

**The tag.**  `v18-81a22ceb7-r412` (annotated) on the delivery repo, pushed; both CI runs on it **green**
(`Validate delivery set`, `Release patch set`), and the GitHub Release carries the four assets
(`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`).

**The fork.**  `scripts/fork-refresh.sh --build --gates --push` re-cut `rdna-boosts` from `patches/` at the base,
asserted the applied tree == `release.json.tree` (`6621312e`) and the commit count (19), ran
`check-shlib-symbols.sh` + the coherence and prefill-logit gates (clean), and force-with-leased the **personal fork
only**.  `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads **`7a1ca31e1`**, which is the
value `release.json.tip` records.  One gotcha worth remembering: the *working* chain in `~/llama.cpp` after an
`--amend` has different commit ids from the applied ones (the amend's committer is mine, `apply-all.sh` pins the
series identity and stamps the committer date from the author date), so the tip it printed before the refresh
(`0674447bf`) is exactly the "working chain tip, never record it" trap in `AGENTS.md`'s Pushing policy — the tree
matched throughout, which is why every gate on the working chain is valid evidence for the release tree.

**The images are published and resolve, 6/6.**  The first `--verify-only` after the tag read **2 missing / 4
present** (both `*-v18-81a22ceb7-r412` tags `manifest unknown`, the moving tags still on r411's
`sha256:44801628b99a`) — the expected state immediately after a tag, and the reason `AGENTS.md` requires the
re-check rather than trusting a push's exit status (issue #364).  The off-host worker watcher
(`scripts/container-watch.sh` on `radiance`, a `*/10` cron) picked the tag up at 21:40, pushed at 21:43:50 and the
re-run reads **6/6 PRESENT**, every moving tag carrying `sha256:470c60df688c`.  So the release is complete: tag,
four assets, both CI runs, the fork tip, and the images.

**Archived.**  The submission's own record moved to
[`archive/work/recurrent-moved-out-rollback/`](archive/work/recurrent-moved-out-rollback/README.md) (a promoted
campaign does not become a `wip/` stub), with its `as submitted` sha256s and the delivery-side resolution on top.

## 261202.018 (release `v18-81a22ceb7-r412`) — PR #414: the recurrent moved-cell rollback bound is restored (a 4-slot server abort + `test-recurrent-state-depth` Phase C), i.e. r400's port of upstream #31669 dropped a rule the delivery's own `s_copy_extra` had made unnecessary

**What the PR is.**  Contributor PR #414 (@overdoingism) ships one `wip/` patch: `find_slot()` drops the rollback
bound of the cell it moves OUT of a ubatch's range in the snapshot form (`src_cell.rs_max = 0`, upstream
`d35dc4d9e` = #31669, in the delivery since **r400**'s `A079` port) and the patch keeps it, with
`LLAMA_RS_MOVED_OUT_ROLLBACK=0` restoring upstream's rule and an `RSMOVE` line under the existing
`LLAMA_RS_ROLLBACK_DEBUG=1` as the census.

**Assessment — accepted, and it is a real defect, not a preference.**  The delivery's `build_rs` relocates the extra
states' snapshot planes 1..`n_rs_seq` together with their final state (`s_copy_extra`, a delivery addition in block
`0012`), keyed `plane*size + src0` — exactly the rows a later rollback looks up — so upstream's rule only refused
legal rollbacks.  The r400 re-base took that rule as part of a **union** port (`LEDGER.md` row 2, D102) whose
replay engine ships *off*: the half it took is correct for the engine the delivery does not run.  This is
`AGENTS.md` rule 13's class, and the fourth instance of "a re-base changed behaviour, every gate stayed green or
was read as something else".  Verified independently on **r411/r412** (the PR measured r403):
`test-recurrent-state-depth` on `Qwen3.5-4B-Q8_0` — CPU **15/15 Phase C arms fail -> 0 failures (31/31)**, 1 GPU
Phase C **0/4 -> 4/4** with Phase A's 64-line set **byte-identical in both arms** (the documented `n_rs_seq >= 8`
numeric band), 3-GPU `-sm tensor` Phase C **0/4 -> 4/4** (79 -> 64) — the PR's own "not tested: several devices"
gap, closed here; and `LLAMA_RS_MOVED_OUT_ROLLBACK=0` reproduces the failure set exactly on every arm.
The user-facing half is a **server abort**: 4 slots, `--kv-unified`, 27B UD-Q4_K_XL + DFlash2,
`--spec-type ngram-mod,draft-dflash` (n-max 15 / n-min 1 / n-match 30, probabilistic), 16 prompts at 8 in flight ->
`common/common.cpp:2070: failed to remove sequence 2 with p0=527, p1=-1` at round 3 with the switch at 0 (**3 of 3
starts** on the reporter's pair), and **4 rounds / 64 requests, 0 errors, 0 aborts** at the default.

**What was corrected in our own record.**  `TODO` #415's r402 note read `ok_moved=0` as "the setup does not move a
cell" and sent the next session to instrument the move; the cell does move and `seq_rm()` then refuses it.  Row 415
is closed (its entry is this one) and the wrong diagnosis is corrected in `DIAGNOSTIC.md` §35 rather than left in
place — the same misreading is what kept the row open for twelve releases.

**The change.**  Folded into **block `0012`** (the layer that owns `src/llama-memory-recurrent.cpp`; no new block, no
re-cut of the layer structure): the moved-out cell keeps its bound, `LLAMA_RS_MOVED_OUT_ROLLBACK=0` restores
upstream's rule, `LLAMA_RS_ROLLBACK_DEBUG=1` logs `RSMOVE` per move that keeps a bound, and the replay form is
untouched (`!rs_replay` still gates both).  The relocated `s_copy_extra` is what makes the bound valid, so the
bound and the relocation are recorded as ONE contract (`INVARIANTS.md` r412).

**Verified before the cut** (gfx1201, ROCm 10.2, the release tree `6621312e`, fork tip `7a1ca31e1`).  1 GPU / 3-GPU `-sm tensor` / CPU arms
above, the **existing** A/B switch reproducing the pre-fix failure set on each, the census non-vacuous (30
`RSMOVE` on the CPU arm); the server protocol above re-run on the cut (2 rounds / 32 requests clean, **50
`RSMOVE`** in the `LLAMA_RS_ROLLBACK_DEBUG=1` round); `scripts/validate-set.sh` **green** (fresh-tarball strict
apply, both optional artifacts on the new tree, file-set reconciliation `envs 527 -> 528` = this one switch,
credit 60 rows / 0 debt, closure 0, portability + hygiene clean); `check-offline-tests.sh` (gate 49) **red on
`test-quant-type-selection` only** (`TODO` #414, untouched and pre-existing) with **both**
`test-recurrent-state-depth` and `-qwen4exp` **PASS** — the fixture arm closes the PR's "qwen4exp not run" gap,
and `test-llama-context`'s own `rollback`/`replay` state cases ride the same run; `llama-cli` coherence
`1c5d32ac537d` on 1 GPU `-sm layer` **and** 3-GPU `-sm tensor` (the long-standing anchor — a rollback needs a
speculator, so no `llama-cli` arm reaches the rule); `gate-prefill-logits.sh` **0.000000 / 100.000 %** (27B Q8_0,
40 x 512) with the kernel journal clean; `gate-spec-purity.sh` **PASS** in 10m25s (27B, 3 devices `-sm tensor`,
`plain == draft-mtp` on q8_0 and bf16 over all four axes + both width-probe prefixes) — the arm that says a
REJECTED draft still may not move the answer; `gate-optional-build.sh` (gate 47) PASS (cumulative tree
`b3f7ce78`, `all` target); `check-shlib-symbols.sh` **29/29**; the whole set's `all` build at the tip; and
`check-gpu-faults.sh` clean inside the KLD gate.  **Not run, with the reason:** the MTP four-axis *throughput*
protocol A (no kernel, no arithmetic and no drafting change — the four-axis *purity* point was run in
`gate-spec-purity.sh`, and a rollback that used to abort cannot have been in any acceptance count);
`gate-state-pipe.sh` / `gate-ckpt-reuse.sh` (this change touches neither `llama_io_*`/`state_stage` nor the
checkpoint store — gate 49 runs `test-llama-context`'s state cases); a 2-device arm (1 and 3 devices bracket the
split path); gfx1100/gfx1151 and Windows (host-side bookkeeping with no arithmetic and no new syscall: the
portability lint is green and the r195 campaign measured the same mechanism on 1 and 3 devices).

**Delivered with the cut.**  `patches/` re-cut at the new tip (blocks `0012`-`0300` re-exported, all 19 patches and
`rdna-boosts-all.patch`), both optional artifacts re-cut onto the new tree (`0100`, `0101`), `release.json` refreshed
(`tip` `7a1ca31e1`, `tree` `6621312e`), `DIAGNOSTIC.md` §35 (+ its `ENVIRONMENT.md` pointer), `INVARIANTS.md` r412,
`patches/README.md` block `0012`, `CONTRIBUTORS.md` (@overdoingism, PR #414, `co-author`), the `AGENTS.md` gate-table
row, the `MANIFESTS.md` block-12 row, and `TODO` #415 closed.

## 261202.017 (release `v18-81a22ceb7-r411`) -- PR #396: the two gemma4 decode fusions that survive review (the Q/K pair past a plain V norm, the FFN tail in one launch), +12.1 % tg128 on gfx1201; the third patch is dead code on this base and is dropped

`@briansp2020` sent three gemma4 decode patches, each argued bit-identical, with per-patch kernel counts and a three-round
gfx1100 table.  Two of them are real and are now block `0011`'s layer; the third is **nothing at all** on this base.  The
assessment is recorded in full in `benchmarks/2026-12-02-gemma4-decode-fusions.md`, the doctrine in `GREEDY-PURITY.md`
§116, the facts in `INVARIANTS.md` r410.

| patch | verdict |
|---|---|
| (1) MoE down fold reads a per-expert scale through the expert ids | **dropped.** Its shape (`MUL_MAT_ID → [RESHAPE] → REPEAT → GET_ROWS → MUL`) no longer exists: upstream `a38695013` moved gemma4's `ffn_down_exps_s` onto the **matmul operand** as a src scale, and the r409 fold already arms on all 30 layers (`MWR FOLD ffn_moe_down-N (weight scale: per-expert)`; the graph reads `MUL_MAT_ID → MUL`). Its skip path was also wrong -- it returned ONE node where `REPEAT` + `GET_ROWS` needs two, so `GET_ROWS` still launched over a buffer the skipped `REPEAT` never wrote |
| (2) Q/K norm+rope pair looks past a plain `RMS_NORM` | **shipped**, matcher **and** QK-rotation half. gemma4 normalizes V with a plain `RMS_NORM` between the Q chain and the K chain on **every** layer, so the pair armed on 0/30 and the V projection could not row-concat with Q |
| (3) three chained RMS norms (the FFN tail) in one launch | **shipped** (`rms_norm3_f32<1024>`, `GGML_CUDA_FUSE_NORM3`) |

**What the arms said.**  Census (`-lv 4`): the pair arms **30/30** layers, the norm chain fires on **30/30** in both graph
classes (30 `graph=single` decode + 29 `graph=multi` verify/prefill), and both read **0** on their kill switches.  With
`GGML_CUDA_QK_ROTATE=0` the matcher's own half is reached with `skip_plain=1` × 4 — the arm that proves the extension is
what the *matcher* does, not only what the rotation does (at the default the rotation has already moved the plain norm).
`rocprofv3`: 33,376 → 27,997 dispatches over a 6-token prompt + 64 decode tokens (the norm chain is exactly 3 launches
per layer per graph).  Text identical in default / both-off / each single switch, on MoE gemma4, dense gemma4 and a
non-gemma4 control, for `-sm layer` **and** `-sm tensor` (`529 f73f25b8ee90` / `539 694bfe1e326d`); `llama-perplexity`
identical to every printed digit (`PPL = 28611.8928` both arms); prefill-logit exact-fallback **0.000000 / 100.000 %** on
both splits.  Throughput: tg128 **63.31/63.62 → 71.54/70.92 (+12.1 %)** on 3× R9700, pp512 +3.7 %, per patch +7.3 % and
+8.3 %; **+5.3 %** tg128 on gfx1100 (26B-A4B-QAT U4_K_XL); **+5-6 %** under `draft-mtp`; neutral on gfx1151.

**Two amendments made on integration, both from review.**  (a) The QK rotation gained the reverse dependency check it
owes once it moves a norm: moving projections (and now the plain V norm) in front of the Q chain is safe only if no
Q-chain node reads one of the moved nodes — the existing code checked the other direction, and the new case is checked,
not assumed.  (b) Both matchers gained a **census** (`GGML_CUDA_QK_PAIR_CENSUS`, `GGML_CUDA_FUSE_NORM3_CENSUS`,
`DIAGNOSTIC.md` §39) and a gate (`scripts/gate-gemma4-decode-fusions.sh`, MANIFESTS gate 52): bit-identical fusions are
invisible to every text arm, so the census IS the claim.  The norm-chain fusion's **own** aliasing rule is documented as
a contract (`GREEDY-PURITY.md` §116 rule 3): its output takes the first norm's input's memory in every gemma4 graph, so
the delivery's general no-overlap checker would not make it unsafe — it would make it never fire.

**Credit** `Co-authored-by: bsp2020 <bsp2020@gmail.com>` on block `0011`'s message, a `CONTRIBUTORS.md` row, and the
block's `patches/README.md` note.

**Release ladder** (all at the tag's tree, `fd16617a8` / tree `e612b6d8a`; base `81a22ceb7` unchanged, so this is a
**re-cut, not a re-base** — no new upstream, no file-set reconciliation owed, and the 18 blocks keep their numbering):

| gate | result |
|---|---|
| `scripts/validate-set.sh` (strict apply on a fresh tarball, checksums, counts, Windows path/portability lints, conflict-marker scan, credit register, both optional artifacts + their cumulative order) | **PASS** 19/19 default, 2/2 optional, cumulative tree `1caac52e9` |
| `scripts/check-block-closure.py` | **0 violations — CLOSED** |
| `scripts/gate-gemma4-decode-fusions.sh` (new, gate 52) | **PASS** — 30/30 pair + 30/30 norm3 layers in both graph classes, 0/0 on the kill switches, `skip_plain=1` with the rotation off, text identical per split, KLD 0.000000 on `-sm layer` and `-sm tensor`, journal clean |
| the `all` build at the tip (`~/bin/build-llama-rocm`) | **PASS** |
| coherence, same-seed greedy text (no `-lv`) | identical to r409 on Gemma4 26B-A4B/12B, Qwen3.5-4B, Qwen3.6-35B-A3B, gpt-oss-20B; also `-fa 0`, `-ub 1`, `-sm tensor` 3-GPU |
| `scripts/gate-prefill-logits.sh` (canonical 27B Q8_0 point) | **PASS 0.000000 / 100.000 %** |
| `scripts/gate-prefill-logits.sh --record --ab "<both switches off>"` (gemma4 26B-A4B, `-sm layer` + `-sm tensor`) | **PASS 0.000000 / 100.000 %** both splits |
| MTP four axes, `-n 3000` (prose / code / reasoning / recall), gemma4 26B-A4B Q8_0 + the external NextN head passed as `-md mtp-gemma-4-26B-A4B-it.gguf` (gemma4 has no built-in head in this GGUF, so `-md` IS the protocol's drafter here — the methodology's "do not pass the old standalone `mtp-*.gguf`" is about the Qwen-style built-in heads) | `none` == `draft-mtp` **byte-identical text on all four axes** (`1a67799a95ad` / `c75f513075f2` / `2d65cbc63eda` / `0db640ec3b57`), and `draft-mtp` faster than plain on every axis (55.8→61.4, 56.7→71.2, 56.6→80.9, 56.4→81.2 t/s); the short-prompt fusions A/B reads 84.7/84.8 → **89.3/90.1** t/s |
| `scripts/gate-optional-build.sh` (gate 47) | **PASS** — both optional artifacts re-cut onto the new tree, cumulative `all` build green at `1caac52e9` |
| `scripts/gate-mixed-kv.sh` on the **`fa12`** config its README requires (the mixed pairs compiled; ~/llama-scratch/build-rocm-fa12) | **PASS 14/14**, journal clean — op arms 7745/7745 in all three settings, width purity + text on q8_0/{q8_0,q5_1,q5_0,q4_0}, both refusals |
| `llama-batched-bench -npl 1,4,8` | **not run: the tool emits no rows on this box/build** (header + zero rows, exit 0, every model — including a Qwen it cannot touch; pre-existing tooling behaviour, not this change), so the arm is filed as **`TODO` #422** rather than quoted.  Multi-sequence coverage is the gate's `-sm tensor` arm, where both matchers are censused in a SPLIT graph (30 pairs + 30 norm3 layers) |
| `scripts/check-gen-docs.sh` / `scripts/check-shlib-symbols.sh` (29 libraries) / `scripts/check-credit.sh` / `scripts/check-windows-*.sh` / `scripts/check-gpu-faults.sh` | **PASS** |
| `scripts/gate-rdna3-text-escapes.sh --arm default` | **PASS** (no escape on the HIP compile line; the two `test-backend-ops` arms green) |
| arch sweeps (gfx1100 fingon, gfx1151 halo) | text identical on/off in every arm; tg128 +5.3 % gfx1100, 0.2 % gfx1151 |
| **not run, with the reason** | `gate-host-pool.sh`, `gate-moe-promise.sh`, `gate-gather-mask.sh`, `gate-tq.sh`, `gate-hc-fusions.sh`, `gate-mxfp4-*`/MMB arms, `gate-fwd-even-split.sh`, `check-offline-tests.sh` and the per-block walker: no host-expert, promise, bitmap, TQ, HC or MMB code moved, no CLI option or runtime policy changed, and no block structure changed (block `0011` gained two matchers) — the gates that own the changed lines are the new 52 plus the prefill-logit and text arms above.  `check-rung-file-sets.py` is not owed: the base did not move, and no block lost a file |

**One finding, pre-existing and not ours: a MIXED K/V pair's `f16`-staging fallback faults at head 256 on gfx1201.**
`gate-mixed-kv.sh` run on the *default-quants* optional build (gate 47's `build-rocm-optional`) fails its op arm:
`test-backend-ops -o FLASH_ATTN_EXT` aborts with `HSA_STATUS_ERROR_MEMORY_FAULT` in
`dequantize_block<…, dequantize_q4_0>` on the case that logs `no FlashAttention tile instance compiled for the mixed
K/V pair q8_0-q4_0, staging both operands to f16 instead`.  That configuration is outside what the artifact supports
(its README says the three mixed pairs must be **compiled** — the `fa12` config — or the gate passes vacuously), and the
same abort reproduces on a build of the **r409 tag's** tree (`apply-all --include-optional-all` at
`v18-81a22ceb7-r409`), so it is neither this change nor this re-cut: it is a defect in the staging fallback for a pair
with no compiled instance.  Filed as **`TODO` #421**.  Recorded in the artifact's README so a default-quants gate run is never read as evidence;
the correct configuration PASSES 14/14 (row above).  Fixing the fallback is a campaign of its own and is **not** in this
release.

**Re-cut artefacts.**  `patches/0011-*.patch` (the two matchers, the rotation's plain-norm term + reverse check, both
censuses), `rdna-boosts-all.patch`, `release.json` (`.tip fd16617a8`, `.tree e612b6d8a`, both optional hashes and
`optional_tree 1caac52e9`), and the two optional patches re-cut onto the new tree (`0100`
`48dcae86c3ac…`/`839d7a3b1`, `0101` `1e1c5d5fade2…`/`01da8a327`, READMEs updated).

## 261202.016 (release `v18-81a22ceb7-r410`) -- issue #415: r401's filtered device table made the runtime ORDINAL and the table POSITION two different index spaces, so `ggml_cuda_get_device()` answered an index past `info.devices[]` and the model aborted at load; the accessor now translates, the ten other sites that handed a position to a runtime call are translated with it, and the arch gate gains the arm that DECODES at a nonzero ordinal

`@julianlam`'s follow-up to issue #413: r408 fixed the device *numbering* and the next image aborted while loading the
main model on his eGPU -- `ROCm error: invalid configuration argument` at `ggml-cuda.cu:154`, inside a
`mul_mat_vec_q` launch, "current device: 1".  His box numbers the iGPU (gfx1103, which no delivery library serves)
0 and the card 1, and he reported the two candidate fix directions with the reason only one of them is real.

### Two index spaces, and r401 is what pulled them apart

The HIP/CUDA **runtime** addresses devices by ORDINAL (`hipGetDevice`/`hipSetDevice`, `hipMemcpyPeerAsync`,
`hipGetDeviceProperties`, `hipDeviceGetAttribute`, `ncclCommInitAll`, ...).  Everything else in this backend indexes
the device **TABLE**: `ctx->device`, `ggml_cuda_info().devices[i]`, a buffer type's `device`, `dev_ids[]`, every
`int device` parameter -- 90 call sites of `ggml_cuda_get_device()` use it that way, mostly as
`devices[ggml_cuda_get_device()]`.  Before r401 the table WAS the identity map (`device_count ==
physical_device_count`), so answering one for the other was invisible.  r401's per-arch filter
(`INVARIANTS.md` r401) renumbers the served devices, so on a box whose served device is not ordinal 0 the library's
table has ONE entry and the ordinal names entry 1.

The abort follows from that alone: `devices[1]` on a one-entry table is zero-initialised memory, `warp_size == 0`
makes the block width `nwarps * warp_size == 0`, and HIP refuses a zero-width launch before any arithmetic runs.
Reproduced here byte for byte (same `ggml-cuda.cu:154`, same `ggml_cuda_kernel_launch` frame at `common.cuh:3241`)
with nothing but `HIP_VISIBLE_DEVICES=1,0` on this box -- the reproducer needs no mixed-arch build, only an
arch-filtered library (any build with `GGML_CUDA_DEVICE_ARCHES`, which `~/bin/build-llama-rocm` sets from
`GPU_TARGETS=gfx1201`) and a visibility order that puts an unserved device first:

```
Loading model... |-\|/-\|/home/stew675/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu:154: ROCm error
0.02.162.041 E ROCm error: invalid configuration argument
0.02.162.044 E   current device: 1, in function ggml_cuda_kernel_launch at .../ggml-cuda/common.cuh:3241
```

### The change: a block `0001`/`0002`/`0006`/`0008` amendment (no new block, no env var, no kernel)

`ggml_cuda_init()` now also builds `info.physical_to_device[]` -- for each runtime ORDINAL, the position of that
device in `devices[]` (`-1` when this library does not serve it; a virtual device that shares its physical GPU
resolves to the first of them, which is what the pre-r401 code did implicitly).  `ggml_cuda_get_device()` translates
through it and returns a TABLE POSITION; `ggml_cuda_get_physical_device()` stays the inverse and
`ggml_cuda_set_device()` stays the one call that translates on the way out.  An ordinal this library does not serve
answers table entry 0 plus a once-only warning, never an index past the table.

Ten other sites had the same confusion, each one a wrong-DEVICE bug rather than a crash, and each is translated in
the block that owns the line:

* **`0001`** -- the p2p enable loop (it iterated the ORDINALS `0..physical_device_count-1`, so a filtered library
  enabled peer access between whichever devices held the low ordinals), the copy-engine `cdev()` lambdas and peer
  enable, `ncclCommInitAll`, `cudaMemAdvise`, and `wddm_luid`.
* **`0002`** -- `allreduce-hip.cu`'s `hipGetDeviceProperties`, three `hipDeviceGetAttribute` wall-clock reads,
  `hipDeviceEnablePeerAccess` and `hipMemcpyPeerAsync`: its `p->devices[]` are table positions (they come from
  `ctx->device`), and only `ggml_cuda_set_device()` was translating.
* **`0006`** -- `mmb_cfg_for_device()`, which keys its cache by a table position but switched the runtime with the
  same number: an arch-filtered library resolved one device's row while another card was current, i.e. the r245
  cross-arch leak by a new route.
* **`0008`** -- `device_guard` (constructed with `t.device`/`g_device`/`dr_device`, i.e. table positions, and
  calling `cudaSetDevice` raw: on a filtered table it made the **other** GPU current while the arena, the fills and
  the gather were issued for the served one), `moe_cache_shared_pool_device`'s `cudaGetDeviceProperties`, the
  self-test's save/restore, and the "fills on the wrong device" warning's comparison.

One library serving the whole visible set maps every ordinal to itself, so a plain source build and every pre-r401
image are unchanged -- which is what the measurements below show rather than assume.  No env var, no option, no
kernel and no default moved, so `ENVIRONMENT.md`/`DIAGNOSTIC.md` are untouched.

### Answer neutrality, measured on the two libraries

Pre-fix and post-fix `libggml-hip.so` from the same build tree (`build-dl`), same argv, same seed, greedy, three
fresh processes each:

| arm | pre-fix library | post-fix library |
|---|---|---|
| 4B Q8_0, `HIP_VISIBLE_DEVICES=0`, 3 runs | `1c5d32ac537d` x3 | `1c5d32ac537d` x3 |
| 4B Q8_0, `HIP_VISIBLE_DEVICES=1,0` (offset ordinal) | **abort** (the reporter's three lines) | `1c5d32ac537d` x3 |
| gpt-oss-20B MXFP4, both orderings, 32 tokens-trimmed | -- | `26960b9e825d` x4 |
| gpt-oss-20B MXFP4 `-ncmoe 20` (host-expert tier), both orderings | -- | `26960b9e825d` (the same hash as the default arm: this prompt is not residency-sensitive) |

The prefill-logit point is a real pre/post A/B, not a self-test: the base was recorded from the **pre-fix** library
and the candidate is the **post-fix** one -- 27B Q8_0, base PPL 5.9325, **mean KLD 0.000000, same-top-p 100.000 %**,
kernel journal clean by both windows.  The `-ncmoe 20` arm's `-lv 4` census shows the engine really ran
(`tables=60, slots=1920, takeover=0 decline_all=0 get_ok=414`), so `device_guard`'s path was exercised rather than
merely compiled.

### The instrument: `gate-arch-variants.sh` arm 7, and its negative test

None of arms 1-6 could see this: they all run with the served device at runtime ordinal 0, where an ordinal and a
table position agree.  **Arm 7 `offset-table`** re-exposes the box with an UNSERVED device FIRST
(`HIP_VISIBLE_DEVICES=<unserved>,<served>`), so the local library serves one device at table position 0 whose
runtime ordinal is 1, and requires one enumerated device named `ROCm1`, a COMPLETED decode and the same text hash.
It reads the box's device list with the second-arch library placed (arm 6's fixture) because a library's own filter
hides the devices it does not serve, then places the local library alone.

* **PASS** on this tree: `1 device named ROCm1 served at table position 0 / runtime ordinal 1, decode completed,
  text 787406751c1b` (the gate's own arm hash).
* **Negative test** with the r409 library: `FAIL arm 7 offset-table: the decode FAILED (exit 134) ... ROCm error`
  and the log carries the reporter's three lines verbatim, while arms 1-4 and 6 still PASS on that library -- so the
  arm grades this defect and nothing else.
* Arms 1/2/3/4 PASS, arm 6 PASS on this box (`ROCm1,ROCm0`, unique and selectable), arm 2c SKIP (no census line, as
  its header documents) and arm 5 SKIP (the union needs two *supported* architectures in one box).

### Two things found on the way, and fixed

**`scripts/extract-generated.py` could hash a shutdown message instead of the text.**  llama-cli runs on the
internal `cli_server`, whose `terminate()` unblocks any still-open request with `srv send_error: ... the server is
shutting down` (block `0016`'s code, which exists so a SIGTERM cannot hang the exit inside HIP's teardown).  A
single-turn run that finishes within a millisecond of the CLI exiting can therefore get that line INSIDE the
generated text: measured on this box in ~4 of 8 runs, which changed a captured hash while the text was
byte-identical (`182 chars` against `100 chars`, the difference being the injected log line).  The extractor now
drops llama log lines (`^<n>.<n>.<n>.<n> <LEVEL> `) from the span; every arm above then reads one hash over eight
fresh starts.  The runtime side is deliberately untouched: the abort IS what unblocks the reader, and the message is
the only signal a genuinely interrupted request gets.

**Both optional READMEs' headline rows had drifted.**  Their "current cut" sha256 and trees still described the r400
re-cuts while the shipped files are the r409 cuts, so a reader comparing `release.json` with the README saw two
different artifacts.  Both now carry an r410 row (applies strictly, unchanged, new trees) with the r400 row demoted
to superseded.  Neither artifact's own diff changed: r410 touches no file they patch.

### Gate table (r410)

| gate | result |
|---|---|
| whole-set `all` build at the re-cut tree (`~/bin/build-llama-rocm`) | **green** (tree `69739369a`) |
| coherence, 4B Q8_0, canonical build, 2 orderings x 3 fresh starts | one text `1c5d32ac537d` in every arm after the extractor fix; MoE arm `26960b9e825d` x4 |
| `scripts/gate-arch-variants.sh` (arms 1, 2, 3, 4, 6, **7**) | **PASS** on all six; 2c/5 SKIP as documented; **arm 7 negative-tested** against the r409 library (FAIL with the reporter's abort, arms 1-4/6 unaffected) |
| `scripts/gate-prefill-logits.sh` (27B Q8_0, base = PRE-fix library, candidate = POST-fix) | **PASS 0.000000 / 100.000 %**, journal clean |
| `scripts/gate-host-pool.sh` (Flash-Next GSQ-RCO IQ3_XXS, 13 arms) | **PASS 58/58** -- the expert cache's guards, fills and placement queue on the file this release changes: text `de61b9b1bed7` in twelve arms, and `pinlate` (the one arm its own doctrine gates on the KLD, a ~1e-5 fp32 mixed-fault path) `171 chars 8c39335bbceb` as documented; journal clean |
| `scripts/gate-optional-build.sh` (gate 47) | **PASS** (2 artifacts, cumulative tree `62bb5c275`, `all` target, 763 s) -- owed because block `0001`'s change is in `ggml-cuda.cu`, which `0100` patches |
| `scripts/validate-set.sh` | **GREEN**: checksums/counts, fresh-tarball strict apply, tree `69739369a`, both optional artifacts alone (`ffbe86ea0` / `7735096e0`) and cumulative (`62bb5c275`), conflict-marker scan, Windows/portability (2120 files + inserted lines), credit (**24 handles, 58 rows, 0 debt**), system-header closure, tree hygiene, block closure **0 violations / CLOSED**, r409 -> r410 reconciliation **0 unexplained** (2156 files, 211 defines, 523 envs, 13 options) |
| `check-gen-docs.sh` / `check-shlib-symbols.sh` / `check-gpu-faults.sh` | generated docs match at `0dbb386de`; **24/24** libraries resolve; no GPU fault in either gate window |
| **not run, with the reason** | the MTP four-axis protocol and `llama-batched-bench -npl 1,4,8` (**no kernel, speculator, fusion or scheduler path changed**: host-side device indices only, proven answer-neutral by the KLD point and the identical text); `check-offline-tests.sh` (gate 49: no CLI option or runtime policy moved, and the three known-red tests are r409's `TODO` #414/#415); `gate-mixed-kv.sh` (the `0101` artifact's own diff is unchanged; its tree is built by gate 47 and verified by check 8); and every 3-device arm -- **this box has ONE R9700 plus the iGPU**, so a `-sm tensor` split across three cards cannot be run here |

### Published

| step | result |
|---|---|
| tag `v18-81a22ceb7-r410` | created on `6488b048` (the r410 commit), pushed |
| GitHub Release | four assets: `patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`; its `Validate delivery set` run green |
| fork `stew675/llama.cpp` `rdna-boosts` | `0dbb386def7875f29026826c880aee4f2c76ddf2` = `release.json.tip`, read back from the API; `scripts/fork-refresh.sh` re-cut it from `81a22ceb7` and reproduced both the tip and the tree, so the deterministic contract holds |
| container images | **still building** on the worker (started 18:35, `podman build --target full` with `RELEASE_TAG=v18-81a22ceb7-r410` / `RELEASE_TIP=0dbb386def...`); `scripts/build-containers.sh --verify-only` read `4/6 present, 2 missing` at 18:31, which is the expected state before the worker pushes.  Verify with `--verify-only` once it reports |

### Findings reported with this release

* `scripts/extract-generated.py` could hash a shutdown log line (above) -- fixed.
* Both optional READMEs' headline rows were two releases stale -- corrected.
* `MANIFESTS.md`'s "Current delivery" header still named r400 as the current release (r400 is the *re-base*) -- it now
  points at `release.json` and keeps r400 as the re-base.
* `scripts/gate-host-pool.sh`'s default `MODEL` path (`.../STEW675-IQ4_NL/...`) does not exist in this host's
  Flash-Next tree, and `scripts/gate-arch-variants.sh`'s default `--foreign-lib` (`build-gfx1100`) is not built on a
  fresh box: both were passed explicitly.  Neither default is wrong for the box they were written on; a portable
  default would have to probe.
* `INVARIANTS.md` r410, `patches/README.md` (blocks `0001`/`0002`/`0006`/`0008`), `MANIFESTS.md` gate 01 and
  `scripts/README.md` carry the table-position/ordinal contract, and gate 01's trigger list now names the three
  device accessors plus "a new `cuda*`/`hip*` call given a `device` argument".

`CONTRIBUTORS.md`: issue #415 is `@julianlam`'s report and its diagnosis (register-only -- no code of theirs ships).

## 261202.015 (no release) -- `INVARIANTS.md` reference audit + condense: 5 546 -> 1 706 lines, 130 -> 149 records, no measured number or hash lost, and the six-class verifier reads 0 (`TODO` #420 closed)

The facts file is the engineering-facts contract; it had drifted into 5 546 lines of essays with dead pointers.  The
pass is `archive/work/docs-reference-sweep/` (its `PLAN.md` is the triage/decision register, `README.md` §4 the
assertions, `verify-invariants.py` the check; `check-facts.py` is the number/hash guard).  Nothing in `patches/`,
`release.json` or a gate script moved.

**Counts.**  5 546 -> **1 706** lines (-69 %); 130 `## rNNN` headings -> **149 records** (no revision renumbered or
merged: 20 facts that were bullets under another record were promoted -- `r331`/`r332`/`r334`-`r337` under `r329`,
`r360`-`r367` under `r359`, `r376`-`r381` under `r359`/`r375`; the four `## r400` headings are one revision record
with four facts).  Every record now has one `Record:` line (was mixed) and at least one numbered fact.  The
verifier's six counts read **0** (GREEDY-PURITY/ENV/DIAG `§`, gate ids, `patches/README.md` blocks, `rNNN` pointer
phrases, missing paths, record shape).  `check-facts.py --whole` against the pre-pass file reads **0 missing
numeric/hash tokens**.

**Findings (the decisions this pass made).**
* The campaign's "96 records" was a miscount: the file had **130** headings (47 `-wip`, 121 distinct tags); the
  5 546-line count was right.  `PLAN.md` carries the re-measurement.
* `patches/README.md` block pointers (36) are retargeted to `archive/docs/patch-notes-history.md`'s r382 sections,
  or to the current layer where the text is prescriptive; "block 17" always names the thing (the two-arm server,
  the TQ `0009`, optional `0101`, today's `0017`).
* All **seven** gate ids the campaign listed as missing resolve once `MANIFESTS.md`'s numbered list, its
  per-block table and its `**Gate N**` paragraphs are all read (`1b`/`5`/`28`/`36`/`37`/`40`/`43`).  The one real
  defect found was elsewhere: **`gate 48` used for `check-offline-tests.sh`** (that is gate 49; `Gate 48` is the
  r371 shexp-down gate) -- corrected in the r374 record.  `gate 05`/`gate 10`/... are per-block table rows, not
  release-gate ids.
* Moved paths: `wip/host-pool-speed` -> `archive/work/host-pool-speed`; the retired `scripts/ui-dist-cache.sh` is
  named as `ui-dist-cache.sh` (the fact kept, the dead path removed).
* The pre-`r299` mentions and `r300` are provenance **labels** inside a record, so they stay; the one dead pointer
  ("the r289 review") is now "`WORKLOG.md` r289 review".  `r330` is absent and nothing points at it -- no fact was
  recoverable and none was invented.

The campaign moved to `archive/work/docs-reference-sweep/` on completion (the `wip/` no-stub rule); its row left
`wip/CAMPAIGNS.md` and its `TODO` #420 row/section left `TODO.md`, with the handle kept as the record reference.

## 261202.014 (no release) -- GREEDY-PURITY.md audited against itself: the index was missing 17 rows (two of them merged into one table line), the duplicate `§87` is split as `§87`/`§87b`, one index row still carried the r315 correction's REFUTED claim, and every block pointer is now resolved by the r383 LAYER numbering

A consistency pass over the rulebook, asked for as an audit: does every `§` it cites resolve, does every claim
agree with the entry it summarises, and does every block number still name the thing it means now that a block is a
LAYER.  Four defects, all documentation-only -- no patch, no block, no `release.json` change.

**The index had drifted from the body.**  `| **§83** |`, `§88`, `§95`, `§97` and `§105`-`§115` had full body
entries and **no row**; the `§87` row and the `§89` row had been written on **one line** (a missing newline: the
`§89` row only exists as `|| **§89** |` inside the `§87` row, so it rendered as one broken row and every
"every `§` has a row above" claim was false); and the tail rows ran `100, 102, 101, 104, 103`.  The index is now
119 rows in numeric order, and the *"How to read an entry"* paragraph's row-only set is corrected -- it claimed
`§§88-93` and `§§100-102` were row-only, but `§88`, `§90`-`§93`, `§102` and every entry from `§105` on are full
entries (the row-only set is `§§77-81`, `§§90-93`, `§§100`, `§§101`).

**One duplicate number, resolved by the document's own precedent.**  `§87` was used twice: r269's per-device MMQ
guard (`28e2a731`) and r270's residency fill-order entry (`28a78e16`), which also added an index row for the
*second* one.  The rulebook forbids renumbering (citations), and `§39b`/`§40b` exist for exactly this collision, so
the **later** entry takes the suffix: r269 stays `§87` (the number `benchmarks/2026-11-12-meta-split-tail-guard.md`
cites) and r270 becomes **`§87b`**.  No live document cites `§87` for the residency entry, so nothing else moved.

**One row contradicted its own entry.**  The `§96` row still stated that `K->ne[1]` is the layer's KV **cache
size** and that a family gate must read a run-constant attribute -- the claim r315 **refuted** in the entry itself
(it is the padded USED extent, and the gate is a work test that is impure at a crossing; `§97`).  The row now
states the corrected rule, and invariant 1 gains the measured exception (`§§96-99`) instead of reading as an
absolute its own rulebook violates.

**Block numbers, re-derived for the r383 LAYER structure.**  The header's *Numbering* note was written for the r288
era ("16 official blocks `0000`-`0015`", the mapping ending at the r288 re-org).  It is now the resolution rule for
all three schemes: **r383 onward** (18 layer blocks `0000`-`0017` + `0300`, optional `0100`/`0101`) for new text and
every prescriptive pointer; **r288..r382** (`00`-`16` + `0300`, the numbering nearly every dated entry uses) with a
coarse map to today's layers; and **before r288**.  It also names the **four referents of "block 17"** -- optional
`0101` (the mixed K/V pair), **the two-arm server** (r346-r351, WITHDRAWN at r352), the **TQ block** (r356-r382,
layer `0009` since r383) and today's `0017` (the CLI/args layer) -- because the r383 correction pass fixed that
trap in `INVARIANTS.md`, `scripts/`, `ENVIRONMENT.md`, `DIAGNOSTIC.md`, `MANIFESTS.md` and `BASELINE.md` but not
here.  Fixed at the pointer: `§90`'s "block 17" is **optional `0101`**; `§109`'s is the **TQ block, `0009`**;
`§105`/`§106`/`§107` are **the two-arm server**, and their records now point at `wip/prefill-decode-arms/` (the
withdrawn artifact) instead of a `patches/README.md` block 17 that is the CLI/args layer today.

| what | change |
|---|---|
| the index | 17 rows added (`§83`, `§87`, `§88`, `§95`, `§97`, `§105`-`§115`), the merged `§87`/`§89` line split, numeric order restored |
| the numbering note | rewritten: current r383 layers, the r288..r382 coarse map, pre-r288, the four "block 17" referents, and the record-pointer rule |
| `§87` | r270's entry -> **`§87b`** (heading + row); r269's keeps `§87` |
| `§96` row | the r315-refuted "cache size" claim replaced by the corrected used-extent/work-test rule |
| invariant 1 | the `§§96-99` measured exception added (pure between crossings, impure AT one, family pinned) |
| record pointers | every **pre-r383** `patches/README.md` block note retargeted to `archive/docs/patch-notes-history.md`'s r382-numbered sections -- `patches/README.md` carries the layer sections only since r383, so those pointers were dead |
| `§5b` | a dangling `§5b` reference replaced by the methodology doc's own subsection title |

`archive/docs/GREEDY-PURITY-FINDINGS.md`'s numbering note records the `§87`/`§87b` pair so the two files keep
resolving each other.  **Verified:** every `§N` cited in the file now resolves to a row or a heading (a script
walked all 119 rows and 98 headings: no dangling reference, no heading without a row, index in numeric order), the
`*Narrative:*` pointers and the archive's Part 2 sections still pair 28-for-28, and no current document cites
`§87` for the residency entry (the r270 day's own archived record in `archive/worklog/WORKLOG-20261112.md` cites it
as it stood then, and that is left alone -- a dated record keeps what was correct when it was written; the rulebook's
note names both halves).  **Six `INVARIANTS.md` `rNNN` pointers were DEAD and are REMOVED.**  `r218` (§54), `r221` (§82), `r268` (§86), `r269`
(§87), `r270` (§87b) and `r282` (§88) all predate `INVARIANTS.md`'s oldest record (the file now starts at `r299`).
Each was searched for by CONTENT first (`has_mask`, `slot_dirty`, `K > 16`, the guard-bytes rule, the fill-set/order
rule, the unconsumed-input rule): none of those facts is in the facts file, so there is no home to retarget to and the
pointer goes -- the entry itself plus its `WORKLOG.md`, `benchmarks/` and archive record still carry the finding.  The
other 23 `INVARIANTS.md` `rNNN` pointers in the file all resolve, `r336` included (it is described inside the `r338`
record, so it is findable).

**The same sweep over `INVARIANTS.md` itself is `TODO` #420**, not done here: 5546 lines, 96 records, oldest
`r299` -- and 36 `patches/README.md` block pointers (4 of them "block 17"), 7 gate ids that do not appear as
`gate N` in `MANIFESTS.md`, 42 `rNNN` mentions with no record of their own (35 pre-`r299`, `r300`/`r330` absent,
`r331`/`r332`/`r334`-`r337` folded into the `r329` record as bullets), and two moved paths.  The campaign is
[`archive/work/docs-reference-sweep/`](archive/work/docs-reference-sweep/README.md): its `README.md` carries that inventory, the
decision rule (find the fact's current home, else remove the pointer), the one class that must NOT be swept (an
intra-record revision mention that carries the record's own provenance is a label, not a pointer), the verifier's
six assertions, and a paste-ready kickoff prompt -- the second half of its brief is the CONDENSE, because the facts
file is meant to be sharp point form and most of its records are essays.

## 261202.013 (no release) -- issue #364 follow-up: the release note still advertised the retired `server-rocm-*` / `light-rocm-*` tags, so a consumer's 404 read as a broken publish; the note now names the ONE image and the manual fallback publishes only it

`@tazmaniax` reported on issue #364 that `server-rocm-10.2` and the release-specific tags for r400..r407 read 404
while r383 resolved.  Both halves are true, and the publish pipeline is not at fault: the images have been there
all along, under the ONE-image naming `73864ff1` (r401) introduced and `CONTAINERS.md` documents.

**What the registry holds.**  Asked directly, all 222 tags paginated and the manifests and config blobs fetched
rather than just `tags/list`: r401..r408 are published as `full-rocm-10.2-v18-81a22ceb7-rNNN` and
`rocm-10.2-v18-81a22ceb7-rNNN`, beside the fork-point `full-rocm-10.2-81a22ceb7` and the moving `full-rocm-10.2`,
`rocm-10.2` and `latest`.  Those all share digest `sha256:5e63bcf4a22f`, the value `261202.011` recorded for r408,
and the r408 image's labels read `org.opencontainers.image.version = v18-81a22ceb7-r408`, `revision = 77cbfbd1...`
(= `.tip`) and `fork-point = 81a22ceb7` (= `.base`).  r383 is the last release that carried `server-rocm-*`; r400
has no images at all (`261201.010`: four worker attempts died at the link, superseded by r401).

**The defect was in what a consumer is TOLD.**  `73864ff1` collapsed three targets into `full` (every binary,
`llama-server` entrypoint, Python tooling) and stopped publishing `server`/`light`, but two delivery files kept
naming them, and both are what a reader follows: `.github/workflows/release.yml`'s note template, so every tag
from r400 on listed `server-rocm-<version>` and `light-rocm-<version>`; and `.github/workflows/docker-ghcr.yml`'s
tag set, so the manual fallback would have pushed the same dead names.  A 404 against a documented tag is
indistinguishable from a broken publish, which is the failure #364's verify step exists to end.

| file | change |
|---|---|
| `.github/workflows/release.yml` | the container section names the ONE image (`full-rocm-<version>`, the `rocm-<version>` alias, `latest`, the immutable variants), says `server-rocm-*`/`light-rocm-*` are not pushed, and points at `--verify-only` |
| `.github/workflows/docker-ghcr.yml` | one build target (`full`), which owns `rocm-<line>` and `latest`; the `light`/`server` steps and their tag outputs removed; the dispatch default is `10.2` |
| `CONTAINERS.md` | the fallback's one-image tag set recorded beside the `--verify-only` note |
| releases r401..r408 | container section rewritten in place (`gh release edit`; assets and tags untouched) |
| release r400 | same, and it now says plainly that no image was ever published for it |

No patch, no block and no `release.json` change: this is `.github/` plus one doc line, so the `validate-set.sh`
result is unchanged.  **Verified:** both workflows parse; the note template was executed with stubbed inputs and a
stub `gh` and its `--notes` body read back; no `steps.tags.outputs.light`/`.server` reference survives; every tag
the rewritten notes quote was read from the registry first.  The real verification is the next tag's `Release
patch set` run (the note it renders) and a `workflow_dispatch` of the fallback, which is manual and is not
exercised here.

## 261202.012 (release `v18-81a22ceb7-r409`) -- PR #395 folded into block `0006`: MXFP4 takes the FP4 register-table dequant NVFP4 got at r382 (bit-identical; default-on where MXFP4 takes MMB, inert on RDNA4)

Contributor PR #395 (`@briansp2020`), the MXFP4 follow-up to #379's NVFP4 work.  `mmb_dq_row_mxfp4_perm` reads the
E2M1 values from the register table (`mmb_fp4_lut4`) and packs with `mmb_pack2_exact`; `GGML_CUDA_MMB_FP4_PERM=0`
selects the old `mmb_dq_row_mxfp4` (**WTYPE 20**, the old code and not a new weight format) at all seven MXFP4
dispatch sites -- the same kill switch that selects WTYPE 19 for NVFP4, so one switch and two types.

**Exact, and checked rather than trusted.**  The r382 entry in `INVARIANTS.md` named "an E8M0 x E2M1 pair packed this
way" as a type that "must keep the rounding pack"; it is not one, because an E8M0 scale is a pure power of two and
contributes no significand.  Re-derived on the release tree, on gfx1201/gfx1100/gfx1151 (harness and logs in
`archive/work/mmb-mxfp4/`): the LUT equals `kvalues_mxfp4` on all 16^4 nibble combinations; `mmb_pack2_exact` equals
`mmb_pack2` on all **256 E8M0 codes x 256 value pairs** -- which covers the fp32-subnormal products at `e = 0/1` and
the `inf`/NaN edges at `e = 255`; a whole 34-byte row over 1M random+edge rows agrees; the prefill-logit gate on the
two arms reads mean KLD **0.000000 / 100.000 %**; the same-seed text is identical (3 repeats per side on gfx1151 and
gfx1100, 2 on gfx1201) and no GPU fault was logged.  `INVARIANTS.md` r382 is corrected in place and r409 added.

**Reach is the weight-type mask, so the win is where MXFP4 already ships and RDNA4 stays inert.**  MXFP4 is in the
non-RDNA4 set, so this is default-on on the two validated RDNA3 arches and invisible on the primary one: gfx1151
pp512 2498..2611 -> **3135..3161** and pp2048 2527..2573 -> **3109..3141** (+20..26 % / +22..23 %), gfx1100 pp2048
7242..7244 -> 7458..7483 (+3.0..3.3 %), and on gfx1201 the default arm launches **0** MXFP4 MMB kernels with text and
rates unchanged.  Forced there, the same change is +16 % dense and +13 % routed (gpt-oss-20B MXFP4_MoE), so the
mechanism is real on RDNA4 too -- but **the mask is not moved**: the dense tile still loses to the delivery's MMQ on
RDNA4 (the contributor's own 27B row), so adding `mxfp4` to RDNA4's set remains a per-type mask decision nobody made.

**Cut as an amendment to the block that owns each line** (no new block, no renumbering; the re-cut chain's tree was
verified equal to `r408 tip + the PR's patch`): `0006` carries the function and the five launch sites it owns,
`0012` the `tile_gemm`/`tile_gemm_glu` dispatch, the three `wrow_bytes` chains and the dequant calls it introduces,
`0016` the switch's comment line.  Blocks `0007`-`0300` replayed; the patches and both optional artifacts were re-cut
against the new default tree, and `release.json` now reads `v18-81a22ceb7-r409` (tip `8d7b46f44`, tree `974b0ceca`).
Docs: `patches/README.md` block `0006`, `DIAGNOSTIC.md` 10.3 (the switch now names both FP4 types), `CONTRIBUTORS.md`,
`INVARIANTS.md` r382/r409, `MANIFESTS.md` gate row 06, `archive/work/mmb-mxfp4/` (harness, logs, the contributor's
tree as it arrived).

**Gates** (all on the release tree, gfx1201): `validate-set.sh` green (19/19 strict git am on a fresh tarball, the
applied tree `974b0ceca`, both optional artifacts alone and cumulatively, the Windows portability and system-header
scans, the credit check, `check-rung-file-sets.py` 0 unresolved against r408, block closure CLOSED); the whole-set
`all` build at the tip; coherence `1c5d32ac537d` on the recorded 4B anchor (both builds, two repeats each);
`gate-prefill-logits.sh` at the canonical point **0.000000 / 100.000 %** and at the MXFP4 MMB point
**0.000000 / 100.000 %**; the MTP four-axis protocol (`-n 3000`, 2-device layer split, 27B Q8_0) with the **same char
count and the same draft acceptance on every axis** (0.82211 / 0.87616 / 0.99200 / 0.54142) plus the plain-vs-draft
purity arm; the host-expert text oracle (Flash-Next IQ4_NL, pins `MOE_EXPERT_HEATMAP=load` +
`ROCBLAS_USE_HIPBLASLT=0`) **3/3 runs read 332 chars `063c3fbaa0ed`**, the anchor recorded on this prompt; `gate-optional-build.sh` PASS (2 artifacts, tree `eefd3cecb`, `all` target); `check-gen-docs.sh`
ok; `check-shlib-symbols.sh` 29/29 libraries; `check-gpu-faults.sh --since` this session's window clean (the journal
still holds Nov 29/30 faults from earlier sessions, which is why the window matters).

Two notes for the record.  **The MTP axis text hashes differ between the two builds even though the builds are
bit-identical** -- that arm runs `-lv 4`, and the extracted hash then includes the interleaved per-slot statistics
and `draft acceptance` lines, so at `-lv 4` the oracle is the char count + the acceptance numbers (identical here),
while the byte-identical-text claim comes from the clean (no `-lv`) arms.  And the host-expert **KLD** point has no
recorded base on this box for the current `--extra`/pin tag set (a base file's name carries its point, so the point
moved when `--load-mode`/`--lazy-mode` were added to it); it was not recorded here because the shape is
**provably unreachable** by this change -- the Flash-Next IQ4_NL GGUF carries no `mxfp4` tensor at all (its weights
are q8_0/iq4_xs/iq4_nl/q5_0/bf16/f32) -- so the text arm is the owed evidence, and the canonical + MXFP4 KLD points
above are the numerics verdict.

**The PR's own tree is record-only.**  The branch arrived as `wip/mmb-mxfp4-r379/` and lives at
`archive/work/mmb-mxfp4/contributor/` now, beside this campaign's assessment harness and logs, so `wip/` carries no
promoted campaign and no stub.  Credit is `register` in `CONTRIBUTORS.md` (a layer block's lines are several people's
work at once, so no trailer is claimed); the submitted patch is kept verbatim as the reproduction.

## 261202.011 (release `v18-81a22ceb7-r408`) -- published: tag, four assets, three CI runs green, the fork tip read back, and the container images 6/6 after one FORCE_TAG re-run

**The release.** `v18-81a22ceb7-r408` on commit `8c147ec1`, tree `d41daf941`, fork tip
`77cbfbd1ed80333f8301ad4d118480059e85964b` (the canonical re-cut `scripts/fork-refresh.sh` produced the recorded
tip, so the reproducibility contract holds).  Every default patch filename is unchanged, `n_blocks` is still 18 and
`n_default` 19 with `0300` temporary, and the two optional artifacts were re-derived against the new default tree
(`0100` -> `88aa4036b`, `0101` -> `17487c138`, cumulative `b373f184b`).  `release.json` carries the new sha256 for
all 22 artifacts.

| what | result |
|---|---|
| tag `v18-81a22ceb7-r408` | created on `8c147ec1`, pushed |
| GitHub release assets | **4/4**: `patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS` (published 18:30:33Z) |
| `Validate delivery set` (main) | **success** 2m03s |
| `Validate delivery set` (tag) | **success** 2m53s |
| `Validate delivery set` (the `261202.011` record commit, main) | the record commit changes only docs, and `concurrency: cancel-in-progress` supersedes a queued push, so the run that covers it is the branch head's (`ff05c48e`), not its own; the validated tree is the release commit's (`8c147ec1`, green above) |
| `Release patch set` (tag) | **success** 1m35s |
| fork `rdna-boosts` | `gh api .../branches/rdna-boosts --jq .commit.sha` reads `77cbfbd1ed80333f8301ad4d118480059e85964b` = `.tip` |
| container images (`--verify-only`) | **6/6 PRESENT**, digest `sha256:5e63bcf4a22f` on `full-rocm-10.2`, `full-rocm-10.2-81a22ceb7`, `full-rocm-10.2-v18-81a22ceb7-r408`, `rocm-10.2`, `rocm-10.2-v18-81a22ceb7-r408` and `latest` -- every moving tag carries this release |

**The image build took one re-run, and the "stall" was a slow download, not a wedge.**  The worker picked the tag up
at 12:40 and sat in the python-tooling `RUN` (`pip install -r requirements.txt`, the 190.3 MB
`torch-2.11.0+cpu` wheel from `download.pytorch.org`) for 24 minutes with no new log line; `ss -tnp` on the host
showed no socket for that PID, so it read as wedged, and the build was killed at 13:04 and re-run with `FORCE_TAG`
(pushed 13:18).  It was not wedged: the build container has its OWN network namespace, so host `ss` cannot see its
sockets -- `/proc/<pip pid>/net/dev` read ~10 MB per 15 s (~0.7 MB/s) while it looked idle, i.e. progressing the
whole time.  The diagnostic is now in `CONTAINERS.md`: judge a suspect build by the build process's own netns rx
counter and its log mtime, never by host `ss`, and prefer waiting over killing (the re-run cost ~14 min and a fresh
190 MB download).

## 261202.010 (release `v18-81a22ceb7-r408`) -- issue #413: r401's per-arch libraries each numbered their devices from their own filtered table, so `--list-devices` read `ROCm0` twice and the second GPU had no name to select; the name now carries the device's PHYSICAL id, and the arch gate gains the arm that places two libraries which both serve a device

`@julianlam` reported that `--list-devices` on r400+ prints `ROCm0` for both of his GPUs (a 760M iGPU, gfx1103, and
an R9700, gfx1201), where r383 printed `ROCm0` and `ROCm1`, and asked the question that makes it a bug rather than a
cosmetic one: are the other devices still reachable?  They were not, by name.

### The cause is r401's device-table filter, not the loader

`ggml_cuda_init()` filters the device table to the architectures a per-arch variant library serves (`INVARIANTS.md`
r401), so a device's index `i` became a position in THAT library's table and `dev_ctx->name = GGML_CUDA_NAME +
std::to_string(i)` (upstream's line, unchanged since c83ad6d01) restarts at zero in every library.  Two libraries
in one process therefore both publish `ROCm0`, and `ggml_backend_dev_by_name()` returns the FIRST match:
`-dev ROCm0` resolved to the first-loaded library's GPU whatever the user meant, and on a box with one device per
architecture the other card had no name at all -- the reporter's shape fails with
`error while handling argument "-dev": invalid device: ROCm1` and exit 1.  `-sm tensor`/`layer` without `-dev` still
used every device (they index `ggml_backend_dev_get()`), which is why a 3-device arm here looked healthy.  A second,
quieter consumer is the model loader's `ctx_key_comparator`, which separates two buffer types that share a name by
comparing their DEVICES' names -- two devices with one name share a loader context, and that file's own comment says
what it costs.

### The change (a block `0001` amendment: one expression, no new block, no env var)

`dev_ctx->name` now uses `info.devices[i].physical_device`, the HIP ordinal within the visible set -- the numbering
`HIP_VISIBLE_DEVICES` and `rocm-smi` use.  It equals `i` whenever one library serves the whole table, so a plain
source build's names do not move (verified on the canonical single-library build: still `ROCm0`/`ROCm1`/`ROCm2`),
and a `GGML_CUDA_DEVICES` virtual device keeps the position-based name because it shares its physical GPU with its
siblings.  There is no behaviour change beyond the names, and no kernel is touched (`INVARIANTS.md` r408).

### Reproduction, obtained (the reporter's shape, built here)

The delivery image carries no library for this box's iGPU arch (gfx1036 is not in `ROCM_DOCKER_ARCH`), which is why
no release ever showed the defect here, so the reproducer is a `GGML_BACKEND_DL=ON` build with a second variant
library built for the iGPU: `libggml-hip-gfx1201.so` (the cards) beside `libggml-hip-gfx1036.so`, both from this
tree.  Pre-fix `--list-devices` reads exactly the reporter's shape:

```
  ROCm0: AMD Radeon Graphics (gfx1036) (46819 MiB, 46815 MiB free)
  ROCm0: AMD Radeon AI PRO R9700 (gfx1201) (32624 MiB, 32552 MiB free)
  ROCm1: ... R9700 ...
  ROCm2: ... R9700 ...
```

and post-fix the iGPU keeps its HIP ordinal here (device 3) while the cards keep 0-2 -- on the reporter's box the
iGPU is HIP 0, so he reads `ROCm0` (iGPU) and `ROCm1` (R9700), i.e. the r383 behaviour, with both selectable.

### The instrument: `scripts/gate-arch-variants.sh` arm 6 (new), and a vacuous arm fixed

None of the existing arms could see this: they place the local library plus a FOREIGN arch's library, and the
foreign one serves nothing here (that is arm 3's non-vacuity check).  **Arm 6** places two libraries that BOTH serve
a device -- the local arch's plus a second VISIBLE architecture's (`--second-lib`/`--second-arch`, or a
`libggml-hip-gfx*.so` sitting in the build's `bin/`) -- and requires every listed device name to be unique and each
one to be accepted by `-dev <name> --list-devices`.  Its failure message names the duplicates.  Negative test: the
pre-fix libraries fail it with `duplicate device name(s) 'ROCm0'`; the fixed pair passes with
`ROCm3,ROCm0,ROCm1,ROCm2`.  A SKIP (no library in the build serves a second visible arch) is never a PASS, like the
union arm.

While writing it, **arm 5 was found to be vacuous since r401**: it read the device count under
`HIP_VISIBLE_DEVICES=` (an EMPTY value), which ROCr reads as *no devices* -- `HIP_VISIBLE_DEVICES= llama-cli
--list-devices` reports `ROCm error: no ROCm-capable device is detected` -- so it counted 0 devices on every box and
SKIPped itself unconditionally.  It now uses `env -u HIP_VISIBLE_DEVICES` and reads 3 here (still a SKIP, for its
own reason: it cannot establish the architectures).

Two small things fixed on the way: `scripts/README.md` had no row for this gate at all (it is gate 01 in
`MANIFESTS.md`), and `.github/workflows/release.yml`'s release-note template still advertised **ROCm 7.14.1 / 10.2**
as two published image lines, which r402 retired to 10.2 only.

### Gate table (r408)

| gate | result |
|---|---|
| `scripts/gate-arch-variants.sh --build build-dl413 --second-lib <gfx1036 lib>` | **PASS** arms 1 (match-only), 2 (mixed libraries), 3 (**foreign-only non-vacuity: 0 devices**), 4 (plain-name fallback) and **6** (`4 device(s) over 2 arch libraries (gfx1201 + gfx1036), every name unique and selectable: ROCm3,ROCm0,ROCm1,ROCm2`); arm 2c SKIP (no census line at `-lv 4`, as its header documents); arm 5 SKIP (union needs a mixed-arch box, never PASSed unproven).  **Negative test: the pre-fix libraries FAIL arm 6** (`duplicate device name(s) 'ROCm0'`) with arms 1-4 still PASS, i.e. the arm grades the naming and nothing else |
| whole-set `all` build at the re-cut chain (tree `d41daf941`) | **green** (`scripts/fork-refresh.sh --build --gates`) |
| coherence, 4B Q8_0 `-sm tensor` 1 GPU and 3 GPU | `6e7ad68862c7` on both, **byte-identical pre-fix vs post-fix** (the DL pair, same binary) and equal to the canonical build's 1-GPU hash |
| `scripts/gate-prefill-logits.sh` (canonical 27B Q8_0 point) | **PASS 0.000000 / 100.000 %**, journal clean |
| `scripts/validate-set.sh` | **GREEN**: fresh-tarball strict apply, tree `d41daf941`, 19 default + 2 optional patches and their sha256, both optional artifacts alone (`88aa4036b` / `17487c138`) and cumulative (`b373f184b`), conflict-marker scan, Windows/portability (2120 files + inserted lines), credit (**24 handles, 56 rows, 0 debt**), system-header closure, tree hygiene, block closure **0 violations / CLOSED**, r407 -> r408 reconciliation **0 unexplained** (2156 files, 211 defines, 523 envs, 13 options) |
| `scripts/gate-optional-build.sh` (gate 47) | **PASS** (2 artifacts, cumulative tree `b373f184b`, `all` target, 8 s) -- owed because block `0001`'s amendment is in `ggml-cuda.cu`, which `0100` patches |
| `check-shlib-symbols.sh` / `check-gen-docs.sh` / `check-credit.sh` | **29/29** libraries resolve; generated docs match at `77cbfbd1e`; credit green (0 debt) |
| **not run, with the reason** | the MTP four-axis protocol, `llama-batched-bench -npl 1,4,8`, and the kernel/fusion/FA/GDN block gates: **no kernel, fusion, scheduler path, CLI option or runtime policy changed** -- a host-side device-name string, proven answer-neutral by the KLD point and the byte-identical text |

## 261202.009 (release `v18-81a22ceb7-r407`) -- published: tag, four assets, both CI runs green, the fork tip read back and the container images 6/6 on the first worker attempt; issue #398 answered and closed

**The release.** `v18-81a22ceb7-r407` on commit `69f6d271`, tree `82828b42c`, fork tip `3c19c1b7a` (the canonical
re-cut `scripts/fork-refresh.sh` produced the recorded tip, so the reproducibility contract holds).  Every default
patch filename is unchanged, `n_blocks` is still 18 and `n_default` 19 with `0300` temporary, and the two optional
artifacts were re-derived against the new default tree (`0100` -> `c0fc8c4a0`, `0101` -> `1500bb0f8`, cumulative
`3652b1f93`).  `release.json` carries the new sha256 for all 22 artifacts.

**Published.**

| what | result |
|---|---|
| tag `v18-81a22ceb7-r407` -> `69f6d271` (annotated, the release commit; this record commit is separate, as every release does it) | pushed |
| `Release patch set` (`.github/workflows/release.yml`, run `46929918304`) | **success**, 4 assets: `patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS` |
| `Validate delivery set` on the tag (run `46929918532`) and on `main` (run `46929911129`) | **success** |
| personal fork `rdna-boosts` | force-with-lease pushed `79f62679b -> 3c19c1b7a`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts` reads **3c19c1b7a230db4a5b1684c3f900b10999120655** = `release.json.tip` |
| container images (`container-watch.sh` on `radiance`) | picked the tag up at 11:00, **pushed 11:07** (attempt 1/3), `scripts/build-containers.sh --verify-only` reads **6/6 PRESENT, every moving tag on this release** (`sha256:8036fa210bcc`), ROCm 10.2 only |

**The issue.** Issue #398 is answered (the fix, the mechanism, the gate, the two questions @DanoPTT asked, and the
one thing a future re-test should send) and **closed as completed**.  Nothing was filed as a follow-up `TODO`: the
one open thread from the campaign is their own `NAN_TRACE` tracer, which is their instrument and their offer, and a
per-node NaN counter is a campaign of its own rather than a debt this release created.

## 261202.008 (release `v18-81a22ceb7-r407`) -- issue #398: the MoE gather's used-expert bitmap is LOST across one kernel boundary on gfx1201 + Windows, and the gather silently skips ROUTED experts (NaN prefill); the memory type is the fix, it costs nothing here, and the gate pins it

`@DanoPTT` closed a two-week campaign (issues #388, #398) on a NaN prefill: Flash-Next GSQ-RCO IQ3_XXS, gfx1201 on
Windows, `-ncmoe 47 --host-experts pool` (mirror), a 90k-token prompt, `-b/-ub 8192`, about **one fresh start in
four** produces `/` for ever with null logprobs, i.e. the logits are non-finite from the first generated token, so
the NaN is already in the prefill.  Their instrumentation (a per-node NaN tracer, then a per-expert hash of the
`MUL_MAT_ID` inputs) put it on `ffn_moe_down-*`: the routing `ids` and the swiglu activation are bit-identical to a
good start, the placement (buffer, offset, size) is identical, and the **weights** are wrong for a scattered,
near-deterministic set of the USED experts.  That is the used-expert bitmap: `moe_cache_gather_mask_kernel` builds
it with `atomicOr` and `moe_cache_gather_kernel` reads one word per block, returning without copying when the bit
is clear -- so a bitmap that reads back ZERO skips every routed expert's chunk and the layer consumes stale bytes.

### The narrowing that made it actionable (the reporter's, not ours)

Host-issued writes were watched and ruled out (±4 KB around the buffer over every `memset`/`init`/`set`/async-input
copy: 0 hits), the stream order is correct (device clock stamps), the async-input batch kernel's ~1.3 KB argument
struct checksums correctly in-kernel (0 mismatching blocks over 915 batches x 16 runs), a private per-gather buffer
still fails (6/8), and `hipDeviceMallocUncached` still fails (1/4) while the **same 64 B allocated fine-grained**
passes 14/14.  Everything that serialises the compute stream against the async-input uploads also cures it
(`AMD_SERIALIZE_COPY/KERNEL`, `GGML_CUDA_ASYNC_INPUT[_BATCH]=0`), which is why those are workarounds: they cost 6 %+
on every shape to fix one.  So: a cache-coherence failure inside the runtime, decided by the allocation type.

### The change (a block `0012` amendment, no new block, no renumbering)

`gather_mask_get` now allocates the bitmap through a small `gather_mask_malloc()` helper: on HIP it asks for
`hipExtMallocWithFlags(..., hipDeviceMallocFinegrained)` (the type the all-reduce's p2p wire already uses), falls
back to `cudaMalloc` with a `WARN` when the driver refuses it, and logs which type it got (`used-expert bitmap N
word(s) in <type> memory (issue #398)`, INFO).  `MOE_GATHER_MASK_FINE=0` restores the plain allocation (the A/B).
CUDA is unchanged -- the bug is HIP-side and the flag is a HIP concept.  The credit is `@DanoPTT`'s: the
mechanism, the discriminator and the patch shape are their work; `CONTRIBUTORS.md` carries the row and the block
`0012` note names the issue.

### It is NOT a Windows-only branch, because it costs nothing here (measured)

* `hipExtMallocWithFlags(..., hipDeviceMallocFinegrained)` returns **VRAM** on gfx1201 + Linux + ROCm 10.2:
  `hipPointerGetAttributes` reads `type == hipMemoryTypeDevice` and `allocationFlags == 0x1`, i.e. the same
  placement as `cudaMalloc` (a standalone probe, `/home/stew675/probe-398/`).  So there is no host-mapped PCIe
  path to pay for.
* The bitmap's REAL access pattern (512 experts x `n_split` blocks reading ONE word, plus the 80-block build) was
  timed in both types on this card: **4.3 / 12.7 us** fine-grained against **6.6 / 24.4 us** coarse at
  `n_split` 4 / 32, on a launch whose floor is **920 / 6985 us** -- below the noise of the kernel it sits in.
* End to end on the reporter's shape (1 x R9700, one fresh `llama-server` visit per arm, `-ncmoe 47 --host-experts
  pool` mirror, 89 182 tokens, `-ub 8192`, `-np 2 --kv-unified`): `ref` (fine) `2418.0` / `2282.7` t/s pp and
  `coarse` `2302.6`, with the L1 text and the 24-token continuation byte-identical in every arm
  (`166 chars sha=97a8c2a4929b` in the gate's shorter arm).  A sub-percent effect is not measurable visit to visit
  on this box -- the four pre-change visits read 2281 / 2407 / 2278 / 2415 t/s with byte-identical text, identical
  `SLAB_INIT`, pool layout, transport decision and fusion census -- which is why the placement check above, and
  `llama-bench -r`, are the instruments and a per-visit pp comparison is not (`INVARIANTS.md` r407 fact 6).

### Reproduction: attempted, not obtained (and that is recorded, not hidden)

The reporter's exact shape on r406, four fresh visits (heat prior cold, mirror pool): **4/4 read real text**,
`141 of 423` gathers served by the bitmap, no NaN.  The 20-start series recorded at r382 in the issue is the same
result.  So the delivery's evidence for the fix is the mechanism plus the gate, not a local reproducer -- and the
release says so in the entry, in `DIAGNOSTIC.md` §38 and in the patch comment.

### The instrument: `scripts/gate-gather-mask.sh` (new, gate 51)

Three arms on one host-expert shape -- default (fine), `MOE_GATHER_MASK_FINE=0`, `MOE_GATHER_MASK=0` (the
per-block scan) -- each run twice, because `-lv` is picked by the arm (a text run with no `-lv`, then a `-lv 4`
census run).  HARD: the three texts are byte-identical; the default arm's allocation line names **fine-grained**
AND its exit census reports `M > 0` gathers served by the bitmap (non-vacuity -- below
`k_gather_mask_min_scan_ids` all three arms are the scan and a text-only check proves nothing); `FINE=0` names
device memory and still serves; `MASK=0` allocates no bitmap at all; no fallback warning; no GPU fault.  **Negative
test:** on the pre-fix build the same gate fails both allocation checks while all three texts stay identical --
the demonstration that the text hash is not this change's instrument.  ~2 min.

### Gate table (r407)

| gate | result |
|---|---|
| `scripts/gate-gather-mask.sh` | **PASS 10/10** (`166 chars 97a8c2a4929b` in all three arms; `141 of 423` gathers by the bitmap; fine-grained named; no fallback; no fault); **pre-fix build FAILS 2/10** (both allocation checks) with the same text in all three arms |
| whole-set `all` build at the amended chain (tree `82828b42c`) | **green** |
| `scripts/validate-set.sh` | **GREEN**: fresh-tarball strict apply, tree `82828b42c`, 19 default + 2 optional patches and their sha256, both optional artifacts alone (`c0fc8c4a0` / `1500bb0f8`) and cumulative (`3652b1f93`), conflict-marker scan, Windows/portability (2120 files + inserted lines), credit (23 handles, 55 rows, **0 debt**), system-header closure, tree hygiene, block closure **0 violations / CLOSED**, r406 -> r407 reconciliation **0 unexplained** (2156 files, 211 defines, **522 -> 523 envs**, 13 options) |
| `scripts/gate-prefill-logits.sh` (canonical 27B Q8_0 point) | **PASS 0.000000 / 100.000 %** |
| `scripts/gate-prefill-logits.sh --ab "MOE_GATHER_MASK=0"` on a HOST-EXPERT shape (Flash-Next GSQ-IQ3_XXS, `-ncmoe 48 --host-experts pool`, `--ctx 1024 --chunks 2`, heat prior + hipBLASLt pinned) | **PASS 0.000000 / 100.000 %** -- the scan and the bitmap are the same arithmetic, which is what the exact-fallback rule says |
| `scripts/gate-host-pool.sh` | **59/59**, every arm `156 chars sha=83d058e8af9c` (the split pair `147 e8e834bc572a`), no fault |
| coherence anchors (same-seed greedy) | **byte-identical to the recorded anchors**: 4B Q8_0 `1c5d32ac537d` (1 GPU `-sm tensor` **and** 3 GPU `-sm tensor`), 27B UD-Q4_K_XL 2 GPU `-sm tensor` `d45e2221805a` |
| `check-shlib-symbols.sh` / `check-gen-docs.sh` / `check-credit.sh` | **29/29** libraries resolve; generated docs match at the release tree `82828b42c`; credit green (0 debt) |
| **not run, with the reason** | the MTP four-axis protocol, `llama-batched-bench -npl 1,4,8`, `gate-moe-promise.sh`, `gate-tq.sh`, `gate-hc-fusions.sh`, the fusion/GDN/FA block gates, `check-offline-tests.sh` and the optional build (`gate-optional-build.sh`): **no kernel, fusion, scheduler path, CLI option or runtime policy changed** -- one allocation call in the gather's bitmap and one env switch.  The optional artifacts were re-derived and `validate-set.sh` applies them strictly (alone and cumulatively); their `all` build is unchanged code and is the r406 gate's result |

Every default patch filename is unchanged (all 19 keep their names).  `0012`'s body gains the helper, the comment
and the log line (+42 lines in `moe-expert-cache.cu`); `0013`-`0300` differ only in their `From:`/`index`/offset
lines (the insertion shifts the later blocks' hunks, as a layer cut always does).  `release.json` records tip
`3c19c1b7a`, tree `82828b42c`, optional tree `3652b1f93`, official/optional trees `c0fc8c4a0` / `1500bb0f8`.

## 261202.007 (release `v18-81a22ceb7-r406`) -- published: tag, four assets, CI green, fork tip read back; the container images are OWED to the worker's backlog, and issue #400 is answered and closed

**Published.**  The tag **`v18-81a22ceb7-r406`** is on `main` (`e2f51c69`; it was re-pointed once: the first push
carried a commit made before `origin/main`'s r405 asset record landed, and a tag must name a commit on `main`).  The
**Release patch set** workflow published the four assets (`patches.tar.gz` 2 809 220 B, `rdna-boosts-all.patch`
9 265 444 B, `release.json` 3 567 B, `SHA256SUMS` 2 974 B), and the downloaded `rdna-boosts-all.patch` reads sha256
**`367aefaa9f1ddf93`**, equal to `release.json .all_patch.sha256`.  **Validate delivery set** is green for the push and
for the tag.

**Fork branch.**  `scripts/fork-refresh.sh --build --gates --push` re-cut the personal fork's `rdna-boosts` from the
patches at `81a22ceb7`, matched the applied tree `9737546f8`, ran the shared-library check (29/29), the coherence arm
and `gate-prefill-logits.sh` (KLD 0.000000 / 100.000 %) at the branch tip, and force-pushed **`79f62679b`**, which
`gh api repos/stew675/llama.cpp/branches/rdna-boosts` reads back, so `.tip` is the branch's own commit.

**The container images are OWED, and this time it is a backlog, not a stall.**  `scripts/build-containers.sh
--verify-only` reads **4/6 present, 2 missing**: the two r406 tags do not exist and the moving tags
(`full-rocm-10.2`, `rocm-10.2`, `latest`) still carry r404's digest `297096e5ed6f`.  The worker watcher on `radiance`
is **alive and mid-build**: it picked up r405 at 09:20 local and is at 47 % after 51 min (the r404 nine-pair FA
default is a cold per-arch recompile), so r405's own images were never published either and r406 is queued behind it.
Nothing here blocks on that; `--verify-only` is the check to re-run once the queue drains (issue #364's rule), and the
r405 record's "worker-side failure" reading was premature: the build was simply still running.

**Issue #400 is closed with a reply** (comment id 7351566233): both halves of the drafter-state defect, the
`need_n_rs_seq` mechanism behind the reporter's dead-`-md` decode cost, the prefill-with-a-drafter cost confirmed as
by-construction, the upstream check (the predicate family is fork-only), and `TODO` #393's LiliCorr gap named as the
one arm this box cannot run.

## 261202.006 (release `v18-81a22ceb7-r406`) -- issue #400 closed: the draft `target_layers` pre-size now reads the LOADED draft model (no second type list), and `need_n_rs_seq()` no longer answers `n_max` for a drafter that does not exist -- which is the mechanism behind the reporter's "a dead `-md` costs decode"

`@martino2k6` reported (issue #400) that `--spec-type draft-dflash2 -md <head>` loaded the drafter and then drafted
zero tokens behind a single WRN, on a gfx1151 box.  The r379 amendment had already fixed its root cause
(`uses_dft()` omitted `DRAFT_DFLASH2`/`DRAFT_LILICORR`, so `has_aux()` was false and no draft context was created);
what was left was the same defect repeated on a second line, in block 0014's `target_layers` pre-size, which kept its
own `any_of(types == DFLASH || DSPARK)` allow-list.  Their verification leg on r382 confirmed the r379 half (696
drafts / 291 accepted on the strict type) and left three things open: the pre-size, a same-run repro that a
`has_dft()`-only state still costs **-5.7 .. -7.8 %** decode, and a note that prefill with a draft context attached
runs ~6 % slower than specless.

### The remaining half, reproduced on this box

`Qwen3.8-27B-UD-Q4_K_M` + `Qwen3.8-27B-DFlash2-Q4_K_M`, `--spec-type draft-dflash2 --spec-draft-n-max 3`, 1 GPU,
`-lv 4`: the target reserves **`ROCm0 compute buffer size` 107.84 MiB at load and 118.85 MiB at the first attach**,
i.e. a second `sched_reserve` at the first decode, because the pre-size never ran and the drafter's attach turned the
layer taps on afterwards.  `--spec-type draft-dflash` (the alias) took the pre-sized path, which is why the report's
alias arms were never affected.

### The change (a block `0014` amendment, no new block, no renumbering)

* the pre-size now asks the LOADED draft model for its taps (`llama_model_target_layer_ids()` /
  `_n()`, filled by the drafter arch's own loader in `src/models/dflash.cpp`/`eagle3.cpp`) instead of opening the
  draft GGUF a second time behind a hand-kept type list.  Same measurement after: **162.84 MiB at load, flat at the
  attach**, and the strict type is now identical to the alias in buffer size, acceptance (**0.76471 = 13/17**) and
  text (**355 chars `2b8e20595861`**), which is also the text the pre-fix build produced in both arms.
* `need_n_rs_seq()` answered `n_max` from the enabled TYPE alone, so a target whose drafter was never attached still
  carried `n_rs_seq > 0` -- and that floors the chunked-GDN threshold at `n_rs_seq + 1`, i.e. the SEQUENTIAL GDN
  kernel and one rollback snapshot per token on every hybrid/recurrent target.  It now answers 0 unless `has_aux()`
  (a draft context is going to be created).  Measured (27B UD-Q4_K_M, `prompts/prose-rdna-boosts.txt`, 256 greedy
  tokens at `-c 8192`, two runs each): specless **33.2 / 33.1 t/s**, `--spec-type draft-dflash2` with **no `-md`**
  (nothing loads at all) **31.9 / 31.9**, then with the gate **33.1 / 33.1**.  Every arm that does attach a drafter is
  unchanged: target `n_rs_seq = 3` and draft 0 on both the DFlash2 and the embedded-MTP arm, acceptance `0.76471` and
  `1.00000` identical, text identical.  This is the class the reporter's -5.7/-7.8 % belonged to (their r378 state
  was exactly `type enabled + uses_dft() false`, so the number was live and the drafter was not).
* their third observation is confirmed and is **by construction, not a regression**: with the taps enabled the target
  exports 5 layers' input rows per prefill token and keeps a 200.00 MiB device layer-input buffer.  Measured here
  (same model, 1 GPU, 5246-token prompt): specless **1290.3 / 1278.4 t/s**, `-md` + attached draft **1258.0 /
  1256.6** = **-2.1 %**, with the `has_dft()`-only arm neutral (1281.1 / 1274.5) -- so the cost is the attached draft
  context, not the `-md` file, and prefill must not be compared across spec/specless.  Recorded as `INVARIANTS.md`
  r406 fact 3.
* the commit carries `Reported-by: martino2k6` and the register row is `reported`; a `CONTRIBUTORS.md` row and the
  block `0014` note are in the same change.

**Upstream cannot have fixed this and the re-base cannot inherit it.**  The whole predicate family is fork code:
upstream master today has no `uses_dft()`/`has_aux()` (it gates the drafter on `has_dft()` alone, `common.cpp:1248`)
and no `target_layers` pre-size anywhere in `common/`, and neither does the pinned base `81a22ceb7`.  So both halves
are ours to keep consistent, which is also why the fix removes a list rather than extending one.

### Gate table (r406)

| gate | result |
|---|---|
| whole-set `all` build at the amended chain (tree `9737546f8`) | **green** |
| `scripts/validate-set.sh` | **GREEN**: fresh-tarball strict apply, tree `9737546f8`, 19 default + 2 optional patches and their sha256, both optional artifacts alone (`cff93fd5e` / `01866b80b`) and cumulative (`bf8cd722b`), conflict-marker scan, Windows/portability (2120 files + inserted lines), credit (23 handles, 54 rows, **0 debt**), system-header closure, tree hygiene, block closure **0 violations / CLOSED**, r404 -> r406 reconciliation **0 unexplained** (2156 files, 211 defines, 522 envs, 13 options) |
| the arm the issue is about (DFlash2 strict vs alias, 1 GPU) | **identical**: compute buffer 162.84 / 162.84 both, acceptance 0.76471 both, text `2b8e20595861` both (and == the pre-fix build's text); the pre-fix build reads 107.84 -> 118.85 |
| `need_n_rs_seq`, dead-drafter arm vs specless | **closed**: 33.2 / 33.1 vs 31.9 / 31.9 before, 33.1 / 33.1 after; MTP arm keeps `n_rs_seq = 3` and acceptance 1.00000 |
| coherence anchors (same-seed greedy) | **byte-identical to the recorded anchors**: 4B Q8_0 `1c5d32ac537d` (1 GPU `-sm layer` **and** 3 GPU `-sm tensor`), 27B UD-Q4_K_XL 2 GPU `-sm tensor` `d45e2221805a` |
| `scripts/gate-prefill-logits.sh` | **PASS 0.000000 / 100.000 %** (27B Q8_0 against its recorded gfx1201 base) |
| `check-shlib-symbols.sh` / `check-gen-docs.sh` | **29/29** libraries resolve; generated docs match at the release tree `9737546f8` |
| `scripts/gate-optional-build.sh` (gate 47) | **PASS** (2 artifacts, tree `bf8cd722b` = `release.json.optional_tree`, `all` target) |
| **not run, with the reason** | the MTP four-axis protocol, `gate-host-pool.sh`, `gate-moe-promise.sh`, `gate-tq.sh`, `gate-hc-fusions.sh`, the fusion/MoE block gates, `llama-batched-bench -npl 1,4,8` and `check-offline-tests.sh`: **no kernel, fusion, scheduler path, CLI option or runtime policy changed** (two `common/` predicates and the block message), so the strict/alias and dead-drafter arms, the coherence anchors and the prefill-logit point are the evidence |

Every default patch filename is unchanged (all 19 keep their names); `0014`'s body is the substantive diff and the
rest is the re-cut's `From:` lines.  `release.json` records tip `79f6267`, tree `9737546f8`, optional tree
`bf8cd722b`.  Two `git format-patch` names were also restored to the delivery's long-standing form in this cut
(`0003`/`0004` had been generated with their whole first paragraph as the subject at r405; both now carry the short
subject + body the shipped patches had, which is what makes `git format-patch` name them from the first line).  The
container images are owed **after** the tag (they are built off-host by the worker watcher, issue #364's rule).

## 261202.005 (release `v18-81a22ceb7-r405`) -- issues #401 and #403: two default-on RDNA3_0 kernel choices are measured wins that are NOT bit-identical, so each ships a build-time escape; the dense Q5_K "pure integer reordering" comment was wrong, and a task pass/fail ranks a BUILD rather than localising a change

`@tazmaniax` reported two gfx1100 text moves (Radeon 780M, `HSA_OVERRIDE_GFX_VERSION=11.0.0`, ROCm 10.2 in Docker)
and isolated each to one change with a targeted revert: r372's head-256 attention config row (#401) and r368's dense
Q5_K dot product (#403).  Both reproduce on this box (RX 7900 XTX, gfx1100, ROCm 10.2) against the reporter's own
attached requests and model files, and **neither is a defect**: both are the association-order class the delivery
already accepts (`GREEDY-PURITY.md` §2/§9/§111.2), both are large measured wins, and the reporter's own ask was "a
documented opt-out".  So the release keeps both as the default and ships one build-time escape each.

### The reproduction (the reporter's requests, their shape, one GPU)

`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS` + `mtp-...-shared-Q8_0`, `-c 16384 -np 1 -b 128 -ub 128`, q8_0 KV, MTP2,
`-ncmoe 48 --load-mode none -lme 44`, `MOE_EXPERT_HEATMAP=load` (§89) and `ROCBLAS_USE_HIPBLASLT=0` (§44); two runs
per arm, deterministic.

| probe | r405 default | escape |
|---|---|---|
| #401 SQL, token 37 | tokens 1-36 **identical**, ` Need` **-1.0089** over ` For` -1.0850 | ` For` **-0.8960** over ` Need` -1.1161 |
| #403 compose | **passes**, sha `e0a7aaa763cb5da8`, 2374 tokens, top-level `volumes: {dbdata:{}}` | FA escape: **fails**, sha `9c837d53d706065f`, 2365 tokens, no top-level `volumes` |
| #403 compose, Q5_K escape only | -- | fails, sha `3d4827fc894ce486`, 2365 tokens, no top-level `volumes` |

Two things came out of that table and both are in the docs now.

* **The default build's compose answer is byte-identical to the reporter's own PASSING arm** (their Q5_K-revert
  variant), and the FA-escape answer is byte-identical to their FAILING baseline.  So at r405 the near-tie is
  decided by the attention row, where at r368 it was decided by the Q5_K dot product -- same report, opposite
  attribution, because everything else in the build moved in between.
* **A task pass/fail ranks a build; it does not localise a change.**  "Reverting X restores my answer" is evidence
  that X moves the text, never that X is wrong -- which is why the deliverable is the escape plus "pin the
  arithmetic you validated on", not a default flip (`GREEDY-PURITY.md` §114, rule 3).

### Why both stay the default (measured at r405, this card)

Dense Q5_K `mmvq`, `test-backend-ops perf -o MUL_MAT -p type_a=q5_K`, `m 4096 k 14336` µs/call at n = 1/2/3/4/5/8:
**22.18 / 26.98 / 33.97 / 41.42 / 50.72 / 70.02** against the VDR-2 form's **32.52 / 41.98 / 51.75 / 61.40 / 74.91 /
99.22** (-31.8 / -35.7 / -34.4 / -32.5 / -32.3 / -29.4 %), i.e. the r368 win is intact.  The #31746 attention row vs
the generic row (27B UD-Q4_K_M, q8_0 KV, `llama-bench -p 4096 -n 16 -ub 1024 -b 2048 -r 3`): **1291.94 ± 1.94 /
946.14 ± 2.08 / 678.43 ± 0.75** against **1282.62 ± 1.33 / 921.51 ± 1.36 / 646.95 ± 0.39** t/s at depth 0 / 32768 /
81920 (**+0.7 / +2.7 / +4.9 %**), decode flat (43.60/40.84/36.51 against 43.65/40.81/36.48) -- smaller than r372's
+6.3 / +11.3 % at the last two depths, and still outside the noise.

### The change

* `GGML_HIP_RDNA3_Q5K_DENSE_VDR2` (option, default OFF; block `0000` declares it, `0001` wires it into the HIP compile
  line, `0003` consumes it): restores the **16-element (VDR 2) dense Q5_K** dot product on RDNA3_0, i.e. every
  gfx1100 build before r368.  Device selection (`GGML_CUDA_Q5K_DENSE_VDR4` in `vecdotq.cuh`) and the host K-split
  (`get_vdr_mmvq_dense()` in `mmvq.cu`) read one flag, so the partition cannot disagree.
* `GGML_HIP_FA_RDNA3_Q256_REG` (option, default OFF; `0000`/`0001` as above, `0004` consumes it): drops the RDNA3_0
  #31746 head-256 config row and takes the generic 64-column row (Q in registers, `nbatch_fa` 64), i.e. every
  gfx1100 build before r372.  The scheduling fence goes with it -- the fence predicate keys on `Q_in_reg`, so the
  escape is the pre-r372 kernel exactly.
* **The dense Q5_K comment was wrong and says so now.**  It claimed the merge of a sub-block's two half-chains
  "changes no arithmetic".  It is exact in the integers (`|dot1| <= 16*31*127` times a 6-bit scale < 2^22, which the
  reporter confirmed over 811 008 scaled-integer checks) and NOT bit-identical in fp: one rounded
  `d8 * mul24(dot, scale)` per sub-block instead of one per half-chain, and a different partial order inside a
  32-element call.  The reporter's one-block measurement stands in the corrected text, including that the merged
  form is the *nearer* one to a double reference.
* Both escapes are build-time **because the decision is a template argument on both sides** (a runtime env var would
  need a second instantiation of every `mmvq` dispatch variant or of every affected FA instance TU); see
  `ENVIRONMENT.md` §14, `DIAGNOSTIC.md` §14, `GREEDY-PURITY.md` §111 (correction) and §114 (new).
* New gate `scripts/gate-rdna3-text-escapes.sh` (gate 50): the HIP compile line must carry the arm you asked for
  (a build dir with a cached `-D...=ON` otherwise ships the older arithmetic silently and every text arm stays
  deterministic), the two op oracles must pass in that arm, and `--ab` requires the escape to MOVE the text on a
  prompt that reaches the kernel.  `--self-test` proves the verdicts can fail.

### The fold and the re-cut

The r404 set was re-applied at `81a22ceb7` and the change folded into four blocks with `fixup` (block `0000`:
`ggml/CMakeLists.txt`'s option list; `0001`: the HIP `add_compile_definitions`; `0003`: the Q5_K device gate, host
VDR and corrected comment; `0004`: the attention row), then the two block messages gained
`Suggested-by: Chris Webb <chris@spinthewebb.com>` (`CONTRIBUTORS.md` gained the two rows, credit form `suggested`,
`check-credit.sh` green at 22 handles / 53 rows / 0 debt).  The tip tree was asserted equal to the pre-fold tree
through both rebases (`0a216f791f`).

### Gates (the release record for `v18-81a22ceb7-r405`)

| gate | result |
|---|---|
| `scripts/gate-rdna3-text-escapes.sh --arm default` (gate 50) | **PASS** (`Q5K=0 FA=0`, both op oracles) |
| gate 50 on the escape arms | **PASS** `--arm q5k` and `--arm fa`; generated text on 27B UD-Q4_K_M (`prompts/code-reasoning-mixed.txt`, `-sm layer`, `-n 96`): default **948 chars `3cab90796bac`**, Q5_K escape **959 `c3f159fbe24a`**, attention escape **957 `d56138d07a3d`** |
| the default is INERT | the same arm on a build of the **r404 tip** (`d89cfff86`, no escapes) reads **948 chars `3cab90796bac`** -- byte-identical, so the release changes no default arithmetic |
| `scripts/gate-prefill-logits.sh` | **PASS** mean KLD **0.000051** / same-top-p **99.706 %** (27B UD-Q4_K_M, gfx1100, against the base recorded for this ROCm line) |
| `test-backend-ops` on one device, `-j 8` | `MUL_MAT` **2876/2876**, `MUL_MAT_ID` **1097/1097** (the r404 counts exactly), `FLASH_ATTN_EXT` **7657/7657** (this box's gfx1100 case count) |
| `scripts/validate-set.sh` | **GREEN**: fresh-tarball strict apply, tree `0a216f791f`, 19 default + 2 optional patches and their sha256, both optional artifacts alone (`468ded533`, `f03d45509`) and cumulative (`c68fd86ca7`), conflict-marker scan, Windows/portability (2120 files, plus inserted lines), credit (0 debt), system-header closure, tree hygiene, block closure **0 violations / CLOSED**, r404 -> r405 reconciliation **0 unexplained** (2156 files, 211 defines, 522 envs, 13 options) |
| `scripts/gate-optional-build.sh` (gate 47) | **PASS** (2 artifacts, tree `c68fd86ca7` = `release.json.optional_tree`, `all` target, 770 s) |
| `check-gen-docs.sh` / `check-shlib-symbols.sh` | generated docs match `llama-gen-docs` at the new tip; **24/24** libraries resolve every symbol |
| `scripts/check-gpu-faults.sh --since "6 hours ago"` | clean (kernel journal + every run log) |
| **not run, with the reason** | the MTP four-axis protocol, `gate-host-pool.sh`, `gate-moe-promise.sh`, `gate-tq.sh`, `gate-hc-fusions.sh`, the fusion/MoE block gates and `llama-batched-bench -npl 1,4,8`: **no compute kernel, fusion, scheduler or runtime policy changed by default** (two default-OFF build options, their wiring, and documents), so the op matrix, the coherence text, the prefill-logit point and the escape-arm A/B are the evidence.  `check-offline-tests.sh` (gate 49): no CLI option, policy or test-facing behaviour moved.  The image build + `--verify-only` is owed **after** the tag (issue #364's rule) |

### The cut

`release.json` = **`v18-81a22ceb7-r405`**, base `81a22ceb7`, **tree `0a216f791f`**, canonical tip
**`7dacbba92`** (two clean re-applies of the regenerated set from the base agree; the working chain's tip is not
recorded).  The tree moves 96 lines against r404: two `option()` declarations, their two `add_compile_definitions`,
the Q5_K device/host gates with the corrected comment, and the attention row's `#ifndef`.  Both optional artifacts
still apply strictly and were re-derived: `0100` alone -> `468ded533d`, `0101` alone -> `f03d45509e`, cumulative ->
`c68fd86ca7`.

### Published

The tag **`v18-81a22ceb7-r405`** is on `main` (`36738a41`), and the **Release patch set** workflow published the four
assets (`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`); the downloaded
`rdna-boosts-all.patch` reads sha256 **`6f39613c99bf895f`**, equal to `release.json`.  The **Validate delivery set**
workflow is green for the push and for the tag.  `scripts/fork-refresh.sh --build --gates --push` re-cut the personal
fork's `rdna-boosts` branch from the patches, matched tree `0a216f791f`, ran the shlib (24/24) / coherence /
prefill-logit (KLD 0.000051 / 99.706 %) gates at the branch tip and force-pushed **`7dacbba92`**, which the API reads
back (`gh api repos/stew675/llama.cpp/branches/rdna-boosts`), so `.tip` is the branch's own commit.

**The container images are OWED, not assumed.**  `scripts/build-containers.sh --verify-only` was run repeatedly from
the tag until ~55 minutes after the push and read **4/6 present, 2 missing** every time: the two r405 tags
(`full-rocm-10.2-v18-81a22ceb7-r405`, `rocm-10.2-v18-81a22ceb7-r405`) did not exist, and the moving tags
(`full-rocm-10.2`, `rocm-10.2`, `latest`) still carried r404's digest `297096e5ed6f`, so the worker watcher on
`radiance` had published nothing.  r404's images resolved within ~10 minutes of its tag, and the watcher polls every
10, so this is a **worker-side failure or stall to investigate**, not a slow build (a cold build finishes in
10-40 min).  The tag cannot be re-pushed to re-trigger it cleanly; re-run the watcher (or `build-containers.sh --push
--prune` from the tag) on the worker and then `--verify-only` here.  Recorded rather than assumed (issue #364's rule).

## 261202.004 (release `v18-81a22ceb7-r404`) -- issue #412: r401 cut `GGML_CUDA_FA_QUANTS` to five pairs for the IMAGE's size budget and applied it to the SOURCE default, so a q4_0/q4_1/q5_0/iq4_nl KV cache staged to f16 on every attention op: -22.4 % decode at d98304, flat at d0, prefill flat; the nine-pair source default is back and the container pins five

Session 14.  Issue #412 ([@En3Tho](https://github.com/En3Tho), 2x RX 9070 XT, `-sm tensor`, Qwen3.8-27B Q4_K_M)
reported "70-100 t/s -> 40-70 at 100k+ prompt tokens" between a build of r383 (`919794500`) and r403
(`81a22ceb7`), with no config, and the maintainer's own note that tensor-split decode "was not the speedup I
expected" past r383.  **It is not the re-base, not a kernel and not the tensor split: it is the compiled FA K/V
pair set.**  This release is a re-cut of the same 19-block structure (two lines of tree content) plus a
delivery-level container/doc change.

### The reproduction: a depth-growing, decode-only, KV-type-specific loss

r383 and r403 side by side on the reporter's shape (2 x R9700 gfx1201, `-sm tensor`, 27B Q4_K_M,
`llama-bench -p 512 -n 128 -d 0,32768,98304 -r 2 -t 8`; full grid and the `pp512` columns in
[`benchmarks/2026-12-02-issue-412-fa-pair-fallback.md`](benchmarks/2026-12-02-issue-412-fa-pair-fallback.md)):

| KV | d0 | d32768 | d98304 |
|---|---:|---:|---:|
| f16, r383 -> r403 | 51.27 -> 51.01 | 45.18 -> 45.10 | 38.68 -> 38.72 |
| q8_0, r383 -> r403 | 50.80 -> 50.48 | 46.93 -> 46.72 | 42.51 -> 42.14 |
| **q4_0, r383 -> r403** | 50.98 -> 50.10 | **45.93 -> 41.24** | **41.47 -> 32.16** |

f16 and q8_0 are flat to within 1 %, so nothing in the decode path moved.  The mechanism is one line in the
log, present in r403 and absent in r383:

```
W ggml_cuda_flash_attn_ext_tile:   no FlashAttention tile kernel compiled for K/V type q4_0, converting K and V
                                   to f16 instead (slow). Add "q4_0-q4_0" to GGML_CUDA_FA_QUANTS to compile it.
W ggml_cuda_flash_attn_ext_mma_f16: no FlashAttention MMA kernel compiled for K/V types q4_0-q4_0, ...
```

r401 removed `q4_0`, `q4_1`, `q5_0` and `iq4_nl` from the default pair list (422 -> 267 HIP TUs) for the
container image's per-arch library size, and that change landed as the **source** default too.  A cache of one
of those four then stages both operands to f16 on every attention op of every layer: free at a shallow context,
the decode budget at depth.  A q4_0 cache with its pair compiled is *faster at depth than f16* (41.47 against
38.68 at d98304), so the cut was not trading VRAM or accuracy for speed -- it only cost speed, and only for the
users of those four widths.

### The fix: the pair set is a USER choice, so the source default is nine; the image keeps five

* **`ggml/CMakeLists.txt`** (block `0000`) back to the nine diagonal pairs (`q4_0`, `q4_1`, `q5_0`, `q5_1`,
  `q8_0`, `bf16`, `f16`, `iq4_nl`, `f8_e4m3`), and the `docs/build.md` default row with it (block `0017`).
  A source build reads every legal `-ctk`/`-ctv` type natively again.
* **`.devops/rdna-rocm.Dockerfile`** pins the five-pair set it had been getting by inheritance
  (`FA_QUANTS_IMAGE`, passed to the build stage's `cmake`), because the image is where the size budget is:
  each `libggml-hip-<arch>.so` carries every instance and the 2 GiB link floor allows 4-5 arches
  (`INVARIANTS.md` r401).  A build argument was rejected on purpose -- a pair set passed to one image but not
  the next is a silent A/B.
* **`CONTAINERS.md`** (rewritten section), **`README.md`** (the consumer note), **`COMMUNITY-CONFIG.md`** (new
  "Build configuration" section: the two sets, both flags, what a dropped pair costs, and how to read
  `CMakeCache.txt` / the warning line to know what a build really compiled), **`patches/README.md`** (block
  `0000`'s note), **`TODO.md`** (`#411` amended: the amended ruling is a container decision) and
  `optional/mixed-kv/README.md` (its build line now extends the nine).

`~/bin/build-llama-rocm` (this box's build, not delivery content) keeps its **five**-pair default at the
maintainer's direction: this box does not compile the four small quants, and the script's comment says so plus
how to get the nine (`FA_QUANTS=...` with a separate `BUILD_DIR`).

### The cut

`release.json` = **`v18-81a22ceb7-r404`**, base `81a22ceb7`, **tree `5b068dea44`**, canonical tip
**`d89cfff86`** (a clean re-apply of the regenerated set from the base; the working chain tip `f4a38d3ef` has
the same tree and is never recorded).  The tree moved two lines against r403.  Optional artifacts still apply
strictly and were re-derived: `0100` alone -> `ec57b922ff`, `0101` alone -> `ff2b83db97`, cumulative ->
`f077af3a30`.

### Gates (the release record for `v18-81a22ceb7-r404`)

| gate | result |
|---|---|
| the reported arm, reproduced and fixed | q4_0 KV, 2 GPU `-sm tensor`, 27B Q4_K_M: tg128 **45.93 / 41.47** (d32768 / d98304) on r383, **41.24 / 32.16** on r403, **46.55 / 42.18** on r404; f16 45.23 / 39.01 and q8_0 46.03 / 41.94 (r403: 45.10 / 38.72 and 46.72 / 42.14); q4_0 pp512 @d98304 928.9 (r383) / 884.3 (r403) / 928.4 (r404) |
| the fallback warning | **0** `no FlashAttention ... compiled` lines on r404 with a q4_0 cache (`-lv 4`); r403 prints both (tile + mma) |
| the restored path IS the r383 path | same-seed greedy text on a q4_0 KV cache, 27B, 2 GPU `-sm tensor`: r383 **117 chars `019844e4b185`** == r404, i.e. the four pairs are the same arithmetic, not a different-but-similar kernel |
| `test-backend-ops -o FLASH_ATTN_EXT -j 8` (one device) | **7721/7721**, the r400 count for the NINE-pair build (the r401+ five-pair tree runs a smaller matrix, which is why this is the oracle for the restored instances) |
| `scripts/validate-set.sh` | **GREEN**: fresh-tarball strict apply, tree `5b068dea44`, 19 default + 2 optional patches and their sha256, both optional artifacts alone and cumulative (`f077af3a30`), conflict-marker scan, the Windows/portability lints, credit (22 handles, 51 rows, 0 debt), system-header closure, tree hygiene, block closure **0 violations / CLOSED**, r403 -> r404 reconciliation **0 unexplained** (2156 files, 211 defines, 522 envs, 13 options) |
| coherence (same-seed greedy) | **byte-identical to the recorded anchors**: 4B Q8_0 `1c5d32ac537d` (1 GPU `-sm layer` and 3 GPU `-sm tensor`), 27B UD-Q4_K_XL 2 GPU `-sm tensor` `d45e2221805a` |
| `scripts/gate-prefill-logits.sh` | **PASS 0.000000 / 100.000 %** (27B Q8_0 against the recorded gfx1201 base) -- the pair set does not touch the default path's prefill |
| `scripts/gate-optional-build.sh` (gate 47) | **PASS** (2 artifacts, tree `f077af3a30` = `release.json.optional_tree`, `all` target) |
| `check-shlib-symbols.sh` / `check-gen-docs.sh` | **29/29** libraries resolve; generated docs match at the new tree |
| `scripts/check-gpu-faults.sh --since "4 hours ago"` | clean (kernel journal and every run log) |
| the image side | the Dockerfile's RUN body is shell-syntax checked (`bash -n`) and the pinned value is the set the image already compiled by inheritance; the **worker's image build + `scripts/build-containers.sh --verify-only` is owed after the tag**, not assumed (issue #364's rule) |
| **not run** | the MTP four-axis protocol, `gate-host-pool.sh`, `gate-moe-promise.sh`, `gate-tq.sh`, `gate-hc-fusions.sh`, the fusion/MoE block gates, `llama-batched-bench -npl 1,4,8` and the arch sweeps: **no compute kernel, fusion, scheduler or runtime policy changed** (two build-default lines and a container flag), so the op oracle (7721/7721), the coherence anchors and the prefill-logit point are the evidence.  `check-offline-tests.sh` (gate 49) not run: no option, policy or test-facing behaviour moved |

### Published

The tag **`v18-81a22ceb7-r404`** is on `main` (`7475ea15`), and the **Release patch set** workflow published the
four assets (`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`); the downloaded
`rdna-boosts-all.patch` reads sha256 **`4464f4563b82...`**, equal to `release.json`.  `scripts/fork-refresh.sh
--build --gates --push` re-cut the personal fork's `rdna-boosts` branch from the patches, matched the tree,
ran the shlib / coherence / prefill-logit gates at the branch tip (KLD 0.000000 / 100.000 %) and force-pushed
**`d89cfff86`**, which the API reads back (`gh api repos/stew675/llama.cpp/branches/rdna-boosts`), so `.tip` is
the branch's own commit and not a working-chain one.  The **container images resolved 6/6** at
`sha256:297096e5ed6f` within ~10 minutes of the tag (the `radiance` watcher built the tag's own Dockerfile), and
that build is also the proof that the new `FA_QUANTS_IMAGE` pin is accepted by cmake: the image build would have
failed to configure otherwise.  Its pair set is still the five it always shipped, so an image user with a
`q4_0`/`q4_1`/`q5_0`/`iq4_nl` cache is the documented fallback case, not a defect.

A follow-up measurement (asked for after the tag, recorded in `INVARIANTS.md` r404 and the two consumer docs)
settles the memory question the report raised: the compiled pair set adds **no** VRAM (the extra 239 MB of device
bundle are `libggml-hip.so` file size, loaded on demand; peak VRAM on a fixed 4B arm is equal within 12 KiB, sign
unstable), and dropping a pair you *do* use costs VRAM in the other direction, because the f16 staging scratch is
reserved in the compute buffer (4B, `-c 65536`, q4_0 KV: **342.40** against **69.70 MiB**).  The reporter's "VRAM
consumption went down" observation therefore points at something else, most likely `--fit` re-deciding a placement.

Issue **#412 was answered and closed** with the mechanism, the measured table, the `-lv 2` line to look for and
the r404 upgrade path, and a request to confirm `-ctk`/`-ctv` and re-test (the report came without a config, so
the identification rests on the depth/KV-type signature matching exactly).

## 261202.003 (release `v18-81a22ceb7-r403`) -- issue #409: the arch-variant loader passed `path::native()` (a `std::wstring` under `_WIN32`) to narrow strings, so no Windows build of the delivery could compile `ggml-backend-reg.cpp`; plus the HIP cold build now starts its measured long poles first

Session 13.  Issue #409 ([@Nyshone](https://github.com/Nyshone)) is a **build stop, not a wrong answer**, and it
sits in the code r401 added: `ggml_backend_load_all_variants()` and `ggml_backend_variant_serves()`.  Both halves
below are delivery-level (block `0001`'s scaffolding), so the cut is a re-cut of the same 19-block structure.

### The reproduction (no Windows box here, so the TOOLCHAIN was reproduced)

`std::filesystem::path::value_type` is `wchar_t` under `_WIN32`, so `path::native()` returns `std::wstring` there
and a `std::string`/`const char *` cannot be mixed with it; every POSIX build sees `std::string` and compiles.  On
this box the class is reproducible exactly: compile the REAL translation unit with the Windows native path type,

```
clang++ -std=gnu++17 -fsyntax-only -D_GLIBCXX_FILESYSTEM_IS_WINDOWS \
  -DGGML_BACKEND_SHARED -DGGML_BUILD -DGGML_SHARED -DGGML_USE_CPU -DGGML_USE_CUDA -DGGML_USE_HIP \
  -I ggml/include ggml/src/ggml-backend-reg.cpp
```

which reads **exactly the reporter's four errors**, at the same lines and with the same diagnostic text
(`no viable conversion from 'const basic_string<value_type>' ...` at 639/641, `invalid operands to binary
expression (... basic_string<wchar_t> ... const std::string / const char *)` at 640/713), because libstdc++'s
`_GLIBCXX_FILESYSTEM_IS_WINDOWS` gives `path` the same native type the MSVC STL has under `_WIN32`.

The four lines are block `0001`'s: the three narrow conversions in `ggml_backend_variant_serves` and the arch-probe
stem comparison in `ggml_backend_load_all_variants`.  **Upstream's own `.native() + .native()` path
concatenations (and this block's copies of that idiom) were already correct** and are untouched: the defect is a
*native string* used where a *narrow string* is required, not `.native()` itself.

**Confirmed independently by [@DanoPTT](https://github.com/DanoPTT)** on a second Windows toolchain (ROCm SDK 10.0
clang + MSVC STL 14.44 / VS 2022, gfx1201, Ninja) at **r401 and r402** (r402's tree still carries all four lines),
who also proposed `path_str()` for exactly the reason it is used here: `path::string()` converts through the active
ANSI code page, so a backend directory under a non-ASCII profile path could throw or come out mangled.  His build is
`GGML_BACKEND_DL=OFF`, so it exercised the compile fix and not the variant-selection path; the loader arms are
`scripts/gate-arch-variants.sh`'s below.

### The fix

The three conversions go through the file's own `path_str()` helper (`.u8string()`, with the `std::u8string` C++20
split, so it is encoding-correct and never throws), and the arch-probe name is built and compared as `fs::path`
(`stem() == probe`) instead of as a string.  Not `.string()` as the report proposed: that converts through the
ANSI code page and can throw on a name the locale cannot represent, where `path_str()` is the idiom that file
already uses for every log line.  The same TU with the Windows-native flag is then clean, and so is the whole-set
build; the compiled logic on POSIX is identical (`path_str` is the identity on UTF-8/ASCII, `path == path` is the
same comparison).

**The class is now checked, in both directions.**  `scripts/check-windows-portability.sh` gained a rule for a
narrow string DECLARED from `native()` or a narrow literal beside it (with `u8path("...")`, `L"..."` and a
whole-expression `fs::path` excluded, so upstream's idiom stays clean), and a `--self-test` that requires a fixture
with the pre-fix shapes to be reported (3 lines) and a fixture with the fixed ones to be clean.  On the pre-fix
tree it reports **exactly** lines 639, 640, 641 and 713 of `ggml/src/ggml-backend-reg.cpp` (2120 files scanned, the
r402 window); on the r403 tree it is clean.

### Build order (asked for mid-session: "start that big link as early as possible")

The link that made a 3-minute rebuild take 5.5 minutes is the per-TU device-codegen step of `mmvf.cu`
(`clang -> ld.lld`, single-threaded, ~1.8 GB RSS).  Measured on gfx1201 / ROCm 10.2.0, `CCACHE_DISABLE=1`, `-j1`:
**`mmvf.cu` 256 s** (43.9 MB object), a shipped `fattn-tile-instance-*.cu` **92 s** (16-18 MB object from a tiny
source), `mmvq.cu` **88 s**, against a whole-target mean of ~19 s (267 HIP TUs, **5037 CPU-seconds**).  Both
Makefile generators dispatch a target's object rules in **source-list order**, and the globs put every template
instance last and `mmvf.cu` 65th of 267, so the long pole waited for a job slot and then owned the tail: a cold
`ggml-hip` target read **5m29 wall** against a 5037/24 = 3m30 load bound.

`ggml_hip_order_sources()` (block `0001`'s CMake scaffolding) moves the measured long poles to the front of the
list; **build order only, no source moves, no flags, no runtime behaviour**.  A/B, both cold with
`CCACHE_DISABLE=1` at `-j 24`, same flags: **5m29 -> 5m15** (the same 267 objects, verified by set equality, with
the first seven rules now `mmvf`, the five tile instances, `mmvq`).  The residual ~2.5 min is `mmvf.cu`'s own
duration under 23 competing jobs, which no schedule can reclaim (the load bound is below it); only splitting that
TU per type would, and that is a code change, not an ordering one.  Recorded in `INVARIANTS.md` r403.

### The cut

`release.json` = **`v18-81a22ceb7-r403`**, **tree `1b83702f7`**, canonical tip **`22658f1ac`** (the fork branch's
commit; the working chain tip `60732df16` has the same tree and is never recorded).  Both optional artifacts still
apply strictly and need no re-cut, but they sit on the new default tree: `0100` alone -> `a7fc24d72`, `0101` alone
-> `003f9346`, cumulative -> `7d74a79ef`.  Local housekeeping in `~/llama.cpp` (asked for): **57 -> 22 branches**
(35 unreferenced re-cut/optional snapshots deleted; everything a doc or script names kept, plus `master` and
`rdna-boosts`) and three stale linked worktrees removed (~3.6 GB).

### Published

The tag `v18-81a22ceb7-r403` is on `main` (`be4244d9`, docs follow-ups after it), the **Release patch set**
workflow published the four assets (`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`), and
`rdna-boosts-all.patch`'s downloaded sha256 `f5208f7967cd...` matches `release.json`.  The personal fork's
`rdna-boosts` branch is force-pushed to **`22658f1ac`** and reads back that sha from the API
(`gh api repos/stew675/llama.cpp/branches/rdna-boosts`), so `.tip` is the branch's own commit and not a working-chain
one.  `fork-refresh.sh --build --gates --push` re-cut the branch from the patches, matched the tree, and ran the
shlib/coherence/prefill-logit gates at the branch tip (KLD 0.000000 / 100.000 %).

**Container images: PENDING the worker, not recorded as done.**  `scripts/build-containers.sh --verify-only` at cut
time read **4/6**: the two r403 immutable tags (`...:full-rocm-10.2-v18-81a22ceb7-r403` and
`...:rocm-10.2-v18-81a22ceb7-r403`) were absent from GHCR and the moving tags still carried the r402 digest
`sha256:b4fd37d73821`.  That is the expected state before the `radiance` watcher picks the tag up and pushes; the
verification is owed once it reports, not assumed (issue #364's rule).

### Gates (the release record for `v18-81a22ceb7-r403`)

| gate | result |
|---|---|
| the issue's TOOLCHAIN, reproduced | **pre-fix: 4 errors** (639/640/641/713) from the real TU compiled with `-D_GLIBCXX_FILESYSTEM_IS_WINDOWS`; **post-fix: clean** |
| `check-windows-portability.sh --diff-from 81a22ceb7` | **GREEN** (2120 files, no POSIX call, no `windows.h` macro collision, no POSIX-only type, no `native()`/narrow mix); on the pre-fix tree it reads **exactly** the four lines |
| `check-windows-portability.sh --self-test` | **PASS**: 3 pre-fix shapes reported, the fixed shapes (`path_str()`, the `fs::path` compare, the `.native()+.native()` idiom) clean |
| `scripts/validate-set.sh` | **GREEN**: fresh-tarball strict apply, tree `1b83702f7`, 19 default + 2 optional patches and their sha256, both optional artifacts alone (`a7fc24d72` / `003f9346`) and cumulative (`7d74a79ef`), conflict-marker scan, the Windows/portability lints, credit (21 handles, 48 rows, 0 debt), system-header closure, tree hygiene, block closure **0 violations / CLOSED**, r402 -> r403 reconciliation **0 unexplained** |
| `scripts/gate-arch-variants.sh` (the gate for this code) | **PASS**: match-only, mixed libraries and plain-name fallback each 1 device and text `787406751c1b`, foreign-only **0 devices** (non-vacuity); census and union arms SKIP (no INFO line at load time, one GPU on this box) |
| `scripts/gate-optional-build.sh` (gate 47) | **PASS** (2 artifacts, tree `7d74a79ef` = `release.json.optional_tree`, `all` target) |
| `scripts/gate-prefill-logits.sh` | **PASS 0.000000 / 100.000 %** (27B Q8_0 against its recorded base) -- non-regression, no prefill kernel moved |
| `check-shlib-symbols.sh` / `check-gen-docs.sh` | **29/29** libraries resolve; generated docs match at the new tree |
| same-seed coherence, pre-fix vs post-fix BUILD | **byte-identical**: 4B Q8_0 `7e6229b260f6` (1 GPU `-sm layer`) **and** 3 GPU `-sm tensor`, 35B-A3B UD-Q4_K_M `-ncmoe 24` `461ca8cd0e88`; the CMake reorder moves no token either |
| `scripts/check-gpu-faults.sh --since "3 hours ago"` | clean |
| **not run** | the MTP four-axis protocol, `gate-host-pool.sh`, `gate-moe-promise.sh`, `gate-tq.sh`, `gate-hc-fusions.sh`, the fusion/MoE block gates and `llama-batched-bench -npl 1,4,8`: **no compute kernel, fusion or scheduling path changed** (a host-side loader type fix, a build-order list and a check script), so the coherence anchors plus the prefill-logit point are the non-regression evidence.  `check-offline-tests.sh` (gate 49) not run: no runtime policy, option or test-facing behaviour changed (r402's three pre-existing failures stand as recorded) |

## 261202.002 (release `v18-81a22ceb7-r402`) -- issue #407: the conv fold's alloc deps NEVER EXISTED under `-sm tensor` (a shared sentinel pointer made the pre-allocation matcher decline); issue #408: the MoE down fold ran without the matmul's weight scale

Two reporter issues from `@briansp2020`, both reproduced here first, both **r400 regressions** in the sense they
name, and both fixed at the cause rather than at the symptom.

### #407 -- `-sm tensor` + qwen4exp prefill was not repeatable, and the fold had no deps at all

Reproduced on 2x R9700 (gfx1201, ROCm 10.2, default env, Flash-Next GSQ-RCO-IQ3_XXS) with the reporter's own
command (`llama-perplexity -c 8192 --chunks 3 -b 2048 -ub 2048 -fa on -ctk q8_0 -ctv q8_0 -sm tensor`): two runs
of the SAME build read **RMS Δp 3.752 % / same-top-p 96.98 %**.  That is not a rounding difference.

**The cause is one node too early and one predicate that cannot answer before allocation.**

* `gdn_conv_dst_is_state()` compares `data` pointers, and **before the allocator runs every tensor of a Meta
  (tensor-split) buffer carries the same sentinel pointer** (`0x2000000000000000`, `ggml-backend-meta.cpp`'s
  FIXME).  So at `graph_optimize` time the predicate said "this destination IS the state row" for *every* 3*C
  destination; `gdn_conv_snap_safe()` then saw `overlap(dst, x)` true, returned false, `m.snap` was false, and the
  `!m.snap` rule at the end of `gdn_conv_check` **declined the whole match**.  Measured: the pre-allocation matcher
  (`ggml_cuda_gdn_conv_pattern_at_concat`) read `pattern=0` on **every** CONCAT of the tensor-split graphs, so the conv
  fold registered **no alloc deps at all** there.  The rule is split-specific, and that is why the report only ever
  reproduced under `-sm tensor`: forcing the pre-fix pointer rules on for the `-sm layer` run of the same model reads
  **396** pattern matches, the same 396 the fixed build reads, because a layer split has no Meta buffer to collapse the
  pointers.  The compute-time matcher runs
  on the child's real pointers, took the fold, and the allocator was free to reuse `x`'s block: at `-c 2048`
  `conv_output_raw` and `conv_output_silu` sat at offset 165760, exactly `x`'s, and the kernel's 128-token tiles
  then raced (tile k reads the last three `x` columns of tile k-1, which tile k-1 had already written as `y`).
* **The dep also ended one node too early even where it existed**: the fused kernel reads `x` / `state` while it
  writes the SILU (`conv_out`), so the dep must end at `conv_out`, not at the `SSM_CONV` (`conv_idx`) it elides.
  With the dep at `conv_idx`, `x` is freed before the SILU is allocated and gallocr may hand the SILU's block to
  the very output the kernel is writing.  That half was LATENT under `-sm layer` (the deps were registered and the
  measured layouts never picked that block) and live under the tensor split, where it had no deps to be latent in.

The fix is three parts: a `live` parameter on the conv matcher (**the pre-allocation pass uses no pointer-based
rule at all**; it must be a strict superset of the compute-time matchers, which is exactly what the alloc-deps
contract promises), the dep moved to `conv_out`, and a compute-time decline when `conv_out` still overlaps `x` or
`state` (census line under the existing `GGML_CUDA_CONV_DEBUG`) so a future dep regression costs a launch and not
a wrong answer.  The kernel's `state` also loses `__restrict__`: a snapshot destination may BE the state row (the
accepted in-place read), and `__restrict__` licensed the compiler to sink those three tap loads past the snapshot
stores.  That last hunk is the reporter's.

Measured after: **KLD 0.000000 / same-top-p 100.000 %** on the reporter's command, the conv fold still firing
(`GDN_CONV_DIRECT`, 0 declines), and prefill-logit KLD 0.000000 against `GGML_CUDA_DISABLE_CONV_FUSION=1` at
2-GPU `-sm tensor` ub 2048 (the fold is bit-identical to the chain it replaces, as block 0005 documented).

### #408 -- the MoE down + reduction fold reads the matmul's output in-register and dropped its weight scale

Reproduced on `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL` (the local gemma4 MoE, whose `ffn_down_exps.scale` is a
per-expert vector 0.98..1.02): decode-only perplexity (`llama-perplexity -b 1 -ub 1 -c 512 --chunks 1`, 1 GPU)
read **PPL 1216.5 with the fold against 980.3 without it** -- mean KLD 0.1507, RMS Δp 7.710 %, same-top-p 80.0 %.
A 25 % PPL error that NO text arm can see: the same-seed greedy text happened to survive 96 tokens, which is why
the reporter saw only a hash difference.

Since upstream `a38695013` the weight scale is a matmul OPERAND (`ggml_get_src_scale()`), and the graph applies it
as an in-place post-pass (`ggml_cuda_op_mul_mat_scale`) over the matmul's output.  A fold that consumes that output
**in-register** (this one reads `dst[...]` inside the same launch, `__threadfence()` and all) owes the same operand.
The other arms that read a scaled matmul were already declined by `ggml_cuda_mm_scaled()` (TODO #405); this site was
missed.  The fold now applies it itself (per-tensor broadcast, or per-expert indexed through the RAW routing ids, so
an expert-cache slot remap cannot index the scale by slot), and it DECLINES the per-channel x per-expert form rather
than run without its operand.  Measured after: the two arms' logits are **byte-identical**
(`sha256 18d6698d3eb1...`, `cmp` clean), PPL 1234.09 both, and the fold still serves the node
(`MWR FOLD ffn_moe_down-28 (weight scale: per-expert)`).

The class is closed at the dispatcher too: `ggml_cuda_try_fuse()` returns 0 for a scaled matmul node (the arms that
DO thread the scale are the matmul launchers, not the dispatcher), and the two routed/dense SWIGLU-to-down-MMQ folds,
which elide the down node itself, decline a scaled down.  A model without weight scales never reaches either check;
measured neutral on gemma4 (byte-identical logits with and without the guard, so no arm was dropping a scale there).

### Found on the way: `gate-fusion-alias-copy.sh` was red on a stale oracle (not a delivery change)

Its arm A required the reporter's `GGML_CUDA_DISABLE_MMVQ_MOE_BAND=1` control to read the *unfused chain's* text, and it
reads the fused arm's instead (193 chars `3fab4da87774` against the chain's 194 `dfe59c9c5257`, i.e. the near tie the
gate's own TEXT ORACLE RETIRED paragraph describes).  **Reproduced identically on the pristine r401 build** (`git
checkout 2de7844f7`, same two hashes, same single failure), so it is an oracle that aged, not a regression.  The arm is a
KERNEL-SET switch: against either base its logits read 0.003644 KLD / 96.063 % same-top-p, the magnitude of the gate's
own `-ub 8` reordering control, so no tight arithmetic claim exists for it.  It is now judged by what it can say -- the
text must be coherent (the bug's signature is one repeated character) and A.2 records a second base from the DEFAULT
path and requires the band-off arm to stay inside a kernel-set envelope (0.05 / 90 %).  The tight claim stays where it
belongs: fused vs chain 0.000017 / 100.000 %.  Full gate: PASS.

### The cut

`patches/` regenerated from the canonical chain (19 default blocks, `apply-all.sh` on a clean `81a22ceb7`), the
optional `0100`/`0101` artifacts re-cut against the new default tip, `release.json` = `v18-81a22ceb7-r402`,
**tree `23b72fc8f` / canonical tip `01e546b2d`** (the working-chain tip `015048760` has the same tree; `.tip` records the
one any machine reproduces).  The fork's `rdna-boosts` branch is force-pushed to `01e546b2d` and
`gh api .../branches/rdna-boosts --jq .commit.sha` reads it back.  The GitHub release is published with its assets
(`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`) and both CI workflows are green.  The worker
watcher (`radiance`) built and pushed the ROCm 10.2 image from the tag, and
`scripts/build-containers.sh --verify-only` reads all **6** tags PRESENT at digest `sha256:b4fd37d73821`, every moving
tag carrying this release (issue #364's rule: a push's exit status is not proof).

### Gates (the release record for `v18-81a22ceb7-r402`)

| gate | result |
|---|---|
| `scripts/validate-set.sh` | **GREEN**: fresh-tarball strict apply, tree `23b72fc8f`, per-artifact sha256, both optional artifacts (alone `18505ca95` / `594edcf37`, cumulative `124fcb41`), the Windows/portability lints, credit, block closure (0 violations, CLOSED) and the r401 -> r402 file-set reconciliation (0 unexplained) |
| `scripts/gate-mwr-exact.sh` | **PASS**: 163 folded sites, 123 scaled sites (`(weight scale: per-expert)`), anchors `d6c6f8229956` / `9a4e51a510e7` unmoved, dense inert, host-expert `default == unfused`, `--kld` not passed (the KLD point is below) |
| `scripts/gate-prefill-logits.sh` | **PASS 0.000000 / 100.000 %** on 27B Q8_0 against its recorded base, and **0.000000 / 100.000 %** for Flash-Next at 2 GPU `-sm tensor` ub 2048 against `GGML_CUDA_DISABLE_CONV_FUSION=1` (the conv fold against its own chain; base recorded for future runs) |
| `test-logits-width-probe` (block 10, r183 conv-fold arm) | **fold == no-fold** at P=3584 and P=4096, single GPU *and* 2 GPU `-sm tensor`, on 27B Q8_0 and 35B-A3B Q4_K_M: identical row0/row1 hashes in all 16 cells, `width_purity=PASS` |
| MTP four-axis (Protocol A, 27B Q8_0, 3 devices `-sm tensor`, `-n 3000`, both cache types) | **PASS and byte-identical to the r400 record**: bf16 R `820e827811c2` 42.0 -> 79.8, P `c6585e386608` 41.4 -> 101.9, C `b9b213788728` 41.9 -> 111.9, K `a87c4318b649` 42.2 -> 123.6; q8_0 R `0723dd0e2501` 41.7 -> 80.8, P `8a62c58c1294` 41.4 -> 102.9, C `12f0ab0a2968` 41.7 -> 110.2, K `a87c4318b649` 42.0 -> 123.0; `none == draft-mtp` text IDENTICAL 8/8; acceptance identical to r400 (R 0.53670, P 0.81358 / 0.80888, C 0.86565, K 0.99200), `n_max=3` |
| `gate-gdn-norm-gate.sh` | **PASS** (on == off at -ub 2/4/8/512, journal clean) |
| `gate-glu-inplace.sh` (gate 00, the allocator rules) | **PASS** (unit leg + compute-buffer saving + no token moved) |
| `gate-fusion-alias-copy.sh` | **PASS** after the stale-oracle fix above (fused == anchor `3fab4da87774`, fused vs chain 0.000017 / 100.000 %, band-off inside its envelope, B and C hold the anchor) |
| `gate-optional-build.sh` (gate 47) | **PASS** (2 artifacts, tree `124fcb41` = `release.json.optional_tree`) |
| `check-shlib-symbols.sh` / `check-gen-docs.sh` / `test-backend-ops -o MUL_MAT_ID` | all green (29 libraries resolve; generated docs match at the new tip; the op matrix passes) |
| same-seed coherence anchors | **identical to the r401 build** on 4B dense 3-GPU `-sm tensor` `7e6229b260f6`, Flash-Next 2-GPU `-sm tensor` and 2-GPU `layer` `c377e0725dd5`, 35B-A3B 1 GPU `461ca8cd0e88` |
| `check-offline-tests.sh` (gate 49) | **RED on 3 tests, all pre-existing and already rowed**: `test-quant-type-selection` (`TODO` #414) and both `test-recurrent-state-depth*` Phase C (`TODO` #415).  One finding recorded rather than repeated: #415 asked for a GPU arm to decide defect-vs-skip, and the CUDA build fails it **worse** (79 failures, `n_rs_seq` 1/2/4/8, every arm `ok_moved=0`), so the moved-cell precondition is the defect and a skip is the wrong answer -- `TODO` #415 updated |
| **not run** | `gate-host-pool.sh` / `gate-moe-promise.sh` / `gate-tq.sh` / `gate-hc-fusions.sh` cover paths this change does not touch (the host-expert shape is covered by the MWR gate's arm D, the shlib/docs/op checks are above) |

### Gates

* `scripts/gate-mwr-exact.sh` **gained arm F**: a SCALED down (gemma4 26B-A4B QAT, `SCALED_MODEL`) must read
  `default == unfused`, and the census must name the scale form (`(weight scale: per-expert)`), which is what makes
  the arm non-vacuous -- a scale-free model reads the same text on a fold that drops the scale only when the scale
  is 1.0.  Full run: PASS (163 folded sites, 123 scaled sites, anchors `d6c6f8229956` / `9a4e51a510e7` unmoved).
* `scripts/gate-prefill-logits.sh`: 27B Q8_0 against its recorded base **KLD 0.000000 / top-p 100 %**, and
  Flash-Next 2-GPU `-sm tensor` ub 2048 against `GGML_CUDA_DISABLE_CONV_FUSION=1` **KLD 0.000000 / top-p 100 %**.
* Same-seed greedy text is IDENTICAL to the r401 build on 4B dense (3 GPU `-sm tensor`, `7e6229b260f6`),
  Flash-Next (2 GPU `-sm tensor` and 2 GPU `layer`, `c377e0725dd5`) and 35B-A3B (1 GPU, `461ca8cd0e88`).
* `scripts/validate-set.sh` green; `check-rung-file-sets` reconciles r401 -> r402 with 0 unexplained.

## 261202.001 (release `v18-81a22ceb7-r401`) -- the arch-variant loader is a PROBE, not a search (the union was measured to break); ROCm 7.14.1 retired from the release; the 10.2 images built and pushed from this box

Continues `261201.010` (read it for the link diagnosis and the FA pair narrowing).  Two of its statements are
**corrected here**, and the correction matters: the score-based union it describes does not work.

### The union loader breaks at three libraries -- measured, and the mechanism is the CLOSE

`ggml_backend_load_all_variants()` as written in `261201.010` opened every `libggml-hip-*.so` candidate and kept
the ones whose `ggml_backend_score()` was positive.  In a real 8-arch image that aborts at the first
`FLASH_ATTN_EXT` launch: `ROCm error: invalid device function` / `hipGetLastError`, and the stack names
**`libggml-hip-gfx1201.so`** -- i.e. the correct library calling a kernel the runtime could not bind.

| library set in one process | result |
|---|---|
| gfx1201 alone, or any *pair* (with 1030 / 1100 / 1150 / 1151 / 1200) | works |
| any **three**: {1150,1151,1201}, {1100,1150,1201}, {1100,1102,1201}, {1151,1200,1201} | **fails** |
| 4, 7, 8 libraries | **fails** |

The trigger is the **close**, not the count: `load_backend()` drops a candidate whose score is 0, and closing a
HIP library unregisters its fat binary (upstream's registry refuses to unload a live backend for that reason).
Proof: the same three libraries with **no closes** work -- a DL=OFF build has no `ggml_backend_score` symbol, so
`load_backend` *accepts* it (exposing 0 devices) instead of closing it, and three of those coexist fine.

**The fix is the shape the maintainer asked for: never open what you do not need.**  A new probe library,
`libggml-hip-arch.so`, is built from HIP's *runtime API only* (no kernels, therefore no fat binary to register,
so opening and closing it is free) and exports `ggml_hip_visible_arches()` (C ABI, called through `dlsym`).
`ggml_backend_load_all_variants()` asks it which architectures are visible and then opens **only**
`libggml-hip-<arch>.so` for those.  Measured in the 8-arch image on this box: exactly two `dlopen`s, the probe
and `libggml-hip-gfx1201.so`; the other seven are never touched, `llama-server` answers
`' Paris.\nA. True\nB. False\nAnswer'`, and there are no `invalid device function` / `GGML_ASSERT` / `invalid
kernel file` lines.

Two more things cost a round each and are now in `INVARIANTS.md` r401: the arch filter had to move into the
**device table** (`ggml_cuda_init()` compacts it, so `ggml_cuda_info().device_count` -- the index space the
whole library uses -- only holds served devices; filtering just the registry tripped
`GGML_ASSERT(index < ctx->devices.size())` in `ggml_backend_cuda_reg_get_device`), and the loader runs **before**
llama.cpp installs its ggml log callback, so a `GGML_LOG_*` line there is dropped at every `-lv` -- the "your
GPU is not in this image" message therefore goes to `stderr` directly (it names the arch, e.g.
`no hip backend library for the visible architecture(s) 'gfx1036'` for the 9950X3D's iGPU).

### The arch set is 11 libraries, and one of them was wrongly dropped for an afternoon

`gfx1152` and `gfx1153` (new AMD RDNA3.5 parts) are IN: ROCm 10.2's clang accepts both (`llvm-mc --mcpu` ok) and
`GGML_CUDA_CC_IS_RDNA3_5` covers `0x1152`/`0x1153`, so they take the RDNA3.5 kernel paths.  `gfx1101` (Navi 32)
was excluded earlier in this session on the **wrong** belief that it was not a shipping SKU -- it is the Radeon
RX 7800 XT / RX 7700 XT / PRO W7700 / PRO V710, the maintainer corrected it, and it is back in the same day.
Final set (11): `gfx1030`; `gfx1100` `gfx1101` `gfx1102` `gfx1103`; `gfx1150` `gfx1151` `gfx1152` `gfx1153`;
`gfx1200` `gfx1201`.  The four CDNA parts stay out (the maintainer's decision: no AMD datacenter GPU in the fleet).

**The unpinned multi-GPU arm is CLEAN -- and the "owed assert" was a stale-binary artifact of my own test dir.**
It was reported as owed for an hour: `env -u HIP_VISIBLE_DEVICES llama-cli ...` aborted with
`GGML_ASSERT(index < ctx->devices.size())`, and the backtrace ran `ggml_backend_cuda_buffer_type` -> `load_tensors`
-> `common_params_fit_impl` (`--fit`).  The real cause was that `build-dl/bin/libggml-hip-gfx1201.so` was a COPY
made before the device-table fix; in a `GGML_BACKEND_DL` build the freshly built library is `bin/libggml-hip.so`
and the probe selects the *variant name*, so the instrumented rebuild never loaded.  With a current library:
unpinned, `-sm layer`, 4B Q8_0 -> rc 0, `using device ROCm0/ROCm1/ROCm2` (all three R9700s, 34/34 layers
offloaded, buffers split 1357/1248/1658 MiB), the iGPU excluded with its warning, and the **same text hash** as
the pinned arm.  Lesson recorded because it cost an hour and a wrong `TODO` row: a hand-managed test copy of a
DL backend is stale the moment the tree moves -- copy the fresh `libggml-hip.so`, or hardlink (which is what
`gate-arch-variants.sh` does).
Also owed: the `WORKLOG` day roll-over (this file holds both days for now; the 261201 block moves to
`archive/worklog/WORKLOG-20261201.md` and the index gains its row -- the file's index sits mid-file with
orphaned prose after it, so the move needs care), and the release tag.

### Three libraries open at once is FINE -- it is the CLOSE that breaks (measured 2026-12-02)

The question a 3-architecture box asks ("gfx1151 + gfx1100 + gfx1201 in one machine") is now measured
directly: three *distinct* per-arch libraries, all three opened and **none closed**, run the 4B Q8_0 greedy arm
with `rc=0`, no `invalid device function` and no assert, and the **same text hash** as the one-library arm
(`334147a4b3a3`).  Together with the negative arm of the same night (three opened-and-closed -> `invalid device
function` naming the *correct* library) this pins the failure on the unregister, and it makes the probe design
sufficient: on such a box the probe names all three, all three match, all three are opened, none is rejected.
Honest limit: this box has one GPU, so the two extra modules registered but served no device -- three
architectures each *serving* their own GPU is still the unproven union arm (`gate-arch-variants.sh` arm 5).

### ONE image is published: `full` (the maintainer's ruling, 2026-12-02)

`full`/`light`/`server` shared **8 of their 10 layers** -- compressed: `full` 10.72 GiB, `light` and `server`
10.00 GiB each -- so shipping one costs ~0.72 GiB less than three and removes the "which do I need?" question.
`full` now carries every binary *and* the Python tooling with **`llama-server` as its entrypoint**, so a server
user's invocation is unchanged (`docker run <image> -m model ...`) and anything else is one `--entrypoint` away
(`/app/llama-cli`, or `/app/tools.sh --convert`).  Published **10.67 GiB compressed / 10 layers** (the plain
`libggml-hip.so` that `cp build/bin/*` used to drag in is removed -- 388 MB of dead weight and a second,
never-chosen candidate), digest `sha256:8619e4c4b834` on all six tags, and the pulled image was run here on its
**default** invocation: `docker run ghcr.io/.../rocm-10.2 -m <4B> ...` -> health 200 and
`' Paris.\nA. True\nB. False\nAnswer'`, no kernel errors.  `build-containers.sh` defaults to `--targets full` and the
moving aliases (`rocm-10.2`, `latest`) belong to it; `light`/`server` remain buildable on request but are no
longer published.

### ROCm 7.14.1 is RETIRED (the maintainer's ruling, 2026-12-02)

The published line is **10.2 only**.  A cold image build on the worker paid two full 8-arch compiles per
release and nothing in the delivery needs the older line, so `scripts/build-containers.sh` now defaults to
`--rocm 10.2` (7.14.1 still builds on request, with a NOTE that no release carries it); the watcher passes no
line set, so the tag's own default governs; the old 7.14.1 tags age out of `cleanup-ghcr.py`'s window.
`CONTAINERS.md`, `README.md` and `AGENTS.md` now say 10.2 only, and 10.2 is the toolchain the claims name.

### The recorded tip was the WORKING-CHAIN tip, not the re-cut's (caught by `fork-refresh.sh`)

`release.json.tip` was recorded as `2360427b3` — the tip of `~/llama.cpp`'s working `rdna-boosts` chain, which has
the right tree but is a commit nobody else can reproduce.  That is trap (a) of AGENTS.md's `.tip` rule, walked
into.  `scripts/fork-refresh.sh` applied the set at `.base` and printed the canonical tip, `2de7844f7` (tree
`b9859260b`, the contract), so `release.json` now records that; the images were rebuilt and re-pushed because
their `org.opencontainers.image.revision` label names `RELEASE_TIP` (the label is the whole point of r222's
provenance work), and the release tag was re-pointed at the corrected commit — the flow
`container-watch.sh`'s own notes describe for a tag that lands a trailing record commit.

### The images

Built and pushed **from this box** (never radiance for this): `--targets "full light server"` at 8 arches,
`--rocm 10.2`, from tree `b9859260b` / tip `2360427b3`.  Per-arch library sizes: 256 MB (gfx1030, RDNA2 has no
wave32 band/mma kernels) to 393 MB; a **cold** extra arch is 5m56s (the image's own library timestamps), a
cached one 2-3 s.  `--verify-only` is the proof of publication (a push's exit status is not): it ran inside the
push and read **12/12 tags PRESENT**, every moving tag carrying this release --

| target | manifest digest | tags |
|---|---|---|
| `full` | `sha256:8bdad4ba8cf5` | `full-rocm-10.2`, `-81a22ceb7`, `-v18-81a22ceb7-r401` |
| `light` | `sha256:d6b03351d0db` | `light-rocm-10.2`, `-81a22ceb7`, `-v18-81a22ceb7-r401` |
| `server` | `sha256:60b64bef0ccf` | `server-rocm-10.2`, `-81a22ceb7`, `-v18-81a22ceb7-r401`, `rocm-10.2`, `rocm-10.2-v18-81a22ceb7-r401`, `latest` |

Local images pruned after the push; `cleanup-ghcr.py` deleted 6 versions outside the 7-day window (159
remain).  Both were re-pushed once more after the `.tip` correction below, so the shipped digest is
`sha256:5d4928a8c379` (label `org.opencontainers.image.revision = 2de7844f7`).

**The worker then rebuilt them, and that is the hand-off working as intended.**  Radiance's watcher picked the tag
up on its next poll (`02:40:01 new release v18-81a22ceb7-r401 ... building (attempt 1/3)`, after r400's three
failures had left it parked) and it builds from the TAG's own scripts -- 10.2, 11 arches, the probe loader -- so
its rebuild carries a new `BUILD_DATE`, i.e. the same six tags resolve at a **different** digest afterwards.
`--verify-only` still passes; quote the `-<release>` tag or the `image.version` label (never a bare digest) when
reporting, exactly as r222's provenance note says.

---

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
| 2026-12-01 | 11 | `261201.001-261201.010` | [`WORKLOG-20261201.md`](archive/worklog/WORKLOG-20261201.md) |
| 2026-11-30 | 27 | `261130.001-261130.040` | [`WORKLOG-20261130.md`](archive/worklog/WORKLOG-20261130.md) |
| 2026-11-29 | 41 | `261129.001-261129.040` | [`WORKLOG-20261129.md`](archive/worklog/WORKLOG-20261129.md) |
| 2026-11-28 | 23 | `261128.001-261128.023` | [`WORKLOG-20261128.md`](archive/worklog/WORKLOG-20261128.md) |
| 2026-11-27 | 27 | `261127.001-261127.027` | [`WORKLOG-20261127.md`](archive/worklog/WORKLOG-20261127.md) |
| 2026-11-26 | 10 | `261126.001-261126.010` | [`WORKLOG-20261126.md`](archive/worklog/WORKLOG-20261126.md) |
| 2026-11-25 | 16 | `261125.001-261125.016` | [`WORKLOG-20261125.md`](archive/worklog/WORKLOG-20261125.md) |
| 2026-11-24 | 17 | `261124.001-261124.017` | [`WORKLOG-20261124.md`](archive/worklog/WORKLOG-20261124.md) |
| 2026-11-23 | 27 | `261123.001-261123.027` | [`WORKLOG-20261123.md`](archive/worklog/WORKLOG-20261123.md) |
| 2026-11-22 | 40 | `261122.001-261122.040` | [`WORKLOG-20261122.md`](archive/worklog/WORKLOG-20261122.md) |
| 2026-11-21 | 22 | `261121.001-261121.022` | [`WORKLOG-20261121.md`](archive/worklog/WORKLOG-20261121.md) |
| 2026-11-20 | 7 | `261120.001-261120.007` | [`WORKLOG-20261120.md`](archive/worklog/WORKLOG-20261120.md) |
| 2026-11-19 | 8 | `261119.001-261119.008` | [`WORKLOG-20261119.md`](archive/worklog/WORKLOG-20261119.md) |
| 2026-11-18 | 12 | `261118.001-261118.012` | [`WORKLOG-20261118.md`](archive/worklog/WORKLOG-20261118.md) |
| 2026-11-17 | 9 | `261117.001-261117.009` | [`WORKLOG-20261117.md`](archive/worklog/WORKLOG-20261117.md) |
| 2026-11-16 | 8 | `261116.001-261116.008` | [`WORKLOG-20261116.md`](archive/worklog/WORKLOG-20261116.md) |
| 2026-11-15 | 9 | `261115.001-261115.010 (9; .003 absent)` | [`WORKLOG-20261115.md`](archive/worklog/WORKLOG-20261115.md) |
| 2026-11-14 | 10 | `261114.001-261114.010` | [`WORKLOG-20261114.md`](archive/worklog/WORKLOG-20261114.md) |
| 2026-11-13 | 16 | `261113.001-261113.016` | [`WORKLOG-20261113.md`](archive/worklog/WORKLOG-20261113.md) |
| 2026-11-12 | 10 | `261112.001-261112.010` | [`WORKLOG-20261112.md`](archive/worklog/WORKLOG-20261112.md) |
| 2026-11-11 | 37 | `261111.001-261111.037` | [`WORKLOG-20261111.md`](archive/worklog/WORKLOG-20261111.md) |
| 2026-11-10 | 14 | `261110.001-261110.014` | [`WORKLOG-20261110.md`](archive/worklog/WORKLOG-20261110.md) |
| 2026-11-09 | 12 | `261109.001-261109.012` | [`WORKLOG-20261109.md`](archive/worklog/WORKLOG-20261109.md) |
| 2026-11-08 | 17 | `261108.001-261108.017` | [`WORKLOG-20261108.md`](archive/worklog/WORKLOG-20261108.md) |
| 2026-11-07 | 14 | `261107.001-261107.014` | [`WORKLOG-20261107.md`](archive/worklog/WORKLOG-20261107.md) |
| 2026-11-06 | 22 | `261106.001-261106.022` | [`WORKLOG-20261106.md`](archive/worklog/WORKLOG-20261106.md) |
| 2026-11-05 | 20 | `261105.001-261105.020` | [`WORKLOG-20261105.md`](archive/worklog/WORKLOG-20261105.md) |
| 2026-11-04 | 8 | `261104.001-261104.008` | [`WORKLOG-20261104.md`](archive/worklog/WORKLOG-20261104.md) |
| 2026-11-03 | 15 | `261103.001-261103.015` | [`WORKLOG-20261103.md`](archive/worklog/WORKLOG-20261103.md) |
| 2026-11-02 | 22 | `261102.001-261102.020` | [`WORKLOG-20261102.md`](archive/worklog/WORKLOG-20261102.md) |
| 2026-11-01 | 20 | `261101.001-261101.021 (20; .006 absent)` | [`WORKLOG-20261101.md`](archive/worklog/WORKLOG-20261101.md) |
| 2026-10-31 | 16 | `261031.001-261031.016` | [`WORKLOG-20261031.md`](archive/worklog/WORKLOG-20261031.md) |
| 2026-10-30 | 9 | `261030.001-261030.009` | [`WORKLOG-20261030.md`](archive/worklog/WORKLOG-20261030.md) |
| 2026-10-29 | 8 | `261029.001-261029.008` | [`WORKLOG-20261029.md`](archive/worklog/WORKLOG-20261029.md) |
| 2026-10-28 | 14 | `261028.001-261028.014` | [`WORKLOG-20261028.md`](archive/worklog/WORKLOG-20261028.md) |
| 2026-10-27 | 11 | `261027.001-261027.011` | [`WORKLOG-20261027.md`](archive/worklog/WORKLOG-20261027.md) |
| 2026-10-26 | 8 | `261026.001-261026.008` | [`WORKLOG-20261026.md`](archive/worklog/WORKLOG-20261026.md) |
| 2026-10-25 | 17 | `261025.001-261025.017` | [`WORKLOG-20261025.md`](archive/worklog/WORKLOG-20261025.md) |
| 2026-10-24 | 12 | `261024.001-261024.012` | [`WORKLOG-20261024.md`](archive/worklog/WORKLOG-20261024.md) |
| 2026-10-23 | 6 | `261023.001-261023.006` | [`WORKLOG-20261023.md`](archive/worklog/WORKLOG-20261023.md) |
| 2026-10-22 | 12 | `261022.001-261022.012` | [`WORKLOG-20261022.md`](archive/worklog/WORKLOG-20261022.md) |
| 2026-10-21 | 16 | `261021.001-261021.016` | [`WORKLOG-20261021.md`](archive/worklog/WORKLOG-20261021.md) |
| 2026-10-20 | 15 | `261020.001-261020.015` | [`WORKLOG-20261020.md`](archive/worklog/WORKLOG-20261020.md) |
| 2026-10-19 | 15 | `261019.001-261019.015` | [`WORKLOG-20261019.md`](archive/worklog/WORKLOG-20261019.md) |
| 2026-10-18 | 10 | `261018.001-261018.010` | [`WORKLOG-20261018.md`](archive/worklog/WORKLOG-20261018.md) |
| 2026-10-17 | 8 | `261017.001-261017.008` | [`WORKLOG-20261017.md`](archive/worklog/WORKLOG-20261017.md) |
| 2026-10-16 | 12 | `261016.001-261016.012` | [`WORKLOG-20261016.md`](archive/worklog/WORKLOG-20261016.md) |
| 2026-10-15 | 6 | `261015.001-261015.006` | [`WORKLOG-20261015.md`](archive/worklog/WORKLOG-20261015.md) |
| 2026-10-14 | 8 | `261014.001-261014.008` | [`WORKLOG-20261014.md`](archive/worklog/WORKLOG-20261014.md) |
| 2026-10-13 | 7 | `261013.001-261013.007` | [`WORKLOG-20261013.md`](archive/worklog/WORKLOG-20261013.md) |
| 2026-10-12 | 7 | `261012.001-261012.007` | [`WORKLOG-20261012.md`](archive/worklog/WORKLOG-20261012.md) |
| 2026-10-11 | 18 | `261011.001-261011.018` | [`WORKLOG-20261011.md`](archive/worklog/WORKLOG-20261011.md) |
| 2026-10-10 | 4 | `261010.001-261010.004` | [`WORKLOG-20261010.md`](archive/worklog/WORKLOG-20261010.md) |
| 2026-10-09 | 3 | `261009.001-261009.003` | [`WORKLOG-20261009.md`](archive/worklog/WORKLOG-20261009.md) |
| 2026-10-08 | 10 | `261008.001-261008.010` | [`WORKLOG-20261008.md`](archive/worklog/WORKLOG-20261008.md) |
| 2026-10-07 | 9 | `261007.001-261007.009` | [`WORKLOG-20261007.md`](archive/worklog/WORKLOG-20261007.md) |
| 2026-10-06 | 7 | `261006.001-261006.007` | [`WORKLOG-20261006.md`](archive/worklog/WORKLOG-20261006.md) |
| 2026-10-05 | 16 | `261005.001-261005.016` | [`WORKLOG-20261005.md`](archive/worklog/WORKLOG-20261005.md) |
| 2026-10-04 | 8 | `261004.001-261004.008` | [`WORKLOG-20261004.md`](archive/worklog/WORKLOG-20261004.md) |
| 2026-10-03 | 2 | `261003.001-261003.002` | [`WORKLOG-20261003.md`](archive/worklog/WORKLOG-20261003.md) |
| 2026-10-02 | 8 | `261002.001-261002.008` | [`WORKLOG-20261002.md`](archive/worklog/WORKLOG-20261002.md) |
| 2026-10-01 | 1 | `261001.001-261001.001` | [`WORKLOG-20261001.md`](archive/worklog/WORKLOG-20261001.md) |
| 2026-09-30 | 3 | `260930.001-260930.003` | [`WORKLOG-20260930.md`](archive/worklog/WORKLOG-20260930.md) |
| 2026-09-29 | 5 | `260929.001-260929.005` | [`WORKLOG-20260929.md`](archive/worklog/WORKLOG-20260929.md) |
| 2026-09-28 | 6 | `260928.001-260928.006` | [`WORKLOG-20260928.md`](archive/worklog/WORKLOG-20260928.md) |
| 2026-09-27 | 6 | `260927.001-260927.006` | [`WORKLOG-20260927.md`](archive/worklog/WORKLOG-20260927.md) |
| 2026-09-26 | 4 | `260926.001-260926.004` | [`WORKLOG-20260926.md`](archive/worklog/WORKLOG-20260926.md) |
| 2026-09-25 | 9 | `260925.001-260925.009` | [`WORKLOG-20260925.md`](archive/worklog/WORKLOG-20260925.md) |
| 2026-09-24 | 1 | `260924.001-260924.001` | [`WORKLOG-20260924.md`](archive/worklog/WORKLOG-20260924.md) |
| 2026-09-22 | 3 | `260922.001-260922.003` | [`WORKLOG-20260922.md`](archive/worklog/WORKLOG-20260922.md) |
| 2026-09-21 | 12 | `260921.001-260921.012` | [`WORKLOG-20260921.md`](archive/worklog/WORKLOG-20260921.md) |
| 2026-09-20 | 2 | `260920.001-260920.002` | [`WORKLOG-20260920.md`](archive/worklog/WORKLOG-20260920.md) |
| 2026-09-19 | 3 | `260919.001-260919.003` | [`WORKLOG-20260919.md`](archive/worklog/WORKLOG-20260919.md) |
| 2026-09-18 | 7 | `260918.001-260918.007` | [`WORKLOG-20260918.md`](archive/worklog/WORKLOG-20260918.md) |
| 2026-09-17 | 2 | `260917.001-260917.002` | [`WORKLOG-20260917.md`](archive/worklog/WORKLOG-20260917.md) |
| 2026-09-16 | 2 | `260916.001-260916.002` | [`WORKLOG-20260916.md`](archive/worklog/WORKLOG-20260916.md) |
| 2026-09-15 | 7 | `260915.001-260915.007` | [`WORKLOG-20260915.md`](archive/worklog/WORKLOG-20260915.md) |
| 2026-09-14 | 2 | `260914.001-260914.002` | [`WORKLOG-20260914.md`](archive/worklog/WORKLOG-20260914.md) |
| 2026-09-13 | 7 | `260913.001-260913.007` | [`WORKLOG-20260913.md`](archive/worklog/WORKLOG-20260913.md) |
| 2026-09-12 | 17 | `260912.001-260912.017` | [`WORKLOG-20260912.md`](archive/worklog/WORKLOG-20260912.md) |
| 2026-09-11 | 11 | `260911.001-260911.011` | [`WORKLOG-20260911.md`](archive/worklog/WORKLOG-20260911.md) |

**Follow-up the same day (261128.002, docs/CI).**  The release note's block range was hardcoded `0000-0015` in
`.github/workflows/release.yml` and had been wrong since r356 (blocks `0016`/`0017` shipped while every release note
said otherwise); it is DERIVED from `n_blocks` now, and this tag's published body was corrected by hand to
`0000-0017`.  Found while reading the r375 release page.

**And one wording nit in r375's own code comment, for the next cut** (not worth a revision on its own):
`ggml-backend.cpp`'s measured-rule note says "a ratio near 1 on RDMA-class links and on the x8 box, against ~9 on
the reporter's PCIe 3.0 x16 box".  "RDMA-class" is the wrong term for a PCIe link and the ~9 is INFERRED from his
gather being 38 % faster, not measured; the honest form is "a ratio near 1 on our PCIe5 links ... against a value
well above 2 (his gather wins by 38 %, so the fill must move several times what it reads)".  `INVARIANTS.md` and
`ENVIRONMENT.md` already say it that way.
