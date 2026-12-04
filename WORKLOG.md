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

## 261203.016 (r420) -- release: temporary block `0301` (the Qwen4 model family, upstream PR #33626) joins the default set

`release.json` is now `v18-81a22ceb7-r420`: the base is **unchanged** (`81a22ceb7`, no re-base in this release),
**18 official blocks + 2 temporary = 20 default patches**, canonical tip `1e839d213`, tree `687f847924a6`, optional
`n_optional` 2 with `optional_tree` `9cc9e21ce5`.  The only delivery change is the new `03xx` block.

**Why a block and why TEMPORARY.**  The fork point (2026-11-30) predates upstream's merge of PR #33626
(`74e7f4465`, 2026-12-03), so the set **could not load a Qwen4 checkpoint at all**: the r419 tip dies at
`error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'` on `Qwen4-35B-A3B-Q8_0`
(`tokenizer.ggml.pre = "qwen4"`, `block_count` 41, 256 experts).  A weekly re-base was not an option for this model,
so it goes in as `0301` -- in the default apply, not counted in `v<N>`, **deleted at the next re-base**, where
upstream carries all of it.  Removal is `rm patches/0301-*.patch` plus a re-cut, with nothing to unwind
(`TODO` #426).

**The back-port.**  `cherry-pick -n` of the squashed upstream commit onto the r419 tree: 8 of 9 files 3-way merge,
and only `src/models/qwen4exp.cpp` conflicts, because block `0010` restructures that file into a model class with
sequence parallelism and a shared-loop MTP head.  Two adaptations: the dense (`n_expert == 0`) branch **falls
through to the MTP head** instead of returning early (upstream creates the nextn tensors outside its `load_block`,
so upstream's `return` is safe there and would silently drop the head here), and `n_ff_exp` keeps this tree's
`std::max<int64_t>(n_expert_used, 1)` guard.  The commit is **authored by the PR's author** (`Xuan-Son Nguyen
<son@huggingface.co>`) with upstream's three `Co-authored-by:` trailers preserved -- the block is whole-cloth their
work and `CONTRIBUTORS.md` carries the `author` row.

**The re-cut found a pre-existing record defect, and it is fixed here.**  `scripts/make-patches.sh` re-exported
every block from the canonical chain and blocks `0004`-`0300` came back with a different `From <sha>` header: the
shipped patch files had been exported from a *working* chain (its `0300` was `6a8b23fde`), not from the canonical
one whose tip is `release.json.tip`.  Trees and `git am` were unaffected (the mbox `From` line is not the author),
which is why nothing had ever noticed.  The set is re-cut from a canonical apply -- fresh clone at the base, one
`git am` per block -- whose `From` headers now all name the chain that `.tip` records.  The `Subject: [PATCH n/19]`
series totals also move to `n/20`; both changes are why every patch's sha256 moved, and `make-release.sh`
refreshed them.

**Validated (ROCm 10.2, gfx1201, 1 x R9700, `-ngl 99 -ncmoe 40`).**  Strict `git am` from a fresh clone at the base
reproduces tree `687f847924a6` and tip `1e839d213` (twice, independently); the `all` build is clean;
`test-chat` reads **all tests passed**, including the 145 new Qwen4 template cases; the 35B-A3B **loads and
generates** (77.9 / 55.2 t/s prompt/gen) where the r419 tip cannot load; two same-seed greedy runs are
byte-identical (226 chars, `sha=51c2fa2b7338`); the MTP draft head (`-md mtp-Qwen4-35B-A3B-Q8_0.gguf`) loads and
generates (53.6 / 40.1 t/s); **neutrality** on Qwen3.5-4B Q8_0 is byte-identical against the release tip (147
chars, `sha=b065f37593b3`, both arms `ROCBLAS_USE_HIPBLASLT=0`); `check-gpu-faults.sh` is clean over every arm;
`validate-set.sh` is green on the re-cut set (closure **0**, rung reconciliation 0 unexplained, credit 29 handles
/ 0 debt).

**Gate 49 (offline ctests) on a CPU-only build of both trees -- and the findings, reported before the tag:**
`test-quant-type-selection` fails (`Qwen3.6-27B 13/33`, `expected q2_K got q4_K` on `attn_qkv`) and
`test-llama-context` fails (`rollback` 6, `replay` 6 of 154, `models: 148 passed, 6 failed`).  **Both are
pre-existing and recorded, not this block:** the r419 tree without `0301` reads the identical counts, and the
`rollback`/`replay` `nmse` moves run to run on the same binary (0.025306 then 0.000636) -- that is `TODO` #425's
load-dependent near-tie, and `TODO` #414 is the other.  Neither is exempted by `check-offline-tests.sh` and
neither is new, so r420 ships gate 49 in the same state r419 did; #425's row now carries this reproduction.

**CORRECTION (same session, before the push): the expert-cache floor WARN is NOT new and NOT a finding.**  An
earlier cut of this entry called it "the first shape here" to print
`alloc_all_locked: auto arena … is below the floor`.  That is wrong: `archive/work/first-prefill-latency/
server-prof.log` carries the same line (5355.4 MiB against a 7366.5 MiB floor, `_MIN_RES_PCT=18` of 40925.0 MiB
host experts), so the condition predates this release and is a normal consequence of the sizing rule.  What it
means: the floor is **18 % of the routed expert bytes that went to host memory**, and `-ncmoe 40` is what puts
those 32640 MiB there -- so the floor scales with the host-resident expert set (5875.2 MiB) while the arena is
whatever the card's spare VRAM buys (5482.5 MiB: free minus reserve minus aux, divided by bytes-per-expert).  A
smaller model in host memory *lowers* the floor, so the two numbers are not comparable across models by size.
The run is correct (the cache keeps its small arena; the log's own note says the early `moe_cache_preflight` is
where a disable belongs, and this is the late branch), and nothing is owed.  Nothing for `TODO`.

**`check-shlib-symbols.sh` (the pre-tag row) found an ORPHAN, not a defect.**  On the long-lived scratch build it
flagged `libllama.so.1.0.0` with 3 undefined delivery symbols (`ggml_backend_dev_slab_aux_floor`,
`ggml_backend_sched_disable_staged_transport`, `ggml_backend_dev_slab_compute_aux`).  That file is a **stale
leftover from a Nov 29 mid-state build**: the current SONAME is `libllama.so.1` -> `libllama.so.1.1.0`, nothing
`DT_NEEDED`s `1.0.0`, and the same-named stale file in the canonical r419 build resolves clean.  Removing the
orphan makes the check pass over all 23 libraries on the r420 tree.  Worth knowing for the next release: a SONAME
bump leaves the old versioned `.so` in `bin/`, and a build dir that has been switched through many states keeps
one -- `check-shlib-symbols.sh` reports it as a failure, and `~/bin/build-llama-rocm clean` is the cure.

**Owed (also `TODO` #426 and the block's `patches/README.md` note).**  The dense (`n_expert == 0`) Qwen4 FFN path
has no file on this box -- it is ported, read and never executed; `reasoning_effort: "off"` reached no gate arm;
and the fork's `rdna-boosts` branch refresh (`scripts/fork-refresh.sh`, which is what makes `.tip` true) plus the
container images are the release-time actions after the push.

## 261203.015 -- Qwen4 (upstream PR #33626) staged as temporary block `0301`, held for the r420 re-base

**Superseded the same session by 261203.016, which promoted it:** `beta/qwen4-pr33626/` no longer exists (it was
promoted to `patches/0301-*.patch` and deleted, no stub), so the `beta/` paths below are where the work was done,
not where it is.

**No delivery change yet.**  `patches/`, `release.json`, `rdna-boosts-all.patch` and the fork are untouched: the
block has to be cut against the tree r420 produces (the r420 release is being cut on another box), so the
candidate sits in `beta/qwen4-pr33626/` cut against **r419** and the promotion is a separate, mechanical pass.
`beta/` is a file a check reads, so `scripts/validate-set.sh` was run and is green on the unmodified set.

**Why a block at all.**  The delivery's fork point (`81a22ceb7`, 2026-11-30) predates the upstream merge
(`74e7f4465`, 2026-12-03), so the set **cannot load a Qwen4 checkpoint**: the release tip fails at
`error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'` on
`Qwen4-35B-A3B-Q8_0` (the user's first Qwen4 model, `tokenizer.ggml.pre = "qwen4"`, `block_count` 41,
256 experts).  Waiting for the weekly re-base is not acceptable for this model, so it goes in as a `03xx`
**temporary** block -- in the default apply, not counted in `v<N>`, and deleted at the next re-base, which is
exactly its useful lifetime because upstream then carries all of it.  Removal later is
`rm patches/0301-*.patch` plus a re-cut, with nothing to unwind.

**The back-port.**  `git cherry-pick -n` of the squashed upstream commit onto the r419 tree: 8 of 9 files 3-way
merge cleanly, and only `src/models/qwen4exp.cpp` conflicts, because block `0010` restructures that file into a
model class with sequence parallelism and a shared-loop MTP head.  Two adaptations there, both recorded in the
commit message: the dense (`n_expert == 0`) branch **falls through to the MTP head** instead of returning early
(upstream creates the nextn tensors outside its `load_block`, so upstream's `return` is safe there and would
silently drop the head here), and `n_ff_exp` keeps this tree's `std::max<int64_t>(n_expert_used, 1)` guard.  The
commit is **authored by the PR's author** with upstream's `Co-authored-by:` trailers preserved (the block is
whole-cloth their work); the patch is sha256 `7cf2c284…e2bb4125`, 9 files, +462/−17, producing tree
**`687f847924a6`**.

**Validated here (r419 tree + the candidate, ROCm 10.2, gfx1201, 1 x R9700, `-ngl 99 -ncmoe 40`).**  Strict
`git am` from a fresh clone at `release.json.base` through `scripts/apply-all.sh --include-beta` reproduces the
recorded tree; the `all` build is clean; `test-chat` reads **all tests passed** including the 145 new Qwen4
cases; the 35B-A3B **loads and generates** (77.9 / 55.2 t/s prompt/gen) where the release tip cannot load it;
two same-seed greedy runs are byte-identical (226 chars, `sha=51c2fa2b7338`); the MTP draft head loads and
generates (53.6 / 40.1 t/s); the **neutrality** arm is byte-identical against the release tip on
Qwen3.5-4B Q8_0 (147 chars, `sha=b065f37593b3`, both with `ROCBLAS_USE_HIPBLASLT=0`); and
`check-gpu-faults.sh` is clean over every arm.

**Owed, none blocking** (also in the candidate's `README.md`): the dense path is untested (no dense Qwen4 file
here -- only the MoE path is exercised), `reasoning_effort: "off"` is ported but not reached by any arm, and the
promotion pass owes `validate-set.sh` + `gate-optional-build.sh` (47) + `check-offline-tests.sh` (49) on the
re-cut tree plus the `CONTRIBUTORS.md` row, the `patches/README.md` `0301` section, and the "`beta/` is EMPTY"
one-liners in `AGENTS.md` and `patches/README.md`.

**One delivery-side observation, not the overlay's:** every load prints `alloc_all_locked: auto arena 5482.5 MiB
is below the floor (5875.2 MiB …)`.  **This is pre-existing and expected, not a finding** -- see the correction in
261203.016: the floor is 18 % of the host-resident expert bytes (`-ncmoe 40` is what makes that set 32640 MiB) and
the arena is the card's spare VRAM, so the two numbers move independently.

## 261203.014 -- five finished `wip/` campaigns archived in one pass, with the index and every live pointer moved with them

**No delivery change.**  `patches/`, `release.json`, `rdna-boosts-all.patch`, `optional/` and the fork are
untouched: this is a record-and-index pass, so the coherence gate is not owed, and `validate-set.sh` was run
anyway (green on the unmodified set: 19 default blocks, applied tree `d8332fad3`, closure 0) because
`patches/README.md` and two `patches/*.tsv` comments are files a check reads (`AGENTS.md`, *Verify*).

**Archived (each with a dated closure banner at the top of its `README.md`, and no stub left behind):**

* `wip/expert-transfer-engine/` -> `archive/work/expert-transfer-engine/` -- the transport question is answered
  (bytes and first-completion latency, not the engine); its remaining lever was the arena-sizing policy, which
  went to `bimodal-slab/`'s promoted S (block `0009` at r292).  Both parked patches stay as evidence, and
  `TODO` #273's arena-sizing framing is the only live thread.
* `wip/patch-restructure/` -> `archive/work/patch-restructure/` -- the restructure itself, shipped as the 19
  LAYER blocks of `v18-919794500-r383`; the checker it wrote is `scripts/check-block-closure.py`
  (validate-set check 11) and `LAYER-MAP.md` §7 is the block-numbering decision `AGENTS.md` and
  `patches/README.md` cite.
* `wip/upstream-rebase-261129/` -> `archive/work/upstream-rebase-261129/` -- parked after R08 (the blocks are
  not dependency-closed) and its branches were deleted on 2026-11-30; kept for its trap lists and its measured
  mechanism facts only.
* `wip/upstream-rebase-261130/` -> `archive/work/upstream-rebase-261130/` -- the ping-pong ladder carried the
  `carry` oracle to `A262`, and the r400 re-cut then produced the artifact the ladder existed for
  (`v18-81a22ceb7-r400`); the `LEDGER`/`DECISIONS`/`TRAPS`/`recut-tools` record is what survives.
* `wip/upstream-rebase-r383-restructured/` -> `archive/work/upstream-rebase-r383-restructured/` -- closed
  **unstarted**: it was written to consume the restructured set and was superseded by the 261130 climb.

**Corrected in the same session: `prefill-decode-arms/` was archived with them and put back.**  The first cut
of this pass moved the frozen r382 artifact to `archive/work/prefill-decode-arms/artifact-r382/` (a
subdirectory, because `archive/work/prefill-decode-arms/` already held the r346 promotion record) and moved
every live pointer with it.  The maintainer's correction the same day: it is **frozen, not finished** -- it is
the artifact `prefill-decode-arms-v2/` re-ports from -- so it returned to `wip/prefill-decode-arms/` byte for
byte, its `README.md`/`BETA-TESTING.md`/patch untouched, and every pointer that had been moved for it went back
with it (`AGENTS.md`, `MANIFESTS.md`, `patches/README.md`, `TODO.md`, `ENVIRONMENT.md` §23,
`GREEDY-PURITY.md`, `beta/README.md`, `wip/prefill-decode-arms-v2/`).  Its `CAMPAIGNS.md` row is back in the
open table and the archive block now names five campaigns and says why this one stays.

**The index.**  `wip/CAMPAIGNS.md` loses the four table rows for the archived campaigns and gains one dated
archive block at the top naming what closed each of them; the open table is 16 rows for the 16 `wip/`
directories.  The pass also found and removed a **pre-existing index defect**: the promoted
`flash-next-prefill` row's start line had been deleted at r369 while three continuation lines (its
`HANDOVER-session8` tail) were left in the table as dead text with no row -- the same class the promotion note
itself was supposed to replace.

**The pointers.**  A campaign that moves must not leave the live docs pointing at a directory that no longer
exists, so every *current-state* reference follows it: `AGENTS.md` (the LAYER rule's `LAYER-MAP` cite),
`MANIFESTS.md` (apply-order note), `patches/README.md` (the LAYER rule, `FOUNDATIONS.md`, the re-cut
instrument), `TODO.md` (#273, #403, #410, #422 and #423's re-entry), `GREEDY-PURITY.md`'s block-17 naming note,
`scripts/gate-graph-opt-streams.sh`'s header, `patches/BLOCK-CLOSURE-ALLOW.tsv` and
`patches/FILE-SET-RETIREMENTS.tsv` comments, and `wip/bimodal-slab/README.md` (four cites).  Three
`beta/README.md` links that had been broken since its last candidate left (r383) were repaired to the archived
campaign they describe, and the artifact that was briefly moved was put back with its own references.

**What keeps its old path, on purpose.**  Every *dated* record -- `archive/worklog/`, `archive/docs/`,
`archive/work/<other campaigns>/`, and the dated `rNN` entries in `INVARIANTS.md` -- keeps the `wip/` path it
was written with, per `AGENTS.md`'s move rule; a `wip/` path in a record older than this entry is a historical
location, not a missing directory.  The two `wip/expert-transfer-engine/0002` mentions inside block `0001`'s and
block `0016`'s shipped source comments are delivery code and were not touched by a record pass.

**Findings for the maintainer, none of them a block decision.**  (a) `upstream-rebase-r383-restructured/` never
executed a single step, so its banner says "closed unstarted" rather than claiming work that did not happen.
(b) `TODO` #273, #403, #410 and #422 stay open: archiving a campaign does not close a forward-looking row, and
each now cites the archived path.  (c) `archive/work/prefill-decode-arms/` remains the r346 promotion record
alone, and `wip/prefill-decode-arms/` remains the frozen artifact -- the two are different things with the same
name, which is why the mistaken move needed a subdirectory and why the correction is worth reading before any
future pass repeats it.

## 261203.013 — r419 published: tag, both CI runs green, the fork tip read back, and the container images still in the worker's hands

**Published.**  `v18-81a22ceb7-r419` is an annotated tag on `4aa23c30`, and `main` moved `125fdab8..4aa23c30`.  CI at
the tag: **Release patch set green**, **Validate delivery set green**.  The fork's `rdna-boosts` was re-cut and
force-pushed (`4fae68c61...e5406151c`), and its tip reads back through the API as
`e5406151ca136800969c771de84f5e7efd7cd5b0` — the value in `release.json.tip`, with tree `d8332fad3`.

**The `.tip` trap bit once, and it was caught before the release stood.**  The first cut of this release recorded
`6a8b23fde` — the *working chain* tip in `~/llama.cpp`, which carries the same tree — instead of the commit a fresh
`apply-all.sh` produces from the patches.  `fork-refresh.sh` prints the canonical value on every run and reported the
mismatch, so a second commit records `e5406151c` and moves the tag onto it; the tree, the optional trees and every
artifact hash were already correct and did not change.  This is trap (a) of `AGENTS.md`'s `.tip` rule, hit in the one
session that has the rule in front of it — the script's own check is what makes it recoverable in minutes.

**Gates run on this box (gfx1151, ROCm 10.2), on the published tree.**  `validate-set.sh` green end to end;
`gate-optional-build.sh` **PASS** (the cumulative optional tree builds, 2 artifacts, `8299f9b56`); `check-credit.sh`
green; `check-shlib-symbols.sh` **24/24** libraries resolve on the re-cut branch; `gate-prefill-logits.sh` **PASS**
(0.000000 / 99.990 %) against the canonical 27B `gfx1151` base recorded earlier in this session (this arch had none —
see 261203.012); `test-logits-width-probe` **PASS, worst 0**; `test-recurrent-state-depth` Phase A **1..7**;
`gate-spec-purity.sh --devices 0` **PASS**; `test-backend-ops -o MUL_MAT -p type_a=q8_0` **124/124**.

**The maintainer's ruling (2026-12-03): the `GGML_CUDA_CC_IS_RDNA3_5` guard is trusted as it stands.**  The
gfx1201/gfx1100 *no-movement* run that 261203.012 filed as "owed" is **not owed and gets no `TODO` row**: the guard has
a long record of holding, a broken one would show up everywhere at once, and the reachability argument (the branch is
entered only under `GGML_CUDA_CC_IS_RDNA3_5(cc)`, so the other arches' dispatch answer cannot change) stands on its own.
261203.012's wording is left as written — it records what the session knew before the ruling.

**`TODO` housekeeping.**  `#424` is retired into this release (`WORKLOG.md` 261203.012) and left both the table and the
detail sections.  The open-list table itself is re-joined: a blank line had split it in two (`#418` and after were
rendering outside the table), so it is now one contiguous, handle-ordered table again, and a blank line separates it
from `## Handle numbering`.  Ten rows (`#361`, `#379`, `#384`, `#387`, `#388`, `#390`, `#394`, `#395`, `#417`, `#425`)
still have no `## NNN.` detail section, which this file's own rule asks for; they are left for whoever owns those items
rather than written from memory here.

**Owed (the worker's).**  The r419 image tags do not resolve yet — `build-containers.sh --verify-only` at publish time
read `full-rocm-10.2-v18-81a22ceb7-r419` and `rocm-10.2-v18-81a22ceb7-r419` **MISSING** (4/6 present, and the tags that
do resolve still carry the r418 image).  That is the off-host worker's job (`scripts/container-watch.sh` on
`radiance`), it is building r418 and this release in sequence, and the check to re-run is the same `--verify-only` — the
same open item r417 and r418 recorded.

## 261203.012 (release `v18-81a22ceb7-r419`) — `TODO` #424 closed: gfx1151's plain decode was width-dependent because upstream's RDNA3_5 dense Q8_0 MMVQ gate stops at 6 columns, and the band is a family contract

**It was one upstream line, and the campaign's suspects were all innocent.**  `archive/work/gfx1151-width-purity/` (the campaign just closed) predicted
the decode-band matmul family, the GDN launcher's `nsm`-keyed `num_warps` shrink, the FA tile band or a per-arch
dispatch table.  It is none of them: `ggml_cuda_should_use_mmvq()` in `ggml/src/ggml-cuda/mmvq.cu` carried
`if (GGML_CUDA_CC_IS_RDNA3_5(cc)) { switch (type) { case GGML_TYPE_Q8_0: return ne11 <= 6; ... } }` — upstream
`c7518dbec` (PR #32308, "tuned on Radeon 8060S"), present in the **release base**.  So on gfx1151 (and only there: no
other arch has that row) a Q8_0 dense weight ran `mul_mat_vec_q` at 1..6 columns and `mul_mat_q` from 7, two different
K-split accumulation orders.  The 6-vs-7 boundary the campaign measured was a literal `<= 6`.  Found by grepping every
width predicate for the exact boundary (`grep -n "> 6\|>= 7\|<= 7\|< 7"`), not by a census: the census was the
planned instrument, and the static predicate plus a one-line A/B is stronger evidence than any kernel trace.

**The fix, and why it is a fix and not a relaxation.**  Block `0003` now returns `ne11 <= MMVQ_MAX_BATCH_SIZE` for
RDNA3_5 too — the band `W = 1..8` resolves to one family, with a comment saying why a tuning win at a narrow width
must go in a band-uniform knob (`nwarps`, `rows_per_block`) instead of the boundary.  `GREEDY-PURITY.md` §118 carries
the rule; `INVARIANTS.md` r419 the facts.

**Measured on `ssh halo` (gfx1151, ROCm 10.2), one build, two library variants that differ only in that predicate**
(so every A/B below is same-binary, box idle):

| arm | probe 4B Q8_0 (P=1024 flat / boundary) | 27B Q8_0 | 35B-A3B Q8_0 | Phase A pass band |
|---|---|---|---|---|
| pre-fix | FAIL **1.01122** / **0.188655** | FAIL 2.5443 / 0.205616 | FAIL 0.796055 / 0.532269 | `n_rs_seq` 1..5 (92 failures) |
| fixed | **PASS 0 / 0** | **PASS 0 / 0** | **PASS 0 / 0** | **1..7** (80 failures, fails from 8) |

4B probe PASS at P=8 / 32 / 1024 / 3584, flat **and** the 256-cell boundary, one row-0 hash per arm (flat P=1024
`8c5c39977d86c9ea` at every `W`; the boundary arm `517803a90688da6f`).  `test-recurrent-state-depth` was re-measured
in **both** arms with the **same** binary (the earlier 92-failure figure came from a stale binary on the handover
checkout), Phase B/C green in both.  Text, 4B, `-n 512`, seed 42: `plain` **`2d33de66e433`** in both arms (3/3);
`draft-mtp --spec-draft-n-max 7` **`671a41dea0f2`** (3/3, 75.9 t/s) -> **`2d33de66e433`** (3/3, **77.5 t/s**) — the
speculator now reproduces the model's own greedy text, and is faster doing it.  `gate-spec-purity.sh --devices 0`
**PASS** on the fix (both manifests, all eight four-axis arms, probe at `KV=q8_0` and `bf16`) and **FAIL** pre-fix, so
the gate is not vacuous here; `test-backend-ops -o MUL_MAT -p type_a=q8_0` **124/124**.

**The row was also costing throughput, so purity bought it.**  Op level, MUL_MAT `q8_0 m=4096 k=14336 n=8` (its own
tuning width, 3 interleaved reps) **303.2-303.7 -> 286.2-286.5 us (-5.7 %)**; 4B `llama-bench` **pp7 +6.9 %** (258.58
-> 276.37), **pp8 +6.5 %** (293.70 -> 312.86), **tg128 unchanged** (44.32, `W = 1` is MMVQ either way);
`llama-batched-bench` **B=8 TG +6.3 %** (250.71 -> 266.43), B=1/B=4 unmoved.  Upstream tuned the row against a
different MMVQ launch: block `0003`'s `MMVQ_PARAMETERS_RDNA3_5` policy is `nwarps = 2` for the whole band.

**The re-cut, rebased onto r418.**  The change was prepared and validated against the r417 tree, and r418 landed from
another box (the Vulkan GDN `K`-snapshot gate retirement, `TODO` #402) while it was in flight, so the chain was rebuilt
on r418's: a fresh `apply-all.sh` at `81a22ceb7` reproduced r418's tip/tree exactly
(`4fae68c61` / `20c298e0f`) as the control, then `git commit --amend` on block `0003` (the identity and author date
preserved, as `apply-all.sh` stamps them) + `git rebase --onto` for blocks `0004`-`0300`, giving the working chain
`6a8b23fde` / tree **`d8332fad3323772589b92123bfb210d317a191dd`** (the delta against r418's tip is exactly the one
file: `mmvq.cu`, 14 lines added / 6 removed); `make-patches.sh ~/llama.cpp 81a22ceb7 6a8b23fde`, then
`make-release.sh`.  **The recorded `.tip` is the CANONICAL one, `e5406151ca136800969c771de84f5e7efd7cd5b0`** — the
commit a fresh `apply-all.sh` at `81a22ceb7` produces from these patches (same tree), not the working chain's
`6a8b23fde`; `fork-refresh.sh` caught the difference on the first attempt (it re-cuts and prints the value), which is
exactly the trap `AGENTS.md`'s `.tip` rule names.  No block was added, removed or renumbered; only `0003`'s body moved (the
other 18 patches differ only in their `From`/`index` lines).  The optional artifacts were **not** re-cut — neither
touches `mmvq.cu`, and both still apply strictly — but their recorded trees moved with the default tree: `0100` alone
**`b9aa00b66`**, `0101` alone **`7b8dff760`**, both **`8299f9b56`**.  `validate-set.sh` green end to end (checksums,
fresh-tarball strict apply, the r418 file-set reconciliation with 0 unexplained, the system-header check, tree hygiene,
block closure, and both optional artifacts applying strictly with their recorded trees).  `check-credit.sh` green (28
handles, 64 rows, no debt); `gate-optional-build.sh` **PASS** on the new cumulative optional tree `8299f9b56` (`all`
target) — the artifacts' own text is unchanged and neither patches `mmvq.cu`, so their own gates (`gate-mixed-kv.sh`)
were not re-run, and that build is gfx1201-targeted while this box is gfx1151.  `gate-prefill-logits.sh` on the 4B (20 chunks) against a base
recorded from the **r417-era pre-fix** library reads **0.000000 / 99.980 %** (PASS), and again **0.000000** run on the
published tree — the canonical point's ubatches are 512 tokens, so the change cannot reach prefill there, which is the
point of running it.  This box had **no canonical 27B `gfx1151` prefill base** (the gate's default point), so one was
recorded from the r419 build (40 chunks, `Qwen3.8-27B-Q8_0`, `prefill-logit-gfx1151-Qwen3.8-27B-Q8_0-rocm-10.2.0-gfx1151.kld`)
— legitimate because r419's prefill path is unmodified (the 4B comparison above is the evidence), and it gives the next
release on this arch a reference it did not have.

**Re-verified on the combined tree (r418 + this change), because a re-cut is a decode change.**  The arm-A/B library
swap above is the mechanism evidence (it isolates the one predicate); these are the same checks on the published tree,
built from the re-cut patches: `test-logits-width-probe` 4B Q8_0 **PASS, worst maxdiff 0** flat and boundary;
`test-recurrent-state-depth` **Phase A `n_rs_seq` 1..7 PASS** (80 failures, from 8 — the other arches' boundary),
Phase B/C green; `plain` **`2d33de66e433`** (42.5 t/s) == `draft-mtp --spec-draft-n-max 7` **`2d33de66e433`**
(77.5 t/s), twice each; `gate-spec-purity.sh --devices 0` **PASS**; `test-backend-ops -o MUL_MAT -p type_a=q8_0`
**124/124**.  r418's own change is Vulkan/CPU-side and moved none of these, which is what its record predicted.

**Owed.**  gfx1201 and gfx1100 were busy with other work and off-limits this session, so their **no-movement**
check is argued rather than measured: the changed branch is entered only under `GGML_CUDA_CC_IS_RDNA3_5(cc)`, so their
dispatch answer is identical before and after and their probe/four-axis texts cannot move.  The confirming run on those
two boxes (probe worst 0 + the MTP four-axis hashes of §117's table) is the one open follower of this release.

## 261203.011 — r418 published: tag, both CI runs green, the fork tip read back, and the container images still in the worker's hands

**Published.**  `v18-81a22ceb7-r418` is an annotated tag on `c24a9a1c` (the same form as r417), and `main` moved
`129bf682..c24a9a1c`.  CI at the tag: **Release patch set 18 s green**, **Validate delivery set 1 m 53 s green**;
`main`'s own validate run 2 m 34 s green.

**Fork refreshed and read back.**  `fork-refresh.sh --build --push` re-cut the checkout (19 patches, tree
`20c298e0f` == `release.json.tree`), built the `all` target, and force-with-lease pushed
`16ab8bc9f...4fae68c61` to `git@github.com:stew675/llama.cpp.git` (the personal fork only, lease recorded from the
remote's previous tip).  `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`4fae68c61df5e16daa14f75dc618da1347b107f4` == `release.json.tip`.  `--gates` was not repeated: the change touches
two Vulkan files only, so no HIP output can move; `check-shlib-symbols.sh` was run on its own and reads 16/16.

**One item open: the container images.**  `build-containers.sh --verify-only` reads **2 missing, 0 stale, 4/6
present** — both `full-rocm-10.2-v18-81a22ceb7-r418` and `rocm-10.2-v18-81a22ceb7-r418` do not exist yet, and the
moving tags still carry the r417 digest `sha256:3751cf681d25`.  That is the expected state minutes after the tag:
the worker on `radiance` polls for it and builds off-host, and the #364 check is doing its job.  Re-run
`./scripts/build-containers.sh --verify-only` when the worker reports done; a second failure after that is a real
defect, not this state.  (The `261203.010` entry's "publication state" paragraph is the as-of-writing record and is
superseded by this one.)

## 261203.010 (re-cut, `v18-81a22ceb7-r418`) — `TODO` #402 retired: the Vulkan GDN `K`-snapshot gate was vacuous (refuted by measurement), the dead cloner call r417 left behind is fixed, and `#401` leaves the `TODO` list

**What was actually wrong.**  `TODO` #402 asked for a Vulkan box check of a gate block `0000` added at r383: it
refused `GGML_OP_GATED_DELTA_NET` unless `op param 0 == 1`, on the claim that the Vulkan kernel "writes ONE final
state".  The GDN shaders in this tree are byte-identical to `origin/master`'s, and `gated_delta_net.comp` writes
every snapshot slot; the one-state kernels are the `_cm`/`_cm2` chunked ones, which the launcher only reaches at
`K == 1`.  Measured with a Vulkan-only build (radv, R9700/gfx1201): `test-backend-ops -o GATED_DELTA_NET -b Vulkan1`
reads **110 PASS + 6 `not supported`** with the gate, and **116/116 PASS, 0 refused** with it deleted.  Since r417 no
delivery path emits a `K > 1` GDN op (`delta-net-base.cpp` passes `K=1`; the replay form is `_ext`), so the gate
protected nothing of ours and only pushed upstream's deprecated callers onto the CPU.

**The r417 port also left a build break, and this session found it.**  `ggml-vulkan/ggml-vulkan-debug.cpp`'s GDN
cloner still passed the deleted `n_rs_batch` op param — `ggml_gated_delta_net_ext(…, op_params[3], keep)` (13 args to
a 12-arg function) and `ggml_gated_delta_net(…, K, op_params[3])` (9 to 8).  It compiles only because the file is
behind `GGML_VULKAN_CHECK_RESULTS`, so `-DGGML_VULKAN_CHECK_RESULTS=ON` was a guaranteed break: the pre-fix tree
fails with `no matching function for call` at both lines, the fixed tree builds the `ggml-vulkan` target clean
(verified in `build-vulkan-check`).

**The live rollback path on Vulkan is answer-neutral.**  qwen35 4B Q8_0 (`qwen35`), `GGML_FORCE_N_RS_SEQ=4 -ub 8`,
`prompts/reasoning.txt`, `-n 64 --seed 42 --temp 0`: `n_rs_seq` 0 vs 4 read the SAME text per backend (CPU
`7ef955c399b4`, Vulkan `a4ad78ebf0c0`, both repeated), with `rs_replay = true` and `n_rs_seq = 4` in the `-lv 4`
log.  CPU vs Vulkan agree for 724 chars of ~800 and then choose a different word for one phrase — the r400/#412
spread class; it is recorded, not attributed to this change.

**The re-cut.**  Three fixups (`git rebase -i`, `edit` on blocks `0000`, `0010`, `0012`): `0000` drops the gate `if`
and the cloner's `n_rs_batch` argument, `0010`/`0012` drop the gate comment lines they had added (their only content
in that file).  No block added, renumbered or moved; the working chain is `975578cfe`, the canonical re-cut at
`81a22ceb7` is **`4fae68c61df5e16daa14f75dc618da1347b107f4`** with tree
**`20c298e0f5bb29297b303e2f397b08f8933087ab`**, and `release.json` records both.  Gate 38 then showed blocks
`0010`/`0012` SHRUNK on `ggml-vulkan.cpp` (their comment was all they carried there), so two decision rows in
`patches/FILE-SET-RETIREMENTS.tsv` record the retirement; `validate-set.sh` is green end to end (0 unexplained, block
closure 0, credit 0 debt, the optional artifacts applying strictly to `6ec31582d` / `f5dec1d07` / `150df6bd9`), and
`gate-optional-build.sh` PASS (the cumulative optional tree's `all` build, 45 s) plus `gate-mixed-kv.sh --quick`
**5/5 PASS** on that build.

**ROCm tail.**  The set builds at the tip (`~/bin/build-llama-rocm`, `all`), a 3-device `-sm tensor` qwen35 run is
coherent (`b065f37593b3`), and `check-gpu-faults.sh` reads clean (journal + log).  No HIP file is touched by this
change, so no kernel gate is owed — the two edited files are not compiled by a HIP build at all.

**Publication state.**  Local cut only at the time of writing: no tag, no push.  `fork-refresh.sh` (no
`--push`) re-cut the checkout and printed `4fae68c61` / `20c298e0f`, which `release.json` records; the fork's
`rdna-boosts`, the tag and the container images are still the r417 ones until they are pushed and the worker
picks the new tag up (then `build-containers.sh --verify-only` is the check, `TODO` #364's failure mode).

**TODO housekeeping.**  `#402` is retired (refuted) and `#401` is retired too: it was already CLOSED at r417 and had
been left in the open list, which this file's own rule forbids.  Both are recorded in an `r418` housekeeping note;
the handle numbers are never reused.
## 261203.009 (re-cut, `v18-81a22ceb7-r417`) — the #423 fix folded into block `0012`: new tip `16ab8bc9f` / tree `1d8d3901f`, the optional artifacts re-cut and re-gated, and the Flash-Next host-expert shape confirmed pure with its external MTP head

**The re-cut.**  `git commit --fixup` on block `0012` (`2a06dfec9`) + `rebase -i --autosquash 81a22ceb7`, so the block's
own commit (`0fcbe6421` in the working chain) carries the 11-line conv-history read-isolation, then
`make-patches.sh ~/llama.cpp 81a22ceb7 d0983e7b4` and `make-release.sh`.  The canonical chain (a fresh
`apply-all.sh` at `81a22ceb7`) reads tip **`16ab8bc9fe13b0dd88933963d16396931c7f4004`** and tree
**`1d8d3901fc18692ff2d9ce15d1b52b6f24df5c95`**; `fork-refresh.sh` (no push yet) confirms both against
`release.json`.  No block was added or renumbered.

**The optional artifacts owe the same re-cut, and they got it.**  Their recorded trees moved with the default tree:
`0100` alone **`6ad388d29`**, `0101` alone **`d55854055`**, both **`a7104a4ef`** (`release.json.optional_tree`).
`validate-set.sh` green end to end (checksums, fresh-tarball strict apply, the r416 file-set reconciliation with 0
unexplained, the system-header check, tree hygiene, block closure, and both optional artifacts applying strictly with
their recorded trees), `gate-optional-build.sh` **PASS** (the cumulative optional-applied tree builds — `all` target, 455
s, tree `a7104a4ef`), and the artifact's own gate `gate-mixed-kv.sh --quick` **5/5 PASS** on that build.

**Flash-Next (the host-expert shape) with its external MTP head — greedy purity PASS.**  The one shape §261203.008 did
not cover: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS` (2 shards, 75 GiB) with `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` as
`-md`, 2-device `-sm tensor`, `-ncmoe 48 --limit-host-experts mirror`, q8_0 KV, and both r310 pins
(`MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`).  `plain` **`31f47b48364f`** (twice) == `draft-mtp --spec-draft-n-max 7`
**`31f47b48364f`** (twice), 58.6/58.8 -> 77.7/77.8 t/s, acceptance 0.29082 (pos-1 0.750, mean len 3.04).  This is the
external-shared-NextN-head shape that `gate-draft-ctx.sh` covers as a BETA-only arm since r352; it passes, and it is
recorded here because the campaign's DoD did not name it.

**Campaign housekeeping.**  `gdn-arming-boundary` is **promoted** and its record moved to
`archive/work/gdn-arming-boundary/` (with the fix kept as `gdn-conv-history-read-isolation.patch`); no stub is left, the
`wip/CAMPAIGNS.md` row is replaced by a promotion note, and every reference now points at the archive path.  The gfx1151
finding from the same session was a **new campaign**, `archive/work/gfx1151-width-purity/` (`TODO` #424, closed at r419), written as a box handover
for the agent that will work on that machine.

**Published the same session.**  This repo pushed (`63ebb3d6..58eabd5d`); tag `v18-81a22ceb7-r417` created and pushed,
with CI green on both workflows at the tag ("Release patch set" 28 s, "Validate delivery set" 1 m 48 s) and green on
`main`; `fork-refresh.sh --build --push` refreshed the personal fork's `rdna-boosts` to `16ab8bc9f`, read back with
`gh api` (== `release.json.tip`).  The gate ladder recorded above is the manually-run one on the identical tree (tree
equality is the contract), so `--gates` was not repeated.

**One item is still open at the time of writing: the container images.**  `build-containers.sh --verify-only` reads
`2 missing, 0 stale, 4/6 present` — the moving tags still carry the previous release's digest
(`sha256:3751cf681d25`) and the two `-v18-81a22ceb7-r417` tags do not exist yet, which is exactly the #364 check
doing its job.  The worker on `radiance` is mid-build (no failed marker; 61 % of the HIP objects at the time of the
check).  Re-run `./scripts/build-containers.sh --verify-only` when it finishes; a second failure after the worker
reports done is a real defect, not this state.

## 261203.008 (`TODO` #423 closed; block `0012`) — arming a GDN rollback depth moved the model's own logits: the replay conv path read the cache row it was about to write, and `gate-spec-gdn-split.sh` goes green on both Q8_0 models and on gfx1100

**Why.**  The r417 tag was held (261203.007) because `gate-spec-gdn-split.sh`'s HARD cross-arm text check failed.  The
campaign `archive/work/gdn-arming-boundary/` localised it to the *arming boundary*: `test-logits-width-probe` moved row-0
logits by 6.40 (flat) / 3.81 (boundary) on `n_rs_seq 0 -> 1`, depths 1..7 were bit-identical, and the unarmed arm was
pure at worst 0 — on r417 *and*, with byte-identical numbers, on the r416 snapshot engine (gate 10's r282 record reads PASS, so the introduction point lies between r282 and
r416 and is *not* bisected — the conv fusion, which is what makes the two arms take different conv chains, is
the prime suspect but that is a hypothesis).

**Root cause.**  `build_conv_state_replay` read the conv history through `build_rs`'s from-cache form, which returns a
**live view of the cache row** (its declaration says so: *"expand every reader of the returned tensor before the store
into s"*), and then stored the new window into that same row in the same pass.  This function returns before the
caller builds the conv node, so it cannot honour that order.  With `keep=true` the stored columns `0..n_conv-1` still
hold the OLD window (the aliasing is invisible); with a committed prefill (`n_from_w == 0`, `n_seq_tokens >= n_conv`)
the store's source is a bare view of `x`, which removes the only dependency that ordered it after the window gather,
and the conv convolves **its own output window**.  A 1/2-token prefill takes the concat branch and is pure — which is
why the signature read as `0 vs >= 1` with no depth dependence.  `SSMDUMP` on the conv input settled it: armed window
`[-0.07720416 -0.7061971 -0.0440487 | 0.09537488 …]` = `x[5],x[6],x[7]`, unarmed `[0 0 0 | …]`.  The conv **fusion**
family was proved innocent first (`GGML_CUDA_DISABLE_CONV_FUSION=1` moves no hash in either arm; the fused and generic
conv are bit-identical) — the kernel census had only named which code ran.

**Fix** (`src/models/delta-net-base.cpp`, block `0012`, 11 lines): read the history as a copy — `gathered = true` for
the built history, `ggml_cont` for a caller-supplied view.  It is the same remedy the pending k/v/g/beta gathers in
`build_recurrent_attn_replay` already used, and it needs no new knob.

**Verification.**  probe `RS=0`/`RS=1`/`RS=from_w` = `PASS (worst maxdiff 0)` at P=1/8/32/1024 and at the 256-cell
boundary (and the `RS=1` `W > depth+1` third answer is gone too); `gate-spec-gdn-split.sh` **PASS** with one tail (16)
and `plain == mtp == ngram-narrow == ngram-default` on Unsloth **and** Bartowski Q8_0, with the **plain** texts
unchanged (`02c3e328c0ca` / `90476b7aec22`) — the armed arms moved onto the unarmed reference; `gate-spec-purity.sh`
PASS (both caches, four axes, 3-device tensor, width probe PASS at both KV types); adaptive MTP at the `n_max 7`
purity ceiling byte-identical on all four axes at `-n 3000` (37.1→69.1 / 36.7→101.5 / 36.9→114.4 / 37.1→138.2 t/s);
qwen35moe 35B-A3B PASS both arms; `test-backend-ops -o GATED_DELTA_NET` 112/112; `test-recurrent-state-depth` Phase B/C
pass with Phase A's pre-existing band unchanged (64 on gfx1201, 80 on gfx1100 — same `n_rs_seq >= 8` boundary);
prefill-logit KLD 0.000000 / 100.000 %; `validate-set.sh` green, `check-gen-docs.sh` ok, `check-shlib-symbols.sh` OK (16
libraries), GPU faults clean in today's window, and the whole set builds on gfx1201, gfx1151 and gfx1100.

**Remote arches** (the replay engine had never been the default on either — both boxes carry r415, so the candidate was
built in a scratch worktree there): **gfx1100** reproduces the defect without the fix (`RS=from_w` FAIL) and passes
with it, `plain == draft-mtp n_max 7` byte-identical (`acbdff298230`) at 85.5 → 147.1 t/s, acceptance 0.550.
**gfx1151** is pure on the arming boundary too (`RS=0` and `RS=from_w` read the same row-0 hashes) but fails the
defect's instrument for a *different, pre-existing* reason: the **unarmed** arm reads `W=1..6` against `W=7..8` (worst
1.011), byte-identical on the r415 tree — `TODO` #424, and it means `n_max <= 7` byte-identity does not hold on
gfx1151 today.  Decode there is healthy (42.5 → 75.9 t/s, acceptance 0.511).

**Also found.**  gate 49's only expected failure is `test-quant-type-selection` (`TODO` #414, unchanged);
`test-llama-context` failed **once** inside the gate's parallel model walk and then passed 9/9 standalone — a flaky
REQUIRED test in a release gate is a coin flip, recorded as `TODO` #425.

**Not yet done:** the re-cut that folds the fix into block `0012` (then `validate-set.sh` against the new tree, the
optional artifacts re-cut and `gate-optional-build.sh`), the fork-branch refresh, and the tag.

## 261203.007 (release `v18-81a22ceb7-r417`) — `TODO` #401 closed: the delivery's GDN rollback is upstream's REPLAY, the snapshot engine and `n_rs_batch` are deleted, and the delivery is 4.5x smaller on recurrent state

**The campaign ran, and replay won.**  The row asked for a measured verdict before changing a default, so both
engines were A/B'd in the same binary (`LLAMA_RS_REPLAY=1` was the r383..r416 arm) on the delivery's own shapes
before anything was deleted.  gfx1201, ROCm 10.2, Qwen3.8-27B Q8_0, `-sm tensor -ts 1,2,2`, `--spec-type draft-mtp
--spec-draft-n-max 4`, three runs each:

| metric | snapshot (r416 default) | replay (now the only engine) |
|---|---|---|
| recurrent state, `n_rs_seq = 4` | **748.1 MiB** (R 28.1 + S 720.0) | **166.6 MiB** (R 15.0 + S 151.6) — 4.5x |
| prefill `pp2048`, 3 GPUs | 1219-1227 t/s | 1204-1208 t/s (**-1.4 %**) |
| decode `tg128`, forced `n_rs_seq=4`, 1 GPU | 20.12 t/s | 20.05 t/s (parity) |
| speculator decode, 1 / 2 / 3 GPUs | 39.4 / 60.8 / 66.8 t/s | **48.9 / 76.5 / 79.2 t/s** (+19..+26 %) |
| `test-backend-ops -o GATED_DELTA_NET` | 114/114 | 114/114 (see the tolerance note) |
| `test-recurrent-state-depth` | 64 pre-existing Phase-A failures (`n_rs_seq >= 8`) | the **same 64**, byte-identical set |

The end-to-end speculator number is partly an accept-rate effect (the two engines' state arithmetic differs, so their
drafts and their accept rates differ — 0.458 vs 0.558 on the prose prompt), which is why the per-token comparison is
the forced-depth decode (parity) and the prefill is the one real cost.

**Three integration fixes made replay usable, and they are the work of this campaign.**  (1) The chunked GDN
prefill refused every replay op (`if (chunked_on && src_pend == nullptr)`) — that alone was **6 % of prefill**; the
dispatcher now replays the pending tokens into the state output with `n_tokens = 0` + `keep` and then chunks from
that state in place, and the chunked ops take an optional `state_in`.  (2) `store_inputs()` kept the pending k/v/g/b
of *every* ubatch, including the ones `find_slot()` marks `rs_pend = 0` (a 1-token decode, a prefill wider than
`n_pend`); nothing may replay those and the four copies per layer were worth ~**19 % of end-to-end decode** —
it is now gated on `rs_replay_keep`, the memory module's own rule.  (3) The conv input is built as a window
transpose plus a dim-0 concat (the snapshot path's own form) instead of a full-size transpose of
`[channels, n_conv + n_tokens]`.

**What was deleted** (no `#if 0`, no tombstone, per `AGENTS.md`): the `K = n_rs_seq + 1` GDN graph in
`build_recurrent_attn`/`build_delta_net`, the conv store's per-slot windows and its `s_slot_rev` constant in
`build_conv_state_store`, `qwen4exp`'s PLE conv slot loop, `cparams.n_rs_batch` + `llama_context_params.n_rs_batch` +
the op's op-param `[3]`, the `n_rs_batch` plumbing through five memory constructors / `common/` /
`llama_context::verify_batch_width()` / the QSA band, and the `LLAMA_RS_REPLAY` switch itself.  The op's signature
is **upstream's** again: `ggml_gated_delta_net(..., K)` and `ggml_gated_delta_net_ext(..., keep)`.

**What deliberately stayed: the SSM snapshot form.**  `ggml_ssm_scan(..., K)` (`mamba-base.cpp`:
mamba/nemotron-h/dsv4/lfm/inkling2/plamo2) is a *different* engine on a different op, it is upstream's, and those
six architectures write `K = n_rs_seq + 1` states through the same memory module.  So `llama_memory_recurrent`
keeps its `1 + n_rs_seq` planes, `rs_idx`, `rs_max`, `s_copy_extra` and `LLAMA_RS_MOVED_OUT_ROLLBACK` for the
`!rs_replay` case — deleting them with the GDN form would have silently broken rollback off the delivery's validated
set (`AGENTS.md`'s cross-arch rule).  `LLAMA_RS_MOVED_OUT_ROLLBACK` therefore survives as the **SSM form's** rule
(`INVARIANTS.md` r412 is corrected in place).

**The one op-oracle decision.**  `test-backend-ops`' chunked-*replay* cases (65..4097 tokens) now take the
bf16/WMMA chunked kernel on ROCm and read `ERR 2.2e-6..1.4e-5` against the fp32 oracle, where the fp32 chunked arm
reads exact.  That is the kernel's own documented near-lossless accuracy (~1e-5, gated by the prefill-logit KLD gate
and same-seed text, never by this oracle — the plain chunked cases have always run it), so those five cases are
bounded by 1e-4 on ROCm at `head_size == 128`, `n_tokens > 16`, `!keep`; `GATED_DELTA_NET` is 114/114 and
`GGML_CUDA_GDN_CHUNKED=0` reads 114/114 as the exact control.

**`test-recurrent-state-depth` was already failing at `n_rs_seq >= 8`.**  Phase A fails 64 arms on the **r416 tree
with either engine selected** (`git stash` + rebuild proved it: the pre-change build reads the same 64 lines), so it
is a pre-existing numeric band and not this change; Phase B (a batch wider than the pending capacity refuses every
rollback — rewritten for the replay bound) and Phase C (a moved cell) pass, and the test's `n_rs_batch` plumbing is
gone.

**Release.**  The patch set was re-cut: the 19 default patches and `rdna-boosts-all.patch` are regenerated, the
optional artifacts re-applied to the new default tree (`0100` alone `58979c9ac`, `0101` alone `c44a47806`, both
`6e023d6ee`), `release.json` refreshed (tip `f0c40af8`, tree `2f4c28f4`) and renamed `v18-81a22ceb7-r417`.
`scripts/validate-set.sh` green (checksums, fresh-tarball strict apply, file-set reconciliation **0 unexplained**,
block closure **0 violations**, tree hygiene, shlib symbols).  `scripts/gate-spec-gdn-split.sh` now reports
`n_rs_seq` per arm instead of the deleted `n_rs_batch`.

**A PRE-EXISTING PURITY DEFECT BLOCKS THE TAG, and it is not this port's.**  `scripts/gate-spec-gdn-split.sh` fails
its HARD cross-arm text check on this tree (plain `02c3e328c0ca`, mtp `c424371538fc`, ngram-narrow `080a9e2bd815`,
ngram-default `1897791fa27f`; the prefill tail is `16` in all four arms, i.e. the issue-#309 mechanism still holds).
The cause is **arming a rollback depth at all**, not the engine: `GGML_FORCE_N_RS_SEQ=4` (no speculator) moves the
model's own greedy text, and the **r416 tree** — snapshot engine, before this port — produces the *same two hashes*
as this tree does (`aede554ff266` plain, `ce62f0663a2c` armed, `-n 100 --seed 42`, prose prompt, 1 GPU; identical on
both trees).  So (a) the port is **text-identical to r416** on both arms, and (b) the gate has been failing since some
release after r282's PASS record and nothing noticed, because the gate is not on the per-push path.  **Localised with the delivery's own purity instrument, and it is the ARMED/UNARMED boundary, not the depth.**
`test-logits-width-probe` (`RS=0` vs `RS=from_w`, Qwen3.5-4B-Q8_0, wikitext `wiki.test.raw`, P=4096 and the
4348 boundary, gfx1201):

| arm | row-0 hash, W=1 | row-0 hash, W=2..8 | width purity |
|---|---|---|---|
| `RS=0` (rollback unarmed at every width) | `fcd38af9dad173b6` | the same, all eight | **PASS**, worst diff 0 |
| `RS=from_w` (`n_rs_seq = W-1`: W=1 unarmed, W=2..8 depth 1..7) | `fcd38af9dad173b6` | `ba1b48558e434822`, all seven identical | **FAIL**, worst diff **6.40** (3.81 at the boundary) |

So `n_rs_seq = 0 -> 1` moves the logits and depth 1..7 moves nothing: it is the *arming* boundary, and the prefill
split is not involved (`-ub 2048`, one ubatch, still differs).  **The r416 tree produces byte-identical numbers**
(the same two hashes and the same 6.40198 / 3.80741 worst diffs, with the snapshot engine), and with `RS=0` the
port's hashes match r416's exactly.  So the port is **logits-identical to r416** in both configurations, and the
defect is pre-existing, engine-independent and older than this release.  The mechanism is now narrowed to the one
thing arming changes in the kernel: the GDN launch template argument (`keep_rs`/`replay` instantiations are separate
compilations of the same source, so fp contraction or register-pressure-driven instruction selection can differ),
and/or the depth-0 vs depth-n conv row layout.  Next instruments, in order: the same probe with
`GGML_CUDA_GDN_CHUNKED=0` and with `GGML_CUDA_DISABLE_CONV_FUSION=1` (conv vs GDN), then an op-level output
comparison between the plain and the armed instantiation.  **This is a purity defect of `GREEDY-PURITY.md` invariant
1/§27/§88's family (a knob that is not part of the model's math moves the model's own logits), not a design trade:
arming rollback must be text-neutral, and it is not.**  **The r417 tag is therefore NOT cut in this session** (`AGENTS.md`:
findings are reported before shipping, and a HARD gate that fails is not a pass).

**Owed, and recorded rather than hidden:** the -1.4 % prefill is the delivery's fused GDN conv step not covering the
replay conv layout (a matcher/kernel campaign); the 8-row Phase-A band above; and a GCN/RDNA2 arm for the replay
chunked path (`TODO` #361's fleet has no such device here).

## 261203.006 — r416 published: tag, four assets, both CI runs green, the fork tip read back, and the two r416 container tags in the worker's hands

**Published.**  `v18-81a22ceb7-r416` on `4eb6ed46` (the tag carries `release.json` at tip `41a571b44`), pushed to
`github.com:stew675/llama-cpp-rdna-boosts` with `--follow-tags`.  `Release patch set` **success** (27 s, all four
assets: `patches.tar.gz` 2 829 930 B, `rdna-boosts-all.patch` 9 316 861 B, `release.json`, `SHA256SUMS`), and
`Validate delivery set` **success** on both the `main` push (2 m 39 s) and the tag (1 m 43 s).

**Fork refresh.**  `scripts/fork-refresh.sh --gates` then `--push --yes`: the strict apply reproduced tree
`4db9d3dd5` and printed **tip `41a571b44`** (== `release.json.tip`), 16/16 shared libraries resolved, the coherence
and prefill-logit gates passed, and `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads back
**`41a571b44826038eee71ab154936f014bde92325`**.

**Containers.**  `scripts/build-containers.sh --verify-only` at publish time: **4/6 present**
(`full-rocm-10.2`, `full-rocm-10.2-81a22ceb7`, `rocm-10.2`, `latest`, all on digest `sha256:31eda35234a8`) and the two
release tags (`full-rocm-10.2-v18-81a22ceb7-r416`, `rocm-10.2-v18-81a22ceb7-r416`) **owed by the worker**: the watcher
on `radiance` was alive and had just polled `up to date (v18-81a22ceb7-r415)` 1 minute before the tag push, and it
polls every 10 minutes.  Nothing else is needed here -- the source build and every gate ran on the primary box.  If
the two tags are still absent on the next check, the worker's own log
(`~/.cache/rdna-containers/build-v18-81a22ceb7-r416.log` on `radiance`) is the first place to look (issue #364's
class: a push's exit status is not proof, which is why this verify step exists).

## 261203.005 (release `v18-81a22ceb7-r416`) — `TODO` #406 closed: the few-row WMMA arm was never wrong on RDNA4, two fusion predicates were, and the arm's window is measured on all three arches

**The premise was refuted before anything was fixed.**  #406 was opened on D112's finding that upstream's few-row
WMMA MMQ kernel (`8d19519d4`, #32224) "is WRONG on RDNA4" and that its RDNA4 fragment layout was the suspect.  It is
not: with the two defects below fixed, `test-backend-ops -o MUL_MAT` reads **2936/2936** with the arm forced on for
all four quant types on **gfx1201 and gfx1100** (and 2936/2936 on gfx1151, where it ships), and the 27B UD-Q4_K_XL
greedy text is coherent.  The layout, the quantizer and the C-column mapping were right all along.

**What was actually wrong: two kernel-selection predicates did not model the few-row takeover of a DENSE
`MUL_MAT`.**  `ggml_cuda_mul_mat()` runs `mmb → mmvf → mmf → few-row → mmvq → mmq → fp8 → cublas`, and three
predicates answer "which kernel will serve this node" for a fold that elides the producer of that node's src1.  One
of them (`ggml_cuda_should_fuse_mul_mat_q`) already had the dense few-row guard; the other two did not:

| predicate | what it gates | before r416 |
|---|---|---|
| `ggml_cuda_should_fuse_mul_mat_vec_q()` (block `0003`) | every MMVQ epilogue fold — GLU / gate / pair, the shared-expert matcher, and the verify band's **pre-filled Q8_1** chain (`ggml_cuda_should_fuse_mul_q8_1` calls it) | the guard was evaluated for `MUL_MAT_ID` **only** |
| `ggml_cuda_mul_mat_takes_mmq()` (block `0001`) | `ggml_cuda_mul_mat_q_swiglu_dense_try_fuse()`, the dense SWIGLU → MMQ down projection | no few-row term |

So a fold elided a src1 producer, and `mmq_few_wmma`/`mul_mat_q_few` then **read a tensor nobody wrote** — a
degenerate run with a green op matrix (no op case has a fused producer).  Both predicates now consult
`ggml_cuda_should_use_mmq_few()` in the dispatch's own position; both changes can only *decline* a fold and are
inert unless a `03xx`/env arm turns the few-row path on.

**Why RDNA4 only, which also explains the two-year-old "gap".**  The overlap needs an MMVQ-level fold at the same
width as the few-row window, and the dense folds require `dst->ne[1] == 1` **except on the verify band**, which the
delivery extends to `ne[1] <= 8` for `RDNA4 || RDNA3_0` only.  gfx1151 is outside that list, so the shipped arm
never overlapped there and its anchor never moved — measured: 9B Q6_K `aa6691ba9089` on **both** arms (D112's
gfx1151 anchor, reproduced on the fixed build), and the same text with `GGML_CUDA_MMQ_FEW_WMMA=0`.  On gfx1201 a
*temporary* per-type mask (since removed) localised it in four runs: **q5_K alone** reproduced `cadd3ed4f61d`,
IQ4_NL alone did not, and `GGML_CUDA_FUSE_SWIGLU_MMQ=0` alone did **not** fix it — which is what ruled the MMQ-side
fold out as the only cause and is why both fixes are needed (the `takes_mmq` one is the 9..16-column half, i.e. the
short-prompt prefill).

**The arm still ships on RDNA3_5 only — now for a measured reason** (`test-backend-ops perf`, the 27B's own shapes,
arm off → on, both boxes idle; `benchmarks/2026-12-03-r406-few-row-wmma.md` has the full tables):

| arch | n = 3 | n = 4 | n = 8 | n = 9..16 |
|---|---|---|---|---|
| gfx1201 | **1.26-1.34x slower** | 1.07-1.13x slower | **0.69-0.74x** | level |
| gfx1100 | **1.44-1.52x slower** | 1.16-1.28x slower | **0.68-0.71x** | level |

Upstream's per-arch minima (2..6 columns) assume **upstream's** MMVQ; the delivery's owns those widths, so the
window's low end is a loss on both arches and it wins only at the single `half` width (8).  So RDNA3_0/RDNA4 keep
the pre-`#32224` selection for (a) the band-purity exception D112 accepted for RDNA3_5 only and (b) this
measurement — recorded instead of "unknown layout".  **Owed, and the maintainer's call:** the *shipped* RDNA3_5
window's low end is also a loss on that box (1.14-1.24x at n = 4 on the ffn shapes against 0.76-0.86x on the
attn_qkv shape), so a retune of `mmq_few_wmma_ncols_range`'s RDNA3_5 minima would help — but it changes a shipped
arm's numerics on gfx1151, so it was NOT done here.

**The instrument the row owed.**  `tests/test-backend-ops.cpp` gains the model's own shape space on both lists
(eval **and** perf): **60 `MUL_MAT` cases**, 4 types x n = {3, 4, 8, 9, 16} x three 27B shapes (`m`/`k` = n_embd, the
ffn_up/gate and ffn_down transposes), so a wrong few-row launch is visible without a model run.  The *elision* half
cannot be reached by an op case at all: it needs the arm forced on plus a same-seed text arm on a K-quant model
(`INVARIANTS.md` r416 item 5).

**Also fixed: the `-Wreorder-ctor` warning the release tree emitted at `tests/test-backend-ops.cpp:10687`**
(`mask_hole` initialised after `mask_heads` although it is declared before it).  The constructor now initialises its
members in DECLARATION order; no behaviour change.  Reported but NOT touched (unasked, pre-existing, and each sits in
a file this release does not otherwise owe): `-Wunused-variable` for `mctx_cur` in `src/models/delta-net-base.cpp`
(upstream's line) and `-Wunused-const-variable` for `GiB` in `src/llama-expert-tier.cpp` / `src/llama-expert-gtt.cpp`.

**Blocks, credit, release.**  Folded into `0001`, `0003` and `0007` (amend, not append); `patches/README.md` carries
a per-block r416 note.  `check-credit`: no new row -- the fix is the maintainer's, and the 28 registered handles are
unchanged (0 debt).

| gate | reading |
|---|---|
| `validate-set.sh` | OK: 19 default + 2 optional, applied tree `4db9d3dd5`, closure **0**, gate 38 **0 unexplained** (0 loss, 0 shrunk, 3 moved, 0 new vs r415), credit 0 debt, system headers OK, hygiene OK |
| `all` build at the tip | green, no new warning class (the `-Wreorder` one is gone) |
| `test-backend-ops -o MUL_MAT` / `-o MUL_MAT_ID` | **2936/2936** / **1097/1097** (default), and 2936/2936 with the few-row arm forced on (gfx1201, gfx1100, gfx1151) |
| coherence (r415 anchors) | 4B Q8_0 1 GPU `1c5d32ac537d`, 4B Q8_0 3 GPU tensor `1c5d32ac537d`, 27B UD-Q4_K_XL `9d322259ff60`, 35B-A3B `-ncmoe 24` `627b2ebd7792` — all unchanged |
| `gate-prefill-logits.sh` (base r413) | PASS, mean KLD **0.000000**, same-top-p **100.000 %** |
| `gate-lora-fusion.sh` (block `0003`'s fold chain) | PASS (A-E: unfused==fused, LoRA delta survives, fusions still fire without an adapter, prefill arm) |
| `gate-optional-build.sh` (47, both artifacts re-cut) | PASS, tree `853e2509c`, `all` build |
| `check-gen-docs.sh` / `check-shlib-symbols.sh` / `check-gpu-faults.sh --since today` | match / 16-16 libraries resolve / clean |

Release id `v18-81a22ceb7-r416`, tip `41a571b44`, tree `4db9d3dd5`, optional trees `a29bb3825` (`0100`) and
`9426ea9c6` (`0101`), cumulative `853e2509c`.  `TODO` #406 is retired (`INVARIANTS.md` r416 is the rule,
`benchmarks/2026-12-03-r406-few-row-wmma.md` the numbers).

## 261203.004 (release `v18-81a22ceb7-r415`) — PR #417 folded: FP8 cuBLAS at BF16, the NVFP4 scale fold back in the MMVQ epilogue, and Inkling 2's K/V rows written by the K clip

**Accepted as three layer blocks, not one campaign.**  The PR arrived as a `wip/` campaign of three patches; each one
was placed in the block that owns the site it edits (the layer rule, `patches/README.md`):

| PR patch | folded into | why there |
|---|---|---|
| 0001 FP8 cuBLAS at BF16 | block `0001` | `ggml_cuda_mul_mat_cublas` is F1's dispatcher code |
| 0002 the NVFP4 scale fold | block `0001` + block `0007` | the predicate, its declaration and the dense call site are in `0001`; the `MUL_MAT_ID` MMVQ **fold site first exists** in `0007` (measured: the line's occurrence count goes 1 → 2 there), so its call line arrives with it |
| 0003 Inkling 2 K/V rows | block `0007` (kernel) + block `0011` (matcher) | D-A keeps an arm in the TU that implements it (`norm.cu` is F3); `ggml_cuda_try_fuse_l2_clip` is F4's ordering TU and `0007 < 0011`, so closure holds |

Credit is `co-author`: `Co-authored-by: bsp2020 <bsp2020@gmail.com>` on blocks `0001`, `0007` and `0011` (block `0001`
already carried it from PR #397 — never stripped), plus three `CONTRIBUTORS.md` rows.

**Verification (all on the FOLDED chain, gfx1201 unless stated).**

| check | result |
|---|---|
| `test-backend-ops -o MUL_MAT_ID` | 1097/1097 |
| `-p f8_e4m3` (BF16 is now the DEFAULT for F8_E4M3, i.e. the case that aborted before r414) | 78/78 |
| `MUL_MAT,L2_NORM -p f8_e4m3` | 102/102 |
| coherence | Inkling-2-Mini Q8_0 15 K `9698844c167c`, NVFP4 27B `23da724c8bdc`, Qwen3.5-4B `372f4cfa8c70` — all identical to r414; identical again with `L2_CLIP_KV=0` and with `MMVQ_SCALE_FOLD=0` |
| `gate-prefill-logits.sh` (base recorded from r413) | PASS, mean KLD −0.000000, same-top-p 100.000 % |
| non-vacuity | `set_rows` 1 536 → 0; `mul_mat_scale_dense` 1 920 → 567; `FUSE_TRACE L2_CLIP_KV` fires by default and not with the switch off |
| tg128 (3 rotated rounds) | NVFP4 27B 27.65 → 28.12 t/s (+1.7 %); Inkling 40.93 → 41.15 (+0.5 %) |
| arch sweep (r414, carried by this release) | gfx1100 and gfx1151 both re-cut the set to the same tip/tree and reproduce their own text |
| MTP Protocol A (Flash-Next IQ4_NL, `draft-mtp`, 3 GPUs `-sm layer`) | plain == `draft-mtp` == across r414 and r415 (`f56d0ae97368`, 500 chars) and acceptance identical: `0.51351` (57/111), mean len 2.54 — the decode-path half of the fold is inert on an MTP model |
| `gate-hc-base-copy.sh` (all four sections, its own default qwen4exp model) | PASS: `a_text == b_text`, `hc=0` with `made>0`, cache-off `bf16=0`, and section D 78/78 |

**What the PR could not prove here, and what it found instead.**  Their headline NaN is on a Qwen3.8-27B-NVFP4-**QAD**
file (attention in E4M3) that this box does not hold, so the FP8 overflow is verified from the code path
(`batched_mul_mat_traits<F16>` = `CUBLAS_COMPUTE_16F`) and covered by the op oracle at the new default, not
reproduced.  The assessment DID find a real defect — in *our* tree: `test-backend-ops -o MUL_MAT_ID` aborts on any
build where the cuBLAS BF16 arm is reached with a converted src0, because a graph-lived `bf16_src1_cache` block is
reserved above the `MUL_MAT_ID` fallback's three plain pool blocks (r414, `INVARIANTS.md` r414 — fixed and shipped in
this release, which is why their claim did not hold until it was).  The K/V fusion's trim of `try-fuse.cu` is a
pre-existing r383 re-cut artifact (the intermediate trees of blocks `0000`-`0015` are brace-unbalanced there and
block `0016` restores the tail); it does not affect the shipped tree, the matcher's insertion point exists at `0011`,
and it is recorded under `TODO` for the restructure campaign.

**Publication.**  Tag `v18-81a22ceb7-r415` (annotated, on `a343d8095`), pushed; the four assets are attached
(`patches.tar.gz` 2 830 008 B, `rdna-boosts-all.patch` 9 313 309 B, `release.json` 3 536 B, `SHA256SUMS` 2 974 B) and
both tag-triggered runs are green (`Validate delivery set`, `Release patch set`) as is `main`'s.

| item | value |
|---|---|
| fork `stew675/llama.cpp` `rdna-boosts` | `2cff8fe9d13e6aaab0c20f306f958d19559bf8f4` = `release.json.tip`, read back from the API; `fork-refresh.sh --push` re-cut it from `81a22ceb7` and reproduced both the tip and the tree |
| containers (`--verify-only`, after the worker reported) | **6/6 present** on `sha256:31eda35234a8`, and every moving tag (`full-rocm-10.2`, `full-rocm-10.2-81a22ceb7`, `rocm-10.2`, `latest`) carries this release — the r413 case where two tags lingered on the previous digest does not repeat |
| validation boxes | fingon (gfx1100) and halo (gfx1151) re-cut the set to the same tip/tree, built it, and read `MUL_MAT_ID -p f8_e4m3` 78/78 with unchanged text (`da2e2d192e21` / `6ff72e08d38b`) — the folded PR is text-neutral on all three arches |
| PR #417 | answered and **closed as integrated, not merged** (it carries a `wip/` directory, which the delivery never applies); the reply records the pool-lifetime defect their arm exposed, the credit form, and what could not be verified here |

**Cut.**  Tip `2cff8fe9d`, applied tree `75d49540055a310d1647446f372c769ba826ca60` (r414 was `4d72f6442` /
`4cf053a5b`); optional artifacts re-cut against it (`0100` `587fe2e3c`, `0101` `703273fb6`, cumulative `3a8cc22dc`).
The folded tree differs from the r414 tip + the three PR patches by exactly the 18-line `GGML_CUDA_FUSE_TRACE` census
(checked as a diff, so the fold is content-correct rather than merely green).  Gates: `validate-set.sh` (tree match,
closure 0, optional artifacts, credit, system headers, hygiene), the `all` build at the tip, `check-gen-docs`,
`check-windows-portability`, `check-windows-paths`, `check-shlib-symbols`, `gate-optional-build.sh` (gate 47),
`gate-hc-base-copy.sh` (all four sections, section D negative-tested on r413), gate 38 (0 unexplained), gate 47, and
`gate-prefill-logits.sh` on the folded tree.  `scripts/check-offline-tests.sh` (gate 49) is **not owed**: the change
adds no option to `common/arg.cpp` and replaces no upstream runtime policy.

## 261203.003 (r414, block `0001`) — the BF16 src1 cache is left above a plain pool block by the MUL_MAT_ID fallback, so the free is out of order; found while assessing PR #417 and folded into block `0001`

**Note on the revision.**  This was pushed to `main` as its own revision but never tagged: it ships as part of
`v18-81a22ceb7-r415` (entry 261203.004), which carries its block-`0001` change unchanged.

**How it surfaced.**  Assessing PR #417 (three patches: FP8 cuBLAS at BF16, the NVFP4 MMVQ scale fold, and
Inkling 2's K/V rows from the K clip) the op oracle was run on the arm carrying only its patch 0001:
`test-backend-ops -o MUL_MAT_ID` **aborted** where r413 reads 1097/1097, bisected to that patch alone.  It is not
that patch's arithmetic — it is a pre-existing lifetime bug that the patch makes reachable BY DEFAULT:

```
free: device 0: pool free OUT OF ORDER: freeing 528384 bytes at offset 266368, but the LIFO contract expects
      the newest allocation at offset 301696 (live extent 830080)
ggml-cuda.cu:1788: GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used)) failed
```

Confirmed on the **unmodified r413** build, no PR patches: `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` +
`test-backend-ops -o MUL_MAT_ID -p f8_e4m3` aborts identically (78/78), and `GGML_CUDA_BF16_SRC1_CACHE=0` clears
it, which names the block.

**The defect.**  `bf16_src1_cache_put()` reserves a GRAPH-LIVED block on the device `pool_stack`, but the pool is
a LIFO and `ggml_cuda_mul_mat_id`'s sort/scatter fallback holds three PLAIN pool allocations (`ids_buf_dev`,
`src1_sorted`, `dst_sorted`) across a matmul call — so the graph-lived block sits above blocks that are freed
first.  `TODO` #298's rule orders the block against the temporaries of *its own* function and cannot see a
caller's three.  Enumerating every `ggml_cuda_pool_alloc<` in `ggml-cuda.cu`: this fallback is the only scope in
the backend shaped that way.  Reached when `compute_type` is BF16 **and** the src0 needs its own conversion (an
F8_E4M3/NVFP4 expert table, an F16 src0 under the `bf16` override, `prefer_fp32_acc`); a BF16 *weight* skips the
conversion, which is why it stayed hidden.  **VMM-only**: the legacy pool tolerates an arbitrary free order, so a
`GGML_HIP_NO_VMM=ON` build cannot see it — the likely reason a non-VMM measurement of the same arm was green.

**The fix (block `0001`, +16 lines).**  `ctx.bf16_src1_cache_clear()` at the END of that fallback, while the block
is still the newest live one, so the pop is LIFO-correct and the three destructors unwind.  Not at the start (the
loop's matmul re-reserves it above them), and not in `bf16_src1_cache_put` (it cannot know the caller's state).
`INVARIANTS.md` r414.

| check | r413 | r414 |
|---|---|---|
| `test-backend-ops -o MUL_MAT_ID` | 1097/1097 | **1097/1097** |
| `-p f8_e4m3` + `CUBLAS_COMPUTE_TYPE=bf16` (gfx1201) | **abort** | **78/78** |
| `gate-hc-base-copy.sh` section D (new, gfx1201) | **FAIL** (`OUT OF ORDER`) | **PASS** |
| same arm on gfx1100 / gfx1151 | 78/78 | 78/78 → the arm reports **SKIP** there |

**Arch sweep** (fingon/gfx1100, halo/gfx1151; both boxes re-cut the set themselves and reproduced the same tip
`4d72f6442` and tree `4cf053a5b` — the deterministic-id property checked on two more machines): the tree builds
on both, the coherence text is unchanged on each box's own reference (gfx1100 NVFP4 27B `da2e2d192e21`;
gfx1151 Qwen3.5-4B `6ff72e08d38b` and NVFP4 27B `da2e2d192e21`), and the fallback arm cannot reach cuBLAS on
those arches (F8_E4M3 is declined by MMQ everywhere, so the remaining predicates decide) — the two builds were
proven distinct by `sha256sum build-rocm/bin/libggml-hip.so` (`47308295…` r413 vs `1c03832f…` r414 on halo)
before that reading was accepted.  Section D therefore SKIPs out loud off RDNA4 instead of passing.

**Gate.**  The change is to `bf16_src1_cache_put()` / the device `pool_stack`, whose row in the gate table is
`scripts/gate-hc-base-copy.sh` — it gained **section D**, the arm above, so the class has a permanent instrument
instead of a note: it fails on the r413 build with the assert and passes 78/78 on r414.  Full local ladder, all
green: `validate-set.sh` (applied tree `4cf053a5b`, block closure 0), the `all` build at the tip, `check-gen-docs`
(`4d72f6442`), `check-windows-portability`, `check-windows-paths`, `check-credit`, `check-shlib-symbols` (29
libraries), `gate-optional-build.sh` (gate 47, tree `f08a30d60`), `gate-prefill-logits.sh` (mean KLD −0.000000,
same-top-p 100.000 %, base recorded from r413), and the coherence arms on gfx1201 — Inkling-2-Mini Q8_0 at 15 K
(`9698844c167c`), Qwen3.8-27B-NVFP4-Q8_0 (`23da724c8bdc`), Qwen3.5-4B Q8_0 (`372f4cfa8c70`) — all unchanged from
r413.  The fallback is not reached by any validated model, which is why the text arms are the right oracle here
and the op-level arm is the one that has teeth.

**Re-cut.**  Tip `4d72f6442` (was `174ec3727`), applied tree `4cf053a5b` (was `8dce1b391`); only block `0001`'s
content moved (every other patch differs by its `From <sha>`/`index` line only, verified line-by-line).  Both
optional artifacts were re-cut against the new default tree: `0100` tree `d9271436c`, `0101` tree `c6ac6e41e`,
cumulative `f08a30d60`; `release.json` carries the new tip/tree/hashes and the id `v18-81a22ceb7-r414`.

**Found, not fixed (recorded for review, no action taken here):** `MANIFESTS.md`'s block table lists "the BF16 src1
cache" and "the mmq/mmvq/mmvf signatures" under block `0003` (F2), while the r383 re-cut actually puts
`bf16_src1_cache_put()` and `ggml_cuda_should_fuse_mul_mat_vec_q()` in block `0001` (verified against the block
each line arrives in).  The table is descriptive and the layer rule is satisfied either way, so this is a doc
accuracy nit for the maintainer, not a closure violation.

## 261203.002 (release `v18-81a22ceb7-r413`, publication) — what the tag published, the fork tip read back, and the images in the worker's hands

**Tag.**  `v18-81a22ceb7-r413` (annotated, on `85264fe2`), pushed.  The tag's four assets are attached and the
tag-triggered runs are green:

| item | value |
|---|---|
| GitHub Release | <https://github.com/stew675/llama-cpp-rdna-boosts/releases/tag/v18-81a22ceb7-r413> |
| assets | `patches.tar.gz` (2 824 591 B), `rdna-boosts-all.patch` (9 297 807 B), `release.json` (3 567 B), `SHA256SUMS` (2 974 B) |
| `Validate delivery set` (tag) | **success** (run 47103173406) |
| `Release patch set` (tag) | **success** (run 47103173336) |
| `Validate delivery set` (`main`) | **success** (run 47103170803) |
| fork `stew675/llama.cpp` `rdna-boosts` | `174ec3727c9dc87661aaf6e7adb1e833ad5217a3` = `release.json.tip`, read back from the API; `fork-refresh.sh` re-cut it from `81a22ceb7` and reproduced the tip **and** the tree (`8dce1b391`) |
| trees | applied `8dce1b391de1a24e64f297ac40a8ea18ade16f09`; optional cumulative `c9a57f15f7dd538ab4e94989da88552599a26bbc`; base `b12c13b2` unchanged |

**Images are OWED, and were in flight when this entry was written.**  `scripts/build-containers.sh --verify-only`
right after the tag read **4/6 present** — `full-rocm-10.2`, `full-rocm-10.2-81a22ceb7`, `rocm-10.2`, `latest` on
the r412 digest `sha256:470c60df688c`, with **`full-rocm-10.2-v18-81a22ceb7-r413` and
`rocm-10.2-v18-81a22ceb7-r413` missing**, which is the expected state before the worker finishes.  The watcher on
`radiance` picked the tag up on its first poll (`06:20:02 new release v18-81a22ceb7-r413 … building (attempt 1/3)`)
and builds the ROCm 10.2 line from the TAG's own `scripts/build-containers.sh`; a `--verify-only` must be run after
it reports before the release is called complete (issue #364: a push's exit status is not proof).

**One follow-up doc fix after the tag (docs only, no gate owed).**  `scripts/README.md`'s gate-index row still
described the pre-r413 pad (it lives under `scripts/`, not in the docs-owe-no-gate list).  `b248e833` says
"RDNA4 only by default", names the B0 arch-default arm and why section A forces `=1`, and lists `DEFAULT_ARM`.
The tag's code, `patches/`, `release.json` and `release.json.tree` are unaffected.

**PR #397** was answered with the delivery's own re-measurement (including that his +2.2 % does not reproduce at that
size on r412, while the mechanism and direction do) and closed as adopted, since a `wip/` artifact is never applied.

## 261203.001 (release `v18-81a22ceb7-r413`) — PR #397 folded into block `0001`: the grid-stall pad is a gfx1201 workaround, so it pads RDNA4 only — the extra block was a tail round on gfx1100 (−0.6…−1.0 % tg128) and gfx1151 measures neutral

**What the PR is.**  `@briansp2020` sent one `wip/` artifact (`wip/grid-pad-rdna4-r380/`, a patch to
`ggml/src/ggml-cuda/common.cuh`, +8/−3) with the observation that `ggml_cuda_grid_stall_pad()` works around a
**gfx1201** stall but its switch (`GGML_CUDA_GRID_STALL_PAD`) was **on for every HIP arch**, and that on gfx1100
the padding block can cost a whole tail round.  `=1` keeps today's behaviour, `=0` stays off, unset would pad on
RDNA4 only.  `wip/` is never applied, so "accepting" it means folding the change into the layer block that owns the
helper — **block `0001`** — as the r411/r412 amendments did.  He also wrote, on PR #396's resolution, that he was
happy to close #397 because the delivery already has a pad and the gemma pair gains without it: true, but the
pad's cost is *independent* of that gain, and it is real (below), so folding it keeps both.

**The claim, checked one line at a time.**

| claim | verdict |
|---|---|
| "today it applies on every HIP arch" | **true** — `static const bool on` had no arch term; `DIAGNOSTIC.md` said "on, HIP only", and `archive/work/rdna4-grid-stall-pad/` recorded "Not measured: RDNA3 … elsewhere the cost is one empty block" |
| "the pad fires on gfx1100 decode" | **true** — `GGML_CUDA_GRID_STALL_PAD_DEBUG=1`, gemma-4-26B-A4B: 873 pad lines in a 1-token run (the 6144-block `mul_mat_vec_q_ksplit` site among them) |
| "the extra block costs a tail round" | **true, and measured** — `rocprofv3`, gfx1100, one build: `mul_mat_vec_q_ksplit` at 196 608 blocks runs **18.62 us** unpadded and **20.95 us** padded (175 launches in a 13-token run, ~0.5 % of it) |
| "gfx1100 tg128 loses to the pad" | **true here, smaller than the PR's figure** (see the table) |
| "bit-identical output" | **confirmed** — greedy text identical on gfx1100 (`149 f6d00647c9c7` / `424 6c2dbd85c4ee`) and gfx1151 (`117 ec73cb8199b1` / `436 b1a4d73f5e61`), 0 GPU faults |
| "gfx1151 not measured" | **closed here** — neutral in both arms (no stall observed, no measurable cost), so "RDNA4 only" is a measured default, and `=1` remains the way to force it elsewhere |
| "RDNA4 unchanged by construction" | **confirmed on the implemented change** — old-vs-new binary A/B, the coherence anchor and gate 23 all unmoved |

**Nothing was missing from the pad's coverage.**  A gemma trace on gfx1201 showed one multiple-of-256 launch with no
pad site (block `0011`'s `rms_norm_mul_rope_f32_qk_pair`, 6144 blocks × 256 threads) taking **3.30 us** — faster than
gfx1100's 4.88 us — so that kernel does not stall and no workaround is owed there.

**gfx1100 (`fingon`), r412 tree, one build with the switch forced, 3 rotated rounds, `llama-bench -fa 1 -ub 512
-p 512 -n 128 -r 5 -t 8`, `ROCBLAS_USE_HIPBLASLT=0` both arms:**

| model | pad on (=1, the pre-r413 default) | pad off (=0, the r413 default here) |
|---|---|---|
| gemma-4-26B-A4B-QAT UD-Q4_K_XL tg128 | 167.82 / 169.50 / 169.51 | **170.76 / 170.91 / 170.59** (+0.7-1.0 %) |
| Qwen3.8-27B NVFP4-Q8_0 tg128 | 37.075 / 37.046 / 37.053 | **37.257 / 37.132 / 37.307** (+0.5 %) |
| pp512, both models | flat | flat (within ±0.5 %) |

The contributor's **+2.2 %** does not reproduce at that size: his baseline is r380 + his own gemma4 series on a
different gemma quant, and the delivery's own #396 integration (r411) changed the shape.  Direction and mechanism
do; the delivery records its own magnitude.  On the **r413 build** the shipped default was then checked against an
explicit `=0` (same binary, 3 rotated rounds): gemma tg128 169.62/170.64/170.59 vs 169.08/170.11/170.88 and 27B
37.305/37.310/37.309 vs 37.321/37.324/37.169 — the `unset` default **is** the off arm, and the gate's B0 arm proves
the census side (0 pad lines with the switch unset).

**The change.**  Block `0001`'s helper: `mode = getenv() == nullptr ? -1 : atoi()`, `0` returns before the shape
test, and after the shape test `mode < 0 && !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)`
declines.  The arch test sits after the shape test exactly as the PR proposed, so a launch that never pads reads no
device, and the gfx1201 path is unchanged (there is no old-vs-new delta: 27B tg128 20.583/20.586/20.599 against
20.573/20.583/20.580, gemma 101.99/102.15/102.07 against 102.16/102.05/102.08).  `=1` forces every HIP arch (the
A/B arm and the pre-r413 behaviour), `=0` is off everywhere.

**The gate found a real hole in itself.**  `gate-grid-stall-pad.sh`'s section A relied on the DEFAULT for its pad
arm (it passed only `GGML_CUDA_GRID_STALL_PAD_DEBUG=1`), which is why running it on gfx1100 first reported
`getrows_pad never padded get_rows_float …` and `mmid_pad never reached the refusal branch`: the arms were vacuous
there.  Two fixes: **A now FORCES `=1`** like section B (fixed in its own commit, `93362ffc`), and a new **B0** arm
runs the switch UNSET, reads the arch out of the run's own probe log — the *selected* device, so
`HIP_VISIBLE_DEVICES` is honoured where a bare `rocminfo` lists every agent — and asserts the census **both ways**
(RDNA4 pads, everything else does not) plus text equality against the `=0` arm.  That makes the gate runnable on a
gfx1100/gfx1151 box and is the arm that pins the DEFAULT, which no forced arm can.

**Release ladder** (all at the tag's tree `8dce1b391`, fork tip `174ec3727`; base `81a22ceb7` unchanged, so this is
a **re-cut, not a re-base**: no new upstream, no file-set reconciliation owed beyond the rung check, block numbers
unmoved):

| gate | result |
|---|---|
| `scripts/validate-set.sh` | **PASS** — strict fresh-tarball apply, applied tree `8dce1b391`, 19 default + 2 optional, credit **61 rows / 0 debt**, rung file sets **0 unexplained** (blocks 21→21, files 2156→2156, defines 211→211, envs 528→528, options 13→13), closure **0**, Windows lints + hygiene clean |
| `scripts/gate-grid-stall-pad.sh` (gate 23, the change's gate) | **PASS on all three boxes**: gfx1201 (A/A2 forced arms, B dense + `-sm tensor` + MoE, B0 `run arch: gfx1201 -> must PAD`, 491 pad lines), gfx1100 `fingon` (forced arms pass, MoE arm too, B0 `gfx1100 -> must not pad`, **0** lines, text identical), gfx1151 `halo` (B0 `gfx1151 -> must not pad`, 0 lines) |
| the `all` build at the tip (`~/bin/build-llama-rocm`) | **PASS** (whole set, 6m48s incremental; also on the r413 tree on `fingon` and `halo`, 11m40s / 12m23s) |
| coherence, same-seed greedy text (no `-lv`) | Qwen3.5-4B-Q8_0 1 GPU `1c5d32ac537d` (= r412); the gate's dense (`b065f37593b3`), `-sm tensor` (`b065f37593b3`) and MoE (`4ac3a523160f`) arms identical with the pad on and off; gfx1100/gfx1151 arms identical |
| `scripts/gate-prefill-logits.sh` | **PASS 0.000000 / 100.000 %** (27B Q8_0, 40 x 512), journal clean |
| `scripts/fork-refresh.sh --build --gates --push` | reproduced **tip `174ec3727` / tree `8dce1b391`**, `check-shlib-symbols.sh` 29/29, coherence and the KLD point green, pushed; `gh api …/branches/rdna-boosts` reads back `174ec3727` |
| `scripts/check-gen-docs.sh` | **PASS** (no option moved) |
| `scripts/gate-optional-build.sh` (gate 47) | **PASS** — both optional artifacts re-cut onto the new tree, cumulative tree `c9a57f15f`, `all` target, 413 s |
| `scripts/gate-mixed-kv.sh` on the **`fa12`** config (`~/llama-scratch/build-rocm-fa12`) | **PASS 14/14** — op arms 7745/7745 in all three settings, width purity + text on q8_0/{q8_0,q5_1,q5_0,q4_0}, both refusals, journal clean |
| `scripts/gate-rdna3-text-escapes.sh --arm default` | **PASS** (no escape on the HIP compile line; both `test-backend-ops` arms green) |
| **not run, with the reason** | **MTP Protocol A**: no kernel, no arithmetic and no drafting change — the pad moves launch SHAPES only, its text is bit-identical on every arm above, and r412 already recorded the same waiver for a smaller change.  `check-offline-tests.sh` (gate 49): no option added/reordered and no upstream runtime policy replaced.  A 2-device `-sm tensor` arm: gate 23's 3-device arm covers the split, and the change is per-launch, not per-split |

**Re-cut artefacts.**  `patches/` (all 19 blocks re-exported from the canonical applied chain; only `0001`'s content
moved, +10 lines in `common.cuh`, and the `Co-authored-by` trailer), `rdna-boosts-all.patch`, both optional artifacts
re-cut onto the new tree (`0100` `3d53cf700e8b…` / tree `deecc4c3d`, `0101` `258b18675cfb…` / tree `a7a884b84`,
`optional_tree c9a57f15f`), `release.json` (`.tip 174ec3727`, `.tree 8dce1b391`), `DIAGNOSTIC.md` §7.4 (the row now
reads "on, RDNA4 only", with `=1` documented as the force-on), `INVARIANTS.md` r413, `benchmarks/2026-12-03-grid-pad-arch-default.md`,
`patches/README.md` block `0001`, `MANIFESTS.md` gate 23 (the B0 arm), and the gate script itself (B0 + the forced A arms).

**Credit** `Co-authored-by: bsp2020 <bsp2020@gmail.com>` on block `0001`'s message, a `CONTRIBUTORS.md` row
(PR #397) and the block's `patches/README.md` note.

---

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
| 2026-12-02 | 20 | `261202.001-261202.020` | [`WORKLOG-20261202.md`](archive/worklog/WORKLOG-20261202.md) |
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
