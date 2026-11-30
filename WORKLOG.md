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

## 261129.040 (r383) — T7 tail: the cut's closure is **0**, and the delivery is re-cut as 19 LAYER patches (`patches/` + `release.json` + both optional artifacts), with four decisions left open

The Stage-3 tail's last 18 rows were never a rule problem — every blanket variant had already been measured and
rejected — so they were closed one row at a time, on **ownership only**: after each step the chain still
reconstructs the restructured tree byte for byte (`585cce84e79bb0f5fb68dfd9da4fc8d64f0f4f55`) and the 19 exported
patches still `git am` onto it (20 commits incl. the base).

**The three changes that closed 18 → 0** (`INVENTORY-tools/chain-report.txt` → "STAGE 3a TAIL" is the record):

1. **`scripts/check-block-closure.py`: `PARAM_RE`, second scope (6 rows).**  `pool_k`/`pool_v` are a delivery
   struct field in a 0012 header *and* a parameter of the `ggml.h`/`ggml.c`/`kv-pool.cu` pool ops.  A prototype's
   parameter list is **one per line** in this tree, so the delimiter before the type is the **line start**, and a
   multi-word type needs its first word allowed (`struct ggml_tensor  * pool_k,`).  `(?:[({,]|\A)` plus an optional
   `struct|class|enum|union|typename`.  The r382 baseline drops 32 → **31** with it — one r382 row
   (`pool_v`, a local in `qwen4exp.cpp`) was the same collision — so `RATCHET_VIOLATIONS` is 31 from here.
2. **`chain.py`: the include-target rule (1 row, the HEADER row).**  `patches/` is the r382 oracle, so it has never
   heard of the three TUs and three kernel headers the **restructure** created; an `#include` of such a header now
   arrives with the **cut's own** first-appearance block for that file — for a path the r382 set never touches
   (the first attempt took any path's earliest block and pulled **eight** `#include "llama-impl.h"` lines to 0300,
   visible immediately as 0300 going 11 → 17 files; 0300 is also excluded as a creation point).
3. **`INVENTORY-tools/LINE-OWNERS.tsv`, a per-line review table applied *after* the fixpoint (12 rows).**  The
   residue is lines whose own text both declares and uses a name — a token-level attribution cannot disambiguate
   that, which is exactly why the blanket rules failed.  Eleven reviewed rows: the `kq_mask_*` declarations →
   **0004** (their earliest reader), the MTP draft params in `common/common.h` → **0013**, `kv_pool_init_tables`'s
   declaration and call → **0014** (R2(c) at the call), the whole `ggml_cuda_gdn_gather_index` declaration →
   **0005** (its parameter list makes it 0005's dependency, and a member cannot precede its struct), and the two
   `qsa_inps` reads → **0012** (the class they read arrives there).  `chain.py` **fails** if a row stops matching.

**Stage 4, measured.** `patches/` = 19 patches from `~/llama-recut c5a8c66 t7-chain` (the chain's subjects were
already the delivery form, `rdna-boosts: block NNNN: <label>`); `rdna-boosts-all.patch` 130 423 lines;
`release.json` = **`v18-919794500-r383`**, `.tip` **`40fcedf6e`**, `.tree` `585cce84…`, `.optional_tree`
`d64dbd85…`; `apply-all.sh` on a clean `919794500` clone applies all 19 strictly and lands on `585cce84…`.
`check-rung-file-sets.py` reconciles the transition with **three LOSS rows** (all three are add-then-remove/no-op
pairs *inside* the r382 set: `GGML_CUDA_CONV_FUSION_MULTI` and `GGML_CUDA_SLAB_RING_MIB` are read by one r382 block
and deleted by another, and `LLAMA_FTYPE_PREFIX` is upstream's, re-written identically) plus a new **`renumber`
decision kind** — because this transition renumbers the blocks, a per-block file count cannot be compared, so the
check reports it as informational and LOSS/GONE/symbols/set totals still gate.
`optional/0100` and `optional/0101` are re-cut against the new default tree and both apply cleanly; both were
re-exported and their trees recorded.

**Gate ladder at the tip** (the numbers above): build green, **0 warnings**; text arms **`1c5d32ac537d`** (4B 1-GPU
`-sm layer`) / **`1c5d32ac537d`** (4B 3-GPU `-sm tensor`) / **`923e256a18a4`** (35B-A3B 2-GPU prose); prefill-logit
**`0.000000 / 100.000 %`**; layer closure **66**.  The tree is byte-identical to the one gated at 261129.035, so the
rest of that ladder stands rather than being re-run.

**FOUR DECISIONS ARE OPEN (reported before the commit, `AGENTS.md`), and they are why `BLOCK_CLOSURE_STRICT=1
validate-set.sh` has not been recorded yet:**

1. **The credit trailers (`check-credit.sh` fails: 14 rows + 13 debt rows).**  `chain-cut.sh` writes
   `rdna-boosts: block NNNN: <label>` and **nothing else**, so every block lost its `Co-authored-by:` /
   `Reported-by:` / `Suggested-by:` trailers, and old block 0017's `--author` identity (overdoingism, the TQ work)
   is gone too.  A layer block mixes several old blocks' lines, so "which new block carries whom" is a mapping
   decision, not a mechanical one: the measured matrix (`owner-detail.tsv`, old → new, dominant shares) is
   `0000→0012 24 % / 0000 19 % / 0001 17 %` · `0001→0002 51 % / 0001 34 %` · `0002→0013 43 % / 0014 25 %` ·
   `0005→0004 80 %` · `0006→0006 78 %` · `0007→0003 88 %` · `0008→0007 42 % / 0003 37 %` · `0009→0008 37 % /
   0000 19 % / 0001 15 % / 0012 13 %` · `0010→0001 30 % / 0011 20 % / 0007 12 %` · `0011→0010 43 % / 0012 26 %` ·
   `0012→0008 37 % / 0012 30 %` · `0013→0012 65 % / 0013 31 %` · `0014→0014 39 % / 0001 26 % / 0012 22 %` ·
   `0015→0008 63 %` · `0016→0016 91 %` · `0017→0009 75 %`.  Recommended: per **contribution** (each
   `CONTRIBUTORS.md` row re-pointed at the new block that carries *that feature's* code, one trailer set per
   block, pinned in a table so a re-cut cannot drift), with the `author` form for the TQ block (`0009`).  The
   seven old blocks whose lines are genuinely spread decide whether a contributor also gets a trailer on the
   second/third block — more faithful, noisier.
2. **`wip/prefill-decode-arms` no longer applies** (6 files conflict: `ggml-backend.cpp`, `ggml-cuda-slab.cu`,
   `ggml-cuda.cu`, `llama-context.cpp`, `llama-kv-cache.cpp/.h` — the six files the restructure moved code out of;
   the old blob hashes are not in this repo so `am -3` cannot even build the ancestor).  The artifact was frozen on
   2026-11-23 as a code reproduction and the 2026-11-24 decision makes `wip/prefill-decode-arms-v2` its replacement,
   so re-cutting it would contradict both.  Recommended: move it to `archive/work/` with this record (the AGENTS
   path for a candidate that is finished with) rather than re-cut a frozen design.
3. **The one allowlisted closure row is now vacuous.**  R2(c) moves the four `kv_pool_invalidate()` call lines (and
   the declaration) to 0014, so the cut reads **0 with `--allow /dev/null`**: the 0012 → 0014 edge the register
   accepted is gone by attribution.  `BLOCK-CLOSURE-ALLOW.tsv`'s own rule says a row that stops matching is deleted
   in the commit that removes it — which also empties `TODO` #400's *closure* premise (the writer-driven pool is
   still a design option, not a layering requirement).
4. **The per-block commit message bodies are gone** with the re-cut: the layer blocks carry the subject only, and
   the per-block documentation has to live in `patches/README.md` (restated by layer) — which, with `MANIFESTS.md`,
   `AGENTS.md`'s numbering section, `INVARIANTS.md` and `TODO` #397, is the remaining doc pass.

**The four decisions, taken (maintainer, 2026-11-29):** ① the credit **trailers are dropped** — `CONTRIBUTORS.md`
is the register, and every row was re-pointed at the LAYER block that carries that contribution's code (with the
r382 block kept beside it for provenance); the `author` form is kept for the one whole-cloth block, so block `0009`'s
commit is `--author` @overdoingism and `chain-cut.sh` reads an optional fourth `BLOCKS.tsv` column for it.
`scripts/check-credit.sh` gained the **`register`** form (recorded, no trailer claimed — neither a claim it could
verify nor debt `--strict` fails), and its docstring + `AGENTS.md`'s credit section state the decision.  ②
`beta/prefill-decode-arms/` **moved back to `wip/prefill-decode-arms/`** with a STATUS block (it does not apply to
the layer tree; `wip/` is never applied) and a CAMPAIGNS row; `beta/` is empty and its README says why.  ③ the
allowlist row was **deleted** (`patches/BLOCK-CLOSURE-ALLOW.tsv` records why, "no rows at r383") and `TODO` #400 was
closed with it — the writer-driven pool was a layering workaround, not a requirement.  ④ the doc pass landed:
`patches/README.md` rebuilt as a per-block **content** reference (the maintainer's review: it had read like a
worklog -- the dated narratives moved to `archive/docs/patch-notes-history.md` and each block now carries an
inventory of what it adds, its knobs, its notes and its gate), `README.md`'s block table, `MANIFESTS.md`'s apply order (dated per-block
verification rows kept as history), `AGENTS.md`'s numbering section + credit section + the `patches/` layout row,
`INVARIANTS.md` (r383), `TODO` #397 closed as done-by-construction, and the stale block counts in
`make-patches.sh`/`validate-set.sh`/`gate-per-block-build.sh`.

**CORRECTION (asked, and worth recording): the applied tree is NOT the r382 tree.**  The release commit's wording
("the tree is unchanged from r382") was wrong, and the campaign's `COLD-START.md` had the same slip ("the dev tree
equals the reference chain's tree").  Measured 2026-11-29 by tree comparison and a whitespace-normalised line multiset:
r382 applies to **`c1d8dbbb…`** (4 934 files) and r383 to **`585cce84…`** (4 947), with **4 909 files byte-identical**,
**25 changed** (losing 3 568 lines: `llama-kv-cache.cpp` −1 896, `llama-model-loader.cpp` −1 297, `llama-context.cpp`
−385, `mmvq.cu` −298, ...) and **13 TUs added** (4 355 lines, the seam extraction), 0 deleted.  Normalising
indentation leaves a 63-distinct-line delta, every one a move artefact (a `static` helper that became a class member,
an inline statement that became `park_refresh_if_any()`, an extracted signature taking `idxs` for `res`, four moved
`#include`s, reworded comments).  So the property the delivery ships is **functional identity**, proven by the oracle
arms above — not source identity.  Recorded in `INVARIANTS.md` (r383, sixth fact) and
`wip/patch-restructure/ACCEPTANCE.md` §1b; for a source diff the base is `919794500`, never the previous release's
applied tree.

**Final acceptance (all measured after the last re-cut):** `validate-set.sh` **green**, and
`BLOCK_CLOSURE_STRICT=1 validate-set.sh` **green with 0 unexplained** — checksums, base tree, strict apply of all 19
patches (tree `585cce84…`), block-tree scans, both optional artifacts + the cumulative order, Windows portability,
the include closure, the credit register (**0 debt**), the rung reconciliation (0 unexplained), and the block
closure (**0 violation(s) -- CLOSED**).  `release.json` = **`v18-919794500-r383`**, `.tip` **`f584ff670`**,
`.optional_tree` `d64dbd85…`; the optional-applied tree builds (`gate-optional-build.sh` PASS) and `0101`'s own gate
reads **14/14**.  The codes' text arms, KLD and layer closure are the ones above: the re-cut moved no byte of the
tree, so they were measured once on it.

## 261129.039 (r382) — T7 step 3: THE CHAIN IS CUT — 19 layer commits from `919794500`, and it reproduces the restructured tree exactly

`INVENTORY-tools/chain_build.py` turns the attribution into rung trees; `~/llama-recut` receives them as one commit
per layer block. Every number here was produced on this tree today (`INVENTORY-tools/chain-report.txt`, "STAGE 3").

| check | value |
|---|---|
| base tree materialised from `919794500` | `916941663346eb86004bed77f74e90fcf9c43126` — **== `release.json.base_tree`** |
| chain tip after 19 commits | **`585cce84e79bb0f5fb68dfd9da4fc8d64f0f4f55`** — **== the restructured tree** |
| the 19 exported patches, `git am` in order | same tree, **20 commits** (base + 19) |
| end proof "all owners = tip" (rung 0300) | **0 mismatch** over 596 touched files |
| end proof "no owners = base" (rung -1) | **0 mismatch** |
| the cut's own closure (patch mode) | **205** = 5 DEFINE + 45 FIELD + 155 SYMBOL |

Per-block sizes: 0000 408f/+8087 · 0001 35f/+16265 · 0002 3f/+1843 · 0003 26f/+5666 · 0004 14f/+7926 · 0005 12f/+4196 ·
0006 9f/+4412 · 0007 322f/+8107 · 0008 5f/+16019 · 0009 3f/+725 · 0010 12f/+6093 · 0011 4f/+4120 · 0012 61f/+11895 ·
0013 7f/+1519 · 0014 16f/+5479 · 0015 3f/+801 · 0016 9f/+1634 · 0017 40f/+530 · 0300 11f/+108.

**Three bugs the end proofs caught**, each of which would have shipped a silently wrong patch set — and the reason
the tip proof now *reconstructs* at the 0300 rung instead of returning the tip verbatim (the vacuous version passed
everything):

1. `@@ -a,0 +b,c @@` was shifted by one line: **152 files with a single displaced line** (`#include <cstring>` one
   line early). A hunk-arithmetic bug that no gate would have seen — every file still compiled.
2. The reconstruction dropped the **trailing newline of every created file** (164 vs 165 bytes).
3. **A file's mode is part of the tree and a mode-only change has no hunk**: `generate_cu_files.py` is `100755`
   throughout and the rebuilt copy lost the bit — one file differing by mode alone, enough to change the tree hash.

**What this buys.** The delivery is now expressible as what it always claimed to be: a foundation, then one block per
layer, each adding its own code and its own small amendments, with the *whole* set landing byte-for-byte on the
restructured tree. The next upstream re-base gets the property the campaign was for: a block that touches a file can
be reconciled by its own lines, and a block's rung is the tree a bisect stops at.

**What remains (the Stage 3 tail).** The 205 closure rows, by the cluster table already measured: map rows for the
engine's iface shims (no code), R2(c) anchors for the 13 splices that sit inside upstream functions (no code), the
two genuinely small inversions (0004→0012, 0007→0012), and — because the measurement said there are none — **no
placement code moves** (the 36 DEFINE/FIELD/HEADER rows are "which commit's `+` line carries an existing
definition"). Then: delivery-convention subjects (`rdna-boosts: block NN: …`), `check-rung-file-sets.py` per rung,
`make-release.sh`, `validate-set.sh`, the `optional/`+`beta/` re-cut, the gate ladder at the tip, and T8.

### 261129.040 (r382) — session close-out: the chain is cut and proven; the tail's residue is 18 enumerated rows, and every artifact is pinned by a tag

The session's end state, in the order a reader will need it:

* **The chain exists and is proven** (`WORKLOG.md` 261129.039): 19 layer commits from `919794500`, tip tree
  `585cce84e79bb0f5fb68dfd9da4fc8d64f0f4f55` == the restructured tree, and the 19 exported patches `git am` in order
  onto that same tree. Both end proofs read 0 mismatches over 596 touched files.
* **The tail moved the closure 234 → 18** by attribution only (`261129.039b`, `bf501fc0`), with the tree unchanged.
  The residue is 18 rows in six named clusters; every one is either a name *reuse* (a delivery struct field that is
  also a parameter name) or a *declaration* that must sit with its earliest reader — a per-line review, enumerated in
  `INVENTORY-tools/chain-report.txt` and in `COLD-START.md` §3a with the fix for each.
* **Three instrument rules were re-derived the hard way and are now written down** (`COLD-START.md` §5): the tip
  proof must *reconstruct* (a verbatim shortcut passed everything); a created file keeps its final newline and a
  file's mode is part of the tree; and R2(c) must exclude declaration lines or the ownership fixpoint oscillates.
* **The harness lesson of the day**: `/tmp` is tmpfs here, and 620 MB of this campaign was in it (`627eab34`).  Every
  durable artifact now lives under `~/.cache/rdna-boosts/t7/` or in a repo, `chain_build.py` refuses a tmpfs `--out`,
  and the tools that *were* scratch scripts (`chain-cut.sh`, `BLOCKS.tsv`) are in git.
* **A doc naming a hash must name a reachable one.** `d710a9723` was amended away mid-session and the records still
  named it; the resume point is now pinned by **tags** — `t7-restructured` (`~/llama-restructure`, `f4fb459d4`) and
  `t7-chain` (`~/llama-recut`) — and every document was corrected.  Re-running the attribution from the tag produces
  a byte-identical `owner.tsv`, so the pinning is verified, not assumed.

`COLD-START.md` has been rewritten as the resume point for the next session: the state table, the trees/tags/artifacts,
the six-cluster residue with its fixes, the full Stage-4 order, the operating rules (including the `/tmp` rule) and the
`do not re-derive` facts.
## 261129.039b — the Stage-3 tail: the cut's closure goes 234 → 20 by attribution alone, and the tree does not move a byte

The 205/234 rows were never going to be fixed by moving code. They are **ownership** questions — *which commit's
`+` line carries an existing line* — and the campaign already states both rules:

* **R2(c)** (`SEAMS.md` §4): a line that mentions a later block's symbol **arrives with that block**. When a line
  touches several later blocks it goes with the **latest** of them, because that is the only ordering in which every
  mention on it points down.
* **LAYER-MAP §6** ("the layer that must own it first"): a `#define`, a struct field or a member declaration moves
  **down** to the earliest block that reads it.

`chain.py --fixpoint` (default 8; it converges in **one** round) applies them in that order over the emitted
attribution: **5792 use lines and 103 declarations moved**, then nothing. The cut was then rebuilt, re-exported and
re-measured:

| | before | after |
|---|---:|---:|
| DEFINE | 5 | **0** |
| FIELD | 45 | 17 |
| HEADER | 29 | 1 |
| SYMBOL | 155 | 2 |
| **total** | **234** | **20** |
| chain tip tree | `585cce84…` | **`585cce84…`** (unchanged — ownership moved, content did not) |

**Two things the fixpoint taught, both by measurement rather than by reasoning.** (i) Declarations must be excluded
from rule (a): with both rules able to touch a declaration line the pair oscillates — *409 moves per round, six
rounds running*. (ii) `decl_name()` has to recognise all three declaration shapes (column-0 definition, indented
member, header field); with only the column-0 form, `pool_k`/`pool_v` and `kv_pool_init_tables` stayed with the model
block that declared them, which was 26 of a 44-row intermediate.

**The residue is 20 rows in four named clusters**, and every one is one of two shapes — a name *reused* in a
parameter position (`pool_k`/`pool_v` are a delivery struct field **and** a parameter name in `ggml.h`/`kv-pool.cu`;
the same collision class the checker already fixed for locals), or a declaration that must move down to its earliest
user (`kq_mask_kvs_store`, `kq_mask_pos_2d`, `n_start`, `n_min_adaptive`, `mtp_vocab`, `cache_type_k_set/_v_set`,
`n_concat`, `kv_pool_init_tables`, and one HEADER row). Both treatments are precision work on *attribution*, not a
re-cut and not a block-structure decision — but both change the number the gate reports, so they are the next step
rather than something to call done here.

### 261129.039a — the artifacts leave `/tmp` (they were one reboot from being lost)

Caught by the maintainer: the Stage-3 artifacts were written to `/tmp`, which on these boxes is **tmpfs** — 620 MB of
*RAM* taken from the page cache the models need, and gone on the next reboot.  `AGENTS.md` says it for gate bases
("never `/tmp`"); the same rule now covers every durable artifact of this campaign:

| what | where |
|---|---|
| the 20 rung trees (346 MB) | `~/.cache/rdna-boosts/t7/rungs/` — regenerated by `chain_build.py` in **3 s** (it caches the base/tip contents; the old per-rung `git show` loop was ~24 000 subprocesses) |
| the 19 exported patches (7.3 MB) | `~/.cache/rdna-boosts/t7/cutpatches/` |
| the apply proof's tree (269 MB) | `~/.cache/rdna-boosts/t7/amtest/` |
| the chain | `~/llama-recut` (a real repo) |
| **the block labels** (were a scratch heredoc in `/tmp/rung.sh`) | `INVENTORY-tools/BLOCKS.tsv` |
| **the commit walk** (was that same scratch script) | `INVENTORY-tools/chain-cut.sh` |

`chain_build.py` now defaults `--out` to the cache path and **refuses a tmpfs target** unless `ALLOW_TMPFS_OUT=1` —
the shape `gate-prefill-logits.sh` already uses for its base.  `COLD-START.md` §4 carries the rule.

Two corrections in the same pass: the **FA instances** (`template-instances/fattn-*`) now land in block **0004**,
where `LAYER-MAP.md` §7's "the 279 instances" row puts them (they were falling through to the F3 remainder, 0007 —
block 0004 went from 14 files to **302**, block 0007 from 322 to 9), and the cut's closure read is therefore **234**
(5 DEFINE + 45 FIELD + 29 HEADER + 155 SYMBOL), not the 205 measured before the move: the move is correct and it
exposes the 29 HEADER rows of the R2(c) seam cluster that the remainder block had been hiding.

## 261129.038 (r382) — T7 step 3a: the surface is measured, and the vtable I recommended is the wrong instrument for it (the hook table is for QUESTIONS, not for the engine's API)

Stage 3a was "pay the surface so the cut's closure reaches zero". The first thing it produced is a measurement that
**corrects the recommendation I made an hour earlier**, and the correction is worth more than the code would have
been.

The 195 remaining rows are not one problem. Measured per cluster (each global rule that follows was tried, and is
rejected *with its number*):

| cluster (uses -> introduced by) | rows | names | shape / instrument |
|---|---:|---:|---|
| 0001 -> 0008 | 38 | 37 | engine API called from F1. **13 of the sites are splices inside UPSTREAM functions** (`ggml_cuda_mul_mat_id`, `ggml_backend_cuda_init`, `ggml_backend_cuda_graph_compute`, `ggml_cuda_graph_check_compability`, `ggml_backend_cuda_set_tensor_async`, …) → R2(c) anchors, i.e. attribution, no code. The rest are delivery F1 shims that **cannot leave `ggml-cuda.cu`** (they touch the private `ggml_backend_cuda_device_context`) → a map row, no code |
| 0001 -> 0006 / 0010 / 0003 / 0005 / 0004 / 0007 / 0011 / 0014 | ~80 | ~80 | the dispatcher and F1's own compute/slab path calling families: the 48 `SEAMS-ANCHORS` rows are the enumerated part, the remainder is the same shape unenumerated |
| 0000 -> 0008 | 16 | 7 | the iface field initialisers (`ggml-backend.h`/`.cpp`, F0) naming engine shims → map rows, same story |
| 0012 -> 0014 | 14 | 9 | F5's loader/cache headers declaring the streamed-KV provider's entry points → a **placement** fix (the declaration belongs to the later block's commit) + the one allowlisted `kv_pool_invalidate` row |
| 0004 -> 0012, 0007 -> 0012 | 11 | 11 | FA / the F3 remainder using model APIs: the genuine, small inversions |
| DEFINE 5 · FIELD 18 · HEADER 13 | **36** | 29 | the only rows that need CODE, and they are placement moves: the `#define`/field/`#include` must be **defined by the layer that must own it first** (`LAYER-MAP.md` §6) — no behaviour change |

**The correction.** I recommended "finish the hook table" for this surface. The measurement says that is the wrong
instrument here: the seam table's job is the **questions** F1 asks about F3's state (pageability, residency, the FA
predicate, slab eviction — the seven rows T4 paid, §5.1), not the engine's **operational** API. A 39-row vtable for
`moe_cache_init/update/register/gather/remap/…` would (a) add a second declaration of an API we already own, (b)
lose the compiler's signature checking, (c) need a setter per row — the shape whose half-installed state was issue
#367 — and (d) **not reduce the re-base surface at all**, because the call lines stay exactly where they are. A hook
table changes the *dependency direction*, not the number of splices; for these rows the direction is better fixed by
attribution (`R2(c)`: the line arrives with the callee's block) and, where a shim genuinely belongs to the engine,
by a map row.

**Three global rules tried and rejected, each kept as a flag so the measurement is the argument:**
`--r2c` ("any later symbol mentioned on the line claims it") **212 → 374** — a line that also mentions an F5 API
symbol cascades into the wrong block and becomes the source of new rows. `--func-owner` ("a delivery function
travels with its own block") **212 → 219**. A per-symbol `BLOCK-MAP` row for the engine's iface shims **212 → 195**
— that one is kept, because those 17 rows are a shim's honest owner.

So R2(c) is not a rule that can be applied by a string match; it is a **per-cluster judgement** with eight cases, and
Stage 3a's work is: the four map-row clusters (no code), the anchors for the upstream splices (no code), the **36
placement moves (code, no behaviour change, gated)**, and the two small genuine inversions (0004→0012, 0007→0012).

## 261129.037 (r382) — T7 step 2: the per-line attribution instrument, and the one mechanism (R2(c) seam lines) that stands between it and a zero-closure cut

A block's commit is a set of `+` lines, so the chain cannot be cut by file ownership. `INVENTORY-tools/chain.py` +
`BLOCK-MAP.tsv` are that instrument, and they now attribute the whole restructure.

**What it does.** Takes the whole-set diff `919794500..f4fb459d4 (tag `t7-restructured`)` (587 files, 105 040 insertions, 7 152 deletions)
and, for every added and removed line, finds the block that introduced it from `patches/` by **exact content** —
exact because the restructure moved code verbatim. Ambiguity is resolved in a fixed order (content → same file →
the enclosing definition's owner → the file's block), every line records which rule decided it (`--detail`), and
R2(c) seam lines come from `SEAMS-ANCHORS.tsv`. The old block then maps to the new one through `BLOCK-MAP.tsv` (47
rules; the layer of a *line* still comes from `measure.py`, so the map never decides a layer, only which block a
layer's content lands in).

**Measured result** (`INVENTORY-tools/chain-report.txt`, reproducible):

| | |
|---|---:|
| added lines attributed | **105 040** |
| — by exact content | 71 927 |
| — content + same file / + enclosing symbol / + earliest | 12 983 / 14 625 / 3 728 |
| — enclosing symbol only | 753 |
| — the file's block (upstream line the restructure MOVED) | 655 |
| — the file's block (a NEW line: the restructure's own comments/headers) | 369 |
| removed lines attributed | **7 152** |
| **lines with no block at all** | **0** |

Two supporting changes: `measure.py`'s `PATH_LAYER` now names the seam TUs T5/T7 created (they postdate the map, so
they were falling back to `src/` → F5), and `chain.py` knows the three TUs T4 created (`fusion-predicates.cuh`, the
two `ggml-cuda-gdn-arms.*`), whose enclosing symbols are block 10's — measured, not guessed.

**The open question, and it is one mechanism.** The closure read *on this attribution* is **212** rows, against the
patch mode's 32. The gap is not a defect of the instrument: a layer cut puts every seam line — the dispatcher's
`#include` of a family header, and its call into that family — in the **F1** file, so block 0001 appears to
reference every later block. R2(c) (`SEAMS.md` §4) says such a line **arrives with the callee's block**, and that is
exactly how the r382 patches were cut: each family's patch adds its own dispatch lines. The enumerated anchor list
(58 rows) covers part of the surface (48 F1→F3, 5 F1→F2, 5 F1→F4); the rest — the `moe_cache_*` calls and every
family header's `#include` — is the same shape and unenumerated.

**A general rule was tried and rejected by measurement.** "Any later symbol mentioned on the line claims it" reads
**212 → 374**, because a line that also mentions an F5 API symbol (`llama_get_memory` and friends) cascades into the
wrong block and then becomes the *source* of new rows. It is kept behind `chain.py --r2c` as the record of the
measurement, and it is not the answer.

So the fork, which is a block-structure decision and therefore the maintainer's: **(a)** extend the enumerated anchor
set to every seam include/call line — mechanical, reviewable, ~150 more rows, and it reproduces what the r382
patches already do; or **(b)** leave those lines with their file's block and treat the 212 as the cut's worklist,
deciding each cluster by hand. Stage 3 (the chain) is blocked on that answer, because it decides *which commit each
of those lines lands in*.

## 261129.036 (r382) — T7 unblocked: the chain cuts on LAYER blocks, and the closure checker is corrected from 49 to 32 (the instrument was wrong in both directions)

**Decision 0 (maintainer, this session, do not re-litigate):** *"I 100% confirm layer based blocks as it is the only
way we're going to be able to easily do rebases against upstream in future. We will be dropping the current block
categorizations as a matter of necessity. We can still broadly label them according to the features that they have at
their highest level even if the infrastructure to support those features may be defined in the foundational patch
blocks."*  So the re-cut is `LAYER-MAP.md` §7: **19 patch files** (18 official + `0300`), **each patch spanning many
TUs**, and **a TU receiving hunks from more than one block**.  Today's web-block ids survive **only** as the
attribution oracle inside `patches/`.  Recorded in `COLD-START.md` (decision 0), `TASKS.md` T7, `LAYER-MAP.md` §7.

**Decision 0b (same session):** *re-baseline the closure ratchet to the honest count.*  Done, and the correction is
larger than expected — the delivered **49 was wrong in both directions**:

* **26 false rows removed.** A name in a **comment** is not a use (`park_move` ×2, `qsa_op_supported`,
  `lightning_indexer_op_supported`, `ggml_cuda_lightning_indexer_generic_supported`, `hc_mul_rn`,
  `ggml_cuda_slab_arm`, `ggml_cuda_graph_trace`, `GGML_MMVQ_RDNA4_DECODE_GRID`, `moe_cache_host_pool_requested`,
  `pool_rerank_from_heat_locked`, `moe_cache_serves_in_place`, `MMVF_MAX_BATCH_SIZE_FLAT`-in-`ggml-cuda.cu`,
  `MOE_HOST_POOL_RAM_PCT` ×2, `MOE_EXPERT_SEED`); a name inside a **string** is not a dependency — that is
  `LAYER-MAP.md` §5.3's own rule for the plugin lookups, and it removes the four `ggml_backend_cuda_*_stage_*` rows; a
  name whose definition the **pre-image already had** is upstream's or an earlier block's, even when a block rewrites
  it (`ubatch_reserve` ×2, `ggml_cuda_should_fuse_mul_mat`, `i0_diff`); and a FIELD row whose two spellings are
  **locals** (or a name upstream also uses) is a collision, not a dependency (`q8_1_size` ×3, `slot_bytes`,
  `stage_ok`, `stream_no`, `expert_bounds` ×2).
* **9 real rows added**, all of them hidden by the old filter's worst property: it subtracted every identifier that
  appeared on **any** patch's *context* line, so a later block that **moved** a delivery definition made that name
  look like upstream (`vmm_granularity` ×2, `arena_bytes_delta`, `ggml_cuda_moe_transport_decide`,
  `ggml_cuda_check_fusion_memory_ranges`, `vec_dot_q4_K_q8_1_vdr4_dense`, `ggml_backend_dev_slab_stage_set` ×2,
  `llama_get_ctx_other`).
* **Two classes were structurally broken and are now repaired:** the **ENV** class matched only three accessor
  spellings and not `env_int(` — the delivery's common one — and its `isupper()` filter excluded every ALL-CAPS
  variable; the **DEFINE** class had the same `isupper()` problem (it registered nothing upper-case).  ENV remains
  **inert by construction** (a variable has no declaration point, so its first reader is its introducer) and says so
  in the docstring; its real layering check is the catalogue's own F7 block.
* **49 → 32**, every remaining row real and every one mapped to the layer that must own it first (`LAYER-MAP.md` §6
  rewritten: 16 groups, `ggml_backend_dev_slab_*` ×14 rows being the one bulk group).

The instrument is now: the right **direction** (a definition the pre-image had is not an introduction), **comments
and strings stripped** for uses while the ENV/OPTION classes search their own accessor, `FIELD` restricted to a plain
declaration of a name nothing else uses, `ENV`/`DEFINE` released from the type-oriented `isupper()` test.  Verified:
the **synthetic self-test** still catches a one-line violation of each of the four tested classes (HEADER, DEFINE,
SYMBOL, FIELD) and reads **0** on the legal direction; `--strict` exits 1 at 32, `--max-violations 31` exits 1 and the
default exits 0; `scripts/validate-set.sh` is green end to end (fresh-tarball strict apply, `c1d8dbbb…`, 18 + 1 = 19
default blocks, 2 optional, closure within the ratchet).

**Also added, and honestly flagged EXPERIMENTAL**: `--owners`/`--tree` (measure an *attributed cut* instead of the
patch text — the re-cut's acceptance instrument) and `--export-owners` (derive an owners TSV from `patches/` against
a checkout).  It is **not** wired into `validate-set.sh`, and it is **not yet equivalent** to the patch mode: on
`~/llama-r382-ref` the reverse export reads 14 rows against 32, for three identified reasons (33 454 added lines live
in 24 paths the set ultimately deletes; a cut has no pre-image, so the introducer is decided purely by line
ownership; and the FIELD class loses its "used nowhere else" test).  T7 step 2 owns making the authored attribution
and the patch text agree, and the rung tree byte-for-byte comparison is the check that replaces equivalence.

Next: **Stage 2** — the layer→block mapping table plus the per-line attribution instrument (`owner.tsv`) over the
dev tree at `919794500`, with `unmatched = 0` / `ambiguous = 0` and the two rung proofs (all owners → the dev tree,
no owners → the base).  Then **Stage 3**, the chain.

## 261129.035 (r382) — T7 step 1: the four T5 seam TUs are split along BLOCK lines (nine TUs, one per block), and the split finds the chain's real shape

A block's patch may contain only its own code, and a file is created by exactly one block's commit — so the seam
TUs T5 created had to be cut along block lines before anything can be re-cut.  `patches/` is the attribution oracle
(the earliest block that adds a definition); every function T5 invented is an extracted *statement* and inherits the
block whose code it implements.  **Everything moved VERBATIM.**  Dev tree `f4fb459d4 (tag `t7-restructured`)`.

| file | block | lines | from |
|---|---|---:|---|
| `src/llama-kv-region.cpp` | 0014 | 1 408 | 2 062 (region provider, `kv_window_setup`, pool members/views, the constructor splices, `find_slot_ring`, `kv_memory_breakdown`, `get_n_kv_used`) |
| `src/llama-kv-mask.cpp` (NEW) | 0005 | 295 | the derived kq mask (cache side + the two `llama_kv_cache_context` forwards) |
| `src/llama-kv-park.cpp` (NEW) | 0012 | 394 | parking: `park_*`, `park_compact`, `llama_kv_cache_seq_run`, `seq_park`/`seq_unpark`/`seq_parked`/`can_park`, `seq_rm_scan`, `park_refresh_if_any`, `park_give_up_*` |
| `src/llama-expert-tier.cpp` | 0009 | 534 | `llama_host_experts_mode_apply`, `host_expert_buft`, `host_experts_available_bytes`, `host_expert_layer_of`, `host_expert_selected`, `plan_host_expert_placement`, `report_host_expert_placement` |
| `src/llama-expert-gtt.cpp` (NEW) | 0015 | 701 | `plan_gtt_expert_store` |
| `src/llama-loader-mlock.cpp` (NEW) | 0000 | 149 | `lazy_read::mlock_ranges` |
| `src/llama-context-seams.cpp` | 0009 | 105 | `sched_alt_select`/`sched_alt_for` **+ 0012's `verify_batch_width`** |
| `src/llama-context-mask.cpp` (NEW) | 0005 | 70 | `kq_mask_kvs`, `kq_mask_packed_reachable` |
| `src/llama-state-pipe.cpp` | 0012 | 307 | unchanged — already one block |

**Two attribution corrections, measured rather than assumed.**  COLD-START §3 put `set_host_experts_umem` in block
15 and `verify_batch_width` in block 05; `patches/` says **0014** and **0012** respectively (both: the `+` definition
line, and for the second the *declaration* too).  Neither needs a TU of its own, because both are **later** than the
creator of the file they live in, and a later block amending an earlier block's file is legal — it is the pattern the
r382 set already uses everywhere.

**Interface cost: one declaration.**  `host_expert_layer_of` is de-static'd and declared in `llama-model-loader.h`
beside `host_experts_available_bytes` (which T5 slice 8 did the same for) because the GTT store's planner, now in its
own TU, needs it.  The compiler named it; no reasoning was involved.  Everything else moved free — nine TUs, one
interface line.

**The measurement that matters for the chain: a function body carries several blocks' lines.**  Decomposing each
resulting file into "defined/introduced by which block" found **no new inversion** — the one allowlisted edge survives
(`park_move` -> `kv_pool_invalidate`, 0012 -> 0014) — and exactly four **later-block amendments** of an earlier block's
function, all legal and all of them proof that a block's commit is a set of `+` **lines**, not a set of files:

* 0014's `if (kv_region || kv_pool_page != 0)` decline inside 0012's `seq_park`;
* 0015's `plan_gtt_expert_store(n_layer_trunk)` call inside 0009's `plan_host_expert_placement`;
* 0009's `avail = host_experts_available_bytes()` and 0015's `LLAMA_LAZY_MLOCK_RESERVE_MIB` reserve block inside
  0000's `mlock_ranges`.

So the split makes the **file** boundary honest (an earlier block can now own the file it must create); it does not
remove line-level attribution, which is the chain's real work.  Same finding as T5's "the fragments are the seam",
seen from the cutting side.

**Verified (gates pointed at the dev tree, `ROCBLAS_USE_HIPBLASLT=0`, text arms with no `-lv`, `-t 8`):** build green,
no new warnings; text arms **`1c5d32ac537d` / `1c5d32ac537d` / `923e256a18a4`**; `gate-kv-residency.sh --window-only`
**PASS** and `--pool-only` **PASS** (resident arms leave the placement, counters non-zero); `gate-park-idle-slots.sh`
**PASS** and non-vacuous (`parkoff` differs from `lazyoff` on every request); `gate-prefill-logits.sh`
**0.000000 / 100.000 %**; `gate-host-pool.sh` **59/59**; `gate-host-read-transport.sh` **30/30** including
`mlock-hole` (47 962 MiB of holes left pageable, 322 MiB pinned) and `mlock-nohole`; layer closure **66** (unchanged —
the new files take `src/`'s F5/seam-F6 like their sources).

**Two `check-block-closure.py` gaps found on the way, owed before `--strict` can be trusted.**  (i) A name that
appears on **any** patch's *context* line is subtracted as "upstream", so a delivery symbol whose definition a later
block *moved* is invisible: `host_experts_available_bytes` (0009's) and `plan_gtt_expert_store` (0015's) both vanish
that way, and which direction their edges run had to be read off the `+` lines.  (ii) The checker reads `patches/`
only, so the nine TUs above are measured by nothing until the re-cut exists.

**Open, and asked before any chain is cut (AGENTS.md rule 14):** which block numbering does the chain use — **today's
feature ids**, which is what `patches/` can attribute, or **`LAYER-MAP.md` §7's approved layer numbering**?  Only §7
reaches `BLOCK_CLOSURE_STRICT=1` = 0 (its §6 column moves each of the 49 symbols down to the layer that must own it
first; a re-cut on today's boundaries reproduces the 49 by construction).  And under either numbering the chain has to
be cut by line attribution, not file ownership, for the reason above.

## 261129.034 (r382) -- T7: the block-inversion decision is TAKEN -- option (c), ONE documented row, and the writer-driven pool filed as `TODO` #400

The one illegal edge the split exposes is `park_move` (block 12) calling block 14's `kv_pool_invalidate()`: parking
is a 0012 feature **end to end** (mechanism *and* callers -- `common/common.cpp`'s `common_memory::seq_park`/`can_park`
and the server's `LLAMA_SERVER_PARK_IDLE_SLOTS` are all added by patch 0012), while the attendance pool is 0014's.
The other direction (0014 reading `park_bound`) is legal, so it is **one** edge, not two.

Options measured and ranked (`TASKS.md` T7): **(a) parking into 0014 is rejected** -- the callers are `common/` and
the server, so the mechanism cannot move without either inverting the edge or putting server code in a KV-placement
block; **(b) moving the `park_bound` readers down is pointless** -- legal already, and it would leave window/ring code
dead in a lower rung; **(c) one register row** keeps every block's contents honest and still lets `--strict` read
zero unexplained.  **The maintainer took (c).**

Shipped: `patches/BLOCK-CLOSURE-ALLOW.tsv` (new; the checker's decision register, with the row and its full reason),
and **`TODO` #400** for the only option that would delete even that row -- make block 14's pool **writer-driven** (a
cell/page write stamp instead of being told), whose oracle is `gate-kv-residency.sh`'s pool arms (the r363
stale-page class is exactly this failure mode) plus `gate-prefill-logits.sh` on the QSA shape.

Next in T7: the block SPLIT of the four seam TUs (3-way / 2-3-way / 2-way / clean), then the chain at
`release.json.base`, `make-patches.sh`, `make-release.sh`, `validate-set.sh` + `check-rung-file-sets.py` per rung, and
`BLOCK_CLOSURE_STRICT=1` at zero unexplained.

## 261129.033 (r382) -- **T5 is DONE** (maintainer's declaration) and T7 opens with its blocking measurement: the seam TUs must be split along BLOCK lines

**T5 closed.**  Eleven shipped slices moved **2 442 delivery lines** out of upstream's F5/F6 files into four seam TUs,
each gated by its feature's own instrument, with three further attempts measured and reverted (261129.032) -- the
completion criterion is "every self-contained block out; the fragments are the seam", which the maintainer ruled on
2026-11-29.  Final state: `llama-kv-cache.cpp` 5094 → 3197, `llama-model-loader.cpp` 3783 → 2486,
`llama-context.cpp` 7986 → 7602; new TUs `llama-kv-region` (2 062), `llama-expert-tier` (1 333), `llama-state-pipe`
(307), `llama-context-seams` (136).

**T7's first step is a blocker, and it is now measured.**  T5's TUs follow the *feature*; the delivery's blocks follow
a different line, and a block's patch may not carry another block's code -- the closure checker would fail it.  So:

| TU | blocks inside it | split |
|---|---|---|
| `llama-state-pipe.cpp` | 0012 | clean |
| `llama-kv-region.cpp` | **0014** (provider/pool/window/`find_slot_ring`/`get_n_kv_used`) + **0005** (`kq_mask_*`) + **0012** (parking) | 3-way |
| `llama-expert-tier.cpp` | **0009** (host master/pool) + **0015** (GTT store) + 0000 (`mlock_ranges`) | 2-3-way |
| `llama-context-seams.cpp` | **0009** (`sched_alt_*`) + **0005** (`kq_mask_kvs`, `verify_batch_width`) | 2-way |

The ten functions T5 invented appear in **no** patch (they are extracted statements), so each inherits the block whose
code it implements -- 0014 for the pool/window/ring, 0012 for the parking entry points.  That rule is what keeps the
split honest, and it is written down in `TASKS.md` T7 so the re-cut can be executed mechanically.

## 261129.032 (r382) -- T5: what "complete" can mean, established by trying it -- the remainder is 8 blocks per method plus fragments, and the whole-method shortcut is rejected

The maintainer asked for T5 to be completed fully (option (b): keep going into the small splices).  Two attempts,
both informative, neither shipped:

1. **Moving a rewritten method's whole definition** into a delivery TU (upstream's remainder included) -- applied to
   the loader (`create_tensor` 449 lines, `load_all_data` 466, `add_resident`, `lazy_read::add`,
   `done_getting_tensors`, `init_mappings`, `mark_mmap_used`, 3 helpers; `llama-model-loader.cpp` 3 783 → 1 214,
   1 113 lines out, build green, `gate-host-pool` 59/59) and **reverted in the same session**.  Why: it moves ~1 900
   lines of *upstream* code into our TU, so on the next base upstream's file gets that definition back and our TU
   keeps a stale copy -- a duplicate definition to merge by hand on every re-base, for every such method.  It makes
   re-basing worse.  (Commit `e8610fdc4`, reverted by `ce8ecc837`.)
2. **Extracting `create_tensor`'s delivery runs individually** -- also reverted: of its 18 runs, **8 are
   self-contained blocks and 10 are fragments of upstream control flow** (an `if (...)` header whose body is
   upstream's, a declaration whose scope spans 60 upstream lines, a `for (...)` header, a `continue` inside
   upstream's loop).  A fragment cannot be extracted without rewriting upstream's flow.

3. **A third attempt, also reverted:** extracting the six runs of `create_tensor` that ARE self-contained blocks.
   Each needs `(hparams, buft_list_layer, tn, buft&, flags, op, t_meta, …)` -- the method's own parameter list plus
   its locals -- so the "free" move becomes a 6-8 parameter member per block, and the two `-ncmoe` runs still stay
   behind as fragments.  The compiler named every parameter in one pass (that part works well), but the result is
   *more* interface surface in upstream's method, not less.

**So the honest completion criterion is "every self-contained block", not "zero delivery statements".**  The
fragments *are* the seam, and the seam is what the design wants in the upstream file: one line to re-place.  The
measured state is unchanged from `0979da764` (loader 2 486, tier 1 333 -- both green, `gate-host-pool` 59/59 on that
tree), and `COLD-START.md` §3 now carries this finding so the next session does not re-walk either path.

## 261129.031 (r382) -- T5: the context's scheduling/mask seams (114) and the loader's `mlock_ranges` (125), and the two doors the remainder closes

Two more free moves, both measured before the move and both gated by their own feature's instrument:

* **`src/llama-context-seams.cpp`** (114 lines): `sched_alt_select`/`sched_alt_for` (block 09's second scheduler,
  the one the host-resident MoE offload runs on), `kq_mask_kvs`/`kq_mask_packed_reachable` (block 05's derived
  mask) and `verify_batch_width`.  `llama-context.cpp` **7717 → 7603**.  `gate-prefill-logits.sh` **0.000000 /
  100.000 %**; the alt scheduler and the verify width are visible on the 35B arm.
* **`lazy_read::mlock_ranges`** (125) out of the loader into `src/llama-expert-tier.cpp`.  `llama-model-loader.cpp`
  **2613 → 2488**.  `gate-host-read-transport.sh` **PASS**, including the `mlock-hole` / `mlock-nohole` arms that
  are exactly its oracle ("the `-lme` holes are left PAGEABLE", "322 MiB pinned of 47962 MiB holes").

**T5 running total:** `llama-kv-cache.cpp` 5094 → 3197 (=0014 complete), `llama-model-loader.cpp` 3783 → 2488,
`llama-context.cpp` 7986 → 7603, and four new seam TUs (`llama-kv-region`, `llama-expert-tier`, `llama-state-pipe`,
`llama-context-seams`).  Nothing has needed a semantic decision; every slice was verified by its feature's gate.

**Two doors this session closed by measurement** (they are why the remainder is not "more of the same"):
`llama_model::max_host_weight_tensor_bytes` reaches `llama_model::impl` (defined in its own TU), and the ~800-line
batched state-I/O region (`llama_io_write_host` / `llama_io_read_host`) extends classes that are **upstream's**,
declared in the same file.  Both need a *declaration* moved, i.e. a re-expression of upstream code, which rule 13
puts outside this campaign's scope.

## 261129.030 (r382) -- T5 continues (0012's state pipeline, 269 lines) and T6 gains the RATCHET: a new inversion fails, the 49 old ones do not

`llama_context`'s staged state transport -- the contiguous run of whole members from `state_stage` to
`state_backend` -- moved verbatim into the new TU **`src/llama-state-pipe.cpp`** (269 lines, `llama-context.cpp`
7986 → 7717, zero interface).  `gate-state-pipe.sh` **PASS**: every arm restores 5/5 cycles byte-identical to
`LLAMA_STATE_ASYNC=0` and the batched arms are 0.36-0.64x the synchronous one against a 3.0x bound.

**The ratchet (the maintainer's `middle path`, F3 of the session report).**  `scripts/check-block-closure.py`
gained `RATCHET_VIOLATIONS = 49`, `--max-violations N` and `--strict`: the default **fails only when the count
GROWS**, so a new inversion fails immediately without reddening every push until T7; `--strict` (zero) is T7's
acceptance form, wired as `BLOCK_CLOSURE_STRICT=1` in `validate-set.sh`.  Lowering the constant is part of the
commit that removes an inversion.

**One measurement that closes a door:** `llama_model::max_host_weight_tensor_bytes` is a whole function but is
**not** movable -- it reaches `llama_model::impl`, which is defined inside `llama-model.cpp`, so a move needs that
impl exposed.  "Whole function" is necessary for a free move, not sufficient; the model TU's 827 inside-method
lines have no cheap remainder.

## 261129.029 (r382) -- T5: 0015/0009's loader side leaves `llama-model-loader.cpp` (1 170 lines), and T6 wires the block-closure checker into `validate-set.sh`

The whole delivery block of `src/llama-model-loader.cpp` -- every method that decides **where** a model's expert
weights live -- moved verbatim into the new TU `src/llama-expert-tier.cpp`: `host_expert_buft`,
`set_host_experts_umem`, `host_expert_selected`, `plan_host_expert_placement` (193), `plan_gtt_expert_store`
(653), `report_host_expert_placement` (58), plus the three file-scope helpers they use.  `llama-model-loader.cpp`
**3783 → 2613 (31 %)**.  Interface: **2 de-static'd helpers**, both named by the compiler because a seam line in
`load_all_data` and an upstream-mode splice call them from the cache TU; declared in `llama-model-loader.h`.
1 170 moved lines compared line-for-line against the pre-move file -- exactly those two signatures differ.

**Verification:** build green; **`gate-host-pool.sh` PASS, 59/59 checks over all 13 arms** (including the gate's
own KLD record+compare) -- this is the moved code's oracle on this box; text arms `1c5d32ac537d` /
`1c5d32ac537d` / `923e256a18a4`; layer closure 66.  **`gate-uma-experts.sh` cannot run here**: gfx1201 is
discrete and the GTT store is inert by measurement, so every store arm reads an empty census (recorded as such
rather than passed off as a result).

**T6 (block closure) is wired.**  `wip/patch-restructure/check-block-closure.py` moved to
`scripts/check-block-closure.py` and `validate-set.sh` gained check 11: no block may reference a symbol, header,
`#define`, struct field, CLI option or environment variable a **later** block introduces.  It is **advisory by
default** -- and that is a decision, recorded here: the r382 set reads **49 violations**, and zeroing them *is*
T7's acceptance test, so flipping the default to strict is part of T7's commit (together with `release.json`),
not something that reddens every push in between.  `BLOCK_CLOSURE_STRICT=1` runs it as a hard gate today, which
is exactly how T7 proves the re-cut.  `validate-set.sh` is green with it in place (18 official + 1 temporary, tree
`c1d8dbbb…`).
 -- 1 897 lines out of `llama-kv-cache.cpp` (37 %) across seven slices, and the seam is all that is left

Slice 7 moved the last two whole-function blocks -- `get_n_kv_used` (the **unpadded** extent: the windowed KV's spill
boundary and the pinned-RAM accounting follow the cells that exist, issue #314 F7) and the two
`llama_kv_cache_context` derived-mask forwards (block 05's; slice 4 moved the cache-side definitions).  Zero
interface, one build.

**0014, final:** `src/llama-kv-cache.cpp` **5094 → 3197** (-1 897, **37 %** of upstream's file), `src/llama-kv-region.cpp`
2 062.  Seven slices, and the interface cost is now a measured law rather than a guess:

| the block was | slices | interface |
|---|---:|---|
| already a whole function/member | 1, 3, 4, 5, 7 | **0** (one of them, 7, is 9 lines) |
| statements inside an upstream function/method | 2, 6 | exactly the parameter list (10 constructor inputs; 21 params over 10 members, one a `std::function` because the constructor's context factory is a local lambda) |

What remains of 0014 in the cache TU is the **seam and nothing else**: one call line per hook (10 members), three
one-statement `kv_pool_invalidate()`/`parked.clear()` splices, the `has_v`/`ctx_kv`/view-context statements that
are inherently interleaved with upstream's own tensor creation, and the constructor's signature.  The ~45 lines of
`get_n_kv`'s padding body, `kv_n_pad_prefill_default` and `graph_extra_entries` are blocks **0011/0012** and move
with those features.

**Gate:** `gate-kv-residency.sh --window-only` PASS (19 checks — `get_n_kv_used` IS the window's spill boundary);
`gate-prefill-logits.sh` **0.000000 / 100.000 %** (mandatory: the forwards sit on the derived mask's path); text
arms `1c5d32ac537d` / `1c5d32ac537d` / `923e256a18a4`; layer closure **66**.  Next: **0015, the GTT expert store**
(803 lines in `llama-model-loader.cpp`, gate `gate-uma-experts.sh`).

## 261129.028 (r382) -- T5: **0014 streamed KV is COMPLETE** -- 1 897 lines out of `llama-kv-cache.cpp` (37 %) across seven slices, and the seam is all that is left

## 261129.027 (r382) -- T5 slice 6: the last four 0014 groups leave `llama-kv-cache.cpp` (310 lines), and the two-request arms' teardown turns out to be two gate bugs

0014's remaining blocks were all **statements inside upstream methods** -- the slice-2 shape, whose cost is the
parameter list -- and slice 6 moved them in one pass: the **constructor's** mirror-tensor and page-table splices
(`kv_region_buft_pick`, `kv_pool_mirror_setup`, `kv_pool_layer_tables`, `kv_pool_init_tables`), **`find_slot`'s**
window spill (`find_slot_ring`, 141 lines: the ring scan plus the issue-#297 fallback that evicts a sequence's
oldest cells), **`memory_breakdown`'s** placement walk (`kv_memory_breakdown`), and the
**`clear`/`seq_rm`/`seq_cp`/`seq_keep`/`prepare`** splices (`seq_rm_scan`, and the three parking entry points
`park_refresh_if_any` / `park_give_up_copy` / `park_give_up_batch`).  `src/llama-kv-cache.cpp` **3530 → 3220**
(**1 874 out since T5 began, 37 %**), `src/llama-kv-region.cpp` 2 035.

**Interface: 21 parameters over 10 members.**  One is unavoidable -- the constructor's per-buffer-type context
factory is a lambda over a constructor-local map, so `kv_pool_mirror_setup` takes it as a `std::function` and
returns the mirror context (the only "opaque handle" in the feature).  Four members take `const char * func`:
`__func__` inside a moved body would start naming the *new* function, and this campaign's rule is that no log line
changes, so the caller's name travels with the call.  Everything else is a loop local the statements really read.

**Verification:** build green in ONE iteration (the interface was named from the call sites -- no compiler round
trip this time); `gate-kv-residency.sh --window-only` PASS (window arms, the spill, the accounting table);
`--pool-only` PASS, 56 checks (pool arms, derived size, the two-request stale-page class, the multi-device pool);
`gate-park-idle-slots.sh` PASS and non-vacuous (6 park + 2 unpark moves traced, four arms byte-identical); text
arms `1c5d32ac537d` / `1c5d32ac537d` / `923e256a18a4`; layer closure **66**.  No prefill-logit run: nothing on the
prefill path moved (the derived kq mask moved in slice 4).

**Two gate bugs found by running the section that slice 5 could not reach** (the gate; not the code under test):

1. **A pool-less arm owes no stats file.**  `~llama_kv_cache` returns *before* the write when `kv_pool_page == 0`,
   so `pstale_ref` (`--kv-attendance-pool off`, the resident reference whose counters are never graded) left none
   and was reported as "killed before its cache destructor ran" on every run.  Only the pooled arms owe the file
   now.
2. **A process-group TERM reaches the subprocess worker TWICE** -- the group itself plus the launcher's own
   forward -- and llama-server's handler treats the second as `Received second interrupt, terminating
   immediately` (`exit(1)`) *before* the destructor writes the file.  It is a **race**, and it was proved not to
   be this slice's code: the pristine reference binary wrote the file on one run and the restructured tree did
   not, then both did, then the tree did again on the next two runs.  The gate now signals the **worker once**,
   waits for the file, and signals the launcher after -- which is what makes the pooled arms deterministic.

**The predictor, updated:** six slices, and the split is now clean -- 5 of 6 whole-function blocks cost **zero**
interface, and the two that were statements-in-a-function cost exactly their parameter list.  Nothing in 0014's
move has needed a semantic decision.

## 261129.026 (r382) -- T5 opens: 0014's five slices move 1 564 lines out of `llama-kv-cache.cpp`, and the KV-residency gate's red turns out to be a process-group bug

T5 is the campaign's largest task (9 356 added lines in 7 upstream F5/F6 files, `T5-INVENTORY.md`) and it pays **no
layer debt** — the tree-truthful closure read has no F5/F6 upward reference except the 7 deferred late-bound
lookups.  So it is a *re-base-surface* task, and the maintainer chose **path (a)**: move the large bodies
feature-by-feature, self-contained, *"more work now, but less work in future"*.  Decisions of record (with the
other five of the day) are now in `COLD-START.md` §1.

**0014 streamed KV, five slices, `src/llama-kv-cache.cpp` 5094 → 3530 (1 564 lines out, 31 %), all gated:**

| slice | what moved | gate |
|---|---|---|
| 1 | the whole KV **region/pool provider** block (429) → `src/llama-kv-region.cpp` + `.h`; 12 helpers de-static'd, 2 grow typedefs, the split-buft typedef, `llama_kv_spill_cost` and `g_kv_region_probe` to the header | `gate-kv-residency` |
| 2 | the constructor's **window / attendance-pool decision** (328, one contiguous insertion) → `llama_kv_cache::kv_window_setup(...)`; interface = **10** constructor inputs, every one really read | `gate-kv-residency` 67/67 |
| 3 | **nine whole member definitions** (146, `kv_pool_bytes`, `is_streaming`, `~llama_kv_cache`, the `kv_pool_*` accessors, `grow_regions`): **zero interface** | `gate-kv-residency` 67/67 |
| 4 | the **pool views/accessors** + **block 05's derived kq mask** (360): **zero interface** | `gate-prefill-logits` 0.000000/100.000 % (the mask is prefill code) + `gate-kv-residency` |
| 5 | the **sequence-parking** machinery (304: `park_*`, `seq_park`, `seq_unpark`, `can_park`, `LLAMA_KV_PARK_DEBUG`): **zero interface** | `gate-park-idle-slots` PASS, non-vacuous (6 park + 2 unpark moves traced) |

**The predictor this leaves behind (measured, not assumed):** a block that is *already a whole function* moves for
free — zero interface, one build; a block that is *statements inside an upstream function* costs exactly the
parameter list the compiler names (slice 2: ten inputs, two build iterations, no reasoning).  The four remaining
0014 groups are all inside upstream methods, so they are the slice-2 shape.

**Finding (fixed, `54f5af24`): the KV-residency gate graded a killed arm as a wrong value.**  At slice 5 the
`pstale` section failed with `LLAMA_KV_POOL_DROP=0 reads bad ''`.  Not the code: this build is
`-DLLAMA_SUBPROCESS`, so `llama-server` **forks the worker that owns the KV cache**; the gate signalled the
launcher, the worker survived, its `~llama_kv_cache` never ran, so the `.stats` file (written by that destructor)
never appeared and `pool_field` read the absence as `bad ''` — a *content* failure reported for an arm that never
reached teardown.  Reproduced on a single arm (launcher killed, worker still listening on the port, no stats file).
The fix: `setsid` the arm so it owns a process group, signal the GROUP, wait for the `.stats` **file** (the
destructor's own signal that teardown ran), and fail a killed arm with its own class — *"the arm was killed before
its cache destructor ran (an interrupt, an OOM kill or a hung teardown)"* — so that message can never again be
confused with a wrong value.  Verified on ONE arm: the stats line appears **1 s** after the group SIGTERM.

**Process note, recorded because it cost real time:** the maintainer objected to a full multi-arm gate run when one
arm would answer the question, and interrupted two of them; a later 60-70 s *silent* poll read as a hang and was
interrupted too, and I mis-attributed that to a gate race before re-checking.  The rules that follow are in
`COLD-START.md` §4: run the smallest instrument that answers the question, use the gate's section selectors or a
single arm, never let a command go silent while it waits, and treat "a killed arm graded as a wrong value" as a
gate bug rather than a result.

## 261129.025 (r382) -- the closure check becomes measurable mid-restructure (`measure.py --relocate`), and the family moves are measured to be no-ops

Two findings worth more than the code they replace.

**1. The layer-closure number can now be taken on a restructured tree.**  At 261129.022 I reported that
`layer_closure.py` cannot see a definition move, because `measure.py` takes a symbol's DEFINING file from
`patches/`.  That made the campaign's primary metric useless exactly when it mattered (T4's moves) and left T6's
acceptance ("red on r382, green on the restructured set") untestable.  `measure.py` now has **`--relocate`**: for
each symbol, if the patch-recorded file no longer DEFINES it, the tree decides — and only when exactly one file in
the tree defines it (a prototype is not a definition, a body is).  Every move it follows is written to
`relocations.tsv`; anything ambiguous is reported and left alone.  Measured on the T4 tree: **84 relocations, 0
ambiguous** — and they are all real (the patch authored a symbol in a header that only declares it, or a later block
moved it: `ggml_backend_cuda_stage_*` out of `ggml-cuda.cu` into the hooks TU, `ggml_cuda_slab_*` into the slab,
`mmvq_gdn_epi_*`/`sigmoid_mul_add_*`/`tq1_0_trit` where this campaign put them).  The restructured read is
**66 = 57 seams + 0 inversions + 1 hosted + 7 late-bound + 1 helper** against the r382 baseline's 80: all five
inversions and eight of the nine hosted pairs are *gone*, not merely invisible.  The one residual HOSTED row is
`mmvq.cuh -> mmvq_gdn_epi_log` — F2 code one LAYER-RULES row still files under F3 (a rule written when the GDN
family lived in mmvq.cu); narrowing it is owed **at the re-cut** because it would also re-write the r382 baseline.

**2. The "family moves proper" are (almost) no-ops, and that is a measurement, not an assumption.**  Every F3
family already has its own TU — FA (`fattn-*`), GDN (`gated_delta_net*`/`gdn-conv*`), MoE
(`mmb*`/`topk-moe*`/`moe-weighted-reduction*`), TQ (`tq.cu`), hc (`dsv4-hc*`), PLE (`ple-conv*`), norm/unary — and
`LAYER-MAP.md` §4 already said the 279 `template-instances/*.cu` "need no moves, only the right block".  So the FA
step the plan listed first has nothing to move: its files are all F3 and its contention (`04,05,10`) is *within* F3,
i.e. block assignment, which is T7's business and the maintainer's call.  One piece of family code does still live in
an F2 TU: the GDN **SSM prescan kernels and their launchers** in `mmvq.cu` (`ssm_op_softplus`/`_sigmoid`,
`ssm_gate_beta_fused_q8_0`, `ssm_conv_l2_gatebeta_fused`, `ggml_cuda_op_ssm_*`).  That placement is dependency-bound
**on purpose**: those launchers must compute the same `nwarps`/`rows_per_block` as the dense mmvq weight launch they
replace (`mmvq-rdna-params.cuh` says so in its own comment), and `calc_nwarps`/`calc_rows_per_block` are
upstream-derived functions in `mmvq.cu` — exposing them widens the re-base surface (rule 13's burden of proof) for a
row on a metric that does not measure reference violations.  Recorded in `TASKS.md` T4 as a decision, not a skip.

**Consequence for the plan:** T4's *code* work is complete.  What remains for T4 is nothing; T5 (runtime features /
model-loader seams), T6 (wire the *block*-level checker, which is the one that must go green for the re-cut) and T7
(the re-cut, where the LAYER-RULES row is narrowed and the block assignment of the already-correct files happens) are
untouched.  Tools: `INVENTORY-tools/measure.py` (`--relocate`, `relocations.tsv`).

## 261129.024 (r382) -- `gate-mwr-exact.sh` re-baselined: the anchor was stale, and the gate is green again (`TODO` #399 closed)

Reported at 261129.023 as RED on every build including the pristine reference.  The maintainer's ruling was to fix the
gate if the arm's output is coherent — it is, so the anchor was stale and the fix is a re-baseline, not a bisect.

**Is the output coherent?  Yes (the question that decides stale-vs-broken).**  The `before` arm
(`GGML_CUDA_MWR_EXACT=0 GGML_CUDA_MWR_FOLD_FIRST=0`) reads 862 chars that are a normal greedy continuation — the
model summarising the prose prompt in its `[Start thinking]` block, structurally complete and ending on a clean
clause.  Not degraded output, not a repetition loop, not truncated mid-token.

**The evidence that it is an aged anchor, all re-checked at the re-baseline:** the arm read `d6c6f8229956` on every build
tested, including the pristine r382 reference measured directly; `default == unfused` passes on the same runs (the
fold is bit-identical to the chain it replaces — the claim this gate exists for); `EXACT=0` alone reads a different
text (`386192764202`), so the arithmetic knob is live and the two-switch arm is a real revert; and the census still
reads `fold=163 aside=163 decline=0`, with the two switches taking the fold away (`fold=0 aside=0`).

**What changed in the gate** (`scripts/gate-mwr-exact.sh`): `BEFORE_HASH` re-recorded to **`d6c6f8229956`** with its
`record:` line naming **r382 (a3ca9de0a)** as the build, the r323 origin (`bdd7fc6ee`) kept as history, and the
reason + the four pieces of evidence written into the header — including what a future move means (a real change to
the unfused path → a finding to bisect; or a re-baseline the script owed → re-record with the same evidence, never to
make a moved hash pass).  The arm's *purpose* is now stated honestly: the pre-fold identity can no longer be verified
by text (the arm's text legitimately moved across the ~59 revisions between r323 and r382), so this arm is the
regression detector, while the revert's real claim is carried by `default == unfused` and `contracted != default`.
Message strings that said "== the pre-r324 build" now name the anchor.  Re-run: **PASS on every check**
(`~/.cache/rdna-boosts/t4/logs/gate-mwr-exact3.log`).

`TODO` #399 is closed (issued and retired the same day); the next free handle is `#400`.

## 261129.023 (r382) -- T4: the last four hosted pairs are paid, and all nine are now structurally done

The remaining HOSTED pairs of `LAYER-MAP.md` §5.2, each fixed in the shape its own dependency needs (dev tree
`d04cd31ba`).  No kernel, no dispatch decision and no fusion behaviour changed -- two edits are data plumbing and
one is a relocation.

* **`mmvq.cu -> ggml_cuda_mwr_exact` / `_mwr_debug`** (F3, the MoE weighted reduction).  The mmvq launcher named
  both knobs while serving the down+reduction fold.  They are the *reduction owner's* decisions, so they are now
  taken where the fold is **armed** (`ggml_cuda_mwr_fold_mark`, which already read both) and carried to the
  launcher as `ctx.mwr_fold_contract` / `ctx.mwr_fold_log`, valid exactly when `mwr_fold_experts` is the launched
  node.  `mmvq.cu` no longer includes `moe-weighted-reduction.cuh`, and the fold-aside census reads the armed flag.
* **`dequantize.cuh -> ggml_cuda_tq1_0_trit`** (filed F3 as `common.cuh`).  The trit decoder is a *type* helper
  shared by F2's dequantize rows and the TQ family's kernels, so the 21 lines move out of `common.cuh` -- a header
  the rules file layers per symbol, which is how it ended up under the kernel families -- into `dequantize.cuh`,
  next to the TQ1_0/TQ2_0 rows it serves.  `tq.cu` reads it downward.
* **`mmvf.cu -> ggml_cuda_sigmoid_mul_add_fusable`** (F3, `unary.cu`).  A predicate that BOTH a dispatch TU (mmvf's
  MUL_MAT + sigmoid-mul-add arm) and a family TU (unary's own arm) must ask cannot live at or above the family, or
  the dispatcher grows an upward reference -- the thing this campaign exists to end.  It moves to a new F2 header
  **`fusion-predicates.cuh`** (`static inline`, with its `_disjoint` helper), the same pattern the delivery already
  uses for the shared BF16/q8_1 surface; `unary.cu` drops both definitions and the declaration, and both readers
  include it.  This is the decision flagged at 261129.022 as needing a maintainer call, taken as the least
  surprising of the options: no existing F2 header could host it without a false semantic claim, and a dedicated
  F2 header keeps the DWIM out of `mmvf.cuh`.

**Verified:** build green; text arms `1c5d32ac537d` / `1c5d32ac537d` / `923e256a18a4`; `gate-prefill-logits.sh`
`0.000000 / 100.000 %`; **`gate-tq.sh` 18/18 PASS** (NMSE exactly 0 on 61 `MUL_MAT` + 16 `GET_ROWS` cases, the
three-arm text identity, every census, the dense-model neutrality, a 3-GPU split -- this is the gate for the trit
move); **`gate-host-pool.sh` 59/59, 13 arms, `takeover=0`** (AGENTS pins it for a weighted-reduction read change:
the down fold is a gate-less `moe_cache_fusion_serve()` site); `gate-mwr-exact.sh` green on every check it owns --
and one it cannot pass for an unrelated reason, below.

**Finding (opened as `TODO` #399): `gate-mwr-exact.sh` is RED on every build, including the r382 reference.**  Its
pre-r324 `BEFORE_HASH` anchor (`bd111389f051`) now reads `862 chars d6c6f8229956`, and the **pristine reference
binary reads the identical `d6c6f8229956`** -- measured directly for this entry
(`~/.cache/rdna-boosts/t4/logs/ref-before.log`), so it is an aged anchor, not a regression from anything here.  The
gate's own header forbids re-recording without a deliberate re-baseline, which is why it has not been: that arm is
the only evidence of what the two kill switches restore.  The decision (re-baseline on r382 / bisect the change
that moved the arm / retire the arm and keep `default == the unfused chain`) is the maintainer's, and until then the
gate cannot gate.  Everything else it checks passes: `fold=163 aside=163 decline=0`, `default == the unfused chain`
(1000 chars `9a4e51a510e7`), `EXACT=0` moves the text, the dense arm identical, the host-expert shape identical.

**State of the debt:** all **nine** HOSTED pairs are paid structurally.  The layer-closure number reads **71**
(80 → 75 → 72 → 71) and cannot show the rest, because its symbol table is patch-derived: a *definition* move is
invisible until the T7 re-cut (finding at 261129.022).  The residual rows are artifacts, each verified by grep in
the tree: `ggml_cuda_gdn_epi_enabled` and `mmvq_gdn_epi_type` are `static inline` in `mmvq.cuh`,
`ggml_cuda_tq1_0_trit` is in `dequantize.cuh`, `ggml_cuda_sigmoid_mul_add_fusable` is in `fusion-predicates.cuh`,
and `mmvq_gdn_epi_log` is defined in `mmvq.cu` (F2) with only the GDN TU reading it.  A tree-derived index would
read ~66, with the dispatcher's read of the GDN kill switch reclassified as a legal seam.  **T4's remaining work is
the family moves proper (FA, MoE, TQ) -- the hosted-move debt is closed.**

## 261129.022 (r382) -- T4's GDN step: all five GDN entry points leave mmvq.cu, and the closure metric's frozen index shows up

T4's first family move (LAYER-MAP.md §5.2 item H-1), in the approved order.  The GDN family's matchers were
implemented in F2's hottest TU; they now live in `ggml-cuda-gdn-arms.cu` / `ggml-cuda-gdn-arms.cuh`, moved
**verbatim**, in two commits:

* `286b4634c` -- the SSM **conv-input** fold and the **pre-scan** chain (`ggml_cuda_ssm_conv_in_try_fuse`,
  `ggml_cuda_ssm_prescan_match_at`, `ggml_cuda_ssm_prescan_try_fuse` + their `static` impl), 187 lines.  They
  read only `common.cuh`, `gdn-conv.cuh` and mmvq's PUBLIC entry points, so the call is F3 -> F2 = downward.
  `ggml_cuda_gdn_epi_enabled()` moved to **`mmvq.cuh`**, not to the GDN TU: F2 reads that knob too (the
  alpha/beta/z row concat), and D-B says a knob belongs to the layer that reads it -- moving it into F3 would
  have CREATED an F2 -> F3 inversion to clear one.
* `9038bc4ac` -- the **verify-band epilogue** matcher (`ggml_cuda_gdn_epi_verify_try_fuse`).  It needed four
  mmvq internals, so the F2 API widening the map prescribed happened with it, each piece to the home D-B
  points at: `enum mmvq_parameter_table_id` + the host `get_device_table_id(int cc)` and `mmvq_gdn_epi_type` +
  `struct mmvq_gdn_epi_m` to `mmvq.cuh`; `mmvq_gdn_epi_find`/`_log` **de-static'd** and declared there but
  still DEFINED in mmvq.cu (the row-concat arm that stays owns them -- moving them would have made that arm
  the new inversion); and `mmvq_rdna3_0_small_m{,_type,_weight}` + `MMVQ_RDNA3_SMALL_M_MIN` from
  `mmvq-rdna-params.cuh` to `mmvq-rdna.cuh`, because that params header builds on mmvq.cu's
  `calc_nwarps()`/`calc_rows_per_block()` and cannot be included from any other TU (it failed the build
  exactly that way first).

**No device code and no kernel moved**: every relocated line is host-side matcher logic, so the R05 placement
hazard (a re-instantiated or outlined kernel) does not apply.  The instrument that says so is the gate that
exists for these two matchers, run on both builds: `gate-gdn-epi.sh` **PASS** -- the mechanism census fires in
decode AND in the verify band for both the f32 and the Q4_K projection families, the fused text is
byte-identical to the fused-off chain at `-ub 2/4/8/512`, and the fused arm is still ahead of the unfused one
(f32 114.4-115.0 vs 110.8-112.4 t/s, Q4_K 146.8-149.3 vs 144.8-147.9).  Text arms and the prefill-logit gate
were re-run on the second commit and are unchanged: `1c5d32ac537d` / `1c5d32ac537d` / `923e256a18a4`, KLD
`0.000000 / 100.000 %`; and the two T1 op oracles still read `MUL_MAT_ID` **1077/1077** and `FLASH_ATTN_EXT`
**7581/7581**.

**Finding: the layer-closure number is patch-derived, so it lags a definition move until T7.**  `measure.py`
derives a symbol's DEFINING FILE from `patches/` (which patch introduced it), while `layer_closure.py`
re-scans the tree for uses.  So after a definition move the use side updates immediately but the ownership
side still says "defined by mmvq.cu (F3)": the read went 75 -> 72 -> 73, and the *73* contains
`mmvq.cuh -> mmvq_gdn_epi_log`, which exists only because `mmvq.cuh` now DECLARES an F2 symbol the frozen
index still files under F3.  A re-measure with `measure.py --tree <restructured>` does not help (it reads the
patches too).  **Consequence for T6/T7: the closure number only becomes a clean read after the re-cut** -- T6
should either teach `measure.py` to read the tree it is given (it already has `--tree`; the symbol table is
what is patch-bound) or state that the metric is a post-re-cut gate.  Recording it now so nobody tries to
"fix" the 73.

**The op-level A/B, and the instrument's own noise floor.**  `test-backend-ops perf -o MUL_MAT` on the reference
binary and on the GDN build, both with `ROCBLAS_USE_HIPBLASLT=0` (`INVARIANTS.md` §44 -- the first attempt without
it read a +150 % `iq2_xxs` outlier, which is the lottery, not a placement): 301 shapes, **291 within ±3 %**, and
the run-to-run total **+0.18 %**.  The outliers cannot be attributed to the move, because the SAME reference
binary re-run against itself puts **7 of 301 shapes beyond ±3 %** -- including `iq2_xxs` n=5 **-29.6 %**, `q5_K
m=640 n=512` **-20.4 %**, `q4_K m=14336 n=33` **+3.7 %** and `q8_0 m=12288 n=1` **-4.2 %** -- and every
move-vs-reference outlier is one of those shapes.  So the placement is perf-neutral **and** the campaign now has
the instrument's noise floor written down (7/301 shapes, up to ±30 % on the wide-n MMQ/hipBLAS faces), which the
later T4 steps need in order not to chase a 5 % "regression" that a re-run produces on an identical binary.

**Structurally** the five GDN entry points named by the map are all in `ggml-cuda-gdn-arms.{cu,cuh}`, and
mmvq.cu/.cuh carry only mmvq's own epilogue device helper, the shared matcher and the row-concat arm that
reads it.  **Remaining HOSTED pairs (5):** `mmvf.cu -> ggml_cuda_sigmoid_mul_add_fusable` (needs a decision:
the predicate is read by F2's arm and by F3's `unary.cu`, so its F2 home has to be chosen -- `mmvf.cuh` is
semantically wrong and a new F2 "fusion predicates" header is a block-structure choice for the maintainer),
`mmvq.cu -> ggml_cuda_mwr_{exact,debug}` (the MWR fold arm itself has to move: it is MoE family code inside
`ggml_cuda_mul_mat_vec_q`'s dispatch body), and `dequantize.cuh -> ggml_cuda_tq1_0_trit` (a device helper:
the TQ dequantize rows have to move as a family).  Then the family moves proper (FA, MoE, TQ) and T5.

Dev tree `~/llama-restructure` at `9038bc4ac` (three commits on top of the T3 state).  `patches/`,
`release.json`, `optional/`, `beta/` untouched.

## 261129.021 (r382) -- T4's expert-cache step: the F1 seam table is filled per entry, and the layer closure reads INVERT 0

T4's smallest-blast-radius step pays the only real dependency inversions the layer map found, and it is the one
place the design decision of 261129.020 had to hold up: **twelve call sites over seven functions in two F1 files**
(`ggml-cuda-moe-cache-hooks.cu`: `source_pageable` ×3, `upload_pageable`, `serves_in_place`,
`fattn_kv_pair_native_host`; `ggml-cuda-slab.cu`: `evict_slab_range` ×4, `residency`, `resident_bytes`) now go
through the T3 seam table instead of calling F3 directly.  **The 61 F1→F3 sites in `ggml-cuda.cu` were not
touched** — those are the legal one-line-per-op seams.

**The shape is the decided one, and it is per entry, not per table.**  `struct ggml_cuda_moe_cache_ops` grows to
its seven rows (+`resident_bytes`, +`residency`), each row gets its own `..._set_<row>()` setter (the T3
all-or-nothing `..._ops_install()` is replaced — that is the decision, not a dead-code deletion), and the layer
that owns a row fills it: the engine its six from a **file-scope initialiser** in `moe-expert-cache.cu`
(before `main`, and the table's zero-init is constant-initialised, so the order is safe), the FA family
`fattn_kv_pair_native_host` from **`fattn.cu`**, because it is a `static inline` in `fattn-rdna.cuh` and only an
FA-owned TU can take its address (guarded on `GGML_CUDA_NO_FA`, where no staging arena exists at all).

**Each consumer keeps its own "producer absent" answer, and that is what makes the partial table safe.**  The
probes answer `false`, `serves_in_place`/`residency` answer `false`, `evict_slab_range`/`resident_bytes` answer
`0`, and `ggml_backend_cuda_fattn_stage_bound` answers **0** — *not* "assume non-native", which is the naive
whole-struct install that was reverted unbuilt: a NULL FA row there restores issue #367's flat staging reserve
(eight layers of offload on a 12 GiB card).  With the row absent there is no staging arena to reserve, and 0 is
also the native-pair answer, so the shipped build is bit-identical and an FA-less build is inert, not wrong.

**Half the win is includes.**  `ggml-cuda-slab.cu` no longer includes `moe-expert-cache.h`, and the hook TU no
longer includes `fattn-common.cuh`/`fattn-rdna.cuh` (it keeps `moe-expert-cache.h`: its other iface bodies call
the engine, which is the legal seam class — the task's sentence about the three includes is per file, not all
three from both).  Both facts are compile-proven by the build, not by inspection.

**Acceptance, all identical to `bin-r382-ref`** (`~/.cache/rdna-boosts/t4/logs/`): build green;
4B 1-GPU `-sm layer` **100 chars sha=1c5d32ac537d**; 4B 3-GPU `-sm tensor` **100 chars sha=1c5d32ac537d**;
35B-A3B 2-GPU 5246-token prose **82 chars sha=923e256a18a4**; prefill-logit **`0.000000 / 100.000 %`** (GPU
fault journal clean); `gate-host-pool.sh` **13 arms, 59/59 checks**, every text arm one hash, `takeover=0` in the
`fail`/`late` arms, KLD point included; `gate-moe-promise.sh` `seq` **broken=0 repaired=0, stale=1152** (not
vacuous) and the `fault` arm **broken=240 repaired=240, stale=0**, text `595 chars sha=c0e7e91d84c4`;
`check-shlib-symbols.sh` 16/16 libraries resolve.

**Layer closure: 80 → 75, `INVERT 5 → 0`** — exactly the target split (58 seams + 9 hosted + 7 late-bound + 1
helper), with `F1 uses F3` dropping 53 → 48 (the two F1 files' rows are gone).  The T3 anchor list still checks
**58/58 in place**, so the seam scaffolding and this fill are consistent.

**Two findings, neither reconciled:**

1. **The FA row is invisible to every text arm, so the step's own proof is a direct probe.**  Its only consumer is
   the `--fit` staging bound, which no greedy-text or KLD arm exercises — a build with that row absent would pass
   all six acceptance items and be wrong on a memory-tight card.  So the row is asserted directly: a small
   `dlopen` probe (`~/.cache/rdna-boosts/t4/probe_table.c`) reads the seven rows out of `libggml-hip.so` and
   reports **all seven installed**, and a second one (`probe_types.c`) confirms the FA row is the launcher's real
   predicate — native for f16/q4_0/q4_1/q5_0/q5_1/q8_0/iq4_nl/bf16 at cc=1201, staged for every other pair
   (f32 among them, as before).  Worth adding to a gate rather than a probe (issue #367 is exactly this row),
   which is the maintainer's call — a gate is a delivery change.
2. **`gate-moe-promise.sh` defaults `LLAMA_SERVER` to the parked ladder** (`~/llama.cpp/build-rocm/bin/`), so a
   run that overrides only `LLAMA_CLI` reads a **false red**: its `seq` arm dies at `error: invalid argument:
   --host-experts` against that tree's older server, and the `fault` arm then aborts because `LLAMA_CLI` and
   `LLAMA_SERVER` came from different builds.  Both env vars must be pointed at the tree under test (now
   documented in `COLD-START.md` §4).  `gate-host-pool.sh` takes `LLAMA_CLI` alone.  Not a defect in the change
   — recorded so the next session does not chase it, and flagged because the campaign forbids opening that tree.

Dev tree `~/llama-restructure` commit `33989ec9c` (T3 `7b1062a7d` + this).  `patches/`, `release.json`,
`optional/` and `beta/` are untouched — the re-cut is T7.  **T4 still owes the nine hosted moves (§5.2, GDN
first: the one mandatory op-level A/B) and the family moves proper (FA, then MoE, TQ).**

## 261129.020 (r382) -- T4 opened: measuring the expert-cache step first corrected the inversion count from 5 to 12

T4 starts with the expert-cache step (smallest blast radius, pays real debt, gates already exist).  Before
editing, the call sites were measured properly, and that corrected the layer map: the F1→F3 surface is **73
call sites in 3 files** — 61 in `ggml-cuda.cu` (the legal one-line-per-op seams, each arriving with its family's
block), **6 in `ggml-cuda-moe-cache-hooks.cu`** (`source_pageable` ×3, `upload_pageable`, `serves_in_place`,
`fattn_kv_pair_native_host`) and **6 in `ggml-cuda-slab.cu`** (`evict_slab_range` ×4, `residency`,
`resident_bytes`).  So the debt is **12 call sites over 7 functions in 2 files**, not the 5 the map reported:
`measure.py`'s FUNC regex never captured two of them (`moe_cache_residency`, `moe_cache_resident_bytes`), which
is why the name-filtered scan under-counted.  Hardening that extraction is owed to T6, and the corrected scope
is in `TASKS.md` T4.

**The step is blocked on a real hazard, not a chore.**  The hook table cannot be installed with
`fattn_kv_pair_native_host` null: that pointer answers `ggml_backend_cuda_fattn_stage_bound`, and a null entry
makes it report a non-zero bound again — issue #367's flat reserve, eight layers of offload on a 12 GiB card.
A table must be complete-or-absent, so either the FA family also installs that pointer at its init, or the hooks
TU keeps that one call direct until the FA step.  A first attempt took the naive route; it was **reverted
unbuilt** rather than shipped, and the development tree is back at the T3 commit (`7b1062a7d`).  Recording it
because the same shape -- "a half-populated table looks installed" -- is the class of defect that a green gate
ladder does not see.

**Decision taken on the blocker (maintainer, same session): foundation-first provisioning is the rule.**  The
table's shape is the foundation (F1), and each entry is filled by the layer that owns it — the engine six, the
FA family the seventh, at its own init — which only works with **per-entry setters** (a partial install is a
legitimate state whose meaning is "that producer is not present", not a half-working struct swap).  Each
consumer then owns its "producer absent" answer: `ggml_backend_cuda_fattn_stage_bound` answers **0** without the
FA pointer, because a build without the FA family has no staging arena to reserve — identical to the
native-pair branch, so the shipped build stays bit-identical and the FA-less build is inert rather than wrong.
Recorded as **rule R3** in `FOUNDATIONS.md`, together with its two review consequences (do not delete an unused
provision as "dead"; shape a table in the foundation and fill it per entry).  It is the same direction the
closure rule wants — provisioning flows up the block order, usage flows down — and it is why the FA-less case
is a legitimate build rather than an error.

Nothing else changed: `patches/`, `release.json`, `optional/`, `beta/` untouched, and the dev tree is clean at
its T3 state.

## 261129.019 (r382) -- T3: the seam scaffolding is declarations only, and it is bit-identical to the reference

T3 is the layer map's first *code* step and its whole job is to be boring: put the seam scaffolding in place,
change no behaviour, and prove it.  It ships in a new long-lived development tree, **`~/llama-restructure`**
(branch `restructure`, commit `7b1062a7d`; freshly applied from `919794500` with `apply-all.sh`, tip
`a3ca9de0a`, tree `c1d8dbbb…` — the same chain as the reference), so the campaign's own path stays warm for
ccache and `~/llama.cpp` / `~/llama-scratch` are never touched.

**The one missing seam is a hook table.**  The layer map's only real inversions (its §5.1, items I-1/I-2) are
F1 code asking the F3 expert-cache engine five questions directly: `moe_cache_source_pageable`,
`moe_cache_upload_pageable`, `moe_cache_serves_in_place`, `moe_cache_evict_slab_range` (from `ggml-cuda-slab.cu`)
and `ggml_cuda_fattn_kv_pair_native_host` (which is why the F1 hook TU `#include`s `fattn-rdna.cuh`).  T3 adds
`struct ggml_cuda_moe_cache_ops` + `ggml_cuda_moe_cache_ops_install()` / `…_ops()` to
`ggml-cuda-moe-cache-hooks.cuh` with `mmvq-rdna.cuh`'s contract (the engine installs at init, a NULL entry means
"not ours", the caller keeps its pre-install behaviour).  **Nothing installs it and no call site reads it** —
the .cu holds a static pointer and two accessors — which is what makes the step behaviour-free by construction
rather than by measurement.  T4's expert-cache step wires it and pays the inversion.

**The anchor list stopped being prose.**  `INVENTORY-tools/seam-anchors.py` generates
`SEAMS-ANCHORS.tsv` — **58 anchors**, one per dispatcher→family call line (48 into F3, 5 into F2, 5 into F4),
each recorded as *upstream file · layer pair · callee · the enclosing function · the call line* — and
`--check <tree>` re-verifies every one in about a second (**58/58 in place** here).  Anchoring on the enclosing
function, not a line number, is the point: a re-base must see "the call moved inside its function" as in place
and "the function is gone or ambiguous" as drift, and that is what it reports.  The single fusion extension
point is likewise asserted by `grep -c`: one definition of `ggml_cuda_try_fuse`, one call site
(`ggml-cuda.cu:9689`).

**Verification against `bin-r382-ref` (T1's oracle), all bit-identical:** arm 1 4B/1 GPU `-sm layer`
`100 chars sha=1c5d32ac537d`; arm 2 4B/3 GPUs `-sm tensor` the same; arm 3 35B-A3B/2 GPUs on the 5246-token
prose prompt `82 chars sha=923e256a18a4`; prefill-logit KLD **`0.000000 / 100.000 %`** against the T1 base; the
width probe `width_purity=PASS` with **all 18 `arm=` lines byte-identical** to the reference run.  The layer
closure read is **unchanged at 80** (58 seams + 5 inversions + 9 hosted + 7 late-bound + 1 helper): the
scaffolding adds no dependency, in either direction.  `build-rocm` builds green incrementally.

`patches/`, `release.json`, `optional/` and `beta/` remain untouched: T3 changes code only in the development
tree, and the re-cut that turns it into blocks is T7.  Next is T4, family by family, with the op-level A/B on
the GDN arms and the inversion payment in the expert-cache step.

## 261129.018 (r382) -- T2: the layer map is measured, not argued -- 574 files and 1 590 delivery symbols, all assigned, and the block numbering is proposed for approval

The patch-restructure campaign's T2 asks for something reviewable: *"a reviewer can point at any delivery
symbol and say which layer owns it; no symbol is unassigned"*, plus the layer → block numbering (which is the
maintainer's, `AGENTS.md` rule 14, so it is **proposed, not applied**).  Both exist now:
`wip/patch-restructure/LAYER-MAP.md` (the judgement) and `LAYER-MAP-TABLES.md` (the mechanical assignment,
**generated** so it cannot drift), from five tools in `wip/patch-restructure/INVENTORY-tools/`
(`measure.py` + `LAYER-RULES.tsv` for the assignment, `layer_closure.py` + `closure_classify.py` for the
closure read, `render_map.py` for the tables).  Everything below is measured on the pristine r382 tree from T1.

**The assignment.**  **574 files, 0 unassigned** (F0 34, F1 37, F2 24, F3 389, F4 3, F5 55, F6 26, F7 6) and
**1 590 delivery symbols, 0 unassigned** (F0 132, F1 309, F2 89, F3 718, F4 46, F5 183, F6 113, F7 0).  134
files are touched by more than one block and every one of them is listed file-by-file with its blocks and its
seam layers; the 59 kernel/helper TUs are individually assigned, the 279 `template-instances/*.cu` are
instances inside F3, and the 24 deletions + 9 renames are the FA instance set (replaced, not retired).

**The closure read — the campaign's whole point, measured at layer level for the first time.**  **80** upward
*(F(k) uses F(j>k))* references, classified **against the source**: **58 legal seams** (one call line per
family entry from `ggml-cuda.cu`, arriving with that family's block — R2(c), the property that makes a block
independently applicable), **5 real inversions**, **9 hosted family-code moves**, **7 late-bound plugin
lookups**, 1 test-harness helper.  The split the maintainer asked for — **upstream-forced vs
delivery-authored** — is in `LAYER-MAP.md` §5: the 58 seams are upstream's structure and are not debt; **all 5
real inversions are delivery-authored** and are one mechanism in one place (the F1 hook TU and slab calling the
F3 expert cache: 5 direct calls, fixed with one hook table + one registration function — half a session, paid
in T4's expert-cache step); the 7 late-bound ones are upstream's own proc-address idiom
(`ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_region_buft")` from `llama-kv-cache.cpp`) and
are deferrable, not dependencies.  **No separate intermediate campaign is needed.**  Two corrections came out
of the classification pass and are recorded: the first cut counted 24 inversions because a name rule put
`seq_park`/`park_*` in F6 when they are defined *and* called inside `src/` (the KV cache's own mechanism, F5 —
only the server policy is F6), and because a string in a proc-address lookup is not a call.  `closure.txt`
reproduces the 49 block-level violations in ~2 s; `layer-closure-verdicts.txt` carries all 80 with verdicts.

**Three structural decisions the map makes (each measured, each the maintainer's to overturn):**
**D-A** — F4 is the *extension point*, not a museum of every arm: there are 105 fusion-shaped symbols across 20
files and the arms call their own file's `static`s, so gathering them into one TU is a rewrite of ~100
functions (rule 13, and the `DUPLICATE`/`MISSING` classes are how that ends).  Arms therefore stay with the TU
that implements them and F4 owns the ordering TU, the dispatcher's matchers, the switches and the two
`fusion.cu` anchors — measured effect: `F3→F4` 20 → 0, `F2→F4` 12 → 2.  **D-B** — a knob belongs to the layer
whose code *reads* it (`F6` owns the `add_opt()` line, `F7` the catalogue entry): 46 symbols reassigned and
every knob-related upward reference gone.  **D-C** — a test belongs to
the layer it gates, so a red gate names a layer.

**Proposed numbering (awaiting approval):** 18 official blocks re-derived from the layers + the temporary
`0300` — F0 plumbing `0000`; F1 scaffolding `0001` and the all-reduce `0002`; F2 API `0003`; F3 families
`0004`-`0010` (FA, GDN, MoE, small kernels, expert cache, TQ, qwen4exp); F4 `0011`; F5/F6 `0012`-`0017` (model
seams, MTP, streamed KV, GTT store, server, CLI+docs).  The same *count* as today by coincidence, not by
inheritance: §6 of the map names the layer that must own each of the 49 violated symbols first, and the
sentence that decides the campaign is there — today's block 09 is entangled with **five** layers (F0 iface,
F1 transport, F3 cache engine, F5 scheduler-facing struct, F6 parking), so it cannot be one block under any
numbering.

**Evidence for the T1 findings' rulings** (maintainer, this session): the pristine measurement is the truth, so
`MUL_MAT_ID` is **1077/1077** (the `1097/1097` cell was the r383 ladder base's count) and it is corrected in
`ACCEPTANCE.md`; and the source code wins, so the width probe's *"MMB on == off"* docstring sentence is the
defect (`GGML_CUDA_MMB` defaults to 1 and the `T>=512` gate is on the prefill), with the one-line correction
owed at the next re-cut that touches blocks `0005`/`0006`.  Both recorded in `T1-REFERENCE.md` §5.

**Accepted same session (T2 ✓).**  The maintainer approved §7's numbering and asked the next question the map
raises — "how much of this debt is upstream's, how much is ours, and does it need its own campaign?"  Measured
answer, now recorded in `LAYER-MAP.md` §5: of **80** upward references, **58 are upstream-forced legal seams
(not debt)**, **5 are real inversions, 100 % delivery-authored**, 9 are delivery-authored placement (moves), 7
are late-bound proc-address strings (upstream's own idiom; cosmetic, deferred) and 1 is a helper.  **No
separate intermediate campaign is needed** — the 5 inversions are one hook table in one header, half a session,
and they are paid **inside T4's expert-cache step** because a later campaign would re-touch the same files and
re-run the same gates.  `TASKS.md` T4 now carries that as an explicit acceptance criterion, and the 7
late-bound lookups are recorded as explicitly deferred.

Two self-corrections came out of that pass, both in the record: the first cut counted 24 inversions because a
name rule put `seq_park`/`park_*` in F6 when they are defined *and* called inside `src/` (the KV cache's own
mechanism, F5; only the server policy is F6 — 10 phantom pairs), and because a symbol's *name as a string* in a
proc-address lookup is not a call (7 pairs).  `closure_classify.py` now checks the call form in the source.

`patches/`, `release.json`, `optional/` and `beta/` remain **frozen**; no block was cut, renumbered or edited,
and the reference tree `~/llama-r382-ref` was only read.

## 261129.017 (r382) -- the patch-restructure campaign's T1: the pristine r382 reference is reproduced, built, snapshotted and measured on this box; `patches/` is frozen

`wip/patch-restructure/` is the successor to the parked r383 re-base (its verdict: the cost of a rung is now
dominated by the delivery's **own** coupling, `INVENTORY.md`).  Its acceptance oracle is bit-identity against
a pristine r382 reference, so T1 is that reference and it blocks everything else.  **T1 is executed and
awaiting the maintainer's acceptance; it is not a release.**

**The reference.**  A separate checkout `~/llama-r382-ref` (a local clone — not `~/llama.cpp`, the parked
ladder, and not `~/llama-scratch`), `git checkout 919794500`, applied with `scripts/apply-all.sh` only:
base tree `916941663346eb86004bed77f74e90fcf9c43126` == `release.json.base_tree`; applied **tip `a3ca9de0a`
(`a3ca9de0a73e1d4f3c2921c7d16e61895183d15e`) and tree `c1d8dbbb438697b961dd768d3b80a448f12c8fa5`, both equal
to `release.json`**; 19 commits, strict `git am`, no `-3` fallback.  Cross-check that this is the canonical
chain and not a look-alike: the applied block commits are the SHA-1s the parked campaign cherry-picked from
(block 09 `e66f6c5fd` is the SHA `HANDOVER-R08.md` names as R09's source).  `scripts/validate-set.sh` is
**green** (checksums, strict fresh-tarball apply, optional artifacts `0100`→`6cc971a24` and `0101`→
`e3d568acf`, cumulative `optional_tree 48c99ffec`, credit register 0 debt, rung file sets 0 unexplained,
system headers OK).  Built with `~/bin/build-llama-rocm` (ROCm 10.2.0, gfx1201, VMM on) and snapshotted as
`~/llama-r382-ref/build-rocm/bin-r382-ref`; `llama-cli --version` = `1.0.0-dev (build 12616, commit
a3ca9de0a)`.  The CMake **cache** confirms the FA instance set
(`GGML_CUDA_FA_QUANTS=…;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3`).

**The numbers, all measured here** (values: `wip/patch-restructure/ACCEPTANCE.md` §1/§1a; provenance, raw
logs, determinism: `T1-REFERENCE.md`): 4B Q8_0 1 GPU `-sm layer` `100 chars sha=1c5d32ac537d` (4 runs); 4B
3 GPUs `-sm tensor` the same; 35B-A3B Q8_0 2 GPUs `-sm tensor` on the 5246-token prose prompt `82 chars
sha=923e256a18a4` (3 runs); BF16 and q8_0 K/V prose arms `82 chars sha=e4389bb7c932`; Flash-Next IQ4_NL 3
GPUs — the GDN chunked-prefill arm — `106 chars sha=ac335ab63982` with the `-lv 4` census proving the chunked
path ran; 35B-A3B `-ncmoe 48` with `MOE_EXPERT_HEATMAP=load` `82 chars sha=923e256a18a4` (host tier pinned,
100 % residency, 120/120 pool sources); width probe (`27B UD-Q4_K_M`, `P=4096`, `ub 512`, `MMB=0`)
`width_purity=PASS (worst maxdiff 0)`, two runs bit-identical; prefill-logit base recorded from this build
(PPL 5.9325, `build=a3ca9de0a`, sha256 `ce8bb26f…`) and its two-fresh-process self-compare reads **0.000000 /
100.000 %**.  Everything reproducible in a re-run.

**Three findings, reported to the maintainer rather than reconciled** (detail + raw output in
`T1-REFERENCE.md` §5): (F1) `test-backend-ops -o MUL_MAT_ID` reads **1077/1077** on this build, not the
`1097/1097` pre-filled in `ACCEPTANCE.md` §1 — `1097` is the count the *r383 ladder base* gives
(`RUNGS.md`: upstream added 19 cases), so the cell looks carried over from the re-base campaign and the
expectation is the maintainer's call; (F2) the width probe's own docstring claim *"MMB on == off … MMB must
never be reachable here"* is false at `P=4096` — `GGML_CUDA_MMB` defaults to **1** (`mmb.cu`), the prefill is
one 4096-token batch at `ub=512`, so the MMB arm's 18 per-W hashes all differ from the `MMB=0` arm's while
**both arms are width-pure** (the §1 arm is the kill-switch arm, as the table already said); (F3)
`gate-prefill-logits.sh --record` overwrote the previous base at the canonical point name (the recording was
the required action; the WARN line is the only trace of the old one).

**Freeze.**  `patches/`, `release.json`, `optional/` and `beta/` are frozen from now until T2 is accepted —
nothing in T1 touched them, and no patch may be edited to make a check pass.  T2 is the layer map, and the
block numbering that follows it is the maintainer's decision (`AGENTS.md` rule 14), so the re-cut does not
start before that approval.

## 261129.016 (r383) -- R06 lands the MMB, and the re-base's own base turns out to break the decode/verify band: upstream's AMD few-row MMQ WMMA is gated off

R06 (block 06, `e36c79674`) is in on `rebase-r383`: `3b9b04d35` (the block), `f44aedc73` (rung repair) and
`9fab4961e` (this entry's amendment), snapshot `bin-r06`.  The port itself was small in substance -- one file,
four conflict regions, because upstream had moved the whole fusion dispatcher to `fusion.cu`, so the pre-move
text was dropped and block 06's one real hunk (the MMB fused gate+up+GLU arm) went into `fusion.cu` -- plus one
auto-merge defect found by reading (`ggml_cuda_mul_mat_id` is `bool` upstream and the MMB-mmid arm merged as
`return;`).  Green on the default path: 4B `1c5d32ac537d`, 35B-A3B Q8_0 on 2 devices `-sm tensor`
`923e256a18a4` (== bin-r05), `MUL_MAT_ID` **1097/1097**, prefill-logit KLD **0.000000 / 100.000 %** against a
base recorded from bin-r05, the MMB census live (`MMB_CFG` + 79 `MMB_DENSE`) and MMB worth +0.7..1.2 % prefill
on the MoE.

**The finding is not about block 06.**  Two things this rung surfaced are properties of the *delivery's
layering* and of the *re-base's base*:

1. **The blocks are not dependency-closed** (maintainer's decision: leave it, `TODO` #397 hoists a fix in a
   follow-up campaign).  Block 06's files use two symbols block 10 defines (`MMVF_MAX_BATCH_SIZE_FLAT`,
   `bf16_src1_cache` -- hoisted in the rung repair, owned by block 10 in the re-cut), and block 06's `mmb.cu`
   *is* the pre-block-10 MMB activation cache: on a default-on path (the IQ3_S dense prefill, 27B UD-Q4_K_M,
   gfx1201) it aborts on the VMM pool's LIFO free assert where the shipped build is clean.  Block 10 replaces that
   cache with a per-context `mmb_ctx_state` whose evictions go through `pool_stack_kill()`; until R10 the ladder
   runs such shapes with `GGML_CUDA_MMB=0` and the MMB dense/routed validation is owed there.
2. **Upstream's new AMD default breaks `GREEDY-PURITY.md` invariant 1.**  `8d19519d4` (`#32224`) enables the
   few-row MMQ WMMA on RDNA3/RDNA4 for a dense `MUL_MAT` from a per-type column count (Q4_K/Q5_K from 3, Q6_K
   from 5, IQ4_NL from 6, up to 16) -- widths **inside** the decode/verify band, so a W=1..2 decode keeps MMVQ
   and a W>=3 verify takes another family.  `test-logits-width-probe` on 27B UD-Q4_K_M (`P=4096`, `MMB=0`) reads
   `width_purity` **FAIL 0.189196** here against **PASS 0** on the shipped r382.  The arm arrived with the base,
   so every rung from R00 carried it and r383 would have shipped it.  It is now gated **off** at the two
   selection sites (`mmq_few_wmma_arm_enabled()`), reachable only as the A/B/bisect arm
   `GGML_CUDA_MMQ_FEW_WMMA=1` (`DIAGNOSTIC.md` §34, `ENVIRONMENT.md` §34 pointer, `INVARIANTS.md` r383 (R06)),
   NVIDIA untouched.  It is kept rather than deleted because it is worth **2-3x** at n = 4..8 op-level
   (`MUL_MAT` q4_K: n=8 164.4 -> 56.2 us, n=1..2 and n=17 unchanged), and `TODO` #398 asks whether it can be
   turned into the band's *single* arm -- which would satisfy invariant 1 by the uniform choice.

Two items are recorded as owed and do not block R07: `TODO` #397, and the **residual width impurity** --
`width_purity` still reads FAIL 0.176501 with the few-row arm off, so the rung tree (which does not yet have the
delivery's block-07+ band-uniformity work) is not pure for a second, unattributed reason; the probe is now a
per-rung check and the rung that restores it names the block that owes it (if none does by R18 it is a
delivery-code loss in the port, rule 13).  Records: `wip/upstream-rebase-261129/RUNGS.md` §R06, `DECISIONS.md`
D8 + D16, `HANDOVER-R06.md` §11.

## 261129.015 (r383, policy) -- a re-base must not drop delivery code without a measured A/B: R05 nearly lost an 8x FA win

The r383 re-base replaces delivery kernels with upstream's refactored equivalents, one block per rung.  At R05
(block 05, the FA band + native quantized K/V + derived kq mask) two such replacements went in because they
were *correct* and *looked free*: the delivery's two-instantiation K/V tile loader for the mma became
upstream's single implementation with an unconditional `indices ? indices[k] : k`, and the delivery's
`gqa_ratio_eff` threshold quantity became upstream's `ncols2`.  The first was not free.  With a
data-dependent row index the addressing stops being affine, the compiler gives up the unrolled/prefetched
load ladder, and an op-level A/B over the 134-shape `FLASH_ATTN_EXT` matrix (`test-backend-ops perf`,
gfx1201) reads **1581 -> 196 ms (8.0x)** on hsk 128 / GQA 4 / kv 65536 / nb 4096 f16, **2.15x** on q8_0 deep
prefill (kv 45056 / nb 16) and **1.33x** on f16 pp4096, with every decode shape unchanged.  It shipped as
"one uniform select per row, and pp2048/tg128 are inside the noise" -- an end-to-end benchmark is blind to a
kernel that is a small fraction of the step, and a green gate ladder (same-seed text, the FA op matrix,
prefill KLD, gate 50) measures values, not speed.

The delivery's structure is restored, `__noinline__` on the row-list arm included (its own comment records
*why*: inlining both arms costs 16 B/thread of scratch and 25 % of the kernel, `TODO` #302).  The second
deviation was measured too and is **neutral** (median ratio 1.000 over the matrix), and is reverted as well --
nothing measurable argued for it, which is the rule rather than a preference.

New policy `AGENTS.md` rule 13 (and `INVARIANTS.md` r383 with the numbers and the three mechanisms): a
re-base, refactor or cleanup must not drop or re-express delivery code without a measured A/B of *that code*,
with an **op-level** instrument, on the shapes it serves; "upstream's version is cleaner", "it is a copy" and
"it is unreachable" are all claims that need the measurement or a reachability proof.  Items that cannot be
measured on this box (an RDNA3_0-only or NVIDIA-only path) are owed and tracked, not assumed -- R05 owes the
GQA-6 fold to `ssh fingon` (gfx1100) and states the quantized-mma `nstages`/`swz` loss on NVIDIA.
Campaign record: `wip/upstream-rebase-261129/RUNGS.md` §R05.8, `DECISIONS.md` D14.

## 261129.014 (r382, record) -- PR #379 merged and its record moved out of wip/, and the review reply posted

**Merged, not just folded.**  `693a344e`-style merge commit `b0d7199c` brings the contributor's branch in
(`wip/mmb-nvfp4-r366/`: his `README.md`, the two `.patch` files, `logs/`), so his authorship is in `main`'s
history, and the campaign then leaves `wip/` as the rule requires: moved **untouched** to
`archive/work/pr-379-nvfp4-dequant/contributor/`, beside this campaign's own assessment harness, microtest and
logs.  No stub is left behind and `wip/CAMPAIGNS.md` never listed it (it arrived on `main` with the merge, and
left it in the same day).

**The reply** (<https://github.com/stew675/llama-cpp-rdna-boosts/pull/379#issuecomment-7255280963>) records what
reproduced on three arches, the re-derived exactness checks, the one number that did not reproduce exactly (his
VGPR deltas are gfx1100's; gfx1201 moves only the RDNA4 256x128 tile, 241 -> 247), and two things the review owes
him: (a) `mmb_tile_gemm_glu` has its own `load_regs` whose `WTYPE >= 6` arm absorbs 15, so the **fused routed GLU
path gets the register table but not the prefetch** -- a possible further win that is his to make; and (b) the
RDNA4 `nvfp4` mask measurement he offered (`KLD 0.000523 / 98.980 %`, control `0.000545 / 98.873 %`, +18 % prefill)
so the mask question is a measured one rather than an unknown.  Neither is in r382.

**Note the ordering.**  The merge and this move land AFTER the `v18-919794500-r382` tag, so they are record-only:
`release.json.tree` (`c1d8dbbb4`), the patches, the tip and the published assets are untouched by them.

## 261129.013 (r382, release cut) -- tagged, main and the fork pushed, the assets published, and the images building on the worker

**The tag.**  `v18-919794500-r382` on `main` at **`07745adc`** (the promotion commit `98628b19` plus the `.tip`
record), pushed with `main`; the `Release patch set` workflow published the four assets
(`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`) --
<https://github.com/stew675/llama-cpp-rdna-boosts/releases/tag/v18-919794500-r382>.

**The `.tip` trap fired again, and it was caught before anything consumed it.**  The first cut recorded
`916dc4a70` -- the *working chain's* head in `~/llama.cpp`, which is a rebased chain whose committer dates are the
re-cut's wall clock.  `scripts/fork-refresh.sh` reported `release.json .tip does NOT match: 916dc4a70` and printed
the reproducible value, `a3ca9de0a`; two consecutive `apply-all.sh` re-cuts on `919794500` both read it, so the tag
was re-cut (release deleted, tag deleted locally and remotely, `make-release.sh --tip a3ca9de0a`, re-tagged) before
anything had cloned it.  The tree never moved (`c1d8dbbb4` throughout).  The rule is the one `AGENTS.md` states:
`.tip` is what `apply-all.sh` PRODUCES from `.base`, never what the working chain's HEAD says, and it is the only
SHA to record.

**The fork.**  `rdna-boosts` re-cut from `919794500` with `scripts/fork-refresh.sh --build --gates --push`: the
applied tree equals `release.json.tree` (`c1d8dbbb4`), 19 commits, tip `a3ca9de0a`, and the force-with-lease push
took it from `5f16ee8fe` (r381) to `a3ca9de0a`.  Freshness read off the REF, not the commit dates:
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` -> `a3ca9de0a73e1...`.  The branch's newest
commit is dated 2026-10-25 by its author (block `0300`), which is the reproducibility contract, not staleness.

**The images.**  The worker watcher on `radiance` picked the tag up and is running its own
`scripts/build-containers.sh --push --prune` (`~/.cache/rdna-containers/build-v18-919794500-r382.log`); nothing was
built on this box.  A push's exit status is not proof (`CONTAINERS.md`, issue #364), so the `--verify-only` read is
owed when the worker reports -- it is the next entry, not this one.

**One wrinkle, because the tag was re-cut while the worker was already building.**  The watcher polls by tag
CREATION date, so it started on the first `v18-919794500-r382` (whose `release.json` still named the working
chain's tip, `916dc4a70`) before that tag was replaced.  Everything an image is BUILT from is identical -- the
tree never moved and neither did a patch -- but the image labels name the release's canonical tip (the issue #272
provenance work), so the in-flight build would ship a tip that no longer exists in `release.json`.  A one-shot
worker job therefore waits for that build, clears the conclusion and runs the watcher once with
`FORCE_TAG=v18-919794500-r382`, so the published images carry `a3ca9de0a`.  No image content changes; it is the
label that had to be re-cut with the tag.

## 261129.012 (r382) -- PR #379 folded into block 06: the NVFP4 MMB dequant takes its E2M1 table from registers and prefetches its block in `load_regs`, bit-identical, +12 to +18 % prefill on the platforms that reach it

**What it is.** Contributor PR #379 (`@briansp2020`; his tree is `archive/work/pr-379-nvfp4-dequant/contributor/`) makes two small
changes inside `ggml/src/ggml-cuda/mmb.cu`, both in block 06's NVFP4 path.  The dequant (`mmb_dq_row_nvfp4`) ran
inside `store_lds_a`, between the barriers around the LDS write: one `kvalues_fp4` table load per E2M1 value, and
`mmb_pack2`'s round-to-nearest adds on a product that is already exact.  (1) The E2M1 values now come from a table
held in four **registers** (`mmb_fp4_lut4`, three `v_perm_b32` byte permutes per 4 nibbles) and the pack drops the
rounding (`mmb_pack2_exact`).  (2) WTYPE 15 fetches its 36-byte block in `load_regs` like WTYPE 0 (two `uint4` and
one `uint32`), so the load overlaps the previous K step's WMMA instead of serializing between the barriers, with
the UE4M3 scale converted without branches.  `GGML_CUDA_MMB_FP4_PERM=0` restores the old code, which is kept
under template value **WTYPE 19** -- the same weight format, not a new one, and its VGPR counts equal the pre-r382
kernel's exactly.

**The bit-identity is proved, not hashed.**  An UE4M3 scale has at most 4 significant bits and a (doubled) E2M1
value at most 2, so `d * e2m1` has at most 6 and bf16 holds 8: the fp32 product's mantissa ends in >= 17 zero
bits, which makes `mmb_pack2`'s `+0x7fff + RNE` a no-op and `mmb_pack2_exact`'s truncation its exact equal.  The
PR's own exactness checks were re-run here as a standalone HIP harness
(`archive/work/pr-379-nvfp4-dequant/microtest.cpp`), **on gfx1201,
gfx1100 and gfx1151**, 0 bad in every arm: the register table against `kvalues_fp4` over all 16^4 nibble
combinations; `mmb_pack2_exact` against `mmb_pack2` over all 256 scale codes x 256 value pairs; the branchless
UE4M3 against `ggml_cuda_ue4m3_to_fp32`'s **software** branch (the one HIP/RDNA compiles -- the CDNA3 hardware
path is not this one) bit for bit over all 256 codes, including zero, the subnormals, `0x7F` -> 0, `0xFF` -> 240,
the ignored sign bit and the 0.5 factor; a whole 36-byte block register-form-vs-pointer-form over 1 M
random-and-edge blocks; and the 4-byte-aligned `uint4` load the 36-byte stride forces (checked separately, since
it is UB in C++ even though AMDGPU tolerates it -- the same idiom WTYPE 0 has always used).  End to end on
gfx1201 the prefill-logit gate over the two arms reads **mean KLD -0.000000 / same-top-p 100.000 %**.

**What it pays, on the three arch rows this box can reach** (27B NVFP4 (Q8_0 ftype: NVFP4 FFN, Q8_0 attention),
1 GPU, `-fa 1 -ub 512 -ctk/-ctv q8_0`, `llama-bench -r 3`):

| platform | NVFP4 takes MMB by default? | pp512 old -> new | pp2048 old -> new |
|---|---|---:|---:|
| gfx1201 (R9700), **forced** (`MMB_TYPES=nvfp4 MMB_DENSE_TYPES=nvfp4`) | no | 1150.63 -> **1348.30 (+17.2 %)** | 1144.85 -> **1336.76 (+16.8 %)** |
| gfx1100 (`fingon`, 7900 XTX) | **yes** | 1117.40 -> **1266.15 (+13.3 %)** | 1052.29 -> **1180.27 (+12.2 %)** |
| gfx1151 (`halo`, Strix Halo) | **yes** | 473.97 -> **559.58 (+18.1 %)** | 477.08 -> **544.49 (+14.1 %)** |

**RDNA4's default path is untouched**, exactly as the PR says: its weight-type mask excludes `nvfp4`, so the 27B's
FFN GEMMs keep MMQ (pp512 1139.84 -> 1135.57, pp2048 1127.30 -> 1122.99, i.e. noise, `MMB_DENSE` prints no
`nvfp4` line without the forcing) -- which is why this release's canonical gates stay green, and why the win lands
on gfx1100/gfx1151 by default.  The kill-switch arm reproduces the old code's rate (1145.56 / 1135.04, inside the
stock arm's own spread).  **Decode never reaches MMB** (`mmb_min_t` = 512): `tg128` reads 11.30 +- 0.00 in both
arms on gfx1151.  **Registers** (gfx1201, `--save-temps` metadata): the only NVFP4 kernel whose allocation moves is
the RDNA4 256x128 dense tile, 241 -> 247 VGPRs; every other NVFP4 instantiation and both WTYPE 19 ones are
unchanged, and every private-segment size is identical -- no new spills.

**Text and KLD.**  Same-seed greedy text, extracted with `scripts/extract-generated.py`, 3 repeats per side and no
spread anywhere: gfx1201 default arm `215 e24e39a90b07` in all six runs (stock and patched), gfx1201 MMB-forced
arm `220 e303dd43f16b` in all nine (stock, patched and the `PERM=0` fallback), gfx1100 `220 e303dd43f16b` in all
six, gfx1151 identical (raw logs differ only in the `build:` banner and the timing footer).  Canonical prefill-logit
point (`Qwen3.8-27B-Q8_0`, device 0, base recorded from the r381 build): **0.000000 / 100.000 %**.

**Docs/credit.**  `DIAGNOSTIC.md` 10.3 (the kill switch, its default, and why it is never a supported
configuration), the block-06 note in `patches/README.md` (the exactness argument, the three-arch table, and the two
traps: the 4-byte-aligned `uint4` load and that `mmb_pack2_exact` is only equal *because* an NVFP4 product is exact
in bf16), `ENVIRONMENT.md` 10's name list, `CONTRIBUTORS.md` (co-author, `as "brian"` -- the trailer the block
already carried from PR #340), and the block-06 commit message.  `INVARIANTS.md` r382.

**The cut.**  Folded into **block 06** (its own block -- no new block, no renumbering), so blocks 07-0300 were
replayed: the applied tree differs from r381 in `mmb.cu` only, and `git diff` against the PR applied at the r381
tip is empty.  `patches/` regenerated (19 default + 2 optional, `rdna-boosts-all.patch`), the optional artifacts
re-cut against the new tree (`0100` -> `6cc971a24`, `0101` -> `e3d568acf`, cumulative `48c99ffec`), `release.json`
`v18-919794500-r382`, tip **`916dc4a70`**, tree **`c1d8dbbb4`**.

**Gates.**  `validate-set.sh` green (strict 19/19 on a fresh tarball, both optional artifacts and the cumulative
tree, file-set reconciliation "0 unexplained, 1 new" -- the new env var -- credit check 46 handles/42 rows/0 debt).
Whole-set `all` build at the tip.  Coherence on three arches (above).  Prefill-logit: the canonical point and the
two-arm NVFP4 MMB point.  MTP four-axis protocol (dense 27B, two devices, `-n 3000`) -- see the table below.
`gate-optional-build.sh` PASS (gate 47).  `check-gen-docs.sh`, `check-shlib-symbols.sh` (16 libraries, every symbol
resolved) and `check-gpu-faults.sh` clean.

**One decision left open, recorded rather than taken:** with the patch the NVFP4 MMB arm beats the RDNA4 default's
MMQ on this model (pp512 1348 vs 1140, +18 %) and the family-switch KLD point is *inside* the absolute limits
(`0.000523 / 98.980 %`, and no worse than the same-kernel `-ub 256` control at `0.000545 / 98.873 %`), so adding
`nvfp4` to RDNA4's weight-type mask is now a measured candidate.  It moves RDNA4's default *output* for every
NVFP4 model, so it is the maintainer's call and **NOT part of this release**; the numbers above are all a decision
needs (a mask entry is a per-type policy, `AGENTS.md` -- "the MMB per-arch row").  Code, harness and the
full measurement set: `archive/work/pr-379-nvfp4-dequant/`.
**MTP four-axis protocol** (dense 27B Q8_0, `HIP_VISIBLE_DEVICES=0,1` layer split because `-c 102400` does not fit
one card, `-n 3000 --seed 42 --temp 0`, Protocol A with `--reasoning on` for R and `off` for P/C/K): the draft
acceptance and the **clean-stream text** (`scripts/extract-generated.py`, run with no `-lv` at all) are identical
across the two builds on every axis, and the P-axis purity check (plain vs `draft-mtp`) reads the same text:

| axis | r381 acceptance | r382 acceptance | text (both builds) | gen t/s |
|---|---|---|---|---|
| P prose | 0.82211 (1465/1782) | 0.82211 (1465/1782) | `6428 f3109f0fcb4f` | 49.9 / 49.9 |
| C code | 0.87616 (2172/2479) | 0.87616 (2172/2479) | `13121 166f7d8b97bc` | 52.5 / 53.4 |
| K recall | 0.99200 (372/375) | 0.99200 (372/375) | `2174 a87c4318b649` | 58.9 / 58.9 |
| R reasoning | 0.54142 (1856/3428) | 0.54142 (1856/3428) | `12604 b3d9251cc368` | 38.6 / 38.6 |

The acceptance figures are the `-lv 4` arm's line (llama-cli's own speculative stats); the text is a second run per
arm without `-lv`, because `-lv 4`'s INFO interleaves into the stream the extractor slices.

## 261129.011 (r381, verification) -- fingon (gfx1100, PCIe 4.0 x16) verified: the fill probe reads 25.0 GB/s, so r381 is INERT there, layout and text identical to the pre-r381 rule

**The gap this closes.**  r381 was verified on gfx1201 (GPU0 and GPU1 of the primary box) and on nothing else.  The
change alters behaviour only on a link whose fill rate is below 10 GB/s, so the arch-independence had to be checked
rather than assumed: a gfx1100 host is a different kernel set, a different ROCm line in its own build and a different
slot.

**What was run, on `fingon` (RX 7900 XTX, gfx1100, PCIe 4.0 x16, ROCm 10.2.0, Qwen3.6-35B-A3B Q4_K_M
`-ncmoe 30 --host-experts pool`, `-c 8192 -ub 2048`, `prompts/prose-rdna-boosts.txt`).**  The r381 tree was
materialised in a scratch worktree from `919794500` + `rdna-boosts-all.patch` and **its tree compared against
`release.json.tree`** (`27d16d79f`, exact), then built with `~/bin/build-llama-rocm-102`
(`BUILD_DIR=build-r381-102`, 0 errors) -- a non-destructive worktree, so fingon's own branch and build were not
touched.

| | arm A: r381 default | arm B: `GGML_SCHED_STAGE_FILL_KEEPUP=0` (the pre-r381 rule) |
|---|---:|---:|
| fill probe (delivery's own, 5 x 2 MiB pinned) | **25.0 GB/s** (median 84 us) | (skipped by design) |
| verdict | `at or above it`, floor 10.0 | -- |
| `SLAB_INIT transport_req` | 0.62 GiB | 0.62 GiB |
| `SLAB_STATS wide-drop work=` | 3 072.0 MiB | 3 072.0 MiB |
| re-armed at the drop | 3 tables | 3 tables |
| 48-token greedy text | `df3ab1a2efb8` | `df3ab1a2efb8` |

**2.5x the floor, and byte-identical against the pre-r381 rule in layout, eviction, re-arm and text** -- which is the
property the change was designed for: above the floor nothing moves, so a box that stages keeps staging exactly as it
did.  `utilities/h2d-latency/` on the same card reads 25.08 GB/s at 2 MiB pinned (25.6 us 4 B round trip), i.e. the
delivery's probe and the tool agree to 1.5 %.

**Two things learned about the box, recorded because they will bite again.**  (a) `~/bin/build-llama-rocm-714` is the
only build script there by that name and it pins `/opt/rocm-7.14-gfx1100` in a fixed `-B build-rocm`; overriding its
ROCm path to 10.2 to test the canonical line **fails** in `amd_hip_bf16.h` (`__ocml_exp10_f32` undeclared) because
that script lacks the include-order guard the primary box's scripts carry, so `/usr/include/hip` (Fedora's ROCm 7.1)
wins over the 10.2 tree's headers.  The right script is `~/bin/build-llama-rocm-102`, which builds cleanly.  (b) HIP
enumerates **one** device on fingon (`HIP_VISIBLE_DEVICES=1` reports no device), so only gfx1100 device 0 could be
measured.

**The build-script defects that verification exposed are repaired (fingon's `~/bin`).**
`build-llama-rocm-714` there was an old 139-line variant with two defects: it hardcoded `-B build-rocm` with an
unconditional `rm -rf build-rocm` (so a test build wiped the box's canonical one), and it had **no include-order
guard**, so pointing it at another ROCm tree compiled Fedora's `/usr/include/hip` (ROCm 7.1) headers against that
tree's libraries and died in `amd_hip_bf16.h` with `__ocml_exp10_f32` undeclared.  It is now the primary box's
canonical script, adapted for the box: `ROCM_714="${ROCM_714:-/opt/rocm-7.14-gfx1100}"` (the tree is overridable
now, which is what the guard makes safe), `BUILD_DIR` overridable with `build-rocm` kept as the default because
other programs on the host name it, `gfx1100` targets, the re-toolchain refusal, and both guard checks (the flag
reaches the HIP compile line, and the compiler really resolves `<hip/hip_bf16.h>` from the tree).  The pre-repair
file is kept as `~/bin/build-llama-rocm-714.bak-pre-r381`.  Verified three ways: the guard **fires** when
`EXTRA_CMAKE_FLAGS` clobbers `CMAKE_HIP_FLAGS` (`flags.make does not carry -isystem...`, loudly, before any
compile); the case that used to fail now **builds** (`ROCM_714=/opt/rocm-10.2.0-gfx1100`, 0 errors); and the native
7.14 default still builds and runs (`--version` reports Clang 23.0.0, i.e. the 7.14 toolchain).  Both builds pass
`check-shlib-symbols.sh` (16 libraries, every symbol resolved).  fingon's `build-llama-rocm-102` is left alone: it
already carries the guard and works, though it is an older variant than the primary's (no UI options, a pinned
`JOBS=16`, no `GGML_HIP_NO_VMM=OFF`), which is worth aligning at some point rather than today.

**Still not verified on gfx1151 (the Strix Halo APU), and that is stated rather than implied.**  What was checked for
the other arches is the part that could break them: the new translation unit compiles for **gfx1100 and gfx1151** with
the delivery's own compile flags (`-fsyntax-only`, both `--offload-arch`), and no symbol is added to any shared
library (`check-shlib-symbols.sh` clean).  On an APU the verdict is not even asked: the probe only runs inside the
`moe_cache_host_pool_requested()` branch, and the GTT arena path disarms the slab before the carve is decided.

## 261129.010 (r381, docs) -- a web search for the reporter's per-start bimodality finds no published match, but it does find that his per-copy latency is HOST POWER MANAGEMENT, not the link

**Why the search.**  r381 removed every cost the transport added on top of the flip and the reporter confirmed it (#389
S2 back to r368's 65.4 against 65.7, `transport_req=0.00 GiB`, `work=3840`), leaving the flip itself: 2 of 8 fresh
starts land in a slow state that costs ~38 % of L1 prefill and ~30 % of L2 decode, **identically on r368 and r381**.
The maintainer's hypothesis was a chipset-relayed link.  Four parallel searches were run.

**No published report of this symptom exists** (Windows 11, ROCm, R9700, per-start, bimodal H2D latency).  Three
things found are close enough to act on:

* **A per-start bimodal decode on an R9700 (gfx1201) in a ROCm report** -- two stable values, identical output,
  decided at process start, only a restart re-rolls it, slow state clocking *higher* -- whose cause turned out to be
  a **host-side compile-cache load path**, not the link, the clocks or the power manager.  The transferable lesson is
  the trap, not the cause: a per-start bimodality with byte-identical output can be a host artifact.
* **An R9700 llama.cpp report that PCIe ASPM is worth +10.8 % decode on a dense model and ~0 on a MoE**
  (`pcie_aspm.policy=performance`), because L1 exit latency is paid per transaction and a dense model issues many
  small reads per token, and that the setting resets on every reboot.
* **Measured chipset-hop latency**: +0.57 us for one AMD PROM21 hop and +0.92 us for two (vs 0.65 us for CPU lanes).

**The magnitude is what decides it, and it excludes the maintainer's hypothesis in its pure form.**  The reporter's
per-copy cost is 84 us for a 4 B round trip against 37-39 us here, and 249-274 us for 2 MiB against 108-181 us here,
at the *same* 512 MiB rate (13.3 against 14.4 GB/s).  So the gap is pure latency: width is excluded by the bandwidth
(a real x4 slot reads 14.4 GB/s on this box), and the chipset hop is excluded by 0.6-0.9 us being two orders of
magnitude short.  What is left in that magnitude class is link-power-state exit (ASPM L1 2-100 us, L1.1/L1.2 into the
hundreds), IOMMU translation, and deep C-state exit -- **and all three are disabled on this box at boot**, from
`/etc/default/grub`: `iommu=off processor.max_cstate=2 pcie_aspm=off`.  So our floor is a floor under that hygiene, and
a Windows box on the default Balanced plan (`Link State Power Management` = Maximum power saving = L1) is not comparing
like with like.  On Windows the GPU answers to Windows' power management whatever sits beneath it, and a virtualised
host (Hyper-V, WSL2, VBS) adds a paravirtualised submission path selected at device init, i.e. a per-start state.

**Shipped.**  `INVARIANTS.md` r381 entry: host link state is part of the measurement, with the magnitude table and the
grub line as the authority.  The reply is posted on #388 (`#issuecomment-7254138852`) with the four probes ordered by
cost: read and then disable Windows link-state power management (and the BIOS setting, then reboot so the link
re-trains), check `msinfo32` for VBS/Hyper-V/Memory Integrity, one arm with hardware-accelerated GPU scheduling off,
and report median plus p99 with the cold row separate because L1.2's signature is the tail after an idle gap.  The
prediction is stated so the arm can falsify it: if it is link state, the baseline rises **and** the 2 in 8 flip may
disappear; if the flip survives at a higher baseline it is a per-start host or driver state and probes 2 and 3 are the
ones to look at.  Source quality is flagged in the reply: some pointers came through a mirror whose issue numbering
does not match upstream, so the reports are described rather than cited by number.

## 261129.009 (r381, release cut) -- tagged, main and the fork pushed, the assets published, and the images queued on the worker

**The tag.**  `v18-919794500-r381` on `main` at `7109b9da`, base `919794500`, tree **`27d16d79f`**, fork tip
**`5f16ee8fe`**.  CI green on `main` and on the tag: `Validate delivery set` and `Release patch set` (the four assets).

**The fold, and the one place it needed a port.**  The three files' hunks went to the block whose tree holds their
preimage: `ggml-cuda-moe-cache-hooks.{cu,cuh}` (the probe) to **block 10**, and `ggml-cuda.cu` (the zero-carve
verdict) + `ggml-backend.cpp` (the selector) to **block 12** -- `git blame` put the probe after a block-10 function,
but `slab_stage_region_*` and the sampling block are block 12's text, so the first attribution (block 10 for
`ggml-cuda.cu`) conflicted and was corrected to the block that actually wrote those lines.  Folded with
`fixup!` + `rebase -i --autosquash` (no interactive editor), 19 commits preserved, and the tip diff against the
previous tip is exactly the four files.

**`optional/0100` needed a PORT, not a re-cut** (the same class as r369): the artifact splits
`ggml_backend_sched_compute_splits` into a per-split function, and this release's selector edits sit in that function's
`pipe_end`, so a straight cherry-pick conflicted in one hunk.  Resolved by taking the artifact's structure and
re-applying the min-sample hysteresis to its `tr_graph_tok` form of the sampling block; `0101` re-applied as-is.
Both re-cut against the new tree (`0100` -> `3f37d2654` alone, `0101` -> `a99e1d6f5`, cumulative `11db6b664`), and
`release.json` was regenerated with `make-release.sh` (never hand-edited) -- **the optional trees must be passed as
FULL 40-char hashes**; a 9-char prefix passes `make-release.sh` and then fails `validate-set.sh`'s comparison.

**The set was regenerated, not patched in place.**  `make-patches.sh` re-exported all 19 default blocks plus both
optional artifacts; every block after 10 moved its sha256 because the exported commit ids did (r369/r380 carry the
same note).  `scripts/validate-set.sh` re-derived every tree (default `27d16d79f`, both optional trees, the
cumulative one), credit **0 debt**, rung file-sets **0 unexplained / 3 new** (the three new env vars), system headers
clean.  `scripts/fork-refresh.sh --push`: re-cut from scratch at `919794500`, applied tree == `release.json.tree`,
19 commits, **tip `5f16ee8fe`** (identical on a second run), force-with-lease to the personal fork only, and
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`5f16ee8fe7a60696d34094a65cec33245a744f78` = `.tip`.

**Gates** (all on the r381 tree): `gate-stage-keepup.sh` PASS on GPU0 and GPU1; `validate-set.sh`; the `all` build of
the whole set at the tip; `check-shlib-symbols.sh` (16 libraries); `check-gen-docs.sh`;
`gate-prefill-logits.sh` **0.000000 / 100.000 %** with a clean GPU journal.  The default configuration's greedy text
on the field shape is identical across five arms (r380 base, r380 `STAGE_SELECT=0`, r381 default, r381 declined, r381
on GPU0).  **Not run this cut**: `gate-host-pool.sh` (13 arms, ~25 min) -- the fill path itself is untouched (the
region's presence above the floor is unchanged on this box, which the gate's arm A asserts) and the text oracle was
taken on the field shape instead.  That omission is recorded here rather than discovered later.

**The images** are queued on the worker (`scripts/container-watch.sh` on `radiance`) by the tag push; the resolution
check (`scripts/build-containers.sh --verify-only`) is owed once it reports (issue #364's rule: a push's exit status
is not proof).

**The replies** are posted and both issues are closed: #389 `#issuecomment-7250875549`, #388
`#issuecomment-7250876017`, with the remaining open question named rather than buried -- the *cause* of the per-start
arena hit-rate flip is upstream of the transport and is not reproduced on any of our three links, and the reporter is
asked for one more visit pair (the fill calibration, `transport_req=`, `wide-drop` and S2) as the only evidence left
that this box cannot produce.  **The images are verified**: the worker built both ROCm lines off-host and
`scripts/build-containers.sh --verify-only --rocm "7.14.1 10.2"` reads **all 23 tags resolve and every moving tag
carries this release** (`469bfe22391b` on the 10.2 line), which is the check issue #364 exists for.

## 261129.008 (r381) -- issues #388 / #389: a staged fill is priced by its OWN rate, a link that cannot keep up carves NOTHING, and the transport decision is readable

**The two issues are one mechanism seen from both ends.**  #389 is @DanoPTT's 21 % short-decode loss on r369+ ("the
carve is never used while gather is chosen" + "about 2 GiB of extra wide work"); #388 is his per-start bimodal state,
where the r375 selector measures the slow state *correctly* and then picks staging, which loses 10-15 % on his link.
Both reduce to the same sentence: **the transport region was being carved for a fill that cannot pay for it.**

**The measurement that was missing.**  Staging's whole advantage is the copy engine's overlap, so it only pays if
the fill hides behind the prefill's compute.  The policy priced that with `ggml_cuda_device_h2d_gbps` -- the **512 MiB**
calibration, i.e. the link's ceiling.  A staged fill does not move 512 MiB: it issues **one DMA per host run of
experts** (~2 MiB on this model class) and the copy engine serializes them, so what a fill achieves is
`piece / (latency + piece/bandwidth)`.  Measured (`utilities/h2d-latency/`, and a new 5 x 2 MiB pinned probe in the
backend):

| box | 512 MiB ceiling | 2 MiB copy | fill @ 2 MiB | staged vs gather, field shape |
|---|---:|---:|---:|---|
| GPU0, PCIe 5.0 x16 | 28.8 GB/s | 108 us | 19.4 GB/s | staging **+19 %** |
| GPU1, M.2 x4 | 14.4 GB/s | 181 us | 11.6 GB/s | staging **+34 %** |
| @DanoPTT's, PCIe 3.0 x16, Windows | 12.5-13.3 GB/s | 249-274 us | ~7.9 GB/s | staging **-10 % (slow state) .. -38 %** |

Two boxes 8 % apart on the ceiling fill **1.5x** apart, and the fit says why: GPU1 is bandwidth-bound (5 us of
latency + 75.6 us/MiB) while his is latency-bound (92 us + 82.9 us/MiB).

**#389's "extra 2 GiB" is the transport PYRAMID, not a wider compute buffer.**  Our slow-link card reproduces his
3456 MiB exactly, and the decomposition is the answer to his own question ("is this the r369 promotion ... or
something else?"): the prefill compute view is **byte-identical** in both layouts (3 328 MiB), and the whole delta is
the region (1 408) + its cushion (256) + the 1 792 MiB narrow floor the view is placed ABOVE only once a region
exists.  `work=` at the wide drop 7 104 against 3 648 MiB; prefill evictions 3 642 (22 tables) against 316 (2);
re-armed 24 against 3.

**What shipped (three small changes, no new block).**

1. **The fill-keepup verdict** (block 09's probe + block 10's carve rule, `slab_transport_fill_keepup`): at the
   model-load preflight the backend measures the fill's own rate (5 pinned 2 MiB copies, median, its own
   `H2D FILL rate calibration` line) and **below `GGML_SCHED_STAGE_FILL_GBPS` (default 10 GB/s) the region is not
   carved at all** -- the r362 zero-carve layout stands and the gather is the transport, latched for the run.  This
   is a GATE, not a re-tuning: a box above the floor keeps every decision AND every layout it had, so the delivery's
   own arms are behaviourally identical by construction (verified, not assumed: default / forced-decline /
   kill-switch all read one text hash).
2. **The selector is audible and steady** (block 12): the `transport: fill ... = <r>x vs <t>x -> STAGE|gather` line is
   **INFO at `-lv 4`** instead of needing `GGML_SCHED_STAGE_SELECT_DEBUG` (his doc note), a run with no carve prints
   its own reason, `pipe_wide_cur` is set before the no-region test so a zero-carve run still measures, and the
   gather's per-token sample is kept as the **minimum** at the widest width -- his first visit read 1.49 MB/tok
   against 0.14-0.18 on the other fifteen, i.e. one cold sample sat 1 % from the 2.0x threshold and a whole prefill
   staged on it, while a genuinely heavy start still reads its own value.
3. **The forced-decline arm is reachable without a slow link** (`GGML_SCHED_STAGE_FILL_GBPS=999`), which is what
   makes the new gate possible on this box.

**Gates, all on the r381 tree.**  `scripts/gate-stage-keepup.sh` **PASS** on GPU0 (fill 18.7/17.2 GB/s) and GPU1
(11.6/11.3): the probe printed, the declined arm read `BELOW it` and `transport_req=0.00 GiB`, its `work=` fell
5 056 -> 1 280 MiB with evictions 3 698 -> 188, the kill switch carved again and skipped the probe, and all three
arms generated `bfe4242c6a53`.  `scripts/validate-set.sh` **OK** (strict tarball apply, tree `27d16d79f`, both
optional trees, credit 0 debt, rung file-sets 0 unexplained / 3 new envs, system headers);
`scripts/check-shlib-symbols.sh` **OK** (16 libraries); `scripts/check-gen-docs.sh` **OK**;
`scripts/gate-prefill-logits.sh` **0.000000 / 100.000 %** with a clean GPU journal.  Text identity on the field
shape across five arms (r380 base, r380 `STAGE_SELECT=0`, r381 default, r381 declined, GPU0 r381): S1/L1/S2/L2 =
`b9fe6a3762 / 98c4f67d6e / b9fe6a3762 / 923ebdaa5c` in every arm.

**What this does NOT fix, stated plainly.**  (a) The *cause* of the per-start arena hit-rate flip itself (0.9701
against 0.9495 on his box, with an identical residency map and stand-down set) is upstream of the transport and does
not reproduce on any of our three links; what is fixed is that the flip can no longer also cost 10-15 % of prefill by
flipping the transport, and that it can no longer cost the arena 3 456 MiB of pyramid.  (b) A box whose fill PASSES
the floor but whose volume rule says gather (his good state, if his link passed) still pays the carve for that
prefill: the load-time verdict is the honest place to decide, because a runtime release would have to move the
prefill view mid-graph.  (c) `GGML_SCHED_PIPELINE_BUFS=1` remains a legitimate arm for a staging box (it shrinks the
carve by 896 MiB and bought him +2.6 t/s), but it is no longer the answer to his shape -- the fill verdict is.

**Docs.**  `ENVIRONMENT.md` §31 (the three measurements, the pyramid, the two new knobs), `DIAGNOSTIC.md` §31 (the
kill switch, the forced-decline lever and the census lines), `INVARIANTS.md` r381 (five items), `patches/README.md`
blocks 09 / 10 / 12, `MANIFESTS.md` per-block row 10 (r381) and the `AGENTS.md` gate table, `scripts/README.md`,
`benchmarks/2026-11-29-stage-fill-keepup.md`, `utilities/h2d-latency/` (the tool that found it).  The campaign record
is `wip/issue-388-389/` (harness + the five visit arms).

## 261129.007 (r380, release cut) -- tagged, main and the fork pushed, the assets published, and the images queued on the worker

**The tag.**  `v18-919794500-r380` on `main` at `d96962f9` (the fold plus the regenerated set, the optional re-cuts,
`release.json` and the docs), base `919794500`, tree **`90f84d562`**, fork tip **`8bb415c39`**.  CI green: `Validate
delivery set` on `main` and on the tag, `Release patch set v18-919794500-r380` publishing the four assets
(`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`).

**The fork.**  `scripts/fork-refresh.sh --push`: re-cut from scratch at `919794500`, applied tree == `release.json`
(`90f84d562`), 19 commits, **tip `8bb415c39`** (identical on the second run, so the deterministic re-cut still
reproduces), force-with-lease to the personal fork only (`f81cca2c6...8bb415c39`).  `gh api
repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `8bb415c39e9b0d89c9eebcc322d3b59fdc086bc2`.

**The set was regenerated, not patched in place.**  `make-patches.sh` re-exported all 19 default blocks (block 12 and
every block after it carry the amendment) plus both optional artifacts against the new tree (`0100` -> `620d0ef8b`
alone, `0101` -> `b7865a784` alone, cumulative `37ee5e9ef`), which moved their sha256s because the exported commit ids
did — neither artifact touches `tools/server/`, so both applied with nothing to reconcile.  `release.json` was
regenerated by `make-release.sh` (never hand-edited) and `validate-set.sh` re-derived every tree.

**Gates** (all on the r380 tree): `validate-set.sh` OK (strict tarball apply, 19 blocks, optional trees, Windows
portability, credit, rung file-set reconciliation 0 unexplained, system headers); `test_kv_keep_only_active.py` 3/3 and
the python server suite **103/103**; `gate-park-idle-slots.sh` **PASS** (`park == lazyoff` 4/4 with 6 park / 2 unpark
moves traced, parkoff differing on B/C/D); `check-offline-tests.sh` **PASS** (4 environment-exempt);
`gate-prefill-logits.sh` **0.000000 / 100.000 %**; the default configuration's eight greedy server responses identical
to stock r379; the `all` build of the whole set at the tip.

**The images** are queued on the worker (`scripts/container-watch.sh` on `radiance`), which builds and pushes both ROCm
lines for this tag; their resolution is verified with `scripts/build-containers.sh --verify-only` once it reports
(issue #364's rule: a push's exit status is not proof).

**The PR reply** is posted on #380 (`#issuecomment-7250359410`): the four-arm table, what shipped and the two changes to
the contributor's patch, the two things his repro exposed that it does not cover (the pinned `id_slot` gap — live in the
DEFAULT configuration — and the pre-existing red `test_systemone_shared_prompt`), the gate list, how to get r380, and a
request to re-run his 130K-agent MTP shape and a pinned-slot variant.

## 261129.006 (r380) -- PR #380 folded into block 12 (the idle slots are saved and cleared BEFORE the prompt-cache restore), plus two block-16 amendments the reproduction found

**What arrived.**  Contributor PR #380 (`briansp2020`): with `--cache-idle-slots` on a unified KV cache and the lazy
idle slots OFF, `process_single_task` restored the launching slot's prompt while the other idle slots still held their
cells, and saved/cleared them only after the launch.  Two effects: a restore that needed those cells failed
(`state_read_meta: failed to find N available cells in kv cache` -> `failed to load prompt from cache`) and the whole
prompt was re-prefilled -- the room-making retry `prompt_load_with_room` is gated on the lazy arm, so the one arm that
needs it is the one arm that cannot have it -- and a restore that DID fit was placed above the idle slots' cells and
kept that offset for the sequence's life, which the QSA indexer's regular top-k path (cell `j` at position `j`)
declines on every ubatch of.  The PR carried a 41-line patch, a repro client and two logs, cut against r366.

**Re-verified before the fold, on r379** (`archive/work/idle-clear-first/logs/r379-r380/`, one R9700, Qwen3.5-4B-Q8_0,
`-c 65536 -np 2 -kvu -b 2048 -ub 2048 -cram 8192 -lv 4`, agents of 40 457 and 30 277 tokens that cannot both be
resident, then A's 42 397-token next turn): the patch **applied and built unchanged**, and every claim reproduced.
A's turn re-prefilled **42 397 tokens in 7.45 s** with the failed-restore pair in the log, against **1 944 in 0.48 s**
with the fold; the both-fit arm (32 288 + 32 312) restores (1 944) but LANDS above the idle slot's cells; the default
configuration's eight greedy API responses hash identically before and after (`cda382d1ef33b394`, `c7266567b3313dae`,
`960783ba5808826b`, `93daea73d25babbf`).

**What shipped.**  Folded into **block `0012`** (no new block, no renumbering) as the contributor wrote it, with two
changes: the draft's `LLAMA_SERVER_IDLE_CLEAR_FIRST` kill switch is **dropped** (the fix is unconditional on a path the
default configuration never reaches, so there is no arm to restore) and the pre-restore save also emits the existing
`__TEST_TAG_CACHE_IDLE_SLOT__` hook, so gate 12's non-vacuity check still sees an eager save.  Credit:
`Co-authored-by: briansp2020 <bsp2020@gmail.com>` in the block commit, the `CONTRIBUTORS.md` row and the
`patches/README.md` note.

**Two amendments in block `0016` that the work turned up.**

1. **A pinned `id_slot` onto an EMPTY slot never asked the prompt cache.**  `server_slot_sched::select()` set
   `update_cache` only on the LCP-similarity and empty/LRU branches, so a pinned request kept `false` -- and an empty
   slot has no cells of its own to reuse.  This is reachable in the DEFAULT configuration, because the lazy KV-full
   path saves the least recently used idle slot and clears it (`try_clear_idle_slots`): measured on stock r379 with the
   lazy slots ON and `id_slot` pinned, A's turn re-prefilled **42 397 tokens in 7.47 s** where the restore reads
   **1 944 in 0.48 s**.  Now `update_cache = ret->prompt->tokens.empty()`; a pinned slot that HOLDS a prompt keeps
   `false` on purpose (its cells are reused by the common-prefix path and the save would be a multi-gigabyte host copy
   per request), and an empty save is a no-op.  It is upstream's shape (identical code in `master`), so it is fixed
   here rather than reported.
2. **The `WAIT_OTHER` child check sat BELOW the prompt-budget gate.**  `share_prompt_budget()` deliberately gives a
   waiting child no share, so its budget IS 0 and the gate swallowed the wait -- upstream's own
   `tools/server/tests/unit/test_systemone.py::test_systemone_shared_prompt` counted **0** where it expects 2 per
   request, and had been red since the gate landed (stock r379 reads the same 0; it is invisible to
   `check-offline-tests.sh`, which runs C++ ctest only).  No tokens moved.  The check now runs first.

**Gates.**  `tools/server/tests/unit/test_kv_keep_only_active.py` **3/3** (lazy, `LLAMA_SERVER_LAZY_IDLE_SLOTS=0`,
`--no-cache-idle-slots`); `test_systemone.py` + `test_rerank.py` + the above **103/103** (the systemone arm goes 0 -> 4
waits); `scripts/gate-park-idle-slots.sh` (its `lazyoff` arm is the reference park is compared against, so a placement
change has to be read through it); the four arms of the two-agent table above; the default configuration's eight greedy
hashes unchanged; `scripts/validate-set.sh` and `scripts/check-credit.sh` on the re-cut.  The two python arms were run
with a trimmed session fixture (upstream's `load_all()` downloads every preset model); that fixture is a scratch
harness, not part of the delivery, and the three files are the block-12 gate.

**Record.**  `archive/work/idle-clear-first/` (the closed campaign, moved out of `wip/`), `benchmarks/2026-11-29-idle-clear-first.md`,
`GREEDY-PURITY.md` §113, `INVARIANTS.md` r380, `patches/README.md` blocks 12/16, `MANIFESTS.md` block-12 row (r380).

## 261129.005 (r379, release cut) -- tagged, main and the fork pushed, the assets published, and the images queued on the worker

**The tag.**  `v18-919794500-r379` on `main` at `70006101` (the promotion commit `7d47964f` plus the `.tip` record),
base `919794500`, tree **`c113e2cc6`**, fork tip **`f81cca2c6`**.  CI green: `Validate delivery set` on `main` and on the
tag, and `Release patch set` published the four assets (`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`,
`SHA256SUMS`) -- <https://github.com/stew675/llama-cpp-rdna-boosts/releases/tag/v18-919794500-r379>.

**`.tip` is the re-cut's, not the working chain's.**  `scripts/fork-refresh.sh` re-cut the fork branch from `patches/`
at `919794500`, confirmed the applied tree equals `.tree`, and printed `f81cca2c6`; `release.json` records that after
the push.  The working chain in `~/llama.cpp` (`promote-r379`, tip `c5fb6b01b`) is a different commit with the same
tree and is not recorded (AGENTS.md, the `.tip` rule and its four traps).  The fork's `rdna-boosts` verifies at
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` = `f81cca2c67d44816db45738c82298f4bc34960d0`
= `.tip`.

**The fork branch was pushed**: `d4dd34a93...f81cca2c6` on `git@github.com:stew675/llama.cpp.git`, personal fork only,
`--force-with-lease`.  Nothing was pushed to upstream.

**Container images: QUEUED, not yet published.**  `scripts/build-containers.sh --verify-only` on the new tag reads
**15/23 present, 8 missing** -- every `*-v18-919794500-r379` tag is `manifest unknown` and the moving tags still carry
the r378 digest (`sha256:4d33ad84…`), which is exactly the expected state before the off-host worker watcher
(`scripts/container-watch.sh` on `radiance`) picks the tag up and runs that tag's `build-containers.sh --push --prune`.
Nothing was built on the primary box.  **Re-run `--verify-only` after the worker reports** -- a push's exit status is
not proof (issue #364), and until it reads 23/23 this release's images are outstanding.

**Two nits recorded, neither fixed here** (both pre-existing, both would change a block this promotion did not touch):
`git am` warns `new blank line at EOF` while applying **block 10** (cosmetic; the file ships that way since at least
r378), and block 10's patch is otherwise clean.  The r379 per-block file-set reconciliation reports 1 **moved** entry,
which is the `d2h:` census landing in block 14 instead of 12.

**The PR #375 reply was posted** (<https://github.com/stew675/llama-cpp-rdna-boosts/pull/375#issuecomment-7249605988>)
after the ladder, with every number re-checked against `logs/arms-2026-11-28.txt` and re-taken on the shipped build.
Four numbers in the draft were wrong and are corrected in `archive/work/state-stage-per-device/PR375-REPLY-DRAFT.md`:
the r378 enqueue `312.3` -> **313.3 ms**, PR `0001`'s restore turn `688.2` -> **687.3 ms** (688.2 was the `0001`+`0002`
arm), the 566 MiB `0002` row `147.6 / 90.6 / 102.4` -> **156.2 / 98.7 / 99.4 ms** (the arms file's values; the old
triple appears in no log), and "shipped" `1.7-2.1` -> **1.2-2.0 ms** of enqueue.  The campaign README's and
`PR375-ASSESSMENT.md`'s copies of the stale `0002` triple are corrected too.

## 261129.004 -- the r379 promotion ladder on the PROMOTED build: every gate green, the kill switch reproduces r378, and the four text oracles unchanged

**The owning gate** (`gate-state-pipe.sh`, default `-sm tensor`, 2 GPU): **PASS**, 5/5 cycles byte-identical,
**0.36x** the synchronous arm (15.2 vs 41.8 ms) — and its census ties to the backend's arms exactly as the campaign
recorded: `tight 40 + one-row 360 + strided 0` with `per-row copies expected 0` over 112 flushes, **1 760
`arm=tight`** with the switch on and **440 `arm=staged`** on the synchronous arms.  `KV_WINDOW=4096`: **PASS**,
**0.43x** (18.5 vs 42.9 ms).  **Kill switch** (`LLAMA_STATE_STAGE_PER_DEVICE=0`): **PASS**, **1.56x** and
**1 760 `arm=per-row`** / 440 staged — the r378 shape, which is what makes the win a measurement rather than a claim.

| gate | result |
|---|---|
| `tests/test-backend-meta-plan` | **26/26** |
| `gate-meta-seg-drain.sh` | PASS (90 drains, one text `e2dde701fc04` over 4 loads) |
| `gate-ckpt-reuse.sh SM=tensor NGPU=2` | PASS, non-vacuous (288 pieces in 2 regions, save and restore) |
| `gate-spec-reuse-window.sh` | PASS (6/6 turns, both draft classes) |
| `gate-spec-ckpt-device.sh` | PASS (device == host bytes, `-nkvo` keeps the host path) |
| `gate-prefill-logits.sh` | PASS -- mean KLD **0.000000**, same-top-p **100.000 %** |
| `ctest -R test-llama-context\|test-backend-meta-plan\|test-backend-tensor` | `test-llama-context` aborts on `GGML_SCHED_DEBUG_REALLOC=1`'s "unexpected graph reallocation" -- **and the r378 reference build (`bin-r378base`) aborts identically, same node counts (385/175/185)**, so the failing set is unchanged.  The other five pass |
| Flash-Next x8 pair | text **`05b1745d26b4` / `e87d5320af4b`**, `tight 48 + one-row 589 + strided 0`, 144 `arm=tight`, 0 per-row, saves **73.2 / 87.5 / 22.0 ms** against r378's 428.7 / 505.1 / 375.8, "A again" **661.4 ms** against 1 092.9 |
| Flash-Next 3 devices | **`1a0016a842ef`**, 925 pieces in 3 regions, same classes, "A again" **633.9 ms** |
| `-sm relaxed-tensor` (new arm) | per-device stage engaged, same class profile, restore-consistent |

**One thing that is NOT a regression, recorded so it is not re-derived.**  The 3-device arm's **B** text moved between
two runs of byte-identical code (`e87d5320af4b` -> `e6a415f37347`; "A again" still == "A" every time), and with
`ROCBLAS_USE_HIPBLASLT=0` the whole set changes again (`a1a3231353ac` / `e87d5320af4b`).  That is `GREEDY-PURITY.md`
§44's per-start hipBLASLt solution lottery, not the change: **a 3-device B hash is not a reference**, and a fresh-process
comparison needs the library pinned.  The x8 pair — the shape every campaign number is recorded on — reproduces both
hashes exactly on every run.

**Delivery checks**: `validate-set.sh` GREEN (checksums, strict apply from a fresh tarball, 19 patches, both optional
artifacts alone and cumulative `89dcfe5bf`, the conflict-marker sweep, the Windows scan over 530 added files, and the
credit register with **0 debt rows**); `check-shlib-symbols.sh` 16/16; `check-windows-paths.sh` 4 928 paths;
`check-rung-file-sets.py` **0 unexplained** (1 moved, 2 new) both per-rung (09/12/14) and on the whole set;
`check-gen-docs.sh` ok; `check-credit.sh` 45 handles / 41 rows / 0 debt.

## 261129.003 -- `state-stage-per-device` PROMOTED into blocks 09 / 12 / 14 (no new block, no renumbering), and the promoted chain's tree is byte-identical to the reviewed artifact

**The decision** (the maintainer's): amend two existing blocks and the one that owns the instrumented function — **no
new block, no renumbering**.  `0009` takes the split plan, the iface member, `ggml_backend_meta_split_plan` as the one
walker, the plan oracle and the explicit-NULL iface field in every backend; `0012` takes the per-device pinned set, the
two splices, the switch and the state census; `0014` takes the `d2h:` census.

**One block-structure finding, reported before the cut and resolved by the layering itself.**  The census hunk was
proposed for `0012` and does **not** belong there: `ggml_cuda_rows_to_host` — the function it instruments — is
introduced by block `0014`, so at `0012` the hunk has nothing to attach to (the 3-way apply conflicted on exactly
that).  It applies **cleanly** at `0014`.  So the census went to `0014`, which is the alternative the review named,
for a mechanical reason rather than a preference.

**The cut.**  `~/llama.cpp`: block 09 amended in place (author/date preserved), blocks 10-11 replayed; block 12 amended,
13 replayed; block 14 amended, 15-17 and 0300 replayed.  Two conflicts were resolved, both by taking the campaign's
structure (it was cut ON TOP of the later blocks, so it already carries them):
`ggml-backend-meta.cpp` at block 13 (block 13's axis-1 row-range splice IS the plan's first branch, generalised —
its two explanatory comments were carried into the re-cut so the block's documentation survives the rewrite) and at
block 0300 (the `PARTIAL` write and the `PER_DEVICE` abort, which the campaign rewrote in place; 0300 keeps its split
mode, its amax scalar and its split-state decision, 12 files, 130 -> 123 added lines).

**The proof that the block split is content-neutral**: `git am` of the wip artifact on `3a4a96b61` produces tree
**`c113e2cc6c65122a56709fff792d8db5dc4e6c1b`**, and the promoted 19-block chain's tip produces **the same tree**.
The artifact *is* the delivery, byte for byte — so every number measured on the campaign tree is a number about the
shipped tree.

**`26fa4a2d` (the block-09 `uses_dft()` amendment) is carried, not cherry-picked.**  It was already inside block 09 in
the `~/llama.cpp` chain (`9dc922d87`), so the re-cut block 09 carries its `common/common.h` hunk and it reaches `main`
with this promotion; no separate `main` commit was needed.

**`release.json`**: `release` `v18-919794500-r379`, base `919794500`, tip **`c5fb6b01b`**, tree **`c113e2cc6`**,
optional `0100` -> `a5d851e87` / `0101` -> `98de0b22b`, cumulative optional tree `89dcfe5bf`.  Both optional artifacts
were **re-cut against the new default tree** (the rule: an optional artifact is rebased onto every release) — they still
applied strictly, but their pre-image had moved.

**Record.** `patches/` (19 default patches + `rdna-boosts-all.patch`), `release.json`, `patches/README.md` (the r379
notes at blocks 09/12/14), `CONTRIBUTORS.md` (the `reported` row, trailer in block 12).

## 261129.002 -- `state-stage-per-device` review round, the gate ladder on the re-cut tree: the plan oracle at 26/26, `gate-state-pipe` 0.37x / 0.43x with the kill switch reproducing r378, and every text oracle unchanged

**What.**  The campaign's own ladder (handover §6.2) re-run on the re-cut artifact, so the shipped tree is the one the
numbers describe.  Build: the campaign tree rebuilt at `~/llama-scratch` (0 errors, no new warnings).

| gate / arm | result |
|---|---|
| `tests/test-backend-meta-plan` | **26/26** (the two new mid-row write-only cases; was 24) |
| `gate-state-pipe.sh` | **PASS**, 5/5 cycles byte-identical, **0.37x** (15.2 vs 41.4 ms) |
| `gate-state-pipe.sh KV_WINDOW=4096` | **PASS**, **0.43x** (18.5 vs 43.0 ms) |
| `gate-state-pipe.sh` + `LLAMA_STATE_STAGE_PER_DEVICE=0` | **PASS**, **1.56x** -- the r378 shape reproduced exactly (`1 760 arm=per-row` / `440 arm=staged`, the single region allocated) |
| `gate-meta-seg-drain.sh` | **PASS** (90 drains in one `-lm none` load, one text across 4 loads, no fault) |
| `gate-ckpt-reuse.sh` (`SM=tensor NGPU=2`) | **PASS** -- and non-vacuous: 288 pieces in 2 regions, save *and* restore, `row-aligned 48/48`, `strided 0` |
| `gate-spec-reuse-window.sh` | **PASS** (6/6 turns, both mrope classes, faults clean) |
| `gate-prefill-logits.sh` | **PASS** -- mean KLD **0.000000**, same-top-p **100.000 %** |
| Flash-Next x8 pair (`-sm tensor`) | text **`05b1745d26b4` / `e87d5320af4b`** (= every step), `tight 48 + one-row 589 + strided 0`, **144 `arm=tight`**, 0 per-row, saves **75.8 / 84.7 / 23.3 ms**, "A again" **667.2 ms** |
| 3 devices (0,1,2) | **`1a0016a842ef` / `e87d5320af4b`**, 925 pieces in 3 regions, same class profile, 144 `arm=tight`, "A again" **623.7 ms** |
| 1 GPU + host experts pinned | **`a2731686e343` / `e87d5320af4b`**, **0** per-device lines (inert), single region, 0 faults |
| `-sm relaxed-tensor`, x8 pair | **`a2731686e343` / `e87d5320af4b`**, per-device stage ENGAGED, same class profile, restore-consistent |

**Census tie, re-read on the new build.**  `gate-state-pipe`'s switch-on arms read `tight 0 + one-row 360 + strided 0`
with `per-row copies expected 0` over 112 flushes and **1 760 `arm=tight`**; the synchronous arms read **440
`arm=staged`**; the kill-switch arm reads **1 760 `arm=per-row`** and 440 staged.  The frontend's classes and the
backend's arms are the same numbers on every arm, which is the campaign's non-vacuity claim.

**One thing that is NOT a regression, recorded so it is not re-derived.**  The seg-drain text moved (`8e7cb6422ad1` ->
`e2dde701fc04`) because step 8 had overridden `PROMPT` (5 384 prompt tokens vs the gate default's 4 290); the gate's
own oracles (identical with the drain on and off, one text across 4 loads, no fault) pass.  Compare *arms*, never a
gate's hash across different prompts.

**Record.**  `logs/` under `~/.cache/rdna-boosts/gates/r379-review/`; `WORKLOG.md` 261129.003 (the fixes those gates
cover).

## 261129.001 -- `state-stage-per-device` review round: SIXTEEN findings closed by changing the code, and one of them was a real defect -- a mid-row window wrote the WRONG ROWS

**What.**  The code review the handover asked for (its §4 map, plus §4.6's two questions) was run on the squashed
artifact.  Sixteen findings were reported to the maintainer and **all sixteen closed in the code** (his instruction:
prefer fixing the code over documenting an inconsistency).  The artifact was re-cut in place: **24 files, +1565 −196,
sha256 `f411d816…3274f`, tree `c113e2cc6…`** (was 10 files / 2012 lines / `cc4656e5…` / `bed2d4af9…`).

**The real defect the review's new oracle case found.**  `ggml_backend_meta_buffer_set_tensor`'s whole-row sub-window
passed the plan's `dst_off` straight to `data + p.dst_off`.  A plan's destination offsets are relative to **the window
it was asked about** (`pos`), not to the caller's `offset`, so a window that begins mid-row read and wrote the wrong
rows.  It is invisible on every row-aligned window -- which is every window a state copy produces, so **no gate, no arm
and none of the nine campaign steps could see it** -- and the write oracle's first mid-row fused case failed on it
immediately (`got 0xb0, want 0x5c` at device 0 byte 4096, the first byte of the next row).  Fixed with one
`win = data + (pos - offset)`; the case that holds it is `axis0-segments-midrow-{2,3}d`, which is also the **only**
coverage the fused tail zero-fill has ever had.

**The rest, in the order they mattered.**  `state_stage_dev_begin` resolves every slice's reader BEFORE allocating, so
a declining shape (`-nkvo`, any mixed-buffer flush) no longer pins a set it will not use (it was paying ~2x the pinned
state on `-nkvo`); `LLAMA_STATE_DEV_CHECK` removed (step-4 scaffolding, checked only the reading device, never the
MIRRORED fan-out); the oracle's overlap check was dead (`over` computed, never compared) so "tiles exactly once" was
only coverage -- it now requires `over == 0` -- and its `WRITE-FAIL` label (a 5th argument to a 4-slot format) never
printed; `ggml_backend_meta_split_reader()` declines instead of returning a null slice; the `PER_DEVICE` abort keeps
the caller's name; `per-row copies expected N` counts copies, not pieces; the census indexes the region vector in
bounds; the decline warning is per CONTEXT (it was a function-local `static`, i.e. per process); the restore's mirrored
fan-out no longer aliases its in/out backend argument; `-Wsign-compare` fixed; the `data - offset` pointer-before-object
arithmetic is gone; and the appended iface member is now **explicit in all 19 `ggml_backend_buffer_i` initializers in
the tree** (15 files) instead of relying on C++ zero-init, which removes a `-Wmissing-field-initializers` warning class
on every backend this delivery does not build.

**Three findings were record errors, not code** (and are corrected in the handover, not worked around): §4.1's "the
getter returns false for a non-meta buffer" (it returns a one-piece DEFAULT, which is the safe contract and what makes
the iface append legal -- a backend that must decline is rejected by its caller); §7.6 must also name
`ggml_backend_meta_buffer_memset_tensor`'s own segmented walk as a remaining geometry consumer; and the `-nkvo`
"untouched" claim needed the allocation-ordering fix above to be true for its footprint.

**`-sm relaxed-tensor` (a NEW arm the review asked for).**  It is tensor-like, so it builds a Meta device and the
per-device stage now engages there -- and the campaign had never measured it.  On the x8 pair it reads the **same class
profile as `-sm tensor`** (`tight 48 + one-row 589 + strided 0`, `144 arm=tight`, 0 per-row, 637 pieces in 2 regions)
with a restore-consistent text, no assert.  Its text differs from `-sm tensor`'s (`a2731686e343` vs `05b1745d26b4`)
because that mode relaxes the MoE amax rescale to a per-device scalar and disengages qwen4exp sequence parallelism --
a property of the split mode, not of this change.

**Record.**  `INVARIANTS.md` r379 261129.002 (the plan's destination offsets are window-relative -- the bug's lesson);
the campaign `HANDOVER-REVIEW-AND-PROMOTION.md` §11 (the round, in full) and §2 (the re-cut ids);
`archive/work/state-stage-per-device/state-stage-per-device.patch`.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
