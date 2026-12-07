# DECISIONS — the campaign's decision log

Numbering is `D2xx` to keep it distinct from the archived campaign's `D101`–`D112`
(`archive/work/upstream-rebase-261130/DECISIONS.md`).

**A decision row exists because a resolution could not be made mechanically.** The maintainer decides; the
line below records the *substance* of the decision, who made it and when — never a quotation
(`AGENTS.md` → *Editing the docs*).

**Until a row is `DECIDED`, the campaign does not proceed past the conflict it describes.** The three
below were written on 2026-12-06, at campaign open, from the maintainer's briefing — they are the
pre-agreed direction for the three named risk areas. Everything else opens a new row.

---

## D201 · `0301` retires, and its two `qwen4exp` adaptations are ported into `0010` first

**Status:** DECIDED — maintainer's direction, 2026-12-06 (briefing item (a)).
**Blocks:** `0301` (deleted), `0010` (receives the adaptations).
**Upstream:** `74e7f4465` (#33626), plus `7dca4a8da`, `a105b1924`, `0a069810e`, `db7654fe6`.

**The situation.** `0301` is the Qwen4 model family, back-ported from upstream PR #33626 because the
delivery's fork point predated the merge. Upstream now carries it. `0301`'s own message states it is
deleted at the next re-base. This is that re-base.

**It is not a plain delete.** The delivery's `0301` carries two hand adaptations in
`src/models/qwen4exp.cpp`, both caused by the delivery's own restructuring of that file:

1. **The dense branch falls through to the MTP head.** Upstream creates the `nextn` tensors outside its
   `load_block`, so upstream's early `return` on the dense path is safe *there*. On the delivery's model
   class the head is created inside the block, so the same early return would **silently drop the
   shared-loop MTP head** on a dense Qwen4.
2. **`n_ff_exp` keeps `std::max<int64_t>(n_expert_used, 1)`.**

**Decision.** Port both adaptations into block `0010` (the qwen4exp hyper-connection layer, whose label
owns the file — `TRAPS.md` T-63), *then* delete `0301`. Add a file-set retirement row for `0301` in
`patches/FILE-SET-RETIREMENTS.tsv`, scoped to the `81a22ceb7 → 8e821c729` transition, so
`check-rung-file-sets.py` accepts the disappearance.

**Not in doubt, and checked on 2026-12-06:** the other eight files `0301` touched are upstream's to own
again. `conversion/qwen4exp.py` was already byte-identical between the two trees. `src/llama-vocab.cpp`'s
only difference is the delivery's own `_l` local renames (`tokenizer_pre_l`, `type_l`, `token_str`) — not a
`0301` difference; it will re-merge cleanly.

**Proof owed at HOP-8.** (i) `check-rung-file-sets.py` green with the retirement row; (ii) a
Qwen4-35B-A3B greedy-text arm identical to HOP-7's; (iii) `n_default` 20→19 and `n_temporary` 2→1 in
`release.json` after the re-cut. The **dense** Qwen4 path cannot be proved here — no dense checkpoint
exists on this box — so the fall-through port is owed a review read and recorded as an accepted
limitation, not a test.

**CLOSED at HOP-8's re-cut (2026-12-06).**  (i) `check-rung-file-sets.py` reads 0 unexplained with the four D201
rows (the `0301` block, `conversion/qwen4exp.py`, `tests/test-chat.cpp`, `src/llama-vocab.cpp`); (ii) `release.json`
now says `n_default` 19 / `n_temporary` 1, and the 19-patch set reproduces the carry tree `e5fa872a` exactly
(`release.json.tip` `dcbe46b7a`); (iii) the Qwen4 arm is recorded on that tree (`gate-evidence.sh show --tree
e5fa872a`: `qwen4-load` PASS, `sha=791f304ef947`), and `gate-ple-conv` PASS on the same tree.  The two adaptations
are block `0010`'s now (`patches/README.md`, the `0010` section's *r444 (D201)* note), and the **dense half remains
a review read** as accepted above — no dense Qwen4 checkpoint exists on this box.  `TODO` #426 is closed in
`WORKLOG.md` 261206.022.

---

## D202 · Upstream's MoE cache and the delivery's MoE cache stay two engines

**Status:** DECIDED — maintainer's direction, 2026-12-06 (briefing item (b)).
**Blocks:** `0008` (the delivery's engine, unchanged), the delivery's two adaptations to upstream's file.
**Upstream:** `2ed8d0971` (#33698), +471 lines.

**The situation.** Two unrelated things now carry the name "MoE cache":

| | upstream's | the delivery's |
|---|---|---|
| file | `src/llama-moe-cache.cpp` | `ggml/src/ggml-cuda/moe-expert-cache.{cu,h}` |
| layer | host, generic | device, CUDA/HIP |
| mechanism | expert upload with **pipelined direct-I/O reads** | slab + in-place band + gather + take-over promise + host pool |
| who uses it | upstream's own `llama-context`/`llama-model` | blocks `0008`/`0015`, `-lme` placement, `gate-host-pool.sh` |

**Decision.** **Keep upstream's engine whole and separate.** Do not route the delivery's expert access
through it, do not share a residency policy, do not "unify the loader" (the delivery's MoE residency is
`MOE_EXPERT_HEATMAP` / the host pool, and it is a *measured* policy — `GREEDY-PURITY` §89 records that the
residency prior selects a non-bit-identical kernel set).

**What must survive.** The delivery's two adaptations to `src/llama-moe-cache.cpp`:

1. `llm_split_mode_is_tensor_like(model.split_mode())` in place of `== LLAMA_SPLIT_MODE_TENSOR`, because
   block `0300` relaxes the tensor split (`-sm relaxed-tensor`, `TODO` #104);
2. the `GGML_OP_RESHAPE` cross-check on `sel` added for the #33133 relaxation, which keeps the
   `[n_used, n_tokens]` guarantee without re-imposing the restriction.

**Proof owed at HOP-11.** `gate-host-pool.sh` and `gate-prefill-logits.sh` on a host-expert shape, plus
`-sm relaxed-tensor` still refused/allowed as before (its own arm).

---

## D203 · `qwen4exp`: the delivery's graph wins; two upstream changes are adopted on merit

**Status:** DECIDED (the method) — maintainer's direction, 2026-12-06 (briefing item (c), restated the same
day: upstream's changes have a habit of looking good initially and then performing worse, so integrate them
onto a **second tree**, build it, and **A/B** before deciding).  Each item below is therefore **measured, not
reviewed**.  Until its A/B is recorded here, the delivery's current form ships and upstream's change is
**owed**, not applied.
**Blocks:** `0010`, `0013`.
**Upstream:** `a105b1924` (#33702), `0a069810e` (#33778), `db7654fe6` (#33786), `7dca4a8da` (#33380),
`74e7f4465` (#33626).

**The situation.** `src/models/qwen4exp.cpp` is the deepest collision in the delta: the delivery rewrote
it (`+2 511 / −394`, blocks `0010`/`0012`/`0014`/`0016`/`0007`/`0000` all have hunks there), and five
upstream commits touch it. **The default is the delivery's work.**

**But two upstream commits are not conflicts — they are things the delivery does not have, and one of them
looks genuinely better.** Both are *additions to a shape*, not replacements of a mechanism, so the burden
of proof is on **keeping the old form**:

**The method, for both items.**  At HOP-10 the carry branch already holds upstream's `qwen4exp`, so the A/B is
the delivery's form versus the carried form **built as two trees** (`scripts/scratch-tree.sh state`), on the
delivery's own Qwen4-35B-A3B shape (MTP depth 3, 3 devices `-sm tensor`), with `ROCBLAS_USE_HIPBLASLT=0` on
the fresh-process arms and the expert-cache prior pinned (`MOE_EXPERT_HEATMAP=load`) -- the two traps that
otherwise make a fresh-process comparison measure the library or the residency prior instead of the change.
A win for upstream is adopted **on the measurement**, not because it is upstream's; a loss is recorded here
and the delivery's form stands.

**D203.1 — `a105b1924`: MTP `eh_proj` as one matmul over all streams and tokens.**
The delivery (`src/models/qwen4exp.cpp:1483` at `97fade180`) passes a 3-D `[2*n_embd, hc, n_tokens]`
concat to `build_lora_mm`, which runs as `n_tokens` matmuls of `hc` columns each. Upstream reshapes to
`[2*n_embd, hc*n_tokens]` and issues **one** matmul, then reshapes back. Same arithmetic, fewer launches,
a wider `ne11` — i.e. a *band* change in the matmul family, so it may move which MMQ/MMVF kernel runs.
→ **Measure, then decide.**  Owed: the two-tree decode A/B above, `test-logits-width-probe` at the resulting
`ne11` (the reshape changes the matmul band, so it may move which MMQ/MMVF kernel runs), and the MTP
four-axis protocol so draft acceptance is read, not assumed.

**D203.2 — `0a069810e`: normalise the MTP hidden input over the full `hc*n_embd` width.**
Upstream reports the previous per-stream norm was wrong against vLLM/SGLang and that draft acceptance
improves on self-fed draft steps; the GGUF already stores the weight wide, so no re-conversion is needed.
This is an **alignment/correctness fix landing on the delivery's adaptive MTP** (block `0013`), not a
performance trade.
→ **Measure, then decide** -- the same two-tree A/B.  This one is a CORRECTNESS alignment against
vLLM/SGLang, so the target's text must not move and the draft-acceptance counts are the thing that should;
if upstream's form wins on acceptance at equal target text it is adopted, and if it does not, the delivery's
stands and the divergence is recorded (`INVARIANTS.md`) rather than silently kept.

**Not adopted without a decision:** `db7654fe6` (control vectors) and `7dca4a8da` (PLE conv simplification)
are unions in principle, but both sit on delivery machinery — the PLE conv fold is the delivery's at r441
(`GGML_CUDA_PLE_CONV_FROM_CONCAT`, `gate-ple-conv.sh`) and a "simplified" graph can **remove the shape the
fold matches**. If `7dca4a8da` makes `gate-ple-conv.sh` vacuous, that is a **stop-and-ask**, not a
resolution: the choice is the delivery's graph shape, and upstream's simplification is applied around it.

**Proof owed at HOP-10.** D203.1 and D203.2 each: the two-tree A/B with its numbers in the ledger, the MTP
four-axis protocol, and same-seed greedy text. `gate-ple-conv.sh` for `7dca4a8da`, with the fold still firing.

## D204 · The gate ladder runs at the end of every hop, starting at the end of HOP-1

**Status:** DECIDED — the maintainer's direction, 2026-12-06.
**Affects:** `PROCEDURE.md` §5.1, `README.md` §5, `LEDGER.md`, every hop from HOP-1 on.

**The situation.** The campaign was opened with the final re-cut as the only place the full ladder ran, plus
a spine gate inside a hop when the hop changed a spine area.  That keeps the climb cheap but it means a
defect can travel several hops before it is seen, and by then it is no longer attributable to one hop.

**Decision.** **Every hop closes on a green gate ladder**, from HOP-1 on.  `PROCEDURE.md` §5.1 is the
ladder: `validate-set.sh` (only on a re-cut), the coherence arm, the canonical `gate-prefill-logits.sh`
point, the `FLASH_ATTN_EXT` op matrix, the gate(s) `AGENTS.md` names for what the hop touched, the
cross-arch text arms on `fingon` (gfx1100) / `halo` (gfx1151) when the hop touches a kernel those rows
select, and `check-gpu-faults.sh` — cheap arms first, exclusive ones last.

**Every PASS is recorded against the TREE**, not the hop (`scripts/gate-evidence.sh record --tree <tree>`),
so a later release re-runs only what the tree still owes rather than re-buying the ladder.

**Consequence for the first session:** r443 shipped without its hardware ladder, so **r443's debt is step 1
of the next session, before HOP-1 is carried** — a failure after the carry would otherwise be ambiguous
between r443 and the hop.  `LEDGER.md` → *r443 gate debt* is the checklist.

---

## D205 · `7dca4a8da` (#33380, PLE conv simplification) is DECLINED: the delivery keeps its own graph

**Status:** DECIDED — the maintainer's ruling, 2026-12-06 (this session).  The delivery's PLE conv graph
stands; upstream's simplification is not carried, and its two files are kept as the delivery's.
**Blocks:** `0007` (the PLE conv fold, r441) and `0010`/`0012` (the qwen4exp graph).  No block moves.
**Upstream:** `7dca4a8da` (#33380), the whole commit: 2 files, 3 hunks.

**The situation.**  Upstream's commit does two things in `src/models/qwen4exp.cpp`: it loads `ple_conv1d`
as a 3-D `[kern, 1, hc_dim]` tensor and it replaces the 4-tap `CONT(TRANSPOSE(VIEW(concat)))` →
`MUL`/`ADD` chain with `im2col` + one `MUL_MAT` (plus `LLAMA_TENSOR_INFOS` mapping `PLE_CONV1D` to
`GGML_OP_MUL_MAT` instead of `GGML_OP_SSM_CONV` in `src/llama-arch.cpp`).

**That is exactly the shape the delivery's r441 fold matches.**  `ple_conv_check()`
(`ggml/src/ggml-cuda/ple-conv.cu`) requires the concat, four `CONT`-of-`TRANSPOSE`-of-`VIEW` taps
(`ntaps == 4`), four `MUL`s by per-tap weight columns, three `ADD`s, then `SILU`, and a 2-D weight
(`W->ne[1] == C`).  Upstream's graph supplies none of them, and its 3-D weight fails the
`W->ne[1] == C` test as well — so carrying the commit makes `GGML_CUDA_PLE_CONV_FROM_CONCAT` dead on
qwen4exp and `gate-ple-conv.sh` vacuous.  Measured at this hop's tree (before the decline), the fold is
alive: `gate-ple-conv.sh` PASS with `mechanism: C=8192 T=2 H=9 K=4 dil=3` on 3 device arms, 3 repeats
per arm, bit-identical to `GGML_CUDA_DISABLE_CONV_FUSION=1`.

**Decision.**  Keep the delivery's graph: `src/models/qwen4exp.cpp` (the tap loop and the 2-D
`[kern, hc_dim]` weight) and `src/llama-arch.cpp` (the `GGML_OP_SSM_CONV` mapping) are resolved as the
delivery's.  The commit stays on the carry chain as an **empty commit** whose message records the decline,
so the ladder's provenance shows the commit was seen and refused rather than missed — the campaign's
direction rule (README §0.1) is that a delivery override is presumed load-bearing and the burden of proof
is on the removal.

**Why not a hybrid now.**  Extending `ple_conv_check` to upstream's `im2col` + `MUL_MAT` form is new
kernel work (a different fold over a materialised im2col buffer), and upstream's form has no measurement
here.  It is **owed, not assumed**: `TODO` #445 asks for the op-level A/B (the delivery's folded kernel vs
the im2col form on the same shape) and then either a hybrid matcher or the retirement of the fold on
qwen4exp — a delivery-arm retirement, which is a decision of its own.

**Proof.**  (i) `gate-ple-conv.sh` PASS on the post-decline tree (recorded against tree `19e6d743f` with
`gate-evidence.sh`); (ii) the T-3 line-multiset check reads **0 delivery lines missing** in both files
(`src/models/qwen4exp.cpp`, `src/llama-arch.cpp`) — the only difference from upstream is that upstream's
added lines are absent, i.e. the decline itself; (iii) `preserve.py` PASS with the baseline counts
unchanged.

**Amendment (2026-12-06, HOP-7).**  The decline kept the whole commit, including
`src/llama-arch.cpp`'s `LLM_TENSOR_PLE_CONV1D` **placement hint**.  That hint is not the graph, and keeping
it stale broke model loading: HOP-6's `3fcb10c06` (#33190) made both backends' `GGML_OP_SSM_CONV` probe
reject the weight, which is **F16 `[4, 8192]`** (`failed to find a compatible buffer type for tensor
blk.1.ple_conv1d.weight`, measured on `gate-ple-conv.sh`).  On the maintainer's call (2026-12-06) the hint
now takes upstream's value, **`GGML_OP_MUL_MAT`**, as the carry commit `5ca14aabb`; the delivery's graph
(D205's subject) is unchanged.  Measured: `gate-ple-conv.sh` PASS with the texts byte-identical to the
HOP-2 baseline.  The hint change folds into block `0000` at the HOP-8 re-cut.  The **graph** decline and
`TODO` #445 are untouched.

---

## Open questions raised at campaign open

None yet. The climb opens rows as it meets them; a row that is still `OPEN` at a session end is written
into `HANDOFF.md` as the next session's first item.

---

## D206 · the `share split` check's criterion is a RELEASE-GATE decision (HOP-9 finding)

**Status:** OPEN — the maintainer decides (found at HOP-9, 2026-12-07, `TODO` #450).  Not a hop conflict:
the hop resolved mechanically and is otherwise green; this is a gate whose *criterion* reads a false failure.
**Question:** which fix does the `share split` check take — **(a)** stop counting a *capped* step (a step where
a slot's `added < budget` because it had fewer tokens left, which is exactly what the max-min split is supposed
to do), or **(b)** close the arrival race in `measure_share` so the pair always starts in the same step (a
first-step barrier, or discard a leading single-slot step and retry)?  (a) is the smaller change and it is the
one the numbers support; (b) removes the drift as well.  Either changes a HARD check on a delivery feature
(r373, contributor PR #376), so it is not a hop's business to take.
**Evidence:** `archive/worklog/WORKLOG-20261128.md` records the same 10/13 / worst 129.00 on the r376 control
build (pre-existing, left as prose only).  At HOP-9 the arm failed **4 of 9** full-gate runs on the HOP-9 tree and
**3 of 8** on the HOP-8 tree (~40 % on either), with the mechanism visible in the `-lv 5` census: the failing mode's
first step prints `id0 budget=2048` (an arrival offset) and its tail splits 4/516, so a correctly-capped share is
counted "uneven" (`WORKLOG.md` 261207.001, `TODO` #450).

## Items that are NOT decisions (recorded here so they are not re-litigated)

* **`111f42974` (#33504), the short-conv `past_is_cell` fix** — an upstream *bug fix* the delivery needs
  too (`TRAPS.md` T-60). Adopt; no decision. The delivery's `ggml-cuda-try-fuse.cu:3153` still has the
  pre-fix form.
* **`5b1ba66b5` (#32520), kv_rows in the vec FA kernel** — a *capability* on a path that stays **opt-in and
  off** (`LLAMA_KV_ROWS_DISABLE=1`; a measured loss on RDNA at every shape, `INVARIANTS.md` r359, issue
  #365). Add it, keep it off. Not a decision — but a re-measure is owed if anyone proposes turning it on.
* **`713fee7fb` (#33382), graph-node budget for KV rotation** — the delivery has its own budget; count
  upstream's rotation nodes inside it. Union, no decision.
* **`fda623ac3` (#33448), Vega20 MMVQ→MMQ band row** — Vega20 is not in the delivery's served set
  (`GGML_CUDA_DEVICE_ARCHES`), so the row is inert here. Add for consistency; it must not perturb the RDNA
  rows.
