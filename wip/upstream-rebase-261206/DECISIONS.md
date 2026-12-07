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

### D202 amendment (2026-12-07, before HOP-11) — the delivery's MoE cache is PRIMARY, upstream's may only co-exist

**Status:** DECIDED — the maintainer, 2026-12-07.  Sharper than D202's original wording, and it is
**functional, not stylistic**: the delivery's MoE cache is the delivery's own system, and when the patch set is
applied it must remain **the primary, active one**.  Upstream's engine may live in the same codebase (it already
does), but it must never become the engine the delivery's default path uses.

**Which is which, in this tree (three names — do not conflate them, `TRAPS.md` T-62):**

| engine | where | who selects it |
|---|---|---|
| **the delivery's CUDA expert cache — PRIMARY** | `ggml/src/ggml-cuda/moe-cache*`: `moe_cache_init`, `moe_cache_fusion_serve` at the `mmvq`/`mmq`/`mul_mat_id` sites, `MOE_EXPERT_CACHE_MIB` (auto budget), the take-over promise / alias / used-expert bitmap | **on by default** on HIP; it is what every delivery gate pins |
| the delivery's host-expert pool / GTT store (block `0015`) | `-lme` / `--host-experts pool` placement + the staging transport | opt-in placement, also the delivery's |
| upstream's `llama_moe_cache` — CO-EXISTING, DORMANT | `src/llama-moe-cache.cpp`, `libmoe_cache` lookup in `llama-graph.cpp` | **only** when `cparams.moe_cache_size > 0`, i.e. `--moe-cache-mib`; the delivery's own comment says "dormant unless --moe-cache-mib" |

**What HOP-11 must therefore NOT do** (and what makes this a functional requirement):
1. `--moe-cache-mib` stays **default off** (`moe_cache_size == 0`), so upstream's engine is never the default and
   the `llama_moe_cache_lookup` consult in `llama-graph.cpp` stays behind `moe_cache == nullptr`.
2. #158's pipelined direct I/O is **upstream's engine's** internals: it must not change that gate, the default,
   the delivery's placement, or what `-lme`/`--host-experts` selects.
3. **No coupling** between the two (D202's original half): no shared residency policy, no shared knob, no
   routing of the delivery's cache through upstream's slot map.
4. A resolution that makes upstream's engine the default, or replaces the delivery's engine with it, is a
   **delivery-arm replacement** — stop and ask, never a merge.

**The gates that prove the primary engine ran:** `scripts/gate-host-pool.sh` (its `MoE expert cache:` /
`takeover=` / exit census is the non-vacuity check — a flat census reads the same on a build where the
delivery's cache never engaged), plus `scripts/gate-prefill-logits.sh` on the host-expert shape and a
same-seed text arm on the default path.

## D203 · `qwen4exp`: the delivery's graph wins; two upstream changes are adopted on merit

**Status:** **CLOSED at HOP-10 (2026-12-07) — both items ADOPTED on the measurement.**  Method (maintainer's
direction, 2026-12-06): integrate upstream's change, build it, and **A/B** before deciding, because upstream's
changes have a habit of looking good initially and performing worse.  Measured on ONE tree with only the two
graph fragments differing (Qwen4-35B-A3B Q8_0, 3 GPU `-sm tensor`, `draft-mtp` n_max 3, `-n 3000`, seed 42
temp 0, `MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`, `OMP_WAIT_POLICY=PASSIVE`):

| arm | recall (K) generation | acceptance | acc per pos | mean len | prose text |
|---|---|---|---|---|---|
| **A — upstream's form** (one `eh_proj` matmul over `hc*n_tokens`; one RMS over the full `hc*n_embd`) | **162.4 t/s** | **0.68930** (335/486) | (1.000, **0.741**, **0.327**) | **3.07** | `fd21d987906b` |
| B — the delivery's form (a 3-D concat matmul; a per-stream RMS with a wide gamma) | 159.4 t/s | 0.67071 (332/495) | (1.000, 0.703, 0.309) | 3.01 | `fd21d987906b` |

Upstream's form wins on both axes (decode +1.9 %, acceptance +2.8 % relative, every position higher) at
identical target text — the direction its commits claim — so **both are adopted and neither is owed**.
**And adopted VERBATIM (the maintainer's call, same day):** the delivery's two fragments are **dropped**, not
unioned — the cb-labelled `concat` node, the 3-D `h_state` view and the four-line comment are gone, and the file
reads exactly as the two upstream commits wrote it for qwen4exp.  Verified after the change: acceptance
**0.68930** (335/486), acc per pos **(1.000, 0.741, 0.327)**, mean len **3.07** — identical to the measured arm —
and the prose text is the same `fd21d987906b`.
*Nothing else in the delivery repo depends on those fragments*: they are upstream's own cb convention (16 of its
other model graphs still use both labels), no gate, script or record asserts the old shape, and no file,
`#define`, environment variable or CLI option changes — so this owes no `FILE-SET-RETIREMENTS` row, only the
HOP-11 re-cut fold-in.  One trap: upstream's form reads `inp->h`, but the delivery's graph moves `inp` into the
result first, so the tensor must be captured into a local before the move.  The
plain-arm text is unchanged across trees (`fd21d987906b` at `-n 200`, `e3a6df3cc6a0` at `-n 3000`) and the draft
arm is byte-identical to plain on both lengths, so the four-axis purity holds.  **What the measurement
forced, in order:** the first union compiled but aborted at model load (`ggml_mul` / `ggml_can_repeat`, because
upstream's whole-width RMS took the delivery's 3-D `h_state` — commit `3dc6cf975` added the flatten); then, once
the maintainer chose the verbatim adoption, the flatten disappeared with `h_state` and the only remaining
constraint is the pre-move capture of `inp->h` (commit `8d5ec39b3`).  Items below are the original statement
of the method.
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
stands; upstream's simplification is not carried, and its two files are kept as the delivery's.  **The owed
measurement was taken at r451 (`TODO` #445 closed, `WORKLOG.md` 261207.014): the DECLINE IS CONFIRMED.**  Three
arms on tree `dd37bd234` (the delivery's fold / upstream's `im2col`+`MUL_MAT` graph restored from `8e821c729` /
`GGML_CUDA_DISABLE_CONV_FUSION=1`), `llama-bench -p 512,2048 -n 64 -r 6`, 3 GPU `-sm tensor`, qwen4exp 35B-A3B
Q8_0: `pp2048` **2849.50 / 2733.85 / 2848.00** and `tg64` **95.64 / 95.41 / 92.30** -- so upstream's form costs
**4.2-4.7 % of prefill** (its `im2col` materialises a `[kern, n_tokens, hc_dim]` buffer and runs a K=4 matmul),
the delivery's fold is at parity with the unfused chain at prefill and **+3.6 %** at decode (the saved launches,
~120 per token at T=1), and a hybrid matcher is **not owed**: it would only fire on a graph this delivery does not
build.  All three arms read the same text (`5ef7fabe32cc`), which is why the row demanded an op-level instrument.
`benchmarks/2026-12-07-ple-conv-two-form-ab.md`.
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

**Status:** CLOSED — 2026-12-07 (`WORKLOG.md` 261207.012).  The maintainer ruled **option (b)**: repair the
criterion to the invariant it claims to check and remove the drift, rather than only not-counting a capped step.
The repair is `scripts/gate-prefill-fairness.py` only (no block moves, the tree does not change).

**What the repaired criterion checks.**  Per step, against the split's OWN fair share (the largest budget in the
step) instead of a ratio of two raw budgets:
* every slot that still had at least a fair share of prompt left must have received that same share (one token of
  integer-truncation slack);
* a slot whose remaining prompt is BELOW that share is a CAPPED tail slot -- the max-min split giving it exactly
  what it had left, which is the split working.  It is checked, not excused: `budget == left` within one token;
* a step that hands EVERY slot (about) the whole window is the slot-order fill (FAIR=0), counted uneven.
The remaining prompt is reconstructed gate-side from the census's own `added` counts and each response's
`timings.prompt_n`, so no server change was needed.  **No step may be uneven**, and the 80 %-of-steps floor is
gone: it existed only because a capped tail step scored as uneven, which is what made a CORRECT split fail ~40 %
of runs.

**The drift.**  `measure_share` now discards a pair whose FIRST step carried one slot (the arrival offset of a
whole window, the `id0 budget=2048` signature) and re-runs it on fresh texts, up to four attempts; a raced pair
that survives is judged correctly anyway, because a capped step no longer scores as uneven.

**The negative control.**  `share_split_pre()` keeps the pre-fix criterion, used ONLY by `--self-test`, which now
replays both against three synthetic censuses and additionally requires the live FAIR=0 arm's `share split` check
to FAIL.  The synthetic tail log is the measured failing shape (an alone first step, eleven 1024/1024 steps, then
917/1131, 516/1532 and 4/516 of a 520-token pass): the repaired criterion reads 0 uneven of 14, and the pre-fix
one reads 11/14 = 79 % and fails the same correct run.

**Measurement (tree `1262468c`, `scripts/gate-evidence.sh show --tree 1262468c…`, this box).**
`gate-prefill-fairness.sh` **10/10 consecutive full runs PASS**, every one reading 15/15 steps judged, 0 uneven,
worst ratio 1.00 (six of the ten runs also exercised the race retry, i.e. the drift was really present and really
discarded); `--self-test` **PASS**, rejecting the FAIR=0 arm on `admission`, `fairness` AND `share split`.
`gate-prefill-duty.sh` **PASS** on the dense 4B (1 GPU), the 27B Q8_0 + `draft-mtp-adaptive,ngram-mod` (2 GPU
`-sm tensor`) and the 35B-A3B Q8_0 `-ncmoe 40 --host-experts pool` (3 GPU) shapes.

## D206 (history) · the question as it stood at HOP-9

**Status (at HOP-9):** OPEN — the maintainer decides (found at HOP-9, 2026-12-07, `TODO` #450).  Not a hop
conflict: the hop resolved mechanically and is otherwise green; this is a gate whose *criterion* reads a false
failure.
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

## D207 · the delivery's `--spec-draft-mtp-vocab` RETIRES in favour of upstream's `d2t` table — **AMENDED at r447: both ship**

**Status:** AMENDED — the maintainer, 2026-12-07 (r447): **both forms ship and the explicit flag wins.**  The retirement below stands as the record of what was decided at HOP-10 and why; the amendment at the end of this row is what the delivery does now.

**Status (at HOP-10):** DECIDED — the maintainer, 2026-12-07 (HOP-10).  The contributor who added the feature to the
delivery also submitted it upstream, and upstream has now merged its own form (`04b24aa53`, #29143, carried at
HOP-10 as `89d404910`); upstream's is the one that ships and the delivery's copy retires.
**What retires:** `llama_context_params.mtp_draft_vocab`, `llama_context::mtp_draft`, `llama_mtp_draft_vocab` +
`mtp_draft_vocab_get()` + the BPE-merge-order selector + its cache, `--spec-draft-mtp-vocab` /
`LLAMA_ARG_SPEC_DRAFT_MTP_VOCAB` and the `common_params` field, the four graph sites that scattered a row subset
(qwen35, qwen35moe, qwen4exp, gemma4-assistant), `tests/test-mtp-draft-vocab.cpp`, and the generated docs.
**What replaces it:** upstream's mechanism — a file that carries a `d2t` tensor has an ALREADY TRIMMED LM head,
and qwen35/qwen35moe score it and scatter through that table.  No option, so nothing to tune or misconfigure.
**Honest cost, measured:** no GGUF on this box carries a `d2t` tensor (checked with gguf-py: Qwen3.5-4B and
Qwen3.6-35B-A3B are qwen35/qwen35moe with no d2t tensor and full 248320-row heads), so **the trim capability is
inert here** after the retirement — reachable only on a file that ships the table, and not measurable on any file
we hold.  That was accepted as the cost of shipping one implementation instead of two.
**Why the two were not interchangeable:** the delivery's was a RUNTIME token-id cutoff over the full head
(`--spec-draft-mtp-vocab N`, validated against BPE merge order, model-agnostic); upstream's is DATA-DRIVEN and
needs the file to carry both the trimmed head and the table.  They are the same *scatter*, not the same *feature* —
which is why the retirement is a decision and not a merge.
**Owed to the HOP-11 re-cut:** the `FILE-SET-RETIREMENTS.tsv` rows (the CLI option, the env var, the test file) and
the block-note/doc regeneration that goes with them.  A carry-chain fix also added a guard so the two can never
mis-map (it is subsumed by this retirement, and its message stays in the history for the reasoning).

**LANDED at the re-cut (2026-12-07).**  The retirement is in the blocks, not on a carry chain: no block adds
`--spec-draft-mtp-vocab`, `llama_context_params.mtp_draft_vocab`, `llama_context::mtp_draft`,
`llama_mtp_draft_vocab` (or its BPE-order selector), the four graph scatter sites, the regression test or the generated
docs any more.  Five `patches/FILE-SET-RETIREMENTS.tsv` rows record it (gemma4-assistant, qwen35, qwen35moe, the
option, the test file), and `check-rung-file-sets.py` reads **0 unexplained**.  Two attribution notes, so a later
reader does not re-derive them: the retired test file is **added by block `0000` and deleted by block `0013`** in the
shipped series (the row says so), and the `--spec-draft-mtp-vocab` option's `LLAMA_ARG_SPEC_DRAFT_MTP_VOCAB` spelling
was an argument ALIAS, never an `env` read — which is why the env surface never moved in the guard.

**AMENDED (the maintainer, 2026-12-07, r447) — BOTH forms ship, three-way precedence.**  The retirement's premise was
that upstream's `d2t` table subsumes the delivery's runtime subset.  It does not: `d2t` is DATA-DRIVEN and needs the
file to carry a trimmed head plus the table (and no GGUF here does, so on this box the capability is inert), while the
delivery's flag is a RUNTIME cutoff over the head the graph scores with, works on any file, and is the only form that
can be reached here.  The ruling: keep both, with the **explicit flag winning** when it is given, `d2t` as the default
when the file carries the table, and the full vocabulary otherwise; the two never both scatter in one graph.

What that took (all in the blocks, no new block): the retirement hunks are gone from `0014`/`0016`, the mechanism is
back in `0012` (iface, context, graph, the qwen4exp scatter) and `0013` (the model-side subset builder, the
`common/speculative.cpp` wiring, the qwen35/qwen35moe precedence and the restored unit test — the test now lives with
its feature instead of being added in `0000` and deleted in `0013`), the option and its generated docs are in `0017`,
and `0000` no longer declares an empty placeholder struct.  The new piece is a runtime subset **of an already
`d2t`-trimmed head**: on such a file head row *i* is draft token `d2t[i]`, so the subset is the first `N` DRAFT rows
and its scatter ids are the **mapped** token ids (a `<= n_vocab_out` readback at context creation, no per-token cost),
the merge-order guard is applied to the mapped ids, and the trade-off inequality becomes `N * n_devices < d2t->ne[0]`.
A file whose MTP block has its own `nextn.shared_head_head` is still declined (the subset is built from the head the
graph scores with only when that head is `output`), with the census line naming the `d2t` fallback.

## D208 · the delivery's OWN `MUL_MAT_ID` consumers pass NO dst to the compaction helper

**Status:** DECIDED — recorded at HOP-11, 2026-12-07 (it is the resolution of a Q2, not a maintainer's ruling; the
maintainer is asked to confirm it in the HOP-11 report).
**Depends on:** `d27064223` (#33618, carried at HOP-11) which gives `MUL_MAT_ID` the skipped-slot contract: an `id` of
`-1` yields a zero row, and `mm_ids_helper` zeroes those rows in extra blocks that write the op's `dst`.

**The situation.**  Two of the delivery's own `MUL_MAT_ID` consumers call the delivery's compaction helper
(`ggml_cuda_launch_mm_ids_helper`) without owning the op's `dst`:

| consumer | why `dst` is not its to write |
|---|---|
| the two-dst pair fusion (`mmq.cu`, `ggml_cuda_mul_mat_q_pair`) | one compaction feeds TWO output tensors (gate and up); upstream's zeroing would cover one of them |
| the MMB routed path (`mmb.cu`, `ggml_cuda_mul_mat_id_mmb`) | it writes its own per-expert sorted block output, not the op's `dst` row layout |

**Decision.**  `dst == nullptr` is a legal argument meaning "this call does not own the op's dst": the helper then
launches **no zeroing blocks** (`nblocks_zero = 0`, so the grid is exactly `n_experts + 1` and the `-1` bucket's
separate block still runs) and the kernel skips the zeroing section.  Both call sites pass `nullptr` with a comment
saying so.

**Why this is safe, and its re-entry condition.**  No graph in this tree emits an id of `-1` (checked with a grep of
`src/`: nothing fills an id row with `-1`; upstream's sentinel reaches a backend from `test-backend-ops` and from model
families this delivery does not serve), and neither consumer can be selected from `test-backend-ops` (both are behind
the delivery's own matchers).  **Re-entry:** the day a graph this delivery serves can emit `-1`, the pair fusion must
zero *both* dsts and the MMB path must zero its own output — that is a fix in those two call sites, not a change here.

**CONFIRMED by the maintainer, 2026-12-07** (HOP-11's Q2 resolution stands as written): the `dst == nullptr` contract is accepted, no zeroing blocks are launched from those two call sites, and the re-entry condition above is the only thing that re-opens it.

---

## D209 · the mask-less many-query WMMA launch is WRONG on RDNA3_0/RDNA3_5 at head 40 and 72 — the arch restriction is the maintainer's call (`TODO` #446)

**Status:** DECIDED — the maintainer, 2026-12-07: **fix it properly, for RDNA3_0 AND RDNA3_5.**  Not a restriction, not
a head exclusion, not "tile on RDNA3": the mask-less many-query launch must be numerically correct on **all three**
validated arches (gfx1201, gfx1100, gfx1151) and keep the measured 4.4-4.6x op-level win.  The work is handed over in
`HANDOVER-RDNA3-MASKLESS-WMMA.md`; the acceptance test is the op matrix on all three arches (with
`GGML_CUDA_FA_WMMA_256=0` as the control and the probe line as the non-vacuity check).  Found 2026-12-07 while adding
the numeric arm `TODO` #446 owed (a TEST-only change, block `0004`; the dispatch itself is upstream #32930's, carried
untouched at HOP-4).

**The measurement** (tree `dd37bd234`, `test-backend-ops -o FLASH_ATTN_EXT -p 'mask=0 nb=256, hsk=72/40/80'`, F16 K/V,
`prec=f32`, vs the CPU reference, the kernel named by `GGML_CUDA_FA_STAGE_PROBE`):

| arch | hsk=72 | hsk=40 | hsk=80 |
|---|---|---|---|
| gfx1201 (RDNA4, this box) | **OK** | **OK** | OK |
| gfx1100 (`fingon`, RDNA3_0) | **FAIL ERR 0.3986** | **FAIL ERR 0.6551** | OK |
| gfx1151 (`halo`, RDNA3_5) | **FAIL ERR 0.4288** | **FAIL ERR 0.6154** | OK |

`GGML_CUDA_FA_WMMA_256=0` (the tile kernel) reads **2/2 backends passed** on all six arms, so the reference is sound and
the WMMA launch is the defect — and RDNA4 is correct, so it is not upstream's arithmetic per se.  Heads 40 and 72 are
exactly the two the delivery's own GQA WMMA rule refuses by name (`Q->ne[0] != 40 && Q->ne[0] != 72`); the mask-less
rule added at HOP-4 has no such exclusion.

**Why it blocks the release.**  The rule is NEW in this re-base: before it, no AMD build ever selected this launch
(every chooser rule that returned `MMA_F16` on AMD required a mask), so the tile kernel served these shapes.  Shipping
this tree would therefore turn a CORRECT vision-encoder attention into a wrong one on gfx1100 and gfx1151 — the
delivery's two other validated arches — for any mask-less many-query attention (`n_q >= 128`), i.e. exactly the vision
encoders the eight `hsk=72` cases in the op matrix now cover.

**The pattern (measured on `fingon` with a 12-head temporary probe, 2026-12-07): the failing heads are exactly the
`hsk % 16 == 8` ones.**  40 (2x16+8) and 72 (4x16+8) fail; 64/80/96/112/128 pass; 48/56/88/104/120 are not supported by
the backend at all.  Qwen3-VL's production head is 72, so the class is not academic -- and 40/72 are exactly the two
heads the delivery's GQA rule refuses by name, which is now a measured reason rather than folklore.

**The candidate fixes considered at the stop (the ruling is (3), "fix it properly"):**
1. **Restrict the mask-less rule to RDNA4** (`GGML_CUDA_CC_IS_RDNA4(cc)`, the `wmma_max_head = 576` arch): keeps the
   4.4-4.6x win where it measures correct, returns the two RDNA3 arches to the tile kernel they had before.  Precedent:
   D112 option 1 (the few-row MMQ WMMA arm restricted to RDNA3_5 after it corrupted gfx1201), i.e. "restrict, do not
   delete"; the RDNA3 layout becomes a `TODO` row, not a shipped defect.
2. **Exclude heads 40 and 72 from the mask-less rule on every arch** (copy the GQA rule's `!= 40 && != 72`): safest for
   RDNA3 and costs the RDNA4 win on those two heads — and head 72 IS Qwen3-VL's, so it gives back a measured win on the
   arch where the rule works.
A third option (fix the kernel's head-40/72 pad path on RDNA3) is the real fix and is a kernel campaign, not this
session: the RDNA3 MMA instances for those heads would have to be examined against the wide `ncols1 = 64` launch.

**WHAT SHIPPED (2026-12-07, r450, `TODO` #446 CLOSED, `INVARIANTS.md` r450, `WORKLOG.md` 261207.017).**  The ruling is
met with option (3), and the mechanism was neither the pad read nor the wide instance's tail handling: the defect was the
DELIVERY's own `VKQ_C` bound in `fattn-mma-f16.cuh` (block `0004`).  An RDNA3 fp32 C tile spans `T_C_VKQ::J` output
columns, so the accumulator count is `DVp / T_C_VKQ::J` with `DVp = GGML_PAD(DV, 16)` -- the bound the VKQ mma, the mask
rescale and the combine all iterate to -- and block 0004's re-expression used `DV`, which truncates for a `DV % 16 == 8`
head: head 72 asked for 5 accumulators of a 4-element register array, head 40 for 3 of a 2-element one.  Upstream's
expression (`DVp % 32 != 0 ? DVp/J : DVp/(2J)`) was correct for both heads, and RDNA4 never took the truncating arm (its
head-40/72 C tiles are half2), which is why only the two RDNA3 arches failed.  The fix is that one operand plus a
`static_assert` tying the count to the tile span; the dispatch, the instance set and `GGML_CUDA_FA_WMMA_256`'s meaning are
untouched (no arch restriction, no head exclusion, no TILE fallback).  Measured: op matrix green on ALL THREE arches
(7763/7763 gfx1201, 7699/7699 gfx1100, 7699/7699 gfx1151; MMA_F16 on the default arm, TILE on the control, probe on both),
a 15-arm shape/dtype sweep 1826/1826, canonical prefill-logit 0.000000 / 100.000 %, coherence `1c5d32ac537d` and the 9B
cross-arch `aa6691ba9089` unmoved, `gate-spec-purity` PASS, and the op-level win retained at **4.39x** (head 72) /
**4.56x** (head 40) on gfx1201.

**One consequence is recorded for a separate decision, not taken here.**  The GQA rule's `Q->ne[0] != 40 && Q->ne[0] !=
72` was hiding the same bound on the MASKED path: a temporary probe that lifts the exclusion names `MMA_F16` and reads 3/3
on gfx1100 with this fix where the pre-fix build cannot.  Lifting it moves masked prefill attention at those two heads
from TILE to WMMA -- a dispatch behaviour change, owed its own measurement and the maintainer's approval.

**Nothing was changed in the dispatch at the stop.**  The test arm is landed because it is what exposes the defect and
it is correct on its own.  The RELEASE stays stopped until the fix is green: see
`HANDOVER-RDNA3-MASKLESS-WMMA.md` for the repro, the `% 16 == 8` evidence, the instruments, the candidate mechanisms
and the gate ladder.
