# rdna-boosts TODO / follow-up tracker

Cross-project tracker so important state survives context compaction.

## Using this file

**Forward-looking only.**  This file lists open work, items waiting on someone else, accepted limitations
and parked ideas.  **A closed or resolved item is not kept here** — it is one dated entry in
[`WORKLOG.md`](WORKLOG.md) — today's entries at its top, earlier days under `archive/worklog/` — plus the
campaign record that entry points to (`archive/work/<campaign>/`).
Details never live here: they live in `AGENTS.md`, `patches/README.md`, `MANIFESTS.md`, `WORKLOG.md`,
`GREEDY-PURITY.md`, `ENVIRONMENT.md`, `wip/*` and `benchmarks/`.

**How this file is organised.**  The **index table** is the only list: every **OPEN**, **PARKED** or
**WAITING** handle appears there exactly once, in handle order, and nothing else does.  **A row is a pointer**: a
short subject, its kind and its status, plus `— §NNN` when the item needs more.  The evidence, the numbers, the next
actions and the re-entry condition live in that row's `### NNN.` section under *Open Item Details*, in the same
handle order.  A row never states a status its section disagrees with, and a closed item leaves both (the record is
a `WORKLOG.md` entry plus the campaign it points at).

**Accepted limitations** — deliberately not fixed, do not re-report — come last, as `### #NNN — subject`
entries, and they are **not** rows: an accepted limitation is not open work, so listing it in the table would
be the one place a "status" could read as a task.  The handle stays in the heading where one was ever
allocated (a dated record that cites it still resolves, and a re-entry condition needs a name); an entry that
never had one says `### No handle — …`.  Each entry names its re-entry condition, where it has one, and the
records it points at (`WORKLOG.md`, the campaign, the `benchmarks/` or `archive/work/` file).

**Numbers are never reused.**  `#NN` is a permanent handle: an old `WORKLOG.md` entry that cites `TODO #74`
still means the same subject after that item is closed and removed from this file.  New items append.


## The open list

**Next free handle: `#483`** — take this number for a new row and increment this line.  It is a bookmark, not an
item: it has no row and no detail section, and the number is a real handle the moment a row takes it.

| # | subject | kind | status |
|---|---|---|---|
| **378** | the two-arm server corrupts output under heavy concurrent load | beta candidate / correctness | **OPEN** — suspect 1 (the attendance pool's stale pages) is fixed at r363; suspect 2 (the pair itself) still needs a reproducer — §378 |
| **441** | a `promote-patch.py` tool that executes a promotion re-cut's mechanics from a hand-written placement table | tooling / parked | **PARKED** — the placement judgement stays manual; two automation attempts failed on it — §441 |
| **443** | `gate-arch-variants.sh` has not been run since r441 | verification debt / waiting on the checkpoint | **WAITING** — not owed while the variant loader is byte-identical; re-bought at the next major checkpoint — §443 |
| **472** | native FP8 E4M3 for RDNA4: an FP8 weight type (`GGML_TYPE_F8_E4M3`) plus its WMMA GEMM, the activation staging, `GET_ROWS` and the HF conversion path | parked project (feature) (`wip/fp8-support/`) | **PARKED** — builds and is RDNA4-gated, gate 2 fails (0.69x Q8_0); nothing in `patches/` — §472 |
| **474** | correctness-divergence audit follow-up (campaign `wip/correctness-audit-2026-12-15/`): triage Tier A A1-A7, fix or decide A8 (non-RDNA4 generic BF16 MMB dense), reconcile the record contradictions and set the default-on numeric policy | correctness audit / policy | **OPEN** — re-audit at r542: A1-A7 unchanged and untriaged, A8 opened (measured FAIL on gfx1100/gfx1151), all §6 recommendations outstanding — §474 |
| **475** | `test-backend-sched` host-weight "view" case: 6/692 failures vs the delivery's `split->n_inputs > 0` split rule | test divergence / open | **OPEN** — upstream expects 3 splits, delivery rule yields 2; outputs/copy checks pass — §475 |
| **476** | D303: measure upstream's qwen4exp direct depthwise PLE conv (`CONV_2D_DW`) against the delivery r441 fold | D303 measurement / open | **OPEN** — generic op carried, qwen4exp branch left off; A/B owed before adoption — §476 |
| **477** | D303: upstream QSA K/V row-list selection vs the delivery QSA dense fallback | D303 measurement / parked candidate | **PARKED** — delivery QSA path stays default; integrate only after an op-level/e2e measurement — §477 |
| **478** | clef-2 text validation gap: no clef-2 GGUF on this box | verification debt / waiting on a model | **WAITING** — build/registry/unchanged qwen4exp gates pass; clef-2-specific text unvalidated — §478 |
| **479** | HOP-10 re-cut attribution sign-off (12 wholesale files, 82/227 allowlist rows) and `patches/README.md` block notes | release sign-off / docs | **OPEN** — needs maintainer review before release/tag/push; block notes not yet updated — §479 |
| **480** | `gate-gdn-epi.sh` Q4_K `ssm_alpha` arm: no K-quant `ssm_alpha` GGUF at the gate's model path | verification debt / waiting on a model | **WAITING** — f32+merged arms PASS; Q_ARM=0 arm REPORTED — §480 |
| **481** | `gate-moe-promise.sh` fault arm fails on 3-device capture (`MOE_EXPERT_TAKEOVER_FAULT=1`, exit 134) | pre-existing gate failure / open | **OPEN** — seq arm PASS; fault arm fails (D302 names this gate) — §481 |
| **482** | final re-cut `check-gen-docs.sh` after HOP-11/12 `arg.cpp` changes | release gate / waiting on final re-cut | **WAITING** — HOP-7 passed; re-run on the HOP-12 final tree — §482 |

**Two allocation mistakes are on the record, and both are left in place because renumbering would break the dated
records** (the commit messages that cite them are immutable).  The r187-r189 sessions allocated `#190`-`#196` (and
`#218`) as if the sequence had run past `#119`; they are `#120`-`#127` wherever the file was later corrected.  The
2026-11-02 session allocated `#268`/`#269` out of sequence in the same way.  Neither set is reusable.

---

## Open Item Details

One `### NNN.` section per row above, in handle order: what the item is, the evidence and numbers behind its
status, the next action, and its re-entry condition.  A row needing none of that has no section here.

---

### 378. The two-arm server's corruption under heavy load — SUSPECT 1 is the attendance pool's stale pages (fixed at r363)

**What the row is.**  The two-arm server is FROZEN and not delivered: `archive/work/prefill-decode-arms/artifact-r382/`
is its code reproduction and `wip/prefill-decode-arms-v2/` is the campaign that would replace it.  Under heavy
concurrent load it corrupts its own output, and that is the campaign's last known open defect — which is why the
artifact ships as a BETA rather than as a block.  **Re-entry:** any pair run whose text differs from the
single-context server at the same seed, or a `state-split`/`arms` gate failure that is not reproducible on the
pair-off arm.

**The observation (2026-11-24).**  Pair ON, pushed hard: output corrupted.  No reproducer, no captured failing run,
no localisation; the same build passes its crash/split-state/text/gate ladders.  It is why the artifact ships BETA.

**SUSPECT 1 = the delivery's pool, not the pair (r363, 2026-11-25).**  Block 14's writer rule re-filled a resident
pool page only when the batch that wrote it also RESOLVED (the decode band), so a batch that wrote the KV mirror
without resolving — a prefill chunk, the QSA dense/shortcut arm — left the resident copy holding the PREVIOUS
request's bytes, and the pool served them (GitHub PR #369, `WORKLOG.md` 261125.010, `INVARIANTS.md` r363).  A
two-arm server under concurrent prefill + decode re-prefills cells another slot left resident constantly, so the
shape fits without any pair-specific race.  **The pool was ENABLED in the corruption run:**
`LLAMA_KV_REGION_POOL=N` / `--kv-region-pool N` is the same switch as `--kv-attendance-pool on` — the numeric size
is accepted and IGNORED since r247, the placement is not — and this box's Flash-Next IQ4_NL `runme` sets
`LLAMA_KV_REGION_POOL=32768`.  Measured on the delivery alone: two requests over a shared prefix read 225-228 M
mismatching words on the r362 tree with a wrong answer, `bad 0` and the resident-sparse arm's text with
`ggml_kv_pool_drop`; 217 M on gfx1100 (`fingon`), same fix, same equality (`WORKLOG.md` 261125.011).  So the pool
alone is SUFFICIENT to corrupt an answer.

**SUSPECT 2 lost a mechanism at the r369 port (2026-11-27, `WORKLOG.md` 261127.023).**  The pair no longer shares the
staged transport: `llama_context_disable_staged_transport()` puts both arms on the plain whole-table/gather transport,
because r369's pipeline slots, transport region and Meta ring are backend state booked per scheduler — so the
slot-aliasing and the release race are gone *by construction*.  That removes a whole candidate mechanism for a
two-arm-only corruption, and a re-test should start from the ported artifact (nothing published was ever affected,
and the port also measures 33 % faster prefill on the pair's host-expert arm).

**THE EXPERIMENT that closes or splits this item** (the artifact applies strictly on the r363 tree — applied tree
`c1d50b664`; `archive/work/prefill-decode-arms/artifact-r382/README.md`): build r362+beta and r363+beta, run the load shape that
corrupted with `--kv-attendance-pool on LLAMA_KV_POOL_VERIFY=1` on both, and read the teardown `bad` counter plus
the same-seed text against the pool-off arm.  r362 `bad > 0` and r363 `bad 0` with identical pool-off text means
the corruption was this defect; what remains is SUSPECT 2 — a pair defect with no reproducer.  **Record the shape
with the run** (request pattern, `-np`, `-c`, `cache_prompt`): that record is what this item has always lacked.

---

### 441. A `promote-patch.py` tool for folding a contribution into the blocks — the mechanics, not the judgement

**What it is.**  Promotion is the one release step still done by hand: split the contributor's rebased diff into
hunks, place each hunk in the block that owns the line it edits, `git add -A` + amend with the committer date
stamped from the author date, and verify the tip tree.  r437, r440 and r441 each re-derived it (~40 min of
mechanics per promotion, plus one abandoned attempt at r440 and two wasted runs at r441).  `MANIFESTS.md` ->
*Promotion re-cut* now carries the recipe; a script that executes steps 3-4 (given the placement table) would
remove the rest.

**Why it is not written yet.**  Two automation attempts on r441 failed on the same thing: "the earliest rung whose
text the hunk matches" is *not* a safe automatic rule -- the merged `ssm_beta_alpha` fold's hunks match block
`0010`'s text, but placing them there makes block `0011`'s patch stop applying (it rewrites the same region), so
the chain has to be rebuilt by hand-verified placement.  A useful tool therefore takes the placement table as
input (the judgement) and owns only the mechanics: split, order, late-fallback, determinism, tree verification,
and the `hunk -> rung` table for the block notes.  The failed `--check` runs are in this entry's WORKLOG.

**Acceptance.**  Fed r441's own table it reproduces tree `d16de8fc` byte for byte, and its placement table matches
the shipped `patches/README.md` notes.

---

### 443. `gate-arch-variants.sh` has not been run since r441, and the 261206 re-base defers it to a major checkpoint

**What it is.**  The gate for the per-arch backend split (`ggml_backend_load_all_variants()`,
`ggml_cuda_device_served()`, the `ggml_backend_score()` export, `GGML_CUDA_DEVICE_ARCHES`): seven arms over a
`GGML_BACKEND_DL=ON` build plus a foreign-arch library, proving the arch filter filters, the loader does not
regress to "best only", the plain-name fallback still works, and the device names stay unique.

**Why it is owed.**  It needs a `build-dl` reconfigure + a foreign `libggml-hip` and is model-free but
build-heavy, so it is the one AGENTS row that can go stale between releases without any text arm noticing.

**State at the 261206 re-base.**  HOP-1 (2026-12-06) resolved the only `ggml-backend-reg.cpp` conflict as a
pure **union** (upstream's three HRX additions beside the delivery's untouched variant loader, the file
differing from r443 by exactly those added lines), so the gate was **judged not owed** for that hop — the
loader body, the arch filter and `ggml_backend_score()` are byte-identical.  The maintainer's ruling
(2026-12-06) is that the gate is re-bought at the **next major checkpoint** rather than per hop.

**Acceptance.**  `gate-arch-variants.sh` on the current tip, arms 1-4, 6 and 7 PASS (arm 5 needs a mixed-arch
box and is never PASSed without one), recorded with `scripts/gate-evidence.sh record --tree <tip tree>`.  Any
hop that *does* move the variant loader (a hunk inside `ggml_backend_load_all_variants`,
`ggml_backend_variant_serves`, `ggml_backend_visible_arches` or `ggml_cuda_device_served`) buys it in that hop.

---

### 472. Native FP8 E4M3 for RDNA4 — a weight type, parked behind a GEMM regression (campaign `wip/fp8-support/`)

**Why it exists.**  Single-request prefill is 70-81 % `mul_mat_q`, so the vLLM gap is a GEMM problem, and the int8
MMQ is epilogue-bound (~57 TFLOPS against Q8_0's 83 and F16's 107).  FP8 tensor cores need no int8 dequant epilogue;
gfx1201's fp8 WMMA peak is ~171-370 TFLOP/s-class against the int8 MMQ's ~41.5 T-MAC/s.  llama.cpp has **no FP8
weight type at all**, so today's "75 % of vLLM" comparison is engine *and* precision — and the `cllm` port already
measured **+13-17 % prefill over Q8_0** on a 4B / gfx1201.

**What exists.**  `wip/fp8-support/patches/` = the original 23-commit `cllm` series (provenance, `~/cllm` tip
`7c17faffc`); `patches-rebased/` = 13 commits / 37 files / +5374-12 on the r9 base, with the 10 superseded commits
(chunked GDN, ssm-conv, perf docs — block 02 ships a newer GDN) dropped.  The campaign's own files are
`README.md`, `PLAN.md`, `HANDOVER.md` and `RESULTS-2026-09-26-rebase-gate.md`.  The port is `GGML_TYPE_F8_E4M3` (43),
`ggml-cuda/fp8.cu` (`mul_mat_fp8_wmma`: CTA 128x64, 8 warps, `GROUP_M=4` pid swizzle, 16x16x128 tiles,
register-staged, repacked weights; `quantize_fp8` staging and a `dot4` GEMV for decode), HF `safetensors` loading,
the `--outtype fp8_e4m3` converter, a CPU quant + `GET_ROWS` (bit-exact vs CPU) and RDNA4 gating (compile-time
`RDNA4` + runtime `CC_IS_RDNA4`, scalar fallback otherwise).

**Where it stopped (gate 2 fails).**  4B, `pp512`, gfx1201, same box: Q8_0 **8146 ± 221** against `F8_E4M3`
**5607 ± 15** — 0.69x where `cllm` had 1.16x.  The delivery's MMB/GEMM work had meanwhile taken Q8_0 up 32 %
while the fp8 WMMA path did not follow it, so what inverted is the ratio, not the fp8 kernel.  The fp8 path runs
~65 TFLOP/s against the ~77 the old notes recorded on the same source, and `fp8_repack_weights` takes 7.3 % as if
it ran per call (it is meant to be a lazy one-time layout change cached on the context).

**Next actions** (`wip/fp8-support/PLAN.md`, in order).  (1) Interleaved A/B of `mul_mat_fp8_wmma` on the re-based
tree against `~/cllm` at the same `pp512`, to isolate codegen from launch configuration; (2) fix/confirm the repack
caching (target its 7.3 % to ~0); (3) re-run the 4B gate (fp8 must beat Q8_0 again); (4) only then convert
`/llm/models/Qwen3.8/27B/FP8/` and measure `pp8192` against the int8 baselines (Q8_0 1371 / Q6_K 975 / Q4_K_XL
1254 t/s), which is the number that decides the campaign; (5) lift AITER's gfx1201 `A8W8_BLOCKSCALE` tiles /
`GROUP_SIZE_M` / `kpack` (target `mul_mat_fp8_wmma` >= 110 TFLOP/s effective; AITER's Triton reaches 121-137 against
our 77-98).

**Risk / the correctness cliff.**  HF fp8 (per-tensor/per-channel weight scales, dynamic per-token activations) ->
the 128-block `block_f8_e4m3` grid, where a wrong scale mapping produces plausible-but-wrong text.  The oracle is
PPL against the vLLM fp8 record (fp8 6.2250 vs Q8_0 6.2464) plus the prefill-logit KLD, never a text hash alone.

**Not the same thing as r503's FP8 GEMM.**  This row is a weight type and a model-conversion path.  The r503
opt-in `GGML_CUDA_MMB_FP8` E4M3 dense GEMM (default off) is a compute path for int-quantized weights and does not
supersede it.

**Record.**  This section replaces the deleted `#116` body (2026-12-11, no `WORKLOG` entry); re-issued as **`#472`**
at the maintainer's instruction 2026-12-13 (`WORKLOG.md` 261213.002) — the subject is parked, not dead.  The
campaign record lives in the `wip/fp8-support/` directory, which `AGENTS.md`'s WIP rules keep out of the delivery.

---

### 474. Correctness-divergence audit follow-up (campaign `wip/correctness-audit-2026-12-15/`)

**What it is.**  The forward-looking half of the two correctness-divergence audits: the original audit at r527
(`wip/correctness-audit-2026-12-15/AUDIT.md`) and the re-audit at r542 (`AUDIT-r542.md`).  The r528-r542 period
fixed several live default-on divergences (r531 few-row WMMA removal, r537 Q8_1 block-sum correction,
r530/r532/r533 RDNA4 exact dense paths, r536 exact gatemix and the r538/r540/r541/r542 correctness fixes), but
left the original Tier A items and every policy recommendation open, and added one new default-on finding.

**What remains open (at r542, tree `a345d810…`).**

* **A1-A7 unchanged and untriaged** — `LLAMA_HC_MIX_Q6K` (0.0225-0.0239 / ~93.8 %), `LLAMA_FUSED_HC_MIX`
  (0.0226 / 93.9 %), `LLAMA_FUSED_DSV4_HC_PRE`/`_POST` (0.0132-0.0279 / ~96 %; POST split-dependent),
  `GGML_CUDA_MOE_KQ_F16` (0.024373 / 94.941 % at an unconfident point), `LLAMA_SEQPAR` (0.014184 / 96.373 %),
  `GGML_CUDA_MMB_TINY_BF16_XH` / `MMB_BF16_DENSE` (0.014143 / 96.402 %; 0.013781 / 96.427 %) and
  `GGML_CUDA_MMB_ROUTED` (`1` elsewhere; 0.007396 / 96.667 % on IQ4_XS).
* **A8 (new)** — the non-RDNA4 generic BF16 MMB dense path is default-on and measured FAIL on both gfx1100 and
  gfx1151 (Q5_0 0.015982 / 96.848 %; Q6_K residual 0.002015 / 97.923 %; IQ3_S same class).  The r530/r532/r533
  exact fixes were RDNA4-scoped; the deferred campaign is `wip/rdna3-mmb-bf16-precision/` (OPEN, no separate TODO).
* **Record contradictions (§5 of both audits)** — DSV4 pre/post numbers across classes/points; the Q8_0 fused
  mixer reported as 0.0226 / 93.9 % and as 0.000000 / 100 %; `MOE_KQ_F16` hunk purity vs default-flip A/B;
  the `q8ce` "below the 98.0 % floor" sentence against 98.196 -> 98.549 %; `TINY_BF16_XH` default-on vs
  `HC16` default-off; `MOE_KQ_F16`'s RDNA4-only reach in its table row.
* **§6 recommendations not implemented** — no explicit default-on numeric policy, no Tier A triage, no
  confident-point re-measure for A2/A3/A4, no gate instrumentation requiring a default-on over-limit mechanism
  to name its exception.

**Next actions.**  (1) Decide A8 first (`wip/rdna3-mmb-bf16-precision/README.md`: gfx11 exact kernel, per-type
MMQ fallback with its measured prefill cost, or a documented calibrated acceptance).  (2) Triage A1-A7 one by
one: default-off (`=1` opt-in) or a recorded maintainer exception with a confident-point KLD/PPL table and a
visible switch; A4 additionally needs a confident-point flip A/B.  (3) Write the default-on numeric policy and
resolve the r536 `BF16 never default-on` arch scoping.  (4) Reconcile the record contradictions (§5) and
`MOE_KQ_F16`'s reach row.  (5) Add the evidence-instrumentation check from recommendation 4.  (6) Decide whether
the documented issue-#538 `--kv-unified` prefix placement residual remains accepted, and close the cross-arch
validation gaps on r542 (gfx1100/gfx1151 not run for r541/r542; r536 generalized gatemix validated on two models).

**Acceptance / re-entry.**  Each Tier A item has a recorded decision in the owning doc and the default/exception
matches it; A8 is fixed or explicitly accepted on both gfx11 boxes with measurements; the §5 contradictions are
reconciled in one table per item; and the policy plus instrumentation exist and are cited by the next audit.

**Record.**  `wip/correctness-audit-2026-12-15/AUDIT.md` (r527), `AUDIT-r542.md` (r542), `README.md`;
`wip/rdna3-mmb-bf16-precision/README.md`; `WORKLOG.md` 261215.001-.034.

---

### 475. `test-backend-sched` host-weight "view" case: 6/692 failures vs the delivery's split rule

**What it is.** Carried upstream HOP-5 (`759d43c1e`, per-split host weight copies) renamed per-split copies and
the delivery's split rule changed the split count this upstream test expects. `test-backend-sched` has 6/692
failures in the new host-weight "view" case: upstream expects 3 splits while the delivery's r327
`split->n_inputs > 0` rule yields 2; outputs and copy checks pass. Recorded in `LEDGER.md` HOP-5, repeated at
HOP-6 and HOP-9.

**Next action.** Decide whether to adapt the upstream test expectation to the delivery's split rule, change the
split rule if 3 splits are actually intended, or record the divergence as accepted with a note in the campaign
record. Re-run `test-backend-sched` on the final tree.

**Re-entry.** Final re-cut/test pass, or any change to `ggml/src/ggml-backend.cpp` split/copy bookkeeping.
Record: `wip/upstream-rebase-261216/LEDGER.md` (HOP-5/6/9).

---

### 476. D303: measure upstream's qwen4exp direct depthwise PLE conv (`CONV_2D_DW`) against the delivery r441 fold

**What it is.** HOP-5 carried upstream `d820375bd`'s generic `CONV_2D_DW` BF16 support (CPU/Metal), the
`LLM_FUSED_OP_CONV_2D_DW` probe/enum/cparams and `llama-context` probe. The qwen4exp graph branch that would
use `ggml_conv_2d_dw_direct` was left off: on this tree it displaced the delivery's r441 shifted-copy PLE fold
and made `gate-ple-conv.sh` fail on all three device arms. `cparams.fused_conv_2d_dw`/`auto_fcdw` are false
and the delivery fold remains the only qwen4exp path.

**Next action.** If adopting upstream's direct conv is wanted, run an op-level and end-to-end A/B against the
r441 fold on Qwen4-35B-A3B, 3 GPUs `-sm tensor`; adopt only on a measured win under D303 (D203 method), and
re-run `gate-ple-conv.sh`. Otherwise keep the delivery fold and record the decision.

**Re-entry.** A proposed switch to/measurement of the direct-conv branch, or a change in the r441 fold.
Record: `wip/upstream-rebase-261216/DECISIONS.md` D303 amendment (HOP-5), `LEDGER.md` HOP-5.

---

### 477. D303: upstream QSA K/V row-list selection vs the delivery QSA dense fallback

**What it is.** HOP-5 carried upstream `d521ac526`'s generic `ggml_internal_top_k_rows` op, kernels and tests
(57/57) and the `llama-graph.cpp` `fused_kv_rows && kv_unified` merge; the delivery's KV-rows opt-in policy is
kept. Upstream's qwen4exp `sel_group`/`sel_rows`/`build_qsa_sel` branch was not integrated because the delivery
rewrote its QSA path (`build_qsa_top_k`, derived visibility, fused sparse FA, `llm_graph_input_qsa`) and has no
`llm_graph_input_kpool`/`build_qsa_sel` shape.

**Next action.** If integrating row lists into the dense fallback is wanted, treat it as a measurement/promotion
under D303 (op-level and end-to-end A/B against the delivery QSA path, then promotion decision); otherwise park
this item.

**Re-entry.** A measured win, maintainer request, or upstream change to the row-list shape.
Record: `wip/upstream-rebase-261216/DECISIONS.md` D303 amendment (HOP-5), `LEDGER.md` HOP-5.

---

### 478. clef-2 text validation gap: no clef-2 GGUF on this box

**What it is.** HOP-9 carried upstream `19e27494b` clef-2 support. `clef2.cpp` was adapted to the delivery
`build_hc_mix`/`build_hc_combine` API; the delivery's cached QSA machinery remains the default and a parallel
no-memory `llm_graph_input_kpool` path is used only by clef-2. Build, registry/unit tests,
`gate-qsa-multiseq-purity.sh` (21/21) and `gate-qwen4exp-quant-coherence.sh` pass, but there is no clef-2 GGUF
on this box, so clef-2-specific greedy text remains unvalidated.

**Next action.** When a clef-2 GGUF is available, run same-seed greedy text plus the relevant QSA/qwen4exp
gates and record the result; until then keep the gap recorded as an accepted limitation.

**Re-entry.** Any clef-2 GGUF on this box or a remote worker.
Record: `wip/upstream-rebase-261216/DECISIONS.md` D303 HOP-9 amendments, `LEDGER.md` HOP-9.

---

### 479. HOP-10 re-cut attribution sign-off and `patches/README.md` block notes

**What it is.** The HOP-10 re-cut rebuilt the 21-block chain on `c873d177e` at tree
`71fce1bc35ba287bb06d323ab3ecdffc03851a02` (carry tip `2959a86ef`) with `patches/`, `rdna-boosts-all.patch`
and `release.json` regenerated. For syntax closure 12 files were deferred wholesale to block `0000`; the
`patches/FILE-SET-RETIREMENTS.tsv` has 82 transition decision rows and `patches/BLOCK-CLOSURE-ALLOW.tsv` 227
accepted line-layer rows. The final tree is byte-identical to carry and `validate-set.sh`,
`check-rung-file-sets.py`, `check-block-closure.py` and `check-credit.sh` are green, but the block-layer
attribution of the 12 files is coarse and needs maintainer review before any release/tag/push. Separately,
block contents changed at HOP-10 (re-cut plus the verify-band Q8_1 norm-fusion fix in blocks 0007/0011/0016)
and `patches/README.md`'s per-block notes have not been updated (AGENTS rule 11).

**Next action.** Get maintainer sign-off on the re-cut attribution before the release cut; update
`patches/README.md` block notes for the HOP-10 re-cut and the Q8_1 norm-fusion fix, then run
`scripts/check-credit.sh`.

**Re-entry.** Before any release/tag/push (HOP-12 final re-cut) or any block amendment touching those notes.
Record: `WORKLOG.md` 261217.003/.005, `wip/upstream-rebase-261216/LEDGER.md` HOP-10, `release.json`.

---

### 480. `gate-gdn-epi.sh` Q4_K `ssm_alpha` arm: no model at the gate's path

**What it is.** At HOP-3/4 `gate-gdn-epi.sh` passed its f32 and merged arms but recorded the Q_ARM=0 K-quant
`ssm_alpha` arm as REPORTED: the box no longer has a K-quant `ssm_alpha` GGUF at the gate's `MODEL_Q` path
(Q8_0 is not `mmvq_gdn_epi_type`, and the earlier b3a1f137 PASS covered that arm). This overlaps the existing
accepted limitation `#343` for Q5_K/Q6_K/IQ4_XS `ssm_alpha` projections with no local GGUF.

**Next action.** Supply or quantize a GDN model whose `ssm_alpha`/`ssm_beta` use Q4_K (or Q5_K/Q6_K/IQ4_XS),
then run `scripts/gate-gdn-epi.sh MODEL_Q=<that file>` and check the mechanism line; or record the arm as an
accepted limitation alongside `#343`.

**Re-entry.** A suitable GGUF at `MODEL_Q`, or a gate model-path update.
Record: `LEDGER.md` HOP-3/4, `TODO.md` accepted limitation `#343`.

---

### 481. `gate-moe-promise.sh` fault arm fails on 3-device capture (`MOE_EXPERT_TAKEOVER_FAULT=1`, exit 134)

**What it is.** Pre-existing (recorded at HOP-4/5, unchanged at HOP-6/9): `gate-moe-promise.sh`'s seq arm
passes, but its fault arm fails identically on the 3-device capture path with `MOE_EXPERT_TAKEOVER_FAULT=1`
(abort, exit 134). D302 names `gate-moe-promise.sh` among the gates that prove the delivery's CUDA expert
cache engine, so this needs an explicit decision.

**Next action.** Triage the fault arm: determine whether the injected fault hits a state the 3-device meta
capture path cannot survive or exposes a real take-over-promise bug; fix it or record it as an accepted
limitation, then re-run `gate-moe-promise.sh` on the final tree.

**Re-entry.** Final re-cut release gates, or any change to the MoE cache promise/repair path.
Record: `LEDGER.md` HOP-4/5/6/9, `wip/upstream-rebase-261216/DECISIONS.md` D302.

---

### 482. final re-cut `check-gen-docs.sh` after HOP-11/12 `arg.cpp` changes

**What it is.** HOP-7 passed `scripts/check-gen-docs.sh` after adding the generated docs for `--service-sock`
and `--no-chat-input-special`. Later upstream commits (especially HOP-11/12) touch `common/arg.cpp`/help text,
and the three generated docs (`tools/cli/README.md`, `tools/completion/README.md`, `tools/server/README.md`)
must be regenerated into the last OFFICIAL block that touches `common/arg.cpp` (never into temporary `0300`).

**Next action.** On the final HOP-12 re-cut tree run `scripts/check-gen-docs.sh`; if it fails, regenerate with
`llama-gen-docs` and fold the change into the owning official block, then re-run `validate-set.sh` and
`check-gen-docs.sh`.

**Re-entry.** Final re-cut/HOP-12, or any commit changing `common/arg.cpp` options/help text.
Record: `LEDGER.md` HOP-7, `AGENTS.md` *Editing the docs*.

---

## Accepted limitations (deliberately not fixed — do not re-report)

These are closed or accepted: no work is owed, and no row above tracks them (see *How this file is
organised*).  A handle is kept in the heading where one was ever allocated, so the dated records that cite
it still resolve and a re-entry condition has a name; the ones that never had a handle say `No handle`.

### #411 — (closed r401, amended r404) the four delivery-added FA pairs in the IMAGE's default

**r401** (the maintainer's ruling, 2026-12-01) cut `GGML_CUDA_FA_QUANTS`' default from nine pairs to upstream's
five (`q5_1` kept; `q4_0`, `q4_1`, `q5_0`, `iq4_nl` removed) for the image's size budget.  **r404 put the nine
back in the SOURCE default and left the five to the container** (`.devops/rdna-rocm.Dockerfile`'s
`FA_QUANTS_IMAGE`): the cut was a packaging decision, and as a source default it handed every q4_0/q4_1/q5_0/
iq4_nl user the f16-staging fallback -- measured **-22.4 % decode at d98304** and issue #412's report
(`INVARIANTS.md` r404, `CONTAINERS.md`).  Owner of the CMake line: block `0000`; the instances and the dispatch:
block `0004`.  Nothing is owed.

**Not taken, and not owed: the emitted-file prune the row also proposed** (31 of 81 `V <= K` pairs, 1987 -> ~837
instance files, ~1150 deletions, patch set 2154 -> ~1000).  It is a packaging / re-base-surface win with **no
build-time effect** (the default build never compiled the 72 mixed pairs), so it is not a release blocker.  If it
is ever wanted, re-issue it as a new handle and it needs three coordinated edits -- a bits-per-weight filter in
`generate_cu_files.py` (the `iq4_nl`/`q4_0` 4.5 tie keeps both directions), the `all` branch of
`ggml_cuda_fattn_instances()` in `ggml/cmake/common.cmake` (it `FATAL_ERROR`s when a listed combination has no
TU), and `patches/FILE-SET-RETIREMENTS.tsv` rows for the dropped names -- then the re-cut with
`check-rung-file-sets.py`, a default-`GGML_CUDA_FA_QUANTS` build and one `=all` build.  **Re-entry:** a build-time
reason for the prune appears, or an upstream re-base wants the file surface smaller.

### #282 — the mid-run latch's MIXTURE is a ~1e-5 path difference, and it is gated on the LOGITS (retired r299)

`MOE_HOST_POOL_PIN_FAULT=late` leaves a run with the pools it built before the refusal serving and the rest of the
tier stood down, so some ops take the cache path and the rest the scheduler's.  That mixture is a different fp32
association order, and it flips one near-tie token in a 32-token greedy run on some layouts -- **not wrong bytes**:
measured under the field-shape latch **mean KLD 0.000001 / max 0.000051 / same-top-p 100.000 %** (limits
0.005 / 98 %), while the wholesale arms stay byte-identical to `ref` on every build.  Nothing is owed: the
byte-identical *text* assertion was simply the wrong instrument for a mixed state, so `gate-host-pool.sh` now gates
`pinlate` on the KLD (base recorded in-run from the `ref` config) and keeps the text assertion for the wholesale
arms.  The arm itself was also repaired -- sizing moved to registration, so its `g_sized`-only latch had degenerated
to 1 pool of 141 and 2 served ops, and `late` now waits for the first routed op.  **Re-entry:** a mixture whose KLD
leaves 0.005 / 98 %, or one that produces a wrong answer rather than a different near-tie.  Record:
[`benchmarks/2026-11-16-pinlate-mixture-logits.md`](benchmarks/2026-11-16-pinlate-mixture-logits.md), `WORKLOG.md`
261116.006, `INVARIANTS.md` r299, `GREEDY-PURITY.md` §95.

### #141 — the eager take-over's bound is a CAPPED ARENA x a sub-complement pool (retired r274)

`moe_cache_update_host` declines the whole routed op when a pool-backed table is neither a pinned master
(`table_cold_ok`) nor covered by its pool (`pool_covers_table`) and the arena holds fewer than `n_used * n_tok`
slots.  Measured on r273 (2 devices, 35B-A3B Q4_K_M `-ncmoe 40 -lme 8` = 43.8 % coverage):
`MOE_EXPERT_CACHE_MIB=2048` (53 slots/table) reads **46.1 tg** at `-npl 8` against **102.8** for the cache being
off; `2560` (67 slots) fixes `-npl 8` (**134.2**) but not `-npl 16` (**66.2** vs 149.0 off), and the band top needs
**5120** (134 slots, **289.9**).  The row's own premise was wrong: the sub-complement host budget alone does not
reach the band — at the **default** arena the same `-lme 8` arm is the fastest measured (**298.7 / 384.0**, `0`
declines), because auto sizing clamps each table at `n_experts` (256 here).  Both knobs are needed at once, i.e.
asking too much of too little.

**The answers, in order** (cheaper than a cold-source redesign, and why nothing is owed): `MOE_EXPERT_CACHE_MIB=0`
is 2.2x faster than the declining arm; or `-lme auto` (the covering mirror) / `--host-experts pinned` (exempt by
construction); or recover the capped VRAM with block 14's streaming KV (`--kv-window`, `--kv-attendance-pool`).
Not shipped on purpose: a WARN for the cell (a code change and a gate for a configuration the delivery does not
validate, when `decline_all`/`takeover=` already name it at `-lv 4`).

**Re-entry condition:** a real operator report on a supported configuration, or a campaign that lowers the band's
need on its own merits (a legal cold source for a neither-tier expert — the `#273`/gather side of the same
population).  Record: [`benchmarks/2026-11-12-eager-takeover-arena-bound.md`](benchmarks/2026-11-12-eager-takeover-arena-bound.md);
`WORKLOG.md` 261112.010; `ENVIRONMENT.md` (`MOE_EXPERT_CACHE_MIB`); `INVARIANTS.md` r274.

### #319 / #320 / #321 — the APU store's refusal band, the drafter's head budget, and "the MTP draft is not reproducible" (retired r284)

**#319 (the lock policy's refusal).**  The band it named -- a clamp that covers the RAM shortfall but not one slot
per expert table -- turns out to be **unreachable for any model more than one slot-set over RAM**, and the real
tier minimum is `max(one slot per expert table, the cache's own floor)`; the loader tested the first alone, so a
clamp in between let the arena decline and then reported *"the arena is unavailable on this device"*.  The loader
now asks the backend for the floor (`ggml_backend_dev_gtt_store_arena_min`) and refuses with the number to raise;
the four measured arms on `halo` (refusal at `-lme 1`, refusal under a 1 GiB clamp, and `-lme 3` **running**) are in
`INVARIANTS.md` r284.  Refusing inside the band is **necessary**, and an operator whose clamp is below it has two
documented escapes (raise `ulimit -l`, or `MOE_EXPERT_GTT_MLOCK=0`, which bypasses the lock policy so the arena is
reclaimable rather than reserved).  Nothing is owed.

**#320 (sizing the store for a separate drafter's head).**  Parked by the maintainer (r263) and **retired
unimplemented**: the head is pinned *outside* the `-lme` budget on purpose, its bytes are metadata overhead read on
every draft step, so a store sized to include it would trade that away; making it budget-visible is a `common`/
`--fit` term with no measurement behind it and nothing depending on it.  No course of action, so no item.

**#321 ("an MTP draft over 2 devices is not reproducible").**  The attribution was wrong: it is **not** the draft
path and not a race.  A run's greedy text depends on the **expert cache's residency**, i.e. on the persisted
`.moe-heatmap` prior: with the drafter model *loaded* (not used) on a 2-device `-sm layer` split, one prior state
gives `7ca535e1da91` and another `7a3474cbe5f1`, each reproducible within its own state, and
`MOE_EXPERT_PREFILL_IN_PLACE=0` collapses the two (the r258/r266 in-place arm serves a fully resident table from the
arena and stands its fusions down, so residency selects the kernel set).  The consequence is a *comparison* rule, not
a driver fix: a text comparison across processes pins the cache state, exactly as it pins
`ROCBLAS_USE_HIPBLASLT=0`.  `scripts/gate-kv-residency.sh` now forces `MOE_EXPERT_HEATMAP=load` and its multi-device
section is green on the same assertions (`b08d3dbcb1e9` x3, per-device counters intact).  **Still open on the record,
and deliberately not an item:** the two arms are documented as reading the same bytes, so their *magnitude* is
unmeasured (`llama-perplexity` cannot load a drafter, which is the state that produces the partial residency);
re-entry is a prefill-logit arm that can, and a measurement above the 0.005 tolerance.  The chosen way to remove the
coupling -- teach the prefill fusions the in-place contract -- was implemented in r297 and **refuted**: those
fusions cannot fire for a cache-managed table at all, so the coupling was never theirs (`INVARIANTS.md` r297).
**CLOSED r298:** what r297 then blamed -- the in-place prefill *read* (`TODO` #335, #336) -- was a **stale alias**
resolving a sibling ROLE's arena, and the read itself measures KLD 0.000000 / top-p 100.000 % against the staged arm.
The comparison rule stands (pin the prior); the residency-to-text coupling it was written for does not.
Record: [`benchmarks/2026-11-16-in-place-read-alias-role.md`](benchmarks/2026-11-16-in-place-read-alias-role.md),
[`benchmarks/2026-11-14-residency-reproducibility.md`](benchmarks/2026-11-14-residency-reproducibility.md),
`INVARIANTS.md` r284 + r298, `GREEDY-PURITY.md` §89 (corrected) + §94.

### #300 — the attendance pool is NOT supported on a shared host/device pool (an APU) (retired r264)

The pool buys device memory back by keeping the authoritative KV in a **pinned host mirror**, so it only has a
meaning where the host and the device are **separate tiers**.  On an APU they are one: the KV is already in the
memory the GPU reads, there is nothing to buy back, and the two-tier resolve has no model to be correct against
(measured 2026-11-08: a *fully resident* pool still reported ~93 M byte mismatches against its own mirror, and each
run gave a different text).  The cache therefore refuses the request with **one** WARN and leaves the KV as it is;
the resident **window** (`--kv-window`) and the sparse decode arm *are* supported there and validated on gfx1151.
This is not a defect to re-report.  **Re-entry:** a *discrete* device, or a future tier whose mirror really is a
second memory pool.  Record: `WORKLOG.md` 261111.033, `INVARIANTS.md` r264, `scripts/gate-kv-residency.sh`.

### #275 — a prefill-dominated multi-slot mix (`-npl 4`, `-npl 8`) is slower with `MOE_HOST_POOL_RANK=decode` (r224)

The decode ranking is a **single-user** win and its sign inverts under `llama-batched-bench`'s prefill-dominated
mix: on the frozen real-world prior at `-lme 36`, `-npl 4` prefill is 1144.69 t/s against 1292.88 for `combined`
(**-11.5 %**), and one `-npl 8` rep measured -21 % in total (memory was not the cause: `MemAvailable` stayed at
40 GiB).  Accepted because a single-user stream is the common case, and the workaround is documented rather than
hidden: **`MOE_HOST_POOL_RANK=combined`** restores the pre-r224 ranking while keeping the demote, and that is the
setting for a deployment whose traffic is parallel slots.  The demote itself is safe in every cell measured
(+5.3 % single-stream, +1.8 / -0.9 / +0.3 % at npl 1/4/8).  Record: `WORKLOG.md` 261106.012 + the r224 entry,
`archive/work/host-expert-split/HANDOVER.md` §4.3, `ENVIRONMENT.md` (`MOE_HOST_POOL_RANK`).

### No handle — block 15's GTT tier does not reach a multi-device split, or Windows, or a discrete box

Three limits of the same tier, recorded together because they are one hardware story:

* **Multi-device is untested, not merely unclaimed.**  The per-device budget, the per-device head subtraction and
  the free-bytes query have never seen a `-sm tensor` / `-sm layer` split across APUs, and the prefill-stream hook
  declines by geometry on a slice (by construction, not by measurement).  Every box in this repo's validation set
  is one APU or discrete cards, so the gap cannot be closed here.  **Re-entry: a multi-APU host.**
* **Windows: the tier declines by design.**  The single-address premise does not hold on WDDM, so the run keeps
  the previous behaviour (one WARN).  Nothing forecloses an arm later — the platform part is one `mmap`+`register`
  function — and that is the re-entry.
* **The `llama-batched-bench -npl 1,4,8` width arm is NOT owed for this tier.**  It was owed for a discrete box,
  but the store/arena is **inert on a discrete GPU by measurement** (forced-on envs produce zero `GTT` lines:
  `plan_gtt_expert_store()` is only reached from the UMA branch, `gtt_store_open()` is never called, and
  `moe_cache_prefill_stream()` declines on `!g_gtt_arena`), so that arm cannot witness this tier there.  The width
  arm's own subject is decode width (blocks 12/14) and it lives in the MTP protocol, not here.  Record:
  `archive/work/apu-expert-gtt/MEASUREMENTS.md` §27.1 and §28.

### #343 — Q5_K / Q6_K / IQ4_XS `ssm_alpha` projections are on the r304 path with no local GGUF to test it

**Accepted limitation** (r304).  Block 10's GDN gate/beta epilogue takes `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` and
`MXFP4` (`mmvq_gdn_epi_type`), but neither this box nor the contributor's has a GDN GGUF whose
`ssm_alpha`/`ssm_beta` are `Q5_K`, `Q6_K` or `IQ4_XS`, so those three quant types run the same code path
*untested* by anything: the class survey in `DIAGNOSTIC.md` §7.1 covers Q8_0 (most files), F32 (the UD and
`Q6_K` files), `Q4_K` (lmstudio-community's 35B-A3B Q4_K_M) and `IQ4_NL` (which the epilogue declines by type,
so it is the reorder-only control).  What would close it: any GDN-architecture GGUF quantized by llama.cpp's own
`llama-quantize` from a UD-Q4_K_* source with `--token-embedding-type`/default rules (a `Q6_K` requant is the
cheapest), then `scripts/gate-gdn-epi.sh MODEL_Q=<that file>` — the gate's mechanism check is what would catch a
wrong `qk`/`vdr` in the ksplit body for that type (the arithmetic is the body's, shared with `Q4_K`, and the
per-row dot product is unchanged by construction).  Do not add a KLD arm for it before the mechanism line is
observed: an arm that never fires passes vacuously.  The same gap is recorded in the r304 release entry and in
the PR #322 reply, so it is a stated limitation, not a claim.

### No handle — a merged-layout (`hc_*_down_inject`) qwen4exp GGUF with Q8_0 hc weights is untested (r313)

**Accepted limitation** (r313, contributor PR #326).  Block 11's Q8_0 hyper-connection mixer covers the
**separate-tensor** UD layout (`hc_attn_down`/`hc_attn_up` Q8_0, inject F32 or Q8_0), which is what every UD file
on this box is and what `scripts/gate-hc-fusions.sh` and `test-backend-ops` were run against (`UD-Q4_K_XL`,
`test-backend-ops -o HC_COMBINE_MIX` 13/13 with the Q8_0 arms).  A **post-#31028 merged** file (`hc_*_down_inject`
as ONE tensor) takes the same kernels through two `ggml_view_2d` row views of the merged tensor, and the kernels
address every weight row packed at `ggml_row_size(ne[0])`, which a row view preserves -- so the path is
structurally identical to the separate-tensor one -- but **no such GGUF exists here or at the contributor's**, and
the synthetic merged-HC fixture (`tests/test-llama-archs.cpp`, the r303 arm) is F32 with `hc_lr 8`, so it never
reaches the fused op at all.  What would close it: any merged-layout UD flash-next GGUF whose hc weights are Q8_0
(`scripts/gate-hc-fusions.sh MODEL.gguf`, whose class line then says `FUSED-capable ... merged`, with
`SOFT_EXPECT=""`), or a fixture that can emit Q8_0 rows for the merged tensor and pass the fused gating
(`hc == 4`, `hc_lr == 320`).  `LLAMA_FUSED_HC_MIX=0` is the reference for anyone holding such a file; the same
gap is recorded in `archive/work/hc-mix-q8/README.md` and in the PR #326 reply, so it is a stated limitation, not
a claim.

### #404 — a biased FA op stages F16 by design (the native tile read is not exercised with the bias)

**Accepted limitation, not a defect** (r385 re-base, `A204`).  `ggml_cuda_fattn_tile_type_op()` pins an indexed-bias
op to the **F16-staged** tile pair, which is upstream's own configuration for a biased op: every biased shape reads
the CPU result (`FLASH_ATTN_EXT` 7666 OK / 0 FAIL), and every non-biased shape keeps the native q8_0/q4_0/bf16 read
untouched.  The combination that is *not* supported is native-read + bias, which measured NaN before the pin
(`hs=128 nh=2 gqa=3 kv=768 nb=7 n_stream=2 sinks=1`, exact-size K/V; `GGML_CUDA_FA_KV_NATIVE=0`, i.e. the f16 pair,
reads the CPU result).  No delivery model is an indexed-bias op, so the unmeasured win is only worth chasing if
Inkling-2-class models become a validated shape: then the work is the checked-form native row window plus a
`FLASH_ATTN_EXT -p "n_bins=[1-9]"` arm on the native pair.  `WORKLOG.md` 261130.031, the `A204`/`fixups` ledger rows.

### #393 — `draft-lilicorr` has no arm on this box: the type is now loadable, the driver is unexercised (r378)

**Accepted limitation** (r378 amendment, `WORKLOG.md` 261128.022).  `uses_dft()` now names `draft-dflash2` and
`draft-lilicorr` (block 09 amendment), so `--spec-type draft-lilicorr -md <head>` loads its drafter instead of being
ignored -- but there is **no LiliCorr head on this box**, so only the DFlash2 half of the fix has an arm
(`--spec-type draft-dflash2 -md Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf` -> `draft acceptance = 0.95833`, text equal to the
`-md`-alone auto-detect arm and to the plain no-drafter arm).  What would close it: any LiliCorr (or DFlash/DFlash2-with-
scorer) GGUF, then the same four-arm shape -- `--spec-type draft-lilicorr -md <head>`, `-md` alone, `--spec-type none
-md`, and no `-md` -- with identical greedy text on the first three and the `none` arm's one WRN; the drafting arm must
show a `draft acceptance` line and `DFlash target features`.  Nothing else is owed: the predicate is a list over
implementations that already shipped, and the delivery builds and validates with it.

### No handle — TQ1_0 / TQ2_0 (`MUL_MAT_ID`, draft decoding, a non-AVX2 CPU reference)

Block 17's `MUL_MAT_ID` is **not implemented**: a TQ (ternary) MoE keeps its expert tables on the CPU backend by
design, so such a model runs half on the GPU.  Draft/MTP decoding with a TQ model is untested (a speculator's TQ
weight would go through the same `MUL_MAT`, but no TQ model with an MTP head exists here), and the block's
bit-identity is stated against the **x86 AVX2** CPU path only — an ARM build accumulates in another order, so the
oracle itself does not exist there.  Re-entry: a TQ MoE GGUF (then `MUL_MAT_ID` is a feature, with the same
`gate-tq.sh` oracle extended to the routed form), a TQ model with a draft head, or an ARM box whose
`test-backend-ops` TQ run can be compared.  `scripts/gate-tq.sh` reports the first two as not covered rather than
skipping them silently, and `patches/README.md` block 17 names all three.

### #383 — the tool-text protection does not cover meaning-level injection or the realtime endpoint (r357, AMENDED r499)

**Accepted limitation** (r357, contributor PR #360; amended at r499 when `#382` shipped).  The protection keeps a
special-token string that arrives as CHARACTERS in a request body as text, across every input span of the rendered
prompt: a tool result, a tool call's arguments, an assistant's own content/reasoning, and -- since r499 -- `user` and
`system` text (the r357 role-scoped limit is gone; measured on gate 43, the forged turn in a `user` message keeps the
template's own 10 special tokens instead of 15).  What no tokenizer can stop, and this file records rather than tracks:

* **meaning-level injection.**  With the protection on, a forged "second tool result" is plain words inside the one real
  tool result, and the model can still choose to follow them (`archive/work/tool-text/`).  The defence is client-side:
  tool permissions, confirmation before side effects, least privilege.
* **`server-realtime.cpp`** builds its own chat session and never reaches `oaicompat_chat_params_parse()`.  Re-entry:
  that endpoint gaining a chat-template path of its own.

Two documented degradations remain, both narrow: a **request that carries media** takes the space fallback (the prompt
must stay a string for mtmd, which tokenizes it itself), so its tool data is broken with one inserted space
(`< |im_end|>`); and the legacy `--jinja`-off route renders its own prompt, marks nothing, and takes the same fallback.
A **non-BPE vocab is no longer degraded** (r499: the spans reach a `gemma4` vocab with the text byte-identical).  A
single-character protected string is unsplittable by either mechanism -- no vocab in fleet has one (checked with
`llama_vocab_get_attr`: Qwen3.8 0/33, Gemma4 0/24, a Llama-3 vocab 0/256).  Re-entry for the fallback: a client-side
escape on a media request, or mtmd taking a per-part tokenization.

Record: `patches/README.md` block `0016`, `MANIFESTS.md` gate 43, `DIAGNOSTIC.md` §26, `INVARIANTS.md` r499,
`archive/work/tool-text/`.
