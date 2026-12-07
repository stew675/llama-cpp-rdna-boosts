# CLOSEOUT — the four rows that close the 261206 re-base campaign

**Read this after `HANDOFF.md` §0–§3 (state + how to check it) and `PROCEDURE.md` §0 (the three questions) / §5.1 (the
ladder).**  This file is the whole remaining scope of `archive/work/upstream-rebase-261206/`: **four `TODO` rows to fix and
close**, then the release stop (which is still the maintainer's alone).

Already closed and not to be re-opened here: the climb (169/169), the re-cut (`TODO` #452), `#444` (pool lifetime),
`#453` (graph replay identity), `#451` (D207 rows), D208 (confirmed), **r447** (the MTP draft vocabulary re-land,
`DECISIONS.md` D207 AMENDED) and **`#454`** (moved to `upstream/README.md` by policy — an upstream-PR candidate is a
`upstream/` artifact, never an open `TODO` row; `WORKLOG.md` 261207.010).

**STATE: ALL FOUR ROWS ARE CLOSED (2026-12-07).**  `#450` CLOSED, `#449` CLOSED, `#445` CLOSED, and **`#446` CLOSED at
r450** -- the mask-less many-query WMMA launch's `% 16 == 8` head defect was block `0004`'s `VKQ_C` bound (it used `DV`
where the three loops that index the array iterate to `DVp = GGML_PAD(DV, 16)`), the fix is one operand plus a
`static_assert`, and the dispatch is untouched (D209's ruling: no restriction, no head exclusion, no TILE fallback).
Records: `WORKLOG.md` 261207.012 (#450), .013 (#449), .014 (#445), .017 (r450, #446).  Final tree `a82e836ba`,
deterministic tip `6e5dcba03`, `release.json` `v18-8e821c729-r450`.  **What is left is the release stop and one
decision** -- the GQA rule's by-name `40`/`72` exclusion is now arithmetically unnecessary and lifting it is a dispatch
change to be measured and approved, not a rider on this repair.

| item | what closes it | kind |
|---|---|---|
| **`TODO` #450** / D206 | the `gate-prefill-fairness.sh` `share split` criterion repaired to the max-min invariant + `--self-test` + **10/10** runs and a `FAIR=0` control that still fails | gate criterion (delivery) |
| **`TODO` #446`** (CLOSED) | the numeric arm (`test-backend-ops`, mask-less `nb >= 128` at `hsk=72/40/80`, block `0004`) FOUND the defect, and r450 fixed it: the `VKQ_C` accumulator count is `DVp`, not `DV` (`INVARIANTS.md` r450) | test + measurement + kernel fix |
| **`TODO` #449** | the **model-load arm** for a `supports_op`/`offload_op`/`supports_buft` narrowing, as an `AGENTS.md` → *Pick the gate* row (+ the ladder note) | process/doc |
| **`TODO` #445** | an **op-level** A/B on the qwen4exp PLE shape: the delivery's fold vs upstream's `im2col`+`MUL_MAT` form, with a census — then a hybrid matcher or a retirement (**retirement = ask first**) | measurement + a decision |

Do them **one at a time, fully** (fix → gate → fold into the owning block → regenerate → re-validate → record → commit
→ push).  If the session cannot finish one, land it completely and hand over; never leave a half-folded chain.

---

## 0. State to verify first (`HANDOFF.md` §3)

```bash
cd ~/llama.cpp && git status --short | wc -l && git rev-parse rebase-261206/set^{tree}   # 0, 1262468c…
git rev-parse rebase-261206/carry^{tree}                                                # same tree
cd ~/llama-cpp-rdna-boosts && python3 -c "import json;r=json.load(open('release.json'));print(r['base'],r['tree'],r['tip'])"
scripts/gate-evidence.sh show --tree 1262468c53e48686db2e82dfb7039f2b3175a200
```

`release.json` = base `8e821c729`, tree `1262468c`, tip `e87002da4`, optional trees `fa552ca6` / `a4d48fcc` /
cumulative `1380282c`.  The record revision for the MTP re-land is **r447**; the next one is **r448**.

**Also owed by r447 on this tree** (they are *not* separate rows — run them as part of the first item's ladder and
record them, or run them standalone if the first item is a docs-only change):

* MTP **four-axis** protocol (`benchmarks/mtp-adaptive-methodology.md`) on the dense 27B, 2 GPU `-sm tensor`,
  `draft-mtp-adaptive,ngram-mod`, `--spec-draft-n-max 7`, R/P/C/K.
* `test-backend-ops -o FLASH_ATTN_EXT` (the FA matrix) and the **cross-arch** text arms
  (`aa6691ba9089`, fingon gfx1100 + halo gfx1151, **built in parallel**).
* `gate-spec-width-band.sh`, and `gate-prefill-logits.sh` at `--ub 1` / `--ub 4` (only the canonical point was run).

---

## 1. `TODO` #450 / D206 — the `share split` criterion (do this first: it is the only ruler that is currently lying)

**The defect.**  `scripts/gate-prefill-fairness.sh`'s HARD `share split` check reads a FALSE `10/13` (worst ratio
129.00) on a *correct* max-min split, ~40 % of runs, on both the HOP-9 and HOP-8 trees.  The `-lv 5` census names the
mechanism: the failing mode's FIRST step prints `id0 budget=2048` — one request arrived a whole 2048-token window
before the other — so the pair never re-syncs and the TAIL step splits `917/1131`, `516/1532`, `4/516`, while the
passing mode starts `1024/1024` and its tail is `4/4`.  A step where a slot's `added < budget` because it has fewer
tokens LEFT is the max-min split doing its job, and the check counts it as uneven.

**The ruling (the maintainer, 2026-12-07, option (b)).**  Repair the criterion to the invariant the gate claims to
check — **the split's own fair share plus the tail step**, not a `10/13` ratio — and remove the drift (the arrival
race), rather than only not-counting capped steps.

**What to do.**
1. Read `scripts/gate-prefill-fairness.sh`'s `measure_share` / the `share` criterion and the `--self-test`.  The
   passing mode's shape (two `1024/1024` steps) is the model: a step is judged against **the fair share of what each
   slot still has left**, and a slot at its last tokens is capped, not uneven.
2. Close the arrival race so the pair starts in the same step (a first-step barrier, or discard a leading
   single-slot step and retry until both prompts start together).  Keep `--self-test` able to reject the PRE-fix
   criterion — add the pre-fix arm as the self-test's negative control.
3. **Gate:** `scripts/gate-prefill-fairness.sh` including `--self-test`, and `scripts/gate-prefill-duty.sh` on the
   dense, the `draft-mtp` and a streamed host-expert shape.  **Re-entry (from the `TODO` row): 10/10 consecutive
   PASS runs, with a `FAIR=0` control that still FAILS.**
4. Record: close D206 in `archive/work/upstream-rebase-261206/DECISIONS.md` with the measurement, `WORKLOG.md` entry, `TODO`
   row removed, `INVARIANTS.md` note if the invariant is worth a fact.

**Box rule that will bite:** one GPU gate instance at a time.  This one runs a server pair; two instances at once make
every arm report "the server did not come up", which is not evidence.

---

## 2. `TODO` #446 — the mask-less many-query WMMA launch has no numeric arm

**The gap.**  Upstream #32930 (carried at HOP-4) sends a **mask-less, many-query** attention (`!mask && n_q >= 128`,
head `<= 256`) to the AMD WMMA kernel's wide `(ncols1 = 64, ncols2 = 1)` launch — a launch **no AMD build had ever
executed**, because every chooser rule that returned `MMA_F16` on AMD required a mask.  It is proved to FIRE
(`GGML_CUDA_FA_STAGE_PROBE`: `MMA_F16` at `hs=72, n_q=5776, mask=0`; `TILE` with `GGML_CUDA_FA_WMMA_256=0`) on gfx1201
**and** gfx1100/gfx1151, and to be 4.4–4.6x faster at op level.  What is NOT proved is that its arithmetic is right on
AMD: `test-backend-ops`' **correctness** table stops at `nb = 65` for mask-less cases (the vision shapes exist only in
its **`perf`** list, which validates nothing), and there is no vision encoder on this fleet.

**What to do (the cheap route, which is also the durable one).**
1. `tests/test-backend-ops.cpp`: the mask-less *correctness* cases are at the "Head and KV tails in non-causal vision
   attention" block (`new test_flash_attn_ext(72, 72, 4, {1,1}, 64, 65, false, false)` and the two after it).  Add
   mask-less cases that cross the dispatch threshold — `nb >= 128` at `hsk = 72`, `40` and `80` — sized for a
   correctness run (e.g. `kv = 256, nb = 256`, `prec = F32`, `type_K = type_V = F16`).  Keep them in the correctness
   list, not `perf`.
2. Run it: `./build-rocm/bin/test-backend-ops -o FLASH_ATTN_EXT -p 'hsk=72'` (and 40/80) on gfx1201, plus
   `GGML_CUDA_FA_WMMA_256=0` as the control (the tile kernel) — both must pass against the CPU reference.  The
   non-vacuity check is the probe line: the default arm must report `MMA_F16` for the new shape and the control must
   not.
3. Cross-arch: the same case on gfx1100 (fingon) and gfx1151 (halo), **both builds in parallel**.
4. **Block:** `tests/test-backend-ops.cpp` is touched by `0000 0001 0006 0007 0010 0012`; an FA test case belongs to
   **`0004`** (the FA family layer) — add it there (it is fine for the file to gain a hunk in `0004`; the file-set
   check reconciles file sets, not owners).  Then `make-patches.sh` + a fresh apply + `make-release.sh` +
   `validate-set.sh` + the optional re-cuts, exactly as any block amendment.
5. Record: `WORKLOG.md`, `patches/README.md` (`0004` note), close the `TODO` row, `INVARIANTS.md` if the fact is worth
   keeping ("the wide WMMA launch is now covered by the op matrix at `nb >= 128`").

**Do not close this on the timing A/B alone** — that is the row's own instruction.

---

## 3. `TODO` #449 — the ladder had no model-load arm for a `supports_op` narrowing

**The gap.**  HOP-6's `3fcb10c06` (#33190) made both backends' `GGML_OP_SSM_CONV` probe reject the **F16**
`blk.1.ple_conv1d.weight`; the loader then had no buft for it and **Qwen4-35B-A3B would not load** until HOP-7 fixed the
placement hint (`5ca14aabb`).  `test-backend-ops` builds its own tensors, so no ladder arm saw it; the first thing that
tried to load the model was `gate-ple-conv.sh` at the NEXT hop.  (The hint fix itself is already in the set — upstream's
own `GGML_OP_MUL_MAT` line arrived with the base, `patches/README.md` block `0000` says so.  Nothing is owed there.)

**What to do.**
1. `AGENTS.md` → *Pick the gate for what you changed*: add the row — **a `supports_op` / `offload_op` / `supports_buft`
   narrowing is a CAPABILITY change**, and the oracle for a capability is a **load/graph placement**, not
   `test-backend-ops`: one `llama-cli -m <a model whose weight type the narrowing now rejects> -n 1 --single-turn`
   (a load plus one token, seconds), chosen from the delivery's own models, plus `GGML_SCHED_DEBUG=2` when the question
   is *which backend* a node landed on.
2. `archive/work/upstream-rebase-261206/PROCEDURE.md` §5.1: one line in the per-hop ladder ("a hop that narrows
   `supports_op`/`supports_buft` adds the model-load arm above, with the model the narrowing can now reject").
3. If the campaign is being archived in the same change, the durable half is the `AGENTS.md` row — that is what a
   consumer reads; the `PROCEDURE.md` line is for the next re-base.
4. Record: `WORKLOG.md` entry, close the `TODO` row.  A docs-only change owes no gate (`AGENTS.md` says so).

---

## 4. `TODO` #445 — the qwen4exp PLE conv has two forms and only the delivery's is measured

**The gap.**  r441's fold (`ple_conv_check`, `GGML_CUDA_PLE_CONV_FROM_CONCAT`, `GGML_CUDA_PLE_CONV_MIN_T`,
`scripts/gate-ple-conv.sh`) matches the 4-tap `CONT`/`TRANSPOSE`/`MUL`/`ADD` chain; upstream `7dca4a8da` (#33380)
instead builds `im2col` + ONE `MUL_MAT` over a 3-D `[kern, 1, hc_dim]` weight (`git show 8e821c729:src/models/qwen4exp.cpp`
around the `ggml_im2col(... GGML_TYPE_F32)` → `ggml_mul_mat(w, x)` → `ggml_permute` block).  D205 (the maintainer,
2026-12-06) kept the delivery's graph — *dropping measured code because upstream reshaped its own is not on the table* —
so the delivery must now measure the other form before either can be adopted.

**What to do (measurement first, decision second — and the decision may be the maintainer's).**
1. **Two-tree (three-arm) op-level A/B on the qwen4exp PLE shape**, in ONE long-lived source path
   (`scripts/scratch-tree.sh state`), so ccache stays warm:
   * **arm 1** — the delivery's fold as it stands (`PLE_CONV_DIRECT` fires, `GGML_CUDA_CONV_DEBUG=1` census line);
   * **arm 2** — upstream's `im2col` + `MUL_MAT` graph (the base's form for that one matcher; restore just the PLE
     section from `8e821c729`'s `qwen4exp.cpp` — the rest of the file is the delivery's);
   * **arm 3** — the reference chain (`GGML_CUDA_DISABLE_CONV_FUSION=1`).
   Instrument at the **op level** (`llama-bench -p/prefill` on the qwen4exp model, or a `GGML_CUDA_CONV_DEBUG` +
   node-timing read), NOT with a text hash: all three are bit-identical by construction, which is exactly why
   `gate-ple-conv.sh` asserts the mechanism line.  Model: `/llm/models/Qwen4/35B-A3B/Q8_0/…` (the gate's `MODEL`
   default).  Census every arm so the report says which one ran.
2. Then ONE of:
   * a **hybrid matcher** — `ple_conv_check` also accepts the `im2col`+`MUL_MAT` shape (keeps the fold on a file whose
     graph is upstream's), with `gate-ple-conv.sh` extended to that second shape; or
   * the **retirement** of the fold on qwen4exp.  **This is dropping measured delivery code — STOP AND ASK the
     maintainer**, and if approved it is a delivery-arm retirement with a `patches/FILE-SET-RETIREMENTS.tsv` row (the
     same shape as D207's), not a gate outcome.
3. Record: `benchmarks/` record with the three arms and their numbers, `WORKLOG.md`, the `INVARIANTS.md` fact if one
   exists (e.g. "the im2col form is slower/faster at T=…"), `gate-ple-conv.sh` extended if arm 2 is adopted, and close
   the `TODO` row + D205's park.

**Box rules for this one:** one GPU gate at a time; `HIP_VISIBLE_DEVICES` pinned on every multi-device arm (this
model is 94 GiB — a one-card arm dies at load and that is not a defect); `-lv 4` for censuses, **no** `-lv` for text.

---

## 5. Then: the release stop (`HANDOFF.md` §2, unchanged)

Nothing is tagged, nothing is pushed to the fork, no image published.  After the four rows are closed: full ladder on
the final tree, `validate-set.sh` + `check-rung-file-sets.py` + `check-credit.sh` + `check-gen-docs.sh` +
`check-shlib-symbols.sh` + `gate-optional-build.sh` green, every PASS recorded with
`scripts/gate-evidence.sh record --tree <tree>`, **then ask**.  The release commands (personal fork only, the tag, the
worker-built images and `scripts/build-containers.sh --verify-only`) are `HANDOFF.md` §2.

## 6. Recording rules that apply to every item above

* Fold into the block that owns the file; `git apply --3way` on that block's commit, then
  `git rebase --onto <new> <old> rebase-261206/set`; keep `carry` on the **same tree** (its own commit).
* `patches/` is generated — `make-patches.sh ~/llama.cpp 8e821c729 rebase-261206/set`, then a **fresh clone at
  `8e821c729`** + `apply-all.sh` for the deterministic tip, then `make-release.sh --tip/--tree/--optional-tree/--optional-all-tree`,
  then re-cut both optional artifacts if the tree moved.
* A gate PASS is a fact about a **TREE** — record it where it happens, never re-buy it.
* A docs-only change (`AGENTS.md`, `PROCEDURE.md`, this file) owes no gate.
* Report findings **before** the commit, and ask before dropping delivery code, before a release/tag/fork-push/publish,
  and before creating, renumbering or merging a block.
