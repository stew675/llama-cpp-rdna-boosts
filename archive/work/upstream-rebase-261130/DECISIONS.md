# DECISIONS — the re-base's register

**Numbering is `D100`+ and is campaign-local.**  The abandoned campaign's `D1`-`D17` are *evidence*, not
rulings: where one of them measured something, this register cites it as `PRECEDENT` and does not re-derive
it.  Where one of them was **wrong** (`TRAPS.md` T-39b) that is said so.

**Status vocabulary**

| status | meaning |
|---|---|
| `OPEN` | waiting on the maintainer.  **The ladder stops here.** |
| `DECIDED <date>` | answered by the maintainer; the answer binds every later hop |
| `MERGE` | resolved inside a hop without a policy question; the ledger records it, this file does not |
| `OWED` | the answer needs a measurement this box cannot make; the code stays, a `TODO` row is opened |

**The standing rule for every entry.**  A resolution may ADD upstream's capability and may UNION it with a
delivery arm.  It may not REPLACE the delivery's with upstream's.  A replacement needs a maintainer decision
*and* an op-level measurement of the delivery code being removed (`AGENTS.md` rule 13).

---

## D100 — the direction of the union  ·  **DECIDED 2026-11-30 (the maintainer's ruling)**

**The ruling, in substance:** the first re-base attempt failed by repeatedly substituting upstream's
implementations for the delivery's; that must not be repeated.  This campaign **adds** upstream's features and
does **not** replace the delivery's.  The maintainer's working assumption is that upstream's code is essentially
never faster or more numerically correct than the delivery's, so when the two are in doubt the delivery's
behaviour is the one kept — subject only to a measurement that says otherwise (`AGENTS.md` rule 13).

**What it binds.**  Every conflict resolution (`PROCEDURE.md` §0), the reading of every `DECISIONS` entry
below, and `preserve.py` (which fails a hop that loses an owned name).  **Upstream landing a feature is the
first item on the agenda, never the answer.**

---

## D101 — FA bias: three upstream commits bite the same seam  ·  **DECIDED 2026-11-30 — option A**

**Claim.**  Upstream adds a **compact bias** to the existing `FLASH_ATTN_EXT` (`239242322`, ord 073, 14 files),
then a second **indexed bias** path (`2a335259c`, ord 204, 9 files), then **cleans up the bias API**
(`aa631e031`, ord 262, 23 files).  The delivery's FA family is a dispatch of its own: tile/mma/band, native
quantized and native BF16 K/V, the **derived kq mask** (which `D12`/`T-34` gave `src[8..10]` by raising
`GGML_MAX_SRC` to 11), and the GQA-6 fold.

**Why it is not mechanical.**  This is not an added table row: bias is a *new `src[]` input with a new shape
contract* on the op the delivery already re-implemented.  Three commits means the seam is resolved three
times; the third one will re-express whatever the first two produced.

**Options.**

1. **Union (recommended).**  Take upstream's bias representation as an additional input on the delivery's FA
   dispatch: the delivery's kernels learn to read it, the delivery's loader and band rules are untouched, the
   derived mask keeps its slots.  Cost: the delivery's `fattn-tile`/`fattn-mma`/`fattn-vec` signatures each
   grow one input, and every one of the 261 instances changes.
2. Take upstream's FA path for bias-carrying graphs and the delivery's for everything else (two dispatchers).
   Rejected on sight: two FA dispatchers is two kernels' worth of placement question and a second source of
   `n_cols`/band drift.
3. Take upstream's FA wholesale where bias is present.  **This is D100's forbidden case** and would need the
   T-30-class op-level A/B on the bias-carrying shapes before it could even be discussed.

**What would settle it.**  Nothing — it is a design choice, made by the maintainer.  After the choice, the
required evidence is the `FLASH_ATTN_EXT` 134-shape op matrix in both bias arms plus the text/KLD pairs.

**Where it will be resolved.**  The hop that stops at ord 073.  **Expect three hops to touch this seam.**

### D101 — the STOP, characterised (2026-11-30, hop 1 at `A073`)

**THE DECISION (the maintainer, 2026-11-30):** option **A** — the delivery's `FLASH_ATTN_EXT` slots move up to
the top of the range, so upstream's numbering stays byte-identical to upstream's.  The two-table alternative was
considered and rejected (see below).

**Why moving the delivery up is the answer, and a two-table dispatch is not.**  `src[]` is a positional ABI, not
a dispatch table: every reader is `dst->src[k]` in host *and* device (templated CUDA) code, and the graph passes
that walk it (`ggml_op_can_inplace`, use counting, the scheduler's copy, the RPC wire struct) need a
compile-time slot.  A "consult the delivery's table, then upstream's" scheme would have to be static anyway —
which is exactly the constant set this decision lands — and it would not remove the collision, because the
colliding writes are **upstream's own hardcoded `src[6]`/`src[7]`**: remapping *their* side re-collides on every
upstream commit that touches it (ord 204, ord 262, and anything after).  Putting the **fork's** slots at the top
of the range is asymmetric in our favour: upstream's numbering stays byte-identical to upstream's, and a future
upstream slot extension then costs **no relocation at all**.

**What landed (carry `bdb21c448`, hop `A073`):** `GGML_MAX_SRC` 10 -> **12** with the fork's slots named
`GGML_FA_EXT_SRC_KQ_DERIVED_{CELL_POS,TOK_LO,TOK_HI}` = 8, 9, 10 (upstream's bias keeps 6, 7), the policy
written next to the define and enforced by a `static_assert`; readers updated in `ggml.c`,
`ggml-cpu/ops.cpp` (2 loops), `fattn-common.cuh` (predicate + loader) and `fattn.cu`; `RPC_PROTO_PATCH_VERSION`
11 -> 12 because `rpc_tensor.src[]` widened.  **Two facts paid for on the way:**

1. **`GGML_MAX_SRC` must move in PAIRS** — `ggml.c` asserts `sizeof(struct ggml_tensor) % GGML_MEM_ALIGN == 0`
   and `src[]` is the last member, so 10 -> 11 fires that assert.  `T-34`'s "bump to 11" would not compile;
   the correct step is 10 -> 12.
2. **The bias arm is VACUOUS in this tree** (reported as vacuous, not green): upstream's own CUDA/HIP chooser
   declines a bias-carrying node, the CPU *refuses* it in `supports_op` (its implementation is the test oracle),
   and upstream split the CUDA implementation out of this PR — so `test-backend-ops -o FLASH_ATTN_EXT -p
   'n_bins='` runs **0/0**.  Nothing regressed; there is simply no backend to compare yet.

**Evidence for the hop:** `test-backend-ops -o FLASH_ATTN_EXT` **7581/7581** on ROCm0+CPU (CPU alone
**9762/9762**), the fork's derived arm **34/34 on ROCm0 and 34/34 on CPU** (the relocated slots work on the
kernels *and* the reference), the `-lv 4` census prints `derived kq mask flash attention enabled`,
`gate-prefill-logits.sh` **mean KLD 0.000000 / same-top-p 100.000 %** against the r383-era base (the 73-commit
re-base is bit-identical on that prefill point), and same-seed text on the dense 4B (1 GPU) and the MoE
35B-A3B (2-GPU `-sm tensor`).  **No op-level FA A/B is owed**: no kernel changed, only the slot indices, and the
`derived=1` cases above are the op-level read that they did not.

`239242322` was merged into `carry` to measure the collision and then **aborted** (nothing staged, the tree is
back at `c9d368c26` = `A072`).  The measured shape of it:

* **The conflict is 4 files, and 3 of them are pure unions.**  `ggml/include/ggml.h` (1 hunk: declarations
  appended at the same anchor), `ggml/src/ggml.c` (1 hunk: upstream appends `ggml_flash_attn_ext_has_indexed_bias`
  + `add_indexed_bias` where the delivery appends its QSA/indexer/pool block), `ggml/src/ggml-cpu/ops.cpp`
  (2 hunks, the CPU reference) and `tests/test-backend-ops.cpp` (4 hunks, the new cases).  Every other file
  (12 backends' `supports_op`, `ggml-backend-meta.cpp`, `fattn.cu`) auto-merged clean.
* **The one real collision is the `src[]` slot table on `GGML_OP_FLASH_ATTN_EXT`.**  The delivery owns
  `src[6]=cell_pos`, `src[7]=tok_lo`, `src[8]=tok_hi` (the derived kq mask, `ggml_flash_attn_ext_add_kq_derived`)
  and op params `0..4` (`scale, max_bias, logit_softcap, prec, n_kv_max`); upstream's bias takes
  `src[6]=table`, `src[7]=indices` and op params `[5]`.  `op_params[5]` is free here, `src[9]`/`src[10]` are
  free (`GGML_MAX_SRC` is 11), so **the two CAN coexist in one TU** — the layout has to be re-decided, which is
  exactly what `T-34` says the R05 split already intended ("derived form at the top", `src[8..10]`).
* **A finding that shrinks the cost.**  Upstream's own CUDA/HIP path **declines the fused kernel** when an
  indexed bias is present (`ggml_flash_attn_ext_has_indexed_bias(dst) -> BEST_FATTN_KERNEL_NONE`, 4 lines at
  the top of `ggml_cuda_get_best_fattn_kernel`), and implements the bias only as a **CPU reference**.  So
  option 1's *"every one of the 261 instances changes"* is **not owed** for the union: the delivery can take
  upstream's decline rule and its kernels never read the bias (bias-carrying graphs run where upstream runs
  them — the CPU — which is upstream's own behaviour, not a delivery regression).
* **What the union would then cost:** the derived mask moves `6,7,8 -> 8,9,10`, i.e. a renumbering in
  `ggml_flash_attn_ext_add_kq_derived`, the reader in `fattn-common.cuh` and its five users
  (`fattn-tile.cuh`, `fattn-tile-gqa6-fold.cuh`, `fattn-mma-f16.cuh`, `fattn.cu`, `ggml-cuda.cu`) plus the meta
  backend; **no kernel signature, no instance, no loader change.**  Upstream's 4-line decline then goes in at
  the top of the delivery's chooser (which already has the `BEST_FATTN_KERNEL_NONE` path).

**So the two candidate answers, both keeping the delivery's FA mechanism:**

| option | what it is | cost | what is lost |
|---|---|---|---|
| **A** (recommended) | relocate the derived mask to `src[8..10]` (T-34's R05 layout), take upstream's bias API + its **decline rule**; bias-carrying FA runs on the CPU reference exactly as it does upstream | ~8 files of slot renumbering, 0 instances | nothing; the bias op form is simply not HIP-accelerated (upstream does not accelerate it either) |
| **B** | option A **plus** teach the delivery's tile/mma kernels to read the bias | the `src[]` grows one input in ~6 kernel TUs and the instance set is re-cut; plus the 134-shape op matrix in both bias arms | nothing, but it is a **new feature**, not a re-base, and it must be measured (the T-30-class bar) |

Option 1 as written in this register (union with the kernels learning the bias, 261 instances) is now known to
be option **B**, and it is not required for correctness.  **The ladder stays stopped here until the maintainer
picks A or B** — and note that `2a335259c` (ord 204) and `aa631e031` (ord 262) re-touch the same seam, so the
choice is made once and applied three times, the later two being re-expressions of this one.

---

## D102 — GDN: upstream's replay replaces the delivery's bounded snapshot rollback  ·  **DECIDED 2026-11-30 — option 1, and the replay port is OUT OF SCOPE for this re-base**

**Claim.**  `d35dc4d9e` (*GDN: use replay instead of rollback*, ord 079, 32 files, +1265/−231) removes the
per-token state-snapshot model for delta-net: the op takes the previous ubatch's pending inputs and replays
them; `ggml_gated_delta_net_ext(..., keep)` becomes K == 1 and the K form is deprecated;
`llama-context.cpp` turns `rs_replay` on automatically for the delta-net/KDA archs when `n_rs_seq > 0`.
The delivery's block `0005` carries the chunked GDN prefill *and* bounds its snapshots with `n_rs_batch`.
The delivery's win is the **chunked kernel**, not the snapshot engine.

**PRECEDENT (measured, R03 of the abandoned campaign — evidence, not a ruling).**  On its build the target
reported `n_rs_seq=3`, **`rs_replay=true`**, `n_rs_batch=4`, i.e. upstream's replay was the live rollback path
and the delivery's snapshot path was already a **fallback**; the chunked kernel was **unaffected** (it
dispatches on `K == 1`, prefill > 16, in both modes).  That measurement was at `db1165480` — 22 commits behind
this campaign's snapshot — so treat it as an expectation to re-confirm, not a fact.

**Options.**

1. **Union while climbing; A/B at the final hop (the abandoned campaign's amendment).**  Keep both paths
   compiled.  At the last hop, A/B replay vs the snapshot fallback on the delivery's own MTP/rollback shapes
   plus the chunked-prefill arms, then: snapshot wins → keep the union **and make the snapshot the default**
   for the shapes the A/B covers; replay wins → drop the snapshot path **entirely** (no `#if 0`, no tombstone),
   together with the `n_rs_batch` plumbing, in one change.
2. Drop the snapshot path now.  Would be a deletion of delivery code on an inherited premise (T-39b) — ask.
3. Force `rs_replay=false` for the delivery's archs to keep the snapshot primary.  Undoes an upstream
   correctness/design change to preserve a mechanism upstream deliberately replaced — ask first, and it is
   probably wrong (replay uses one state plane, not K+1).

**What would settle it.**  Option 1's A/B: `gate-spec-gdn-split.sh`, the chunked-prefill arms,
`gate-ckpt-reuse.sh` (rollback is the checkpoint path), and the text/KLD pairs.
**Where.**  The hop that stops at ord 079.

### D102 — the STOP, characterised (2026-11-30, hop 2 at `A079`)

The merge was performed against `carry` = `7edb54fa2` (`A078`) and **aborted cleanly** (nothing staged; the tree is
back at `A078`).  Measured shape: **20 conflicted files, 44 conflict hunks**, 34 of the commit's 52 files shared
with the delivery.

**What is mechanical (the bulk).**  `n_rs_batch` and `rs_replay` are the *same argument slot* in a call chain the
delivery added one member to: `cparams` (`llama-cparams.h`, `llama-context.cpp`'s print + its `max()` clamp),
five memory-context constructors (`llama-memory-{recurrent,hybrid,hybrid-idx,hybrid-iswa}.*`), their call sites in
`llama-model.cpp` (4), the `build_rs_inp_impl`/`build_attn_inp_*_impl` signatures in `llama-graph.{cpp,h}`, and
the `ggml.c`/`ggml.h` op.  Every one of those is **union: append the new member beside the old one** — upstream did
not remove `n_rs_batch`'s mechanism, it added a second one, and the snapshot form still exists upstream behind the
`GGML_DEPRECATED` `ggml_gated_delta_net(…, K)` entry point (`ggml_gated_delta_net_impl(…, K, keep)` keeps `K`, and
`_ext` is the `K == 1` + replay wrapper).  So the delivery's bound and upstream's replay can both thread through.

**The four places that need a decision, not a union:**

1. **`src/models/delta-net-base.cpp` (2 hunks) — which graph gets built.**  The delivery builds the K-snapshot
   graph and, for a rollback of the *whole* batch, an extra `pre_src → pre_dst` copy into slot `n_seq_tokens`; its
   `ggml_gated_delta_net(…, K=1, n_rs_batch=1)` is how the chunked kernel is always allowed to snapshot.  Upstream
   builds `_ext(…, pend_k/v/gb, n_rep, keep)` when replaying and `ggml_gated_delta_net(…, K)` when not.  The union
   is a branch on `cparams.rs_replay` — but then both arms must exist for every gated architecture (delta-net,
   KDA, qwen4exp), and the delivery's `pre_dst` copy is only meaningful in the snapshot arm.
2. **`src/llama-graph.h`/`llama-graph.cpp` (3 hunks) — the recurrent-state graph input.**  The delivery's
   `s_copy_extra` (the rows of planes `1..n_rs_seq` of the extra states, so a moved extra state keeps its
   snapshots) has no counterpart in upstream's `has_rep`/`n_pend`/`rep_n`/`rep_cols` (the replay pending-token
   buffers and the conv-window columns).  Both are real; `set_extra_input` and the rep-column views must coexist.
3. **`src/llama-memory-recurrent.cpp` (6 hunks) — the cell move's `rs_max`.**  The delivery's fix is
   `std::swap(dst_cell.rs_max, src_cell.rs_max)` on a `find_slot` move (r195: the bound belongs to the *state*, and
   a moved extra state must keep its snapshots); upstream's is `if (!rs_replay) src_cell.rs_max = 0;` (with replay
   the pending columns travel, so no snapshots).  Union is possible — swap always, then upstream's zeroing under
   `!rs_replay` — but it has to be reasoned through against upstream's `#31656` note, not pattern-matched.
4. **`ggml/src/ggml-cuda/gated_delta_net.cu` (7 hunks) — the kernel interface and the dispatch matrix.**  Good
   news, measured: upstream's replay is a **template boolean plus a `gdn_replay_args` struct** and its kernel
   *preamble* (the pending-token loop) **auto-merged clean** — the conflicts are the kernel signature
   (`beta_sigmoid, s_ids, s_row_stride` vs `rep`), the 4 launch call sites, and the launch **dispatch matrix**,
   which now has three axes (`KDA`, `keep_rs`, `replay`) where the delivery had two, plus the delivery's chunked
   prefill arm.  The `GDN_LAUNCH(...)` macro upstream introduces is the place that matrix belongs.

**Also in the merge and needing a read, not a fix:** `ggml/src/ggml-cuda/ggml-cuda.cu` has one conflict that is a
**1854-line region** — the delivery moved the rope/set_rows predicate and the fusion dispatcher to
`ggml-cuda-try-fuse.cu` (blocks 09/10) and upstream edited them in place; that is a "take nothing wholesale" region
(§0 rule 3), not a hunk.  `tests/test-backend-ops.cpp` (5 hunks) is the delivery's `K > 1` case list + its
`g_min = -0.5f` against upstream's new `test_gated_delta_net_cache_fusion` cases and `-20.0f`.

**The recommendation is unchanged (option 1, union while climbing).**  Upstream did not delete the snapshot
mechanism — it deprecated the *entry point* — so the union costs one branch in the graph builder, one `bool` in a
constructor chain, one dispatch axis, and **zero kernel-mechanism deletion**; option 2 would delete the delivery's
snapshot engine and its `n_rs_batch` plumbing on an inherited premise, which is the R05-class mistake.  What is
owed either way is the **A/B at the final hop** (`gate-spec-gdn-split.sh`, the chunked-prefill arms,
`gate-ckpt-reuse.sh`, text/KLD pairs) to say which engine the delivery should *default* to.

**Cost, so the answer is cheap to give.**  ~20 files, of which 15 are pure signature threading; the thinking is in
the 4 items above plus one careful read of the `ggml-cuda.cu` region.  Estimate one working session to the tree
oracle, and the re-cut (`B2`) is then mechanical by hop 1's method.

### D102 — THE DECISION (the maintainer, 2026-11-30)

**The decision, in substance:** option **1** — this is a real structural pain point that deserves its own
campaign.  Keep the delivery's behaviour as it is now, and file a `TODO` row for that campaign.  The delivery
should ideally move to upstream's replay eventually, because it is the cleaner mechanism, but its side effects
are not yet known: the safe move is to keep the delivery's snapshot engine, treat the port to replay as **out of
scope for this re-base**, and give it its own campaign (`TODO` #401).

So, concretely, for `A079` and the re-cut that follows it:

1. **Union, both engines compiled.**  Upstream's replay (`_ext`, `pend_*`, `gdn_replay_args`, the per-backend
   replay loops) lands in full, and the delivery's snapshot path (`n_rs_batch`, the `K > 1` snapshots,
   `s_copy_extra`, the chunked GDN prefill kernel) stays **exactly as it is today** — nothing is deleted, nothing
   is stubbed.
2. **The delivery's behaviour is preserved**: `cparams.rs_replay` is **false by default** for every architecture,
   i.e. the snapshot engine remains the live rollback path (`D102`'s option 3 as a *holding position*, not as an
   attempt to undo upstream: upstream's auto-enable rule is kept in the code, gated off).  The delivery's text and
   its `n_rs_batch` semantics are therefore unchanged by this re-base.
3. **Upstream's replay is reachable only through a new A/B arm**, `LLAMA_RS_REPLAY=1` (`DIAGNOSTIC.md` §35) —
   default off.  That is the switch the future campaign and the owed A/B need; it is documented as a *diagnostic*,
   never as an end-user option, because nothing measures it as a win yet.
4. **The port of the delivery to replay is a separate campaign**: `TODO.md` **#401**, whose section carries the plan
   (what the snapshot engine is buying, the A/B matrix, the side effects nobody has measured, then the one-way
   delete).  Nothing in this re-base may pre-empt that decision.

**What landed at `A079` (carry `038d01533`, hop 2).**  The union above, in 20 conflicted files — 15 pure
signature threading, 4 needing reasoning (the op's `_impl`/two wrappers and the `n_rs_batch` -> op param **[3]**
move, `rs_replay` gated off, the two `test-backend-ops` classes the auto-merge silently shrank, and the 41-line
replay input-cpy capture ported into the TU block 10 moved).  **The evidence that the delivery's behaviour did
not move:** same-seed greedy text is byte-identical pre-merge vs post-merge on a GDN + `draft-mtp` 2-GPU shape
(`50f9531775ec` both, `rs_replay` off); `test-backend-ops -o GATED_DELTA_NET` **111/111** (both engines' cases)
and `-o GATED_DELTA_NET_CACHE_FUSION` OK; `gate-spec-gdn-split.sh` **PASS** (one 16-token prefill tail for all
four speculator sets while `n_rs_batch` reads 0/5/16/65, text identical, the n-gram arm non-vacuous at 53.33 vs
16.00 mean accept); `gate-ckpt-reuse.sh` **PASS**; `gate-prefill-logits.sh` **mean KLD 0.000000 / same-top-p
100.000 %**.  **And that the replay engine is REAL, not merely compiled:** `LLAMA_RS_REPLAY=1` at `-lv 4` prints
`rs_replay = true` and the memory module's `rs_seq replay` tag, i.e. the arm reaches upstream's code.  That is
exactly the non-vacuity the arm exists for; **no A/B verdict is drawn from it** — that is #401's job.

**What is owed by this hop, then, is not the A/B** (that moved to #401) **but the proof that the union changes
nothing in the delivery's behaviour**: same-seed greedy text on the delivery's rollback shapes
(`-sm tensor` 2- and 3-device, MTP/draft arms), `gate-spec-gdn-split.sh` (a speculator must not choose the prefill
split), `gate-ckpt-reuse.sh`, and the prefill-logit KLD — all with `rs_replay` off, plus one census arm with
`LLAMA_RS_REPLAY=1` that shows the replay path is real (it must reach upstream's code, not merely compile).

---

## D103 — upstream's graph-input async copies vs the delivery's async-input ring  ·  **DECIDED 2026-11-30, implemented as `A135` = `d8a5933b9`** (the evidence is at the end of "THE RESOLUTION"; the STOP that made it a decision is characterised below)

**Claim.**  `62d6c8cb3` (*ggml: allow input async copies*, ord 135, 20 files) gives the graph-input upload path
an async form.  The delivery owns that path twice over: `GGML_CUDA_ASYNC_INPUT*` (the per-thread ring,
`GREEDY-PURITY`-adjacent, with `GGML_CUDA_ASYNC_INPUT_BATCH`'s batched upload kernel) and the pinned-ring
ownership rules.  There is a *measured* history here: PR #194's per-context ring was **declined** because it
drained the batched upload queue (−1.2 %/−2.3 %), and the later re-assessment showed the cost is that these
uploads leave the batched path and become one `cudaMemcpyAsync` each.

**Why it is not mechanical.**  Two async upload paths over the same destination is a correctness question
(ordering/fencing against graph replay) and a throughput question (batched vs per-copy).  Taking upstream's
form and dropping the ring is exactly the replacement D100 forbids.

**Options.**  (1) Union: upstream's `set_tensor_async` semantic on the delivery's ring, with the ring's
ordering state and the batched kernel intact.  (2) Upstream's path for shapes the ring declines, the ring for
the rest.  (3) Replace the ring — needs the op-level A/B and a maintainer decision.

**What would settle it.**  `GGML_CUDA_ASYNC_INPUT_BATCH=0` as the control, decode t/s on 3 shapes, plus the
`set_tensor_async` snapshot-guarantee check (100.000 % on the self-KLD control at `-ub 1` and `-ub 8`).
**Where.**  The hop that stops at ord 135.

### D103 — the STOP, characterised (2026-11-30, hop 2 at `A134`; superseded the same day by `A135`)

The ladder reached `A134` (`5bd90fa0e`, *common : implement named tool choice*) and ord **`135` `62d6c8cb3`
(*ggml: allow input async copies*, 21 files) is the next step.  The merge was **probed and aborted cleanly** —
`git merge --no-ff --no-edit 62d6c8cb3` → 5 conflict regions, `git merge --abort` → `rebase-261130/carry` is
`5ca4e8640` with tree `94b73781f` and no `MERGE_HEAD` (re-probed on the fixed tree: same one file, same 5 regions).  Nothing is half-resolved and no branch was created.

**What auto-merged, and it is most of it.**  20 of the 21 files merge without a conflict, **including** the whole
mechanical half of the feature: `ggml_backend_dev_caps::fast_async_host_input` (`ggml/include/ggml-backend.h`), the
CUDA device's `/* .fast_async_host_input = */ true` (`ggml-cuda.cu`, so the fast path WOULD fire on this box),
`ggml_backend_sched::fast_async_host_input[]` and the per-backend props query, the `+1`-line `set_tensor_async`
plumbing in twelve other backends, `tests/test-backend-sched.cpp` (+107), `tests/test-alloc.cpp` (the dummy device's
`get_props`), and **`src/llama-context.cpp`'s deletion of the `ggml_backend_sched_synchronize()` that guarded
`pipeline_parallel` graph reuse** — i.e. upstream's replacement of that synchronize is already in the working tree
of a merge that is otherwise unresolved.

**What conflicts is ONE file — `ggml/src/ggml-backend.cpp`, 5 regions — and it is the delivery's single most
loaded function.**  `ggml_backend_sched_copy_input` is where block `0001`/`0008`/`0011`/`0015` put the whole input
transport:

| the delivery's mechanism, inside the same function | what upstream's `bool` return + host-sync contract does to it |
|---|---|
| the signature itself: `void (…, ggml_backend_sched_copy_state & st)` (the per-scheduler ids readback cache) vs upstream's `bool (…)` | both sides changed the same parameter list and the return type; every one of the delivery's ~15 early `return;` paths becomes a `return false` **or** `return true`, and that decision is a *correctness* one, not a rename |
| the pipeline in-place consume (`sched->pipe_on`, `sched_pipe_entry_off`, `sched_stage_ev`) | returns early **after** consuming the pipeline slot; upstream's caller now expects to know whether a host read is in flight |
| the Meta backend's per-device `stage_input` ring hand-off | ditto — it takes over the ordering itself |
| the MoE expert-cache ladder: `moe_cache_take_over`, `moe_cache_remap` (twice), `moe_cache_gather`, `moe_cache_update`, `moe_cache_prefill_stream` | each is an early `return` that skips the copy entirely |
| **the pruned expert upload (`copy_experts` → `ggml_backend_tensor_set_async` from the HOST MASTER)** | **this one is an async host read under upstream's own definition, so the union must return `true` from it** — miss it and the host master can be reused by the next split while a copy of it is still in flight.  That is exactly the class of defect the new return value exists to prevent, and it is a *union* hazard, not an upstream bug |
| `wait_before_overwrite()` (the per-backend event ring, `GGML_SCHED_EVENTS`), `callback_copy`, the `cpy_tensor_async` fallback | the tail of the function, which upstream also rewrote |
| the `if (sched->n_copies > 1 || sched_events)` event-ring creation vs upstream's `if (sched->n_copies > 1)` | the last region: upstream *drops* the delivery's `GGML_SCHED_EVENTS` opt-out condition (ported from PR #51, defaulted ON at r26 with a measured 861 → 1072 t/s on `-ub 8192`).  Taking upstream's condition would delete that arm |

**Why it is a decision and not a resolution.**  Superficially this is option 1 (union) and the mechanical half is
already in.  What is *not* mechanical is that upstream's fast path and the delivery's ring are two different
answers to the same question ("who orders a host → device input write"), and upstream's change is **exactly** the
arrangement PR #194 was declined for: it makes each host input its own `set_tensor_async` call, and the documented
cost of taking uploads out of the batched path is the `GGML_CUDA_ASYNC_INPUT_BATCH` drain (−1.2 %/−2.3 % measured
when the per-context ring was declined; the whole reason the delivery's ring batches).  On this box both arms are
*reachable and default-on* for the first time, and nothing in this hop measures which wins.

**The union is what the direction rule asks for** — upstream's capability (one async write per host input, one
synchronize instead of N blocking copies, the `fast_async_host_input` cap, the caller-side `host_read_pending`) on
top of the delivery's ring (which is the backend's `set_tensor_async`, i.e. what upstream's fast path *calls*), with
`copy_experts` taught to report its host read.  Two sub-questions the maintainer owns:

1. **`GGML_SCHED_EVENTS`** — **ANSWERED 2026-11-30: KEPT.  The maintainer wants a performance comparison before
   retiring an arm, and the comparison says there is nothing to gain.**  Measured on the climb's tip
   (`5ca4e8640`), where `GGML_SCHED_EVENTS=0` *is* the retirement (it forces `wait_before_overwrite()`'s full
   device synchronize for every split input, which is what taking upstream's `n_copies > 1` would do):
   * `35B-A3B Q8_0`, `-ncmoe 48`, **1 device**, pp2048, `MOE_EXPERT_HEATMAP=load`, `-t 8`: events **ON 1707.06 ±
     2.83** t/s vs `GGML_SCHED_EVENTS=0` **1703.81 ± 3.02** t/s — **−0.2 %, the CIs overlap**.
   * `35B-A3B Q8_0`, `-ncmoe 24`, `-sm tensor` **2 devices** (`0,1`), pp512, `r=5`: **ON 4740.92 ± 131.05** /
     **OFF 4754.13 ± 175.14** / **ON again 4706.10 ± 250.66** t/s — every arm inside the others' CI.
   The arm's *live* domain is `n_copies == 1` (a single copy slot): the original 861 → 1072 t/s measurement (r26,
   `-ub 8192`) predates pipeline parallelism, and today `if (sched->n_copies > 1 || sched_events)` creates the events
   regardless, so the switch is **inert** on the `-sm layer` + host-expert shape it was measured on.  So: **keep the
   delivery's `|| sched_events`** — it costs nothing measurable in either live shape, and retiring it is a one-line
   change that needs no hop if a shape ever shows a gain.  (`DIAGNOSTIC.md` also records it as the pre-r12
   garbage-prefill workaround, fixed but kept as a kill-switch.)

   **THE RULING (the maintainer, 2026-11-30): with no measured performance benefit to keeping the arm, retire it.**  Done in the fork tree as `8b9a7f94c`: the events are created only at `n_copies > 1`
   (upstream's own condition), a single-copy configuration takes the `ggml_backend_synchronize()` fallback, and the
   getenv is gone.  Retiring is the **conservative** direction — the fallback synchronizes more, never less, so the
   pre-r12 `-sm layer` + host-expert ordering this switch was introduced for cannot be broken by it — and it deletes
   a fork-only delta.  `DIAGNOSTIC.md` §2's row is marked *retired (r385)* with the numbers.  Verified: build green,
   same-seed text unchanged (`1c5d32ac537d`), retired default re-measured **1704.62 ± 2.81** t/s on the 1-device
   pp2048 shape.  **The next re-cut owes a `patches/FILE-SET-RETIREMENTS.tsv` row** for the retired env var (block
   `0000`).
2. **The `llama-context.cpp` synchronize removal.**  **ANSWERED from the code 2026-11-30: the delivery DOES rely on
   it, so the bracket stays.**  It is the DESTINATION-side guard for a graph-input write on a **reused** graph:
   `process_ubatch`'s reuse path calls `res->set_inputs(&ubatch)`, which writes into the input tensors' device memory,
   while with `cparams.pipeline_parallel` (`=> ggml_backend_sched_new(parallel=true)` → `n_copies =
   GGML_SCHED_MAX_COPIES`) the previous `graph_compute_async` may still be *reading* it.  The delivery's CUDA
   `set_tensor_async` — the path that write takes for a compute-buffer input — is the **async-input ring**
   (`GGML_CUDA_ASYNC_INPUT`, default ON): it *enqueues* the copy on `cudaStreamPerThread` and orders the
   **consuming** graph with an event (`ggml_cuda_async_input_wait` before the next `graph_compute`).  That ordering
   runs the wrong way for this hazard: nothing in the ring orders an upload *after the previous compute's reads of
   the destination* — the `done_ev` exists to free ring **bytes**, not to fence the destination.  Upstream can drop
   the synchronize because its async host-input path is only used **without** pipeline parallelism and its other
   path blocks; with the delivery's ring underneath, dropping it is an unmeasured correctness change in a
   `-sm layer`, fully-offloaded, multi-device configuration.  The **source** side is already covered — the delivery's
   `set_tensor_async` snapshots through the pinned ring precisely because "the next ubatch's CPU split rewrites
   [it] in place" — so this is specifically the destination side.  **Resolution: keep
   `if (cparams.pipeline_parallel) ggml_backend_sched_synchronize(sched.get());` and add upstream's capability on
   top.**  Retiring the bracket later is legitimate but owes the measurement: with `GGML_CUDA_ASYNC_INPUT=0` as the
   control, N repeats of a `pipeline_parallel` shape (`-sm layer`, 3 devices, `-ngl` full, `-ub 1` and `-ub 8`) must
   read one text start-to-start, and `GGML_CUDA_ASYNC_INPUT_LAZY_DONE=0` must be inert once the bracket is gone.

**What is owed either way, per D103's own criterion:** `GGML_CUDA_ASYNC_INPUT_BATCH=0` as the control, decode t/s
on 3 shapes, plus the `set_tensor_async` snapshot-guarantee check (self-KLD 100.000 % at `-ub 1` and `-ub 8`), and
one text arm on a `pipeline_parallel` shape to show the auto-merged `llama-context.cpp` removal changes no token.

**Question for the maintainer.**  Proceed with the union (upstream's fast path as an early branch of the delivery's
`copy_input`, `copy_experts` returning `true`, `GGML_SCHED_EVENTS` kept), and run the three-shape + snapshot A/B as
this hop's evidence — or defer `62d6c8cb3` to its own campaign and keep climbing past it?

### D103 — THE RESOLUTION (decided 2026-11-30; **implemented 2026-11-30 as `A135`**, see the evidence below)

Both sub-questions are answered above (`GGML_SCHED_EVENTS` **retired** in the fork tree as `8b9a7f94c`; the
`pipeline_parallel` bracket **kept**).  What follows is the exact resolution to apply — written down because the
analysis took a session and none of it should be re-derived.

**Probe state.**  `rebase-261130/carry` = **`8b9a7f94c`**, tree **`6b49c8aec`**, clean, no `MERGE_HEAD`.  Merging
`62d6c8cb3` conflicts in **one file, 5 regions** (`ggml/src/ggml-backend.cpp`; the line numbers below are from that
probe).  20 of the 21 files auto-merge.

**The `bool` contract, decided.**  `copy_input` may return `true` — "a copy is reading host memory
asynchronously, so the caller must synchronize the split backend before that host buffer is reused" — **only from a
path whose HOST SOURCE is a per-ubatch host buffer**.  On this box that is exactly upstream's new fast path (a CPU
backend's host input that is not a host *weight*).  The delivery's staging/pipeline/expert paths all read the
**read-only host expert master** (model weights, never rewritten per ubatch) and return **`false`**; returning
`true` there would also serialise the transport the delivery exists to overlap.  `copy_experts`' `set_tensor_async`
is therefore `false` too — the earlier worry ("it is an async host read") is settled by what the source *is*, not by
whether the copy is async.

| region | HEAD (delivery) | upstream | resolution |
|---|---|---|---|
| 1 (~3534-3570) | `void ggml_backend_sched_copy_input(sched, split, input, copy_state & st)` + `struct ggml_backend_sched_copy_state` and its comment | `bool ggml_backend_sched_copy_input(sched, split, input)` | **both**: `bool (…, copy_state & st)`, the struct and its comment kept |
| 2 (~3586-3604) | prefetch early return; then `if ((input->flags & GGML_TENSOR_FLAG_INPUT) \|\| (sched_sync_graph_inputs() && ggml_backend_sched_graph_input(input) != nullptr))` → synchronize + `ggml_backend_tensor_copy` | `return false` from the prefetch branch; **then** its fast-path block `if (sched->fast_async_host_input[..] && sched->events[..] == NULL && input backend is CPU && buffer is host && !is_host_weight && nbytes > 0) { ggml_backend_tensor_set_async(…); return true; }` | prefetch branch `return false`; **upstream's fast path verbatim as an early `return true` branch placed before** the delivery's input branch (it is guarded by `events[..] == NULL`, i.e. no in-flight graph is using that copy slot, so it needs no immediate synchronize); the delivery's input branch keeps its condition and returns `false` |
| 3 (~3612-3900) | the whole `else { … }`: pipeline in-place consume (`pipe_on`/`sched_pipe_entry_off`/`sched_stage_ev`), the Meta `stage_input` ring, `wait_before_overwrite()`, the five `moe_cache_*` hooks, the pruned `copy_experts`, then the general `set_tensor_async` tail | upstream's `return false; }` + wait + `callback_copy` + the `cpy_tensor_async` fallback | **the delivery's block stays whole**; every `return;` becomes `return false;`, with a two-line comment at the top of the block recording *why* (the host source is the read-only expert master / model weights) |
| 4 (~4300-4304) | `ggml_backend_sched_copy_input(sched, split, input, st);` | `host_read_pending \|= ggml_backend_sched_copy_input(sched, split, input);` | `host_read_pending \|= ggml_backend_sched_copy_input(sched, split, input, st);` (the caller's `if (host_read_pending) ggml_backend_synchronize(split_backend);` is upstream's and auto-merged) |
| 5 (~4471-4493) | the events block + the `RETIRED 2026-11-30` comment | `struct ggml_backend_dev_props props; … sched->fast_async_host_input[b] = props.caps.fast_async_host_input && iface.set_tensor_async != NULL && !ggml_backend_is_meta(…)` | **both**: upstream's two lines added, the retirement comment kept; `if (sched->n_copies > 1)` is already identical (the retirement made it so) |

**Plus `src/llama-context.cpp` (auto-merges, and must be re-fixed by hand).**  Upstream deletes the
`if (cparams.pipeline_parallel) ggml_backend_sched_synchronize(sched.get());` in `process_ubatch`'s graph-reuse
path.  **Put it back** (sub-question 2): the delivery's async-input ring orders uploads against the *next* graph,
never against the previous compute's reads of the destination.  Keep upstream's removal out with a comment that
names this decision.

**Reference numbers already captured at the pre-merge tip (`8b9a7f94c`), for the post-merge comparison:**

| shape | pre-merge text |
|---|---|
| 4B Q8_0, 1 device, `-sm layer`, `-p "The capital of France is" -n 20 --seed 42 --temp 0` | **100 chars `sha=1c5d32ac537d`** |
| 4B Q8_0, 3 devices, `-sm tensor -mg 0 -c 4096`, same prompt | **100 chars `sha=1c5d32ac537d`** |
| **27B UD-Q4_K_XL, `HIP_VISIBLE_DEVICES=0,1`, `-ngl 99 -sm layer`** — the shape where **pipeline parallelism is ON** (`-lv 4`: `pipeline parallelism enabled`, `sched copies = 4`) | **91 chars `sha=9d322259ff60`** |
| 35B-A3B Q8_0, `0,1`, `-ngl 99 -ncmoe 24 -sm layer` — **not** pipeline-parallel (`sched copies = 1`) | 89 chars `sha=627b2ebd7792` |

**Evidence the merge owes** (D103's own criterion, plus the delivery's contract for a transport change):
`~/bin/build-llama-rocm` (`all`); the four text arms above must reproduce their pre-merge values; the
`set_tensor_async` snapshot guarantee (`GGML_CUDA_ASYNC_INPUT=0` as the control, `-ub 1` and `-ub 8`, N repeats of a
greedy text read one sha); decode t/s with `GGML_CUDA_ASYNC_INPUT_BATCH=0` as the control on three shapes;
`scripts/gate-prefill-logits.sh` (a scheduler/transport change is a prefill change) and
`scripts/check-gpu-faults.sh`.  Then the records: the ledger `A135` row, `D103` → **DECIDED** with the evidence,
`WORKLOG.md`, `COLD-START.md`, and — because the merge touches no `patches/` file — the next re-cut still owes the
`FILE-SET-RETIREMENTS.tsv` row for the retired `GGML_SCHED_EVENTS`.

### D103 — DECIDED, and the merge's evidence (2026-11-30, `A135` = `d8a5933b9`, tree `1f6ff5e80`)

Implemented exactly as "THE RESOLUTION" specifies; the merge commit's body is the per-region record and the ledger's
`A135` row carries the full evidence list.  The numbers, in short:

* `all` build green (`~/bin/build-llama-rocm`), **and** the four pre-merge text shas reproduce **exactly**:
  `1c5d32ac537d` (4B, 1 GPU `-sm layer`) / `1c5d32ac537d` (4B, 3 GPU `-sm tensor`) / `9d322259ff60` (27B UD-Q4_K_XL,
  2 devices `-sm layer`) / `627b2ebd7792` (35B-A3B Q8_0, `-ncmoe 24`, 2 devices).
* The one shape where the re-added bracket is LIVE still says so: 27B 2-device `-sm layer` at `-lv 4` reads
  `pipeline parallelism enabled` and `sched copies = 4`.
* The **snapshot guarantee** holds: 4B, `prompts/reasoning.txt` (385 tokens, a multi-ubatch prefill), `-ub 1` and
  `-ub 8`, 3 repeats in each of {default, `GGML_CUDA_ASYNC_INPUT=0`} — **12/12 runs read one sha `d6159be46d2e`**
  (613 chars).  A ring that did not snapshot would read the next ubatch's bytes and vary run to run; the control
  agreeing at both widths is the point.
* Decode t/s, `GGML_CUDA_ASYNC_INPUT_BATCH=0` as the control, tg128, `-t 8`, `ROCBLAS_USE_HIPBLASLT=0`,
  `MOE_EXPERT_HEATMAP=load` on the MoE arm: 4B 1 GPU **103.62 ± 0.36** / 102.90 ± 0.09; 27B 2 devices
  **25.84 ± 0.39** / 26.29 ± 0.30 (CIs overlap); 35B-A3B `-ncmoe 24` 2 devices **75.83 ± 0.49** / 73.31 ± 0.35.
  The batched upload the delivery's ring exists for is **neutral-to-positive** on all three, so the ring stays as
  the default and the hop needed no throughput decision.
* `scripts/gate-prefill-logits.sh` against a base recorded on the **pre-merge** build (`8b9a7f94c`, the same
  3-device `-sm tensor` point): **mean KLD −0.000000, same-top-p 100.000 %** — PASS.  (Recording the base pre-merge
  is what makes the number mean "this merge", not "the whole climb".)
* `preserve.py --before 5bd90fa0e 8b9a7f94c --after 62d6c8cb3 d8a5933b9`: **PASS**, 0 lost (485 env names, 365
  files, 158 `#define`s, 13 CLI options, 261 FA instances), i.e. the union dropped no delivery name.
* `scripts/check-gpu-faults.sh` over every arm's log and the journal window: clean.

Owed from here (unchanged, register in `LEDGER.md`): the `pipeline_parallel` bracket's *retirement* would owe N
repeats of a `-sm layer` 3-device shape at `-ub 1`/`-ub 8` reading one text start-to-start with
`GGML_CUDA_ASYNC_INPUT=0` as the control — it is kept, not retired, so this is a forward note only.  And the next
re-cut owes the `FILE-SET-RETIREMENTS.tsv` row for the retired `GGML_SCHED_EVENTS` (block `0000`).

---

## D104 — upstream's FA data-loading refactor vs the delivery's loaders  ·  **DECIDED 2026-11-30 — OPTION 1, LANDED as `A159` = `f233a3137`** (`carry` moved; the port's stages, instruments and owed items are `D104-PORT.md`, the STOP that made it a decision is characterised below)

**Claim.**  `94a1e4b72` (*CUDA: refactor & deduplicate FA data loading*, ord 159, 34 files, +743/−874) makes
the tile and mma instances **K/V-typed** (`fattn-tile-instance-<tk>-<tv>-dkq..-dv..`) and instantiates only
`f16-f16`; the loader moves out of the kernel bodies.

**What the delivery owns here, all of it measured (see `TRAPS.md`):**
* **T-30 — the two-instantiation row-list loader**, worth up to **8×** on attention-heavy prefill.  Upstream's
  single-loader + `indices ? indices[k] : k` is the exact change that loses it, and it is *invisible* to text,
  the FA correctness matrix, the KLD gate and `llama-bench`.
* **T-32 — native BF16 K/V *and* BF16 arithmetic.**  Upstream builds the typed mechanism but implements f16
  only, so this is **not** subsumption of the BF16 path.
* **T-34 — the derived kq mask's `src[8..10]`.**
* **T-35 — the GQA-6 fold as an instantiation.**
* **T-36 — one untyped TU per shape with a runtime type-pair dispatch** (vs upstream's per-pair instances).

**Options.**

1. **Union (recommended).**  Take upstream's typed-instance *mechanism* (it is where the build system and
   `generate_cu_files.py` are going) and **re-express the delivery's behaviour inside it**: the dense and
   `kv_rows` loaders stay two instantiations (`__noinline__` included), the BF16 and quantized pairs are added
   as instance types, the derived mask keeps its slots, the GQA-6 fold stays its own instantiation.
   The delivery's whole delta is then expressible as "more instance types + the two-loader structure".
2. Keep the delivery's untyped instantiations and ignore upstream's loader.  Costs: `generate_cu_files.py`
   and `CMakeLists.txt` diverge on every upstream touch, forever — a structurally worse overlay, which is the
   one thing `D100` does *not* forbid fixing.
3. Take upstream's loader wholesale.  **Forbidden without the op-level A/B of T-30**, and the A/B's answer is
   known in advance (8× against it).

**What would settle it.**  The direction is settled by D100 (option 1).  The *evidence* owed afterwards:
`test-backend-ops perf -o FLASH_ATTN_EXT` over the 134-shape matrix vs the r383 structure, and the two-loader
grep (`__noinline__`, the `kv_rows` instantiation) present in the tree.
**Where.**  The hop that stops at ord 159.  **This is the campaign's largest single port.**

### D104 — the STOP, characterised (2026-11-30, hop 2 at `A158`; the ladder is STOPPED here)

The ladder carried `A136`-`A155` clean (20 upstream commits) and `A156`/`A158` as hand unions, and **stops before
`A159` = `94a1e4b72`** (`CUDA: refactor & deduplicate FA data loading (#32901)`).  The merge was **probed and
aborted cleanly**: `git merge --no-ff --no-edit 94a1e4b72` → 27 conflicted paths, `git merge --abort` →
`rebase-261130/carry` is **`2ab780e9b`**, tree **`a45c998f1`**, no `MERGE_HEAD`.  Nothing is half-resolved.

**The probe's shape — 10 content-conflicted files (70 regions) plus 17 path-level conflicts:**

| file | regions |
|---|---|
| `ggml/src/ggml-cuda/fattn-tile.cuh` | **28** |
| `ggml/src/ggml-cuda/fattn-mma-f16.cuh` | **26** |
| `ggml/src/ggml-cuda/fattn-common.cuh` | 4 |
| `ggml/src/ggml-cuda/fattn-vec.cuh` | 3 |
| `ggml/src/ggml-cuda/template-instances/generate_cu_files.py` | 3 (T-8: generated and committed — never hand-merged) |
| `ggml/src/ggml-cuda/fattn-tile.cu` | 2 |
| `ggml/src/ggml-cuda/fattn.cu`, `ggml/src/ggml-cuda/CMakeLists.txt`, `ggml/cmake/common.cmake`, `ggml/src/ggml-hip/CMakeLists.txt` | 1 each |
| **path level** | **4 rename/rename (tile), 5 modify/delete + 4 add/unmerged (mma typed names), 4 delete/delete** |

**What collides, in one paragraph.**  Upstream's refactor is the *typed-instance* mechanism taken to the file
system: `template <ggml_type type_K, ggml_type type_V>` per instance, the instance files renamed to
`fattn-tile-instance-<tk>-<tv>-dkq..-dv..cu`, the K/V loaders hoisted **out of the kernel bodies** into a shared
form, and only the `f16-f16` pairs instantiated.  The delivery's structure is the opposite choice at every one of
those points: **120 tile + 179 mma instance files** (vs upstream's **12 + 21**), one *untyped* TU per head-size
with a **runtime K/V type switch** in `fattn-tile.cu` (`ggml_cuda_flash_attn_ext_tile_case_type<DKQ,DV>` →
`switch (ggml_cuda_fattn_tile_type(K, V, cc))` → `case<DKQ,DV,type>`), its own instance forms in
`generate_cu_files.py` (per-(DKQ,DV,type) tile cases, `DECL_FATTN_TILE_GQA6_FOLD_CASE`, the band
fetch-ahead/wide MMA cases and the MMQ gate types) and therefore its own `FA_QUANTS` list in `CMakeLists.txt`.
That is exactly the **T-36** shape, and inside the two big files it is also where **T-30** lives: the delivery's
`kv_rows` row-list loader is a *separate `__noinline__` instantiation* and upstream's is one implementation with
`indices ? indices[k] : k`.

**Why it is not a resolution.**  The three options above are all still live, and the one the direction rule
recommends (option 1: take upstream's typed mechanism, re-express the delivery's two-loader structure and its
BF16/quantized pairs *inside* it) touches the two files the campaign must not lose (T-30's 8×, T-32's native BF16
arithmetic, T-35's GQA-6 instantiation, T-34's `src[8..10]`), and it renames/regenerates 299 instance files.  It
owes the **134-shape `test-backend-ops perf -o FLASH_ATTN_EXT` A/B against the r383 structure** whatever direction
is chosen — that A/B is the whole reason T-30 is a trap, and it cannot be inferred from a gate, a text hash or
`llama-bench`.  **So this is a decision, not a hop's mechanical union: the ladder stops here until the maintainer
answers.**

**Premises, verified against the commit (T-39b — do not act on an unverified premise):**

* **`TYPES_KV_TILE_MMA = ["GGML_TYPE_F16"]`** in the new `generate_cu_files.py`: the **mma** family is
  instantiated `f16-f16` **only**, as D104 says.  The **tile**/`vec` families keep upstream's `TYPES_KV` =
  f16, q4_0, q4_1, q5_0, q5_1, q8_0, **bf16**, **f8_e4m3** — but **not** the delivery's `IQ4_NL`, and the
  delivery's **mma** instances per type (its native-BF16 MMA arm, T-32) have no upstream counterpart at all.
* **The dedup is `if constexpr`, not a runtime select.**  `fattn-common.cuh` gains
  `flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, use_cp_async, oob_check, use_sparse,
  KV_indirection, use_swizzle, T_src, T_dst>` — a **template-specialisation matrix** with
  `if constexpr (KV_indirection)` and a `static_assert(!use_sparse || KV_indirection, …)` on every
  specialisation.  So upstream *does* keep the row indirection at **compile time** (T-36's concern), and the
  thing T-30 measured — "one implementation plus an unconditional `indices ? indices[k] : k`" — is **not**
  what this commit writes.  What it does do is move the loader into a template matrix in a **shared header**
  that both families instantiate from, which changes the inlining decisions around the delivery's
  `__noinline__` row-list arm (`fattn-mma-f16.cuh:848`, "`__noinline__` on purpose: it is the rare path").
  **That boundary is what the A/B must read — not a claim that upstream's form is slower by construction.**
* The delivery's runtime K/V switch is **host-side per launch** (`ggml_cuda_flash_attn_ext_tile_case_type`,
  `switch (ggml_cuda_fattn_tile_type(K, V, cc))`), so moving to typed instances is a *build-time/instance-count*
  question, not a measured per-token cost.  Its instance count is the real cost: **120 + 179 files** here.

**The options, expanded (the maintainer picks; this is a decision, not a gate outcome):**

| # | what lands | cost / risk | owes |
|---|---|---|---|
| **1. union on the typed mechanism** (D104 option 1) | upstream's `flash_attn_load_tile_impl` matrix + typed instances + CMake/`generate_cu_files.py` plumbing; the delivery's behaviour re-expressed **inside** it — the `__noinline__` rows arm as its own specialisation, `IQ4_NL` and the delivery's per-type **mma** instances added to `TYPES_KV`/`TYPES_KV_TILE_MMA`, the GQA-6 fold and band/wide cases as typed cases, the derived mask keeping `src[8..10]` | the campaign's largest port: 299 instance files renamed/regenerated, the two big headers re-authored, `generate_cu_files.py` regenerated (never hand-merged, T-8) | the **134-shape `test-backend-ops perf -o FLASH_ATTN_EXT`** A/B vs the r383 structure (the `__noinline__` boundary is the measured question), plus `gate-prefill-logits.sh` and the FA correctness matrix |
| **2. keep the delivery's FA structure, harvest only the non-FA parts of `94a1e4b72`** | `cp-async.cuh`, `scripts/hip/gcn-cdna-vgpr-check.py`, the `ggml-hip`/`ggml-musa` CMake plumbing; every `fattn-*` file, the instance set and `FA_QUANTS` stay the delivery's | **permanent structural divergence** on the delivery's flagship feature: every later upstream FA/instance commit conflicts, and `check-rung-file-sets.py` needs a decision row for the upstream files not carried | nothing new (the FA code is byte-identical), but the divergence and the un-carried upstream files must be recorded as a decision |
| **3. take upstream's loader wholesale** | upstream's structure with the delivery's behaviour dropped where it does not fit | the T-30 class: up to **8×** on attention-heavy prefill if the row-list specialisation is lost, invisible to every gate | the same A/B — and, if it reads against, a maintainer-accepted measured loss |
| **4. skip `94a1e4b72` for now and keep climbing** | the ladder continues at `A160` with the delivery's FA structure untouched; the port becomes its own campaign (the D102/`TODO` #401 pattern) | the skipped commit's *later* dependants (`sync : ggml` syncs, any further FA touch in the 269) still conflict against the delivery's instance set, so the debt is deferred, not avoided; the skip must be recorded (a `FILE-SET-RETIREMENTS`-style decision row + `SCOPE.md`) | nothing up front; the port's own campaign owes the A/B |
| **5. hybrid by family** — take the refactor for **`fattn-tile`**/`vec` (upstream keeps every type there, and the delivery's tile instances already carry the type in the name), keep the delivery's **`fattn-mma-f16`** structure (where T-30 lives) | a typed tile family + the delivery's mma family, with `fattn-common.cuh` carrying both forms | two mechanisms in one shared header, the GQA-6 fold and band/wide cases are tile-side so they must be re-expressed anyway; `FA_QUANTS` becomes two lists | the A/B, restricted to the tile family plus a full-matrix regression read |

**State at the stop, all green:** `all` build on `2ab780e9b`; H0 text arms identical to the pre-`A136` values
(`1c5d32ac537d` 4B 1-GPU `-sm layer`, `627b2ebd7792` 35B-A3B `-ncmoe 24` 2-GPU `-sm tensor`);
`preserve.py --before 62d6c8cb3 d8a5933b9 --after c94333133 2ab780e9b` **PASS** (0 lost: 485 env names, 365 files,
158 `#define`s, 13 options, 261 FA instances).  ⚠️ `preserve.py`'s `--after` upstream **must be the ladder
position** (`c94333133`), never `master`'s tip: with `81a22ceb7` the diff pairs the delivery's instance files with
upstream's *not-yet-carried* typed ones and reports 6 phantom losses (measured here).

---

### D104 — the maintainer's priority (2026-11-30), and what it settles

**The priority, in substance:** the delivery's full run-time performance and its correctness come first, and
additional compile time is explicitly acceptable to get them (the r383 restructure had already won about four
minutes across 24 CPUs).

That is the tie-breaker for every remaining question in this port, so it is recorded as the rule:

1. **Runtime behaviour and correctness outrank everything.**  A resolution that is cheaper to maintain but changes
   what the kernel does on this box is rejected, whoever wrote the newer version.
2. **Build time is a convenience, not a constraint** (the r383 restructure already bought ~4 min across 24 CPUs).
   A structurally better overlay may therefore cost compile time — but `GGML_CUDA_FA_QUANTS=all` stays a 13-20 h
   single-core configuration and is still not a shipping default.
3. **Converging with upstream is a MEANS, not the goal**: adopting upstream's mechanism is worth effort because it
   lowers the cost of every *future* re-base, but never at the price of (1).

**The decision, recorded:** option **1** — upstream's typed-instance mechanism, with the delivery's behaviour
re-expressed inside it — and, per the priority above, **typed instances for both families** (the mma family's
runtime K/V dispatch is given up in exchange for convergence; it stays the documented revert point).  Nothing
further is owed by the maintainer for the port itself: the port's stops are the instruments (a red 134-shape A/B,
a red correctness matrix, a red KLD gate) and the ladder's later `OPEN` entries (D105 at ord 183 onwards).

**Consequence (amends port finding F-B in [`D104-PORT.md`](D104-PORT.md)).**  The mma family is converted to
upstream's **typed instances as well** (per diagonal type pair, keeping the delivery's kernel bodies, its band
geometry and T-30's two-instantiation loader *inside* the typed form), because with the measured build cost
(+1.6 min cold, +1.8 min per mma-header edit on 24 cores) there is nothing to buy by keeping the runtime dispatch
except avoiding work.  The runtime-dispatch variant stays available as the **revert point** if the 134-shape A/B or
the correctness matrix reads against (the port is staged on `rebase-261130/d104-port`, and the pre-port header is
`carry`'s).

---

### D104 — LANDED (2026-11-30, `A159` = `f233a3137`, tree `a460fb0eb`)

The port is complete and `carry` carries it.  The merge commit's tree **is** the port's verified tree (byte for
byte), with `94a1e4b72` as the second parent, so the ladder step is a merge whose resolution is the port.

Green, on one build of that tree: the `all` profile; `check-shlib-symbols.sh` (24/24 libraries resolve every
symbol); the **7581-case `FLASH_ATTN_EXT` matrix 7583 OK / 0 FAIL** (same count as the `2ab780e9b` baseline) — it
found three real defects on the way (one native-read override for two operands; the node's scratch sizing drifting
from the launcher, which wrote a mixed pair's converted V past the allocation; and K/V strides that must be bytes
because a q4_0 row of head 96 is 54 B) — all fixed in `3e234b35a`; `gate-prefill-logits.sh` **mean KLD 0.000000 /
same-top-p 100.000 %**; the H0 text arms `1c5d32ac537d` and `627b2ebd7792`; `check-gpu-faults.sh` clean;
`preserve.py` PASS with 265 renames proved reachable.

**The maintainer's two rulings of the same day that this landing produced, recorded here because they bind later
hops:**

1. **The 134-shape A/B is accepted as measured, not explained away (option C).**  It reads 58 shapes faster, 6
   slower; the two coherent losses are q8_0 prefill at hsk 256 GQA 8 (1.10x / 1.08x, stable over three runs) and
   there is no same-day control build.  The hop lands with the numbers recorded and a follow-up campaign opened
   (`TODO` **#403**), which starts by recording that same-day control.
2. **`preserve.py` judges FUNCTION, and a rename must be proved reachable** — at both points.  Its instance
   surface is read from the `DECL_*_CASE(...)` content, so a typed-instance regroup is RENAMED and not LOST; a
   rename nothing can select is LOST; and a kernel that was never reachable at either point is dead weight to be
   **removed**, not preserved.  That rule immediately proved two sets the delivery carries: **12** `f8_e4m3` tile
   instances (dead at both points — the selector never returns `GGML_TYPE_F8_E4M3`) and **864** mixed tile pairs
   the typed generator emits but the one-type tile select can never choose (both recorded in `TODO` #403 for
   removal; the removal is a generator + CMake change and is asked before it is cut).

**Owed at the re-cut (not by this hop):** `patches/FILE-SET-RETIREMENTS.tsv` rows for the retired per-(head,type)
instance names (mechanically derivable from the old and new generator output) and for upstream's 21 typed f16-f16
mma instance files, which this tree does not carry; plus the four declaration-macro rows already added.

## D105 — BF16 `src1` reaches F32-only delivery kernels  ·  **DECIDED 2026-11-30 — option 1, LANDED as `A183` = `d1cfc0a46`** (the entry below is the characterisation that made it a decision)

**Claim.**  `09c141064` (*BF16 src1 for MUL_MAT / MUL_MAT_ID*, ord 183, 14 files) lets a BF16 `src1` into the
fused `mul_mat_q` path.  The delivery's GLU/swiglu quantizers and its `vb` kernel are **F32-only**
(`TRAPS.md` T-33), and its fusion predicates assume it.

**Options.**  (1) Union: keep the F32-only kernels, add the type predicate + `GGML_ASSERT`
(`!swiglu || src1->type == GGML_TYPE_F32`, `std::is_same_v<T_y, float>`) so a BF16 `src1` **fails loudly
instead of computing garbage**, and make the fusion predicate refuse BF16 for those arms.  (2) Teach the
kernels BF16 — a real feature, not a re-base.  (3) Take upstream's F32/BF16-generic quantizer — a replacement
of validated arithmetic; ask, and measure.

**What would settle it.**  Option 1 is the D100 answer and needs no measurement; options 2/3 do.
**Where.**  The hop at ord 183.  **Do not ship the hop without the assert** — that is the difference between a
crash and silent wrong numbers.

### D105 — option 1, landed (2026-11-30, `A183` = `d1cfc0a46`)

The maintainer's answer was option 1 ("go"), and the hop landed it: upstream's typed-src1 **mechanism** whole, the
delivery's F32-only kernels **still F32-only and refusing a BF16 src1 loudly**.  What that means in the tree:

* `ggml_cuda_mul_mat_q` asserts `(!swiglu && !swiglu_dense) || src1->type == GGML_TYPE_F32` **above** upstream's
  own F32/BF16 assert, i.e. the fused GLU path cannot reach its `const float *` quantizers with BF16 (the
  quantizers themselves keep `const float *` parameters, so the type system refuses it as well);
* the delivery's two MMVF **fusion** predicates and the MMVQ **fusion** predicate refuse a BF16 src1 outright: the
  fused arms (the gate/beta shared-expert epilogue, the scale-mul-add, the GLU/MUL epilogues, the verify band's
  pre-filled Q8_1) read src1 as scalars, so BF16 takes the **plain** kernel upstream's commit taught to read it.
  The `_vb` launch (short-row decode) is likewise F32-src1 only and simply declines for BF16 — a lost
  optimisation, never a wrong number;
* upstream's BF16 path itself landed whole, including the `T_y` template parameter (appended after the delivery's
  `gate_beta`/`sig_mul_add` so its instantiations keep their positions) and the `mmvf_src1_ok()` rule shared by
  the `mul_mat_id` dispatch and the CUDA-graph no-sync predicate.

**Measured:** `MUL_MAT -p type_b=bf16` 35/35, `MUL_MAT_ID -p type_b=bf16` 10/10, `MUL_MAT_FUSION -p
type_b=bf16` OK (ROCm0); `gate-prefill-logits.sh` mean KLD 0.000000 / same-top-p 100.000 %; the H0 text arms
unchanged; `check-shlib-symbols.sh` 29/29; `preserve.py` PASS.  **Owed, not assumed:** options 2/3 (teach the
fused arms BF16 arithmetic, or take upstream's generic quantizer) remain unmeasured, and the *declined* fusion
shapes are recorded here so a future win on them is a change with a number, not a cleanup.  Nothing in this
delivery produces a BF16 activation on its validated models, so the hop's shapes are upstream's new op cases.

---

## D106 — upstream's fp8/nvfp4 quant-scale representation (the widest commit)  ·  **DECIDED 2026-11-30 (the maintainer: correctness first, then performance; the delivery's mechanism where it exists, else upstream's), LANDED as `e1e307c98`**

**Claim.**  `a38695013` (*quant scales for fp8 and nvfp4*, ord 221, **42 shared files**, +1091/−636) adds a
scale representation threaded through the type tables, the quantize path, every backend's dispatch and the
converters.  The delivery extends those same tables **per type**, for every quant it accelerates.

**Why it is not mechanical.**  It is 42 files of mostly-shallow edits — the risk is not one hard hunk, it is
losing a per-type row across the sweep (`preserve.py`'s FA-instance and `#define` sets, plus
`check-rung-file-sets.py`, are the instruments).

**Options.**  Union, per type: upstream's scale rows land in the delivery's tables for the types the delivery
does not specialise; the delivery's kernels keep their own path for the types it does.  No deletion is in
scope.

**What would settle it.**  `test-backend-ops -o MUL_MAT_ID` and the per-quant op matrix, plus the prefill-logit
gate (the quantize path is a prefill kernel).  **Where.**  The hop at ord 221.

**Probed and PORTED AS FAR AS SESSION 9 COULD VERIFY (2026-11-30) — `a38695013` is WIP on `rebase-261130/d106-port` (`8f71be01e`); `carry` stays at `41807503c`.**

The maintainer's ruling for this hop: **correctness first, then performance; where the delivery already provides the
functionality, use/adapt it, otherwise fall back to upstream.**  Read against the commit, that lands on the cheap
side: upstream does **not** add scale arithmetic to the matmul kernels.  It applies the scale as a **post-pass on the
output** (`mul_mat_scale_dense` / `mul_mat_scale_id`, `dst[i] *= scale[...]`), skips it when the epilogue folded it
(NVFP4 per-tensor / per-expert, `fusion.x_scale`), and adds an fp8 GEMM entry.  So the delivery's kernels need no new
arithmetic, and **every model this repo validates is unscaled** — "nothing moves" is structurally true and is proved
by the H0 arms + `preserve.py` + the KLD gate, not by an A/B nobody can run here.

**What the port actually collides with** (18 conflict regions in 10 files, all shallow; the risk sits in the 50+ files
that merge *clean*):

| seam | resolution taken |
|---|---|
| `fusion.cu`/`.cuh` added by upstream | `git rm` (T-45) |
| loader flag block — both sides took `1 << 6` | union: `TENSOR_SKIP_MANAGED` 1<<6, `TENSOR_NO_SCALE` 1<<7 |
| `select_weight_buft`/`weight_buft_supported` gain `scale_meta` | the delivery's host-expert tier block **verbatim** + the new argument; the tier decision stays the delivery's |
| the delivery's `W.scale` name scan vs upstream's `create_tensor` hook | upstream's — same map, plus input scales, view resolution, and the scale tensor gets a buft through `create_tensor` |
| the delivery's explicit scale plumbing (`build_lora_mm(w,x,w_s)`, `layer.*_s`, ~50 members) | upstream's `ggml_mul_mat_ext(w, x, w_scales.get(w), w_scales.get_input(w))`.  Delivery mechanisms kept: `build_hadamard_input`, `prec_policy`, the NVFP4 accumulator precision, the LoRA arm, the MoE-cache slots dispatch |
| `ggml_cuda_mul_mat` becomes `bool` ("scale folded?") | kept the delivery's `MMB_T` timing wrappers and dense-band ordering, added upstream's `scale_fold`/`fusion`/fp8 arm |
| the two `MUL_MAT + MUL(scale)` matchers (dispatcher *and* `graph_optimize`) | **deleted** — the scale is an operand now, so nothing builds that form.  Not a mechanism drop: the epilogue fold moved into `ggml_cuda_mul_mat`/mmq, where upstream put it |

**IT WAS FINISHED AND LANDED — the two items below took one further pass (they are the port's only real seams).**  `a38695013` changes what `src[2]` MEANS: on a dense `MUL_MAT` it is the
**weight scale**, on `MUL_MAT_ID` it is still `ids` (`ggml_get_src_scale()` is `src[2+i]` dense / `src[3+i]` id).  So
every fusion site that read `up->src[2]` as ids must be op-guarded — 5 are fixed (4 in `ggml-cuda-try-fuse.cu`, 1 in
`mmvq.cu`) and at least one remains (the abort).  Second, the fused gate/up and shared-expert paths must **apply** the
scale (`fusion_data.x_scale = ggml_get_src_scale(...)`, as upstream's own sites do) or **decline**; two blocks decline
today, the others do not.

**The resolution taken** (both items, `e1e307c98`): every `src[2]`-as-ids site is `op == GGML_OP_MUL_MAT_ID`-guarded
(5 in `ggml-cuda-try-fuse.cu`, 3 in `mmvq.cu`, 1 in `mmq.cu`), and a **scaled matmul is not fused at all** —
`ggml_cuda_mm_scaled()` (a one-line predicate in `common.cuh`) closes `ggml_cuda_should_fuse_mul_mat`,
`…_vec_q`, `…_vec_f` and `…_mat_q`, so the plain chain plus upstream's `ggml_cuda_op_mul_mat_scale` post-pass computes
it.  Threading the scale into the fused kernels is the fast path and stays open as `TODO` #405 — it cannot change a
single number on an unscaled model, which is every model this repo validates.

**Measured on the landed tree** (`build 12968`, `e1e307c98`, tree `9234af422`): whole set builds (0 errors);
`check-shlib-symbols.sh` **29/29** (it caught a stale `ggml_cuda_should_fuse_mul_mat_q` signature that the build could
not — issue #353's class); `test-backend-ops` **MUL_MAT 2876/2876, MUL_MAT_ID 1097/1097, MUL_MAT_FUSION 1614/1614**
(including the `with_lane_scale=1` rows, which aborted/FAILed before the guard), **GATED_DELTA_NET 112/112,
GATED_DELTA_NET_CACHE_FUSION 17/17**; H0 arms byte-identical **`627b2ebd7792` / `1c5d32ac537d`**;
`gate-prefill-logits.sh` **mean KLD -0.000000 / same-top-p 100.000 %** (35B-A3B, 3 devices, `-sm tensor`);
`preserve.py` **PASS** (0 lost, 0 renamed); `check-gpu-faults.sh` clean.

---

## D107 — upstream's HIP ddp sum-reduction vs the delivery's hybrid all-reduce  ·  **DECIDED 2026-11-30 (the maintainer): option 1 — it becomes ANOTHER all-reduce ALGORITHM the delivery can select, the delivery's default stays the default, and promotion is conditional on a measured win at BOTH 2 and 3 devices**

**Claim.**  `ec3dac264` (*HIP: implement a ddp path for sum reduction operator*, ord 242, 10 files) adds a
HIP reduction path.  The delivery's block `0002` **replaces** the all-reduce with its hybrid HIP
implementation (and a butterfly fallback with the wall-clock spin budget of `issue #139`), and it is
*reachable only under a multi-device `tensor` split* — the one configuration where a wrong union is silent at
1 GPU.

**Options.**  (1) Union: upstream's ddp sum path becomes another arm of the delivery's reduction, chosen by the
condition that already selects arms there; the delivery's all-reduce stays the default for its own shapes.
(2) Keep them disjoint on the operator/op-type (ddp sum vs all-reduce) — likely the honest answer, and it
needs a check that they do not both claim a graph.

**What would settle it.**  The `tensor`-split arm is mandatory (`--sm tensor --device 0,1,2`): a single device
has no comm layer, so a bare gate passes a broken arm.  Then `gate-prefill-logits.sh` and the 3-GPU text.
**Where.**  The hop at ord 242.

**THE DECISION (the maintainer, 2026-11-30).**  Option 1, in substance:

* upstream's ddp sum path **lands as one more all-reduce ALGORITHM** in the delivery's existing algorithm selection
  -- the same way the delivery's other all-reduce arms are chosen -- **not** as a replacement and **not** as a second
  reduction layer competing for the same graph (which is option 2's hazard, and it is what the assertion in option 2
  would have had to guard);
* the delivery's **current default algorithm stays the default**; upstream's arm is reachable, off by default;
* it is **promoted to the default only if it measures superior**, and the measurement is owed **per device count**:
  what wins on 2 GPUs need not win on 3, so **both are measured** (`HIP_VISIBLE_DEVICES=0,1` and `0,1,2`, `-sm tensor`;
  a single device has no comm layer and proves nothing).

**PREMISE CORRECTED (2026-11-30, session 10) — read this before acting on the ruling.**  The entry was written from
the commit *subject*, and it is wrong about the mechanism: `ec3dac264` is **not** an inter-GPU collective.  It is
`warp_reduce_sum` — the **warp-level** sum reduction — implemented for HIP with DPP/`ds_swizzle`, in
`ggml/src/ggml-cuda/common.cuh` (+65/-x) plus twelve call sites (`count-equal`, `cross-entropy-loss`, `fattn-vec`,
`gated_delta_net`, `lightning-indexer`, `mmvf`, `mmvq`, `norm`, `quantize`, `ssm-scan`, `wkv`,
`vendors/hip.h`).  No `allreduce*.cu` and no `ggml-cuda.cu` touch, so it is not the all-reduce that block `0002`
replaces (`TRAPS.md` T-39b: verify a decision's premise against the tree — this is that trap, met again).

**And the delivery already owns this function.**  `carry`'s `common.cuh` (a 1636-line delivery delta) ships an **HIP
DPP butterfly** `warp_reduce_sum<width>` behind `GGML_CUDA_DPP_XOR`, built on `ggml_cuda_xor_lane<N>`, already
templated on the width and used with `warp_reduce_sum<width>` at its own call sites; upstream's version is untemplated
pre-A242 and adds a width template, an `ds_swizzle` form for `width == 32`, a lane-0 fast path, a `float2` overload
and per-kernel call-site tweaks.  So the hop is the **T-1 archetype**, and the ruling maps onto it unchanged in
intent:

* upstream's reduction becomes **another selectable implementation** beside the delivery's DPP butterfly — a new
  arm/algorithm in the same sense the delivery's `GGML_CUDA_ALLREDUCE` arms (`auto`/`nccl`/`ce`/`q8ce`) are
  selectable — **not** a replacement of the delivery's path;
* the delivery's own DPP path **stays the default**;
* upstream's arm is reachable (off by default) and **promoted only on a measured win**, measured **per device count**
  (2 GPUs `HIP_VISIBLE_DEVICES=0,1` and 3 GPUs `0,1,2`, `-sm tensor`) — and, because a warp reduction is used by many
  kernels, the primary instrument is **op-level** (`test-backend-ops perf` on the ops whose call sites the commit
  touches: `NORM`, `MMVQ`/`MMVF`, `SSM_SCAN`, `GATED_DELTA_NET`, `COUNT_EQUAL`, `CROSS_ENTROPY_LOSS`, the FA vec
  path), not an end-to-end bench (`AGENTS.md` rule 13 — a reduction is a small fraction of a step);
* a different reduction **order** is not bit-identical, so the arm also owes the greedy-text arms and
  `gate-prefill-logits.sh`; a text or KLD move is the reason the default does not move with it.

**What the hop owes, therefore** (this is the checklist the next session runs at `A242` = `ec3dac264`):
1. the union itself: upstream's `warp_reduce_sum` path beside the delivery's `GGML_CUDA_DPP_XOR` butterfly (the
   delivery's templated form is the one that stays; upstream's `ds_swizzle`/lane-0/`float2` capabilities are added
   to it or reachable as the other arm), with ONE selection for every call site so no kernel can mix the two;
2. same-seed greedy text on **2 and 3 devices** `-sm tensor`, plus `gate-prefill-logits.sh` (an all-reduce arm is a
   prefill change) and `check-shlib-symbols.sh`;
3. a decode **and** prefill rate A/B per device count -- delivery default vs upstream's arm -- because "superior" is
   the promotion criterion and it has to be a number, not an opinion (`llama-bench tg`/`pp` with `-t 8`, never in
   parallel, `ROCBLAS_USE_HIPBLASLT=0` on a fresh-process comparison);
4. the default only changes if (3) says so, and the record says which device count was measured and which was not.

**OUTCOME AT `A242` (2026-11-30, session 11) -- carried as `2fc11715e`, checklist items 1-4 all discharged, and the default DID NOT move.**

1. **The union.** `warp_reduce_sum_impl<T, width, only_lane0_is_used>` is now the single body with exactly one
   implementation compiled per build, so no kernel can mix two orders: the delivery's DPP XOR butterfly (default,
   `GGML_CUDA_DPP_XOR`, offsets 16,8,4,2,1 -- still `__shfl_xor`'s own order and still bit-identical to it), upstream's
   ddp/ds_swizzle arm (`-DGGML_HIP_WARP_REDUCE_UPSTREAM`, offsets 1,2,4,8,16), and the plain `__shfl_xor` loop
   (non-HIP, and `-DGGML_HIP_NO_DPP_XOR`, which wins over the arm because that macro means exactly "restore
   `__shfl_xor`").  Upstream's capabilities are in all arms: the `only_lane0_is_used` parameter (honoured at width 64 by
   upstream's arm; a no-op in the other two, which already leave every lane with the correct result -- a superset of
   lane 0), width-64 support, the `float2` form through the same body, the twelve lane-0 call sites and
   `vendors/hip.h`'s DPP/swizzle primitives.  **The arm is a build-time gate, not an env var**: a device-side runtime
   gate for these reductions was tried before and reproducibly wedged the FA prefill at ~4096 tokens with MTP
   (`ENVIRONMENT.md` §14), and that is the same class of gate this is.
2. **Text and KLD.** The arm reproduces `1c5d32ac537d` (4B Q8_0, 1 GPU `-sm layer` and 3 GPU `-sm tensor`),
   `627b2ebd7792` (35B-A3B, 2 GPU `-sm layer` and 3 GPU `-sm tensor`) and `9d322259ff60` (27B UD-Q4_K_XL, 2 GPU) **byte
   for byte**, at both device counts -- greedy text is blind to a reduction-order change.  The instrument that is not
   blind is the KLD point: **0.000643 / same-top-p 98.980 %** for the arm against a base recorded on the delivery's
   order (which reads **-0.000000 / 100.000 %** on the default), i.e. inside the limits: a rounding-level difference,
   and the arm's non-vacuity proof in one run.  `check-shlib-symbols.sh` 29/29.
3. **The rate A/B, per device count** (27B UD-Q4_K_XL, `-sm tensor`, `-t 8`, `ROCBLAS_USE_HIPBLASLT=0` both arms, never
   in parallel, `r 3`):

   | device count | pp512 default -> arm | tg128 default -> arm |
   |---|---|---|
   | **2** (`0,1`) | 1892.48 -> 1891.92 t/s (**-0.03 %**) | 48.67 -> **48.25** t/s (**-0.86 %**) |
   | **3** (`0,1,2`) | 2085.45 -> 2090.46 t/s (**+0.24 %**) | 59.56 -> 59.61 t/s (**+0.08 %**) |

   Op level (`test-backend-ops perf`, post/pre = arm/default, median over the cases), on the ops the commit's call sites
   touch -- **2 GPUs**: the seven reduction-heavy ops (`COUNT_EQUAL`, `CROSS_ENTROPY_LOSS`, `GATED_DELTA_NET`, `NORM`,
   `RMS_NORM`, `RMS_NORM_BACK`, `SSM_SCAN`) **0.9985 / 0.9987** per device, `MUL_MAT` q4_K **0.9982**, `MUL_MAT_ID` q4_K
   **0.9881**, `FLASH_ATTN_EXT` `nb=1` (the vec path) **1.0001**; **3 GPUs**: the same seven-op set **1.0021 / 1.0000**
   per device.  So: **no measured win at either device count, and a 0.86 % decode regression at 2 GPUs.**
4. **Therefore the default does not move.** Upstream's arm stays reachable and off; the delivery's DPP butterfly is
   untouched, so every shipped configuration is byte-identical to before this hop (`carry`'s tree differs from
   `A241`'s only in the new arm's code).

**Measured, not measured.**  Measured: op level at **2 and 3** GPUs (both delivered), end to end at **2 and 3** devices,
KLD at 3 devices `-sm tensor`, text at 1/2/3 devices.  **Not measured:** gfx1151 (`halo`) -- the arm's only
architecture-specific behaviour is the width-64 path, which this box cannot reach, and the delivery's arm is unchanged
so the hop cannot move it; and a wave64 (CDNA) arm, where upstream's `only_lane0_is_used` first has an effect (see
`TRAPS.md` T-49).  Neither is owed for the *default*, which is unchanged; both would be owed if the arm were ever promoted.

---

## D108 — `0300` (`-sm relaxed-tensor`, TEMPORARY) meets upstream's split changes  ·  **DECIDED 2026-11-30 (the maintainer): it is NOT retired — option 1, keep the relaxation and refresh it against upstream's rule; it stays the TEMPORARY block**

**Claim.**  `0300` is a **temporary** block (not counted in `v<N>`) that relaxes upstream's split validation.
Its entire value is a local relaxation of an upstream rule; upstream's `-sm` axis moved in this delta.

**Why this one is different.**  Retiring `0300`, folding it into an official block, or renumbering it are all
**block-structure decisions** (`AGENTS.md` rule 14: *ALWAYS ask before creating a new delivery patch block*;
the same applies to removing one).  A hop may not decide it.

**Options.**  (1) Refresh the relaxation against upstream's new rule (keep it temporary).  (2) Retire it
because upstream's rule now does what the relaxation wanted — requires proof, not assertion.  (3) Promote it
to an official block — needs its own gates and the maintainer's word.

**What would settle it.**  Read upstream's current split validation and state which condition the relaxation
still relaxes; then the maintainer picks.  **Where.**  The last hop (`0300` is applied last).

### D108 — evidence found in the climb (2026-11-30, session 5, at `A182`; superseded by the decision below)

The climb reached `A182` = `28148b5f0` (*llama : refuse SPLIT_MODE_TENSOR for Hadamard-folded models*,
#33080), which is **the first hop in the delta that adds a split-validation rule**, so the ladder stopped
there (`A160`-`A181` are carried; the merge of `A182` was probed and aborted, nothing is half-applied).

**What the hop does.**  In `llama_model_base::load_hparams_hadamard` it throws when a `prism.hadamard`
model is loaded with `-sm tensor`: the rotation blocks of `ffn_down`/`attn_output`/`ssm_out` would straddle
the device slices, and the `ssm_out` permutation from tiled to grouped GDN head order lands the split on
`n_rep` (3 for 2 devices).  It merges **cleanly** with the delivery's tree.

**Why it is not a hop resolution.**  Its predicate is `split_mode() == LLAMA_SPLIT_MODE_TENSOR` -- a strict
equality.  The delivery's `0300` adds a fourth mode, `LLAMA_SPLIT_MODE_RELAXED_TENSOR`, and
`src/llama-impl.h` carries the rule that every "is this the tensor path?" check must use
`llm_split_mode_is_tensor_like()` instead, because TENSOR and RELAXED_TENSOR place the weights **identically**
(one Meta device over the sub-devices).  So as written, upstream's refusal would be **incomplete** under the
delivery: `-sm relaxed-tensor` on a `prism.hadamard` model would pass the gate and hit the same
`GGML_ASSERT(split_state.ne[j] % div == 0)` abort in the meta backend that the commit exists to prevent.

**The two candidate resolutions, both mechanical, and why neither is taken here:**
1. land the refusal with the delivery's predicate (`llm_split_mode_is_tensor_like(split_mode())`) -- this is
   the delivery's own documented rule, and it changes no block;
2. land it verbatim and let `-sm relaxed-tensor` keep the abort -- wrong by (1)'s rule.

Either way the hop **edits a split-validation site**, which is exactly what this entry reserves for the
maintainer, and the answer to "which condition does `0300` still relax" now has a second half: upstream's
delta adds model-family refusals of its own (`llm_arch_supports_sm_tensor`'s rows for the new archs, RAON1
included, and this `prism.hadamard` gate).  So the question for the maintainer is the entry's own plus one:
does `0300` stay a *relaxation* of the arch rule (options 1-3 as written), and does every upstream refusal
added in this delta get the `llm_split_mode_is_tensor_like()` predicate as it lands?

**The maintainer's answer (2026-11-30): land `A182` now**, with the delivery's predicate, and revisit the gate
when the new split-mode's own block decision is taken — at that point it is either removed or kept, according to
that choice.  So `A182` is carried as `71c3ab1ec`.  **The entry's own question** (the disposition of `0300`:
refresh the relaxation, retire it with proof, or promote it) **was answered on 2026-11-30 as *refresh*** -- see
"THE DECISION" below -- so the block stays TEMPORARY and is not retired; that it is a block decision is why the
landing at `A182` did not settle it.  The precedent it sets for the rest of the climb: an upstream refusal of a
*tensor-placement* kind takes `llm_split_mode_is_tensor_like()`; one that is genuinely about the plain-tensor
rule `0300` exists to relax keeps upstream's shape until the block decision says otherwise.

---

## D109 — upstream's GCN sparse FA kernel on the delivery's dispatch  ·  **DECIDED 2026-12-01 (the maintainer): carry it as a PORT, with the arm made INERT on RDNA**

**Claim.**  `bb5aacd61` (*ggml-cuda: Add GCN HIP sparse fattn*, ord 255, 3 files) adds an FA kernel variant.
It lands on the dispatch the delivery owns and has re-shaped twice (`D101`, `D104`).

**Options.**  Union: the sparse kernel becomes another dispatch target behind the delivery's chooser, subject
to the delivery's band/`ncols` rules.  **What would settle it.**  `test-backend-ops -o FLASH_ATTN_EXT` (the
sparse op form) and the census showing the chooser can reach it.  **Where.**  The hop at ord 255.

**THE DECISION (the maintainer, 2026-12-01, at ord 255).**  Carry it, as a **port** -- and make the arm
**inert on RDNA**.  The reasoning is the scope policy's own shape: the arm is a **GCN** capability (upstream's host
predicate already requires `GGML_CUDA_CC_IS_GCN(cc)` and its kernel body is `#ifndef GCN -> NO_DEVICE_CODE`), this repo
validates RDNA only, and the risk is not that the arm is wrong but that an unselected-but-instantiated arm gets reached
later by a predicate edit nobody measures.  So the port had to make unreachability *structural*, not a runtime opinion.

**Outcome at `A255` (2026-12-01, session 11) -- carried as `215ad121c`, tree `14c6072b2`.**  The delivery already owned
the sparse machinery on the shared side (`fattn-common.cuh`'s `use_sparse`/`KV_indirection` tile loader, and the mma-f16
sparse path), so the port threads upstream's `use_sparse` through the **delivery's** tile stack (`flash_attn_tile`,
`_iter`, `_iter_KQ`, the kernel's `rows`/`list`/`k_VKQ_max` and the oob-check branch) rather than merging upstream's
version of that code.  Two deviations from upstream's literal hunks are recorded in `LEDGER.md`: the K tile's
`KV_indirection` is `use_kv_rows || use_sparse` (the delivery drives that slot from the row list, not from
`indexed_bias`), and a sparse load **diverts to the indirection-capable staged loader** (the delivery's native V4 arm has
no indirect form) with `need_f16_K/V` / `kv_native_cap = FATTN_KV_NATIVE_NONE` forced to match.

**Inert on RDNA, by three independent gates** -- the compile-time one first: the dispatch and the
`may_use_sparse`/`shall_use_sparse` pair are compiled only under `defined(GGML_USE_HIP) && defined(GCN)`, so an RDNA
build never instantiates `flash_attn_tile<..., use_sparse = true>`; upstream's `#ifndef GCN` `NO_DEVICE_CODE` guard stays
as the loud failure if that gate is ever widened; and the runtime `GGML_CUDA_CC_IS_GCN(cc)` test stays for a multi-arch
binary.  **Proved at the symbol level:** `nm -D` on the gfx1201 `libggml-hip.so` carries
`ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse` (the pre-existing mma path) and **not**
`ggml_cuda_flash_attn_ext_tile_shall_use_sparse` -- the tile arm's only entry point is gone.  `TRAPS.md` T-50 is the
general rule.

**Owed, not assumed (`TODO` #409).**  The arm itself is unvalidated here (no GCN box), and its selection is
**width-dependent** in one case (`DQK == 256 && gqa_ratio == 2` returns true for `Q->ne[1] == 1` or
`n_kv_max <= 2*DKQ`), which is `GREEDY-PURITY.md` invariant 1's shape.  That is a purity question **only on a GCN box**,
and the instrument that would settle it (`test-logits-width-probe`) cannot reach the arm on RDNA because the arm does not
exist there -- so it is recorded as owed rather than "fixed" blind.

---

## D111 — upstream's in-place recurrent-state read changes the greedy text of a delivery-validated GDN model  ·  **DECIDED 2026-11-30 (the maintainer: option (b), "fix it properly"), LANDED as `c62cbb381`**

**Where.**  `A219` = `7b74cb92d` (*graph : read recurrent states in place instead of copying*, #28841/#30139).  The
merge itself resolves in one place (`llm_graph_context::build_rs`'s call gains upstream's `in_place, from_cache`; the
delivery's `s_copy_extra` rollback-planes block stays verbatim) and the tree builds green.

**The measurement.**  The 35B-A3B (Qwen3.6, GDN hybrid + MoE) H0 arm at `-ncmoe 24 -sm layer`, 2 GPUs,
`--seed 42 --temp 0 -n 20`, reads **`627b2ebd7792`** (89 chars, coherent) at `A218` and **`4299d0132d2d`** (67 chars,
**degenerate**: "Here" repeated) at `A219`.  The 4B dense arm (`1c5d32ac537d`, no recurrent layers) is unchanged.
So this is a content regression on a delivery-validated shape, not a near-tie.

**What was excluded.**  The delivery's `gated_delta_net -> cpy` cache fusion (block 03's masked-boundary store) is
**not** the mechanism: `GGML_CUDA_DISABLE_GDN_CPY=1` reads the same `4299d0132d2d`.  The delivery's own gate,
`llama_memory_recurrent_context::get_rs_in_place()`, already refuses the in-place read whenever the snapshot engine is
armed, `rs_z` is set, extra states exist, or a cell is not in its own slot -- so the corrupt shape is the *plain*
path: `get_rs_snapshots()` false, every `cells[head+i].src0 == head+i`.

**The remaining suspects** (in the order they would be probed): (1) the delivery's **chunked-GDN** prefill kernel
(`GGML_CUDA_GDN_CHUNKED_*`, block 03) reading the state tensor *while* the same launch's epilogue/next chunk writes
it -- upstream's commit carries an equivalent fix for RWKV6/7 ("read its old state before overwriting") and the
delivery's chunked GDN has no such guard; (2) `build_rs`'s zero-length `s_copy_rows` view under `rs_in_place`
interacting with a delivery consumer that assumes a non-empty `s_copy`; (3) the `s_*` row mapping for the *hybrid*
memory type when the graph reads the cache directly.

**The decision the maintainer owns.**  Either
(a) **guard**: extend `get_rs_in_place()` to refuse in-place wherever the delivery's own recurrent path is the live
one (the chunked-GDN archs), keeping upstream's read for the models it is proven on -- a delivery-predicate change,
cheap, and the shape the campaign has used for every other delivery-vs-upstream mechanism (D101/D102/D104);
(b) **fix**: give the chunked-GDN kernel the RWKV-style read-then-write guard so the in-place read is correct
everywhere -- a kernel change that owes an op-level A/B (`test-backend-ops -o GATED_DELTA_NET`, the KLD gate) under
`AGENTS.md` rule 13; or
(c) **defer** `A219` entirely (leave it uncarried, record it as parked).

**Measured in the session that took option (b)'s brief (2026-11-30, after the decision) -- every candidate mechanism below is EXCLUDED:**

* `GGML_CUDA_GDN_CHUNKED=0`, `GGML_CUDA_GDN_CHUNKED_BF16=0` and `LLAMA_RS_REPLAY=1` all still read `4299d0132d2d`.  **So the
  chunked-GDN kernel is not the mechanism**, and an RWKV-style read-then-write guard in it (option (b) as first
  characterised) would fix nothing.  The GDN `-> cpy` cache fusion was already excluded
  (`GGML_CUDA_DISABLE_GDN_CPY=1`, same text).
* Forcing `in_place = false` in `build_rs` does **not** restore the reference either: it ABORTS.  That is a path that
  never existed before `A219` -- `from_cache` (the plain, no-snapshot context) plus `!in_place` now inserts a *move*
  cpy and hands the readers a cache view, whereas the pre-`A219` reader was always the gathered rows.
* Restoring the pre-`A219` reader (the gathered view, no move cpy) under `!in_place` **still** reads
  `4299d0132d2d`.  The reader choice is therefore not the mechanism.
* Default-initialising `rs_in_place`/`s_copy_rows` and adding a null-safe `state_copy` fallback also reads
  `4299d0132d2d`, i.e. the fields are genuinely set on this model's path and it is **not** an uninitialised-field
  (r385 item 3) defect.

**What that leaves.**  The remaining `A219` delta for a hybrid GDN model is its **graph-reuse integration** -- the five
`can_reuse` conditions that now compare `inp->rs_in_place` against a *live* `get_rs_in_place()` -- plus the
`build_rs_inp_impl`/`build_rs` restructure as it meets the delivery's hybrid input builder and snapshot engine.  So
option (b) is still the right *direction* (make the in-place read usable), but it is a **focused port of `A219`'s
integration against `llama_memory_hybrid` + the delivery's state consumers**, not a kernel guard: budget a session
that reads `build_rs_inp_impl`, the five `can_reuse` bodies, `llm_build_delta_net_base::build_recurrent_attn` and the
delivery's `s_copy`/`s_copy_extra`/`get_s_l` consumers together, with `LLAMA_RS_IN_PLACE` scoped to the shapes it can
prove.  Nothing in this session changed the parked state below.

**LANDED (session 8, 2026-11-30) — the mechanism is the GDN conv fold's own eligibility, and the fix is two predicates.**

Option (b) was taken as a *port of the hop's integration* (not a kernel guard, per the evidence block above).  The isolation was
instrument-first and is recorded step by step in `LEDGER.md`'s `A219` session-8 follow-up; the four facts that decide it:

1. The delta is the **reader**, and this session's earlier "restoring the pre-hop reader still moves the text" was a **false
   negative**: that restore left `state_copy = inp->s_copy_rows`, which is zero-length while `rs_in_place` is true, so it read a
   0-row gather.  With the full gather restored the arm reproduces `627b2ebd7792`.
2. It is the **conv state** (`cache_r_l*` in place → degenerate; `cache_s_l*` in place → clean), i.e. `build_conv_state`, not
   `build_recurrent_attn`.  The GDN op's own state read already orders its store after the read, which is upstream's rule.
3. It is the **delivery's GDN conv fold** (`gdn-conv.cu`): `GGML_CUDA_DISABLE_CONV_FUSION=1` and
   `GGML_CUDA_FUSE_GDN_CONV_VERIFY=0` restore the reference text; the prescan, the conv-in epilogue and the cpy-batch fusions
   do not (`GGML_CUDA_DISABLE_SSM_PRESCAN=1` / `_SSM_CONV_IN=1` / `GGML_CUDA_FUSE_CPY_BATCH=0` all still read the wrong text).
4. The fold was already **half-declining**: `GGML_CUDA_CONV_DEBUG=1` reads `snap=0` in place and `snap=1` before the hop, with
   the same number of fusions, because `gdn_conv_snap_safe` refuses a snapshot destination that overlaps the state — and in
   place the destination *is* the state row.  So the CONCAT was folded (the state columns never materialize) while the snapshot
   CPY stayed in the graph, and that CPY writes the row the conv reads, **between** the read and the conv.

**The fix** (in the fold's predicates; no kernel change, so no op-level A/B is owed — the fold is the arm the delivery already
measured as bit-identical to the chain): `gdn_conv_snap_safe` accepts the destination that IS the state row (same `data`, same
`ggml_nbytes`, both contiguous — the kernel reads each channel's three taps into `sr[3]` before writing the write-back, which its
own comment states) and still refuses every other overlap; and `gdn_conv_check` declines the whole match when the fold is not
taken and a destination is the state row, so `GGML_CUDA_DISABLE_GDN_CONV_SNAP=1` and any refused shape fall back to the chain,
which materializes the CONCAT before the store (upstream's `build_rs` contract).  Measured after: H0 `627b2ebd7792` /
`1c5d32ac537d` on both splits, all four fold arms `627b2ebd7792`, `GATED_DELTA_NET` 112/112 and `_CACHE_FUSION` 17/17,
prefill-logit KLD -0.000000 / same-top-p 100.000 %, `check-shlib-symbols.sh` 29/29, `preserve.py` PASS.

**Recorded for the next campaign:** the general rule this earns is in `INVARIANTS.md` (`r385`, hop 3) — a *fold that removes a
materialization* can turn an upstream read-into-the-cache into a read-after-write, and the fold's eligibility, not the kernel,
is where that has to be decided.

**State while this was open.**  The ladder is stopped at `A219`: `rebase-261130/carry` is **`668a8aee6`** -- the
`A218` merge (`0ff50c854`, green, both H0 arms reproduce) plus one delivery-file commit, the `A217` hardening
(`668a8aee6`, a cross-check assert with no behaviour change) -- and the A219 attempt is preserved for the decision on
**`rebase-261130/a219-try`** = `8ec4700e2`.  Nothing is half-merged.

## D112 — upstream's WMMA few-row MMQ is a win on RDNA3_5 and WRONG on RDNA4, and the op matrix cannot see it  ·  **DECIDED 2026-11-30 (the maintainer): option 1, restrict the arm to RDNA3_5; the RDNA4 layout follow-up is `TODO` #406**

**Where.**  `A239` = `8d19519d4` (*HIP: few-row MMQ with WMMA for RDNA3.5*, #32224), carried as `c8d13d576` and then
**un-carried**: `carry` was rewound to `d1d25ba48` (`A238`) and the attempt is preserved on
**`rebase-261130/a239-try`** = `c8d13d576`.  Nothing is half-merged.

**What the hop does.**  It moves a guard, so it is not the small K-quant addition it looks like: before it the whole
few-row MMQ path was compiled out on HIP (`#else // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)` ->
`ggml_cuda_should_use_mmq_few()` returns false, `ggml_cuda_mul_mat_q_few()` aborts).  A239 narrows that guard to
MUSA, so on RDNA the path becomes **live** -- through the new 16x16x16 int8 WMMA kernel for Q4_K/Q5_K/Q6_K/IQ4_NL,
3..16 src1 columns, no ids (`mmq_few_wmma_ncols_range`: min 3/3/5/6 per type).

**Measured on the arch it was tuned for (`halo`, Ryzen AI MAX+ 395, gfx1151, ROCm 10.2.0-gfx1151), pre `d1d25ba48`
vs post `c8d13d576`, both built at one path:**

| arm | reading |
|---|---|
| build | green (13m40s cold, then incremental) |
| `MUL_MAT` | **2876/2876** |
| non-vacuity (temporary probe in `ggml_cuda_mul_mat_q_few_wmma`, removed) | q4_K **24** launches 144/144 pass, q5_K **12** 92/92, q6_K **10** 71/71, iq4_nl **11** 78/78, at `ne11` 3..16 exactly |
| `test-backend-ops perf -o MUL_MAT -p type_a=q4_K`, post/pre | n=1,2 unchanged; **n=4 0.72-0.83, n=5 0.60-0.67, n=6 0.52-0.57, n=7 0.47-0.52, n=8 0.42-0.46** (best **2.4x**, 231.7 -> 97.1 us at n=8); n>=17 and prefill 0.98-1.07 (noise) |
| `q6_K` perf | neutral (band 0.943-1.003) |
| greedy text, `Qwen3.5-9B-Q6_K` | **`aa6691ba9089`** pre **and** post (a plain decode is n=1, below the window) |

**And on the delivery's PRIMARY arch (`gfx1201`, 3x R9700, the 27B UD-Q4_K_XL delivery-validated model,
`-sm layer`, 2 devices, `ROCBLAS_USE_HIPBLASLT=0`, seed 42, temp 0):**

| arm | reading |
|---|---|
| pre `d1d25ba48` | **`9d322259ff60`**, 91 chars, coherent -- the reference recorded at `A135` |
| post `c8d13d576` | **`cadd3ed4f61d`**, 21 chars, **DEGENERATE** (`[Start thinking]` then Cyrillic garbage) |
| the same model with a ~27-token prompt (n > 16, outside the few-row window) | **also degenerate** (`f6176ba8a8e2`, 22 chars) -- so it is not confined to the window: a wrong few-row launch corrupts the run, not just the token it served |
| **isolation arm:** `mmq_few_use_wmma()` forced to `return false` (1-bit, rebuilt) | **`9d322259ff60`** restored exactly -- the new kernel IS the mechanism |
| `MUL_MAT -p type_a=q4_K` and the **full** `MUL_MAT` matrix | **144/144 and 2876/2876, 0 FAIL** -- the op oracle is BLIND to this |
| H0 4B Q8_0 (not in the typed set) | **`1c5d32ac537d`** unchanged |

**Why it is a decision and not a resolution.**  Three ways out, and they ship different behaviour:
1. **restrict the WMMA arm to RDNA3_5** (`mmq_few_use_wmma`: `GGML_CUDA_CC_IS_RDNA3_5(cc)`), RDNA4 keeping the
   pre-hop kernel -- i.e. exactly what the delivery ships today -- and open a `TODO` row for the RDNA4 layout;
2. **drop `A239`** -- loses the 2.4x on gfx1151 for three quants;
3. **fix the RDNA4 layout** -- upstream's kernel is the code under test (the RDNA4 tile is
   `DATA_LAYOUT_I_MAJOR` with `nv() == 2` and a different C-column mapping, against RDNA3's MIRRORED tile), so this
   is an upstream investigation, not a re-base resolution, and it owes its own op shapes.

Option 1 is the one the direction rule points at (the delivery's mechanism is the pre-hop kernel on RDNA4, and
upstream's *capability* is kept for the arch it is proven on), but it is a shipping-behaviour choice and the
maintainer owns it.

**The gate finding, which outlives the choice.**  `test-backend-ops` `MUL_MAT` -- 2876 cases, the delivery's own
recorded op oracle for this area -- reads **all green** with the defect live, on both arches.  The only instrument
that saw it was the model text arm on a K-quant model.  So this hop needs (a) a text arm on a K-quant model in its
gate set, and (b) `TODO` coverage rows for the RDNA4 few-row window, whatever is decided.

**THE DECISION (the maintainer, 2026-11-30): option 1 is the safest, and the RDNA4 layout follow-up is filed as
`TODO` #406.**  So the hop is CARRIED with the arm kept for the architecture it was tuned and validated on, and the
delivery's pre-hop behaviour preserved on the others.

**LANDED (2026-11-30, session 10).**  `carry` = **`b64d45120`**: the `A239` merge (`c8d13d576`) + two delivery fixups:

1. **`1910c84b8`** -- `mmq_few_use_wmma()` is **RDNA3_5 only** (`GGML_CUDA_CC_IS_RDNA3_5`); RDNA3_0 and RDNA4 fall
   through to `ggml_cuda_mmq_few_min_ncols()`'s NVIDIA-only branch, which returns 0, so they keep the pre-#32224
   selection exactly.  `GGML_CUDA_MMQ_FEW_WMMA` overrides the policy in both directions for the #406 investigation
   (a diagnostic -- `DIAGNOSTIC.md` §34 and its §34.1 (this variable now has ONE policy section; do not add a second), with the `ENVIRONMENT.md` §37 pointer).
   **Measured:** gfx1201 short prompt **`9d322259ff60`** (the `A135` reference, i.e. byte-identical to the pre-hop
   build), the long prompt **`7868344f4cec`** -- measured on the pre-hop build in the same session and *identical*,
   not merely coherent; gfx1151 keeps the win (n=4..8 at k=14336 read 103.5-106.7 us, the same as the unrestricted
   build, against the pre-hop 130-234 us).
2. **`b64d45120`** -- **a second, independent defect in the merge, found by `scripts/check-shlib-symbols.sh`:** git had
   kept upstream's `static` `quantize_mmq_few_id_q8_1_cuda<src_t>` template and dropped the public wrapper that
   selects `src_t`, so `mmq-few.cu`'s call had no definition and `libggml-hip.so.1.1.1` carried an undefined symbol
   -- **18 of 29 libraries failed**, and the build, every arm and the whole op matrix were green (lld permits it in a
   .so; only a consumer's `ld.bfd` link would break -- issue #353's class, `TRAPS.md` T-2/T-47's postscript).  The
   wrapper is restored verbatim in substance; **29/29 now**, and 16/16 on `halo`'s own tree.  A T-2 sweep of
   `quantize.cu` (every upstream function name present in the merged file) found nothing else missing.

**Final gate on the landed tree (`b64d45120`, `build 13006`, gfx1201):** H0 **`1c5d32ac537d`** / **`627b2ebd7792`**;
27B UD-Q4_K_XL `9d322259ff60`; `MUL_MAT` **2876/2876**, `MUL_MAT_ID` **1097/1097**; `check-shlib-symbols.sh`
**29/29**; GPU faults clean.  On gfx1151: the kernel still fires (103-107 us at 4..8 columns), text
`aa6691ba9089` unchanged, 16/16 libs resolve.

**The band invariant, checked before close (`test-logits-width-probe`, gfx1151, 27B Q6_K, `P=4096`, `ubatch=512`,
`GGML_CUDA_MMB=0`):** `width_purity=FAIL` **with the arm on** (worst `maxdiff_vs_W8` 0.190838) **and with it off**
(0.206625) -- so on this tree the arm is neither the cause nor a worsening of the band impurity; the residual is the
pre-existing, unattributed item `DIAGNOSTIC.md` §34 records for the re-based tree (`CAMPAIGNS.md`'s
`upstream-rebase-261129` row: "still owed ... 0.176501 with the arm off").  That is why the landed predicate stands:
the measurement that would forbid the arm inside the band (a *pure* band that the arm then splits) cannot be taken
until the impurity itself is closed -- and when it is, this probe is the gate that decides whether the arm may stay
on.  Recorded in `DIAGNOSTIC.md` §34.1 so it is not re-derived.

**Carried forward:** `TODO` #406 owns the RDNA4 layout (first suspect: the quantizer writes
`MMQ_FEW_WMMA_Q8_1_INT4` for both arches while the RDNA4 tile is `I_MAJOR`/`nv()==2`), an op oracle that covers the
model's shapes, and RDNA3_0 measured at all; `GGML_CUDA_MMQ_FEW_WMMA=1` is its instrument.  `rebase-261130/a239-try`
(`c8d13d576`) stays as the pre-fixup attempt.

## D110 — the hop's delivery identity: a re-base hop rewrites `release.json`, so what is it called?  ·  **DECIDED 2026-11-30 (the maintainer): the revision ADVANCES PER HOP**

**Claim.**  Phase B re-cuts `patches/` and Phase C runs `make-release.sh`, which rewrites `base`, `base_tree`,
`tip`, `tree`, every artifact hash **and** `.release` (`v<blocks>-<base>-r<N>`).  A hop is **not** a release:
nothing is tagged, nothing is pushed, no image is published.  But `.release` cannot be left stale either — its
`<base>` component is the tag component CI and `fork-refresh.sh` derive from, and the fork point *did* move
(`919794500` → `239242322`), so inheriting the old string would name a base the set no longer applies to.

**What was done.**  `v18-239242322-r384` — the base component updated to the new fork point and the revision
counter advanced by one (`AGENTS.md`: previous release revision + 1, read from `git tag --list 'v*-r*'`).
`validate-set.sh` does not check the name; the tree/tip/base fields are what it (and CI) verify.

**The answer (the maintainer, 2026-11-30): advancing the release version for tracking purposes is fine.**
So **every hop advances the revision** — hop 1 is `r384`, hop 2 will be `r385` — because
`release.json` is rewritten at each hop and its base component has moved.  This is bookkeeping, not a release:
`.release` is still not tagged until `H2`.  A hop that does **not** re-cut (an `A`-only session, or one that
stops before `B`/`C`) leaves `release.json` untouched and takes no revision.

---

## Findings from B1/C1 (2026-11-30, hop 1, session 3) — for the record, no decision needed

1. **The r383 chain splits multi-line constructs across blocks, and those early commits do not compile.**  Block
   `0001` writes the tail of a declaration/statement (`kq_derived_mask_value(`, `(cell_pos ? … : 0.0f);`) and
   block `0003` writes its first line.  r332's "no per-block build contract" tolerates it (the artifact is the
   applied *set*), but a re-cut cannot preserve the split where upstream's new text sits **inside** the
   construct — upstream's bias block lands between exactly those two lines.  The rule the hop used: **the
   complete construct belongs to the earliest block that touches it**, and the later block's re-expression is a
   no-op resolved to `T`.  Consequence: block `0001` grows a few lines and `0003`/`0007` shrink a few; the tree
   is unchanged (`INVARIANTS.md` `r384-wip`).  Anyone re-cutting again should expect it and *not* try to restore
   the split.
2. **Three pieces of `carry` content have no home in any r383 patch** — they arrived as merge resolutions —
   and each had to be re-homed by hand: D101's slot policy (`0000`), upstream's `MMVQ_PARAMETERS_RDNA1` row
   (`0003`, upstream `e3c3f666a`), and the D101 named-slot readers (`0004`).  A re-cut that only applies the
   patches **loses all three** and still prints a matching tree only if they are added back; the tree oracle is
   what catches it.  This is the general shape of a carry-resolved hop: *the merge is not the artifact, the
   re-homed block is.*
3. **The optional artifacts `0100`/`0101` must be re-cut at every hop**, not at `H2` only — **confirmed as
   policy by the maintainer, 2026-11-30** — because `validate-set.sh` applies each of them **strictly** on the
   default tree (check 8).  Both re-applied with `git am -3` on the new
   tree without a conflict this hop (8 and 12 files), and `make-patches.sh --optional` requires each artifact's
   commit to be a **child of the default tip**, so the "alone" trees need their own branch off the tip — the
   cumulative tree is a third commit on top of `0100`.  Recorded here because `make-patches.sh`'s usage line
   does not say it.
4. **`src/llama-quant.cpp`'s block-`0012` delta genuinely shrank 6 → 2 lines** and is a *retirement, not a loss*:
   the delivery's `name` → `name_l` rename in `layer_info` existed to stop the parameter shadowing the enclosing
   `name`; upstream now uses `const char * tname` for the same reason (A072's PORT row), so the workaround is
   redundant.  Recorded as a `FILE-SET-RETIREMENTS.tsv` row; nothing else in the file changed.
5. **`.tip` must be `apply-all.sh`'s product, never the working chain's tip** — `AGENTS.md`'s trap (a), met here
   for real.  The recut chain (`ef88d187c`) is built by `git checkout -B` + `git am -3` + `git rebase -i`, so its
   commits carry *this session's* committer dates; `apply-all.sh` pins the committer identity **and** stamps each
   committer date from the patch's own author date, so on a clean checkout at `.base` it produces a different id
   with the same tree — **`8cf9a98df`**, reproduced twice in throw-away clones.  `release.json.tip` records
   `8cf9a98df`; `scripts/fork-refresh.sh` is what rechecks it.  (The tree, `ebe249334`, is the value that is
   comparable, and it matched all three ways.)

---

## Register index

| id | ord | upstream | status | hop touched |
|---|---|---|---|---|
| D100 | — | direction of the union | **DECIDED 2026-11-30** | all |
| D101 | 073 / 204 / 262 | FA bias (compact, indexed, API cleanup) | **DECIDED 2026-11-30 — option A** (fork slots at the top of `src[]`: 8,9,10; `GGML_MAX_SRC` 10 -> 12; upstream's bias keeps 6,7 + its decline rule).  Resolved at `A073`; ord 204/262 now import upstream's numbering unchanged | hop 1 |
| D102 | 079 | GDN replay vs snapshot rollback | **DECIDED 2026-11-30 — option 1 (union, both engines), delivery behaviour preserved (`rs_replay` off by default, `LLAMA_RS_REPLAY=1` is the A/B arm), and the PORT to replay is OUT OF SCOPE: a new campaign, `TODO` #401**: merge probed/aborted, 20 files / 44 hunks characterised, option 1 (union) recommended; upstream only *deprecated* the snapshot entry point, so the snapshot engine and `n_rs_batch` survive the union | hop 1-2 |
| D103 | 135 | input async copies vs the async-input ring | DECIDED (union) | `A135` = `d8a5933b9` |
| D104 | 159 | FA data-loading refactor vs the delivery loaders | **DECIDED 2026-11-30 — option 1**: upstream's typed-instance mechanism with the delivery's behaviour re-expressed inside it; typed instances for BOTH families per the maintainer's priority (compile time accepted), T-30's two-instantiation loader preserved, the 134-shape A/B as the gate.  Port staged on `rebase-261130/d104-port` (`wip/upstream-rebase-261130/D104-PORT.md`); `carry` stays at `2ab780e9b` until it lands | — |
| D105 | 183 | BF16 `src1` vs F32-only kernels | **DECIDED (option 1)** | `A183` = `d1cfc0a46` |
| D106 | 221 | fp8/nvfp4 quant scales (42 files) | **DECIDED 2026-11-30 — correctness first: upstream's operand form, and a scaled matmul is NOT fused (the plain chain + upstream's scale post-pass is exact); the fused fast path stays `TODO` #405** | `A221` = `e1e307c98` |
| D107 | 242 | HIP ddp sum reduction vs the hybrid all-reduce | **DECIDED 2026-11-30 — option 1: a new SELECTABLE all-reduce ALGORITHM, delivery default stays, promotion only on a measured win, measured at 2 AND 3 devices**.  **CARRIED at `A242` = `2fc11715e`: the union landed, and the arm was NOT promoted (op level 0.998-1.002 both device counts, end-to-end tg128 -0.86 % at 2 GPUs).  The premise was corrected first: the commit is the WARP sum reduction (DPP/`ds_swizzle`), not the inter-GPU collective** | `A242` = `ec3dac264`, landed `2fc11715e` |
| D108 | 269 | `0300` vs upstream's split rule | **DECIDED 2026-11-30 — option 1: the block stays TEMPORARY and is refreshed, it is not retired (and not promoted)**; the `A182` refusal landed on the maintainer's word | `A182` = `71c3ab1ec` |
| D109 | 255 | GCN sparse FA on the delivery's dispatch | **DECIDED 2026-12-01 — carry it as a PORT with the arm INERT on RDNA** (compile-time dispatch gate + `#ifndef GCN` guard + the runtime `CC_IS_GCN` test; proved inert by the absent symbol).  GCN-side validation and the width-dependent selection are `TODO` #409 | `A255` = `bb5aacd61`, landed `215ad121c` |
| D110 | — | the hop's `release.json` identity (a hop is not a release) | **DECIDED 2026-11-30 — the revision ADVANCES PER HOP** (`v18-239242322-r384` at hop 1); an `A`-only session leaves `release.json` alone | hop 1 (C1) |
| D111 | 219 | upstream's in-place recurrent-state read vs the delivery's GDN path | **DECIDED 2026-11-30 — option (b) (fix it properly), LANDED**: the delta is the *conv-state* read, and the delivery's GDN conv fold was half-declining (`snap=0` in place) so its store landed between the read and the conv; the fold now takes the write-back-to-that-row destination and the match declines entirely when it cannot — `gdn-conv.cu` only, no kernel change | `A219` = `7b74cb92d`, carried as `c62cbb381` |
| D112 | 239 | upstream's WMMA few-row MMQ: 2.4x on RDNA3_5, degenerate on RDNA4, op matrix blind | **DECIDED 2026-11-30 — option 1: RDNA3_5 only; RDNA4 layout -> `TODO` #406**.  A second defect the same hop hid (a dropped `quantize.cu` wrapper, 18/29 shlibs) was found by `check-shlib-symbols.sh` and fixed | `A239` = `8d19519d4`, landed `b64d45120` |

### D108 — evidence found at `A238` (2026-11-30, session 10): upstream's single-device assignment does NOT subsume the relaxation

`A238` = `dc8e7ebf5` (*TP: can assign data to single device*) makes upstream's `GGML_BACKEND_SPLIT_AXIS_NONE` a real
**placement**: "the whole tensor is on the device its `ne[]` names".  That is the first upstream commit in this delta
that touches the split-state algebra `0300` lives in, so it is the obvious candidate to retire the block.  It is not:

* **The two states answer different questions.**  `NONE` says *which one device owns the whole tensor*.  `0300`'s
  `PER_DEVICE` says *every device holds the same shape with a DIFFERENT value*, which is legal only for elementwise
  consumption on the device that produced it.  The MoE amax rescale's `e` is the second by construction: no device
  holds a complete row, each computes the max of its own slice, and each must apply **its own** factor to **its own**
  partial before the all-reduce for the value to cancel.  Assigning it to one device (`NONE`) would leave every other
  device without its cancellation factor -- a silently wrong result whenever the factors differ, and invisible
  whenever they happen to be 1.
* **What `0300` actually relaxes** (11 files, `patches/0300-*.patch`): the `-sm relaxed-tensor` argument, the
  `PER_DEVICE` split-axis row and its algebra (`POOL_1D`'s whole-row max -> `PER_DEVICE`, the elementwise/broadcast
  rules that keep such a scalar on its own backend, the all-gather refusal, and the reduce-point rule in
  `ggml_backend_meta_graph_compute` so the undo `MUL` is inside the branch and each device scales its own partial),
  the `llm_split_mode_is_tensor_like()` predicate and the arch message.  **No weight placement is relaxed** --
  `TENSOR` and `RELAXED_TENSOR` place identically.
* **Measured on `flint` (the model named for the test), on the `A238` tree** (`d1d25ba48`, build 13002):
  `HIP_VISIBLE_DEVICES=0,1 -sm tensor` is refused by `llm_arch_supports_sm_tensor`'s `[TAG_MOE_AMAX_SCALE]` row --
  `LLAMA_SPLIT_MODE_TENSOR not implemented for architecture 'flint'; this arch's MoE amax rescale needs
  '-sm relaxed-tensor'`; `-sm relaxed-tensor` loads and generates; **`-sm relaxed-tensor` and `-sm layer` read
  byte-identically (`8ec5510e801e`, 85 chars, `ROCBLAS_USE_HIPBLASLT=0` on both)**.  So on this box the relaxation is
  exact for that model, and it is what makes the config exist at all -- it is also the check that `A238`'s union did
  not disturb the `PER_DEVICE` path.
* **The amax rescale is really built there**: `llm_build_moe_ffn` sets `use_amax = llm_arch_mmid_down_bf16(arch) &&
  prec_policy.get_src1(down_exps) != GGML_PREC_BF16` (flint/mellum/mistral4/laguna), and the rescale's own comment
  says the op cannot be split.  The refusal is not over-broad for these arches.

**So the D108 options read, with that evidence:**
1. *refresh the relaxation* -- it is unbroken by this delta; `A182` already gave it the tensor-like predicate it needs;
2. *retire it because upstream now does the same thing* -- **refuted**: upstream refuses these arches under a tensor
   split outright, and `A238`'s `NONE` is a placement, not a per-device value;
3. *promote it to an official block* -- a block decision, and it would owe its own gate (a per-device census + the
   reduce-point rule + the three arches' text), which does not exist today.

One thing that *would* make a retirement possible, and is not in this delta: if the amax rescale could be made
row-complete (an all-reduce before the pool -> a `MIRRORED` scalar), the reason for the relaxation would go away and
these arches could return to plain `-sm tensor`.  That is a `0300`-internal engineering question, not a re-base one.
**THE DECISION (the maintainer, 2026-11-30, at `A238`): the block is NOT retired.**  `0300` stays the temporary
relaxation it is -- option 1 -- and is refreshed against upstream's split rules as the climb reaches ord 269 (the last
hop, which is where `0300` is applied last).  Reasons of record: the relaxation is exact on the archs it serves
(`flint` reads byte-identically to `-sm layer` on 2 devices), upstream refuses those arches under a tensor split
outright so nothing upstream subsumes it, and the `PER_DEVICE` state is orthogonal to upstream's `NONE` placement.
Promotion to an official block was **not** decided and nobody asked for it: it would be a new block decision with its
own gate, so the block keeps its `0300` number, its TEMPORARY status and its exclusion from `v<N>`.

---

## D113 — the campaign's release revision: `r400`  ·  **DECIDED 2026-12-01 (the maintainer): the release is `v18-81a22ceb7-r400`**

**Claim.**  The revision numbering has two sources that disagree at the release boundary, and the release has to pick
one.  `AGENTS.md` says to take the next revision from the release **tags** (`git tag --list 'v*-r*' | sort -V | tail -1`)
— and the newest tag is **`v18-919794500-r383`**.  But `D110` (the maintainer's ruling, 2026-11-30) makes the revision
advance **per hop**, and the two hop re-cuts since then advanced `release.json` to **`v18-d35dc4d9e-r385`** without ever
tagging `r384`/`r385` (a hop is not a release, `PROCEDURE.md` §4).  So the tag rule would name this release `r384`
while the tree in hand is already `r385`.

**The decision (the maintainer, 2026-12-01).**  This release is **`v18-81a22ceb7-r400`** — the revision does not
continue from either track; it is set explicitly.  Consequences to carry into the cut:

* `release.json.release` = `v18-81a22ceb7-r400`, `base` = `81a22ceb7` (the snapshot tip the ladder reached), `tree` and
  per-artifact `sha256` from `scripts/make-release.sh`, `tip` = the deterministically re-cut `rdna-boosts` tip.
* **`r386`-`r399` are never issued.**  The gap is deliberate, not an accident: nothing is expected to resolve those
  numbers, and a document citing one is wrong by definition.
* The `<v18>` prefix is unchanged (`n_blocks` is still 18 official blocks + the temporary `0300`), so the tag form is
  `v18-81a22ceb7-r400` and the release's GitHub assets carry that name.
* `AGENTS.md`'s "next revision = newest tag + 1" rule is **superseded for this release only**; the next one goes back to
  the tag rule (so the tag cut here becomes its base).

---

## D114 — the r400 re-cut's three residue decisions  ·  **DECIDED 2026-12-01 (the maintainer)**

**Claim.**  The re-cut probe left three classes of residue that are block-structure or release-hygiene
decisions rather than resolutions (`HANDOFF-r400.md` §2.1): 1845 FA instance TUs the patch set never carried,
the placement of two predicates that live only in the carry chain, and files that must never enter a release tree.

**The decisions.**

1. **The 1845 FA instance TUs belong to block `0004`.**  They sit in `ggml/src/ggml-cuda/template-instances/`, the
   base does not have them, no r385 patch carries them, and `generate_cu_files.py` run in the carry tree reproduces
   them **exactly** (0 changes) -- so the carry set is what the current code wants and the r385 patch set predates
   the per-pair type set.  They are the FA family's layer, i.e. block `0004`, and the re-cut carries them there.
2. **`mmq_few_use_wmma()` (D112) goes to block `0007`** (the layer that owns `mmq-few.cu`), and **the `A242`
   warp-reduction arm's three-way selection goes to block `0001`** (the layer that owns `common.cuh`'s helpers) --
   not to whichever block happens to touch the file first, which is what a "first toucher" rule produces.  The
   re-cut's owner table must say so explicitly.
3. **No crash dump, debug trace or measurement artifact may enter a release tree.**  The carry tree was found
   shipping four `gpucore.*.gpu` dumps (1.78 GB): `git add -A` after a GPU fault staged them (`TRAPS.md` T-12), every
   gate passed, and `preserve.py` counted them as delivery files.  They are gone from `carry` (`de6e56f62`), and
   **`scripts/check-tree-hygiene.sh` is now check 11 of `validate-set.sh`**: a `gpucore*`/`core.*`/`*.gpu`/`*.dmp`/
   `perf.data*`/`rocprof*` file by name, a delivery-added `*.log`/`*.kld`/`*.tar*`/`*.zst`/`*.o`/`*.so`/`*.gguf`, or a
   delivery-added file over 8 MiB fails the release gate.

**Why a decision and not a resolution.**  (1) is a block-content decision (which layer owns a generator's output),
(2) is block ownership of carry-only lines, and (3) adds a release gate -- all three are the maintainer's, and none
of them changes a byte of the tree the release ships (except removing the dumps, which were never intended).
