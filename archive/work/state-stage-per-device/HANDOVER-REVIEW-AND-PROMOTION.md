# HANDOVER — code review, then promotion (`state-stage-per-device`)

**Written 2026-11-28 at the end of the campaign, for a FRESH session.**  Read this file, then the campaign
[`README.md`](README.md) (§0-§9 = the plan and the corrections), then the per-step SUMMARYs under `logs/stepN-*/`.
Everything below is measured or written down somewhere specific; nothing needs re-deriving.

---

## 1. One paragraph

The campaign replaced the batched state copy's destination (ONE device's pinned allocation, read by every device of a
`-sm tensor` split) with **one packed pinned region per device, sized from a split plan the Meta backend exposes**, so
every state read is **one tight 1-D copy per piece onto the device that owns it**, and the row interleave is ordinary
host work in the existing copy machinery.  That retires, for the destinations it allocates: the 2-D D2H (never issued,
by construction), the peer grant, the owner query, the per-row fallback and the host callback.  It also collapsed the
Meta backend's **three walks of the same split geometry into one**, and its oracle immediately found a latent
asymmetry (a windowed write to a row-split 2-D tensor was impossible).  Steps 0-8 are done, gated and squashed
(§3).  **What remains is a code review and the promotion decision** — the block structure is the maintainer's, and
`AGENTS.md` requires asking before any block cut.

Measured on the x8 pair (Flash-Next GSQ-RCO IQ3_XXS): save of a 226.5 MiB state **428.3 -> 76.0 ms** (enqueue
312.3 -> 1.77 ms), restore turn **1 094 -> 673.5 ms** (629 ms on 3 devices), `gate-state-pipe` **1.53x -> 0.36x** sync
and `KV_WINDOW=4096` 0.55x -> **0.43x**, per-row reads **207 408 queued copies -> 144 tight (0 per-row)**, and the
restored text is byte-identical to the synchronous arm on every arm, cycle by cycle.

## 2. State of the world

| what | where |
|---|---|
| delivery repo, branch | `archive/work/state-stage-per-device` — **`main` is UNTOUCHED at `2d4fb02f`** |
| the squashed artifact | [`state-stage-per-device.patch`](state-stage-per-device.patch) — **2339 lines, sha256 `f411d816484d05981a0f86f3995072a9dab1a8ee053aa28c54e30b3f51d3274f`** (the pre-review artifact was 2012 lines / `cc4656e5…`), applies with `git am` to the delivery tree `3a4a96b61` and produces tree **`c113e2cc6c65122a56709fff792d8db5dc4e6c1b`** (pre-review: `bed2d4af9…`) |
| the step series (the RECORD, not the artifact) | [`steps/0000-census.patch`](steps/0000-census.patch) .. [`steps/0008-one-walker.patch`](steps/0008-one-walker.patch), each a delta on the previous one |
| the working chain in the fork checkout | `~/llama.cpp`, branch `rdna-boosts` at **`3a4a96b61`** (tree `8e21d5625`) = the r378 delivery chain **plus the block-09 `uses_dft` amendment** (see §7 item 1) |
| the tree the campaign is applied to | `~/llama-scratch` (a linked worktree of `~/llama.cpp`) at `3a4a96b61` **+ `steps/0000..0008`**, current build in `~/llama-scratch/build-rocm` |
| `release.json` (on this branch) | tip `1395b8cbe`, tree `8e21d5625` — the r378 **amended** set, i.e. ahead of the r378 tag; it rides the re-base (§7) |
| the numbers | `logs/step{0..8}-2026-11-28/SUMMARY.md` + `BASELINE.md` + `arms.txt`; raw arm/gate dirs are gitignored |
| engineering facts | `INVARIANTS.md` r379-wip `261128.013` .. `261128.023` (one entry per step) |
| dated record | `WORKLOG.md` `261128.013` .. `261128.023` |
| campaign row | `wip/CAMPAIGNS.md` |
| the held submission this replaces | [`held-pr375/`](held-pr375/) + [`PR375-ASSESSMENT.md`](PR375-ASSESSMENT.md) — see §8 |

**Verify the state before you touch anything:**

```sh
cd ~/llama-cpp-rdna-boosts && git rev-parse --abbrev-ref HEAD     # archive/work/state-stage-per-device
git log --oneline -1                                              # ca547112 (or later)
git rev-parse main                                                # 2d4fb02f — must not have moved
cd ~/llama-scratch && git rev-parse --short HEAD                  # 3a4a96b61
git status --short                                                # 10 modified files + tests/test-backend-meta-plan.cpp
strings build-rocm/bin/libllama.so.1.0.0 | grep -c "tight %zu + one-row"   # 1 = the step-8 build is current
```

**Recreate the campaign tree from scratch (any time):**

```sh
git clone --shared ~/llama.cpp /tmp/c && cd /tmp/c && git checkout --detach 3a4a96b61
git am ~/llama-cpp-rdna-boosts/archive/work/state-stage-per-device/state-stage-per-device.patch
git rev-parse HEAD^{tree}      # c113e2cc6c65122a56709fff792d8db5dc4e6c1b

# and the artifact must be the tree the campaign was measured on (a scratch index, never `git add`):
cd ~/llama-scratch && GIT_INDEX_FILE=/tmp/idx git read-tree HEAD && GIT_INDEX_FILE=/tmp/idx git add -A \
  && GIT_INDEX_FILE=/tmp/idx git write-tree   # the same tree
```

## 3. What was squashed, and why

Nine step patches -> one patch.  The sieve is `git diff` of the applied tree against `3a4a96b61`, so **every
inter-patch churn is gone**: a line the campaign wrote and then rewrote (the class census replaced the "N pieces
(M tight)" form; the plan gained a `mirrored` flag only at step 4; the getter's walk became a plan consumer only at
step 8; the switch's default flipped at step 7) appears once, in its final form.

**Verified three ways** (all byte-identical):
* `git am` of the squashed patch on a pristine `3a4a96b61` -> tree `bed2d4af9…`;
* `diff -r` against `~/llama-scratch` (the live campaign tree) — identical;
* `diff -r` against a pristine archive + `steps/0000..0008` applied in order — identical.

**The `steps/` series is kept** — it is the *record* (each step's SUMMARY, INVARIANTS entry and WORKLOG entry cite its
own delta, and step 4's MIRRORED bug is only legible as a delta).  It is **not** the artifact: do not apply it, review
it, or cut blocks from it.  The artifact is `state-stage-per-device.patch`.

`10 files, +1379 −196`:

| file | lines | what it is |
|---|---|---|
| `ggml/include/ggml-backend.h` | +39 | `struct ggml_backend_split_piece`, the appended iface member `get_tensor_split_plan` (NULL = one whole-window copy), `ggml_backend_meta_split_reader()` |
| `ggml/src/ggml-backend-impl.h` | +13 | the iface field (appended, so every other backend keeps today's single-piece behaviour) |
| `ggml/src/ggml-backend.cpp` | +29 | the DEFAULT plan (one whole-window piece) — that is what makes the iface append safe; the `get/set_tensor_2d` wrappers |
| `ggml/src/ggml-backend-meta.cpp` | ±395 | the real plan (`ggml_backend_meta_split_plan`), the one-piece helper, **and the read/write collapse** onto it |
| `ggml/src/ggml-rpc/ggml-rpc.cpp` | +1 | the RPC buffer iface's new member = NULL |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | +60 | the D2H census (`d2h:` with class + **tensor name**) and its threading through `ggml_cuda_rows_to_host` |
| `src/llama-context.cpp` | +591 | the per-device pinned set, the packed plan walk, the save/restore splices, the census lines, the switch |
| `src/llama-context.h` | +40 | `state_stage_window` / `state_stage_slice` / the accessors |
| `tests/CMakeLists.txt` | +1 | registers the new oracle |
| `tests/test-backend-meta-plan.cpp` | +406 | **the oracle**: 24 cases, both directions, plan vs the buffer's own get AND set |

## 4. Code review — the map, and what to check in each place

Read in this order; each item names the invariant the reviewer must be able to re-derive.

### 4.1 `ggml/include/ggml-backend.h` + `-impl.h` + `ggml-backend.cpp` (the interface)

* The member is **appended** to `ggml_backend_buffer_i` and the default returns one whole-window piece, so a backend
  that does not implement it behaves exactly as before.  **Check:** no existing initializer list lost a field; the RPC
  backend's table is updated; `ggml_backend_buffer_get_tensor_split_plan()` (note the name — there is no
  `ggml_backend_get_tensor_split_plan`) returns **true with a one-piece default** for a non-meta buffer, which is the
  documented contract and what makes the append safe: it never fails a caller, it only says how many copies there
  will be.  A backend that wants to *decline* the split therefore has to be rejected by its CALLER (the state path
  resolves the split reader and declines there), not by the plan.
* `struct ggml_backend_split_piece` is **direction-agnostic**: `dst_*` is the CALLER's contiguous blob, `src_*` is the
  DEVICE's slice.  A read copies device->blob (device = source), a write copies blob->device (device = destination).
  **Check:** the header says so, because a reader who assumes "src = source" for both directions is the next
  MIRRORED-style bug.

### 4.2 `ggml/src/ggml-backend-meta.cpp` (the one walker)

* `ggml_backend_meta_split_plan()` is now the ONLY walk of `axis` / `n_segments` / `nr[]` / `ne[s*n_bufs+j]` used by
  the read, the write and the frontend.  **Check:** it emits one piece per row-block COPY (not per device — a
  multi-segment window needs several runs per device), it tiles the window exactly once, and its pieces stay inside the
  named device's slice.
* `ggml_backend_meta_get_tensor_impl()` / `ggml_backend_meta_buffer_set_tensor()` are thin consumers.
  **Check:** the derived (`n_copies <= 1`) paths are unchanged (`ggml_backend_tensor_get/set_2d`, whose fallback is a
  plain 1-D copy — that is what keeps the async path async and the one-row reads free).
* **`mirrored` is the only direction-specific field** and it is stated once: a read takes the named device (0), a write
  fans out to every device.  This is step 4's bug; the flag and its comment are the fix.
* **`SPLIT_AXIS_PARTIAL` is NOT in the plan** (and must not be): every device holds the same numbers, the caller's are
  their sum, so a write divides by the contributor count.  The plan distributes bytes; it does not scale them.  It stays
  in the setter, named.
* **The fused tail zero-fill is policy, not geometry** (`ggml_backend_meta_set_row_clipped`, `zero_tail`): it zeroes
  the rest of the first 512 bytes of each device chunk, i.e. it writes bytes the caller did not ask for, so it is
  restricted to the shape that relies on it (`n_segments != 1 || nr[0] != 1`).  **Check:** that restriction.
* **The `ggml_nbytes(tensor) / row_stride` bound** for partial rows (not `ne[1]`): a model load writes dims 1..3 as one
  contiguous row range of an axis-0 split tensor.  Bounding by `ne[1]` aborts the load — it did, on the first step-8 run.

### 4.3 `src/llama-context.{h,cpp}` (the state path)

* `state_stage_dev_count()` / `state_stage_dev_on()` — the path needs a **real** split (`> 1` simple device), so
  `-sm layer`, `-nkvo` and one GPU take today's single region exactly.  `LLAMA_STATE_STAGE_PER_DEVICE` is an
  **opt-out** (default ON, `=0` = kill switch) per `AGENTS.md`'s default-on policy.
* `state_stage_dev_begin()` — the plan walk: slices + per-device `needs` + allocation + the census line.
  **Check:** `sum(needs) == the flush` (the cap stays a **TOTAL**, so the pinned footprint does not multiply by the
  device count) and a plan that does not add up **declines** (warning + single region) rather than over-pinning.
* `state_stage_dev(j, size)` — grow-only, 16 MiB granule, one region per simple device of the split.
* `llama_io_write_host::flush_async_dev()` — one row-block copy per piece **onto the device that owns its destination**
  (`dst_pitch = size`), one event per (backend, group) recorded *after* the group's copies, the splice through
  `llama_state_copy_pieces`/`LLAMA_STATE_COPY_THREADS`.  A `false` return means NOT TAKEN, so the caller falls through
  to the single-region path untouched.
* `llama_io_read_host::flush_async_dev()` — the mirror: splice the blob into the packed regions, then one 1-D H2D per
  piece; **a `mirrored` piece is written to every device**.
* The census: `state stage: dest <buft> on <dev>, <MiB> (requested), grow-only` on (re)allocation; the per-flush line
  with `windows, MiB, groups, host-copy pieces, row-aligned a/n`, the class counts `tight + one-row + strided`,
  `per-row copies expected N`, the **VACUOUS arm** warning, and `restore`/`replicated` fields on the write side.
  **Check:** the counts are the backend's arms (`tight 48` -> 144 `arm=tight`; `tight 40` -> 440).
* `LLAMA_STATE_DEV_CHECK` is a **temporary read-back self-check** used to localise step 4's bug.  Decide at promotion:
  remove it, or give it a `DIAGNOSTIC.md` row.

### 4.4 `ggml/src/ggml-cuda/ggml-cuda.cu` (the census only)

`ggml_cuda_d2h_census(name, arm, device, size, n_copies, stride_tensor, stride_data, sync)` — the line now **names the
tensor**.  It is diagnostics only: `LLAMA_STATE_TIMING` unset => nothing is printed and nothing else changes.
**Check:** no copy path, no kernel and no numerics are touched by this hunk (the patch is a parameter + a format).

### 4.5 `tests/test-backend-meta-plan.cpp` (the oracle — the strongest artifact)

24 cases over 2 and 3 devices x column/row/deep splits x segments+repeats x `Q8_0` x sub-windows x MIRRORED, each in
**both** directions: the plan's pieces must tile the window exactly once, stay inside the named device's slice,
reproduce the buffer's own READ byte for byte, and — for the write — the blob scattered through the plan must equal the
device slices the buffer's own SET produced (with a `mirrored` piece fanned out to all devices).  CPU-only, no GPU, no
model.  **Check:** it drives the real implementations, not a copy of the arithmetic; that is what makes the plan the
reference.

### 4.6 The two questions a reviewer should be unable to answer "no" to

1. **Can a device be handed a destination another device owns, anywhere in this patch?**  No: the frontend's stage is
   per-device and packed; the output/layer-input destinations were *measured* and deliberately left as they are
   (`logs/step6-2026-11-28/`), because a packed stage there costs a host splice of the same bytes (12 µs saved vs 52 µs
   added per 4-row verify read) — see §5's "what this does not do".
2. **Is there still one description of the split geometry?**  For the read and the write, yes (this patch).  The file
   still contains other geometry consumers (the per-device `set_tensor_2d` paths, the split-state setters, and
   `ggml_backend_meta_buffer_memset_tensor`'s own segmented walk) — named as future work in
   `logs/step8-2026-11-28/SUMMARY.md`; do not claim more than that.

## 5. What this does NOT do (do not re-litigate it as an omission)

* **The output and layer-input destinations keep one pinned allocation owned by device 0.**  Step 6 measured it: the
  population is reachable (`result_output` is `arm=per-row` at 4 rows on EVERY speculator step; 512 rows for batch
  embeddings) but the row is 496 640 B, so a per-device stage adds a host splice of the same bytes; and the pinned
  destination is itself **5.5 % faster** than the pageable one.  Recorded decision (maintainer-confirmed 2026-11-28).
* **Above `LLAMA_STATE_ASYNC_MAX_MIB`** the batched path is not used and the synchronous path already takes the fast
  `staged` arm — unchanged.
* **On 3 devices** the synchronous save (59.8-62.4 ms) beats the converted batched save (83.4 ms) because it pays no
  host splice.  That is a **policy** question (`prefer staged at 3+`), recorded, not this campaign's.
* `-sm layer`, `-nkvo`, one GPU: untouched by construction.

## 6. Promotion — the steps, in order

**Do the re-base FIRST if it has not happened yet** (the maintainer announced an upstream re-base for **2026-11-29**).
The campaign patch is cut against `3a4a96b61`; after the re-base it must be re-cut onto the new delivery tree
(`git am -3` or `git apply -3` then re-derive), and every number below must be re-taken on the new tree — the *method*
is what transfers, not the numbers.

### 6.1 The block decision (ASK FIRST — `AGENTS.md`; never a gate outcome)

Recommendation (the maintainer decides): **amend two existing blocks, no new block, no renumbering.**

| content | block | why |
|---|---|---|
| `ggml/include/ggml-backend.h`, `ggml/src/ggml-backend-impl.h`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-rpc/ggml-rpc.cpp`, `ggml/src/ggml-backend-meta.cpp`, `tests/test-backend-meta-plan.cpp`, `tests/CMakeLists.txt` | **09** (host-resident MoE: iface, Meta, ...) | block 09 owns the Meta backend and the backend iface; the plan is a Meta-backend query |
| `src/llama-context.{h,cpp}` (the per-device stage, the splices, the census, the switch) + `ggml/src/ggml-cuda/ggml-cuda.cu` (the census) | **12** (campaign remainder: ... server prompt cache — the batched state path) | block 12 owns `state_stage()` and the batched save/restore |
| alternative, if the maintainer prefers | the `ggml-cuda.cu` census hunk -> **14** | block 14 owns `ggml_cuda_rows_to_host`, which is the function the census instruments |

**Do not create a block** for it, and do not renumber: the patch is a layer over 09 and 12 (14 optionally), exactly
the shape the delivery already uses for promotions.

### 6.2 The gate ladder (all of it, on the blocked tree, on the re-based base)

```sh
# rebuild the delivery tree at the new base with the blocks applied
cd ~/llama.cpp && git checkout <new base> && bash <repo>/scripts/apply-all.sh .
cmake --build build-rocm --target llama-cli llama-server llama-bench test-backend-meta-plan -j 32

# the owning gate, BOTH modes, census exported (the gate does not set it)
LLAMA_STATE_TIMING=1 LLAMA_SERVER=$HOME/llama.cpp/build-rocm/bin/llama-server \
  KEEPOUT=<dir> ./scripts/gate-state-pipe.sh
KV_WINDOW=4096 LLAMA_STATE_TIMING=1 LLAMA_SERVER=... KEEPOUT=<dir> ./scripts/gate-state-pipe.sh
# and the switch-off control: LLAMA_STATE_STAGE_PER_DEVICE=0 (expect the r378 shape: 1760 per-row / 440 staged)

./scripts/gate-ckpt-reuse.sh                 # the context checkpoint path reads the same stage
./scripts/gate-spec-ckpt-device.sh           # if a draft context is involved
./scripts/gate-meta-seg-drain.sh             # the Meta backend's other copy direction (LLAMA_CLI=<build>!)
./scripts/gate-spec-reuse-window.sh          # a drafter's own cache: this patch moves the rows it ingests
./scripts/gate-prefill-logits.sh             # must read KLD 0.000000 / same-top-p 100 %
./scripts/check-gpu-faults.sh --since ... --log <each arm>

# the delivery's own set
cd llama.cpp && ctest -R "test-llama-context|test-backend-meta-plan"     # 1 GPU and 2 GPU -sm tensor;
                                                                          # compare the PASS/FAIL *sets* against r378
                                                                          # (on this box rf + rollback OOM)
bash <repo>/scripts/validate-set.sh
bash <repo>/scripts/check-shlib-symbols.sh <build>        # AN APPENDED IFACE MEMBER IS GATE 40'S CLASS
bash <repo>/scripts/check-rung-file-sets.py --rung 0009 --new-chain ~/llama.cpp --new-base <sha>   # then 0012 (+14)
bash <repo>/scripts/check-windows-portability.sh && bash <repo>/scripts/check-windows-paths.sh
bash <repo>/scripts/check-gen-docs.sh          # only if an option moved -- none did (an env switch is not an option)
bash <repo>/scripts/check-offline-tests.sh     # gate 49: a NEW delivery test joins ctest; run upstream's own ctest too
```

Text oracles that are NOT the gate: same-seed greedy text on Flash-Next x8 pair / 3 devices / 1 GPU, and the 35B +
DFlash2 arm (`draft acceptance` must be unchanged).  The commands and the exact arms are in §9 of this file and in
`logs/step{7,8}-2026-11-28/SUMMARY.md`.

### 6.3 Doc debts owed IN the promotion commit

* `patches/README.md` — the block notes (09: the plan query, the iface member, the one walker, the oracle; 12: the
  per-device stage, the splices, the census, the switch; 14 if the census lands there).
* `ENVIRONMENT.md` — `LLAMA_STATE_STAGE_PER_DEVICE` as an **opt-out** (`=0` restores the single region), and its
  section number shared with `DIAGNOSTIC.md` where the kill switch belongs.
* `DIAGNOSTIC.md` — the `LLAMA_STATE_TIMING` row now also describes the **tensor name** on the `d2h:` line, plus
  whatever is decided for `LLAMA_STATE_DEV_CHECK` (a row, or remove it).
* `MANIFESTS.md` — gate 10's section (`gate-state-pipe.sh`) gains the per-device arms; add the plan oracle to the test
  list, and say which gates carry the class counts.
* `INVARIANTS.md` — promote the r379-wip entries' content: r364 stays, and the "a row-block D2H is never 2-D" fact gains
  "…because every destination this stage allocates is packed per device" as the reason.
* `CONTRIBUTORS.md` + the PR #375 reply — §8 below.
* `TODO.md` — the switch's deletion (one release after the flip) as an open row, and `#393` (the LILICORR arm) as it is.
  **Note:** `#393` already exists and is an accepted limitation, not a task.

### 6.4 Release mechanics

`scripts/make-patches.sh` (from a canonical chain rebuilt at `release.json.base`), `scripts/make-release.sh`,
`scripts/validate-set.sh`, then the release cut itself: `fork-refresh.sh` (re-cut, tree/tip check, `--build --gates`,
`--push` to the personal fork only), the container images via the worker watcher, and `--verify-only` afterwards.  The
`.tip` rule and the four traps are in `AGENTS.md` — do not record the working chain's tip.

## 7. Known open items (do not "fix" them silently)

1. **The block-09 `uses_dft` amendment is committed on THIS branch (delivery work, not campaign work)**: the only
   delivery commit on the branch is **`26fa4a2d`** ("r378 amendment: block 09 — `uses_dft()` names `draft-dflash2` and
   `draft-lilicorr`").  It is independent of the campaign, validated on its own (`validate-set.sh` green, the arm
   verified at the tip) and **must reach `main` separately** — cherry-pick it, or (cleaner, if the re-base happens
   first) carry its `common/common.h` hunk into the re-cut block 09.  `WORKLOG.md` `261128.022` and
   `patches/README.md` block 09 are its record.
2. **The switch and the single-region path are still there.**  Delete both **one release after the flip** has run with
   the per-device set on by default; until then the kill switch is the only way back and both paths must stay
   consistent.
3. **Neither `ggml_cuda_rows_to_host` arm may be deleted**: `per-row` is reached 144 times by the kill-switch arm (1 760
   by the gate's switch-off run) and `staged` by the gate's **synchronous** arms (440).  A deletion needs a census from
   the arm that would lose the caller.
4. **`TODO #393`** — `draft-lilicorr` is now loadable but has no head on this box to exercise it.
5. **The upstream `-embd 1` abort on qwen4exp is DEFERRED to the re-base, now tracked as `TODO #394`** (the
   maintainer: "the situation may change").  `result_embd_pooled` is `ne=[2560,512]` and the reader uses
   `n_embd_out()` = 10 240; at `n_outputs == 1` it does not assert, it silently returns 4 tensor rows as one, and the
   pooled modes offset by `n_embd_out` too.  Entirely upstream code (all three lines blame to upstream commits), and
   **the delivery has no embeddings coverage at all** — no gate and no test greps `--embd` / `/embedding` — so the
   promotion session should treat "does the re-based tree still do this, and what arm would have caught it" as an
   explicit item, not as a background note.  `INVARIANTS.md` r379-wip 261128.020 item 6.
6. **The 0.9 GiB/s flush in one 1-GPU Flash-Next run is a transient, not a property** — four repeats read the same
   245.6 MiB at 11.2-14.0 ms and a 5 s idle gap changes nothing (`logs/step7-2026-11-28/SUMMARY.md`).
7. **Remaining geometry consumers** in `ggml-backend-meta.cpp` (the per-device `set_tensor_2d` paths, the split-state
   setters) still walk the geometry themselves.  Same shape of work as step 8; not done, not claimed.

## 8. PR #375 — what the promotion owes the contributor

Brian (`@briansp2020` / `bsp2020 <bsp2020@gmail.com>`) brought the pathology up, and **the campaign would not exist
without that report**: PR #375's diagnosis was right, its measurement is why the step-0 census exists, and its `0001`
is the reason the *copy layer* was ruled out as the place to fix it (`PR375-ASSESSMENT.md` §3).  Nothing of its code
ships — the fix is the destination, not the copy — so:

* the **PR reply** is drafted, with the measured comparison table, in
  [`PR375-REPLY-DRAFT.md`](PR375-REPLY-DRAFT.md) — send it (or edit it) **after** the promotion's ladder has run, since
  it says "ships in the next release"; it credits the diagnosis and says why the owner-2D arm and `0002` must not come
  back (the first keeps r364 literally true, the second is refuted twice — here and at r173);
* `CONTRIBUTORS.md` gets a row **only if the maintainer wants the report credited as `reported`** (the patch itself
  carries no hunk of theirs, so no `Co-authored-by`); ask, do not assume;
* `held-pr375/` stays as the record — and the "fallback if the campaign fails" framing is **stale**: retire it in the
  promotion's docs, since the campaign shipped a better mechanism on every axis the PR moved.

## 9. The command ladder (measured recipes, so a fresh session does not re-derive them)

```sh
# build (one long-lived source path: ccache keys on it)
cd ~/llama-scratch && cmake --build build-rocm --target llama-cli llama-server llama-bench test-backend-meta-plan -j 32

# the plan oracle (CPU only)
./build-rocm/bin/test-backend-meta-plan            # expect 24/24 cases PASSED

# the state arms (hybrid model: catches the MIRRORED class the gate cannot see)
cd ~/llama-cpp-rdna-boosts && export SRC=/tmp/state-probe-src.txt OUTDIR=<dir>
python3 - <<'PY' > /tmp/state-probe-src.txt     # regenerate the prompt from the tree under test
import glob
print("\n".join(open(f, encoding="utf-8", errors="replace").read() for f in sorted(glob.glob("src/*.cpp"))[:6]))
PY
bash archive/work/state-stage-per-device/probe/run-arm.sh tag "$HOME/llama-scratch/build-rocm/bin" 15500 LLAMA_STATE_TIMING=1
DEVS=0,1,2 bash archive/work/state-stage-per-device/probe/run-arm.sh tag3 "$HOME/llama-scratch/build-rocm/bin" 15500 LLAMA_STATE_TIMING=1

# 1 GPU Flash-Next with the host expert set pinned (the inertness arm under a tight pinned budget)
env -u LD_LIBRARY_PATH HIP_VISIBLE_DEVICES=0 LLAMA_STATE_TIMING=1 \
  $HOME/llama-scratch/build-rocm/bin/llama-server -m /llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/*00001-of-00002.gguf \
  -sm tensor -ngl 99 -ncmoe 48 -lme mirror --lazy-mode off -c 65536 -t 8 --cache-ram 8192 \
  --host 127.0.0.1 --port 18193 --no-webui -fa auto -lv 4 &
python3 archive/work/state-stage-per-device/probe/client.py 18193 /tmp/state-probe-src.txt 15500

# the speculator arm (multi-row output reads + the draft's KV ingest)
HIP_VISIBLE_DEVICES=0,2 ./build-rocm/bin/llama-cli -m /llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  -md /llm/models/Qwen3.6/35B-A3B/Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf -sm tensor -ngl 99 \
  -p "Write a short paragraph about the sea. Be concise." -n 32 --seed 42 --temp 0 --single-turn \
  --no-display-prompt -lv 3          # -lv 3 shows `draft acceptance`; a TEXT arm takes NO -lv

# text hash of a llama-cli arm (never a naive sed slice)
python3 scripts/extract-generated.py <log>
```

Rules that already bit (the detail is in `INVARIANTS.md` r379-wip): **`-lv` per arm** — a text/hash arm takes none, a
census arm takes **`-lv 4`** (in `llama-bench` it takes **`-v`**), `-lv 3` is the trap; **export `LLAMA_STATE_TIMING`**
for the gate or its logs carry no census; **pin `HIP_VISIBLE_DEVICES`** (`0,2` the x8 pair, `0,1,2` three) or the
iGPU is enumerated and the load aborts; never run benchmarks in parallel; never compare `wall` across processes; never
point a large gate artifact at `/tmp` (tmpfs).

## 10. Definition of done for the review + promotion session

* The review's findings reported **to the maintainer before any commit**, with a decision recorded per finding
  (`AGENTS.md`: report findings before shipping).
* The block decision taken (09 + 12, and where the census hunk goes — 12 or 14).
* The ladder in §6.2 green on the re-based tree, and the four text oracles unchanged.
* The doc debts in §6.3 paid in the same change, `CONTRIBUTORS.md` decided, the PR #375 reply sent.
* `release.json`, `patches/` and the tests regenerated through the normal flow, and the release cut (`fork-refresh`,
  container images via the worker) if a release is being cut.
* The switch's deletion is a **later** step (one release after), recorded as a `TODO` row — not part of this promotion.

## 11. The review round (2026-11-29) — what the review found, and what was fixed

The code review of §4 was run on the §2 artifact, and **sixteen findings were closed by changing the code** (the
maintainer's instruction: prefer fixing the code over documenting an inconsistency).  They are recorded in
`WORKLOG.md` 261129.001-002 and the artifact was re-cut: 24 files, +1565 −196, sha256
`f411d816484d05981a0f86f3995072a9dab1a8ee053aa28c54e30b3f51d3274f`, tree `c113e2cc6…` -- which is
**exactly the tree the promoted 19-block chain produces**, so the artifact and the delivery are the same bytes.

**The one real defect the review's new oracle case found.**  `ggml_backend_meta_buffer_set_tensor`'s whole-row
sub-window passed the plan's `dst_off` straight to `data + p.dst_off`, but a plan's destination offsets are relative
to **the window it was asked about** (`pos`), not to the caller's `offset`.  A window that begins mid-row therefore
read (and wrote) the wrong rows: `data + p.dst_off` instead of `data + (pos - offset) + p.dst_off`.  It is invisible on
every row-aligned window — which is every window a state copy produces, so no gate, no arm and no campaign step could
see it — and it was caught the first time the write oracle ran a mid-row fused window.  Fixed, and the case that
holds it is `axis0-segments-midrow-{2,3}d`, which is also the only coverage the fused tail zero-fill has ever had
(`INVARIANTS.md` r379 261129.001).

The rest, in the order they mattered:

* `state_stage_dev_begin` now resolves every slice's **reader before allocating**, so a declining shape (`-nkvo`, any
  mixed-buffer flush) no longer pins a set it will not use — `-nkvo` under `-sm tensor` was paying ~2x the pinned
  state for a path it declined;
* `LLAMA_STATE_DEV_CHECK` removed (step-4 scaffolding; it checked only the reading device, never the MIRRORED fan-out,
  so it was strictly weaker than the gates);
* the oracle's overlap check was dead (`over` computed, never compared), so "tiles the window exactly once" was only
  coverage; it now requires `over == 0`, and the `WRITE-FAIL` label (a 5th argument to a 4-slot format) now prints;
* `ggml_backend_meta_split_reader()` declines instead of returning a null slice; the `PER_DEVICE` abort keeps the
  caller's name; `per-row copies expected N` counts copies, not pieces; the census indexes the region vector in
  bounds; the one decline warning is per CONTEXT; the restore's mirrored fan-out no longer aliases its in/out
  backend argument; `-Wsign-compare` fixed; the `data - offset` pointer-before-object arithmetic is gone;
* the appended iface member is now **explicit in every buffer iface in the tree** (19 initializers, 15 files), which
  removes a `-Wmissing-field-initializers` warning class on every backend this delivery does not build;
* `-sm relaxed-tensor` engages the per-device stage (it is tensor-like) and had never been measured: it is now an arm
  (`-sm relaxed-tensor` on the x8 pair reads the *same* class profile as `-sm tensor` — `tight 48 + one-row 589 +
  strided 0`, 144 `arm=tight`, 0 per-row — with a restore-consistent text; its text differs from `-sm tensor` because
  that mode relaxes the MoE amax rescale, which is what it exists for);
* three findings were record errors rather than code: the `get_tensor_split_plan()` "returns false" check in §4.1
  (it returns a one-piece default, which is the safe contract), `memset_tensor`'s own segmented walk is still a
  geometry consumer (§7.6), and the `-sm layer` / `-nkvo` "untouched" claim needed the allocation-ordering fix above
  to be true for `-nkvo`'s footprint.

**Owed, and now measured:** the campaign gate ladder was re-run on the re-cut tree (see the promotion's WORKLOG
entry), including the plan oracle at **26/26** (the two new cases), `gate-state-pipe` at 0.37x / 0.43x with the
kill-switch control reading the r378 shape (1.56x, 1 760 per-row / 440 staged), and the four text oracles unchanged
(`05b1745d26b4` / `e87d5320af4b` x8 pair, `1a0016a842ef` on 3 devices, `a2731686e343` on 1 GPU).
