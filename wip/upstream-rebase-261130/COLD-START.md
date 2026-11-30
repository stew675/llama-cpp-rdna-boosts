# COLD-START — resume in five minutes

A new session, no memory of the last one.  Read in this order; do not skip to the commands.

1. [`README.md`](README.md) §0 — the directive (in substance).  **§0.1 is the direction rule:
   we ADD upstream, we do not REPLACE the delivery**; §0.2 is the guard that makes it mechanical.  Nothing below
   makes sense without it.
2. [`PROCEDURE.md`](PROCEDURE.md) §0 — the three questions for a conflict, and the `preserve.py` guard.
3. [`LEDGER.md`](LEDGER.md) — the first row that is not `DONE` is where you start.
4. [`DECISIONS.md`](DECISIONS.md) — **any `OPEN` entry at or before your stop point means STOP AND ASK**;
   there is nothing to do until the maintainer answers.
5. [`TRAPS.md`](TRAPS.md) Part 1 (merge mechanics) and Part 3 (the measured facts).  Parts 2 and 4 as needed.

---

## Where the ladder is right now (2026-11-30, session 5) — **`A160`-`A195` are carried; the next hop is `A196` = `0e4e925e8`, and it is a PORT into block 10's dispatcher, not a merge (T-45)**

**`A080`-`A195` are carried.**  `rebase-261130/carry` = **`1d60b5681`** (`A195`, tree `b4d88d65d`), clean, no
`MERGE_HEAD`; the last upstream commit carried is `6aad4c7ef`.  `A160` landed as `7d7198dd2`, and the eleven
hops after it (`A161`-`A181`) are one run: **four ports among eleven hops, every resolution
"delivery's mechanism + upstream's capability"** (conflicted files: `ggml-sycl/ggml-sycl.cpp` at `A169`,
`tests/test-backend-ops.cpp` at `A173`, `ggml-cuda/fattn.cu` at `A179`, `ggml-cuda/ggml-cuda.cu` +
`topk-moe.cu` at `A181`; `A161`-`A168`, `A170`-`A178`, `A180` were clean) — the two substantive ones are `A173` (upstream's
backend-aware `max_nmse_err` + `kda`/`n_slots` added *beside* the delivery's `K` and its no-arg tolerance in
both GDN test classes) and `A181` (upstream's norm-bias divisor ported into the delivery's **re-homed**
dispatcher `ggml-cuda-try-fuse.cu`, with the delivery's bit-exact norm reduction kept and only the denominator
widened).  `A179` is a fix the delivery needed as much as upstream did: the DKQ = 576 tile dispatch ABORTS for
a GQA ratio not divisible by 4, and upstream's guard turns that into "unsupported".

**Two things to know before the next session reads the diffs:**
* `A181`'s port means `args.norm_bias` is now set by `ggml_cuda_topk_moe_fusion` in `ggml-cuda-try-fuse.cu`
  (block 10's re-home), **not** in `ggml-cuda.cu` — that file keeps only the deleted inline copy's tombstone
  comment plus `ggml_backend_cuda_graph_optimize`'s ops list;
* `A179` leaves the delivery's final `return tile_kernel;` in the chooser: it is upstream's variable, and the
  rationale in the comment is the delivery's own 576 dispatch, not upstream's table.

**`A185` is the second re-home collapse, and it creates a standing obligation.**  Upstream moved the whole fusion
dispatcher out of `ggml-cuda.cu` into a new `fusion.cu`; this tree does **not** carry that file -- block 10's
`ggml-cuda-try-fuse.cu` is the one dispatcher (verified a pure move; the only upstream fusion name with no
counterpart, `ggml_cuda_match_moe_weighted_reduction`, is the delivery's own `moe_weighted_reduction_try_fuse`
arm).  **Therefore every later commit that edits `fusion.cu` is a PORT into `ggml-cuda-try-fuse.cu`** and
`git status` must be checked for that path every hop from here (`TRAPS.md` **T-45**).  `A189` was the mirror case
on a script: upstream deleted `gcn-cdna-vgpr-check.py` and the delivery's 22 renamed FA kernel names had to be
carried into its replacement `gcn-cdna-metrics.py`.

**`A182` is LANDED on the maintainer's word (2026-11-30).**  Its refusal takes the delivery's predicate
(`llm_split_mode_is_tensor_like()`), because `0300`'s `-sm relaxed-tensor` places the weights exactly as
`-sm tensor` and the strict equality would let it reach the abort the gate exists to prevent; the maintainer's
ruling is that the gate is **revisited when the new split-mode's own block decision (D108) is taken** — removed
or kept according to that choice.  `D108` therefore stays OPEN for its own question (refresh / retire / promote
`0300`), which the landing does not answer.  Precedent for the rest of the climb: an upstream refusal of a
*tensor-placement* kind takes the delivery's predicate; one that is genuinely about the plain-tensor rule `0300`
exists to relax keeps upstream's shape until that decision.

**`A183` is LANDED (D105 = option 1, the maintainer's "go").**  Upstream's typed-src1 mechanism is in whole (the
quantizers templated on `src_t`, `mul_mat_vec_f`'s `T_y`, `ggml_cuda_should_use_mmvf(type_src1, ..., mul_mat_id)`);
the delivery's F32-only arms **refuse** a BF16 src1 instead of reading it as floats: `ggml_cuda_mul_mat_q` asserts
it before the fused GLU path, both MMVF/MMVQ **fusion** predicates refuse it (so BF16 takes the plain kernel), and
`mul_mat_vec_f_vb` declines.  The `T_y` parameter is **appended after** the delivery's `gate_beta`/`sig_mul_add`
so existing instantiations keep their positions, and `mmvf_src1_ok()` is the one rule shared by the `mul_mat_id`
dispatch and `mul_mat_id_needs_sync`.  `LLAMA_MOE_AMAX_SKIP` is now catalogued (`DIAGNOSTIC.md` 36).

**NEXT ACTION — no OPEN entry blocks the next hop; the next one is a PORT, so budget for it:**

* **`A196` = `0e4e925e8`** (*CUDA: fuse the Inkling 2 short conv, depth mix, loop controller, L2 clip and situ
  chains*, ~1000 lines) adds **~608 lines of new fusion arms to upstream's `fusion.cu`**, plus a new
  `ggml-cuda/inkling2.cu`+`.cuh` (the kernels) and 113 lines in `norm.cu`.  The kernels and `norm.cu` land as
  upstream's; **the arms must be re-homed into `ggml-cuda-try-fuse.cu`'s dispatcher with the delivery's predicates
  and memory-range checks** (`ggml_cuda_check_fusion_memory_ranges`, the reader-count rule, `TRAPS.md` T-45).  `git`
  will try to resurrect `fusion.cu` as a new file: **do not take it.**  No delivery model is Inkling 2, so the
  instrument is the op matrix (`test-backend-ops -o L2_NORM`, the new fused-op cases in
  `tests/test-backend-ops.cpp` if any) plus the build -- and the arms deserve a read against the delivery's
  fusion-memory rule before they are enabled.
* Then `A197`-`A220` toward **`D106` = `a38695013` (ord 221)**, the fp8/nvfp4 quant scales (42 shared files), which
  is the next `OPEN` decision.

**`preserve.py` reminder (`TRAPS.md` T-43):** pass the **ladder position** as the after-upstream.  The ladder
position is now **`6aad4c7ef`**, so the next hop is

```
wip/upstream-rebase-261130/preserve.py --before b671865c7 4917ce1f4 --after 6aad4c7ef <new carry>
```

**Read `TRAPS.md` T-44 before believing a `LOST` line**: after a big upstream MOVE the tool can drop a name out of
the surface on *both* sides (measured at `A185`: `GGML_CUDA_ALLREDUCE` and `GGML_CUDA_GRAPH_CHUNK_SIZE` read LOST
while the tree still has both `getenv` lines at the same line numbers; the previous-position control reads
PASS 485/485).  Grep the tree first.

(the pairing that produced the last PASS; advance both sides as each hop lands).  What the two runs read:
**PASS** at `A160`, over the eleven-hop run, at `A182` and at `A183` (0 lost, 0 renamed) (0 lost; instances 13697/13697,
files 1949, `#define`s 162, options 13, env 485; the 876 pre-existing unreachable instances unchanged — **do
not remove them**, `TODO` #403 owns that and it is still gated on the climb finishing).

**Instruments this run used, so the next one does not pay for them again:** the whole-set build after every
union; `test-backend-ops -o GATED_DELTA_NET` and `-o GATED_DELTA_NET_CACHE_FUSION` (the A173 union, with the
new `n_slots`/GET_ROWS cases); `test-backend-ops -o TOPK_MOE`; `FLASH_ATTN_EXT -p hsk=576` **169/169** plus
`support` mode for A179's refusal; the H0 text arms `1c5d32ac537d` (4B, 1 GPU) and `627b2ebd7792` (35B-A3B
`-ncmoe 24`, 2 GPUs) re-read at the end of the run; `check-gpu-faults.sh` clean.

**Branch and state block for a cold session (verified at session-5 close):** `master` = `81a22ceb7` (pristine,
never commit on it) · `rebase-261130/carry` = `1d60b5681` (tree `b4d88d65d`), clean, no `MERGE_HEAD` ·
`rebase-261130/d104-port` is **reset to `f233a3137`** (the D104 port merge, an ancestor of `carry`): it is no longer
the ladder's tip, it only staged that port, and the `A160` merge that briefly sat on it is in `carry`'s history ·
`rebase-261130/recut` = `aa463c85b` (hop 2's re-cut, stale **by design** — the next re-cut is the next `B`, D110) ·
`release.json` = `v18-d35dc4d9e-r385`, base `d35dc4d9e`, tip `7f4b20cc...`, tree `2026bee3d` (**UNCHANGED**: `patches/`
and `release.json` move only at the next B) · `build-rocm` present and green at the tip · H0 references
`1c5d32ac537d` (4B Q8_0, 1 GPU, `-sm layer`) and `627b2ebd7792` (35B-A3B Q8_0, `-ncmoe 24`, 2 GPUs) · FA material
for any future comparison: `~/.cache/rdna-boosts/gates/a159/fa134-baseline-2ab780e9b.txt`,
`fa-correctness-baseline-2ab780e9b.txt`, `fa-perf-baseline-2ab780e9b.csv`.

If `git status --short` shows unmerged paths, a `MERGE_HEAD` or an `am` in flight, stop and repair first
(`git reset --hard <tip>` is the safe one — `TRAPS.md` T-5).

**Do not re-ask, they are settled:** D110, D102, D103, D104 (both rulings bind: the 134-shape A/B is accepted
as measured — `TODO` #403 owns the q8_0 follow-up and it is **not** re-litigated inside a hop — and
`preserve.py` judges function + reachability, so a RENAMED line is proved reachable, a LOST line is a stop and
an UNREACHABLE line is dead weight for #403), the `optional/` re-cut at every hop, and the docs convention
(decisions recorded in substance, never quoted).

## Where the ladder was at the end of the hop-1 carry session (2026-11-30, superseded by the section above)

`rebase-261130/carry` = **`bdb21c448`** = ord **`A073`** (`239242322` `ggml: compact bias on the existing
FLASH_ATTN_EXT`), tree `ebe249334` — the campaign's first structural stop, **resolved by decision D101 = option A**
(the fork's `FLASH_ATTN_EXT` slots moved to `src[8..10]`, `GGML_MAX_SRC` 10 -> 12, upstream's bias keeps
`src[6..7]`).  **Next action: Phase B, the re-cut at `P` = `239242322`** — the method and the ownership map are in
`LEDGER.md` §"B1 — the re-cut, how far the probe got"; the probe was aborted cleanly, so `rebase-261130/recut`
does not exist and nothing is half-applied.
`A001`-`A072` are carried and green (72 merges, 10 of them ports; `preserve.py` **PASS**, a per-merge line-level
check **PASS**, `llama-cli`/`llama-bench` build at A072).  **`A073` (`239242322`, FA compact bias) is the first
structural stop: D101 is OPEN and the ladder is stopped there** — the collision was probed and aborted, its shape
is in `DECISIONS.md` D101 ("the STOP, characterised") and the ledger's `A073` row.  No `recut` branch exists yet
and nothing is half-resolved.  Do not climb past A073 until the maintainer answers D101.

---

## The 30-second state check

```bash
cd ~/llama.cpp
git log --oneline -1 master                       # the pinned snapshot (81a22ceb7 at campaign start)
git log --oneline -1 rebase-261130/carry          # the climb's tip (2ab780e9b = A158; A159 is the D104 port)
git rev-parse rebase-261130/carry^{tree}          # a45c998f1 (NOT release.json.tree: an A-only section moves no patch)
git log --oneline -1 rebase-261130/d104-port       # the D104 port's tip (S3b = d4f65d6d0; carry is untouched)
jq -r '.release,.base,.tip,.tree' ~/llama-cpp-rdna-boosts/release.json   # v18-d35dc4d9e-r385 / d35dc4d9e / 7f4b20cca / 2026bee3d
cd ~/llama-cpp-rdna-boosts
git log --oneline -1                             # the delivery repo's record commit (261130.025)
./wip/upstream-rebase-261130/scope.sh             # ~5 min; re-measures the surface, rewrites the TSVs
```

If `master` moved since the ledger's last entry: `git merge --ff-only origin/master`, re-run `scope.sh`,
append the new tail to `SCOPE.md` §4, and keep climbing — the ladder is **ordinal**-based, so new commits are
simply more `A` steps at the end.

If `carry`'s tree does **not** match the ledger's recorded tree, the last session left a half-resolved state:

```bash
git status --short          # any unmerged path or a MERGE_HEAD means: finish it or reset it, never leave it
git rev-parse -q --verify MERGE_HEAD && echo "a merge is in progress"
```

---

## The commands, in one block

```bash
# --- Phase A: carry one upstream commit -------------------------------------
cd ~/llama.cpp && git checkout rebase-261130/carry
next=$(git rev-list --reverse --no-merges master ^rebase-261130/carry | head -1)
git log --oneline -1 "$next"                      # confirm it is the next ordinal in CONFLICT-MAP.tsv
git merge --no-ff --no-edit "$next"
#   clean        -> ledger row CLEAN, next commit
#   mechanical   -> resolve by UNION / delivery+capability (PROCEDURE §0), commit, ledger row PORT
#   structural   -> resolve by hand (that resolution is the oracle), commit, ledger row STOP, go to B

# --- Phase B: re-cut at the stop commit P -----------------------------------
T=$(git rev-parse rebase-261130/carry^{tree}); P=$(git rev-parse rebase-261130/carry)
git checkout -B rebase-261130/recut "$P"
for f in ~/llama-cpp-rdna-boosts/patches/*.patch; do
  GIT_EDITOR=true git am -3 "$f" || break         # resolve, git add, GIT_EDITOR=true git am --continue
done
test "$(git rev-parse HEAD^{tree})" = "$T" && echo "TREE ORACLE OK" || echo "TREE ORACLE MISMATCH"
python3 ~/llama-cpp-rdna-boosts/scripts/check-block-closure.py    # must print 0

# --- Phase C: artifacts, guard, validate, commit ---------------------------
cd ~/llama-cpp-rdna-boosts
./wip/upstream-rebase-261130/preserve.py --before <up_before> <carry_before> --after <P> rebase-261130/recut
scripts/make-patches.sh && scripts/make-release.sh && scripts/validate-set.sh
git add -A && git commit -m "rebase hop <n>: re-cut at <P> ..."
cd ~/llama.cpp && git checkout rebase-261130/carry && git reset --hard rebase-261130/recut
```

(Phase C's `git reset --hard` is safe and expected: the recut tree **is** `T`, only the ancestry moves.)

---

## Things that will make you think something is broken when it is not

| symptom | truth |
|---|---|
| `master`'s tip is dated 2026-11-30 but the delivery's `rdna-boosts` branch looks months old | the fork's commits are stamped from their author dates by design (`AGENTS.md` → Pushing policy trap (d)) |
| a pristine (no-delivery) build hangs on its first GPU compute | the VMM/address-reserve path the delivery reverts; build it with `-DGGML_HIP_NO_VMM=ON` (T-13) |
| a multi-device arm aborts at load with `ROCm error: invalid kernel file` | an unpinned `HIP_VISIBLE_DEVICES` picked up the iGPU (T-21) |
| the width probe reads FAIL | a known, un-owned, hoisted defect — not necessarily your hop (T-39a) |
| an IQ3_S / UD-quant prefill aborts | the known MMB dense-prefill defect `TODO` #397, not a re-base regression (T-38) |
| `preserve.py` reports a lost env var / file / `#define` | **that is a replacement.**  Revert the resolution; do not `--accept` it without a decision (D100) |
| `git am -3` stops on `0000` | expected: the strict apply cannot match on a moved base.  `-3` is the path |
| a block "applies but the tree disagrees" | the hunk landed in the wrong layer; fix with `git rebase -i` on the 19-commit chain, never by editing a patch file |

---

## Where the campaign's own history lives

* `LEDGER.md` — every step, with the preserved/gates verdicts.
* `DECISIONS.md` — the register; `OPEN` = a stop.
* `SCOPE.md` §4 — the snapshot's tail, appended whenever `master` moves.
* `WORKLOG.md` (delivery repo) — the dated record; this campaign's entries are `261130.003` onward.
* `wip/upstream-rebase-261129/` — the abandoned campaign.  **Read it for its traps only**
  (distilled into `TRAPS.md`); do not follow its method, and do not treat its rung numbers as a comparison
  (its base is 22 commits behind this campaign's snapshot, `TRAPS.md` T-42).
