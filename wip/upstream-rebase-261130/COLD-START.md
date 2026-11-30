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

## Where the ladder is right now (2026-11-30, session 6) — **`A196`-`A218` are carried; the ladder is STOPPED at `A219` on `D111` (OPEN)**

**`A196`-`A218` are carried.**  `rebase-261130/carry` = **`0ff50c854`** (`A218`), rebuilt and green, no `MERGE_HEAD`;
the last upstream commit carried is `2a8bf0f59`.  Two of the 23 hops were large ports and the rest were clean:

* **`A196`** (`0e4e925e8`, the Inkling 2 chain fusions) is the T-45 port: its 608 lines of fusion arms were re-homed
  **byte-identically** into `ggml-cuda-try-fuse.cu` (block 10's dispatcher) behind the four ordering-critical
  early-outs, with `inkling2.cu`/`inkling2.cuh` and the `l2_clip` kernel landing exactly as upstream wrote them.
  Non-vacuity was proved with a temporary probe (16/4/70/22/4 launches, one per registered case) before it was
  removed -- `test-backend-ops`' `OK` alone is the shape of a vacuous result.
* **`A204`** (`2a335259c`, FA with indexed bias) is the hard port: upstream's mechanism re-expressed inside the
  delivery's FA stack (every delivery operand appended after upstream's, the mask+bias taken at the delivery's own
  site so it is applied **once**, `fattn_normalize` inside the KV-chunk partial structure, the native arm and the
  padded GQA-6 fold kept).  **Read `TODO` #404 and D111 before touching FA again**: a biased op is forced onto the
  **F16-staged tile pair** (`ggml_cuda_fattn_tile_type_op`, used by the dispatcher *and* the node's scratch sizing)
  because the delivery's **native** q8_0/q4_0/bf16 tile read reads **NaN** for a biased op -- and the first cut of
  that fix (forcing staging without the matching scratch predicate) wrote past an unreserved scratch and faulted.

**`A219` = `7b74cb92d` is STOPPED (`D111` OPEN, the maintainer's decision).**  Upstream's in-place recurrent-state
read merges cleanly and builds, and the 4B dense arm is unchanged, but the **35B-A3B (GDN hybrid + MoE) H0 arm
regresses from `627b2ebd7792` to degenerate text** (`4299d0132d2d`).  The delivery's GDN `-> cpy` cache fusion is
excluded by its own kill switch (`GGML_CUDA_DISABLE_GDN_CPY=1` reads the same text), and `get_rs_in_place()` already
refuses the in-place read on every snapshot/`rs_z`/extra-state/moved-cell shape -- so the suspect is the delivery's
own chunked-GDN state read (upstream carries the equivalent RWKV "read the old state before overwriting" fix; this
tree has no such guard).  `DECISIONS.md` D111 characterises it and lists the three resolutions (guard / fix / defer).
**The A219 attempt is preserved on `rebase-261130/a219-try` = `8ec4700e2`** -- nothing is half-merged, and `carry` is
green.

**The maintainer chose option (b) -- "fix it properly" -- and the session that took it MEASURED the candidates:
none of them is a kernel guard.**  `GGML_CUDA_GDN_CHUNKED=0`, `GGML_CUDA_GDN_CHUNKED_BF16=0`, `LLAMA_RS_REPLAY=1` and
`GGML_CUDA_DISABLE_GDN_CPY=1` all still read the degenerate text, so the chunked-GDN kernel is **not** the mechanism;
forcing `in_place = false` ABORTS (a path that never existed before the hop), restoring the pre-hop reader under
`!in_place` still moves the text, and default-initialising `rs_in_place`/`s_copy_rows` does not help either.  What is
left is the hop's **graph-reuse integration** -- the five `can_reuse` conditions that compare `inp->rs_in_place`
against a live `get_rs_in_place()` -- plus its `build_rs_inp_impl`/`build_rs` restructure against the delivery's
hybrid builder and snapshot engine.  `D111` records all four exclusions: the work is a focused *port* of that
integration (read those functions together, scope an `LLAMA_RS_IN_PLACE` arm to the shapes it can prove), not a
kernel change.  If it is deferred instead, `A220` (`15fcfc735`) follows and the next stop is **`D106` =
`a38695013` (ord 221)**.

**`preserve.py`** (`TRAPS.md` T-43/T-44 -- pass the ladder position, never `master`'s tip):

```
wip/upstream-rebase-261130/preserve.py --before 6aad4c7ef 1d60b5681 --after 2a8bf0f59 0ff50c854   # the A196-A218 window
```

(the pairing this session last read: **PASS**, 0 lost, 0 renamed; instances 13697/13697, files 1949, `#define`s 162,
options 13, env 483/483; the 876 pre-existing unreachable instances are unchanged -- **do not remove them**,
`TODO` #403 owns that and it is gated on the climb finishing).  A one-hop pairing at the next hop is
`--before 2a8bf0f59 0ff50c854 --after <that commit> <new carry>`.

**Instruments this session spent (do not re-pay for them):** the whole-set build after every union;
`test-backend-ops -o FLASH_ATTN_EXT` **7666 OK / 0 FAIL** (the biased-op matrix is the new part; 2392 "not supported"
are the kv_rows+bias cases the chooser refuses and shapes no type pair compiles); `-o GATED_DELTA_NET`,
`-o GATED_DELTA_NET_CACHE_FUSION`, `-o L2_NORM`/`L2_CLIP`/`SITU`/`SHORT_CONV`/`DEPTH_MIX`/`LOOP_CTRL`,
`-o MUL_MAT_FUSION`; `gate-prefill-logits.sh` **mean KLD -0.000000 / same-top-p 100.000 %** (35B-A3B Q8_0,
`--device 0,1,2 --sm tensor`); `check-shlib-symbols.sh` **29/29**; the H0 text arms
**`1c5d32ac537d`** (4B Q8_0, 1 GPU, `-sm layer`) and **`627b2ebd7792`** (35B-A3B Q8_0, `-ncmoe 24`, 2 GPUs,
`-sm layer`); `check-gpu-faults.sh` clean over the final runs (the three journal page faults in this session's window
are the pre-fixup aborted FA runs used to characterise `TODO` #404 -- nothing after them faults).

**Branch and state block for a cold session (verified at session-6 close):** `master` = `81a22ceb7` (pristine, never
commit on it) · `rebase-261130/carry` = **`0ff50c854`** (`A218`), green · `rebase-261130/a219-try` = **`8ec4700e2`**
(the stopped `A219` attempt, preserved for D111) · `rebase-261130/d104-port` = `f233a3137` (the D104 port merge, an
ancestor of `carry`) · `rebase-261130/recut` = `aa463c85b` (hop 2's re-cut, stale **by design** -- the next re-cut is
the next `B`, D110) · `release.json` = `v18-d35dc4d9e-r385`, base `d35dc4d9e`, tip `7f4b20cc...`, tree `2026bee3d`
(**UNCHANGED**: `patches/` and `release.json` move only at the next B) · `build-rocm` present and green at
`0ff50c854`.

If `git status --short` shows unmerged paths, a `MERGE_HEAD` or an `am` in flight, stop and repair first
(`git reset --hard <tip>` is the safe one -- `TRAPS.md` T-5).

**Do not re-ask, they are settled:** D110, D102, D103, D104 (both rulings bind: the 134-shape A/B is accepted as
measured -- `TODO` #403 owns the q8_0 follow-up -- and `preserve.py` judges function + reachability), D105 (option 1,
landed), the `optional/` re-cut at every hop, and the docs convention (decisions recorded in substance, never
quoted).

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
