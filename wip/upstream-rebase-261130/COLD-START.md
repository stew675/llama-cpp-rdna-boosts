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

## Where the ladder is right now (2026-11-30) — **D104 is LANDED; `carry` = `f233a3137` = `A159`, and the next step is the ladder's `A160`**

**`A080`-`A159` are carried.**  `rebase-261130/carry` = **`f233a3137`** (`A159`, tree **`a460fb0eb`**), clean, no
`MERGE_HEAD`.  `A159` is `94a1e4b72` (*CUDA: refactor & deduplicate FA data loading*), landed as **D104 option 1**
after a six-commit port on `rebase-261130/d104-port`: the merge's tree IS that port's verified tree, byte for byte.

**Read [`D104-PORT.md`](D104-PORT.md) before touching any FlashAttention file.**  It carries the per-mechanism
checklist (which of C1-C6 / T1-T5 / M1-M6 / D1-D4 / B1-B4 landed where), the measured build cost of the typed
instances, the loader-matrix layout, and the port's two traps.

**What the port measured, in one line each:** the `all` build green; `check-shlib-symbols.sh` 24/24; the
**7581-case `FLASH_ATTN_EXT` matrix 7583 OK / 0 FAIL** (it found three real defects, all fixed in `3e234b35a`);
`gate-prefill-logits.sh` **0.000000 KLD / 100 % top-p**; the H0 text arms `1c5d32ac537d` and `627b2ebd7792`;
`check-gpu-faults.sh` clean; `preserve.py` **PASS** (0 lost, 265 renames each proved reachable).

**Two things are OWED and recorded, not open questions** (`DECISIONS.md` D104 "LANDED"):

* the 134-shape FA A/B is not neutral — 58 shapes faster, 6 slower, the two coherent losses being q8_0 prefill at
  hsk 256 GQA 8 (1.10x / 1.08x).  The maintainer accepted it as measured (option C); the follow-up campaign is
  **`TODO` #403**, and its first step is a same-day control build.  **Do not re-measure it inside a hop.**
* `preserve.py` now judges FUNCTION, and proves a rename reachable at both points (a rename nothing can select is
  LOST; a kernel never reachable at either point is dead weight to REMOVE).  It found two such sets — 12 `f8_e4m3`
  tile instances and 864 mixed tile pairs — both recorded in `TODO` #403 for removal, which needs a generator +
  CMake change and is asked before it is cut.  **Do not remove the `f8_e4m3` ones during the climb**: a commit still
  ahead references `f8_e4m3`, so today's reachability verdict is not the final tree's (`TODO` #403 says so).

**NEXT ACTION — the ladder resumes: `A160`**, i.e. the next upstream commit after `94a1e4b72` on the pinned
snapshot.  `DECISIONS.md` has **D105 OPEN** (ord 183, BF16 `src1` into F32-only delivery kernels), so a hop will
reach it soon: **an `OPEN` entry at or before the stop point means stop and ask.**  The next `B` (the re-cut) also
still owes the `patches/FILE-SET-RETIREMENTS.tsv` rows the port left (the 261 old instance-file names, emitted
mechanically from the old/new generator output, and upstream's 21 typed f16-f16 mma instance files) plus the
`GGML_SCHED_EVENTS` row from D103 and the 512-head build-order hoist row.

**Do not re-ask, they are settled:** D110 (the revision advances per hop), the `optional/` re-cut at every hop, D102
(the snapshot engine stays live; the replay port is `TODO` #401), D103 (retire `GGML_SCHED_EVENTS`, keep the
`pipeline_parallel` bracket), D104 (option 1, typed instances for both families, land as measured) and the docs
convention (decisions recorded in substance, never quoted).

**`preserve.py` reminder (`TRAPS.md` T-43):** pass the **ladder position** as the after-upstream, never `master`'s
tip.  **The ladder position is now `94a1e4b72`** (it was `c94333133` while `A159` was in flight), so the next hop is

```
wip/upstream-rebase-261130/preserve.py --before 94a1e4b72 f233a3137 --after 94a1e4b72 <new carry>
```

and the pairing advances with every hop that lands.  Its verdict semantics changed at this landing: a `RENAMED`
line has been PROVED reachable, a `LOST` line is a stop, and an `UNREACHABLE` line is dead weight to remove (see
`preserve.py`'s docstring and `DECISIONS.md` D104 "LANDED").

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
