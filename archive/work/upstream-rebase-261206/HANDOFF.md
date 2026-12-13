# HANDOFF — read this first in a new session

**Rewritten at the end of every session.**  If this file and `LEDGER.md` disagree, the ledger wins and this file is
stale — fix it before starting.

---

## 0. The one-line state

**ALL FOUR CLOSEOUT ROWS ARE CLOSED AND THE RELEASE IS PREPARED — IT IS STOPPED FOR THE MAINTAINER'S GO-AHEAD.**
`#446` (the mask-less many-query WMMA blocker) was repaired at r450: the defect was block `0004`'s `VKQ_C` bound, which
used `DV` where the loops that index it iterate to `DVp = GGML_PAD(DV, 16)` — an out-of-bounds accumulator at every
`hsk % 16 == 8` head on RDNA3, right on RDNA4.  The op matrix is now green on **all three arches** with the dispatch
untouched (no restriction, no head exclusion, no TILE fallback, D209's ruling), the canonical prefill-logit point is
bit-identical and the 4.4-4.6x op-level win is retained (`INVARIANTS.md` r450, `WORKLOG.md` 261207.017,
`HANDOVER-RDNA3-MASKLESS-WMMA.md` §9 for the numbers).  **The final tree is `a82e836ba`, the deterministic tip
`6e5dcba03`, and `release.json` reads `v18-8e821c729-r450`** (the maintainer: r450 is the release promotion number for
this re-base; the intermediate r443..r449 step numbers are not the release).  Do not tag, do not push the fork, do not
publish an image — §2 is the release stop.



**The 261206 re-base is COMPLETE and the release is PREPARED but STOPPED: 169/169 upstream commits carried, the set
re-cut at `8e821c729` and accepted on tree equality, `TODO` #444 and `TODO` #453 repaired on the maintainer's orders,
the MTP draft vocabulary re-landed as a three-way option in the blocks (r447, `DECISIONS.md` D207 AMENDED), the
whole-release ladder green on the final tree, `fork-refresh.sh --build --gates` green WITHOUT `--push`.**  **Nothing is
tagged, nothing was pushed to the fork, no container image was published** — that is the pause contract (§2).  ONE
FIX ORDER remains (`TODO` #450 / D206, the `share split` criterion); it is §4 and it is the next session's work.

| | |
|---|---|
| **the cut** | base **`8e821c729`** (base tree `746e9b3cf33c7fad20f3edc973d054c0e70f936f`), default tree **`a82e836ba6ee12be3e134320675832df06c355f5`**, deterministic tip **`6e5dcba036e9d807533fd851ca335fb1a47d760c`**, 18 official `0000`-`0017` + temporary `0300`, 2 optional |
| **`release.json`** | written by `make-release.sh`; `release` reads **`v18-8e821c729-r450`** — the maintainer's ruling (2026-12-07): r450 is the promotion number for this re-base, and the intermediate r443..r449 step numbers are not the release |
| **optional artifacts** | re-cut on the new default tree: `0100` alone `c8546ece1a3c59beb8b0de9b4f282458f3dbd0e8`, `0101` alone `e7c66a9729ca4bea1eece90384700466175cfe3d`, cumulative `4e861bb6f3d555014cffc965938813f9c81c6a5d`; both apply **strictly** (`validate-set`), and gate 47 builds the cumulative tree |
| **branches in `~/llama.cpp`** | `rebase-261206/set` = the re-cut 19-block chain (tree `a82e836ba`; `mtpv-455` is the pre-fold working commit of the r447 re-land, the audit trail) · `rebase-261206/carry` = the carry chain **plus** the #444 fix and the #453 fix as their own commits (`568dcddaf`, **same tree**) · `rebase-261206/up` = `8e821c729` · `rebase-261206/det` = the superseded r444 chain · `recut-backup` = the first rebase pass (audit trail) · `xc-453-hold` = the cross-arch carrier commit (tree `3f0c644c`) · `xc-tip-453` = the deterministic tip `1f72a2987`, fetched in for gate 47 · `tmpfix` = the amended block `0004` (`ea53b6db6`, the r450 fold-in) · `opt0100`/`opt0101`/`optcum` = the optional artifacts re-created on the new tip, and the fresh clone `~/xc446-det` supplied the deterministic tip `6e5dcba03`, fetched into `~/llama.cpp` for gate 47 · `rdna-boosts` = the fork branch `fork-refresh` re-cut (tip `5a982b991`, **stale until §2 runs**) |
| **records of this cut** | `WORKLOG.md` **261207.017** (r450, the `#446` repair — the current tree), **261207.004** (the re-cut), **261207.006** (`#444`), **261207.008** (`#453`) and **261207.009** (r447, the MTP draft vocabulary); `LEDGER.md` -> *The re-cut — 2026-12-07, DONE*, *The #444 repair* and *The `#453` repair*; `patches/README.md` -> *The 261206 re-base re-cut* (two fold-in rows); `INVARIANTS.md` **r445** / **r446**; five D207 + four `#444`-adjacent rows in `patches/FILE-SET-RETIREMENTS.tsv`; `upstream/graph-replay-src-type/` (`TODO` #454) |

## 1. What is DONE — do not re-buy it (rule 0: a PASS is a fact about a TREE)

`scripts/gate-evidence.sh show --tree a82e836ba6ee12be3e134320675832df06c355f5` is the authoritative list for the
**current** tree (r450: `fa-opmatrix` on ALL THREE arches, coherence, cross-arch-text, `gate-prefill-logits`, `gate-spec-purity`, `gate-optional-build`, `validate-set`, `check-gen-docs`, `check-shlib-symbols`); the rows below are those of the tree it replaced (`dd37bd234`), and `--tree 78c2187e68a9353b2e004353569a87077ff6421d` for the tree it replaced.  On the current tree:
`validate-set` (strict 19/19 → `3f0c644c`, both optional strict, rung file-sets 0 unexplained, credit 0 debt, closure /
block-syntax at r444 parity, system-symbol closure OK), `coherence` **`1c5d32ac537d`**, `gate-prefill-logits`
**0.000000 / 100.000 %** (against the same base), `cross-arch-text` **`aa6691ba9089`** (gfx1100 + gfx1151, both boxes
rebuilt from this tree **in parallel**), `gate-optional-build` (cumulative optional tree `524c59fd`), `check-shlib-symbols`
24/24, `check-gen-docs`, `test-backend-ops-mul-mat-id` **PASS 1506/1506 x3 with graphs ON** (the `#453` gate) plus its
f8_e4m3 arm 111/111 x3, and `fa-opmatrix` 7760/7760 per backend.

On the **previous** tree (`78c2187e`, identical code except the `#453` guard): `test-llama-archs-fixtures` (all
**nine** arches), `gate-fused-probe-splits` (**PASS** — fixture ladder *and* seven server arms), `gate-hc-base-copy`,
`test-backend-ops-f8-mul-mat` 4/4, `gate-mixed-kv` **12/12**, `check-gpu-faults`; and `test-backend-ops-mul-mat-id`
**REPORTED** there (no abort; only `#453`'s four value failures) — that verdict is superseded by the PASS above.

Also done earlier on the identical-code tree (carried over, they are not re-bought): **MTP four-axis** at `-n 3000`
on Qwen3.8-27B Q8_0 (acceptance `0.55041/0.81569/0.90309/0.99200`, draft-mtp >= none on all four axes, prose
`plain == draft-mtp` `e0b8d95648be`), `fa-opmatrix` 7760/7760, `ADD_ID` 73/73, `gate-gather-mask` 10/10,
`gate-host-pool` 61/61, `gate-gdn-epi`, `check-gen-docs`, `check-offline-tests` **REPORTED** (the delivery's four
tests green, four arms exempt for packages this box lacks, ONE red = `TODO` #414 — assessed **NOT a release
blocker**).

## 2. THE RELEASE STOP — the commands an explicit go-ahead runs

```bash
cd ~/llama-cpp-rdna-boosts
scripts/make-release.sh --release v18-8e821c729-r450     # already written by r450's make-release.sh --regenerate only
scripts/fork-refresh.sh --push                            # PERSONAL fork only (git@github.com:stew675/llama.cpp.git)
gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha   # must equal release.json.tip
git tag -a v18-8e821c729-r<NNN> -m "rdna-boosts v18 at 8e821c729" && git push origin v18-8e821c729-r<NNN>
# then, after the worker watcher on radiance reports the tag:
scripts/build-containers.sh --verify-only                 # exit 1 = a tag missing or still on the previous release
```

Never push to upstream `ggml-org/llama.cpp`; never run the full two-line image build on this box.

## 3. Verify the state in two minutes

```bash
cd ~/llama.cpp && git status --short | wc -l && git rev-parse rebase-261206/set^{tree}   # 0, a82e836ba…
git rev-parse rebase-261206/carry^{tree}                                                # same tree
cd ~/llama-cpp-rdna-boosts && python3 -c "import json;r=json.load(open('release.json'));print(r['base'],r['tree'],r['tip'])"
scripts/gate-evidence.sh show --tree a82e836ba6ee12be3e134320675832df06c355f5
scripts/validate-set.sh | tail -3                                                        # ~6 min, PASS
```

**The r447 option has a fixture** (`~/.cache/rdna-boosts/fixtures/qwen35-4b-d2t.gguf`, ~1 GiB, rebuilt by
`archive/work/spec-draft-mtp-vocab-relaunch/make-d2t-fixture.py` from the stock 4B): an MTP-ONLY draft file with a trimmed
`output.weight` + a `d2t` table whose row `j` is token `j + 1000`.  Use it as
`llama-cli -m <stock 4B> -md <fixture> --spec-type draft-mtp [-lv 4]`; the arms and their verdicts are
`WORKLOG.md` 261207.009.  `-sm layer`/one device for the `d2t`-only arm — under `-sm tensor` upstream's own `d2t`
scatter aborts in the meta backend (below).

## 4. THE REMAINING SCOPE — one decision (D209), then the release stop

**ALL FOUR ROWS ARE CLOSED (2026-12-07).**  `#446` is CLOSED at r450: the RDNA3 `VKQ_C` accumulator count is `DVp`, the
mask-less many-query launch is numerically correct on gfx1201, gfx1100 and gfx1151, and the op matrix on all three
arches is the recorded acceptance (`WORKLOG.md` 261207.017, `INVARIANTS.md` r450).  One consequence is left as a
SEPARATE decision, not taken: the GQA rule's `Q->ne[0] != 40 && Q->ne[0] != 72` is now arithmetically unnecessary (a
probe that lifts it reads MMA_F16 and passes 3/3 on gfx1100), and lifting it moves masked prefill at those heads from
TILE to WMMA — a dispatch change that needs its own measurement and the maintainer's approval.

**`CLOSEOUT.md`** is the plan the session worked from and carries the per-row state.  As of 2026-12-07:
`TODO` **#450 / D206 CLOSED** (`WORKLOG.md` 261207.012 -- the criterion judged against the split's own fair share,
the arrival race discarded, 10/10 runs + the FAIR=0 control still red); **#449 CLOSED** (261207.013); **#445 CLOSED**
(261207.014 -- the delivery's fold is at prefill parity with the unfused chain and +3.6 % at decode, upstream's
`im2col` form is a 4.2-4.7 % prefill LOSS); **#446 CLOSED** (261207.017 -- the r450 `DVp` repair).  Also paid: the r447
owed arms (MTP four-axis, the FA op matrix, the cross-arch 9B text arm `aa6691ba9089` on all three arches,
`gate-spec-width-band`) and the two points that were owed -- `gate-prefill-logits.sh --ub 4` and `--ub 1` are RECORDED
from the r450 green tree (budgeted ch16 / ch4), and the canonical point is **0.000000**.

**The D209 work order is DONE** (`HANDOVER-RDNA3-MASKLESS-WMMA.md` §9 has the outcome and the numbers): the fix is in
block `0004` (the `VKQ_C` bound, plus a `static_assert`), the op matrix is green on gfx1201, gfx1100 and gfx1151, and
the dispatch is unchanged in spirit (no restriction, no head exclusion, no TILE fallback).  The ONE thing left is a
decision, not work: the GQA rule's `Q->ne[0] != 40 && Q->ne[0] != 72` name exclusion is now arithmetically unnecessary
(a probe that lifts it reads `MMA_F16` and passes 3/3 on gfx1100), and lifting it is a dispatch change that needs its own
measurement and the maintainer's approval.  Everything else is the release stop in §2.

### The four rows as they were handed over (for the record)


**`CLOSEOUT.md` is the plan for what is left**: `TODO` #450 (the `share split` criterion), #446 (the mask-less
many-query WMMA numeric arm), #449 (the model-load arm for a `capability` narrowing) and #445 (the qwen4Exp PLE conv
two-form op-level A/B), each with its reproducer, its oracle, its block and its stop condition — plus the r447 gates
still owed on `a82e836ba` (both are now RECORDED from the green tree: `--ub 4` budgeted ch16 and `--ub 1` budgeted ch4).  `#454` is CLOSED (an upstream-PR candidate is recorded in `upstream/README.md`, never as a
`TODO` row: `WORKLOG.md` 261207.010).  The one fix ORDER below is unchanged as the maintainer's ruling; `CLOSEOUT.md`
adds the three rows the campaign also owes.

### The `TODO` #450 fix order (the maintainer's ruling is in the row)

1. **`TODO` #450 / `DECISIONS.md` D206 — option (b): repair the `gate-prefill-fairness.sh` `share split` criterion.**
   It is INTERMITTENT and reads a FALSE `10/13` (worst ratio 129.00) on a *correct* max-min split at the tail step.
   The measured mechanism: the failing mode's first step prints `id0 budget=2048` — one request arrived a whole
   2048-token window before the other, so the pair never re-syncs and the tail splits 917/1131, 516/1532, 4/516 —
   while the passing mode starts 1024/1024 and its tail is 4/4.  Both trees flip at the same ~40 % rate, so it is
   not a property of the code under test.  Repair the criterion to the invariant the gate claims to check (the
   split's own fair share + the tail step, not a 10/13 ratio), make `--self-test` reject the pre-fix criterion, and
   close D206 with the measurement.
   *Gate*: `scripts/gate-prefill-fairness.sh` (including `--self-test`) and `gate-prefill-duty.sh` on the dense, the
   `draft-mtp` and a streamed host-expert shape; the re-entry note in the row wants **10/10 consecutive runs** plus a
   `FAIR=0` control that **still fails**.

**Also closed: the r447 block amendment** (`DECISIONS.md` D207 AMENDED — `--spec-draft-mtp-vocab` ships beside
upstream's `d2t`, three-way precedence).  Records: `WORKLOG.md` 261207.009, `INVARIANTS.md` r447,
`patches/README.md`'s block notes, `ENVIRONMENT.md` §3 / `DIAGNOSTIC.md` §3.  Two findings it produced and did NOT fix:

* **Upstream's `d2t` MTP scatter aborts under this delivery's `-sm tensor`:**
  `ggml-backend-meta.cpp:1551 GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_1)`, at the draft context's
  `sched_reserve` — the scatter's 3-D `ggml_fill(1, n_vocab_full, n_outputs)` asks the meta backend for an axis-1
  split, which it refuses (the delivery's own subset scatter is 2-D and runs on the same split).  Pre-existing and
  upstream's code; nothing on this box had a `d2t` file to reach it with.  Workaround: `-sm layer` / one device.
  Not caused by r447 — arm A of its matrix is that path, unmodified.
* **A `d2t` file whose MTP block carries its own `nextn.shared_head_head`** would need the subset built from that head;
  today it is declined (the census says "declined; using the file's d2t draft-vocab trim").  No such file here.

**Closed earlier: `TODO` #453** (the graph replay identity now compares each source's TYPE; the full
`-o MUL_MAT_ID` matrix reads 1506/1506 on every backend with graphs ON).  `WORKLOG.md` 261207.008, `INVARIANTS.md`
r446, `LEDGER.md` -> *The `#453` repair*.  Its upstream half is `TODO` #454 (`upstream/graph-replay-src-type/`).

## 5. Verdicts and state that need no further action

* **D208 CONFIRMED** by the maintainer (the delivery's own `MUL_MAT_ID` consumers pass no dst; no zeroing blocks).
* **`TODO` #414 is NOT a release blocker** (assessed): an upstream test asserting a per-tensor ftype snapshot against
  the delivery's override *policy*; no shipped run, gate arm or model output is affected.  Its own session.
* **Block closure (5, ratchet 32) is left as-is** on the maintainer's ruling — the tree is what matters; no `TODO` row.
* **Page faults**: the 08:07 journal faults were HOP-11's pre-guard `MUL_MAT_ID` run (the `0xFFFFFFFF` expert read
  `870d4521e` fixed); proved repaired by the same matrix leaving the journal clean.  Nothing owed.

## 6. Box rules paid for in this session (they read as gate failures and are not)

* `gate-fused-probe-splits.sh` needs **`NGPU=3`** here: its Flash-Next arm is a **94 GiB** model and `NGPU` defaults
  to 1, so a one-card arm dies at load with `unable to allocate ROCm0 buffer`.  The gate's header now says so.
* **Run one gate instance at a time.**  Two instances racing for the GPUs make every server arm report "the server did
  not come up" — a verdict that is not evidence until the box is idle (`rocm-smi --showpids` first).
* `gate-47` needs `release.json.tip` **present as a commit** in the llama.cpp checkout it uses; fetch the
  deterministic tip from a fresh `apply-all.sh` clone before running it.
* `test-llama-archs`'s NMSE column is **not** run-to-run reproducible (1.09e-09 vs 1.67e-09 on one binary); the
  verdict is the OK/`within tolerance` column, not the number.
* A stray `(file*).moe-heatmap` appears in the cwd after an `MOE_EXPERT_HEATMAP` run — never `git add -A` it.
* **`~/llama-scratch` is a `git worktree` of `~/llama.cpp`,** so (a) gate 47 refuses to run while ANY untracked file
  sits in it — a scratch clone made *inside* it must live elsewhere (`~/llama-apply-453`), and (b) a checkout of
  `release.json.tip` needs that commit to exist in `~/llama.cpp`'s object store: fetch it first
  (`git fetch <fresh apply-all clone> rdna-boosts:refs/heads/xc-tip-453`), or `git checkout <tip>` fails.
* The determinism check the release needs is `apply-all.sh` on a clone **at `release.json.base`**; a `git clone` of
  `~/llama.cpp` with `--branch master` gets the *local* stale `master` (`81a22ceb7`), not `origin/master` — fetch
  `rebase-261206/up` and check that out instead.
