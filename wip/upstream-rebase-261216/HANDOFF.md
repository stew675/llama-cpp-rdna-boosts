# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this file
is stale — fix it before starting.

---

## 0. The one-line state

**Campaign opened 2026-12-16 on branch `rebase-261216` of the delivery repo.** The new upstream snapshot is
`c4b6890f8` (348 commits ahead of our base `8e821c729`, 146 shared files, 55 wholesale conflicts). **HOP-0,
HOP-1 and HOP-2 are DONE**: 45/348 upstream commits carried at HOP-2 (carry tip `7a9a7cdb9`, tree
`2a48329d53c763809047407f41dd9eaf5b8ea867`; guard PASS, build ok, coherence `1c5d32ac537d` == baseline, full
ladder green). **HOP-3 is CARRIED BUT BLOCKED**: 30/30 commits carried (75/348 total, carry tip `8141b762b`,
tree `b3a1f137ea2620eb52e2ded3aab8d94817c7431a`); guard PASS, build ok, coherence `1c5d32ac537d`, KLD/FA/
GDN op tests/gate-gdn-epi/gate-ple-conv green, but **`gate-inkling-decode.sh` section A fails** under
upstream `866dc60a3` view-parent in-place allocator reuse (depth-mix half fixed; loop-controller msg-view arm
still differs). HOP-3 is NOT closed.

| | |
|---|---|
| delivery set | `v20-8e821c729-r545`, tip `5c0a68813`, tree `263860adbb3ed340387c919573c44a448387682d`, 20 official `0000`–`0019` + temporary `0300`, no optional, **no `0301`** |
| new upstream snapshot | `c4b6890f8` (`origin/master`, 2026-12-16); `master` in `~/llama.cpp` ff'd to it |
| campaign branches (in `~/llama.cpp`) | `rebase-261216/carry` = delivery tip + carry chain, tip `8141b762b` (tree `b3a1f137`); `rebase-261216/up` = `f98f290aa` (HOP-3 anchor; move to `482857768` for HOP-4); `rebase-261216/set` = re-cut chain when cut; `rdna-boosts` = released fork branch (untouched) |
| delivery repo branch | `rebase-261216` (keep `main` stable; merge back at the very end) |

## 1. THE NEXT ACTION — unblock and close HOP-3

Work in `~/llama.cpp` on `rebase-261216/carry` (clean, tip `8141b762b`, tree `b3a1f137`). The carry is done;
only validation/root-cause remains:

```bash
cd ~/llama.cpp
git status --short && git rev-parse --abbrev-ref HEAD   # clean, rebase-261216/carry
cd ~/llama-cpp-rdna-boosts
# reproduce the remaining Inkling gate failure (only the MSG_VIEW arm should differ after the depth fix):
HIP_VISIBLE_DEVICES=0 timeout 900 ./scripts/gate-inkling-decode.sh
```

Remaining blocker: `GGML_CUDA_LOOP_CTRL_MSG_VIEW=0` reads `194 chars sha=a77e5ee576e2` vs default
`191 chars sha=543c851daa61`; reverting upstream `866dc60a3` (`ggml-alloc` view-parent reuse) makes all arms
`ae21fc72ff36`. The depth-mix half was fixed in `inkling2.cu` (`pre_band` scalar VEC=1). Investigate why the
loop-controller copy path differs under the new allocator reuse (either the fusion's alloc dep/overlap guard
must reject the in-place aliasing, or upstream's allocator reuse must be reconciled with the elided
CONT/RESHAPE view parent); do not drop `866dc60a3` without a decision. Then finish the HOP-3 ladder
(`gate-inkling-decode.sh`, `gate-fusion-alias-copy.sh`, cross-arch arms on `fingon`/`halo`, GPU faults),
record PASSes with `gate-evidence.sh` against the final tree, and complete LEDGER/HANDOFF/WORKLOG.

## 2. Verify the state in two minutes

```bash
cd ~/llama.cpp && git status --short | wc -l
git branch --list 'rebase-261216/*'
git log --oneline -3 rebase-261216/carry
cd ~/llama-cpp-rdna-boosts && git branch --show-current   # rebase-261216
grep -n '^| \*\*HOP-3' wip/upstream-rebase-261216/LEDGER.md
```

## 3. Standing rules (short form)

* **Delivery wins unless a measurement says otherwise**; union is the default; never `--ours`/`--theirs` a
  region; never drop delivery code without asking.
* `fusion.cu`/`fusion.cuh` are deleted in the delivery — port upstream `fusion.cu` hunks into
  `ggml-cuda-try-fuse.cu` (T-80).
* Upstream's MoE cache stays separate and dormant (`--moe-cache-mib` default off); delivery's CUDA cache is
  primary (D302).
* `qwen4exp`: delivery wins; measure upstream additions (D303). `0301` is already retired (D301).
* BF16 is first-class; upstream BF16 changes union, never narrow (T-82).
* Text/hash arms: no `-lv`; census arms: `-lv 4`; never `-lv 3`. Pin `HIP_VISIBLE_DEVICES`. Cap every
  potentially blocking command with `timeout`. `llama-cli` always `--single-turn --no-display-prompt`.
* Credentials/remote: personal fork only `git@github.com:stew675/llama.cpp.git`; never push upstream.
* Remote boxes: `ssh fingon` (gfx1100) and `ssh halo` (gfx1151); start remote builds in parallel with
  `setsid nohup ssh … &`, never `pkill -f build-llama-rocm`.
* Delivery repo work stays on branch `rebase-261216`; merge back to `main` only at the very end.

## 4. Owed / open

* HOP-0, HOP-1 and HOP-2 are recorded in `LEDGER.md` with gates/evidence on trees `162f53fa` / `2a48329d`.
* HOP-3 is carried (tip `8141b762b`, tree `b3a1f137`) but BLOCKED on `gate-inkling-decode.sh` section A
  under upstream allocator view-parent reuse; no gate evidence recorded for this tree yet.
* `gate-hc-fusions.sh` box rule: the 95 GB default model's census arms pin `${HIP_VISIBLE_DEVICES:-0}` and
  OOM on one 32 GiB card; run the gate with `HIP_VISIBLE_DEVICES=0,1,2`.
* All later hops: see `LEDGER.md` / `HOP-PLAN.md`.
