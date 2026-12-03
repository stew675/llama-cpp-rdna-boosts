# PARKED — 2026-11-29

**This campaign is parked. Do not climb it further.**

It stopped after **R08** (block 08 landed and gate-green) because R09 proved that the delivery's patch blocks
are not dependency-closed: block 09's `moe-expert-cache.cu` is byte-identical to the r382 file and **uses**
`arena_bytes_delta` / `g_res_host_mirror` / `g_arena_dev_bytes_mirror` (block 15),
`ggml_cuda_moe_transport_decide` (block 12) and `ggml_cuda_device_h2d_gbps` (block 10's header, absent from
the ladder tree) while defining none of them. Climbing further would have meant landing blocks 09+10+12+15 as
one rung, and then meeting the same coupling again later.

**Its working tree and branches are GONE (2026-11-30, the maintainer's instruction: "utterly broken, and I do not
want it to interfere with the rebase that will occur later today based upon the restructured patch set").**
`~/llama.cpp` was found on `rebase-r383` (`7a4213350`) with 77 index/worktree entries, 10 of them **unmerged**
conflicted paths, an empty `.git/MERGE_HEAD` and a cherry-pick in progress — a conflict resolution abandoned
mid-flight.  The exact bytes were salvaged, then deleted with the branches: **`rebase-r383` (`7a4213350`) and
`wip-r05-port` (`cc2536fc4`) no longer exist**, five dead `/tmp` worktree registrations are pruned, and that checkout
now holds the r383 consumer state (`rdna-boosts` at `f584ff670`) and upstream `master` only.  So the shas this file
and `RUNGS.md` cite are **historical**: re-derive nothing from them, and start the re-base from the restructured patch
set (`WORKLOG.md` 261130.001).

**Successor campaigns:**

| campaign | why |
|---|---|
| `wip/patch-restructure/` | restructure the patch set into **foundations** (no block may depend on a later block), against the **unchanged** r382 base where "no behaviour change" is a bit-identity test. Its `INVENTORY.md` is derived from *this* campaign's measurements. |
| `wip/upstream-rebase-r383-restructured/` | re-base the restructured set afterwards, with the port-don't-drop directive. |

**This directory is now the evidence/reference file and is READ-ONLY** except for corrections. It is valuable
in three ways, and the restructure campaign cites it:

1. `RUNGS.md` §R05.8 / §R08 / §R09 and `DECISIONS.md` D1-D17 are the **measured record** of every mechanism
   question already decided.
2. Branch **`rebase-r383` in `~/llama.cpp`** (R00-R08, tip `7a4213350`, snapshots `bin-r03`…`bin-r08`) is a
   working **reference implementation** of ~half the delivery *in upstream's idiom*.
3. §10 of `HANDOVER-R08.md` is the **trap list** the re-cut must be checked against.

**State left behind (verify before relying on it):**

* `~/llama.cpp`: branch `rebase-r383`, R00-R08 landed, tip `7a4213350`, **R09's cherry-pick left in progress
  and uncommitted** — `git cherry-pick --abort` returns to the clean R08 rung. Its `ggml-backend.cpp` /
  `ggml-backend-meta.cpp` edits in the worktree are the partial R09 port described in `HANDOVER-R09.md` §3b;
  they do **not** build.
* Merge artifacts for R09: `~/deliv-check/r09/` (`wb.1/2/3` = the three merge stages of `ggml-backend.cpp`,
  `wb.merged` = whole-file 3-way merge, `ci.*` = the `copy_input` merge). Also `~/deliv-check/r08/` (the block
  08 dispatcher payload and the gate/GLU arm, used by the restructure's reference implementation).
* Nothing in `patches/`, `release.json`, `optional/`, `beta/` or the fork was touched by this campaign.
