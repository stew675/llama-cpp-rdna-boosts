# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this file
is stale — fix it before starting.

---

## 0. The one-line state

**Campaign opened 2026-12-16 on branch `rebase-261216` of the delivery repo.** The new upstream snapshot is
`c4b6890f8` (348 commits ahead of our base `8e821c729`, 146 shared files, 55 wholesale conflicts). **HOP-0,
HOP-1, HOP-2, HOP-3 and HOP-4 are DONE** (105/348 upstream commits carried): HOP-4 carry tip `46707cc7a`, tree
`5777c308ef10a6ac26fc04afe046af220cfcebc1`; guard PASS, build ok, coherence `1c5d32ac537d` == HOP-3, full
HOP-4 ladder green on the final tree (gfx1201 + cross-arch gfx1100/gfx1151), evidence recorded against tree
`5777c308`. **Next: HOP-5** (`482857768..757b728aa`, 35 commits, structural check: qwen4exp PLE conv + QSA
K/V row lists, BF16 dsv4 hc, model rename).

| | |
|---|---|
| delivery set | `v20-8e821c729-r545`, tip `5c0a68813`, tree `263860adbb3ed340387c919573c44a448387682d`, 20 official `0000`–`0019` + temporary `0300`, no optional, **no `0301`** |
| new upstream snapshot | `c4b6890f8` (`origin/master`, 2026-12-16); `master` in `~/llama.cpp` ff'd to it |
| campaign branches (in `~/llama.cpp`) | `rebase-261216/carry` = delivery tip + carry chain, tip `46707cc7a` (tree `5777c308`); `rebase-261216/up` = `482857768` (HOP-4 anchor; move to `757b728aa` for HOP-5); `rebase-261216/set` = re-cut chain when cut; `rdna-boosts` = released fork branch (untouched) |
| delivery repo branch | `rebase-261216` (keep `main` stable; merge back at the very end) |

## 1. THE NEXT ACTION — start HOP-5 (`482857768..757b728aa`, 35 commits)

Work in `~/llama.cpp` on `rebase-261216/carry` (clean, tip `46707cc7a`). Follow `PROCEDURE.md` §2–§5:

```bash
cd ~/llama.cpp
git status --short && git rev-parse --abbrev-ref HEAD   # clean, rebase-261216/carry
git branch -f rebase-261216/up 757b728aa
git merge-tree --write-tree --name-only rebase-261216/carry 757b728aa \
  | awk 'NR==1{next} /^$/{exit} {print}' > /home/stew675/llama-cpp-rdna-boosts/wip/upstream-rebase-261216/work/hop-5-mergetree.txt
wc -l < /home/stew675/llama-cpp-rdna-boosts/wip/upstream-rebase-261216/work/hop-5-mergetree.txt
git rev-list --count 482857768..757b728aa
cd /home/stew675/llama-cpp-rdna-boosts
wip/upstream-rebase-261216/tools/hop.sh 482857768..757b728aa
```

HOP-5's known-risk commits (`HOP-PLAN.md`): `279ba5e94` BF16 for DSV4 `hc_pre`/`hc_post` + CUDA REPEAT
(BF16 first-class, T-82, no narrowing), `efa8709c5` deepseek41 prompt processing optimization
(`llama-context.cpp`/graph/model; union), `ade310008` upstream MoE-cache look-up/fill within the graph (keep
separate/dormant, D302), `d820375bd` qwen4exp `ggml_conv_2d_dw_direct` for PLE conv (collides with delivery
PLE conv fold r441 — delivery wins; if upstream form is a genuine win measure op-level; `gate-ple-conv.sh`),
`d521ac526` qwen4exp QSA attention through K/V row lists (`qwen4exp.cpp`, `llama-context.cpp`, `cparams`,
graph; delivery derived indexer/QSA priority; `gate-qsa-multiseq-purity.sh`,
`gate-qwen4exp-quant-coherence.sh`; may be structural), `a9760f820` rename Kolibri to Bienenelfe (file
renames + model tables, T-1). Carry then validate the hop's spine gates + cross-arch on `fingon`/`halo`,
record evidence, and close HOP-5 in LEDGER/WORKLOG/HANDOFF.

## 2. Verify the state in two minutes

```bash
cd ~/llama.cpp && git status --short | wc -l
git branch --list 'rebase-261216/*'
git log --oneline -3 rebase-261216/carry
cd ~/llama-cpp-rdna-boosts && git branch --show-current   # rebase-261216
grep -n '^| \*\*HOP-4' wip/upstream-rebase-261216/LEDGER.md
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
* Remote boxes: `ssh fingon` (gfx1100, 24 GiB — Inkling Q4_K_M, Qwen3.5-9B Q8_0, no Gemma4-26B control) and
  `ssh halo` (gfx1151); start remote builds in parallel with `setsid nohup ssh … &`, never
  `pkill -f build-llama-rocm`. Temp branches `hop4-check2` are on both boxes (tree `5777c308`); sync a new
  carry tip with `git push <box>:/home/stew675/llama.cpp rebase-261216/carry:refs/heads/<new>` (a pushed
  branch must not be the checked-out one on the remote; use a fresh name or detach first).
* Delivery repo work stays on branch `rebase-261216`; merge back to `main` only at the very end.

## 4. Owed / open

* HOP-0..HOP-4 are recorded in `LEDGER.md` with evidence on trees `162f53fa` / `2a48329d` / `2283177634` /
  `5777c308`.
* **Allocator view-parent reuse (866dc60a3, HOP-3):** new upstream allocator reuses a view parent's buffer for
  a fused output where the unfused graph released the source earlier. A fusion that reads an external source to
  its last node needs an `add_alloc_dep` entry in the `ggml_cuda_graph_optimize` prepass (otherwise the
  range check declines it, changing the arithmetic path). HOP-3 added deps for the depth-mix (`mix()`) no-norm
  window and the loop-controller windows in `ggml-cuda.cu`; when a later hop touches a fusion, diff current vs
  reverted-allocator `GGML_CUDA_FUSE_TRACE=1` `ALIAS` lines to catch new declines.
* **Inkling FILL+PAD + upstream rel-bias union (HOP-4):** `src/models/inkling2.cpp` builds/expands the shared
  zero FILL immediately before the PAD, and `ggml-cuda-try-fuse.cu`'s FILL+PAD matcher serves both FILL+PAD and
  the following rel-bias chain (`ggml_cuda_rel_bias_match`) in one four-node window. When a later hop reorders
  the Inkling graph or edits PAD/FILL, keep the pair adjacent and run `gate-inkling-decode.sh` (both censuses
  must fire and every switch arm must read one text).
* **HOP-4 Inkling text changed vs HOP-3** (`a66a65c1beb9` on gfx1201, `4f1ee3639a53` on gfx1100/gfx1151)
  because upstream's rel-bias fusion is full-FP32 in k order and documented not bit-identical to the unfused
  `MUL_MAT`; within-box switch arms are identical and the cross-arch 9B oracle remains `aa6691ba9089`.
* **`gate-gdn-epi.sh` q4k arm:** the box still lacks a K-quant `ssm_alpha` GGUF at the gate's `MODEL_Q` path,
  so the q4k arm remains `REPORTED` (f32 + merged arms PASS on tree `5777c308` with `GPU=0,1,2
  GPU_MERGED=0,1,2 Q_ARM=0`).
* `gate-hc-fusions.sh` box rule: the 95 GB default model's census arms pin `${HIP_VISIBLE_DEVICES:-0}` and
  OOM on one 32 GiB card; run the gate with `HIP_VISIBLE_DEVICES=0,1,2`.
* All later hops: see `LEDGER.md` / `HOP-PLAN.md`.
