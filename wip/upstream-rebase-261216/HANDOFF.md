# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this file
is stale — fix it before starting.

---

## 0. The one-line state

**Campaign opened 2026-12-16 on branch `rebase-261216` of the delivery repo.** The new upstream snapshot is
`c4b6890f8` (348 commits ahead of our base `8e821c729`, 146 shared files, 55 wholesale conflicts). **HOP-0,
HOP-1, HOP-2 and HOP-3 are DONE** (75/348 upstream commits carried): HOP-3 carry tip `a61423c56`, tree
`2283177634d124052cdcf7f05512fc9187cc7176`; guard PASS, build ok, coherence `1c5d32ac537d` == HOP-2, full
HOP-3 ladder green on the final tree (gfx1201 + cross-arch gfx1100/gfx1151), evidence recorded against tree
`2283177634`. **Next: HOP-4** (`f98f290aa..482857768`, 30 commits, heavy: qwen4exp/hc fusion + Inkling).

| | |
|---|---|
| delivery set | `v20-8e821c729-r545`, tip `5c0a68813`, tree `263860adbb3ed340387c919573c44a448387682d`, 20 official `0000`–`0019` + temporary `0300`, no optional, **no `0301`** |
| new upstream snapshot | `c4b6890f8` (`origin/master`, 2026-12-16); `master` in `~/llama.cpp` ff'd to it |
| campaign branches (in `~/llama.cpp`) | `rebase-261216/carry` = delivery tip + carry chain, tip `a61423c56` (tree `2283177634`); `rebase-261216/up` = `f98f290aa` (HOP-3 anchor; move to `482857768` for HOP-4); `rebase-261216/set` = re-cut chain when cut; `rdna-boosts` = released fork branch (untouched) |
| delivery repo branch | `rebase-261216` (keep `main` stable; merge back at the very end) |

## 1. THE NEXT ACTION — start HOP-4 (`f98f290aa..482857768`, 30 commits)

Work in `~/llama.cpp` on `rebase-261216/carry` (clean, tip `a61423c56`). Follow `PROCEDURE.md` §2–§5:

```bash
cd ~/llama.cpp
git status --short && git rev-parse --abbrev-ref HEAD   # clean, rebase-261216/carry
git branch -f rebase-261216/up 482857768
git merge-tree --write-tree --name-only rebase-261216/carry 482857768 \
  | awk 'NR==1{next} /^$/{exit} {print}' > /home/stew675/llama-cpp-rdna-boosts/wip/upstream-rebase-261216/work/hop-4-mergetree.txt
wc -l < /home/stew675/llama-cpp-rdna-boosts/wip/upstream-rebase-261216/work/hop-4-mergetree.txt
git rev-list --count a61423c56..482857768
cd /home/stew675/llama-cpp-rdna-boosts
wip/upstream-rebase-261216/tools/hop.sh f98f290aa..482857768
```

HOP-4's known-risk commits (`HOP-PLAN.md`): `218c576c8` qwen4exp fused QKV fix (delivery wins; union fix),
`afb813765` vulkan qwen4exp SIGMOID->SCALE->hc_post (other backend; keep parity), `e4a2ac751` CUDA fuse
hyper-connection pre/post weights (`fusion.cu` modify/delete -> port to `ggml-cuda-try-fuse.cu`; `gate-hc-fusions.sh`
with `HIP_VISIBLE_DEVICES=0,1,2`), `5feeada59` do not fuse rms_norm_mul_rope when reused (port; `gate-norm-rows-alias.sh`),
`79fb30779` fuse Inkling 2 relative-position bias (port to `inkling2.cu`; `gate-inkling-decode.sh`),
`518c1ccd1` let loop_ctrl fusion write into cur (port; `gate-inkling-decode.sh`). Carry then validate the
hop's spine gates + cross-arch on `fingon`/`halo`, record evidence, and close HOP-4 in LEDGER/WORKLOG/HANDOFF.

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
  `setsid nohup ssh … &`, never `pkill -f build-llama-rocm`. Temp branches `hop3-check2` are on both boxes
  (tree `2283177634`); sync a new carry tip with `git push <box>:/home/stew675/llama.cpp rebase-261216/carry:refs/heads/<new>`.
* Delivery repo work stays on branch `rebase-261216`; merge back to `main` only at the very end.

## 4. Owed / open

* HOP-0..HOP-3 are recorded in `LEDGER.md` with evidence on trees `162f53fa` / `2a48329d` / `2283177634`.
* **Allocator view-parent reuse (866dc60a3, HOP-3):** new upstream allocator reuses a view parent's buffer for
  a fused output where the unfused graph released the source earlier. A fusion that reads an external source to
  its last node needs an `add_alloc_dep` entry in the `ggml_cuda_graph_optimize` prepass (otherwise the
  range check declines it, changing the arithmetic path). HOP-3 added deps for the depth-mix (`mix()`) no-norm
  window and the loop-controller windows in `ggml-cuda.cu`; when a later hop touches a fusion, diff current vs
  reverted-allocator `GGML_CUDA_FUSE_TRACE=1` `ALIAS` lines to catch new declines.
* **Depth-mix scalar fallback (fixed in HOP-3):** on RDNA arches where `GGML_CUDA_DEPTH_MIX_PRE` defaults on,
  the in-band fallback for `=0` uses `depth_mix_f32<pre_block_size,1>` so it is bit-identical to
  `depth_mix_pre_f32` (upstream's 192-thread vectorised kernel accumulates in a different order). Both the
  switch and the gate now pass on gfx1201/gfx1100/gfx1151.
* **`gate-gdn-epi.sh` q4k arm:** the box no longer has a K-quant `ssm_alpha` GGUF at the gate's default
  `MODEL_Q` path (`/llm/models/Qwen3.6/35B-A3B/LMStudio-Q4_K_M/...`; local Qwen3.6 files have F32 `ssm_alpha`,
  Q8_0 is not `mmvq_gdn_epi_type`). The f32 + merged arms PASS on tree `2283177634` (with `GPU=0,1,2
  GPU_MERGED=0,1,2 Q_ARM=0`, log `/tmp/gdn_epi_final2.log`); the q4k arm needs that model (or another Q4_K/Q5_K/Q6_K/QI4_XS/MXFP4 `ssm_alpha` GGUF) to re-run. HOP-3 evidence row for `gate-gdn-epi` is
  `REPORTED` with this note (earlier b3a1f137 run had it green; the final-tree delta did not touch GDN code).
* `gate-hc-fusions.sh` box rule: the 95 GB default model's census arms pin `${HIP_VISIBLE_DEVICES:-0}` and
  OOM on one 32 GiB card; run the gate with `HIP_VISIBLE_DEVICES=0,1,2`.
* All later hops: see `LEDGER.md` / `HOP-PLAN.md`.
