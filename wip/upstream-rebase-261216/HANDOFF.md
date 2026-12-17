# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this file
is stale — fix it before starting.

---

## 0. The one-line state

**Campaign opened 2026-12-16 on branch `rebase-261216` of the delivery repo.** New upstream snapshot
`c4b6890f8` (348 commits ahead of base `8e821c729`). **HOP-0..HOP-8 are DONE** (239/348 commits).
HOP-8 carry tip `6564f0f230521ac2ed7d078297298ce98e0b0522`, tree
`b25671e26cd27c8ddac52d2262c0f7ba8ea7bddd` (29 carried + 1 empty skipped `4a32c88fe` = 30 in range).
HOP-8 final-tree ladder green (KLD 0.000017/99.922%, FA 7801/7801, MUL_MAT 3059/3059, MUL_MAT_ID 1596/1596,
gate-mixed-kv 14/14, hc-fusions/ple-conv/meta-slot/qwen4exp gates PASS, shlib 16/16, cross-arch 9B
`aa6691ba9089` on gfx1201 + halo gfx1151; fingon gfx1100 still owed). **Next action: start HOP-9**
`f6b187654..f5b4584c7` (25 commits, structural check per HOP-PLAN).

| | |
|---|---|
| delivery set | `v20-8e821c729-r545`, tip `5c0a68813`, tree `263860adbb3ed340387c919573c44a448387682d`, 20 official `0000`–`0019` + temporary `0300`, no optional, **no `0301`** |
| new upstream snapshot | `c4b6890f8` (`origin/master`, 2026-12-16); `master` in `~/llama.cpp` ff'd to it |
| campaign branches (in `~/llama.cpp`) | `rebase-261216/carry` = delivery tip + carry chain, tip `6564f0f23` (tree `b25671e2`); `rebase-261216/up` = still `f6b187654` (move to `f5b4584c7` for HOP-9); `rebase-261216/set` = not cut; `rdna-boosts` = released fork branch (untouched) |
| delivery repo branch | `rebase-261216` (keep `main` stable; merge back at the very end) |
| remote boxes | `halo`: branch `hop8-check-261216` = `6564f0f23` (tree `b25671e2`), built OK, 9B text `aa6691ba9089`; user's separate `hop8-check` branch left intact. `fingon`: branch `hop8-check-261216` = `6564f0f23`, built OK (`JOBS=4`), 9B arm owed (GPU0 resident `llama-server` 91 % VRAM — do not kill it) |

## 1. THE NEXT ACTION — start HOP-9 (`f6b187654..f5b4584c7`, 25 commits, structural check)

Work in `~/llama.cpp` on `rebase-261216/carry` (clean, tip `6564f0f23`, tree `b25671e2`). Follow
`PROCEDURE.md` §2/§3 and `HOP-PLAN.md` HOP-9:

1. Move the upstream anchor: `git branch -f rebase-261216/up f5b4584c7`.
2. Size the hop: `git merge-tree --write-tree --name-only rebase-261216/carry f5b4584c7 | awk 'NR==1{next} /^$/{exit} {print}' > wip/upstream-rebase-261216/work/hop-9-mergetree.txt` (run from ~/llama.cpp, write into the delivery repo), and confirm commit count 25 (`git rev-list --count 6564f0f23..f5b4584c7`).
3. From `~/llama-cpp-rdna-boosts`: `wip/upstream-rebase-261216/tools/hop.sh f6b187654..f5b4584c7`, resolve each conflict by Q1/Q2/Q3 (union default; T-81 header/instantiation reduction, T-83 PTQ1_0 ternary, T-84 qwen4exp model crop) and `--continue`.
4. Run `preserve.py --before f6b187654 6564f0f23 --after f5b4584c7 <new carry tip>`, `all` build, coherence 4B Q8_0 3-GPU (`1c5d32ac537d`), then the per-hop ladder / gates named in `AGENTS.md` (HOP-9 touches PTQ1_0/TQ family -> `gate-tq.sh`; header/instantiation reduction -> build + `gate-prefill-logits.sh` + FA op matrix/other touched gates; qwen35/qwen35moe crop -> model/coherence), T-3/T-74 (left = `5c0a68813`), cross-arch 9B on halo (fingon if GPU0 frees), GPU faults, `gate-evidence.sh record --tree <new tree>` for each PASS.
5. On green, close HOP-9 in `LEDGER.md`, rewrite this HANDOFF, add next WORKLOG id at the date (currently 2026-12-16, next `261216.019`; check actual date/id), commit campaign records on delivery repo branch `rebase-261216`.

## 2. Verify the state in two minutes

```bash
cd ~/llama.cpp && git status --short | wc -l
git rev-parse --abbrev-ref HEAD                         # rebase-261216/carry
git log --oneline -3 rebase-261216/carry
git rev-parse rebase-261216/carry^{tree}                 # b25671e26cd27c8ddac52d2262c0f7ba8ea7bddd
cd ~/llama-cpp-rdna-boosts && git branch --show-current   # rebase-261216
grep -n '^| \*\*HOP-8' wip/upstream-rebase-261216/LEDGER.md
```

Note: build output is `~/llama.cpp/build-rocm/bin/llama-cli` (not `build/bin`). HOP-8 logs are in
`~/.cache/rdna-boosts/hop8-logs/`; evidence is recorded under `~/.cache/rdna-boosts/evidence/b25671e2.../`.

## 3. Standing rules (short form)

* **Delivery wins unless a measurement says otherwise**; union is the default; never `--ours`/`--theirs` a
  region; never drop delivery code without asking.
* `fusion.cu`/`fusion.cuh` stay deleted — port upstream `fusion.cu` hunks into `ggml-cuda-try-fuse.cu` (T-80).
* Upstream's MoE cache stays separate and dormant (`--moe-cache-mib` default off); delivery's CUDA cache is
  primary (D302).
* `qwen4exp`: delivery wins; measure upstream additions (D303). `0301` retired (D301).
* **BF16 is first-class (T-82)**: HOP-8 supported CUDA BF16 results on HIP via a dispatch-level F32 temp
  conversion (`ggml_cuda_mul_mat_via_type`) so delivery custom kernels were not changed; fused matmul paths
  are guarded to F32 result/bias. Keep this convention in later hops unless a measured native BF16 write-back
  is added; keep `type_a=bf16` support rows intact.
* **HOP-6 scheduler growth** `ggml_backend_sched_set_graph_size()` owns allocation and preserves
  `hv_tensor_split_ids`.
* **HOP-7 unions:** `mmvf.cuh` keeps `block_size` + widened `should_use_mmvf(..., nchannels_y=1)`;
  `quantize.cu` uses `mmq_i8x4`/`ggml_cuda_memcpy_1<4>` in the three quantizers incl. swiglu; server
  tool-text guards and STOP_TYPE_LIMIT_CONTEXT; EAGLE3/DFLASH-only encoder-width guard.
* **HOP-8 unions:** convert-scratch lives in `ggml-cuda-try-fuse.cu` with `prop_extra` graph capture; norm
  kernel keeps `has_dst16` + `T_convert`; tile config accessors take `(type_K, type_V)` (GQA-6 fold passes
  q8_0); quant config rows apply on RDNA3/RDNA4 only; NCCL keeps delivery `nccl_try` failure fallback,
  `ggml_backend_cuda_comm_is_small` and `nchannels_y`; `quantize_mmq_few_id_q8_1_cuda` takes `type_dst`
  (mmq-few call updated).
* Scheduled helper: `mmid.cu` case 1 passes `expert_bounds`/two-dst args (auto-merge fix folded).
* Text/hash arms: no `-lv`; census arms: `-lv 4`; never `-lv 3`. Pin `HIP_VISIBLE_DEVICES` (including
  `gate-hc-fusions` 3-GPU). Cap blocking commands with `timeout`. `llama-cli` always `--single-turn
  --no-display-prompt`. Never push upstream.
* Pre-existing owed: `gate-moe-promise.sh` fault arm; `test-backend-sched` view case; D303 PLE/QSA
  measurements; `gate-gdn-epi` q4k model absent; fingon gfx1100 9B arm; final re-cut `check-gen-docs.sh`.

## 4. Owed / open

* **fingon gfx1100 9B text arm** at tree `b25671e2` (branch/build ready on fingon as `hop8-check-261216`;
  GPU0 occupied by the unrelated resident `llama-server`, 91 % VRAM — do not kill it).
* HOP-0..HOP-8 evidence remains on trees `162f53fa` / `2a48329d` / `2283177634` / `5777c308` / `d30a741fb8` /
  `830309a7` / `3eecfb79` / `b25671e2`.
* All prior owed items remain: gate-moe-promise fault arm, test-backend-sched view case, D303 PLE
  direct-conv / QSA row-list measurements, gate-gdn-epi q4k model absent, generated docs final
  check-gen-docs, allocator view-parent fusion note, Inkling pair adjacency, HOP-4 Inkling text change
  rationale.
* D305 records the two `preserve.py` accepted false positives (`CUDA_MUL_MAT_SCALE_BLOCK_SIZE`,
  `GGML_CUDA_GRAPH_CHUNK_SIZE`) — both present in tree; no delivery name lost.
