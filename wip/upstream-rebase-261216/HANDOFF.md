# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this file
is stale — fix it before starting.

---

## 0. The one-line state

**Campaign opened 2026-12-16 on branch `rebase-261216` of the delivery repo.** New upstream snapshot
`c4b6890f8` (348 commits ahead of base `8e821c729`). **HOP-0..HOP-8 are DONE** (239/348 commits); HOP-8
validated and closed on tree `b25671e26cd27c8ddac52d2262c0f7ba8ea7bddd` (tip `6564f0f23`, 29 carried + 1
empty skipped = 30). **HOP-9 was STARTED and checkpointed at 6/25 commits**: six commits
(`19e27494b`..`8f8f7976b`, incl. PTQ1_0 and a provisional D303 union for clef-2) are preserved on branch
`rebase-261216/hop9-wip` (tip `3e6264c6c`), **unbuilt**, and `rebase-261216/carry` was reset clean to the
validated HOP-8 tip (tree `b25671e2`, build matches). HOP-9 stopped at structural `6b6061a68` (31 files,
11 conflicted incl. `fusion.cu/cuh` modify/delete). **Next action: resume HOP-9 from `hop9-wip` at
`6b6061a68..f5b4584c7`.**

| | |
|---|---|
| delivery set | `v20-8e821c729-r545`, tip `5c0a68813`, tree `263860adbb3ed340387c919573c44a448387682d`, 20 official `0000`–`0019` + temporary `0300`, no optional, **no `0301`** |
| new upstream snapshot | `c4b6890f8` (`origin/master`, 2026-12-16); `master` in `~/llama.cpp` ff'd to it |
| campaign branches (in `~/llama.cpp`) | `rebase-261216/carry` = `6564f0f23` (tree `b25671e2`, clean HOP-8 rung); `rebase-261216/hop9-wip` = `3e6264c6c` (6 HOP-9 commits on `6564f0f23`, unbuilt); `rebase-261216/up` = `f5b4584c7` (HOP-9 anchor); `rebase-261216/set` = not cut; `rdna-boosts` = released fork branch (untouched) |
| delivery repo branch | `rebase-261216` (keep `main` stable; merge back at the very end) |
| remote boxes | `halo`: branch `hop8-check-261216` = `6564f0f23` (tree `b25671e2`), built OK, 9B text `aa6691ba9089`; `rdna-boosts` untouched; user's separate `hop8-check` branch (`7f21fda46`) left intact. `fingon`: branch `hop8-check-261216` = `6564f0f23`, built OK (`JOBS=4`), 9B arm owed (GPU0 resident `llama-server` 91 % VRAM — do not kill) |

## 1. THE NEXT ACTION — resume HOP-9 at `6b6061a68` (structural)

Work in `~/llama.cpp`. First recover the six already-carried HOP-9 commits (including the clef-2 resolution):

```bash
cd ~/llama.cpp
git status --short | wc -l                         # must be 0
git checkout rebase-261216/carry
git reset --hard rebase-261216/hop9-wip            # 6 carried commits, tree differs from HOP-8 (unbuilt)
git branch -f rebase-261216/up f5b4584c7
```

Then carry the remaining 19 commits starting at `6b6061a68`:

```bash
cd ~/llama-cpp-rdna-boosts
# 6b6061a68 is the structural header/instantiation reduction (31 files, 11 conflicts:
# common.cuh, fattn-common.cuh, fusion.cu/cuh [deleted -> T-80 port], ggml-cuda.cu,
# lightning-indexer.cu, mmq.cu, mmq.cuh, mmvf.cu, mmvf.cuh, mmvq.cu).  It creates
# quantize-types.cuh / mmq-config.cuh / mm.cu / mm.cuh / fattn-vec-quant.cuh and moves
# helpers out of common.cuh/ggml-cuda.cu/fattn-common.cuh/fusion.cu.
wip/upstream-rebase-261216/tools/hop.sh 8f8f7976b..f5b4584c7
```

Resolve per PROCEDURE §3.1 Q1/Q2/Q3 (union default; `fusion.cu/cuh` stay deleted, port hunks into
`ggml-cuda-try-fuse.cu`; keep delivery symbols/knobs and the HOP-0..HOP-8 unions; T-81/T-83/T-84). Then:

1. `preserve.py --before f6b187654 6564f0f23 --after f5b4584c7 <new carry tip>` (HOP-9 guard).
2. `~/bin/build-llama-rocm` (`all` profile); if the provisional clef-2 resolution has compile errors, fix in the
   carried commits (delivery cached QSA path must stay unchanged; see D303 HOP-9 amendment in DECISIONS.md).
3. Per-hop ladder: coherence 4B Q8_0 3-GPU (`1c5d32ac537d`); `gate-prefill-logits.sh` canonical
   (0.000017 / 99.922%); `test-backend-ops -o FLASH_ATTN_EXT`; `gate-tq.sh` (PTQ1_0/TQ1_0/TQ2_0, T-83);
   test-backend-ops MUL_MAT / MUL_MAT_ID and any gates AGENTS names for the touched files (qwen35/qwen35moe
   crop -> coherence/qwen35 arm); T-3/T-74 with left = delivery set tip `5c0a68813`; cross-arch Qwen3.5-9B
   Q8_0 text on halo (fingon if GPU0 frees; run with `HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`
   `llama-cli -m /llm/models/Qwen3.5/9B/Q8_0/Qwen3.5-9B-Q8_0.gguf -ngl 99 -p "The capital of France is"
   -n 20 --seed 42 --temp 0 --no-display-prompt --single-turn`, expect `aa6691ba9089`); GPU faults; record each PASS with
   `gate-evidence.sh record --tree <new tree>`.
4. On green, close HOP-9 in `LEDGER.md`, rewrite this HANDOFF for HOP-10 (`f5b4584c7..c873d177e`, REQUIRED
   re-cut / `common.cuh` split), add next WORKLOG id (currently 2026-12-16, next `261216.020`; check date/id),
   commit campaign records on delivery repo branch `rebase-261216`.

## 2. Verify the state in two minutes

```bash
cd ~/llama.cpp && git status --short | wc -l
git rev-parse --abbrev-ref HEAD                         # rebase-261216/carry
git rev-parse HEAD^{tree}                                # b25671e26cd27c8ddac52d2262c0f7ba8ea7bddd
git log --oneline -1 rebase-261216/hop9-wip              # 3e6264c6c
git branch --show-current; git rev-parse rebase-261216/up  # f5b4584c7
cd ~/llama-cpp-rdna-boosts && git branch --show-current   # rebase-261216
```

Note: build output is `~/llama.cpp/build-rocm/bin/llama-cli` (not `build/bin`). HOP-8 logs are in
`~/.cache/rdna-boosts/hop8-logs/`; evidence is recorded under `~/.cache/rdna-boosts/evidence/b25671e2.../`.

## 3. Standing rules (short form)

* **Delivery wins unless a measurement says otherwise**; union is the default; never `--ours`/`--theirs` a
  region; never drop delivery code without asking.
* `fusion.cu`/`fusion.cuh` stay deleted — port upstream `fusion.cu` hunks into `ggml-cuda-try-fuse.cu` (T-80).
* Upstream's MoE cache stays separate and dormant (`--moe-cache-mib` default off); delivery's CUDA cache is
  primary (D302).
* `qwen4exp`: delivery wins; measure upstream additions (D303). `0301` retired (D301). HOP-9 clef-2 union is
  provisional on `hop9-wip` (delivery cached QSA path unchanged; no-memory kpool path added only for clef-2).
* **BF16 is first-class (T-82)**: HOP-8 supported CUDA BF16 results on HIP via a dispatch-level F32 temp
  conversion (`ggml_cuda_mul_mat_via_type`) so delivery custom kernels were not changed; fused matmul paths
  are guarded to F32 result/bias. Keep this convention in later hops unless a measured native BF16 write-back
  is added; keep `type_a=bf16` support rows intact.
* **HOP-6 scheduler growth** `ggml_backend_sched_set_graph_size()` owns allocation and preserves
  `hv_tensor_split_ids`; HOP-7 unions (mmvf nchannels_y, signed Q8 mmq_i8x4 incl. swiglu, server tool-text
  guards, STOP_TYPE_LIMIT_CONTEXT, EAGLE3/DFLASH encoder-width guard); HOP-8 unions (convert-scratch +
  prop_extra in try-fuse, norm has_dst16+T_convert, type-aware tile config/GQA-6 q8_0, quant config rows
  RDNA3/RDNA4, NCCL fallback+small+nchannels_y, `quantize_mmq_few_id_q8_1_cuda` `type_dst`).
* Scheduled helper: `mmid.cu` case 1 passes `expert_bounds`/two-dst args.
* Text/hash arms: no `-lv`; census arms: `-lv 4`; never `-lv 3`. Pin `HIP_VISIBLE_DEVICES` (including
  `gate-hc-fusions` 3-GPU). Cap blocking commands with `timeout`. `llama-cli` always `--single-turn
  --no-display-prompt`. Never push upstream.
* Pre-existing owed: `gate-moe-promise.sh` fault arm; `test-backend-sched` view case; D303 PLE/QSA
  measurements; `gate-gdn-epi` q4k model absent; fingon gfx1100 9B arm; final re-cut `check-gen-docs.sh`.

## 4. Owed / open

* **HOP-9 resume**: `rebase-261216/hop9-wip` `3e6264c6c` (6 commits, unbuilt) and structural `6b6061a68`
  conflict; HOP-9 not closed.
* **fingon gfx1100 9B text arm** at tree `b25671e2` (branch/build ready on fingon; GPU0 resident server 91 %
  VRAM — do not kill).
* HOP-0..HOP-8 evidence remains on trees `162f53fa` / `2a48329d` / `2283177634` / `5777c308` / `d30a741fb8` /
  `830309a7` / `3eecfb79` / `b25671e2`.
* All prior owed items remain: gate-moe-promise fault arm, test-backend-sched view case, D303 PLE
  direct-conv / QSA row-list measurements, gate-gdn-epi q4k model absent, generated docs final
  check-gen-docs, allocator view-parent fusion note, Inkling pair adjacency, HOP-4 Inkling text change
  rationale.
* D305 records the two `preserve.py` accepted false positives (`CUDA_MUL_MAT_SCALE_BLOCK_SIZE`,
  `GGML_CUDA_GRAPH_CHUNK_SIZE`) — both present in tree; no delivery name lost.
