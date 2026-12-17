# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this file
is stale — fix it before starting.

---

## 0. The one-line state

**Campaign opened 2026-12-16 on branch `rebase-261216` of the delivery repo.** New upstream snapshot
`c4b6890f8` (348 commits ahead of base `8e821c729`). **HOP-0..HOP-7 are DONE** (210/348 commits).
**HOP-8 is CARRIED but NOT yet closed** (29 carried + 1 empty skipped = 30 of 348; 239/348 total):
carry tip `6564f0f230521ac2ed7d078297298ce98e0b0522`, tree
`b25671e26cd27c8ddac52d2262c0f7ba8ea7bddd`. Carry guard PASS (2 accepted false positives, D305), `all`
build PASS, coherence `1c5d32ac537d` == HOP-7, `test-backend-ops -o MUL_MAT` 3059/3059 PASS. **Next action:
finish the HOP-8 per-hop ladder / owed checks and close HOP-8, then start HOP-9** `f6b187654..f5b4584c7`
(25 commits, structural check).

| | |
|---|---|
| delivery set | `v20-8e821c729-r545`, tip `5c0a68813`, tree `263860adbb3ed340387c919573c44a448387682d`, 20 official `0000`–`0019` + temporary `0300`, no optional, **no `0301`** |
| new upstream snapshot | `c4b6890f8` (`origin/master`, 2026-12-16); `master` in `~/llama.cpp` ff'd to it |
| campaign branches (in `~/llama.cpp`) | `rebase-261216/carry` = delivery tip + carry chain, tip `6564f0f23` (tree `b25671e2`); `rebase-261216/up` = `f6b187654` (move to `f5b4584c7` for HOP-9); `rebase-261216/set` = not cut; `rdna-boosts` = released fork branch (untouched) |
| delivery repo branch | `rebase-261216` (keep `main` stable; merge back at the very end) |
| remote boxes | `halo`: `hop7-check-261216` = `5cc63c365` (old HOP-7 tree; needs HOP-8 bundle when cross-arch owed) built OK; `fingon`: `hop7-check-261216` = `5cc63c365`, built OK with `JOBS=4`; GPU0 still has an unrelated resident `llama-server` (do not kill it), gfx1100 9B arm still owed |

## 1. THE NEXT ACTION — finish HOP-8 validation, then close it

Work in `~/llama.cpp` on `rebase-261216/carry` (clean, tip `6564f0f23`, tree `b25671e2`). Nothing is
half-merged. Run the remaining HOP-8 gates against this tree (build is already warm; binary is
`~/llama.cpp/build-rocm/bin/...`):

1. `gate-prefill-logits.sh` canonical (expect 0.000017 / 99.922 % or better; do not `--record`).
2. `./build-rocm/bin/test-backend-ops -o FLASH_ATTN_EXT` (fe1563f36 tile config rows) and `-o MUL_MAT_ID`
   (77e37107f BF16 result); check `-o MUL_MAT` already 3059/3059.
3. `scripts/gate-mixed-kv.sh` (T-88; builds its own variant), plus the qwen4exp/PLE/meta gates named in
   `AGENTS.md` if touched (`gate-hc-fusions`, `gate-ple-conv`, `gate-meta-slot`,
   `gate-qwen4exp-quant-coherence`), `scripts/check-shlib-symbols.sh`.
4. T-3/T-74 checks (PROCEDURE §3.3; left side = delivery set tip `5c0a68813`) and review the intended
   missing-line list: `mmvq.cu` convert lookup wrapper, `mmid.cu` case-1 signature, `fattn-tile.cuh`
   type-aware config calls/gqa6 calls, `ggml-cuda.cu` BF16-result F32-fallback + F32 fusion guards,
   `ggml-cuda-try-fuse.cu` convert-scratch port/bias guard.
5. Cross-arch 9B Q8_0 text on `halo` (gfx1151) and `fingon` (gfx1100 if GPU0 free) at tree `b25671e2`;
   `scripts/check-gpu-faults.sh` on the logs; `scripts/gate-evidence.sh record --tree
   b25671e26cd27c8ddac52d2262c0f7ba8ea7bddd ...` for every PASS.
6. Update `LEDGER.md` HOP-8 → DONE, rewrite this HANDOFF for HOP-9, add a WORKLOG entry (next id
   `261216.018`), commit campaign records on branch `rebase-261216`.

## 2. Verify the state in two minutes

```bash
cd ~/llama.cpp && git status --short | wc -l
git rev-parse --abbrev-ref HEAD                         # rebase-261216/carry
git log --oneline -3 rebase-261216/carry
git rev-parse rebase-261216/carry^{tree}                 # b25671e26cd27c8ddac52d2262c0f7ba8ea7bddd
cd ~/llama-cpp-rdna-boosts && git branch --show-current   # rebase-261216
grep -n '^| \*\*HOP-8' wip/upstream-rebase-261216/LEDGER.md
```

Note: build output is `~/llama.cpp/build-rocm/bin/llama-cli` (not `build/bin`).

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
  q8_0); quant config rows apply on RDNA3/RDNA4 only; NCCL keeps delivery `nccl_try` failure fallback and
  `ggml_backend_cuda_comm_is_small`; `quantize_mmq_few_id_q8_1_cuda` takes `type_dst` (mmq-few call updated).
* Scheduled helper: `mmid.cu` case 1 passes `expert_bounds`/two-dst args (auto-merge fix folded).
* Text/hash arms: no `-lv`; census arms: `-lv 4`; never `-lv 3`. Pin `HIP_VISIBLE_DEVICES`. Cap blocking
  commands with `timeout`. `llama-cli` always `--single-turn --no-display-prompt`. Never push upstream.
* Pre-existing owed: `gate-moe-promise.sh` fault arm; `test-backend-sched` view case; D303 PLE/QSA
  measurements; `gate-gdn-epi` q4k model absent; fingon gfx1100 9B arm; final re-cut `check-gen-docs.sh`.

## 4. Owed / open

* **HOP-8 remaining ladder** (see §1): prefill-logits, FLASH_ATTN_EXT, MUL_MAT_ID, `gate-mixed-kv.sh`,
  qwen4exp/PLE/meta gates, shlib, T-3/T-74, cross-arch 9B (halo/fingon), GPU faults, evidence records on
  tree `b25671e2`.
* HOP-0..HOP-7 evidence remains on trees `162f53fa` / `2a48329d` / `2283177634` / `5777c308` / `d30a741fb8` /
  `830309a7` / `3eecfb79`.
* All prior owed items in the previous HANDOFF remain: gate-moe-promise fault arm, test-backend-sched view
  case, fingon gfx1100 9B, D303 PLE direct-conv / QSA row-list measurements, gate-gdn-epi q4k model absent,
  generated docs final check-gen-docs, allocator view-parent fusion note, Inkling pair adjacency, HOP-4
  Inkling text change rationale.
* D305 records the two `preserve.py` accepted false positives (`CUDA_MUL_MAT_SCALE_BLOCK_SIZE`,
  `GGML_CUDA_GRAPH_CHUNK_SIZE`) — both present in tree; no delivery name lost.
