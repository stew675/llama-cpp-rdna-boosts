# LEDGER — one row per hop

The record of the climb. A hop is closed only when its row is complete (`PROCEDURE.md` §8).

**Policy: the gate ladder runs at the end of EVERY hop.** Every PASS is recorded against the TREE
(`scripts/gate-evidence.sh record --tree <tree>`), so a later release re-runs only what the tree owes.

**Columns.** `guard` = `preserve.py`'s verdict (`PASS` / `LOST:n`). `coherence` = the same-seed greedy text
hash versus the previous hop's tree, or `MOVED` + the gate that sanctioned it. `re-cut` = `–` (no structural
stop) / `set==carry` / a defect reference. `gates` = the spine gates this hop ran.

| hop | carry range | commits | carry tree | guard | build | coherence | re-cut | gates | status |
|---|---|---|---|---|---|---|---|---|---|
| **HOP-0** | baseline `fe15904dd` (r578) | – | `a3a3593e` | PASS | ok (`all`) | `1c5d32ac537d` (4B Q8_0 3-GPU baseline) | – | baseline KLD base recorded (PPL 5.9322; self-compare 0.000000/100.000%), guard baseline PASS | **DONE** 2026-12-20 |
| **HOP-1** | `c4b6890f8..4e3b93a46` | 15 (+1 tip fixup `c56c10187` = `2d69dd657`) | `59750de94` (`c56c10187`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-0 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `7982/7982` x3 devices; MUL_MAT_ID `1701/1701`; gpu-faults clean; evidence recorded on `59750de94` | **DONE** 2026-12-20 |
| **HOP-2** | `4e3b93a46..b8d32bd4f` | 15 | `e0de758ac` (`657795dd6`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-1/HOP-0 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `7982/7982` x3 devices; `gate-glu-inplace` PASS (test-alloc 41 cases + non-vacuity, saving 149.60 MiB, dense/MoE text identical); `test-mtmd-model` 98 OK / 0 FAIL; gpu-faults clean; evidence recorded on `e0de758ac` | **DONE** 2026-12-20 |
| **HOP-3** | `b8d32bd4f..be2804a4b` | 14 (+1 skipped: `2d69dd657` already carried) | `967ae6c45` (`b6c751907`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-0/1/2 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `7982/7982` x3 devices; ARGMAX+CROSS_ENTROPY_LOSS 4/4; MUL_MAT q8_0 133/133; `gate-lora-fusion` PASS; `gate-kv-residency` PASS (documented gfx1201 setting); width probe PASS; `test-quantize-target` 32/228; `test-mtmd-model` 98 OK; gfx1100 fingon arm PASS; gpu-faults clean; evidence recorded on `967ae6c45` | **DONE** 2026-12-20 |
| **HOP-4** | `be2804a4b..f6caa9ecb` | 15 | `9b751988a` (`89ada0370`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-0/1/2/3 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `7992/7992` x3 devices (+10 indexed-bias cases); MUL_MAT_ID `1728/1728` x3; MUL_MAT q8_0 `133/133`; `gate-gdn-epi` PASS (`GPU_MERGED=0,1,2`); `test-fusion-gate-beta-multiseq` `77/77`; `test-mtmd-model` `98 OK`; `test-arg-parser` OK; `test-llama-archs` (aion/exaone4/maion-coder/qwen35moe) `16 OK`; `gate-moe-cache-cli` A-E PASS (F SKIP, no prefix binary); gfx1100 fingon arm PASS (FA `7936/7936`, MUL_MAT q8_0 `133/133`, 9B Q8_0 greedy `aa6691ba9089`); gpu-faults clean; evidence recorded on `9b751988a` | **DONE** 2026-12-20 |
| **HOP-5** | `f6caa9ecb..611fd6b58` | 15 | `235498e35` (`f1b8150a7`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-0…4 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `7992/7992` x3 devices; MUL_MAT full `3116/3116`, MUL_MAT_FUSION `1982/1982`; width probe PASS (P=256/508 maxdiff 0); `gate-gdn-epi` PASS (+`GPU_MERGED=0,1,2`); `gate-kv-admit` PASS + `--self-test` PASS (23 failing checks); `gate-server-text-reuse` 20/20; `gate-cache-ram` PASS; `gate-prefill-fairness`/`duty`/`progress` PASS; `test-server-component` 79/582; `test-kv-cache` PASS; `test-arg-parser` OK; `test-llama-archs` 15/15; `test-mtmd-model` 98 OK; `test-mtmd-impl` 31/904; NemoChonk 3-GPU layer + MTP draft decode `48a3f7167b7e`; `gate-park-idle-slots` A–D + compaction PASS, E==E1 fails (baseline r578 reproduces; REPORTED); gfx1100 fingon PASS (FA 7936/7936, MUL_MAT_FUSION 1982/1982, MUL_MAT q8_0 133/133, 9B greedy `aa6691ba9089`, width probe PASS); gpu-faults clean; evidence recorded on `235498e35` | **DONE** 2026-12-20 |
| **HOP-6** | `611fd6b58..3fc1b0741` | 8 | `bd295c793` (`b1adb77fc`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-0…5 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `7992/7992` x3 devices; `gate-embeddings` 4/4 PASS (Qwen4 2048 vs 8192, MTP arm same `21760620d4ab`); `test-arg-parser`/`test-chat` PASS; `test-llama-archs` 32/32 + deepseek41 4/4; gfx1100 fingon PASS (FA `7936/7936`, 9B `aa6691ba9089`, arg-parser/chat OK); gpu-faults clean; evidence recorded on `bd295c793` | **DONE** 2026-12-20 |
| **HOP-7** | `3fc1b0741..e3f4539a8` | 7 | `7dc8e8b3` (`73de6c810`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-0…6 | **DONE** `set`=`9bde9cdfe` tree `7dc8e8b3` == carry | KLD `0.000000 / 100.000 %`; FA `7992/7992` x3; MUL_MAT `3116/3116` x3; MUL_MAT_ID `1764/1764` x3; `--check-groups` 39468 OK; `gate-tq` 18/18; `gate-meta-slot` PASS; graph-reuse census PASS; `validate-set` PASS; `check-offline-tests` PASS; `check-gen-docs` PASS; gfx1100 fingon PASS; gpu-faults clean; evidence recorded on `7dc8e8b3` | **DONE** 2026-12-20 |
| **HOP-8** | `e3f4539a8..58a8fd55d` | 15 | `27ad375e` (`f656d5b91`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-0…7 | – check re-cut not needed (carry-only) | KLD `0.000000 / 100.000 %`; FA `7992/7992` x3; qwen4exp MTP `21760620d4ab`; `gate-kv-admit` + `--self-test` PASS; `gate-cache-ram`/`prefill-fairness`/`prefill-duty`/`server-text-reuse`/`prefill-progress` PASS; `test-server-component` 83/587; `gate-park-idle-slots` A–D + compaction PASS / E==E1 pre-existing (REPORTED); `gate-moe-cache-cli` A–E PASS/F SKIP; `check-gen-docs`/`test-arg-parser`/`test-chat`/`check-offline-tests` PASS; gfx1100 fingon PASS; gpu-faults clean; evidence recorded on `27ad375e` | **DONE** 2026-12-20 |
| **HOP-9** | `58a8fd55d..b1c080690` | 15 | `d8ac284a` (`ccaa79acb`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-0…8 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `7992/7992` x3; MUL_MAT `3123/3123` x3; width probe `RS=0` P=256/508 maxdiff 0; qwen4exp MTP `21760620d4ab`; `test-mtmd-model` 99 OK/0 FAIL/4 TODO; `test-mtmd-impl` 31/904; tokenizer/unicode/chat ctest 21/21; `test-chat` PASS; `check-gen-docs` PASS; gfx1100 fingon PASS; gpu-faults clean; evidence recorded on `d8ac284a` | **DONE** 2026-12-20 |
| **HOP-10** | `b1c080690..67c5ad3dd` | 15 | `2c32f9ae` (`b03f62e14`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-0…9 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `7992/7992` x3; `gate-kv-residency` PASS; `gate-ckpt-reuse` PASS; `gate-rs-empty-copy` PASS; `gate-kv-admit` + `--self-test` PASS; `gate-park-idle-slots` A–D + compaction PASS with `MOE_EXPERT_HEATMAP=load` (E==E1 pre-existing, REPORTED); `check-offline-tests` PASS; NemoChonk decode+MTP `48a3f7167b7e`; router `context_length` arm PASS; `test-recurrent-state-depth` REPORTED (documented n_rs_seq>=8 band); `test-server-component` 83/587; `test-mtmd-model` 99 OK; `test-mtmd-impl` 32/932; ctest tokenizer/unicode/chat 21/21; `test-llama-archs` 9/9; `check-gen-docs` PASS; gfx1100 fingon PASS; gpu-faults clean; evidence recorded on `2c32f9ae` | **DONE** 2026-12-20 |
| **HOP-11** | `67c5ad3dd..1e74fb875` | 15 | `11a7203e` (`6410c5db0`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-0…10 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `7999/7999` x3 (+7 indexed-bias cases); MUL_MAT `3134/3134` x3; MUL_MAT q2_K 66/66, q3_K 64/64 x3; width probe RS=0 P=256/508 maxdiff 0; `gate-inkling-decode` PASS (5 text arms, censuses, op oracle DEPTH_MIX 44/44 LOOP_CTRL 13/13 PAD 39/39 FILL 11/11, RDNA3_0 inert); ctest tokenizer/unicode/chat 21/22 (git-lfs exempt `test-tokenizers-ggml-vocabs` REPORTED); `test-arg-parser` PASS; `test-llama-archs` inkling2 2/2; qwen4exp MTP `21760620d4ab`; `check-gen-docs` PASS; gfx1100 fingon PASS; gpu-faults clean; evidence recorded on `11a7203e` | **DONE** 2026-12-20 |
| **HOP-12** | `1e74fb875..18e1bd7e5` | 15 | `98a0be0f` (`4ba3a272e`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-0…11 | – (carry-only; final re-cut moved to HOP-13 snapshot) | KLD `0.000000 / 100.000 %`; FA `7999/7999` x3; MUL_MAT `3134/3134` x3; iq2_xs `49/49` x3; norm ops `209/209` x3; width probe RS=0 PASS; `gate-tq` 18/18; `test-mtmd-model` 99 OK, `test-mtmd-impl` 32/932, `test-chat`, `test-batch-alloc` 63/442, `test-llama-archs` llama 10/10 + qwen3vl 5/5 (gemma4 abort pre-existing, reproduces on HOP-11), `--check-groups` 39742; fingon PASS; gpu-faults clean; evidence recorded on `98a0be0f` | **DONE** 2026-12-20 |
| **HOP-13** | `18e1bd7e5..6a72ead81` | 11 | `9e8d095f` (`436e087ab`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-0…12 | **DONE** `set`=`3784507d3` tree `9e8d095f` == carry (final re-cut at `6a72ead81`) | KLD `0.000000 / 100.000 %`; FA `7999/7999` x3; MUL_MAT `3136/3136` x3; MUL_MAT_FUSION `2096/2096` x3; MUL_MAT_ID `1793/1793` x3; iq2_s `49/49` x3; width probe RS=0 PASS; `gate-tq` 18/18; `test-llama-archs` quark 4/4, gptneox 5/5, inkling2 4/4; `test-mtmd-model` 99 OK, `test-mtmd-impl` 32/932, `test-chat`, `test-batch-alloc` 63/442, `test-arg-parser`, `test-server-component` 83/587; ctest tokenizer/unicode/chat 21/22 (git-lfs exempt); `validate-set` PASS (syntax 61≤76, closure strict 0, credit 0 debt, rung 0 unexplained); `check-gen-docs`, `check-offline-tests`, `check-shlib-symbols` 16/16, `check-module`, preserve PASS; fingon+halo PASS; gpu-faults clean; evidence recorded on `9e8d095f` | **DONE** 2026-12-20 |

---

## HOP-0 — baseline (r578, `fe15904dd`)

| item | value |
|---|---|
| delivery release | `v20-c4b6890f8-r578` |
| delivery base / tip / tree | `c4b6890f8` / `fe15904dd` / `a3a3593e124da0a268aa9204b3b6b0159d003837` |
| blocks | 21 default = 20 official (`0000`–`0019`) + temporary `0300`; optional none |
| new upstream snapshot | `18e1bd7e5` (`origin/master`, 2026-12-20, `18e1bd7e513971330432b4d0f5b217cf5237dbc1`) |
| delta to carry | 165 commits, 688 files, +59 594 / −28 654 |
| shared files / collision commits | 108 / 99 |
| wholesale-merge conflicts | 30 = 29 content + 1 modify/delete (`tests/test-backend-ops.cpp`) |
| delivery repo branch | `rebase-261220` (keep `main` stable; merge at the end) |
| `~/llama.cpp` at open | branch `rdna-boosts`, tip `fe15904dd`, working tree clean |

**Setup done at open (2026-12-20):**
- fetched `origin/master` (`c4b6890f8..18e1bd7e5`, 165 commits), ff'd local `master` to `18e1bd7e5`;
- created `rebase-261220/up` = `18e1bd7e5` (pristine snapshot) and `rebase-261220/carry` = `fe15904dd`
  (the r578 delivery tree, clean); `rdna-boosts` untouched at `fe15904dd`;
- generated `CONFLICT-MAP.tsv` (108 shared files), `HOP-PLAN.tsv` (165 commits, 12 hops),
  `work/wholesale-merge-conflicts.txt` (30 conflicts) with `tools/scope.py`.

**Baseline verification (2026-12-20, gfx1201 / ROCm 10.2):**
- `~/bin/build-llama-rocm` (`all` profile) on `fe15904dd` — **ok** (exit 0).
- coherence (4B Q8_0, `HIP_VISIBLE_DEVICES=0,1,2 -sm tensor`, seed 42, temp 0, no `-lv`, hashed with
  `scripts/extract-generated.py`) — `1c5d32ac537d`.
- `tools/preserve.py --before c4b6890f8 fe15904dd --after c4b6890f8 fe15904dd` — **PASS** (7733 FA instances,
  1195 added files, 19 CLI options, 204 `#define`s, 619 env vars; 24 pre-existing unreachable tile instances
  noted, not a loss).
- prefill-logit base recorded from the known-good `fe15904dd` build
  (`~/.cache/rdna-boosts/gates/prefill-logit-gfx1201-Qwen3.8-27B-Q8_0-rocm-10.2.0-gfx120X.kld`) — base PPL
  `5.9322`, self-comparison `mean KLD 0.000000 / same-top-p 100.000 %`; GPU faults clean.

---

## HOP-1 — warm-up, one-column MUL_MAT_ID fix, test/FA case (#1–#15) — DONE 2026-12-20

**Landed:** `c4b6890f8..4e3b93a46` (15 commits) + tip fixup `c56c10187` (`2d69dd657`, brought forward from
HOP-3 per T-115). Carry tip `c56c10187`, tree `59750de941efbd3f97d9825acb74bb2a6c8f824c`.

**Conflicts and resolutions:**
- **`f3b8dfce8` tests/CMakeLists.txt** (content, union): upstream moved `test-backend-tensor` into the
  `NOT LLAMA_USE_SYSTEM_GGML` block (needs non-public `ggml-backend-impl.h`); the delivery's added
  `test-backend-meta-plan` includes the same header, so it was moved into that block too. No test lost.
- **`4e3b93a46` ggml/src/ggml-cuda/mmvq.cu** (content, delivery mechanism + upstream bugfix): the delivery
  routes MUL_MAT_ID through `mmvq-moe.cu` (already bound-checked by `nrows_x`) and has a heavily reworked
  `mul_mat_vec_q` (float dst, no upstream `type_dst`, ksplit/row-concat/rows-per-block paths). Applied
  upstream's `nrows_dst` fix adapted to that architecture: added the `nrows_dst` bound parameter to
  `mul_mat_vec_q` / `switch_fusion` / `switch_ncols_dst` / `switch_type`, used it for the negative-id zero,
  bias-load and result-store bounds (indices still use `stride_col_dst`), passed `ne0` from
  `ggml_cuda_mul_mat_vec_q` and `row_diff` from `ggml_cuda_op_mul_mat_vec_q`. Kept all delivery fusion and
  ksplit paths; `mmvq-moe.cu` untouched. `test-backend-ops.cpp` auto-merged the new one-token MUL_MAT_ID
  cases.
- **`83b768e2d` FA test vs `2d69dd657` fix (T-115, tip fixup):** the new quantized K/V matrix added
  `FLASH_ATTN_EXT(hsk=576,hsv=512,nh=2,nr23=[8,1],kv=1024,nb=64,q8_0/q8_0,permute=[0,2,1,3])`, which failed
  (`ERR ~1.9` on all 3 devices) because the delivery's chooser sent DKQ=576 with a separate V to the MMA
  kernel (which reads V from K). Upstream's own fix `2d69dd657` (HOP-3) was carried as a `-x` tip fixup:
  `fattn.cu` gained `V_is_K_view` and the early `K->ne[0] == 576 && !V_is_K_view` tile/none choice, keeping
  every delivery chooser rule; `fattn-tile.cu` kept the delivery deletion of the two quant predicate
  functions (upstream's hunk there is non-HIP only and unused in the delivery). HOP-3's `hop.sh` will skip
  `2d69dd657` as already carried.

**Verification on final tree `59750de94`:**
- `tools/preserve.py` **PASS** (all categories LOST 0; 24 pre-existing dead tile instances noted, not a loss).
- `~/bin/build-llama-rocm` **ok**.
- coherence `1c5d32ac537d` == HOP-0 baseline.
- `scripts/gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %`.
- `test-backend-ops -o FLASH_ATTN_EXT` **7982/7982** on each of 3 ROCm devices, 4/4 backends passed.
- `test-backend-ops -o MUL_MAT_ID` **1701/1701**, 4/4 backends passed.
- `scripts/check-gpu-faults.sh --since '2 hours ago'` clean (kernel journal + all arm logs).
- Evidence recorded via `scripts/gate-evidence.sh record --tree 59750de94...` for
  `gate-prefill-logits`, `test-backend-ops`, `coherence`, `check-gpu-faults`.

---

## HOP-2 — allocator zero-size blocks, moe-cache fusion hunk, mtmd reallocs (#16–#30) — DONE 2026-12-20

**Landed:** `4e3b93a46..b8d32bd4f` (15 commits, #16–#30), all carried with `hop.sh` cleanly (no manual
conflict resolutions needed). Carry tip `657795dd6`, tree `e0de758ac81b422f5186a23d9221d182b493ca02`.

**Commits:** opencl FA test/binary-kernel/events/barriers/X2E defaults, `e9be3d8f6` + `15f00d216` mtmd reallocs
(kimi k2.5/k3.1, granite4 vision, deepseek-ocr; minicpm-v, nemotron omni, lfm2), ui settings, `2da4b2ec9`
server localhost URL, `7dcd1aff8` + `e2dd959de` SYCL top-k-rows/scalar transpose, `afaa31378` ggml-cpu skipped
nodes in `ggml_graph_plan`, `f48d38cc2` ggml-alloc zero-size free blocks, `4fd791031` Gate/Up/Swiglu fusion
(upstream MoE cache only), `b8d32bd4f` metal memory ranges.

**Conflict review:** `git merge-tree` had sized the hop at 2 shared files (`mmvq.cu`, `tests/CMakeLists.txt` —
both from HOP-1's already-resolved touch); every pick auto-merged. Read every hunk on the 9 shared files this
hop touched (`ggml-alloc.c`, `ggml-cpu.c`, `ggml-opencl.cpp`, `ggml-sycl.cpp`, `llama-moe-cache.cpp`,
`test-alloc.cpp`, `test-backend-ops.cpp`, `mtmd-model.{cpp,h}`): all add upstream-only capability and preserve
delivery lines. `4fd791031` touches only `src/llama-moe-cache.cpp` (+6 lines, `ggml_build_forward_order` for
gate/up views) — upstream's host MoE cache engine stays separate/dormant per D402; the delivery fusion
dispatcher was untouched. T-3 multiset check: every shared file OK except the known HOP-1 residues
`tests/CMakeLists.txt` (0 delivery minus lines missing) and `mmvq.cu` (10 re-expressed delivery signature/launch
lines from the HOP-1 resolution); this hop's own files had 0 delivery lines missing.

**Verification on tree `e0de758ac`:**
- `tools/preserve.py --before 4e3b93a46 c56c10187 --after b8d32bd4f HEAD` **PASS** (7733 FA instances, 1195
  added files, 19 CLI options, 204 defines, 619 env vars; 0 LOST/RENAMED; 24 pre-existing unreachable tile
  instances noted, not a loss).
- `~/bin/build-llama-rocm` (`all`) **ok** (exit 0).
- coherence `1c5d32ac537d` == HOP-1/HOP-0 baseline.
- `scripts/gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %` (existing base; not re-recorded).
- `test-backend-ops -o FLASH_ATTN_EXT` **7982/7982** on each of 3 devices, 4/4 backends.
- `scripts/gate-glu-inplace.sh` **PASS** (test-alloc 41 cases + `GGML_GLU_INPLACE=0` non-vacuity, compute
  buffer `431.40` vs `581.00` MiB = 149.60 MiB saving, dense/MoE text identical ON vs OFF, GPU faults clean).
- `test-mtmd-model` **98 OK / 0 FAIL / 4 TODO / 1 not covered** (mtmd realloc hunks touched this hop).
- `scripts/check-gpu-faults.sh` clean (kernel journal + all hop-2 arm logs).
- Evidence recorded via `scripts/gate-evidence.sh record --tree e0de758ac...` for `coherence`,
  `gate-prefill-logits`, `test-backend-ops`, `gate-glu-inplace`, `check-gpu-faults`.

No structural stop, no re-cut, no decision needed.

---

## HOP-3 — RDNA3 MMQ J=32, FA DKQ=576 (skipped), k-pool reserve, quantize auto-type (#31–#45) — DONE 2026-12-20

**Landed:** `b8d32bd4f..be2804a4b` (15 upstream commits; 14 newly carried + `2d69dd657` skipped as already
carried on the HOP-1 tip `c56c10187`). Carry tip `b6c751907`, tree
`967ae6c45e0655f4a0c9cbe353798a1e4eb31e01`.

**Commits carried:** vulkan shaderc, `77a37b367` quantize auto-type (degrade-one delta-KL, `test-quantize-target`
32 tests/228 assertions PASS; adds `--dkl-probe`/`--probe-chunks` imatrix options), ci debug-drop,
`da7482f88` CUDA noncontiguous argmax/cross-entropy, `b06819177` CUDA avoid J=32 MMQ spills on RDNA3
(`#if defined(RDNA3)` rolled k01 loop in `mmq-vec-dot.cuh`), `5e13c87f2` reject LoRA wrong expert count,
IBM i libutil, zdnn mmap/remote-zAIU, POWER9 VSX, mtmd unsupported-ops warning + short voice-clip crash,
`0c4e8c850` size k-pool reserve of unified KV by stream count, webgpu RWKV_WKV7.

**Conflicts and resolutions (union, delivery mechanism preserved):**
- `77a37b367` `src/llama-model.cpp` — append conflict at EOF: kept delivery's
  `llama_model::check_host_expert_split_shares()` and appended upstream's `llama_quant_get_tensors()` after it
  (no delivery lines lost).
- `0c4e8c850` `src/llama-context.cpp` — kept upstream's pre/post `sizes_prev` compute-buffer growth check and
  delivery's widened `graph_reserve(..., /*split_only =*/ false, nullptr, kq_mask_packed_reachable())` call.
- `0c4e8c850` `src/llama-memory-hybrid-idx.h` — kept delivery's derived-cache block in the private section and
  appended upstream's `kpool_shared_update`/`kpool_shared`/`kpool_stale` declarations after it.
- `2d69dd657` (already carried as `c56c10187`) cherry-picked into a conflict on `fattn.cu`/`fattn-tile.cu`
  (the fixup is adapted to the delivery chooser and keeps the delivery's deletion of the two quant predicate
  functions); skipped via `git cherry-pick --skip` with `skipped=2d69dd657...` recorded in hop state, per
  T-115. Note: `c56c10187` from HOP-1 contains the DKQ=576 `if` block twice (benign identical duplicate in
  `fattn.cu`); left untouched as HOP-1 carry history.

**T-3 / T-74 audit:** multiset check `DIFFERS` only on pre-existing files: `fattn.cu` (0 delivery minus lines
missing; upstream fixup adaptation), `fattn-tile.cu` (2 delivery minus lines = the two intentionally deleted
quant predicate functions' lines, names absent from HEAD — T-115), `mmvq.cu` (10 HOP-1 re-expressed lines),
`tests/CMakeLists.txt` (0 missing). All 17 shared files this hop touched had 0 delivery lines missing.

**Verification on tree `967ae6c45`:**
- `tools/preserve.py --before b8d32bd4f 657795dd6 --after be2804a4b HEAD` **PASS** (all categories 0 LOST/0
  RENAMED; 7733 FA instances, 1195 added files, 19 CLI options, 204 defines, 619 env vars).
- `~/bin/build-llama-rocm` (`all`) **ok**.
- coherence `1c5d32ac537d` == HOP-0/1/2 baseline.
- `scripts/gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %` (existing base).
- `test-backend-ops`: `FLASH_ATTN_EXT` **7982/7982** x3 devices, 4/4 backends; `-o ARGMAX -o
  CROSS_ENTROPY_LOSS` **4/4**; `-o MUL_MAT -p type_a=q8_0` **133/133**.
- `scripts/gate-lora-fusion.sh` **PASS** with `ROCBLAS_USE_HIPBLASLT=0` (T-23). The unpinned first run failed
  arm B (fused 75c2d6395ed3 vs unfused fe967e92321a) while arm A passed and the trace arm matched unfused —
  attributed to the per-start hipBLASLt lottery (T-23), not the change; pinned rerun: all arms PASS, trace
  declines LoRA=2 / no-LoRA=0.
- `scripts/gate-kv-residency.sh` **PASS** with `SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"` (documented
  r518 gfx1201/ROCm 10.2 quarantine-control environment fact, not this hop). First run: every window/pool/
  two-request/multi-device arm PASS; only the `wselftest0` negative control was red because the hold-off
  hazard does not reproduce on gfx1201/ROCm 10.2 (pre-existing); `REUSE=1` regrade PASS.
- `test-logits-width-probe RS=0` **PASS** (P=256 and P=508 boundary, maxdiff 0).
- `test-quantize-target` **PASS** (32 tests, 228 assertions, 0 failures).
- `test-mtmd-model` **98 OK / 0 FAIL / 4 TODO / 1 not covered**.
- **Cross-arch (fingon, gfx1100, ROCm 10.2.0-gfx1100, carry bundled and built there):** `MUL_MAT -p
  type_a=q8_0` **133/133** (the RDNA3 `#if defined(RDNA3)` kernel change is active there), width probe
  **PASS**, 9B Q8_0 greedy `aa6691ba9089` == gfx1201 same-seed text.
- `scripts/check-gpu-faults.sh` clean (kernel journal + all hop-3 local logs).
- Evidence recorded on tree `967ae6c45`: `coherence`, `gate-prefill-logits`, `test-backend-ops`,
  `gate-lora-fusion`, `gate-kv-residency`, `test-logits-width-probe`, `test-quantize-target`,
  `check-gpu-faults`, `cross-arch-fingon`.

No structural stop, no re-cut, no decision needed.


---

## HOP-4 — compiler warnings, `--moe-cache-fit` (D402), FA indexed-bias MMA, Aion/qwen35moe/EXAONE4 (#46–#60) — DONE 2026-12-20

**Landed:** `be2804a4b..f6caa9ecb` (15 commits, #46–#60), all carried via `hop.sh` (no skips). Carry tip
`89ada03709257b10cee8feb2d91559b2b816f324`, tree `9b751988afc74423cc0ff0af4973e1511ccff1c2`.

**Commits:** `60b2c9740` ci workers, `9bc3a151d` jinja `in` fix, `8ba0c502e` vendored cpp-httplib 0.71.0,
`34100709e` cuda/ggml compiler warnings (14 shared files), `77aef257b` Aion Instruct, `fdaa26431` convert
chat_template.jinja, `0c93da0d7` `--moe-cache-fit` (18 shared files, D402), `7b6f97fc5` CUDA indexed bias in FA
MMA f16 (4 shared files), `1c22f13f1` qwen35moe merged `qkv_gate`/`ssm_beta_alpha_cat`, `ce045362e` server
realtime UTF-8, `3c7ab9acc` ci workspace ownership, `38edfd25b` codeowners, `6a56d78b9` chat autoparser string
tool args, `e1c548b6b` mtmd BF16 pixtral accumulation, `f6caa9ecb` EXAONE4 sliding window from GGUF.

**Conflicts and resolutions (union, delivery mechanism preserved):**
- **`34100709e` (cuda/ggml warnings, 4 conflicted of 14 shared):**
  - `fattn-mma-f16.cuh`: kept delivery's RDNA4 band fetch-ahead helpers and widened `get_*` calls; added
    upstream's `flash_attn_ext_f16_add_bias` helper and `bias_indexed` template param on the delivery's `iter`
    signature; kept delivery's `derived.cell_pos != nullptr` mask condition; dropped upstream's duplicate
    `KV_indirection` (the delivery replaced that loader mechanism with `kv_native` loaders — T-115).
  - `mmid.cu`: kept delivery's `mm_ids_write_tile_spec` helper and `expert_bounds` block; applied upstream's
    warning cast `int(fastdiv(...) * tile_width.z)` inside that moved helper.
  - `mmvq.cu`: kept delivery's `result_val`/`use_scale`/`use_dst_gate` fusion block; applied upstream's
    `uint32_t(i)` cast to the row predicate.
  - `ggml-hip/CMakeLists.txt`: kept the delivery per-arch variant block and added upstream's
    `target_compile_options(ggml-hip PRIVATE "-include" .../device-pass.h)` after `ggml_add_backend_library`.
  - Auto-merged upstream-only hunks: `GGML_IS_DEVICE_COMPILE` guards (`ggml.h`/`ggml-backend.h`), new
    `device-pass.h`, `no_device_code` `int` return, `convert.cu` `const int *`, `fattn-common.cuh` cast,
    `lightning-indexer.cu` `GGML_UNUSED_VARS`, `mmf.cuh` casts + 16 `mmf-instance-ncols_*` semicolons,
    `mmvf.cu`/`norm.cu` `[[maybe_unused]]`, `upscale`/`col2im-1d`/`ssm-conv`/`sleep` warning fixes.
- **`0c93da0d7` (`--moe-cache-fit`, D402 — upstream engine whole/separate/dormant):**
  - `common/fit.h`: union struct `common_fit_extra_model` — `shares_compute` (upstream) + `reserve_bytes`
    (delivery) in field order.
  - `common/common.cpp`: kept delivery `common_draft_reserve_derive` and appended upstream's
    `common_moe_cache_fit`; `common_fit_extra_model` initializer union in field order (`shares_compute`,
    `reserve_bytes`).
  - `src/llama-ext.h` / `src/llama-model.h` / `src/llama-model.cpp`: kept delivery
    `llama_model_has_kv_indexer`, `max_host_weight_tensor_bytes`, `max_host_expert_slice_bytes`,
    `kv_cache_split_mirrored`; appended upstream `llama_model_lazy_size` / `lazy_size()`.
  - `src/llama-context.cpp`: moved the delivery Meta-backend decline into upstream's new
    `sched_shareable()` (alongside `LLAMA_SHARE_COMPUTE_BUFFERS=0` and `pipeline_parallel`), so
    `sched_shared_parent()` keeps the delivery kill-switch and Meta decline while taking upstream's shared
    `ok` check.
  - `common/arg.cpp`: `--moe-cache-cpu-share` handler keeps delivery
    `common_params_moe_cache_cpu_share` (accepted-and-ignored + stderr notice) and also records upstream's
    `moe_cache_fit_keep.cpu_share = true`; upstream's `--moe-cache-fit` option and the other
    `moe_cache_fit_keep.*` flags applied; delivery `--moe-cache-mib` translation untouched.
  - `tools/{cli,completion,server}/README.md`: kept the delivery help rows and added the `--moe-cache-fit`
    row. **Owed at re-cut:** regenerate generated docs (`llama-gen-docs`) + `scripts/check-gen-docs.sh`
    (HOP-3's `--dkl-probe`/`--probe-chunks` and HOP-4's `--moe-cache-fit` together).
  - Delivery's two edits in `src/llama-moe-cache.cpp` verified intact (`llm_split_mode_is_tensor_like(
    model.split_mode())`, `GGML_OP_RESHAPE` `sel` cross-check); upstream engine stays dormant (`moe_cache_fit`
    default false, `moe_cache_size` default 0). `fit.cpp`/`speculative.cpp`/`llama-context.h`/
    `llama-moe-cache.cpp`/`server-context.cpp`/`test-arg-parser.cpp` auto-merged (read; additive).
- **`7b6f97fc5` (FA indexed bias in MMA f16, block `0004`, 18 conflicts in `fattn-mma-f16.cuh`, 2 in
  `fattn.cu`):**
  - `fattn-mma-f16.cuh`: added `bias_indexed` template param + `bias` argument through the delivery's
    reworked `iter` / `process_tile` / `flash_attn_ext_f16` and every call site (stream-k, kq-block skip,
    RDNA4 band and AMD band branches, NO_DEVICE_CODE lists); kept the delivery band helpers, band fetch-ahead
    kernel/TU and `band_wide`; upstream's `flash_attn_ext_f16_add_bias` applied at the 3 mask-add sites; kernel
    split into `case_impl<..., bias_indexed, band_wide>` plus the `flash_attn_ext_mma_f16_case` wrapper that
    dispatches on `ggml_flash_attn_ext_bias_is_indexed` for `ncols2 == 1 && (DKQ == 64 || 128)`.
  - `fattn.cu`: `use_gqa_opt` adds `!ggml_flash_attn_ext_bias_is_indexed(dst)`; the indexed-bias branch keeps
    the delivery rows refusal + head/softcap gate + single-token VEC rule, adds upstream's Turing+/Volta MMA
    choice (`Q->ne[1] >= 64`) and keeps TILE on AMD (delivery RDNA dispatch untouched);
    `can_use_vector_kernel` gains `!bias_indexed`.
  - `tests/test-backend-ops.cpp` (+10 indexed-bias cases) and `scripts/hip/gcn-cdna-metrics.py` auto-merged.
  - Mixed K/V dispatch/instances did not move (`ggml_cuda_fattn_tile_type_V`, mixed predicate and instance
    list untouched), so `gate-mixed-kv` is not applicable; FA op matrix + `preserve.py` (7733 instances) cover.
- **`1c22f13f1` qwen35moe:** `src/models/qwen35moe.cpp` auto-merged — upstream's optional merged
  `attn_qkv_gate` (`wqkv_z`) and `ssm_beta_alpha_cat` branches fall back to the delivery's separate tensors
  when absent. Local qwen35moe GGUFs are all separate-tensor format, so the new merged branch is upstream-only
  and not exercised by a local model. `gate-gdn-epi.sh` PASS + `test-fusion-gate-beta-multiseq` PASS.
- **Shared-file read (T-3):** `77aef257b` (Aion) additive tables/vocab; `f6caa9ecb` EXAONE4 test update;
  `ce045362e` server UTF-8 test addition — all auto-merged with zero delivery lines missing (T-74).

**T-3 / T-74 audit:** multiset `DIFFERS` only on resolved/known files; every delivery `+` line accounted
individually: `common/common.cpp` (initializer alignment), `src/llama-context.cpp` (`return false` in
`sched_shareable`), `ggml/src/ggml-cuda/fattn.cu` (comment + indexed-bias union lines),
`ggml/src/ggml-cuda/fattn-mma-f16.cuh` (template/arg lines re-expressed with `bias_indexed`/`bias`),
`ggml/src/ggml-cuda/mmid.cu` (`int()` cast in moved helper), `ggml/src/ggml-cuda/mmvq.cu` (pre-existing
HOP-1 re-expressions), `ggml/src/ggml-cuda/fattn-tile.cu` (pre-existing T-115 deletion),
`tests/CMakeLists.txt` (pre-existing indentation).

**Verification on tree `9b751988a`:**
- `tools/preserve.py --before be2804a4b b6c751907 --after f6caa9ecb HEAD` **PASS** (7733 FA instances, 1195
  added files, 19 CLI options, 204 defines, 619 env vars; 0 LOST/0 RENAMED; 24 pre-existing unreachable tile
  instances noted).
- `~/bin/build-llama-rocm` (`all`) **ok**.
- coherence `1c5d32ac537d` == HOP-0/1/2/3 baseline.
- `scripts/gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %` against the existing base (not re-recorded).
- `test-backend-ops`: `FLASH_ATTN_EXT` **7992/7992** on each of 3 devices, 4/4 backends (+10 indexed-bias
  cases); `MUL_MAT_ID` **1728/1728** x3 devices; `MUL_MAT -p type_a=q8_0` **133/133**.
- `scripts/gate-gdn-epi.sh` **PASS** with `GPU_MERGED=0,1,2` (the merged Qwen4 Q8_0 model is ~35 GiB and OOMs
  on the default single-card pin `GPU=0` — environment fact; all three arms fire in decode + verify and are
  bit-identical to their fused-off chains at ub 2/4/8/512, GPU faults clean).
- `test-fusion-gate-beta-multiseq` **PASS** (77/77 shapes fused, 0 failed).
- `test-mtmd-model` **98 OK / 0 FAIL / 4 TODO / 1 not covered** (e1c548b6b mtmd BF16 pixtral).
- `test-arg-parser` **all tests OK** (upstream `--moe-cache-fit` assertions + delivery `--moe-cache-cpu-share`).
- `test-llama-archs -a 'aion|qwen35moe|exaone4'` **16/16 OK** (also covers `maion-coder` via regex).
- `scripts/gate-moe-cache-cli.sh`: arms **A-E all PASS** (notices visible without `-lv`, `--moe-cache-mib`
  total/division/census, `--moe-cache-cpu-share` accepted+ignored B11, negative-id readback); **F SKIP** — no
  pre-fix r506 llama-cli on this box (recorded `REPORTED`, not a vacuous PASS).
- **Cross-arch (fingon, gfx1100, ROCm 10.2.0-gfx1100, carry bundled and built):** build **ok**; 9B Q8_0 greedy
  `aa6691ba9089` == gfx1201/HOP-3 (with `ROCBLAS_USE_HIPBLASLT=0`); `FLASH_ATTN_EXT` **7936/7936**;
  `MUL_MAT -p type_a=q8_0` **133/133**. (`halo` not run — gfx1151 build was at the r578 baseline, and the
  RDNA3 WMMA path is covered by gfx1100.)
- `scripts/check-gpu-faults.sh --since '4 hours ago'` clean (kernel journal + all hop-4 local logs).
- Evidence recorded via `scripts/gate-evidence.sh record --tree 9b751988a...` for `coherence`,
  `gate-prefill-logits`, `test-backend-ops`, `gate-gdn-epi`, `test-mtmd-model`, `test-arg-parser`,
  `test-fusion-gate-beta-multiseq`, `test-llama-archs`, `check-gpu-faults`, `cross-arch-fingon`, and
  `gate-moe-cache-cli` (`REPORTED`, F skip note).

No structural stop, no re-cut, no decision needed. Owed at re-cut: regenerate generated docs +
`check-gen-docs.sh` and `check-offline-tests.sh` (now includes `--dkl-probe`/`--probe-chunks` from HOP-3 and
`--moe-cache-fit` from HOP-4).


---

## HOP-5 — NemoChonk, server shared-prefix, app service mode, qwen4exp PLE validation, small-k MMVQ (#61–#75) — DONE 2026-12-20

**Landed:** `f6caa9ecb..611fd6b58` (15 commits, #61–#75), all carried via `hop.sh`. Carry tip
`f1b8150a7e53839a1f1e16cb5145722f174144b3`, tree `235498e35c9016f375fc26c6d344a2f505f9b80a`.

**Commits:** `80ca635e1` Mistral NemoChonk Nano+Flash (model tables, sparse attention, GDP, mtmd OpenCV resize),
`7de71dc21` server shared-prefix prompt across slots (incl. `llama-kv-cells.h` single-sequence position order),
`bc90d5510` app `llama serve` service mode, `858a5fe92` qwen4exp PLE overlapping-head validation,
`3ea58b123` NemoChonk built-in MTP, `0e66caddc` sycl graph-record threshold, `8142a9c76` CUDA split gate/up
weight reads for small-k MMVQ, opencl CONV_3D + Adreno library, hexagon dspqueue retry, vulkan IR checks off,
two sycl commits, two ggml-hrx commits, docs/build.md.

**Conflicts and resolutions (union, delivery mechanism preserved):**
- **`80ca635e1` `src/llama-context.cpp`:** kept the delivery's value-gated opt-in (`LLAMA_KV_ROWS_DISABLE=0`
  enables; unset/empty keeps the measured-loss dense form off, r359/INVARIANTS) and folded upstream's new
  supported-shape predicate (`(kv_unified && arch != NEMOCHONK) || (indexer_kpool > 0 && n_seq_max == 1)`) as
  `kv_rows_supported` ANDed with the opt-in. No default flip; NemoChonk exclusion adopted.
- **`7de71dc21` `tools/server/server-slot-sched.h`:** unioned the delivery `admit` oracle with upstream
  `n_donor_min`/`donor_exact`; kept delivery `server_slot_plan::why`/`server_slot_refusal`.
  **`tools/server/server-context.cpp`:** kept delivery `kv_admit_cells`/`kv_admit_ok` + upstream
  `can_share_task`/`find_donor`/`start_waiting_slots` as separate members; launch path unions the donor
  assignment before the delivery lazy park/save-and-clear path (`lazy_idle_slots`/`park_idle_slots_for_launch`/
  `cache_idle_slots`/`compact_solo_slot` kept verbatim); batching loop keeps upstream's `slot_batched` check
  before `WAIT_OTHER` plus delivery's explanatory comment, prompt-budget gate and existing check; D406 priority
  preserved (admission first in `select()`, delivery parking/reuse/full-stop untouched). A missing closing brace
  of `kv_admit_ok` from the union was fixed in the `7de71dc21` pick commit (folded by autosquash).
- **`8142a9c76` `ggml/src/ggml-cuda/mmvq.cu`:** kept the delivery flattened `(token,row,kblock)` loop,
  `kqs`, cross-warp shared arrays and all fusion/scale/k_layout paths; adopted upstream's
  `has_fusion && !small_k` condition, added upstream's separate small_k gate-weight loop, and ported the GB10
  prefetch block into the delivery loop (with `blocks_per_iter = vdr*nwarps*warp_size/qi`). Delivery MMVQ
  bands (r419 / GREEDY-PURITY §118) untouched.
- **T-3/T-74 audit:** all delivery-added lines survive except known/re-expressed ones: `common/common.cpp` 1
  HOP-4 initializer alignment; `fattn.cu` 2 HOP-4 comment/moved lines; `fattn-mma-f16.cuh` 25 HOP-4
  template/arg re-expressions; `fattn-tile.cu` 0 missing (T-115 intentional deletions); `mmid.cu` 1 HOP-1/4
  moved cast line; `mmvq.cu` pre-existing HOP-1/4 re-expressions + the one HOP-5 re-expressed
  `has_fusion && !small_k` line; `src/llama-context.cpp` 2 HOP-5 re-expressions (`kv_rows_supported`,
  log wording); `tests/CMakeLists.txt` 1 HOP-1 indentation; `tools/server/server-context.cpp` 1 comment
  re-expressed with donor wording. No delivery block, arm, knob, kernel or instance lost; `llama-moe-cache.cpp`
  two edits intact; upstream MoE cache remains separate/dormant (D402); qwen4exp delivery graph preserved with
  additive PLE overlap validation (D403); generated docs still hold union rows (owed at re-cut).

**Verification on tree `235498e35`:**
- `tools/preserve.py --before f6caa9ecb 89ada0370 --after 611fd6b58 HEAD` **PASS** (7733 FA instances, 1195
  added files, 19 CLI options, 204 `#define`s, 619 env vars; 0 LOST/0 RENAMED; 24 pre-existing dead tile
  instances noted).
- `~/bin/build-llama-rocm` (`all`) **ok** at the tree.
- coherence 4B Q8_0 3-GPU tensor seed42 `1c5d32ac537d` == HOP-0/1/2/3/4.
- `scripts/gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %` against the existing base (not re-recorded).
- `test-backend-ops`: `FLASH_ATTN_EXT` **7992/7992** on each of 3 devices, 4/4 backends; `MUL_MAT` full
  **3116/3116**; `MUL_MAT_FUSION` **1982/1982** (includes the 6 new small-K gate-fusion cases); targeted
  `MUL_MAT` q8_0 **133/133**, q4_0 **124/124**, q4_K **174/174**, q6_K **96/96** (4/4 backends).
- `test-logits-width-probe RS=0` (4B Q8_0) **PASS** P=256 and P=508 boundary, worst maxdiff 0.
- `scripts/gate-gdn-epi.sh` **PASS** with `GPU_MERGED=0,1,2` (merged Qwen4 Q8_0 OOMs on default single-card
  pin) and `ROCBLAS_USE_HIPBLASLT=0`: f32/q6_K/merged fire and bit-identical to fused-off at ub 2/4/8/512.
- `scripts/gate-kv-admit.sh` **PASS** (all arms including full/full0/fullfit/fullstream/drain/reserve/shut/spin)
  and `--self-test` **PASS** (23 failing checks; gate rejects the pre-amendment server).
- `scripts/gate-server-text-reuse.sh` **PASS** (20/20 checks; default vs `=0`, mmproj, 4-slot unified).
- `scripts/gate-cache-ram.sh` **PASS** (limit/evict/reuse-off; reserved <= limit; 13 evictions; pool exercised).
- `scripts/gate-prefill-fairness.sh` **PASS** (0 failures; short TTFT 1.729 -> 0.655 s 2.6x, lone prefill -1.3 %,
  one-request greedy text identical); `gate-prefill-duty.sh` **PASS** (burst 8.7x, stretch 2.21x, text
  identical); `gate-prefill-progress.sh` **PASS** (5 contended prompt steps progressed, 630 decode tokens
  after prompt start).
- `test-server-component` **79 tests / 582 assertions / 0 failures** (includes new `server_slot_sched::donor`
  tests); `test-kv-cache` **PASS** (new position-order `get_seq_cells` cases); `test-arg-parser` OK;
  `test-llama-archs -a 'nemochonk|qwen4exp|qwen35moe'` **15/15 OK**; `test-mtmd-model` **98 OK / 0 FAIL / 4 TODO**;
  `test-mtmd-impl` **31 tests / 904 assertions / 0 failures**.
- **NemoChonk model arm:** `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL` (2-shard main + mtp sidecar)
  loaded and decoded on 3 GPUs `-sm layer` (upstream's `llm_arch_supports_sm_tensor` refuses NemoChonk tensor
  split) with greedy hash `48a3f7167b7e`; with `-md mtp-...gguf --spec-type draft-mtp` the MTP draft loaded and
  target text stayed `48a3f7167b7e` (generation ~39.7 vs ~26.0 t/s).
- **`scripts/gate-park-idle-slots.sh` (REPORTED):** with `ROCBLAS_USE_HIPBLASLT=0`, 8 park / 6 unpark moves
  traced, A–D park == lazyoff all PASS, post-concurrency solo compaction traced (2 moves) PASS, but the
  `E == E1` concurrent-prefix guard fails. The same `E != E1` failure reproduces on HOP-4 `89ada0370` and on the
  HOP-0 baseline r578 `fe15904dd` with the same pin (both A–D PASS), so it is a pre-existing environment/gate
  issue, not a HOP-5 regression; one earlier pinned HOP-5 run also had C fail once then passed on reruns
  (run-to-run sensitivity). Recorded `REPORTED`.
- **Cross-arch (fingon, gfx1100, ROCm 10.2.0-gfx1100, carry bundled and built):** build **ok**; 9B Q8_0 greedy `aa6691ba9089` == gfx1201/HOP-4; `FLASH_ATTN_EXT` **7936/7936**;
  `MUL_MAT` q8_0 **133/133**; `MUL_MAT_FUSION` **1982/1982**; `test-logits-width-probe RS=0` on 9B Q8_0 P=256/508
  **PASS** worst maxdiff 0 (the 4B model is absent on fingon).
- `scripts/check-gpu-faults.sh --since '3 hours ago'` clean (kernel journal + hop-5 logs).
- Evidence recorded on tree `235498e35c9016f375fc26c6d344a2f505f9b80a` for `coherence`, `gate-prefill-logits`,
  `test-backend-ops`, `test-logits-width-probe`, `gate-gdn-epi`, `gate-kv-admit`, `gate-server-text-reuse`,
  `gate-cache-ram`, `gate-prefill-fairness`, `gate-prefill-duty`, `gate-prefill-progress`,
  `test-server-component`, `test-kv-cache`, `test-arg-parser`, `test-llama-archs`, `test-mtmd-model`,
  `test-mtmd-impl`, `nemochonk-model`, `check-gpu-faults`, `cross-arch-fingon`, and
  `gate-park-idle-slots` (`REPORTED`).

No structural stop, no re-cut, no new decision needed. Owed at re-cut: regenerate generated docs +
`check-gen-docs.sh`; `check-offline-tests.sh` (now includes `--dkl-probe`/`--probe-chunks` and `--moe-cache-fit`).

---

## HOP-6 — NextN hidden width / `n_embd_out`, arg.cpp compile split, HIP compression (#76–#83) — DONE 2026-12-20

**Landed:** `611fd6b58..3fc1b0741` (8 commits, #76–#83), all carried via `hop.sh`. Carry tip
`b1adb77fc99eea9c01e6cd2a3aa03accbc56bb5d`, tree `bd295c79320f79c4d147eb483ec145c08f14fdfe` (`origin/master`
re-checked per T-42: still `18e1bd7e5`).

**Commits:** `77ea610b2` llama NextN hidden-state width separated from `n_embd_out` (D405/T-103, 15 files),
`414ec44fc` ui HF share dialog, `518320e0f` vocab ugm tokenizer byte fallback, `9f7ebbcb9` vocab
`clean_spaces` default false for exaone-moe, `2af321339` ui demo audio, `28c8a81a9` common arg.cpp compile-time
split (T-113), `42d85ab2d` ggml-hip embedded device-code compression default ON (T-114; revert `5079a9723`
kept for HOP-8), `3fc1b0741` ci backend-ops workers.

**Conflicts and resolutions (union, delivery capability preserved; D405 widen-not-rename):**
- **`77ea610b2` (3 conflicted: `common/speculative.cpp`, `src/llama-context.cpp`, `src/models/qwen4exp.cpp`;
  auto-merge also replaced `n_embd_out_impl` assignments in deepseek4/deepseek41/qwen4exp — restored beside the
  new fields):** kept every delivery `n_embd_out_impl` assignment AND added upstream's
  `n_embd_nextn_impl` in `qwen4exp.cpp`/`deepseek4.cpp` (both = `hc_mult * n_embd`) and
  `deepseek41.cpp` (`n_embd_out_impl = n_embd`, `n_embd_nextn_impl = 0`).  `n_embd_nextn()` therefore returns
  the wide nextn width while `n_embd_out()` stays wide, so the delivery `embd_row`/`gate-embeddings.sh`
  row-width contract and its non-vacuity hold (`n_embd=2048`, `n_embd_out=8192` on Qwen4).  In
  `common/speculative.cpp` kept the `LLAMA_MTP_VOCAB_FALLBACK` block and switched width reads/assert to
  `llama_model_n_embd_nextn`.  In `src/llama-context.cpp` kept the delivery device `h_nextn` branch and
  `nextn_unneeded` bookkeeping, switched its row width to `n_embd_nextn`, and in `output_reserve` kept
  `n_embd_out` and added `n_embd_nextn` (the upstream unused local `n_embd` was not kept because delivery's
  layer-input host reserve has its own).  `qwen4exp.cpp` MTP head keeps the delivery `hc_dim`/`n_embd_out()`
  assert and adds upstream's `n_embd_nextn()` assert; `inp->h`/input use `n_embd_nextn()`.  Other upstream
  hunks (hparams field/accessor, `llama_model_n_embd_nextn`, batch state width, imatrix, glm5-next assert)
  auto-merged cleanly and were read.
- **`28c8a81a9` `common/arg.cpp`:** adjacent-insertion conflict; kept delivery's
  `common_params_moe_cache_total`/`common_params_moe_cache_cpu_share` helpers verbatim and added upstream's
  `optnone`/`optimize("O0")` attribute block on `common_params_parser_init`.  Every delivery option, help text
  and handler retained (T-113); generated docs regeneration + `check-gen-docs.sh` remain owed at re-cut.
- **`42d85ab2d` `ggml/src/ggml-hip/CMakeLists.txt`:** kept the delivery per-arch variant / arch-probe block
  and added upstream's `GGML_HIP_OFFLOAD_COMPRESS` `--offload-compress` block after the device-pass include.
  Both this commit and HOP-8's revert `5079a9723` stay in order (T-114).
- **`518320e0f`/`9f7ebbcb9` vocab:** auto-merged additive (ugm byte fallback; exaone-moe `clean_spaces=false`);
  delivery vocab paths preserved (T-3 multiset OK for `llama-vocab.cpp`).
- **T-3/T-74 audit:** multiset `DIFFERS` only on pre-existing residues plus one spacing-only re-expression in
  `qwen4exp.cpp` (assert line kept in substance with the new `n_embd_nextn` assert beside it); per-line missing
  delivery `+` lines: `common/common.cpp` 1 (HOP-4 alignment), `src/llama-context.cpp` 2 (HOP-5 re-expressions),
  `src/models/qwen4exp.cpp` 1 (assert spacing), plus pre-existing `fattn.cu`/`fattn-mma-f16.cuh`/`fattn-tile.cu`/
  `mmid.cu`/`mmvq.cu`/`tests/CMakeLists.txt`/`server-context.cpp` residues.  No delivery arm/knob/kernel/
  instance/block lost; MoE cache separate/dormant (D402), qwen4exp delivery graph intact (D403).

**Verification on tree `bd295c793`:**
- `tools/preserve.py --before 611fd6b58 f1b8150a7 --after 3fc1b0741 HEAD` **PASS** (0 LOST/0 RENAMED; 7733 FA
  instances, 1195 added files, 19 CLI options, 204 `#define`s, 619 env vars; 24 pre-existing dead tile instances
  noted).
- `~/bin/build-llama-rocm` (`all`) **ok** at the tree.
- coherence 4B Q8_0 3-GPU tensor seed42 `1c5d32ac537d` == HOP-0…5.
- `scripts/gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %` against the existing base (not re-recorded).
- `test-backend-ops -o FLASH_ATTN_EXT` **7992/7992** on each of 3 gfx1201 devices, 4/4 backends (devices 0/1 in
  `hop6-fa.log`, device 2 in a separate pinned run).
- `scripts/gate-embeddings.sh` **PASS** 4/4 with `EMBD_MODEL` set to the local split filename
  (`Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`; n_embd=2048, n_embd_out=8192): arms 1-3 width 2048, control 4B
  width 2560.  D405/T-103 correctness verified.
- **qwen4exp MTP/NextN model-load + decode arm:** Qwen4-35B-A3B Q4_K_M 3-GPU `-sm tensor`, seed42, 16 tokens,
  `ROCBLAS_USE_HIPBLASLT=0` + `MOE_EXPERT_HEATMAP=load`: no-MTP `21760620d4ab` ==
  `-md mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-type draft-mtp` `21760620d4ab` (generation 87.1 -> 112.9 t/s).
- `test-arg-parser` all tests OK; `test-chat` All tests passed; `test-llama-archs`
  (`qwen4exp|deepseek4$|glm5-next|exaone`) **32/32 OK** and `deepseek41` **4/4 OK** separately (the combined run
  OOMs on GPU after the deepseek4 Host-expert case — pre-existing test-order accumulation, not a hop regression;
  deepseek41 passes alone).
- **Cross-arch (fingon, gfx1100, ROCm 10.2.0-gfx1100, carry bundled/built there):** build **ok** with
  `--offload-compress`; 9B Q8_0 greedy `aa6691ba9089` == prior fingon/gfx1201; `FLASH_ATTN_EXT` **7936/7936**;
  `test-arg-parser` OK; `test-chat` OK.
- `scripts/check-gpu-faults.sh` clean (kernel journal + all hop-6 local and remote logs).
- Evidence recorded on tree `bd295c79320f79c4d147eb483ec145c08f14fdfe` for `coherence`, `gate-prefill-logits`,
  `test-backend-ops`, `gate-embeddings`, `qwen4exp-mtp-arm`, `test-arg-parser`, `test-chat`, `test-llama-archs`,
  `check-gpu-faults`, `cross-arch-fingon`.

No structural stop, no re-cut, no new decision needed.  D405 union implemented and verified (both
`n_embd_out_impl` and `n_embd_nextn_impl` kept).  Owed at re-cut: regenerate generated docs +
`check-gen-docs.sh`; `check-offline-tests.sh` (accumulated `--dkl-probe`/`--probe-chunks`, `--moe-cache-fit`).

---

---

## HOP-7 — tests split, compute-buffer sharing, upstream CUDA TQ1_0/TQ2_0 (#84–#90, REQUIRED re-cut) — DONE 2026-12-20

**Landed:** `3fc1b0741..e3f4539a8` (7 commits, #84–#90), carried via `hop.sh`. Carry tip
`73de6c81086e3a02f8103251d2c5b4ae0204bbb2`, tree `7dc8e8b3b9da3b3d66f2c6de59e688928ca8dd56`.
**Re-cut DONE:** `rebase-261220/set` tip `9bde9cdfeaf2adc125d2d0812dc872aa6771a35b`, tree `7dc8e8b3` == carry;
`release.json` regenerated for base `e3f4539a8` (base_tree `521a92bf`), 20 official + 1 temporary = 21 default,
0 optional, release string inherited `v20-c4b6890f8-r578`, derived tip `9bde9cdfe`.

**Commits:** `ef5421c58` tests split into `tests/test-backend-ops/{attention,conv,fusion,gemm,recurrent,other,common,main,example}.cpp` (modify/delete on the old file), `87a9305f0` jinja dictsort, `c000059b9` llama do not share compute buffers with split mode tensor, `775593b4b` cuda add TQ1_0/TQ2_0 support, `baee2e4c9` ui sidebar spacing, `630552ef9` tests run test_share_prompt without op offload, `e3f4539a8` metal MUL_MAT_ID rows.  `origin/master` re-checked per T-42: still `18e1bd7e5`.

**Conflict resolutions (union; delivery mechanism preserved):**
- **`ef5421c58` tests split (D404/T-100):** never resurrected `tests/test-backend-ops.cpp`, never dropped a test.
  Took upstream's split tree and CMakeLists; deleted the old `.cpp`; ported every delivery `+` line (1598 added
  lines; 46 lines of the `test_case::eval` callback were de-indented -4 in `common.cpp`): harness hooks
  `LLAMA_TEST_SEED`/`LLAMA_TEST_OP_NMSE`/`GDN_DBG_*` in `common.cpp`; `ggml-ext.h/ggml-hc.h/ggml-qsa.h`
  includes in `common.h`; `test_hc_*`/`test_indexer_*`/`test_flash_attn_qsa` structs and cases into `fusion.cpp`
  (whole-graph), `other.cpp` (new-op), `attention.cpp` (FA/QSA); `test_gated_delta_net*`/`test_argsort` etc. into
  `recurrent.cpp`/`other.cpp`; block 0004's 15 q8_0/q4_0 K/V FA cases into `attention.cpp`; block 0006's 24 MMB
  dense/routed cases into `gemm.cpp`/`fusion.cpp`; added `GGML_OP_FLASH_ATTN_QSA` to `test_op_group`'s attention
  group, `group()` overrides for `test_gated_delta_net` (RECURRENT) and `test_indexer_fill` (OTHER), updated
  `static_assert(GGML_OP_COUNT == 110)`; `--check-groups` passes all 39468 cases.
- **`775593b4b` CUDA TQ1_0/TQ2_0 (D401/T-101):** delivery block `0009` stays the active TQ path (tq.cu/tq.cuh,
  contributor authorship/credit, `GGML_CUDA_TQ`, `supports_op`/`ggml_cuda_mul_mat` routing, `gate-tq.sh`).
  Upstream support is unioned additively: `convert.cu`/`dequantize.cuh`/`vecdotq.cuh`/`getrows.cu`/
  `ggml-cuda.cu`/`mmq.cu`/`mmq-load-tiles.cuh`/`mmq-config-*.cuh`/`quantize-types.cuh`/`mmvq.cu` plus TQ template
  instances.  `mmq.cuh`: kept the delivery 4-arg `ggml_cuda_mmq_util_funcs` (write_back + prec_src1) and added
  upstream's TQ cases with Q8_0 dp4a/mma write-back; `mmvq.cu`: kept the delivery moved-selector headers and
  ported upstream's TQ cases into `mmvq-vecdot.cuh`; `mmvq.cu` TQ switch calls adapted to the delivery
  no-`type_dst` signature; `quantize.cu`: kept the delivery move of `mmq_get_q8_1_ds_layout` to
  `quantize-types.cuh` and added the TQ ds-layout cases there; removed duplicate upstream TQ cases in
  `convert.cu`/`getrows.cu` (delivery's existing row/kq cases kept); added `dequantize_tq{1,2}_0_float2` wrappers
  in `convert.cu` to disambiguate the upstream float2 overload from the delivery template for the nc cast arms.
  **D401 report:** no delivery TQ retirement.  Upstream's own `ggml_cuda_should_use_mmq` disables TQ MMQ on AMD
  (`mmq_supported = !GGML_CUDA_CC_IS_AMD`), and the delivery `supports_op`/`mul_mat` dispatch routes TQ to
  `tq.cu` on HIP; the upstream MUL_MAT TQ arm is therefore inert on this RDNA delivery and there is no competing
  dispatch.  `gate-tq.sh` **PASS 18/18** (NMSE exactly 0 on 61 MUL_MAT + 16 GET_ROWS, three-arm text identity,
  census default/fuse-off/CPU-off, dense neutrality) — delivery TQ remains the measured, bit-identical path.
- **`c000059b9` compute-buffer sharing (T-106):** union in `src/llama-context.cpp`: the delivery's Meta-backend
  decline and `LLAMA_SHARE_COMPUTE_BUFFERS=0` kill switch stay in `sched_shareable()`, upstream's
  `LLAMA_SPLIT_MODE_TENSOR` decline stays in `sched_shared_parent()`; neither hides the other.  `gate-meta-slot.sh`
  **PASS** (plain == mtp_fused == mtp_chain `50ef4385ff0b`, role arm diverges `a3165603391a`), graphs-reused census
  **PASS** (Qwen4-35B-A3B Q4_K_M + MTP sidecar 3-GPU tensor: Meta-decline line fired, `graphs reused=3`,
  `reallocs=0/2`).
- Other commits (`87a9305f0`, `baee2e4c9`, `630552ef9`, `e3f4539a8`) auto-merged; `test_share_prompt.py` adapted
  to the new `tests/` layout with op offload disabled as upstream does.

**T-3/T-74 audit:** delivery `+` multiset `DIFFERS` only on pre-existing hop residues and files where upstream
added lines (measured delivery-line missing count 0 on `convert.cu`, `getrows.cu`, `mmq.cuh`,
`quantize-types.cuh`, `quantize.cu`); T-74 missing delivery lines only the pre-existing re-expressions
(`fattn-mma-f16.cuh`, `mmvq.cu`, `llama-context.cpp`, `qwen4exp.cpp`, `common/common.cpp`, `fattn.cu`, `mmid.cu`,
`server-context.cpp`); all 1598 test-file added lines survive in the split group files (1552 exact + 46
de-indented).  No delivery arm/knob/kernel/instance/block lost; MoE cache separate/dormant (D402), qwen4exp
delivery graph intact (D403), D405 NextN union intact.

**Re-cut (PROCEDURE.md §6):** rebuilt the 21-block chain on pristine `e3f4539a8` from the previous r578 line
ownership mapped onto the carry tree (ownership reconstruction with git-simulated old-chain blame/deletion;
test-split lines re-homed to the new group files; `common/arg.cpp` re-attributed with git Myers diff and old
block-0000 fragments re-homed to block 0017; `quantize.cu` deletions to block 0007), then ran
`scripts/recut-chain.py` with R2(c) symbol deferral (4 closure edges) to materialise `rebase-261220/set` at
tree `7dc8e8b3` == carry tree.  `make-patches.sh`/`make-release.sh` regenerated patches, `rdna-boosts-all.patch`
and `release.json`.  `validate-set.sh` **PASS** (strict 21/21 fresh tarball, tree match, closure strict **0**,
syntax **72** <= ratchet 76, credit 0 debt, rung 0 unexplained with decision rows added, Windows/macro/churn
checks OK); `check-block-closure.py --strict` 0; `check-credit.sh` 0 debt; `check-gen-docs.sh` PASS (no docs
regeneration needed); `check-offline-tests.sh` PASS (4 environment-exempt tests).
- `patches/FILE-SET-RETIREMENTS.tsv`: 9 HOP-7 transition rows added (3 `tests/test-backend-ops.cpp` split
  retirements for blocks 0000/0004/0006; 6 attribution SHrunk rows: topk-moe 0000, ggml.c 0001/0010,
  dsv4-hc.cu 0001, ggml-backend-meta.cpp 0003, topk-moe 0003 rows).
- `patches/BLOCK-CLOSURE-ALLOW.tsv`: 2 HOP-7 attribution rows added (`TOPK_MOE_SUM_ROWS_SHORT_NCOLS` block 0003 ->
  0006, `dsv4_f2bf` block 0010 -> 0012).
- `scripts/check-hub-header-churn.py`: on a re-base the previous tag's patches must be applied to the previous
  tag's own `release.json.base`, not the new base (the old 0003 patch cannot apply to drifted e3f4539a8 hub
  headers).  Minimal per-side base fix; re-base-aware churn check then PASS.

**Verification on tree `7dc8e8b3`:**
- `tools/preserve.py --before 3fc1b0741 b1adb77fc --after e3f4539a8 HEAD` **PASS** (0 LOST/0 RENAMED; 7733 FA
  instances, 1195 added files, 19 CLI options, 204 defines, 619 env vars; 24 pre-existing dead tile instances).
- `~/bin/build-llama-rocm` (`all`) **ok** at tree; `--check-groups` 39468/39468 correct groups.
- coherence 4B Q8_0 3-GPU tensor seed42 `1c5d32ac537d` == HOP-0…6.
- `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %` against existing base (not re-recorded).
- `test-backend-ops`: `FLASH_ATTN_EXT` **7992/7992** x3 devices, `MUL_MAT` **3116/3116** x3, `MUL_MAT_ID`
  **1764/1764** x3, 4/4 backends each.
- `gate-tq.sh` **PASS** 18/18; `gate-meta-slot.sh` **PASS**; graph-reuse census **PASS**.
- `check-offline-tests.sh` **PASS**; `check-gen-docs.sh` **PASS**; `check-credit.sh` **PASS**;
  `check-block-closure.py --strict` **0**; `check-block-syntax.py` 72 <= 76; `validate-set.sh` **PASS**.
- **Cross-arch fingon (gfx1100, ROCm 10.2.0-gfx1100, carry bundled/built):** build rc0; `--check-groups` 39468
  OK; `FLASH_ATTN_EXT` **7936/7936**; `MUL_MAT` **3116/3116**; Qwen3.5-9B Q8_0 greedy `aa6691ba9089`.
- `scripts/check-gpu-faults.sh` clean (kernel journal + all local/remote logs).
- Evidence recorded on tree `7dc8e8b3b9da3b3d66f2c6de59e688928ca8dd56` for `coherence`, `gate-prefill-logits`,
  `test-backend-ops`, `gate-tq`, `gate-meta-slot`, `graph-reuse-census`, `check-offline-tests`,
  `check-gen-docs`, `check-gpu-faults`, `cross-arch-fingon`.

## HOP-8 — server unified-KV preempt, sparse-tile FA mask, create_memory move, HIP compression revert (#91–#105) — DONE 2026-12-20

**Landed:** `e3f4539a8..58a8fd55d` (15 commits, #91–#105) carried with `hop.sh` onto `73de6c810`; carry tip
`f656d5b914d00c1504cdff9d217239cce48324d5`, tree `27ad375e283e2514f3d881f266f7fdad0b88a850`.  No re-cut
(check re-cut assessed: no structural stop / no delivery block file lost; `patches/` + `release.json` stay at
HOP-7 set; final REQUIRED re-cut is HOP-12).  Commits carried clean: T5 validation, jinja numerics, SVE q4_k
gemv, `000778bff` moe-cache in-graph lookup, SpacemiT IME2/prefix, OpenCL adreno name, CI log waits, plus the
resolved ones below.

**Conflicts/resolutions (union, delivery mechanism preserved):**
- **`a537382b2` server pause/recompute when unified KV is full (D406/T-104):** conflicts in
  `tools/server/server-context.cpp` and `server-slot-sched.cpp`.  Kept every delivery field (`prefill_fair`,
  `prefill_chunk`, `prefill_skew`, `prefill_duty`, `slot_next`) and added `n_slot_release`; `select()` keeps the
  delivery KV admission verdict first and adds upstream's paused-request check after it; `pop_deferred_task`
  renamed to upstream `pop_deferred_tasks` (leftover `-1` call fixed; `server-queue.{cpp,h}` auto-merged).
  Two integration fixes: (1) added `SLOT_STATE_PREEMPTED` remaining recompute tokens to `share_prompt_budget()`
  and capped the PREEMPTED batch branch by `prompt_budget`/`min(n_batch, n_batch_fill)` — without this the
  delivery fair-share gate held a paused slot at budget 0 forever (deadlock reproduced by gate over0);
  (2) gated upstream preemption on `kv_admit && kv_full_stop`, so the delivery kill-switch arms `over0` and
  `full0` still reproduce the pre-amendment HTTP 500 paths.  `gate-kv-admit.sh` **PASS** (all arms) and
  `--self-test` **PASS** (23 failing checks).
- **`9eb67f8fe` sparse-tile FA masking/tuning (T-110):** conflict `fattn-tile.cuh` body guard.  Kept the delivery
  r401/D109 rule (sparse tile arm compiled out of RDNA builds): `#ifndef GCN` body guard and
  `#if defined(GGML_USE_HIP) && defined(GCN)` predicate/dispatch/`..._tile_shall_use_sparse` gate unchanged;
  wrapped upstream's new HIP sparse-tile dispatch block in `fattn.cu` with the same
  `defined(GGML_USE_HIP) && defined(GCN)` guard.  Carried upstream's shared mask-compaction kernel,
  combine-results tuning and MMA sparse changes.  No delivery arm/instance removed; D407 opened for the
  question of measuring/enabling upstream's new RDNA3/4/CDNA sparse-tile path.
- **`b8cf501a3` move `create_memory` into model classes (T-102):** conflict `src/llama-model.cpp`; 30
  `src/models/*` + `models.h` + `llama-model.h` auto-merged.  Rebuilt upstream's new base `create_memory`,
  `get_memory_layers`, `create_memory_attn`, `get_memory_layers_trunk` and re-homed every delivery hook:
  `rs_replay` on `llama_memory_hybrid_iswa` (upstream base call omitted it while delivery ctor requires it);
  `kv_pool`/`kv_pool_cells` on `hybrid_idx`/`hybrid`; the MTP draft KV window (`llama_spec_draft_kv_cells`,
  `mtp_kv_size`/`mtp_n_swa`/`mtp_swa_type`, `swa_ring`) moved into `create_memory_attn`'s plain cache branch;
  added `llama_model_qwen4exp::create_memory` override + declaration (hybrid-idx when `LLAMA_MTP_SPARSE` and
  indexer present, else `create_memory_attn` with `il >= n_layer` filter, else `llama_model_base::create_memory`)
  preserving blank-graph/plain-dense arm.  T-74 missing llama-model.cpp lines all accounted for as re-homed
  (qwen4exp override, kv_pool args, draft-window block) or comment-only (`false, // rs_replay` note); qwen4exp
  MTP arm text `21760620d4ab` both with/without draft sidecar.  `preserve.py` PASS.
- **`5079a9723` revert HIP compression (T-114):** kept delivery per-arch backend block in
  `ggml/src/ggml-hip/CMakeLists.txt`, removed the `GGML_HIP_OFFLOAD_COMPRESS`/`--offload-compress` block reverted
  by upstream; `ggml/CMakeLists.txt` option auto-removed. Both #82 (`42d85ab2d`) and #104 carried in order.
- **`000778bff` moe-cache in-graph lookup (D402):** auto-merged (`src/llama-moe-cache.cpp` init reorder);
  delivery's `llm_split_mode_is_tensor_like(model.split_mode())` and `GGML_OP_RESHAPE` `sel` cross-check intact;
  upstream cache stays dormant; `gate-moe-cache-cli` A–E PASS (F SKIP, no pre-fix binary).
- Other commits auto-merged; `58a8fd55d` test preemption count adaptation + CI log-wait fixes applied.

**Verification on tree `27ad375e`:** `tools/preserve.py --before e3f4539a8 73de6c810 --after 58a8fd55d HEAD`
**PASS** (7733 FA instances, 1195 added files, 19 CLI options, 204 defines, 619 env vars; 0 LOST/0 RENAMED; 24
pre-existing dead tile instances); T-3/T-74 missing delivery lines: `ggml/CMakeLists`/`ggml-hip/CMakeLists`
compression option intentionally reverted, `src/llama-model.cpp` hooks re-homed, `server-context.cpp` old
`pop_deferred_task(-1)` renamed, `test_share_prompt.py` three assertions replaced by upstream CI log-wait fixes.
`~/bin/build-llama-rocm` `all` **ok**; coherence 4B Q8_0 3-GPU tensor `1c5d32ac537d` == HOP-0…7;
`gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %`; `FLASH_ATTN_EXT` **7992/7992** x3 devices;
qwen4exp MTP arm `21760620d4ab`; `gate-kv-admit.sh` PASS + `--self-test` PASS (23 failing); `gate-cache-ram` PASS;
`gate-prefill-fairness` PASS; `gate-prefill-duty` PASS; `gate-server-text-reuse` 20/20 PASS;
`gate-prefill-progress` PASS; `test-server-component` **83 tests / 587 assertions / 0 failures**; `gate-park-idle-slots`
A–D + compaction PASS and E==E1 pre-existing failure (REPORTED, same as HOP-4/5 baseline); `check-gen-docs.sh` PASS
(new `--kv-unified-preempt` option already in generated docs); `test-arg-parser` OK; `test-chat` PASS;
`check-offline-tests.sh` PASS (4 environment-exempt; set unchanged at `e3f4539a8`); `gate-moe-cache-cli` A–E PASS;
`check-gpu-faults.sh` clean.  **Cross-arch fingon (gfx1100):** build ok; `FLASH_ATTN_EXT` **7936/7936**; 9B Q8_0 greedy `aa6691ba9089`; `test-server-component` 83/587.  Evidence recorded on tree
`27ad375e283e2514f3d881f266f7fdad0b88a850` — see `gate-evidence.sh show --tree 27ad375e`.

## HOP-9 — Glimmer 1.5, vocab regex engine, attention output gate, MXFP4 few-row MMQ (#106–#120) — DONE 2026-12-20

**Landed:** `58a8fd55d..b1c080690` (15 commits, #106–#120) carried with `hop.sh` onto `f656d5b91`; all 15
auto-merged (no manual git conflicts); carry tip `ccaa79acb13fccabbc5446dcdbd2b97255b10c64`, tree
`d8ac284a5375f88b22a22c1f204be676ae65723c`.  No re-cut.  Commits: `b4db4ebf8` Glimmer 1.5 vision/video
(mtmd+converter, `muse-glimmer-1.5`), `a4e65a860` OpenCL dp4a MoE, SYCL commu_fast/BF16/ADD-UT, `22089e2be`
WebGPU wg_size, `af0cdb0a1` vocab dedicated pre-tokenizer regex engine (`src/llama-vocab-regex.{cpp,h}`,
`llama-vocab.cpp`, `unicode.*`, CMake), `e922afc6e` mtmd video chunks, `79513e8fb` attention output gate
strided view, `76559a2ae` regex match init, `fc811bad2` CUDA few-row MMQ for MXFP4 (`mmq-few.cu`, `gemm.cpp`),
CI/UI commits.

**Audit / resolutions:**
- **#106 Glimmer 1.5:** additive mtmd/converter tables/graphs; delivery block `0018` preserved; `test-mtmd-model`
  **99 OK / 0 FAIL / 4 TODO / 1 not covered** (includes `muse-glimmer-1.5`), `test-mtmd-impl` **31 tests / 904
  assertions / 0 failures**.
- **#112 vocab regex engine:** replaced `std::regex` with the new engine; all delivery `llama-vocab.cpp` added
  lines survived T-74 (0 missing); delivery vocab paths retained; ctest tokenizer/unicode/chat **21/21 Passed**
  (incl. `test-tokenizer-0-*`, `test-tokenizer-1-llama-spm`, `test-unicode`, `test-chat*`); `test-chat` all passed.
- **#116 attention output gate (D403/T-108):** carried in upstream-owned `clef`/`clover-moe`/`qwen35`/`qwen35moe`/
  `qwen3next`; in delivery-owned `src/models/qwen4exp.cpp` the upstream hunk was reverted to the delivery graph
  (`gate = ggml_cont_2d(...)` + 2-D mul), per D403 (delivery graph default; op-level measurement owed, no TODO
  filed).  qwen4exp MTP target text stays `21760620d4ab`.
- **#119 MXFP4 few-row MMQ (T-109):** `mmq-few.cu` additive; `tests/test-backend-ops/gemm.cpp` auto-merged
  adding `GGML_TYPE_MXFP4` to the existing upstream few-row/skipped-slot lists — existing delivery types/cases
  preserved (T-74 missing lines are only those two upstream type-list lines re-expressed with MXFP4 appended).
- Other commits (OpenCL/SYCL/WebGPU/CI/UI) auto-merged; UI T-74 differences are upstream's own `#120` rewrite of
  earlier carried UI commits, not delivery-owned code.

**Verification on tree `d8ac284a`:** `tools/preserve.py --before 58a8fd55d f656d5b91 --after b1c080690 HEAD`
**PASS** (7733 FA instances, 1195 files, 19 options, 204 defines, 619 env vars; 0 LOST/0 RENAMED; 24 pre-existing
dead tile instances); `~/bin/build-llama-rocm` `all` **ok**; coherence 4B Q8_0 3-GPU tensor `1c5d32ac537d` ==
HOP-0…8; `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %`; `FLASH_ATTN_EXT` **7992/7992** x3 devices;
`MUL_MAT` **3123/3123** x3 devices (4/4 backends); `test-logits-width-probe RS=0` 4B Q8_0 **PASS** P=256 and
boundary P=508 worst maxdiff 0; qwen4exp MTP sidecar target text `21760620d4ab` == no-MTP; `test-mtmd-model`
99 OK / 0 FAIL / 4 TODO; `test-mtmd-impl` 31/904; ctest tokenizer/unicode/chat 21/21; `test-chat` PASS;
`check-gen-docs.sh` PASS; `check-gpu-faults.sh` clean.  **Cross-arch fingon (gfx1100):** build ok; 9B Q8_0 greedy
`aa6691ba9089`; `FLASH_ATTN_EXT` **7936/7936**; `MUL_MAT` q8_0 **133/133**; `test-logits-width-probe RS=0`
**PASS** P=256/508 worst maxdiff 0; `test-mtmd-model` **99 OK / 0 FAIL / 4 TODO** (evidence `cross-arch-fingon`).
Evidence recorded on tree `d8ac284a5375f88b22a22c1f204be676ae65723c` for coherence, gate-prefill-logits,
test-backend-ops, test-logits-width-probe, qwen4exp-mtp-arm, test-mtmd-model, test-mtmd-impl, test-chat,
test-tokenizer, check-gen-docs, check-gpu-faults and cross-arch-fingon.

## HOP-10 — NemoChonk recurrent rollback, KV re-create on FA-disabled, server n_ctx (#121–#135) — DONE 2026-12-20

**Landed:** `b1c080690..67c5ad3dd` (15 commits, #121–#135) carried with `hop.sh` onto `ccaa79acb`; carry tip
`b03f62e14a0aaa096dbd3beb64c135ac855323d5`, tree `2c32f9ae0525981bd416ace2397336098845575c`.  No re-cut.
`origin/master` re-checked (T-42): still `18e1bd7e5`.  Commits: opencl group-norm fusion/partial groups, test
MUL_MAT_EPILOGUE tolerances, vulkan FA scratch/narrow-N/Q2_K/im2col/scalar-FA/RDNA commits, mtmd Muse Glimmer
video sampling + BF16 accumulation, `3e3b48794` server router `context_length` = allocated per-slot n_ctx,
`8f3abefc7` llama re-create KV cache when flash attention resolves disabled, `075e6c75d` server drop u8path(),
`67c5ad3dd` NemoChonk recurrent rollback + delta-net householder steps.

**Conflicts/resolutions (union, delivery mechanism preserved):**
- **`50e24fd01` vulkan scalar FA shader (`ggml-vulkan/vulkan-shaders/flash_attn.comp`):** kept the delivery's
  `any_live`/`any_mask` masked-cell V-read skip invariant (gfx1151 WMMA +-0.0 leak) and moved upstream's
  `V_PREFETCH` block AFTER the `!any_live` continue so a fully masked column never reads V; adopted upstream's
  `USE_EXP2`/`LOG2E`/`load_v`/`fma` union in both the masked-row and full-row accumulation arms.  Vulkan-only.
- **`67c5ad3dd` NemoChonk rollback (`src/llama-context.cpp`):** kept the delivery rollback narrative comment and
  added upstream's `LLM_ARCH_NEMOCHONK` to the `cparams.rs_replay` architecture list (delta-net rollback
  enabled); the other 6 files (`llama-arch.cpp`, `llama-graph.*`, `llama-memory-recurrent.cpp`,
  `models/delta-net-base.cpp`, `test-llama-archs.cpp`) auto-merged (householder `n_steps`/`n_pend_gdn` union with
  delivery `rs_replay` pending columns; verified by NemoChonk decode + MTP arm).
- **`8f3abefc7` KV re-create (`llama-context.*`), `3e3b48794`/`075e6c75d` server:** auto-merged; read every hunk
  (T-3): `params_mem` kept for the FA-disabled recreate via `model.create_memory` (delivery hooks preserved),
  `mem_other` nulled after; router `resolve_slot_context_length` additive `/models` + `/v1/models` field.
- **Audit (T-3/T-74):** multiset DIFFERS only on pre-existing residues + resolved `flash_attn.comp` (2 delivery
  lines re-expressed with `fma`) and `llama-context.cpp` (2 pre-existing HOP-5 re-expressions); every other
  shared file has 0 missing delivery `+` lines.  MoE cache separate/dormant (D402); qwen4exp graph untouched (D403).

**Verification on tree `2c32f9ae`:**
- `tools/preserve.py --before b1c080690 ccaa79acb --after 67c5ad3dd HEAD` **PASS** (0 LOST/0 RENAMED; 7733 FA
  instances, 1195 files, 19 options, 204 defines, 619 env vars; 24 pre-existing dead tile instances).
- `~/bin/build-llama-rocm` (`all`) **ok**.
- coherence 4B Q8_0 3-GPU tensor seed42 `1c5d32ac537d` == HOP-0…9.
- `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %` against the existing base (not re-recorded).
- `test-backend-ops -o FLASH_ATTN_EXT` **7992/7992** x3 devices, 4/4 backends.
- `gate-kv-residency.sh` **PASS** with `SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"` (window/pool/two-request/
  multi-device arms).
- `gate-kv-admit.sh` **PASS** (all arms) and `--self-test` **PASS** (23 failing checks).
- `gate-park-idle-slots.sh` with `ROCBLAS_USE_HIPBLASLT=0` + `MOE_EXPERT_HEATMAP=load`: 8 park/6 unpark moves,
  A–D + post-concurrency compaction PASS, `E != E1` pre-existing failure (baseline/HOP-4/HOP-5 reproduces)
  REPORTED.  Unpinned runs showed the known run-to-run C flip (documented HOP-5 sensitivity, heatmap residency).
- `gate-ckpt-reuse.sh` **PASS** (keep 3 restored checkpoints, 5 vs 8 created, all 4 requests text-identical).
- `gate-rs-empty-copy.sh` **PASS** (reserve -288 nodes, in-place decode -867 nodes, 5 arms text-identical).
- `check-offline-tests.sh` **PASS** (4 environment-exempt tests; set at `e3f4539a8`).
- `test-recurrent-state-depth` 1-GPU and 3-GPU `-sm tensor`: 64 failures = the documented pre-existing
  `n_rs_seq >= 8` Phase-A numeric band (INVARIANTS r416/r417); Phase B/C pass — reported, not a regression.
- NemoChonk Nano 95B Q8_K_XL 3-GPU `-sm layer`: `-n 16` decode `48a3f7167b7e` == HOP-5; MTP sidecar
  `--spec-type draft-mtp` (`-c 4096`) target text `48a3f7167b7e` (exercises householder `n_steps = 3` rollback).
- `test-server-component` **83 tests / 587 assertions / 0 failures**; router `/models` `context_length` manual
  arm PASS (local 4B preset ctx 512 parallel 2: 256 unloaded == loaded `meta.n_ctx` == 256 after unload, not
  `n_ctx_train` 262144; `pytest` absent on box, so upstream `test_router.py` not run — arm done with stdlib HTTP).
- `test-arg-parser` OK; `test-chat` PASS; `test-mtmd-model` **99 OK / 0 FAIL / 4 TODO**; `test-mtmd-impl`
  **32 tests / 932 assertions / 0 failures**; ctest tokenizer/unicode/chat **21/21 Passed**; `test-llama-archs`
  `nemochonk|qwen4exp|qwen35moe` **9/9**; `check-gen-docs.sh` **PASS**.
- **Cross-arch fingon (gfx1100, ROCm 10.2.0-gfx1100):** build ok at tree; 9B Q8_0 greedy `aa6691ba9089` ==
  gfx1201; `FLASH_ATTN_EXT` **7936/7936**; `test-recurrent-state-depth` Phase B/C pass, Phase A documented 80-fail
  band (pass band 1..7, failing from 8).
- `check-gpu-faults.sh` clean (journal + all HOP-10 logs).
- Evidence recorded on `2c32f9ae0525981bd416ace2397336098845575c`: preserve, build, coherence,
  gate-prefill-logits, test-backend-ops, gate-kv-residency, check-offline-tests, gate-ckpt-reuse,
  gate-rs-empty-copy, test-recurrent-state-depth (REPORTED), nemochonk-model, test-server-component,
  test-arg-parser, test-chat, test-mtmd-model, test-mtmd-impl, test-tokenizer, test-llama-archs, check-gen-docs,
  router-context-length, gate-kv-admit, gate-kv-admit-selftest, gate-park-idle-slots (REPORTED), check-gpu-faults,
  cross-arch-fingon.

No structural stop, no re-cut, no new decision.  D406 server union holds.  Owed at final re-cut: new files
`src/llama-vocab-regex.{cpp,h}` and HOP-8 create_memory hooks/qwen4exp override (unchanged from HOP-9).

---

## HOP-11 — MMQ q2_k/Q3_K load re-quants, indexed-bias grouping, Inkling SWA cont, Vulkan BF16 (#136–#150) — DONE 2026-12-20

**Landed:** `67c5ad3dd..1e74fb875` (15 commits, #136–#150) carried with `hop.sh` onto `b03f62e14`; carry tip
`6410c5db0cff9267bb13559cb90868876454f3e5`, tree `11a7203eba7d8924f81f7ca0952326bebb9d21ec`.  No re-cut.
Commits: `cf23f7b4b` inkling2 avoid redundant SWA cont copies, vulkan graph-fail-on-device-lost / command-buffer
reuse / fused MoE / BF16 MUL_MAT+SET_ROWS / Adreno 8-bit pack, `f863e4313` CUDA MMQ q2_k->q8_0 re-quant on load,
`a902b6a89` exact GELU 1+erf cancellation fix, `d2413cefa` CUDA grouped Q heads for indexed bias in MMA FA
(Turing+/Volta, RDNA3 excluded), `03d923fdb` llama validate pooling_type from GGUF, `ca6e2e460` CUDA Q3_K upcast
to q8_0 on load for MMQ MMA, `5ceda6dfc` metal BF16 ops, `517de4be6` vocab Unicode case splitting GPT4O/TEKKEN,
`a5377922f`/`1e74fb875` OpenCL Adreno 850 coopmat GEMM/FA.

**Conflicts/resolutions (union, delivery mechanism preserved; T-109/T-110):**
- **`f863e4313` q2_k->q8_0 (`mmq.cuh`, `quantize.cu`, `quantize-types.cuh`, `mmq.cu`):** kept the delivery 4-arg
  `ggml_cuda_mmq_util_funcs` (write_back + prec_src1) and put upstream's new
  `ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<..., MMQ_Q8_1_DS_LAYOUT_D4>` vec_dot for Q2_K in it; extended the delivery
  `mmq_get_q8_1_ds_layout(type_x, cc)` in `quantize-types.cuh` (common-arch include) with upstream's
  Q2_K D4/D2S6 arch conditional and passed `cc` at all callers (`quantize.cu` + delivery glu/swiglu + `mmq.cu`
  pair asserts; dropped the duplicate function the upstream commit would re-add in `quantize.cu`); config tables,
  `mmq-load-tiles.cuh` (q2_K MMA tile load) and `mmq-vec-dot.cuh` (old q2_K MMA vecdot removed) auto-merged.
- **`ca6e2e460` Q3_K upcast (`mmq.cuh`):** delivery 4-arg util funcs with upstream's split — `AMD_WMMA_AVAILABLE`
  keeps `vec_dot_q8_0_16_q8_1_mma`, all other arches take `vec_dot_q8_0_q8_1_mma<..., D4>`; `mmq-load-tiles.cuh`
  upcast path + `mmq.cu` `should_use_mmq` Q3_K addition auto-merged.  Upstream's removal of its own
  `case GGML_TYPE_Q2_K: return ne11 <= 128` row in the RDNA3/RDNA4_M switch is upstream's own predicate
  (`patches/0003` carried it as context, not delivery code); measured on gfx1100 (fingon) below.
- **`d2413cefa` indexed-bias grouping (`fattn-common.cuh`, `fattn-mma-f16.cuh`, `fattn.cu`):** struct
  `fattn_bias_indexed` gained `gqa_ratio` + `add_bin`; launch passes `init_fastdiv_values(gqa_ratio)` with the
  delivery's `has_bias`/`bias_table` names; added upstream's `tile_bins`/`load_bias_bins` helpers, new
  `flash_attn_ext_f16_add_bias<ncols1,ncols2,nbatch_fa,nstages,oob_check>` (jc column -> grouped Q head,
  staged bins for nstages>1), `zt_gqa` threaded through iter/process_tile/kernel call sites, sinks wrap and
  `head_bias` `for_head` grouping (band branch included), TLS/Turing 32/64-column guards, `nbytes_shared_mask`
  bins sizing, bias variant instantiated for every ncols2 of DKQ 64/128.  `use_gqa_opt` keeps the delivery
  `ggml_cuda_flash_attn_ext_has_mask` + `K->ne[1]` + mask-ne2 rule and allows grouped bias except RDNA3; the
  best-kernel bias branch keeps the delivery's RDNA (`TILE`/NONE) fallback and applies upstream's
  `Q->ne[1]*get_ncols2 >= 64` for Turing+/Volta.  Mixed K/V dispatch/instances unchanged (preserve 7733 FA
  instances; no `gate-mixed-kv --build`).
- **#136 inkling2, #147 metal BF16, #148 vocab Unicode, #149/#150 opencl, Vulkan commits:** auto-merged additive;
  T-3/T-74 read: `inkling2.cpp` 9 added lines intact; `llama-vocab.cpp` 53 delivery lines intact (unicode regex
  engine union); `ggml-vulkan.cpp`/opencl delivery lines intact.
- **Audit (T-3/T-74):** multiset DIFFERS only on pre-existing residues plus resolved files; missing delivery `+`
  lines accounted as re-expressions: `fattn-common.cuh` 1 (gqa_ratio initializer), `fattn.cu` 1 (merged comment),
  `fattn-mma-f16.cuh` 37 (all `zt_gqa`/bias template/head_bias/sinks_f re-expressions + prior HOP-4/8 residues),
  `mmq.cu` 2 (`cc` added), `mmq.cuh` 1 (Q2_K vecdot replaced by upstream's q8_0 one), `quantize.cu` 2 (`cc`
  added), `quantize-types.cuh` 2 (cc signature + Q2_K arch conditional); 0 missing on all other shared files.
  No delivery arm/knob/kernel/instance/block lost; D401/D402/D403 intact.

**Verification on tree `11a7203e`:**
- `tools/preserve.py --before 67c5ad3dd b03f62e14 --after 1e74fb875 HEAD` **PASS** (0 LOST/0 RENAMED; 7733 FA
  instances, 1195 files, 19 options, 204 defines, 619 env vars; 24 pre-existing dead tile instances).
- `~/bin/build-llama-rocm` (`all`) **ok**.
- coherence 4B Q8_0 3-GPU tensor seed42 `1c5d32ac537d` == HOP-0…10.
- `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %` against the existing base (not re-recorded).
- `test-backend-ops`: `FLASH_ATTN_EXT` **7999/7999** x3 devices (+7 indexed-bias cases), `MUL_MAT` **3134/3134**
  x3 devices (4/4 backends), targeted `MUL_MAT type_a=q2_K` **66/66**, `type_a=q3_K` **64/64** x3 devices.
- `test-logits-width-probe RS=0` 4B Q8_0 **PASS** P=256 and boundary P=508, worst maxdiff 0.
- `gate-inkling-decode.sh` **PASS** (A: 5 text arms one hash; B: FUSE_TRACE/MMVQ_RDNA3_TWO_ROWS/wave-pad censuses
  fire and each switch suppresses its own, non-Inkling control inert; C: DEPTH_MIX 44/44, LOOP_CTRL 13/13, PAD
  39/39, FILL 11/11; D: RDNA3_0-only arms 0 lines on gfx1201).
- ctest tokenizer/unicode/chat: **21/22 Passed**; `test-tokenizers-ggml-vocabs` fails on git-lfs pointer files
  (documented environment-exempt; REPORTED); `test-chat*` all passed; `test-arg-parser` all tests OK.
- `test-llama-archs -a inkling2` **2/2 passed**; `check-gen-docs.sh` **PASS**; qwen4exp MTP sidecar target text
  `21760620d4ab` == HOP-9 (D403 delivery graph preserved).
- **Cross-arch fingon (gfx1100, ROCm 10.2.0-gfx1100):** build ok at tree; 9B Q8_0 greedy `aa6691ba9089` ==
  gfx1201; `FLASH_ATTN_EXT` **7943/7943**; `MUL_MAT` q2_K **66/66**, q3_K **64/64**, q8_0 **137/137**;
  `test-logits-width-probe RS=0` 9B Q8_0 **PASS** P=256/508 maxdiff 0.
- `check-gpu-faults.sh` clean (journal + all HOP-11 local logs).
- Evidence recorded on `11a7203eba7d8924f81f7ca0952326bebb9d21ec`: preserve, build, coherence,
  gate-prefill-logits, test-backend-ops, mul-mat-types, test-logits-width-probe, gate-inkling-decode,
  test-tokenizer (REPORTED), test-chat, check-gen-docs, test-arg-parser, test-llama-archs, qwen4exp-mtp-arm,
  check-gpu-faults, cross-arch-fingon.

No structural stop, no re-cut, no new decision.  Next: HOP-12 (`1e74fb875..18e1bd7e5`, 15 commits, **REQUIRED
FINAL RE-CUT**).  Note for HOP-12 re-cut: the upstream `d2413cefa` bias variant now instantiates for every
ncols2 of DKQ 64/128 (upstream's own change; cold build time grows — observed on fingon).

---

## HOP-12 — mtmd batch embeddings, DFlash device check, metal TQ, rms_norm launch bounds, iq2_xs MMQ re-quant (`1e74fb875..18e1bd7e5`, 15 commits, #151–#165) — DONE 2026-12-20

**Landed:** `1e74fb875..18e1bd7e5` (15 commits) carried with `hop.sh` onto `6410c5db0`; carry tip
`4ba3a272e`, tree `98a0be0fb7f0246df441ce51afee9b612f0bb6e2`.  No re-cut at HOP-12 (the final re-cut was
superseded by HOP-13's new snapshot tip).  `origin/master` re-checked (T-42) and had moved to `6a72ead81`
(11 new commits), acted on in HOP-13.

**Conflicts/resolutions:**
- **`f8de65784` `norm.cu`:** union — kept delivery's extra template params (`has_dst16`, `T_convert`,
  `has_kv`) and added upstream's `__launch_bounds__(block_size, 1)` to all six norm kernels.
- **`18e1bd7e5` `mmq.cuh` IQ2_XS:** union — kept delivery's 4-arg `ggml_cuda_mmq_util_funcs` +
  `ggml_cuda_mmq_write_back_mma`, took upstream's re-quant `ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<..., D4>`
  (delivery `mmq_get_q8_1_ds_layout(type_x, cc)` already maps IQ2_XS to D4); configs/load-tiles auto-merged.
- `7e9975545` mtmd batch_ext embeddings (14 shared files), `eb5ae1050` DFlash draft-device check, metal TQ
  `8f504eec6` (additive, D401 delivery block 0009 stays active), OpenCL/SYCL/Metal commits auto-merged additive;
  T-3/T-74 audit: 0 new delivery-line losses (only known HOP-5/11 re-expressions in mmq.cu, mmq.cuh,
  llama-context.cpp).

**Verification on tree `98a0be0f`:** preserve PASS; build ok; coherence `1c5d32ac537d`; KLD `0.000000 / 100.000 %`;
FA `7999/7999` x3; MUL_MAT full `3134/3134` x3; iq2_xs `49/49` x3; norm ops `209/209` x3; width probe RS=0
PASS; `gate-tq.sh` 18/18; `test-mtmd-model` 99 OK/0 FAIL/4 TODO; `test-mtmd-impl` 32/932; `test-chat` PASS;
`test-batch-alloc` 63/442; `test-llama-archs` llama 10/10, qwen3vl 5/5 (gemma4 abort is the pre-existing
INVARIANTS r486 item-4 prune-mask assert, reproduced on 6410c5db0); `--check-groups` 39742; fingon (gfx1100)
PASS (9B `aa6691ba9089`, FA 7943/7943, MUL_MAT 3134/3134, iq2_xs 49/49, width probe PASS); gpu-faults clean.
Evidence recorded on `98a0be0f`.

---

## HOP-13 — GPT-NeoX, MMVQ launch refactor, iq2_s re-quant, Quark + FINAL RE-CUT at `6a72ead81` (11 commits, #166–#176) — DONE 2026-12-20

**Landed:** `18e1bd7e5..6a72ead81` (11 commits) carried with `hop.sh` onto `4ba3a272e`; final carry tip
`436e087ab994ad67988afe938140c1fcf74840c2`, tree `9e8d095f499694ab497652ed1d7ba0204e2bca35`.

**Conflicts/resolutions + in-flight correctness fixes:**
- **`60623daf3` `mmvq.cu` (upstream launch simplification vs delivery reworked MMVQ):** kept delivery's
  ksplit/rpb/GDN-epilogue/cat2/RDNA3_0/grid-pad paths and `calc_launch_params`; added upstream's shared
  `mmvq_has_fusion` helper (delivery superset: gate/x_bias/gate_bias/x_scale/gate_scale/x_scale_channel_dst/
  conv_input), deleted the old `mul_mat_vec_q_switch_fusion` wrapper and inlined its single launch site into the
  dispatch lambda (T-74: 11 intentional re-expressions; no delivery path removed).
- **`9a618ae3f` `mmq.cuh` IQ2_S:** same union as HOP-12 IQ2_XS — delivery 4-arg util funcs/write-back +
  upstream's D4 q8_0 vec_dot for re-quantized IQ2_S.
- **`MUL_MAT_FUSION` failure found and fixed:** pre-existing HOP-11 upstream #33745 NVFP4 `gate_up_only` case
  aborted in `ggml_cuda_mul_mat_vec_q` (scalar/per-tensor NVFP4 scale threaded into a routed `MUL_MAT_ID` while
  the kernel indexes `x_scale[channel_x]` and asserts `nelements == src0->ne[2]`).  Fixed in
  `common-rdna-host.cuh` `ggml_cuda_mm_scale_foldable`: routed `MUL_MAT_ID` per-tensor (scalar) scales are
  declined; the plain `ggml_cuda_op_mul_mat_scale` pass applies them exactly (per-expert scales still threaded).
  Folded into the HOP-13 tip commit; `MUL_MAT_FUSION` 2096/2096 x3 PASS.
- **`check-shlib-symbols` failure found and fixed:** `mmvq-moe.cu` explicit instantiations lacked
  `GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_TQ1_0/TQ2_0)` (missing since HOP-7's upstream CUDA TQ union added TQ
  cases to `mul_mat_vec_q_switch_type`; undefined symbols only visible to GNU ld.bfd consumers).  Added both
  instantiations (block 0006 in the set); `check-shlib-symbols` 16/16 PASS and `gate-tq` 18/18 PASS.
- Auto-merged additive: `3b72f5d93` GPT-NeoX GELU_ERF/activation metadata, `a1b437e12` hexagon manifest,
  `9431a3955` Relic-Y2K convert, OpenCL commits, `6a72ead81` Quark (llama-arch/model/quant/models/tests tables,
  T-1/T-6 append rows).  T-74 per-hop: 0 new losses except the mmvq launch re-expressions; 118 pre-existing
  HOP-8 re-homed llama-model.cpp lines unchanged.

**FINAL RE-CUT at `6a72ead81`:** reconstructed 21-block ownership on pristine `6a72ead81` from the HOP-7 set
chain (`e3f4539a8..9bde9cdfe`) mapped onto the HOP-13 carry tree, materialised via `scripts/recut-chain.py` with
RECUT_DEFER_TSV (1 closure edge `qwen4exp_mtp_sparse_enabled`); final tree byte-identical to carry
`9e8d095f`; set branch
`rebase-261220/set` tip `3784507d3308564fb2ef34d84ec79963008a82ac` (base `6a72ead81`, base_tree
`ad1374cb99ebff22069537737abc469c39f47fc1`, 20 official + 1 temporary = 21 default, 0 optional, release string
inherited `v20-c4b6890f8-r578`).  `patches/BLOCK-CLOSURE-ALLOW.tsv` gained 3 HOP-13 recut attribution rows
(`ggml_backend_meta_device_event_new`, `moe_cache_has_pending_promises`, `qwen4exp_mtp_hnorm_grouped`) while
keeping the HOP-7/HOP-10/HOP-12 rows; no FILE-SET-RETIREMENTS changes needed (rows stay scoped to transition
`v20-c4b6890f8-r578`).  `make-patches.sh`/`make-release.sh` regenerated patches, `rdna-boosts-all.patch` and
`release.json`; `validate-set.sh` PASS (strict 21/21 fresh tarball, tree `9e8d095f`, closure 0 with allowlist,
syntax 61 <= ratchet 76, credit 0 debt, rung 0 unexplained with 5 explained rows, hub-header/windows/macro/
hygiene OK); `check-rung-file-sets.py`, `check-block-closure.py --strict` 0, `check-credit.sh` 0 debt,
`check-gen-docs.sh`, `check-offline-tests.sh` PASS (4 environment-exempt tests).

**Final-tree validation (tree `9e8d095f`, all recorded with `gate-evidence.sh`):** `~/bin/build-llama-rocm`
`all` ok; coherence `1c5d32ac537d`; `gate-prefill-logits.sh` KLD `0.000000 / 100.000 %`; `test-backend-ops`
FA `7999/7999` x3, MUL_MAT `3136/3136` x3, MUL_MAT_FUSION `2096/2096` x3, MUL_MAT_ID `1793/1793` x3,
iq2_s `49/49` x3; width probe RS=0 PASS P=256/508 maxdiff 0; `gate-tq.sh` 18/18; test-mtmd-model 99 OK,
test-mtmd-impl 32/932, test-chat, test-batch-alloc 63/442, test-arg-parser, test-server-component 83/587,
test-llama-archs quark 4/4/gptneox 5/5/inkling2 4/4; ctest tokenizer/unicode/chat 21/22 (git-lfs exempt
`test-tokenizers-ggml-vocabs` REPORTED); `check-shlib-symbols` 16/16; `build-containers --check-module` PASS;
`check-gpu-faults.sh` clean.  **Cross-arch final tree `9e8d095f`:** gfx1100 fingon (build ok, 9B `aa6691ba9089`,
FA 7943/7943, iq2_s 49/49, width probe PASS) and gfx1151 halo synced from r578 (build ok, 9B `aa6691ba9089`,
FA 7943/7943, MUL_MAT q8_0 137/137, width probe PASS).  No tag, no fork `rdna-boosts` push, no container publish;
release pending maintainer sign-off.

---

## HOP-4 … HOP-12 — carry notes

*(Appended per session. Record: range, carried commits/skips, per-file conflicts and resolution class, guard
verdict, build result, coherence hash, gates and evidence records, re-cut set/carry tree and checksum checks,
and any decision or owed measurement.)*

---

## PROMOTION r579 — final gate ladder + addmul fusion alias fix + re-cut at `6a72ead81` — RELEASED 2026-12-21

**Final snapshot/base:** `6a72ead81`, base_tree `ad1374cb99ebff22069537737abc469c39f47fc1` (176 commits
`c4b6890f8..6a72ead81`).  **Final carry/set:** carry tip `f99141965c9c3de3c7d06f1285c29b5582f5440a`, set tip
`f1b11d0194c16c72946da2136fa3dec71abfa7ec`, tree `075df07dfd9a080c06ada295992aed934ce84937` (set tree == carry
tree); 21 default blocks (20 official + temporary `0300`), 0 optional.

**In-flight correctness fix (block `0011`).** `gate-lora-fusion.sh` on final tree `9e8d095f` failed B/E with a
fresh-process spread (`75c2d6395ed3`/`e6545c583b85`/`f292ce14a938`/`d03477eae6a0`/`fe967e92321a`); bisected to
`ggml_cuda_op_fused_add`/`_mul`: the multi-(ADD/MUL) fusion in `ggml-cuda-try-fuse.cu` did not check whether the
final output buffer overlapped a source (with LoRA, the adapter operand landed inside the residual output range
-> cross-thread read/write race).  Added `ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_fuse, out_nodes, 1)`
before the fused launch; chain rebuilt at base `6a72ead81`, block `0011` amended via source tree + `git am`
replay (never hand-edited patch), `make-patches.sh` + `make-release.sh` regenerated patches/`rdna-boosts-all.patch`/
`release.json`.  `gate-lora-fusion` PASS 3/3 + 12/12 stable `fe967e92321a`; no-LoRA `faad90258a16` unchanged.

**Final-tree evidence (tree `075df07d`, recorded):** `validate-set.sh` PASS (strict 21/21 fresh tarball, tree
match, closure 0, credit 0, rung 0 unexplained); `~/bin/build-llama-rocm` all ok; coherence `1c5d32ac537d`;
prefill KLD `0.000000 / 100.000 %` (existing base not re-recorded); FA 7999/7999, MUL_MAT 3136/3136,
MUL_MAT_FUSION 2096/2096, MUL_MAT_ID 1793/1793, iq2_s 49/49 (x3); width probe PASS; `gate-tq` 18/18;
MTP four-axis R/P/C/K at `-n 3000` plain==draft all four (`820e827811c2`/`c6585e386608`/`b9b213788728`/
`a87c4318b649`), acceptance `0.52564/0.80888/0.87616/0.99200`; batched-bench `-npl 1,4,8` TG 28.37/97.99/153.82;
`gate-mtp-dev-rows`/`gate-mtp-hnorm`/`gate-spec-purity`/`gate-spec-width-band`/`gate-ckpt-reuse`/
`gate-rs-empty-copy`/`gate-state-pipe` PASS; qwen4exp MTP sidecar `21760620d4ab`, NemoChonk decode/MTP
`48a3f7167b7e`; `gate-hc-fusions`/`gate-ple-conv`/`gate-qsa-multiseq-purity` (both models)/`gate-meta-slot`/
`gate-gdn-epi` (`GPU_MERGED=0,1,2`)/`gate-qwen4exp-quant-coherence`/`test-fusion-gate-beta-multiseq` PASS;
server gates `gate-kv-admit` + self-test, `gate-cache-ram`, `gate-prefill-fairness` + self-test,
`gate-prefill-duty`, `gate-server-text-reuse`, `gate-prefill-progress` PASS; `gate-host-pool` 61/61,
`gate-kv-residency` PASS, `gate-kv-window-split`, `gate-spec-reuse-window`, `gate-gather-mask` 10/10,
`gate-inkling-decode`, `gate-norm-rows-alias`, `gate-grid-stall-pad`, `gate-glu-inplace`,
`gate-fusion-alias-copy`, `gate-lora-fusion`, `gate-embeddings` 4/4, `gate-model-scan` 19/19,
`gate-fast-topk-penalties`, `build-containers --check-module --force`, `check-shlib-symbols` 16/16,
`check-offline-tests`, `test-mtmd-model` 99 OK, `test-mtmd-impl` 32/932, `test-chat`, `test-batch-alloc`,
`test-arg-parser`, `test-server-component` 83/587, `test-llama-archs` qwen4exp/quark/gptneox/inkling2,
ctest tokenizer/unicode/chat 21/22 (git-lfs exempt REPORTED).  `gate-moe-promise` (seq PASS, fault arm pre-existing
capture abort), `gate-moe-cache-cli` (A-E PASS / F SKIP exit3), `gate-park-idle-slots` (A-D+compaction PASS /
E!=E1 pre-existing), `gate-spec-draft-window` (text/mtmd/auto PASS, benign warning line), `gate-loop-layer-split`
(A/C/D PASS, B stale positive control) and `gate-ffn-even-split` (mechanism PASS, stale anchors) recorded
REPORTED as documented in WORKLOG 261221.001.  Cross-arch: fingon (gfx1100) and halo (gfx1151) synced to
`f99141965` / tree `075df07d`, built ok, 9B Q8_0 `aa6691ba9089`, FA 7943/7943, MUL_MAT q8_0 137/137, width probe
PASS.

**Release:** `release.json.release` = `v20-6a72ead81-r579` (tag annotated on `main` commit `ffc09dd2`); personal
fork `rdna-boosts` refreshed to `f1b11d019`; off-host ROCm 10.2 container build pushed and verified (6 tags, 11-arch module); TODO `#483`/`#484`
filed (D403/D407); next free `#485`.
