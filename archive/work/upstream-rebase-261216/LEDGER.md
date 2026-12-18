# LEDGER — one row per hop

The record of the climb. A hop is closed only when its row is complete (`PROCEDURE.md` §8).

**Policy: the gate ladder runs at the end of EVERY hop.** Every PASS is recorded against the TREE
(`scripts/gate-evidence.sh record --tree <tree>`), so a later release re-runs only what the tree owes.

**Columns.** `guard` = `preserve.py`'s verdict (`PASS` / `LOST:n`). `coherence` = the same-seed greedy text
hash versus the previous hop's tree, or `MOVED` + the gate that sanctioned it. `re-cut` = `–` (no structural
stop) / `set==carry` / a defect reference. `gates` = the spine gates this hop ran.

| hop | carry range | commits | carry tree | guard | build | coherence | re-cut | gates | status |
|---|---|---|---|---|---|---|---|---|---|
| **HOP-0** | baseline `5c0a68813` (r545) | – | `263860ad` | PASS | ok (`all`) | `1c5d32ac537d` (4B Q8_0 3-GPU baseline) | – | baseline only | **DONE** 2026-12-16 |
| **HOP-1** | `8e821c729..f45516e90` | 20 | `162f53fa` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-0 | – (no re-cut) | per-hop ladder **green**: FA 7755/7755, DSV4_HC_POST 19/19, LIGHTNING_INDEXER 345/345, IM2COL 115/115, KLD 0.000017/99.922%, `gate-hc-fusions` PASS (3-GPU `HIP_VISIBLE_DEVICES=0,1,2`), faults clean | **DONE** 2026-12-16 |
| **HOP-2** | `f45516e90..8b8662c37` | 25 | `2a48329d` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-1 | – (no re-cut) | per-hop ladder **green**: FA 7759/7759, CUMSUM 20/20, KLD 0.000017/99.922%, `gate-glu-inplace` PASS, faults clean | **DONE** 2026-12-16 |
| **HOP-3** | `8b8662c37..f98f290aa` | 30 | `2283177634` (`a61423c56`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-2 | – (no re-cut) | final-tree ladder: KLD 0.000017/99.922%, FA 7762/7762, SSM_CONV_STATE 16/16, GDN_PROLOGUE 10/10, LOOP_CTRL 11/11, `gate-inkling-decode` PASS (gfx1201 + cross-arch gfx1100/gfx1151), `gate-fusion-alias-copy` PASS, `gate-ple-conv` PASS, `gate-gdn-epi` f32+merged PASS (q4k arm model absent — REPORTED), faults clean | **DONE** 2026-12-16 |
| **HOP-4** | `f98f290aa..482857768` | 30 | `5777c308` (`46707cc7a`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-3 | – (no re-cut) | final-tree ladder **green**: KLD 0.000017/99.922%, FA 7762/7762, REL_BIAS 9/9, DSV4_HC_WEIGHTS 9/9, LOOP_CTRL 13/13, `gate-hc-fusions` PASS (3-GPU), `gate-norm-rows-alias` PASS, `gate-inkling-decode` PASS (gfx1201 + cross-arch gfx1100/gfx1151), `gate-fusion-alias-copy` PASS, `gate-gdn-epi` f32+merged PASS (q4k arm REPORTED), 9B cross-arch `aa6691ba9089`, faults clean | **DONE** 2026-12-16 |
| **HOP-5** | `482857768..757b728aa` | 35 | `d30a741fb8` (`bb6de8b31`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-4 | – (no re-cut) | final-tree ladder **green**: KLD 0.000017/99.922%, FA 7793/7793, DSV4_HC_PRE/POST/COMB/WEIGHTS + REPEAT(bf16) + CONV_2D_DW + TOP_K_MASK + ggml_internal_top_k_rows 199/199, `gate-ple-conv` PASS, `gate-qsa-multiseq-purity` PASS (21), `gate-qwen4exp-quant-coherence` PASS, `gate-hc-fusions` PASS, `gate-host-pool` 61/61, `gate-gather-mask` 10/10, `gate-two-lane-prefill` 15/15, shlib 16/16, cross-arch 9B `aa6691ba9089` (gfx1201 + halo gfx1151; fingon gfx1100 blocked by a resident server), faults clean | **DONE** 2026-12-16 |
| **HOP-6** | `757b728aa..e578dffa8` | 35 | `830309a7` (`f5939d679`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-5 | – (no re-cut) | final-tree ladder **green**: KLD 0.000017/99.922%, FA 7793/7793, `gate-two-lane-prefill` 15/15, `gate-sched-prefetch` PASS, `gate-node-budget` PASS, `gate-host-pool` 61/61, `gate-qwen4exp-quant-coherence` PASS, server gates (`gate-kv-admit`, `gate-park-idle-slots`, `gate-cache-ram`, `gate-server-text-reuse` 20/20, `gate-prefill-fairness`, `gate-prefill-duty`, `gate-prefill-progress`) all PASS, shlib 16/16, cross-arch 9B `aa6691ba9089` (gfx1201 + halo gfx1151; fingon blocked), faults clean | **DONE** 2026-12-16 |
| **HOP-7** | `e578dffa8..e68935ee8` | 35 | `3eecfb79` (`5cc63c365`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-6 | – (no re-cut) | final-tree ladder **green**: KLD 0.000017/99.922%, FA 7793/7793, MUL_MAT 3039/3039, LIGHTNING_INDEXER 374/374, `gate-tool-text` 56/56, `gate-hc-fusions` PASS (3-GPU), `gate-meta-slot` PASS, `gate-qwen4exp-quant-coherence` PASS, `gate-ple-conv` PASS, test-arg-parser/test-chat/test-server-component (72 tests) PASS, check-gen-docs PASS, shlib 16/16, cross-arch 9B `aa6691ba9089` (gfx1201 + halo gfx1151; fingon blocked), faults clean | **DONE** 2026-12-16 |
| **HOP-8** | `e68935ee8..f6b187654` | 30 (29 carried + 1 empty skipped: `4a32c88fe`) | `b25671e26cd27c8ddac52d2262c0f7ba8ea7bddd` (`6564f0f23`) | PASS (2 accepted false positives, present in tree; D305) | ok (`all`) | `1c5d32ac537d` == HOP-7 | – (no re-cut) | final-tree ladder **green**: KLD 0.000017/99.922%, FA 7801/7801, MUL_MAT 3059/3059, MUL_MAT_ID 1596/1596, `gate-mixed-kv` 14/14, `gate-hc-fusions` PASS (3-GPU), `gate-ple-conv` PASS, `gate-meta-slot` PASS, `gate-qwen4exp-quant-coherence` PASS, shlib 16/16, cross-arch 9B `aa6691ba9089` (gfx1201 + halo gfx1151; fingon blocked), faults clean, T-3/T-74 reviewed | **DONE** 2026-12-16 |
| **HOP-9** | `f6b187654..f5b4584c7` | 25 | `32c0e879e093e044fcaf7c78c085b574f66648d9` | PASS (1 accepted file + 88 re-homed struct lines; D306) | ok (`all`) | `1c5d32ac537d` == HOP-8 | – (no re-cut) | final-tree ladder **green**: KLD 0.000017/99.922%, FA 7813/7813, MUL_MAT 3059/3059, MUL_MAT_ID 1596/1596, `gate-tq` 18/18, `gate-qsa-multiseq-purity` 21/21, `gate-qwen4exp-quant-coherence` PASS, `gate-hc-fusions` PASS (3-GPU), `gate-ple-conv` PASS, shlib 16/16, local 9B `aa6691ba9089`, faults clean, T-3/T-74 reviewed | **DONE** 2026-12-17 |
| **HOP-10** | `f5b4584c7..c873d177e` | 35 | `71fce1bc` (`2959a86ef`, fix folded at tip) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-9 | recut DONE (`set`=`a9aafa115`, tree `71fce1bc`, derived tip `bf67005c3`); caveat 12 wholesale files + 82/227 allowlist rows | final-tree ladder **green**: KLD 0.000017/99.922%, FA 7817, MUL_MAT 3067, MUL_MAT_ID 1596, touched ops, `gate-tq` 18/18, `gate-qsa` 21/21, `gate-qwen4exp-quant`, `gate-ple-conv`, `gate-norm-rows-alias`, `gate-meta-slot`, `gate-hc-fusions` (3-GPU), `gate-mixed-kv --build` 14/14 (width purity q8_0/q8_0 + q5_1 + q4_0), `gate-spec-purity` PASS, shlib 16/16, 9B `aa6691ba9089` on all 3 arches, faults clean | **DONE** 2026-12-17 |
| **HOP-11** | `c873d177e..191ce2bbe` | 30 (+1 fixup at tip) | `61c8eb5a8` (`2cbc677fe`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-10 | – (no re-cut) | final-tree ladder **green**: KLD 0.000017/99.922%, FA 7822/7822, MUL_MAT_ID 1597/1597, GDN 118/118, SSM_CONV 77/77, RMS_NORM 121/121, `gate-gdn-epi` PASS (f32+merged; Q4_K model absent REPORTED), `gate-mtp-dev-rows`/`gate-mtp-hnorm`/`gate-ckpt-reuse` PASS, `gate-mixed-kv --build` 14/14, shlib 16/16, faults clean | **DONE** 2026-12-17 |
| **HOP-12** | `191ce2bbe..c4b6890f8` | 18 (+2 fixups) | `823d2080` (`402c8b7be`) | PASS | ok (`all`) | `1c5d32ac537d` == HOP-11 | recut DONE (`set`=`738b2ce14`, tree `823d2080`, derived tip `e21971323`); caveat 12 wholesale files carried, 77 file-set / 219 closure rows | final-tree ladder **green**: KLD 0.000017/99.922%, FA 7822/7822, MUL_MAT 3068/3068, MUL_MAT_ID 1609/1609, `gate-inkling-decode`, server gates (`gate-kv-admit`, `gate-park-idle-slots`, `gate-cache-ram`, `gate-prefill-fairness`, `gate-prefill-duty`, `gate-server-text-reuse`, `gate-prefill-progress`), `gate-host-pool` 61/61, `gate-gather-mask` 10/10, `gate-moe-promise` PASS (fault arm fixed: #481), host-expert KLD -0.000000/100%, `gate-qwen4exp-quant-coherence`, `gate-ple-conv`, `gate-qsa-multiseq-purity` 21/21, `gate-hc-fusions` (3-GPU), `gate-meta-slot` (role arm updated for HOP-11 sharing), `gate-mtp-dev-rows`/`gate-mtp-hnorm`/`gate-ckpt-reuse`, qwen4 greedy `bb3b4803436c`, `gate-spec-purity`, `test-backend-sched` (#475 expectation adapted), `validate-set`, `check-rung-file-sets`, `check-block-closure` 0, `check-credit`, `check-gen-docs`, shlib 16/16, cross-arch 9B `aa6691ba9089` on gfx1201 + halo gfx1151 + fingon gfx1100, faults clean | **DONE** 2026-12-17 (release STOP: sign-off owed, #479) |

---

## HOP-0 — baseline (r545, `5c0a68813`)

| item | value |
|---|---|
| delivery release | `v20-8e821c729-r545` |
| delivery base / tip / tree | `8e821c729` / `5c0a68813` / `263860adbb3ed340387c919573c44a448387682d` |
| blocks | 21 default = 20 official (`0000`–`0019`) + temporary `0300`; optional none |
| new upstream snapshot | `c4b6890f8` (`origin/master`, 2026-12-16) |
| delta to carry | 348 commits, 1 535 files, +243 228 / −36 857 |
| shared files / collision commits | 146 / 201 |
| wholesale-merge conflicts | 53 content + 2 modify/delete (`fusion.cu`, `fusion.cuh`) |
| delivery repo branch | `rebase-261216` (keep `main` stable; merge at the end) |
| `~/llama.cpp` at open | branch `rdna-boosts`, tip `5c0a68813`, working tree clean |

**Baseline verification (2026-12-16, gfx1201 / ROCm 10.2):**
- `~/llama.cpp` `master` ff'd to `origin/master` `c4b6890f8`; `rebase-261216/up` = snapshot;
  `rebase-261216/carry` = `5c0a68813` (tree `263860ad`); working tree clean.
- `~/bin/build-llama-rocm` (the `all` profile) — **ok** (warm, exit 0).
- coherence (same-seed greedy, 4B Q8_0, `HIP_VISIBLE_DEVICES=0,1,2 -sm tensor`, seed 42, temp 0) — `1c5d32ac537d`.
- `archive/work/upstream-rebase-261216/tools/preserve.py --before 8e821c729 5c0a68813 --after 8e821c729 5c0a68813`
  — **PASS** (7 733 FA instances, 1 187 added files, 19 CLI options, 196 `#define`s, 615 env vars; 24
  pre-existing unreachable tile instances reported as dead weight, unchanged).
- `scripts/check-gpu-faults.sh --log` — clean.

---

## HOP-1 — `8e821c729..f45516e90` (20 commits) — DONE 2026-12-16

Carry tip `11f946ff3`, tree `162f53faf1ac3d0a2f5fee4836235b989243860a`. All 20 upstream commits carried
(`hop.sh` verified; subject set matches; guard `preserve.py` PASS: 7 733 FA instances / 1 187 files / 19 CLI
options / 196 `#define`s / 615 env vars, 0 lost, 0 renamed; the 24 pre-existing unreachable tile instances are
unchanged dead weight).

**Conflict resolutions (5 stops; the rest auto-merged clean):**

| commit | paths | resolution |
|---|---|---|
| `a8fd0643e` (DSV4_HC_POST 3-op sigmoid chain) | `fusion.cu` (modify/delete), `dsv4-hc.cu/.cuh` | **T-80 port + union.** `fusion.cu` stays deleted (delivery moved the dispatcher to `ggml-cuda-try-fuse.cu`). Ported upstream's 3-op matcher `hc_post_gate_ops_3 = {UNARY, SCALE, DSV4_HC_POST}` and its dispatch branch into `ggml-cuda-try-fuse.cu` **beside** the delivery's existing 4-op `SCALE -> UNARY -> SCALE -> DSV4_HC_POST` matcher; `dsv4-hc.cu/.cuh` auto-merged to accept both forms (`gated = gate_scale_out != nullptr`, raw post from `gate_scale_in ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0]`). Both matchers fire; op matrix DSV4_HC_POST 19/19. |
| `90a6562cd` (Pin host experts when MOE cache enabled `-lm auto`) | `src/llama-model.cpp`, `src/llama-model.h` | **Union.** Kept the delivery's `max_host_weight_tensor_bytes` / `max_host_expert_slice_bytes` / `kv_cache_split_mirrored` and added upstream's `pin_mapped_weights` + `pinned_mutex`/`pinned`/`pinned_bytes` member/destructor/include beside it. Upstream's MoE-cache engine stays separate/dormant (D302). `ggml-cuda.cu` and `llama-moe-cache.cpp` hunks auto-merged. |
| `90cbf22e9` (metal F8_E4M3 lightning indexer) | `tests/test-backend-ops.cpp` | **Union.** Kept the delivery's FA test cases and appended upstream's F8_E4M3 indexer cases. |
| `bfc7585f8` (cuda F8_E4M3 lightning indexer) | `ggml/src/ggml-cuda/lightning-indexer.cu` | **Union.** Kept the delivery's qwen4exp QSA special branch (`n_embd == 128 && n_head == 4`, vec fallback) and added upstream's `GGML_TYPE_F8_E4M3` case there and in every other dispatch/supports_op branch. Verified every delivery-added line in the file is present (0 missing). |
| `b11253a1d` (vulkan FA split_k/MLA) | `tests/test-backend-ops.cpp` | **Union.** Kept the delivery's derived-mask/hole FA cases and appended upstream's MLA/GQA cases; the vulkan files auto-merged (other backend). |

**T-3 per-line check:** only `fusion.cu` (expected: delivery deleted it and moved content to
`ggml-cuda-try-fuse.cu`; upstream hunk ported there) and `lightning-indexer.cu` (upstream's F8 additions;
0 delivery-side lines missing) DIFFER; every other shared file's delivery line multiset is identical.

**Validation on tree `162f53fa` (gfx1201 / ROCm 10.2):** `all` build ok; coherence 4B Q8_0 3-GPU `-sm tensor`
seed 42 = `1c5d32ac537d` (== HOP-0); `gate-prefill-logits.sh` canonical **0.000017 / 99.922 %** (base
unchanged); `test-backend-ops -o FLASH_ATTN_EXT` **7755/7755**; `-o DSV4_HC_POST` **19/19**; `-o
LIGHTNING_INDEXER` **345/345**; `-o IM2COL` **115/115**; `gate-hc-fusions.sh` **PASS** with
`HIP_VISIBLE_DEVICES=0,1,2` (10 hard arms + 5 numeric anchors, up-census `band320-fused`/`band320-unfused`,
pipe, shexp, long-prompt hc_gate_mix mode 0/1/2; note the gate hard arms work on 1 GPU only because they do
not pin, while its census arms pin `${HIP_VISIBLE_DEVICES:-0}` and the 95 GB default model OOMs there unless
the caller exports `0,1,2`); GPU fault journal + logs clean. All PASSes recorded with `gate-evidence.sh`
against tree `162f53fa`.

---

## HOP-3 — `8b8662c37..f98f290aa` (30 commits) — DONE 2026-12-16

Carry tip `a61423c56`, tree `2283177634d124052cdcf7f05512fc9187cc7176`. All 30 upstream commits carried
(subject set matches; guard `preserve.py` PASS: same surface counts, 0 lost/renamed); build `all` ok;
coherence 4B Q8_0 3-GPU `-sm tensor` seed 42 = `1c5d32ac537d` (== HOP-2); cross-arch Qwen3.5-9B Q8_0 text
`aa6691ba9089` equal on gfx1201/gfx1100/gfx1151.

**Conflict resolutions (5 stops):**

| commit | paths | resolution |
|---|---|---|
| `4f9c6e7bf` (fuse GDN conv state + prologue chains; #53) | `fusion.cu` (modify/delete), `gated_delta_net.cu/.cuh`, `tests` | **T-80 port + union.** Ported `try_fuse_ssm_conv_{hist,state}` and `try_fuse_gdn_prologue` + the two node gathers from `:3:fusion.cu` into `ggml-cuda-try-fuse.cu` / `.cuh` (dispatch placed after the delivery's own GDN conv/store arms so delivery wins where it matches; gathers guarded by the delivery's structural conv/merged-gate-beta matchers so they reorder only where the delivery declines). `gated_delta_net.cu/.cuh`: unioned the delivery's `NG` template flag + beta_sigmoid/deferred-gather/cache-fusion with upstream's `prologue` flag; `gdn_rms_norm_scale`, prologue kernel path, `ggml_cuda_op_gated_delta_net_prologue` added; `ggml_cuda_gated_delta_net_prologue_supported` extended to decline where the delivery's chunked prefill would run; delivery's `gdn_ng` output-norm take integrated into the prologue launch. `ggml-cuda.cu` graph_optimize registers the two gathers. `tests`: kept delivery's K>1/GET_ROWS cases and appended upstream's SSM_CONV_STATE/GDN_PROLOGUE cases; GDN_PROLOGUE tolerance relaxed for the >16-token chunked-BF16 band. |
| `422534bd7` (Inkling 2 loop-controller inputs in place; #54) | `fusion.cu` (modify/delete), `inkling2.cu`, `inkling2.cuh` | **Union.** Took upstream's generalized `n_pre` loop-controller matcher (`CONT -> RESHAPE -> RESHAPE` before CONCAT, msg-only or cur+msg) and strided `cur_s0/msg_s0` kernels/`ggml_cuda_op_loop_ctrl(cur, msg, ...)`; kept the delivery's `GGML_CUDA_LOOP_CTRL_MSG_VIEW` kill switch, `loop_ctrl_msg_view_trace`, and legacy `CONT(VIEW)` msg-only fallback. Dispatch case `CONT` tries the generalized matcher then the legacy fallback. `inkling2.cuh` declaration updated to the tensor form. |
| `7b9a6d7ec` (fusion overlap checks accept fully read sources; #63) | `fusion.cu` (modify/delete), `common.cuh`, `ggml-cuda-try-fuse.cu` | **Port + union.** `ggml_cuda_check_fusion_memory_ranges` parameter changed from `is_topk_moe` to `may_alias`; kept the delivery's immutable-leaf rule and alias trace; applied `may_alias` to the GLU non-bias branch (`src1_quantized` using the delivery's one-arg `should_fuse_mul_mat_vec_f`), the RMS_NORM+MUL+ROPE plain branch (`x_in_place`), and the two topk-moe calls. |
| `882eca0e0` (server: thin out old context checkpoints; #entry) | `tools/server/server-context.cpp` | **Union.** Kept the delivery's `n_tokens_ckpt_restored` unchanged-reuse block and `ckpt_recycle`, took upstream's newest-per-min-step-span thinning loop and wrapped its erase path with `ckpt_recycle(*it)`. |
| `7750660a9` (common: return freed state blobs to the system on Apple) | `common/common.h` | **Union.** Kept delivery's `#include <cstdlib>` and added upstream's `<new>` + `__APPLE__` `<sys/mman.h>` and `mmap` allocator methods (auto-merged). |

T-3 multiset: expected DIFFERS only on re-expressed unions (`gated_delta_net.cu`, `inkling2.cu`, `mmq.cuh`,
`server-context.cpp`, `ggml-cuda.cu`/`lightning-indexer.cu` 0 missing) and deleted/moved `fusion.cu`.

**Blocker root cause and final fix (folded into the carry tip).** Upstream `866dc60a3` (`ggml-alloc: reuse
view parents in place`) made the allocator hand a fused output the buffer of a source that the UNFUSED graph
releases before the fusion's last node. Two fusions then failed their own range check and changed the
arithmetic path: the no-norm `depth_mix` (`mix()`) window (`MUL_MAT<-RMS_NORM` decline) and the loop-controller
base window (`ADD<-RESHAPE`/`MUL_MAT<-VIEW` decline; `MSG_VIEW=0` fell out of the fused kernel). Fixed in the
graph-optimize prepass (`ggml-cuda.cu`) by registering alloc deps that keep the external/read sources of those
two windows alive until the fused output (depth-mix `cur` RMS_NORM -> `mm2`; loop-controller `cur`/`msg`,
their view roots and skipped CONT/VIEW nodes -> `dst`). This restores the old allocator's effective liveness
without touching upstream's view-parent reuse. `inkling2.cu` also restores the `GGML_CUDA_DEPTH_MIX_PRE=0`
switch semantics (`pre_arch` now gates the preloading launch; the earlier temporary `pre_band` fix had made
`=0` still launch the preloading kernel) and makes the in-band scalar fallback on the RDNA arches use
`depth_mix_f32<pre_block_size,1>` — the lane/warp/block order the preloading kernel was bit-compared against —
so `DEPTH_MIX_PRE=0` is text-identical to the default on gfx1201, gfx1100 and gfx1151 (upstream's
192-thread vectorised fallback accumulates in a different order; the cross-arch gate run found it first on
gfx1100/gfx1151).

**Validation on final tree `2283177634` (gfx1201, ROCm 10.2; cross-arch on fingon gfx1100 + halo gfx1151).**
`preserve.py` PASS; `all` build ok; coherence **`1c5d32ac537d`** == HOP-2; `gate-prefill-logits.sh` canonical
**0.000017 / 99.922 %**; `test-backend-ops` **FLASH_ATTN_EXT 7762/7762**, **SSM_CONV_STATE 16/16**,
**GDN_PROLOGUE 10/10**, **LOOP_CTRL 11/11**; `gate-inkling-decode.sh` **PASS** on gfx1201 (all arms
`ae21fc72ff36`; sections A-D + faults) and **PASS** cross-arch on gfx1100 (all arms `860e435ec239`, RDNA3_0
two-row 3 / wave-pad 576 lines) and gfx1151 (all arms `06eda426f393`, RDNA3_0 items 0); cross-arch
Qwen3.5-9B Q8_0 text `aa6691ba9089` identical on all three; `gate-fusion-alias-copy.sh` **PASS** (anchor
`3fab4da87774`, fused-vs-chain KLD 0.000040/100.000 %, failed-fill + cache arms coherent);
`gate-ple-conv.sh` **PASS**; `gate-gdn-epi.sh` f32 + merged arms **PASS** on the final tree (Q_ARM=0: the
box no longer has a K-quant ssm_alpha GGUF at the gate's `MODEL_Q` path — Q8_0 is not `mmvq_gdn_epi_type`;
the gate's earlier b3a1f137 PASS covered that arm; recorded REPORTED with this note). GPU fault journal and
all logs clean. Evidence recorded with `gate-evidence.sh` against tree `2283177634`.

---

---

---

## HOP-4 — `f98f290aa..482857768` (30 commits) — DONE 2026-12-16

Carry tip `46707cc7a`, tree `5777c308ef10a6ac26fc04afe046af220cfcebc1`. All 30 upstream commits carried
(`hop.sh` verified, subjects match); guard `preserve.py` PASS (7 733 FA instances, 1 187 files, 19 CLI
options, 196 `#define`s, 615 env vars, 0 lost/renamed; 24 pre-existing unreachable tile instances
unchanged); `all` build ok; coherence 4B Q8_0 3-GPU `-sm tensor` seed 42 = `1c5d32ac537d` (== HOP-3);
Qwen3.5-9B Q8_0 cross-arch text `aa6691ba9089` equal on gfx1201/gfx1100/gfx1151.

**Conflict resolutions (7 stops):**

| commit | paths | resolution |
|---|---|---|
| `98c7da373` (CUDA/HIP GDN prologue on non-warp32 machines) | `ggml/src/ggml-cuda/gated_delta_net.cu` | **Union.** Kept the delivery's `NG`/`beta_sigmoid`/`s_ids`/prologue launch signature and both `ng != nullptr` branches; took upstream's `lane % 32` + `warp_reduce_sum<32>` scale and dropped the `warp_size == 32` assert/selector guard. |
| `602843bab` (sycl NVFP4 decode) | `tests/test-backend-ops.cpp` | **Union.** Kept the delivery qwen3-30b-a3b bs list (`5,6,7,256`) and `Q5_K` type, appended upstream's `GGML_TYPE_NVFP4`; `mul_mat_id_ext` hunk auto-merged; sycl files auto-merged. |
| `e4a2ac751` (CUDA fuse hyper-connection pre/post weights) | `fusion.cu` (modify/delete), `dsv4-hc.cu/.cuh`, tests | **T-80 port + union.** Ported `ggml_cuda_try_fuse_hc_weights` into `ggml-cuda-try-fuse.cu` ahead of the DSV4 post arm; `dsv4-hc.cu/.cuh` new `dsv4_hc_weights_f32` kernel and tests auto-merged; `fusion.cu` stays deleted. |
| `5feeada59` (do not fuse rms_norm_mul_rope when norm/mul reused) | `fusion.cu` (modify/delete) | **T-80 port.** Rejected self-mul and rope taking norm/mul as freq factors in `ggml_cuda_should_fuse_rms_norm_mul_rope` in `ggml-cuda-try-fuse.cu`. |
| `79fb30779` (CUDA fuse Inkling 2 relative-position bias) | `fusion.cu` (modify/delete), `inkling2.cu/.cuh`, `src/models/inkling2.cpp`, tests | **T-80 port + union.** Ported `ggml_cuda_try_fuse_rel_bias` (as `ggml_cuda_rel_bias_match`) into `ggml-cuda-try-fuse.cu`; kept delivery `fill_pad` kernel/decl and appended upstream `rel_bias` kernel/decl in `inkling2.cu/.cuh`; model/tests auto-merged. |
| `cb788dd96` (CI HIP quality report) | `scripts/hip/gcn-cdna-metrics.py` | **Union.** Kept every delivery `IGNORED_VGPR` entry and appended upstream's new `ELb0ELb0ELb1` entry; workflow/tests auto-merged. |
| `518c1ccd1` (let loop_ctrl fusion write into cur) | `fusion.cu` (modify/delete), tests | **T-80 port + union.** Added upstream's contiguous same-data/size `may_alias` skip to `ggml_cuda_check_fusion_memory_ranges` while keeping the delivery's immutable-leaf rule and alias trace; applied `in_place ? cur : nullptr` to both the generalized and legacy loop_ctrl branches; tests auto-merged. |

**Final fix folded into the carry tip (Inkling FILL+PAD vs upstream rel-bias).** Upstream `79fb30779`
reordered the Inkling graph (`build_forward_expand(bias)` before the shared zero FILL), so the delivery's
FILL+PAD matcher no longer saw an adjacent pair (`gate-inkling-decode` B: `FUSE_TRACE FILL_PAD` count 0). It
also put upstream's PAD->MUL_MAT->SUB rel-bias chain where the FILL matcher ran first, so when FILL_PAD fused
the PAD the rel-bias fusion was pre-empted and default arithmetic differed from `GGML_CUDA_FUSE_FILL_PAD=0`.
Fixed as a union: `src/models/inkling2.cpp` now creates/expands the shared zero FILL immediately before the PAD
(keeping PAD/MUL_MAT/SUB consecutive and before the KV stores); `ggml-cuda-try-fuse.cu` factors
`ggml_cuda_rel_bias_match` and makes the FILL+PAD matcher launch both kernels (FILL+PAD and rel-bias) and skip
the four-node window when the PAD starts a rel-bias chain. Both fusions now fire regardless of the switch, and
all Inkling switch arms read one text (`a66a65c1beb9` on gfx1201; `4f1ee3639a53` on gfx1100 and gfx1151).
The Inkling text differs from HOP-3 (`ae21fc72ff36` / `860e435ec239` / `06eda426f393`) because upstream's
rel-bias kernel is documented as not bit-identical to the unfused MUL_MAT (full FP32 accumulation); the
within-box arms are identical and the cross-arch 9B oracle is unchanged.

**T-3 line-multiset:** expected DIFFERS only on the moved/deleted `fusion.cu` (0 delivery lines missing),
`gated_delta_net.cu` (upstream prologue signature re-expression; all delivery `ng`/`beta_sigmoid`/`s_ids`
present), `ggml-cuda.cu`, `inkling2.cu/.cuh` (upstream loop-ctrl tensor form / depth-mix unions),
`mmq.cuh` (upstream `has_gate`/`force_tiling` signature), `tests/test-backend-ops.cpp` (NVFP4 list union),
`tools/server/server-context.cpp` (`ckpt_recycle` re-indented, all four calls present), and
`lightning-indexer.cu` (0 missing); delivery capabilities verified present; guard PASS.

**Validation on final tree `5777c308` (gfx1201, ROCm 10.2; cross-arch on fingon gfx1100 + halo gfx1151).**
`all` build ok; coherence **`1c5d32ac537d`** == HOP-3; `gate-prefill-logits.sh` canonical **0.000017 /
99.922 %**; `test-backend-ops` **FLASH_ATTN_EXT 7762/7762**, **REL_BIAS 9/9**, **DSV4_HC_WEIGHTS 9/9**,
**LOOP_CTRL 13/13** (both new local and cross-arch gfx1100/gfx1151); `gate-hc-fusions.sh` **PASS**
(`HIP_VISIBLE_DEVICES=0,1,2`, hard chain `01e567764365`, 5 numeric anchors match, censuses ok);
`gate-norm-rows-alias.sh` **PASS** (180 gated + 344 plain fusions, 0 declined, fused==kill-switch text);
`gate-inkling-decode.sh` **PASS** on gfx1201 (all arms `a66a65c1beb9`, all three censuses fire/suppress) and
**PASS cross-arch** on gfx1100/fingon (`4f1ee3639a53`, RDNA3_0 two-row 3 / wave-pad 576) and gfx1151/halo
(`4f1ee3639a53`, RDNA3_0 items 0); `gate-fusion-alias-copy.sh` **PASS** (anchor `3fab4da87774`, fused-vs-chain
KLD 0.000040/100.000 %, failed-fill + cache arms coherent); `gate-gdn-epi.sh` f32 + merged arms **PASS** on
the final tree (`GPU=0,1,2 GPU_MERGED=0,1,2 Q_ARM=0`; the default `MODEL_Q` K-quant `ssm_alpha` GGUF is still
absent on this box — recorded REPORTED as at HOP-3, unchanged code path); cross-arch Qwen3.5-9B Q8_0 text
`aa6691ba9089` identical on all three; GPU fault journal and all logs clean. All PASSes recorded with
`gate-evidence.sh` against tree `5777c308`.

## HOP-2 — `f45516e90..8b8662c37` (25 commits) — DONE 2026-12-16

Carry tip `7a9a7cdb9`, tree `2a48329d53c763809047407f41dd9eaf5b8ea867`. 25/25 upstream commits carried;
guard `preserve.py` **PASS** (same surface counts, 0 lost/renamed); build `all` ok.

**Conflict resolutions (3 stops):**

| commit | paths | resolution |
|---|---|---|
| `d7e1e799b` (CUDA CUB cumsum row strides + reject non-contiguous) | `ggml/src/ggml-cuda/ggml-cuda.cu` | **Union.** Kept the delivery's `GGML_OP_FLASH_ATTN_QSA` / `KV_POOL` / `INDEXER_TOP_K` / `INDEXER_SCORE` / `INDEXER_FILL` supports_op cases; dropped the old duplicate `case GGML_OP_FILL:` from the delivery grouping because upstream moved FILL after CUMSUM and added the F32/contiguous CUMSUM check (which now precedes `case GGML_OP_FILL`/`case GGML_OP_TRI: return true`). `cumsum.cu` and the new non-contiguous CUMSUM test cases auto-merged; `-o CUMSUM` 20/20. |
| `9ffa84fc8` (don't fetch experts with direct I/O if pinned; moves pinning into llama-moe-cache) | `src/llama-model.cpp`, `src/llama-model.h` | **Union / upstream removal accounted.** Kept the delivery's `max_host_weight_tensor_bytes`, `max_host_expert_slice_bytes`, `kv_cache_split_mirrored`; removed upstream's `pin_mapped_weights` (added by HOP-1's `90a6562cd` and moved to `llama-moe-cache.cpp` by this same series — it was never delivery-owned); upstream's new `load_mode()`/`no_host()` and the `llama-moe-cache.cpp`/`docs` changes auto-merged. MoE cache stays separate/dormant (D302). |
| `9b2d8001a` (CUDA sparse FA decode for q8_0 K/V) | `ggml/src/ggml-cuda/fattn-common.cuh` | **Union.** Kept the delivery's `kv_stage`/`kv_staged` variables and the `need_f16_K && ... && !use_native_K && !chunk` staging/chunk guards, and moved upstream's sparse-index computation (`n_kv_max`, `n_lists`, `KV_max.alloc`, `compact_mask`) before the F16 conversion with upstream's `rows`/`n_rows` row-list conversion (`rows && (kv_rows || K->ne[3] == 1)`), replacing the delivery's kv_rows-only call. The old later sparse block was already auto-removed by the merge. `fattn.cu` automatic dispatch union auto-merged; FA op matrix 7759/7759 and KLD 0.000017/99.922% prove correctness. |

T-3 multiset: same two expected DIFFERS as HOP-1 (`fusion.cu` moved/deleted; `lightning-indexer.cu`
upstream F8 additions with 0 delivery lines missing); all other shared files identical.

**Validation on tree `2a48329d` (gfx1201 / ROCm 10.2):** `all` build ok; coherence 4B Q8_0 3-GPU
`-sm tensor` seed 42 = **`1c5d32ac537d`** (== HOP-1); canonical `gate-prefill-logits.sh` **0.000017 /
99.922 %**; `test-backend-ops -o FLASH_ATTN_EXT` **7759/7759**; `-o CUMSUM` **20/20**;
`gate-glu-inplace.sh` **PASS** (test-alloc 35 cases, compute-buffer saving 149.60 MiB, dense and host-expert
MoE ON/OFF text identical); GPU fault journal + logs clean. All PASSes recorded with `gate-evidence.sh`
against tree `2a48329d`.

---

## HOP-5 — `482857768..757b728aa` (35 commits) — DONE 2026-12-16

Carry tip `bb6de8b3138e6a8a3730afc6585b54a0b6c1155e`, tree `d30a741fb827a69b73c197611daf4a4f69645892`.
All 35 upstream commits carried (`hop.sh` verified, subjects match); guard `preserve.py` PASS (7 733 FA
instances, 1 187 files, 19 CLI options, 196 `#define`s, 615 env vars, 0 lost/renamed; 24 pre-existing
unreachable tile instances unchanged); `all` build ok; coherence 4B Q8_0 3-GPU `-sm tensor` seed 42 =
`1c5d32ac537d` (== HOP-4).

**Conflict resolutions (7 stops):**

| commit | paths | resolution |
|---|---|---|
| `759d43c1e` (per-split host weight copies; #33256) | `ggml/src/ggml-backend.cpp`, `src/llama-context.cpp` | **Union.** Took upstream's `ggml_backend_sched_split_input` struct + `split_input_copy`/`requires_copy` helpers + `n_copies == 1` per-split host-weight copy logic, converting every delivery `split->inputs[...]` site (two-lane eager copies, staging pipe, prefetch, MoE register/take-over, `copy_input` now takes `input_id`) and keeping delivery's per-input events / D10 / D103 / zero-byte / pointer-search behaviour. `llama-context.cpp` `sched_copy_experts` keeps the delivery's MoE-cache-only body (upstream's `n_copies > 1` guard lives in the unused body; comment updated). **Folded fix:** the per-split copy name format `s<N>#<backend>#<source>` broke the delivery's MoE-cache role parser (`sem_role`/`sem_role_matches` read between first/last `#` and got `ROCm0`, rejecting every alias as stale) and the Meta split-state wrapper stripper; both parsers now accept the new form. Without it qwen4exp generated degenerate `333...` text and `gate-qwen4exp-quant-coherence` section E failed. |
| `279ba5e94` (BF16 DSV4 hc_pre/hc_post + CUDA REPEAT; #34062) | `ggml/src/ggml-cuda/dsv4-hc.cu`, `ggml-cuda.cu`, `fusion.cu` (deleted), `tests/test-backend-ops.cpp` | **T-80 port + union.** `dsv4_hc_pre/post` templated on `T` (F32/BF16) with `wbf16`/`xbf16` kept beside it; delivery NT load/store, HC16 bf16 producer slots and float4 vec path preserved (`dsv4_hc_load/store` helpers); `ggml-cuda-try-fuse.cu` got upstream's same-type generalisation of the two hc_post gate matchers; `fusion.cu` stays deleted; `supports_op` BF16 conditions adopted with delivery's `HC_MIX`/`HC_COMBINE` cases restored after a T-74 catch; tests unioned (BF16 cases + delivery `hc_gate_mix`). |
| `efa8709c5` (deepseek41 prompt optimization; #33578) | `src/llama-model.cpp` | **Union.** Kept the delivery's `llama_model_n_layer_swa` definition (removed upstream's newly-added duplicate) and adopted upstream's `include/llama.h` declaration; kv-cache-dsv4/deepseek41/speculative changes auto-merged. |
| `ade310008` (moe-cache in-graph lookup/fill; #33963) | `ggml/src/ggml-cuda/common.cuh`, `ggml-cuda.cu` | **Union.** Kept delivery's large `common.cuh` block and added upstream's `ggml_cuda_internal_async` declaration; in the CUDA graph loop kept the delivery GDN block and added the internal-async join at node and graph tail. Upstream engine stays separate/dormant (D302); `tests/test-moe-cache-ops.cpp` added. |
| `d820375bd` (qwen4exp direct depthwise PLE conv; #34164) | `src/llama-context.cpp`, `src/models/qwen4exp.cpp` | **Union with delivery default (D303).** Carried upstream's generic `CONV_2D_DW` BF16 CPU/Metal/tests, `LLM_FUSED_OP_CONV_2D_DW` probe/enum/cparams and llama-context probe; qwen4exp `build_ple` keeps the delivery's r441 shifted-copy fold as the only default path, and `cparams.fused_conv_2d_dw`/`auto_fcdw` are left false (the upstream direct-conv branch displaced the fold and failed `gate-ple-conv.sh`; measurement owed). **Measured 2026-12-17 (r552, TODO #476): NOT adopted.** As carried (FMA) it fails `gate-prefill-logits` (0.020829 / 95.784 % at default ubatch; 0.019780 / 94.673 % at `--ub 2048`) and moves greedy text; the unfused-RN variant is bit-identical but within noise of the improved r441 fold, which now lets the CONCAT node run normally (+2.2-3.4 % pp2048 at `-ub 2048`, KLD -0.000001 / 100.000 %, `gate-ple-conv` PASS). See `archive/work/todo-476-ple-direct-conv/README.md`. |
| `d521ac526` (qwen4exp QSA attention through K/V row lists; #33007) | `src/llama-context.cpp`, `src/models/models.h`, `src/models/qwen4exp.cpp` | **Delivery wins (D303).** Kept the delivery's QSA machinery (`build_qsa_top_k` / derived visibility / `llm_graph_input_qsa`) whole; upstream's qwen4exp `sel_group`/`sel_rows`/`build_qsa_sel` branch was not integrated (the delivery has no `llm_graph_input_kpool`/`build_qsa_sel` after its rewrite). Generic `ggml_internal_top_k_rows` CPU/CUDA op, kernels and tests carried and green (57/57); `llama-graph.cpp` `fused_kv_rows && kv_unified` auto-merged; delivery's KV-rows opt-in policy kept in `llama-context.cpp`. |
| `c06699f5a` (Vulkan SWA round-robin split-K; #32585) | `tests/test-backend-ops.cpp` | **Union.** Kept the delivery's maskless-WMMA vision cases and appended upstream's `test_flash_attn_ext_swa` cases (struct auto-merged). |

**T-3 line-multiset:** expected DIFFERS only on re-expressed unions (`ggml-backend.cpp` split-input
struct/signature/helper re-expressions; `dsv4-hc.cu` T templating; `ggml-cuda.cu` BF16 supports_op + restored
HC_MIX/HC_COMBINE; `llama-model.cpp` n_layer_swa comment/code move; `qwen4exp.cpp` PLE comment only;
`tests/test-backend-ops.cpp` unions; `common.cuh`/`gated_delta_net.cu`/`inkling2.*`/`mmq.cuh` carried from
earlier hops); all delivery capabilities accounted.

**Validation on final tree `d30a741fb8` (gfx1201, ROCm 10.2).** `all` build ok; coherence
**`1c5d32ac537d`** == HOP-4; `gate-prefill-logits.sh` canonical **0.000017 / 99.922 %**; `test-backend-ops`
**FLASH_ATTN_EXT 7793/7793** and the Hop-5 op batch (`DSV4_HC_PRE`, `DSV4_HC_POST`, `DSV4_HC_COMB`,
`DSV4_HC_WEIGHTS`, `REPEAT` incl. bf16, `CONV_2D_DW` incl. bf16, `TOP_K_MASK`, `ggml_internal_top_k_rows`)
**199/199**; `gate-ple-conv.sh` **PASS** (3 device arms x 3 repeats, PLE_CONV_DIRECT fires, switches inert);
`gate-qsa-multiseq-purity.sh` **PASS** (21 checks); `gate-qwen4exp-quant-coherence.sh` **PASS** (IQ4_NL/IQ4_XS
gather-transparent; section E sparse != dense `13406dc51399` vs `3098a0b3693c`); `gate-hc-fusions.sh`
**PASS** (`HIP_VISIBLE_DEVICES=0,1,2`, hard chain `01e567764365`, 5 numeric anchors match); `gate-host-pool.sh`
**61/61**; `gate-gather-mask.sh` **10/10** (`487888b20ddb`); `gate-two-lane-prefill.sh` **15/15**
(`86b7f9b5aa80`); `check-shlib-symbols.sh` 16/16. Cross-arch Qwen3.5-9B Q8_0 text **`aa6691ba9089`** on
gfx1201 and halo gfx1151 (fingon gfx1100 arm blocked: GPU0 is occupied by an unrelated resident llama-server,
23.5/24 GiB, so the 9B load OOMs — owed). GPU fault journal and gate logs clean. All PASSes recorded with
`gate-evidence.sh` against tree `d30a741fb8`. `gate-moe-promise.sh` seq arm PASS but its fault arm fails
identically on the HOP-4 tree (`MOE_EXPERT_TAKEOVER_FAULT=1` 3-device capture abort, exit 134) — pre-existing,
recorded owed; upstream `test-backend-sched` has 6/692 failures in the new host-weight "view" case (expects 3
splits; the delivery's r327 `split->n_inputs > 0` split rule yields 2, outputs/copy checks pass) — recorded.

---

## HOP-6 — `757b728aa..e578dffa8` (35 commits) — DONE 2026-12-16

Carry tip `f5939d679c021a53e4f7eeeb31720becc4f81d37`, tree
`830309a7c57b57349ecc4bfb44b5e6d3034cc06d`. All 35 upstream commits carried (`hop.sh` verified, subjects
match); guard `preserve.py` PASS (7 733 FA instances, 1 187 files, 19 CLI options, 196 `#define`s, 615 env
vars, 0 lost/renamed; 24 pre-existing unreachable tile instances unchanged); `all` build ok; coherence 4B Q8_0
3-GPU `-sm tensor` seed 42 = `1c5d32ac537d` (== HOP-5). No structural stop, no re-cut.

**Conflict resolutions (3 stops):**

| commit | paths | resolution |
|---|---|---|
| `ab8c2a34c` (server service mode, control endpoint via `.sock`; #31489) | `tools/server/server-models.cpp` | **Union.** Kept the delivery's `preset.get_env_entries()` application (`inst.meta.apply_env(child_env)`) under `SERVER_ROLE_INSTANCE` and added upstream's `spawn_env` loop (`set_child_env` per `KEY=VALUE`) before the router-port env; the rest of the service-mode commit (new `app/service.cpp`, `server-service.{cpp,h}`, `--service-sock` in `common/arg.cpp`, `server.cpp` socket routes, `server-models-sched` pinned/starved rules, unit test) auto-merged clean. Follow-ups `cb25b1e17` (models-max/memory-margin for service mode, `evicted` flag) and `0a78c1a33` (`/models/unload?wait=1`) auto-merged on the union tree. |
| `9aeaa889c` (Vulkan scalar FA narrow KV tiles; #33779) | `tests/test-backend-ops.cpp` | **Union.** Kept the delivery's RDNA4 decode/verify band GQA-12 cases and appended upstream's small-head (`h=8/16`) Vulkan scalar workgroup cases. |
| `2ce91a907` (ggml: grow the scheduler in place; #34398) | `ggml/src/ggml-backend.cpp` | **Union / delivery mechanism kept.** Took upstream's `ggml_backend_sched_set_graph_size()` / `ggml_backend_sched_fit_graph()` growth-in-place and `can_reuse` change, and extended the helper to preserve the delivery block-0019 per-tensor split-id array: allocate/free `hv_tensor_split_ids`, initialise all entries to `-1`, and keep it alongside `hv_tensor_backend_ids`/`hv_tensor_copies`/`hv_tensor_requires_copy`; the constructor delegates to the helper. Other auto-merged commits include `7bc939427` (cohere-transcribe-2.0 arch/model/mtmd tables, T-1 union), `42db93ea2` (Dspark Spark2.5/dflash optional tensors union), `4f70dda52` (upstream MoE cache macOS direct-I/O; D302 adaptations intact), `ec358c295`/`5303dd9c7` (unicode/vocab pre-tokenizers) and backend-only work. |

**T-74/T-3 line check:** newly missing delivery lines on shared files are only the two `hv_tensor_split_ids`
allocation lines re-expressed inside `ggml_backend_sched_set_graph_size` (delivery capability preserved; the
helper grows/frees the array); all other delivery `+` lines present verbatim, including the D302 MoE-cache
adaptations and the D303/scheduler surfaces.

**Validation on final tree `830309a7c57b57349ecc4bfb44b5e6d3034cc06d` (gfx1201, ROCm 10.2).** `all` build ok;
coherence **`1c5d32ac537d`** == HOP-5; `gate-prefill-logits.sh` canonical **0.000017 / 99.922 %**;
`test-backend-ops -o FLASH_ATTN_EXT` **7793/7793**; `test-alloc` all cases including upstream's
`test_sched_grow_graph_size`; `test-unicode`, `test-jinja` (589/589, 0 failures), `test-server-component`
(66/66) PASS; `gate-two-lane-prefill.sh` **15/15** (`86b7f9b5aa80`); `gate-sched-prefetch.sh` PASS
(3118 inputs, all text arms identical); `gate-node-budget.sh` PASS; `gate-host-pool.sh` **61/61**;
`gate-qwen4exp-quant-coherence.sh` PASS (IQ4_NL/IQ4_XS gather-transparent; section E sparse
`13406dc51399` == chain != dense `3098a0b3693c`); server gates **all PASS**: `gate-kv-admit.sh`,
`gate-park-idle-slots.sh`, `gate-cache-ram.sh`, `gate-server-text-reuse.sh` (20/20),
`gate-prefill-fairness.sh`, `gate-prefill-duty.sh`, `gate-prefill-progress.sh`; `check-shlib-symbols.sh`
16/16. Cross-arch Qwen3.5-9B Q8_0 text **`aa6691ba9089`** on gfx1201 and halo gfx1151; fingon gfx1100 arm
owed (GPU0 still occupied by the unrelated resident llama-server, 23.5/24 GiB — not killed). GPU fault
journal and all gate logs clean. All PASSes recorded with `gate-evidence.sh` against tree
`830309a7c57b57349ecc4bfb44b5e6d3034cc06d`. Existing owed items unchanged: `gate-moe-promise.sh` fault-arm
pre-existing failure; upstream `test-backend-sched` 6/692 view-case failures still reproduce (same as
HOP-5; delivery's r327 `split->n_inputs > 0` rule yields 2 splits vs expected 3); D303 PLE direct-conv/QSA
row-list measurements still owed. New `--service-sock` option / upstream generated docs are noted for the
final re-cut's `check-gen-docs.sh`.


---

## HOP-7 — `e578dffa8..e68935ee8` (35 commits) — DONE 2026-12-16

Carry tip `5cc63c365c3c0a1c6a5b17b5cf0afd6bf08cda5f`, tree
`3eecfb79744e6fc0d7ad19a4e9c7513548c5dfb2`. All 35 upstream commits carried (`hop.sh` verified, subjects
match); guard `preserve.py` PASS (7 733 FA instances, 1 187 files, 19 CLI options, 196 `#define`s, 615 env
vars, 0 lost/renamed; 24 pre-existing unreachable tile instances unchanged); `all` build ok; coherence 4B Q8_0
3-GPU `-sm tensor` seed 42 = `1c5d32ac537d` (== HOP-6). No structural stop, no re-cut.

**Conflict resolutions (4 stops) and semantic catches:**

| commit | paths | resolution |
|---|---|---|
| `87fc32a54` (MMVF for F32 few rows at small batches; #34348) | `ggml/src/ggml-cuda/ggml-cuda.cu`, `mmvf.cuh` | **Union.** Kept the delivery's `ne11_mmvf` decode/verify-band flattening and added upstream's `nchannels_y` parameter (`ne12*ne13`) to `ggml_cuda_should_use_mmvf`; kept the delivery's `ggml_cuda_mmvf_block_size` declaration beside the widened signature. |
| `5b6581740` (preserve signed Q8 values on HIP with unsigned char; #33585) | `ggml/src/ggml-cuda/quantize.cu` | **Union + folded fix.** Kept the delivery's chunked/scatter/GLU `quantize_mmq_q8_1` structure and applied upstream's `mmq_i8x4` signed code type plus `ggml_cuda_memcpy_1<4>` stores in both `quantize_mmq_q8_1` and `quantize_mmq_few_store`; also applied the same signed-code fix to the delivery-only `quantize_mmq_q8_1_swiglu` kernel (same plain-`char4` Q8_1 packing bug on HIP). |
| `8ea3a8cca` (server `--no-chat-input-special`; #32033) | `tools/server/server-context.cpp` | **Union.** Took upstream's `tokenize_chat_prompt(...)` branch (with `params.chat_input_special`) while keeping the delivery's `!prompt.is_array()` / `prompt.is_string()` tool-text-protection guards; in `handle_count_tokens` restored `body_parsed.at("prompt")` and the `json_is_array_of_numbers(prompt)` token-array count path beside upstream's `tokenize_chat_prompt` count. `common/arg.cpp`/`common.h`, server-common and tests auto-merged; `--service-sock` and `--no-chat-input-special` generated docs both present (`check-gen-docs.sh` PASS). |
| `289c5f9fe` (cap max decision span; #34514) | `src/llama-context.cpp`, `src/llama-ext.h` | **Union.** Kept the delivery's `llama_set_embeddings_nextn_from` / `llama_get_embeddings_n_embd` declarations and added upstream's `llama_n_spans_max` (both files). |

Further semantic catches during the hop: `c0c90515a` (qwen4exp PLE-head/dflash sanity checks) auto-merged its
target-layer encoder-width check inside the block the delivery extended to `QWEN4EXP`; guarded that check to
`EAGLE3`/`DFLASH` only (qwen4exp in-model MTP drafts have no `target_layer_ids`) after `gate-meta-slot.sh`
caught `qwen4exp encoder width mismatch: draft 2048 != target 0`. `f5a555cce` renamed `STOP_TYPE_LIMIT` to
the four specific types; the delivery-only `kv_full_stop` victim stop was mapped to
`STOP_TYPE_LIMIT_CONTEXT`. `60322a5cc` (qwen4exp hc norm on layer device) auto-merged its `cb(xn, "norm", il)`
into the delivery's chain while keeping the fused path; `d6affb538` SYCL indexer tests unioned. `0e08dab07` /
`e9baf2e1e` / `3605` etc auto-merged clean.

**T-74/T-3:** new missing delivery lines are only the intended re-expressions: `ggml-cuda.cu` (added
`nchannels_y` arg beside `ne11_mmvf`), `quantize.cu` (signed `mmq_i8x4`/memcpy stores incl. the delivery-only
swiglu kernel), `server-context.cpp` (token-array union guards and `STOP_TYPE_LIMIT_CONTEXT`). All other
delivery capabilities preserved (preserve.py green).

**Validation on final tree `3eecfb79744e6fc0d7ad19a4e9c7513548c5dfb2` (gfx1201, ROCm 10.2).** `all` build ok;
coherence **`1c5d32ac537d`** == HOP-6; `gate-prefill-logits.sh` canonical **0.000017 / 99.922 %**;
`test-backend-ops` **FLASH_ATTN_EXT 7793/7793**, **MUL_MAT 3039/3039** (incl. upstream's signed-Q8
Q4_K/Q2_K/Q8_0 cases), **LIGHTNING_INDEXER 374/374** (unioned SYCL-tail/strided-view cases);
`gate-tool-text.sh` **56/56** (full: text + vision + media + gemma4); `gate-meta-slot.sh` **PASS**
(A plain==mtp_fused `c6d8d892dce4`, B chain `f8a0cbfa5745`, C role `5ce81ea93850` diverges);
`gate-hc-fusions.sh` **PASS** (`HIP_VISIBLE_DEVICES=0,1,2`, hard chain `01e567764365`, 5 numeric anchors
match); `gate-qwen4exp-quant-coherence.sh` **PASS** (IQ4_NL/IQ4_XS gather-transparent; sparse
`13406dc51399` == chain != dense `3098a0b3693c`); `gate-ple-conv.sh` **PASS** (3 device arms x 3 repeats);
`test-arg-parser` OK, `test-chat` OK, `test-server-component` **72 tests / 361 assertions / 0 failures**;
`check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16. Cross-arch Qwen3.5-9B Q8_0 text
**`aa6691ba9089`** on gfx1201 and halo gfx1151 (both remote branches/builds at final tree `3eecfb79`);
fingon gfx1100 arm still owed (GPU0 resident llama-server 23.5/24 GiB, not killed; its branch/build at final
tree succeeded). GPU fault journal and gate logs clean. All PASSes recorded with `gate-evidence.sh` against
tree `3eecfb79744e6fc0d7ad19a4e9c7513548c5dfb2`.

---

## HOP-8 — BF16 result, FA tile K/V, q8_1 RMS_NORM*w (`e68935ee8..f6b187654`, 30 commits) — DONE 2026-12-16

Carry tip `6564f0f230521ac2ed7d078297298ce98e0b0522`, tree
`b25671e26cd27c8ddac52d2262c0f7ba8ea7bddd`. 30 commits in range: 29 carried, `4a32c88fe` (constant V
load length when head dim unpadded) was empty on the delivery tree (the delivery's `DKQp == DKQ` /
`DVp == DV` constant-folded short-circuit already carries the optimisation) and skipped by `hop.sh`'s
empty-pick rule. `preserve.py` PASS (2 accepted false positives, `CUDA_MUL_MAT_SCALE_BLOCK_SIZE` and
`GGML_CUDA_GRAPH_CHUNK_SIZE`: both names are present in the tree and upstream now defines the same names, so
the delta cancels; D305). `all` build ok; coherence `1c5d32ac537d` == HOP-7; `test-backend-ops -o MUL_MAT`
3059/3059 (includes upstream's new BF16-result cases). No structural stop, no re-cut, `fusion.cu` stays
deleted.

**Conflict resolutions:**

| commit | paths | resolution |
|---|---|---|
| `1e9833634` (specialize `mm_ids_helper` for `n_expert_used == 1`) | `ggml/src/ggml-cuda/mmid.cu` | Auto-merged case-1 call missed the delivery's `expert_bounds`/two-dst arguments; fixed to the delivery signature (folded into the carried commit; build caught it). |
| `8d406b03c` (write q8_1 rows of RMS_NORM*w; #34122) | `common.cuh`, `norm.cu`, `mmvq.cu`, `graph.cuh`, `ggml-cuda.cu`, `fusion.cu/cuh`, `ggml-cuda-try-fuse.cu/cuh` | **Union; fusion.cu ported (T-80).** Added the convert-scratch context fields and lookup; ported `ggml_cuda_convert_add_scratch`/`_lookup` into `ggml-cuda-try-fuse.cu`/`.cuh`; kept delivery's norm kernel `has_dst16`/`dst16`/`store_f32` and merged `T_convert`/`convert` q8_1 writer; mmvq keeps its per-graph q8_1 cache and uses a producer-written scratch when present; capture identity extended with per-node `prop_extra`; convert clear and scratch reservation wired into the delivery `disable_fusion`/two-pass graph_optimize path. Fixed an extra brace introduced in the mmvq union (build caught it; folded). |
| `fe1563f36` (q4_0/q8_0 K/V in tile kernel; #31234) | `fattn-tile.cuh`, `fattn-tile.cu`, `fattn-common.cuh`, `fattn.cu`, `generate_cu_files.py`, `template-instances/*` | **Delivery mechanism + upstream tuning rows.** Delivery already carries native q4_0/q8_0 tile loaders, diagonal/mixed instances and its own typed generator; kept its loader/dispatch/selector and generator, dropped upstream's 16 duplicate per-head TUs, adopted the gfx1201-tuned q4_0/q8_0 config rows via a type-aware accessor used on RDNA3/RDNA4 (RDNA2 keeps its override; other K/V types fall back to F16), updated the dedicated GQA-6 fold TU's config calls to q8_0. |
| `77e37107f` (MUL_MAT/MUL_MAT_ID BF16 result; #33024) | 33 shared files (CPU/ggml API auto-merged; CUDA conflicted) | **Union, T-82.** ggml API (`ggml_set_compute_type`/`ggml_set_type`), CPU kernels and other backends auto-merged. On CUDA, BF16 results on HIP are supported first-class through a dispatch-level F32 temporary (`ggml_cuda_mul_mat_via_type` in `ggml_cuda_mul_mat`/`_mul_mat_id`) so every delivery custom kernel stays intact; ported BF16 `mul_mat_scale` kernels, `supports_op` BF16 result acceptance (no HIP reject), BF16 `FILL`, and the NCCL F32 guard. Kept delivery's custom kernels unchanged; guarded fused matmul paths to F32 result/bias (`ggml_cuda_should_fuse_mul_mat`, `ggml_cuda_mul_mat_q_fusion_matches`, shared-expert type match, try-fuse bias F32) because their kernels were not given BF16 write-back; updated the few-row quantize call for the auto-merged `type_dst` argument; cleared the BF16 src1 cache before the temp's pool free (LIFO guard). `fusion.cu` removed (changes live in `ggml-cuda-try-fuse.cu`). |
| `221f47fe6` (NCCL F16/BF16 own-type AllReduce; #34659) | `ggml-cuda.cu` | **Union.** Kept delivery's NCCL failure fallback (`nccl_try`/`ggml_backend_cuda_comm_nccl_failed`), rank/stream mapping and measured `ggml_backend_cuda_comm_is_small` heuristic; adopted upstream's F16/BF16/F32 `ncclDataType_t` selection and non-F32 own-type reduction. |

**T-3/T-74 (left = delivery set tip `5c0a68813`).** 102 shared files: 67 line-multiset identical, 35 DIFFERS
(`ggml-backend.cpp`, `common.cuh`, `dsv4-hc.cu`, `fattn-common.cuh`, `fattn.cu`, `fattn-mma-f16.cuh`,
`fattn-tile.cu`, `fattn-tile.cuh`, `fusion.cu`, `fusion.cuh`, `gated_delta_net.cu`, `ggml-cuda.cu`,
`graph.cuh`, `inkling2.cu`, `inkling2.cuh`, `lightning-indexer.cu`, `mmf.cu`, `mmid.cu`, `mmid.cuh`,
`mmq.cu`, `mmq.cuh`, `mmq-few.cu`, `mmvf.cu`, `mmvf.cuh`, `mmvq.cu`, `moe-weighted-reduction.cu`, `norm.cu`,
`quantize.cu`, `generate_cu_files.py`, `llama-context.cpp`, `llama-model.cpp`, `models.h`, `qwen4exp.cpp`,
`tests/test-backend-ops.cpp`, `server-context.cpp`). Missing delivery `+` lines reviewed: all are intended
re-expressions/prior-hop unions — `mmvq.cu` q8_1 cache wrapper preserved plus convert-scratch lookup;
`mmid.cu` case-1 passes `expert_bounds`/two-dst args; `fattn-tile.cuh` type-aware config and GQA-6 calls
(q8_0); `ggml-cuda.cu` BF16-result F32-temp fallback and F32 fusion/bias guards, NCCL fallback +
`comm_is_small`, `ne11_mmvf`+`nchannels_y`, BF16 `mul_mat_scale` templates, internal-async condition;
`mmq.cuh` template signature re-expressed (delivery `write_back`/`force_tiling`/`has_gate` preserved);
`norm.cu` `has_dst16`+`store_f32`+`T_convert` merged; `quantize.cu` signed `mmq_i8x4` (HOP-7); `fusion.cu`/
`fusion.cuh` deleted and hunks in `ggml-cuda-try-fuse.cu` (convert-scratch + F32 bias guards present);
`tests/test-backend-ops.cpp` type list unioned with NVFP4/BF16 cases. `preserve.py` green.

**Validation on final tree `b25671e26cd27c8ddac52d2262c0f7ba8ea7bddd` (gfx1201, ROCm 10.2).** `all` build
ok; coherence `1c5d32ac537d` == HOP-7; `gate-prefill-logits.sh` canonical **0.000017 / 99.922 %**;
`test-backend-ops` **FLASH_ATTN_EXT 7801/7801**, **MUL_MAT 3059/3059**, **MUL_MAT_ID 1596/1596**;
`gate-mixed-kv.sh --build` **PASS 14/14** (default/mixed0/native0 FA 7809/7793/7793, QSA 53/53, width
purity x3, text x3, refusal, qwen4exp QSA mixed q8_0/q4_0+q5_1, faults clean); `gate-hc-fusions.sh`
**PASS** (`HIP_VISIBLE_DEVICES=0,1,2`, hard chain `01e567764365`, 5 numeric anchors, censuses ok;
without the pin the census arms OOM on one 24 GiB card); `gate-ple-conv.sh` **PASS** (3 device arms x 3
repeats); `gate-meta-slot.sh` **PASS** (A `c6d8d892dce4`, B `f8a0cbfa5745`, C role `5ce81ea93850`
diverges); `gate-qwen4exp-quant-coherence.sh` **PASS** (IQ4_NL/IQ4_XS gather-transparent; sparse
`13406dc51399` == chain != dense `3098a0b3693c`); `check-shlib-symbols.sh` 16/16. Cross-arch
Qwen3.5-9B Q8_0 text **`aa6691ba9089`** on gfx1201 and halo gfx1151 (halo branch `hop8-check-261216`
tree `b25671e2`); fingon gfx1100 arm still owed (its branch/build at final tree succeeded, but GPU0 is
occupied by the unrelated resident llama-server, 91 % VRAM — not killed). GPU fault journal + all logs
clean. All PASSes recorded with `gate-evidence.sh` against tree `b25671e2`. No structural stop, no re-cut.


---

## HOP-9 — PTQ1_0 ternary + header/instantiation reduction (#241–#265) — DONE 2026-12-17

Carry tip `c3465177e06d4da9710d458ac1665dd7b7e4fb22`, tree
`32c0e879e093e044fcaf7c78c085b574f66648d9`. All 25 upstream commits carried (`hop.sh` verified, subjects
match); guard `preserve.py` PASS (7 733 FA instances, files the delivery adds 1 188 = +1 new shared
instrumentation header `ggml-cuda/ggml-cuda-instrument.cuh`, 19 CLI options, 197 `#define`s, 615 env vars,
0 lost/renamed; 24 pre-existing unreachable tile instances unchanged). No structural re-cut (carry-only;
HOP-10 is the required re-cut).

**Conflict resolutions (3 stops):**

| commit | paths | resolution |
|---|---|---|
| `6b6061a68` (ggml-cuda: reduce kernel instantiations and header dependencies; #34513) | 31 files, 11 conflicted (`common.cuh`, `fattn-common.cuh`, `fusion.cu/cuh` modify/delete, `ggml-cuda.cu`, `lightning-indexer.cu`, `mmq.cu`, `mmq.cuh`, `mmvf.cu`, `mmvf.cuh`, `mmvq.cu`) | **Structural port + union (T-80/T-81).** `fusion.cu/cuh` stay deleted; upstream's move of Inkling2 matchers into `inkling2.cu` was not duplicated — the delivery already keeps those matchers (with its union additions) in `ggml-cuda-try-fuse.cu`/`.cuh` (T-80). Matrix dispatch moved from `ggml-cuda.cu` to new `mm.cu`/`mm.cuh`; delivery's extended `ggml_cuda_mm_fusion_args_host/_device` re-homed into `mm.cuh` (removed from `common.cuh`), and delivery's `mmq_args` (`float* dst`, `expert_bounds`, `x_gate`, `glu_op/glu_limit`), `mul_mat_q_case` gate macro/externs and extended declarations re-homed into `mmq-config.cuh`/`mm.cuh`; delivery's `write_back` typedef and include additions preserved in `mmq.cuh`; `ggml_cuda_mul_mat_q_fusion_matches` exported for graph-optimize; shared instrumentation globals made inline in `ggml-cuda-instrument.cuh` for the two TUs; CMake `FA_QUANTS` combination defines extended to delivery's `fattn-rdna-policy.cu`. `fattn-common.cuh`: upstream's vec-KQ kernels moved to `fattn-vec-quant.cuh` with delivery's `vec_dot_fattn_vec_KQ_iq4_nl`, `dequantize_V_iq4_nl` and IQ4_NL cases ported in; `flash_attn_mask_to_KV_max` moved to `fattn.cu`; delivery's extended `flash_attn_combine_results<D, has_had>` (`q8`/`had_dst`) ported to `fattn.cu` behind `launch_fattn_combine_results` (call sites in `fattn-common.cuh` and `fattn-qsa.cu` updated); `flash_attn_load_tile_dequant` stayed removed (delivery's BF16 tile arms and native loaders kept). Fixes folded into the carried commit: `quantize-types.cuh` gets `mmq_get_q8_1_ds_layout` (moved out of `quantize.cu`), `quantize.cu` includes `unary.cuh`, `mmvq-moe.{cu,cuh}` include `quantize-types.cuh`/`mm.cuh`, `fattn-qsa.cu` includes `fattn-vec-quant.cuh`. |
| `2b4e7f646` (CI: run test-quantize-target in a single self-hosted job) | `tests/CMakeLists.txt` | **Union:** kept delivery test entries (`test-preset`, `test-speculative-adaptive`, `test-spec-type-exclusion`) and upstream's `quantize` label on `test-quantize-target`. |
| `16284da37` (moe-cache: support experts in CPU buffers that are not host memory) | `tests/test-llama-archs.cpp` | **Union:** kept upstream's `NON_HOST` buffer-type helpers and `<ggml-backend-impl.h>` include, and kept delivery's updated host-expert comment, `moe_cache_test()` guard and `dc.experts`/`host_experts_overrides` overrides. |

Six carried commits already existed on `rebase-261216/hop9-wip` (`089c91ccc` clef-2, `0deaed4d4`,
`552f4de38`, `cbc74f70f` PTQ1_0 ternary, `18f0c69a0`, `3e6264c6c`); `clef2.cpp` was adapted to the delivery
`build_hc_mix` tensor/`inject` out-param API (fix folded into that carried commit). `dc93509ad` PTQ1_0
auto-merged as a union with delivery's TQ1_0/TQ2_0 family (T-83) — no enum/type renumbering or replacement;
`4b6414fa9` qwen35/qwen35moe crop auto-merged as a union with delivery's models (T-84). No delivery arm
removed; upstream's MoE cache stays separate/dormant (D302); qwen4exp delivery wins (D303).

**T-3/T-74 (left = delivery set tip `5c0a68813`).** 115 shared files: 79 line-multiset identical, 36
DIFFERS (output `work/hop-9-t3.txt`; missing-line review `work/hop-9-t74.txt`). New-only missing delivery
lines reviewed and accounted: `common.cuh` 88 lines = `ggml_cuda_mm_fusion_args_*` structs re-homed to
`mm.cuh`; `ggml-cuda.cu` 1001 lines = the matrix-dispatch block moved to `mm.cu` plus inline instrumentation
re-expressed in `ggml-cuda-instrument.cuh` (all delivery functions/knobs present in the new TUs);
`mmq.cuh` 44 lines = `mmq_args`/gate declarations/defaults re-homed to `mmq-config.cuh`/`mm.cuh` and
`DECL_MMQ_CASE_GATE` re-expressed; `qwen4exp.cpp` 3 lines = clef-2 `has_lm_head()` indentation re-expression;
deleted `fusion.cu/cuh` hunks remain in `ggml-cuda-try-fuse.cu` (T-80). `preserve.py` green.

**Validation on final tree `32c0e879e093e044fcaf7c78c085b574f66648d9` (gfx1201, ROCm 10.2).** `all` build ok;
coherence 4B Q8_0 3-GPU `-sm tensor` seed 42 = **`1c5d32ac537d`** == HOP-8; `gate-prefill-logits.sh`
canonical **0.000017 / 99.922 %** (base unchanged); `test-backend-ops` **FLASH_ATTN_EXT 7813/7813**,
**MUL_MAT 3059/3059**, **MUL_MAT_ID 1596/1596**; `gate-tq.sh` **PASS 18/18** (op oracle 61/61 + 16/16,
NMSE exactly 0, text/census/neutrality arms); `gate-qsa-multiseq-purity.sh` **PASS 21/21**;
`gate-qwen4exp-quant-coherence.sh` **PASS** (gather transparent; sparse `13406dc51399` == chain != dense
`3098a0b3693c`); `gate-hc-fusions.sh` **PASS** (`HIP_VISIBLE_DEVICES=0,1,2`, hard chain `01e567764365`, 5
numeric anchors, censuses ok); `gate-ple-conv.sh` **PASS** (3 device arms x 3 repeats); `check-shlib-symbols.sh`
16/16; Qwen3.5-9B Q8_0 text **`aa6691ba9089`** on gfx1201 and halo gfx1151 (halo branch `hop9-check-261216` tree
`32c0e879`, build ok; fingon branch built/in-progress with GPU0 still occupied by the resident server, gfx1100
text owed); GPU fault journal + logs clean. All PASSes including `cross-arch-9b` recorded with `gate-evidence.sh`
against tree `32c0e879`. Existing owed items unchanged (`gate-moe-promise` fault
arm, `test-backend-sched` view case, D303 PLE/QSA row-list measurements, gate-gdn-epi q4k model absent, final
re-cut `check-gen-docs.sh`).

---

## HOP-10 — `f5b4584c7..c873d177e` (35 commits; REQUIRED re-cut) — DONE 2026-12-17

Carry tip `2addad486c5bde622275d16ed9cf9a12b846f486`, tree `41e70b45c2685cfe053aebad8a0c614de2256281`.
35/35 upstream commits carried (`hop.sh` verified, subjects match); `preserve.py` **PASS** (7 733 FA instances,
1 188 delivery files, 19 CLI options, 197 `#define`s, 615 env vars, 0 lost/renamed; 24 pre-existing unreachable
tile instances unchanged). `all` build ok; coherence 4B Q8_0 3-GPU `-sm tensor` seed 42 = **`1c5d32ac537d`**
(== HOP-9). No gate ladder yet; re-cut not finished; `patches/` and `release.json` untouched.

**Conflict resolutions (5 stops incl. structural):**
* `e80a04cbb` (hc_pre weights inside kernel): `dsv4-hc.cu` union (delivery T/wbf16/xbf16/NT/vec4 + upstream
  affine weights; vec4 disabled for affine); `fusion.cu` hunk ported to `ggml_cuda_try_fuse_hc_weights` in
  `ggml-cuda-try-fuse.cu`; `fusion.cu` stays deleted.
* `7c51d8cd0` (HIP staged uploads): `ggml-cuda.cu` union (delivery bounce/slab/VMM kept; staged upload context +
  methods added; moved `ggml_cuda_host_malloc` keeps Win32 flush; staged teardown before delivery returns).
* **`ca230f755` (#280 common.cuh split, T-81/D304):** upstream's split taken intact; all 1 679 delivery `+` lines
  of old `common.cuh` re-homed into the matching new headers (`context` 301->1 822, `math` 162->182, `reduce`
  356->428, `common` 278->329; `arch/float/launch/fastdiv` unchanged). Delivery's duplicate
  `ggml_cuda_is_view_or_noop` removed from `common-rdna-host.cuh` (upstream owns it in `common-context.cuh`;
  `common-rdna-host.cuh` includes context). Added new-header includes to 65 delivery/affected TUs and headers
  (allreduce-hip, delivery-only CUDA TUs, kv-pool, etc.). `fusion.cu/cuh` stay deleted.
* `10e2aca03` (RDNA2 MMVQ): delivery NAVI21 kept for RDNA2; upstream RDNA3_5/RDNA4_M split applied in device
  selector + `mmvq.cuh` host table; upstream RDNA2 `calc_rows_per_block` branch added beside NAVI21.
* `1f073164f` (BF16 mat-vec warps): delivery `mul_mat_vec_f_vb` + upstream `mul_mat_vec_f_bf16_warp_rows` kept;
  adapted new launch to HOP-8 F32-result convention (no `T_dst`).
* `a16e31ea3` (BF16 rope / norm fusion): `rope.cu/.cuh` union — BF16 input `T` threaded through delivery
  `rms_norm_mul_rope_f32_dev`/`_cuda` (FWHT/KV/qk_pair stay F32-only), generic `fused_out` CPY handling, BF16->F32
  rope arms; `ggml-cuda-try-fuse.cu/.cuh` + `common-context.cuh` got `should_fuse_rope_cpy`, ROPE+CPY and
  RMS_NORM+MUL+ROPE+CPY matchers/dispatch, and `check_inputs` on `ggml_cuda_check_fusion_memory_ranges`
  (delivery immutable-leaf rule kept, CPY src[1] skipped).
* `b046a8d2d` auto-merged in `src/llama-model.cpp` (Hadamard kinds/enum union; D303 qwen4exp graph untouched).
  `fusion.cu/cuh` stayed deleted; upstream MoE cache stays separate/dormant (D302).

**Re-cut (aborted cleanly, owed):** `apply-all.sh -3` from `rebase-261216/up` (`c873d177e`) stopped at block
0000 with 16 conflicted files (`work/hop-10-recut-block0000-conflicts.txt`); `git am --abort` run and temporary
`rebase-261216/set` deleted; `~/llama.cpp` clean on `rebase-261216/carry` @ `2addad486` (tree `41e70b45c`).
Next: finish block 0000+ re-cut (assign shared `ggml-cuda-instrument.cuh` to block `0001`), require
`set` tree == `41e70b45c`, run `make-patches/make-release/validate-set/check-rung-file-sets/check-credit`,
then the HOP-10 gate ladder and close.



**HOP-10 re-cut (2026-12-17 261217.003).** Set chain rebuilt on `c873d177e` at tree `41e70b45c` (== carry);
`validate-set.sh` PASS, `check-rung-file-sets.py` PASS (82 transition decision rows), `check-credit.sh` PASS;
`check-block-closure.py` PASS 0 after 227 accepted line-layer rows (default allow path fixed to repo root). Caveat:
12 files were deferred wholesale to block 0000 for syntax closure; final tree byte-identical, layer attribution needs
maintainer review. HOP-10 validation ladder (preserve.py recheck, KLD, ops, gates, cross-arch, evidence) still owed;
not yet closed.


**HOP-10 validation run (2026-12-17 261217.004).** `preserve.py` PASS; `validate-set.sh` PASS; coherence,
KLD, op matrices, gates, shlib, cross-arch (incl. fingon gfx1100 `aa6691ba9089`, owed arm closed) all green and
recorded on tree `41e70b45c`. **HOP-10 is NOT closed**: `gate-mixed-kv.sh --build` fails its width-purity arm
(q8_0/q8_0, Qwen3.8-27B Q4_K_M, 3 GPU `-sm tensor`: nondeterministic W=7 vs W=8, rows 6/7). Tree bisect pins the
regression to HOP-9 commit `c34136877` (qwen35/qwen35moe crop-before-wo #34046); kill-switch matrix narrows it to
verify-band Q8_1 fusions (`DISABLE_FUSION`, `FUSE_Q8_1_VERIFY=0`, `FUSE_ADD_RMS_Q8=0`, `DISABLE_NORM_Q8_1=1` pass
3/3; other switches fail). Full detail `work/hop-10-width-purity-finding.txt`. Next: isolate/fix the fusion
interaction (or the crop), then re-run the full HOP-10 ladder including gate-mixed-kv and gate-spec-purity and close.


**HOP-10 closed (2026-12-17 261217.005).** Width-purity regression root-caused to a delivery-side
missing alloc dep / range check in the verify-band Q8_1 norm fusions (norm.cu + graph_optimize), exposed by
the HOP-9 crop commit `c34136877` changing buffer packing: `ggml_cuda_op_add_rms_norm_q8_1` / `_op_rms_norm_q8_1`
wrote their MUL output over a partially overlapping range of an input the fused kernel reads (measured W=8
last-layer `dst = b + 138240` bytes), racing thread blocks across token rows. Fixed in the delivery blocks
(0007 helper + add_rms check, 0011 norm_q8_1 try_fuse check, 0016 graph_optimize alloc deps for both patterns);
upstream `c34136877` kept, all fusions still fire (0 declines). Carry tip folded at `2959a86ef` (tree
`71fce1bc35ba287bb06d323ab3ecdffc03851a02`); set chain amended at blocks 0007/0011/0016 -> tip `a9aafa115`
(same tree); `make-patches`/`make-release` regenerated patches/ + rdna-boosts-all.patch + release.json (base
`c873d177e`, derived tip `bf67005c3`, tree `71fce1bc`); `validate-set` PASS (strict 21/21, tree match,
closure 0, syntax 76, credit 0 debt), `check-rung-file-sets` 0 unexplained (82 rows), `check-block-closure` 0
(227 rows), `check-credit` 0 debt. Full ladder on tree `71fce1bc`: `preserve.py` PASS; build all ok; coherence
`1c5d32ac537d`; KLD 0.000017 / 99.922%; FA 7817/7817, MUL_MAT 3067/3067, MUL_MAT_ID 1596/1596 and touched ops
(ROPE 714, ROPE_CPY/RMS_NORM_MUL_ROPE 508, RMS_NORM 121, DSV4_HC_PRE 26/POST 29/COMB 11/WEIGHTS 12, HC_MIX 62,
HC_COMBINE_MIX 23, GATED_DELTA_NET 112, PAD 39); `gate-tq` 18/18; `gate-qsa-multiseq-purity` 21/21;
`gate-qwen4exp-quant-coherence`, `gate-ple-conv`, `gate-norm-rows-alias`, `gate-meta-slot`, `gate-hc-fusions`
(3-GPU chain `01e567764365`) PASS; `gate-mixed-kv.sh --build` PASS 14/14 (FA 7825/7809/7809, QSA 53/53, width
purity q8_0/q8_0 + q8_0/q5_1 + q8_0/q4_0, text/refusal/QSA arms; run with `LLAMA_SRC=~/llama.cpp`);
`gate-spec-purity` PASS (plain==draft q8_0+bf16, width probe q8_0+bf16 flat+boundary); `check-shlib-symbols`
16/16; cross-arch Qwen3.5-9B Q8_0 `aa6691ba9089` on gfx1201 + halo gfx1151 + fingon gfx1100 (remote branches
`hop10b-check-261216` @ `2959a86ef`, tree `71fce1bc`, builds rc 0); local+remote GPU faults clean. All PASSes
recorded with `gate-evidence.sh` for tree `71fce1bc35ba287bb06d323ab3ecdffc03851a02`. Recut attribution caveat
(12 wholesale block-0000 files, 82 file-set rows + 227 closure allowlist rows; final tree byte-identical to carry)
still needs maintainer review before any release/tag/push.


---

## HOP-11 — `c873d177e..191ce2bbe` (30 commits + 1 fixup) — DONE 2026-12-17

Carry tip `2cbc677fe`, tree `61c8eb5a8b018c750967f2d394f8bf83e62c0b8a`. All 30 upstream commits carried
(`hop.sh` verified, subjects match); `preserve.py` PASS (7 733 FA instances, 1 188 files, 19 CLI options,
197 `#define`s, 615 env vars, 0 lost/renamed; 24 pre-existing unreachable tile instances unchanged); `all`
build ok; coherence 4B Q8_0 3-GPU `-sm tensor` seed 42 = **`1c5d32ac537d`** (== HOP-10). One fixup commit at the
tip (`2cbc677fe`) keeps MMVF/MMVQ on the HOP-8 F32-result convention (below).

**Conflict resolutions (10 stops incl. 2 fusion.cu modify/delete):**
* `4f0f9685e` (flaky kv idle-slot test): union; kept delivery's lazy-idle/parking tests (`test_idle_slots_stay_resident`,
  eager kill switch) and took upstream's `wait_for_tag` + `/slots` deterministic assertions, plus the stopped-log checks.
* **`d316259b1` (draft/target shared compute buffers, T-87):** union. `ggml-alloc.c`: delivery's chunk-quantised
  compute allocation/margin kept and upstream's `min_sizes` threaded through `ggml_vbuffer_alloc`; merged shared
  pool/generation (`ggml_gallocr_buf_pool_*`, `alloc_gen`, `can_reuse`), delivery's probe path keeps reporting
  `buffers_grown` (no `shared && no_alloc` short-circuit) and `drop_buffers` bumps the pool generation; `needs_realloc`
  combines `layout_valid` with upstream's NULL-buffer check. `ggml-backend.cpp`: upstream's `shared` growth
  notification integrated with delivery's probe/no-sync multi-device rule; `drop_buffers` and `new_child`/`can_reuse`
  both kept. `llama-context.{cpp,h}`: child sharing unioned with delivery's alt scheduler, meta view slots, two-lane
  lane-scheduler and `PIPE` reuse rule; `sched_alt_select` creates a second child scheduler where sharing is available;
  destructor/registration/breakdown kept both branches.
* **`f8b2ea0be` (upstream MoE cache prefill-scratch borrow, D302):** union; upstream engine stays separate/dormant
  (`--moe-cache-mib` default off); kept delivery's `kv_pool_bytes` and added `llama_test_get_moe_cache_borrow_info`;
  `sched_shared_parent` refuses a parent whose upstream borrow is active; delivery's narrow-2/alt paths kept.
* `4530d1c83` (MUL_MAT_ID contiguous tiles per expert): ported upstream's per-expert `tile_spec` indexing into the
  delivery's shared `mm_ids_write_tile_spec` (used by both generic and 512-expert fast path); comments updated.
* **`96ffc6887` (BF16 residual into MMVQ/MMVF, T-80/T-82):** ported the `fusion.cu` matcher changes into
  `ggml-cuda-try-fuse.cu` (`ggml_cuda_bias_has_dst_strides`, same-shape+stride check, self-bias reject, MMVF
  `tensors_overlap(bias_node, src1)` guard, BF16-bias predicate). The upstream MMVF/MMVQ kernel BF16-write-back
  assumes `T_dst`, which the delivery's HOP-8 BF16-result convention deliberately does not carry (HOP-8 resolves
  BF16 MUL_MAT results through the dispatch-level F32 temporary and guards fused matvec paths to F32 result/bias).
  Build caught the dangling `T_dst`; fixup `2cbc677fe` reverts those two kernel hunks, keeping the delivery fused
  kernels F32-result while the HOP-8 dispatch path continues to serve BF16 results.
* **`3f4c934b9` (BF16 SSM_CONV and GDN q/k/v, T-82):** union. `gated_delta_net.cu`/`gated-delta-net-mma.*`/
  `ssm-conv.cu` templated on input type `T` (F32/BF16) while preserving delivery `NG`, `beta_sigmoid`, `s_ids`/
  deferred gather, replay, prologue, fixed-D tail and chunked prefill; chunked prefill is `if constexpr (T==float)`
  (its kernels read F32 q/k/v) so BF16 q/k/v takes the sequential/MMA path; prologue remains F32-only per upstream
  and `gdn_rms_norm_scale` path; `fusion.cu` SSM_CONV BF16 checks ported into `ggml-cuda-try-fuse.cu`; CPU/CANN/
  Metal/SYCL auto-merged; upstream's new BF16 test cases adapted to delivery's `K` constructor parameter.
* Other upstream commits auto-merged (d277 BF16 RMS_NORM dispatch, 94f CPU tiled FA, Vulkan/Metal/RPC/SYCL/CI/UI).

**Validation on final tree `61c8eb5a8` (gfx1201, ROCm 10.2):** `preserve.py` PASS; `all` build ok; coherence
**`1c5d32ac537d`**; `gate-prefill-logits.sh` canonical **0.000017 / 99.922 %**; `test-backend-ops`
**FLASH_ATTN_EXT 7822/7822**, **MUL_MAT_ID 1597/1597**, **GATED_DELTA_NET 118/118**, **SSM_CONV 77/77**,
**RMS_NORM 121/121**; `gate-gdn-epi.sh` PASS (`GPU=0,1,2 GPU_MERGED=0,1,2`; f32 + merged arms all PASS;
Q4_K `ssm_alpha` model absent REPORTED as #480); `gate-mtp-dev-rows` PASS (`ef279d67a708`, acceptance 84/126),
`gate-mtp-hnorm` PASS (`b5a372227fa8`, grouped vs whole-width acceptance 0.71076/0.69623), `gate-ckpt-reuse` PASS;
`gate-mixed-kv.sh --build` PASS **14/14** (`LLAMA_SRC=~/llama.cpp`: FA 7830/7814/7814, QSA 53/53, width purity
q8_0/q8_0 + q8_0/q5_1 + q8_0/q4_0, text/refusal/QSA arms, journal clean); `check-shlib-symbols` 16/16; local GPU
faults clean. A first parallel invocation of `gate-gdn-epi` + MTP gates was invalid (GPU contention/OOM); rerun
sequentially on an idle box gave the PASSes above. Evidence recorded for tree
`61c8eb5a8b018c750967f2d394f8bf83e62c0b8a`. HOP-12 (`191ce2bbe..c4b6890f8`, 18 commits, REQUIRED final re-cut) is next.

---

## HOP-12 — `191ce2bbe..c4b6890f8` (18 commits + 2 fixups) — DONE 2026-12-17

**The final re-cut hop.** Carry tip `402c8b7be`, tree `823d2080b8ee66c26d271090a3b601591092d192`; 18 upstream commits
carried (`hop.sh` verified all `-x` trailers/subjects; 82 conflicted paths at hop sizing); `preserve.py` PASS
(7 733 FA instances, 1 188 files, 19 CLI options, 197 `#define`s, 615 env vars, 0 lost/renamed; 24 pre-existing
unreachable tile instances unchanged); `all` build ok; coherence 4B Q8_0 3-GPU `-sm tensor` seed42 = **`1c5d32ac537d`**.
Two tip fixups: `d72fa63f6` computes `tiles_by_col` on the host for `mm_id_retile_kernel` (device can't call the
host inline); `402c8b7be` adapts `test-backend-sched`'s host-weight view split expectation to the delivery's r327
`split->n_inputs > 0` rule (TODO #475).

**Conflict resolutions (82 conflict files; key stops):**
* `864f14b86` moe-cache looped-layer bank dedup, `d8f2a2a26` CPU-share within graph, `c4b6890f8` per-device binding,
  and the upstream engine stay separate/dormant (D302); test-llama-archs unioned (delivery DeepSeek4/41 preserved,
  INKLING2_LOOP added; `supports_moe_cache` skip + `moe_cache_cpu_share` device config unioned).
* **`571cefad8` server disk cache (T-86):** union in `server-slot-sched.{cpp,h}`, `llama-ext.h`; delivered
  `find`/`has_better` wrappers updated for upstream `find_better` f_keep out-param and disk lookup; `pop_oldest`
  saves to disk then pops while the delivery's alloc make-room path still moves buffers to the recycle pool only
  after the entry leaves `states` (issue #482); delivery parking/compaction declarations kept beside upstream
  `llama_state_seq_compat_id`.
* **`b3f8560b5` Optimize MUL_MAT_ID for MOE cache (T-85/D302):** union with the delivery's `mmid.cu` per-expert
  `tile_spec` writer, `expert_bounds`, two-dst pair fusion, `mm_ids_helper_512_10` fast path, and `mm_ids_helper`
  duplicate-id/tile-by-col layout; `ggml_cuda_mm_ids_n_tiles`/`tiles_by_col` added to `mmid.cuh`, used by
  `mmf.cu`/`mmq.cu` (generic and pair arms), 512-expert and retile kernels; upstream hash quantizer kernel added to
  `quantize.cu` with the delivery one-arg `quantize_mmq_few_store<ds_layout>`; `mmq.cuh` `block_nums_xy_tiling.y`
  guard kept with delivery `has_gate` templates; `quantize.cuh`/`mmq-few.cu` auto-merged.
* `859587afd` server typed d1 answers/options: `llama-ext.h` union (calibration declaration + delivery nextn/layer-inp
  block); `1d805e0b3`/`db1abdd89` auto-merged.
* **`ad745b609` Inkling 2 depth-mix fusion layout-independent (T-80/T-4):** `fusion.cu` stayed deleted; hunk ported
  into `ggml-cuda-try-fuse.cu` via `ggml_cuda_match_depth_mix` + wrapper (delivery body kept; alloc deps moved to
  `ggml-cuda.cu` using the shared matcher plus view roots); `inkling2.cu` matcher region not resurrected.
  `gate-inkling-decode.sh` PASS (DEPTH_MIX 44/44, LOOP_CTRL 13/13, PAD 39/39, FILL 11/11, censuses/text).
* `cb892788b` loader mmap prefetch guard unioned with delivery `--lazy-mode mlock` block in `llama-model.cpp`.
* **`6d44fea7e` qwen4 Dflash2 (D303):** delivery `qwen4exp.cpp` graph kept; upstream's layer-input attention tap
  (`embeddings_layer_inp_attn`, `set_embeddings_layer_inp_attn`) unioned into the delivery graph; other
  `llama-context/cparams/ext/speculative/convert` auto-merged. Both D201 `qwen4exp.cpp` adaptations are present in
  the tree and the set (they live in block `0012`'s qwen4exp loader segment, same as the HOP-10 set, not block `0010`
  as D201's wording assumed — noted for maintainer review).
* Other upstream commits auto-merged.

**Final re-cut at `c4b6890f8`:** 21-block chain rebuilt with ownership reconstruction from the HOP-10 block chain plus
`recut-chain.py` syntax repair and R2(c) symbol deferral; `rebase-261216/set` tip `738b2ce14`, tree `823d2080` == carry
tree; `make-patches.sh`/`make-release.sh` regenerated `patches/`, `rdna-boosts-all.patch`, `release.json` (`base`
`c4b6890f8`, `n_blocks` 20, `n_temporary` 1, `n_default` 21, `n_optional` 0, derived tip `e21971323`, tree `823d2080`,
release string inherited `v20-8e821c729-r545`). `validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, closure 0,
syntax 66 < ratchet 76, credit 0 debt, file-set 0 unexplained with 77 decision rows / 219 closure allow rows; stale
allowlist rows pruned). `check-rung-file-sets.py`, `check-block-closure.py`, `check-credit.sh`, `check-gen-docs.sh` PASS.

**Final-tree validation (tree `823d2080`; all PASSes recorded with `gate-evidence.sh`):** KLD canonical
**0.000017 / 99.922 %**; host-expert KLD Qwen4-35B-A3B 3-GPU `-sm tensor -ub 2048 -ncmoe 48` `--ab
MOE_EXPERT_PREFILL_IN_PLACE=0` **-0.000000 / 100.000 %**; `test-backend-ops` **FLASH_ATTN_EXT 7822/7822**,
**MUL_MAT 3068/3068**, **MUL_MAT_ID 1609/1609**; `gate-inkling-decode` PASS; server gates `gate-kv-admit`,
`gate-park-idle-slots`, `gate-cache-ram`, `gate-prefill-fairness`, `gate-prefill-duty`, `gate-server-text-reuse` 20/20,
`gate-prefill-progress` PASS; `gate-host-pool` 61/61; `gate-gather-mask` 10/10; `gate-moe-promise` PASS both arms
(`seq` broken=0 stale=2304; `fault` broken=240 repaired=240 text c16ca3874bc2 — TODO #481 fault arm now passes);
`gate-qwen4exp-quant-coherence` PASS (IQ4_NL/IQ4_XS transparent; sparse QSA fused==chain; IQ3_XXS/Q4_K_M absent/SKIP);
`gate-ple-conv` PASS (3 device arms x3); `gate-qsa-multiseq-purity` 21/21; `gate-hc-fusions` PASS (3-GPU, hard chain
`01e567764365`, 5 numeric anchors); `gate-meta-slot` PASS after updating the role non-vacuity arm to also set
`LLAMA_SHARE_COMPUTE_BUFFERS=0` (HOP-11 sharing makes the pre-fix role slot coherent otherwise; fixed default arms
unchanged); `gate-mtp-dev-rows` PASS (`ef279d67a708`, 84/126); `gate-mtp-hnorm` PASS (`b5a372227fa8`, 0.71076 vs
0.69623); `gate-ckpt-reuse` PASS; Qwen4-35B-A3B greedy `bb3b4803436c` (3-GPU `-sm tensor`, seed42, 64 tok);
`gate-spec-purity` PASS (plain==draft q8_0+bf16, 8 axes, width probe flat+boundary); `test-backend-sched` exit 0
(6/692 failure resolved by adapting the expectation to the delivery split rule; #475); `check-shlib-symbols` 16/16;
`check-gen-docs` PASS; local + halo/fingon cross-arch 9B Q8_0 **`aa6691ba9089`** (builds rc0, tree `823d2080`); GPU
faults clean.

**Open for maintainer sign-off before any release/tag/push:** TODO #479 HOP-10/12 re-cut attribution caveat (12
wholesale block-0000 files from HOP-10 remain; 77 file-set rows + 219 closure allowlist rows; final tree byte-identical
to carry) and `patches/README.md` HOP-10/11/12 amendment notes; D301 adaptation placement note above; TODO #475/#481/#482
resolutions to close; TODO #476/#477 remain unmeasured/parked; #478 clef-2 text gap; #480 Q4_K ssm_alpha model absent;
#443 `gate-arch-variants.sh` build/gate decision (build-dl + foreign gfx1100 build not yet completed when this record
was written; check /tmp/hop12-build-dl.log and /tmp/hop12-build-gfx1100.log for the run). No release, tag, fork push or
container publish was performed.

