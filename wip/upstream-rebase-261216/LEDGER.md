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
| **HOP-3** | `8b8662c37..f98f290aa` | 30 | – | – | – | – | – | – | **NEXT** |
| **HOP-4** | `f98f290aa..482857768` | 30 | – | – | – | – | – | – | |
| **HOP-5** | `482857768..757b728aa` | 35 | – | – | – | – | – | – | |
| **HOP-6** | `757b728aa..e578dffa8` | 35 | – | – | – | – | – | – | |
| **HOP-7** | `e578dffa8..e68935ee8` | 35 | – | – | – | – | – | – | |
| **HOP-8** | `e68935ee8..f6b187654` | 30 | – | – | – | – | – | – | |
| **HOP-9** | `f6b187654..f5b4584c7` | 25 | – | – | – | – | – | – | |
| **HOP-10** | `f5b4584c7..c873d177e` | 35 | – | – | – | – | REQUIRED | – | |
| **HOP-11** | `c873d177e..191ce2bbe` | 30 | – | – | – | – | – | – | |
| **HOP-12** | `191ce2bbe..c4b6890f8` | 18 | – | – | – | – | REQUIRED | – | |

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
- `wip/upstream-rebase-261216/tools/preserve.py --before 8e821c729 5c0a68813 --after 8e821c729 5c0a68813`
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
