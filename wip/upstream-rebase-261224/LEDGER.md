# LEDGER — one row per hop

The record of the climb.  A hop is closed only when its row is complete (`PROCEDURE.md` §8).

**Policy: the gate ladder runs at the end of EVERY hop.**  Every PASS is recorded against the TREE
(`scripts/gate-evidence.sh record --tree <tree>`), so a later release re-runs only what the tree owes.

**Columns.** `guard` = `preserve.py`'s verdict (`PASS` / `LOST:n`).  `coherence` = same-seed greedy text hash
versus the previous hop's tree, or `MOVED` + the gate that sanctioned it.  `re-cut` = `–` (no structural stop) /
`set==carry` / a defect reference.  `gates` = the gates this hop ran.

| hop | carry range | commits | carry tree | guard | build | coherence | re-cut | gates | status |
|---|---|---|---|---|---|---|---|---|---|
| **HOP-0** | baseline `a2671bea9` (r628) | – | `523331c40` | PASS | ok (`all`) | `1c5d32ac537d` (4B Q8_0 3-GPU) | – | prefill KLD `0.000000 / 100.000 %`; FA 8023/8023 per ROCm device; preserve PASS | **DONE** 2026-12-24 |
| **HOP-1** | `6a72ead81..f9e6c2572` | 15 (1 skipped/absorbed) | `d6c4aab6d` | PASS (4 absorbed) | ok (`all`) | `1c5d32ac537d` == HOP-0 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `8023/8023` ROCm0+ROCm1; `test-arg-parser` OK; `test-llama-archs` pre-existing gemma4 abort; gpu-faults clean; evidence recorded on `d6c4aab6d` | **DONE** 2026-12-24 |
| **HOP-2** | `f9e6c2572..8fc9d4a59` | 15 (+2 carry fixups) | `158e16407` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-1 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `8023/8023` x3 devices; `gate-kv-residency` PASS; `check-gen-docs` PASS; gpu-faults clean; evidence recorded on `158e16407` | **DONE** 2026-12-24 |
| **HOP-3** | `8fc9d4a59..eab7ba7ff` | 15 | `8dfe9676d` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-2 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `8023/8023` x3; `gate-gdn-epi` PASS; `gate-fused-probe-splits` PASS; `SSM_CONV` 77/77 x3; gpu-faults clean; evidence recorded on `8dfe9676d` | **DONE** 2026-12-24 |
| **HOP-4** | `eab7ba7ff..869eb9625` | 15 | – | – | – | – | – | – | **PENDING** |
| **HOP-5** | `869eb9625..e251ff1fd` | 14 | – | – | – | – | – | – | **PENDING** |
| **HOP-6** | `e251ff1fd..4ad6576f7` | 15 | – | – | – | – | – | – | **PENDING** |
| **HOP-7** | `4ad6576f7..50f577f42` | 15 | – | – | – | – | – | – | **PENDING** |
| **HOP-8** | `50f577f42..8fc662071` | 15 | – | – | – | – | – | – | **PENDING** |
| **HOP-9** | `8fc662071..2227b5a97` | 14 | – | – | – | – | – | – | **PENDING** |
| **HOP-10** | `2227b5a97..9c6a37dab` | 10 | – | – | – | – | – | – | **PENDING** (final re-cut) |

---

## HOP-0 — baseline (r628, `a2671bea9`)

| item | value |
|---|---|
| delivery release | `v20-6a72ead81-r628` |
| delivery base / tip / tree | `6a72ead81` / `a2671bea9` / `523331c40f47e59252ccacf4182fab4dba511169` |
| blocks | 21 default = 20 official (`0000`–`0019`) + temporary `0300`; optional none |
| new upstream snapshot | `9c6a37dab` (`origin/master`, 2026-12-24, `9c6a37dab2ee86d34a054ec69a984fc26c108d56`) |
| delta to carry | 143 commits, 534 files, +48 358 / −8 248 |
| shared files / wholesale conflicts | 107 / 36 (34 content + 2 modify/delete `fusion.cu`/`fusion.cuh`) |
| delivery repo branch | `rebase-261224` (keep `main` stable; merge at promotion) |
| `~/llama.cpp` at open | branch `rdna-boosts`, tip `a2671bea9`, working tree clean |

**Setup done at open (2026-12-24):**
- fetched `origin/master` (`6a72ead81..9c6a37dab`, 143 commits), fast-forwarded local `master` to `9c6a37dab`;
- created `rebase-261224/up` = `9c6a37dab` (pristine snapshot) and `rebase-261224/carry` = `a2671bea9`
  (the r628 delivery tree, clean); `rdna-boosts` untouched at `a2671bea9`;
- generated `CONFLICT-MAP.tsv` (107 shared files), `HOP-PLAN.tsv` (143 commits, 10 hops),
  `work/wholesale-merge-conflicts.txt` (36 conflicts) with `tools/scope.py`;
- copied and adapted `tools/{hop.sh,preserve.py,scope.py}` from `archive/work/upstream-rebase-261220/tools/`;
- wrote `README.md`, `PROCEDURE.md`, `HOP-PLAN.md`, `TRAPS.md`, `DECISIONS.md`, `LEDGER.md`, `HANDOFF.md`.

**Baseline verification (2026-12-24, gfx1201 / ROCm 10.2):** pending in this session.

---

## HOP-0 — baseline complete (2026-12-24)

- `~/bin/build-llama-rocm` (`all` profile) on `a2671bea9` — **ok** (rc 0).
- coherence: Qwen3.5-4B Q8_0, `HIP_VISIBLE_DEVICES=0,1,2 -sm tensor`, seed 42, temp 0, no `-lv`,
  `100 chars sha=1c5d32ac537d`.
- `tools/preserve.py --before 6a72ead81 a2671bea9 --after 6a72ead81 a2671bea9` — **PASS** (7742 FA instances,
  1220 added files, 23 CLI options, 221 `#define`s, 671 env vars; 24 pre-existing unreachable tile instances noted).
- `gate-prefill-logits.sh` against existing canonical 27B Q8_0 base — **PASS** `0.000000 / 100.000 %`.
- `test-backend-ops -o FLASH_ATTN_EXT` — 8023/8023 passed per ROCm device tested (ROCm0, ROCm1 before the 600 s
  timeout; no failures); GPU journal clean.

---

## HOP-1 — warm-up and the first CUDA/meta/MoE-cache touches (`6a72ead81..f9e6c2572`) — DONE 2026-12-24

**Landed:** 15 commits in range; 14 carried with `-x` trailers, 1 skipped as **already present in the delivery**
(`223a76a1f`, CUDA small-K: delivery r628 already carries `mm-small-k.{cu,cuh}`, `MM_SMALL_K_MAX_K/M`, the gated
dispatch and the upstream test cases — byte-identical to upstream at `f9e6c2572`, verified no diff).
Carry tip `54b29be98`, tree `d6c4aab6d0e4ef5a0ffec9169454e53a2ac15d03`.

**Conflicts and resolutions (2 commits):**
- **`223a76a1f` — `ggml-cuda/mm.cu`, `tests/test-backend-ops/gemm.cpp`** (content; skip/absorb): delivery already
  carries the whole upstream change; kept delivery's include set (no duplicate `mm-small-k.cuh`), kept delivery's
  gated `GGML_CUDA_TINY_K_MM == 1` dispatch (upstream's early unconditional block was a duplicate) and kept the
  delivery's test block (already includes upstream's cases + issue #605 extra cases). The resulting pick was
  empty, so recorded `skipped=<sha>` in `hop-range` and let `hop.sh --continue` finish the range.
- **`ca717f305` — `ggml-backend-meta.cpp`** (content; union): (1) unioned upstream's `.extra` scratch-tensor link
  remap with delivery's `std::move(simple_tensors)`; (2) kept delivery's richer
  `ggml_backend_meta_graph_optimize` (sets `opt_has_eval_callback`, forwards `allocs_only` to every child backend
  and registers MoE weighted-reduction alloc deps) instead of upstream's simpler shared-function forwarder —
  delivery function is a strict superset, verified it calls each child `iface.graph_optimize`; (3) kept the
  delivery backend iface (event record/wait + stage/moe_cache hooks + delivery graph_optimize); upstream's
  `GGML_OP_NONE` early split-state handling and delayed-AllReduce dependent-node tracking auto-merged and are
  present.

**Guards and semantic checks:**
- `preserve.py --before 6a72ead81 a2671bea9 --after f9e6c2572 HEAD` — **PASS**, LOST 0; 4 names reported
  **ABSORBED by upstream** (`mm-small-k.cu`, `mm-small-k.cuh`, `MM_SMALL_K_MAX_K`, `MM_SMALL_K_MAX_M`, all part of
  upstream at `f9e6c2572` and byte-identical), 24 pre-existing unreachable tile instances (not a loss).
  `preserve.py` gained an ABSORBED classification for upstream-owned names (does not weaken LOST).
- T-74 per-line check: all 11 shared files keep every delivery `+` line verbatim (missing 0); upstream `+` lines
  present in all shared files except the deliberately superseded simple `ggml_backend_meta_graph_optimize` (8
  lines, covered by delivery's superset).
- build `~/bin/build-llama-rocm` (`all`) rc 0; `test-arg-parser` OK.

**Ladder (tree `d6c4aab6d`):**
- coherence `1c5d32ac537d` == HOP-0 (4B Q8_0 3-GPU tensor, no `-lv`);
- `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %` (canonical 27B Q8_0 base);
- `test-backend-ops -o FLASH_ATTN_EXT` **8023/8023** per ROCm device (ROCm0 + ROCm1 completed before the 600 s
  timeout; no failures observed); `test-arg-parser` OK;
- `test-llama-archs` aborts at `gemma4` (`gemma4.cpp:654 GGML_ASSERT(full->buffer &&
  ggml_backend_buffer_is_host(full->buffer))`) — **pre-existing known issue** (INVARIANTS r486 item 4, reproduced on
  r628 per prior handoff), all earlier arches (llama/llama4/deci/falcon/baichuan/grok/gpt2/gptneox/minicpm3/...)
  OK;
- `check-gpu-faults.sh --since '30 minutes ago'` clean;
- evidence recorded on tree `d6c4aab6d` for `coherence`, `gate-prefill-logits`, `flash-attn-ext`.

---

## HOP-2 — `--kv-offload-dir` union + the rest of the 2026-12-21 batch (`f9e6c2572..8fc9d4a59`) — DONE 2026-12-24

**Landed:** 15 upstream commits. Two carry fixup commits after the range: `51b884084` (hybrid constructor/documentation
signature repairs + drop the inapplicable `qwen4exp.cpp` hunk) and `d278188bb` (regenerated
`tools/{cli,completion,server}/README.md` for the new `--kv-offload-dir` option, folded at the final re-cut into
the block that last touches `common/arg.cpp`). Carry tip `d278188bb`, tree
`158e1640707f89da163e5b0374b37cbadac677a3`.

**Conflicts and resolutions (2 commits):**
- **`20dfac565` (`--kv-offload-dir`, 10 conflicted files):**
  - `common/arg.cpp`: union — kept delivery's `--kv-window`, `--kv-region-pool`, `-tlp` options and appended
    upstream's `--kv-offload-dir` option with env `LLAMA_ARG_KV_OFFLOAD_DIR`.
  - `src/llama-kv-cache.h` / `.cpp`: union — kept delivery's constructor parameters (`v_enabled`,
    `kv_pool_capable`, `kv_pool_cells`, `swa_ring`) and appended upstream's `mmap_dir`/`filter_mmap`; kept
    delivery's `kv_window_setup()` call and upstream's mapped-file `ctx_file`/`file_dir` setup right after it; kept
    both includes (`<functional>/<map>` + `<memory>/<set>`); updated `llama-kv-cache-dsa.cpp` base-call to pass
    the delivery defaults before upstream's mmap args.
  - `src/llama-memory.h`: union — kept delivery's `kv_pool_bytes`/`graph_extra_entries` virtuals and added
    upstream's `n_layers_in_file()`.
  - `src/llama-memory-hybrid.{h,cpp}` / `src/llama-memory-hybrid-idx.{h,cpp}`: union — kept delivery
    `kv_pool`/`kv_pool_cells` params and appended upstream `attn_mmap_dir`/`filter_attn_mmap`; base
    `llama_kv_cache` initializer passes `v_enabled=true`, `swa_ring=false` plus both sets; kept both method sets
    (`kv_pool_bytes`/`graph_extra_entries` + `n_layers_in_file`).
  - `src/llama-model.cpp`: union — passes `params.kv_pool`/`kv_pool_cells` and upstream's
    `attn_mmap_dir`/`filter_attn_mmap` (upstream's `filter_attn_mmap` for `qwen4exp` retained).
  - `src/llama-graph.cpp`: union — upstream moved `get_k`/`get_v` before the `top_k` block; dropped the now
    redundant duplicate retrieval from delivery's old conflict region and kept the delivery's overlapped-KV
    stage declaration block (`kv_stage_active()` / `llama_kv_stage_declare_hook()`) after `cpy_k`/`cpy_v`.
  - `src/models/qwen4exp.cpp` (auto-merged incorrectly at first): upstream's 6-line `sel_rows`/`sel` pre-expand
    block was inserted into the delivery's different `build_attn_qsa` (which has its own `top_k` mask path and
    no `sel_rows`); removed the inapplicable block in `51b884084`. Delivery qwen4exp graph kept per D403; the
    upstream `--kv-offload-dir` capability remains for upstream DSA models and its `filter_mmap` wiring; no
    delivery feature was dropped.
- **`12e4ac331` (`common/chat.h`):** union — kept `<stdexcept>` and added `<memory>` (rest of the chat-dialect
  refactor auto-merged with delivery chat additions preserved).
- **`51b884084`:** fixed the hybrid constructor signature union (removing stray `)` from the delivery param list)
  and dropped the inapplicable qwen4exp hunk; `d278188bb` regenerated generated docs.

**Guards and semantic checks:**
- `preserve.py --before f9e6c2572 54b29be98 --after 8fc9d4a59 HEAD` — **PASS** LOST 0 (FA 7742, files 1218,
  CLI options 23, `#define`s 219, env 671; 24 pre-existing unreachable tile instances).
- T-74 check over the 32 shared files: all delivery `+` lines present (only signature punctuation re-expressed);
  upstream `+` lines present except the deliberately inapplicable qwen4exp `sel_rows` block and re-expressed
  constructor parameter layouts. Read the auto-merged interaction in `llama-context.cpp` (`kv_offload_dir`
  support check uses `memory->n_layers_in_file()`), `llama-graph.cpp`/`.h`, `llama-model.cpp`, `llama-moe-cache.cpp`,
  `nemochonk.cpp`, `dflash2.cpp`, `server-context.cpp`, `common/common.*`, `speculative.cpp` — delivery paths kept.
- build `~/bin/build-llama-rocm` (`all`) rc 0; `check-gen-docs.sh` PASS after regeneration.

**Ladder (tree `158e16407`):**
- coherence `1c5d32ac537d` == HOP-1 (4B Q8_0 3-GPU tensor, no `-lv`);
- `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %`;
- `test-backend-ops -o FLASH_ATTN_EXT` **8023/8023** on ROCm0, ROCm1 and ROCm2;
- `scripts/gate-kv-residency.sh` **PASS** (window wref/wres/wspill, stage HSA/kill-switch, pool pref/pres/pres/pdecl,
  pstale, multi-device pool — all placements non-vacuous, texts identical/reported as the gate defines, GPU
  journal clean);
- `check-gpu-faults.sh --since '30 minutes ago'` clean; evidence recorded on tree `158e16407` for coherence,
  gate-prefill-logits, flash-attn-ext, gate-kv-residency, check-gen-docs.

---

## HOP-3 — ssm_conv_state token tiling, fused-op-probe ACCEL, Vulkan/OpenCL (`8fc9d4a59..eab7ba7ff`) — DONE 2026-12-24

**Landed:** 15 upstream commits. Carry tip `3674d1d5f2a1a60215ac5c34647828756aa650b2`, tree
`8dfe9676d78476a09927d5237e8e4485d25d8779`.

**Conflicts and resolutions (1 commit):**
- **`cbaade73f` — `ggml/src/ggml-cuda/fusion.cu` (modify/delete, delivery deleted it):** ported the two
  predicate edits into `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu` — `ggml_cuda_try_fuse_ssm_conv_hist` drops
  `n_t > 32` and adds `(n_t > 64 && n_dst > n_t)`, `ggml_cuda_try_fuse_ssm_conv_state` drops `n_t > 32`; also
  relaxed the delivery-added gather shape gate in `ggml_cuda_gather_ssm_conv_state` (same `n_t > 32` bound)
  so graph_optimize matches the widened matcher while keeping the `ggml_cuda_gdn_conv_claimed_at_cat` guard.
  Then `git rm ggml/src/ggml-cuda/fusion.cu`.  `ssm-conv.cu` (64-token tiles, `conv_state_seg=64`) and the new
  `test_ssm_conv_state` cases (Ts 130/512, `-o SSM_CONV` 77/77) auto-merged.

**Guards and semantic checks:**
- `preserve.py --before 8fc9d4a59 d278188bb --after eab7ba7ff HEAD` — **PASS** LOST 0 (FA 7742, files 1218,
  options 23, defines 219, env 671; 24 pre-existing dead tile instances).
- T-74 over the 7 existing shared files: 0 delivery lines missing, 0 upstream lines missing; `fusion.cu` is
  deleted in delivery and its two hunks were ported (verified in try-fuse) plus the third delivery gate relaxed.
  `src/llama-context.cpp` auto-merged upstream's `is_cpu_accel` probe acceptance (`f59b660b5`) alongside the
  delivery layer-weights probe (`model.dev_layer(model.layer_weights(node.il))`) — both present.
- build `~/bin/build-llama-rocm` (`all`) rc 0.

**Ladder (tree `8dfe9676d`):**
- coherence `1c5d32ac537d` == HOP-2; `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %`;
  `FLASH_ATTN_EXT` **8023/8023** on ROCm0/1/2;
- `gate-gdn-epi.sh` (with `GPU_MERGED=0,1,2`) **PASS** — f32/q4k/merged decode+verify mechanism lines, all arms
  bit-identical to fused-off at ub 2/4/8/512;
- `gate-fused-probe-splits.sh` **PASS** — fixture audit + real-model NGPU=3 Flash-Next arms (default/plain/
  dense-always/sparse/rows-off, splits=4, text hashes as recorded by the gate);
- `test-backend-ops -o SSM_CONV` **77/77** on ROCm0/1/2 (new `Ts=130/512` tiling cases);
- `check-gpu-faults.sh` clean; evidence recorded on tree `8dfe9676d` for coherence, gate-prefill-logits,
  flash-attn-ext, gate-gdn-epi, gate-fused-probe-splits, test-backend-ops-ssm-conv.
