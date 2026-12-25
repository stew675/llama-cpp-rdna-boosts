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
| **HOP-4** | `eab7ba7ff..869eb9625` | 15 (+1 carry fixup) | `628b532e0` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-3 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `8023/8023` x3; MUL_MAT `3275/3275` x3; MUL_MAT_ID `1793/1793` x3; width probe `RS=0` P=256/508 maxdiff 0; `gate-gdn-epi` PASS (`GPU_MERGED=0,1,2`); `gate-meta-slot` PASS; `gate-tq` 18/18; `SSM_CONV` 77/77 + `SSM_CONV_STATE` 22/22 + `GDN_PROLOGUE` 12/12 x3; `check-shlib-symbols` 16/16; `check-gen-docs` PASS; gpu-faults clean; evidence recorded on `628b532e0` | **DONE** 2026-12-24 |
| **HOP-5** | `869eb9625..e251ff1fd` | 14 (+2 carry fixups) | `9fcf52809` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-4 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `8028/8028` x3; MUL_MAT `3275/3275` x3; MUL_MAT_ID `1793/1793` x3; width probe `RS=0` P=256/508 maxdiff 0; `test-backend-sched` PASS; `gate-lora-fusion` PASS; `test-chat`/`test-arg-parser`/`test-server-component` OK; `check-gen-docs` PASS; `check-shlib-symbols` 16/16; gpu-faults clean; cross-arch fingon/halo PASS; evidence recorded on `9fcf52809` | **DONE** 2026-12-24 |
| **HOP-6** | `e251ff1fd..4ad6576f7` | 15 | `bb419d95f` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-5 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `8041/8041` x3; MUL_MAT `3783/3783` x3; MUL_MAT_ID `1793/1793` x3; OUT_PROD `76/76` x3; DEPTH_MIX `44/44` x3; LOOP_CTRL `13/13` x3; PAD `39/39` x3; FILL `11/11` x3; width probe `RS=0` P=256/508 maxdiff 0; `gate-inkling-decode` PASS; `gate-lora-fusion` PASS; `gate-cublas-residency` functional PASS; `test-backend-sched` PASS; `test-chat`/`test-arg-parser`/`test-server-component` OK; `check-gen-docs` PASS; `check-shlib-symbols` 16/16; gpu-faults windowed clean; cross-arch fingon/halo PASS; evidence recorded on `bb419d95f` | **DONE** 2026-12-24 |
| **HOP-7** | `4ad6576f7..50f577f42` | 15 | `8477eea28` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-6 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `8041/8041` x3; MUL_MAT `3783/3783` x3; MUL_MAT_ID `1793/1793` x3; ARGSORT `105/105` 1+3 dev; CUMSUM `21/21` 1+3 dev; IM2COL `115/115` x3; width probe `RS=0` P=256/508 maxdiff 0; `check-gen-docs` PASS; `check-shlib-symbols` 16/16; gpu-faults clean; cross-arch fingon/halo PASS; evidence recorded on `8477eea28` | **DONE** 2026-12-24 |
| **HOP-8** | `50f577f42..8fc662071` | 15 (+1 carry fixup `aef23b1f6`) | `7b1187dce` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-7 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `8041/8041` x3; MUL_MAT `3785/3785` x3; MUL_MAT_ID `1793/1793` x3; width probe `RS=0` P=256/508 maxdiff 0; `gate-glu-inplace` PASS; `gate-embeddings` PASS (4/4); `gate-host-pool` 60/60 PASS (tsplit fixed); `test-alloc`/`test-backend-sched` PASS; `test-chat`/`test-arg-parser`/`test-server-component` OK; `check-gen-docs` PASS; `check-shlib-symbols` 16/16; gpu-faults clean; cross-arch fingon/halo PASS; evidence recorded on `7b1187dce` | **DONE** 2026-12-24 |
| **HOP-9** | `8fc662071..2227b5a97` | 14 (+1 carry fixup `7c67ccd36`) | `b2f9ff421` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-8 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `8041/8041` x3; MUL_MAT `3785/3785` x3; MUL_MAT_ID `1793/1793` x3; width probe `RS=0` P=256/508 maxdiff 0; `test-backend-sched`/`test-kv-cache` PASS; `test-chat`/`test-arg-parser`/`test-server-component` OK; `check-gen-docs` PASS; `check-shlib-symbols` 16/16; gpu-faults clean; cross-arch fingon/halo PASS; evidence recorded on `b2f9ff421` | **DONE** 2026-12-24 |
| **HOP-10** | `2227b5a97..9c6a37dab` | 10 | `f7b4958eb` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-9 | – (no re-cut; final re-cut pending approval) | KLD `0.000000 / 100.000 %`; FA `8042/8042` x3; MUL_MAT `3785/3785` x3; MUL_MAT_ID `1793/1793` x3; SOFT_MAX `241/241` x3; width probe `RS=0` P=256/508 maxdiff 0; `gate-embeddings` 4/4; `gate-host-pool` 60/60; `gate-host-read-transport` 30/30; `gate-kv-admit` PASS; `gate-park-idle-slots` PASS; `test-backend-sched`/`test-kv-cache`/`test-alloc`/`test-unicode` PASS; `test-chat`/`test-arg-parser`/`test-server-component` OK; `check-gen-docs` PASS; `check-shlib-symbols` 16/16; gpu-faults clean; cross-arch fingon/halo PASS; evidence recorded on `f7b4958eb` | **DONE** 2026-12-24 (final re-cut/release awaiting maintainer approval) |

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


---

## HOP-4 — the spine: dp4a MMQ unified MMA layout + BF16 GDN decode fusions (`eab7ba7ff..869eb9625`) — DONE 2026-12-24

**Landed:** 15 upstream commits; carry tip `c689498cabdab7ae14a917481abe3cf0aea6d18e`, tree
`628b532e0837062b5450e6eed708bd63f3c14e01`.  The 15 carried commits end at `cc49b508d`; carry fixup
`c689498ca` restores the `cc` argument in two `quantize.cu` calls that auto-merged upstream's 1-arg form.

**Conflicts and resolutions:**
- **`2cd6e67b0` — dp4a MMQ MMA data layout (6 conflicted files, 23 files total).**  Took upstream's unified
  MMA data layout / structure and re-homed the delivery additions:
  - `quantize-types.cuh`: kept delivery's moved `mmq_get_q8_1_ds_layout(type_x, cc)` and the `D2S6` enum/union
    member (delivery `quantize.cu` still carries the D2S6 branches), but the `Q2_K` case returns `D4` on every
    arch as upstream's unified layout requires (the old non-MMA `(2*MMQ_TILE_NE_K+1)` dp4a layout is gone;
    RDNA1/2/GCN use the new unified dp4a fallback with sram padding 1; RDNA3+/CDNA unchanged).
  - `quantize.cu`: kept delivery's chunked/glu/swiglu quantize kernels and D2S6 switch cases; kept the 2-arg
    helper calls (fixup `c689498ca` restored `cc` in the two auto-merged callers).
  - `vecdotq.cuh`: took upstream's `quantize-unpack.cuh` include (unpack helpers moved there) and the removal
    of the old dp4a MMQ functions and `VDR_*_MMQ` defines; kept every delivery MMVQ addition (q4_K/q5_K/q6_K
    VDR4/VDR2/dense + MoE VDR kernels, the `GGML_HIP_Q6K_DENSE_VDR1` switch, `apply_ksigns`/`mul_small` iq*
    optimizations, q1_0 `ggml_cuda_byte_perm`).  Delivery helpers `ggml_cuda_mul_small`,
    `ggml_cuda_byte_perm`, `apply_ksigns` re-homed to `quantize-unpack.cuh` (T-81 header move);
    `ggml_cuda_mmq_scale_sumi` dropped as dead weight (its only consumers were the removed dp4a MMQ impls).
  - `mmq-load-tiles.cuh`: upstream unified layout; dropped the two old non-MMA `#else` branches (and the
    delivery `apply_ksigns` lines inside them); upstream's new IQ2_XS/IQ2_S Q8_0 re-quantization supersedes
    the old algorithm (its two `apply_ksigns` lines in IQ2_S accounted); kept `apply_ksigns`/`byte_perm` in
    iq2_xxs/iq3_xxs/iq3_s/q1_0.
  - `mmq-vec-dot.cuh`: upstream unified functions; all delivery RDNA4/RDNA3_5 additions auto-merged into the
    unified AMD branches (acc_init/acc_f32, halo-box Q8_0 J=128 `split_j`, `#pragma unroll 1` pins,
    dmA/x_df/x_sc/x_s2 register caching) — verified in place.
  - `mmq.cuh`: kept the delivery float*-dst (no `type_dst`, prior-campaign delivery state) write_back
    architecture, `has_gate` fused gate+up arm, routed-compact MoE, MoE-KQ dispatch, L1 snapshots and the
    write_back function pointer; replaced the removed util-func table with upstream's sram-layout keyed
    `ggml_cuda_mmq_get_load_tiles`/`_get_vec_dot` plus delivery's `_get_write_back` selecting mma/dp4a on
    `use_mma()`.  All delivery quantize routes, MMQ band boundaries and `mul_mat_q` extras preserved.
  - `ggml-hip/CMakeLists.txt`: kept the RDNA3 escapes, dropped upstream-retired
    `GGML_HIP_MMQ_MFMA`/`GGML_HIP_NO_MMQ_MFMA` plumbing (`ggml/CMakeLists.txt`, `common-arch.cuh`, `common.cuh`
    auto-merged).  `mmq-config*.cuh` (incl. new `mmq-config-volta.cuh`) and `mmq-few.cu` auto-merged;
    `mmq-config.cuh` kept delivery's `mmq_args` extras (`expert_bounds`, `x_gate`, `glu_*`, `l1*`,
    `DECL_MMQ_CASE_GATE`, template params).
- **`127699c61` — BF16 GDN decode fusions (fusion.cu modify/delete + gated_delta_net.cu).**  Ported all
  `fusion.cu` hunks into `ggml-cuda-try-fuse.cu` and `git rm`'d `fusion.cu`: `ggml_cuda_is_cast` helper;
  `ssm_conv_hist` templated `ggml_cuda_ssm_conv_state<float>`; `ssm_conv_state` cast-window (`n_cast`/`j`),
  type checks, cast-in-subgraph and BF16/F32 launch switch; `gather_ssm_conv_state` cast node + state-root
  check; `gdn_prologue` BF16 q/k type checks and tensor `pro.q`/`pro.k`; dispatch on `GGML_OP_CONCAT` or a
  cast node.  `gated_delta_net.cu` unioned: templated `gdn_rms_norm_scale`, BF16-capable prologue
  static_assert, `prologue_supported` F32/BF16 switch behind delivery's chunked-prefill guard,
  `beta_presig`/`beta_sigmoid` + prologue beta/g read for every T, and delivery's deferred state gather kept
  alongside `q_rows`/`k_rows` contiguity asserts.  `gated_delta_net.cuh`, `norm.{cu,cuh}`, `ssm-conv.{cu,cuh}`,
  `ggml.c`, `tests/test-backend-ops/fusion.cpp` auto-merged (delivery additions preserved).
- **`841b0c287` — fit DFlash draft contexts (`common/fit.cpp`).**  Signature union: added upstream's
  `common_fit_loaded * loaded` before `log_level` while keeping delivery's 7 extra out-params after it; updated
  every internal call (ctx_other extra measurement, kv/host-expert outputs, draft geometry outputs).
  `common/common.cpp` (paired draft ctx_other + draft ubatch kept in `--moe-cache-fit`), `common/fit.h`,
  `docs/moe-cache.md` auto-merged.
- **`726e634cf` — meta compute-view rotation** auto-merged into `ggml-backend-meta.cpp`: the `used_buffers`
  loop now also collects node-source buffers, alongside delivery's view-slot rotation and partial-sync logic.
- **`892a853fd` — CUDA IM2COL non-contiguous src0** auto-merged (`ggml-cuda.cu` `supports_op`).
- Other commits (`a5074439f`, `2335c5adf`, OpenCL/Vulkan pairs, `e1061363c`) auto-merged.

**Guards and semantic checks:**
- `preserve.py --before eab7ba7ff 3674d1d5f --after 869eb9625 HEAD` — **PASS** LOST 0 (FA 7742, files 1218,
  options 23, defines 219, env 671; 24 pre-existing dead tile instances).
- T-3/T-74: delivery `+` lines accounted for every HOP-4 file.  Missing delivery lines are only the accounted
  re-homes/re-expressions: `vecdotq.cuh` (helpers moved to `quantize-unpack.cuh`, dead
  `ggml_cuda_mmq_scale_sumi`, removed old dp4a MMQ impls), `mmq.cuh` (util-func table rewritten to upstream's
  getters + delivery `_get_write_back`), `mmq-load-tiles.cuh` (2 `apply_ksigns` lines in the superseded IQ2_S
  algorithm), `quantize-types.cuh` (3 lines of the `Q2_K` D2S6 conditional re-expressed as D4),
  `gated_delta_net.cu` (1 beta line re-expressed pro-aware), `common/fit.cpp` (call sites updated for `loaded`).
  Pre-existing residues untouched: `mm-small-k.*` (ABSORBED HOP-1), `ggml-backend-meta.cpp`/`qwen4exp.cpp`/KV
  memory/`gemm.cpp` (earlier-hop re-expressions).
- build `~/bin/build-llama-rocm` (`all`) rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` PASS.

**Ladder (tree `628b532e0`):**
- coherence `1c5d32ac537d` == HOP-3 (4B Q8_0 3-GPU tensor, no `-lv`);
- `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %` (canonical 27B Q8_0);
- `FLASH_ATTN_EXT` **8023/8023** on ROCm0/1/2 (4/4 backends);
- `test-backend-ops -o MUL_MAT` **3275/3275** x3; `-o MUL_MAT_ID` **1793/1793** x3;
- `test-logits-width-probe RS=0` 4B Q8_0 **PASS** P=256 and P=508 boundary, worst maxdiff 0;
- `gate-gdn-epi.sh` (`GPU_MERGED=0,1,2`) **PASS** — f32/q4k/merged bit-identical at ub 2/4/8/512;
- `gate-meta-slot.sh` **PASS** (`plain == mtp_fused == chain` `50ef4385ff0b`, role arm diverges `a3165603391a`);
- `gate-tq.sh` **18/18** (NMSE exactly 0, three-arm text, census, neutrality);
- `SSM_CONV` **77/77** x3; `SSM_CONV_STATE` **22/22** x3 (incl. new BF16 fusion cases); `GDN_PROLOGUE` **12/12** x3
  (incl. BF16 cases);
- `check-gpu-faults.sh` clean; evidence recorded on tree `628b532e0` for coherence, gate-prefill-logits,
  flash-attn-ext, test-backend-ops-mul-mat, test-backend-ops-mul-mat-id, test-logits-width-probe, gate-gdn-epi,
  gate-meta-slot, gate-tq, test-backend-ops-ssm-conv, test-backend-ops-gdn-prologue, check-gpu-faults,
  check-shlib-symbols, check-gen-docs.
- **Cross-arch (carry bundled and built on both boxes, tree `628b532e0`):** `fingon` (gfx1100) build rc 0, 9B Q8_0
  1-GPU greedy `aa6691ba9089` == local gfx1201; `halo` (gfx1151) build rc 0, 4B Q8_0 1-GPU greedy `1c5d32ac537d`
  == local gfx1201; both clean at `c689498ca`; evidence recorded `cross-arch-fingon`, `cross-arch-halo`.


---

## HOP-5 — hint injection, HIP staged row batching, MMVQ src1 grouping (`869eb9625..e251ff1fd`) — DONE 2026-12-24

**Landed:** 14 upstream commits; carry tip `4583de793e9823c180bd9dbe1d8167ab7b4cbb3c`, tree
`9fcf5280906bfbff9f7f3093880cd04ceba703e4`.  Two carry fixups after the range: `4f6d051da` (keep the
`GGML_CUDA_GRAPH_OPT` `getenv` read visible to `preserve.py`'s env scanner while providing upstream's
`ggml_cuda_graph_opt_enabled()` helper) and `4583de793` (invalidate stale Q8_1 cache entries on an in-place
`src1` write, exposed by upstream's new `test_mul_mat_shared_src1`).

**Conflicts and resolutions:**
- **`471dec17a` (Vulkan FA Intel B70) — `flash_attn_cm1.comp`:** union — kept the delivery's `col_live` /
  `tile_has_dead` dead-column staging, upstream's `V_INTEL_LAYOUT` `load_v_raw`/`v_raw_to_mat`, `col_sgs`/
  `sg_split` and `direct_v` double-buffering; added `use_direct_v = direct_v && !USE_SPARSE && !tile_has_dead`
  and the delivery flags on the `else if` direct-load condition so dead/sparse columns still stage through kvsh.
- **`2bd161d32` (hint injection for tools) — `tools/server/server-common.h`, `server-context.cpp`:** union —
  appended `bool prompt_hints = true;` after the delivery's `tool_text_protected`/`tool_text_control`/
  `json_schema` fields and its designated initializer; `common/arg.cpp` gained `--prompt-hints`
  (`LLAMA_ARG_PROMPT_HINTS`), `common/chat.{cpp,h}` gained `prompt_hint()`/`apply_prompt_hint()`,
  `common/json.h` gained the reverse iterator; all delivery chat/CLI/server options and admission code preserved.
  `tools/server/README.md` updated by the upstream commit; `check-gen-docs.sh` PASS.  `test-chat`,
  `test-arg-parser` and `test-server-component` PASS.
- **`e251ff1fd` (CUDA MMVQ src1 grouping, NVIDIA-only) — `mmvq.cu`, `mmvq.cuh`, `ggml-cuda.cu`,
  `ggml-cuda-try-fuse.{cu,cuh}`, `fusion.cu/.cuh` (modify/delete):** delivery `mmvq.cu` architecture kept
  (float* F32 dst kernel, ksplit/row-concat/rows-per-block, Q8_1 cache); upstream group delta adapted onto it —
  `mmvq_group_args` + `mmvq_group()`; kernel template gains a trailing `typename... group_t` pack AFTER the
  delivery `rows_per_block` parameter (`nrows_dst` non-const, group block/`block0`/`row_offset`, channel/sample
  zeroing, item-split dot uses `row_offset[i]` for groups); `mmvq_flags_ncols_dst_1` helper added beside the
  delivery switch; NVIDIA-only group launchers + the `#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)`
  stubs added (group launch instantiates `<..., 0, mmvq_group_args>` and drops the dropped runtime `type_dst`;
  `mmvq_get_src1_q8_1` lives inside the group block, delivery's Q8_1 cache block in
  `ggml_cuda_mul_mat_vec_q` kept verbatim).  `mmvq.cuh` unions `MMVQ_MOE_MAX_BATCH_SIZE` with
  `MMVQ_MAX_GROUP_SIZE=8` / `MMVQ_MAX_GROUP_BATCH_SIZE=4` and the group declarations.  `ggml-cuda.cu` keeps the
  delivery graph_optimize (factored its alloc-deps block into `ggml_cuda_fusion_add_alloc_deps` so upstream's
  wrapper can re-run it), adds upstream's `ggml_cuda_graph_opt_enabled` + `graph_optimize_mmvq_groups` wrapper
  and points `.graph_optimize` at it; delivery interface hooks intact.  `fusion.cu`/`fusion.cuh` ported into
  `ggml-cuda-try-fuse.{cu,cuh}` (group candidate/groupable/fused-next/can-move-before/try-fuse arm +
  `ggml_cuda_fusion_reorder_mul_mat_vec_q`, placed last in `ggml_cuda_try_fuse` after delivery fusions) and
  `git rm`'d.  Upstream test additions in `tests/test-backend-ops/fusion.cpp` and `tests/test-backend-sched.cpp`
  auto-merged with every delivery test preserved.
- **`4583de793` carry fixup (delivery bug exposed by `test_mul_mat_shared_src1`):** the delivery Q8_1 cache
  reused stale rows after an in-place write to `src1` (`ggml_scale_inplace(x)` between two matmuls).  Added
  `q8_1_cache_invalidate_written(node, old_count)` in `common-context.cuh`, called after each executed non-fused
  node in `ggml_cuda_graph_compute` with the cache size snapshot before the node (drops only pre-existing
  entries whose root/alias is written, so fused producers' own fresh entries survive).  `test-backend-sched` now
  passes silently (all 214 cases); coherence unchanged.  This is a delivery-level fix to fold into the Q8_1-cache
  owning block at the final re-cut.
- Other HOP-5 commits (`477ff0439`, `2d190d496`, `0da96df54`, `c755a7284`, `12dc2ba79`, `7106edaff`,
  `1415ad311`, `25dc00738`, `feee865ca`, `1e7cca681`, `63cce872a`) auto-merged (incl. `7106edaff` HIP staged
  small-row upload with delivery staging paths preserved).

**Guards and semantic checks:**
- `preserve.py --before 869eb9625 c689498ca --after e251ff1fd HEAD` — **PASS** LOST 0 (FA 7742, files 1218,
  options 23, defines 219, env 672; 24 pre-existing dead tile instances).
- T-74 per-line: 19 shared files both sides touched; missing delivery lines are only the 7 accounted
  re-expressions (3 `ggml-cuda.cu` graph-opt lambda/uses -> helper, 3 `mmvq.cu` template/signature/dot line
  merged with the group pack/row_offset, 1 `flash_attn_cm1.comp` direct-v condition split); `fusion.cu/.cuh` had
  0 delivery lines.  Auto-merged test files retain every delivery line.
- build `~/bin/build-llama-rocm` (`all`) rc 0; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16.

**Ladder (tree `9fcf52809`):**
- coherence `1c5d32ac537d` == HOP-4 (4B Q8_0 3-GPU tensor, no `-lv`);
- `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %`;
- `FLASH_ATTN_EXT` **8028/8028** on ROCm0/1/2; `MUL_MAT` **3275/3275** x3; `MUL_MAT_ID` **1793/1793** x3;
- `test-logits-width-probe RS=0` 4B Q8_0 **PASS** P=256 and P=508, worst maxdiff 0;
- `test-backend-sched` **PASS** (3 devices, all cases; new `test_mul_mat_shared_src1` included);
- `gate-lora-fusion.sh` **PASS** (decode+prefill parity, adapter moves text, mechanism census);
- `test-chat` OK; `test-arg-parser` OK; `test-server-component` 83 tests / 587 assertions / 0 failures;
- `check-gpu-faults.sh` clean; evidence recorded on tree `9fcf52809` for coherence, gate-prefill-logits,
  test-logits-width-probe, flash-attn-ext, test-backend-ops-mul-mat, test-backend-ops-mul-mat-id,
  gate-lora-fusion, test-backend-sched, test-chat, test-arg-parser, test-server-component, check-gen-docs,
  check-shlib-symbols, check-gpu-faults, cross-arch-fingon, cross-arch-halo.
- **Cross-arch (carry bundled and built on both boxes, tree `9fcf52809`):** `fingon` (gfx1100) build rc 0, 9B Q8_0
  1-GPU greedy `aa6691ba9089` (matches HOP-4 reference); `halo` (gfx1151) build rc 0, 4B Q8_0 1-GPU greedy
  `1c5d32ac537d` == local gfx1201; both clean at `4583de793`; evidence recorded cross-arch-fingon/halo.

---

## HOP-6 — Vulkan FP8 KV FA, inkling OUT_PROD depth mix, UE4M3/F8_E4M3 HIP decode, cuBLAS guards (`e251ff1fd..4ad6576f7`) — DONE 2026-12-24

**Landed:** 15 upstream commits; carry tip `2205175074fcbfde49c24a15a3257aa94e8c68d9`, tree
`bb419d95fb8f672a520a834271192bc78c63a719`.  No carry fixups beyond the range.

**Conflicts and resolutions:**
- **`20ec61bb6` (Vulkan FP8 KV FA + native fp8) — `tests/test-backend-ops/common.h`:** union — kept the
  delivery's `ggml-ext.h` / `ggml-hc.h` / `ggml-qsa.h` includes and declaration, added upstream's
  `../backend-feature.h` (and the new file); `common.cpp` drops the old definition now inline in the header.
- **`107750a25` (Vulkan small-K mul_mat) — `tests/test-backend-ops/gemm.cpp`:** union — kept the delivery's
  routed-expert `MUL_MAT_ID` perf cases and appended upstream's hyper-connection stream-mix perf cases; all
  upstream eval cases (incl. the small-K sweep) merged around the delivery cases.
- **`cbe12fcef` (inkling OUT_PROD depth mix, D502) — `ggml/src/ggml-cuda/inkling2.cu` (modify/delete of the
  delivery-moved matcher block) + port into `ggml-cuda-try-fuse.cu`:** union.  The delivery keeps its Inkling 2
  decode fusions and kernels: `depth_mix_pre_f32` (bit-identical preloading kernel, default on RDNA3_0/3_5/4,
  `GGML_CUDA_DEPTH_MIX_PRE`) now writes upstream's `[n, Q, T]` contiguous destination layout (same arithmetic,
  index re-expressed), and the delivered `loop_ctrl` kernels keep the generalized `loop_ctrl_strides`
  `[n,T]`/`[1,n,T]` view support (superset of upstream's simplification).  Upstream's matcher changes are
  ported into `ggml-cuda-try-fuse.cu`: `ggml_cuda_match_depth_mix` matches the new
  `... TRANSPOSE -> OUT_PROD` form (`dst` [n,Q,T], mm1 src-scale checks); `ggml_cuda_try_fuse_loop_ctrl`
  gains upstream's `[n,1,T]`-view branch (gated by the delivery `GGML_CUDA_LOOP_CTRL_MSG_VIEW` knob, emitting
  the delivery `FUSE_TRACE LOOP_CTRL_MSG_VIEW` census; the old `CONT(VIEW)` legacy path stays alongside); the
  upstream matcher block was not resurrected into `inkling2.cu` (`<<<<<<<` was ours-empty, removed verbatim).
  `src/models/inkling2.cpp`, `models.h`, `inkling2-loop.cpp`, `llama-context.cpp`/`llama-cparams.h`/
  `llama-graph.h` (new `LLM_FUSED_OP_OUT_PROD` probe/field), `ggml-sycl`, Vulkan `out_prod` tests auto-merged.
  Model `mix()` emits `OUT_PROD` under the fused-op probe and the fallback `mul_mat(cont(transpose(states)),
  scores)` both produce the new `[n, Q, T]` shape; the delivery `depth_mix_pre_f32` arm is the default and the
  census fires (27 unique shapes) while all switch arms read one text `a66a65c1beb9`.
- **`5c9cd370b` (UE4M3/F8_E4M3 HIP decode):** `common-float.cuh` only; delivery BF16/type paths untouched;
  auto-merged; op matrix (`MUL_MAT` 3783/3783, `FLASH_ATTN_EXT` 8041/8041) and KLD `0.000000 / 100.000 %`
  green, cross-arch arms green.
- **`9fe57f753` (server id_slot range check):** auto-merged; removed the wrap in `get_slot_by_id`; delivery
  server admission/parking and the `slot == nullptr` -> `Invalid slot ID` error paths kept; `test-server-component`
  83/587/0, `test-arg-parser`, `test-chat` PASS.
- **`00756dea4` + `4ad6576f7` (cuBLAS misaligned batched / OUT_PROD guards):** auto-merged; delivery `mm.cu`
  fused/MMB dispatch and residency knobs untouched; `gate-cublas-residency` functional checks all PASS (default
  workspace 8 MiB / rocBLAS 8 MiB, saving 72 MiB, one text `f0c0aad09d78`, encode 0.84 %); its whole-boot
  kernel scan flagged pre-existing 2026-12-23 07:57 journal entries, windowed `check-gpu-faults --since` clean.
- **`0c43cd025`, `0267e56da`, `20ec61bb6`, `107750a25`, `cde32d6b5`, `e2bf721db`, `b580dc116`, `c3fb67248`,
  `147ebbd51`, `15dd768f9`:** auto-merged (llama-bench UTF-8, gguf-hash null check, Vulkan/OpenCL/OpenVINO);
  delivery lines preserved per T-74.

**Guards and semantic checks:**
- `preserve.py --before e251ff1fd 4583de793 --after 4ad6576f7 HEAD` — **PASS** LOST 0 (FA 7742, files 1218,
  options 23, defines 219, env 672; 24 pre-existing dead tile instances).
- T-74 per-line: delivery `+` lines preserved verbatim for every hop-touched file except the accounted
  re-expressions: `inkling2.cu` 1 line (old `[Q,n,T]` dst index -> `[n,Q,T]`), `try-fuse.cu` 12 lines (old
  depth-mix matcher lines and the pre-view loop_ctrl dispatch guard, re-expressed by upstream's new graph
  form); `flash_attn_cm1.comp` 1 line was the pre-existing HOP-5 re-expression; the other 37 `try-fuse.cu`
  pre-existing re-expressions are unchanged from HOP-5.
- build `~/bin/build-llama-rocm` (`all`) rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` PASS
  (arg.cpp not touched by this range).

**Ladder (tree `bb419d95f`):**
- coherence `1c5d32ac537d` == HOP-5 (4B Q8_0 3-GPU tensor, no `-lv`);
- `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %` (canonical 27B Q8_0);
- `FLASH_ATTN_EXT` **8041/8041** x3; `MUL_MAT` **3783/3783** x3; `MUL_MAT_ID` **1793/1793** x3;
  `OUT_PROD` **76/76** x3; `DEPTH_MIX` **44/44** x3; `LOOP_CTRL` **13/13** x3; `PAD` **39/39** x3; `FILL` **11/11** x3;
- `test-logits-width-probe RS=0` 4B Q8_0 **PASS** P=256 and P=508, worst maxdiff 0;
- `gate-inkling-decode.sh` **PASS** (text `a66a65c1beb9` across all switches; `DEPTH_MIX_PRE` 27,
  `LOOP_CTRL_MSG_VIEW` 3, `FILL_PAD` 1; control inert; DEPTH_MIX/LOOP_CTRL/PAD/FILL vs CPU green);
- `gate-lora-fusion.sh` **PASS** (decode `faad90258a16`/`fe967e92321a`, prefill `984e0da01c40`/`942ef687096b`);
- `gate-cublas-residency.sh` **functional PASS** (Qwen4-35B-A3B Q8_0 2 devices; workspace 8/8, saving 72 MiB,
  text `f0c0aad09d78`, encode 0.84 %; whole-boot journal scan hit pre-existing 2026-12-23 entries only);
- `test-backend-sched` **PASS** (3 devices); `test-chat` OK; `test-arg-parser` OK; `test-server-component`
  83 tests / 587 assertions / 0 failures; `check-gen-docs` PASS; `check-shlib-symbols` 16/16;
- `check-gpu-faults.sh --since '2026-12-24 00:00'` clean; evidence recorded on tree `bb419d95f` for coherence,
  gate-prefill-logits, flash-attn-ext, test-backend-ops-mul-mat, test-backend-ops-mul-mat-id,
  test-backend-ops-out-prod, test-backend-ops-depth-mix, test-backend-ops-loop-ctrl, test-backend-ops-pad,
  test-backend-ops-fill, test-logits-width-probe, gate-inkling-decode, gate-lora-fusion, gate-cublas-residency,
  test-backend-sched, test-chat, test-arg-parser, test-server-component, check-gen-docs, check-shlib-symbols,
  check-gpu-faults, cross-arch-fingon, cross-arch-halo.
- **Cross-arch (carry bundled and built on both boxes, tree `bb419d95f`):** `fingon` (gfx1100) build rc 0, 9B Q8_0
  1-GPU greedy `aa6691ba9089` (matches HOP-5 reference); `halo` (gfx1151) build rc 0, 4B Q8_0 1-GPU greedy
  `1c5d32ac537d` == local gfx1201; both clean at `220517507`; evidence recorded cross-arch-fingon/halo.

---

## HOP-7 — CUMSUM segmenting, global-memory argsort, Vulkan RDNA3 mat-vec workgroups, metal/OpenCL/UI fixes (`4ad6576f7..50f577f42`) — DONE 2026-12-24

**Landed:** 15 upstream commits; carry tip `92eebc417aacf4c46b6efbd7d75fd8de8a21aec4`, tree
`8477eea28403c8b67d3a3639d0684af2c15e9e0c`.  No conflicts and no carry fixups; every commit auto-merged.

**Key commits:**
- **`636561b7e` (CUDA CUMSUM segmented rows without CUB)** — `cumsum.cu` only; auto-merged; `CUMSUM` op
  matrix 21/21 on 1 and 3 devices.
- **`532f04bf6` (HIP/CUDA global-memory argsort for rows wider than shared memory)** — `argsort.cu` +
  `ggml-cuda.cu` `supports_op` argsort bound (now `ne[0] <= (1 << 30)` for the bitonic path instead of the
  shared-memory check); auto-merged, delivery dispatch/quantize/bands untouched; `ARGSORT` op matrix 105/105 on
  1 and 3 devices; coherence/KLD unchanged.
- **`50f577f42` (Vulkan larger mat-vec workgroups for 8/16-bit weights on RDNA3)** — Vulkan-only (out of scope
  for RDNA AMD validation, shared source consistent); auto-merged.
- **`0dc183905`, `4aec11771` (metal), `0b144e87c` (webgpu), `a8c760a84`/`d483d45c1` (convert),
  `fb681a34c`/`6876fbd06` (UI), `b73db588e` (imatrix guard), `d7d27617a` (jinja), `70138320c`/`9b63a3c5a`
  (compare-llama-bench scripts), `5fa6accd3` (test-backend-ops skill)** — auto-merged; the two removed UI
  components were upstream deletions (not delivery files); every delivery `+` line preserved.

**Guards and semantic checks:**
- `preserve.py --before 4ad6576f7 220517507 --after 50f577f42 HEAD` — **PASS** LOST 0 (FA 7742, files 1218,
  options 23, defines 219, env 672; 24 pre-existing dead tile instances).
- T-74: no new missing delivery `+` lines in any hop-touched file (only pre-existing residues in
  `ggml-cuda.cu`); T-3 per-file multiset matches for every hop-touched shared file except that pre-existing
  `ggml-cuda.cu` residue, unchanged from HOP-6.
- build `~/bin/build-llama-rocm` (`all`) rc 0; `check-gen-docs.sh` PASS (arg.cpp untouched);
  `check-shlib-symbols.sh` 16/16.

**Ladder (tree `8477eea28`):**
- coherence `1c5d32ac537d` == HOP-6 (4B Q8_0 3-GPU tensor, no `-lv`);
- `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %` (canonical 27B Q8_0);
- `FLASH_ATTN_EXT` **8041/8041** x3; `MUL_MAT` **3783/3783** x3; `MUL_MAT_ID` **1793/1793** x3;
  `ARGSORT` **105/105** on 1 and 3 devices; `CUMSUM` **21/21** on 1 and 3 devices; `IM2COL` **115/115** x3;
- `test-logits-width-probe RS=0` 4B Q8_0 **PASS** P=256 and P=508, worst maxdiff 0;
- `check-gpu-faults.sh --since '2026-12-24 18:20:00'` clean; evidence recorded on tree `8477eea28` for
  coherence, gate-prefill-logits, flash-attn-ext, test-backend-ops-mul-mat, test-backend-ops-mul-mat-id,
  test-backend-ops-argsort, test-backend-ops-cumsum, test-backend-ops-im2col, test-logits-width-probe,
  check-gen-docs, check-shlib-symbols, check-gpu-faults, cross-arch-fingon, cross-arch-halo.
- **Cross-arch (carry bundled and built on both boxes, tree `8477eea28`):** `fingon` (gfx1100) build rc 0, 9B Q8_0
  1-GPU greedy `aa6691ba9089` (matches HOP-6 reference); `halo` (gfx1151) build rc 0, 4B Q8_0 1-GPU greedy
  `1c5d32ac537d` == local gfx1201; both clean at `92eebc417`; evidence recorded cross-arch-fingon/halo.

---

## HOP-8 — GLU in place union, MoE shared-expert overlap, mtmd embeddings to `llama_batch_ext`, webgpu/Vulkan/OpenCL fixes (`50f577f42..8fc662071`) — DONE 2026-12-24

**Landed:** 15 upstream commits; carry tip `aef23b1f6084cfa5efbda9b1a47aa948577e10c4`, tree
`7b1187dcefdfa3b587a85b3c150cc483d723df13`; +1 carry fixup `aef23b1f6` (HOP-2 split-copy naming regression fixed).

**Conflicts and resolutions:**
- **`19941f014` — MoE shared-expert overlap in `graph_optimize`:** union on `ggml/src/ggml-cuda/ggml-cuda.cu` — kept
  the delivery's full `ggml_backend_cuda_graph_optimize` body (two-pass meta marks/allocs, MMB/HC marks, delivery
  fusion/reorder passes) and added upstream's `ggml_cuda_internal_async_reorder(cgraph);` at the top of the
  function, before the delivery's device-set/marking/allocs work; `internal-ops.{cu,cuh}` auto-merged.
- **`fea8bb72b` — compute GLU in place (`ggml/src/ggml-cuda/fusion.cu` modify/delete + `ggml-alloc.c` + `test-alloc.cpp`):**
  - ported the `ggml_cuda_fusion_add_alloc_deps` gate/up/GLU hunk into the delivery's function in `ggml-cuda.cu`
    (keep the gate/up input sources alive until the GLU; do not keep the gate/up outputs, so the GLU may reuse
    them in place) and `git rm`'d `fusion.cu` (never resurrected);
  - `ggml-alloc.c`: upstream's unconditional `case GGML_OP_GLU:` in the `return true` list collided with the
    delivery's `GGML_GLU_INPLACE`-gated `case GGML_OP_GLU:` (duplicate case label). Removed the unconditional one,
    keeping the delivery gated rule (T-209, delivery priority; saving and gate arms preserved);
  - `tests/test-alloc.cpp`: upstream's added `test_glu_inplace` duplicated the delivery's stronger four-arm test
    (gate taken, up never, two-reader decline, one-input decline). Kept the delivery test and dropped upstream's
    duplicate function/run line.
- **`cc69a1f76` — mtmd embeddings -> `llama_batch_ext`:** auto-merged `common/common.{cpp,h}`,
  `common/speculative.cpp` and `tools/server/server-context.cpp` (server_media/mbatch `embd_source`, `add_media`,
  `transfer`, `process_mtmd_chunk`/`add_mtmd_chunk` -> `mtmd_helper_decode_batch_chunk`); delivery
  `n_embd_out_impl`/graph-produced row width untouched, server admission/parking kept (D405/D504).
- **`868803eb5` cuBLAS vs MMQ sm_80 only:** auto-merged into `mmq.cu` before the common `turing_mma_available`
  check; `cc == GGML_CUDA_CC_AMPERE && n_experts == 0` only, delivery RDNA3/3_5/4 bands untouched.
- **`24dd489d8` NVFP4/UE4M3 MMVQ decode reuse:** `common-float.cuh` HIP GCN/CDNA branch only; zero decodes
  naturally, 0x7F remapped, same result.
- **`d5a02350c` Vulkan FA shared arrays:** `Qf`/`kvsh` unused arrays size 1 -> 2 and `ggml-vulkan.cpp` `Qf`
  sizing `1 -> 2` for `q_in_regs`; delivery FA shader instances preserved.
- **`962e7fd9a`/`3d8048713`/`24cb04996` webgpu, `1e448e405` ggml-et, `8e74468a1`/`122db2b14` jinja,
  `77fe485d3` docs, `bbc3aab97`/`8fc662071` opencl (`PAD_REFLECT_1D` + `other.cpp` case):** auto-merged, delivery
  tests/lines preserved.
- **Carry fixup `aef23b1f6` — HOP-2 regression discovered by `gate-host-pool` (`tsplit` 0 tables):** upstream
  `70e2e8551` (HOP-2) changed per-split host weight copies to `<backend>#<weight>#s<split>`; the delivery's
  `llama_meta_device_get_split_state` wrapper stripper only accepted the old `s<split>#<backend>#<weight>` shape
  or a trailing all-digit copy index, so split host-expert copies fell back to mirrored (axis 10) and Meta
  `moe_cache_register` declined every table (`tables=0`, host pool 0 tensors). `llama-model.cpp` now strips
  `<backend>#<name>#s<digits>` as well (old form kept); `gate-host-pool.sh` tsplit/tosink arms build the pool
  again (60/60 PASS). Fold into the owning llama-model/meta-split block at the final re-cut.

**Guards and semantic checks:**
- `preserve.py --before 50f577f42 92eebc417 --after 8fc662071 HEAD` — **PASS** LOST 0 (FA 7742, files 1218,
  options 23, defines 219, env 672; 24 pre-existing dead tile instances).
- T-74: only one delivery line removed across all hop-touched files — the intentional `add_alloc_deps(i, i + 2)`
  replacement in the GLU alloc-deps hunk; the duplicate GLU case/upstream duplicate test accounted above.
- build `~/bin/build-llama-rocm` (`all`) rc 0; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16.

**Ladder (tree `7b1187dce`, final tree after fixup):**
- coherence `1c5d32ac537d` == HOP-7 (4B Q8_0 3-GPU tensor, no `-lv`);
- `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %` (canonical 27B Q8_0);
- `FLASH_ATTN_EXT` **8041/8041** x3; `MUL_MAT` **3785/3785** x3 (2 new webgpu alignment cases);
  `MUL_MAT_ID` **1793/1793** x3;
- `test-logits-width-probe RS=0` 4B Q8_0 **PASS** P=256 and P=508, worst maxdiff 0;
- `gate-glu-inplace.sh` **PASS** (test-alloc 41 cases + `GGML_GLU_INPLACE=0` non-vacuity fails, compute buffer
  431.40 vs 581.00 MiB = 149.60 MiB / 25.7 % saving, dense/MoE ON==OFF text identical); `test-alloc` rc 0;
- `gate-embeddings.sh` **PASS** 4/4 arms (Qwen4-35B-A3B Q8_0 `n_embd=2048 n_embd_out=8192`, 12 rows x 2048,
  one-token 2048, mean 2048, 4B control 12 x 2560);
- `gate-host-pool.sh` **60/60 PASS** (all arms text `83d058e8af9c`, tsplit/tsplitnosink now build a real pool);
- `test-backend-sched` PASS (3 devices); `test-chat` OK; `test-arg-parser` OK; `test-server-component` 83/587/0;
- `check-gpu-faults.sh --since '2026-12-24 19:17:00'` clean; evidence recorded on tree `7b1187dce`.
- **Cross-arch (carry bundled and built on both boxes, tree `7b1187dce`):** `fingon` (gfx1100) build rc 0 (10m57s),
  9B Q8_0 1-GPU greedy `aa6691ba9089` == prior reference; `halo` (gfx1151) build rc 0 (11m23s), 4B Q8_0 1-GPU greedy
  `1c5d32ac537d` == local gfx1201; both clean at `aef23b1f6`; evidence recorded cross-arch-fingon/halo.

---

## HOP-9 — FA ncols2 instance trim union, HGGC backend, GLM-5.4 model family, Vulkan Xe2/webgpu/OpenCL/DFlash (`8fc662071..2227b5a97`) — DONE 2026-12-24

**Landed:** 14 upstream commits; carry tip `7e80773c7ac44a500f208c9c49c4beb4e4c19f4e`, tree
`b2f9ff421fc0b25acd005af45837ca23bf8ad456`; +1 carry fixup `7c67ccd36` (completes the `mm.cu` union).

**Conflicts and resolutions:**
- **`3829b077c` — CUDA trim unused ncols2 FA instantiations (T-210):** union.  `fattn.cu`: kept the delivery's
  GQA16-WMMA helpers and split-aware/RDNA4-GQA-stock ncols2 logic, added upstream's
  `ggml_cuda_flash_attn_ext_mma_f16_ncols2_max()` and combined it (`gqa16_h128_prefill ? 16 :
  ncols2_max(Q->ne[0])`), kept delivery's `divide_group`/`tensor_parallel` rule and adopted upstream's
  `ncols2 == 2 && head == 80` gap remap to 1; `switch_ncols2` already auto-merged with upstream's constexpr
  head restrictions plus delivery's case 16 GQA16 arm.  `fattn-mma-f16.cuh`: kept the delivery's
  `EXTERN_DECL_FATTN_MMA_F16_HEADS` macro (all 49 pairs, every shape — a superset of upstream's trimmed
  f16-f16 list).  `generate_cu_files.py`: upstream's new head-40/72/112/80/96 skips are gated to the
  upstream-owned `GGML_TYPE_F16/F16` pair so the delivery's 48 added pair TUs keep every declared instance
  (preserve.py FA instances 7742 unchanged); generator recomputes the tree byte-for-byte.  The 12 upstream
  f16-f16 TUs carry upstream's trimmed DECLs; `fattn-tile.cuh` auto-merged with delivery lines preserved.
- **`5f8595928` — HGGC backend (T-208):** only conflict was `ggml-cuda/mm.cu`, where upstream's two
  `&& !defined(GGML_USE_HGGC)` guards target the `scale_alpha` device-scalar path that the delivery's
  void-returning cuBLAS rewrite had already removed — kept the delivery's function (no delivery lines lost;
  `mm.cu` net diff vs delivery is zero); all other 16 HGGC files (CMake, backend-reg, common*.cuh, mmq-config,
  ssm-scan, sleep, vendors/hggc.h, ggml-hggc/CMakeLists.txt) auto-merged with delivery wiring/guards intact.
  Carry fixup `7c67ccd36` completes the `mm.cu` conflict-marker removal (delivery-side resolution).
- **`29bf7a1b2` — GLM-5.4 model family (T-208):** `src/llama-ext.h` kept delivery's
  `llama_model_has_kv_indexer()` and added upstream's `llama_model_n_layer_offload()`.  `common/fit.cpp`
  kept delivery's attendance-pool applicability block and unioned upstream's `hp_ngl_skip` formula with
  delivery's `llama_model_n_layer_weights()` (covers both delivery loop models and upstream `layer_reuse`).
  `src/llama-model.cpp`: kept delivery `dev_input`/layer placement and `resize(hparams.n_layer_all)`, added
  upstream's `n_layer_offload` function and `llama_model_n_layer_offload`/`n_gpu_layers` wiring; delivery
  `n_layer_weights()` now counts only non-`layer_reuse` slots so GLM_LOOP places physical weight layers
  (extra trailing KV slots reuse their source layer/device).  All model-table/graph/loader rows and the
  `glm-dsa.cpp`/`models.h`/`test-llama-archs` additions auto-merged.
- **`1d113fe07` DFlash target-feature gather, `f8d1d48fd`/`d5805a310` OpenCL, `fe3744d11`/`b01ad2853` UI,
  `0e0a8c2e4` Vulkan Intel Xe2 int8 coopmat, `3eb48dc7e` plamo2 n_rot, `7c3a2127f` webgpu in-place split
  GLU, `76bce6dbf` chat Muse parser, `2227b5a97` Vulkan FA AMD driver:** auto-merged; delivery lines preserved.

**Guards and semantic checks:**
- `preserve.py --before 8fc662071 aef23b1f6 --after 2227b5a97 HEAD` — **PASS** LOST 0 (FA 7742, files 1218,
  options 23, defines 219, env 672; 24 pre-existing dead tile instances).
- T-74: delivery-only lines removed are only the 3 accounted re-expressions (`common/fit.cpp` `hp_ngl` line
  unioned with upstream skip; `fattn.cu` `ncols2_max` unioned with upstream per-head cap; `llama-model.cpp`
  `n_layer_weights` loop bound replaced by the `layer_reuse`-excluding bound); `mm.cu` conflict markers gone from
  the tree.
- build `~/bin/build-llama-rocm` (`all`) rc 0; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16.

**Ladder (tree `b2f9ff421`):**
- coherence `1c5d32ac537d` == HOP-8 (4B Q8_0 3-GPU tensor, no `-lv`);
- `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %` (canonical 27B Q8_0);
- `FLASH_ATTN_EXT` **8041/8041** x3; `MUL_MAT` **3785/3785** x3; `MUL_MAT_ID` **1793/1793** x3;
- `test-logits-width-probe RS=0` 4B Q8_0 **PASS** P=256 and P=508, worst maxdiff 0;
- `test-backend-sched` PASS (3 devices); `test-kv-cache` PASS; `test-chat` OK; `test-arg-parser` OK;
  `test-server-component` 83/587/0; `test-llama-archs` reaches the known pre-existing `gemma4` abort only;
- `check-gpu-faults.sh --since '2026-12-24 20:30:00'` clean; evidence recorded on tree `b2f9ff421`.
- **Cross-arch (carry bundled and built on both boxes, tree `b2f9ff421`):** `fingon` (gfx1100) build rc 0
  (10m34s), 9B Q8_0 1-GPU greedy `aa6691ba9089` == prior reference; `halo` (gfx1151) build rc 0 (11m07s),
  4B Q8_0 1-GPU greedy `1c5d32ac537d` == local gfx1201; both clean at `7e80773c7`; evidence recorded
  cross-arch-fingon/halo.

---

## HOP-10 — soft_max sweep fusion, host-resident MoE mmap prefetch skip, server embeddings pool span API (`2227b5a97..9c6a37dab`) — DONE 2026-12-24

**Landed:** 10 upstream commits; carry tip `e28e73ca6f993679acecdb28617b81765d7a5f30`, tree
`f7b4958ebb9bc15328dc0fa6a525715943ec60ee`.  No carry fixups; every commit of the range is on
`rebase-261224/carry` with its `-x` trailer.

**Conflicts and resolutions:**
- **`6530e17ae` (Vulkan large-head scalar attention cap) — `tests/test-backend-ops/attention.cpp`:** union — kept
  the delivery's mixed-K/V FA test loop (q8_0 K with q4_0/q5_1 V, GQA 4/6, nb 1/3/8/32) and appended upstream's
  Adreno 830 partial-prefill case (`hsk=hsv=256, nh=2, nr23={4,1}, kv=9216, nb=55, F16/F16, {0,2,1,3}`).
- **`e4b54f391` (fuse soft_max sweeps) — CPU backend only** (`ggml/src/ggml-cpu/ggml-cpu.c`,
  `ggml/src/ggml-cpu/ops.cpp`, plus two T5 f16-mask perf cases in `attention.cpp`): auto-merged; no CUDA delivery
  FA/attention dispatch or instances touched.  `SOFT_MAX` op matrix 241/241 x3; canonical prefill KLD unchanged.
- **`38eff1303` (skip startup mmap prefetch when MoE experts are host-resident, T-211) — `src/llama-model.cpp`:**
  auto-merged.  Added the `has_host_exps` scan over `ml.ctx_map` (`ggml_backend_buft_is_host` + `exps.weight`
  name) and made `prefetch` false when a host-resident expert tensor is present; delivery host-resident MoE /
  `-lme` / `--host-experts` placement, loader residency and mmap path kept.  `gate-host-pool.sh` 60/60;
  `gate-host-read-transport.sh` 30 passed / 0 failed (mmap/buffered/dio/auto + mlock-hole, one text
  `bcff534f778e`).  `gate-uma-experts.sh` is the APU GTT-store arm and was not run locally on discrete gfx1201;
  follow-up on `halo` (gfx1151 APU) filed as `TODO` #499.
- **`aa23e8815` (server embeddings pool span API, T-207 / D405 / D406 / D504):** auto-merged across
  `src/llama-ext.h`, `src/llama-graph.h`, `tools/server/server-common.{cpp,h}`, `server-context.cpp`,
  `server-task.h` and `tools/server/README.md`.  Delivery `n_embd_out_impl` row-width contract kept
  (`send_embedding` still sizes rows from `llama_get_embeddings_n_embd()` with declared-width fallback, and the
  new pool_groups path uses that same width); delivery server admission/full-stop/parking untouched;
  `gate-embeddings.sh` PASS 4/4, `gate-kv-admit.sh` PASS, `gate-park-idle-slots.sh` PASS,
  `test-server-component` 83/587/0.  New `pool_groups`/`pool_unit` API validation gap filed as `TODO` #500.
- Other commits (`47bde17ba` webgpu cpy_tensor, `e859fd9f5` vocab/pre-tokenizer tests, `2dea8bdc5` Vulkan
  device-local, `2f0d9de96` mtmd pixtral, `8d72c26b8` mtmd phonon, `9c6a37dab` Haiku build) auto-merged; delivery
  lines preserved (`test-unicode` rc 0, `check-shlib-symbols` 16/16).

**Guards and semantic checks:**
- `preserve.py --before 2227b5a97 7e80773c7 --after 9c6a37dab HEAD` — **PASS** LOST 0 (FA 7742, files 1218,
  options 23, defines 219, env 672; 24 pre-existing dead tile instances).
- T-74: 16 shared files both sides touched; 0 new delivery `+` lines missing from the HOP-9 carry tree; all
  upstream added lines present.  No conflict markers in any carried file.
- build `~/bin/build-llama-rocm` (`all`) rc 0; `check-gen-docs.sh` PASS (arg.cpp untouched);
  `check-shlib-symbols.sh` 16/16; no carry fixups needed.

**Ladder (tree `f7b4958eb`):**
- coherence `1c5d32ac537d` == HOP-9 (4B Q8_0 3-GPU tensor, seed 42, no `-lv`);
- `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %` (canonical 27B Q8_0);
- `FLASH_ATTN_EXT` **8042/8042** x3; `MUL_MAT` **3785/3785** x3; `MUL_MAT_ID` **1793/1793** x3;
  `SOFT_MAX` **241/241** x3 (incl. upstream T5 f16-mask perf cases);
- `test-logits-width-probe RS=0` 4B Q8_0 **PASS** P=256 and P=508, worst maxdiff 0;
- `gate-embeddings.sh` **PASS 4/4** (`EMBD_MODEL` Qwen4-35B-A3B Q8_0, `DEVICES=0,1`: 12 x 2048, one-token 2048,
  mean 2048, control 4B 12 x 2560);
- `gate-host-pool.sh` **60/60 PASS** (all arms text `83d058e8af9c`, tsplit/tsplitnosink build a real pool);
- `gate-host-read-transport.sh` **30 passed, 0 failed** (all texts `bcff534f778e`);
- `gate-kv-admit.sh` **PASS**; `gate-park-idle-slots.sh` **PASS** (park == lazyoff, 8 park / 6 unpark moves traced);
- `test-backend-sched` rc 0 (3 devices); `test-kv-cache` rc 0; `test-arg-parser` OK; `test-chat` OK;
  `test-server-component` 83 tests / 587 assertions / 0 failures; `test-alloc` rc 0; `test-unicode` rc 0;
- `test-llama-archs` reaches only the known pre-existing `gemma4` abort (`llm_graph_input_gemma4_prune::set_input`
  `full->buffer` host-mask assert); confirmed `LLAMA_KQ_MASK_DERIVED=0` makes `-a gemma4` pass 10/10 — pre-existing
  re-entry of closed `TODO` #384 / `INVARIANTS.md` r485 item 4, distinct from any 3-GPU crash; newly filed `TODO` #498;
- `check-gpu-faults.sh --since '2026-12-24 21:30:00'` clean; evidence recorded on tree `f7b4958eb` for coherence,
  gate-prefill-logits, flash-attn-ext, test-backend-ops-mul-mat, test-backend-ops-mul-mat-id,
  test-backend-ops-soft-max, test-logits-width-probe, gate-embeddings, gate-host-pool, gate-host-read-transport,
  gate-kv-admit, gate-park-idle-slots, test-backend-sched, test-kv-cache, test-arg-parser, test-chat,
  test-server-component, test-alloc, test-unicode, check-gen-docs, check-shlib-symbols, check-gpu-faults,
  cross-arch-fingon, cross-arch-halo.
- **Cross-arch (carry bundled and built on both boxes, tree `f7b4958eb`):** `fingon` (gfx1100) build rc 0, 9B Q8_0
  1-GPU greedy `aa6691ba9089` == prior reference; `halo` (gfx1151 APU) build rc 0, 4B Q8_0 1-GPU greedy
  `1c5d32ac537d` == local gfx1201; both clean at `e28e73ca6`; evidence recorded cross-arch-fingon/halo.

**Next:** final re-cut and release are **pending explicit maintainer approval** (`AGENTS.md` rules 12/13/14).
Campaign follow-ups filed in `TODO.md`: #497 final re-cut/release r629, #498 gemma4 prune null-buffer abort,
#499 `gate-uma-experts.sh` on halo (gfx1151 APU), #500 `pool_groups` server unit test.

---

## FINAL RE-CUT + RELEASE — DONE 2026-12-24 (`v20-9c6a37dab-r629`)

Final re-cut on pristine `9c6a37dab` from carry tree `f7b4958ebb9bc15328dc0fa6a525715943ec60ee`; set tip
`6e4e396d6a3b353719392f0a483e7716def2efea`, tree `f7b4958eb` == carry; 21 default blocks (20 official
`0000`-`0019` + temporary `0300`), 0 optional; `release.json` written by `make-release.sh` (base `9c6a37dab`,
base_tree `adb5ffc094e0cb394ce5addc6984a266781c65a4`, tip `6e4e396d6`, tree `f7b4958eb`).  `validate-set.sh`
PASS (strict 21/21, syntax 74 within ratchet 76, closure 9 within ratchet 32, rung 0 unexplained, credit 0 debt,
hub churn code-only, numeric policy OK); `check-gen-docs.sh`, `check-offline-tests.sh` (4 exempt),
`check-credit.sh`, `check-rung-file-sets.py`, `check-shlib-symbols.sh` 16/16 and `preserve.py` (LOST 0, FA 7742)
PASS.  All HOP-10/op/cross-arch gates recorded on tree `f7b4958eb`; tag `v20-9c6a37dab-r629` cut on `main` and
pushed; personal fork `rdna-boosts` refreshed; issue #633 answered and closed; campaign moved to
`archive/work/upstream-rebase-261224/`; `TODO` #497 closed.  Open: #498, #499, #500; container verify after the
radiance worker reports.
