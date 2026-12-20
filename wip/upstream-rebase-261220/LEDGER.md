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
| **HOP-4** | `be2804a4b..f6caa9ecb` | 15 | — | — | — | — | – | — | **PENDING** |
| **HOP-5** | `f6caa9ecb..611fd6b58` | 15 | — | — | — | — | – | — | **PENDING** |
| **HOP-6** | `611fd6b58..3fc1b0741` | 8 | — | — | — | — | – | — | **PENDING** |
| **HOP-7** | `3fc1b0741..e3f4539a8` | 7 | — | — | — | — | **REQUIRED** | — | **PENDING** |
| **HOP-8** | `e3f4539a8..58a8fd55d` | 15 | — | — | — | — | check | — | **PENDING** |
| **HOP-9** | `58a8fd55d..b1c080690` | 15 | — | — | — | — | – | — | **PENDING** |
| **HOP-10** | `b1c080690..67c5ad3dd` | 15 | — | — | — | — | – | — | **PENDING** |
| **HOP-11** | `67c5ad3dd..1e74fb875` | 15 | — | — | — | — | – | — | **PENDING** |
| **HOP-12** | `1e74fb875..18e1bd7e5` | 15 | — | — | — | — | **REQUIRED (final)** | — | **PENDING** |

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

## HOP-4 … HOP-12 — carry notes

*(Appended per session. Record: range, carried commits/skips, per-file conflicts and resolution class, guard
verdict, build result, coherence hash, gates and evidence records, re-cut set/carry tree and checksum checks,
and any decision or owed measurement.)*
