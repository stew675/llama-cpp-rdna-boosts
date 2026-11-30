# COLD-START — patch-restructure, resume point (2026-11-29, end of session 1)

**Read this file, then `TASKS.md` T4 and `LAYER-MAP.md` §5.1. Nothing else is required to start work.**
Everything else is detail: `README.md` (charter + foundations model), `FOUNDATIONS.md` (layers + **rule R3**),
`SEAMS.md` (seam contract + the anchor list), `LAYER-MAP.md` (the measured map, decisions D-A/B/C, the debt
split), `INVENTORY.md` (the contention evidence), `ACCEPTANCE.md` (the oracle), `T1-REFERENCE.md` (how the
oracle was measured), `TASKS.md` (the ordered plan, T1-T8).

---

## 1. Where the campaign stands

| task | state |
|---|---|
| **T1** pristine r382 reference | ✅ **accepted.** Tree `~/llama-r382-ref` (tip `a3ca9de0a`, tree `c1d8dbbb…`, both == `release.json`), binaries `~/llama-r382-ref/build-rocm/bin-r382-ref` (+ sha256 manifest in `~/.cache/rdna-boosts/t1/`), oracle in `ACCEPTANCE.md` §1/§1a |
| **T2** layer map + numbering | ✅ **accepted.** 574 files / 1 590 symbols, 0 unassigned; numbering approved |
| **T3** seam scaffolding | ✅ **ACCEPTED 2026-11-29** if you have not confirmed it. One header (`struct ggml_cuda_moe_cache_ops` + install point), the 58-anchor checked list, bit-identical to the reference |
| **T4** family moves + debt payment | ✅ **ACCEPTED 2026-11-29** (maintainer: "I'm trusting you when you say everything is green"): expert-cache step, GDN step, 9/9 hosted pairs, the stale gate anchor re-baselined, the tree-truthful index (`measure.py --relocate`) reading **66 = 57 seams + 0 inversions + 1 hosted + 7 late-bound + 1 helper**, and the measurement that the family *moves* proper are no-ops.  Dev tree `d04cd31ba` |
| **T5** runtime features + model/loader seams | 🟡 **OPEN — path (a), DECIDED 2026-11-29: move the large F5/F6 bodies feature-by-feature** ("more work now, less work in future").  Scope: `T5-INVENTORY.md` (9 356 lines / 7 files).  Start: **0014 streamed KV** (most self-contained + gated).  `common/arg.cpp` needs nothing (already the sanctioned form) |
| **T6** block-closure checker | ⬜ next after T5 (the re-cut's acceptance test) |
| T7–T8 | not started |

Delivery-repo commits: `fc43c6dd` (T1+T2), `e1f31f74` (T3), `6e31afc5` (T4 scope), `32b5c97c` (R3 + the
table's design). **`patches/`, `release.json`, `optional/`, `beta/` are untouched and do not change until T7.**
`~/llama.cpp` (parked ladder) and `~/llama-scratch` (unrelated WIP) must never be opened.

**The development tree is `~/llama-restructure`** — one long-lived path for the whole campaign (ccache keys on
absolute paths). Branch `restructure`, HEAD `d04cd31ba` (the hosted-pair close-out, on top of the GDN step
`9038bc4ac`, the expert-cache step `33989ec9c` and the T3 commit `7b1062a7d`), applied from `919794500` with `apply-all.sh` (tip `a3ca9de0a`, tree
`c1d8dbbb…` == the reference chain, so `bin-r382-ref` is a valid A/B partner). Build:
`cd ~/llama-restructure && ~/bin/build-llama-rocm` (incremental ~10 s-3 min warm).

## 2. The rules this session established that are easy to get wrong

* **R3 — foundation-first provisioning.** A block carries the *structure* later blocks need (seam header, iface
  slot, table *shape*, `#define`) even when unused. Provisioning flows **up** the block order, usage flows
  **down**; only the reverse is forbidden. **Never delete an unused provision as dead code.** A table is
  *shaped* in the foundation and *filled per entry* by the layer that owns each entry, so a partial fill means
  "that producer is not present" — never a silently half-working install.
* **The layer-closure number must be measured with `measure.py --relocate` on a restructured tree** (261129.025):
  without it the index is the r382 *patch-derived* baseline and a definition move is invisible.  Read `66`, with
  the one residual row explained in `LAYER-MAP.md` §5.2 — do not try to "fix" it before the re-cut.
* **A table must be complete-or-absent per consumer.** Each consumer defines its own "producer absent" answer
  (see §3.2: the staging bound answers `0`, which is the same answer as the native-pair branch).
* **Text/hash arms take no `-lv`; census arms take `-lv 4`; `-lv 3` is never correct.**
* **Pin `HIP_VISIBLE_DEVICES`** on every GPU arm (`0`, `0,1`, `0,1,2`) — the iGPU is enumerated and a
  gfx1201-only build aborts at load.
* **`ROCBLAS_USE_HIPBLASLT=0`** on any fresh-process comparison; `MOE_EXPERT_HEATMAP=load` on a MoE arm.
* `llama-cli` always `--single-turn --no-display-prompt`, always inside `timeout`, `-t 8`, never parallel.
* Gate bases go in `~/.cache/rdna-boosts/gates`, never `/tmp` (tmpfs).
* **`git status --short` before every `git add`** (a GPU fault writes a ~240 MB `gpucore.*.gpu`).
* Never `git apply` the concatenated series; never pass `EXTRA_CMAKE_FLAGS="-DCMAKE_HIP_FLAGS=…"` to
  `~/bin/build-llama-rocm`.

## 3. T4's expert-cache step — **EXECUTED 2026-11-29 (session 2, dev tree `33989ec9c`)**, awaiting acceptance

Measured scope (`TASKS.md` T4): **12 inversion call sites over 7 functions in 2 files** — the F1 hook TU
(`ggml-cuda-moe-cache-hooks.cu`: `source_pageable` ×3, `upload_pageable`, `serves_in_place`,
`fattn_kv_pair_native_host`) and the slab (`ggml-cuda-slab.cu`: `evict_slab_range` ×4, `residency`,
`resident_bytes`). The other 61 F1→F3 sites in `ggml-cuda.cu` are legal one-line-per-op seams: **leave them.**

**Status: all 12 are paid and the read is `INVERT 0`** (layer closure 80 → 75 = 58 seams + 9 hosted + 7
late-bound + 1 helper).  §3.1 is kept as the record of what was implemented (it is exactly what shipped, with
one deviation worth knowing: the accessor now returns the table unconditionally and is never NULL — absence is
per *entry*, so a caller checks the row, not the pointer; and `ggml-cuda-moe-cache-hooks.cu` still includes
`moe-expert-cache.h`, because its other iface bodies call the engine and that is the legal seam class, not this
debt — only `ggml-cuda-slab.cu` could drop it).  §3.2's traps were all avoided.  Raw gate logs and the two
probes: `~/.cache/rdna-boosts/t4/`.

### 3.1 What was implemented (the agreed design — do not redesign)

1. **Table shape → 7 entries** in `ggml/src/ggml-cuda/ggml-cuda-moe-cache-hooks.cuh` (`struct
   ggml_cuda_moe_cache_ops`): the 5 already declared + `resident_bytes(int)` +
   `residency(int, int64_t*, int64_t*, int64_t*)`, and `evict_slab_range` in the slab group. Exact
   signatures are in `moe-expert-cache.h` lines ~135/148/192/380/387/464.
2. **Per-entry setters** (not a struct swap): the T3 `..._ops_install(const struct ...*)` is **replaced** by
   seven `ggml_cuda_moe_cache_ops_set_<row>()` setters (one per row), so a partial fill is a legitimate state
   whose meaning is per entry. `ggml_cuda_moe_cache_ops()` (the read accessor) keeps its signature and returns
   the one zero-initialised table (never NULL).
3. **The engine installs its six** from `moe-expert-cache.cu` — a file-scope initialiser is fine and is the
   ordering-safe choice (the F1 table is constant-initialised to all-NULL before any dynamic initialiser runs).
4. **The FA family installs the seventh at its own init** (`ggml_cuda_fattn_kv_pair_native_host` is a
   `static inline` in `fattn-rdna.cuh:329` — take its address from an FA-owned TU, e.g. `fattn.cu`'s init).
5. **Rewrite the 10 call sites** with a "not ours" branch. `ggml_backend_cuda_fattn_stage_bound` must answer
   **0** when the pointer is absent (**not** "assume non-native"): a build without the FA family has no staging
   arena to reserve, and 0 is the same answer as the native-pair branch — so the shipped build stays
   bit-identical. Then the F1 files can drop `#include "fattn-common.cuh"`, `"fattn-rdna.cuh"` and
   `"moe-expert-cache.h"` — that include removal is half the win, so **verify it actually compiles without
   them** (the F1 TU may need `FATTN_KQ_STRIDE`-free replacements for anything else it used).
6. Build (`~/bin/build-llama-rocm`), then the acceptance gates in §4.

### 3.2 Traps specific to this step

* **A half-populated table looks installed.** The naive version was written and **reverted unbuilt** on
  2026-11-29 because `fattn_kv_pair_native_host = nullptr` in a whole-struct install restores issue #367's flat
  reserve (eight layers of offload on a 12 GiB card). That is why §3.1 wants per-entry setters.
* `ggml-cuda-slab.cu` holds `g_slab_mutex` around some call sites and **must not** hold it across the eviction
  (the callbacks re-enter); the existing comments say so — keep that ordering.
* `moe_cache_resident_bytes` is deliberately lock-free (an atomic mirror) because the cache's mutex is held
  above the slab's in the other direction. Do not "simplify" it into a locked read through the table.
* Do **not** move `ggml-cuda.cu`'s 61 seam calls into the table. They are the legal seam class.

## 4. Acceptance for the step — **MEASURED 2026-11-29, all six equal `bin-r382-ref`** (record: `WORKLOG.md`
261129.021; raw logs in `~/.cache/rdna-boosts/t4/logs/`)

```bash
cd ~/llama-restructure && ~/bin/build-llama-rocm                       # green
# text arms (no -lv), from build-rocm/bin, ROCBLAS_USE_HIPBLASLT=0, pinned devices:
#   4B/1 GPU -sm layer      -> 100 chars sha=1c5d32ac537d
#   4B/3 GPU -sm tensor     -> 100 chars sha=1c5d32ac537d
#   35B-A3B/2 GPU, 5246-token prose (-c 8192 -f prompts/prose-rdna-boosts.txt) -> 82 chars sha=923e256a18a4
LLAMA_PPL=~/llama-restructure/build-rocm/bin/llama-perplexity \
  bash ~/llama-cpp-rdna-boosts/scripts/gate-prefill-logits.sh          # 0.000000 / 100.000 %
# both gates need the BINARY envs pointed at the dev tree, or they silently use ~/llama.cpp (parked ladder):
LLAMA_CLI=~/llama-restructure/build-rocm/bin/llama-cli \
  bash ~/llama-cpp-rdna-boosts/scripts/gate-host-pool.sh               # 13 arms, text identical, takeover=0
LLAMA_SERVER=~/llama-restructure/build-rocm/bin/llama-server \
LLAMA_CLI=~/llama-restructure/build-rocm/bin/llama-cli \
  bash ~/llama-cpp-rdna-boosts/scripts/gate-moe-promise.sh             # broken=0 repaired=0 with stale>0
python3 wip/patch-restructure/INVENTORY-tools/layer_closure.py --tree ~/llama-restructure
#   -> INVERT 5 -> 0; the remaining 75 = 58 seams + 9 hosted + 7 late-bound + 1 helper
```

**`gate-moe-promise.sh` takes BOTH envs** (setting only `LLAMA_CLI` leaves `LLAMA_SERVER` defaulting to
`~/llama.cpp/build-rocm/bin/llama-server`, which fails the `seq` arm on `--host-experts` and is a false red).
`gate-host-pool.sh` takes `LLAMA_CLI` alone.  The FA row of the table is **invisible to the text arms** (its
only consumer is the `--fit` staging bound), so the step's own proof is the two `~/.cache/rdna-boosts/t4/`
probes: all seven rows installed, and the FA row answering the launcher's real predicate (native for
f16/q4_0/q4_1/q5_0/q5_1/q8_0/iq4_nl/bf16 at cc=1201, staged for the rest).

## 5. Then what (T4's remaining work, in the approved order)

**3 of the 9 hosted moves are done** (the GDN slice: `WORKLOG.md` 261129.022; the GDN family TU is
`ggml-cuda-gdn-arms.{cu,cuh}` and `gate-gdn-epi.sh` is its gate).  What is left, in order:

1. `mmvf.cu -> ggml_cuda_sigmoid_mul_add_fusable` — the predicate is read by F2's arm and by F3's `unary.cu`,
   so its F2 home is a decision (not `mmvf.cuh` on semantics; a small F2 "fusion predicates" header is a
   block-structure call for the maintainer).
2. `mmvq.cu -> ggml_cuda_mwr_{exact,debug}` — the MWR fold ARM moves (it is MoE family code inside
   `ggml_cuda_mul_mat_vec_q`'s dispatch body), not just the knob reads.
3. `dequantize.cuh -> ggml_cuda_tq1_0_trit` — the TQ dequantize rows move as a family (device code).

The family *moves* proper follow: FA first (343 files, mostly instance bookkeeping), then MoE, TQ — with the
**op-level A/B mandatory** where a placement can move codegen (`test-backend-ops perf`, `RUNGS.md` §R05.8's 8×
lesson).  The seven late-bound lookups (`LAYER-MAP.md` §5.3) are **explicitly deferred** — do not touch them.

## 6. Numbers you will want without re-deriving them

Reference oracle: 4B `1c5d32ac537d` · 4B 3-GPU `1c5d32ac537d` · 35B-A3B 2-GPU `923e256a18a4` · BF16/q8_0 K/V
prose `e4389bb7c932` · GDN (Flash-Next, 3 GPU) `ac335ab63982` · host-expert `-ncmoe 48` `923e256a18a4` ·
KLD `0.000000 / 100.000 %` vs `…/prefill-logit-gfx1201-Qwen3.8-27B-Q8_0-rocm-10.2.0-gfx120X.kld` (sha256
`ce8bb26f…`) · width probe `width_purity=PASS`, 18/18 `arm=` lines · `MUL_MAT_ID` **1077/1077** ·
`FLASH_ATTN_EXT` **7581/7581** · layer closure **75 = 58 seams + 0 inversions + 9 hosted + 7 late-bound + 1**
(was 80 = 58 + 5 + 9 + 7 + 1 before the expert-cache step) · seam anchors **58/58 in place** ·
block closure 49 violations (the thing T7 must zero).
