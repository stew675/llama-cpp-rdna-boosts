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
| **T3** seam scaffolding | ✅ **executed, awaiting acceptance** if you have not confirmed it. One header (`struct ggml_cuda_moe_cache_ops` + install point), the 58-anchor checked list, bit-identical to the reference |
| **T4** family moves + debt payment | ⬜ **OPEN — this is the next task. Start with the expert-cache step (§3 below)** |
| T5–T8 | not started |

Delivery-repo commits: `fc43c6dd` (T1+T2), `e1f31f74` (T3), `6e31afc5` (T4 scope), `32b5c97c` (R3 + the
table's design). **`patches/`, `release.json`, `optional/`, `beta/` are untouched and do not change until T7.**
`~/llama.cpp` (parked ladder) and `~/llama-scratch` (unrelated WIP) must never be opened.

**The development tree is `~/llama-restructure`** — one long-lived path for the whole campaign (ccache keys on
absolute paths). Branch `restructure`, HEAD `7b1062a7d`, applied from `919794500` with `apply-all.sh` (tip
`a3ca9de0a`, tree `c1d8dbbb…` == the reference chain, so `bin-r382-ref` is a valid A/B partner). Build:
`cd ~/llama-restructure && ~/bin/build-llama-rocm` (incremental ~10 s-3 min warm).

## 2. The rules this session established that are easy to get wrong

* **R3 — foundation-first provisioning.** A block carries the *structure* later blocks need (seam header, iface
  slot, table *shape*, `#define`) even when unused. Provisioning flows **up** the block order, usage flows
  **down**; only the reverse is forbidden. **Never delete an unused provision as dead code.** A table is
  *shaped* in the foundation and *filled per entry* by the layer that owns each entry, so a partial fill means
  "that producer is not present" — never a silently half-working install.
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

## 3. NEXT: T4's expert-cache step (pays 12 inversions → 0)

Measured scope (`TASKS.md` T4): **12 inversion call sites over 7 functions in 2 files** — the F1 hook TU
(`ggml-cuda-moe-cache-hooks.cu`: `source_pageable` ×3, `upload_pageable`, `serves_in_place`,
`fattn_kv_pair_native_host`) and the slab (`ggml-cuda-slab.cu`: `evict_slab_range` ×4, `residency`,
`resident_bytes`). The other 61 F1→F3 sites in `ggml-cuda.cu` are legal one-line-per-op seams: **leave them.**

### 3.1 Implementation order (agreed design, do not redesign)

1. **Table shape → 7 entries** in `ggml/src/ggml-cuda/ggml-cuda-moe-cache-hooks.cuh` (`struct
   ggml_cuda_moe_cache_ops`): the 5 already declared + `resident_bytes(int)` +
   `residency(int, int64_t*, int64_t*, int64_t*)`, and move `evict_slab_range` into the slab group. Exact
   signatures are in `moe-expert-cache.h` lines ~135/148/192/380/387/464.
2. **Per-entry setters** (not a struct swap): replace the T3 `..._ops_install(const struct ...*)` with
   e.g. `ggml_cuda_moe_cache_ops_set_engine(const struct ... *)` for the six engine entries and
   `ggml_cuda_moe_cache_ops_set_fattn(bool (*)(int, ggml_type, ggml_type))` for the FA one, or one setter per
   entry. Keep `ggml_cuda_moe_cache_ops()` (the read accessor) exactly as it is.
3. **The engine installs its six** from `moe-expert-cache.cu` — a file-scope initialiser is fine and is the
   ordering-safe choice (the F1 pointer is constant-initialised to null before any dynamic initialiser runs).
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

## 4. Acceptance for the step (all must equal `bin-r382-ref`)

```bash
cd ~/llama-restructure && ~/bin/build-llama-rocm                       # green
# text arms (no -lv), from build-rocm/bin, ROCBLAS_USE_HIPBLASLT=0, pinned devices:
#   4B/1 GPU -sm layer      -> 100 chars sha=1c5d32ac537d
#   4B/3 GPU -sm tensor     -> 100 chars sha=1c5d32ac537d
#   35B-A3B/2 GPU, 5246-token prose (-c 8192 -f prompts/prose-rdna-boosts.txt) -> 82 chars sha=923e256a18a4
LLAMA_PPL=~/llama-restructure/build-rocm/bin/llama-perplexity \
  bash ~/llama-cpp-rdna-boosts/scripts/gate-prefill-logits.sh          # 0.000000 / 100.000 %
bash ~/llama-cpp-rdna-boosts/scripts/gate-host-pool.sh                 # 13 arms, text identical, takeover=0
bash ~/llama-cpp-rdna-boosts/scripts/gate-moe-promise.sh               # broken=0 repaired=0 with stale>0
python3 wip/patch-restructure/INVENTORY-tools/layer_closure.py --tree ~/llama-restructure
#   -> INVERT must drop 5 -> 0 (the remaining 75 = 58 seams + 9 hosted + 7 late-bound + 1 helper)
```

Then record: `TASKS.md` T4 status, `LAYER-MAP.md` §5.1 (paid), `WORKLOG.md` (new entry, next `261129.NNN`
number), and commit in **both** trees (the dev tree carries the code; the delivery repo carries the record).

## 5. Then what (T4's remaining work, in the approved order)

The nine hosted moves (`LAYER-MAP.md` §5.2) in the family steps, starting with **GDN** — the arms in
`mmvq.cu` are the one place an **op-level A/B is mandatory** (`test-backend-ops perf`, `RUNGS.md` §R05.8's 8×
lesson). Then the family *moves* proper (FA first: 343 files, mostly instance bookkeeping), then MoE, TQ. The
seven late-bound lookups (`LAYER-MAP.md` §5.3) are **explicitly deferred** — do not touch them.

## 6. Numbers you will want without re-deriving them

Reference oracle: 4B `1c5d32ac537d` · 4B 3-GPU `1c5d32ac537d` · 35B-A3B 2-GPU `923e256a18a4` · BF16/q8_0 K/V
prose `e4389bb7c932` · GDN (Flash-Next, 3 GPU) `ac335ab63982` · host-expert `-ncmoe 48` `923e256a18a4` ·
KLD `0.000000 / 100.000 %` vs `…/prefill-logit-gfx1201-Qwen3.8-27B-Q8_0-rocm-10.2.0-gfx120X.kld` (sha256
`ce8bb26f…`) · width probe `width_purity=PASS`, 18/18 `arm=` lines · `MUL_MAT_ID` **1077/1077** ·
`FLASH_ATTN_EXT` **7581/7581** · layer closure 80 = 58 seams + 5 inversions + 9 hosted + 7 late-bound + 1 ·
block closure 49 violations (the thing T7 must zero).
