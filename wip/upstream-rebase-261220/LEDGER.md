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
| **HOP-2** | `4e3b93a46..b8d32bd4f` | 15 | — | — | — | — | – | — | **PENDING** |
| **HOP-3** | `b8d32bd4f..be2804a4b` | 15 | — | — | — | — | – | — | **PENDING** (`2d69dd657` already carried; will skip) |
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

## HOP-2 … HOP-12 — carry notes

*(Appended per session. Record: range, carried commits/skips, per-file conflicts and resolution class, guard
verdict, build result, coherence hash, gates and evidence records, re-cut set/carry tree and checksum checks,
and any decision or owed measurement.)*
