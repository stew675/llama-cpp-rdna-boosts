# COLD-START — patch-restructure, resume point (2026-11-29, end of session 3)

**Read this file, then `T5-INVENTORY.md` (T5's measured scope + the per-slice progress log). `TASKS.md` says where
each task stands. Everything else is detail.**

---

## 1. Where the campaign stands

| task | state |
|---|---|
| **T1** pristine r382 reference | ✅ **accepted.** `~/llama-r382-ref` (tip `a3ca9de0a`, tree `c1d8dbbb…`), binaries `build-rocm/bin-r382-ref`, oracle in `ACCEPTANCE.md` §1/§1a |
| **T2** layer map + numbering | ✅ **accepted** (574 files / 1 590 symbols, 0 unassigned) |
| **T3** seam scaffolding | ✅ **ACCEPTED 2026-11-29** |
| **T4** debt payment | ✅ **ACCEPTED 2026-11-29.** Expert-cache step (12 inversions → `INVERT 0`), GDN step, **9 of 9 hosted pairs**, the stale `gate-mwr-exact` anchor re-baselined, `measure.py --relocate` (tree-truthful index) reading **66** on the restructured tree, and the measurement that the family *moves* are no-ops. Dev tree reached `d04cd31ba` |
| **T5** runtime features + loader seams | 🟡 **IN PROGRESS — path (a), the maintainer's decision: move the large F5/F6 bodies feature-by-feature.**  **0014 streamed KV is COMPLETE** (7 slices, **1 897 lines out of `src/llama-kv-cache.cpp` (5094 → 3197, 37 %)**), and **0015/0009's loader side is out** (1 170 lines, `llama-model-loader.cpp` 3783 → 2613, new TU `src/llama-expert-tier.cpp`), all gated.  Dev tree `fd38d2c64` |
| **T6** block-closure checker | ✅ **ACCEPTED 2026-11-29** — `scripts/check-block-closure.py` + `validate-set.sh` check 11. **ADVISORY by default** (the r382 set reads 49 violations; zeroing them is T7's acceptance), `BLOCK_CLOSURE_STRICT=1` = the hard gate T7 makes default-and-green |
| **T7** re-cut | ⬜ **ready to start** (T6 done).  Two NEW TUs must be placed into blocks by the re-cut, like `src/fusion-predicates.cuh` (decision 4): **`src/llama-kv-region.cpp`** (block 14's whole body, 2 062 lines) and **`src/llama-expert-tier.cpp`** (blocks 09/15's loader side, 1 203 lines).  Acceptance: `BLOCK_CLOSURE_STRICT=1 scripts/validate-set.sh` green (49 → 0) |
| **T8** close the campaign | ⬜ |

Delivery-repo commits this campaign (newest first): `54f5af24` (gate-kv-residency process-group fix), `39db2b49`
(T5 slice-4 log), `7a342321`/`6e6714b4`/`799f0b78` (T5 logs), `0c2f8fec` (gate-mwr-exact re-baseline), `75d9ecb6`
(hosted-pair close-out), `47e18535`, `1260f14e`, `e1f31f74` (T3), `fc43c6dd` (T1+T2), `32b5c97c` (R3 + table design).
**`patches/`, `release.json`, `optional/`, `beta/` are untouched and do not change until T7.**

**Decisions taken by the maintainer on 2026-11-29 (do not re-litigate):**

1. **T3 + T4 accepted.**
2. **T5 = path (a)**: move the large F5/F6 bodies feature-by-feature — *"it keeps the features self-contained and
   will make future rebasing far more mechanical … more work now, but less work in future"*.
3. **Order: T5 → T6 → T7.**
4. `src/fusion-predicates.cuh` (new F2 header) is **kept**; it needs a block at the re-cut.
5. The GDN SSM prescan **kernels + launchers stay in `mmvq.cu`** (dependency-bound on `calc_nwarps`).
6. **Narrow the `LAYER-RULES` row** for `mmvq_gdn_epi_*` **at T7** (it shifts the r382 baseline 80 → 79).
7. The FA-row dlopen probe **stays a probe** (not a gate).

## 2. The development tree

`~/llama-restructure` — one long-lived path for the campaign (ccache keys on absolute paths). Branch `restructure`,
**HEAD `fd38d2c64`**, applied from `919794500` with `apply-all.sh` (tip `a3ca9de0a`, tree `c1d8dbbb…` == the
reference chain, so `bin-r382-ref` is a valid A/B partner). Build: `cd ~/llama-restructure && ~/bin/build-llama-rocm`
(warm ~10 s–3 min). **Never** open `~/llama.cpp` (parked ladder) or `~/llama-scratch`.

## 3. NEXT: 0015 (GTT store)

**0014 is COMPLETE** (7 slices, 1 897 lines, `T5-INVENTORY.md` §5).  Next is **0015, the UMA GTT expert store**:
**803 added lines in `src/llama-model-loader.cpp`** — one **679-line** loader addition (the store's shape decision and
its fill) plus 3 small splices — gate **`gate-uma-experts.sh`** (plus `gate-prefill-server-slots.sh` for the two-slot
shape).  Shape: the 679-line body is *one contiguous insertion inside a loader method*, so expect the slice-2 shape
(a member extraction whose interface is what the compiler names), and read `T5-INVENTORY.md` §3b: 0015's loader
hunks are 8 with 803 added lines, the largest 679 — i.e. the delivery's most self-contained large body after
0014's provider.

After 0015: **0012** (state copy + Meta split state, gates `gate-state-pipe.sh` / `gate-seqpar.sh`, and it owns
the `get_n_kv` pad body + `graph_extra_entries` + `kv_n_pad_prefill_default` that 0014 deliberately left),
**0009** (~1 385, `gate-host-pool.sh` / `gate-moe-promise.sh`), **0005** (~1 051, `gate-gqa6-fold.sh` /
`gate-prefill-logits.sh`).

### The measured shape of what is left (2026-11-29, `diff -U0` against `919794500`, whole-definition vs
### inside-method hunks) — READ THIS BEFORE CHOOSING THE NEXT SLICE

| file | added | hunks | **whole-definition** hunks | **inside-method** hunks |
|---|---:|---:|---|---|
| `src/llama-context.cpp` | 3 059 | 174 | **6 (394 lines)** — `state_stage` (270, 0012), `sched_alt_select` (115, 0010), 4 small | **168 (2 665 lines)** |
| `src/llama-model.cpp` | 894 | 43 | 1 — `max_host_weight_tensor_bytes` (67) | 42 (827) |
| `src/llama-graph.cpp` | 297 | 59 | 5 (26 lines total) | 54 (271) |
| `src/llama-ext.h` | 159 | 8 | 0 (declarations only — this IS the seam surface) | 8 (159) |
| `src/llama-cparams.h` | 22 | 5 | 0 | 5 (22) |
| `src/llama-model-loader.cpp` | 667 remain | 27 | 0 after the 1 170-line move | 27 (667) |

**Read:** the loader and the KV cache are done because their delivery code was *whole methods*.  `llama-context.cpp`
-- the biggest single prize left (3 059 lines) -- is the opposite: **168 statement-level splices**, which is the
inventory's §4.3 warning confirmed by measurement.  So the cheap part of what is left is small (the 6 + 1 + 5 whole
definitions, ~490 lines, free moves), and everything else is the slice-2/slice-6 shape at scale: pick a feature,
extract its statements to a member in a delivery TU, and gate it with that feature's own gate
(`gate-state-pipe` / `gate-seqpar` for 0012, `gate-graph-replay-width` / `gate-node-budget` for 0010,
`gate-mtp-dev-rows` for 0013, `gate-gqa6-fold` / `gate-prefill-logits` for 0005, `gate-host-pool` /
`gate-moe-promise` for 0009).

**The predictor, measured over seven slices and now a law:** every block that was *already a whole function/member* moved
for free (slices 1, 3, 4, 5, 7); the only interface came from the blocks that were *statements inside a function*
(slice 2: 10 constructor inputs, found by the compiler in two build iterations; slice 6: 21 params over 10 members,
of which one is a `std::function`).  Expect 0015's 679-line insertion to be the slice-2 shape.

**Per-slice acceptance:** build green; the feature's own gate; the three text arms; `gate-prefill-logits.sh` **only
when the slice touches prefill code** (slice 4 did — the derived kq mask; slices 1-3, 5, 6, 7 did not, and that is
stated in the commit); layer closure unchanged at **66** (a move adds no reference).

## 4. Operating rules (non-negotiable)

* **Text/hash arms take NO `-lv`; census arms `-lv 4`; `-lv 3` is never correct.**
* **Pin `HIP_VISIBLE_DEVICES`** (`0`, `0,1`, `0,1,2`); `-t 8`; `ROCBLAS_USE_HIPBLASLT=0` on any fresh-process
  comparison; `MOE_EXPERT_HEATMAP=load` on a MoE arm; `llama-cli` always `--single-turn --no-display-prompt`;
  everything that can block goes inside `timeout`; never benchmark in parallel; gate bases in
  `~/.cache/rdna-boosts/gates`, never `/tmp`.
* **`git status --short` before every `git add`** (a GPU fault writes a ~240 MB `gpucore.*.gpu`).
* **Never `git apply` the concatenated series**; never pass `EXTRA_CMAKE_FLAGS="-DCMAKE_HIP_FLAGS=…"` to
  `~/bin/build-llama-rocm`.
* **The gates need their binary envs pointed at the dev tree**, or they silently use `~/llama.cpp` (the parked
  ladder): `LLAMA_CLI=…/build-rocm/bin/llama-cli` (host-pool, kv-residency, gdn-epi, mwr-exact, tq),
  `LLAMA_SERVER=…/build-rocm/bin/llama-server` **in addition** for `gate-moe-promise.sh` and
  `gate-park-idle-slots.sh`, `LLAMA_PPL=…/build-rocm/bin/llama-perplexity` for `gate-prefill-logits.sh`,
  `BUILD_DIR=…/build-rocm` for `gate-gdn-epi.sh`/`gate-mwr-exact.sh`, `--build …/build-rocm` for `gate-tq.sh`.
* **Run the SMALLEST instrument that answers the question, and say what it is.** A full gate is 10-40 minutes and
  several arms; the maintainer will (rightly) interrupt it when one arm would do. Prefer: the gate's own section
  selector (`gate-kv-residency.sh --pool-only|--window-only|--multi-only`), a single arm reproduced by hand, or a
  targeted probe. **Never let a command go silent** while it waits — a 60-70 s silent poll reads as a hang and gets
  interrupted (that happened, and it cost a false diagnosis).
* **A gate that grades a killed arm as a wrong value is a gate bug, not a result** (see §5).
* **`measure.py --relocate`** is the tree-truthful index; without it the closure number is the r382 patch-derived
  baseline and a *definition* move is invisible. `layer_closure.py --tree ~/llama-restructure` reads 66.
* **The build is `-DLLAMA_SUBPROCESS`**: `llama-server` **forks the worker that owns the KV cache**. Signalling the
  launcher leaves the worker alive and its destructor never runs (no stats line) — use `setsid` + a group signal.

## 5. Engineering facts this session established

* **`gate-kv-residency.sh`'s pstale red at slice 5 was a gate bug, now fixed** (`54f5af24`): the gate killed the
  launcher, the worker survived, `~llama_kv_cache` never ran, and `pool_field` graded the *absent* stats file as
  `bad ''` — a content failure for an arm that never reached teardown.  The fix: `setsid` the arm, signal the
  process **group**, wait for the **`.stats` file** (the destructor's own signal), and fail a killed arm with its
  own message.  Verified on ONE arm: the stats line appears **1 s** after the group SIGTERM.
* **`gate-mwr-exact.sh` was re-baselined** (`0c2f8fec`): its pre-r324 anchor had aged (the pristine r382 reference
  reads the new value too). `TODO` #399 closed.  Its header now says what a future move means: a real change to the
  unfused path (bisect) vs a re-baseline the script owed (re-record with the same evidence).
* **The layer-closure number is patch-derived** — `measure.py` takes a symbol's file from `patches/`, so a
  definition move is invisible without `--relocate` (84 moves followed, 0 ambiguous on the T4 tree).
* **The FA row of the seam table is invisible to every text/KLD arm** (its only consumer is the `--fit` staging
  bound) — it is asserted by `~/.cache/rdna-boosts/t4/probe_table.c`, a dlopen probe of `libggml-hip.so`.
* **`test-backend-ops perf`'s noise floor on this box is 7/301 shapes beyond ±3 %** on an *identical* binary
  (`~/.cache/rdna-boosts/t4/logs/perf-mulmat-ref{2,3}.log`) — quote it before believing any small placement delta.

## 6. Numbers you will want without re-deriving them

Reference oracle: 4B 1-GPU `-sm layer` **`1c5d32ac537d`** · 4B 3-GPU `-sm tensor` **`1c5d32ac537d`** · 35B-A3B
2-GPU prose **`923e256a18a4`** · GDN (Flash-Next, 3 GPU) `ac335ab63982` · host-expert `-ncmoe 48` `923e256a18a4` ·
KLD **`0.000000 / 100.000 %`** vs the base in `~/.cache/rdna-boosts/gates/` · `MUL_MAT_ID` **1077/1077** ·
`FLASH_ATTN_EXT` **7581/7581** · layer closure **66 = 57 seams + 0 inversions + 1 hosted + 7 late-bound + 1 helper**
(the one hosted row is a stale `LAYER-RULES` row, owed at T7) · seam anchors **58/58 in place** · block closure
**49 violations** (the thing T7 must zero).

File sizes in the dev tree: `src/llama-kv-cache.cpp` **3530** (was 5094), `src/llama-kv-region.cpp` **1615**.
