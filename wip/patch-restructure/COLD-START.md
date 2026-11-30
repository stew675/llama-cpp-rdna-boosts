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
| **T5** runtime features + loader seams | ✅ **DONE 2026-11-29 (declared)** — path (a), the maintainer's decision: move the large F5/F6 bodies feature-by-feature.**  **0014 streamed KV is COMPLETE** (7 slices, **1 897 lines out of `src/llama-kv-cache.cpp` (5094 → 3197, 37 %)**), **0015/0009's loader side is out** (1 170 lines), plus **0012's state pipeline** (269), **0009/0005's context seams** (114) and the loader's **`mlock_ranges`** (125) — four new seam TUs, every slice gated.  `llama-kv-cache.cpp` 5094 → 3197, `llama-model-loader.cpp` 3783 → 2488, `llama-context.cpp` 7986 → 7603.  Dev tree `0979da764` |
| **T6** block-closure checker | ✅ **ACCEPTED 2026-11-29** — `scripts/check-block-closure.py` + `validate-set.sh` check 11. **ADVISORY by default** (the r382 set reads 49 violations; zeroing them is T7's acceptance), `BLOCK_CLOSURE_STRICT=1` = the hard gate T7 makes default-and-green |
| **T7** re-cut | 🟡 **STARTED — step 1 (the block split of the four seam TUs) is next; see §3.**  The one block inversion is DECIDED: option (c), `patches/BLOCK-CLOSURE-ALLOW.tsv`, `TODO` #400 for the writer-driven pool |  Two NEW TUs must be placed into blocks by the re-cut, like `src/fusion-predicates.cuh` (decision 4): **`src/llama-kv-region.cpp`** (block 14's whole body, 2 062 lines) and **`src/llama-expert-tier.cpp`** (blocks 09/15's loader side, 1 203 lines).  Acceptance: `BLOCK_CLOSURE_STRICT=1 scripts/validate-set.sh` green (49 → 0) |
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
**HEAD `0979da764`**, applied from `919794500` with `apply-all.sh` (tip `a3ca9de0a`, tree `c1d8dbbb…` == the
reference chain, so `bin-r382-ref` is a valid A/B partner). Build: `cd ~/llama-restructure && ~/bin/build-llama-rocm`
(warm ~10 s–3 min). **Never** open `~/llama.cpp` (parked ladder) or `~/llama-scratch`.

## 3. NEXT: T7 — the re-cut, starting with the BLOCK SPLIT

T5 is done and T6 is done; the block-inversion decision is taken (option (c)).  **Step 1 of T7 is the block split of
the four seam TUs**, because a block's patch may not carry another block's code (the closure checker fails it):

| TU | blocks inside it | split |
|---|---|---|
| `src/llama-state-pipe.cpp` (307) | 0012 | **clean — nothing to do** |
| `src/llama-kv-region.cpp` (2 062) | **0014** (provider/pool/window/`find_slot_ring`/`get_n_kv_used`) + **0005** (`kq_mask_derivable*`, `set_input_kq_derived`) + **0012** (parking: `park_*`, `seq_park`, `seq_unpark`, `can_park`, `seq_rm_scan`, `park_refresh_if_any`, `park_give_up_*`) | **3-way** |
| `src/llama-expert-tier.cpp` (1 333) | **0009** (`host_expert_buft`, `host_expert_selected`, `plan_host_expert_placement`, `report_host_expert_placement`) + **0015** (`plan_gtt_expert_store`, `set_host_experts_umem`) + 0000 (`lazy_read::mlock_ranges`) | **2-3-way** |
| `src/llama-context-seams.cpp` (136) | **0009** (`sched_alt_*`) + **0005** (`kq_mask_kvs`, `kq_mask_packed_reachable`, `verify_batch_width`) | **2-way** |

**Rule for the ten functions T5 invented** (they appear in no patch, they are extracted statements): each inherits the
block whose code it implements — 0014 for the pool/window/ring, 0012 for the parking entry points.  `patches/` is the
attribution oracle (`grep -l <symbol> patches/0*.patch`); when a symbol is new, the *statements it was extracted from*
decide.

Then, in order: rebuild + each feature's own gate after the split → build the block chain in a clean tree at
`release.json.base` (`919794500`), one commit per block → `scripts/make-patches.sh` → `scripts/make-release.sh` →
`scripts/validate-set.sh` + `scripts/check-rung-file-sets.py` **per rung** → **`BLOCK_CLOSURE_STRICT=1` reads zero
unexplained** (one allowlisted row, `patches/BLOCK-CLOSURE-ALLOW.tsv`) → T8.

**Gates for the split steps:** kv-region 0005 part → `gate-prefill-logits.sh`; kv-region 0012/0014 parts →
`gate-kv-residency.sh --window-only|--pool-only` + `gate-park-idle-slots.sh`; expert-tier 0009/0015 parts →
`gate-host-pool.sh` (+ `gate-host-read-transport.sh` for `mlock_ranges`); context-seams → `gate-prefill-logits.sh`.
Point every binary env at the dev tree (`LLAMA_CLI`, `LLAMA_SERVER`, `LLAMA_PPL`, `BIN`) or the gates silently use
`~/llama.cpp`.

### The measured shape of what is left (re-measured 2026-11-29 after slices 9-11) — READ BEFORE CHOOSING THE NEXT SLICE

Remaining delivery lines in the five F5/F6 files (`diff -U0` against `919794500`, added lines):

| file | added | whole-definition hunks left | the rest |
|---|---:|---|---|
| `src/llama-context.cpp` | 2 543 | **5 (394 lines)** — the 2 789-line original minus the 269-line state pipe and the 114-line seams | **~2 100 lines in 160+ inside-method hunks** |
| `src/llama-model.cpp` | 836 | 1 (`max_host_weight_tensor_bytes`, 19) — **NOT movable** (reaches `llama_model::impl`) | 42 hunks |
| `src/llama-graph.cpp` | 261 | 5 (26 lines total) | 54 hunks |
| `src/llama-ext.h` | 138 | 0 — declarations only (**this IS the seam surface**) | 8 hunks |
| `src/llama-cparams.h` | 19 | 0 | 5 hunks |
| `src/llama-model-loader.cpp` | 525 | 0 after the 1 170 + 125 moves | 50 hunks |

**The doors that are now closed by measurement** (do not re-open them by hoping): `llama_model::max_host_weight_tensor_bytes`
needs `llama_model::impl`; the ~800-line batched state-I/O region (`llama_io_write_host`/`llama_io_read_host`, hunks
of 282 + 289 + 230) extends classes that are **upstream's** and declared in the same TU; and the 281-line run at
`llama-context.cpp` +2875 sits in the MIDDLE of `process_ubatch` with `alt`/`res`/`gf`/`gparams`/`status` consumed by
the upstream code below it.  Each needs a *declaration or an upstream method's flow* moved, i.e. a re-expression of
upstream code — outside this campaign's scope by rule 13.

**The remainder is NOT 288 extractable splices -- it is mostly FRAGMENTS of upstream control flow.**  Measured
2026-11-29 by attempting it: `create_tensor`'s 18 delivery runs are 8 candidate blocks plus 10 fragments (an `if
(...)` header whose body is upstream's, a `const ctx_key key{...};` used 60 lines later, a `for (const auto *
overrides = ...)` header, a `continue` inside upstream's loop).  Extracting a fragment is not possible without
rewriting upstream's flow -- i.e. re-expressing upstream code, which rule 13 forbids and `T5-INVENTORY.md` §4.3
warned about.  The hunk histogram below therefore overstates the *extractable* remainder: the achievable criterion
is **every self-contained block**, and the fragments are the seam.

**A shape that was tried and REJECTED (do not repeat it):** moving a rewritten method's WHOLE definition into a
delivery TU (upstream's remainder included) looks like "one cut, zero interface", and it does remove ~50 splices per
method -- but it moves ~1 900 lines of upstream code into our TU, so on the next base upstream's file gets the
definition back and the delivery TU keeps a stale copy: **a duplicate definition to merge by hand, on every
re-base, for every such method**.  It makes re-basing worse, not better.  It was implemented for the loader
(1 113 lines) and reverted in the same session; the reasoning is in `WORKLOG.md` 261129.032.

**So the remainder is one shape only: a self-contained sub-block inside an upstream method.**  The recipe that has
worked (six times now): read the block, list what it reads from before / defines for after, extract it to a member
in the matching seam TU, let the compiler name the interface, gate with that feature's own gate.  Suggested order by
(lines ÷ gate cost): `llama-graph.cpp`'s 261 (gate `gate-prefill-logits`, ~3 min) → `llama-context.cpp`'s 0009
host-pool block at +4234 (69, gate `gate-host-pool`) → the loader's 525 (gate `gate-host-pool` / `gate-kv-residency`).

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
