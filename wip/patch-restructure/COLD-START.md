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
| **T6** block-closure checker | ✅ **ACCEPTED 2026-11-29** — `scripts/check-block-closure.py` + `validate-set.sh` check 11. **ADVISORY by default** with the ratchet at the r382 set's **32** real violations (**CORRECTED 2026-11-29, decision 0b**: the first figure, 49, was wrong in both directions -- 26 false rows and 9 hidden ones; zeroing the 32 is T7's acceptance), `BLOCK_CLOSURE_STRICT=1` = the hard gate T7 makes default-and-green |
| **T7** re-cut | 🟡 **STEP 1 DONE 2026-11-29; step 2 (the chain) UNBLOCKED, cuts on LAYER blocks.**  The block split of the four seam TUs is executed (dev tree `d710a9723`): **nine TUs, one per block** (`llama-kv-region` 0014 / `llama-kv-mask` 0005 / `llama-kv-park` 0012 / `llama-expert-tier` 0009 / `llama-expert-gtt` 0015 / `llama-loader-mlock` 0000 / `llama-context-seams` 0009 / `llama-context-mask` 0005 / `llama-state-pipe` 0012), every one gated (`T5-INVENTORY.md` §6, `WORKLOG.md` 261129.035).  Two attribution corrections: `set_host_experts_umem` is 0014's and `verify_batch_width` is 0012's (both measured in `patches/`).  **The chain's numbering is DECIDED (2026-11-29, decision 0 below): `LAYER-MAP.md` §7's layer blocks**, 18 official + 1 temporary, 19 patch files, each spanning many TUs and a TU receiving several blocks' hunks; a block's commit is a set of `+` LINES, not a set of files (§3).  The one block inversion stays DECIDED: option (c), `patches/BLOCK-CLOSURE-ALLOW.tsv`, `TODO` #400 for the writer-driven pool |
| **T8** close the campaign | ⬜ |

Delivery-repo commits this campaign (newest first): `d33129c2` (COLD-START §3 for this session), `014e96e2`
(BLOCK-CLOSURE-ALLOW + `TODO` #400), `c1f4361e`/`bfa6ee11` (the inversion analysis), `54f5af24` (gate-kv-residency
process-group fix), `39db2b49` (T5 slice-4 log), `7a342321`/`6e6714b4`/`799f0b78` (T5 logs), `0c2f8fec`
(gate-mwr-exact re-baseline), `75d9ecb6` (hosted-pair close-out), `47e18535`, `1260f14e`, `e1f31f74` (T3),
`fc43c6dd` (T1+T2), `32b5c97c` (R3 + table design).
**`patches/`, `release.json`, `optional/`, `beta/` are untouched and do not change until T7's chain step.**

**Decisions taken by the maintainer on 2026-11-29 (do not re-litigate):**

0. **THE CHAIN IS CUT ON LAYER BLOCKS (`LAYER-MAP.md` §7), 18 official + 1 temporary**, confirmed by the maintainer
   2026-11-29: *"I 100% confirm layer based blocks as it is the only way we're going to be able to easily do rebases
   against upstream in future. We will be dropping the current block categorizations as a matter of necessity. We can
   still broadly label them according to the features that they have at their highest level even if the infrastructure
   to support those features may be defined in the foundational patch blocks."*  So a block **is** a layer; its
   **label** names the highest-level feature it carries and its **content** is that layer plus whatever foundational
   infrastructure the feature needs; today's web-block ids survive only as the attribution oracle inside `patches/`.
   19 patch files, many TUs per patch, some TUs touched by several patches.
0b. **The closure ratchet is re-baselined to the HONEST count** (`check-block-closure.py`, 2026-11-29): the
   context-line subtraction that hid moved definitions is removed, the new number is the baseline, and the delta per
   symbol is recorded in `MANIFESTS.md`/`WORKLOG.md`.  It may only go down from there.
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
**HEAD `d710a9723`**, applied from `919794500` with `apply-all.sh` (tip `a3ca9de0a`, tree `c1d8dbbb…` == the
reference chain, so `bin-r382-ref` is a valid A/B partner). Build: `cd ~/llama-restructure && ~/bin/build-llama-rocm`
(warm ~10 s–3 min). **Never** open `~/llama.cpp` (parked ladder) or `~/llama-scratch`.

## 3. NEXT: T7 — the block split is DONE; the CHAIN is next and needs ONE answer first

**Step 1 (this section's old subject) is DONE — see `T5-INVENTORY.md` §6 and `WORKLOG.md` 261129.035.**  Nine TUs,
one per block (`llama-kv-region` 0014, `llama-kv-mask` 0005, `llama-kv-park` 0012, `llama-expert-tier` 0009,
`llama-expert-gtt` 0015, `llama-loader-mlock` 0000, `llama-context-seams` 0009, `llama-context-mask` 0005,
`llama-state-pipe` 0012), dev tree `d710a9723`, every one gated.  The rows below are kept as the measurement the
split was made from — **with two corrections the split itself produced**: `set_host_experts_umem` is **0014**'s (not
0015's) and `verify_batch_width` is **0012**'s (not 0005's).  Both are later than the file they sit in, so neither
needed a split; they are added into that file by their own block's commit.

| TU | blocks inside it (measured) | split | now |
|---|---|---|---|
| `src/llama-state-pipe.cpp` (307) | 0012 | clean | unchanged |
| `src/llama-kv-region.cpp` (2 062) | **0014** (provider/pool/window/`find_slot_ring`/`get_n_kv_used`/`kv_memory_breakdown`/`kv_pool_init_tables`) + **0005** (`kq_mask_derivable*`, `set_input_kq_derived`) + **0012** (parking: `park_*`, `seq_park`, `seq_unpark`, `can_park`, `seq_rm_scan`, `park_refresh_if_any`, `park_give_up_*`) | 3-way | 1 408 / 295 / 394 |
| `src/llama-expert-tier.cpp` (1 333) | **0009** (`host_expert_buft`, `host_expert_selected`, `plan_host_expert_placement`, `report_host_expert_placement`, `host_experts_available_bytes`, `host_expert_layer_of`, `llama_host_experts_mode_apply`) + **0015** (`plan_gtt_expert_store`) + 0000 (`lazy_read::mlock_ranges`) + 0014's `set_host_experts_umem` (stays) | 3-way | 534 / 701 / 149 |
| `src/llama-context-seams.cpp` (157) | **0009** (`sched_alt_*`) + **0005** (`kq_mask_kvs`, `kq_mask_packed_reachable`) + **0012**'s `verify_batch_width` (stays) | 2-way | 105 / 70 |

### The one question that BLOCKED the chain is now ANSWERED — layer blocks

Everything above is attributed by **today's** block ids because that is what `patches/` can answer.  **The chain is
cut on `LAYER-MAP.md` §7's approved layer numbering** (maintainer, 2026-11-29: *"I 100% confirm layer based blocks
as it is the only way we're going to be able to easily do rebases against upstream in future"*).  That gives
**19 patch files** (18 official + `0300`); **each patch spans many TUs** (a layer creates its own TUs and amends
upstream files with seam lines); and **a TU may receive hunks from more than one block** (a later block amending an
earlier block's file -- the four measured cases).  Today's ids stay as the attribution oracle only.

Three consequences, now decided rather than asked:

1. **the mapping** -- today's attribution -> layer is `INVENTORY-tools/LAYER-RULES.tsv` (per symbol) + `measure.py`'s
   `PATH_LAYER` (per file); layer -> new block id is `LAYER-MAP.md` §7.  Only three layers span several blocks and
   need an explicit sub-table: **F1 -> 0001/0002**, **F3 -> 0004..0010** (by kernel family, which T4's per-family TUs
   already make file-granular) and **F6 -> 0014/0015/0016/0017**.
2. **the granularity of a commit** -- a *file* is one block's, but a **function body carries several blocks' lines**
   (four measured instances, all later-block amendments of an earlier block's function: `seq_park`,
   `plan_host_expert_placement`, `mlock_ranges` x2).  So each commit is a set of `+` lines and the chain must be built
   by **line-level attribution** (relocated symbols + the amendment hunks), not by file ownership.
3. **the seed tree** -- the chain is cut at `release.json.base` (`919794500`) from the *dev tree's* content, so rung
   "all owners" must reproduce `~/llama-restructure`'s tree byte for byte (that is the check that says the
   attribution lost nothing) and rung "no owners" must reproduce `919794500`.

**Rule for the ten functions T5 invented** (they appear in no patch, they are extracted statements): each inherits the
block whose code it implements — 0014 for the pool/window/ring, 0012 for the parking entry points.  `patches/` is the
attribution oracle (`grep -l <symbol> patches/0*.patch`); when a symbol is new, the *statements it was extracted from*
decide.

**Stage 0 + 1 are DONE (2026-11-29):** the layer decision is recorded (decision 0), the closure ratchet is
re-baselined to the **honest 32** (decision 0b; the delivered 49 had 26 false rows and hid 9 real ones -- the
full argument is in `check-block-closure.py`'s docstring, `LAYER-MAP.md` §6 and `WORKLOG.md` 261129.036), the
synthetic self-test still catches a one-line violation of each of the four tested classes, and
`scripts/validate-set.sh` is green.  `--owners`/`--tree` exist for the cut but are **experimental and not
equivalent** to the patch mode yet -- do not read a 0 there as a pass (see the script's note).

**Stage 2 (the attribution instrument) is DONE (2026-11-29):** `INVENTORY-tools/chain.py` + `BLOCK-MAP.tsv` attribute
the whole-set diff **105 040 added + 7 152 removed lines, 0 with no block** (`chain-report.txt`), and the closure
read on that attribution is **212** rows against the patch mode's 32 — one mechanism: every **seam line** (the F1
dispatcher's `#include`/call into a family) sits in the earlier file, while R2(c) says it *arrives with the callee's
block*.  A general "any mentioned later symbol claims the line" rule reads 212 → 374 and is rejected (kept behind
`--r2c`).  **The fork was MEASURED and neither offered option is right** (`WORKLOG.md` 261129.038, `INVENTORY-tools/chain-report.txt`
"STAGE 3a"): the 195 rows are ~8 clusters with different instruments.  The seam table is for the *questions* F1 asks
about F3 (T4 paid those), **not** for the engine's operational API — a 39-row vtable would add a second declaration of
an API we own, lose the compiler's signatures, and would not reduce the re-base surface at all (the call lines stay
put).  Global rules tried and rejected with numbers: `--r2c` 212→374, `--func-owner` 212→219, a shim map row
212→195 (kept).  **Stage 3a is:** map rows for the shim clusters (no code) · R2(c) anchors for the 13 upstream
splices (no code) · **36 DEFINE/FIELD/HEADER placement moves (code, no behaviour change)** · the two small genuine
inversions (0004→0012, 0007→0012).

**Stage 3 (the chain) IS CUT (2026-11-29):** `INVENTORY-tools/chain_build.py` + `~/llama-recut` = **19 commits, one per
layer block**, from the base.  Proven: base tree `91694166…`; chain tip `585cce84…` **==** the restructured tree; the
19 exported patches `git am` in order onto the same tree; both end proofs 0 mismatch over 596 files.  The cut's own
closure reads **20** after the attribution fixpoint (234 before it; 5 DEFINE/45 FIELD/29 HEADER/155 SYMBOL at the
first cut), with the tree unchanged — the residue is four named clusters in `chain-report.txt` ("STAGE 3 TAIL").
See `WORKLOG.md` 261129.039.

Then, in order: build the block chain in a clean tree at `release.json.base` (`919794500`), one commit per block →
`scripts/make-patches.sh` → `scripts/make-release.sh` → `scripts/validate-set.sh` +
`scripts/check-rung-file-sets.py` **per rung** → **`BLOCK_CLOSURE_STRICT=1` reads zero unexplained** (one allowlisted
row, `patches/BLOCK-CLOSURE-ALLOW.tsv`) → T8.  Two checker gaps to close first: a name on any patch's *context* line
is subtracted as "upstream" (so a moved definition is invisible), and `patches/` is the only input (so the new TUs are
measured by nothing until the re-cut exists).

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
* **NOTHING THAT MATTERS GOES IN `/tmp`** -- it is tmpfs: RAM, taken from the page cache the models need, and gone on
  the next reboot.  The campaign's artifacts live under `~/.cache/rdna-boosts/t7/` (`rungs/` 346 MB, `cutpatches/`
  7.3 MB, `amtest/` 269 MB) and the chain lives in `~/llama-recut`; the tooling and the block labels are in the repo
  (`INVENTORY-tools/chain_build.py`, `chain-cut.sh`, `BLOCKS.tsv`).  `chain_build.py` refuses a tmpfs `--out` unless
  `ALLOW_TMPFS_OUT=1`.  A scratch script in `/tmp` is a script you will rewrite after the next reboot.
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
**32 violations** (the thing T7 must zero; 49 was the uncorrected figure -- decision 0b, `WORKLOG.md` 261129.036).

File sizes in the dev tree: `src/llama-kv-cache.cpp` **3530** (was 5094), and the nine block-per-file TUs of
`T5-INVENTORY.md` §6 (`llama-kv-region` 1408, `llama-kv-mask` 295, `llama-kv-park` 394, `llama-expert-tier` 534,
`llama-expert-gtt` 701, `llama-loader-mlock` 149, `llama-context-seams` 105, `llama-context-mask` 70,
`llama-state-pipe` 307).
