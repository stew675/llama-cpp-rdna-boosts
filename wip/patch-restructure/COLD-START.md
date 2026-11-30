# COLD-START — patch-restructure, resume point (2026-11-29, end of session 5)

**Read this file, then `INVENTORY-tools/chain-report.txt` (the measured record of the chain and its closure), then
`TASKS.md` T7.** Everything else is detail: `TASKS.md` says where each task stands, `LAYER-MAP.md` is the layer
judgement, `INVENTORY-tools/` is the tooling, `WORKLOG.md` is the dated narrative (261129.035 → .039b are this
campaign's).

---

## 1. Where the campaign stands

| task | state |
|---|---|
| **T1** pristine r382 reference | ✅ accepted. `~/llama-r382-ref` (tip `a3ca9de0a`, tree `c1d8dbbb…`), binaries `build-rocm/bin-r382-ref` |
| **T2** layer map + numbering | ✅ accepted (574 files / 1 590 symbols, 0 unassigned) |
| **T3** seam scaffolding | ✅ accepted |
| **T4** debt payment | ✅ accepted (hook table; layer closure INVERT 0) |
| **T5** runtime features + loader seams | ✅ done — 2 442 delivery lines out of upstream's F5/F6 files into seam TUs |
| **T6** block-closure checker | ✅ accepted, and **corrected 2026-11-29**: baseline **32**, not 49 (the delivered figure had 26 false rows and hid 9 real ones — the argument is the checker's own docstring) |
| **T7 step 1** the seam-TU block split | ✅ **done.** Nine TUs, one per block, all gated (`T5-INVENTORY.md` §6) |
| **T7 step 2** the attribution instrument | ✅ **done.** `chain.py` + `BLOCK-MAP.tsv`: 105 081 added + 7 454 removed lines attributed, **0 with no block** |
| **T7 step 3** THE CHAIN | ✅ **CUT AND PROVEN.** 19 layer commits in `~/llama-recut` (tag **`t7-chain`**), tip tree **`585cce84…` == the restructured tree**, and the 19 exported patches `git am` in order onto that same tree |
| **T7 tail** closure → 0 | ✅ **0** (18 rows closed: 6 by the checker's `PARAM_RE` second scope, 1 by the include-target rule, 12 by `LINE-OWNERS.tsv`), tree unchanged. r382 baseline 32 → 31 |
| **T7 step 4** delivery mechanics | 🟡 `patches/` + `release.json` (`v18-919794500-r383`) cut and applying; rung file sets reconciled (3 LOSS rows + the `renumber` row); `validate-set.sh` checks 1-8 PASS; optional re-cut; **gates all green** (text `1c5d32ac537d`/`1c5d32ac537d`/`923e256a18a4`, KLD `0.000000`/`100 %`, layer closure 66).  **DONE**: the credit decision (trailers dropped, `CONTRIBUTORS.md` is the register, `register` form + `author` for block 0009), `beta/prefill-decode-arms` moved back to `wip/`, the allowlist row deleted, the docs updated (patches/README layer sections, README, MANIFESTS, AGENTS, INVARIANTS, TODO #397/#400 closed), and **`BLOCK_CLOSURE_STRICT=1 validate-set.sh` GREEN** (`v18-919794500-r383`, `.tip` `f584ff670`) |
| **T8** close the campaign | ⬜ |

**The re-cut's shape is DECIDED (2026-11-29, decision 0 — do not re-litigate):** the chain cuts on **LAYER blocks**
(`LAYER-MAP.md` §7): **19 patch files** (18 official + `0300`), each spanning many TUs, a TU receiving hunks from
more than one block. A block **is** a layer; its **label** names the highest-level feature it carries; its **content**
is that layer plus whatever foundational infrastructure the feature needs. *"We can still broadly label them according
to the features that they have at their highest level even if the infrastructure to support those features may be
defined in the foundational patch blocks."* — the maintainer, quoted in `LAYER-MAP.md` §7's status.

**Also decided (do not re-litigate):** decision 0b — the closure ratchet is the **honest count** (32 on the r382
set, 18 on the cut); the one allowlisted row (`patches/BLOCK-CLOSURE-ALLOW.tsv`, 0012 → `kv_pool_invalidate`) with
`TODO` #400 as its only deletion path; and the **rejected** treatments, each with its measurement, so they are not
re-attempted: a blanket R2(c) rule (212 → 374), `--func-owner` (212 → 219), a 39-row vtable for the engine's
operational API (does not reduce the re-base surface at all), and rule (b) reading the pre-R2(c) content owner
(429 declarations moved, count unchanged).

**Session 5 (2026-11-29) — the cut's closure is 0 and the delivery is re-cut.**  The 18 rows were closed by three
instrument/ownership changes and one reviewed table (`INVENTORY-tools/LINE-OWNERS.tsv`), never by moving code: the
chain still reconstructs `585cce84…` and the 19 exported patches still `git am` onto it.  `patches/` (19 layer
patches), `release.json` (`v18-919794500-r383`, `.tip` `40fcedf6e`), `optional/0100`, `optional/0101` and the rung
file-set rows are cut; the measured gates are in `chain-report.txt` "STAGE 3a TAIL".  The four decisions that were open are taken and recorded in `WORKLOG.md` 261129.040: the credit
trailers were dropped (the register is the record; block 0009 keeps the `author` form), the two-arm server
moved back to `wip/`, the vacuous `BLOCK-CLOSURE-ALLOW.tsv` row was deleted (`TODO` #400 closed), and the docs
carry the layer structure.  `BLOCK_CLOSURE_STRICT=1 validate-set.sh` is **green**.

## 2. The trees, the tags, the artifacts

| what | where | how it is pinned |
|---|---|---|
| the dev tree (delivery code, restructured) | `~/llama-restructure`, branch `restructure` | **tag `t7-restructured`** (= HEAD `f4fb459d4`), tree **`585cce84…`** |
| the chain (19 layer commits, from `919794500`) | `~/llama-recut` | **tag `t7-chain`** (re-cut 2026-11-29 session 5), tip tree **`585cce84…`**; base commit `c5a8c66` is the base tree `91694166…`; tags `t7-opt0100`, `t7-opt0101`, `t7-optall` carry the re-cut optional artifacts |
| pristine r382 reference | `~/llama-r382-ref` | `a3ca9de0a` (do not modify) |
| rung trees (20 ×, 346 MB) | `~/.cache/rdna-boosts/t7/rungs/` | regenerated in **~3 s** by `chain_build.py` |
| the cut's 19 exported patches | `~/.cache/rdna-boosts/t7/cutpatches/` | `git format-patch c5a8c66..t7-chain` |
| the apply proof (a tree the patches were `git am`-ed into) | `~/.cache/rdna-boosts/t7/amtest/` | rebuilt in ~30 s |
| gate logs / text arms from this campaign | `~/.cache/rdna-boosts/t7/*.log` | — |

**Nothing durable goes in `/tmp`** — it is tmpfs here (RAM, taken from the page cache the models need, and gone on
reboot). `chain_build.py` refuses a tmpfs `--out` unless `ALLOW_TMPFS_OUT=1`.

Build: `cd ~/llama-restructure && ~/bin/build-llama-rocm`. **Never** open `~/llama.cpp` or `~/llama-scratch`.

Reproduce the whole chain from nothing:

```bash
cd ~/llama-cpp-rdna-boosts/wip/patch-restructure/INVENTORY-tools
python3 chain.py       --tree ~/llama-restructure --base 919794500 --tip t7-restructured   # ~10 s, writes owner.tsv/del.tsv
python3 chain_build.py --tree ~/llama-restructure --base 919794500 --tip t7-restructured \
                       --owners owner.tsv --dels del.tsv                                   # proves both ends, writes the rungs
bash chain-cut.sh      --repo ~/llama-recut --rungs ~/.cache/rdna-boosts/t7/rungs --base-ref c5a8c66
cd ~/llama-recut && git format-patch --start-number 0 -o ~/.cache/rdna-boosts/t7/cutpatches c5a8c66..HEAD
```

## 3. NEXT: the Stage-3 tail's last 18 rows, then Stage 4

### 3a. The 18 rows (they are a review, not a rule)

`python3 ~/llama-cpp-rdna-boosts/scripts/check-block-closure.py --patches ~/.cache/rdna-boosts/t7/cutpatches
--allow /dev/null --max-violations 9999` prints them. All 18 are one of two shapes, and each has an obvious owner:

| rows | cluster | the fix |
|---|---|---|
| 8 | `pool_k` / `pool_v` — a delivery struct field in a 0012 header **and** a parameter name in `ggml.h`/`ggml.c`/`kv-pool.cu` | name reuse: either the checker's FIELD class gets the *parameter* exclusion one scope further (it already has it for locals and, since `bf501fc0`, for parameters — this is the residue of that) or the row is accepted as a reuse |
| 2 | `kq_mask_kvs_store`, `kq_mask_pos_2d` in `src/llama-context-mask.cpp` (0004 ← 0012) | the *declaration* in `llama-context.h` must sit with block 0004, its earliest reader |
| 5 | `n_start`, `cache_type_k_set/_v_set`, `mtp_vocab`, `n_min_adaptive` (0013 ← 0014) | the speculative family's fields belong to block **0013** (the MTP block that reads them), not to 0014 |
| 1 | `qsa_inps` (`src/models/qwen4exp.cpp`, 0007 ← 0012) | declaration → earliest reader (0007's qwen4exp is 0010's… check which block reads it first) |
| 1 | `n_concat` (`gdn-conv-store.cu`, 0005 ← 0011) | the fusion field's declaration → 0005 |
| 2 | `kv_pool_init_tables` (0012 ← 0014, in `llama-kv-cache.cpp` and `.h`) | declaration → 0014, or the `.h` declaration line moves to 0014 |
| 1 | HEADER: `ggml-cuda-gdn-arms.cuh` included from F1, created by 0005 | the `#include` line arrives with 0005 (R2(c)) — check why the include rule did not move it |

Each fix is **one line's owner** in `chain.py`'s map or a `BLOCK-MAP.tsv` row — then re-run the four commands above
(~25 s total), rebuild, and re-measure. **The tree must stay `585cce84…`**: only ownership moves.

### 3b. Then Stage 4 (the delivery mechanics), in order

1. **Subjects in the delivery's convention**: `rdna-boosts: block NNNN: <label>` (`BLOCKS.tsv` already holds the
   labels) so `make-patches.sh` names the files `NNNN-rdna-boosts-block-NN-<slug>.patch`.
2. **`scripts/make-patches.sh ~/llama-recut c5a8c66 t7-chain`** → `patches/` (this is the deliverable; the baseline
   arg is the *tree-equal* base commit, because `919794500` itself is not in `~/llama-recut`).
3. **`scripts/make-release.sh`** → `release.json` (never hand-edit a hash). `n_blocks` stays 18, `n_temporary` 1,
   `n_default` 19; `.tip` must be the value `apply-all.sh` prints.
4. **`scripts/check-rung-file-sets.py --rung NNNN`** per rung, then the whole set; a deliberate disappearance is a row
   in `patches/FILE-SET-RETIREMENTS.tsv` (the 24 deleted files and the 9 renames are the candidates).
5. **`scripts/validate-set.sh`**, then `BLOCK_CLOSURE_STRICT=1 scripts/validate-set.sh` — the acceptance form.
6. **`optional/0100`, `optional/0101`** re-cut against the new default tree (done; `beta/` is empty -- the
   two-arm server is `wip/prefill-decode-arms/` and is never applied).
7. **Build + the gate ladder at the tip** (`MANIFESTS.md` → Release gates), the reference `bin-r382-ref` arms, and
   `scripts/gate-prefill-logits.sh`.
8. **`patches/README.md`** per-block notes by layer; **`MANIFESTS.md`** gate list + the closure check; **`AGENTS.md`**
   block-numbering section (the layer numbering replaces the r288 note); **`INVARIANTS.md`** the facts; **TODO**
   #397 closed; then **T8** (move the campaign to `archive/work/` only when the follow-up re-base has consumed it).

## 4. Operating rules (non-negotiable)

* **Text/hash arms take NO `-lv`; census arms `-lv 4`; `-lv 3` is never correct.**
* **Pin `HIP_VISIBLE_DEVICES`**; `-t 8`; `ROCBLAS_USE_HIPBLASLT=0` on any fresh-process comparison;
  `MOE_EXPERT_HEATMAP=load` on a MoE arm; `llama-cli` always `--single-turn --no-display-prompt`; everything that can
  block inside `timeout`; never benchmark in parallel.
* **Nothing durable in `/tmp`** (see §2); gate bases live in `~/.cache/rdna-boosts/gates`.
* **`git status --short` before every `git add`** (a GPU fault writes a ~240 MB `gpucore.*.gpu`).
* **Never `git apply` the concatenated series**; never pass `EXTRA_CMAKE_FLAGS="-DCMAKE_HIP_FLAGS=…"` to
  `~/bin/build-llama-rocm`.
* **Gates need their binary envs pointed at the dev tree** (`LLAMA_CLI`, `LLAMA_SERVER`, `LLAMA_PPL`, `BIN`,
  `BUILD_DIR`) or they silently use `~/llama.cpp`.
* **Smallest instrument that answers the question**; say what it is; never let a command go silent.
* **A tag or a hash in a doc must be reachable**: this campaign already lost an hour to a doc naming an amended
  (dangling) commit — hence `t7-restructured` / `t7-chain`.

## 5. Engineering facts this campaign established (the `do not re-derive` list)

* **A block's commit is a set of `+` LINES, not a set of files.** Four measured later-block amendments live inside
  earlier blocks' function bodies (`seq_park` ← 0014, `plan_host_expert_placement` ← 0015, `mlock_ranges` ← 0009 and
  ← 0015). The TU split makes the *file* boundary honest; line-level attribution is the chain's real work.
* **`git diff -U0`'s `@@ -a,0 +b,c @@` inserts AFTER line a**, a created file's last line keeps its terminator, and
  **a mode-only change has no hunk at all**. Each of the three was a silent wrong chain, caught only by proving the
  tip: *152 files one line displaced* / 164-vs-165 bytes / `generate_cu_files.py` losing 100755. **The tip proof must
  reconstruct at the highest rung, never return the tip verbatim** (the vacuous version passed everything).
* **R2(c) is not a string match.** It is per line (`--fixpoint`: the line arrives with its callee's block, the latest
  when several) and must exclude *declaration* lines, or the two ownership rules oscillate (409 moves/round, forever).
* **`decl_name()` needs three shapes** — column-0 definition, indented member, header field — or `pool_k`/`pool_v`
  and `kv_pool_init_tables` stay with the block that *declares* them instead of the one that *reads* them.
* **A name in a parameter position is a reuse candidate, not a dependency** (the FIELD class's second precision rule;
  the first was `field_shaped` for locals).
* **The checker's own baseline was wrong in both directions**: 26 false rows (comments, strings, upstream symbols a
  block merely rewrites, local/parameter name reuse) and 9 real ones hidden by a context-line subtraction.
* `~/llama-r382-ref` remains the A/B partner, on **behaviour, not on tree**: the chain's tree equals the dev tree
  (`585cce84…`), while the reference's applied tree is `c1d8dbbb…` — the restructure's seam extraction is a real
  source-layout difference (25 files changed, 13 TUs added, 4909 of 4934 files byte-identical; measured
  2026-11-29).  `bin-r382-ref` still matches every text arm, KLD point and op matrix because the extraction is
  behaviour-preserving, which is the campaign's acceptance criterion (`ACCEPTANCE.md` §1) — never quote it as
  "same tree".

## 6. Numbers you will want without re-deriving them

Reference oracle: 4B 1-GPU `-sm layer` **`1c5d32ac537d`** · 4B 3-GPU `-sm tensor` **`1c5d32ac537d`** · 35B-A3B
2-GPU prose **`923e256a18a4`** · GDN (Flash-Next, 3 GPU) `ac335ab63982` · host-expert `-ncmoe 48` `923e256a18a4` ·
KLD **`0.000000 / 100.000 %`** · `MUL_MAT_ID` **1077/1077** · `FLASH_ATTN_EXT` **7581/7581** · layer closure **66** ·
seam anchors **58/58** · closure: **r382 = 32**, **the cut = 18**, target **0 + the one allowlist row** ·
dev/chain tree **`585cce84e79bb0f5fb68dfd9da4fc8d64f0f4f55`** · base tree **`916941663346eb86004bed77f74e90fcf9c43126`**.
