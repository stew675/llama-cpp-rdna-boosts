# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this
file is stale — fix it before starting.

---

## 0. The one-line state

**HOP-1 through HOP-9 are CLOSED.**  HOP-8's required re-cut is done (`patches/` + `release.json` describe the union
tree at base `c59af87cb`, 19 default patches, tree `e5fa872a`, staged cut `r444`); **HOP-9 carried 24 more upstream
commits with no re-cut and touched neither `patches/` nor `release.json`.**  The delivery repo is updated as the climb
proceeds (the ladder's practice); the **tag, the fork refresh and the container publish** wait for the end of the
re-base.  The next hop is **HOP-10** (`230c2d5d6..7258196bf`, 20 commits) — **the spine hop that decides `D203`**.

---

## 1. Where the climb is

| | |
|---|---|
| **campaign** | `wip/upstream-rebase-261206/` — re-base onto the 2026-12-06 snapshot |
| **the cut** | `r444` (2026-12-06, staged), base `c59af87cb` (tree `5938a94de3`), tip **`dcbe46b7a`** (the deterministic `apply-all` value), tree **`e5fa872a`** |
| default set | **19 patches** = 18 official `0000`-`0017` + the temporary `0300`; `0301` **retired** (D201) |
| optional artifacts | both re-cut on the r444 tree: `0100` sha `68fb919b2fe6…` tree `9a03eed7a1…`, `0101` sha `d4883da1b247…` tree `0932589633…`, cumulative `1e4ea5aef73c…` |
| **last closed hop** | **HOP-9** — 24 commits carried, tree `0212e704`, ladder green, guard PASS |
| **hop in flight** | none |
| **next action** | **HOP-10**: `wip/upstream-rebase-261206/tools/hop.sh c59af87cb..` **NO** — the range is `230c2d5d6..7258196bf` in git's sense *plus its first commit*, i.e. run it as **`hop.sh 230c2d5d6~1..7258196bf`** (see the `hop.sh` note below) |
| **carry tip / tree** | **`bdaf8fd18`** / **`0212e70457153df734e909131c880326324bc8bf`** |
| **upstream anchor** | `rebase-261206/up` = **`230c2d5d6`**; the **snapshot is still pinned at `8e821c729`** (re-check `git -C ~/llama.cpp rev-parse origin/master` and do **not** chase it, T-42) |
| **commits carried so far** | **137 of 169** (`HOP-PLAN.tsv` rows 1-137; the climb now stands at `230c2d5d6`) — 24 of them carried by HOP-9; the remaining 32 are HOP-10 (20) and HOP-11 (12) |
| **coherence reference** | 4B Q8_0, 3 GPU `-sm tensor`, `--seed 42 --temp 0`, no `-lv` → **`sha=1c5d32ac537d`** (identical on 1 GPU; 9B Q8_0 1-GPU cross-arch = **`aa6691ba9089`**) — **no hop has moved it**, HOP-9 included |

> **`hop.sh`'s range is EXCLUSIVE of its first commit** (`git rev-list --reverse "$RANGE"`).  HOP-9's brief said
> `a4e5552db..230c2d5d6` "the 24 commits, inclusive" — that range is **23** and silently omits #114.  The exact form
> for a hop whose first commit is `F` and last is `L` is **`F~1..L`** (HOP-9 ran `c59af87cb..230c2d5d6` = 24, because
> `a4e5552db~1 == c59af87cb`).  Always check with `git rev-list --count <range>` before carrying.

**Policy: the gate ladder runs at the END OF EVERY HOP** (`PROCEDURE.md` §5.1, `DECISIONS.md` D204).  Every PASS is
recorded against the TREE with `scripts/gate-evidence.sh record --tree <tree>`; `show --tree 0212e704` lists what
HOP-9 owns.

---

## 2. What HOP-9 established (do not re-derive)

1. **A non-structural hop touches neither `patches/` nor `release.json`** — no re-cut, no `validate-set.sh` owed.  The
   hop's product is the carry tip (`bdaf8fd18`, tree `0212e704`).
2. **The union shape for `server-context.cpp`'s mtmd prompt path**: upstream's `chat_session.has_template()` →
   `process_mtmd_chat_prompt` branch **first**, then block `0000`'s `res_type != NONE && prompt.is_string()` branch
   (comment verbatim), and in `handle_count_tokens` upstream's chat-prompt call **behind block `0000`'s
   `!json_is_array_of_numbers(prompt)` guard**.  The delivery's `prompt.is_string()` throw is gone because upstream
   deleted its own line (`process_mtmd_chat_prompt` takes the session, not a prompt string).
3. **`preserve.py`'s figures move by 0 on a clean hop**: 7 709 / 1 168 / 13 / 171 / 529, `added 0`, `LOST 0`.
4. **T-3's left side is the delivery SET at ITS OWN BASE** — `git diff c59af87cb rebase-261206/det`, **not** the
   campaign's original fork point `81a22ceb7`.  Measuring from `81a22ceb7` folds upstream's 113 commits into the
   delivery's side and reads **569 spurious DIFFERS** (measured, HOP-9); from the set's own base it reads **1 409
   identical / 1 DIFFERS**.
5. **`gate-prefill-fairness.sh`'s `share split` arm is a ~40 % COIN FLIP** — it reads a FALSE `10/13`
   (worst 129.00) on 4 of 9 full-gate runs on the HOP-9 tree and 3 of 8 on the HOP-8 tree, i.e. independently of
   the tree.  It is a **pre-existing gate defect**, recorded (as prose, never rowed) in
   `archive/worklog/WORKLOG-20261128.md` with the same numbers.  Mechanism and the two candidate fixes: `TODO` **#450**, `DECISIONS.md`
   **D206 (OPEN)**.  **The seven other arms of that gate are green.**  Do not "fix forward" a green tree for it, and
   do not `--record` anything to clear it.
6. **`check-offline-tests.sh` is RED on this tree for one reason only** — upstream's `test-quant-type-selection` vs
   block 03's MXFP4_MOE selection (`TODO` **#414**, pre-existing since r400, deliberately unregenerated).  The
   delivery's five tests pass; the four other reds are environment exemptions (git-lfs, jinja2, torch).
7. **`check-fused-probe-splits`' fixture ladder still aborts** (`TODO` **#444**): all 7 real-model arms pass, the 9
   fixture arches abort in `ggml_cuda_pool_vmm::free`.  Record it `REPORTED`, never `PASS`.
8. **`check-gpu-faults.sh` without `--since` reads the WHOLE journal** and will report old page faults; the gates pass
   `--since`, and a hand check must too (`--since "6 hours ago"` was clean for HOP-9).

---

## 3. This session's steps (HOP-10 — the spine hop, `D203`)

```bash
cd ~/llama.cpp
git status                                     # MUST be clean; no CHERRY_PICK_HEAD / MERGE_HEAD / hop-range
git rev-parse rebase-261206/carry              # bdaf8fd18 (tree 0212e704)
git rev-parse origin/master                    # must still be 8e821c729 (T-42)

# 1. the hop's upstream point + the carry branch
git branch -f rebase-261206/up 7258196bf        # HOP-PLAN.tsv row 157
git checkout -B rebase-261206/carry bdaf8fd18
git merge-tree --write-tree --name-only rebase-261206/carry 7258196bf | head -30   # size it FIRST
git rev-list --count 230c2d5d6..7258196bf       # confirm 20 (the brief will say 20)
wip/upstream-rebase-261206/tools/hop.sh 230c2d5d6~1..7258196bf                    # 20 commits, F~1..L
```

HOP-10's watch list (`HOP-PLAN.md` → HOP-10, `TRAPS.md`) — **this hop decides D203** and is the first spine hop since
HOP-8:

| # | commit | what to watch | owed after |
|---|---|---|---|
| #138 | `a105b1924` qwen4exp MTP `eh_proj` as ONE matmul | **D203 item 1** — adopt-and-measure; the burden is on keeping the old `n_tokens`-matmuls form, and the measurement is a **decode A/B** on Qwen4-35B-A3B | `benchmarks/` record |
| #139 | `0a069810e` normalise the MTP hidden input over full `hc*n_embd` | **D203 item 2** — adopt, then the **MTP four-axis protocol** (acceptance must move in the expected direction, target text must not) | `benchmarks/mtp-adaptive-methodology.md` |
| #141 | `8f50b1db9` CUDA few-row MMQ for F8_E4M3 | the F8 class: keep the delivery's reachability proof, do not reintroduce a never-reachable tile instance (`INVARIANTS.md` r442, `TODO` #403) | `test-backend-ops -o MUL_MAT -p type_a=f8_e4m3` |
| #143 | `04b24aa53` qwen35 d2t draft-vocabulary trim | a **new speculator capability** on `qwen35.cpp`/`qwen35moe.cpp` (block `0012`); it changes the draft vocabulary width → `gate-spec-width-band.sh` **and** `gate-spec-reuse-window.sh` | |
| #146 | `4066b9d40` Gemma 4 assistant heads + shared target KV for `-sm tensor` | placement in `llama_model::layer_weights()` — **`gate-loop-layer-split.sh` (gate 55) on two devices**; the delivery's `0300` relaxed-tensor mode is a *different* split mode and must not be rewritten | gate 55 |
| #148 | `fda623ac3` HIP Vega20 MMVQ→MMQ row | inert here (Vega20 is not in `GGML_CUDA_DEVICE_ARCHES`); add for consistency, do not perturb the RDNA rows | the arch-band row check |
| #149 | `db7654fe6` control vectors in qwen4exp | union | |

Then the ladder (`PROCEDURE.md` §5.1): coherence (must read `1c5d32ac537d`), `gate-prefill-logits.sh` at the canonical
point against the **existing** base (never `--record` to clear a red arm), `test-backend-ops -o FLASH_ATTN_EXT`, the
spine gates above, `check-gpu-faults.sh --since <window>` on every log, and `gate-evidence.sh record` per PASS.
**Cross-arch** (bundle `--not 90075cb0a`, fetch on fingon/halo as `hop10-check`, **start both builds in parallel**,
9B Q8_0 1 GPU must read `aa6691ba9089`) if a kernel an RDNA3_0/RDNA3_5 row selects is touched — #141/#148 are HIP band
rows, so expect it.

**Record** (`PROCEDURE.md` §7): `gate-evidence.sh record` rows → `LEDGER.md` row → rewrite this file →
`DECISIONS.md` (`D203` closes here, or is re-opened with the measurement) → `TODO.md` for an owed arm → `WORKLOG.md`
entry → commit and push the delivery repo → `~/llama.cpp` clean.

---

## 4. Open decisions (blocking)

**`D206` is OPEN but NOT blocking the climb** — it is a release-gate criterion question (`TODO` #450, the
`share split` arm), and the maintainer decides it; it does not stop HOP-10.

**`D203` is DECIDED in method, OWED in measurement, and HOP-10 is where it is paid**: the two qwen4exp commits are
adopted-or-refuted **on merit**, measured.  Nothing else is open.

---

## 5. Owed, not blocking

| what | when | where |
|---|---|---|
| **`TODO` #450** — the `share split` check's false `10/13` (a capped tail step is counted "uneven"); two candidate fixes written down | `D206` decision; then the re-entry: 3/3 PASS over 10 runs with a `FAIR=0` control that must still fail | `TODO.md` #450, `DECISIONS.md` D206 |
| **`TODO` #449** — the per-hop ladder needs a **model-load arm** when a `supports_op` narrowing lands | next `supports_op` narrowing / the ladder's next revision | `TODO.md`, `WORKLOG.md` 261206.020 |
| **`TODO` #444** — the `test-llama-archs` fixture abort keeps `gate-fused-probe-splits.sh` at `REPORTED` | before any release that needs that gate green | `TODO.md` |
| **`TODO` #414** — `test-quant-type-selection` vs block 03's MXFP4_MOE selection (the only red in gate 49) | a decision, then a regenerate-or-fix | `TODO.md` |
| **`TODO` #446** — the mask-less many-query FA arm has a mechanism proof and a 4.4-4.6× op-level win but **no numeric arm** | before anything is claimed about that launch's arithmetic | `TODO.md` |
| **`TODO` #445** — the qwen4exp PLE conv: op-level A/B of the folded kernel vs upstream's `im2col` form | a follow-up campaign (parked by D205) | `TODO.md` |
| **`TODO` #443** — `gate-arch-variants.sh` re-buy at the next major checkpoint | next major checkpoint | `TODO.md` |
| **a dense Qwen4 smoke run** | whenever a dense Qwen4 file appears | `patches/README.md` `0010` |
| nothing release-shaped is owed at this point | the tag, the fork refresh and the container publish happen once the **whole** re-base is complete and tested | `AGENTS.md` → Pushing policy |

---

## 6. State left behind (2026-12-07, end of HOP-9)

| | |
|---|---|
| `~/llama.cpp` branch | **`rebase-261206/carry`** at **`bdaf8fd18`** (tree `0212e704`), working tree **clean**, no cherry-pick / merge / `hop-range` |
| other branches | `rebase-261206/up` (**`230c2d5d6`**), `rebase-261206/set` (`8b7c9637b`, tree `e5fa872a` — the r444 block chain), `rebase-261206/det` (`dcbe46b7a` = the deterministic apply-all chain), `opt-*` and `r443-*` as before |
| build | `~/llama.cpp/build-rocm` = tree `0212e704` (`all`, ROCm 10.2.0-gfx120X, warm); `~/llama-scratch/build-rocm` = **`c63741289`** (the HOP-8 tree, built for the attribution), `~/llama-scratch/build-tests-hop9` = a CPU-only test build; `~/llama-scratch/build-rocm-optional` / `-mixedkv` = the optional trees (`1e4ea5ae`), unchanged |
| remote boxes' state | `fingon`/`halo` are on **`hop8-check`** = `7f21fda46` (tree `e5fa872a`) with `build-rocm` built there.  HOP-9 ran **no** cross-arch arm (nothing an RDNA3_0/RDNA3_5 row selects was touched), so they were not refreshed |
| delivery repo | cut `r444` (tree `e5fa872a`, tip `dcbe46b7a`), 19 default + 2 optional; records for HOP-9 committed (this session) |
| evidence on `0212e704` | `coherence`, `gate-prefill-logits`, `fa-opmatrix`, `gate-kv-admit`, `gate-prefill-fairness`, `gate-park-idle-slots`, `gate-spec-width-band`, `gate-glu-inplace`, `check-gen-docs`, `check-gpu-faults` (PASS) + `gate-fused-probe-splits`, `check-offline-tests` (REPORTED) |

**Traps this session paid for — do not re-pay them:**

* **`hop.sh`'s range excludes its first commit** — `a4e5552db..230c2d5d6` is 23 commits and drops #114.  Use `F~1..L`
  and check the count first.
* **T-3's `base` must be the delivery set's own base** (`c59af87cb`), never the campaign's fork point, or the left
  side carries 113 commits of upstream and reads 569 spurious DIFFERS.
* **A gate that flips is not a hop's regression until the PREVIOUS tree also flips** — build the previous carry tip in
  `~/llama-scratch` (`scratch-tree.sh state <tip>`) and A/B the *gate*, not a reading.  `WIPE the scratch build dir's
  CMake cache when the tree moves*: the HOP-8 build refused to configure because the cache still said
  `GGML_CUDA_FA_QUANTS=q4_1-q4_1` (a retired K/V type).
* **A finding recorded as prose is a finding lost.**  The r377 session left the `share split` flake as "open finding,
  not filed as a TODO"; it needed eighteen more days and a fresh re-base to be re-found.  File the handle.
* **`check-gpu-faults.sh` without `--since` reads the whole journal** and reports pre-session faults as if they were
  this run's.

---

## 7. Session log of this campaign

| session | hops | outcome |
|---|---|---|
| 2026-12-06 | HOP-0 | campaign opened; baseline measured and guarded; HOP-1 staged |
| 2026-12-06 | (r443, not a hop) | the delivery re-cut at `90075cb0a`: the FA instance retirement + the `0101` fix + the `q4_1`/`q5_0` retirement; HOP-0 re-taken there |
| 2026-12-06 | (r443 debt, not a hop) | r443's owed 7-arm ladder run and green (coherence reference `1c5d32ac537d`); the ladder found the optional `0101` artifact UNRUNNABLE and it was re-cut; gate 47 PASS, `gate-mixed-kv.sh` 12/12 |
| 2026-12-06 | **HOP-1** | **21 commits carried, tree `1318610e`.** One conflict (`ggml-backend-reg.cpp`, HRX #32700) as a pure **union**; T-3 13/13 identical; guard PASS; coherence `1c5d32ac537d`; ladder 7/7 green. Tool fix: `hop.sh --continue`. |
| 2026-12-06 | **HOP-2** | **10 commits carried, tree `19e6d743f`.** 3 unions, **1 DECLINED (`7dca4a8da`, D205)**; T-3 20/24 identical, 0 delivery lines missing; guard PASS; ladder green; cross-arch `aa6691ba9089`. Findings: `TODO` #444, #445. 31 of 169. |
| 2026-12-06 | **HOP-3** | **13 commits carried, tree `07dd92378`.** 2 unions (`server-context.cpp`, `unary.cu`); guard PASS; ladder green — FA `7754/7754`, unary `281/281`, `gate-mmb-hc16` PASS on `halo`, cross-arch `aa6691ba9089`. Finding: **T-74** (a resolution dropped the HC16 block; the per-line check caught it). 44 of 169. |
| 2026-12-06 | **HOP-4** | **9 commits carried, tree `2cce521b5`.** 3 unions (the AMD WMMA guard keeps `DKQ > 576` and takes upstream's `ncols2 == 1` relaxation; the mask-less many-query MMA branch; upstream's Pascal DP4A mmvq row appended). Guard PASS; ladder green; the dispatch's op-level A/B reads 4.39× (hs=72) and 4.60× (hs=40). `TODO` #446 owed. 53 of 169. |
| 2026-12-06 | **HOP-5** | **13 commits carried, tree `4abad34d7`.** 3 resolved commits, **all union**, and one **delivery-wins constant** (`RPC_PROTO_PATCH_VERSION` 12). Guard PASS; T-3 51/62 identical, all 11 graded at 0; coherence `1c5d32ac537d`; prefill KLD `0.000000`/`100 %`; FA `7754/7754`; **width probe `RS=0` maxdiff 0**; MUL_MAT/ID/GET_ROWS matrices green; shlib 16/16; `gate-ckpt-reuse` PASS; cross-arch `aa6691ba9089`. #447 issued then RETRACTED. 66 of 169. |
| 2026-12-06 | **HOP-6** | **17 commits carried, tree `34294d7e`** — 4 commits / 7 hunks resolved, **all union**; the `fusion.cu` modify/delete ported. Guard PASS; T-3 56/69 identical with 10 named re-expressions; coherence `1c5d32ac537d`; prefill KLD `0.000000`; `SHORT_CONV` 82/82; shlib 16/16. **FA 7739/7754 → held open and FIXED** (`1f2a5241f` + `f824199cb`, #448) → **7754/7754**, `mask_heads=[248]` 44/44. cross-arch `aa6691ba9089`; **7/7 PASS on `34294d7e`. 83 of 169.** |
| 2026-12-06 | **HOP-7** | **19 commits carried, tree `496f0abfd`** — 2 conflicts, **both union**. Guard PASS; T-3 15/73 DIFFERS, only 6 named `inkling2.cu` re-expressions; coherence `1c5d32ac537d`; KLD `0.000000`/`100 %`; FA `7754/7754`; `gate-inkling-decode` PASS; cross-arch `aa6691ba9089`; faults clean. **Found a HOP-6 regression**: `3fcb10c06` (#33190) made the F16 `ple_conv1d.weight` unplaceable, so Qwen4 would not load; fixed as `5ca14aabb`, `gate-ple-conv` PASS. `TODO` #449. **7/7 PASS on `496f0abfd`. 102 of 169.** |
| 2026-12-06 | **HOP-8** | **10 carried + `74e7f4465` skipped (already in the tree via `0301`), tree `e5fa872a`.** Guard PASS with one D201-accounted phantom; T-3 0 new delivery-side misses; coherence `1c5d32ac537d`; KLD `0.000000`/`100 %`; FA `7754/7754`; `gate-ple-conv` PASS; **Qwen4 loads and generates `791f304ef947`**; faults clean. **169 of 169.** |
| 2026-12-06 | **HOP-8's REQUIRED re-cut** | **DONE — the campaign's structural stop is passed.**  `0301` retired (D201), 13 carry-chain deltas folded back into their blocks, **the 19-block set at `c59af87cb` reproduces tree `e5fa872a` exactly** (deterministic tip `dcbe46b7a`); `validate-set` green, rung file-sets 0 unexplained, credit green, gen-docs green, shlib 24/24, gate 47, gate-mixed-kv via its own `--build`, cross-arch `aa6691ba9089`, `all` build green. |
| 2026-12-07 | **HOP-9** | **24 commits carried, tree `0212e704`** — 23 silent, **1 union** (`server-context.cpp`, 2 hunks); guard PASS (7 709 / 1 168 / 13 / 171 / 529, 0 LOST, 0 added); T-3 **1 409 identical / 1 DIFFERS, 0 delivery lines lost**; coherence `1c5d32ac537d`; KLD `0.000000`/`100 %`; FA **23262/23262** (3 backends); `gate-kv-admit`, `gate-park-idle-slots`, `gate-spec-width-band`, `gate-glu-inplace`, gen-docs, faults **PASS**; `gate-fused-probe-splits` + `check-offline-tests` **REPORTED** (`TODO` #444 / #414).  **Finding: `gate-prefill-fairness.sh`'s `share split` arm reads a FALSE 10/13 — a pre-existing gate defect (the same numbers as 2026-11-28), attributed on both trees → `TODO` #450, `D206` OPEN.**  No re-cut, `patches/`+`release.json` untouched. |
