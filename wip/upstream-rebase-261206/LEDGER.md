# LEDGER — one row per hop

The record of the climb. A hop is closed only when its row is complete (`PROCEDURE.md` §8).

**Policy (the maintainer's direction, 2026-12-06): the gate ladder runs at the end of EVERY hop,
starting at the end of HOP-1** -- see `PROCEDURE.md` §5.1.  Every PASS is recorded against the TREE
(`scripts/gate-evidence.sh record --tree <tree>`), so a later release re-runs only what the tree owes.

**Columns.** `guard` = `preserve.py`'s verdict (`PASS` / `LOST:n`). `coherence` = the same-seed greedy text
hash versus the previous hop's tree, or `MOVED` + the gate that sanctioned the move. `re-cut` = `–` (the
hop was not a structural stop) / `set==carry` / a defect reference. `gates` = the spine gates this hop ran
(empty is only legal for a hop that touched no spine area).

| hop | carry range | commits | carry tree | guard | build | coherence | re-cut | gates | status |
|---|---|---|---|---|---|---|---|---|---|
| **HOP-0** | baseline `90075cb0a` (r443) | – | `947a2145` | PASS (baseline) | warm | reference | – | – | **DONE** 2026-12-06 |
| **HOP-1** | `81a22ceb7..e89795bf7` | 21 | `1318610e` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-0 | – (no re-cut) | per-hop ladder **7/7 green** (see §HOP-1) | **DONE** 2026-12-06 |
| **HOP-2** | `e89795bf7..8f24c2288` | 10 | `19e6d743f` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-1 | – (no re-cut) | per-hop ladder **green** + `gate-fused-probe-splits` REPORTED (fixture ladder pre-existing, `TODO` #444); D205 opened and decided | **DONE** 2026-12-06 |
| **HOP-3** | `8f24c2288..6d0716cff` | 13 | `07dd92378` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-2 | – (no re-cut) | per-hop ladder **green** (`gate-fused-probe-splits` REPORTED, fixtures = `TODO` #444); `gate-mmb-hc16` on halo | **DONE** 2026-12-06 |
| **HOP-4** | `6d0716cff..92f76e5c5` | 9 | `2cce521b5` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-3 | **deferred by the maintainer's ruling (2026-12-06): carry-only, the re-cut moves to HOP-8** | the maskless-MMA dispatch: op-level A/B **4.4-4.6x**, census, FA matrix, cross-arch; `TODO` #446 owes the numeric arm | **DONE** 2026-12-06 |
| **HOP-5** | `92f76e5c5..800ae7e23` | 13 | `4abad34d7` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-4 | – (no re-cut) | per-hop ladder **green** (12 PASS rows on the tree); the NVFP4 few-row rows are **unreachable on gfx1201**, proved by a width probe at maxdiff 0; #447 issued then RETRACTED (RPC is upstream's code) | **DONE** 2026-12-06 |
| **HOP-6** | `800ae7e23..ee4671584` | 17 (+2 delivery fixes `1f2a5241f`, `f824199cb`) | `34294d7e` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-5 | – (no re-cut) | per-hop ladder **7/7 PASS on tree `34294d7e`**: FA matrix **7754/7754** after fixing the multi-head-mask skip (#448, found here and fixed on the maintainer's call), `SHORT_CONV` 82/82, prefill KLD `0.000000`, cross-arch `aa6691ba9089` | **DONE** 2026-12-06 |
| **HOP-7** | `ee4671584..45b896262` | 19 (+1 delivery fix `5ca14aabb`) | `496f0abfd` | PASS | ok (`all`) | `1c5d32ac537d` == HOP-6 | **– (the `checkpoint` flag is DECLINED by ruling, 2026-12-06: carry-only through HOP-8, `WORKLOG.md` 261206.019)** | per-hop ladder **7/7 PASS on tree `496f0abfd`**; `gate-ple-conv` needed the HOP-6 load break fixed (`5ca14aabb`) | **DONE** 2026-12-06 |
| **HOP-8** | `45b896262..c59af87cb` | 11 (10 carried + `74e7f4465` already-in-tree) | `e5fa872a` | **PASS with one D201-accounted phantom** (the qwen4 jinja template is now upstream's, not delivery-added) | ok (`all`) | `1c5d32ac537d` == HOP-7 | **DONE: `set==carry` — the 19-block set at `c59af87cb` reproduces tree `e5fa872a` exactly (deterministic tip `dcbe46b7a`)** | ladder green on `e5fa872a` (coherence, KLD `0.000000`, FA `7754/7754`, `gate-ple-conv` PASS, **Qwen4 loads/generates `791f304ef947`**, faults) + the re-cut's obligations (`validate-set` 19/19, rung file-sets 0 unexplained, credit, gen-docs, shlib 24/24, gate 47, cross-arch `aa6691ba9089`, build) | **DONE** 2026-12-06 |
| **HOP-9** | `c59af87cb..230c2d5d6` | 24 | `0212e704` | PASS (7 709 / 1 168 / 13 / 171 / 529, 0 LOST, 0 added) | ok (`all`) | `1c5d32ac537d` == HOP-8 | – (no re-cut; `patches/` and `release.json` untouched) | per-hop ladder on `0212e704`: coherence, KLD `0.000000`/`100 %`, FA `23262/23262` (3 backends), `gate-kv-admit`, `gate-prefill-fairness` (its `share split` arm fails ~40 % of runs on BOTH trees = the pre-existing gate defect, `TODO` #450), `gate-park-idle-slots`, `gate-spec-width-band`, `gate-glu-inplace`, `gate-fused-probe-splits` REPORTED (`TODO` #444), `check-offline-tests` REPORTED (`TODO` #414), gen-docs, faults | **DONE** 2026-12-07 |
| **HOP-10** | `230c2d5d6..7258196bf` | 20 (+3 carry fixes: `8ac6de4ca`, `492e9d617`, `3dc6cf975`) | `f3020c1f` | PASS (7 709 / 1 168 / 13 / 171 / 529 ... but the CLI-option surface DROPS to 12 by D207's retirement, accepted) | ok (`all`) | `1c5d32ac537d` == HOP-9 | – (no re-cut; `patches/`+`release.json` untouched) | ladder on `77b04eb8`: coherence, KLD `0.000000`/`100 %`, FA + F8 MUL_MAT 4/4, MTP four-axis (R/P/C/K), `gate-spec-width-band` x1.252, `gate-spec-reuse-window`, `gate-loop-layer-split` (NGPU=2), gen-docs, cross-arch `aa6691ba9089`, `check-offline-tests` REPORTED (`TODO` #414), faults | **DONE** 2026-12-07 |
| **HOP-11** | `7258196bf..8e821c729` | 12 (+2 carry fixes: `5d6301bcb`, `870d4521e`) | `ab818602b` | PASS (7 709 / 1 167 / 12 / 171 / 529, 0 LOST, 0 added; the three lost-surface classes are D207's, accepted) | ok (`all`) | `1c5d32ac537d` == HOP-10 | **NOT RUN — CARRIED, NOT CLOSED: the re-cut was started and cleanly aborted (`git am --abort`, no half-merge).  `TODO` #452, entry point + the block-0000/0012 finding in the section below** | per-hop ladder on `ab818602b`: coherence, KLD `0.000000`/`100 %`, `gate-gather-mask` 10/10, `MUL_MAT_ID` **1506/1506** direct arm (+ REPORTED on the capture arm, `TODO` #453), **FA 7760/7760**, **F8 `MUL_MAT` 132/132**, **`ADD_ID` 73/73**, gen-docs, shlib 24/24, cross-arch `aa6691ba9089`, faults clean | **CARRIED** 2026-12-07 |

---

## HOP-0 — baseline, verified 2026-12-06 (re-taken at **r443**, `90075cb0a`)

> **Re-taken at r443.**  The campaign was opened against r442 (`97fade180`, tree `8c3e722fa`), and r443 landed the
> same day (`WORKLOG.md` 261206.009): the FA instance set is now exactly what the dispatcher can select, which removed
> **876 instances the guard had been reporting as unreachable dead weight** and retired the `q4_1`/`q5_0` K/V types.
> The ladder therefore starts from **`90075cb0a`** (tree `947a2145`), not `97fade180`.  The row below is the r443
> state; the `97fade180` figures are kept only in the WORKLOG entry and in this note.
>
> **The guard baseline is now clean of that class:** re-running `preserve.py` at r443 no longer prints the
> "876 UNREACHABLE" block, so a future `LOST` line is a real loss rather than noise.


**No upstream code carried.** This row exists so every later hop has a reference point for the guard,
the coherence hash and the build.

| item | value |
|---|---|
| delivery release | `v18-81a22ceb7-r442` |
| delivery base / tip / tree | `81a22ceb7` / `97fade180` / `8c3e722fa3b52c6e08f4790977624210de7faf90` |
| blocks | 20 default = 18 official (`0000`–`0017`) + `0300` + `0301`; optional `0100`, `0101` |
| new upstream snapshot | `8e821c729` (`origin/master`, 2026-12-06) |
| delta to carry | 169 commits, 824 files, +146 547 / −74 554 |
| wholesale-merge conflicts | 28 content + 1 modify/delete (`ggml/src/ggml-cuda/fusion.cu`) |
| `~/llama.cpp` at open | branch `rdna-boosts`, tip `97fade180`, working tree **clean** |

**Guard baseline, re-measured at r443** (`preserve.py --before 81a22ceb7 90075cb0a --after 81a22ceb7
90075cb0a`, exit 0):

| surface | r443 (use this) | r442 (superseded) |
|---|---|---|
| FA quant instances | **7 709** | 13 697 |
| files the delivery adds | **1 169** | 1 952 |
| CLI options added | 13 | 13 |
| `#define` names added | 171 | 171 |
| environment variables read | 529 | 529 |

The drop is r443's own work: 876 unselectable tile instances plus the `q4_1`/`q5_0` pairs across all four
families.  **The "UNREACHABLE dead weight" block the guard used to print (876 tile instances) no longer
appears** — that is the point of having done it before climbing.

**Pre-existing dead weight reported by the guard: 876 FA tile instances** (`tile:dkq112-dv112:bf16:f16`
class) that are unreachable at *every* point — never connected before or after. They are **not** a loss
and this campaign does not owe them, but they cost compile time and prove nothing. Candidate for a
cleanup at a later release: `TODO` row to be opened if the maintainer wants it.

**Branches created at open** (`~/llama.cpp`, all local):

```
rebase-261206/carry  ->  97fade180   the delivery tip; the ladder climbs this
rebase-261206/up     ->  81a22ceb7    the old base at open
```

**HOP-1 was then staged** (`PROCEDURE.md` §2): `rebase-261206/up` moved to HOP-1's last upstream commit
`e89795bf7`, `rebase-261206/carry` checked out (same tree as `rdna-boosts`, so nothing changed on disk),
and `tools/hop.sh --dry 81a22ceb7..e89795bf7` verified: **21 commits resolve, no dirty-tree refusal, no
range refusal.** The carry itself has not been run — that is the next session's first action.
`~/llama.cpp` is left on branch `rebase-261206/carry` at `97fade180`.

**Baseline coherence hash** (the per-hop comparison point), recorded with
`scripts/extract-generated.py`:

```
HIP_VISIBLE_DEVICES=0,1,2 ./build/bin/llama-cli \
  -m /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf \
  -ngl 99 -sm tensor -mg 0 -p "The capital of France is" -n 20 \
  --seed 42 --temp 0 --no-display-prompt --single-turn
```

| field | value |
|---|---|
| text sha256 | **`1c5d32ac537d`** (100 chars) — first measured 2026-12-06; identical on 1 GPU and 3 GPU `-sm tensor` |
| device count / split | 3 GPU, `-sm tensor` |

---

## r443 gate debt — **CLOSED 2026-12-06** (run before HOP-1 was carried, as required)

> **Every arm is green**, on tree `947a2145` and on the optional tree `f036207f`, and each PASS is recorded with
> `scripts/gate-evidence.sh` (`show --tree 947a2145…`).  The run record, with the commands, the numbers and the two
> tooling corrections the ladder forced, is [`work/r443-ladder/LADDER.md`](work/r443-ladder/LADDER.md); the
> artifact defect the ladder found is [`work/r443-ladder/FINDING-0101-tile-tus.md`](work/r443-ladder/FINDING-0101-tile-tus.md).
>
> **New reference for every later hop:** 4B Q8_0, 3 GPU `-sm tensor`, `--seed 42 --temp 0` → **`sha=1c5d32ac537d`**
> (identical on 1 GPU; the 9B 1-GPU cross-arch arm reads `aa6691ba9089` on all three archs).
>
> **Arm 4 needed a real fix, not a rerun:** the shipped `0101` cut linked a `libggml-hip` with ten undefined
> `ggml_cuda_flash_attn_ext_tile_case<…>` symbols (a TU name the CMake glob never matched, and head 256 only where
> the dispatcher names twelve), so its gate could not run at all.  Re-cut (`0551cc12ae57…`, tree alone
> `88f28be5…`, cumulative `f036207f…`), gate 47 PASS, `gate-mixed-kv.sh` **12/12**.  The default tree did **not**
> move.
>
> **Two record/tooling corrections:** the 27B `UD-IQ3_S` `kv=q8_0 ub=1` prefill-logit base was renamed to its
> `-ch2` stem (it predates the chunk tag; **no `--record`** was run), and `gate-mixed-kv.sh` / `scripts/README.md` /
> `MANIFESTS.md` stopped naming the retired `q5_0` mixed V type.  **`TODO` #442** records the hole that hid the
> artifact defect: gate 47 builds the optional tree but never resolves its symbols.

## r443 gate debt — the original checklist (kept for the record)

`release.json` is `v18-81a22ceb7-r443` (tip `90075cb0a`, tree `947a2145`) and the set-level validator is
green, but **the hardware ladder was not run**, so r443 is **not tagged**.  These arms validate the tree the
climb starts from; run them **first**, so a later failure is attributable to a hop and not to r443.

Check each off here, and record its PASS against the **tree** with
`scripts/gate-evidence.sh record --tree 947a214520b899e70bb085fd06f68257e1643c6f --gate <name> --verdict PASS --note "..."`.

| # | arm | command | pass | verdict |
|---|---|---|---|---|
| 1 | **FA op matrix** | `~/llama.cpp/build-rocm/bin/test-backend-ops -o FLASH_ATTN_EXT` | every case passes vs the CPU reference.  This is the arm that matters most for r443: the **`q4_1` / `q5_0`** cases must still PASS (they take the F16 staging path — a support/fallback check, not a kernel), and the **`f8_e4m3`** cases must still PASS (served by vec/mma, since the tile family no longer has an f8 instance) | **PASS** `7721/7721` (771 staging, 7 f8_e4m3) |
| 2 | **prefill logits** | `./scripts/gate-prefill-logits.sh` | mean KLD <= 0.005 and same-top-p >= 98 % **against the existing base** in `~/.cache/rdna-boosts/gates`.  A by-construction-identical change should read **0.000000 / 100.000 %**.  **Never `--record` to clear it** | **PASS** `0.000000` / `100.000 %` |
| 3 | **padded GQA-6 fold** | `./scripts/gate-gqa6-fold.sh` | the fold fires by default and not in its kill-switch arm, both text arms identical, `FLASH_ATTN_EXT` at `hsk=256 nr23=[6,1]` in both, the decode-width `--kv q8_0 --ub 1` KLD point green, and **on RDNA4 the arm is refused (no census)** | **PASS** (refusal + `4/4` + both KLD arms `0.000000`) |
| 4 | **mixed K/V (the changed artifact)** | build the mixed config first, then `./scripts/gate-mixed-kv.sh` | see the note below — 0101 changed, so its arms must be re-read, not re-run blind | **FAIL on the r443 cut** (ten undefined tile-case symbols, `symbol lookup error` in arm 1) → **`0101` re-cut** → **PASS `12/12`** |
| 5 | **`q4_1` / `q5_0` staging text** | `HIP_VISIBLE_DEVICES=0 ./build/bin/llama-cli -m <4B> -ngl 99 -ctk q4_1 -ctv q4_1 -p "The capital of France is" -n 20 --seed 42 --temp 0 --no-display-prompt --single-turn`, and again with `q5_0` | coherent text, no abort, and the **`no FlashAttention tile kernel compiled ... converting K and V to f16`** warning in the log (that warning is the non-vacuity check — without it the arm proved nothing about the retired path).  No historical hash exists for these configs (they were never compiled by default), so the criteria are coherence + the warning + arm 1's numeric check | **PASS** (both `sha=1c5d32ac537d`, both warnings present at `-lv 2`) |
| 6 | **cross-arch text** | `ssh fingon` (gfx1100) and `ssh halo` (gfx1151) | the same coherence arm reads one text on each box; a per-arch difference must be the documented one.  Cheap and decisive: r443 removes instances, so any cross-arch text difference would mean a wrong instance was removed | **PASS** 9B 1 GPU `aa6691ba9089` on gfx1201/gfx1100/gfx1151 |

**Arm 4 detail.**  `gate-mixed-kv.sh` needs a build that COMPILES the mixed pairs, or its arms are vacuous.
With r443 the pair list is `q8_0-q4_0` and `q8_0-q5_1` (`q8_0-q5_0` is gone — `q5_0` is retired, and 0101's
`FATTN_TILE_MIXED_CASE(Q5_0)` went with it):

```sh
EXTRA_CMAKE_FLAGS='-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3;q8_0-q4_0;q8_0-q5_1' \
  BUILD_DIR=build-rocm-fa12 ~/bin/build-llama-rocm
```

Build that on the **optional-applied** tree (`scripts/apply-all.sh --include-optional-all`), which is the
tree `~/llama-scratch/build-rocm-optional` already holds (optional tree `1f831c3b`).  **Re-read the gate's
arm list before running it**: it was written when `q5_0` was the third mixed V type, so any arm that names
it must be dropped or it will fail for the wrong reason.

**Also owed but not a ladder arm:** the r443 **coherence hash**.  Nothing was compared at r443 (no r442
binary was kept), so the first text arm of the next session **establishes** the reference.  Record it in the
HOP-1 row and compare every later hop against it.

---

## HOP-1 — 21 commits carried; the ONE conflict resolved as a union; the per-hop ladder green

| item | value |
|---|---|
| range | `81a22ceb7..e89795bf7` (21 commits) |
| carry tip / tree | **`d4177c5a4`** / **`1318610e40cf7725fbe0023b9158c60dd20f974e`** |
| commits applied silently | **20 of 21**; only `616c931e4` (HRX backend, #32700) conflicted |
| conflicts resolved | `ggml/src/ggml-backend-reg.cpp` — **class: union (added upstream capability, nothing moved)**. Upstream's three HRX additions (`#include "ggml-hrx.h"`, `register_backend(ggml_backend_hrx_reg())`, `ggml_backend_load_best("hrx", …)`) are added; the delivery's `ggml_backend_load_all_variants("hip", …)` call and its ~240-line per-arch loader are untouched, and the `hrx` line was placed **after** the hip line (upstream's relative order preserved, the filter not reordered). The resolved file differs from the r443 delivery file by exactly those 8 added lines — `diff` of the two is the union and nothing else. |
| T-3 (read every auto-merged hunk) | **done, and mechanical as well as read.** 12 shared files auto-merged (`docs/build.md`, `ggml/CMakeLists.txt`, hexagon/opencl/sycl/vulkan(+debug), `src/llama-arch.cpp`, `src/llama-model.cpp`, `src/models/models.h`, `src/models/qwen35.cpp`, `tests/test-backend-ops.cpp`). Upstream's hunks in each were read; and for **all 13** shared files the delivery's own added/removed **line multiset is identical** whether measured `81a22ceb7→90075cb0a` or `e89795bf7→carry` — i.e. the carry is upstream's file plus the delivery's lines, with nothing lost, duplicated or re-expressed. Per-line presence check (`+` lines of the delivery diff present in the carry file): **0 missing in all 13**. |
| §3.2 symbol re-grep | delivery-only identifiers in `ggml-backend-reg.cpp` all present (`ggml_backend_load_all_variants`, `ggml_backend_variant_serves`, `ggml_backend_visible_arches`, `ggml_cuda_device_served`, `ggml_backend_score`) |
| guard | **PASS**, exit 0: 7 709 FA instances / 1 169 files / 13 options / 171 `#define`s / 529 env vars — **identical to the r443 baseline**, 0 LOST, 0 RENAMED. Blind spot checked by hand: 49 `fattn-vec-instance` TUs, and the hop does not touch `fattn-vec.cuh`. |
| build | `~/bin/build-llama-rocm` (`all`) — **ok**, warm tree (ccache). `ggml/CMakeLists.txt` gained `option(GGML_HRX … OFF)`, so the built configuration is unchanged. |
| coherence | **`sha=1c5d32ac537d`** (4B Q8_0, 3 GPU `-sm tensor`, seed 42/temp 0, no `-lv`) **== HOP-0**. 1-GPU and cross-arch 9B `aa6691ba9089` also unchanged. |
| re-cut | **–** (not a structural stop) |
| owed | **nothing owed by the hop itself.** `gate-arch-variants.sh` was judged **not owed** (the variant loader is untouched) and the maintainer's ruling of 2026-12-06 defers its re-buy to the next major checkpoint — tracked as `TODO` **#443**. No delivery code dropped, no decision opened. |
| decided | none (no D2xx row needed) |
| state left behind | `rebase-261206/carry` at `d4177c5a4`; `rebase-261206/up` still `e89795bf7`; `~/llama.cpp` clean, no cherry-pick/merge; `fingon`/`halo` restored to `rdna-boosts` (r441) |

### The hop's ladder (`PROCEDURE.md` §5.1) — every PASS recorded against tree `1318610e`

| # | arm | verdict | evidence |
|---|---|---|---|
| 1 | `validate-set.sh` | **not owed** (no re-cut) | – |
| 2 | coherence, same-seed greedy text vs HOP-0 | **PASS** | `work/hop-1/coherence-4b-3gpu.log` → 100 chars `sha=1c5d32ac537d` |
| 3 | `gate-prefill-logits.sh`, canonical point, **existing base** | **PASS** | `work/hop-1/prefill-logits-canonical.log` → mean KLD `0.000000`, same-top-p `100.000 %` (candidate build `d4177c5a4`) |
| 4 | `test-backend-ops -o FLASH_ATTN_EXT` | **PASS** | `work/hop-1/fa-opmatrix.log` → `7721/7721` on all four backends, no FAIL/NaN (identical to r443's matrix) |
| 5 | the gate for what the hop touched | **PASS** | the hop's only delivery-backend change is upstream `019951ec4` (#33187, one thread per row for `soft_max`/`sum_rows` on short rows) → its op-level oracle `test-backend-ops -o SOFT_MAX,SUM_ROWS` = **`256/256`** (`work/hop-1/softmax-sumrows-opmatrix.log`). **`gate-arch-variants.sh` not owed**: the delivery's variant loader (`ggml_backend_load_all_variants` / `ggml_backend_variant_serves` / the `GGML_CUDA_DEVICE_ARCHES` filter) was not moved, edited or reordered — the §0.2 guard and the byte-level symbol grep above are the proof, and `ggml_backend_load_all_from_path` is not one of the symbols the AGENTS row names. |
| 6 | cross-arch text (`fingon` gfx1100, `halo` gfx1151) | **PASS** (owed: the hop changes a default-on CUDA kernel) | 9B Q8_0, 1 GPU: gfx1201/gfx1100/gfx1151 all **101 chars `sha=aa6691ba9089`** — unchanged. Both boxes built the carry tree from a 383 KB bundle (`hop1-check`, tree `1318610e`), never pushed. |
| 7 | `check-gpu-faults.sh` | **PASS** | local kernel journal + logs clean; `fingon`/`halo` clean over their arm windows |
| + | `check-shlib-symbols.sh` (extra, cheap: a new backend-registration path) | **PASS** | 16/16 libraries resolve every symbol — same count as r443 |

### Tool correction this hop paid for (recorded, not just fixed)

`tools/hop.sh --continue` **was a no-op stub**: its resume path set `TOTAL=0` and looped over an empty
`COMMITS`, so it printed `carried -- tree <sha>` and exited **0** while `CHERRY_PICK_HEAD` was still
pending and **10 of HOP-1's 21 commits had not been carried**.  The failure mode is the dangerous one — a
success exit on a half-carried hop.  This session finished that pick by hand
(`GIT_EDITOR=true git cherry-pick --continue`, then a second `hop.sh` run for `616c931e4..e89795bf7`), so
HOP-1 is complete; and `hop.sh` was **fixed in three parts**, because a resume alone would have left the
same class of silent failure reachable:

1. it records the hop's `range=` and `start=` in `.git/hop-range`, and `--continue` completes the pending
   pick and then **carries the rest of the range** (skipping already-carried commits by their `-x` trailer);
2. a genuinely **empty** pick (git left `CHERRY_PICK_HEAD` and an index identical to `HEAD`) is skipped and
   recorded as `skipped=<sha>` — a pick git **refuses to start** (a merge commit without `-m`, a bad patch)
   is reported with git's own message and **never** skipped;
3. **`carried -- tree` is printed only after the tool verifies that every commit of the range carries its
   `-x` trailer or a skip record** — otherwise it exits 2 and lists what is missing.

Verified on four throwaway repositories: a clean 1-commit hop; a 3-commit hop with a conflict, a resolved
union and an empty pick (exit 0, all recorded); a **merge commit in the range** (refused with git's message,
exit 2, nothing skipped); and the verification block itself against a fabricated half-carried state (exit 2,
the four missing commits listed, `carried -- tree` withheld).  `PROCEDURE.md` §3/§3.3 now carry the tool's
contract and the mechanical "all commits carried" proof, so no later rung re-derives it.


## HOP-2 — 10 commits carried; 3 unions, ONE declined commit (D205); the ladder green

| item | value |
|---|---|
| range | `e89795bf7..8f24c2288` (10 commits, the first SPINE hop) |
| carry tip / tree | **`89fc06088`** / **`19e6d743f62204ab5c37cbed4f7fce8098a23852`** |
| commits applied silently | **6 of 10** (`a1973da63` RVV, `103b19e9f` webgpu, `ba16f3f8c` vulkan ROLL, `dee778bd0` grammar, `2efe7f1d4` jinja, `8f24c2288` vulkan split-K) |
| conflicts resolved | 4: `src/llama-cparams.h` + `src/llama-context.cpp` (`713fee7fb` #33382) **union** — upstream's `kv_quantized` field and its `16*n_layer_all` term sit beside the delivery's `drop_compute_buffers`/`type_k`/`type_v` and beside `memory->graph_extra_entries()`; `ggml/src/ggml-cuda/fattn.cu` (`5b1ba66b5` #32520) **union** — upstream's `vec_rows` capability inside the delivery's own `mma_rows` gate, the delivery's `return` line kept byte-for-byte; `src/llama-kv-cache.cpp` (`ce94c097b` #32309) **delivery mechanism + upstream capability** — the delivery's `find_slot_ring()` refactor is kept and upstream's shared-cell SWA rule is ported **into `src/llama-kv-region.cpp`** (upstream's added lines in `llama-kv-cache.cpp` show as removed in the carry diff by design; 0 delivery lines missing); `7dca4a8da` (#33380) **DECLINED by D205** — empty commit, all 3 hunks enumerated and refused |
| T-3 (line multiset) | **20 of 24 shared files byte-identical** as a delivery-line multiset (`81a22ceb7→90075cb0a` vs `8f24c2288→carry`). The 4 `DIFFERS` all read **0 delivery lines missing** except `fattn.cu` (1 = upstream's own `return` line, removed upstream by `5b1ba66b5`): `fattn.cu`, `llama-kv-cache.cpp` (upstream's lines relocated into `llama-kv-region.cpp`), `llama-arch.cpp` + `qwen4exp.cpp` (the D205 decline). Per-file presence of the delivery's own `+` lines: **0 missing** in all 6 files the hop touched. |
| §3.2 symbol re-grep | every delivery-only identifier in the 3 union files still present (per-file `comm` + grep loop: 0 LOST); `llama-kv-region.cpp` (delivery-only file) has no stage-2 side by construction and was grepped against its own pre-hop content |
| **patch-id nuance (new)** | `git patch-id --stable` differs for 4 of the 6 cleanly-applied commits **although their `+`/`-` content is byte-identical** — the id folds in the `index` blob hashes and hunk offsets, and those differ for any file the delivery also edits. Verified by diffing `^[+-][^+-]` content for all 10 (5 identical, 1 declined, 3 resolved); do **not** read a patch-id difference as a resolution without that diff |
| guard | **PASS**, exit 0: 7 709 FA instances / 1 169 files / 13 options / 171 `#define`s / 529 env vars — identical to the r443 baseline, 0 LOST, 0 RENAMED. Blind spot by hand: **49** `fattn-vec-instance` TUs (unchanged; `#23` touches `fattn-vec.cuh`) |
| build | `~/bin/build-llama-rocm` (`all`) — **ok**, twice (the hop was carried in two stages) |
| coherence | **`sha=1c5d32ac537d`** (4B Q8_0, 3 GPU `-sm tensor`, seed 42/temp 0, no `-lv`) **== HOP-1**, measured twice (after the 4th commit and at the final tree) |
| re-cut | **–** (not a structural stop) |
| owed | `TODO` **#444** (`test-llama-archs` fixture abort — pre-existing, costs `gate-fused-probe-splits.sh` its fixture ladder) and `TODO` **#445** (the PLE conv hybrid-vs-retire A/B that D205 parks) |
| decided | **D205** — `7dca4a8da` declined, the delivery's PLE conv graph stands |
| state left behind | `rebase-261206/carry` at `89fc06088`; `rebase-261206/up` at `8f24c2288`; `~/llama.cpp` clean, no cherry-pick/merge/`hop-range`; `fingon`/`halo` restored to `rdna-boosts` (r441) with a `hop2-check` branch and a build at this tree |

### The hop's ladder (`PROCEDURE.md` §5.1) — every PASS recorded against tree `19e6d743f`

| # | arm | verdict | evidence |
|---|---|---|---|
| 1 | `validate-set.sh` | **not owed** (no re-cut) | – |
| 2 | coherence, same-seed greedy text vs HOP-1 | **PASS** | `work/hop-2/coherence-4b-3gpu-final.log` → 100 chars `sha=1c5d32ac537d` |
| 3 | `gate-prefill-logits.sh`, canonical point, **existing base** (no `--record`) | **PASS** | `work/hop-2/prefill-logits-canonical-final.log` → mean KLD `0.000000`, same-top-p `100.000 %`, build `89fc06088` |
| 4 | `test-backend-ops -o FLASH_ATTN_EXT` | **PASS** | `work/hop-2/fa-opmatrix.log` → **7733/7733** (+12 over HOP-1 = upstream #32520's new kv_rows cases), 0 FAIL/NaN. Measured on tree `74f2793c0` and carried forward: **no `ggml-cuda` file differs** between that tree and `19e6d743f` |
| 5a | `gate-node-budget` (#22) | **PASS** | `work/hop-2/gate-node-budget.log` — 4 arms (q8_0 ub2048/ub512, f16, rotation off) coherent, no budget abort; upstream's rotation term is summed **inside** the delivery's `graph_max_nodes()` |
| 5b | `gate-kv-residency` (#25) | **PASS** | `work/hop-2/gate-kv-residency.log` — **67 PASS / 0 FAIL**, window + pool + the 2-device section, all texts byte-identical. `llama-kv-cache.cpp`/`llama-kv-region.cpp` identical to the tree measured |
| 5c | `gate-ple-conv` (#26, the D205 baseline) | **PASS** | `work/hop-2/gate-ple-conv-baseline.log` — fold **fires** (`C=8192 T=2 H=9 K=4 dil=3`) on `0,1`/`0,1,2` tensor and `0,1,2` layer, 3 repeats per arm, bit-identical to `GGML_CUDA_DISABLE_CONV_FUSION=1`, both r441 switches inert |
| 5d | `gate-fused-probe-splits` `--kv-unified` (#23) | **PASS on its server arms; `REPORTED` overall** | `work/hop-2/gate-fused-probe-splits-3gpu.log` (`NGPU=3`; at `NGPU=1` the box OOMs at model load — the gate's default assumes a card that fits Flash-Next IQ4_NL) — `default == rows-off` `6b0d2693c41c` (the rows form is still OFF by default), `plain == dense-always` `6b481b7729a0`, `mtp == mtp-rdna34` `981d85caf2ce`, splits 4/4 on all 7 arms, no GPU fault. **The FIXTURE ladder fails** — 9 arches abort, attributed to the HOP-1 tree (identical frames) ⇒ `TODO` #444, recorded `REPORTED` rather than `PASS` |
| 5e | #23's own op-level oracle (not a gate) | **PASS** | `work/hop-2/fa-kvrows-vec-census.log` with `GGML_CUDA_FA_STAGE_PROBE=1`: f16 kv_rows → `MMA_F16` (unchanged), **bf16/q8_0 → `VEC`** (the new path), each 5e-4 NMSE vs CPU. Non-vacuity for the capability, which a text arm cannot give |
| 5f | `gate-spec-purity` (#25 is a decode-path rule) | **PASS** | `work/hop-2/gate-spec-purity.log` — `plain == draft-mtp` on q8_0 **and** bf16 at 3-device `-sm tensor` |
| 6 | cross-arch text (`fingon` gfx1100, `halo` gfx1151) | **PASS** | 9B Q8_0 1 GPU: both **`aa6691ba9089`** (== gfx1201). Plus the #23 arm on both boxes: `test-backend-ops` kv_rows 1-query-per-slice **3/3** with the same dispatch (f16→MMA, bf16/q8_0→VEC). Built from a 398 KB bundle (`hop2-check`), never pushed |
| 7 | `check-gpu-faults.sh` | **PASS** | every hop log + the local kernel journal clean |

**Why `NGPU=3` for 5d**: at the gate's default `NGPU=1` the box OOMs at model load (`a 67591.54 MiB
device allocation failed`, `--kv-unified -c 32768` on one 32 GiB card), so the arms never start. That is a
card-size limit, not a defect; the gate's `SPLITS_MAX` derivation is `NGPU`-aware and read 4 on every arm.

### Findings this hop produced

1. **D205 (decided).**  `7dca4a8da` (#33380) replaces the tap chain the r441 PLE conv fold matches with
   `im2col` + one `MUL_MAT` over a 3-D weight; carrying it makes `GGML_CUDA_PLE_CONV_FROM_CONCAT` dead on
   qwen4exp and `gate-ple-conv.sh` vacuous.  Proven structurally (the matcher's `ntaps == 4` /
   `W->ne[1] == C` requirements have no counterpart in upstream's graph) and measured before the decline
   (the fold was alive).  The maintainer's ruling: keep the delivery's graph; the hybrid/retire question is
   `TODO` #445.
2. **`TODO` #444 (pre-existing).**  `test-llama-archs -a <arch>` aborts for 9 fixture arches in
   `ggml_cuda_pool_vmm::free` ← `bf16_src1_buf_del` ← `ggml_cuda_mul_mat_id`;
   `GGML_CUDA_BF16_SRC1_CACHE=0` clears it, so it is the **r414 LIFO class at a second site**.  Attributed
   by rebuilding and re-running the same fixture on the HOP-1 tree `d4177c5a4` — identical frames,
   identical abort — so it is **not** this hop's and not this re-base's.

## HOP-3 — 13 commits carried; 2 unions, no decision; the ladder green (incl. the unary strided path)

| item | value |
|---|---|
| range | `8f24c2288..6d0716cff` (13 commits) |
| carry tip / tree | **`30d85c72c`** / **`07dd9237831a1dfd9a87c6d2e0adb3dfab87bbd3`** |
| commits applied silently | **11 of 13** |
| conflicts resolved | 2, both **union**: `tools/server/server-context.cpp` (`441d04598` #33404) — upstream's `queue_results.terminate()` added **after** the delivery's deferred-task `send_error` loop and `abort_all_slots()` (the delivery's readers get their errors, then the queue is closed); `ggml/src/ggml-cuda/unary.cu` (`6fd26a7ea` #33322) — upstream's DST byte strides threaded through the strided kernel **and** the delivery's HC16 `dst16`/`store_f32` producer-slot arguments kept at all four signature/launch sites, with upstream's `ggml_is_contiguous(src0) && ggml_is_contiguous(dst)` dispatch (a strided DST must take the strided path; that is the issue #431 shape) |
| T-3 (line multiset, vs the delivery tip `90075cb0a`) | **27 of 33 shared files identical** as a delivery-line multiset. The 6 `DIFFERS`: `fattn.cu` 1 (upstream's own removed line), `llama-arch.cpp`/`llama-kv-cache.cpp`/`qwen4exp.cpp`/`server-context.cpp` **0** each, `unary.cu` **16** — read line by line: 8 unique lines, all signature/launch/call-site forms that were **re-expressed to carry upstream's four added `nb0..nb3` parameters** while keeping the delivery's `dst16`/`store_f32` threading, and the HC16 setup block was restored verbatim after the author's own first pass dropped it (caught by the per-line presence check, not by the build) |
| guard | **PASS**, exit 0: 7 709 / 1 169 / 13 / 171 / 529 — identical to the r443 baseline, 0 LOST, 0 RENAMED |
| build | `~/bin/build-llama-rocm` (`all`) — **ok** (and on `fingon` + `halo` from a 480 KB bundle, branch `hop3-check`) |
| coherence | **`1c5d32ac537d`** == HOP-2 (4B 3 GPU); 9B 1 GPU `aa6691ba9089` on gfx1201/gfx1100/gfx1151 |
| re-cut | **–** (not a structural stop; HOP-4 is the checkpoint) |
| owed | nothing new. `TODO` #444 (pre-existing fixture abort) still takes `gate-fused-probe-splits`' fixture ladder |
| decided | none (no D2xx needed) |
| state left behind | `rebase-261206/carry` at `30d85c72c`; `rebase-261206/up` at `6d0716cff`; `~/llama.cpp` clean; `fingon`/`halo` back on `rdna-boosts` with `hop3-check` + a build at this tree |

### The hop's ladder — every PASS recorded against tree `07dd92378`

| # | arm | verdict | evidence |
|---|---|---|---|
| 1 | `validate-set.sh` | **not owed** (no re-cut) | – |
| 2 | coherence | **PASS** | `work/hop-3/coherence-4b-3gpu.log` → `sha=1c5d32ac537d`; 9B arms `work/hop-3/coherence-9b-1gpu-{fingon,halo}.log` → `aa6691ba9089` |
| 3 | `gate-prefill-logits.sh` (existing base) | **PASS** | `work/hop-3/prefill-logits-canonical.log` → `0.000000` / `100.000 %`, build `30d85c72c` |
| 4 | `test-backend-ops -o FLASH_ATTN_EXT` | **PASS** | `work/hop-3/fa-opmatrix-summary.txt` → **7754/7754** per ROCm backend (the HOP-2 7733 + 21 new kv_rows cases from #33427), 0 FAILED |
| 5a | `test-backend-ops -o <the 10 unary ops>` (#39) | **PASS** | `work/hop-3/unary-opmatrix.log` → **281/281** per backend, 0 FAILED, and 450 of the cases are the `v=1` non-contiguous + `inplace=1` arms that take the new dst-strided path |
| 5b | `gate-fused-probe-splits` `--kv-unified` (#36) | **REPORTED** (server arms PASS, fixtures pre-existing red) | `work/hop-3/gate-fused-probe-splits-3gpu.log` at `NGPU=3` — all 7 arms' texts **identical to HOP-2** (`6b0d2693c41c` / `6b481b7729a0` / `981d85caf2ce`), splits 4/4, no GPU fault ⇒ #33427's f16-conversion change is text-neutral on the rows arm too |
| 5c | `gate-mmb-hc16.sh` on `halo` (the unary strided producer slot, issue #431) | **PASS** | `work/hop-3/gate-mmb-hc16-halo.log` — default == `GGML_CUDA_MMB_HC16=1` (`8e0ebf8cde80`), the fault-injection arm reproduces the pre-r426 corruption (`32729886f35d`) ⇒ non-vacuous. **This is the oracle the unary.cu re-expression owed**, and it is not reachable on a gfx1201 box (the gate refuses a non-gfx1151 device) |
| 5d | `check-gen-docs.sh` (#37's `repetition_penalty` alias) | **PASS** | `ok, generated docs match llama-gen-docs (30d85c72c)` |
| 6 | cross-arch text | **PASS** | 9B 1 GPU `aa6691ba9089` on both boxes (same tree via bundle) |
| 7 | `check-gpu-faults.sh` | **PASS** | every hop-3 log + the local kernel journal clean |

### Finding this hop produced

**A resolution can drop delivery code in the same hunk that adds upstream's** — the author's first pass at
`unary.cu`'s dispatch hunk took upstream's `if (ggml_is_contiguous(src0) && ...)` and lost the HC16 setup
block that shared that conflict region (`dst16`/`store_f32` reservation).  Nothing in the build or the FA
matrix would have caught it: the loss only shows as *an unfilled producer slot*, which is a wrong-answer
defect in the HC16 path (`TODO` #444's sibling class, issue #431).  Caught by the per-file **delivery `+`
line presence check** (§3.2's wider form), and the tree that ships it is guarded by `gate-mmb-hc16.sh`.
**Rule for later hops: after resolving a hunk, run the per-line presence check on that file before
`git add`** — it is the only instrument that sees this.

## HOP-4 — 9 commits carried; the FA dispatch spine (maskless MMA on AMD), 3 unions, no re-cut (deferred to HOP-8)

| item | value |
|---|---|
| range | `6d0716cff..92f76e5c5` (9 commits) |
| carry tip / tree | **`9d10455f3`** / **`2cce521b52949794652eb8e36cf55351b5277be1`** |
| commits applied silently | **6 of 9** |
| conflicts resolved | 3, all **union**: `fattn-mma-f16.cuh` (`30b900181` #32930) — the AMD WMMA launch guard keeps the delivery's `DKQ > 576` head cap and takes upstream's removal of `ncols2 == 1`, so the wide `(64,1)` launch becomes legal; `fattn.cu` (same commit) — upstream's mask-less many-query branch is added **after** the delivery's band-WMMA and spec-verify rules (so the delivery's decode/verify-band rules keep precedence), gated on the delivery's `wmma_256` escape hatch; `mmvq.cu`+`mmvq.cuh` (`509468d5a` #25479) — upstream's Pascal DP4A row is **appended** to the delivery's `mmvq_parameter_table_id` (never inserted after `GENERIC`, so no enumerator's value moves, `TRAPS.md` T-6) with its host selector in `mmvq.cuh` (where the delivery moved that surface) and its two `calc_*` rows in `mmvq.cu` |
| T-3 (line multiset vs the delivery tip) | **27 of 35 shared files identical**. `fattn.cu` 1 (upstream's own pre-hop removed line), `fattn-mma-f16.cuh` 2 (the one guard line, twice: `-` and `+`), `mmvq.cu` 2 (one closing-brace line whose diff anchoring moved; the per-line presence check reads **0 non-verbatim delivery `+` lines**), `unary.cu` 16 (HOP-3's accounted re-expressions), and 0 in each of `llama-arch.cpp`/`llama-kv-cache.cpp`/`qwen4exp.cpp`/`server-context.cpp` |
| guard | **PASS**, exit 0: 7 709 / 1 169 / 13 / 171 / 529 — identical to the r443 baseline, 0 LOST, 0 RENAMED |
| build | `~/bin/build-llama-rocm` (`all`) — **ok**; also on `fingon`/`halo` from a bundle (`hop4-check`) |
| coherence | **`1c5d32ac537d`** == HOP-3; 9B 1 GPU `aa6691ba9089` on gfx1201/gfx1100/gfx1151 |
| re-cut | **deferred**: the maintainer ruled *carry-only* on 2026-12-06 (option (a) of this session's ask) — the checkpoint's cost buys little, and HOP-8's **required** re-cut (the `0301` retirement) carries the set-level obligations once.  `release.json` therefore still names r443 (`v18-81a22ceb7-r443`) |
| owed | `TODO` **#446** — the mask-less many-query FA arm's NUMERIC proof (see below) |
| decided | none new (the (a)/(b) re-cut choice is recorded in `WORKLOG.md` 261206.014, not as a D-row: it does not change what ships) |
| state left behind | `rebase-261206/carry` at `9d10455f3`; `rebase-261206/up` at `92f76e5c5`; `~/llama.cpp` clean; `fingon`/`halo` back on `rdna-boosts` with `hop4-check` + a build at this tree |

### The hop's ladder — every PASS recorded against tree `2cce521b5`

| # | arm | verdict | evidence |
|---|---|---|---|
| 1 | `validate-set.sh` | **not owed** (no re-cut) | – |
| 2 | coherence | **PASS** | `work/hop-4/coherence-4b-3gpu.log` → `1c5d32ac537d` |
| 3 | `gate-prefill-logits.sh` (existing base) | **PASS** | `work/hop-4/prefill-logits-canonical.log` → `0.000000` / `100.000 %` — and this is the *substantive* result: the relaxed AMD guard changes no masked decoder prefill, which is every prefill the delivery's models build |
| 4 | `test-backend-ops -o FLASH_ATTN_EXT` | **PASS** | `work/hop-4/fa-opmatrix-summary.txt` → **7754/7754** per ROCm backend, 0 FAILED, **identical to HOP-3** (the correctness table's mask-less cases stop at `nb=65`, below the new branch) |
| 5 | **the dispatch's own op-level A/B** (#45) | **PASS** | `work/hop-4/fa-vision-dispatch-ab.txt` — gfx1201, f16 K/V, `kv = nq = 5776`, `mask=0`: **hs=72 MMA 4306 µs vs TILE 18906 µs (4.39×)**, **hs=40 MMA 2947 µs vs 13567 µs (4.60×)**; the census (`GGML_CUDA_FA_STAGE_PROBE=1`) reads `MMA_F16` by default and `TILE` with `GGML_CUDA_FA_WMMA_256=0`; the branch fires on gfx1100 and gfx1151 too. **This is `T-67`'s class done right**: a kernel-selection change measured at op level, not through a text hash |
| 6 | cross-arch text | **PASS** | 9B 1 GPU `aa6691ba9089` on both boxes + the vision census on both |
| 7 | `check-gpu-faults.sh` | **PASS** | every hop-4 log + the local kernel journal clean |

**Why the numeric arm is owed (`TODO` #446).**  The wide `(64,1)` WMMA launch had never executed on AMD —
every AMD chooser rule that returned `MMA_F16` required a mask.  The perf harness runs the vision shapes but
**validates nothing** (`MODE_PERF` returns true unconditionally), and the correctness table has no mask-less
`nb >= 128` case, so on this box the launch has a mechanism proof and a 4.4-4.6× op-level win but **no CPU
reference**.  The fix is a test case (a delivery change, so it lands at a re-cut); until then the row stands.

## HOP-5 — 13 commits carried; the decision-model API refactor + the mul_mat scale-argument rename, 3 resolved commits, no re-cut

| item | value |
|---|---|
| range | `92f76e5c5..800ae7e23` (13 commits, `HOP-PLAN.tsv` rows 54-66) |
| carry tip / tree | **`4d5bd6759`** / **`4abad34d7e8f470fdd2ff3a5278cda53df83294b`** |
| commits applied silently | **10 of 13** (`94be107ac` clef-omni's 11 overlap files, `02227e87a`, `c7a9208f7`, `58bd04a05`, `a14280f11`, `765002119`, `7d58ebd90`, and `800ae7e23`'s global rename all auto-merged) |
| conflicts resolved | 3 commits, 5 hunks, **all union — no decision**: (1) `08dc1cea9` #33305 (the decision-model API refactor) `src/llama-ext.h` + `src/llama-context.cpp`: the delivery's `llama_set_embeddings_nextn_from` (declaration + wrapper) is kept **beside** upstream's new `llama_batch_ext_set_pool_span` / `_pool_span_type` / `llama_get_embeddings_pool_span`; upstream's `enum llama_decision_order` + `llama_batch_ext_set_decision_order/group` are upstream's own rename (they became `llama_pool_span_type` / `set_pool_span` / `set_attn_scope`) and nothing in the delivery called them, so they go with the rename. (2) `94f17f659` #32610 (few-row MMQ for NVFP4) `ggml-cuda.cu`: the delivery's MMVQ dense-band promotion block is kept intact and takes upstream's new `dst` argument on its `ggml_cuda_should_use_mmq_few()` call; `fusion.cu` is the **modify/delete** (`TRAPS.md` T-60) — upstream's two hunk bodies live in the delivery's `ggml-cuda.cu` (`ggml_cuda_should_fuse_mul_mat_q` / `ggml_cuda_mul_mat_takes_mmq`), so the file stays **deleted** and the two upstream call sites were updated there. (3) `9e213cd93` #33384 `common.cuh`: the delivery's `ggml_cuda_nt_load` kept, upstream's `GGML_CUDA_RESTRICT` **move** (PDL block → before `ggml_cuda_memcpy_1`) taken, so the macro is defined once. (4) `cdaf1d9e8` #32532 `ggml/include/ggml-rpc.h`: `RPC_PROTO_PATCH_VERSION` — **delivery wins, kept at `12`** (the delivery's documented invariant: the fork's op table diverges from upstream's, so the value must stay non-zero and a peer must refuse a mismatch; upstream's `0` is its own reset at its MAJOR 10→11 bump, and 11.0.12 still refuses every upstream peer). Upstream's MAJOR bump is taken. |
| signature drift bought, not assumed (`T-4`) | the four delivery-side call sites of `ggml_cuda_should_use_mmq_few()` that this commit's new `dst` parameter reaches — `ggml-cuda.cu:9049` (`up`), `:9086` (`dst`), the MMVQ dense-band block (`dst`), and **`mmvq.cu`'s two delivery-only callers** (`ba` — the merged ssm gate/beta MUL_MAT node — and `tensor`). `mmvq.cu` is where the delivery moved that surface, so upstream never saw them: this is the class `TRAPS.md` T-4 warns about, and the per-line check named each one. `ggml_cuda_mul_mat_q_few()`'s new `fusion` argument cannot reach the delivery's AMD WMMA arm (`GGML_ASSERT(!ids && !fusion)` is safe: the few-row path there is only taken for the delivery's WMMA types, and `scale_fold` requires an NVFP4 `src0`) |
| `T-66` / `T-51` (the `mul_mat` scale-argument rename, `800ae7e23`) | **a dedicated pass, and it is inert here**: the rename is of *parameter names* in `ggml.h` / `ggml.c` / `ggml-cpu.c` only, so a positional call site is unaffected — and a tree-wide grep finds **no** `scale_weight` / `scale_activations` identifier left anywhere the delivery writes (the delivery's `ggml_mul_mat_ext` / `ggml_mul_mat_id_ext` callers pass positionally, and `ggml_get_src_scale()` already indexed by operand) |
| `T-3` (line multiset vs the delivery tip `90075cb0a`) | **51 of 62 shared files identical**. The 11 `DIFFERS` are graded by delivery-side (`<`) line count, and **every one is 0 delivery additions lost**: `ggml-rpc.h` 1 (upstream's own `-#define … 2`), `fattn.cu` 1 (an upstream line the delivery also removed), `fattn-mma-f16.cuh` 2 (HOP-4's guard, sanctioned there), `fusion.cu` 2 (upstream's old call-site lines — remapped into `ggml-cuda.cu`, see above), `ggml-cuda.cu` 2 + `mmvq.cu` 2 (the four `dst`-argument re-expressions, named one by one), `unary.cu` 11 (HOP-3's accounted strided-signature re-expressions; the HC16 `dst16`/`store_f32` producer slot re-confirmed present), and `llama-arch.cpp` / `llama-kv-cache.cpp` / `qwen4exp.cpp` / `server-context.cpp` 0 each (their entries are upstream's own removed lines). The **per-line presence check reads 0 non-verbatim delivery `+` lines** on all 64 files the hop touched |
| §3.3 per-commit content | 13 of 13 carried (count + subject set identical to the range); **11 content-identical**, and exactly the **2 resolved commits differ** (`94f17f659`, `cdaf1d9e8`) — `patch-id` was not used (T-72) |
| guard | **PASS**, exit 0: **7 709 / 1 169 / 13 / 171 / 529**, 0 LOST, 0 RENAMED (identical to the r443 baseline) |
| build | `~/bin/build-llama-rocm` (`all`) — **ok**; also built on `fingon`/`halo` from a bundle (`hop5-check`, tree `4abad34d7`) |
| coherence | **`1c5d32ac537d`** == HOP-4; 9B 1 GPU `aa6691ba9089` on gfx1201 / gfx1100 / gfx1151 |
| re-cut | **–** (not a structural stop). The next re-cut is HOP-8's required one (`0301` retires, D201); HOP-7's `checkpoint` flag is an **open question**, not a plan |
| owed | **nothing new.**  (#447 was issued here for an RPC-coverage arm and **retracted the same day**: see "RPC is upstream's code" below) |
| decided | none (the RPC patch-version resolution is the standing direction, recorded above, not a new D-row: it does not change what ships).  **The scope ruling that closes the RPC question** (2026-12-06, `WORKLOG.md` 261206.016): RPC is upstream's code and the delivery's only divergence is the patch-version constant, so an RPC arm is not a delivery obligation — #447 retracted, not carried forward |
| state left behind | `rebase-261206/carry` at `4d5bd6759`; `rebase-261206/up` at `800ae7e23`; `~/llama.cpp` clean; `fingon`/`halo` back on `rdna-boosts` with `hop5-check` + a build at this tree |

### The hop's ladder — every PASS recorded against tree `4abad34d7`

`scripts/gate-evidence.sh show --tree 4abad34d7` lists all twelve rows.

| # | arm | verdict | evidence |
|---|---|---|---|
| 1 | `validate-set.sh` | **not owed** (no re-cut) | – |
| 2 | coherence | **PASS** | `work/hop-5/coherence-4b-3gpu.log` → `1c5d32ac537d` |
| 3 | `gate-prefill-logits.sh` (existing base) | **PASS** | `work/hop-5/prefill-logits-canonical.log` → `0.000000` / `100.000 %` |
| 4 | `test-backend-ops -o FLASH_ATTN_EXT` | **PASS** | `work/hop-5/fa-opmatrix-summary.txt` → **7754/7754** per ROCm backend, identical to HOP-4. `fattn-common.cuh` did change (#33384) but on HIP `GGML_CUDA_USE_PDL` is undefined, so `GGML_CUDA_RESTRICT` is `__restrict__` exactly as before: the arm is a control, not a measurement |
| 5 | **`test-logits-width-probe RS=0`** (`T-67`'s oracle for #32610) | **PASS** | `work/hop-5/width-probe-{P32,P1024,P4096}.log` — 27B Q4_K_XL, `RS=0`, W=1..8 at P=32, P=1024 and P=4096 **plus the 256-cell boundary arm** (P=4348): every row `maxdiff_vs_W8=0`, `width_purity=PASS` |
| 6 | `test-backend-ops -o MUL_MAT` (the MMQ/MMVQ family #32610 refactors) | **PASS** | `work/hop-5/opmatrix-MUL_MAT-summary.txt` → **2966/2966** per ROCm backend |
| 7 | `test-backend-ops -o MUL_MAT_ID` (the few-row gate's ID path) | **PASS** | `work/hop-5/opmatrix-MUL_MAT_ID.log` → **1099/1099** per ROCm backend |
| 8 | `test-backend-ops -o GET_ROWS` (#33140's grid-stride fix) | **PASS** | `work/hop-5/opmatrix-GET_ROWS.log` → **263/263**. The delivery's own `k_get_rows_batch_f32` (`ggml-cuda-try-fuse.cu`) is a *different* kernel (one element per thread over columns, no 2×-stride step), so upstream's fix has no counterpart to port — said explicitly because a silent non-port looks the same as an absence |
| 9 | `test-backend-ops -o XIELU -o LEAKY_RELU` (#33383's `supports_op` narrowing — the `T-65` class) | **PASS** | `work/hop-5/opmatrix-XIELU.log` **4/4**, `-LEAKY_RELU.log` **11/11** per ROCm backend. No delivery path is disabled: the delivery's strided-unary set (`unary_cuda_strided`) is a *different* op list, and `ggml_cuda_op_xielu` / `ggml_cuda_op_leaky_relu` assert contiguity in both trees — the rejection matches what the kernel actually accepts |
| 10 | `gate-ckpt-reuse.sh` (#33373's `spec_is_replay` branch) | **PASS** | `work/hop-5/gate-ckpt-reuse.log` — 27B Q8_0 + DFlash2 `Q4_K_M` draft (`draft-dflash2`), 1 GPU, `ctx 16384`: 3 restored checkpoints **kept** and never re-saved in the keep arm (eager: superseded, created 8 vs 5), **every request's text byte-identical**, no GPU fault |
| 11 | `check-shlib-symbols.sh` (the new `ggml_backend_dev_graph_preprocess` proc + the RPC command) | **PASS** | 16 shared libraries, every symbol resolves |
| 12 | cross-arch text | **PASS** | 9B 1 GPU `aa6691ba9089` on gfx1201, gfx1100 and gfx1151 (same tree by bundle) |
| 13 | `check-gpu-faults.sh` | **PASS** | every hop-5 log + the kernel journal (3 h window) clean |

**The NVFP4 few-row rows are NOT reachable on gfx1201, and that is the record, not a skipped arm.** `94f17f659`
adds NVFP4 rows to `ggml_cuda_mmq_few_min_ncols()` and a whole NVFP4 quantizer, but every one of them sits
**after** the delivery's `mmq_few_use_wmma(cc)` early return in that function, which is true on RDNA3/RDNA4, and
upstream's own NVFP4 branch requires `blackwell_mma_available(cc)`. `mmq_few_wmma_supported()`'s type set is
`IQ4_NL/Q4_K/Q5_K/Q6_K` (no NVFP4), so an NVFP4 `src0` declined few-row before this commit and still does. The
reachable effect on this box is exactly the four call-site signatures, which is why the oracle here is
`test-logits-width-probe RS=0` (maxdiff 0) plus the MUL_MAT/ID matrices, not a "the new kernel is faster" claim —
there is no new kernel to be faster here.

**Not owed, with the reason (do not "top up" a green ladder).**  `scripts/check-offline-tests.sh` validates the
**release.json block set at `release.json.base`**, not a carry tree, so it measures r443 and says nothing about
this hop until the HOP-8 re-cut.  `gate-fused-probe-splits.sh` is named for a *probe-enabled-decision* change;
#32532 changes what a **remote** device answers to `supports_op` (and adds a `graph_reserve` preprocessing hook
that is a no-op for any device that does not export the new proc — every device in every delivery arm), and
`resolve_fused_ops()` / `cparams.auto_*` are untouched: an arm here would be vacuous (`TRAPS.md` T-10).
**RPC is upstream's code**: the delivery carries it verbatim and diverges only in the documented
`RPC_PROTO_PATCH_VERSION` constant, so an RPC arm is not a delivery obligation in the first place — that scope
ruling (`WORKLOG.md` 261206.016) retracted #447 the same day it was opened.  `gate-mmb-hc16.sh` is not owed
because `unary.cu` was not touched by this hop.

---

## HOP-6 — 17 commits carried; the BF16 `supports_op` gate, the short-conv `past_is_cell` fix, and a T-6 drift in the delivery's own FA test surfaced by it (HOP HELD OPEN)

| item | value |
|---|---|
| range | `800ae7e23..ee4671584` (17 commits, `HOP-PLAN.tsv` rows 67-83) |
| carry tip / tree | **`f824199cb`** / **`34294d7ed4fe120130bd92713fc0ea4c376f3501`** (the 17 upstream commits; `1f2a5241f` and `f824199cb` are this hop's two DELIVERY fixes, below) |
| commits applied silently | 13 of 17 (`51b2562cd`, `483cab3dd`, `01d577473`, `eaa71ea09`, `9b4a75c47`, `89a6a4704`, `1f9533150`, `55070e612`, `9ec9e1a60`, `b32429dd5`, `08cd108a1`, `18264f8ee`, `ee4671584`) |
| conflicts resolved | 4 commits, 7 hunks, **all union — no decision**: (1) `3fcb10c06` #33190 (**the BF16 `supports_op` gate, `TRAPS.md` T-65**) `ggml-cpu.cpp`: the delivery's `KV_POOL` + `FLASH_ATTN_QSA` cases kept, upstream's BF16/F32 input rules appended to the same switch; `ggml-cuda.cu`: upstream's `Q must be F32` condition taken into the delivery's FA line, and the delivery's `FLASH_ATTN_QSA` / `KV_POOL` / `INDEXER_*` cases kept — upstream's four `CROSS_ENTROPY`/`OPT_STEP_*` labels were **dropped there** because upstream moved them into its new "every input F32" group earlier in the same switch (keeping them would duplicate a case label). (2) `111f42974` #33504 (`TRAPS.md` **T-60**, `TODO` #427) `fusion.cu` modify/delete: the file **stays deleted**; the three hunks are ported by hand into `ggml-cuda-try-fuse.cu` (`one_run`, `past_is_cell`, the loop's `continue`, `args.run = one_run ? Ts : 1;`) — `kw`/`ch_s`/`seq_s` are in scope there. (3) `0df40737c` #33519 `tests/test-llama-archs.cpp`: upstream's `bool pos_invariant` keeps upstream's POSITION (8th) and the delivery's `lazy_buf_size` follows (9th); the delivery's positional caller in `get_model_and_ctx` now names the slot explicitly (`/*pos_invariant =*/ false, lazy_buf_size`) — **the T-4 trap this hunk carries, since a `size_t` binds to a `bool` silently**. (4) `c17655bce` #33172 (vulkan kv rows) `flash_attn.comp`: upstream's `Vf = kv_active ? Vf : 0` **plus** the delivery's `any_mask` accumulate branch; `flash_attn_cm1.comp`: `GATHER_KV` merged into the delivery's `stage_v` and direct-`coopMatLoad` guards, and the staging predicate rewritten as `kv_active && col_live[row] != 0 && v_col < HSV && (!KV_bounds_check || v_row < KV)` — upstream's `kv_active`/`v_col` requirement **and** the delivery's dead-column rule, so the gfx11 WMMA sign leak (issue #431's class) stays closed |
| the T-65 check (BF16) | **no delivery path is disabled, and that is shown rather than asserted**: every op the commit narrows has a kernel that already asserts the type it now demands (`softmax.cu:540`, `sum.cu:28`, `argsort.cu:281`, `norm.cu:1092/1151/1391`, `pad.cu:87`), and `RMS_NORM` — the one BF16-capable kernel (`norm.cu:1366`) — stays permitted with `op->type == src0->type`, which is what upstream kept.  The delivery's BF16 arithmetic lives in the hc/MMB kernel *choices*, not in these ops, and `HC_MIX`/`HC_COMBINE` are untouched.  FA keeps its BF16 K/V (`src[1]`/`src[2]`); the new rule constrains `src[0]` (Q), which is F32 in every delivery graph |
| the delivery fix `1f2a5241f` | **`test_flash_attn_ext`'s parameter order.** The delivery inserted `derived`/`derived_hole`/`mask_hole` AHEAD of upstream's `q_head_padding`/`mask_heads`/`mask_padded` (block `0007`); every call site is positional and `bool`↔`int64_t` convert silently, so it cost two things at once: upstream's new `…, 0, 3` cases (#33172) bound `3` to `derived` and left the Q head dim unpadded, which with #33172's new `q->nb[1] % 16 == 0` assert **aborts the entire FA matrix at graph build** (measured: `-o SHORT_CONV` completed its own 82 cases and then aborted in `test_flash_attn_ext::build_graph`); and the delivery's `0, mh` multi-mask-head cases bound to `derived`/`derived_hole`, so 195 `mask_heads>1` cases ran as one degenerate pair.  Upstream's parameters now keep **their** positions and the delivery's trio is **appended** (T-6: never shift an existing value); the delivery's call sites were moved one by one (41 sites >17 args, every one re-read) |
| `T-3` / per-line | **56 of 69 shared files identical**; the 13 `DIFFERS` are graded by delivery-side (`<`) line count and **only 10 lines are missing in total, every one accounted by name**: `ggml-cuda.cu` 2 (HOP-5's `dst`-argument re-expressions), `ggml-cuda-try-fuse.cu` 1 (`args.run` rewritten by #33504 itself), `flash_attn_cm1.comp` 5 (the union above), `tests/test-llama-archs.cpp` 2 (`pos_invariant`), plus the three carried-from-earlier DIFFERS (`ggml-rpc.h`, `fattn.cu`, `fattn-mma-f16.cuh`, `fusion.cu`, `mmvq.cu`, `unary.cu`, `llama-arch.cpp`, `llama-kv-cache.cpp`, `qwen4exp.cpp`, `server-context.cpp`) whose entries are upstream's own lines.  `ggml-cuda.cu`'s 38 "missing" lines under a naive `comm` are **21 unique texts, 19 of them moves** (`+X` and `-X` of the same line in the delivery's diff) and each verified present verbatim in the tree |
| guard | **PASS**, exit 0: 7 709 / 1 169 / 13 / 171 / 529, 0 LOST, 0 RENAMED |
| build | `~/bin/build-llama-rocm` (`all`) — **ok** |
| coherence | **`1c5d32ac537d`** == HOP-5 |
| re-cut | **–** (not a structural stop) |
| **the #448 fix** | `f824199cb`, on the maintainer's call (2026-12-06: fix it now).  **The defect**: `flash_attn_mask_to_KV_blocks` classified every (stream, query tile, KQ group) from the mask of ONE head -- its pointer carries the batch stride `s33` but never the mask head stride `s32` -- and the kernel then leaves that group out for EVERY head, so with a per-head mask (upstream #32217's Inkling 2 form) a group fully `-INF` for head 0 but live for head 1 was skipped.  **The fix**: `mask->ne[2] == 1` joins `kq_block_skip_packed`, the same predicate the packed-mask scan already uses (`scan_mask`); single-head masks -- every delivery model -- are bit-identical (coherence and KLD both unchanged), and a per-head bitmap is noted in the comment as the shape a future multi-head-mask model would need.  **Before/after**: `7739/7754` → **`7754/7754`** per device, and `-p "mask_heads=[248]"` 29/44 → **44/44**.  Attribute-first record: the failure was `kernel=TILE` (`GGML_CUDA_FA_STAGE_PROBE=1`), only at `Q->ne[1] > 8` or the band -- i.e. exactly where the skip engages |
| **status** | **DONE**: 17 upstream commits + 2 delivery fixes, guard PASS, ladder 7/7 PASS on tree `34294d7e` |
| owed | **nothing new** — `TODO` #448 was opened and CLOSED in this hop (the fix is `f824199cb`); a per-head bitmap is a comment, not a row (no delivery model builds a multi-head mask) |
| decided | none new |

### The hop's ladder — recorded against tree `09e08ab51`

| # | arm | verdict | evidence |
|---|---|---|---|
| 1 | `validate-set.sh` | **not owed** (no re-cut) | – |
| 2 | coherence | **PASS** | `work/hop-6/coherence-4b-3gpu.log` → `1c5d32ac537d` |
| 3 | `gate-prefill-logits.sh` (existing base) | **PASS** | `work/hop-6/prefill-logits-canonical.log` → `0.000000` / `100.000 %` |
| 4 | **`test-backend-ops -o SHORT_CONV`** (#33504's oracle) | **PASS** | `work/hop-6/opmatrix-SHORT_CONV.log` → **82/82** per ROCm backend, including the new `in_place=1` "past read in place from the state cell" cases.  These cases carry `fusion_test_nodes()`, so a matcher that still declined would fail the arm — **the census `TODO` #427 asked for does not exist in the matcher** (no trace hook in `ggml_cuda_try_fuse_short_conv`), and `GGML_CUDA_CONV_DEBUG` belongs to the GDN conv folds; the fusion-asserting test case is the oracle that does exist, and it is a stronger one |
| 5 | `test-backend-ops -o FLASH_ATTN_EXT` | **REPORTED** (15 pre-existing failures) | `work/hop-6/fa-opmatrix-summary.txt` → 7739/7754 per backend; see `TODO` #448 |
| 6 | `check-shlib-symbols.sh` (the supports_op narrowing + the conv fusion) | **PASS** | 16 libraries, every symbol resolves |
| 7 | `check-gpu-faults.sh` | **PASS** | every hop-6 log + the kernel journal clean |
| 8 | cross-arch text | **PASS** | 9B 1 GPU `aa6691ba9089` on gfx1201, gfx1100 and gfx1151 (same tree by bundle) |

---
## HOP-7 — 19 commits carried (internal ops, view init, Inkling float4, flat CONCAT); the plan's T-6 predictions did not materialise, and a HOP-6 model-load break was found and fixed

| item | value |
|---|---|
| range | `ee4671584..45b896262` (19 commits, `HOP-PLAN.tsv` rows 84-102) |
| carry tip / tree | **`5ca14aabb`** / **`496f0abfd338d532a591ac2f2a86266a118dc88a`** (19 upstream commits; `5ca14aabb` is this hop's DELIVERY fix, below) |
| commits applied silently | 17 of 19 (`8c447d583`, `035b8c174`, `445d5f041`, `32da68d07`, `869790b69`, `c1d374661`, `05b9db831`, `a89559540`, `ae81d7f09`, `d39c260e6`, `4c0ad42e6`, `debcc4d99`, `d4adfb478`, `f727eab9a`, `9a811bab3`, `75d911fff`, `45b896262`) |
| conflicts resolved | 2 commits, **both union — no decision**: (1) `994cc45e3` #33507 `inkling2.cu`: upstream vectorises `depth_mix_f32` (a `VEC = 4` load/store, `block_size` 256 → **192**) and the delivery's preloading `depth_mix_pre_f32` lived in the same function.  **Both kept**: the fallback now launches upstream's `use_vec4 ? depth_mix_f32<block_size,4> : depth_mix_f32<block_size,1>` at 192 threads, and the delivery's preloading path gets its own **`pre_block_size = 256`** (its measured thread count) and its own launch params, so its band (`T <= 8 && n <= 12*256 = 3072`) and its arithmetic are **bit-for-bit what they were**.  Two comments that said "bit-identical to depth_mix_f32" were corrected to "bit-identical to the scalar (VEC = 1) depth_mix_f32", because the VEC path accumulates in a different per-thread order. (2) `ff37ac728` #33389 `concat.cu`: **both kernels kept** — the delivery's `concat_transposed_src1_dim0` (routed-expert streaming transpose) and upstream's `concat_non_cont_copy_elem` + `concat_non_cont_flat`; `concat_cuda`'s non-contiguous `else` auto-merged upstream's `use_flat` dispatch unchanged.  The delivery's `CONCAT` graph form does not move |
| the plan's T-6 predictions | **neither #84 nor #93 is a T-6 case here.**  `8c447d583` (#33000, "ggml : add internal ops") **adds no `ggml_op`/`ggml_unary_op`/`ggml_glu_op` value at all** — it adds `GGML_INTERNAL_OP_PARAMS`, `ggml_internal_op_id()`, the CPU `ggml_internal_saxpy` and the `ggml_op_desc`/`supports_op` handling on the existing `GGML_OP_CUSTOM`.  There is therefore no enum block to append after and **no positional initialiser moved**; `git diff f824199cb..HEAD` contains no `GGML_OP_*`/`GGML_UNARY_OP_*` enum addition.  `a89559540` (#25584) is a **1-line `ggml-backend.cpp` plan fix** (`this_size > 0` before a max_size split) plus a `test-alloc` regression test; it does **not** touch `ggml_op_can_inplace` or `GGML_GLU_INPLACE`, so **`gate-glu-inplace.sh` is not owed** (verified: `git diff … -- ggml/src/ggml.c` has no `can_inplace` hunk).  The backends' half (`c1d374661`) adds `internal-ops.{cu,cuh}` and hooks `GGML_OP_CUSTOM` into the dispatch/`supports_op`.  The opencl split mentioned in `HOP-PLAN.md`'s HOP-7 row is **ordinal #112, which is in HOP-8** — no opencl file is in this hop |
| `T-3` / per-line | **15 of 73 shared files `DIFFERS`** on the final tree (it was 16 before the delivery fix; `src/llama-arch.cpp` leaves the set because the fix restores upstream's own line).  Graded against the pre-fix tip `f07d4b04b`, the **only new delivery-side misses are 6 lines in `inkling2.cu`, all re-expressions named above** (2 comments, `n <= 12*block_size`, `small`, the kernel choice and its launch — the `pre_block_size` union), **all 0 on the final tree's differential**.  Every other `DIFFERS` is inherited from HOP-2..HOP-6 (0 new).  The per-line T-74 check read **0 missed delivery `+` lines in `concat.cu`**, and `tests/test-backend-ops.cpp` had **35 misses at both `f824199cb` and the working tree — all HOP-6's `1f2a5241f` FA signature re-expression, 0 new** |
| guard | **PASS**, exit 0, at the final tip `5ca14aabb`: 7 709 / 1 169 / 13 / 171 / 529, 0 LOST, 0 RENAMED |
| build | `~/bin/build-llama-rocm` (`all`) — **ok** |
| coherence | **`1c5d32ac537d`** == HOP-6, on the final tree |
| re-cut | **–** (the `checkpoint` flag is DECLINED by ruling, `WORKLOG.md` 261206.019; carried only) |
| **the finding: HOP-6 broke Qwen4 model load** | `gate-ple-conv.sh` could not load the model: `failed to find a compatible buffer type for tensor blk.1.ple_conv1d.weight`.  **Attribute-first proof**: `blk.1.ple_conv1d.weight` is **F16 [4, 8192]**; the delivery's `LLM_TENSOR_PLE_CONV1D` placement hint is `GGML_OP_SSM_CONV` (stale since the r441 fold replaced `ggml_ssm_conv` with `ggml_cast` + `ggml_mul`, and D205 kept it when it declined `7dca4a8da`).  HOP-6's `3fcb10c06` (#33190) made **both** probes reject it: CUDA's `SSM_CONV` went from `ne[1] % 128 == 0` (HOP-5 `4abad34d7`, accepts F16) to `src0 F32 && src1 F32`, and the CPU gained `SSM_CONV` in its "every input read as F32" reject (absent at HOP-5).  No buft is left, so the loader aborts — **since HOP-6, not this hop**.  HOP-6's record ("the BF16 `supports_op` gate disables nothing in the delivery") is falsified for this tensor: the check looked at the kernels, not at the loader's placement probe, and no ladder arm loaded a Qwen4 |
| **the delivery fix `5ca14aabb`** | the maintainer's call (2026-12-06): ship it as a carry-chain fix.  **`src/llama-arch.cpp`: `LLM_TENSOR_PLE_CONV1D` → `GGML_OP_MUL_MAT`** (upstream's own line at `45b896262`) — the union D205 should have taken when it declined `7dca4a8da`: the delivery's **graph stands** (D205 unchanged), only the placement **hint** follows upstream.  It moves a 64 KB F16 weight from the host buft to the device buft; no kernel, graph or arithmetic moves.  **Measured** on the fixed tree: `gate-ple-conv.sh` PASS on 3 device arms × 3 repeats, texts **byte-identical to the HOP-2 baseline** `b7776643c85d` / `ff201093826f` / `36fe028f0a23`, the fold fires (`C=8192 T=2 H=9 K=4 dil=3`), both r441 switches inert, faults clean.  **Owed to the HOP-8 re-cut: block `0000`** (the tensor-info table) |
| **status** | **DONE**: 19 upstream commits + 1 delivery fix, guard PASS, ladder 7/7 PASS on tree `496f0abfd` |
| owed | `TODO` **#449**: the per-hop ladder needs a **model-load arm** when a `supports_op` narrowing lands (this class is invisible to `test-backend-ops`, which builds its own tensors) |
| decided | **D205 amended**: the placement hint is upstream's; the graph is still the delivery's |

### The hop's ladder — recorded against tree `496f0abfd`

| # | arm | verdict | evidence |
|---|---|---|---|
| 1 | `validate-set.sh` | **not owed** (no re-cut) | – |
| 2 | coherence | **PASS** | `work/hop-7/coherence-4b-3gpu-final.log` → `1c5d32ac537d` |
| 3 | `gate-prefill-logits.sh` (existing base) | **PASS** | `work/hop-7/prefill-logits-canonical-final.log` → `0.000000` / `100.000 %` |
| 4 | `test-backend-ops -o FLASH_ATTN_EXT` | **PASS** | `work/hop-7/fa-opmatrix.log` → **7754/7754** per ROCm backend |
| 5 | `gate-ple-conv.sh` (the flat-CONCAT commit, #33389) | **PASS** | `work/hop-7/gate-ple-conv-fixed.log` → 3 arms × 3 repeats, fold fires, texts `b7776643c85d` / `ff201093826f` / `36fe028f0a23` == HOP-2, switches inert.  (The pre-fix run, `work/hop-7/gate-ple-conv.log`, is the load-break evidence.) |
| 6 | `gate-inkling-decode.sh` (#33507) | **PASS** | `work/hop-7/gate-inkling-decode.log` → gfx1201: one text across the five switches, `FUSE_TRACE DEPTH_MIX_PRE` 27 / `LOOP_CTRL_MSG_VIEW` 3 / `FILL_PAD` 1, non-Inkling control inert, op oracle `DEPTH_MIX` 44/44 `LOOP_CTRL` 4/4 `PAD` 37/37 `FILL` 10/10, RDNA3_0-only items inert |
| 7 | cross-arch text | **PASS** | 9B Q8_0 1 GPU `-sm layer` = **`aa6691ba9089`** on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`), same tree by bundle |
| 8 | `check-gpu-faults.sh` | **PASS** | every hop-7 log + the kernel journal clean |
| – | `gate-glu-inplace.sh` | **not owed** | `ggml_op_can_inplace`/`GGML_GLU_INPLACE` are untouched by the hop (`git diff` has no `can_inplace` hunk) |

## HOP-8 — 11 commits carried (qwen4 lands; `0301` is now redundant); the REQUIRED re-cut is NOT run yet (STOP before it)

| item | value |
|---|---|
| range | `45b896262..c59af87cb` (11 commits, `HOP-PLAN.tsv` rows 103-113) |
| carry tip / tree | **`c63741289`** / **`e5fa872a44c51f31a72335d5a87df11602a5a4a1`** |
| carried / skipped | **10 carried + `74e7f4465` SKIPPED as genuinely empty**: the whole qwen4 commit (#33626) is already in the delivery tree via `0301` except `src/models/qwen4exp.cpp`, whose 3 conflict hunks resolve to the delivery's adapted file (D201's two adaptations); the resolved tree equalled `HEAD`, so `hop.sh`'s skip path applies; the skip was accepted by the hop's final verification (the state file is removed on completion, so the durable record is this row) |
| conflicts resolved | 1 commit, 3 hunks, **all delivery-wins by D201** (`qwen4exp.cpp`): the MTP-block `flags`, the dense-branch fall-through (no early `return`), and the `n_ff_exp` guard.  `git diff :2:` after the resolution is **empty**, so no upstream capability was dropped; the other 8 files of the commit were already identical |
| guard | **PASS with one accounted phantom**: 7 709 / 1 169→**1 168** / 13 / 171 / 529, 0 LOST of functions.  The "files the delivery adds" drop by 1 is `models/templates/Qwen4-35B-A3B.jinja`: **present in the tree** (verified), but it is no longer *delivery-added* because upstream `c59af87cb` adds it too.  That is the `0301` retirement (D201), not a loss |
| `T-3` / per-line | 23/… `DIFFERS`, and the differential against `5ca14aabb` shows **0 new delivery-side misses**; the per-line T-74 check over every shared file reports only the pre-existing 35 `test-backend-ops.cpp` FA re-expressions (HOP-6's `1f2a5241f`), 0 new |
| build | `~/bin/build-llama-rocm` (`all`) — **ok** |
| coherence | **`1c5d32ac537d`** == HOP-7 |
| the re-cut | **NOT RUN.**  `~/llama.cpp` is clean at `rebase-261206/carry` = `c63741289`, `rebase-261206/up` = `c59af87cb`; no `rebase-261206/set` branch was created.  Next session: `PROCEDURE.md` §6 (apply the 19 blocks, delete `0301`, port its two `qwen4exp.cpp` adaptations into `0010`, fold `1f2a5241f`→`0007`, `f824199cb`→`0004`, `5ca14aabb`→`0000`, then `make-patches/make-release/validate-set/check-rung-file-sets/check-credit`) |
| status | ~~CARRIED, NOT CLOSED~~ → **CLOSED** 2026-12-06: the re-cut was run (see *The HOP-8 re-cut* below) |

### The hop's ladder — recorded against tree `e5fa872a`

| # | arm | verdict | evidence |
|---|---|---|---|
| 1 | coherence | **PASS** | `work/hop-8-coh4b.log` → `1c5d32ac537d` |
| 2 | `gate-prefill-logits.sh` (existing base) | **PASS** | `work/hop-8-kld.log` → `0.000000` / `100.000 %` |
| 3 | `test-backend-ops -o FLASH_ATTN_EXT` | **PASS** | `work/hop-8-fa.log` → **7754/7754** |
| 4 | `gate-ple-conv.sh` (the batch-concat commit) | **PASS** | `work/hop-8-ple-conv.log` → texts `b7776643c85d` / `ff201093826f` / `36fe028f0a23` == HOP-2 |
| 5 | **Qwen4-35B-A3B load + greedy text** | **PASS** | `work/hop-8-qwen4.log` → loads and generates, `sha=791f304ef947` (the HOP-6 break is gone) |
| 6 | `check-gpu-faults.sh` | **PASS** | every hop-8 log + the kernel journal clean |

### The HOP-8 re-cut — 2026-12-06 (the campaign's structural stop, DONE)

The carry chain is not the deliverable: the block set is.  The re-cut rebuilds `patches/` at `c59af87cb` and its
acceptance test is the tree, not a reading (`PROCEDURE.md` §6.3, `TRAPS.md` T-25).

| item | value |
|---|---|
| `set` tree vs `carry` tree | **`e5fa872a44c51f31a72335d5a87df11602a5a4a1` == `e5fa872a44c51f31a72335d5a87df11602a5a4a1`** |
| `set` tip | the working chain in `~/llama.cpp`; the **deterministic** tip `apply-all.sh` prints from `patches/` is **`dcbe46b7a`** (`release.json .tip`, reproduced in a fresh clone and fetched here as `rebase-261206/det`) |
| blocks | **19** = 18 official `0000`-`0017` + the temporary `0300`; `n_default` 20 → 19, `n_temporary` 2 → 1 |
| `0301` | **retired** (D201): its two `src/models/qwen4exp.cpp` adaptations were ported into block `0010` **first**; retirement row in `patches/FILE-SET-RETIREMENTS.tsv` scoped to `81a22ceb7 -> 8e821c729` |
| how the conflicts were resolved | block by block with the carry tree as the oracle; the rung of a file a **later** block also touches was derived mechanically as *carry minus that later block's hunks* (`git apply -R --3way --include=<file>`), which is exact by construction — 4 files needed it (server-context, qwen4exp, unary, kv-region's `find_slot_ring`), the rest resolved hunk by hunk as union / delivery+capability |
| the carry's ported deltas | 13 of them, folded back to the **lowest layer that owns each** — blocks `0003`/`0004`/`0007`/`0010`/`0011`/`0012`/`0014` (`archive/work/patch-restructure/LAYER-MAP.md` §7); the table is in `patches/README.md` → *The r444 re-cut* |
| T-74 per-file presence check | run on every file the guard flagged; the only losses the first pass had were the three carry fixes (`1f2a5241f`, `f824199cb`, `5ca14aabb`), all folded back |
| `validate-set.sh` | **PASS** (19 default patches strict on a fresh tarball, tree `e5fa872a`, 2 optional re-cut, closure, per-rung syntax, credit, file-set reconciliation) |
| `check-rung-file-sets.py` | **PASS**: 0 unexplained (0 loss / 0 gone / 0 shrunk), 785 explained by a decision row, 3 moved, 424 rows from another transition.  The four new rows are D201's (`0301` block, `conversion/qwen4exp.py`, `tests/test-chat.cpp`, `src/llama-vocab.cpp`) |
| `check-credit.sh --strict` | **PASS** — 41 handles, 85 rows, 0 debt; the `@ngxson` row moved `0301` → block `0010`, form `author` → `register` |
| optional artifacts | both **re-cut** on the new tree: `0100` sha `68fb919b2fe6…` tree `9a03eed7a1…`, `0101` sha `d4883da1b247…` tree `0932589633…`, cumulative tree `1e4ea5aef73c…`; `0101`'s cherry-pick applied cleanly, `0100`'s needed one union in `llama-context.cpp` (`extract_outputs()` gains the `t_embd_span` / `output_embd_spans` form) |
| cut | `r444`, base `c59af87cb` (tree `5938a94de3`) — **a mid-re-base cut, no release and nothing tagged** |

**What the re-cut taught (do not re-learn).**

1. **The re-cut's conflicts are not the hop's conflicts.**  A hop resolved the union against the *delivery's* file;
   the re-cut replays the *block patch* against upstream's rewritten file, so a block whose file upstream
   restructured (block `0000` and `0016`'s `server-context.cpp` move, block `0012`'s `load_block`) conflicts at a
   scale the hop never saw.  The mechanical answer is the *rung derivation* above, not a hand-merge: the rung of a
   file is defined as carry-minus-the-later-blocks, and it is computable.
2. **`apply-all.sh`'s tree check is the wrong instrument mid-re-cut** (it compares against `release.json.tree`,
   which still names the previous release) — it exits 1 after applying.  Resolution: build the chain with `git am`
   directly, or accept the exit and check `git rev-parse HEAD^{tree}` by hand.  The real check is step 6.3.
3. **A block patch's `-`/`+` counts are a diff, not an intent.**  `0301`'s retirement, and the four file-set
   rows it needs, only showed up in `check-rung-file-sets.py` — upstream absorbed the files, so no block adds a
   line there any more.  Run it before believing the tree equality means "nothing was lost".
4. **A hop-resolution that re-expresses a delivery line must be folded back, or the re-cut loses it silently.**
   Nine of the thirteen deltas were *carry-chain* work (the three carry fixes, the HOP-3/5/6/7 unions), not block
   content.  They are invisible to `preserve.py` (names survive) and to every text gate; only the tree-equality
   test at the end of the re-cut sees the difference.

## HOP-9 — 24 commits carried, one union in `server-context.cpp`, no re-cut; the ladder found a PRE-EXISTING flake in a release gate

| item | value |
|---|---|
| range | `c59af87cb..230c2d5d6` (24 commits, `HOP-PLAN.tsv` rows 114-137) — **not** `a4e5552db..230c2d5d6`, which is 23: `hop.sh` carries `git rev-list --reverse <range>`, i.e. exclusive of the range's first commit, and that would silently omit #114 (`a4e5552db`, the metal bf16 K/V watch item).  `a4e5552db~1 == c59af87cb` |
| carry tip / tree | **`bdaf8fd18`** / **`0212e70457153df734e909131c880326324bc8bf`** |
| commits that applied silently | **23 of 24** |
| conflicts resolved | **1 commit, 2 hunks, both UNION** (`tools/server/server-context.cpp`, `8b8de44c2` media bitmask): upstream's new `chat_session.has_template()` → `process_mtmd_chat_prompt` branch is kept FIRST, then block `0000`'s `res_type != NONE && prompt.is_string()` branch (its three-line comment kept verbatim) and, in `handle_count_tokens`, upstream's `process_mtmd_chat_prompt` **behind block `0000`'s `!json_is_array_of_numbers(prompt)` guard**.  The one delivery line that moved is the `if` → `} else if` (to chain upstream's branch) — the only delivery line T-74 reports, by name.  The `prompt.is_string()` throw upstream deleted was upstream's own line: `process_mtmd_chat_prompt` takes the session, not a prompt string |
| `T-3` / per-line | **1 409 identical, 1 DIFFERS** (`server-context.cpp`): of its two differing lines, **1 is the delivery's re-expressed `if`** and the other is upstream's own pre-image (`- if (...)`), so **0 delivery lines lost**.  The per-file T-74 presence check over all **1 410** shared files reports **one** miss — that same accounted line |
| watch items | #114 metal bf16 K/V: metal-only + `tests/test-backend-ops.cpp`; the HIP bf16 K/V matrix is green (`fa-opmatrix`, 9879 bf16 K/V instance lines).  #115 the signal handlers landed in `server-common.cpp`/`server.cpp`, **not** `server-context.cpp` (block `0016`'s struct is untouched; the commit applied silently).  #116 erode-check: **no delivery code uses the batch-limit abort as an invariant** (the delivery's `n_tokens` asserts are kernel-shape, not decode limits) and the delivery's own offline tests pass.  #128 vulkan FA flip is a `.comp` shader only — **nothing ported into the HIP path**, by inspection of the commit's file set.  #134 resolved above |
| guard | **PASS** — 7 709 / 1 168 / 13 / 171 / 529, **0 LOST, 0 renamed, 0 added**, exit 0 |
| build | `~/bin/build-llama-rocm` (`all`, BUILD_DIR=`build-rocm`) — ok (40 s, warm) |
| coherence | **`1c5d32ac537d`** == HOP-8 (4B Q8_0, 3 GPU `-sm tensor`, seed 42, temp 0, no `-lv`) |
| spine gates run | `gate-prefill-logits` **PASS** `0.000000` / `100.000 %` (existing base) · `fa-opmatrix` **PASS** `FLASH_ATTN_EXT` **23262/23262** (3 ROCm backends, 4/4 backends passed; iGPU filtered) · `gate-kv-admit` **PASS** (every arm, 4m12) · `gate-prefill-fairness` **PASS** (all arms; see the finding below) · `gate-park-idle-slots` **PASS** · `gate-spec-width-band` **PASS** (4 slots cut to 3, +18.7 % t/s, inert at 1-2) · `gate-glu-inplace` **PASS** (475.37 vs 624.97 MiB, text identical) · `gate-fused-probe-splits` **REPORTED** (7/7 real-model arms PASS; the 9 fixture arches abort = `TODO` #444) · `check-offline-tests` **REPORTED** (the delivery's 5 tests pass; only red is `TODO` #414) · `check-gen-docs` **PASS** · `check-gpu-faults` **PASS** (session window + every hop log) |
| cross-arch | **not owed**: no kernel an RDNA3_0/RDNA3_5 row selects is touched (#114 is Metal, #128 a Vulkan shader, the rest is server/model/other-backend).  `gate-mmb-hc16` is halo-only and MMB is untouched |
| re-cut | **–** (not a structural stop).  `patches/` and `release.json` are **unchanged**; `validate-set.sh` is not owed |
| owed | **`TODO` #450** (`TODO` #414, #444, #446, #449 unchanged) -> the `share split` criterion |
| decided | **D206 OPEN** — the `share split` criterion is a release-gate decision, not a hop resolution |
| state left behind | `rebase-261206/carry` = `bdaf8fd18` (tree `0212e704`), `rebase-261206/up` = `230c2d5d6`, `~/llama.cpp` clean, no hop-range; `build-rocm` built at `0212e704`.  **Deliberately NOT restored**: `~/llama-scratch` is left on `c63741289` (the HOP-8 tree) with `build-rocm` + `build-tests-hop9`(CPU tests) + the HOP-9 CPU test build — they are the attribution arms |

### The finding — `gate-prefill-fairness.sh`'s `share split` arm (a PRE-EXISTING gate defect, not the hop)

The first ladder run failed ONE arm: `share split: 10/13 co-batched step(s) ... worst 129.00`.  **Attributed, not
assumed**:

1. **The same numbers are already in the record.**  `archive/worklog/WORKLOG-20261128.md` (the r377 session) saw
   `10/13`, `worst 129.00`, reproduced them on the **r376 control build**, called it a pre-existing flake — and left
   it as prose, "**not filed as a TODO**".  It is therefore invisible to every later session, and this campaign's
   per-hop ladder had never run this gate at all (no evidence row on any carry tree before today).
2. **Both trees flip, at the same rate.**  Full gate, **9 runs on the hop-9 binary: 4 FAIL / 5 PASS**; **8 runs on
   the HOP-8 tree** (`c63741289`, built in `~/llama-scratch/build-rocm`): **3 FAIL / 5 PASS**.  A standalone
   `share`-arm probe with the gate's own config (`CHUNK=0 DUTY=16`), 2 runs per binary: **1 FAIL / 1 PASS on each**.
   So this HARD arm of a release gate is a **~40 % coin flip at this shape on this box, on either tree** — the
   verdict is not a property of the code under test.
3. **The mechanism is visible in the `-lv 5` census.**  The failing mode's FIRST step prints `id0 budget=2048` — one
   request arrived one whole window before the other, so the pair never re-syncs and the tail splits 917/1131,
   516/1532, 4/516.  The passing mode starts with two `1024/1024` steps and its tail is 4/4.  Every *co-batched* step
   in the failing mode is a clean 1024/1024; only the tail — where a share is correctly capped by the tokens one slot
   has LEFT — is counted "uneven", and 3 tails out of 13 is 77 % against the >= 80 % floor.

So the delivery's max-min split is doing exactly what it should; the **criterion** mis-reads its tail.  That is a
release-gate change (it pins r373/contributor PR #376), so it is **`D206` OPEN** + **`TODO` #450**, with two candidate
fixes and the re-entry condition written down.  The other six arms of the gate (admission, fairness ratio, ITL, lone
prefill, single-request text, census, faults) passed in **every** run, including the failing ones.

## HOP-10 — 20 commits carried (4 union sites), the D203 question MEASURED and closed, and a delivery arm RETIRED (D207)

| item | value |
|---|---|
| range | `230c2d5d6..7258196bf` (20 commits, `HOP-PLAN.tsv` rows 138-157 — the range is correct as written here: its first commit `a105b1924` is NOT `230c2d5d6`, which is HOP-9's last commit already carried) |
| carry tip / tree | **`2c7090679`** / **`38e4586f…`** (4 carry fixes on top of the 20: `8ac6de4ca`, `492e9d617`, `3dc6cf975`, `8d5ec39b3` = D203 adopted **VERBATIM** (the delivery's two qwen4exp fragments dropped after the measurement), `2c7090679` = the dead `#include <mutex>` D207 orphaned) |
| commits that applied silently | **16 of 20** |
| conflicts resolved | **4 commits**: #138 `a105b1924` (1 hunk, **union** — keep the delivery's named `mtp_concat` node + `cb` and the 4-line rationale comment, take upstream's one-matmul reshape); #139 `0a069810e` (2 hunks, **Q2** — upstream's whole-width norm capacity applied to the delivery's 3-D `h_state`, and `hnorm` takes `{ hc_dim }`), which also fixed a **duplicate MTP load loop** my first pass appended into qwen4exp (its head is created INSIDE the trunk loop); #141 `8f50b1db9` (2 hunks, **union** — upstream's `use_mmq_few` declared before the delivery's `ne11_mmvf` verify-band rule and ANDed into it, the delivery's dense MMVQ band kept, the duplicated declaration dropped); #143 `04b24aa53` (1 hunk each in `qwen35.cpp`/`qwen35moe.cpp`, **union** — the delivery's runtime trim and upstream's `d2t` scatter made mutually exclusive, delivery's first; later RETIRED by D207) |
| `T-3` / per-line | **1 404 identical, 6 DIFFERS**, every one accounted by name: `qwen4exp.cpp` 7 lines (the two D203 fragments), `qwen35.cpp`/`qwen35moe.cpp` 2 each (the trim `if` → a bool), `ggml-cuda.cu` 8 (1 the accounted `!use_mmq_few &&` re-expression, 7 NCCL lines that are now upstream's own text — verified present verbatim), `mmvq.cu` 1 (`} break;` structural), `server-context.cpp` 1 (HOP-9's, already accounted).  **0 delivery lines lost** |
| guard | **PASS** — 7 709 / 1 168 / **13 options** / 171 / 529 at the hop; the retirement then drops the option surface to 12 and the env surface by 1, which is **accepted** (D207) and must be `--accept`ed / decision-rowed at the HOP-11 re-cut |
| build | `~/bin/build-llama-rocm` (`all`) — ok, and **green only after `3dc6cf975`**: the D203.2 union aborted at model load (`ggml_mul` / `ggml_can_repeat`) until `h_state` was flattened first |
| coherence | **`1c5d32ac537d`** == HOP-9 |
| spine gates run | `gate-prefill-logits` **PASS** `0.000000` / `100 %` · `fa-opmatrix` **PASS** 4/4 backends + `MUL_MAT type_a=f8_e4m3` 4/4 (#141) · **MTP four-axis** **PASS** (R/P/C/K acceptance 0.360/0.501/0.664/0.689, pos-1 0.678/0.833/0.966/1.000; `draft-mtp` 132.9 vs `none` 95.4 t/s on prose = **+39 %**; `none == draft-mtp` byte-identical at `-n 200` `fd21d987906b` and `-n 3000` `e3a6df3cc6a0`) · `gate-spec-width-band` **PASS** (4 slots cut to 3, 343.3 → 429.9 t/s = **x1.252**) · `gate-spec-reuse-window` **PASS** (3 turns) · `gate-loop-layer-split` **PASS** (`NGPU=2`, #146's placement) · `check-gen-docs` **PASS** (regenerated after the option was removed) · `check-offline-tests` **REPORTED** (the delivery's 5 tests pass, `test-arg-parser` included; only `TODO` #414) · `cross-arch-text` **PASS** `aa6691ba9089` on gfx1100+gfx1151 + the F8 matrix green on both · `check-gpu-faults` **PASS** |
| D203 | **CLOSED, both items ADOPTED on the measurement** — upstream's form measures **+1.9 % decode** and **acceptance 0.68930 vs 0.67071** at identical target text (`DECISIONS.md` D203 has the table) |
| retirement | **D207** — the delivery's `--spec-draft-mtp-vocab` retires in favour of upstream's `d2t` table (the same contributor sent it upstream and upstream merged it).  Code, test, params, docs and the public header field removed on the carry chain |
| owed | **HOP-11 re-cut**: `FILE-SET-RETIREMENTS.tsv` rows for the option/env var/test, and the `--accept` for the LOST surface entries.  `TODO` #414, #444, #446, #449, #450 unchanged; #203-class new row: none |
| decided | **D203 CLOSED** (measured), **D207 DECIDED** (retirement); **D206 stays OPEN** (HOP-9's gate criterion) |
| state left behind | `rebase-261206/carry` = `2c7090679` (tree `38e4586f`), `~/llama.cpp` clean; `build-rocm` built at that tree; `~/llama-scratch/build-rocm` still on the HOP-8 tree (the D203/HOP-9 attribution arm); the two remote boxes on `hop10-check` (tree `bf80caear…` before the 3 fixes) with `build-rocm` built |

**Evidence anchoring.**  The ladder was measured on tree `77b04eb8`; `8d5ec39b3` (D203 verbatim) moved it to
`f3020c1f` and `2c7090679` (a dead `#include <mutex>` that D207 orphaned) to `38e4586f`.  Coherence and the
prefill-logit gate were **re-run and re-recorded on `f3020c1f`**, and an MTP-fireing smoke run confirms the draft
graph still builds on the tip; the
rest is carried on a measured equivalence, not on an assumption: the delta removes two debug labels and one identity
view node, and the K-axis arm reproduces the measured numbers exactly (acceptance `0.68930`, acc per pos
(1.000, 0.741, 0.327), prose text `fd21d987906b`).  The HOP-11 re-cut produces a new tree anyway, where the
whole-release ladder re-anchors everything.

### What this hop taught (do not re-learn)

1. **A union can ADD a duplicate block and no name-based check sees it.**  My first #139 resolution appended upstream's
   second MTP load loop into `qwen4exp.cpp`, where the delivery creates the MTP head inside the *trunk* loop.  T-74 and
   `preserve.py` were both green (nothing lost — something *gained*); the **build** caught it (`load_block` undeclared).
   Read the surrounding function before pasting a hunk that opens its own scope.
2. **The same class, second instance, now with teeth**: the D203.2 union compiled but **aborted at model load**, because
   upstream's norm takes a flat residual and the delivery's `h_state` is 3-D.  A model-load arm is the only instrument
   (`TODO` #449) — `test-backend-ops` builds its own tensors and never loads a GGUF.
3. **`-lv 4` on a text arm manufactures a phantom regression.**  The first long `draft-mtp` run carried `-lv 4` for the
   acceptance census, and `sched_graph_realloc` lines landed inside the generated span: 3669 chars vs the plain arm's
   2738, which reads exactly like a purity break.  The clean re-run is byte-identical (`e3a6df3cc6a0`).  T-20, again.
4. **A retirement is cheap to state and expensive to land**: a public header field, a graph site in four model files, a
   regression test, a CLI option and three generated docs are one arm.

## HOP-11 — the last 12 commits carried (tree `ab818602b`); D202's two engines, the `id == -1` slot contract, and a two-line union that only the LINKER could see.  The re-cut was STARTED and cleanly ABORTED

| item | value |
|---|---|
| range | `7258196bf..8e821c729` (12 commits, `HOP-PLAN.tsv` rows 158-169 — the range is correct as written: `7258196bf` is HOP-10's last and already carried) |
| carry tip / tree | **`870d4521e`** / **`ab818602b846f4c18f279747140b6833f518f44a`** (12 upstream commits + 2 carry fixes: `5d6301bcb` = one `llama_file::path()` accessor, `870d4521e` = the skipped-slot guard in the delivery's MoE MMVQ kernel) |
| commits that applied silently | **9 of 12** (`d80eed8d8`, `4f96610ea`, `50f7bd667`, `c8abb2d84`, `abc7f6f2d`, `527b67126`, `845648f8a`, `04a0341f2`, `8e821c729`) |
| conflicts resolved | **3 commits**: #158 `2ed8d0971` (`common/common.h` + `src/llama-context.cpp`), #164 `a0292428f` (`tests/test-backend-ops.cpp`, 2 hunks), #167 `d27064223` (**6 files**: `ggml-cuda.cu`, `mmf.cu`, `mmid.cu` (13 hunks), `mmq.cu`, `mmvf.cu` (2), `mmvq.cu` (2)) |
| #158 — D202 + its amendment | **the delivery's `sched_copy_experts` wins; upstream's engine stays whole.**  Upstream's #158 edits the body of upstream's per-node expert staging (`upload_experts` / `flush_uploads` around `copy_experts`), and the delivery replaced that body in an earlier re-base with a one-line consult of upstream's slot-map `copy()` — the used-expert staging lives in the scheduler (`ggml_backend_sched_copy_input`, `ggml-cuda/moe-expert-cache.*`), and keeping a second copy would double-stage every host table (block `0008`; `DECISIONS.md` D202's amendment).  `common.h` resolved as the delivery's two KV params + upstream's re-aligned `moe_cache_*` lines.  Upstream's `--moe-cache-mib` engine is untouched and stays dormant behind `moe_cache_size == 0` |
| #164 — F8 contract | pure **union**: both sides append `MUL_MAT_ID` / `MUL_MAT` test cases (the delivery's qwen35 band + packed-mask-hole arms, upstream's F8_E4M3 FA/matmul cases).  Metal-only on upstream's side; the HIP F8 K/V contract does not move |
| #167 — the slot contract | **union, and Q2 where the delivery owns the kernel.**  `ggml-cuda.cu`: upstream's `expert_to_use >= -1` assert + the delivery's "an id may repeat" comment.  `mmid.cu` (13 hunks): the delivery's `mm_ids_write_tile_spec` writer and its 512x10 RDNA fast path take upstream's skipped-slot rule — empty tiles for the `expert < 0` bucket, no seam entry for it, `expert_bounds` written from `n_experts` (NOT `gridDim.x`, which upstream's launch no longer makes equal to it), and the 512x10 bucket sort gains an extra `-1` bucket that sorts LAST (so the real experts keep their compact offsets) plus the dst zeroing; `launcher`/`mmf`/`mmq` take upstream's `dst/nrows/strides` trailing args.  `mmvf.cu`: upstream's `if (channel_x >= 0)` restructure with the delivery's `#pragma unroll 4` and fusion epilogue re-applied inside it.  `mmvq.cu`: upstream's `mul_mat_vec_q` id guard taken, the delivery's deleted `shared_expert` lane not resurrected; the deleted `mul_mat_vec_q_moe` body dropped.  **The delivery's own MoE MMVQ kernel (`mmvq-moe.cu`, where block `0006` moved that kernel) needed the missing half**: `870d4521e` (see the finding below) |
| #169 — HIP dpp | **silent**; `warp_prefix_inclusive_sum` is upstream's function, untouched by the delivery, with the generic shfl loop kept as the fallback for every other type/width.  The delivery's GDN/scan epilogues reach it at `float`, width 32 — same addition order, so bit-identical, which the KLD and the GDN arms confirm |
| the two carry fixes | (1) **`5d6301bcb`** — #158 adds `const char * llama_file::path()` beside the delivery's `const std::string & path()` (block `0012`); the auto-merge kept BOTH declarations, a duplicate scope no name-based check can see (the `TODO` #449 class) and the **build** caught.  Union = one accessor, the delivery's (a superset; upstream's single call site takes a `std::string`).  (2) **`870d4521e`** — see the finding |
| the finding (#167) | **the delivery's `mul_mat_vec_q_moe` indexed the expert table at `0xFFFFFFFF` for an `id == -1`** (`channel_x = (uint32_t) id`): a GPU memory fault in `test-backend-ops -o MUL_MAT_ID`, measured, once upstream's #33618 removed the CUDA exclusion from the skipped-slot cases.  Upstream fixed that kernel in `mmvq.cu`; the delivery had MOVED it to `mmvq-moe.cu` (block `0006`), so the union silently left the delivery's copy unguarded — the T-30 "a replacement is invisible to every gate" class, and the reason a `mul_mat_id` op matrix belongs in this hop's ladder.  The guard zeroes the skipped slot's dst rows and returns before any expert read (upstream's rule); the delivery's fused cascade (fused reduction, GLU q8_1 publish, cold/UVA seam) never emits `-1` |
| the accepted limitation (D208) | the delivery's own `MUL_MAT_ID` consumers pass **no dst** to the compaction helper: the two-dst pair fusion (`mmq.cu`) and the MMB routed path (`mmb.cu`) — upstream's zeroing would cover one output of two, and the MMB path writes its own sorted block output, not the op's dst.  `dst == nullptr` therefore launches **no zeroing blocks** and the kernel skips that section.  No graph in this tree emits an `id == -1` (checked: nothing in `src/` fills an id row with -1) and neither path can be selected from `test-backend-ops`.  `DECISIONS.md` D208 |
| `T-3` / per-line | **21 identical / 13 DIFFERS**, graded by delivery-side lines **present in the tree**: 201 "missing" raw texts reduce to **0 unaccounted** — 113 are D207's retirement (`llama-model.{h,cpp}` 113, `llama-context.cpp` 14, `qwen35*.cpp` 20, `common.h` 1, `tests/CMakeLists.txt` 1), 28 `qwen4exp.cpp` = D207 (18) + D203 verbatim (10), 20 `mmid.cu` + 1 `mmvq.cu` + 1 `mmq.cu` = the enumerated #167 re-expressions, 1 `ggml-cuda.cu` = HOP-10's `!use_mmq_few &&`, 1 `server-context.cpp` = HOP-9's `} else if`.  Every one is a carry-chain delta the re-cut folds (`HANDOFF.md` §3) |
| guard | **PASS**, exit 0, at `870d4521e`: **7 709 / 1 167 / 12 / 171 / 529**, 0 LOST, 0 renamed, 0 added.  The `files` and `option` drops (1 168→1 167, 13→12) are D207's retirement, which is in BOTH the before and after points (it landed at HOP-10) — `TODO` #451 owes the `--accept`s at the re-cut.  (The brief expected the env surface to read 528; it reads **529** on both sides — `LLAMA_ARG_SPEC_DRAFT_MTP_VOCAB` was an argument alias, not an `env`-read name, so the retirement never appeared in that column) |
| build | `~/bin/build-llama-rocm` (`all`) — **ok**, and green only after `5d6301bcb` (the duplicate `path()` overload) |
| coherence | **`1c5d32ac537d`** == HOP-10, re-run on the final tree `ab818602b` |
| re-cut | **NOT RUN — CARRIED, NOT CLOSED.**  Started (`PROCEDURE.md` §6: `rebase-261206/set` from `rebase-261206/up` via `apply-all.sh`), stopped at block `0000`, and **cleanly aborted** (`git am --abort`; `rebase-261206/set` deleted; `~/llama.cpp` back on `rebase-261206/carry` at `870d4521e`, clean, no cherry-pick/merge/hop-range).  `patches/` and `release.json` are **unchanged**.  `TODO` #452 carries the entry point and the finding |
| owed | `TODO` **#452** (the re-cut) and **#451** (D207's retirement rows + `--accept`s, both at the re-cut); **#453** (a newly REACHABLE graph-capture failure, below); #414/#444/#446/#449/#450 unchanged |
| decided | **D208** (the delivery's own `MUL_MAT_ID` consumers pass no dst: no zeroing blocks, documented and unreachable); D202's amendment is SATISFIED and needs no change (the delivery's engine is still primary and active — `gate-gather-mask` 141/423 gathers served from it) |
| state left behind | `rebase-261206/carry` = `870d4521e` (tree `ab818602b`), `rebase-261206/up` = `8e821c729`, `rebase-261206/set` **deleted** (aborted), `rebase-261206/det` = `dcbe46b7a` (the r444 deterministic chain); `build-rocm` built at the carry tree; `~/llama-scratch/build-rocm` = the HOP-10 tree `2c7090679` (the attribution arm, built with the hop's `tests/test-backend-ops.cpp` copied in); `fingon`/`halo` on `hop11-check` = **`5d6301bcb`** (i.e. one commit behind the carry: the `mmvq-moe` guard is not in their bundle — it is unreachable on the dense 9B arm they ran, so `aa6691ba9089` stands) |

### The hop's ladder — recorded against tree `ab818602b`

| # | arm | verdict | evidence |
|---|---|---|---|
| 1 | `validate-set.sh` | **not owed** (no re-cut) | – |
| 2 | coherence | **PASS** | `work/hop-11/coherence-4b-3gpu-final.log` → `1c5d32ac537d` |
| 3 | `gate-prefill-logits.sh` (existing base) | **PASS** | `work/hop-11/kld-final.log` → `0.000000` / `100.000 %` |
| 4 | **`test-backend-ops -o MUL_MAT_ID`** (#167's oracle) | **PASS on the direct arm** (1506/1506 with `GGML_CUDA_DISABLE_VERIFY_GRAPHS=1`); **REPORTED on the capture arm** | `work/hop-11/opmatrix-MUL_MAT_ID.log` + `TODO` #453. The FIRST run faulted in `mul_mat_vec_q_moe` (the `-1` index) — that is the finding `870d4521e` fixes; after it the crash is gone and 1504/1506 pass, the two that remain being the capture-arm shapes |
| 5 | **`gate-gather-mask.sh`** (#167's bitmap non-vacuity) | **PASS** | `work/hop-11/gate-gather-mask.log` → 10/10, `141 of 423 gathers` served by the fine-grained bitmap, coarse/scan text-identical `97a8c2a4929b` |
| 6 | `test-backend-ops -o FLASH_ATTN_EXT` (#164 / #169) | **PASS** — **7760/7760** per ROCm backend, on the final tree | `work/hop-11/opmatrix-FLASH_ATTN_EXT.log`. (An earlier attempt was killed by a concurrent rebuild of the same build dir — a `.so` relink under a running test — so only the uninterrupted run counts, and only that one is recorded) |
| 7 | `test-backend-ops -o MUL_MAT -p type_a=f8_e4m3` (#164) | **PASS** — **132/132** | `work/hop-11/opmatrix-MUL_MAT-f8_e4m3.log` |
| 7b | `test-backend-ops -o ADD_ID` (#167) | **PASS** — **73/73**, upstream's skipped-slot cases included | `work/hop-11/opmatrix-ADD_ID.log` |
| 8 | `check-gen-docs.sh` / `check-shlib-symbols.sh` | **PASS** | gen-docs matches at `870d4521e`; 24 shared libraries, every symbol resolves |
| 8b | `test-backend-ops -o MUL_MAT_ID` with graphs OFF | **PASS** — **1506/1506** (`GGML_CUDA_DISABLE_GRAPHS=1` and `GGML_CUDA_DISABLE_VERIFY_GRAPHS=1` both) | `work/hop-11/opmatrix-MUL_MAT_ID-graphsoff.log`; the classification arms are in `TODO` #453 |
| 9 | cross-arch text | **PASS** | 9B Q8_0 1 GPU `-sm layer` = **`aa6691ba9089`** on gfx1100 (`fingon`) and gfx1151 (`halo`), tree `5d6301bcb` |
| 10 | `check-gpu-faults.sh` | **PASS** (session window clean; the one backend-ops fault is the recorded finding) | every hop-11 log |
| 11 | **`gate-host-pool.sh`** (#158 / D202's amendment) | **PASS** — 61/61 | `work/hop-11/gate-host-pool.log`: 10 text arms byte-identical `83d058e8af9c`, `takeover=0` under both fill faults, the demote/exchange/pool censuses each reported once from the teardown, KLD base PPL 2.9951, and the `cacheoff` arm proves the delivery's **expert-cache arena was allocated in every other arm** (its kill switch removes it) — the primary engine is ACTIVE, not dormant |
| 12 | **`gate-gdn-epi.sh`** (#169's GDN folds) | **PASS** — every arm fires in decode AND in the verify band, bit-identical to its fused-off chain at ub 1/2/4/8/512 | `work/hop-11/gate-gdn-epi-3gpu.log`. **It needs `GPU_MERGED=0,1,2` on this box**: the merged arm's 60 GiB Q8_0 model does not fit one 32 GiB card, and the default single-device pin reads `unable to allocate ROCm0 buffer` — the first run's FAIL was that OOM, not a fold defect (`work/hop-11/gate-gdn-epi.log` is that run) |
| – | the MTP four-axis protocol, `check-offline-tests.sh` | **NOT RUN in this session** — owed by the re-cut's ladder (`MANIFESTS.md` release order), where the tree changes anyway | `HANDOFF.md` §5 |

### The re-cut: where it stopped (and why stopping was right)

Started exactly as `PROCEDURE.md` §6 says.  Block `0000` conflicts in three files; the T-75 derivation
(`carry` minus the later blocks, reverse-applied descending) reverse-applies `0300`..`0013` cleanly for
`src/models/qwen4exp.cpp` and then **conflicts at `0012`**, in `h_state`/grouped-RMS, the `mtp_concat` region and
the retired draft-vocab branch.  Those are the hunks D203 (verbatim adoption) and D207 (retirement) deleted from the
carry chain: the block patch still contains them, so the rung cannot be derived by subtraction alone — the patch must
be re-cut to drop them, which is precisely the fold-in this re-cut exists to perform (`HANDOFF.md` §3's table).
Forcing the merge there would either restore a retired arm or misattribute a D203 change into the wrong layer
(`TRAPS.md` T-63), so the re-cut was aborted rather than hand-merged at the end of a session, and `TODO` #452 records
the entry point, the recipe and the per-hunk rule.

### The #444 repair — 2026-12-07, DONE (`TODO` #444 closed, `INVARIANTS.md` r445)

| item | value |
|---|---|
| what | `test-llama-archs` aborted (exit 134) for nine fixture arches in `ggml_cuda_pool_vmm::free`, freeing **32768 bytes at offset 0** with the pool's top 528 KiB above it.  `GGML_CUDA_POOL_TRACE` named the reserving site: `ggml_cuda_op_dsv4_hc_pre` -> `bf16_src1_cache_put`, i.e. the BF16 src1 cache block is the GRAPH'S FIRST allocation, so the r414 clear at `mul_mat_id`'s exit frees it below that caller's three plain blocks (`pool_stack` cannot see plain `ggml_cuda_pool_alloc` blocks, so "top of the stack" is not "top of the pool") |
| fix | the pool answers `is_newest(ptr, size)` (the block's END is `pool_addr + pool_used`; a wide-band block is never eligible), `pool_stack_pop_dead()` frees only then (otherwise the block waits for the graph-end drain), the stack entry carries the DEVICE pointer and the four push sites pass it |
| folded into | blocks `0012` (`hyperconn.cu`), `0014` (`common.cuh`), `0016` (`mmb.cu`, `ggml-cuda.cu`) — the last block that touches each file |
| tree / tip | **`78c2187e68a9353b2e004353569a87077ff6421d`** / **`5a982b9918b6ad459451b27e8e0a4836d6901de2`** (the set); the same fix was carried onto `rebase-261206/carry` so the two chains stay on one tree |
| gates (on the new tree) | nine fixture arches **green**; `gate-fused-probe-splits` **PASS** (fixture ladder + seven `--kv-unified` server arms, the latter needing **`NGPU=3`** on this box); r414 arm (`GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16 -o MUL_MAT_ID -p f8_e4m3`) **2/2**; `-o MUL_MAT_ID` back to the pre-fix state (no abort, only #453's four value failures); F8 `MUL_MAT` 4/4; `gate-hc-base-copy` PASS; coherence `1c5d32ac537d`; KLD `0.000000 / 100.000 %`; cross-arch `aa6691ba9089` on gfx1100 + gfx1151 from this tree; gate 47 on the re-anchored optional tree; `gate-mixed-kv` **12/12**; `validate-set` PASS |
| what it taught | two wrong variants of `is_newest` (the host wrapper instead of the device pointer; the block's start instead of its end) each **passed the archs fixture while breaking `test-backend-ops`** — a pool-ordering fix is only verified by the arms on BOTH sides of the invariant.  Also: the gate's first two runs read FAIL because two gate instances raced for the GPUs |

### The `#453` repair — 2026-12-07, DONE (`TODO` #453 closed, `INVARIANTS.md` r446)

| item | value |
|---|---|
| what | `test-backend-ops -o MUL_MAT_ID` read **1504/1506 with the multi-token verify graph armed** (NaN for `q3_K n_mats=37 n_used=2 n=3`, ERR ~0.5 for `bf16 n_mats=8 n_used=1 n=4`) and 1506/1506 with `GGML_CUDA_DISABLE_VERIFY_GRAPHS=1`.  The replay guard (`ggml_cuda_graph::src_properties`) recorded each source's `data`/`ne`/`nb` but **not its type**, so the single-node graph entry keyed `{out, n_tokens=3, as->data, shape_sig}` was captured during the `iq3_s n=3 b=1` case and **replayed** for the `q3_K n=3` cases: `iq3_s` and `q3_K` are both 110 B/block (and f16/bf16 both 2 B/element), so every compared field matched and the previous case's kernel ran over the new case's bytes |
| fix | `src_properties` gains `enum ggml_type type`; `ggml_cuda_graph_props_store` records it and `ggml_cuda_graph_props_match` compares it (`data` + `type` + `ne` + `nb` is the complete set a dispatch reads) |
| found with | `GGML_CUDA_GRAPH_TRACE=1` (names every capture) **plus a temporary per-compute dump** of the cache key, the entry pointer and the stored-vs-live source properties — the trace alone says a capture happened, never which ENTRY it landed in.  The instrument is reverted |
| folded into | blocks `0012` (`ggml/src/ggml-cuda/graph.cuh`) and `0016` (`ggml-cuda.cu`) — the last block that touches each file; `rebase-261206/carry` carries the same change as its own commit, so `set^{tree} == carry^{tree}` again |
| tree / tip | **`3f0c644c1b26a2a1acc67a9d98d70e396ed6079f`** / **`1f72a2987af162506aac942dbdc486c36d7814f1`** (the set); optional artifacts still strict, sha256 unchanged, producing trees re-anchored (`0100` `a697355b`, `0101` `6bf5b2f9`, cumulative `524c59fd`) |
| gates (on the new tree) | `-o MUL_MAT_ID` **1506/1506 x3 ROCm backends, exit 0, graphs ON**; `-p type_a=f8_e4m3` 111/111 x3 and the r414 `bf16` arm 111/111 x3; `validate-set` PASS (strict 19/19 → `3f0c644c`, optional strict, rung 0 unexplained, credit 0 debt); coherence `1c5d32ac537d`; KLD `0.000000 / 100.000 %`; cross-arch `aa6691ba9089` (both boxes rebuilt from this tree, in PARALLEL); `gate-optional-build` PASS on `524c59fd`; `check-gen-docs`, `check-credit`, `check-shlib-symbols` green |
| what it taught | the guard was written as "the same objects at the same addresses", but it only *partially* validated that: the node side memcmps the whole header (type included), the source side did not — and the source is where the kernel family is chosen.  A property-set guard must carry every field the DISPATCH reads, not every field that is convenient.  Second lesson: the delivery's own graph-cache comment says the guard runs on every `graph_compute`, so the cost of closing the gap has to be measured, not assumed — the census (`direct=777 replay=26715 capture=390 properties_changed=6`) is identical before and after |


### The re-cut — 2026-12-07, DONE (the campaign's structural stop)

| item | value |
|---|---|
| base / `set` tree vs `carry` tree | `8e821c729` (base tree `746e9b3cf3`) / **`ab818602b846f4c18f279747140b6833f518f44a` == `ab818602b846f4c18f279747140b6833f518f44a`** |
| deterministic tip | **`b46f15a1ddc2d34147761fa1b0808616e33e6a42`** (`apply-all.sh` from `patches/` in a fresh clone; `validate-set.sh` re-applies strictly and reads the tree) |
| blocks | 19 = 18 official `0000`-`0017` + temporary `0300`; 2 optional (`0100`, `0101`), both **strict** on the new tree, unchanged sha256, re-anchored producing trees `3dcd5b1163…` / `eb6b245f83…` / cumulative `359823f1a3…` |
| how the chain was built | `git rebase --onto 8e821c729 c59af87cb` over the r444 block commits (19 picks: 4 conflicted, 5 blocks needed a second pass), every conflict resolved **against the carry tree's text**: the union where both sides survive, the our-side text where the old hunk's base is a fragment a later decision dropped.  Then one `set -> carry` delta pass folded the residue into the block that owns each file (see `patches/README.md` -> *The 261206 re-base re-cut*) |
| the fold-ins | **D207** (the retired `--spec-draft-mtp-vocab` surface, 5 decision rows) -> `0012`/`0013`/`0014`/`0016`/`0017` per file; **D203 verbatim** -> the qwen4exp owning layer; **#167's slot contract** -> `0003` (`mmvf.cu` pragmas) and `0006` (`mmvq-moe.cu` guard, `mmb.cu`/`mmq.cu` D208 sites); `llama-mmap`'s one `path()` accessor -> `0012`; `ggml-cuda.cu`'s `!use_mmq_few` band / `>= -1` assert, `server-context`'s `} else if`, `common.h`'s re-alignment -> `0007`/`0012`/`0014`/`0016`.  `8ac6de4ca` is subsumed by D207 and carries nothing |
| `validate-set.sh` | **PASS** -- 19 default patches strict on a fresh tarball (tree `ab818602b`), both optional strict, cumulative order, closure (5 vs ratchet 32), per-rung syntax (74 vs ratchet 76 -- r444's own residue), credit 0 debt, gen-docs, system-symbol closure, tree hygiene |
| `check-rung-file-sets.py` | **PASS**: 0 unexplained (0 loss / 0 gone / 0 shrunk), 790 explained, 3 moved; the 5 new rows are D207's |
| `check-credit.sh` / `check-gen-docs.sh` / `check-shlib-symbols.sh` | PASS / PASS / PASS (24 libraries) |
| gate 47 (`gate-optional-build.sh`) | **PASS** -- cumulative optional tree `359823f1a3` builds (`all`), 16/16 libraries resolve |
| ladder on the final tree | coherence `1c5d32ac537d`; `gate-prefill-logits` `0.000000` / `100.000 %`; **MTP four-axis** `-n 3000` 27B Q8_0 3 GPU `-sm tensor` acceptance **0.55041/0.81569/0.90309/0.99200**, draft-mtp >= none on all four, prose `plain == draft-mtp` `e0b8d95648be`; `check-offline-tests` **REPORTED** (delivery's 4 green, 4 exempt, one red = `TODO` #414); cross-arch **`aa6691ba9089`** on gfx1100 + gfx1151 **rebuilt from the final tree**; `check-gpu-faults` clean |
| not re-bought | the 13 arms already recorded on `ab818602b` (`fa-opmatrix` 7760/7760, F8 `MUL_MAT` 132/132, `ADD_ID` 73/73, `MUL_MAT_ID` 1506/1506 direct, `gate-gather-mask`, `gate-host-pool`, `gate-gdn-epi`, gen-docs, shlib, faults) -- the tree is identical by construction (`gate-evidence.sh show --tree ab818602b`) |
| `fork-refresh.sh --build --gates` | **PASS without `--push`** -- tree AND tip confirmed (`b46f15a1d` / `ab818602b`), build green, KLD green |
| stopped | **nothing tagged, nothing pushed to the fork, no container publish** -- the pause contract (`HANDOFF.md` §6).  Revision number still the maintainer's to set (`r445` by sequence, `r384` by the tags) |
| state left behind | `rebase-261206/carry` = `870d4521e` (tree `ab818602b`), `rebase-261206/set` = `96fcb554b`… re-cut as the 19-block chain (**same tree**), `rebase-261206/det` still the r444 chain, `recut-backup` = the first rebase pass; `~/llama.cpp` clean |

## Hop row template

```markdown
## HOP-N — <one-line outcome>

| item | value |
|---|---|
| range | `<first>..<last>` (N commits) |
| carry tree | `<sha>` |
| commits that applied silently | N of M  (the rest are the conflicts below) |
| conflicts resolved | `<file>`: <class: union / delivery+capability / D2xx> — <one line what> |
| guard | PASS (`preserve.py --before <up> <carry> --after <up> <carry>`); `RENAMED`: <none / list + proof> |
| build | `~/bin/build-llama-rocm` `all` — ok / <failure + cause> |
| coherence | text `<sha256>` == HOP-(N-1) / `MOVED: <why>` + `<gate>` |
| spine gates run | `<gate>`: `<verdict>` |
| re-cut | `–` / `set==carry <sha>` / defect <ref> |
| owed | <measurement> -> `TODO` #NN |
| decided | <D2xx rows opened or closed> |
| state left behind | branches, `~/llama.cpp` clean: yes/no |
```
