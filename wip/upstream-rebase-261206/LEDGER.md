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
| HOP-5 | `92f76e5c5..800ae7e23` | 13 | | | | | – | `test-logits-width-probe RS=0` | open |
| HOP-6 | `800ae7e23..ee4671584` | 17 | | | | | – | BF16 `supports_op` proofs, `check-shlib-symbols`, `gate-glu-inplace` | open |
| HOP-7 | `ee4671584..45b896262` | 19 | | | | | checkpoint | `gate-inkling-decode`, `gate-ple-conv`, `gate-glu-inplace` | open |
| HOP-8 | `45b896262..c59af87cb` | 11 | | | | | **REQUIRED** | Qwen4-35B-A3B text, `check-rung-file-sets` | open |
| HOP-9 | `c59af87cb..230c2d5d6` | 24 | | | | | – | `check-offline-tests` (batch-limit arm) | open |
| HOP-10 | `230c2d5d6..7258196bf` | 20 | | | | | – | MTP four-axis, `gate-ple-conv`, `gate-spec-width-band`, `gate-loop-layer-split`, `gate-spec-reuse-window` | open |
| HOP-11 | `7258196bf..8e821c729` | 12 | | | | | **REQUIRED final** | `gate-host-pool`, `gate-gather-mask`, `gate-prefill-logits`, full ladder | open |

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
