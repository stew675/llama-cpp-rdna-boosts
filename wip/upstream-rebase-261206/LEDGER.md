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
| HOP-1 | `81a22ceb7..e89795bf7` | 21 | | | | | – | per-hop ladder (`PROCEDURE.md` §5.1) | open (**r443 debt CLOSED 2026-12-06**; carry is the next action) |
| HOP-2 | `e89795bf7..8f24c2288` | 10 | | | | | – | `gate-node-budget`, `gate-kv-residency`, `gate-ple-conv` | open |
| HOP-3 | `8f24c2288..6d0716cff` | 13 | | | | | – | | open |
| HOP-4 | `6d0716cff..92f76e5c5` | 9 | | | | | checkpoint | `gate-prefill-logits --family-switch`, `test-backend-ops -o FLASH_ATTN_EXT` | open |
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
