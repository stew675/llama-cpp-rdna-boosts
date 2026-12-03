> **ARCHIVED 2026-12-03 — closed; this is not an open `wip/` campaign any more.**  The climb was parked after
> R08 (`PARKED.md`) because the delivery's blocks are not dependency-closed, and its working branches and shas
> were then deleted — the r383 layer set was delivered from the restructure instead, and the re-base that
> followed it is the successor campaign's (r400).  Keep this for its trap lists and its measured mechanism
> facts; do not climb it and do not re-derive anything from its shas.  The status line below is the state on
> the day it was parked.

# Upstream re-base campaign — 19 default blocks from `919794500` onto `db1165480`

**Status: ACTIVE (started 2026-11-29).**  Target revision: the next delivery `r383` (revision taken from
`git tag --list 'v*-r*' | sort -V | tail -1` + 1, never a flat `rNN` max — see `AGENTS.md`).

This is the same kind of campaign as `archive/work/upstream-rebase-261120/` (r328) and
`archive/work/upstream-rebase-261113/` (r278): replay the delivery's block commits onto a newer upstream
`master` as a **ladder** — one `git cherry-pick` per block ("a rung"), each resolved by hand, built and
coherence-checked before the next — then re-cut the set, `release.json`, the fork branch and the optional
artifacts at the final rung.

## §0 What is being done

| item | value |
|---|---|
| old base (`release.json .base`) | `919794500` (2026-11-20) |
| new base (upstream `master`, snapshotted in `~/llama.cpp`) | `db1165480` (2026-11-29) |
| upstream delta | **247 commits**, 1270 files, +122 762 / −44 021 |
| ladder branch | `rebase-r383` in `~/llama.cpp`, created at `db1165480` (never commit to `master`) |
| shipping reference (the A/B baseline) | `~/llama.cpp/build-rocm/bin-r382` (the r382 `bin/`, saved before the climb) |
| ladder build | `cd ~/llama.cpp && ~/bin/build-llama-rocm` (`build-rocm`, ROCm 10.2.0, VMM **off**) |
| next revision | `r383` |

Nothing in `patches/`, `release.json`, `rdna-boosts-all.patch`, the fork or `optional/` is touched until the
final rung.  `wip/upstream-rebase-261129/` is the record of the climb; it is not part of the delivery.

## §1 Method (one rung at a time)

For each block, in release order (`0000` … `0017`, then `0300`):

```bash
cd ~/llama.cpp && git cherry-pick <block commit>
# resolve every conflict by hand; record every resolution in RUNGS.md
git add -A && GIT_EDITOR=true git cherry-pick --continue
~/bin/build-llama-rocm                       # the whole applied set, never a per-block build
# coherence: same-seed greedy text vs bin-r382, plus the block's own oracle/census/kill switch
```

Exit criteria per rung:

1. every conflict resolved by hand and written into `RUNGS.md` (file, ours-vs-upstream, choice, why);
2. `git grep -n '^<<<<<<<'` empty; no `TODO(rebase)` left in code (list it in the rung log instead);
3. `~/bin/build-llama-rocm` green (`all` targets); no new warnings in touch-path files;
4. coherence: `HIP_VISIBLE_DEVICES=0 llama-cli -m Qwen3.5-4B-Q8_0 -ngl 99 -sm layer -p "The capital of
   France is" -n 20 --seed 42 --temp 0 --no-display-prompt --single-turn`, hashed with
   `scripts/extract-generated.py`, against bin-r382 (`1c5d32ac537d`), plus the block's own gate where it
   has one;
5. the rung commit id recorded.

**FA template instances:** `~/bin/build-llama-rocm` leaves `GGML_CUDA_FA_QUANTS` in the CMake cache.  The
r382 cache names `iq4_nl-iq4_nl`, which only block 05 makes legal (`ggml/cmake/common.cmake`).  Rungs before
block 05 therefore build with:

```bash
EXTRA_CMAKE_FLAGS='-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q4_1-q4_1;q5_0-q5_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;f8_e4m3-f8_e4m3' \
  ~/bin/build-llama-rocm
```

and R05 restores the delivery value (`iq4_nl-iq4_nl` added, and — see R05 — whatever the new upstream
`FA_TYPES`/instance scheme requires).

## §2 Decision points

`DECISIONS.md` is the register.  Two classes:

- **A — subsumption.** upstream landed a feature the delivery also ships; dropping ours is a code deletion
  and stops the climb for the maintainer.
- **B — structural collision.** upstream refactored the surface a feature sits on.  Resolving it is the
  rung's job; it becomes a decision only when the refactor leaves our feature no home (or a better one).

**Current candidate decision points** (probed from the 247-commit delta, before the affected rung):

| id | block(s) | upstream change | class | status |
|---|---|---|---|---|
| D1 | 04, 05 | `94a1e4b72` "refactor & deduplicate FA data loading": tile/mma instances become K/V-type-parameterised (only `f16-f16` instantiated); vec keeps its full type matrix (bf16 predates the base) | B (a better home for our bf16/quantized tile work) | open — investigate at R04/R05 |
| D2 | 08, 10 | `b671865c7` "move the fusion code out of ggml-cuda.cu" (→ `fusion.cu/.cuh`) | B (relocate our dispatcher/fusions) | open — at R08/R10 |
| D3 | 11 | `2a335259c` "Flash Attention with indexed bias"; `c94333133` hy_v4 DSA iSWA | A? (our QSA/indexer/kq-mask path) | open — investigate before R11 |
| D4 | 03, 14, 15 | `d35dc4d9e` "GDN: use replay instead of rollback" (52 files incl. memory modules) | B/A (state model; our chunked GDN + streamed KV sit on it) | open — at R03 |
| D5 | 03, 12 | `7b74cb92d` "graph: read recurrent states in place instead of copying" | B | open — at R03 |
| D6 | 0300 | `dc8e7ebf5` "TP: can assign data to single device" — the Meta split state now treats UNKNOWN as the no-info default and NONE as a positive single-device state; may make `-sm relaxed-tensor` unnecessary | A (retire the temporary block?) | open — at R00 resolution + R18 candidate |
| D7 | 09, 15 | `e7ec6361d` "moe-cache: support experts selected on another backend", `5bacb7c86` "copy all experts of a host weight shared by several nodes" | B/A | open — at R09 |
| D8 | 06, 07 | `8d19519d4` "HIP: few-row MMQ with WMMA for RDNA3.5" (+ `46f4da217` zero blocks) | B/A (our MMB/few-row path) | open — at R06/R07 |
| D9 | 08, 12 | `51ab45e3c` "fuse the top-k MoE weight norm with an additive sum bias" (3 files, overlaps our topk-moe fusions) | A? | open — at R08 |
| D10 | 08, 10 | `922cff91e` "fuse RMS_NORM + MUL + MROPE/IMROPE and tune block size" | B/A (our narrow-norm fusion) | open — at R08 |

Recorded-but-not-a-decision: `ec3dac264` is a HIP DPP/swizzle `warp_reduce_sum` rewrite, **not** an
all-reduce — it does not subsume block 01; it does change `common.cuh`'s helper signatures, which blocks
00/01 must be re-based against.

## §3 Files

| file | what |
|---|---|
| `README.md` | this: what/why/method |
| `COLD-START.md` | self-contained resume point for a new session (state, next rung, traps) |
| `RUNGS.md` | the ladder ledger + one section per rung with every resolution |
| `DECISIONS.md` | the critical-decision register (A/B, evidence, status, maintainer answer) |
| `conflict-map.json` | `probe-conflicts.py` output (per-block conflicted paths) |
| `overlap-map.json` | `probe-overlap.py` output (upstream churn per block file) |
| `probe-conflicts.py`, `probe-overlap.py` | the two probes, copied from the r328 campaign |
