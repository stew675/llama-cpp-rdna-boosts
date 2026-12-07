# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this
file is stale — fix it before starting.

---

## 0. The one-line state

**HOP-1 through HOP-8 are CLOSED, including HOP-8's REQUIRED re-cut: `patches/` + `release.json` now describe
the union tree** (base `c59af87cb`, 19 default patches, tree `e5fa872a`, staged cut `r444`).  The delivery repo is
updated as the climb proceeds (that is the ladder's practice, and this repo is the working branch, not a release
channel); the **tag, the fork refresh and the container publish** wait for the end of the re-base.  The next hop is
**HOP-9** (`c59af87cb..230c2d5d6`, 24 commits, no re-cut).

---

## 1. Where the climb is

| | |
|---|---|
| **campaign** | `wip/upstream-rebase-261206/` — re-base onto the 2026-12-06 snapshot |
| **the cut** | `r444` (2026-12-06, staged), base `c59af87cb` (tree `5938a94de3`), tip **`dcbe46b7a`** (the deterministic `apply-all` value), tree **`e5fa872a`** |
| default set | **19 patches** = 18 official `0000`-`0017` + the temporary `0300`; `0301` **retired** (D201) |
| optional artifacts | both **re-cut** on the r444 tree: `0100` sha `68fb919b2fe6…` tree `9a03eed7a1…`, `0101` sha `d4883da1b247…` tree `0932589633…`, cumulative `1e4ea5aef73c…` |
| **last closed hop** | **HOP-8** — 10 commits carried + `1f2a5241f`/`f824199cb`/`5ca14aabb`, **and its required re-cut** (19 blocks at `c59af87cb` reproducing tree `e5fa872a`) |
| **hop in flight** | none |
| **next action** | **HOP-9**: `wip/upstream-rebase-261206/tools/hop.sh a4e5552db..230c2d5d6` (24 commits, `HOP-PLAN.tsv` rows 114-137), then the per-hop ladder (`PROCEDURE.md` §5.1) |
| **carry tip / tree** | `c63741289` / `e5fa872a44c51f31a72335d5a87df11602a5a4a1` (**unchanged by the re-cut** — the set reproduces it) |
| **upstream snapshot** | `8e821c729` — **pinned** (re-check `git -C ~/llama.cpp rev-parse origin/master`; if it moved, do **not** chase it, T-42) |
| **commits carried so far** | **169 of 169** (all; `74e7f4465` was skipped as already-in-tree via `0301`) |
| **coherence reference** | 4B Q8_0, 3 GPU `-sm tensor`, `--seed 42 --temp 0`, no `-lv` → **`sha=1c5d32ac537d`** (identical on 1 GPU; 9B Q8_0 1-GPU cross-arch = **`aa6691ba9089`** on gfx1201/gfx1100/gfx1151) — **no hop has moved either**, and the re-cut did not either |

**Policy: the gate ladder runs at the END OF EVERY HOP** (`PROCEDURE.md` §5.1, `DECISIONS.md` D204).  Every PASS
is recorded against the TREE with `scripts/gate-evidence.sh record --tree <tree>`; `show --tree e5fa872a` lists
what r444 already owns (see §6).

---

## 2. What HOP-8's re-cut established (do not re-derive)

1. **`0301` is gone and its content is accounted for.**  The two `src/models/qwen4exp.cpp` adaptations live in
   block `0010` (ported **before** the delete, T-61); the other seven files are upstream's, and
   `patches/FILE-SET-RETIREMENTS.tsv` carries **four** D201 rows scoped to `81a22ceb7 -> 8e821c729` (the block,
   `conversion/qwen4exp.py`, `tests/test-chat.cpp`, `src/llama-vocab.cpp`).  `n_default` 19, `n_temporary` 1.
2. **The acceptance test of a re-cut is the tree, not a reading.**  `git -C ~/llama.cpp rev-parse
   rebase-261206/set^{tree}` == `rebase-261206/carry^{tree}` == `e5fa872a44c51f31a72335d5a87df11602a5a4a1`.
   It held only after 13 carry-chain deltas were folded back into blocks `0004`/`0007`/`0010`/`0011`/`0012`/
   `0014`/`0016` — the table is `patches/README.md` → *The r444 re-cut*.
3. **The mechanical way to resolve a re-cut conflict** (invented here, keep it): a file's rung at block `N` is
   **carry minus every LATER block's hunks on that file**, computable exactly with
   `git checkout rebase-261206/carry -- <file>` followed by
   `git apply -R --3way --include=<file> patches/<later block>.patch` (descending).  Four files needed it
   (`server-context.cpp`, `qwen4exp.cpp`, `unary.cu`, `llama-kv-region.cpp`); everything else resolved hunk by
   hunk as union / delivery+capability.  **A re-cut conflict is not a hop conflict**: the hop resolved against
   the delivery's file, the re-cut replays a block PATCH against upstream's rewritten file.
4. **`apply-all.sh`'s tree check compares against `release.json.tree`,** which mid-re-cut still names the previous
   release — it applies the series and then exits 1.  Use it on a fresh clone *after* `make-release.sh`, and
   build the chain with `git am` while cutting.
5. **`check-rung-file-sets.py` is what sees the D201 class.**  Tree equality says the content is right; only the
   rung check says a block lost a FILE because upstream absorbed it.  Run it before believing either.
6. **A `0301`-style temporary block makes the upstream commit that carries it a NO-OP on the carry chain.**
   `74e7f4465` was "skipped as already-in-tree" at HOP-8; that is the signal that a temporary block's feature has
   landed upstream, and the re-cut is where it retires.
7. **`~/llama.cpp` is left on `rebase-261206/set`** (tree `e5fa872a`).  A hop needs `rebase-261206/up` moved to
   the hop's last upstream commit and `rebase-261206/carry` continued — **do not continue the carry from `set`**:
   the set's commits are the blocks, not the upstream carries (`PROCEDURE.md` §1, §2.2).

---

## 3. This session's steps (HOP-9)

```bash
cd ~/llama.cpp
git status                                     # MUST be clean; no CHERRY_PICK_HEAD / MERGE_HEAD / hop-range
git rev-parse rebase-261206/carry              # c63741289 (tree e5fa872a)
git rev-parse origin/master                    # must still be 8e821c729 (T-42)

# 1. the hop's upstream point + the carry branch (PROCEDURE.md §2)
git branch -f rebase-261206/up 230c2d5d6
git checkout -B rebase-261206/carry c63741289
git merge-tree --write-tree --name-only rebase-261206/carry 230c2d5d6 | head -30   # size it first
wip/upstream-rebase-261206/tools/hop.sh a4e5552db..230c2d5d6   # the hop's 24 commits, inclusive
```

HOP-9's watch list (`HOP-PLAN.md` → HOP-9, `TRAPS.md`):

| # | commit | what to watch |
|---|---|---|
| #114 | `a4e5552db` metal bf16 K/V + kv_rows partial chunks | the BF16 K/V contract must stay identical across backends |
| #115 | `df636cd87` server async-signal-safe handlers | `server-context.cpp` — delivery-owned by block `0016`; block `0000` moved the impl out of that file and `0016` re-adds it, so **the rung derivation is `carry minus 0017/0300`** and `0016`'s own struct is where the handlers live |
| #116 | `d293b7dad` batch-limit abort → error | **erode-check**: the delivery's speculator/verify band depends on batch sizing (`gate-spec-width-band.sh`); `check-offline-tests.sh` asserts upstream's own test here |
| #128 | `c3e91d61a` vulkan FA flip shader | **informational only** — do not port it into the HIP path |
| #134 | `8b8de44c2` server/chat media bitmask | `server-common.cpp`/`server-context.cpp`, 4 shared files |

Then the ladder (§5.1 of `PROCEDURE.md`): coherence, `gate-prefill-logits.sh` (canonical, **existing** base,
never `--record`), `test-backend-ops -o FLASH_ATTN_EXT`, the gates `AGENTS.md` → *Pick the gate for what you
changed* names (HOP-9 touches the server: `gate-kv-admit.sh`, `gate-prefill-fairness.sh`, `gate-park-idle-slots.sh`
are the candidates), `check-gpu-faults.sh`, plus `check-offline-tests.sh` for #116.  Cross-arch only if a kernel an
RDNA3_0/RDNA3_5 row selects is touched (then bundle `--not 90075cb0a`, fetch as `hop9-check`, **start both builds in
PARALLEL**, 9B 1-GPU must read `aa6691ba9089`).

`gate-fused-probe-splits.sh` stays `REPORTED` (`TODO` #444) and needs `NGPU=3`; `gate-mmb-hc16.sh` is halo-only.

**Record** (`PROCEDURE.md` §7): `gate-evidence.sh record` rows → `LEDGER.md` row → rewrite this file →
`DECISIONS.md`/`TODO.md` for an open row → `WORKLOG.md` entry → commit and push the delivery repo →
`~/llama.cpp` clean.

---

## 4. Open decisions (blocking)

**None.**  D201–D205 stand and are all DECIDED; D201 is CLOSED with its proof.

---

## 5. Owed, not blocking

| what | when | where |
|---|---|---|
| `TODO` **#449** — the per-hop ladder needs a **model-load arm** when a `supports_op` narrowing lands | next `supports_op` narrowing / the ladder's next revision | `TODO.md`, `WORKLOG.md` 261206.020 |
| `TODO` **#444** — the `test-llama-archs` fixture abort keeps `gate-fused-probe-splits.sh` at `REPORTED` | before any release that needs that gate green | `TODO.md` |
| `TODO` **#446** — the mask-less many-query FA arm has a mechanism proof and a 4.4-4.6× op-level win but **no numeric arm** | before anything is claimed about that launch's arithmetic | `TODO.md` |
| `TODO` **#445** — the qwen4exp PLE conv: op-level A/B of the folded kernel vs upstream's `im2col` form | a follow-up campaign (parked by D205) | `TODO.md` |
| `TODO` **#443** — `gate-arch-variants.sh` re-buy at the next major checkpoint | next major checkpoint (r444 did **not** re-buy it) | `TODO.md` |
| `TODO` **#442** — gate 47 builds the optional tree but never resolves it | next touch of gate 47 | `TODO.md` |
| **a dense Qwen4 smoke run** — no dense checkpoint exists on this box, so the `0010` fall-through is a review read | whenever a dense Qwen4 file appears | `patches/README.md` `0010`, `TODO` #426 (closed) |
| D203's two-tree A/B | HOP-10 | `DECISIONS.md` D203 |
| nothing release-shaped is owed at this point | the tag, the fork refresh and the container publish happen once the **whole** re-base is complete and tested | `AGENTS.md` → Pushing policy |

---

## 6. State left behind (2026-12-06, end of the HOP-8 re-cut)

| | |
|---|---|
| `~/llama.cpp` branch | **`rebase-261206/set`** at `8b7c9637b` (tree `e5fa872a`), working tree **clean**, no cherry-pick / merge / `hop-range` |
| other branches | `rebase-261206/up` (`c59af87cb`), `rebase-261206/carry` (`c63741289`, tree `e5fa872a`), **`rebase-261206/det`** (`dcbe46b7a` = the deterministic `apply-all` chain, fetched from a fresh clone, so `release.json.tip` resolves here), `opt-0100-r444`, `opt-0101-r444`, `opt-all-r444`, `r443-chain`/`r443-src`/`r443-opt*` |
| build | `~/llama.cpp/build-rocm` = tree `e5fa872a` (`all`, ROCm 10.2.0-gfx120X, warm); `~/llama-scratch/build-rocm-optional` = the cumulative optional tree `1e4ea5ae` (gate 47); `~/llama-scratch/build-rocm-mixedkv` = the same tree with the mixed FA quant set (gate-mixed-kv's `--build`) |
| remote boxes' state | `fingon`/`halo` are on `hop8-check` = `7f21fda46` (tree `e5fa872a`, **the same tree** as this cut; the working chain's ids moved with the re-placement rebases, the content did not) with `build-rocm` built at that tree |
| delivery repo | cut `r444`, tree `e5fa872a`, tip `dcbe46b7a`, 19 default + 2 optional (uncommitted at the session end — see the git log) |
| optional-tree evidence | `gate-optional-build` PASS (now also resolving the optional build's symbols) and `gate-mixed-kv` **12/12** on the cumulative tree `1e4ea5ae` (the gate builds its own quant set: `--build`) |
| evidence on `e5fa872a` | `coherence`, `gate-prefill-logits`, `fa-opmatrix`, `gate-ple-conv`, `qwen4-load`, `check-gpu-faults` (HOP-8) + `validate-set`, `check-gen-docs`, `check-shlib-symbols`, `cross-arch-text` (the re-cut) `+ gate-optional-build` on the optional tree |
| remote boxes | `fingon` (gfx1100) and `halo` (gfx1151) on **`hop8-check`** (`7f21fda46`, tree `e5fa872a`) with **`build-rocm` built at that tree**; `rdna-boosts` untouched; `/tmp/r444-carry.bundle` on both.  Nothing pushed to the fork |
| hop logs | `work/hop-8-*.log` (the carried ladder) + `work/hop-8-recut.log`-class evidence in `/tmp` (`validate3.log`, `gate47.log`, `xarch-*.txt`); the r443-era logs are unchanged |

**Traps this session paid for — do not re-pay them:**

* **The re-cut's conflicts are not the hop's.**  Upstream's restructure of a file a block MOVES (`server-context.cpp`)
  turns a block patch into a 5000-line conflict whose "theirs" side is a 5-line call.  Derive the rung (see §2.3),
  do not hand-merge it.
* **A `pkill -f build-llama-rocm` on this box kills the REMOTE builds** (the pattern matches the local `ssh …
  ~/bin/build-llama-rocm` command line, and the ssh client dies with it).  Start them with `setsid nohup … &`
  and poll the log; never pkill by that pattern.
* **A temporary block's retirement needs FOUR file-set rows, not one** (the block + the three files upstream
  absorbed).  `check-rung-file-sets.py` names them; guessing one is a red gate.
* **`CONTRIBUTORS.md` rows that name a retired block make `check-credit.sh` exit 2 with no message** (it shells
  `ls patches/NNNN-*.patch`, gets nothing, and dies).  Move the row to the block that carries the content now.
* **An optional artifact is stale the moment the default tree moves** — validate-set check 8 is the instrument,
  and gate 47 is the build.  Both re-ran here.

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
| 2026-12-06 | **HOP-7** | **19 commits carried, tree `496f0abfd`** — 2 conflicts, **both union** (Inkling `depth_mix` keeps upstream's VEC/192 fallback + the delivery's 256-thread preloading kernel; flat CONCAT keeps both kernels). 17 silent. Guard PASS; T-3 15/73 DIFFERS, only 6 named `inkling2.cu` re-expressions; coherence `1c5d32ac537d`; KLD `0.000000`/`100 %`; FA `7754/7754`; `gate-inkling-decode` PASS; cross-arch `aa6691ba9089`; faults clean. **Found a HOP-6 regression**: `3fcb10c06` (#33190) made the F16 `ple_conv1d.weight` unplaceable, so Qwen4 would not load; fixed on the carry chain as `5ca14aabb` (placement hint → `MUL_MAT`), `gate-ple-conv` PASS with HOP-2-identical texts. `TODO` #449. **7/7 PASS on `496f0abfd`. 102 of 169.** |
| 2026-12-06 | **HOP-8** | **10 carried + `74e7f4465` skipped (already in the tree via `0301`), tree `e5fa872a`.**  The 3 `qwen4exp.cpp` hunks resolve to the delivery's adapted file (D201).  Guard PASS with one D201-accounted phantom.  T-3 0 new delivery-side misses; per-line 0 new.  Coherence `1c5d32ac537d`; KLD `0.000000`/`100 %`; FA `7754/7754`; `gate-ple-conv` PASS; **Qwen4 loads and generates `791f304ef947`**; faults clean.  **169 of 169.** |
| 2026-12-06 | **HOP-8's REQUIRED re-cut** | **DONE — the campaign's structural stop is passed.**  `0301` retired (D201; its two adaptations ported into `0010` first), 13 carry-chain deltas folded back into their blocks, **the 19-block set at `c59af87cb` reproduces tree `e5fa872a` exactly** (deterministic tip `dcbe46b7a`); `validate-set` green (19/19 + 2 optional re-cut), rung file-sets 0 unexplained (785 allowed, 4 new D201 rows), credit green, gen-docs green, shlib 24/24, gate 47 (now also resolving the optional build's symbols, `TODO` #442 closed), gate-mixed-kv via its own `--build`, cross-arch `aa6691ba9089` on gfx1100+gfx1151, `all` build green.  The 13 deltas went to the **lowest layer that owns each file** (0003/0004/0007/0010/0011/0012/0014), not to the last block that touches it; `src/llama-kv-region.cpp`'s `find_slot_ring` carries upstream #32309 too. |
