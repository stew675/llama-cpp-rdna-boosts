# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this
file is stale — fix it before starting.

---

## 0. The one-line state

**HOP-1 through HOP-10 are CLOSED.**  HOP-8's required re-cut is done (`patches/` + `release.json` describe the union
tree at base `c59af87cb`, 19 default patches, tree `e5fa872a`, staged cut `r444`); HOP-9 carried 24 commits and HOP-10
carried 20 more — **neither touched `patches/` or `release.json`**.  **`D203` is CLOSED on a measurement** (both
qwen4exp changes adopted) and **`D207` RETIRED the delivery's `--spec-draft-mtp-vocab`** in favour of upstream's `d2t`
table.  The delivery repo is updated as the climb proceeds; the **tag, the fork refresh and the container publish**
wait for the end of the re-base.  The next hop is **HOP-11** (`7258196bf..8e821c729`, 12 commits) = the **REQUIRED
final re-cut**, and it is the last one.

---

## 1. Where the climb is

| | |
|---|---|
| **campaign** | `wip/upstream-rebase-261206/` — re-base onto the 2026-12-06 snapshot |
| **the cut** | `r444` (2026-12-06, staged), base `c59af87cb` (tree `5938a94de3`), tip **`dcbe46b7a`** (the deterministic `apply-all` value), tree **`e5fa872a`** |
| default set | **19 patches** = 18 official `0000`-`0017` + the temporary `0300`; `0301` **retired** (D201) |
| optional artifacts | both re-cut on the r444 tree: `0100` sha `68fb919b2fe6…` tree `9a03eed7a1…`, `0101` sha `d4883da1b247…` tree `0932589633…`, cumulative `1e4ea5aef73c…` |
| **last closed hop** | **HOP-10** — 20 commits carried + 3 carry fixes, tree `77b04eb8`, D203 measured/closed, D207 retirement, ladder green |
| **hop in flight** | none |
| **next action** | **HOP-11** (the FINAL, REQUIRED re-cut): `wip/upstream-rebase-261206/tools/hop.sh 7258196bf..8e821c729` (12 commits, rows 158-169), then `PROCEDURE.md` §6 — the re-cut — then the whole-release ladder |
| **carry tip / tree** | **`2c7090679`** / **`38e4586f…`** (D203 adopted VERBATIM + the dead include D207 orphaned) |
| **upstream anchor** | `rebase-261206/up` = **`7258196bf`**; the **snapshot tip is `8e821c729`** = HOP-11's last commit (re-check `git -C ~/llama.cpp rev-parse origin/master`; if it moved, do **not** chase it, T-42) |
| **commits carried so far** | **157 of 169** (`HOP-PLAN.tsv` rows 1-157; the climb stands at `7258196bf`) — the remaining **12 are HOP-11** |
| **coherence reference** | 4B Q8_0, 3 GPU `-sm tensor`, `--seed 42 --temp 0`, no `-lv` → **`sha=1c5d32ac537d`** (identical on 1 GPU; 9B Q8_0 1-GPU cross-arch = **`aa6691ba9089`**) — **no hop has moved it**, HOP-9 included |

> **`hop.sh`'s range is EXCLUSIVE of its first commit** (`git rev-list --reverse "$RANGE"`).  HOP-9's brief said
> `a4e5552db..230c2d5d6` "the 24 commits, inclusive" — that range is **23** and silently omits #114.  The exact form
> for a hop whose first commit is `F` and last is `L` is **`F~1..L`** (HOP-9 ran `c59af87cb..230c2d5d6` = 24, because
> `a4e5552db~1 == c59af87cb`).  Always check with `git rev-list --count <range>` before carrying.

**Policy: the gate ladder runs at the END OF EVERY HOP** (`PROCEDURE.md` §5.1, `DECISIONS.md` D204).  Every PASS is
recorded against the TREE with `scripts/gate-evidence.sh record --tree <tree>`; `show --tree 0212e704` lists what
HOP-9 owns.

---

## 2. What HOP-10 established (do not re-derive)

1. **`D203` is CLOSED on a measurement**, not on a reading: upstream's qwen4exp form measures **+1.9 % decode** and
   **acceptance 0.68930 vs 0.67071** at identical target text, so both of its changes are the shipped form
   (`DECISIONS.md` D203 has the table and the exact arm).  The MTP four-axis protocol is green on it (R/P/C/K
   acceptance 0.360/0.501/0.664/0.689; `draft-mtp` 132.9 vs `none` 95.4 t/s on prose; `none == draft-mtp`
   byte-identical at `-n 200` **and** `-n 3000`).
2. **`D207` retired the delivery's `--spec-draft-mtp-vocab`.**  Upstream's `d2t` table is what ships.  **No GGUF on
   this box carries a `d2t` tensor**, so the trim capability is inert here — that was measured and accepted.  The
   retirement removed a public header field, four graph sites, the option + env alias, a test and three generated
   docs; `preserve.py`'s surface therefore reads **12 CLI options / 528 env vars** from now on, and **the HOP-11
   re-cut owes the `FILE-SET-RETIREMENTS.tsv` rows + an `--accept` per name** (`TODO` #451).
3. **A union can ADD a duplicate block** and no name-based check sees it (T-74 and `preserve.py` were green): my
   first #139 pass appended upstream's second MTP load loop into `qwen4exp.cpp`, whose head is created INSIDE the
   trunk loop.  The **build** caught it (`load_block` undeclared).  Read the enclosing function before pasting a hunk.
4. **A union can also compile and then abort at model load**: upstream's whole-width MTP RMS assumes a flat
   `[hc_dim, n_tokens]` residual and the delivery's `h_state` is 3-D, so the union needs `ggml_reshape_2d` first
   (`3dc6cf975`).  `test-backend-ops` cannot see this class; only a real load can (`TODO` #449).
5. **`-lv 4` on a text arm manufactures a phantom purity break** (the T-20 rule, paid again): `sched_graph_realloc`
   lines land inside the generated span, so 3669 chars vs 2738 reads exactly like a divergence.
6. **The dispatch union shape at `ggml-cuda.cu`**: upstream's `use_mmq_few` is declared **before** the delivery's
   `ne11_mmvf` verify-band rule and ANDed into its `if`; the delivery's RDNA4/3_5 dense MMVQ band stays after it and
   must not re-declare `use_mmq_few`.

---

## 3. This session's steps (HOP-11 — the final hop, then the REQUIRED re-cut)

```bash
cd ~/llama.cpp
git status                                     # MUST be clean; no CHERRY_PICK_HEAD / MERGE_HEAD / hop-range
git rev-parse rebase-261206/carry              # 2c7090679 (tree 38e4586f)
git rev-parse origin/master                    # 8e821c729 expected (T-42)

git branch -f rebase-261206/up 8e821c729
git checkout -B rebase-261206/carry 2c7090679
git merge-tree --write-tree --name-only rebase-261206/carry 8e821c729 | head -30   # size it FIRST
wip/upstream-rebase-261206/tools/hop.sh 7258196bf..8e821c729                       # 12 commits, rows 158-169
```

HOP-11's watch list (`HOP-PLAN.md` → HOP-11, `TRAPS.md`) — **`D202` lives here**, and so does the last of the
delivery's spine:

| # | commit | what to watch | owed after |
|---|---|---|---|
| #158 | `2ed8d0971` moe-cache pipelined direct I/O | **D202 + its 2026-12-07 amendment — read it before resolving this one.** Keep upstream's engine WHOLE and re-apply the delivery's two small adaptations (`llm_split_mode_is_tensor_like`, the `GGML_OP_RESHAPE` `n_used` cross-check). **The delivery's MoE cache stays the PRIMARY, ACTIVE engine** (the CUDA `moe_cache_*` one, on by default); upstream's `llama_moe_cache` may co-exist but must stay behind `--moe-cache-mib` (`moe_cache_size == 0` by default) with no coupling. A resolution that makes upstream's the default is a delivery-arm replacement = **stop and ask** | `gate-host-pool.sh` (its census is the non-vacuity check) + `gate-prefill-logits.sh` on the host-expert shape |
| #164 | `a0292428f` metal native F8_E4M3 | other backend; keep the F8 K/V contract identical across backends | FA matrix |
| #167 | `d27064223` skip `id == -1` slots in `MUL_MAT_ID`/`ADD_ID` | **union into the delivery's `mmid.cu`**, and prove the used-expert **bitmap** still reports the same set | `gate-gather-mask.sh` + a <=31-token `GGML_OP_OFFLOAD_MIN_BATCH` arm |
| #169 | `8e821c729` HIP dpp `warp_prefix_inclusive_sum` | `vendors/hip.h` + a reduction the delivery's GDN/scan epilogues use | `gate-prefill-logits.sh` (`--sm tensor` for the all-reduce arm) + the GDN folds' bit-identity |

**Deltas the re-cut must FOLD INTO THE BLOCKS** (a hop resolution that re-expressed delivery code is invisible
to `preserve.py` and to every text gate; only the re-cut's tree-equality test sees it — HOP-8 found 13 of them):

| from | what | goes to |
|---|---|---|
| HOP-10 | the D207 retirement: the public `mtp_draft_vocab` field, `llama_context::mtp_draft`, the subset machinery, the option + env alias, 4 graph sites, the test, and the dead `#include <mutex>` | `0010`/`0012`/`0013`/`0016` whichever owns each file, **and the `FILE-SET-RETIREMENTS.tsv` rows** (`TODO` #451) |
| HOP-10 | D203 verbatim: qwen4exp's MTP `eh_proj` + hidden norm now read exactly as upstream's two commits | `0010` |
| HOP-10 | `ggml-cuda.cu`: `use_mmq_few` declared before the delivery's `ne11_mmvf` verify-band rule and ANDed into it | `0004`/`0005` (whichever owns the dispatch) |
| HOP-10 | `qwen35.cpp`/`qwen35moe.cpp`: upstream's `d2t` assert (the delivery's trim is gone, so this is now upstream's line alone) | `0012` |
| HOP-9 | `server-context.cpp`: one line re-expressed (`if` → `} else if` to chain upstream's chat-template branch) | `0016` |
| — | `8ac6de4ca` (the d2t stand-down guard) is **subsumed** by D207 — the function it edited no longer exists; nothing to fold | – |

Then **the re-cut** (`PROCEDURE.md` §6) — this hop OWES it:
`patches/` at `8e821c729`, `0300` still temporary (only `0301` retired), **plus D207's retirement rows**, then
`make-patches.sh` / `make-release.sh` / `validate-set.sh` / `check-rung-file-sets.py` / `check-credit.sh` /
`check-gen-docs.sh` / `check-shlib-symbols.sh` / gate 47 / the optional artifacts re-cut, and `set==carry` by TREE.
Then the whole-release ladder (`MANIFESTS.md` → *Release cycle*), `check-offline-tests.sh`, the cross-arch arms — and
**STOP**.  The tag, `fork-refresh.sh --push` and the container publish are an AUTHORIZATION STOP (`AGENTS.md` →
session budget, gate A): prepare them, report the findings, and wait for the maintainer's sign-off.  The revision
number comes from the release tags (`git tag --list 'v*-r*' | sort -V | tail -1` + 1), never from a flat max over
every `rNN` in the docs.

---

## 4. Open decisions

**`D206` is still OPEN and still not blocking** (the `share split` criterion, `TODO` #450 — the maintainer's call on a
release gate).  Everything else is DECIDED: D201, D202 (payable at HOP-11), D203 **CLOSED**, D204, D205, D207.

---

## 5. Owed, not blocking

| what | when | where |
|---|---|---|
| **`TODO` #451** — the D207 retirement's re-cut bookkeeping (`FILE-SET-RETIREMENTS.tsv` rows, `--accept`s) | **HOP-11's re-cut (mandatory)** | `TODO.md` #451 |
| **`TODO` #450** + **`D206`** — the `share split` arm's false `10/13` (~40 % of runs on both trees) | the maintainer's decision, then 10/10 clean runs | `TODO.md` #450, `DECISIONS.md` D206 |
| **`TODO` #414** — `test-quant-type-selection` vs block 03 (the only red in gate 49) | a decision, then regenerate-or-fix | `TODO.md` |
| **`TODO` #444** — the `test-llama-archs` fixture abort keeps `gate-fused-probe-splits.sh` `REPORTED` | before any release that needs it green | `TODO.md` |
| **`TODO` #446**, **#445**, **#443**, **#449** | unchanged from HOP-9's list | `TODO.md` |
| **the release itself** | after HOP-11's re-cut and the whole-release ladder | `AGENTS.md` → Pushing policy |

---

## 6. State left behind (2026-12-07, end of HOP-10)

| | |
|---|---|
| `~/llama.cpp` branch | **`rebase-261206/carry`** at **`2c7090679`** (tree `38e4586f`), clean, no cherry-pick / merge / `hop-range` |
| other branches | `rebase-261206/up` (**`7258196bf`**), `rebase-261206/set` (`8b7c9637b`, tree `e5fa872a` — the r444 block chain), `rebase-261206/det` (`dcbe46b7a`) |
| build | `~/llama.cpp/build-rocm` = tree `38e4586f` (`all`, warm); `~/llama-scratch/build-rocm` = the HOP-8 tree (`c63741289`) — the D203/HOP-9 attribution arm; `~/llama-scratch/build-tests-hop9` = a CPU test build |
| remote boxes | `fingon`/`halo` on **`hop10-check` = `492e9d617`** (the D207 retirement; i.e. before `3dc6cf975`/`8d5ec39b3`/`2c7090679`, so re-bundle before trusting a cross-arch arm from them) with `build-rocm` built at that tree.  `fingon` needed a stale `llama-server` (23.6 GB VRAM) killed before its arm could load |
| delivery repo | cut `r444` (tree `e5fa872a`, tip `dcbe46b7a`), 19 default + 2 optional; HOP-9 and HOP-10 records committed |
| evidence | coherence + `gate-prefill-logits` re-recorded on `f3020c1f`; the rest on `77b04eb8` (see the ledger's anchoring note) — coherence, `gate-prefill-logits`, `fa-opmatrix` (+ F8 `MUL_MAT`), `mtp-four-axis`, `gate-spec-width-band`, `gate-spec-reuse-window`, `gate-loop-layer-split`, `check-gen-docs`, `cross-arch-text`, `check-gpu-faults` (PASS) + `check-offline-tests` (REPORTED) |

**Traps this session paid for — do not re-pay them:**

* **A union can ADD a duplicated scope** — the build is the only oracle.  And a union can compile yet **abort at
  model load**; only a real GGUF load catches it (`TODO` #449).
* **`-lv 4` on a text arm** produces a phantom purity break (T-20).
* **A gate that flips is not a hop's regression** until the *previous* tree flips too (HOP-9's `share split`).
* **A stale `llama-server` on a remote box** (23.6 GB held) makes a model load fail as "unable to allocate buffer";
  check `rocm-smi --showpids` before believing a cross-arch arm's failure.
* **A retirement's `--accept` is owed at the NEXT re-cut**, not at the hop that made it.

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
| 2026-12-07 | **HOP-10** | **20 commits carried (4 union sites), tree `77b04eb8`** + 3 carry fixes; guard PASS; T-3 1 404 identical / 6 DIFFERS all accounted, 0 delivery lines lost; coherence `1c5d32ac537d`; KLD `0.000000`/`100 %`; FA + F8 `MUL_MAT` 4/4; **`D203` CLOSED (measured: +1.9 % decode, acceptance 0.68930 vs 0.67071, identical text)**; **`D207` retirement of `--spec-draft-mtp-vocab`**; MTP four-axis green (+39 % vs plain, purity at both lengths); `gate-spec-width-band` x1.252; `gate-spec-reuse-window`; `gate-loop-layer-split`; cross-arch `aa6691ba9089`; `check-offline-tests` REPORTED (`TODO` #414).  Traps paid: a duplicated `qwen4exp` load loop (build caught), a 3-D/flat norm mismatch (model load caught), and a phantom purity break from `-lv 4`. |
