# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this
file is stale — fix it before starting.

---

## 0. The one-line state

**HOP-1 is CLOSED and green: 21 of 169 commits carried, tree `1318610e`, the whole per-hop ladder PASS and
recorded.  HOP-2 (`e89795bf7..8f24c2288`, 10 commits, the first spine hop) is the next action.**

---

## 1. Where the climb is

| | |
|---|---|
| **campaign** | `wip/upstream-rebase-261206/` — re-base onto the 2026-12-06 snapshot |
| **delivery release** | **`v18-81a22ceb7-r443`** (amended 2026-12-06, **still untagged**), base `81a22ceb7`, tip **`90075cb0a`**, tree **`947a2145`** |
| optional artifacts | `0100` unchanged; **`0101` re-cut** sha `0551cc12ae57…`, tree alone `88f28be5…`, cumulative `f036207f…` (`release.json.optional_tree`) |
| **last closed hop** | **HOP-1** — 21 commits, ONE conflict (union), ladder 7/7 green |
| **current hop** | **HOP-2** — *staged by `HOP-PLAN.md`, not started* |
| **HOP-2 range** | `e89795bf7..8f24c2288` (10 commits, `HOP-PLAN.tsv` rows 22-31) |
| **carry tip / tree** | **`d4177c5a4`** / **`1318610e40cf7725fbe0023b9158c60dd20f974e`** |
| **upstream snapshot** | `8e821c729` — **pinned** (re-check `git -C ~/llama.cpp rev-parse origin/master`; if it moved, do **not** chase it, T-42) |
| **commits carried so far** | **21 of 169** |
| **coherence reference** | 4B Q8_0, 3 GPU `-sm tensor`, `--seed 42 --temp 0`, no `-lv` → **`sha=1c5d32ac537d`** (identical on 1 GPU; 9B 1-GPU cross-arch = `aa6691ba9089` on gfx1201/gfx1100/gfx1151) — **HOP-1 did not move either** |

**Policy (the maintainer's direction, 2026-12-06): the gate ladder runs at the END OF EVERY HOP**
(`PROCEDURE.md` §5.1, `DECISIONS.md` D204).  A hop closes on a green ladder, not just a green build.  Every
PASS is recorded against the TREE with `scripts/gate-evidence.sh record --tree <tree>` — HOP-1's six rows
are in the ledger for tree `1318610e`.

---

## 2. This session, in order

### Step 0 — preflight (2 minutes; do not skip)

```bash
cd ~/llama.cpp
git status                                     # MUST be clean, and no CHERRY_PICK_HEAD / MERGE_HEAD
git rev-parse --abbrev-ref HEAD                # must be rebase-261206/carry
git rev-parse HEAD                             # must be d4177c5a4c6b5a97d36b69a7b11d284b487fa866
git rev-parse HEAD^{tree}                      # must be 1318610e40cf7725fbe0023b9158c60dd20f974e
git rev-parse rebase-261206/up                 # must be e89795bf7 -> MOVE IT to 8f24c2288 for HOP-2
```

`~/llama.cpp/build-rocm` is built from tree `1318610e` (the HOP-1 tree, `all` profile, ROCm 10.2.0-gfx120X).
`~/llama-scratch` is at the cumulative optional tree `f036207f` with `build-rocm-optional` and
`build-rocm-fa12` built (unchanged this session).

### Step 1 — carry HOP-2 (10 commits, the first spine hop)

```bash
cd ~/llama.cpp
git branch -f rebase-261206/up 8f24c2288          # PROCEDURE.md §2.1 -- hop.sh refuses a short range otherwise
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261206/tools/hop.sh e89795bf7..8f24c2288
```

`HOP-PLAN.md` → *HOP-2* is the file to read first.  Expected **3-5 real conflicts**, all in the union class
except `7dca4a8da` (#26, qwen4exp PLE conv simplification), which is a prime **D2xx stop-and-ask** candidate:
the delivery folded that conv itself at r441, so upstream "simplifying the graph" can remove the shape the
fold matches.

The three named arms for this hop are **`gate-node-budget.sh`** (#22, count upstream's KV-rotation nodes
inside the delivery's budget), **`gate-kv-residency.sh`** (#25, SWA cell reuse beside the delivery's pool and
window provider) and **`gate-ple-conv.sh`** (#26, the fold must still fire).  `5b1ba66b5` (#23) adds a
`kv_rows` capability to the **vec** FA kernel — the path stays **opt-in and OFF** (`LLAMA_KV_ROWS_DISABLE=1`,
a measured loss on RDNA, `INVARIANTS.md` r359); add the capability, do not re-enable it.

> **`hop.sh` is now self-verifying (fixed at HOP-1).**  It records the hop's range in `.git/hop-range`,
> completes a pending pick on `--continue` and then carries the rest of the range, skips a genuinely EMPTY
> pick (recording `skipped=<sha>`), refuses to skip one git declines to start (a merge commit), and **prints
> `carried -- tree` only after checking that every commit of the range carries its `-x` trailer or a skip
> record** — otherwise it exits 2 and lists what is missing.  Before this, `--continue` printed
> `carried -- tree` and exited 0 with half the hop uncarried (HOP-1: 10 of 21).  If you abort a hop, also
> `rm -f .git/hop-range`.  `PROCEDURE.md` §3 contract, §3.3 the mechanical "all carried" proof.

### Step 2 — the guard (mandatory, every hop)

```bash
cd ~/llama.cpp
wip/upstream-rebase-261206/tools/preserve.py --before e89795bf7 d4177c5a4 --after 8f24c2288 rebase-261206/carry
```

**Run it from `~/llama.cpp`** (it shells out to `git diff` in the CWD).  HOP-1 measured **7 709 FA quant
instances / 1 169 files / 13 CLI options / 171 `#define`s / 529 environment variables**, exit 0 — those are
the numbers to hold.  **A `LOST` is a STOP.**

> **Blind spot:** the vec family is not tracked.  HOP-2 **touches `fattn-vec.cuh`** (#23), so count by hand:
> `ls ggml/src/ggml-cuda/template-instances/ | grep -c '^fattn-vec-instance'` = **49** at this tree.

Run `PROCEDURE.md` §3.2's symbol re-grep too, and **the strongest T-3 check this campaign has found** — for
every file both sides touched, compare the delivery's own `+`/`-` line multiset measured `base→r443` against
the same multiset measured `upstream→carry`; they must be **identical** (HOP-1: 13/13 identical, 0 delivery
lines missing).  A difference is a lost, duplicated or re-expressed delivery line.

### Step 3 — build and coherence

`cd ~/llama.cpp && ~/bin/build-llama-rocm` (the `all` profile), then the 4B 3-GPU arm hashed with
`scripts/extract-generated.py`: it must read **`1c5d32ac537d`**, or `MOVED` **plus the gate that sanctioned
it**.

### Step 4 — HOP-2's own ladder (`PROCEDURE.md` §5.1)

Owed every hop: coherence, `gate-prefill-logits.sh` (canonical point, against the **existing** base — never
`--record` to clear a red arm), `test-backend-ops -o FLASH_ATTN_EXT`, the gates `AGENTS.md` names for what
the hop touched (HOP-2: `gate-node-budget`, `gate-kv-residency`, `gate-ple-conv`; `#23`/`#36` touch the vec
FA kernel, so also `gate-fused-probe-splits.sh`'s `--kv-unified` arms with `LLAMA_KV_ROWS_DISABLE=1` as the
control, and `gate-spec-purity.sh` if a decode path moves), the cross-arch arms on `fingon`/`halo` **if a
kernel an RDNA3_0/RDNA3_5 row selects is touched**, and `check-gpu-faults.sh`.  Record every PASS with
`scripts/gate-evidence.sh record --tree <carry tree> --gate <name> --verdict PASS --note "…"`.

`validate-set.sh` is **not** owed unless the hop is a structural stop.

### Step 5 — record and stop cleanly

`PROCEDURE.md` §7: LEDGER row → rewrite this file → `DECISIONS.md` for an open row → `TODO.md` for an owed
measurement → `WORKLOG.md` entry → `~/llama.cpp` clean (no `MERGE_HEAD`, no cherry-pick).

---

## 3. What HOP-1 established (do not re-derive)

* **The HRX backend (#32700) is a pure union.**  It is `GGML_HRX=OFF` by default, so the built
  configuration does not change; the delivery's per-arch variant loader in `ggml-backend-reg.cpp` is
  untouched and the refactoring that this campaign's charter warns about (upstream's `load_best("hip")` vs
  the delivery's `load_all_variants("hip")`) is exactly the hunk that was kept as the delivery's.
* **`gate-arch-variants.sh` is not owed by a `ggml-backend-reg.cpp` resolution that does not move the
  loader.**  HOP-1 added one `ggml_backend_load_best("hrx", …)` line *after* the hip call; the loader body,
  the arch filter and `ggml_backend_score()` are byte-identical.  The AGENTS row names
  `GGML_CUDA_DEVICE_ARCHES` / `ggml_cuda_device_served()` / the `ggml_backend_score()` export /
  `ggml_backend_load_all_variants()` — none of them moved.
* **Upstream `019951ec4` (#33187, one thread per row for `soft_max`/`sum_rows` on short rows) is now in the
  delivery's default path and moves no text on any arch** (4B 3-GPU `1c5d32ac537d`, 9B 1-GPU
  `aa6691ba9089` on gfx1201/gfx1100/gfx1151), with its op-level oracle `SOFT_MAX,SUM_ROWS` at
  **256/256**.  A default-on CUDA kernel change is text-blind in principle; here the op matrix is the
  instrument and it agrees.
* **Transport to the remote boxes works as a tiny bundle**: `git bundle create … carry --not 90075cb0a`
  is **383 KB**; `git fetch <bundle> rebase-261206/carry:hop1-check` on the box, build, run the arm, then
  `git checkout rdna-boosts`.  Never push to the fork outside a release.
* **The r443 ladder's numbers hold at this tree**: FA matrix `7721/7721`, prefill KLD `0.000000` /
  `100.000 %`, shlib symbols `16/16`.

---

## 4. Open decisions (blocking)

**None.**  D201/D202 are decided; D203 is decided in *method* with its A/B owed at HOP-10.  Nothing opened
at HOP-1.

---

## 5. Owed, not blocking

| what | when | where |
|---|---|---|
| `TODO` **#442** — gate 47 builds the optional tree but never RESOLVES it; add `check-shlib-symbols.sh` to `gate-optional-build.sh`, negative-tested on the r443 `0101` cut `f9455b24…` | next touch of gate 47 | `TODO.md` |
| `TODO` **#443** — `gate-arch-variants.sh` re-buy: **not owed by HOP-1** (the variant loader was not moved), deferred by the maintainer's ruling of 2026-12-06 to the **next major checkpoint**.  Any hop that *does* move `ggml_backend_load_all_variants` / `ggml_backend_variant_serves` / `ggml_backend_visible_arches` / `ggml_cuda_device_served` buys it in that hop | next major checkpoint | `TODO.md` |
| r443's **tag** is unblocked (ladder green, `validate-set.sh` green, gate 47 green) — but tagging is a release action: fork refresh + images, and the campaign re-cuts at `8e821c729` anyway | maintainer's call | `AGENTS.md` → Pushing policy |
| `TODO` #427 — adopt the #33504 `past_is_cell` short-conv fix, with its census | HOP-6 | `TRAPS.md` T-60 |
| `0301` retirement row in `patches/FILE-SET-RETIREMENTS.tsv` | HOP-8 | with D201 |
| D203's two-tree A/B | HOP-10 | `DECISIONS.md` D203 |
| kv_rows re-measure on RDNA **if** anyone proposes enabling it | whenever (HOP-2 adds a *vec-kernel* capability on that path — capability only, default stays OFF) | `INVARIANTS.md` r359 stands until then |

---

## 6. State left behind (2026-12-06, end of the HOP-1 session)

| | |
|---|---|
| `~/llama.cpp` branch | `rebase-261206/carry` at **`d4177c5a4`** (tree `1318610e`), working tree **clean**, no cherry-pick / merge |
| `rebase-261206/up` | at `e89795bf7` — it is HOP-2's *start*; **move it to `8f24c2288` before HOP-2** |
| other branches | `r443-chain` (same commit as the r443 tip `90075cb0a`), `r443-src`, `r443-opt0100` (`8bdb9e58f`), **`r443-opt0101` = `b348bfbfe`** (its parent is the default tip, tree `88f28be5`) |
| why the optional branches matter | `scripts/make-patches.sh --optional 0101=<rev>` exports from that commit, and its **parent must be the default tip** |
| build | `~/llama.cpp/build-rocm` = tree `1318610e` (`all`); `~/llama-scratch` = cumulative optional tree **`f036207f`** (clean), with `build-rocm-optional` and **`build-rocm-fa12`** (the mixed-pair build `gate-mixed-kv.sh` needs) |
| delivery repo | `release.json` = `v18-81a22ceb7-r443` (unchanged: the climb does not touch `patches/` until a structural stop); the HOP-1 records are **committed and pushed** (`main` at `be1ff5a3`): HOP-1 ledger row, this file, `WORKLOG.md` 261206.011, `TODO` #443, `PROCEDURE.md` §3/§3.3, `TRAPS.md` T-70/T-71 and the `hop.sh` fix |
| hop logs | `wip/upstream-rebase-261206/work/hop-1/` — coherence (4B 3-GPU, 9B 1-GPU), the FA and SOFT_MAX/SUM_ROWS op-matrix summaries, the prefill-logit run and the shlib check.  Full op-matrix logs (9.7 MB) were left in `/tmp/hop1/` |
| remote boxes | `fingon`/`halo` restored to **`rdna-boosts` (r441, `e2abacd0e`)**, clean.  Each now also has **`hop1-check` = `d4177c5a4` (tree `1318610e`)** and **`build-rocm` rebuilt at that tree** (so their build is one hop *ahead* of r443 now, not at r443) and `/tmp/hop1-carry.bundle`.  Nothing pushed to the fork |
| `~/bin` | local-only repo (the FA pair default = the delivery's 7) |

**Traps this session paid for — do not re-pay them:**

* **`tools/hop.sh --continue` was a no-op** (now fixed, see §2 Step 1).  If a hop stops on a conflict, check
  `git log --oneline <hop start>..HEAD | wc -l` against the hop's commit count before believing a
  `carried -- tree …` line.
* **`git log --oneline <range> --not carry` is NOT empty after a cherry-pick carry** — cherry-pick rewrites
  the sha.  Verify with the commit count plus the subject set, or per-commit `git patch-id --stable` (HOP-1:
  20/21 same patch-id; only the resolved commit differs, which is expected).
* **A remote box's build cache pins the old FA pair list** (their `~/bin/build-llama-rocm` passes no
  `-DGGML_CUDA_FA_QUANTS`).  `fingon`/`halo` already carry the seven-pair list, so a plain rebuild works;
  a fresh box needs the list passed once or the build dir deleted — **never** edit the cache.
* **A CMake `file(GLOB)` is evaluated at configure time**; a renamed/added template-instance TU needs a
  reconfigure.
* **`scripts/gate-optional-build.sh` refuses a dirty `--path`** (`~/llama-scratch`).
* **A prefill-logit base recorded before the `-ch<N>` tag is not found** by `gate-gqa6-fold.sh` — rename the
  base + `.meta`, **never `--record`** to clear an arm.
* `scripts/scratch-tree.sh` configures only when the build dir's cache is **absent** — delete a stale build
  dir, do not edit its cache.
* The `MANIFESTS.md` *Promotion re-cut* placement is **a review judgement**: place at **file granularity,
  at the earliest rung that accepts the file** (`work/place-hunks.py` prints the owner table).

---

## 7. Session log of this campaign

| session | hops | outcome |
|---|---|---|
| 2026-12-06 | HOP-0 | campaign opened; baseline measured and guarded; HOP-1 staged |
| 2026-12-06 | (r443, not a hop) | the delivery re-cut at `90075cb0a`: the FA instance retirement + the `0101` fix + the `q4_1`/`q5_0` retirement; HOP-0 re-taken there |
| 2026-12-06 | (r443 debt, not a hop) | r443's owed 7-arm ladder run and green (coherence reference `1c5d32ac537d`); the ladder found the optional `0101` artifact UNRUNNABLE (ten undefined tile-case symbols) and it was re-cut with the proper fix; gate 47 PASS, `gate-mixed-kv.sh` 12/12; HOP-1 sized at ONE conflicting file (`ggml-backend-reg.cpp`) |
| 2026-12-06 | **HOP-1** | **21 commits carried, tree `1318610e`.** One conflict (`ggml-backend-reg.cpp`, HRX #32700) resolved as a pure **union**; T-3 read 12 auto-merged shared files and proved the delivery's line multiset identical in all 13; guard PASS with the r443 baseline counts (7 709 / 1 169 / 13 / 171 / 529); build ok; **coherence `1c5d32ac537d` == HOP-0**; ladder 7/7 green (prefill KLD `0.000000` / `100.000 %`, FA `7721/7721`, SOFT_MAX+SUM_ROWS `256/256`, cross-arch `aa6691ba9089` on gfx1201/gfx1100/gfx1151, GPU faults clean, shlib 16/16), all recorded against tree `1318610e`. Tool fix: `hop.sh --continue` (was silently half-carrying a hop). 21 of 169 carried. |
| — | **HOP-2** | ← **this session starts here** (`e89795bf7..8f24c2288`, 10 commits, first spine hop) |
