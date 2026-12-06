# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this
file is stale — fix it before starting.

---

## 0. The one-line state

**HOP-0 is closed at `r443`. Nothing has been carried yet (`0 of 169`). HOP-1 is staged and dry-run
verified. `r443`'s gate ladder is OWED and is the first thing this session does — before the carry.**

---

## 1. Where the climb is

| | |
|---|---|
| **campaign** | `wip/upstream-rebase-261206/` — re-base onto the 2026-12-06 snapshot |
| **delivery release** | **`v18-81a22ceb7-r443`**, base `81a22ceb7`, tip **`90075cb0a`**, tree **`947a2145`** |
| **last closed hop** | **HOP-0** (baseline, 2026-12-06, re-taken at r443) |
| **current hop** | **HOP-1** — *staged, not started* |
| **HOP-1 range** | `81a22ceb7..e89795bf7` (21 commits) |
| **upstream snapshot** | `8e821c729` — **pinned**. Re-check `git -C ~/llama.cpp rev-parse origin/master`; if it moved, do **not** chase it (T-42) |
| **commits carried so far** | **0 of 169** |

**Policy change (the maintainer's direction, 2026-12-06): the gate ladder runs at the END OF EVERY HOP,
starting at the end of HOP-1.** It used to be "once, at the final re-cut". So every hop now closes on a
green ladder, not just a green build. `PROCEDURE.md` §5/§8 and `README.md` §5 say what that ladder is.

---

## 2. This session, in order

### Step 0 — preflight (2 minutes; do not skip)

```bash
cd ~/llama.cpp
git status                                     # MUST be clean, and no CHERRY_PICK_HEAD / MERGE_HEAD
git rev-parse --abbrev-ref HEAD                # must be rebase-261206/carry
git rev-parse HEAD                             # must be 90075cb0ac4b03efc79d8a87aaca260439da99f3
git rev-parse HEAD^{tree}                      # must be 947a214520b899e70bb085fd06f68257e1643c6f
git -C ~/llama-cpp-rdna-boosts rev-parse --short HEAD
```

If `HEAD` is not `90075cb0a`: `git checkout -B rebase-261206/carry 90075cb0a`. If the tree does not match,
something edited the checkout — diagnose before carrying, never carry onto a dirty baseline.

`~/llama.cpp/build-rocm` is **already built from this exact tree** (tree `947a2145`, binary `llama-cli`),
so the first gate arms need no build. `~/llama-scratch/build-rocm-optional` is also built (the cumulative
optional tree `1f831c3b`, gate 47 PASS).

### Step 1 — r443's OWED gate ladder, **before** the carry

**Why before:** these gates belong to the tree we are about to carry 169 commits onto. If one fails *after*
the carry, the failure is ambiguous between r443 and the hop. It costs one ladder now and saves a bisect.

Commands and pass criteria are in `LEDGER.md` → **"r443 gate debt"**. Tick them off there, then close the
debt row. **Do not re-record a prefill-logit base to make a gate pass** — the base IS the known-good
reference; `--record` is for establishing a new canonical point, never for clearing a red gate.

Then `~/llama-cpp-rdna-boosts/scripts/gate-evidence.sh record --tree 947a2145 --gate <gate> --verdict PASS
--note "..."` for each, so the evidence follows the tree (a release re-runs only what the tree still owes).

### Step 2 — carry HOP-1

```bash
cd ~/llama.cpp
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261206/tools/hop.sh 81a22ceb7..e89795bf7
```

`hop.sh` refuses a dirty tree, a wrong branch or a range that is not on `rebase-261206/up` (currently at
`e89795bf7`, correct for this hop). It carries **one upstream commit at a time** and stops at the **first**
conflict (`git cherry-pick -x`). On a stop it prints both sides' read commands.

Resolve with `PROCEDURE.md` §3.1 — the three questions, in order:
**Q1 union** (the answer ~90 % of the time) → **Q2 delivery mechanism + upstream capability** →
**Q3 that is a DECISION: `git cherry-pick --abort`, write the row in `DECISIONS.md`, STOP AND ASK.**

Then `PROCEDURE.md` §3.2 — grep every delivery symbol back in for each file you resolved (a cherry-pick can
drop a whole *definition* and still build).

Resume with `hop.sh --continue`; it re-enters the loop.

### Step 3 — the guard (mandatory, every hop)

```bash
cd ~/llama-cpp-rdna-boosts
wip/upstream-rebase-261206/tools/preserve.py \
    --before 81a22ceb7 90075cb0a \
    --after  e89795bf7 rebase-261206/carry
```

**r443 baseline to compare against** (a green run prints exactly these — measured 2026-12-06):
**7 709 FA quant instances**, **1 169 files the delivery adds**, **13 CLI options**, **171 `#define`s**,
**529 environment variables**.  (The *r442* figures were 13 697 / 1 952 — r443 removed 876 dead tile
instances and the `q4_1`/`q5_0` pairs, so a run that prints the old numbers means you compared against the
wrong tip.)

**A `LOST` line is a STOP, not a warning.** It now means a real loss: r443 removed the 876 unreachable
tile instances, so the "UNREACHABLE dead weight" block that used to appear is **gone** and cannot mask a
lost arm.

> **Known blind spot, do not be fooled by a green run:** `preserve.py` extracts FA instances from the
> generated TUs' `DECL_*_CASE(...)` lines and knows `tile` / `mma-f16*` kinds only — the **vec** family is
> not tracked. A lost vec instance is invisible to it. If a hop touches `fattn-vec.cuh` or the vec
> instances, check by hand (`ls ggml/src/ggml-cuda/template-instances/ | grep -c '^fattn-vec-instance'`,
> 49 at r443).

### Step 4 — build and coherence

```bash
cd ~/llama.cpp && ~/bin/build-llama-rocm          # the `all` profile
```

Then the coherence arm — **no `-lv`** on a text arm, `--single-turn`, devices pinned:

```bash
HIP_VISIBLE_DEVICES=0,1,2 ./build/bin/llama-cli \
  -m /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf \
  -ngl 99 -sm tensor -mg 0 -p "The capital of France is" -n 20 \
  --seed 42 --temp 0 --no-display-prompt --single-turn
```

Hash it with `scripts/extract-generated.py` — never a `sed`/`grep` slice. **There is no r443 coherence hash
recorded yet** (see `LEDGER.md` → r443 gate debt): this arm establishes it, and every later hop compares
against it.

### Step 5 — HOP-1's own ladder

`PROCEDURE.md` §5 lists it. In short: `validate-set.sh` is **not** owed (HOP-1 is not a re-cut), the
coherence arm **is**, and the ladder adds the gate(s) `AGENTS.md` → *Pick the gate for what you changed*
names for whatever the hop actually touched. HOP-1 is backends and parsers, so it should be light — but it
does contain `#11` (the HRX backend, which touches `ggml-backend-reg.cpp`, where the delivery's per-arch
device-table filter lives) and `#15` (vulkan fp8), so read its row in `HOP-PLAN.md` before deciding the
ladder is small.

### Step 6 — record and stop cleanly

`PROCEDURE.md` §7: `LEDGER.md` row → rewrite **this file** → `DECISIONS.md` for any open row → `TODO.md` for
any owed measurement → `WORKLOG.md` entry → leave `~/llama.cpp` clean (no `MERGE_HEAD`, no cherry-pick).

---

## 3. What the opening session established (do not re-derive)

* **169 commits**, 824 files, `+146 547 / −74 554`; **90** files both sides touch; **92 of 169** commits
  collide; a wholesale merge conflicts on **29 files only** (28 content + 1 `modify/delete`).
  Map: `CONFLICT-MAP.tsv`. Hops: `HOP-PLAN.tsv` (ranges verified to sum to 169).
* **`0301` retires** at HOP-8 — upstream `74e7f4465` is the same PR, with four more `qwen4exp` commits
  after it. **Not a plain delete**: port its two `qwen4exp.cpp` adaptations (dense-branch fall-through to
  the MTP head; the `n_ff_exp` guard) into block `0010` **first**. **D201**, `TODO` #426.
* **Two MoE caches, one name.** Upstream's host cache gets a pipelined direct-I/O path (`2ed8d0971`,
  +471 lines); the delivery's is the device slab (`ggml/src/ggml-cuda/moe-expert-cache.*`, block `0008`).
  They stay separate. **D202**, T-62. The delivery touches upstream's file in exactly two places and both
  must survive (`llm_split_mode_is_tensor_like`, the `GGML_OP_RESHAPE` `n_used` cross-check).
* **A real upstream bug fix the delivery also needed, already adopted at r443-adjacent work:** nothing —
  this one is still **OWED at HOP-6**. `111f42974` (#33504) makes the short-conv fusion match when `past`
  is the state cell; the delivery's `ggml-cuda-try-fuse.cu:3153` still has the pre-fix form, so the
  Inkling 2 short-conv fusion is dead in decode here too. Its oracle is the fusion **census**, not a hash
  (T-60). `TODO` #427.
* **D203 is measure-first** (the maintainer's ruling): the two upstream `qwen4exp` changes are integrated
  onto a **second tree**, built, and **A/B'd** — not reviewed in.

---

## 4. Open decisions (blocking)

**None.** D201 and D202 are decided; D203 is decided in *method* with its A/B owed at HOP-10.

## 5. Owed, not blocking

| what | when | where |
|---|---|---|
| **r443 gate ladder** (7 arms) | **step 1 of this session, before the carry** | `LEDGER.md` → r443 gate debt |
| the r443 coherence hash (**nothing to compare against yet**) | step 4 | `LEDGER.md` |
| `TODO` #427 — adopt the #33504 `past_is_cell` short-conv fix, with its census | HOP-6 | `TRAPS.md` T-60 |
| `0301` retirement row in `patches/FILE-SET-RETIREMENTS.tsv` | HOP-8 | with D201 |
| D203's two-tree A/B | HOP-10 | `DECISIONS.md` D203 |
| kv_rows re-measure on RDNA **if** anyone proposes enabling it | whenever | `INVARIANTS.md` r359 stands until then |

---

## 6. State left behind at the end of the opening session (2026-12-06)

| | |
|---|---|
| `~/llama.cpp` branch | `rebase-261206/carry` at **`90075cb0a`** (tree `947a2145`), working tree **clean**, no cherry-pick / merge |
| `rebase-261206/up` | at `e89795bf7` — **HOP-1's anchor, correct as-is** |
| other branches | `r443-chain` (same commit as `carry`), `r443-src` (the squashed r443 change, tree-identical), **`r443-opt0100`** and **`r443-opt0101`** |
| why the optional branches matter | `scripts/make-patches.sh` needs an optional artifact's commit to export it (`--optional 0100=<rev>`), and that commit's **parent must be the default tip**. A future re-cut/re-export must use these, not a branch cut against r442. |
| build | `~/llama.cpp/build-rocm` built from tree `947a2145`; `~/llama-scratch/build-rocm-optional` built (optional tree `1f831c3b`) |
| delivery repo | clean, pushed (`537f9f92`); `release.json` = `v18-81a22ceb7-r443` |
| `~/bin` | local-only repo, `79b9112` (the FA pair default moved to the delivery's 7) |
| remote | **nothing pushed** to the fork; `~/llama.cpp`'s `origin/master` fetched only |

**Traps this session already paid for — do not re-pay them:**

* `scripts/scratch-tree.sh` configures only when the build dir's cache is **absent**, so a scratch build
  dir made before r443 still pins `q4_1-q4_1;q5_0-q5_0` and now fails the configure with CMake's "unknown
  type". The error is loud, its provenance is not. **Delete the build dir**, do not edit the cache.
* The `MANIFESTS.md` *Promotion re-cut* placement is **a review judgement** and both automated attempts on
  r443 hit the documented failure mode. A hunk split across rungs stops applying as soon as a later block
  rewrites the context. Place at **file granularity, at the earliest rung that accepts the file** — that is
  what produced the verified r443 chain, and `wip/upstream-rebase-261206/work/place-hunks.py` is the
  blame-based helper that prints the owner table for a diff.

---

## 7. Session log of this campaign

| session | hops | outcome |
|---|---|---|
| 2026-12-06 | HOP-0 | campaign opened; baseline measured and guarded; HOP-1 staged |
| 2026-12-06 | (r443, not a hop) | the delivery re-cut at `90075cb0a`: the FA instance retirement + the `0101` fix + the `q4_1`/`q5_0` retirement; HOP-0 re-taken there |
| — | **HOP-1** | ← **this session starts here** |
