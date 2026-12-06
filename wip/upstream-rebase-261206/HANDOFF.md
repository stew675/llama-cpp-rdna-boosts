# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this
file is stale — fix it before starting.

---

## 0. The one-line state

**HOP-0 is closed at `r443`, and r443's owed gate ladder is DONE (green) -- the ladder found and fixed a real
defect in the optional `0101` artifact.  Nothing has been carried yet (`0 of 169`).  HOP-1 is staged, sized at ONE
conflicting file, and is the next action.**

---

## 1. Where the climb is

| | |
|---|---|
| **campaign** | `wip/upstream-rebase-261206/` — re-base onto the 2026-12-06 snapshot |
| **delivery release** | **`v18-81a22ceb7-r443`** (amended 2026-12-06, **still untagged**), base `81a22ceb7`, tip **`90075cb0a`**, tree **`947a2145`** |
| optional artifacts | `0100` unchanged; **`0101` re-cut** sha `0551cc12ae57…`, tree alone `88f28be5…`, cumulative `f036207f…` (`release.json.optional_tree`) |
| **last closed hop** | **HOP-0** (baseline, re-taken at r443, debt now closed) |
| **current hop** | **HOP-1** — *staged, not started* |
| **HOP-1 range** | `81a22ceb7..e89795bf7` (21 commits) |
| **upstream snapshot** | `8e821c729` — **pinned** (re-check `git -C ~/llama.cpp rev-parse origin/master`; if it moved, do **not** chase it, T-42) |
| **commits carried so far** | **0 of 169** |
| **coherence reference** | 4B Q8_0, 3 GPU `-sm tensor`, `--seed 42 --temp 0`, no `-lv` → **`sha=1c5d32ac537d`** (identical on 1 GPU; 9B 1-GPU cross-arch = `aa6691ba9089` on gfx1201/gfx1100/gfx1151) |

**Policy (the maintainer's direction, 2026-12-06): the gate ladder runs at the END OF EVERY HOP, starting at the
end of HOP-1** (`PROCEDURE.md` §5.1, `DECISIONS.md` D204).  A hop closes on a green ladder, not just a green build.

---

## 2. This session, in order

### Step 0 — preflight (2 minutes; do not skip)

```bash
cd ~/llama.cpp
git status                                     # MUST be clean, and no CHERRY_PICK_HEAD / MERGE_HEAD
git rev-parse --abbrev-ref HEAD                # must be rebase-261206/carry
git rev-parse HEAD                             # must be 90075cb0ac4b03efc79d8a87aaca260439da99f3
git rev-parse HEAD^{tree}                      # must be 947a214520b899e70bb085fd06f68257e1643c6f
git  rev-parse rebase-261206/up                # must be e89795bf7 (HOP-1's anchor)
```

`~/llama.cpp/build-rocm` is built from tree `947a2145` (r443 `all`, ROCm 10.2.0-gfx120X).  `~/llama-scratch` is at
the cumulative optional tree `f036207f` with `build-rocm-optional` and `build-rocm-fa12` built (the latter is the
mixed-pair build `gate-mixed-kv.sh` needs — `GGML_CUDA_FA_QUANTS` = the seven r443 diagonals **plus**
`q8_0-q4_0;q8_0-q5_1`).

### Step 1 — carry HOP-1 (the ladder is already green; this is the next action)

```bash
cd ~/llama.cpp
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261206/tools/hop.sh 81a22ceb7..e89795bf7
```

**Sized already:** a wholesale merge of `rebase-261206/carry` with `e89795bf7` conflicts on **exactly ONE file** —
`ggml/src/ggml-backend-reg.cpp` (upstream `616c931e4`, the HRX backend, whose two hunks add
`#include "ggml-hrx.h"`, `register_backend(ggml_backend_hrx_reg())` and `ggml_backend_load_best("hrx", …)`).  The
delivery's 240-line per-arch variant loader sits in the same file between `load_best()` and
`ggml_backend_load_all_from_path()`; **keep it and add HRX's registration** (union; do not reorder the delivery's
filter).  The rest of the hop's shared files (`qwen35.cpp`, `models.h`, `llama-arch.cpp`, `test-backend-ops.cpp`,
`ggml-vulkan.cpp`, `ggml-sycl.cpp`, `ggml-hexagon.cpp`, `ggml-opencl.cpp`, `llama-model.cpp`,
`ggml/CMakeLists.txt`, `docs/build.md`) apply cleanly in a wholesale merge, but T-3 still applies: **read every
auto-merged hunk in every file both sides touched.**

Resolve with `PROCEDURE.md` §3.1 (Q1 union → Q2 delivery mechanism + upstream capability → Q3 abort, write the
row, **stop and ask**), then §3.2 (grep every delivery symbol back in), then `hop.sh --continue`.

### Step 2 — the guard (mandatory, every hop)

```bash
cd ~/llama.cpp
wip/upstream-rebase-261206/tools/preserve.py \
    --before 81a22ceb7 90075cb0a \
    --after  e89795bf7 rebase-261206/carry
```

**Run it from `~/llama.cpp`** (it shells out to `git diff` in the CWD — from the delivery repo it fails with
`ambiguous argument`).  r443 baseline, re-measured 2026-12-06: **7 709 FA quant instances**, **1 169 files**,
**13 CLI options**, **171 `#define`s**, **529 environment variables**, exit 0.  **A `LOST` is a STOP.**

> **Blind spot:** the vec family is not tracked.  If the hop touches `fattn-vec.cuh` or the vec instances, count
> by hand (`ls ggml/src/ggml-cuda/template-instances/ | grep -c '^fattn-vec-instance'`, 49 at r443).

### Step 3 — build and coherence

`cd ~/llama.cpp && ~/bin/build-llama-rocm` (the `all` profile), then the 4B 3-GPU arm above and hash it with
`scripts/extract-generated.py`: it must read `1c5d32ac537d`, or `MOVED` **plus the gate that sanctioned it**.

### Step 4 — HOP-1's own ladder (`PROCEDURE.md` §5.1)

`validate-set.sh` is **not** owed (not a re-cut).  Owed: coherence, `gate-prefill-logits.sh` (canonical point,
against the EXISTING base), `test-backend-ops -o FLASH_ATTN_EXT`, the gate(s) `AGENTS.md` names for what the hop
touched (HRX is not a delivery area; if a `ggml-backend-reg.cpp` resolution moves the variant loader, also run
`gate-arch-variants.sh` — it is the gate for `ggml_cuda_device_served()`/`load_all_variants`), the cross-arch arms
on `fingon`/`halo` if a kernel an RDNA3_0/RDNA3_5 row selects is touched, and `check-gpu-faults.sh`.  Record every
PASS: `scripts/gate-evidence.sh record --tree <carry tree> --gate <name> --verdict PASS --note "…"`.

### Step 5 — record and stop cleanly

`PROCEDURE.md` §7: LEDGER row → rewrite this file → `DECISIONS.md` for an open row → `TODO.md` for an owed
measurement → `WORKLOG.md` entry → `~/llama.cpp` clean (no `MERGE_HEAD`, no cherry-pick).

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

**None.** D201 and D202 are decided; D203 is decided in *method* with its A/B owed at HOP-10.  The `0101` build
wiring was fixed under the maintainer's go-ahead on 2026-12-06 (option "fix it now, do the proper fix"): the
artifact ships one tile TU **per mixed pair** carrying every head size the dispatcher names, and keeps
`tile_switch_head_size` intact.

## 5. Owed, not blocking

| what | when | where |
|---|---|---|
| `TODO` **#442** — gate 47 builds the optional tree but never RESOLVES it; add `check-shlib-symbols.sh` to `gate-optional-build.sh`, negative-tested on the r443 `0101` cut `f9455b24…` | next touch of gate 47 | `TODO.md` |
| r443's **tag** is now unblocked (ladder green, `validate-set.sh` green, gate 47 green) — but tagging is a release action: fork refresh + images, and the campaign re-cuts at `8e821c729` anyway | maintainer's call | `AGENTS.md` → Pushing policy |
| `TODO` #427 — adopt the #33504 `past_is_cell` short-conv fix, with its census | HOP-6 | `TRAPS.md` T-60 |
| `0301` retirement row in `patches/FILE-SET-RETIREMENTS.tsv` | HOP-8 | with D201 |
| D203's two-tree A/B | HOP-10 | `DECISIONS.md` D203 |
| kv_rows re-measure on RDNA **if** anyone proposes enabling it | whenever | `INVARIANTS.md` r359 stands until then |

---

## 6. State left behind (2026-12-06, end of the r443-debt session)

| | |
|---|---|
| `~/llama.cpp` branch | `rebase-261206/carry` at **`90075cb0a`** (tree `947a2145`), working tree **clean**, no cherry-pick / merge |
| `rebase-261206/up` | at `e89795bf7` — **HOP-1's anchor, correct as-is** |
| other branches | `r443-chain` (same commit as `carry`), `r443-src`, `r443-opt0100` (`8bdb9e58f`), **`r443-opt0101` = `b348bfbfe`** (amended with the build-wiring fix; its parent is the default tip, tree `88f28be5`) |
| why the optional branches matter | `scripts/make-patches.sh --optional 0101=<rev>` exports from that commit, and its **parent must be the default tip**. Use `r443-opt0101` (`b348bfbfe`), not the old `e139b62b9`. |
| build | `~/llama.cpp/build-rocm` = tree `947a2145` (`all`); `~/llama-scratch` = cumulative optional tree **`f036207f`** (clean), with `build-rocm-optional` and **`build-rocm-fa12`** (the mixed-pair build `gate-mixed-kv.sh` needs) |
| delivery repo | `release.json` = `v18-81a22ceb7-r443`, `0101` sha `0551cc12ae57…`, `optional_tree` `f036207f…`; committed and pushed this session |
| remote boxes | `fingon`/`halo` are back on `rdna-boosts` (r441) with a local branch `r443-check` = `90075cb0a` and their `build-rocm` rebuilt at r443; **nothing pushed** to the fork |
| `~/bin` | local-only repo (the FA pair default = the delivery's 7)

**Traps this session paid for — do not re-pay them:**

* **A remote box's build cache pins the old FA pair list.**  `fingon`/`halo`'s `~/bin/build-llama-rocm` passes no
  `-DGGML_CUDA_FA_QUANTS`, so their r441 cache pinned `q4_0-q4_0;q4_1-q4_1;q5_0-q5_0;…` and the r443 configure
  aborts with `unknown type "q4_1"`.  Fix by passing the seven-pair list once
  (`EXTRA_CMAKE_FLAGS='-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3'`)
  or by deleting the build dir — do not hand-edit the cache.
* **Updating a remote box to an unpushed tree**: the boxes clone the *fork* (`origin` = `stew675/llama.cpp`), and
  the fork is at r441 until a release pushes.  Transfer the tree instead (`git bundle create … r443-chain --not
  81a22ceb7` is 2.3 MB; `git fetch <bundle> r443-chain:refs/heads/r443-check`), then restore their original branch.
* **A CMake `file(GLOB)` is evaluated at configure time.**  Renaming/adding a template-instance TU needs a
  *reconfigure*: a plain `cmake --build` keeps the old object set (this is how the `0101` fix looked half-applied).
* **`scripts/gate-optional-build.sh` refuses a dirty `--path`** (`~/llama-scratch`): commit or stash there first.
* **A prefill-logit base recorded before the `-ch<N>` tag is not found** by `gate-gqa6-fold.sh` (it passes
  `--chunks 2`).  Rename the base + `.meta` to the `-ch2` stem; **never `--record` to clear an arm.**
* `scripts/scratch-tree.sh` configures only when the build dir's cache is **absent**, so a scratch build dir made
  before r443 still pins `q4_1-q4_1;q5_0-q5_0` and fails the configure.  **Delete the build dir**, do not edit the
  cache.
* The `MANIFESTS.md` *Promotion re-cut* placement is **a review judgement**: place at **file granularity, at the
  earliest rung that accepts the file** (`work/place-hunks.py` prints the owner table).

---

## 7. Session log of this campaign

| session | hops | outcome |
|---|---|---|
| 2026-12-06 | HOP-0 | campaign opened; baseline measured and guarded; HOP-1 staged |
| 2026-12-06 | (r443, not a hop) | the delivery re-cut at `90075cb0a`: the FA instance retirement + the `0101` fix + the `q4_1`/`q5_0` retirement; HOP-0 re-taken there |
| 2026-12-06 | (r443 debt, not a hop) | r443's owed 7-arm ladder run and green (coherence reference `1c5d32ac537d`); the ladder found the optional `0101` artifact UNRUNNABLE (ten undefined tile-case symbols) and it was re-cut with the proper fix (one tile TU per mixed pair, every head size) -- gate 47 PASS, `gate-mixed-kv.sh` 12/12; HOP-1 sized at ONE conflicting file (`ggml-backend-reg.cpp`) |
| — | **HOP-1** | ← **this session starts here** (the ladder is already green) |
