# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this
file is stale — fix it before starting.

---

## 0. The one-line state

**HOP-1 and HOP-2 are CLOSED: 31 of 169 commits carried, tree `19e6d743f`, both per-hop ladders green.
HOP-3 (`8f24c2288..6d0716cff`, 13 commits) is the next action.**

---

## 1. Where the climb is

| | |
|---|---|
| **campaign** | `wip/upstream-rebase-261206/` — re-base onto the 2026-12-06 snapshot |
| **delivery release** | **`v18-81a22ceb7-r443`** (amended 2026-12-06, **still untagged**), base `81a22ceb7`, tip **`90075cb0a`**, tree **`947a2145`** |
| optional artifacts | `0100` unchanged; **`0101` re-cut** sha `0551cc12ae57…`, tree alone `88f28be5…`, cumulative `f036207f…` (`release.json.optional_tree`) |
| **last closed hop** | **HOP-2** — 10 commits, 3 unions + 1 DECLINED (D205), ladder green, 1 finding owed (`TODO` #444) |
| **current hop** | **HOP-3** — staged by `HOP-PLAN.md`, not started |
| **HOP-3 range** | `8f24c2288..6d0716cff` (13 commits, `HOP-PLAN.tsv` rows 32-44) |
| **carry tip / tree** | **`89fc06088`** / **`19e6d743f62204ab5c37cbed4f7fce8098a23852`** |
| **upstream snapshot** | `8e821c729` — **pinned** (re-check `git -C ~/llama.cpp rev-parse origin/master`; if it moved, do **not** chase it, T-42) |
| **commits carried so far** | **31 of 169** |
| **coherence reference** | 4B Q8_0, 3 GPU `-sm tensor`, `--seed 42 --temp 0`, no `-lv` → **`sha=1c5d32ac537d`** (identical on 1 GPU; 9B 1-GPU cross-arch = `aa6691ba9089` on gfx1201/gfx1100/gfx1151) — **neither hop moved either** |

**Policy (the maintainer's direction, 2026-12-06): the gate ladder runs at the END OF EVERY HOP**
(`PROCEDURE.md` §5.1, `DECISIONS.md` D204).  Every PASS is recorded against the TREE with
`scripts/gate-evidence.sh record --tree <tree>`; `show --tree 19e6d743f…` lists HOP-2's seven rows.

---

## 2. This session, in order

### Step 0 — preflight (2 minutes; do not skip)

```bash
cd ~/llama.cpp
git status                                     # MUST be clean, and no CHERRY_PICK_HEAD / MERGE_HEAD
git rev-parse --abbrev-ref HEAD                # must be rebase-261206/carry
git rev-parse HEAD                             # must be 89fc06088
git rev-parse HEAD^{tree}                      # must be 19e6d743f62204ab5c37cbed4f7fce8098a23852
git rev-parse rebase-261206/up                 # must be 8f24c2288 -> MOVE IT to 6d0716cff for HOP-3
git -C ~/llama.cpp rev-parse origin/master     # must still be 8e821c729 (T-42)
```

`~/llama.cpp/build-rocm` is built from tree `19e6d743f` (`all`, ROCm 10.2.0-gfx120X).  `~/llama-scratch`
is **untouched by this session**: clean at the cumulative optional tree `f036207f`, with
`build-rocm-optional` and `build-rocm-fa12` built.

### Step 1 — carry HOP-3 (13 commits)

```bash
cd ~/llama.cpp
git branch -f rebase-261206/up 6d0716cff
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261206/tools/hop.sh 8f24c2288..6d0716cff
```

`HOP-PLAN.md` → *HOP-3* names the five commits to watch: `a3f7cb2b9` (Apertus v1.5, the T-1 archetype in
`models.h`/arch tables), `441d04598` (server), `386e41466` (the **same kv_rows decision as #23** — keep it
consistent: capability in, default OFF), `c82b79886` (a `common/arg.cpp` alias → the generated docs,
`scripts/check-gen-docs.sh`), `6fd26a7ea` (`unary.cu` dst strides + the delivery's unary fusions).

### Step 2 — the guard, then the T-3 proof (mandatory, every hop)

```bash
cd ~/llama.cpp    # it shells out to git in the CWD
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261206/tools/preserve.py \
    --before 8f24c2288 89fc06088 --after 6d0716cff rebase-261206/carry
```

Hold the r443 baseline: **7 709 / 1 169 / 13 / 171 / 529**, exit 0, 0 LOST, 0 RENAMED.  **A `LOST` is a STOP.**

**The T-3 check must measure the delivery set, not the previous carry tip** (`PROCEDURE.md` §3.3's snippet
is imprecise from HOP-2 on, because the carry tip already contains upstream's earlier hops).  Measure the
delivery's own `+`/`-` multiset from the **r443 tip `90075cb0a`**:

```bash
base=81a22ceb7; setref=90075cb0a; up=<hop last>
files=$(comm -12 <(git diff --name-only $base $setref | sort) <(git diff --name-only $base $up | sort))
for f in $files; do
  d1=$(git diff $base $setref -- "$f" | grep -E '^[+-]' | grep -v '^[+-][+-][+-]' | sort | md5sum)
  d2=$(git diff $up HEAD -- "$f"      | grep -E '^[+-]' | grep -v '^[+-][+-][+-]' | sort | md5sum)
  [ "$d1" = "$d2" ] && echo "OK $f" || echo "DIFFERS $f  (delivery lines missing: ...)"
done
```

and for every `DIFFERS`, diff the two multisets and count the **`<` (delivery-side) lines** — that count,
not the file name, is the verdict (HOP-2: 4 `DIFFERS`, all 0 except one upstream-removed line).

> **`git patch-id --stable` is NOT a resolution test.**  It differs for a cleanly-applied commit whenever the
> file's `index` blob hashes or hunk offsets differ — which is every file the delivery also edits (HOP-2: 4
> of 6 clean carries read "different").  Diff the `^[+-][^+-]` content first; that is the check.

### Step 3 — build and coherence

`cd ~/llama.cpp && ~/bin/build-llama-rocm` (the `all` profile — note the bin path is **`build-rocm/bin`**,
not `build/bin`), then the 4B 3-GPU arm hashed with `scripts/extract-generated.py`: it must read
**`1c5d32ac537d`**, or `MOVED` plus the gate that sanctioned it.

### Step 4 — HOP-3's own ladder (`PROCEDURE.md` §5.1)

Always: coherence, `gate-prefill-logits.sh` (canonical point, **existing** base, never `--record`),
`test-backend-ops -o FLASH_ATTN_EXT` (13 min; skip it **only** with the proof that no `ggml-cuda` file
differs from the tree it last ran on), `check-gpu-faults.sh`, plus the gates `AGENTS.md` names for what the
hop touched (`386e41466` is the kv_rows path → `gate-fused-probe-splits.sh`'s `--kv-unified` arms with
`LLAMA_KV_ROWS_DISABLE=1` as the control; a `common/arg.cpp` option → `scripts/check-gen-docs.sh`).
Cross-arch arms only if a kernel an RDNA3_0/RDNA3_5 row selects is touched.  `validate-set.sh` is not owed.

**`gate-fused-probe-splits.sh` will FAIL on its FIXTURE ladder** (9 arches, pre-existing, `TODO` #444) —
run it at `NGPU=3` (at the default `NGPU=1` the box OOMs loading Flash-Next IQ4_NL) and grade it on its
seven server arms, recording `REPORTED` with the fixture finding named, never `PASS`.

### Step 5 — record and stop cleanly

`PROCEDURE.md` §7: `gate-evidence.sh record` rows → LEDGER row → rewrite this file → `DECISIONS.md` for an
open row → `TODO.md` for anything owed → `WORKLOG.md` entry (today's number + 1) → commit and push the
delivery repo → `~/llama.cpp` clean, no cherry-pick/merge.

---

## 3. What HOP-2 established (do not re-derive)

* **`7dca4a8da` (#33380) is DECLINED (D205): the delivery's PLE conv graph stands.**  Upstream's
  `im2col`+`MUL_MAT` form is not the shape `ple_conv_check()` matches, so carrying it would kill the r441
  fold on qwen4exp.  The commit is on the chain as an **empty commit with a `Declined-by:` paragraph** —
  that is deliberate, not a missed pick.  The hybrid-vs-retire question is `TODO` #445 and needs an
  **op-level** A/B, never a text arm.
* **The `kv_rows` vec capability (#32520) is in, OFF by default.**  The delivery's `mma_rows` gate is the
  precondition upstream's own NVIDIA gate provided; the delivery's `return` line is kept byte-for-byte.  On
  this box f16 → `MMA_F16`, bf16/q8_0 → `VEC`, and the same on gfx1100/gfx1151.  **Do not re-enable the
  rows form**: `INVARIANTS.md` r359 stands until someone measures it again.
* **`test-llama-archs` fixture aborts are pre-existing** (`TODO` #444): `ggml_cuda_pool_vmm::free` ←
  `bf16_src1_buf_del` ← `ggml_cuda_mul_mat_id`, cleared by `GGML_CUDA_BF16_SRC1_CACHE=0`, identical on the
  HOP-1 tree.  Until it is fixed, `gate-fused-probe-splits.sh`'s fixture ladder cannot be green here.
* **`gate-fused-probe-splits.sh` needs `NGPU=3` on this box** for a model that does not fit one 32 GiB card.
* **T-3 must be measured against `90075cb0a`** (the delivery set), not the previous carry tip; and
  **`patch-id` is not a resolution test** (index lines/offsets).
* **Bundle transport still works**: `git bundle create … carry --not 90075cb0a` = **398 KB** for the whole
  31-commit carry; `fingon`/`halo` fetch it as `hop2-check` and are on the r441 `rdna-boosts` branch with a
  build at this tree.  Never push to the fork outside a release.

---

## 4. Open decisions (blocking)

**None.**  D205 was decided this session (decline).  D201–D204 stand.

---

## 5. Owed, not blocking

| what | when | where |
|---|---|---|
| `TODO` **#444** — the `test-llama-archs` fixture abort (r414 LIFO class, second site); costs `gate-fused-probe-splits.sh` its fixture ladder, which is why that gate is recorded `REPORTED` | before any release that needs that gate green | `TODO.md` |
| `TODO` **#445** — the qwen4exp PLE conv: op-level A/B of the folded kernel vs upstream's `im2col` form, then a hybrid matcher or the fold's retirement | a follow-up campaign (parked by D205) | `TODO.md` |
| `TODO` **#443** — `gate-arch-variants.sh` re-buy, deferred to the next major checkpoint; buy it in a hop that moves `ggml_backend_load_all_variants` / `ggml_backend_variant_serves` / `ggml_backend_visible_arches` / `ggml_cuda_device_served` | next major checkpoint | `TODO.md` |
| `TODO` **#442** — gate 47 builds the optional tree but never resolves it | next touch of gate 47 | `TODO.md` |
| `TODO` **#427** — the #33504 `past_is_cell` short-conv fix, with its census | HOP-6 | `TRAPS.md` T-60 |
| `0301` retirement row in `patches/FILE-SET-RETIREMENTS.tsv` | HOP-8 | with D201 |
| D203's two-tree A/B | HOP-10 | `DECISIONS.md` D203 |
| r443's **tag** — unblocked (ladder green, `validate-set.sh` green, gate 47 green) but a release action: fork refresh + worker images; the campaign re-cuts at `8e821c729` anyway | maintainer's call | `AGENTS.md` → Pushing policy |

---

## 6. State left behind (2026-12-06, end of the HOP-2 session)

| | |
|---|---|
| `~/llama.cpp` branch | `rebase-261206/carry` at **`89fc06088`** (tree `19e6d743f`), working tree **clean**, no cherry-pick / merge / `hop-range` |
| `rebase-261206/up` | at **`8f24c2288`** — HOP-3's start; **move it to `6d0716cff` before HOP-3** |
| other branches | `r443-chain` (the r443 tip `90075cb0a`), `r443-src`, `r443-opt0100` (`8bdb9e58f`), `r443-opt0101` (`b348bfbfe`) |
| build | `~/llama.cpp/build-rocm` = tree `19e6d743f` (`all`); `~/llama-scratch` untouched (optional tree `f036207f`) |
| delivery repo | `release.json` = `v18-81a22ceb7-r443` (unchanged — no re-cut yet); this session's records are in the commit that carries this file |
| hop logs | `wip/upstream-rebase-261206/work/hop-2/` — coherence (twice), the FA matrix + the kv_rows `VEC` census, prefill-logit (twice), node-budget, kv-residency, ple-conv, spec-purity, the fused-probe run, and the pre-conflict file list |
| remote boxes | `fingon`/`halo` restored to **`rdna-boosts` (r441, `e2abacd0e`)**, clean; each keeps a **`hop2-check` = `89fc06088`** branch with **`build-rocm` built at that tree**, and `/tmp/hop2-carry.bundle`.  Nothing pushed to the fork |
| `~/bin` | local-only repo (the FA pair default = the delivery's 7) |

**Traps this session paid for — do not re-pay them:**

* **`git patch-id --stable` reads "different" for clean carries** when the delivery also edits the file
  (index blobs / hunk offsets).  Compare `^[+-][^+-]` content.
* **The T-3 multiset check needs `90075cb0a` as its delivery reference**, not the previous carry tip.
* **`gate-fused-probe-splits.sh` at `NGPU=1` OOMs** on Flash-Next IQ4_NL (a 67.6 GiB device allocation on a
  32 GiB card) — the arms never start, so it looks like a gate failure.  Use `NGPU=3`.
* **`gate-fused-probe-splits.sh`'s fixture ladder is red for a pre-existing reason** (`TODO` #444) — grade
  the server arms and record `REPORTED`.
* **`gate-ple-conv.sh` takes `KEEPOUT=<dir>`**, not `--keep` (it exits 2 on the unknown option).
* **`~/bin/build-llama-rocm` writes `build-rocm/bin`** — `build/bin/llama-cli` does not exist.
* An **empty cherry-pick** (a resolved-away commit) needs `git commit --allow-empty`, and `--amend` on it
  needs `--allow-empty` again.

---

## 7. Session log of this campaign

| session | hops | outcome |
|---|---|---|
| 2026-12-06 | HOP-0 | campaign opened; baseline measured and guarded; HOP-1 staged |
| 2026-12-06 | (r443, not a hop) | the delivery re-cut at `90075cb0a`: the FA instance retirement + the `0101` fix + the `q4_1`/`q5_0` retirement; HOP-0 re-taken there |
| 2026-12-06 | (r443 debt, not a hop) | r443's owed 7-arm ladder run and green (coherence reference `1c5d32ac537d`); the ladder found the optional `0101` artifact UNRUNNABLE (ten undefined tile-case symbols) and it was re-cut with the proper fix; gate 47 PASS, `gate-mixed-kv.sh` 12/12; HOP-1 sized at ONE conflicting file (`ggml-backend-reg.cpp`) |
| 2026-12-06 | **HOP-1** | **21 commits carried, tree `1318610e`.** One conflict (`ggml-backend-reg.cpp`, HRX #32700) as a pure **union**; T-3 13/13 identical; guard PASS; coherence `1c5d32ac537d`; ladder 7/7 green. Tool fix: `hop.sh --continue`. |
| 2026-12-06 | **HOP-2** | **10 commits carried, tree `19e6d743f`.** 3 unions (`kv_quantized` + budget term; the vec `kv_rows` capability inside the delivery's gate, still OFF; the shared-SWA-cell rule ported into `find_slot_ring`) and **1 DECLINED (`7dca4a8da`, D205 — the PLE conv fold would have gone dead)**; T-3 20/24 identical, 0 delivery lines missing; guard PASS at the r443 counts; coherence `1c5d32ac537d`; ladder green (prefill KLD `0.000000`/`100.000 %`, FA `7733/7733`, node budget, kv-residency 67/0, spec-purity, ple-conv, cross-arch `aa6691ba9089` + the `VEC` census on all three arches). Findings: `TODO` #444 (pre-existing fixture abort) and `TODO` #445 (the parked PLE conv question). 31 of 169. |
| — | **HOP-3** | ← **this session starts here** (`8f24c2288..6d0716cff`, 13 commits) |
