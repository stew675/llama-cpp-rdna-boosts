# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this
file is stale — fix it before starting.

---

## 0. The one-line state

**HOP-1 through HOP-4 are CLOSED: 53 of 169 commits carried, tree `2cce521b5`, every per-hop ladder green.
HOP-5 (`92f76e5c5..800ae7e23`, 13 commits) is the next action — the first HEAVY hop (the decision-model API
refactor).  The checkpoint re-cut was DEFERRED to HOP-8 (carry-only ruling, `WORKLOG.md` 261206.014), so
`patches/` and `release.json` are still r443.**

---

## 1. Where the climb is

| | |
|---|---|
| **campaign** | `wip/upstream-rebase-261206/` — re-base onto the 2026-12-06 snapshot |
| **delivery release** | **`v18-81a22ceb7-r443`** (amended 2026-12-06, **still untagged**), base `81a22ceb7`, tip **`90075cb0a`**, tree **`947a2145`** |
| optional artifacts | `0100` unchanged; **`0101` re-cut** sha `0551cc12ae57…`, tree alone `88f28be5…`, cumulative `f036207f…` (`release.json.optional_tree`) |
| **last closed hop** | **HOP-4** — 9 commits, 3 unions, the maskless-MMA dispatch measured **4.4-4.6x** at op level |
| **current hop** | **HOP-5** — **heavy**: the decision-model API refactor (`HOP-PLAN.md`), not started |
| **HOP-5 range** | `92f76e5c5..800ae7e23` (13 commits, `HOP-PLAN.tsv` rows 54-66) |
| **carry tip / tree** | **`9d10455f3`** / **`2cce521b52949794652eb8e36cf55351b5277be1`** |
| **upstream snapshot** | `8e821c729` — **pinned** (re-check `git -C ~/llama.cpp rev-parse origin/master`; if it moved, do **not** chase it, T-42) |
| **commits carried so far** | **53 of 169** |
| **coherence reference** | 4B Q8_0, 3 GPU `-sm tensor`, `--seed 42 --temp 0`, no `-lv` → **`sha=1c5d32ac537d`** (identical on 1 GPU; 9B 1-GPU cross-arch = `aa6691ba9089` on gfx1201/gfx1100/gfx1151) — **no hop has moved either** |

**Policy (the maintainer's direction, 2026-12-06): the gate ladder runs at the END OF EVERY HOP**
(`PROCEDURE.md` §5.1, `DECISIONS.md` D204).  Every PASS is recorded against the TREE with
`scripts/gate-evidence.sh record --tree <tree>`; `show --tree 2cce521b5…` lists HOP-4's six rows.

---

## 2. This session, in order

### Step 0 — preflight (2 minutes; do not skip)

```bash
cd ~/llama.cpp
git status                                     # MUST be clean, and no CHERRY_PICK_HEAD / MERGE_HEAD
git rev-parse --abbrev-ref HEAD                # must be rebase-261206/carry
git rev-parse HEAD                             # must be 9d10455f3
git rev-parse HEAD^{tree}                      # must be 2cce521b52949794652eb8e36cf55351b5277be1
git rev-parse rebase-261206/up                 # must be 92f76e5c5 -> MOVE IT to 800ae7e23 for HOP-5
git -C ~/llama.cpp rev-parse origin/master     # must still be 8e821c729 (T-42)
```

`~/llama.cpp/build-rocm` is built from tree `2cce521b5` (`all`, ROCm 10.2.0-gfx120X).  `~/llama-scratch`
is **untouched by this session**: clean at the cumulative optional tree `f036207f`, with
`build-rocm-optional` and `build-rocm-fa12` built.

### Step 1 — carry HOP-5 (13 commits, heavy)

```bash
cd ~/llama.cpp
git branch -f rebase-261206/up 800ae7e23
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261206/tools/hop.sh 92f76e5c5..800ae7e23
```

`HOP-PLAN.md` → *HOP-5* is **heavy** and names the four to watch: `94be107ac` (clef-omni, 11 overlap files),
`08dc1cea9` (**the decision-model API refactor — 12 files, `TRAPS.md` T-4's signature-drift class**: param
order, `bool`→`void`, `const void*` vs `const float*`), `94f17f659` (few-row MMQ for NVFP4 — `T-67`'s
text-blind class, oracle `test-logits-width-probe RS=0` on the arch plus the op matrix), `800ae7e23`
(**a global `mul_mat` scale-argument rename**, `TRAPS.md` T-66/T-51: do it as one dedicated pass, then re-read
every delivery call site that builds the argument by POSITION — aggregate initialisers are the contract).
`cdaf1d9e8` is an RPC `SUPPORTS_OP` addition (union), `765002119` a `k_get_rows` grid-stride fix (the delivery
folds `GET_ROWS` — union, and `gate-lora-fusion.sh`/`gate-mvn`-style reader-count rules may apply).

> **Re-cuts are now: HOP-8 only, unless the maintainer says otherwise.**  HOP-4's *checkpoint* re-cut was
> deferred by ruling (2026-12-06: carry-only; the required HOP-8 re-cut pays the set-level obligations once).
> HOP-7 is flagged *checkpoint* in `HOP-PLAN.md` too — **ask before cutting it** rather than assuming the
> plan's flag still stands.

### Step 2 — the guard, then the T-3 proof (mandatory, every hop)

```bash
cd ~/llama.cpp    # it shells out to git in the CWD
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261206/tools/preserve.py \
    --before 92f76e5c5 9d10455f3 --after 800ae7e23 rebase-261206/carry
```

Hold the r443 baseline: **7 709 / 1 169 / 13 / 171 / 529**, exit 0, 0 LOST, 0 RENAMED.  **A `LOST` is a STOP.**  After the re-cut the guard's `--after` point is the re-cut tree; the counts must still read the same.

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
not the file name, is the verdict (HOP-2: 4 `DIFFERS`, all 0 except one upstream-removed line; HOP-3: 6,
five at 0 and `unary.cu` at 16, every one of which was a signature/launch re-expression — **`TRAPS.md` T-74**).

> **The per-line presence check is not optional** (`TRAPS.md` T-74): HOP-3's first pass at `unary.cu` lost the
> delivery's whole HC16 producer-slot setup block inside a hunk that was adding upstream's dispatch condition,
> and nothing but the per-line check saw it.  Run it **per file, before `git add`**, and account for every
> missing line by name.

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

**HOP-5's own arms**: the canonical prefill-logit point and the FA matrix as always; `test-logits-width-probe
RS=0` **on this arch** if `94f17f659` moves an MMQ/MMVQ band row here (it is NVFP4→few-row MMQ, which may be
NVIDIA-only — say which, and if the row is not reachable on gfx1201 record that instead of skipping silently);
`test-backend-ops -o MUL_MAT_ID` for the ID path; `scripts/check-offline-tests.sh` **only** if the API refactor
changes a runtime policy upstream's own tests assert on.

**`gate-fused-probe-splits.sh` will FAIL on its FIXTURE ladder** (9 arches, pre-existing, `TODO` #444) —
run it at `NGPU=3` (at the default `NGPU=1` the box OOMs loading Flash-Next IQ4_NL) and grade it on its
seven server arms, recording `REPORTED` with the fixture finding named, never `PASS`.

### Step 5 — record and stop cleanly

`PROCEDURE.md` §7: `gate-evidence.sh record` rows → LEDGER row → rewrite this file → `DECISIONS.md` for an
open row → `TODO.md` for anything owed → `WORKLOG.md` entry (today's number + 1) → commit and push the
delivery repo → `~/llama.cpp` clean, no cherry-pick/merge.

---

## 3. What the hops established (do not re-derive)

### HOP-4 (the FA dispatch spine)

* **Upstream #32930's mask-less MMA dispatch is IN and measured, not assumed.**  A mask-less op
  (`!mask && head <= 256 && n_q >= 128`) now takes the AMD WMMA kernel's wide `(ncols1 = 64, ncols2 = 1)`
  launch.  The kernel guard keeps the delivery's `DKQ > 576` head cap and takes upstream's removal of
  `ncols2 == 1`; the chooser branch sits **after** the delivery's band-WMMA and spec-verify rules, so the
  decode/verify-band precedence (the GREEDY-PURITY band invariant) is untouched, and it honours the delivery's
  `GGML_CUDA_FA_WMMA_256` escape hatch.  Op-level A/B on gfx1201 (f16, `kv = nq = 5776`, mask-less):
  **hs=72 4306 µs vs 18906 µs tile (4.39×)**, **hs=40 2947 vs 13567 (4.60×)**; the branch also fires on
  gfx1100 and gfx1151.  `work/hop-4/fa-vision-dispatch-ab.txt`.
* **A mask-less FA shape has NO numeric oracle on this fleet** (`TODO` #446): `test-backend-ops perf` runs the
  vision shapes but `MODE_PERF` validates nothing, the correctness table's mask-less cases stop at `nb=65`, and
  there is no vision encoder GGUF here.  Do not close that row on a timing A/B.
* **The `test-backend-ops` console line for a case is `vars()`, not the constructor** — `-p` filters on it, and
  `-o UNARY` matches nothing (the unary ops are their own op names).
* **Upstream's Pascal DP4A mmvq row is `MMVQ_PARAMETERS_PASCAL_DP4A`, APPENDED** to the delivery's
  `mmvq_parameter_table_id` in `mmvq.cuh` (never inserted after `GENERIC`: T-6 says never shift a value); its
  host selector lives in `mmvq.cuh` (where the delivery moved that surface) and its `calc_*` rows in `mmvq.cu`.
  Inert on AMD (`GGML_CUDA_CC_IS_NVIDIA`-gated).

### HOP-2 / HOP-3


* **Upstream #33322's dst strides and the delivery's HC16 producer slot both live in `unary.cu`'s strided
  kernel.**  The union keeps upstream's `nb0..nb3` threading AND `dst16`/`store_f32`, with upstream's
  `src && dst contiguous` dispatch.  The oracle is `gate-mmb-hc16.sh` **on gfx1151 only** (`halo`); it
  refused nothing, and read default == `MMB_HC16=1` with the fault arm still corrupting.  Any future touch of
  that kernel owes that gate on `halo`, plus `test-backend-ops -o` the ten unary ops (281/281 per backend).
* **Upstream #33427's kv_rows f16-conversion change is text-neutral** on the rows arm: all seven
  `--kv-unified` arm texts are byte-identical to HOP-2's.  The rows form is still OFF by default.
* **A resolution can silently drop a delivery block that shares the hunk with upstream's addition**
  (`TRAPS.md` T-74, the HC16 block at HOP-3).  The per-line delivery-`+` presence check is the only
  instrument that sees it; run it per file before `git add`.
* **`check-gen-docs.sh` reads `ok` with upstream's `repetition_penalty` alias** (`c82b79886`): the alias
  changes no generated doc, so no block owes a regeneration for it.  Re-run the check after any further
  `common/arg.cpp` option change.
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
* **Bundle transport still works**: `git bundle create … carry --not 90075cb0a` is well under 1 MB for the
  whole 53-commit carry (398 KB at HOP-2); `fingon`/`halo` fetch it as `hop<N>-check` and stay on the r441
  `rdna-boosts` branch.  Never push to the fork outside a release.

---

## 4. Open decisions (blocking)

**None.**  D205 was decided this session (decline).  D201–D204 stand.

---

## 5. Owed, not blocking

| what | when | where |
|---|---|---|
| `TODO` **#444** — the `test-llama-archs` fixture abort (r414 LIFO class, second site); costs `gate-fused-probe-splits.sh` its fixture ladder, which is why that gate is recorded `REPORTED` | before any release that needs that gate green | `TODO.md` |
| `TODO` **#446** — the mask-less many-query FA arm (upstream #32930) has a mechanism proof and a 4.4-4.6× op-level win but **no numeric arm**; needs a mask-less `nb >= 128` correctness case (a test change, so at a re-cut) or a vision/mtmd text arm | before anything is claimed about that launch's arithmetic | `TODO.md` |
| `TODO` **#445** — the qwen4exp PLE conv: op-level A/B of the folded kernel vs upstream's `im2col` form, then a hybrid matcher or the fold's retirement | a follow-up campaign (parked by D205) | `TODO.md` |
| `TODO` **#443** — `gate-arch-variants.sh` re-buy, deferred to the next major checkpoint; buy it in a hop that moves `ggml_backend_load_all_variants` / `ggml_backend_variant_serves` / `ggml_backend_visible_arches` / `ggml_cuda_device_served` | next major checkpoint | `TODO.md` |
| `TODO` **#442** — gate 47 builds the optional tree but never resolves it | next touch of gate 47 | `TODO.md` |
| `TODO` **#427** — the #33504 `past_is_cell` short-conv fix, with its census | HOP-6 | `TRAPS.md` T-60 |
| `0301` retirement row in `patches/FILE-SET-RETIREMENTS.tsv` | HOP-8 | with D201 |
| D203's two-tree A/B | HOP-10 | `DECISIONS.md` D203 |
| r443's **tag** — unblocked (ladder green, `validate-set.sh` green, gate 47 green) but a release action: fork refresh + worker images; the campaign re-cuts at `8e821c729` anyway | maintainer's call | `AGENTS.md` → Pushing policy |

---

## 6. State left behind (2026-12-06, end of the HOP-4 session)

| | |
|---|---|
| `~/llama.cpp` branch | `rebase-261206/carry` at **`9d10455f3`** (tree `2cce521b5`), working tree **clean**, no cherry-pick / merge / `hop-range` |
| `rebase-261206/up` | at **`92f76e5c5`** — HOP-5's start; **move it to `800ae7e23` before HOP-5** |
| other branches | `r443-chain` (the r443 tip `90075cb0a`), `r443-src`, `r443-opt0100` (`8bdb9e58f`), `r443-opt0101` (`b348bfbfe`) |
| build | `~/llama.cpp/build-rocm` = tree `2cce521b5` (`all`); `~/llama-scratch` untouched (optional tree `f036207f`) |
| delivery repo | `release.json` = `v18-81a22ceb7-r443` (unchanged — no re-cut yet); this session's records are in the commit that carries this file |
| hop logs | `work/hop-2/`, `work/hop-3/`, `work/hop-4/` (FA matrices are summaries; full console logs are `/tmp/hop{2,3,4}-fa-opmatrix.log`) |
| remote boxes | `fingon`/`halo` restored to **`rdna-boosts` (r441, `e2abacd0e`)**, clean; each keeps `hop2-check`/`hop3-check`/`hop4-check` with **`build-rocm` built at the HOP-4 tree** (`9d10455f3`), plus `/tmp/hop4-carry.bundle`.  Nothing pushed to the fork |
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
* **`test-backend-ops -o UNARY` matches nothing** — the unary ops are their own op names
  (`ABS,SGN,NEG,STEP,GELU,GELU_ERF,GELU_QUICK,SILU,TANH,RELU`).  `-o FLASH_ATTN_EXT` is the only aggregate.
* **A conflict hunk can contain a whole delivery block** beside upstream's one-line change (`TRAPS.md` T-74).
  Resolve into a working file, then run the delivery-`+` per-line presence check **before** `git add`.

---

## 7. Session log of this campaign

| session | hops | outcome |
|---|---|---|
| 2026-12-06 | HOP-0 | campaign opened; baseline measured and guarded; HOP-1 staged |
| 2026-12-06 | (r443, not a hop) | the delivery re-cut at `90075cb0a`: the FA instance retirement + the `0101` fix + the `q4_1`/`q5_0` retirement; HOP-0 re-taken there |
| 2026-12-06 | (r443 debt, not a hop) | r443's owed 7-arm ladder run and green (coherence reference `1c5d32ac537d`); the ladder found the optional `0101` artifact UNRUNNABLE (ten undefined tile-case symbols) and it was re-cut with the proper fix; gate 47 PASS, `gate-mixed-kv.sh` 12/12; HOP-1 sized at ONE conflicting file (`ggml-backend-reg.cpp`) |
| 2026-12-06 | **HOP-1** | **21 commits carried, tree `1318610e`.** One conflict (`ggml-backend-reg.cpp`, HRX #32700) as a pure **union**; T-3 13/13 identical; guard PASS; coherence `1c5d32ac537d`; ladder 7/7 green. Tool fix: `hop.sh --continue`. |
| 2026-12-06 | **HOP-2** | **10 commits carried, tree `19e6d743f`.** 3 unions (`kv_quantized` + budget term; the vec `kv_rows` capability inside the delivery's gate, still OFF; the shared-SWA-cell rule ported into `find_slot_ring`) and **1 DECLINED (`7dca4a8da`, D205 — the PLE conv fold would have gone dead)**; T-3 20/24 identical, 0 delivery lines missing; guard PASS at the r443 counts; coherence `1c5d32ac537d`; ladder green (prefill KLD `0.000000`/`100.000 %`, FA `7733/7733`, node budget, kv-residency 67/0, spec-purity, ple-conv, cross-arch `aa6691ba9089` + the `VEC` census on all three arches). Findings: `TODO` #444 (pre-existing fixture abort) and `TODO` #445 (the parked PLE conv question). 31 of 169. |
| 2026-12-06 | **HOP-4** | **9 commits carried, tree `2cce521b5`.** 3 unions (the AMD WMMA guard keeps `DKQ > 576` and takes upstream's `ncols2 == 1` relaxation; the mask-less many-query MMA branch added after the delivery's band/spec rules and gated on `wmma_256`; upstream's Pascal DP4A mmvq row APPENDED to the delivery's enum). Guard PASS; coherence `1c5d32ac537d`; prefill KLD `0.000000`/`100 %`; FA matrix 7754/7754 identical to HOP-3; **the dispatch's op-level A/B reads 4.39x (hs=72) and 4.60x (hs=40) MMA-vs-TILE**, with the census firing on gfx1201 and on gfx1100/gfx1151; cross-arch text unchanged. `TODO` #446 owes that launch a NUMERIC arm (perf mode validates nothing; no mask-less `nb>=128` correctness case; no vision GGUF here). Re-cut deferred to HOP-8 by ruling. 53 of 169. |
| 2026-12-06 | **HOP-3** | **13 commits carried, tree `07dd92378`.** 2 unions (`server-context.cpp`: upstream's `queue_results.terminate()` after the delivery's deferred-task abort loop; `unary.cu`: upstream's dst strides + the delivery's HC16 slot args, with upstream's `src && dst contiguous` dispatch); no decision. Guard PASS; coherence `1c5d32ac537d`; ladder green — FA **7754/7754**, unary op matrix **281/281** (the `v=1`/inplace arms take the new strided path), `gate-mmb-hc16` PASS on `halo`, `check-gen-docs` ok, cross-arch `aa6691ba9089`, faults clean. Finding: **T-74** (a resolution dropped the HC16 block; the per-line presence check caught it). 44 of 169. |
| — | **HOP-5** | ← **this session starts here** (`92f76e5c5..800ae7e23`, 13 commits, **heavy**) |
