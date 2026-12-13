# HANDOVER — cold start for the rest of `fa-tu-decoupling`

Written 2026-12-13 at **r509** by the session that shipped `S1` and `S2`.  Read this first, then
[`README.md`](README.md) (the ladder), [`DESIGN.md`](DESIGN.md) §F3/F4 (the design and its correction),
[`MEASUREMENTS.md`](MEASUREMENTS.md) (§M7 = S1, §M8 = S2), [`PATCHES.md`](PATCHES.md) (where every artifact lives
and how to regenerate it), [`REBASE.md`](REBASE.md) (the re-base constraint), [`SEAMS.tsv`](SEAMS.tsv) (still
empty), [`OPTIONAL-INTERACTION.md`](OPTIONAL-INTERACTION.md) (the `0101` consequence).

## 1. State

| item | value |
|---|---|
| deliverable | `release.json` → `v19-8e821c729-r509`, default tree `ecf6d15c078f6ca7d36550b96da00ab40a2e99ce`, tip `54f58c195`, optional tree `fb76c562ccd5667c273a1e90d5c2baa2e58d7028` |
| `~/llama.cpp` | branch `rdna-boosts` at `54f58c195`, tree `ecf6d15c…`, working tree CLEAN, `build-rocm` current |
| pushed | yes — `origin/main` (the delivery repo).  **No tag, no fork refresh, no container image** |
| gates on r509 | `validate-set.sh` OK; gate 38 OK (9 decision rows); block syntax 76 = the ratchet; gate 47 PASS on the optional tree; FA text/census/op-matrix unchanged from r507 (pure moves) |
| owed on the tagged tree | `gate-prefill-logits.sh`, `gate-spec-purity.sh` (`plain == draft-mtp`, multi-device) |

## 2. What is done, and what it bought

* **`S1` (r508)** — the FA *runtime policy* left `fattn-rdna.cuh` and became an API
  (`fattn-rdna-policy.cuh`, 10 declarations) plus one TU (`fattn-rdna-policy.cu`, the bodies).  A policy **body**
  edit: **178 objects / 4 m 54 s → 1 object / 1.3 s**.  The optional `0101` was re-cut in the same change (its
  policy hunks moved; `ggml_cuda_fattn_tile_kv_mixed_ok` had to become one **exported** definition).
* **`S2` (r509)** — the delivery's *narrow* `common.cuh` additions moved to `common-rdna-host.cuh` (11 host) and
  `common-rdna-dev.cuh` (3 device): an edit to one is **14 objects / 1 m 32 s** against **318** (the whole
  backend).  3 functions stayed because `common.cuh` itself calls them, 4 because their cone is most of the
  backend.

Both are **code moves**: greedy text `sha=ad1333a99867` unchanged, `git diff` against the previous revision is
exactly the moved lines plus the include lines, `check-shlib-symbols.sh` green.

## 3. What is left

**`S3`/`S4` — the kernel/launcher TU split — and it is the maintainer's `D2` decision, not an agent's.**  The
shape: the per-pair instance TUs currently instantiate the *launcher* (`…_case<>()`), which is why the launcher's
cone is inside all 171 of them.  `S3` gives each pair a **kernel-only TU** exposing `fattn_kernel_t` factories, one
non-templated launcher TU per family, and moves `launch_fattn`'s shape/element-size template parameters
(`DV`, `ncols1`, `ncols2`, `T_K_stride`, `T_V_stride`) to runtime data (`force_split` stays templated: the padded
GQA-6 fold is the only setter).  `S4` is the same for the MMA family (157 slices).  It enters upstream's hottest
FA function, so `REBASE.md` §R5 and `UPSTREAM-PR.md` (P1/P2, upstream-first vs delivery-first) are the reading.

**Do not start it without an explicit go-ahead.**  `AGENTS.md` rule 14 and the campaign's `D2`: a green ladder is
not approval.  If the answer is "stop at S2", the campaign's exit criterion (`REBASE.md` §R6: a policy edit at
≤ 8 objects) is already met and the campaign closes by moving this directory to `archive/work/`.

**Also open, outside the ladder**
* `TODO` **#473** — the per-TU device codegen cost (the `--lto-CGO3 -O3` device link).  Separate axis, already
  measured: `mmvf.cu` 256.7 s at `-O3` vs **140.2 s at `-O1`**, with the runtime cost of `-O1` **unmeasured**.
  Lever 1 there (the `-j`/memory curve) needs no decision.
* The release-time items: the **tag** for r508+r509, the **fork refresh** (`scripts/fork-refresh.sh`), the
  container images via the worker, and the two gates listed in §1.

## 4. Traps that cost a cycle each (also in `PATCHES.md` §4)

1. A rung may hold a **partial** construct; moving it adds a block-syntax row and fails the ratchet.
2. A `#include` insert must anchor in the file's **prologue at preprocessor depth 0**.
3. **Never** end a generated file with a blank line (`git am` whitespace warning = fail, even with a matching tree).
4. A re-cut driver needs **two trees** (`orig/` for the untouched patches, `xf/` for the transformed state).
5. **Gate 38 rows are scoped to the last TAGGED release** (`v19-8e821c729-r507`), not to the working revision.
6. The r509 re-cuts **normalise** per-block diffs, so some counts move while the tree does not — 5 decision rows
   record it; do not re-expand the hunks.

## 5. First five commands

```bash
cd ~/llama-cpp-rdna-boosts && git pull --ff-only
python3 -c "import json;d=json.load(open('release.json'));print(d['release'],d['tree'],d['tip'])"
archive/work/fa-tu-decoupling/tools/split-policy.py --self-test      # both must be BYTE-identical
archive/work/fa-tu-decoupling/tools/split-common.py --self-test
cd ~/llama.cpp && git log --oneline -1 && git rev-parse HEAD^{tree}   # must be 54f58c195 / ecf6d15c…
```
