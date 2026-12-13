# REBASE — keeping the campaign cheap to carry across an upstream re-base

This is the constraint the rest of the campaign is shaped by. The user-facing goal is development speed;
the constraint is that **upstream moves**, and the delivery re-bases onto it (often, and with a lot of FA
churn). A build-architecture change that is elegant but conflicts every hop is a net loss.

Two things follow, and they are absolute:

1. **The campaign's delta must live in files upstream does not own, behind seams that are single lines.**
2. **Every step must be removable in one commit**, because the exit criterion for the deep steps is "upstream
   lands it and we delete ours".

---

## R0. The direction rule (inherited, restated in substance)

A hop **adds** upstream's new capability to the delivery and may **union** the two. It may not replace a
delivery arm, knob, file, option or instance because upstream now does "the same thing" — and a resolution
whose justification is a sentence rather than a measurement, a `static_assert` or a census is not a
resolution. The three questions, in order: *can both exist?* (union — the answer ~90 % of the time); *whose
behaviour ships and can the other's capability be added to it?*; *does adding the capability require deleting
a delivery arm?* (then it is a **decision**: stop and ask, record it).

For **this** campaign the rule has a mechanical corollary, because every change here is a code *move*:

> If a resolution requires re-expressing upstream's code rather than adding next to it, the step's seam was
> drawn in the wrong place. Move the seam, not upstream's code.

The re-base procedure and its traps are
[`archive/work/upstream-rebase-261206/PROCEDURE.md`](../../archive/work/upstream-rebase-261206/PROCEDURE.md)
and `TRAPS.md`; the conflict map is generated there, per hop. This file only adds what is specific to a
TU-boundary campaign.

---

## R1. Ownership map — what the campaign touches, and how much

| file | owner | campaign touches | size of the seam |
|---|---|---|---|
| `ggml/src/ggml-cuda/fattn-rdna.cuh` | **delivery** (created by block `0000`) | split into the kernel-shape half + the policy declarations header (`S1`) | ours: free to move, no conflict |
| `ggml/src/ggml-cuda/fattn-rdna-policy.cuh` | **delivery** (new) | the policy **declarations** (10 functions) | new file: never conflicts |
| `ggml/src/ggml-cuda/fattn-rdna-policy.cu` | **delivery** (new) | the policy **bodies** — the one TU a policy edit recompiles | new file: never conflicts |
| `ggml/src/ggml-cuda/fattn.cuh` | shared (26 lines, 19 delivery) | move the kernel-choice predicate to the policy header (`S1`) | one removal + one include |
| `ggml/src/ggml-cuda/fattn.cu`, `fattn-tile.cu`, `fattn-vec.cu` | shared, delivery-heavy | 1 `#include` each; in `S3`, the case function becomes table-driven | additive; the table is ours |
| `ggml/src/ggml-cuda/fattn-common.cuh` | **upstream** (1831 delivery-added lines) | `S3`: `launch_fattn`'s shape template params → runtime data; one `#include` in `S2`/`S1` | **the expensive seam** — see R5 |
| `ggml/src/ggml-cuda/fattn-tile.cuh`, `fattn-mma-f16.cuh`, `fattn-vec.cuh` | **upstream**, delivery-heavy | `S3`/`S4`: add factory declarations next to the existing `…_band_fetch_ahead_kernel` pattern | additive declarations only |
| `ggml/src/ggml-cuda/common.cuh` | **upstream** (1937 delivery-added lines) | `S2`: move delivery free functions out; add includes at call sites | many one-line seams |
| `ggml/src/ggml-cuda/template-instances/generate_cu_files.py` | **upstream** (delivery edits the type lists) | `S3`/`S4`: emit kernel-only TUs beside the existing ones | one emission loop, additive |
| `ggml/cmake/common.cmake` | **upstream** (delivery edits `FA_TYPES` derivation) | prepend the new TUs to `SRCS`, longest-compiling first | one list append |
| `ggml/src/ggml-cuda/template-instances/fattn-*-kernel-*.cu` | **delivery** (new) | the kernel-only TUs | new files: never conflict |

Rule of thumb taken from the table: **the campaign's own files are the campaign**. Every upstream file gets
a single line unless it is `fattn-common.cuh`, and that one is quarantined in `S3` and only entered with
`D2` approved.

## R2. The four rules

1. **New files over edits.** A capability lands in a new file that upstream does not have. The delivery
   already owns `fattn-rdna.cuh`; the campaign adds `fattn-rdna-policy.cuh` + `fattn-rdna-policy.cu` (the
   policy API and its one TU — `S1`, built, measured, **zero upstream seams**), `fattn-kernel-api.cuh` (the
   factory declarations and the pair/shape table type, `S3`) and the generated `…-kernel-*.cu` TUs.
2. **Additive seams, versioned.** Where an upstream file must change, the edit is an `#include`, a
   declaration, a table entry or a list append — never a re-expression of an upstream line. Each one is a
   row in [`SEAMS.tsv`](SEAMS.tsv) with the upstream base it was cut against, so a hop can diff the row set.
3. **Keep upstream's mechanism live as the control.** Until `S5`, the `DECL_FATTN_*_CASE` path stays
   compiled and reachable (the table lookup is paired with a census showing which path served the op; a
   `GGML_CUDA_FA_TABLE_DISPATCH=0` arm selects the old path). That is what makes the change removable in one
   commit *and* what makes "the new path never ran" a visible failure rather than a silent one.
4. **No renaming of upstream symbols, ever.** Our factories are additional names (`…_kernel<…>()` in the
   existing style). The instance-file naming is `fattn-tile-instance-<K>-<V>.cu` /
   `fattn-mma-f16-instance-<K>-<V>-ncols1_…` — the naming that `ggml_cuda_fattn_instances()`'s glob matches.
   The r443 defect (ten undefined tile-case symbols because two TUs were named so the glob never matched,
   and a shared library is allowed to carry undefined symbols) is the cautionary tale: **a naming change is
   a build change**, verified by `scripts/check-shlib-symbols.sh`, never by a green `all`.

## R3. `SEAMS.tsv`

One row per edit this campaign makes inside a file it does not own. Header:

```
# file	kind	shape	upstream_base	campaign_step	why
```

`kind` is the *shape of the conflict* the next hop will see:

| kind | meaning | expected resolution |
|---|---|---|
| `include` | one added `#include` line | union (Q1) |
| `decl` | an added declaration next to an upstream family | union |
| `table` | an entry in a delivery-owned table/array | union, or move with the table |
| `list` | an entry in a CMake/source list | union |
| `signature` | an upstream signature this campaign widens | **decision if upstream also changes it** (Q2/Q3) |
| `removal` | an upstream line the campaign deletes | forbidden unless it is the `S5` exit commit |

A hop is "cheap" when it adds no `signature` or `removal` row and resolves every other row by adding a
line. The campaign's success metric over time is this table's shape — read it at every re-cut, not the
build time (which is noisy).

## R4. Per-hop checklist

Run in this order, on the re-cut tree, and paste the numbers into [`MEASUREMENTS.md`](MEASUREMENTS.md):

```bash
# 1. delivery delta is intact: no feature, knob, file, option or instance lost
python3 ../../archive/work/upstream-rebase-261206/tools/preserve.py ...      # the hop's own form

# 2. seam drift: which upstream files moved under a seam since the last hop
git -C ~/llama.cpp merge-tree --write-tree <delivery-tip> <new-upstream-tip>  # conflict snapshot
diff <(cut -f1,2 SEAMS.tsv | sort) <(previous hop's copy)                     # seam rows added/closed

# 3. the cone still holds: a policy file must NOT reach an instance TU
archive/work/fa-tu-decoupling/tools/rebuild-matrix.sh \
    ~/llama.cpp/ggml/src/ggml-cuda/fattn-rdna-policy.cuh \
    ~/llama.cpp/ggml/src/ggml-cuda/fattn.cuh \
    ~/llama.cpp/ggml/src/ggml-cuda/fattn.cu

# 4. file-set reconciliation (a rung may never lose a file/#define/env var/option)
python3 scripts/check-rung-file-sets.py --rung <NNNN> --new-chain ~/llama.cpp --new-base <sha>

# 5. the delivery's own set verification, then the FA gates if a step changed codegen
scripts/validate-set.sh
scripts/check-shlib-symbols.sh
```

Step 3 is the campaign's whole point: the matrix is both the design's oracle and the drift detector. If a
hop moves a policy file back into the kernel cone (an upstream `#include` reordering is enough), the matrix
says so in one number.

## R5. When upstream reworks a file we sit on

| upstream move | our response |
|---|---|
| `launch_fattn` gains/changes template params (`S3` territory) | **Q2.** Keep upstream's signature and add a runtime-data overload that forwards; the table path calls the overload. If upstream *removes* a param we encode, that is a `signature` seam → decision, not an edit. |
| `fattn-common.cuh` is split or moved by upstream | good news: re-point the three includes, and delete any seam row for the part upstream separated. Re-run the matrix — the cone may already be narrower than our design assumed. |
| the generator (`generate_cu_files.py`) is rewritten | our emission loop is additive; re-add it to the new structure. The instance **names** must keep matching `ggml_cuda_fattn_instances()`'s glob (R2.4) — check with `check-shlib-symbols.sh`, not with `all`. |
| upstream renames instance TUs / regroups the pair axis | a **rename is not a loss** (`preserve.py`'s D104 rule: only a lost function counts). Update `common.cmake`'s list and the generator together, then `validate-set.sh`. |
| upstream adopts a kernel-factory/TU split itself | **exit.** Do `S5`: delete our table path, our census arm and our extra TUs in one commit, and remove the `SEAMS.tsv` rows for them. Keep the matrix as the regression detector. |
| upstream changes `common.cuh`'s struct surface | our `S2` move is orthogonal; re-run the matrix and record the new blast radius. Do **not** use the churn as an excuse to move fields (out of scope, parked). |
| upstream changes the FA type list / `GGML_CUDA_FA_QUANTS` defaults | delivery policy, not ours: the campaign only cares that the *policy* code is out of the cone. Re-measure, don't re-litigate. |

## R6. Exit criteria

The campaign is closed (and this directory moves WHOLE to `archive/work/fa-tu-decoupling/`, with the
`wip/CAMPAIGNS.md` row updated and a `WORKLOG.md` entry) when either:

* **`S1`+`S2` shipped** and the matrix reads a policy edit at ≤ 8 objects: the development-speed complaint
  is answered; `S3`/`S4` become a separate decision with their own numbers, or
* **`S5` happened** — upstream carries the split and the delivery's copy is deleted, or
* **refuted**: a step's neutral-move proof fails and the cause is structural (e.g. upstream's templating
  turns out to be load-bearing), recorded with the number that refuted it so the next session does not
  re-derive it.

No stub is left behind: a closed campaign moves out, per `AGENTS.md` → WIP rules.
