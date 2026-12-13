# FA translation-unit decoupling — put the *policy* out of the kernel instantiations' include cone

> **CLOSED, ARCHIVED 2026-12-13 at r509 — the exit criterion of [`REBASE.md`](REBASE.md) §R6 is met.**  `S1`
> (r508) and `S2` (r509) are **shipped in `patches/`** and are pure code moves: a policy *body* edit rebuilds
> **1 object / 1.3 s** (was 178 / 4 m 54 s) and an edit to a narrowed `common.cuh` helper **14 objects / 1 m
> 32 s** (was 318), which is inside the ≤ 8-object policy target once the launcher's own TU is counted.  The
> maintainer's decision (2026-12-13) is that the campaign stops here: **`S3`/`S4`, the kernel/launcher TU split,
> was NOT taken** (`D2`), so `SEAMS.tsv` is still empty -- `S1`/`S2` touched no file the delivery does not own.
> If that decision is revisited it is the maintainer's to reopen, and the reading order below (`REBASE.md` §R5,
> [`UPSTREAM-PR.md`](UPSTREAM-PR.md)) is unchanged.  It left `wip/` on the same decision (an archived campaign is a
> retained record, not work in flight); the `-wip` revision track stays parallel and consumed no delivery revision.

**Status: CLOSED at `S2` (2026-12-13, r509).**  Nothing in this directory is applied by anything; the
shipped artifacts are `patches/` and `optional/mixed-kv/0101-mixed-kv.patch`, recorded in `release.json`.
Seeded 2026-12-12 at the maintainer's request, after a build-time investigation into why
small changes to a handful of files force a full FlashAttention rebuild.

**Where the ladder actually stands:**

| step | state | result |
|---|---|---|
| `S0` | **done** | the matrix reproduces on `gfx1201`; a 1-line policy edit measures **4 m 54 s / 111 CPU-min** (a `touch` with unchanged content: 1.6 s — ccache handles a touch, not an edit) |
| `S1` | **SHIPPED, r508** (tree `cc17c612`, tip `23bf92d99`) | a policy **body** edit: **178 objects / 4 m 54 s -> 1 object / 1.3 s** (2.6 s wall with the link, re-measured on the shipped tree).  The design's own `S1` shape did *not* reach this — [`MEASUREMENTS.md`](MEASUREMENTS.md) §M7.1: the bodies must leave the include cone, not merely the file.  The optional `0101` was re-cut in the same change |
| `S2` | **SHIPPED, r509** (tree `ecf6d15c`, tip `54f58c195`) | the census picked 14 of the 52 functions by object fan-out: an edit to one rebuilds **14 objects / 1 m 32 s** against **318** (the whole backend) before.  3 stay because `common.cuh` calls them, 4 because their cone is most of the backend ([`MEASUREMENTS.md`](MEASUREMENTS.md) §M8) |
| `S3`/`S4` | not started | the high-conflict half, still `D2` |
| `S5` | not started | — |

**The optional block `0101` is affected** — its 5 policy hunks land in the new TU, and a re-cut exists.  `0100`
is not.  [`OPTIONAL-INTERACTION.md`](OPTIONAL-INTERACTION.md).

**The question this campaign answers.** The delivery's FA instance TUs are expensive and were named as a
standing development-speed problem. The investigation's finding is that **the pair matrix is not the
problem**: the *policy* headers are. A one-line change to a runtime decision header rebuilds 178 objects (171 of them FA instance TUs)
because the instance TUs instantiate a **launcher**, and the launcher's include cone contains the
delivery's whole FA policy layer. This campaign designs the separation, in a shape that survives an
upstream re-base.

## 0. Read this order

1. [`DESIGN.md`](DESIGN.md) — the measurements, the diagnosis, the target architecture, the step ladder
   `S0`…`S5`, and the alternatives that were already tried and rejected elsewhere in this repo.
2. [`REBASE.md`](REBASE.md) — the constraint that shapes everything above it: what the campaign is allowed
   to touch, the seam register, and the per-hop checklist.
3. [`MEASUREMENTS.md`](MEASUREMENTS.md) — the raw numbers, the exact commands, and what must be
   re-measured before any step is called done.
4. [`UPSTREAM-PR.md`](UPSTREAM-PR.md) — which parts are upstream-shaped, in what order, and the rule that
   lets the delivery drop its copy in one commit when upstream lands it.
5. [`OPTIONAL-INTERACTION.md`](OPTIONAL-INTERACTION.md) — what the split does to the optional blocks:
   `0101` (mixed K/V) must be re-cut and a re-cut is provided; `0100` is untouched.
6. [`prototype/`](prototype/README.md) and [`prototype-common/`](prototype-common/) — the measured
   artifacts of `S1` and `S2`.
7. [`PATCHES.md`](PATCHES.md) — where every artifact lives, how to regenerate a re-cut from scratch, and
   the seven traps that cost a cycle each.
8. [`HANDOVER.md`](HANDOVER.md) — the cold-start sheet: state, what is done, what is left (`S3`/`S4` =
   `D2`), and the first five commands.

## 1. The finding, in one table

Measured 2026-12-12 on this box (`build-rocm` configured for `gfx1150`), by touching a header and counting
the objects `make -n` would rebuild (`tools/rebuild-matrix.sh`):

| header touched | objects rebuilt | of which FA instance TUs | delivery-owned |
|---|---:|---:|---|
| `ggml-cuda/common.cuh` | **315** (the whole backend) | 171 | 1937 added lines / 107 hunks |
| `ggml-cuda/vecdotq.cuh` | 207 | 171 | 637 / 32 |
| `ggml-cuda/fattn-common.cuh` | 178 | **171** | 1831 / 119 |
| `ggml-cuda/fattn-rdna.cuh` | 178 | **171** | 700 / 17 (the file is delivery-created) |
| `ggml-cuda/fattn.cuh` | 178 | **171** | 19 / 2 (of 26 lines) |
| `ggml-cuda/fattn-mma-f16.cuh` | 158 | 157 | 1505 / 128 |
| `ggml-cuda/fattn-tile.cuh` | 9 | 8 | 999 / 99 |
| `ggml-cuda/fattn.cu` (the dispatcher) | **1** | 0 | — |

`fattn.cuh` is 26 lines. Touching it costs the same 178-object rebuild as touching a 3400-line kernel header (171 of those
objects are the FA instance TUs),
because the *set* is decided by the include graph, not by the size of the edit. That is the whole
complaint, quantified — and it is fixable without touching the pair matrix at all.

## 2. The ladder at a glance

| step | what | touches | expected effect | conflict surface |
|---|---|---|---|---|
| `S0` | the instruments + a recorded baseline matrix | `wip/` only | none (it is the oracle) | none |
| `S1` | **split the policy layer out of the kernel cone** (`fattn-rdna.cuh` → kernel-shape half + `fattn-rdna-policy.cuh` **declarations** + `fattn-rdna-policy.cu` **bodies**) | 2 delivery-owned headers + 2 new files + 1 `#include` | policy **body** edit **178 → 1** object (**measured**); an API or kernel-shape edit still costs the set | **none** — delivery-owned files only, `SEAMS.tsv` stays empty |
| `S2` | narrow `common.cuh`: the delivery's hot free functions move to a delivery header that only their call sites include | `common.cuh` + call sites | policy edit **315 → tens** | medium — many small additive edits in an upstream file |
| `S3` | kernel/launcher TU split, **tile** family first (per-pair TUs expose `fattn_kernel_t` factories; one launcher TU per family) | `fattn-tile.cuh`, `fattn-tile.cu`, `fattn-common.cuh` (`launch_fattn`'s template params → runtime data), the generator | *any* launcher-side edit **178 → 2-3**; cold build smaller | **high** — `launch_fattn` is upstream's |
| `S4` | the same for the **MMA** family (157 TUs) | `fattn-mma-f16.cuh` + generator | as `S3`, largest absolute win | **high** |
| `S5` | carry `S3`/`S4` to upstream as a PR; delete the delivery's copy when it lands | `upstream/` | the re-base cost of the whole campaign goes to zero | none (it is the exit) |
| (parked) | `common.cuh`'s **struct/field** additions | — | not attempted: a field change is global by nature | — |

**`S1` is the 80/20 and is deliberately first**, and it is **already built and measured**
([`prototype/`](prototype/README.md), [`MEASUREMENTS.md`](MEASUREMENTS.md) §M7).  It needs no refactor of any
upstream function: the two hottest files are delivery-owned (one created by block `0000`, one 19 of whose 26
lines are the delivery's), so the split is a move inside our own surface.  One correction to the original
design, found by measurement: **splitting the header is not enough** — the case/launcher functions live in
`fattn-tile.cuh` / `fattn-mma-f16.cuh` and every instance TU *explicitly instantiates* them, so inline bodies
stay in the cone wherever the header lives.  The bodies must move to a **translation unit**; that is the
shape that measures 178 → 1.  If only `S1` and `S2` are ever done, the development-speed complaint is
largely answered — policy edits stop rebuilding the FA set.

**`S3`/`S4` are the deep version** and they are not free: `launch_fattn` is templated on
`<DV, ncols1, ncols2, T_K_stride, T_V_stride, force_split>` and those become runtime data. That is a real
refactor of an upstream file in the hottest upstream file in the delivery, which is why the campaign order
puts it last and why [`UPSTREAM-PR.md`](UPSTREAM-PR.md) exists.

## 3. Decisions only the maintainer can make

| id | decision | why it is not an agent's call |
|---|---|---|
| `D1` | approve `S1`/`S2` (they move lines inside files owned by blocks `0000`/`0001`/`0004`/`0012`) | `AGENTS.md` rule 14: a change that moves a feature across block boundaries is the maintainer's |
| `D1a` | **which block creates the two new files** (`fattn-rdna-policy.cuh` / `.cu`)?  They carry lines that are spread over several blocks today, and a block is a LAYER (`AGENTS.md` → Block numbering), so this is a re-cut shape question, not a mechanical one.  The optional `0101` re-cut rides with the same decision | the block structure is the maintainer's |
| `D2` | `S3`/`S4`: refactor `launch_fattn`, or stop at `S2` and file the split upstream only? | either answer is defensible; the trade is delivery maintenance vs a temporary upstream-shaped delta |
| `D3` | upstream-first (file the PR, carry the interim) or delivery-first (land it here, offer it later)? | it changes the re-base cost profile for the next several hops |
| `D4` | is `common.cuh`'s struct surface in scope at all? (the campaign says no, and says why) | it would touch every block and cannot pay off for field edits |

Answering `D1`/`D2` is enough to start; `S0` needs no approval and is the first thing any session should
run.

## 4. What this campaign does NOT do

* **No new KV pair, no `0101` promotion, no default change.** The mixed-K/V question (and the review of
  contributor PR #491) is a separate matter; this campaign only removes the *cost penalty* that currently
  makes adding a pair feel expensive. `DESIGN.md` §F6 restates the pair-cost arithmetic so that decision can
  be taken on its own merits.
* **No `TODO.md` item, no block, no renumbering.** Findings live in this campaign's files; if the maintainer
  wants an item, that is theirs to create (`AGENTS.md` rule 16).
* **No source change on any branch of `~/llama.cpp`.** The campaign's prototypes, when they exist, live here
  as patches under this directory and are applied with the sanctioned flags only (`wip/` is never applied).
* **No claim that the build gets fast.** The claim is narrower: *edits to policy stop invalidating kernel
  instantiations*. Cold-build wins are a measurement owed at `S3`, not a promise.

## 5. The rules this campaign works under

1. **Measure, then decide, then record.** Every step's effect is stated as objects rebuilt before/after and
   as a wall-clock before/after, from `tools/rebuild-matrix.sh` and `tools/tu-cost.sh`, on this box.
2. **A pure code move owes a token-stream equality proof**, not a text gate: `clang -E` both passes
   (`+ -Xclang -fcuda-is-device`), file name and `ggml_abort` line numbers masked, byte-equal
   (`INVARIANTS.md` r479 item 4 is the model). Objects carry no debug info here (`-DNDEBUG`), so
   byte-identical objects are the expected result of a move.
3. **A change that moves codegen boundaries owes the FA gates**, not just the build: `test-backend-ops -o
   FLASH_ATTN_EXT`, `scripts/gate-prefill-logits.sh`, same-seed greedy text, `scripts/check-shlib-symbols.sh`
   (new TU boundaries change what is `extern`), and a **dispatch census** proving the new path served the op
   rather than silently falling back to the old one.
4. **New files over edits, additive seams over re-expressions** — the one rule that makes the campaign
   re-base-able. See [`REBASE.md`](REBASE.md) §R2.
5. **Nothing here is promoted without a gate ladder**, and a promotion is a block decision (ask first).
6. **Keep the instrument when a step closes**, even a refuted one: the matrix is re-run at every re-cut, and
   a refuted step's numbers are what stop the next session re-deriving the same "no".

## 6. The `S1` finding, in one line, for the next session

The policy layer's *bodies* must live in a translation unit, not merely in a different header: the
instance TUs explicitly instantiate the launcher that calls them (`DECL_FATTN_*_CASE`), so any inline
body in any header they include is in their cone.  Declarations cost nothing; bodies cost the set.
Measured `178 objects / 4 m 54 s -> 1 object / 1.3 s`, no `SEAMS.tsv` row, no numeric or text difference.
