# FA translation-unit decoupling — put the *policy* out of the kernel instantiations' include cone

**Status: OPEN — a design campaign. Nothing here is in `patches/`, nothing is applied to any `llama.cpp`
checkout, no block is proposed and no `TODO.md` handle is taken.**  Its own revision track is `-wip`
(`fa-tu-decoupling-wip1`); it never consumes a delivery revision.  Seeded 2026-12-12 at the maintainer's
request, after a build-time investigation into why small changes to a handful of files force a full
FlashAttention rebuild.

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
| `S1` | **split the policy layer out of the kernel cone** (`fattn-rdna.cuh` → constexpr half + `fattn-rdna-policy.cuh`; `fattn.cuh` likewise) | 2 delivery-owned headers + ~4 `#include` lines | policy edit **178 → ~4** objects (171 instance TUs leave the cone) | **low** — additive includes |
| `S2` | narrow `common.cuh`: the delivery's hot free functions move to a delivery header that only their call sites include | `common.cuh` + call sites | policy edit **315 → tens** | medium — many small additive edits in an upstream file |
| `S3` | kernel/launcher TU split, **tile** family first (per-pair TUs expose `fattn_kernel_t` factories; one launcher TU per family) | `fattn-tile.cuh`, `fattn-tile.cu`, `fattn-common.cuh` (`launch_fattn`'s template params → runtime data), the generator | *any* launcher-side edit **178 → 2-3**; cold build smaller | **high** — `launch_fattn` is upstream's |
| `S4` | the same for the **MMA** family (157 TUs) | `fattn-mma-f16.cuh` + generator | as `S3`, largest absolute win | **high** |
| `S5` | carry `S3`/`S4` to upstream as a PR; delete the delivery's copy when it lands | `upstream/` | the re-base cost of the whole campaign goes to zero | none (it is the exit) |
| (parked) | `common.cuh`'s **struct/field** additions | — | not attempted: a field change is global by nature | — |

**`S1` is the 80/20 and is deliberately first.** It needs no refactor of any upstream function: the two
hottest files are delivery-owned (one created by block `0000`, one 19 of whose 26 lines are the delivery's),
so the split is a move inside our own surface plus four `#include` lines. If only `S1` and `S2` are ever
done, the development-speed complaint is largely answered — policy edits stop rebuilding the FA set.

**`S3`/`S4` are the deep version** and they are not free: `launch_fattn` is templated on
`<DV, ncols1, ncols2, T_K_stride, T_V_stride, force_split>` and those become runtime data. That is a real
refactor of an upstream file in the hottest upstream file in the delivery, which is why the campaign order
puts it last and why [`UPSTREAM-PR.md`](UPSTREAM-PR.md) exists.

## 3. Decisions only the maintainer can make

| id | decision | why it is not an agent's call |
|---|---|---|
| `D1` | approve `S1`/`S2` (they move lines inside files owned by blocks `0000`/`0001`/`0004`/`0012`) | `AGENTS.md` rule 14: a change that moves a feature across block boundaries is the maintainer's |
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
