# block-rung-closure — TODO #422 (option (b): repair the re-cut)

**Status: TOOL COMPLETE AND VERIFIED; REPAIR NOT YET APPLIED.** Created 2026-12-05, paused for the other
development box's `main` push (a re-cut regenerates every patch, so applying it before that push would be
thrown away).

## What the defect is

A block is a **layer** (`AGENTS.md`), so one TU may receive hunks from several blocks. The failure mode no build
can see: block N adds `if (x) {` and block N+3 adds the matching `}`, so every rung *between* them holds a file
that does not parse — while the shipped set (the last rung) balances and builds. r383 shipped **422** such
(rung, file) versions. Cost: a `git am`/rebase touching such a file meets a conflict whose cause is hundreds of
lines away, and `scripts/gate-per-block-build.sh` blames the block that finally closes the construct.

## What is in place (committed)

| item | state |
|---|---|
| `scripts/check-block-syntax.py` | the check: lexer-based (comments, strings, raw strings, char literals stripped), scans only the files each rung CHANGES (~12 s), ratchet `RATCHET_BAD = 422`, `BLOCK_SYNTAX_STRICT=1` = zero, and lists files it cannot judge (tip version unbalanced = preprocessor conditionals) as EXCLUDED. Wired into `validate-set.sh` as **check 13** |
| `scripts/recut-chain.py` | the repair: per-line ownership (blame + a provenance replay of the chain's diffs), then R1 atomic-replacement, R2 structural closure, R3 targeted bracket-pair repair, R4 deletion-pair closure; materialises the rungs with the original messages/authors/dates. Verified: the last rung's **tree equals the input tip tree byte for byte** (`8e208394…`), so the shipped artifact cannot move |
| measured | shipped chain **422** → re-cut **287** (its own change-point scan); the `--check` form of the tool is a dry run |
| `benchmarks/2026-12-05-build-cost-levers.md` | TODO #418's lever measurements (tiling axis already reachable; `GGML_CPU_ALL_VARIANTS` is forced by the per-arch image split) |

Bugs found and fixed while verifying the tool (all in it, not in the delivery): non-text/binary files are
byte-copied at the rung that first carries them; a file without a trailing newline keeps that property; a path
with no line present at a rung is *absent*, not an empty file; per-path `git diff <revs>` can emit two file
sections for one path (a rename), which misaligned every later line — the alignment is `difflib` opcodes now; a
deleted base line whose removal the chain's hunks do not attribute takes the block of its nearest owned line;
and **block ids `0300`/`0301` are rung ordinals 19/20, never `int("0300") == 300`** (that one silently dropped
every `0300`/`0301` line from the rebuild — the tree check caught it).

## The residual (287) and the next step

One class remains: **a block deletes a line whose replacement (or whose closing partner) arrives in a later
block**, so the rungs between hold half a construct. `common/fit.cpp` at rung 0012 (`('mismatch', ')', 69)`,
culprit `add0` — an unchanged line) is the shape.

Fix to implement: **R5 — a pure deletion defers to the block that lands the replacement at the same position**,
found through the final file's bracket structure (the deleted line's slot is the enclosing construct's opener,
which is an added line of some later block; the deletion moves to that block). The oracle is already the
tool's own scan, so the loop that converges R3 can drive R5 the same way.

Then, in one pass **after the other box's push**:

1. re-run `recut-chain.py` against the *new* chain with `--temp-owner src/llama-graph.cpp=0012` (the #425 fix,
   below, folds into block `0012` — it is not a new block);
2. `scripts/make-patches.sh` from the re-cut repo, `scripts/make-release.sh`;
3. `scripts/check-rung-file-sets.py`: the repair changes which block CREATES some files (block `0000`'s 1-line
   `ggml-cuda-slab.cu` fragment joins block `0001`, …). Each such move needs a `patches/FILE-SET-RETIREMENTS.tsv`
   decision row — that is the maintainer's option (b) and the reason this is a block-structure decision;
4. lower `RATCHET_BAD` in `check-block-syntax.py` to the new count (and to 0 if R5 closes it), `validate-set.sh`
   (including `BLOCK_SYNTAX_STRICT=1` and `BLOCK_CLOSURE_STRICT=1`), then the normal release ladder.

## The #425 fix that must ride along (folded into block `0012`)

`llm_graph_context::build_conv_state_store` lost its `[TAG_RECURRENT_ROLLBACK_SPLITS]` body at r417 (replaced by
`GGML_UNUSED(n_cols/offs)` on the reasoning "delta-net no longer reaches it"). The replay-whitelist archs indeed
do not, but every **snapshot-form** arch still does with `n_rs_seq > 0` (mamba/SSM, shortconv, Inkling 2), so
their conv-state rollback slots are never written and a rollback replays a stale conv history. Measured: base
`81a22ceb7` passes `test-llama-context` **154/154**; the delivery tip fails **6** (`inkling2-moe`, `lfm2`,
`lfm2moe`, `lfm3`, `nemotron_h`, `nemotron_h_moe`), deterministically, in `rollback` and `replay` only. Restoring
upstream's body: **154/154**, and the whole 19-case test green. The patch is banked as `.git/425-fix.patch` in the
delivery repo (30 lines, `src/llama-graph.cpp` only) and as branch `tmp-425` in `~/llama.cpp`.
