# COLD START — r383 upstream re-base (ACTIVE, R00–R05 landed, R06 next)

> **R05 is DONE** — its full record (resolutions, the two port bugs, every verification number and the
> findings for the final cut) is `RUNGS.md` §R05.6/§R05.7.  This card is the one-screen summary of the whole
> campaign; `HANDOVER-R05.md` is the historical resume document for that rung.

**Read this first, then `HANDOVER.md` (the detailed handover), `RUNGS.md` (the ladder) and `DECISIONS.md`
(open decisions).**

Campaign: `~/llama-cpp-rdna-boosts/wip/upstream-rebase-261129/`.  Ladder checkout: `~/llama.cpp`, branch
**`rebase-r383`** (never commit to `master` there — it is the pristine `db1165480` snapshot).

## §0 State

```bash
cd ~/llama.cpp && git status --short && git branch --show-current && git log --oneline -5
```

Expect: clean, `rebase-r383`, tip **`5a44ce409`** (`block 05` + three rung repairs), nine commits on `db1165480`.

| item | value |
|---|---|
| rungs landed | **R00, R01, R02, R03, R04, R05** (blocks 00–05) |
| next rung | **R06 — block 06 `e36c79674`, the MMB** (1 expected conflict, **D8** open).  Start it exactly like the others: `git cherry-pick e36c79674` on `rebase-r383`, resolve, `~/bin/build-llama-rocm`, coherence, then the rung's own gate (`RUNGS.md` ledger + the `AGENTS.md` gate table: an MMB per-arch row change owes a `llama-bench` prefill depth curve in both arms of the field, `gate-prefill-logits.sh` on the MoE shape, and same-seed text) |
| shipping reference / older A/B | `~/llama.cpp/build-rocm/bin-r382`, `bin-r381` |
| per-rung snapshots | `bin-r03` … `bin-r05`.  Snapshot each rung as `bin-rNN` |
| coherence reference | `100 chars sha=1c5d32ac537d` (`Qwen3.5-4B-Q8_0`, 1 GPU, `-sm layer`) |
| build | `cd ~/llama.cpp && ~/bin/build-llama-rocm` |
| FA instance set (R05 onward) | `GGML_CUDA_FA_QUANTS` must name `iq4_nl-iq4_nl` (block 05 legalises it).  It is a `CACHE STRING`, so an older `build-rocm` keeps the old list — fix `build-rocm/CMakeCache.txt` once (trap 1 in `HANDOVER-R05.md` §5.4) |

## §0.1 The rule R05 cost us (read before touching any kernel)

**A re-base must not drop or re-express delivery code without a measured A/B of that code, with an OP-LEVEL
instrument, on the shapes it serves.**  R05 nearly lost the delivery its biggest FA win (up to **8.0x** on
attention-heavy prefill) to a "correct and looks free" replacement that no gate, no same-seed text and no
`llama-bench` A/B could see.  `AGENTS.md` rule 13, `INVARIANTS.md` r383, `RUNGS.md` §R05.8.  Every remaining
rung replaces delivery kernels; each one owes its own measurement before the delivery's version goes.

## §1 Traps that already bit this campaign

1. **The pristine `db1165480` build hangs on its first GPU compute** (the r328 campaign's BASE BLOCKER, still
   live): VMM on, same `#30542` address-reserve-before-`cuMemCreate` sequence.  `GGML_HIP_NO_VMM` is a CMake
   option, not an env var.  **Do not use a pristine build as a GPU baseline** unless it is configured
   `-DGGML_HIP_NO_VMM=ON`; and do not touch `~/llama-scratch` (it holds an unrelated WIP campaign at
   `3a4a96b61` with 23 uncommitted files).
2. **`git cherry-pick` auto-merges can be semantically wrong.**  R03's `gated_delta_net.cu` read op param 1 as
   both `n_rs_batch` (delivery) and `n_pend` (upstream replay).  Always read the *auto-merged* hunks in a file
   both sides touched, not just the conflict markers.
3. **The build cache's `GGML_CUDA_FA_QUANTS`** must match the tree (see §0); a stale `iq4_nl-iq4_nl` aborts
   configure before block 05.
4. Keep GPU commands inside `timeout 300` (the user's limit unless a build genuinely needs more).
5. A pristine worktree exists at `~/llama-pristine-r383` (detached `db1165480`) whose `build-rocm` is VMM-on
   and hangs (trap 1).  It is the place for a `-DGGML_HIP_NO_VMM=ON` oracle build if one is ever needed; it is
   not a GPU baseline as built.

## §2 Open decisions

`DECISIONS.md`: **D4 DECIDED** — keep the union; the A/B at the final rung decides whether the snapshot is
retired (zero tombstones).  **D1 DECIDED** — re-port the BF16/quantized tile FA onto upstream's typed loader,
close to mainline.  D2/D3 are pending at R08/R10 and R11.  Stop and ask before deleting delivery code; record
the answer in `DECISIONS.md` and the rung in `RUNGS.md`.
