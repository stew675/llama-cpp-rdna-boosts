# COLD START — r383 upstream re-base (ACTIVE, R00–R04 landed, R05 IN PROGRESS)

> **If you are resuming R05, read [`HANDOVER-R05.md`](HANDOVER-R05.md)** — it is self-contained.  This card is
> the one-screen summary of the whole campaign.

**Read this first, then `HANDOVER.md` (the detailed handover), `RUNGS.md` (the ladder) and `DECISIONS.md`
(open decisions).**

Campaign: `~/llama-cpp-rdna-boosts/wip/upstream-rebase-261129/`.  Ladder checkout: `~/llama.cpp`, branch
**`rebase-r383`** (never commit to `master` there — it is the pristine `db1165480` snapshot).

## §0 State

```bash
cd ~/llama.cpp && git status --short && git branch --show-current && git log --oneline -5
```

Expect: clean, `rebase-r383`, tip **`511b7a360`** (`block 04`), five commits on `db1165480`.

| item | value |
|---|---|
| rungs landed | **R00, R01, R02, R03, R04** (blocks 00–04) |
| next rung | **R05 — block 05 `015b1fb31`**, *in progress*: 8 of its 12 conflicted files are resolved and preserved at branch **`wip-r05-port`** (`8e8f68eca`, parent `511b7a360`); the ladder branch itself is clean at R04.  Resume procedure + the full resolution table: `RUNGS.md` §R05.  Outstanding: `fattn-mma-f16.cuh` (band + derived/kq_blocks + the untyped pair dispatch), `ggml_cuda_fattn_mma_kv_type()`, the gqa6-fold re-expression, then generate/build/verify |
| shipping reference / older A/B | `~/llama.cpp/build-rocm/bin-r382`, `bin-r381` |
| per-rung snapshots | `bin-r03`, `bin-r04`.  Snapshot each rung as `bin-rNN` |
| coherence reference | `100 chars sha=1c5d32ac537d` (`Qwen3.5-4B-Q8_0`, 1 GPU, `-sm layer`) |
| build | `cd ~/llama.cpp && ~/bin/build-llama-rocm` |
| pre-R05 FA instance set | `EXTRA_CMAKE_FLAGS='-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q4_1-q4_1;q5_0-q5_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;f8_e4m3-f8_e4m3'` — the r382 cache names `iq4_nl-iq4_nl`, which only block 05 legalises |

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
