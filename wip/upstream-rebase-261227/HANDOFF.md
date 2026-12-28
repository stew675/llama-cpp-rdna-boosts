# HANDOFF — campaign `upstream-rebase-261227`

**Opened 2026-12-27.**  If this file and `LEDGER.md` disagree, the ledger wins.  Read `README.md` (charter and
named risks), `PROCEDURE.md` (one-hop manual), `TRAPS.md` (binding, especially §B), then `LEDGER.md`.

## 0. The one-line state

Campaign open; **HOP-0 and HOP-1 are DONE** (2026-12-27).  Delivery release still
**`v20-9c6a37dab-r674`** (base `9c6a37dab`, tip `6a7539b8c`, tree `3a418d240bc807831cc34eeebfbc3a6ee7e140e4`).
Pinned upstream snapshot is **`96585a55b`** (39 commits ahead; HOP-1 carried 15).  `~/llama.cpp` carry branch
is at `32f169297` (tree `845307a01204c2a140b8268772b48f7187ae481e`) with the `all` build current at that tree.
Next: **HOP-2** (`e7f360d90..3c13a6e30`, 14 commits).

| | |
|---|---|
| delivery repo branch | `rebase-261227` (from `main`; records committed there; not merged) |
| `~/llama.cpp` branches | `master` = `96585a55b`; `rebase-261227/up` = `e7f360d90` (HOP-1 point); `rebase-261227/carry` = `32f169297`; `rdna-boosts` = `6a7539b8c` (untouched) |
| current state | HOP-1 DONE; HOP-2 next; HOP-3 expected structural stop at `fa786e7e9`; HOP-4 final |
| maps | `CONFLICT-MAP.tsv`, `HOP-PLAN.md`/`.tsv`, `work/wholesale-merge-conflicts.txt` |
| tools | `tools/hop.sh` (adapted to `rebase-261227/carry\|up`), `tools/preserve.py`, `tools/scope.py` |
| working tree | clean at close; verify with `git -C ~/llama.cpp status --porcelain` |
| evidence | HOP-1 tree `845307a01204c2a140b8268772b48f7187ae481e` has `coherence`, `gate-prefill-logits`, `flash-attn-op-matrix` PASS in `~/.cache/rdna-boosts/evidence` |

## 1. Exact next actions (start of the next session)

1. Verify snapshot unchanged: `git -C ~/llama.cpp rev-parse origin/master` must be `96585a55b`
   (`96585a55b40f7262bffabb0093e13ed3de24f4e7`).  If it moved, stop and ask before re-pinning (T-42).
2. Verify clean tree and branch: `git -C ~/llama.cpp status --porcelain` empty,
   `git -C ~/llama.cpp rev-parse --abbrev-ref HEAD` == `rebase-261227/carry`,
   HEAD == `32f169297` (tree `845307a01204c2a140b8268772b48f7187ae481e`), no `CHERRY_PICK_HEAD`/`MERGE_HEAD`.
3. Set up HOP-2:
   ```bash
   cd ~/llama.cpp
   git branch -f rebase-261227/up 3c13a6e30
   ~/llama-cpp-rdna-boosts/wip/upstream-rebase-261227/tools/hop.sh e7f360d90..3c13a6e30
   ```
   Conflicts expected (write `work/hop-2-conflicts.txt` via `git merge-tree` before starting):
   `common/common.cpp` (`3bc92c891` `--moe-cache-fit` fix, D402/T-304), `src/llama-graph.cpp` (`358311e5f`
   granite residual skip, T-305), `ggml/src/ggml-cuda/mm.cu` and `tests/test-backend-ops/gemm.cpp`
   (`3c13a6e30` strided batched GEMM, T-302), plus SYCL/OpenCL/Vulkan and attention-test files.  Resolve with
   Q1/Q2 union; run the §5.1 ladder (build, coherence 111 chars `7e6229b260f6`, KLD, FA 8062, GPU faults).
   Because the hop touches `mm.cu` (delivery block 0012) and shared backend/test files, run `MUL_MAT` op matrix
   and width probe if `mm.cu` dispatch changed; cross-arch `fingon`/`halo` building/coherence is advisable once
   the hop closes.
4. HOP-3 (`3c13a6e30..fd36a77cf`) has the big one: `fa786e7e9` `--act-type bf16` across 20 shared files.  Carry
   commit by commit until the structural conflict; **stop and ask the maintainer before any choice that would
   drop or narrow delivery BF16/default code** (D601/Q3).  The ping-pong re-cut at that conflict requires
   explicit maintainer approval per `AGENTS.md` rules 12/13/14 (block structure / release cut); do not proceed
   to a re-cut or `main` merge/tag/push on a green tree alone.

## 2. Named risks to keep in view (details in `README.md` §2 / `TRAPS.md` §B)

- **HOP-2**: `3bc92c891` upstream MoE-cache-fit fix must not displace delivery cache default (D402);
  `3c13a6e30` mm.cu must preserve delivery MMQ/MMB bands and quantize routes (T-302).
- **HOP-3**: `fa786e7e9` BF16 activations — union only, generated docs owed, D601 stop-and-ask if defaults
  compete; `c75707e2f` skinny mul_mat; `a83f1919f` nvcc unroll workaround (compiler guard must not affect HIP);
  `fd36a77cf` sampling must keep delivery exact top-k fast path (`gate-fast-topk-penalties.sh`).
- **HOP-4**: final re-cut only after maintainer approval; `validate-set.sh`, `check-rung-file-sets.py`,
  `check-gen-docs.sh`, `check-credit.sh`, full release ladder.
- **Cross-arch boxes:** `fingon` (gfx1100, discrete) and `halo` (gfx1151 APU) — use `setsid nohup ssh … &`
  for parallel remote builds (T-76), never `pkill -f build-llama-rocm` over ssh.
- **Coherence shape:** `-c 4096 -n 24` is the release-validation shape (`111 chars sha=7e6229b260f6`); the
  AGENTS.md `-n 20` form gives `100 chars sha=1c5d32ac537d`, also deterministic.  Use the same shape per
  comparison and state it.
