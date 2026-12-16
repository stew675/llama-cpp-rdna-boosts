# PR #543 — resolved: FOLDED into block `0016` at r541, with staging code as submitted

The submission (`wip/fix-win32-hip-peer-copy-ordering-r540/` in PR #543, `@zhq445078388`) was assessed and
**accepted as submitted (no code correction needed)**, and folded into block `0016` at release
`v20-8e821c729-r541` (tree `e8d93a4c8f2d1f0cb63375c69d9119574b03b2ac`).

| what | where |
|---|---|
| the block note | `patches/README.md` 261215.029 amendment + block `0016` |
| the variable documentation | `DIAGNOSTIC.md` §6 (`GGML_CUDA_WIN32_STAGED_PEER`) |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #543, `register`) |
| the engineering facts | `INVARIANTS.md` r541 |

## What was submitted

A single-file change in `ggml/src/ggml-cuda/ggml-cuda.cu` (`+238/-79`, 31 hunks): on Windows WDDM HIP,
`hipMemcpyPeerAsync` between non-bidirectional-P2P pairs ignores prior work on `src_stream` and copies stale
bytes; the new `ggml_cuda_win32_peer_copy_needs_staging()` (caches `hipDeviceCanAccessPeer` once;
`GGML_CUDA_WIN32_STAGED_PEER=0` A/B) routes the three cross-device copy sites through
`ggml_cuda_peer_copy_staged()`.  The staged helper is hardened platform-independently: 32 MiB bounce-buffer cap
with chunking, a 16-slot `(d2h, done)` event ring with chain-tail drain on wrap/realloc, `ggml_cuda_lock` +
capture-stream assertions, `cudaHostAlloc(..., cudaHostAllocPortable)` on HIP (CUDA/MUSA keep `cudaMallocHost`),
and the staged async path skips the redundant cross-device `copy_event` record/wait.

## Assessment

Every checkable claim reproduced: patch applies with `git am --whitespace=error` at r540 and produces the
claimed tree `b780cecb86c13aadcad24558d73fa55a0aef339d`
(sha256 `706bfed52eac774c057422354d4db41cb26b32e9bed678f470f850c0ee88181d`, 24 490 bytes).
**One ownership correction:** the PR body names block `0001`, but the current lines it edits are block `0016`'s
(the peer-copy contract / `ggml_cuda_win32_flush_active_comm` rung), so all 31 hunks fold into block `0016`;
closure stays at `11`.  On Linux the Windows routing predicate compiles to `return false;` and all four CUDA
copy sites behave as before; the staged helper is reached for slab peer pairs whose grants refuse, and the
3-GPU 35B-A3B slab arm exercised it (`staging it through host memory` for `0 -> 1` and `1 -> 2`, clean
completion, no GPU fault).  `gate-host-pool.sh` 61/61 and `gate-state-pipe.sh` PASS with the tree's text
anchors unchanged.  `gate-moe-promise.sh`'s `seq` arm passed; its `fault` arm hit the pre-existing intermittent
HIP capture abort (`operation failed due to a previous error during capture`, the `TODO` #386 class) and the
failure reproduces with PR #543's staged body and async impl reverted to the r540 code, so it is not a
regression from this PR (recorded in `INVARIANTS.md` r541).  The contributor's Windows live arms (Windows 11,
2x R9700, ROCm 10.0) are theirs.

## What the fold did

- **Folded into block `0016`** (all 31 hunks; the block message gains an r541 paragraph); blocks
  `0017`-`0300` replayed strictly; folded tip tree equals r540 tree + PR #541 + PR #543
  (`e8d93a4c8f2d1f0cb63375c69d9119574b03b2ac`).
- Docs/credit: `DIAGNOSTIC.md` §6 row, `CONTRIBUTORS.md` row, `patches/README.md` amendment + block note,
  `INVARIANTS.md` r541.

Record: `WORKLOG.md` 261215.029; `patches/README.md` 261215.029; `DIAGNOSTIC.md` §6;
`CONTRIBUTORS.md` (PR #543); `INVARIANTS.md` r541.
