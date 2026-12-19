# PR #577 — resolved: FOLDED into blocks `0008` + `0012` at r576

The submission (`wip/fix-moe-sink-reclaim-slot-ev-drain-r574/` in PR #577, `@zhq445078388`) was assessed and
**accepted** on its two-hazard diagnosis: the saturated-pool duplicate-reclaim in `access_locked()` did not check
`slot_state` or drain the per-device `slot_ev` events before overwriting a pool slot, and the sibling live-slot
free loop in `pool_rerank_from_heat_locked()` freed slots without checking that their recorded events had drained.

| what | where |
|---|---|
| block notes | `patches/README.md` 261219.023 amendment + blocks `0008`/`0012` |
| contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #577, `register`) |
| engineering facts | `INVARIANTS.md` r576 |
| release record | `WORKLOG.md` 261219.023 |

## What was submitted

One patch file, `1 file changed, +35/-19` (`ggml/src/ggml-cuda/moe-expert-cache.cu`), SHA-256
`0c1ddbe2b9ba47cb9cef530cda100876a953dfc19c1088b98bae920e51324598` (byte-identical to the `.AS-SUBMITTED` file
here; applies cleanly to the r575 tree with `git apply --check --whitespace=error`).  It:

- factors `pool_slot_drained_locked()` out of `pool_reap_locked()` (per-device `slot_ev` non-blocking query,
  clearing the sticky CUDA/HIP error after each query);
- guards the saturated-pool duplicate-reclaim scan in `access_locked()` with `slot_state[s2] == 1` and
  `pool_slot_drained_locked(*pool, s2)`, declining via the existing `g_sink_decl_noslot++` path when every
  candidate is retiring or still in flight;
- applies `!pool_slot_drained_locked(*pool, sl)` to the live-slot free loop in
  `pool_rerank_from_heat_locked()`;
- adds no environment variable and no policy change.

## Assessment and accuracy notes

The diagnosis and fix are correct.  `expert_src_done()` records a per-device event for every H2D source copied
from a pool slot, and `pool_slot_event()` reuses one event per `(slot, device)`; overwriting `pool->base + s *
host_bytes` or re-recording that event before every device's prior event has drained races whichever stream/device
is still reading the slot.  `pool_reap_locked()` already had the drain check for state-2 retirement;
`pool_rerank_from_heat_locked()` and the saturated-pool duplicate scan in `access_locked()` did not.  Skipping
state-2/state-0 slots in the duplicate scan is correct (state 2 is already being retired and will be reaped when
its event drains; state 0 is not live).  The conservative skip in the rerank free loop can leave a live unwanted
slot in place for a later rerank; it never corrupts a copy and the pool layout converges on the next pass.

Non-vacuity on this box (Linux gfx1201/ROCm 10.2, Qwen4-35B-A3B UD-Q4_K_M, 1 GPU, `--cpu-moe -lme 8
--moe-cache-mib 4096 --load-mode mmap --lazy-mode on -c 8192`, `prompts/kld-corpus-35b-in-domain.txt`, greedy
`-n 128`, `MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`):

| arm | `sink reclaimed` | `declined no-free-slot` | `demoted` | text |
|---|---:|---:|---:|---|
| r575 base | **822** | 155 | 1579 | 595 chars `sha=8c1775c5843b` |
| r576 folded tree | **0** | 632 | 1102 | 595 chars `sha=8c1775c5843b` |

The submitter's honest note that the 2x R9700 `R1_en` bimodality is a separate residency-trajectory effect and
not this race matches the code: the fix removes the unsynchronised pool-slot overwrite; it does not change cache
contents or routing order.  Their Windows 11 / 2x R9700 arms remain theirs.

## Block-placement correction

The submission named block `0008` only.  By current line ownership the four hunks split across two rungs:

- hunk 1 (the `pool_slot_drained_locked()` helper inserted after `table_pool_locked()`) applies at **block `0008`**;
- hunks 2-4 (the `pool_reap_locked()` body rewrite, the `pool_rerank_from_heat_locked()` free-loop condition and
  the `access_locked()` saturated-reclaim scan, whose context lines include block-`0012`-owned lines) apply only
  from **block `0012`** (both block-`0008` rungs are incomplete and refuse them).

The fold therefore lands the helper in block `0008` and the three call-site/body hunks in block `0012`.  Closure
stays 0 (later block calls earlier helper); block syntax stays 66 == ratchet; rung reconciliation reports 0
unexplained / 0 new.  No block added, renumbered or removed.

## Whitespace cleanup in the same re-cut

The regenerated patch set also strips the trailing blank line at EOF that `git apply --whitespace=error` reported
in blocks `0000`/`0001`/`0003`/`0007`/`0012`/`0016` (the introduced files and the incremental blocks that
continued them).  Every regenerated patch now passes `git apply --check --whitespace=error` with zero warnings.
The only source-tree deltas outside `moe-expert-cache.cu` are the blank-line-at-EOF removals in
`ggml/src/ggml-cuda/ggml-cuda-instrument.cuh` and `ggml/src/ggml-cuda/rope.cuh` (r575 -> r576 tree diff: 3 files
changed, +35/-21 total: the PR's +35/-19 plus those two trailing blank lines).

## Verification on the r576 tree (gfx1201, ROCm 10.2)

Tree `3e5e9be40a16d7e1eaa2019fef8dab029c89885a`, derived tip `177dfa61b`, release
`v20-c4b6890f8-r576`; whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, closure 0, syntax 66,
rung 0 unexplained/new, credit OK, hub-header churn 0, Windows lints OK); `check-gen-docs.sh` OK;
`check-shlib-symbols.sh` 16/16; `test-backend-ops -o MUL_MAT_ID` 1617/1617 (ROCm0);
`gate-prefill-logits.sh` PASS 0.000017 / 99.922 %; `gate-host-expert-text.sh --quick` PASS 2/2
`337 chars sha=bed4f0c88454`; `gate-host-pool.sh` 61/61 (ref `83d058e8af9c`, tsplit `e8e834bc572a`, KLD
0.000000 / 100.000 %); `gate-stage-keepup.sh` PASS A-G (text `bfe4242c6a53`, layer `4c86f56df048`, in-place
`e2dde701fc04`); GPU journal clean over the gate windows; remote builds on gfx1100 (`fingon`) and gfx1151 (`halo`)
built the same tree `3e5e9be40a16` rc 0.
