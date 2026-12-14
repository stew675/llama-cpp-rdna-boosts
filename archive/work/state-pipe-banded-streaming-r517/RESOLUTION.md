# PR #522 — resolved: PROMOTED into blocks `0012` + `0014` at r523

The submission (`wip/state-pipe-banded-streaming-r517/` in PR #522, `@zhq445078388`) was assessed,
**accepted with three corrections**, and folded into blocks `0012` + `0014` at release
`v19-8e821c729-r523` (`tree 7bf277680f20441042d037f3d9d12f1ab67ddf64`, `tip ab96cba76`,
base `8e821c729`).

| what | where |
|---|---|
| the block note | `patches/README.md` 261214.019 amendment + blocks `0012` and `0014` |
| the variable documentation | `ENVIRONMENT.md` §4 (`LLAMA_STATE_ASYNC_MAX_MIB`), `DIAGNOSTIC.md` §4 (`LLAMA_STATE_BANDED`, `LLAMA_STATE_TIMING`) |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #522, `register`) |
| the engineering facts | `INVARIANTS.md` r523 |
| the optional re-cut | `optional/two-lane-prefill/README.md` |
| the gate | `scripts/gate-state-pipe.sh` (`banded`/`banded0` arms, added in this fold) |

## What was submitted

A four-file change against `v19-8e821c729-r517` (`src/llama-context.cpp`, `src/llama-context.h`,
`src/llama-state-pipe.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`; `+750 / -269`) that (1) lifts the
`LLAMA_STATE_ASYNC_MAX_MIB` hard refusal cliff by streaming states above the cap in bounded bands
through the packed per-device pinned stage (2-slot ping-pong on the existing 8 per-backend events,
oversized slices split on row or 64-byte-aligned 1-D boundaries, `LLAMA_STATE_BANDED=0` kill switch);
(2) replaces the per-row `llama_state_copy_piece` vector with compact 2-D slice descriptors and a
scoped per-flush worker pool; (3) binds the target device before `cudaMallocHost` in the per-device
`ROCm_Host` allocator and pin chunk, and bounces foreign-device pinned pointers on owner-only Windows
HIP VMM (`--kv-window`) regions through the device's own pin chunk.

## Assessment

Every checkable claim reproduced:

- **Base and result trees**: applying the submitted patch to `v19-8e821c729-r517` tree
  `8447a0230d2f99b8237ead959406c9b6977eec86` produces its claimed patched tree
  `f68bbe932f951cebe61a43f5deb8d06e8dcee577` exactly (`+750/-269`, 4 files, LF-only).  It rebases onto
  r522 with only the block-`0016` flush-hook context at `rows_from_host` moved (the r522 tree differs
  from r517 in that one file/region only).
- **The Linux behaviour is real and a win, not just a Windows story.**  Measured here (gfx1201, ROCm
  10.2, 2x R9700 `-sm tensor`, Qwen3.8-27B-Q4_K_M, 20 350-token prompt -> 1 406.5 MiB state):
  `MAX_MIB=256` streams in **12 bands / 2 slots** with save ~97 ms and restore ~97 ms against the
  synchronous pre-r523 path's ~197 ms / ~220 ms, matching the unbounded `MAX_MIB=2048` arm
  (~95 / ~101 ms) while pinning **~256 MiB instead of ~1.4 GiB**.  Qwen4-35B-A3B with
  `KV_WINDOW=4096` restores a 505.0 MiB state in 5 bands with 11 mirrored slices byte-identically.
  All arms (`sync`, `pipe`, `pipe1`, `read1`, `copy0`, `banded`, `banded0`) read byte-identical
  restored text cycle by cycle on canonical, `-sm layer`, 1-GPU and `KV_WINDOW=4096` runs;
  `test-backend-meta-plan` 26/26 and `test-llama-context` 17 pass / 1 skip / 1 known `rf` failure
  (2-device tensor; same set as the previous tree).
- **Three corrections were folded (all recorded in `INVARIANTS.md` r523):**
  1. The band `dev_cap` floor was `max(1 MiB, max_bytes / (n_slots * n_dev))`, which could exceed a
     small configured cap on a multi-device split.  It is now `max(64, max_bytes / (n_slots * n_dev))`,
     so `n_slots * sum_j(max_dev_need[j]) <= max_bytes` holds for every positive MiB-granular cap.
  2. The claim that total pinned memory stays `<= LLAMA_STATE_ASYNC_MAX_MIB` is not literally true:
     `state_stage_dev` still rounds each region's grow-only allocation up to its 16 MiB granule (their
     own stress row shows `MAX_MIB=16` -> 32 MiB pinned on 2 devices).  The code/comment/docs now say
     the **staged bytes per slot** are bounded by the cap and the allocation adds that per-region
     rounding.
  3. The Win32 foreign-pinned bounce was only on the tight KV-region read and the existing staging
     branch of `rows_from_host`; a declined staging path (`GGML_CUDA_STAGE_PIN=0`, oversized row) or
     the per-row `rows_to_host` fallback still issued the WDDM-aborting direct DMA into the foreign
     pinned buffer.  Both fallback paths now bounce unconditionally through the device's own pin chunk
     (and the row setter/getter route applies the same guard), so the claim holds on all four VMM
     transfer paths.
- **The contributor's Windows arms remain theirs** (Windows 11 WDDM, 2x R9700, ROCm 10.0: Qwen3.8-27B
  36.3K/61K states, Qwen4-35B-A3B resident/windowed, byte-identical greedy vs `LLAMA_STATE_ASYNC=0`,
  warm wins 2.2x-4.5x, 3-arch compile).  No Windows host exists in this repo's validation set; the
  Linux record is the gate evidence above plus the source review of the guarded paths.

## What the fold did

- **Folded into blocks `0012` + `0014`**: block `0012` carries the state-pipe/context changes, the
  pin-chunk/`ROCm_Host` device binding and the Win32 setter/getter guard; block `0014` carries the
  KV-region row helpers and the 2-D getter call-site signature update.  Block `0016` replayed and its
  r522 flush-hook sites are preserved; closure stays 11 and block syntax stays 76 (no new block).
- **Optional `0100` re-cut** on the new default tree: its own diff is unchanged, auto-merged cleanly
  by `git am -3` and re-exported: sha256
  `54b08fa012e338dcfedd4080b6003d1dffbd6fbf1a5020d7368425e6a75c4db0`, applied tree alone
  `86992f564d0013f81ad6d87a6e4d7af7251564e2` (also the cumulative tree; one artifact), strict `git am`.
- **Docs/credit:** `ENVIRONMENT.md` §4, `DIAGNOSTIC.md` §4, `CONTRIBUTORS.md`, `INVARIANTS.md` r523,
  `patches/README.md` 261214.019 + block notes, `optional/two-lane-prefill/README.md`, the new
  `gate-state-pipe.sh` arms, and this archived campaign.

## Verified here (gfx1201, ROCm 10.2, tree `7bf277680f20`)

* `scripts/validate-set.sh` **OK** (strict apply/tree, optional strict apply/tree, rung reconciliation
  **0 unexplained / 1 new env** (`LLAMA_STATE_BANDED`), closure **11**, block syntax **76**, credit 0
  debt (137 rows), Windows portability clean, system-header closure and tree hygiene OK).
* Whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**; `check-gen-docs.sh` ok;
  `check-windows-paths.sh` safe (6276 paths); `build-containers.sh --check-module --force` covers all
  11 image arches (`gfx1030`..`gfx1201`); `gate-optional-build.sh` (gate 47) **PASS** on optional tree
  `86992f564d0013f81ad6d87a6e4d7af7251564e2`.
* Coherence `111 chars sha=7e6229b260f6` (matches r522); canonical `gate-prefill-logits.sh`
  **0.000000 / 100.000 %**; `gate-state-pipe.sh` **PASS** canonical and **PASS** with
  `KV_WINDOW=4096`, including `banded` forced multi-band (max 28 bands at `MAX_MIB=16`) and `banded0`
  bypass census; `gate-ckpt-reuse.sh` **PASS**; `test-backend-meta-plan` 26/26; `test-llama-context`
  same 17/1/1 set; `check-gpu-faults.sh` clean.

Record: `WORKLOG.md` 261214.019; `patches/README.md` (261214.019 + blocks `0012`/`0014`);
`ENVIRONMENT.md` §4; `DIAGNOSTIC.md` §4; `INVARIANTS.md` r523; `CONTRIBUTORS.md` (PR #522);
`optional/two-lane-prefill/README.md`.
