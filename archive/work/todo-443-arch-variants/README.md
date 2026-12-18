# todo-443-arch-variants

**Status:** CLOSED at r551 (TODO #443 retired; no patch block or patch artifact changed and therefore no new
release/tag); recorded 2026-12-17.
**Tree:** `9361097f5c14fa28a1c5788d1a18365171f092aa` (the r551 release tree; scripts-only change, tree unchanged).

## What was owed

`scripts/gate-arch-variants.sh` had not run since r441; the 261206 re-base deferred the re-buy to the next major
checkpoint and HOP-12 (tree `823d2080`) built `build-dl` but stopped before the foreign gfx1100 library and the
gate run.  Acceptance: arms 1-4, 6 and 7 PASS on the current tip, evidence recorded in the ledger.

## Builds (same tree, ROCm 10.2, gfx1201 host)

- `~/llama.cpp/build-dl`: `GGML_BACKEND_DL=ON`, gfx1201, rebuilt at tree `9361097f`.
- `~/llama.cpp/build-gfx1100`: foreign-arch `libggml-hip.so` built at tree `9361097f` with `GGML_BACKEND_DL=ON`
  (`-DGGML_NATIVE=OFF -DGPU_TARGETS=gfx1100 -DAMDGPU_TARGETS=gfx1100`).
- `~/llama.cpp/build-gfx1036`: second-arch `libggml-hip.so` for the box's visible iGPU, built at tree
  `9361097f` with `GGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CUDA_FA_QUANTS=f16-f16
  -DGPU_TARGETS=gfx1036 -DAMDGPU_TARGETS=gfx1036`.

## Gate result

`scripts/gate-arch-variants.sh --build ~/llama.cpp/build-dl --foreign-lib ~/llama.cpp/build-gfx1100/bin/libggml-hip.so --foreign-arch gfx1100 --second-lib ~/llama.cpp/build-gfx1036/bin/libggml-hip.so --second-arch gfx1036`

PASS: arm 1 match-only (1 device, `787406751c1b`), arm 2 mixed libraries (1 device, same text), arm 2c census
(loader opened exactly the visible gfx1201 library), arm 3 foreign-only non-vacuity (0 devices), arm 4 plain-name
fallback (1 device, same text), arm 6 names (4 devices over gfx1201 + gfx1036 libraries, every name unique and
selectable), arm 7 offset-table (served device at runtime ordinal 1 named `ROCm1`, decode completed, same text).
SKIP: arm 5 union (mixed-arch box absent), arm 8/10 mixed-split transport (second rank is the integrated gfx1036,
refused by the r490 guard), arm 9 mixedce (needs 2 local-arch devices / `--devices 2`), arm 11 igpu-rank (box
exposes 4 devices).  Full log: `gate-arch-variants.log`.

## Two gate defects found and fixed on the way

1. **`cp -P` copied versioned backend symlinks as dangling links into the scratch view.**  A non-DL build names its
   output `libggml-hip.so -> libggml-hip.so.1 -> libggml-hip.so.1.3.0`; copying with `-P` placed only the symlink,
   not its target, so the foreign/second library was absent from the view (arm 3 passed 0 devices even without the
   arch filter; arms 6/7 could not find the second library).  Every library placement now uses `cp -L`.
2. **The header's foreign-library one-liner omitted `-DGGML_BACKEND_DL=ON`.**  A `GGML_BACKEND_DL=OFF` library has
   no `ggml_backend_init`/`ggml_backend_score`, so the DL loader cannot open it and arms 2/3 are vacuous.  The
   header one-liner now sets `GGML_BACKEND_DL=ON -DGGML_NATIVE=OFF`, and the gate checks both exported symbols on the
   foreign and second libraries (`dl_backend_ok`) so a non-DL library is a prerequisite error, never a vacuous pass.

No patch block or patch artifact changed; evidence recorded for tree `9361097f` with
`scripts/gate-evidence.sh record --gate gate-arch-variants --verdict PASS`.
