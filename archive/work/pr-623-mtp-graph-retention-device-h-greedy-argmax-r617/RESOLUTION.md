# RESOLUTION — PR #623, decode graph retention + M4-D device h ping-pong + exact greedy device argmax, promoted r622

**Status: PROMOTED (2026-12-24, r622).**  Contributor PR #623 (`@zhq445078388`) adds decode graph-cache retention
(buffer-handle-free replay node match plus `prop_bufs` metadata, full node/source structural key, 256-entry LRU map
cap in `graph-cache-lru.h`, plain-`cudaFree` graph memory generation, multi-token width test before the key), M4-D
device-resident 2-slot `h_nextn` ping-pong with Meta-wrapper compatibility for `-sm tensor`, and MTP-CHAIN Phase 1
exact 0-ULP greedy device argmax (`mtp-greedy.cu`, mapped pinned host poll, multi-lane `-sm tensor` merge, host raw
fallback).  Kill switches: `GGML_CUDA_GRAPH_IGNORE_BUFFER=0`, `GGML_CUDA_GRAPH_KEY_SHAPE=0`,
`GGML_CUDA_GRAPH_MAX_ENTRIES` (default 256), `LLAMA_MTP_DRAFT_DEV_H=0`, `LLAMA_MTP_DEV_GREEDY=0`.

**Assessment.**  Sound and accurate on the mechanism; the three kernel/host pieces are self-contained and the
default-on fast paths preserve text and draft acceptance.  The submission's Windows 11 / 2x R9700 arms are theirs;
Linux gfx1201 / ROCm 10.2 validation was completed here.  Local text/acceptance parity and gates are recorded in
`benchmarks/2026-12-24-pr623-mtp-graph-retention.md` and `INVARIANTS.md` r622.

**Integration adaptations.**  (1) M4-D log line renamed to `M4-D draft ping-pong buffer size` (the previous
`... h_nextn buffer size` substring made `gate-mtp-dev-rows.sh` see the draft ping-pong buffer as the target's
`h_nextn` buffer on its host arm).  (2) Single-device fast-greedy path now explicitly declines views,
non-contiguous and multi-row logits to match the documented fallback.  (3) `temp` eligibility is `temp <= 0.0f`
(NaN excluded).  (4) Added offline `tests/test-mtp-helpers.cpp` and CMake registration.  Folded by line ownership
into blocks `0001` (`graph-cache-lru.h`, `graph.cuh`), `0013` (MTP helpers/kernel/graph/context hunks + test) and
`0016` (`ggml-cuda.cu` retention hunks and greedy include/proc-address exposure); no block added/renumbered/retired.
Block commit messages record r622/PR #623; credit row in `CONTRIBUTORS.md` (`register`); `DIAGNOSTIC.md` §3/§7.4 and
`ENVIRONMENT.md` §3/§7.4 documented.  Submission files preserved verbatim here.

**Validation (tree `6cd9b357f7e30415dd4e595b8da8dc8bc50caa4a`, derived tip `527d029b7`, release
`v20-6a72ead81-r622`).**  `validate-set.sh` PASS (strict 21/21, tree match, closure 6 within ratchet 32, block syntax
63, rung 0 unexplained / 0 moved / 6 new envs, hub churn 1 code header, credit 0 debt, check 14 OK); whole-set `all`
build rc 0; `test-mtp-helpers` PASS; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh`
PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-meta-slot.sh` PASS;
`gate-mtp-dev-rows.sh` PASS (`ef279d67a708`, acceptance 84/126 both, buffer yes/no); `gate-graph-replay-width.sh`
PASS; `gate-spec-purity.sh --no-probe --no-four-axis` PASS; `gate-moe-residency-repro.sh --quick` PASS (claim 4/4
`86b796d314e3`, rows-host 4/4, evictions 9158, acceptance 0.68836); MTP four-axis Protocol A on Qwen3.6-35B-A3B
UD-Q4_K_M 1 GPU `none == draft-mtp` all axes (R `9fb18591ceb1`, P `3a40aac83d3b`, C `f8763d74aa88`, K
`b99f18798b64`); `llama-batched-bench -npl 1,4,8` rc 0 (TG 32.53 / 136.75 / 236.15 t/s); coherence 4B n24 `111 chars
sha=7e6229b260f6` (1 GPU and 3-GPU tensor); cross-arch carrier builds rc 0 on gfx1100 (`fingon`, 9B `116 chars
sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`) with `test-mtp-helpers` PASS on both; GPU
journal clean; `gate-optional-build.sh` SKIP.  Full measurement record: `benchmarks/2026-12-24-pr623-mtp-graph-retention.md`.

Submission files: `README.md`, `0001-ggml-cuda-keep-captured-decode-graphs-across-compute.patch`,
`0002-mtp-M4-D-device-resident-2-slot-ping-pong-h_nextn-ch.patch`,
`0003-mtp-MTP-CHAIN-phase-1-exact-greedy-device-argmax-WDD.patch`.

Record: `WORKLOG.md` 261224.003; `patches/README.md` 261224.002; `INVARIANTS.md` r622; `CONTRIBUTORS.md`;
`DIAGNOSTIC.md` §3/§7.4; `ENVIRONMENT.md` §3/§7.4; `benchmarks/2026-12-24-pr623-mtp-graph-retention.md`; blocks
`0001` / `0013` / `0016`; release `v20-6a72ead81-r622`.
