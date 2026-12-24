# RESOLUTION — PR #632 promoted in r626

Accepted and folded into existing block `0014` only by the minimal chain edit (`src/models/qwen4exp.cpp`,
`common/draft-reserve.cpp` comment); no block added, renumbered or retired.  Released as
`v20-6a72ead81-r626` (tree `fda7ab6baf6a329b3fc09a48bc8dd72a846dc201`, derived tip `e5dd868ca`).

**Assessment.**  Sound and accurate in mechanism and direction.  On Qwen4-35B-A3B UD-IQ4_XS with the
default sparse MTP draft, a granted `--spec-draft-kv-window` now routes `create_memory`'s MTP context to
the plain KV cache with dense draft attention (no draft indexer cache), a declined window keeps the sparse
hybrid-idx cache at full `-c` cells and logs the same WARN, and `graph_mtp` follows the built memory type
via `dynamic_cast`.  `--spec-draft-kv-window 0` unchanged.

**Adaptations.**
1. Folded the whole change into block `0014` only (the rung that owns `graph_mtp`'s sparse branch and the
   draft-window plumbing); no new env var, option, define or TODO.
2. Added `scripts/gate-qwen4exp-mtp-window.sh` (gate **77**) — default silent, grant reroute+geometry
   INFO/no draft indexer/reserve cells/text equal default, sparse-off+window exact acceptance match,
   declined explicit-N and declined-auto WARN arms.
3. Corrected the submission's "one INFO line" wording (the reroute INFO plus `create_memory_attn`'s
   geometry INFO are two lines) and `ENVIRONMENT.md` §17.2's old "only an embedded MTP head" claim: a
   separate `-md` qwen4exp MTP head also takes a granted window (verified logging the reroute + 1536-cell
   cache while the draft reserve still over-charges its full `-c` cache).
4. Corrected `common/draft-reserve.cpp`'s matching comment (comment only; reserve behaviour unchanged).

**Measured here (Linux gfx1201, R9700, ROCm 10.2).**  Gate 77 PASS: default/grant/off_win/decl/auto all
read one text `f798027a6384`; grant == sparse-off+window acceptance `0.38571 (27/70)`, default == declined
`0.56897 (33/58)`, draft KV 1536 vs 8192 cells.  `-c 131072` arm: draft KV 153.00 MiB (136.00 + 17.00)
-> 1.59 MiB, device free VRAM +214 MiB, all text `d6e28ed56682`, default/declined acceptance `0.77000
(154/200)` vs grant/off_win `0.54959 (133/242)`.  Full gate ladder PASS; gfx1100 (`fingon`) and gfx1151
(`halo`) carrier builds rc 0 + coherence unchanged; 0 GPU faults.  Full record:
`benchmarks/2026-12-24-pr632-qwen4exp-mtp-window.md`, `WORKLOG.md` 261224.011,
`patches/README.md` 261224.011, `INVARIANTS.md` r626.
