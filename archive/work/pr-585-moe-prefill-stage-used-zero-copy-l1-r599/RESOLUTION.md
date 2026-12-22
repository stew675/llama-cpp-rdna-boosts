# RESOLUTION — PR #585, whole-table used-expert prefill staging and zero-copy L1 hot experts, promoted r599

**Status: PROMOTED (2026-12-22, r599) into existing blocks `0006` + `0012`.**  Contributor PR #585
(`@zhq445078388`, `yikuaier <445078388@qq.com>`) carries two patches:

1. **`MOE_PREFILL_STAGE_USED` (default `1`, `=0` restores the legacy fragmented `copy_experts` loop).**
   When the scheduler's pipelined `stage_buffer` declines (tight VRAM / WDDM floor), `moe_cache_stage_used_table`
   stages only the used experts of a whole table in one pass on the compute stream, reusing `stage_span_fill`
   (and therefore PR #580's parallel span reads when stacked).  It removes repeated residency scans, range
   fragmentation and per-expert bounce traffic, and reports `prefill_stage_used:` at `-lv 4`.
2. **`MOE_PREFILL_ZERO_COPY_L1` (default `1`, `=0` disables).**  For an eligible staged prefill table whose L1
   arena holds hot experts, staged copies skip the VRAM-to-VRAM D2D copies of those L1-resident experts and
   register `(device, dst)` with the immutable arena and per-expert slot map (`prs_dev`).  MMQ and MMB routed
   prefill consumers resolve `(arena, prs_dev, prs_slots, expert_stride)` through `moe_cache_get_prefill_l1()`;
   unsupported consumers and D2D drains call `moe_cache_materialize_prefill_l1()` first, so no fallback path can
   read uninitialized bytes.  `moe_cache_has_prefill_l1_staged()` is a lock-free fast path; the `-lv 4` census is
   `prefill_zero_copy_l1=on: arena_copies_skipped=... zc_hits=... materialized=...`.

**Placement.**  No block created, renumbered or retired.  Block `0006` carries `moe-expert-cache.h`'s
`moe_cache_l1_src` + three declarations and the routed-consumer headers/TUs (`mmb.cuh`, `mmq-config.cuh`,
`mmq-moe-kq*`); block `0012` carries `moe-expert-cache.cu`, `ggml-cuda-moe-cache-hooks.cu`, `mm.cu`, `mmb.cu`,
`mmq.cu`, `mmq.cuh` and `ggml-cuda-try-fuse.cu`.  The header's `keep_prefill_l1` parameter on
`moe_cache_fusion_serve` lands with block `0012`.  Closure is 4 within ratchet 32 (three pre-existing rows plus
the local-variable `arena_v` name collision between the new block-0006 and block-0012 hunks; not a real
block-order dependency).

**Review fix.**  The hybrid zero-copy L1 staging branch now calls `ensure_ordered()` before its head-zero/record
path, matching the other staging branches and preventing an ordering race on `copy_stream`.

**Validation (Linux gfx1201 / ROCm 10.2, tree `26c88d9fccdab307fad642c1ef60daaa14900bac`, derived tip
`69cb5b593`).**  Whole-set build rc 0; `gate-prefill-logits.sh` canonical 0.000000 / 100.000 %, host-expert point
(exact-fallback A/B with both switches off) 0.000000 / 100.000 %; `gate-host-pool.sh` 61/61;
`gate-moe-residency-repro.sh` PASS (8/8 `86b796d314e3`); `gate-fusion-alias-copy.sh` PASS;
`gate-moe-promise.sh` seq PASS; `gate-mwr-exact.sh` PASS; `test-backend-ops -o MUL_MAT_ID` 1793/1793 and
`-o MUL_MAT` 3268/3268; coherence identical across default / switches-off / r598; MTP four-axis Protocol A and
`llama-batched-bench -npl 1,4,8` rc 0; cross-arch gfx1100 (`fingon`) and gfx1151 (`halo`) builds rc 0 with
coherence unchanged.  The 2-GPU layer host-expert shape text is identical (`prose` 504 chars `a2cdef23588f`;
long prompt 143 chars `82df396a1b72`) and the long-prefill `-lv 4` census shows
`prefill_zero_copy_l1=on: arena_copies_skipped=2001, zc_hits=2001, materialized=0`.  The contributor's Windows
11 / ROCm 10.0 arms remain theirs.

**Credit.**  `@zhq445078388` (`yikuaier <445078388@qq.com>`), PR #585, `register` row in `CONTRIBUTORS.md`;
record `WORKLOG.md` 261222.033, `INVARIANTS.md` r599, `patches/README.md` 261222.033.
