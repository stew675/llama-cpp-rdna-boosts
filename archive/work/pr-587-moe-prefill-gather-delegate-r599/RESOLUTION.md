# RESOLUTION — PR #587, delegate eligible prefill pool gather to used-expert staging, promoted r599

**Status: PROMOTED (2026-12-22, r599) into existing block `0012`.**  Contributor PR #587 (`@zhq445078388`,
`yikuaier <445078388@qq.com>`) adds `MOE_PREFILL_GATHER_STAGE_USED` (default `1`, `=0` restores the legacy
gather) in `ggml/src/ggml-cuda/moe-expert-cache.cu`.

When a pageable pool-backed MoE expert table has at least one disk-backed expert (neither L1 arena nor L2 pinned
host pool), the legacy `moe_cache_gather_host` path reads all non-resident experts from storage without inspecting
routing ids.  The new path delegates eligible prefill gather calls to `moe_cache_stage_used_table` through the
scheduler's `moe_cache_prefill_stream` fallback so only actually routed missing experts are read from storage.

**Scope — not a wholesale replacement of device gather.**  The delegation requires an unsplit table
(`split_axis < 0`), a pageable pool-backed master whose `host_bytes == t.expert_bytes`, `n_tok` above the
decode-band maximum, and a disk-backed expert.  Pinned-master gather, `-sm tensor` sliced gather
(`split_axis >= 0`), decode-band ops, and 100% L1+L2 resident tables keep the legacy gather path unchanged.
`0` restores legacy gather everywhere; the exit census counts `delegated_from_gather` alongside
`prefill_stage_used`.

**Review fix.**  The delegation's `has_disk_expert` scan validates each L2 pool slot index against
`gpool->slot_state.size()` before reading `slot_state`, so a malformed slot map cannot read out of bounds.

**Gate correction.**  `scripts/gate-gather-mask.sh` became vacuous under the default delegation (its shape read
`delegated_from_gather=282` and no `device gather:` lines, so the bitmap checks saw empty values).  The gate now
pins `MOE_PREFILL_GATHER_STAGE_USED=0` on its three arms to grade the legacy gather/bitmap path; its text is
identical (`160 chars sha=200edcd422c7`) to the default delegation arm, and the legacy arms read 10/10 with
`used-expert bitmap 16 word(s) in fine-grained memory` and 141/423 gathers served by the bitmap.

**Placement.**  Block `0012` only; no block created, renumbered or retired.

**Validation (Linux gfx1201 / ROCm 10.2, tree `26c88d9fccdab307fad642c1ef60daaa14900bac`, derived tip
`69cb5b593`).**  `gate-host-pool.sh` 61/61, `gate-gather-mask.sh` 10/10 after the gate correction,
`gate-prefill-logits.sh` canonical and host-expert 0.000000 / 100.000 %, `gate-moe-residency-repro.sh` PASS,
text identity on 2-GPU layer and 3-GPU tensor host-expert arms, and the long-prefill `-lv 4` census reads
`prefill_stage_used: calls=2001 (delegated_from_gather=2001)`.  The contributor's Windows 11 / ROCm 10.0 arms
remain theirs.

**Credit.**  `@zhq445078388` (`yikuaier <445078388@qq.com>`), PR #587, `register` row in `CONTRIBUTORS.md`;
record `WORKLOG.md` 261222.033, `INVARIANTS.md` r599, `patches/README.md` 261222.033.
