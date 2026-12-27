# RESOLUTION — `fa-rdna3-head256-noncausal` (fixed and released in r588)

**Status: FIXED and released in r588 (2026-12-21, on the r587 base).**

The campaign was opened while assessing contributor PRs #576/#589.  FLASH_ATTN_EXT head-256 WMMA on
RDNA3/RDNA3_5 was non-causal on partially masked key pairs; the fix is block `0000`'s
RDNA3/RDNA3_5-only scalar VKQ path for an iteration whose mask leaves a key pair half-visible for
some query column of the warp tile, plus the permanent `tests/test-fa-causal.cpp` regression test.
Full-live and fully-dead iterations keep WMMA; dead-row V-zeroing is retained.

Validated on gfx1100 (`fingon`), gfx1151 (`halo`) and local gfx1201.  The gfx1151 default
reference-band issue found alongside it is tracked separately as `TODO.md` #491.

Records: `WORKLOG.md` 261221.034/.035/.036, `INVARIANTS.md` r588, `patches/README.md` 261221.035,
`benchmarks/` (r588 validation records).  The directory was moved here whole (README + `repro/`)
from `wip/fa-rdna3-head256-noncausal/` on 2026-12-27 by the `wip/` audit, with no stub left behind.
Closure record: `WORKLOG.md` 261227.015.
