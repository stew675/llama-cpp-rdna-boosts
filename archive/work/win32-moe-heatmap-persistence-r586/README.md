# win32-moe-heatmap-persistence-r586 -- PROMOTED (r586, contributor PR #573 patch 0002 only)

**Status: landed.**  The submission in this directory is the record of what was reviewed, not something to apply.
The shipped content is in block `0012` (`patches/`), the engineering facts are `INVARIANTS.md` r586, and the
dated narrative is `WORKLOG.md` 261221.019/.020.

| file | what it is |
|---|---|
| `SUBMISSION.md` | the contributor's campaign README from PR #573, verbatim (it also describes patch 0001, which was NOT integrated and remains for separate resubmission) |
| `0002-win32-moe-heatmap.AS-SUBMITTED.patch` | the PR's patch 0002 verbatim and never applied; it is the review record |
| `README.md` | what shipped, what the review changed, and why |

**What shipped.**  Windows load/save of the persisted MoE expert heat map (`MOE_EXPERT_HEATMAP_WIN32`, default 1)
in `ggml/src/ggml-cuda/moe-expert-cache.cu`, folded into block `0012` where the current heat-map save/load/open
lines live.  The Windows branch uses Win32 atomic replacement (`CreateFileA` -> `WriteFile` ->
`FlushFileBuffers` -> `MoveFileExA` with `MOVEFILE_REPLACE_EXISTING` and `MOVEFILE_WRITE_THROUGH`, plus
`GetFileAttributesA` for the read-only freeze) and `MOE_EXPERT_HEATMAP_DIR` for an explicit sidecar directory.
Unlike POSIX, Windows has no cache-directory fallback when the model directory is unwritable; `ENVIRONMENT.md`
and `DIAGNOSTIC.md` state that explicitly.

**What the review changed.**  The patch's second change, flipping the Windows default of `MOE_EXPERT_SEED` from
`eager` to `lazy`, was NOT taken.  The maintainer's decision is that the heat map's eager seeding cost is part of
opting into the heat map; users who do not want the startup fill can disable `MOE_EXPERT_HEATMAP` or set
`MOE_EXPERT_SEED=lazy`/`auto` themselves.  The `_WIN32` default therefore remains `eager` on every platform, and
the PR's parse_env hunk was omitted.  The helper comment was also corrected so it no longer claims full POSIX
contract parity for the missing Windows cache-directory fallback.  Patch 0001 (L1 marginal-mass layer sizing and
decode/MTP dedup) was rejected for separate resubmission because it changes the default Linux path and carried
unincluded tests plus a shadow-state shortfall issue.

**Boundary.**  The contributor's Windows 11 + R9700 arms are theirs.  Linux validation is in `WORKLOG.md`
261221.019 and the release record.
