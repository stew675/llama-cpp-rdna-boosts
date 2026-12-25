# RESOLUTION — PR #634 integrated in r631

Accepted and folded into existing block `0014` only; no block added, renumbered or retired.
Released as `v20-9c6a37dab-r631` (tree `42078957f5d2e2ed31a034f92b5c5f887795e000`, derived tip `a83ac4f17`).

**Assessment.**  The reproduction and diagnosis were sound.  With `--kv-window`, `state_read_data`
decided each write's backing from the current spill boundary, which only a batch `apply()` advanced, so a
slot restore wrote the whole restored extent into new VRAM after the slab/pools had taken the free bytes;
at the VRAM limit the mapping was refused and the range guard refused the writes.  `init_tensor` also
committed only W cells while the padded graph extent and map-unit rounding make the steady footprint
`W + pad + one unit`; a slide at the limit needs the quarantine hold and new physical to coexist; and the
overlapped stage mirror needed invalidation on restore (already covered by r630's region-write hooks).
Reproduced pre-fix on gfx1201 / ROCm 10.2 with a 24 392-token slot restore under 64 MiB free VRAM:
14 refused writes and 5.2 s restore; fixed: 0 refused writes, 0.18 s, restored prefix hash equal to a
no-window fresh prefill (`605ada875848`).

**Adaptations.**
1. Folded into block `0014` only: `state_read_data` slide (current `grow_regions` signature), padded
   steady commit using the real `LLAMA_KV_N_PAD_MIN`/`LLAMA_KV_N_PAD_PREFILL` (default 8192 on a
   multi-device split) clamped to the tensor extent, reserve refcount/cleanup on last region, debug
   host-slide log, mirror fill start at `min(lead_prev, seg.valid)`.  `<atomic>/<mutex>` moved to 0014;
   0016 keeps `<set>/<utility>`.
2. Dropped the submission's `kv_region_stage_note_write` helper as redundant with r630's unconditional
   region-write invalidation (restore writes go through `set_tensor`/`cpy_tensor`); the batch note-write
   contract remains for `set_rows` graph batches.
3. Added the window-restore arms to `scripts/gate-kv-residency.sh` (ctypes HIP VRAM holder, 4B Q8_0
   `-c 32768 --kv-window 8192` q8_0, saved ~24k-token slot, 64 MiB free, 0 refused writes, cache hit,
   byte-identical restored continuation).  Pre-fix r630 fails the refusal assertion; fixed passes.
4. The submission's gfx1100 logs and arms remain theirs; local validation on gfx1201 plus cross-arch
   carry builds/checks are recorded in `WORKLOG.md` 261225.003 and
   `benchmarks/2026-12-25-pr634-kv-window-restore.md`.
