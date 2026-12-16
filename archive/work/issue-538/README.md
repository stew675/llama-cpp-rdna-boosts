# issue #538 — interleaved server request: placement, recurrent state and `--spec-type none`

**Status: CLOSED (r540, 2026-12-15).**  Folded into existing blocks `0012` + `0014` + `0016` + `0017`;
release `v20-8e821c729-r540` tree `6935cc46f6d60f42d039581075101a354f4891d9`, tip `18cce9c3a`.  The checkpoint
tree was the local branch `wip/issue-538` in `~/llama.cpp` at commit `346b596a2`; the final diff is the r540 set
(`patches/`, `release.json`) and the record is `WORKLOG.md` 261215.026/.027.

## Reproduced (gfx1201, ROCm 10.2, Qwen3.8-27B UD-Q5_K_XL, `-np 2 --kv-unified`, `draft-mtp n3`)

1. **Throughput collapse is the reporter's env overrides.**  With `LLAMA_SERVER_PREFILL_FAIR=0`,
   `LLAMA_SERVER_PREFILL_DUTY=0` and `LLAMA_ARG_INTERACTIVE_BATCH_SIZE=0`, a decode slot sharing a step with a
   prompt drops to ~4.7 t/s (as reported 3.69 t/s).  With the shipped defaults (`FAIR=on`, `DUTY=16`) the same arm
   keeps **56 t/s** (and 56 t/s with `-ib 0` too): the bounding mechanisms are default-on kill-switches and the
   production launcher disables all three.
2. **A later solo request inherits the concurrent request's unified-KV cell layout.**  After slot 1's resident
   prompt is left in the shared cache, the next slot 0 request gets its cells at a history-dependent offset and
   its output/prompt speed differs from a clean session.  This is the documented `--kv-unified` placement effect
   (`GREEDY-PURITY.md` §38), but its clean-session target is restorable without changing upstream allocation.
3. **`--spec-type none` after `--spec-type draft-mtp` was ignored.**  `common/arg.cpp` appended every parse to
   the default `{NONE}` vector and `has_mtp()` scanned the list, so the later `none` could not clear an earlier
   type.
4. **Residual found, not yet fixed: mixed-batch GDN recurrent state.**  Even with `--no-kv-unified`, a prompt
   whose first chunk is co-batched with the other slot's MTP verify rows can take a different GDN chunked/
   sequential split than the same prompt alone, changing its recurrent state and so a later prompt that reuses
   that prefix (reproduced: clean `R=a0917555b05b5` vs overlapped `R=9806428e34ea6`; `GGML_CUDA_GDN_CHUNKED=0`
   makes both read `9806428e34ea6`, identifying the chunked-GDN kernel choice as the mechanism).  An attempted
   `split_equal` isolation + server prompt-budget ubatch alignment did not remove it and was reverted from the
   checkpoint patch; this is the remaining item for the next session before closing #538 as fully fixed.

## Landed in the checkpoint patch

* **`llama_memory_seq_compact()`** (`llama-kv-park.cpp`, `llama-kv-cache.h`, `llama-ext.h`, `llama-memory.cpp`,
  hybrid-idx mirror support, `common_memory::seq_compact`) — moves an unparked sequence's cells into `[0,n)` in
  position order (monotonic block moves, general cycle fallback), preserving every `(position, value)` pair.  On a
  unified cache the server calls it when **exactly one slot is processing** (after idle-slot parking/clearing, and
  on the non-lazy save-and-clear arm), so a solo request returns to the contiguous low layout it would have from
  an empty cache.  Guarded by `LLAMA_SERVER_PARK_IDLE_SLOTS` / `--kv-unified`; declines on shared cells, parked
  sequences, region/pool caches and non-compactable layouts.
* **`--spec-type` reset semantics** (`common/arg.cpp` + `tests/test-arg-parser.cpp`) — `none` replaces the list,
  a later non-none drops the placeholder and combines; both orders and combination covered by the parser test.

## Verified here

`test-arg-parser` PASS; server with `--spec-type draft-mtp --spec-type none` logs
`no implementations specified for speculative decoding`.  On the 27B server overlap repro (27B Q5_K_XL, `-np 2
--kv-unified`, `-c 65536`, `-ub 512 -b 1024`, `draft-mtp n3`, reporter env): the follow-up solo request reads
**`62a34168c9551`** (equal to the clean-session hash) and prefill **993 t/s** against the clean **1008 t/s**,
where before the fix the same arm read a different hash; a clean P/Q/R sequence is unchanged (`a0917555b05b5`).

## Next steps (checkpoint resume)

1. Resolve item 4 above (the GDN mixed-batch state impurity) and re-run the overlap arm until clean == overlapped
   for the 27B + `draft-mtp` shape (and on `--no-kv-unified`).
2. Fold the final patch into the owning layers: compaction core -> block `0012` (`llama-kv-park.cpp` / memory /
   ext / common), server call -> block `0016`, `--spec-type` + parser test -> blocks `0017` / `0014`; run
   `scripts/recut-chain.py` / `scripts/make-patches.sh`, then `scripts/validate-set.sh` and
   `scripts/check-rung-file-sets.py`.
3. Update `patches/README.md`, `INVARIANTS.md` (new r540 entry), `DIAGNOSTIC.md` §22 parking row, `GREEDY-PURITY.md`
   §38/§57 note, `WORKLOG.md`; add a gate arm for post-concurrency compaction (the existing `gate-park-idle-slots.sh`
   workload has no concurrent phase).
4. Run the release gates and cut the next revision (r540) in `AGENTS.md` order; then reply to issue #538 without
   emdashes and close it.
