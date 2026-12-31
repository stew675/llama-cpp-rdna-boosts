# vram-resident-slots — RESOLUTION (closed 2026-12-31, NOT PLANNED)

**Status: NOT PLANNED and archived.**  The campaign was opened as a scoping note (`TODO` #112, moved out of
`TODO.md` on 2026-10-28, parked; nothing implemented, no patches, no delivery code).  On 2026-12-31 the
maintainer's decision was to close it as **Not Planned**: the risk vs benefit tradeoff is not worth it.

## Why it is not being done

- **No significant speed-up.**  The r157 work already made the device-state copy path usable
  (`LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`: 14.7 / 17.2 ms save / restore on 2 GPUs against 21.9 / 38.9 ms over the
  host path for a 213.6 MiB state), and that path stays shipped and tested.  What remained here was a
  *memory-placement* policy — move a slot snapshot from host RAM to VRAM — not a latency feature, and at GB
  scale both paths are bandwidth-bound.  A device snapshot is valid only for the live context that produced
  it, so it cannot replace the portable host cache or slot file either.
- **The benefit is narrow and already served.**  It only helps when VRAM is plentiful and host RAM is the
  scarce resource.  Prompt states can already be written to disk (`/slots/{id}?action=save` and the server's
  slot files), and the host prompt cache / context checkpoints already provide the in-memory and persistent
  paths.  On the configs this delivery validates (MoE `-ncmoe` + expert-cache arena, Flash-Next, 27B), there is
  no spare VRAM to give a snapshot tier: the slab parks nearly all free VRAM by design, so a snapshot would
  either hit the OOM chain or evict arena residency (the r117 identity cliff and the `tensor`-vs-`layer`
  low-residency gap).
- **The corner-case surface is large.**  The README's §4 blockers all have to be answered before any code:
  no explicit handle, erase path, budget or accounting (`mem_storage` is one entry per `(context, seq)` kept
  until the context dies, invisible to `--fit` and the memory modules); the OOM chain would sacrifice the
  expert arena (`GGML_CUDA_MIN_FREE_MIB` is skipped while the slab is armed, exactly the `-ncmoe` case);
  hybrid/recurrent interleaved slots abort in `llama_memory_recurrent::state_write` (multi-range
  unsupported); unified-cell sharing makes "this slot's state" ambiguous; one `state_stage` per context plus
  the draft context needs coordination; device snapshots are valid only for the live context that produced
  them (a context recreation must invalidate them wholesale, unlike a host blob or slot file); and the
  first-touch stage page fault costs a 497 / 355 ms request-latency spike.
- **Cost to make it safe.**  An explicit public snapshot-handle API, a budgeted server state tier with LRU
  eviction / spill-to-host / OOM-safe refusal, a `--fit` term, a hybrid/recurrent decline or multi-range
  support, stage pre-warm, and a new server-shape identity + pressure gate.  That is a large mechanism for a
  small, configuration-specific memory-accounting win the existing host/disk paths already cover.

## State left in the delivery

None of this campaign is in `patches/`; no block, env var, option or `#define` was added by it.  The r157
device-state copy path (`LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`, `LLAMA_STATE_STAGE_MIB`) remains shipped and
covered by `tests/test-llama-context` (`cp_d`, `cp_d_s`) and the state gates; the server's existing slot
files, host prompt cache and context checkpoints stay the supported persistence/resume options.

## Re-entry

None planned.  Handle `#112` remains permanent and is never reused.  A concrete operator requirement would
have to justify the mechanism against the existing disk/host paths and the expert-arena VRAM budget above.
The r157 copy work itself is recorded in [`../state-device-path/RESOLUTION.md`](../state-device-path/RESOLUTION.md)
and `benchmarks/2026-10-27-state-device-path.md`.

## Records

`WORKLOG.md` 261231.011; `wip/CAMPAIGNS.md` (row removed, archived note added); `README.md` (status updated);
`archive/work/host-expert-parity/README.md` and `archive/work/kv-residency/README.md` pointers updated.
No delivery patch, release, tag or push-of-a-release was made.
