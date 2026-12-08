# `cpu-expert-zero-copy` — issue #434's two-knob patch, staged for a Windows beta test, **SUPERSEDED at r458**

**Status: ARCHIVED 2026-12-08 (superseded, not refuted as a Windows arm).**  The delivery shipped the TRANSFERABLE half of
the reporter's idea in a different form: `ggml_backend_sched_prefetch_inputs` now runs a post-compute pass, so a CPU
split's input copies are queued behind their producer and covered by one event instead of taking a full source-device
synchronize plus a blocking copy PER INPUT (16 per decoded token at `-ncmoe 8`, **+11.2 % tg2000** on 35B-A3B
Q4_K_M; `WORKLOG.md` 261208.011, `benchmarks/2026-12-08-sched-prefetch.md`).  That subsumes `GGML_SCHED_FASTXFER` bits
1 and 4 and measured 0 to -3 % on bit 2.  `GGML_CUDA_ZC` is NOT shipped (a copy kernel is ~4x worse per copy on Linux),
and it would be re-staged from here only if a post-r458 arm on a Windows box still shows a win with both knobs off at
the same `-ncmoe`.  Kept for that measurement and for the record of what the reporter supplied.

**Original status line (r433 staging):** BETA CANDIDATE, not part of the delivery.  Nothing here is in `patches/`, `release.json` or
`rdna-boosts-all.patch`, and a plain `scripts/apply-all.sh` checkout never contains it.  It exists so the reporter
(`@Radu0120`) and the second Windows box can A/B it as a *diff on the release tree* instead of as a private knob
set, and so the maintainer can decide on a validated result instead of an attached patch.

| | |
|---|---|
| patch | [`cpu-expert-zero-copy.patch`](cpu-expert-zero-copy.patch), **sha256 `fd963a2b80aa94869ccd53c37d2c795aed3f2870c988ef32c6d3a775cbe255f9`** |
| author | `radu0120 <radu0120@users.noreply.github.com>` (the `From:` line is theirs and travels; `Co-authored-by:` for their assistant is in the body) |
| cut against | the r433 release tree (`release.json` `.tree` `f7786681a9`, applied tip `22fef3835`) — the author cut it against r421 (`f06ae95`); it **applied unchanged** to r433, no re-cut was needed |
| applied tree | **`a04f2d71ccb5a99a95b7085c6ef1e9dda7f15908`** (one commit) |
| files | `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu` — +183/−4 |
| verified here | `git apply --check` and `git am` cleanly on the r433 tree; the whole set + this patch **builds** (`~/bin/build-llama-rocm`, ROCm 10.2); at the default (both knobs off) and at `GGML_CUDA_ZC=3 GGML_SCHED_FASTXFER=7` the same greedy text (`Qwen3.5-4B-Q8_0`, `-n 32`, seed 42) |

## What it is

Two opt-in bitmask knobs, **both default 0 = upstream behaviour** (so a default run is byte-for-byte the release):

* **`GGML_CUDA_ZC`** — small copies between device memory and a pinned `ROCm_Host` buffer are done by a **copy
  kernel** that reads/writes the host memory through its **device alias** (`cudaHostGetDevicePointer`) instead of
  the copy engine.  Bit 1 = D2H (`get_tensor`, `get_tensor_async`), bit 2 = H2D (`set_tensor_async`: the async-input
  ring snapshot is kept, and the copy kernel is launched at once on the compute stream).  `GGML_CUDA_ZC_MAX` caps
  the size (default 1 MiB).
* **`GGML_SCHED_FASTXFER`** — three scheduler bits.  Bit 1 skips a 0-byte split input (which used to force a full
  stream sync to copy nothing); bit 2 fences an async host-read input with an **event** instead of
  `ggml_backend_synchronize(split_backend)`, and flushes that fence before host memory is next written and before
  `compute_splits` returns; bit 4 batches a CPU split's D2H inputs (`get_tensor_async` per input, one sync each).

The author's Windows HIP measurement (RX 7900 XTX, Qwen4-35B-A3B UD-IQ4_XS, `--n-cpu-moe`, greedy, identical output
hash in every arm, MTP accepting 675/823 drafts in every MTP arm).  **Read every number placement-indexed, and pin
`-ncmoe` when you repeat it**: their first pass was launched by a harness that re-sized the expert offload at spawn and
overrode `--n-cpu-moe` (the MTP arms ran at 5, the no-MTP ones at 2).  At a real placement, in his own second pass:
**no single knob explains the gain** (`ZC=1` +0.9 % is the only one above his ~0.6 t/s noise, `FASTXFER` bits flat),
**only the pair moves** (`ZC=3 FASTXFER=7`), and **the gain scales with the hosted layers: +4.0 % at `-ncmoe 0`
(144.0 -> 149.7 warm), ~+6.5 % at 2, ~+11 % at 5** — the earlier "+6.5 % without speculation" compared two different
placements and is withdrawn by its author.  His reading is two serial per-token stalls — the copy-engine handoff on
the copy itself, and the full backend drain around it — of which removing either one leaves the other on the critical
path; he has since dropped the MTP/logits-readback argument that used to support it.

**Why a `-ncmoe 0` arm still gains, and what to test first.**  A qwen4 model is never a zero-host-traffic model: its
`per_layer_token_embd` (PLE / Engram) table is read **on demand from a host-resident table** and every decode step
gathers rows from it, so `-ncmoe 0` removes the *expert* traffic and leaves the PLE read in place.  That is the leading
candidate for the +4 % floor, and the cheap discriminator is a placement change rather than a new patch: repeat the
A/B with the table on the device (`-ot per_layer_token_embd.weight=ROCm0`) — if the gain collapses, it is the PLE host
read — or run the same pair at `-ncmoe 0` on a plain MoE with no PLE table as the negative control.

> **Correction (measured 2026-12-05, Linux/ROCm 10.2, gfx1201): `-ot` ALONE DOES NOT MOVE THE TABLE.**  The spelling that moves it is **`-lzm off -ot
> per_layer_token_embd.weight=ROCm0`** — with `-lm mmap` or `-lm none`, `-ot` alone leaves a `TENSOR_READ_LAZY` table
> served from the model mapping (`CPU_Mapped`, "lazy read enabled", the host gather still running and the PLE census
> byte-identical), so that arm is vacuous.  And check the move with `LLAMA_PLE_DEBUG=1 LLAMA_PLE_CENSUS=1` (`ple
> gather:` lines stop, the census drops to 0 calls).  **The rate comparison that once accompanied this note is
> withdrawn**: it was taken through `llama-cli`'s footer, which reads up to 27 % low depending on the loader arm
> (`GREEDY-PURITY.md` §119), so whether the host or the device placement is faster on Linux is **unmeasured** — if you
> want that number, take it with `llama-bench` on your box.  Detail: `wip/host-memory-unification/PROGRESS.md`
> 261205.008, `INVARIANTS.md` 2026-12-05.

## Why it is not in `patches/` (read before testing)

Measured here on gfx1201 / ROCm 10.2.0 (1 x R9700), `WORKLOG.md` 261205.003: the **handoff does not reproduce on
Linux**.  The same round trip is 28.8 us with DMA copies, 32.0 us with a copy kernel through the alias and 27.9 us
with no transfer at all, so the marginal cost of the transfer is **0.98 us with the copy engine and 4.14 us with a
kernel**; two copies enqueued back to back are 5.9 us against 11.7.  Porting the `GGML_CUDA_ZC` arm as a **default**
would therefore be a ~4x regression on the copy it accelerates, on every Linux arm the delivery validates.
The scheduler bits were implemented and measured too: removing the full drain end to end reads **0.0 %**
(`llama-bench` tg128 105.42 +- 0.58 against 105.39 +- 0.43 t/s) because the GPU is the limit on this box and the host
waits somewhere else instead.

So this candidate's win is **platform-specific and must be measured where it was claimed**.  The two boxes that can
measure it are the reporter's (Windows HIP, gfx1100) and the PCIe 3.0 x16 box of #388/#389.  A Linux arm is useful
only as a *neutrality* check: with both knobs off nothing may move, and with them on the text must be identical.

## What the delivery already has

`GGML_CUDA_ZC`'s H2D half ships in another form: the async-input ring snapshots a host source into a pinned slot and
batches up to 64 uploads into **one** copy kernel through the slot's device alias
(`ggml_cuda_ain_batch_kernel`, `GGML_CUDA_ASYNC_INPUT_BATCH`, default on) — the same trick in its batched form.  The
reporter's `-lv 4` log confirms it arms on their box (`device ring: batched graph-input uploads on`), which is why
their bit-2 H2D arm duplicates a path that already runs.  The **D2H** direction is the half the delivery has no shape
policy for at all: `ggml_backend_cuda_get_tensor_async` is a bare `cudaMemcpyAsync` into whatever destination the
caller passed, and the CPU buft's destination is pageable (`malloc`) — measured here 31.9 us against 20.6 us into
pinned, and 5.0 us per copy when 16 are batched into pinned slots behind one sync.  That is
`wip/host-memory-unification/`'s **U7**, which is where the campaign's fix for this class belongs.

## Files

* [`BETA-TESTING.md`](BETA-TESTING.md) — the apply + build + arm checklist handed to the tester.
* [`cpu-expert-zero-copy.patch`](cpu-expert-zero-copy.patch) — the candidate, one commit, the author's own.
* [`logs/`](logs) — the neutrality smoke recorded here: `beta434-off` (both knobs off) and `beta434-on`
  (`GGML_CUDA_ZC=3 GGML_SCHED_FASTXFER=7`), `Qwen3.5-4B-Q8_0`, `-n 32`, seed 42 — **one greedy text**, `145 chars
  sha=6a7178a7035e`, at 80.1 and 78.5 t/s.  A two-arm smoke is not the beta: it says the knobs do not move the
  answer, which is all a Linux box can say.

## Status log (newest first)

* **2026-12-05** — staged from the patch the reporter attached to
  [issue #434](https://github.com/stew675/llama-cpp-rdna-boosts/issues/434#issuecomment-7439157773); applied
  unchanged to the r433 tree, built, smoke-checked at both ends of the knob range.  Their `kv-stage-linux-guard`
  suggestion is **already in the delivery** (the `mlock`/`cudaHostRegister` block in
  `ggml_cuda_kv_stage_seg_grow` is Linux-only since the issue #426 fix), so it needs no candidate of its own.
