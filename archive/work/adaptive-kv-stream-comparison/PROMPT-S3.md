# PROMPT — paste this to start the S3 session

---

You are continuing the **overlapped KV streaming** campaign in `~/llama-cpp-rdna-boosts` (a llama.cpp RDNA/ROCm
delivery repo).  Sessions 1-2 designed the mechanism and built **S0 + S1 + S2**: the windowed KV's spill is now
read from a 2-slot device ring that the copy engine fills one KV layer ahead from a pinned mirror, and decode on a
windowed KV went **15.3 → 24.7 t/s** at 63 k (exact: KLD 0.000000, text identical).  **This session is S3:
prefill.**

**Read first, in this order, and do not re-derive what they settle:**

1. `archive/work/adaptive-kv-stream-comparison/HANDOVER-S3.md` — the brief: the state you inherit, why the design's S3
   assumption ("nothing new is needed") is wrong, the six measured Flash-Next prefill points that reframe the
   problem, the plan in order, the gates, and the code hooks with file:line.
2. `archive/work/adaptive-kv-stream-comparison/PROGRESS.md` — the record of S0-S2: every arm, the two corrections (the
   `-sm tensor` arm is single-device; `patches/`/`release.json`/`TODO.md` untouched), and the travel kit.
3. `archive/work/adaptive-kv-stream-comparison/DESIGN-overlapped-kv.md` §4 S3, §6 (the correctness contract) and §7 (the
   ladder) — the contract S3 is judged against.

**Work tree (already prepared):**

* delivery repo `~/llama-cpp-rdna-boosts`, branch **`wip/adaptive-kv-stage`** (pushed to `origin`).
* fork tree `~/llama.cpp`, branch **`wip/adaptive-kv-stage`**: three commits (S0, S1, S2 + a memset removal) on
  the r412 tip `7a1ca31e1`.  Build with `~/bin/build-llama-rocm` → `build-rocm` (ROCm 10.2, gfx1201).
* the whole feature also travels as one file:
  `archive/work/adaptive-kv-stream-comparison/overlapped-kv-stage.patch`.
* **Do not touch `main`, do not touch `rdna-boosts`, do not push anything except this delivery repo's
  `wip/adaptive-kv-stage` branch, do not edit `TODO.md`/`patches/`/`release.json`.**  No block `0014` amendment:
  the campaign is tracked in `wip/CAMPAIGNS.md`, and promotion is a later decision.

**The goal of S3, in one sentence.**  Prefill currently converts the whole K/V prefix into the F16 arena by
reading the **region over PCIe, in a kernel, unhidden** — and on the host-expert shape that the KV window exists
to help (Flash-Next `GSQ-IQ3_XXS`, `-ncmoe 48 -lme mirror`) that costs **30-33 % of prefill** — so make prefill
read a **staged prefix** instead, exactly as decode now does.

**Two things to establish before writing code, because they decide the phase** (`HANDOVER-S3.md` §*The plan*):

* The penalty is **not proportional to the spill**: 1.2 k spilled cells cost what 13 k cost, and *zero* spill
  costs nothing even with the window's VMM buffer type taken.  Mechanically that points at the presence of
  host-mapped pages in the KV VA, and/or at link sharing with the expert transport (the maintainer's hypothesis:
  the experts stream H2D on the same x16 link during prefill).  **Separate those two first** (graduated
  `-ncmoe` with a tiny spill; the "window buft, zero spill" control; `LLAMA_KV_REGION_DEBUG=1` for the
  calibrated in-place rate).  A wrong diagnosis here writes the wrong change.
* Then prototype in the **chunked** prefill ring (`GGML_CUDA_FA_STAGE_CHUNK=<rows>`,
  `fattn-common.cuh:3140-3200`): a chunk that lies entirely inside the staged prefix can read the stage with no
  kernel change.  The whole-prefix convert (`:2613-2646`) is the second step, and it is two calls with adjusted
  `ne[1]`, not a new kernel.

**Five rules that are measured, not stylistic — obey them even when a shortcut looks simpler:**

1. **A pure copy cannot replace the F16 convert** (the mirror holds the KV's own type, the arena holds F16), so
   "just memcpy the arena from the mirror" is a dead end for every quantized KV.  The convert must read the stage.
2. **Do not re-enable graph capture for a staged KV** (20.0 t/s captured vs 24.7 direct, measured) and **do not**
   expect `LLAMA_KV_STAGE_AHEAD` or more slots to help (23.6/24.7, measured).  The arm is link-bound.
3. **`n_stage` comes from `lead_bytes / nb1` per operand, min'd** — never a cell count, never a shared byte
   boundary (the spill boundary is per tensor and quantised *down* to a map unit).
4. **Never source a fill from the region's host mapping** (30 GB/s while compute runs); the source is the `thp`
   mirror.  And a mirror growth bumps `ggml_cuda_graph_mem_freed` (a capture bakes the address).
5. **`-n > 200` text is a coin flip**: the KLD arm is the strong one, `scripts/textbasin.sh` for any long text
   claim, `-n 20` as the exact anchor.  **The census is not optional**: two arms that both silently declined read
   identical text — `staged`/`fills` must grow during prefill when the change is working.

**Environment habits:** `llama-cli` needs `--single-turn` and `--no-display-prompt`; everything blocking goes in
`timeout`; **no `-lv` on a rate/text arm, `-lv 4` on a census arm, never `-lv 3`**; pin `HIP_VISIBLE_DEVICES=0`
(this box has ONE R9700 — a `-sm tensor` arm here is a single-device split, see `PROGRESS.md`'s correction);
`ROCBLAS_USE_HIPBLASLT=0` for any fresh-process A/B; one arm at a time, never parallel.

**Gates, and what "done" means.**  S3 clears `DESIGN` §7.2's S3 row: C1 (default arm untouched), C2 (windowed
path exactly equal — `gate-prefill-logits.sh --ab "LLAMA_KV_STAGE=0" --extra "--kv-window 256"` must read
`0.000000`), C3 (the census proves prefill staging really ran), with a **prefill-shaped** prompt.  The S2 hazard
arms still owed on the multi-GPU box (tensor split, park/defrag, state save/restore, the pool arm) stay owed and
listed — this box cannot reach them.

**Report to me before committing anything delivery-affecting**, and report S3's prefill numbers with the census
before proposing anything about promotion.  Commit freely on the two `wip/adaptive-kv-stage` branches as you go,
regenerate `archive/work/adaptive-kv-stream-comparison/overlapped-kv-stage.patch` whenever the fork changes, and keep its
sha256/tree current in `PROGRESS.md`.

Start by reading the three documents, then confirm the plan back to me in a few lines plus anything you think
this handover got wrong, then begin with the mechanism-separation measurements (step 1) — not with code.
