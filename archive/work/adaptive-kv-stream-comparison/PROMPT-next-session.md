# PROMPT — paste this to start the implementation session

---

You are continuing the **overlapped KV streaming** campaign in `~/llama-cpp-rdna-boosts` (a llama.cpp RDNA/ROCm
delivery repo).  Session 1 designed the mechanism and measured the substrate; **this session implements it.**

**Read first, in this order, and do not re-derive what they settle:**

1. `archive/work/adaptive-kv-stream-comparison/HANDOVER.md` — the brief: state, build order, the six things most likely to
   go wrong, and the exact code hooks (with file:line).
2. `archive/work/adaptive-kv-stream-comparison/DESIGN-overlapped-kv.md` — §0 the decisions, §1 the measurements that force
   them, §2 the mechanism (incl. §2.3 graph capture), §4 the phase plan, **§6 the correctness contract, §7 the
   per-phase correctness/coherence ladder**.
3. `archive/work/adaptive-kv-stream-comparison/README.md` §4 — the original study (context only; its §4/S2 is the brief).

**Work tree (already prepared, nothing to set up):**

* delivery repo `~/llama-cpp-rdna-boosts`, branch **`wip/adaptive-kv-stage`** (one commit ahead of `main`).
* fork tree `~/llama.cpp`, branch **`wip/adaptive-kv-stage`** at `7a1ca31e1` (= `release.json` tip, clean tree).
  Build with `~/bin/build-llama-rocm` → `build-rocm`.
* **Do not touch `main`, do not touch `rdna-boosts`, do not push anything, do not edit `TODO.md`** (the campaign
  takes no handle; it is tracked in `wip/CAMPAIGNS.md`).

**The goal.**  The windowed KV's spilled cells are read in place over PCIe by the attention kernel, fully exposed
(28.2 → 15.3 t/s, −45.7 %, at 63 k on the 27B).  Prefetch them into a **2-slot device staging ring on the existing
`copy_stream()`, one KV layer ahead, event-fenced**, and make the attention read **two contiguous spans** (staged
prefix + region).  The bytes are identical, so the claim is **exactness (KLD 0.000000), not "bit-identical text"**.

**Build it in the five phases of `DESIGN` §4, and gate every one.**  S0 plumbing with `n_stage` always 0 · S1 the
`thp` pinned mirror · S2 the ring + prefetch (**the win — stop and report after this**) · S3 prefill · S4 only if I
ask for it.  **Each phase must clear its row of `DESIGN` §7.2 before the next one starts**, and S2 must additionally
reach every hazard in §7.3 (park/defrag, state save/restore, context shift, the pool's exclusion, a slide, a refused
fill, `-sm tensor` declined).  The three invariants every phase re-checks are §7.1: the default path untouched, the
windowed path *exactly* equal, and the mechanism demonstrably ran — **two arms that both silently declined read
identical text, so the census is not optional.**

**Five rules that are measured, not stylistic — obey them even when a shortcut looks simpler:**

1. `n_stage` comes from the region's `lead_bytes / nb1`, never from a cell count (the boundary is quantised down to
   a map unit and only grows).
2. Never remap the spill's VA — a retarget synchronises the device and is not content-preserving (`DESIGN` §1.5).
3. Never source the fill from the region's host-location VMM mapping — it copies at 30 GB/s while compute runs
   (`DESIGN` §1.2).  The source is the `thp` mirror.
4. **Test graph capture first in S2**: this build has `GGML_CUDA_GRAPHS=ON` and the capture wraps the whole graph
   compute, so either the fill sequence is legal inside it (then a slide must call `ggml_cuda_graph_mem_freed`) or
   the windowed KV declines capture with a WARN.  A capture holding a stale `n_stage` is the one defect with no
   symptom (`DESIGN` §2.3, §6.1 item 4).
5. `-n > 200` text is a coin flip on this box: use the KLD arm first, `scripts/textbasin.sh` for any long text
   claim, and `-n 20` as the exact anchor.

**Environment habits:** `llama-cli` needs `--single-turn` and `--no-display-prompt`; everything blocking goes in
`timeout`; **no `-lv` on a rate/text arm, `-lv 4` on a census arm, never `-lv 3`**; pin `HIP_VISIBLE_DEVICES`; one
arm at a time, never parallel; `ROCBLAS_USE_HIPBLASLT=0` for any fresh-process A/B.

**Report to me before you commit anything delivery-affecting**, and in particular: report S2's numbers and the
census before proposing that this becomes a block `0014` amendment.  That decision is mine, not a gate outcome.
Commit freely on the two `wip/adaptive-kv-stage` branches as you go, keeping `patches/`, `release.json` and
`TODO.md` untouched.

Start by reading the three documents, then confirm the plan back to me in a few lines plus anything you think the
design got wrong, then begin S0.
