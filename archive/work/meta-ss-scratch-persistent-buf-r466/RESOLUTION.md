# RESOLUTION — promoted into block `0012` at r470 (`v19-8e821c729-r470`)

**Outcome: PROMOTED, with one addition by this repo.**  The submission (`README.md` and
`0001-meta-ss-scratch-persistent-buffer-and-pruning.patch` here) was merged as its own commit (`2e96c0f2`, author
`yikuaier <445078388@qq.com>`, PR #466), then folded into the delivery as an amendment to **block `0012`** — not the
block `0000` the submission names, because `0012` is where this code's current shape lives (the walk's comment, the
`ss_pin` guard and the `release()` line the change deletes are all its).

## What shipped

The three hunks as submitted:

1. the walk's containers come from a per-thread 1 MiB buffer that is never released, lent to a stack-constructed
   `monotonic_buffer_resource` per walk (the submitted `monotonic_buffer_resource(size_t)` + `release()` design owned
   no buffer and re-took one on every walk);
2. a hit resolved under the call's own key no longer walks;
3. `ss_cached()` asks each tensor's OWN buffer context and prunes a source outside every meta buffer, and a source set
   that is already cached skips the walk entirely.

Plus one addition of ours (`ss_walk_running`): a lookup that still misses **pre-warms its own ancestors** instead of
recursing into them.  Hunk 3 is a cache-state assertion about *another* buffer context that the walk cannot
re-verify, so a false positive costs a level of recursion: the peak `calculate_split_state` depth is **2 frames**
where it was 1 (9 632 B per frame; the 8 MiB stack overflowed at ~1200 frames in r296).  The addition makes that a
bound by construction rather than an observation, and its measured cost is nil.  `MANIFESTS.md` gate row 09 carries
the amended ceiling and `INVARIANTS.md` r470 the reasoning.

## What was measured here (gfx1201, ROCm 10.2)

Reproduced on Linux, where the change is a win too (the submission's headline number is Windows-only):

* cross-buffer false negatives were **95.6-98.0 %** of the walk's cache misses (4B / 27B `-sm tensor`);
* one process of a 27B 2-device `-sm tensor` run: walk node visits **11.8 M -> 35 854**, walks 18 047 -> 1 376,
  split-state CPU **180 -> 45 ms** (temporary `[SSPROBE]` instrumentation, not shipped);
* prefill with clean per-arm builds, `ROCBLAS_USE_HIPBLASLT=0`, 5/3 repeats, disjoint ranges: **194.3 -> 215.0 t/s**
  (27B Q4_K_XL, 2 devices, 56-token prompt), **2383.9 -> 2602.2** (Qwen4-35B-A3B Q8_0, 3 devices, 4.4 k prompt),
  **3562.8 -> 3832.7** (same model, `-b 2048 -ub 2048 -lzm off`);
* greedy text byte-identical on six shapes (dense 2-device, 4B 3-device, MoE 3-device, Flash-Next 2-device with
  seqpar on, Flash-Next `-sm layer`, and the `-ub 2048`/`-lzm off` arm);
* prefill logits **bit-identical** (mean KLD -0.000000, same-top-p 100.000 %) against a base recorded from the
  pre-r470 build at a 3-device `-sm tensor` point;
* `GGML_META_SS_VERIFY=1` clean over 23-length server sweeps on three models, crossing the 8-version LRU repeatedly;
* the recursion depth, ablated: **1** for the base, **2** for the submission, **2** with our addition, and **1** for a
  variant that reverts hunk 3 — which also loses the entire win (walk visits back to 11.6 M, split-state 176 ms,
  throughput == base), which is why "keep the depth at 1" was not taken.

The submission's own Windows ablation (five arms, `VirtualFree`/`VirtualAlloc` per walk at 1 MiB, 2.4x-3.4x) is in the
`README.md` in this directory; it is not reproducible here (no MSVC, no Windows HIP).

Record: `WORKLOG.md` 261210.011; `INVARIANTS.md` r470; `MANIFESTS.md` gate row 09; `patches/README.md` block `0012`;
`DIAGNOSTIC.md` §51; `CONTRIBUTORS.md` (@zhq445078388, co-author).
