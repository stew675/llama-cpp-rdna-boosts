# Overlapped KV streaming — implementation progress (session 2)

The phase log for `DESIGN-overlapped-kv.md` (the plan) and `HANDOVER.md` (the brief).  One section per phase,
newest last; each one carries the gate it had to clear (`DESIGN` §7.2) and the numbers that cleared it.  Nothing
here is in `patches/`, nothing is applied, no block is proposed: the endpoint (an amendment to block `0014`) is the
maintainer's decision.

Work tree: fork `~/llama.cpp` on `wip/adaptive-kv-stage`; delivery `wip/adaptive-kv-stage`.  `main` and
`rdna-boosts` are untouched.

---

## Design corrections this session found

Found while implementing; none changes a §0 decision (D1-D5 all stand), three change S2's shape.  Recorded here
because the maintainer will want them beside the amendment.

1. **`n_stage` is one number but K and V have independent leads.**  `lead_bytes/nb1` is per tensor, so the kernel
   takes `min(n_K, n_V)` (both operands are staged to the same prefix length, or neither).  Consistent with the
   prefix property; the design's `fattn_kv_stage_t` implied a single count without saying it.
2. **The stage must be laid out with the tensor's own `nb1`/`nb2`/`nb3` strides.**  The kernel's base is
   `K + s13*sequence + s12*z_KV`; a compact per-segment run would break that equality.  §2.1's "one contiguous run
   per operand" holds for `ne2 = ne3 = 1`, which is the only case S2 accepts (see 3).
3. **Staging is declined when the K/V view has more than one sequence stream (`ne13 > 1`).**  That is also what
   §9.3 (the server arm) defers; it keeps the per-sequence lead out of the ring's size.
4. **A captured graph bakes the memcpy SOURCE too**, so a mirror that is re-allocated (grown) must bump
   `ggml_cuda_graph_mem_freed()` exactly as a slide does for `n_stage`.  §2.3 item 2 covers only the kernel args.
5. **S3 ("nothing new is needed") is probably wrong.**  At prefill `native_width` is false, so the launcher stages
   the prefix into the F16 arena through `ggml_get_to_fp16_nc_cuda` — a different code path that would still read
   the region's host mapping.  Prefill needs either that convert kernel two-span (its own change) or native reads
   for a windowed run.  To be proven in S3, not assumed.
6. **The fill must be issued once per (layer, step).**  `GGML_CUDA_FA_STAGE_CHUNK` launches the same op once per KV
   chunk, and a layer can be launched more than once in a pass; the "always prefetch `j+1`" rule would re-copy the
   whole per-layer lead per extra launch.  Needs a per-slot generation guard.
7. **The graph node budget.**  §2.2 adds three nodes per KV layer (~48 per 16-layer step) to a captured graph;
   `scripts/gate-node-budget.sh` owns that class.
8. **The §2.2 sequence is NOT capturable as written — and the fix is one edge at the end of the capture.**  See
   below; this was the schedule risk, and it is now measured, not guessed.

---

## S0 — plumbing with `n_stage` always 0  ✅ (fork `d89618051`)

**What landed.**  `fattn_kv_stage_t` (per-launch stage answer), `fattn_kv_native_t` gains `K_stage`/`V_stage`/
`n_stage`, `fattn_kv_row()` is the one row-fetch indirection (all five native sites of §1.4 plus the RDNA4 band's
fetch-ahead), `fattn_kernel_t` carries the stage so the tile/vec/gqa6-fold kernels take and ignore it, and
`ggml_cuda_kv_stage_resolve()` is the registry seam that **always declines** in S0.

**Gate (§7.2 S0)** — all arms at `-c 131072`, `prompts/prose-rdna-boosts.txt` × 12 (63 015 tokens), `-n 20 --temp 0
--seed 42`, `HIP_VISIBLE_DEVICES=0`:

| arm | pre-S0 (build 7a1ca31e1) | S0 | text |
|---|---:|---:|---|
| `--kv-window 0` | 1075.5 / 28.1 t/s | 1078.5 / 28.0 | `sha=57c0cbc07a5b` both |
| `--kv-window 8192` | 1043.3 / 15.3 | 1045.9 / 15.2 | `sha=57c0cbc07a5b` both |
| windowed + `GGML_CUDA_FA_WMMA_256=0` | 578.3 / 13.4 | 578.3 / 13.4 | `sha=57c0cbc07a5b` both |

* **prefill logits, default arm, versus a base recorded from the PRE-S0 build** (`--record` on a stashed tree,
  base PPL 5.9325, `Qwen3.8-27B-Q8_0`, wikitext 512×40, f16 KV): **mean KLD 0.000000, same-top-p 100.0 %**.  That
  is the strong form of C1: the default path's logits are bit-identical, not merely close.  The base is now
  `~/.cache/rdna-boosts/gates/prefill-logit-gfx1201-Qwen3.8-27B-Q8_0.kld` on ROCm 10.2, and S1/S2 reuse it.
* `GGML_HIP_NO_VMM=ON` builds and links (gate 40); `scripts/check-shlib-symbols.sh` green on **both**
  configurations (24 and 16 libraries).

---

## The S2 blocking question, answered before S1: is the fill capturable?

`probes/captureprobe.cpp` (`hipcc --offload-arch=gfx1201 -O3 -o captureprobe captureprobe.cpp`; each variant in its
own process, because a failed `hipStreamEndCapture` leaves the stream poisoned).  It reproduces §2.2 exactly: a
2-slot ring, a `burn` kernel that reads the slot (so a wrong order is a wrong byte), an H2D from an
`mmap`+THP+`hipHostRegister` mirror on a second stream, and 20 graph replays checked byte-for-byte.

| variant | capture |
|---|---|
| **A** §2.2 as written | **FAIL** — `hipStreamEndCapture`: *capturing stream has unjoined work* |
| **B** A + a fork event on the capturing stream | **FAIL** — same |
| **C** copy waits on `consumed[this slot]` (always in-capture) | **FAIL** — same |
| **D** B + a JOIN event that closes the fork before `EndCapture` | PASS (capture, 20 replays, DATA-OK) |
| **E** D with the C fence | PASS |
| **F** C + the end JOIN only | PASS |
| **G** **A (the design verbatim) + the end JOIN** | **PASS** |

Read this as two facts:

1. **ROCm requires the forked stream to be RE-JOINED inside the capture.**  §2.2's last edge is the wrap fill (for
   layer 0), whose reader is the *next* step — i.e. outside the capture — so the fork is left open and the capture
   is refused.  It is not a per-op problem: every individual op is accepted; only `EndCapture` refuses.
2. **One extra edge fixes it and nothing else changes.**  With `K = the design's own protocol`, plus *record an
   event on the copy stream; have the capturing stream wait on it, before `EndCapture`*, the sequence captures,
   instantiates, replays and delivers the right bytes (variant **G**).

So S2 does **not** decline capture.  The change is two host calls, at capture time only, in
`ggml_cuda_graph_evaluate_and_capture`'s capture branch (which already knows `cuda_ctx->capturing`): if a fill was
issued during this capture, close the fork.  Replay pays nothing.

Consequences recorded for S2:
* The wrap fill is inside the graph, so the step boundary waits for one fill (~2.1 ms at 63 k, 1 of 16) — bounded,
  and the census must report it rather than hide it.
* The captured graph holds the mirror's address ⇒ a mirror growth bumps `ggml_cuda_graph_mem_freed` (finding 4).
* **The fallback cost is ~0 anyway**, measured for the record: the windowed arm at `-n 64` reads **15.3 t/s** with
  graphs and **15.2 t/s** with `GGML_CUDA_DISABLE_GRAPHS=1`.  So declining capture was never the expensive option
  the design feared; it is simply not needed.


---

## S2 — the device stage ring and the prefetch (THE WIN)  ✅ fork `937adfad5`

**What landed.**  One ring per windowed region (= per device): `LLAMA_KV_STAGE_SLOTS` slots (2 default), each
holding ONE KV layer's staged prefix as `[K rows | V rows]` at the operands' own strides, so the kernel's row
arithmetic is unchanged inside the stage.  The §2.2 protocol verbatim, plus two host-side tags that discharge the
hazards with no kernel bookkeeping:

| tag | what it does |
|---|---|
| `ready_layer[slot]` | which layer's bytes the slot holds; a mismatched consumer reads the region, i.e. today's path.  Covers the first step, an unknown wrap, a second graph, a re-launch, a re-allocated slot. |
| `ready_gen[slot]` | the MIRROR's content generation, bumped by any write into the spill.  A fill taken before a park/defrag/state write is never served afterwards. |

The declare hook (`build_attn` → `ggml_backend_cuda_kv_stage_declare`, resolved by proc address) maps a layer's
K/V VIEW pointers to region tensors **by range**, and takes the layer ordinal from the graph-build order; its gate
is `llama_memory_context_i::kv_stage_active()`, false on every default run and forwarded by the hybrid memory
context (the delivery's main shapes are hybrid — without that forward the hook was unreachable, which is how the
first three S2 runs measured `declare 0`).

`n_stage` is `min(lead_bytes/nb1)` over the two operands, from the operator's own watermarks, never a cell count.

**Graph capture: measured first, then declined.**  `probes/captureprobe.cpp` (§ above) says §2.2 as written is
*not* capturable on ROCm and that the design's protocol **plus one join edge** is.  But a captured graph is
*slower* for a staged KV: **20.0 t/s captured vs 24.7 direct**, while the graph was worth 15.3 → 15.2 on the arm
it replaces — so a staged KV now declines capture, and the fork/join machinery stays only for a capture that
starts before the stage is live.

### The numbers (one GPU, greedy, one arm at a time, `-n 64` at 63 k and `-n 32` at 136 k)

| arm | prefill t/s | decode t/s | vs windowed | vs resident |
|---|---:|---:|---:|---:|
| 63 k, `--kv-window 0` (resident) | 1067.2 | 28.0 | — | — |
| 63 k, `--kv-window 8192`, `LLAMA_KV_STAGE=0` | 1044.0 | 15.3 | — | 55 % |
| 63 k, `--kv-window 8192`, **staged (default)** | **1046.1** | **24.7** | **+61 %** | **88 %** |
| 136 k, resident | 810.9 | 24.8 | — | — |
| 136 k, `LLAMA_KV_STAGE=0` | 781.0 | 9.0 | — | 36 % |
| 136 k, **staged** | 774.7 | **12.5** | **+39 %** | 50 % |
| 63 k, `-sm tensor`, `LLAMA_KV_STAGE=0` | — | 15.2 | — | — |
| 63 k, `-sm tensor`, **staged** | — | **16.5** | +8.6 % | — |

**CORRECTION (folded in before this left the branch):** that `-sm tensor` arm was first written up as
"3-device".  It is **one device**: this box enumerates exactly ONE HIP device (`--list-devices` reports a single
`ROCm0`; there is no second R9700 to put in `HIP_VISIBLE_DEVICES`), so `-sm tensor` degenerated to a
single-device split — no Meta buffer, no per-child fan-out.  The two numbers are therefore a single-device arm
with a different `-sm` spelling, and they are **not** evidence about the tensor split: DESIGN §6.2's decline for
a Meta KV and §9.4's per-child ring cost stay **untested here** and owed.

Read this against the design's targets (§7.4 item 4): **136 k lands exactly on §1.3's 12-14 t/s prediction**; 63 k
lands at 24.7 against the design's "≥ 26, estimate ~30" — i.e. **5 % short of the target, 88 % of resident**.  The
reason is measured, not inferred: the fill runs at **55.3-55.5 GB/s** (112.00 MiB in 2.12 ms, the §1.2 transport
rate) against a ~2.2 ms gap between two FA layers at 63 k, so one step needs 32 ms of copy against 35.7 ms of
compute — the link, not the pipeline, is the limiter, and `LLAMA_KV_STAGE_AHEAD=2/3` with 3-4 slots measured
23.6/24.7, i.e. no better.  Closing the last 5 % would need the ring to hold every layer's prefix
(`n_slots == n_layers`), which costs exactly the VRAM the window saves.

### Gates

* **C1, the default path untouched**: `--kv-window 0` text `sha=57c0cbc07a5b` (identical to pre-S0) and
  0.000000 KLD against the base recorded from the pre-S0 build.
* **C2, the windowed path EXACTLY equal**: text `sha=57c0cbc07a5b` on the staged arm and on
  `LLAMA_KV_STAGE=0`; and `gate-prefill-logits.sh --ab "LLAMA_KV_STAGE=0" --extra "--kv-window 256" --ctx 512`
  → **mean KLD 0.000000, same-top-p 100.000 %** (a windowed point, so the stage really ran under it).
* **C3, the mechanism ran**: `staged 1919 of 1920 launch(es), fills 1920 (127 358 MiB)`, `LLAMA_KV_STAGE=0`
  → zeros; `LLAMA_KV_STAGE_VERIFY=1` → mirror `bad 0`.
* **Hazard arms reached**: a *slide* (14 of them in the 63 k run, fills continue, `bad 0`); a *refused fill*
  (`LLAMA_KV_STAGE_MIRROR_FAULT=1` → one WARN, `n_stage 0`, run completes on today's path, text identical); the
  *first step* (`declines 1`); the *empty spill* (`--kv-window 61440` → 28.0 t/s, i.e. resident).
* **`-sm tensor` is NOT a reached arm** (see the correction above): one device, so the split is degenerate and
  the Meta/per-child question is untouched.  That arm's 15.2 → 16.5 t/s with identical text is a single-device
  observation only.
* `scripts/check-windows-portability.sh` green; `check-shlib-symbols.sh` green on the `all` **and** the
  `GGML_HIP_NO_VMM=ON` configuration.

### Owed before this phase is closed (§7.2/§7.3)

Not reached in this session, and named so they are not mistaken for passed: **the tensor split** (this box has
one HIP device, so the Meta decline, the per-child ring cost AND a `-sm tensor` text claim all need a multi-GPU
host), **park/defrag** (a two-request
`llama-server` arm over a long common prefix), **state save/restore** (the CLI has no `--prompt-cache` any more, so
this needs `gate-state-pipe.sh` or the server's slot save/restore), and **the pool arm** (structurally asserted —
`kv_stage_active()` is false when `has_kv_pool()` — but not measured).  Also owed: the 21 k depth point, and
`LLAMA_KV_STAGE_SLOTS`/`_AHEAD`/`_DEBUG`/`_VERIFY`/`_MIRROR_FAULT`/`_ALIAS` need their `DIAGNOSTIC.md` §17.0 rows
when the amendment is written.


---

## S2, second pass: the shapes that were owed (same box, same model unless stated)

All at `-n 64` unless noted, greedy, one arm at a time, `HIP_VISIBLE_DEVICES=0` (this box has ONE R9700 —
see the correction above).  "of resident" = staged ÷ resident, i.e. how much of the window's cost is recovered.

### q4_0 / q4_0 KV — the fairness arm against the upstream design's `q8_0`K/`q4_0`V

Half the bytes per cell (1 152 B vs 2 176 B), so this is the *optimistic* end of the transport budget:

| arm | prefill t/s | decode t/s | of resident |
|---|---:|---:|---:|
| `--kv-window 0` (resident) | 1072.3 | 27.8 | 100 % |
| `--kv-window 8192`, `LLAMA_KV_STAGE=0` | 1061.8 | 20.2 | 73 % |
| `--kv-window 8192`, **staged** | 1057.2 | **25.9** | **93 %** |

Read this as the fair-comparison row: the window's decode penalty shrinks from −45 % (q8_0) to **−27 %** at
q4_0, and the stage closes **93 %** of it.  A `q8_0`K/`q4_0`V pair sits between the two tables (~22 % fewer
bytes than q8_0/q8_0).  The delivery refuses *mixed* K/V types without optional block `0101`, so
`q8_0`/`q4_0` itself is not measurable here; q4_0/q4_0 is the honest stand-in.  (And a q4_0 KV is degenerate
for coherence at depth — this row is a transport measurement, not a recommendation.)

### bf16 / bf16 KV — the quality end, and a PROXY for a narrower link

bf16 doubles the cell (2 048 B), so the fill per layer doubles while the gap between layers stays: the ratio
`fill_time / gap` doubles, which is exactly what a PCIe 5.0 **x8 or x4** link does to the q8_0 case.

| arm | decode t/s (-n 32) | of resident |
|---|---:|---:|
| `--kv-window 0` (resident) | 26.1 | 100 % |
| `--kv-window 8192`, `LLAMA_KV_STAGE=0` | 9.9 | 38 % |
| `--kv-window 8192`, **staged**, 2 slots, 1 ahead | **15.9** | 61 % |
| ... 3 slots, 2 ahead | 15.0 | 57 % |
| ... 4 slots, 3 ahead | 16.0 | 61 % |

Two findings, and the second is the answer to "what about a narrower link":

1. **The stage still wins big at bf16**: 9.9 → 15.9 t/s (**+61 %**), the same multiple as q8_0.
2. **Deeper buffering does NOT help at bf16** — 2 / 3 / 4 slots with 1 / 2 / 3 layers ahead are within run noise
   of each other (15.9 / 15.0 / 16.0).  The reason is that at bf16 the copy per step (3.5 GiB ≈ 64 ms) already
   *exceeds* the step (35.7 ms), so the arm is transfer-bound: no amount of pipeline depth can hide a transfer
   that is longer than the work it hides behind.  A narrower link is the same regime scaled up, so the
   prediction for x8/x4 is **worse absolute numbers with the same 2-slot default, not a slots win** — the lever
   there stays *fewer bytes* (the KV type), not more buffers.  Slots/ahead is the lever only in the band where
   the copy is latency-bound (fits in a gap but the gap is short), which is the q8_0 case and there it measured
   no better either.

### MTP (the delivery's headline): a DFlash2 draft on the same 27B, 63 015 tokens, `-n 20`

| arm | decode t/s | text |
|---|---:|---|
| `--kv-window 0` (resident) | 68.5 | `sha=57c0cbc07a5b` |
| `--kv-window 8192`, `LLAMA_KV_STAGE=0` | 42.1 | — |
| `--kv-window 8192`, **staged** | **63.0** | `sha=57c0cbc07a5b` |

The stage is **transparent to a speculator**: the speculative decode reproduces the plain greedy text exactly,
and the staged window reaches **92 % of the resident MTP rate** while today's windowed arm sits at 61 % — i.e.
**+50 % with MTP on**.  Nothing in the stage is speculator-aware; it works because the verify batch launches the
same per-layer attention.  (Verify widths 9..16 do not stage — the launcher F16-stages those, `native_width`
false — so widening `--spec-draft-n-max` past 8 silently declines the stage per launch; that is a *decline*, not
a wrong answer, but it is worth a census note when the knob surface is written.)

### Flash-Next `GSQ-IQ3_XXS` (`-ncmoe 48 -lme mirror`, 21 k tokens, `-c 32768`, `-n 64`)

| arm | prefill t/s | decode t/s |
|---|---:|---:|
| `--kv-window 0` (resident) | 924.4 | 52.7 |
| `--kv-window 8192`, `LLAMA_KV_STAGE=0` | 648.2 | 47.6 |
| `--kv-window 8192`, **staged** | 648.5 | **47.9** |

Here the stage buys **+0.6 %**: this shape's window costs only −10 % on decode (attention is a smaller share of
a sparse/MoE step) but **−30 % on PREFILL** (924 → 648 t/s), and prefill is the phase the stage does *not* cover —
exactly S3's subject (DESIGN §4 S3: "nothing new should be needed" is the assumption I flagged as probably wrong,
because at prefill the launcher F16-stages and reads the region through the convert kernel).  So the
"small KV residence → a bigger expert arena with `-ncmoe 48 -lme mirror`" idea is the right motivation, and this
measurement says the phase that unlocks it is **S3 (prefill), not S2 (decode)**.  The attendance pool
(`--kv-region-pool`) stays out of the stage's scope (DESIGN §9.5) and remains the better fit for this shape at
depth, as `runme` in that directory does.

### Host cost (the "3-4 busy cores" observation)

| arm | wall | user | sys | %CPU |
|---|---:|---:|---:|---:|
| staged | 65.24 s | 207.67 s | 4.52 s | 325 % |
| `LLAMA_KV_STAGE=0` | 66.43 s | 205.38 s | 4.68 s | 316 % |

The busy cores are llama's own and are present in **both** arms; the stage adds **2.3 CPU-seconds** over a
65-second run (3.5 % of one core, mostly the slide-time mirror copies), which cannot account for the ~4.8 ms/step
of exposure — that was already attributed to the link by three independent measurements (the fill's own 2.12 ms
against a 2.2 ms gap, `AHEAD=2/3` and 3-4 slots measuring no better, and a near-empty spill
`--kv-window 61440` reading exactly the resident rate).  The one speculative host cost — a `memset` of each new
mirror segment, added hoping for huge pages — has been **removed**: it measured no change in either the fill or
the decode rate, and it was the only place the stage showed up in CPU time.

---

## Travel kit (this is what leaves the box)

`archive/work/adaptive-kv-stream-comparison/overlapped-kv-stage.patch` — the whole feature (S0 … S3.9) as ONE diff, cut
against `release.json`'s tree at the **r419** tip:

| | |
|---|---|
| patch | `overlapped-kv-stage.patch` (regenerate after any fork change: `git -C ~/llama.cpp diff e5406151c HEAD`) |
| sha256 | `2d1cad73db67ec3a…` (`2d1cad73db67ec3a85e7fa14643f7b02819ad3f2b10f778bcdac99dd01ad91e2`) — **re-read the file and re-state it whenever the patch is regenerated** (the table is a snapshot, the file is the truth).  Unchanged from the r418 cut: r418→r419 moved no file this diff touches, so the diff is byte-identical and only its BASE moved |
| applies to | `release.json` `.base` + the default apply (**r419**: fork tip `e5406151c`, tree `d8332fad33`) |
| produces | tree `6d133374c9b401b954ef521e507f3543793806a5` — **verified** in a `git worktree` at `e5406151c`: `git apply --check` clean, apply, `git add -A`, `git write-tree` = that exact tree |
| size | 147 762 bytes; **19 files, +1 968 / −37** |
| fork branch | `wip/adaptive-kv-stage`, **ONE commit** `efb76c06f` on the r419 tip (the ten phase commits S0 … S3.9 squashed on the maintainer's instruction 2026-12-03; the phases and their retractions stay in this file) |
| re-cut procedure | materialise the release tip with `scripts/apply-all.sh` in a throwaway worktree (the deterministic ids reproduce `release.json.tip` exactly, checked again for r419: `e5406151c`), then `git diff <tip> <branch>`.  The fork's `rdna-boosts` branch was still at the **r418** tip when this was cut, so the baseline came from the apply, not from the fork |
| off by default | `LLAMA_LOAD_ANON_MLOCK` — the S3.9 loader fix is an **env opt-in on this branch** because it also drops the async-upload ring.  **A 3-GPU arm that runs `-lm dio`/`none`/`mlock` without it will read the crippled 16.5 and it is not a defect**: either export the arm or use `-lm mmap` (S3.9 closes the interaction; the wider fix is `wip/host-memory-unification/`) |

```bash
# on the other box
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout <release.json .base>
bash ~/llama-cpp-rdna-boosts/scripts/apply-all.sh .            # the 19 default blocks
git apply <this repo>/archive/work/adaptive-kv-stream-comparison/overlapped-kv-stage.patch
~/bin/build-llama-rocm
git diff --stat                                               # expect 15 files, +1536 / -28
```

Verified here on **r419** with `git apply --check`, then an apply + `git add -A` + `git write-tree` in a
`git worktree` at the release tip, which reproduced the branch's tree exactly.  A smoke pair on the r419 tree
reads 24.7 t/s in `-lm mmap` and 24.7 in `-lm none` with `LLAMA_LOAD_ANON_MLOCK=1`, one text
(`sha=d9abefe5f103`), after a clean build.  A tree-hash comparison must use a
real checkout (`git worktree add`), not a `git archive` export: archive honours
`export-ignore` and this tree drops three optional paths (`benches/dgx-spark/*.log`, `build-xcframework.sh`, the
SwiftUI `IDEWorkspaceChecks.plist`), so an archive-based reproduction differs in exactly those three files and
in nothing the patch touches.

**Owed on the multi-GPU box** (this box has one HIP device, so none of it is reachable here):

* the tensor split: DESIGN §6.2's decline for a Meta KV, §9.4's per-child ring cost (each child keeps its own
  share of the lead, so the ring's VRAM doubles), and a `-sm tensor` text claim;
* park/defrag — two `llama-server` requests over a long common prefix (`block 0012`'s park reaches `0014`);
* state save/restore — `scripts/gate-state-pipe.sh`, or the server's slot save/restore (the CLI has no
  `--prompt-cache` any more);
* the pool arm (`--kv-attendance-pool on` must decline while a window is active — structurally asserted in
  `kv_stage_active()`, not measured);
* `scripts/gate-kv-residency.sh`, `gate-spec-purity.sh` and `gate-prefill-logits.sh` on a `draft-mtp` shape;
* the 21 k depth point on the 27B (63 k and 136 k are done).

**Not a block amendment.**  Nothing here is in `patches/`, `release.json` or `TODO.md`; block `0014` remains the
target of a *later* promotion decision (`AGENTS.md`: a block change is never a gate outcome).


---

## S2, closing fixes (handoff to S3)

Two things the second pass exposed, both fixed rather than carried:

1. **The stage was engaged at prefill for nothing.**  At prefill the launcher F16-stages K/V (`native_width` is
   `Q->ne[1] <= 8` on RDNA4), so the kernel reads the arena and ignores the stage — yet `launch_fattn` still ran
   `begin`/`end`, filling the ring for every prefill launch: the census read `staged 1919 of 2336 launches` and
   **127 GB** of filled bytes for 20 decoded tokens, i.e. PCIe traffic competing with the prefill it was meant to
   help.  The stage is now engaged only when an operand is read natively: same arm → `staged 1023 of 1024`,
   `fills 1023 (114.7 GiB)`, prefill 1047.0, decode 24.7 t/s.  Prefill gets no stage until S3 (`HANDOVER-S3.md`).
2. **The speculative huge-page `memset` is gone** (see the commit): it measured nothing in either the fill rate or
   the decode rate, and it was the only stage cost visible in CPU time.

### The Flash-Next prefill penalty, characterised (the S3 starting point)

`GSQ-IQ3_XXS`, host experts (`-ncmoe 48 -lme mirror`), `-n 8`, greedy — prefill t/s:

| `-c` | `--kv-window` | spilled | prefill |
|---|---|---:|---:|
| 32768 | 0 | none | 914.6 |
| 32768 | 8192 | ~13 k cells | 633.6 |
| 32768 | 16384 | ~5 k cells | 660.7 |
| 8192 | 0 | none | 943.8 |
| 8192 | 4096 | ~1.2 k cells | 633.7 |
| 8192 | 8192 | **none** (window buft taken, nothing spills) | 960.0 |

**Any** spill costs ~30-33 %; **no** spill costs nothing even with the window's VMM buffer type taken; and the
cost is **not proportional** to the spill (1.2 k cells ≈ 13 k cells).  So it is triggered by the presence of
host-mapped pages inside the KV's VA, not by the volume read from them — and the two candidate mechanisms (the
convert kernel's read path over a mixed mapping, vs link sharing with the expert transport, the maintainer's
hypothesis) are what S3's first step must separate.  The 27B dense model pays only ~2 % at prefill with a window,
so this is a host-expert-shape phenomenon.

> **CORRECTION (S3, measured — see *S3* below):** that reading is wrong, and so is the `DESIGN` §4 S3 premise.
> The penalty is **not** the KV: it is block 09's scheduler transport decision (`sched_stage_exposure_decides`,
> `ggml-backend.cpp:3275`) flipping from `gather` to `STAGE` between the two runs — the ratio sits at 2.00-2.01x
> against a 2.0x threshold.  Held equal, a KV window costs **0 to −3 %** of prefill (it is usually *faster*,
> because it frees VRAM for the expert arena).  The volume-independence in this table was the clue, not the
> conclusion: the read path *is* volume-proportional and is worth ~2 % at 63 k, which is exactly what the dense
> 27B shows.  Everything else in the S2 record stands.

---

## S3 — prefill: the premise is refuted before any code is written  ⛔ no code change

**The brief's claim** (`HANDOVER-S3.md`, `DESIGN` §4 S3): prefill converts the whole K/V prefix into the F16 arena
by reading the region over PCIe in a kernel, unhidden, and on the host-expert shape that costs 30-33 % of prefill;
S3 should make prefill read a staged prefix instead.

**What is actually true:** the 30-33 % is block 09's **transport decision**, not the KV.  With the transport held
equal, a KV window is worth **0 to −3 %** of prefill on this box — and it is more often *positive* than negative.
S3 as chartered therefore has no target worth a staged convert (its ceiling is the ~2 % a deep spill's read path
really costs, measured on the dense 27B).  The finding that replaces it is a delivery-level one and is **not**
this campaign's to change: report it, do not fix it here.

Harness: `s3/run.sh` (one arm, one process, `HIP_VISIBLE_DEVICES=0`, no `-lv` on a rate arm, `--single-turn`,
`timeout`); every log under `~/.cache/rdna-boosts/s3logs/`.  Model = `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS`,
`-ncmoe 48 -lme mirror`, `-fa on -ctk/ctv q8_0`, prose ×1 / ×4 / ×12 (`5 246` / `21 k` / `63 k` tokens), `-n 8`,
greedy, one arm at a time.

**BASELINE (the maintainer's decision, this session): `-ub 4096`** for this shape — the middle ground between
prefill and decode for host-resident experts; `8192` is a prefill benchmark, not a general-purpose setting.  The
`ub 512` arms below are kept because they are what exposed the transport flip, not because they are the shape.
Every number quoted from this campaign from now on names its ubatch.

### The instrument: one INFO line names the whole decision

`-lv 4` prints it per wide graph (`ggml-backend.cpp:3380`):

```
transport: fill 39.61 MB/tok (exposed 19338.7 MiB / 512 tok) against the gather's MEASURED 19.81 MB/tok
           = 2.00x vs 2.0x -> STAGE (cache band 16 tok, link 55.4 GB/s)
```

`stage` is chosen iff `exposed_per_token <= 2.0 x gather_per_token` (`GGML_SCHED_STAGE_FILL_RATIO`), where
`exposed = host expert bytes - arena-resident` and the gather figure is **measured from the run's own first wide
graph**.  Both operands therefore move with the VRAM layout.

### The measurements, and the 2x2 that separates the mechanism

**FIRST: every arm in this subsection and the next one ran at the DEFAULT `-ub 512`.**  That is `llama-cli`'s
default and it is **not** this shape's operating point — the delivery's own Flash-Next `runme` uses
`--batch-size 8192 --ubatch-size 8192`.  The ubatch sweep at the end of this section shows why that matters: it
moves prefill by **2.5x** and it *reverses* the transport ranking, so the sub-512 corner is the one regime where
the gather wins and the window's transport flip costs 30 %.  Read the two subsections as that corner, and the
sweep as the shape.

**5.2 k prompt, `-c 8192`** — prefill t/s (resident = `--kv-window 0`, windowed = `4096`, ~1.2 k cells spilled):

| transport | resident | windowed | verdict |
|---|---:|---:|---|
| **delivered default** | 926.0 / 962.5 / 927.1 | 634.6 / 634.7 / 634.1 | the window appears to cost **−32 %** |
| forced `gather` (`GGML_SCHED_STAGE_SELECT=0`) | 1055.5 | 1053.5 | the window costs **−0.2 %** |
| forced `STAGE` (`GGML_SCHED_STAGE_FILL_RATIO=10`) | 600.9 | 601.2 | the window costs **+0.05 %** |

**The decision line for the two default arms** — this is the whole finding:

| arm | exposed | gather measured | ratio | choice |
|---|---:|---:|---:|---|
| `--kv-window 0` | 19248.8 MiB → 39.42 MB/tok | 19.57 MB/tok | **2.01x** | `gather` |
| `--kv-window 4096` | 19338.7 MiB → 39.61 MB/tok | 19.81 MB/tok | **2.00x** | **`STAGE`** |
| `--kv-window 8192` (zero spill) | 19248.8 MiB → 39.42 MB/tok | 19.57 MB/tok | 2.01x | `gather` |

The window's own VRAM accounting moves `exposed` by **+90 MiB out of 19 250 MiB (0.47 %)** and the measured gather
statistic by **1.2 %**; the margin it has to cross is **0.2-0.5 %**.  That is the entire "spill penalty".  The
zero-spill control is neutral for the same reason: with `-c 8192 --kv-window 8192` the KV is fully resident, the
arena accounting is *identical* to the resident arm (same 19248.8 MiB), so it lands back on `gather`.

**At depth** (transport held equal, matching pairs):

| shape | resident (gather) | windowed (gather) | resident (default) | windowed (default) |
|---|---:|---:|---:|---:|
| 21 k, `-c 32768`, `W 8192` | 947.3 / 946.2 | **1023.9 / 994.6** | 909.6 (2.00x, gather) | **657.0 (1.99x, STAGE)** |
| 63 k, `-c 131072`, `W 8192` | 839.9 / **840.7** (carve kept) | **868.7 / 829.0** | 655.8 (1.94x, STAGE) | 667.8 (1.99x, STAGE) |

* **The window is never a prefill cost.**  Equalised, it is +8 % at 21 k and +1..3 % at 63 k (the freed VRAM grows
  the expert arena).  At 63 k *both* default arms stage (1.94x / 1.99x) and both sit at ~660, so there the window is
  not even the tiebreaker — the selector chooses the losing transport on its own.
* **Causality, one knob, same KV:** at 21 k, `--kv-window 0` + `GGML_SCHED_STAGE_FILL_RATIO=5` → **657.9** (stage)
  against the same arm's 909.6 (gather); at 63 k the carve is free (`FILL_RATIO=1.0` keeps the carve and gathers:
  840.7 / 829.0) while staging costs **−22 %** on the same KV and the same prompt.
* **The decision is stable per configuration, not per run**: the same 21 k command re-run 4 times logged `2.00x`
  and `gather` every time.  What the 0.5 % margin buys is a *compositional* sensitivity — an unrelated change to
  the VRAM layout (a KV window, at 0.5-8 % of `exposed`) decides a 30-40 % throughput question.

### The ubatch sweep — and the retraction of two claims above  ⚠

Prompt = prose ×4 (`21 k`) at `-c 32768`, and prose ×12 (`63 k`) at `-c 131072`; Flash-Next, `-ncmoe 48 -lme
mirror`, `-n 8`, `-lv 4` on **every** arm (so the census is readable; it costs 1-3 % and it costs it equally in
all three arms).  Three transports: `default`, forced `gather` and forced `STAGE`, the latter two via
`GGML_SCHED_STAGE_FILL_RATIO` so the **carve stays in all three** and the decision is the only difference
(`s3/sweep-ub.sh`, logs `sweep-ub-*.txt`).

**21 k, `-c 32768`** — prefill t/s:

| ub | window | default | gather | stage | ratio | selector chose | the faster one |
|---:|---:|---:|---:|---:|---:|---|---|
| 512 | 0 | 937.8 | **947.0** | 663.9 | 2.00x | gather | gather ✓ |
| 512 | 8192 | 659.3 | **918.2** | 659.4 | 1.98x | **STAGE** | gather ✗ (−28 %) |
| 1024 | 0 | 1202.3 | **1355.8** | 1243.1 | 1.70x | gather | gather ✓ |
| 1024 | 8192 | 1224.5 | **1345.2** | 1193.8 | 1.68x | gather | gather ✓ |
| 2048 | 0 | 1850.4 | 1678.4 | **1823.4** | 1.45x | STAGE | stage ✓ |
| 2048 | 8192 | 1831.8 | 1666.6 | **1808.3** | 1.44x | STAGE | stage ✓ |
| 4096 | 0 | 2099.0 | 1942.8 | **2190.1** | 1.28x | STAGE | stage ✓ |
| 4096 | 8192 | 2148.7 | 1952.5 | **2073.6** | 1.28x | STAGE | stage ✓ |
| 8192 | 0 | 2321.2 | 2260.5 | **2379.1** | 2.02x | gather | stage (+2.5 %) |
| 8192 | 8192 | 2318.2 | 2199.1 | **2344.4** | 2.02x | gather | stage (+1.1 %) |

**63 k, `-c 131072`** — prefill t/s:

| ub | window | default | gather | stage | ratio | selector chose | the faster one |
|---:|---:|---:|---:|---:|---:|---|---|
| 4096 | 0 | 2236.8 | 2025.8 | **2233.1** | 1.27x | STAGE | stage ✓ |
| 4096 | 8192 | 2168.1 | 1984.7 | **2172.0** | 1.28x | STAGE | stage ✓ |
| 8192 | 0 | 2518.3 | 2354.1 | **2517.8** | 1.13x | STAGE | stage ✓ |
| 8192 | 8192 | 2470.3 | 2301.3 | **2464.7** | 1.14x | STAGE | stage ✓ |

Read this as four facts, two of which retract what the subsections above concluded:

1. **Prefill is 2.5x faster at the shape's own ubatch**: 938 (`ub 512`) → 1 850 (`2048`) → 2 321 (`8192`) at 21 k,
   and 2 518 at 63 k.  So **every prefill number in this campaign's Flash-Next tables — including `S2`'s
   `924.4 / 648.2 / 648.5` and `HANDOVER-S3`'s six-point table — is a `ub 512` number**, ~40 % of what the shape
   delivers.  The comparisons inside them are still valid; their *absolute* rates are not quoted-able.
2. **The transport ranking reverses with the ubatch, exactly as expected**: the gather wins at `ub ≤ 1024`
   (only routed experts move: 947 vs 664 at 512, 1 356 vs 1 243 at 1024) and the staged whole-table fill wins at
   `ub ≥ 2048` (1 823 vs 1 678 at 2048, 2 190 vs 1 943 at 4096, 2 518 vs 2 354 at 63 k / 8192).  The crossover sits
   between ratio 1.70 (gather still better) and 1.45 (stage better), i.e. **the shipped `GGML_SCHED_STAGE_FILL_RATIO`
   default of 2.0 is too generous at the small-ubatch end** — but only there.
3. **RETRACTION 1 — "the selector picks the losing transport at 63 k on its own".**  False at the shape's ubatch:
   at `ub 4096`/`8192` and 63 k it picks `STAGE` (ratio 1.13-1.28) and that **is** the faster transport (+7..10 %).
   The 22 % misfire I reported was `ub 512` (ratio 1.94, gather better) — a real misfire, but in the corner, not
   the shape.
4. **RETRACTION 2 (partly) — "the window is *faster* at prefill".**  At the sweep's depths the window costs
   **0-3 %**, never more: 21 k pairs differ by −3.0 / −0.7 / +0.5 / −2.7 % across the four equalised transport
   pairs, and 63 k is consistently **−2 %** at every transport (2 518→2 470 default, 2 354→2 301 gather,
   2 518→2 465 stage).  The 63 k figure *is* the KV read path and it lands on the same ~2 % the dense 27B pays
   (and on the `1/ub` arithmetic: the convert reads the prefix once per ubatch, so the spill's total read is
   `∝ n_kv²/(2·ub)` — a bigger ubatch makes the read path *cheaper*, which is why `ub 512` was its worst case).
   The transport-flip is what made the window look 30 % expensive; with it out of the picture the window's own
   prefill cost at the delivery's operating point is **~2 % at 63 k, ~0 % at 21 k**.

The verdict on S3 does not move: there is no 30 % to recover in the KV, and the ≤2 % that is really there is the
same order as the noise in a 4-run sample.  What *does* move is the diagnosis of this shape's prefill ceiling —
`ub 512` was leaving 1.4-2.5x of prefill on the table for reasons that have nothing to do with the KV.

### What this does to the phase plan

* **S3 as chartered is not worth building.**  Its target was the 30-33 % the window appeared to cost; the real
  number is 0-3 %, and the honest upper bound for any staged-convert work is the **−2.2 %** the dense 27B pays at
  63 k with a 1.78 GiB spill (`S0` table: 1044.0 vs 1067.2) — which is what the arithmetic predicts (a 63 k
  prefill with 512-token ubatches reads the spilled prefix ~120 times: ~43 GB at the 22 GB/s in-place rate =
  ~2 s of a ~75 s prefill).  A staged convert would chase a ≤2 % term while the transport flip is worth 30 %.
* **The finding belongs to block 09**, not block 14 — but only in its **small-ubatch** form (see the sweep
  above): at `-ub 512` the selector picks `STAGE` where staging measures **656-668 t/s against the gather's
  829-947** (−22 % at 63 k, −30 % at 21 k, −43 % at 5.2 k), and at `ub 1024` it correctly keeps the gather.  At
  `ub ≥ 2048` — and at the delivery's own Flash-Next `runme` setting of 8192 — it picks `STAGE` and that is the
  *faster* transport, so there is nothing to fix at the operating point.  The measured crossover sits between
  ratio 1.70 (gather better) and 1.45 (stage better); the shipped default is 2.0, which is generous only in the
  corner nobody runs at.  Also measured: on the resident (no-window) 5.2 k arm `GGML_SCHED_STAGE_SELECT=0` reads
  **1055.5 vs 927.1** (+14 %), i.e. the carve costs something even when the decision is `gather` — at 63 k the
  carve is free (840.7 with vs 839.9 without), so that is a second, smaller, depth-dependent term.  Changing any
  of it is a `TODO`/block-09 decision with its own gate (`gate-stage-keepup.sh`) and is **not** done here.
* **S2's decode claims are untouched**: a decode graph is narrow, so it never reaches this selector; the 63 k
  decode path (15.3 → 24.7 t/s) is unaffected.  The *prefill* columns of the S2 Flash-Next table are the flip.
* `LLAMA_KV_STAGE=0` reading "the same" slowdown (`S2` second pass) is consistent with this: the transport flip
  has nothing to do with S0-S2's code either.

### Still open (and what would change the answer)

1. **A deep spill with the transport equalised on the dense 27B** — the −2.2 % is measured under the *default*
   transport, which for a dense model is always `gather`; it is the best estimate of the read path we have.
2. **A narrower link / bf16 KV** (`S2` second pass): the read path's share grows with the bytes per cell, so the
   2 % bound is a PCIe 5.0 x16 q8_0 bound.  On an x4 link it would be the read path's turn — but the same run
   would also move the transport ratio, so this must be measured, not extrapolated.
3. **S4** changes the question: once the lead is unmapped, the convert reads a pinned buffer instead of today's
   in-place host mapping (22 GB/s here).  If that is faster, prefill gets *cheaper*; if S4 ever reads through a
   slower path, S3's two-span convert comes back — as an S4 property, not an S3 one.
4. The multi-GPU box is still owed everything `PROGRESS.md` → *Travel kit* lists; nothing here reaches it.

```bash
# the separation, in full (5.2 k, one process per arm, ~14 s each)
cd archive/work/adaptive-kv-stream-comparison/s3 && P1=~/.cache/rdna-boosts/s3prompts/prose1.txt
CTX=8192 WINDOW=0    ./run.sh fn-W0-resident $P1 8
CTX=8192 WINDOW=4096 ./run.sh fn-W4096-tinyspill $P1 8          # the 'penalty'
CTX=8192 WINDOW=0    GGML_SCHED_STAGE_SELECT=0 ./run.sh fn-W0-gather $P1 8
CTX=8192 WINDOW=4096 GGML_SCHED_STAGE_SELECT=0 ./run.sh fn-W4096-gather $P1 8   # penalty gone
CTX=8192 WINDOW=0    GGML_SCHED_STAGE_FILL_RATIO=10 ./run.sh fn-W0-stage $P1 8
# and the decision itself, per wide graph:
CTX=8192 WINDOW=4096 RATE_LV='-lv 4' ./run.sh fn-W4096-lv4 $P1 8   # grep 'transport: fill'
```

---

## S3.1 — the window's unit, and what raising it buys  (63 k, `-ub 4096`, `-n 32`)

**The unit.**  `--kv-window N` is **N cells**, and a cell is *one token position in one cache tensor*, per sequence
stream — so `N` is the number of token positions kept resident in VRAM, and every used cell past it is mapped to
pinned host RAM inside the same VA reservation (lossless: nothing is dropped, the attention reads it in place).
The VRAM cost is therefore **linear in N** at this shape's cell bytes: `n_head_kv = 2`, `n_embd_head_{k,v} = 256`,
q8_0 → **544 B per cell per tensor over 24 tensors ≈ 12.5 KiB per cell**, i.e. 8 192 → ~102 MiB, 65 536 → ~816 MiB.
The spill boundary is quantised down to the 4 MiB map unit *per tensor*, so a window within one unit of the depth
is the same as no spill.

**The ladder** — 63 015 tokens, `-c 131072`, `-ub/-b 4096`, Flash-Next, greedy:

| `--kv-window` | KV in VRAM | expert arena | arena residency | prefill t/s | decode t/s |
|---:|---:|---:|---:|---:|---:|
| 0 (resident) | ~1.7 GiB | 22 860 MiB | 55.9 % | 2 198.3 | 44.7 |
| **8 192** | ~102 MiB | **24 459 MiB** | **59.8 %** | 2 177.6 / 2 130.1 / 2 164.5 | 41.9 / 41.8 / 41.9 |
| 16 384 | ~205 MiB | 24 299 MiB | 59.4 % | 2 255.8 | 41.8 |
| 32 768 | ~410 MiB | 24 139 MiB | 59.0 % | 2 216.5 | 41.9 |
| **65 536** (covers the depth) | ~816 MiB | 23 660 MiB | 57.8 % | 2 237.3 / 2 237.1 / 2 268.7 | **45.3 / 45.1 / 45.2** |

Read it three ways:

* **Prefill is flat** (2 130-2 269, i.e. inside this shape's run noise) across the whole ladder — consistent with
  §S3: the window's prefill cost is the read path, and at `ub 4096` that is ~2 %.
* **Raising the window buys VRAM back for the arena, 1:1** (24 459 → 23 660 MiB as 48 k more cells are made
  resident).  That is the trade the whole "small KV residence → bigger expert arena" idea is made of, and it is
  **~1.6 GiB at 8 192 cells against resident**, on a 41 GB host-expert set (~+4 pp of residency).
* **Decode is NOT proportional here**: 8 192 → 32 768 cells (a 4x smaller spill) reads **41.9 / 41.8 / 41.9** —
  identical — and only a window that covers the depth recovers the last 3.4 t/s (41.9 → 45.2).  So on *this*
  shape a spill costs a fixed ~6 % of decode and its size does not matter, and there is nothing to buy by raising
  the window short of "no spill at all".  (The dense 27B is the opposite shape: there the window costs −45.7 % of
  decode and the `S2` stage recovers it, so *there* the ladder is the knob.)

### ⚠ Found while measuring this: the S2 stage is INERT on the Flash-Next shape

The `-lv 4` census on every windowed Flash-Next arm reads:

```
KV stage REGISTRY: 0 operand(s) in 1 region(s), declare 132 call(s) / 132 ok, begin 0 call(s) / 0 declined
KV stage MIRROR: none (the stage never allocated) -- the run read every ...
KV stage RING: 2 slot(s) of 0.00 MiB, staged 0 of 0 launch(es), fills 0 (0.00 MiB), waits 0, declines 0, faults 0
```

Two consequences, both recorded rather than acted on:

1. **Every "staged vs `LLAMA_KV_STAGE=0`" comparison on this shape is vacuous** — the two arms are identical by
   construction.  That includes `PROGRESS.md`'s own Flash-Next S2 row (`648.2` vs `648.5` prefill, `47.6` vs
   `47.9` decode), whose "the stage buys +0.6 %" was really "the stage did nothing, in both arms".  This is
   exactly the hazard the campaign's rule 5 names; the census is what caught it, and the row must not be quoted.
2. It does **not** affect the dense-27B result: there the census reads `staged 1023 of 1024 launch(es)` and the
   ring does the work (the 15.3 → 24.7 t/s win is real).  But it means the campaign has **no measured stage win on
   the host-expert shape**, which is the shape `--kv-window` exists for.

#### The cause, corrected — it is QSA, and neither window-vs-pool nor the KV type

**The f16 control in the first write-up of this was invalid.**  `kv_native_K = !need_f16_K ? FATTN_KV_NATIVE_NONE :
kv_native_of(K, kv_native_cap_K)` (`fattn-common.cuh:2406`): an **f16** cache makes `need_f16_K` false and so
resolves to NONE *by construction* — an f16 cache is read raw, it has no native loader to find.  "It happens at
q8_0 and at f16 alike, so it is not the KV type" therefore proved nothing.  The predicate is a native-loader
capability of the **selected kernel family** for the *quantized* type at this cache geometry, and Flash-Next does
not satisfy it (`q8_0`, `n_embd_head_{k,v} = 256`, GQA 12:1), so `begin` is never called.

**The attendance pool was not the active mechanism, and could not have helped.**  These runs selected the
*WINDOW* (`kv_window_setup: WINDOWED KV ENABLED` twice — the attention cache and a second cache — and no pool
line anywhere).  And a pool would not turn the stage on either: `kv_stage_active()` is false whenever
`has_kv_pool()`, by design (`DESIGN` §9.5).  So the two mechanisms make S2 inert on this model for *different*
reasons, and neither can be swapped in to fix the other.

**What really makes this shape a different mechanism is QSA.**  The metadata is
`qwen4exp.attention.indexer.top_k = 2048` with a derived indexer cache (`pool_create: derived indexer cache
(pool) = 12 layers x 128 dims`, its own windowed cache, 1.6 KiB per cell against the attention cache's 12.8):
a token attends **at most 2 048 KV entries, not the whole depth**.  Measured, and it explains both puzzles above:

| arm (same window family) | depth | spill | decode t/s |
|---|---:|---:|---:|
| `--kv-window 8192`, ub 4096 | 21 k | ~13 k cells | **45.4** |
| `--kv-window 8192`, ub 4096 | 63 k | ~55 k cells | 41.9 |
| `--kv-window 65536` (none) | 63 k | 0 | **45.1** |

Decode is essentially **depth-independent** and **flat in the spill's size** — because the attended set is
bounded at 2 048 cells (~25 MB), not 0.7 GB.  So on this shape (i) a window is nearly free, (ii) the S2 stage has
nothing to win, and (iii) **the `WINDOWED KV ENABLED` warning's cost model is wrong by an order of magnitude for a
sparse model**: it prints "the spill grows … up to 1530.00 MiB at full context, and every spilled cell is read IN
PLACE on every step … about 72.5 ms", which assumes a dense read of the whole spilled prefix.  On Flash-Next a
token at full context reads ≤ 2048 cells.  That is a knob-surface defect, not just an over-scared message.

#### For the knob cleanup (`DESIGN` §8.2) — the invisible selectors this session found

The campaign's second half is one rule that picks the mechanism instead of five knobs.  Today the *active*
mechanism is decided by at least five things a user cannot see, and one of them is a model property:

1. **window vs pool** — mutually exclusive (`kv_stage_active()`, and the pool refuses where the window is set);
   the pool is qwen4exp-trunk-only and is **refused outright** on a shared-memory device (gfx1151: "the pool is
   NOT SUPPORTED on such a device, by design"), where the window is supported.  So `--kv-window` means one thing
   on a discrete card and another on a Strix Halo.
2. **the model's attention sparsity** — QSA/indexer models attend `top_k` cells, so a window's *cost model* (and
   the warning that quotes it) is a different function entirely.  A MiB-denominated `--kv-resident-mib` has to
   know this or it will size the wrong thing.
3. **how many KV caches the model has** — Flash-Next has two (attention 12.8 KiB/cell + indexer 1.6 KiB/cell),
   and one `--kv-window N` silently applies to both, printing two different cost estimates.
4. **the FA kernel family and the cache geometry** — which decides whether the S2 stage engages *at all* on a
   windowed run, silently (inert, no WARN; only the `-lv 4` census says so).
5. **block 09's transport ratio** — the prefill-side selector of §S3.

The measured consequence for the cleanup's *target*, not just its ergonomics: unifying the knobs is not a
renaming exercise, because on this box the two mechanisms are not even competing for the same win — the window
buys arena, and the stage (inert here) exists for a shape this model is not.  A single rule has to be derived from
`(attention sparsity, caches, link, depth)` rather than from "which knob did the user find".

```bash
# the ladder (63 k, ub 4096): one arm per window, ~45 s each
cd archive/work/adaptive-kv-stream-comparison/s3 && P12=~/.cache/rdna-boosts/s3prompts/prose12.txt
for W in 0 8192 16384 32768 65536; do
  CTX=131072 UB=4096 B=4096 WINDOW=$W RATE_LV='-lv 4' ./run.sh ws63k-W$W $P12 32
done
grep -E "arena [0-9.]+ MiB of|KV stage (RING|MIRROR|REGISTRY)" ~/.cache/rdna-boosts/s3logs/ws63k-W8192.log
```

---

## S3.2 — which mechanism this model actually runs, and why the window is cheap on it

All at Flash-Next `GSQ-IQ3_XXS`, `-ncmoe 48 -lme mirror`, `-ub/-b 4096`, greedy, one arm at a time.

### The window and the pool resolve to ONE of them, and it is the window

`--kv-window N --kv-attendance-pool on` (the model's own `runme` passes both, `102400`/`102400`):

```
attention pool is active (--kv-attendance-pool): ...        <- the fit's opening line, before the caches exist
WINDOWED KV ENABLED: the newest 8192 of up to 32768 cells ...  <- the ATTENTION cache: 12.8 KiB per cell
--kv-attendance-pool was declined: the windowed KV is already active (LLAMA_KV_RESIDENT_CELLS).
WINDOWED KV ENABLED: the newest 8192 of up to 32768 cells ...  <- the INDEXER cache: 1.6 KiB per cell
```

So the pair **silently resolves to the window and declines the pool** (one WARN, and the pool's knobs are still
accepted).  That matters beyond ergonomics: the Flash-Next `runme` passes both, so **the shipped runme does not
exercise the attendance pool at all** — the mechanism block 15 was built for this model is replaced by the window in
the very configuration the model ships with.  `--kv-window 0 --kv-attendance-pool on` does enable the pool, sized
from the indexer's decode band: `204.40 MiB of device pool, 408.00 MiB of pinned host mirror, 4104 pages of 4
cells` (= 16 416 cells/layer, the number the `runme`'s comment quotes).

| 5.2 k tokens, `-c 32768`, ub 4096 | prefill t/s | decode t/s |
|---|---:|---:|
| window, `--kv-window 8192` (nothing spills at this depth) | 1 751.9 | **43.8** |
| pool, `--kv-window 0 --kv-attendance-pool on` | 1 756.3 | 40.5 |

At a shallow depth the window is the better of the two (it holds everything resident); the pool's argument is the
204 MiB it uses at depth, which this ladder below shows the window can match with a `--kv-window` that fits the
depth.  Deciding between them is the knob-cleanup rule's job, not this campaign's.

### QSA is why a window costs almost nothing at decode on this model

`qwen4exp.attention.indexer.top_k = 2048` (with the derived indexer cache above): a token attends **at most
2 048 KV entries**, so the attended set does not grow with depth.  Measured, same window, `-n 32`:

| depth | `--kv-window 0` | `--kv-window 8192` | window's decode cost | prefill cost (transport equal) |
|---:|---:|---:|---:|---:|
| 21 k | — | 45.4 | ~0 % | +0.4 % (gather both) |
| 63 k | 44.7 | 41.9 / 41.8 / 41.9 | −6 % | −2 % (stage both, 1.13x / 1.14x) |
| 136 k | 39.0 / 39.0 | 37.3 / 36.9 | −4 % | **−3.7 %** (stage both, 1.26x / 1.28x) |

Contrast the dense 27B, which pays **−45.7 %** at 63 k and −64 % at 136 k.  So on a QSA/hybrid model the *window's
decode* argument largely disappears (there is little depth-proportional read to hide), the S2 stage has nothing to
win (≤ 2048 cells ≈ 25 MB per step), and the `WINDOWED KV ENABLED` warning's "72.5 ms per token at full context"
figure is wrong by more than an order of magnitude because it assumes a dense read of the whole spilled prefix.

**The prefill read path does grow with depth and is the one real residue**: −2 % at 63 k and −3.7 % at 136 k at
`ub 4096`.  That is the only part of S3's original target that survives — a ≤ 4 % term at the deepest context this
box can run, against a transport decision worth 22-43 % at a small ubatch.  S3's verdict (do not build a staged
prefill convert) is unchanged; if it is ever revisited it is owed at 136 k, not at 63 k.

### The inert stage: what is ruled out, and what is left

| candidate | how it was tested | verdict |
|---|---|---|
| the attendance pool is the active mechanism | these runs never enabled it; and `kv_stage_active()` is false whenever `has_kv_pool()`, by design | **ruled out** — and a pool could not turn the stage on |
| the K/V type (q8_0 vs f16) | an f16 arm — **invalid**: `kv_native_K = !need_f16_K ? NONE : …`, so an f16 cache resolves to NONE by construction | **ruled out (bad test, retracted)** |
| the FA kernel family | `GGML_CUDA_FA_WMMA_256=0` (tile family) → decode 41.8 vs 41.9 | **no effect** |
| the native q8_0 arm being off | `GGML_CUDA_FA_KV_NATIVE=0` → decode 41.2 vs 41.9 | **no effect** |
| … so whatever consumes this KV is not sensitive to either knob | — | **open** |

The one lead worth following is in the log: `resolve_fused_ops: derived kq mask flash attention not supported, set
to disabled` — this model's mask takes the non-derived route, and the `declare` hook (a *model-side* call, which is
why it fires 132 times) is decoupled from the launcher's `begin`.  Finding the exact predicate is a **fork change
with its own instrument** (one `-lv 4` line naming the chosen FA kernel per op), which is why it is not done here:
it needs the maintainer's go-ahead and it is not S3.  What is settled is the fact and its scope: **the campaign has
no measured stage win on the host-expert shape**, and every staged-vs-`LLAMA_KV_STAGE=0` row on this shape —
including the S2 one — is two identical arms.

```bash
# the mechanism resolution (two arms, ~40 s each)
cd archive/work/adaptive-kv-stream-comparison/s3 && P1=~/.cache/rdna-boosts/s3prompts/prose1.txt
CTX=32768 UB=4096 B=4096 WINDOW=8192 RATE_LV='-lv 4' ./run.sh fn-W8192-plus-pool $P1 8 -- --kv-attendance-pool on
CTX=32768 UB=4096 B=4096 WINDOW=0    RATE_LV='-lv 4' ./run.sh fn-poolonly       $P1 8 -- --kv-attendance-pool on
grep -iE "attendance pool|WINDOWED KV|declined" ~/.cache/rdna-boosts/s3logs/fn-W8192-plus-pool.log
# the depth ladder (ub 4096, -lv 4 so the transport decision is readable)
P12=~/.cache/rdna-boosts/s3prompts/prose12.txt; P26=~/.cache/rdna-boosts/s3prompts/prose26.txt
CTX=131072 UB=4096 B=4096 WINDOW=8192 RATE_LV='-lv 4' ./run.sh ws63k-W8192  $P12 32
CTX=160000 UB=4096 B=4096 WINDOW=8192 RATE_LV='-lv 4' ./run.sh ws136k-W8192 $P26 32
```

---

## S3.3 — what this campaign is actually worth: the CONTEXT CEILING, not the t/s  (the maintainer's framing)

The phases so far were being judged on rate (`DESIGN` §7.4's "15.3 → ≥ 26 t/s").  That is the wrong single axis
for a shape where the win is small, and the maintainer named the right one: **the win is the ability to run a very
large per-slot KV without it consuming VRAM** — the context ceiling moves from "limited by device memory" to
"limited by system memory", and the VRAM freed goes to the expert arena.  A model whose staging window holds
performance to a few percent at `--kv-window 8192` is exactly where that matters: today a consumer is told to set a
**large** window/pool so that spilling does not hurt, which spends the VRAM the window was meant to save.

Measured on this box (Flash-Next, 5.2 k-token prompt, `-ub 4096`, `-c 1048576` = **1 M cells**, one R9700 32 GB):

| `--kv-window` | KV resident in VRAM | slab | expert arena | residency | prefill | decode |
|---|---:|---:|---:|---:|---:|---:|
| **8 192** | **~118 MiB** (8192 × 14.4 KiB) | 24.69 GiB | **19 103.7 MiB** | **46.7 %** | 1 537.0 | **37.6** |
| 0 (resident) | ~14.4 GB (1 M × 14.4 KiB) | 10.56 GiB | 4 636.0 MiB | 11.3 % | 1 535.3 | **17.6** |

* The resident arm **cannot have the context**: the fit refuses its request (`cannot meet free memory target of
  8 902 MiB, need to reduce device memory by 1 773 MiB`) and the slab collapses from 24.69 to 10.56 GiB.  The
  expert arena loses **14.5 GiB** (19.1 → 4.6 GiB, 46.7 % → 11.3 % residency) and decode **halves** (37.6 → 17.6
  t/s).  On a 16 GB card the resident configuration does not load at all.
* The windowed arm keeps the *normal* arena and runs the same 1 M-cell context for **~118 MiB** of VRAM — the
  context ceiling is now system RAM (`LLAMA_KV_SPILL_RAM_PCT`, 85 % of MemAvailable) plus the S1 mirror, not VRAM.
* Cell arithmetic, confirmed by the delivery's own accounting: **12.8 KiB (attention) + 1.6 KiB (indexer) = 14.4 KiB
  per cell**, so 1 M cells = 14.4 GB resident, and any window `W` costs `W × 14.4 KiB` however deep the context is
  (8 192 → 118 MiB; 65 536 → 921 MiB).
* The rate costs that buy it, on this shape at `ub 4096`: decode −6 % / −4 % at 63 k / 136 k, prefill −2 % / −3.7 %.

**Three consequences for the decision making, recorded so they are not lost:**

1. **`DESIGN` §7 is amended (below) to judge a phase on three axes: exactness, rate, and the ceiling/VRAM freed.**
   A phase that is rate-neutral on a shape but moves the ceiling is a win, and this campaign's headline is now the
   1 M-cell row above rather than a t/s number.
2. **The "set a large window" advice inverts.** The shipped situation needs a big window/pool because the spill is
   read unhidden (the dense 27B still pays −45.7 % at 63 k).  With the stage in place the cost at a *small* window
   is a few percent, so a small window is the recommended configuration and the VRAM saving is at its maximum —
   which is the opposite of what a consumer is told today.
3. **This value is nil on a UMA/GTT deployment** (gfx1151 Strix Halo): host and device are one tier, so there is no
   VRAM to win back, and the delivery already refuses the pool there by design.  The framing is for **discrete
   cards with more system RAM than VRAM**, which is the case the window exists for.

```bash
# the ceiling pair (each ~40 s; the prompt is irrelevant to the accounting, the CONTEXT is the subject)
cd archive/work/adaptive-kv-stream-comparison/s3 && P1=~/.cache/rdna-boosts/s3prompts/prose1.txt
CTX=1048576 UB=4096 B=4096 WINDOW=8192 RATE_LV='-lv 4' ./run.sh ceil-1M-W8192 $P1 8
CTX=1048576 UB=4096 B=4096 WINDOW=0    RATE_LV='-lv 4' ./run.sh ceil-1M-W0    $P1 8
grep -E "slab |arena [0-9.]+ MiB of|WINDOWED KV ENABLED|cannot meet free memory" ~/.cache/rdna-boosts/s3logs/ceil-1M-*.log
```

---

## S3.4 — the stable measurement recipe, and the numbers re-taken under it  ⚠ supersedes every decode figure above

Three confounds were found in the arms above (all three by the maintainer, all three measured), and together they
mean **no decode number recorded earlier in this document is quotable**.  The recipe that fixes them is
`s3/README.md`; this section is the record of what each one did and the numbers under the fixed recipe.

### The three confounds

1. **The expert-residency prior was DRIFTING.**  The Flash-Next family writes its `.moe-heatmap` sidecar back at
   teardown — measured: `mtime` advanced on *every* arm (the last one at `08:41:27`, four seconds before it was
   checked).  So the W=0 arm and the W=8192 arm seeded **different** expert sets, and each run started from what
   the previous one had learned (`INVARIANTS.md` §89: residency selects the MoE kernel set).  Fixed by
   `MOE_EXPERT_HEATMAP=load` (load + seed, never write) **plus** `chmod 444` on the sidecar, so a run that forgets
   the variable cannot mutate it either.  Verified: `sha256` `3c5106ba…` unchanged across an arm, and the run still
   reports `loaded 144 heat entries` / `heat-seeded 308/308 slots`.  A copy of the file as it stood at the end of
   this session is at `~/.cache/rdna-boosts/Qwen3.8-…moe-heatmap.session-end` — **the map this session ran
   against is not a pristine curated one**, it was advanced by this session's own runs before it was locked.
2. **The host tier's residency was a lottery.**  Without `-lm dio -lzm mlockr` an expert miss is served from a page
   cache that is evicting a 71 GB model on a 93 GB box.  The signature is unmistakable once seen: **bimodal decode,
   45.0 vs 50.6 t/s, with identical work counters** (`MoE arena = 0.9628 (2775156 hit / 2882530 reaches)`, same
   arena 24459.1 MiB, same 1991 reused graphs) — only the host read latency differed.  With the runme's two flags:
   50.6, 50.6.
3. **Short generations are noise.**  Flash-Next decode is expert-streaming dominated; `-n 8`/`-n 32` is not a
   measurement.  The same 1 M-ceiling arm read **37.6 t/s at `-n 8` and 61.9 at `-n 2000`**.  Everything below is
   `-n 2000`, twice, and the two runs agree to ≤0.3 %.

### The numbers, re-taken (`-ub 4096`, prior pinned, `-lm dio -lzm mlockr`, `-n 2000`, two runs each)

| depth / ceiling | prefill resident | prefill windowed (8 192) | decode resident | decode windowed |
|---|---:|---:|---:|---:|
| 63 k used, `-c 131072` | 2 306.3 / 2 234.6 | 2 167.9 / 2 176.9 → **−4.3 %** | 53.8 / 53.7 | 50.6 / 50.6 → **−5.9 %** |
| 136 k used, `-c 160000` | 2 159.9 / 2 131.7 | 2 006.1 / 2 013.8 → **−6.3 %** | 45.8 / 45.8 | 44.7 / 44.7 → **−2.4 %** |
| 5.2 k used, **`-c 1048576`** | 1 585.5 / 1 589.3 | 1 620.1 / 1 567.3 → +0.4 % | 52.1 / 52.1 | **61.9 / 61.9 → +18.8 %** |

* **The window's prefill cost is real and grows with depth**: −4.3 % at 63 k, −6.3 % at 136 k.  That is the KV read
  path (§S3.3's arithmetic: the convert reads the spilled prefix once per ubatch), and it is the one term a staged
  prefill could take back — the `GGML_CUDA_FA_STAGE_PROBE` run confirms the mechanism is live at prefill
  (`need_f16=1/1`, i.e. the launcher really does stage a whole-prefix F16 copy).
* **On a QSA model the window's DECODE cost is small and shrinks with depth** (−5.9 % at 63 k, −2.4 % at 136 k),
  and **at a 1 M-cell ceiling the window is 18.8 % FASTER** because the VRAM it frees becomes a 19.1 GiB expert
  arena instead of a 4.6 GiB one.  That is the ceiling framing (§S3.3) in rate terms: the deeper the ceiling the
  window aims at, the better it looks.
* The 1 M row's *resident* arm is the configuration the fit refuses to fund (`cannot meet free memory target of
  8 902 MiB…`): it runs at 11.3 % residency and 52.1 t/s where the window runs 46.7 %/61.9.  Its prefill is
  unchanged, so the cost of the ceiling is paid entirely in expert residency.

### What this leaves owed

* Every Flash-Next rate in §S3-S3.3 above (and the S2 second-pass Flash-Next row) is superseded by the table here.
  The *conclusions* those sections draw are unaffected — the transport flip, the QSA bound and the pool-vs-window
  resolution are all census facts, not rate facts — but their numbers must not be quoted.
* The 21 k point has not been re-taken under the recipe.
* `sweep-ub-{21k,63k}.txt` predates pins 2/4/5: its *comparisons* (which transport wins at which width) are
  census-backed and stand; its absolute rates do not.

---

## S3.5 — S3-b IMPLEMENTED AND MEASURED: the prefill stage is exact, and it is a WASH

**What landed (fork `wip/adaptive-kv-stage`, three commits after the S2 tip).**

1. **The two-span prefill convert** (`fattn-common.cuh`).  A prefill launch F16-stages both operands
   (`need_f16=1/1`), and that convert used to read the region's own VA for the whole prefix — the spill, over PCIe,
   unhidden.  It now reads rows `[0, n_stage)` from the **device stage** and `[n_stage, ne1)` from the region, as
   two calls per (head, stream) plane with adjusted `ne[1]` — no new kernel, no new layout, because the ring
   already holds a byte copy of the region's prefix at the tensor's own strides.
2. **`begin` moved before the convert for this case** (the convert reads the slot, so the wait must precede it),
   kept at the launch for the native decode case.  The two are mutually exclusive (`use_native_*` vs `stage_*`).
3. **`LLAMA_KV_STAGE_PREFILL=0`** — a kill switch for the prefill half ONLY.  `LLAMA_KV_STAGE=0` disables both
   halves, which cannot separate the arms; this is what made the measurement below readable.
4. **`GGML_CUDA_FA_STAGE_PROBE=1`** — the instrument: one line per distinct decision shape naming the FA kernel
   family and every operand of the engagement predicate, and (in `ggml-cuda.cu`) the reason a `begin` declined.
   Plus a **fill-rate line** in the census (events around the last fill, read back at teardown).
5. **`KV stage FILL RATE: 112.00 MiB in 2.152 ms = 54.6 GB/s`** — the S2 record's 55.3 GB/s, reproduced exactly,
   so the transport is intact and every number below is read against a working mechanism.

**The mechanism ran (C3).**  63 k, 27B dense, `--kv-window 8192`: `RING: 2 slot(s) of 156.00 MiB, staged 2623 of
2624 launch(es), fills 2624 (206 204.85 MiB)`, `begin 3008 call(s) / 0 declined`.  Prefill shapes from the probe:
`n_q=2048`, `n_kv_cols` 10 496…18 688, `kernel=MMA_F16`, `need_f16=1/1`, `stage_ok=1`, `use_native=0/0` — and for
the first time those launches engage the stage (S2 declined every one of them by construction).

**It is EXACT (C2, strong form).**  `scripts/gate-prefill-logits.sh --ab "LLAMA_KV_STAGE_PREFILL=0" --extra
"--kv-window 256" --ctx 512` → **mean KLD 0.000000, same-top-p 100.000 %** (a windowed point, so the stage ran under
the gate).  Same-seed greedy text identical across staged / `LLAMA_KV_STAGE=0` / resident (`sha=5236c0257ca3`).

**It buys NOTHING.**  Two runs each, same build, the only difference `LLAMA_KV_STAGE_PREFILL`:

| depth | prefill staged | prefill off | Δ | decode staged | decode off |
|---|---:|---:|---:|---:|---:|
| 63 k, `-ub 2048`, `-n 2000` | 1 065.7 / 1 051.4 | 1 059.7 / 1 058.5 | **−0.05 %** | 16.5 / 16.5 | 16.6 / 16.6 |
| 136 k, `-ub 2048`, `-n 8` | 797.1 / 796.0 | 797.2 / 797.5 | **−0.1 %** | 11.0 | 11.0 |

**Why, measured, and it retires S3's cost model.**  The whole idea assumed the convert's host read runs at the
*calibrated in-place rate* — 22 GB/s, a single cold 128 MiB pass at backend init.  That figure is ~2.5× pessimistic:
at prefill the in-place read measures at or above the copy engine's 54.6 GB/s, so replacing it with
`copy-engine fill (54.6 GB/s) + device read` is **traffic-neutral and adds one extra pass**, which is exactly the
−0.1 % measured.  The study's own `archive` note said the constant was 62-69 GB/s warm; S3's premise never
re-checked it.  **Two-span prefill is therefore not a win on this box and is not proposed for promotion.**

### Two findings that came out of it, both owed to the 3-GPU session

1. **Flash-Next's prefill attention is not `FLASH_ATTN_EXT` at all.**  Its sparse layers build
   **`ggml_flash_attn_qsa`** (`src/models/qwen4exp.cpp` → `fattn-qsa.cu`, which reads `K->data` directly), so S3 has
   *no mechanism* on that model: the only `FLASH_ATTN_EXT` launches it has are the ~42-row warmup graph and the
   decode band.  That also explains §S3.2's "stage inert on Flash-Next" completely, and it means the window's
   measured 4-6 % prefill cost there lives in the QSA kernel, not in any convert.
2. **S2's decode headline does not reproduce on this box today.**  At S2's own conditions (63 k, `-ub 512`,
   `-n 64`, 27B) the staged arm reads **16.6 t/s**, not the recorded **24.7**, while the *no-stage* arm reproduces
   the recorded 15.3 exactly and the census is byte-for-byte S2's (`staged 1023 of 1024`, `fills 1 024
   (114 686.25 MiB)`, fill 54.6 GB/s).  So the code, the mechanism and the transport are unchanged and the
   *rate* is not: the arm sits at the overlap edge (≈34 ms of copy per step against ≈35 ms of compute), so it is
   sensitive to anything that moves either side.  **This must be resolved before promotion** — it is the
   campaign's headline number — and it is the first thing the 3-GPU session should re-take (see
   `HANDOVER-3GPU.md`).

### S3-b, the gates and the hygiene (all clean)

* **C1** (default path untouched): the default arm's text and rate are unchanged by S3-b; the two-span convert is
  only reached when the launcher F16-stages **and** the stage resolved, so the default (no window) arm never
  enters it.
* **C2**: `gate-prefill-logits.sh --ab "LLAMA_KV_STAGE_PREFILL=0" --extra "--kv-window 256" --ctx 512` →
  **mean KLD 0.000000, same-top-p 100.000 %**; same-seed text identical across staged / `LLAMA_KV_STAGE=0` /
  resident (`sha=5236c0257ca3`).
* **C3**: `RING: 2 slot(s) of 156.00 MiB, staged 2623 of 2624 launch(es), fills 2624 (206 204.85 MiB)`, and the
  prefill launches appear for the first time (`n_q=2048`, `n_q=2048`, `stage_ok=1`, `use_native=0/0`).
* **Gate 40's pair**: `build-rocm-novmm` (`GGML_HIP_NO_VMM=ON`) builds with the change, and
  `scripts/check-shlib-symbols.sh` is green on **both** configurations (24 and 16 libraries) — the change adds only
  `static inline` helpers, so nothing crosses a library boundary.
* **Travel kit**: `overlapped-kv-stage.patch` re-cut (`f8b349f48b7c1eb5…`, tree `2f74066f…`, 15 files
  +1 536 / −28) and verified with `git apply --check` **against the delivery tree** (`7a1ca31e1`, tree
  `6621312e37`) — not against `release.json` `.base`, which is raw upstream and cannot take this patch by design.

---

## S3.6 — CORRECTION: S2's headline is intact, S3-b is +0.8 %, and the open question is the LOAD MODE

Three things in §S3.5 were wrong and are retracted here.  The cause of all three was one default in this session's
own harness: **`-lm dio`**.

### Retraction 1 — "S2's 24.7 does not reproduce"

It reproduces exactly, and on the S2-tip binary as well.  `DESIGN` §10's bare command:

| arm | run 1 | run 2 | run 3 | run 4 |
|---|---:|---:|---:|---:|
| `--kv-window 8192` (staged) | 24.7 | 24.7 | 24.6 | 24.7 |
| `LLAMA_KV_STAGE=0` | 15.3 | — | 15.3 | — |
| `--kv-window 0` (resident) | 28.0 | — | — | — |

The 16.5-16.6 I reported was produced by my harness's `-lm dio`.  **The S2 record stands unchanged.**

### Retraction 2 — "S3-b is a wash"

Under the correct load mode, S3-b is a small but consistent **win**, four runs each, only `LLAMA_KV_STAGE_PREFILL`
differing:

| depth | prefill staged | prefill off | Δ |
|---|---:|---:|---:|
| 63 k, `-ub 2048`, `-n 2000` | 1 072.5 / 1 068.1 | 1 062.6 / 1 061.5 | **+0.8 %** |
| 136 k, `-ub 2048`, `-n 8` | 804.0 / 804.8 | 797.1 / 797.7 | **+0.9 %** |

Decode is unchanged (24.6 in all four 63 k arms).  The C2/C3 evidence in §S3.5 is unaffected (KLD 0.000000,
same-top-p 100 %, `staged 2623 of 2624`).

### Retraction 3 — my own poison test was invalid, and the stage IS consumed

`LLAMA_KV_STAGE_POISON=0` still *set* the variable, so both arms poisoned identically and the "text unchanged"
reading proved nothing.  The correct discriminator is `LLAMA_KV_STAGE_NO_SERVE` (fills run, the launcher is never
served a slot), and it is decisive:

| arm (63 k, `-lm mmap`) | decode |
|---|---:|
| stage on, fills + serve | **24.7** |
| stage on, fills only (`NO_SERVE`) | 13.9 |
| `LLAMA_KV_STAGE=0` | 15.3 |
| `MIRROR_FAULT=1` (no fills, declines) | 15.3 |

So serving the stage is worth **+10.8 t/s** over running the fills without serving them, and fills without service
are *worse* than no stage at all.  The kernel consumes the staged rows.  Both hooks now take `=0` as off.

### The open question: `--load-mode` decides whether the staged arm gets its win

Deterministic, blocked A/B, same binary, same everything else — 4 runs each way:

| `--load-mode` | staged decode | prefill |
|---|---:|---:|
| `auto` / `mmap` / `mmap+mlock` | **24.7** | 1 048 |
| `none` / `mlock` / `dio` | **16.5** | 998 |

Excluded by measurement, in both modes: the fill rate under load (55.3 vs 54.3 GB/s, events on the copy stream),
the compute stream's wait exposure (0.009 vs 0.007 ms per staged launch), the launch census (`staged 1023 of 1024`,
`fills 1024 (114 686.25 MiB)`, same slot size), graph capture (`graphs reused` 63 both, and the split survives
`GGML_CUDA_DISABLE_GRAPHS=1`), the FA kernel family and decode shape (identical `fa-probe` dispatch lines), the
mirror's THP backing (2.1 GiB of `AnonHugePages` — 1.42 GiB + 660 MiB + 66 MiB — in both), and an explicit
`mlock()` of the mirror (added, no change).

What the ROCm record says about this class: **`hipHostRegister` is not a pin on ROCm** (rocm-systems **#14771**:
`VmLck`/`VmPin` 0, a registered *file-backed* range is re-read from disk after `MADV_PAGEOUT`, and the range stays
mirrored after unregister), and **the pin path can be the slow path under host pressure** because pinning drives
KFD queue eviction (rocm-systems **#12528**: `evicted_ms` 1.0 s → 146.5 s, SDMA waits of 45 s).  This box does not
expose `/sys/class/kfd/kfd/proc/*/stats`, so `evicted_ms` cannot be read here.  **Hypothesis to test on the 3-GPU
box (or with rocprof here): the load mode changes the process's host pages in a way that changes KFD queue
eviction/pinning behaviour during the fills, and the stage is the only arm that pays it.**  Until that is measured,
the finding is *operational*: **a staged window needs `--load-mode mmap` (the CLI's `auto`), and the Flash-Next
`runme`'s `-lm dio` silently disables the win.**

**This is now its own session's subject — `HANDOVER-LOADMODE.md`** — because the maintainer will not accept that a
load mode can govern whether an H2D buffer is pinned (it must be orthogonal), and it must be resolved before the
3-GPU handoff.  That handover carries the five-minute reproduction, the exclusion table above with its instruments,
the two ROCm issues (#14771 `hipHostRegister` is not a pin; #12528 the pin path drives KFD queue eviction), the
**maintainer's proposal to adapt rather than fight** (non-mmap modes read into anonymous `mmap` + `MADV_HUGEPAGE` +
`mlock` buffers we own, instead of heap), the experiment ladder, and the last-resort fallback (override `dio` to
mmap with a WARN when a window is active — explicitly the maintainer's last choice, not the default).

---

## S3.7 — the load-mode A/B, first pass: not a buffer, not the fill path — the loss is in the RECURRENT-layer
## kernels.  **MEASUREMENT PAUSED pending r417** (`TODO` #401), because r417 moves exactly those kernels

This session took `HANDOVER-LOADMODE.md`'s ladder from the top.  It refuted the two cheapest candidates with
instruments that can see them, localised the loss with a kernel timeline — and then stopped, because r417
converts the recurrent GDN model from the delivery's snapshot engine to upstream's replay and will rewrite the
code the loss was localised to.  Re-measuring after that rebase costs two minutes; measuring against a tree that
is about to move does not.

Harness: `lm/probe.sh` (one arm + a `/proc`/sysfs sampler), `lm/rpsum.py` (a whole-trace bucket table),
`lm/decodewin.py` (a decode-window kernel aggregate), `lm/README.md`.

### The reproduction stands, on today's binary

`-lm` is the only variable; `prose12.txt` (63 015 tokens), `--kv-window 8192`, `-n 64`, one arm at a time:

| arm | run | decode |
|---|---|---:|
| `-lm mmap` | r1 / c / p / devin / replay | **24.7 / 24.5 / 24.6 / 24.3 / 24.6** |
| `-lm none` | r1 / c / p / devin / replay | **16.5 / 16.5 / 16.5 / 15.9 / 16.5** |
| either mode, `LLAMA_KV_STAGE=0` | measured this session | **15.3 / 15.3** |
| either mode, `--kv-window 0` | §S3.6 | 28.0 |

So §S3.6's table is intact and the stage-off control is mode-independent *measured by me*, not inherited.

### Two candidates excluded with instruments (not with a rate)

1. **The model buffers' placement — excluded, and this needed the fork's own switch.**  `-lm none` puts the
   input-layer tensors that the CLI keeps host-resident (682.03 MiB) in a `ROCm_Host` buffer where `-lm mmap`
   leaves them `CPU_Mapped` in the file mapping — the one *mechanical* difference a log diff finds.  With
   `LLAMA_DEVICE_INPUT=1` **both** modes report no host model buffer at all (only `ROCm0 = 16400.51 MiB`), so the
   two processes' buffers are identical: **24.3 vs 15.9, the split survives.**  A buffer placement is not the
   lever.
2. **The process's page fingerprint — excluded.**  `lm/probe.sh` samples `/proc/<pid>/status`,
   `/proc/<pid>/smaps_rollup` and the driver's `mem_info_gtt_used` / `mem_info_vram_used` every 2 s for a whole
   run.  At the same points the two arms are equal to the kilobyte: `RSS`, `VmLck`, `VmPin`, `AnonHugePages`
   (2 162 688 kB), `ShmemPmdMapped` (0), `VmSwap` (0), GTT (1.25 → 1.92 GB in the same steps), VRAM (18.3 GB).
   The `LLAMA_DEVICE_INPUT=1` arms are equal on **every** column including GTT.

### The stage's own path is identical to the byte, and the kernel DOES consume it in both modes

`-lv 4` census, same `-n 16` arm, `LLAMA_KV_STAGE_DEBUG=1` + `GGML_CUDA_FA_STAGE_PROBE=1`:

| line | `-lm mmap` | `-lm none` |
|---|---|---|
| `KV stage MIRROR` | slides 14, fills 448, 1792.00 MiB mirrored, 2112.00 MiB pinned, bad 0, faults 0 | **identical** |
| `KV stage RING` | 2 slot(s) of 156.00 MiB, staged 1855 of 1856, fills 1856 (120190.17 MiB), waits 3710 | **identical** |
| `FILL RATE under load` | 55.6 GB/s | 53.9 GB/s |
| `WAIT EXPOSURE` | 0.009 ms/staged launch | 0.006 ms |
| `fa-probe` dispatch + launch lines | MMA_F16, `Qne=[256,1,24,1]`, `Kne=[256,63232,4,1]`, `engage=1` | **identical** |

**And the poison arm, run correctly this time** (§S3.6's retraction 3 was the `getenv != nullptr` bug): the hook
now takes `atoi(e) != 0`, and `LLAMA_KV_STAGE_POISON=1` — destroy the slot's bytes *after* the fill — changes the
generated text **identically in both modes** (`109 chars sha=57c0cbc07a5b` → `38 chars sha=11f10cffbcf1`).  A
served-but-ignored stage is therefore excluded in the `none` mode too: the kernel reads the staged rows there.

### The only instrument that localised the loss: the decode-window kernel timeline

`rocprofv3 --kernel-trace --memory-copy-trace`, `-n 8`, both modes; the window starts at the first decode-shaped
FA dispatch (`flash_attn_ext_f16<256, 256, 4, 8, …> gx=128`, a different instantiation from prefill's).  Columns
are the sum of kernel durations over the whole 8-token decode:

| | `-lm mmap` | `-lm none` |
|---|---:|---:|
| decode window (8 tokens) | **354.3 ms** | **503.2 ms** |
| kernel-busy inside it | 307.8 ms (87 %) | 352.7 ms (70 %) |
| FA `flash_attn_ext_f16<…,4,8,…>` (n=128) | 33 336 µs | 32 224 µs |
| `mul_mat_vec_q_ksplit gx=557088` (n=575) | 88 455 | 94 137 |
| `mul_mat_vec_q_ksplit gx=40992` (n=688) | 53 522 | 50 884 |
| `rms_norm_q8_1_f32<1024>` (n=897) | 5 303 | **15 505** |
| `quantize_q8_1<float> gx=17408` (n=449) | < 1 448 | **8 511** |
| `gdn_conv_direct_kernel<true,128,true>` (n=381) | 1 448 | **7 234** |
| `ssm_gate_beta_fused_q8_0` (n=336) | 2 742 | **7 023** |
| `gated_delta_net_cuda<128,…>` (n=381) | 4 458 | **6 793** |
| `unary_gated_q8_1_norm_kernel` (n=336) | < 1 448 | **3 673** |
| `unary_gated_q8_1_op_kernel` (n=112) | < 1 448 | **3 477** |
| `unary_gated_op_kernel gx=17408` (n=175) | < 1 448 | **3 157** |
| H2D copies in the tail (3 131 each) | 1 940 ms | 1 938 ms |

Read it as two separate facts, and they are the whole finding:

1. **The attention path is untouched** — the FA kernel and every `mul_mat_vec_q` GEMM are within ±6 % with equal
   dispatch counts.  The stage is not making the attention read slower.
2. **The RECURRENT-layer kernels are 1.5–6.6× slower**, with *equal dispatch counts*: the GDN conv/gate/delta
   kernels and the q8_1 quantize/norm pair.  Plus **~150 ms of non-kernel time** inside the window (~19 ms/step)
   that the `mmap` arm does not have, while the copy-engine volume is identical (1 938 vs 1 940 ms).

A kernel that runs 6.6× longer with identical operands, identical grid and identical counts is not a scheduling
difference; it is reading slower memory.  The obvious next question — *which* memory, and is it ours or the
driver's — is not worth answering on a tree whose recurrent path is about to be replaced, which is why this
stopped here.

### The one arm that could have pre-empted r417, and why it is vacuous today

`LLAMA_RS_REPLAY=1` (DIAGNOSTIC §35) reads **24.6 / 16.5** — the same split — but it is **vacuous**: the same run
prints `llama_context: rs_replay = false`, because upstream's auto-enable rule needs `n_rs_seq > 0` and a plain
generation has one sequence.  So this pair says nothing about the snapshot engine, and it is recorded here so
nobody reads it as one.  The moment a speculator is in the arm (`n_rs_seq > 0`) the two engines become
distinguishable, and that is `--spec-type draft-mtp` work, i.e. after r417.

### PAUSED — what r417 (`TODO` #401) changes, and the re-measure order

r417 makes upstream's **replay** engine the live path for the recurrent GDN model instead of the delivery's
snapshot (rollback) engine.  The profiles above localise the load-mode loss to the GDN kernels and to ~19 ms/step
of gaps in the same layers, so r417 can move the result either way: it may remove the whole interaction, or it
may move it without removing it.  **Nothing else in this campaign should be measured until the rebase**, and the
order after it is:

1. Rebase `~/llama.cpp`'s `wip/adaptive-kv-stage` onto the r417 `rdna-boosts` tip, rebuild, and re-run the
   five-minute reproduction (`HANDOVER-LOADMODE.md` §1) — `mmap` and `none`, twice each.
2. If the split is **gone**: no adapter, no WARN, no delivery change — record it, and the fallback in
   `HANDOVER-LOADMODE.md` §5 is not needed.  Re-run the exactness arms (§6.2) in every mode, then the 3-GPU
   handoff.
3. If the split **persists**: repeat the decode-window profile.  If the GDN kernels are still the slow ones, the
   remaining candidates are (a) the recurrent/conv state's own backing (`ROCm RS buffer` 149.62 MiB, plus the
   `init_rotation` buffer) and (b) the cell rotation's traffic — and the maintainer's adapter proposal
   (`HANDOVER-LOADMODE.md` §4, non-mmap modes read into anon `mmap` + THP + `mlock` we own) applies to the
   *loader*, so it should be implemented and A/B'd, not reasoned about.
4. Keep the instruments honest: no `-lv` on a rate arm, `GGML_CUDA_DISABLE_GRAPHS=1` for any event-based timing
   (decode is captured), `atoi()` on every test hook, and a two-run ≤2 % pair before quoting a number
   (`s3/README.md`).

**→ Resumed on the r417 tree: §S3.8.**

---

## S3.8 — on r417 (the GDN replay engine) the split is UNCHANGED, and it is now a COPY-OVERLAP defect:
## the fills lose ~64 ms per 8 tokens of overlap with compute in a non-mmap process

r417 (`a4d80780`, `TODO` #401) deleted the delivery's snapshot rollback engine, `n_rs_batch` and the
`LLAMA_RS_REPLAY` A/B arm, so upstream's replay is the only engine.  §S3.7 stopped for exactly this rebase;
this section is the re-measurement.  Nothing here is a delivery change.

**The rebase was clean** (`git rebase --onto <r417 tip> <r412 tip> wip/adaptive-kv-stage`, 8 commits, no
conflict — the campaign's files and r417's hunks do not overlap), the r417 tip's tree matched
`release.json.tree` (`1d8d3901…`), and the build is the whole set.

### The split is unchanged, twice each

| arm (63 015 tokens, `--kv-window 8192`, `-n 64`) | run 1 | run 2 |
|---|---:|---:|
| `-lm mmap` | **24.7** | **24.7** |
| `-lm none` | **16.5** | **16.6** |

So the **load-mode interaction is not the rollback engine**, and the recurrent-kernel signature §S3.7 found
survives r417 unchanged (next table).  At ~21 k depth (`prose4.txt`) the same pair reads 29.0 vs 22.9
(**−21 %**), against −33 % at 63 k: the penalty grows with the spill it has to copy.

### The 2x2 that puts the whole effect inside the stage path

`rocprofv3 --kernel-trace`, `-n 8`, decode window = from the first decode-shaped FA dispatch:

| arm | window | kernel busy | gaps ≥20 µs | rate |
|---|---:|---:|---:|---:|
| `-lm mmap`, stage **off** | 539.8 ms | 512.6 ms | 7 (2.9 ms) | 14.9 |
| `-lm none`, stage **off** | 539.7 ms | 512.6 ms | 7 (2.9 ms) | 14.9 |
| `-lm mmap`, staged | 353.3 ms | 308.0 ms | 7 (3.0 ms) | 22.8 |
| `-lm none`, staged | 499.2 ms | 350.6 ms | **2681 (108.3 ms)** | 16.1 |

With the stage **off** the two load modes are the same run to within 0.1 ms.  Everything the load mode does
happens *through* the stage.

And `LLAMA_KV_STAGE_NO_SERVE=1` (the fills run, the launcher is never served) isolates the copy from the read:

| arm | stage off | fills only (`NO_SERVE`) | fills + serve |
|---|---:|---:|---:|
| `-lm mmap` | 14.9 | 13.9 | 24.7 |
| `-lm none` | 14.9 | **11.0** | 16.5 |

So the fills alone cost **7 %** of step time in `mmap` and **35 %** in `none`.  That is the defect: not the
serve, not the attention read — the copy engine's fills.

### The measurement that names it: the copy engine stops OVERLAPPING

Same traces, `lm/overlap.py` (union of the copy intervals, union of the kernel intervals, and their
intersection inside the decode window):

| | `-lm mmap` | `-lm none` |
|---|---:|---:|
| copy-engine busy (union) | 269.86 ms | **269.94 ms** |
| kernel busy (union) | 307.36 ms | 348.48 ms |
| copy time HIDDEN behind compute | 233.62 ms (**86.6 %**) | 169.38 ms (**62.7 %**) |
| copy time EXPOSED | 36.2 ms | **100.6 ms** |

Identical copy volume, identical copy duration, half the overlap.  And the exposure accounts for the whole
window difference once the kernel time is added: **+64 ms exposed copy + 41 ms kernel = 105 ms of the 146 ms
gap** (the rest is the gaps inside the kernel sequence).

The per-kernel detail from §S3.7 is unchanged on r417 (decode window, equal dispatch counts): FA
`flash_attn_ext_f16<…,4,8,…>` 33.0 vs 32.5 ms and every `mul_mat_vec_q_ksplit` within ±6 %, while
`rms_norm_q8_1` 5.35 → 16.01 ms, `quantize_q8_1` <1.5 → 8.03, `gdn_conv_direct` 1.51 → 5.66,
`ssm_gate_beta_fused` 2.83 → 6.42, `gated_delta_net` 4.61 → 6.95, `unary_gated_q8_1_{norm,op}` <1.5 → 4.43 /
3.54.  The 2681 holes are uniform across the window (~12 ms per 40 ms bucket) and are ~40 µs each, twice the
~6 µs the `mmap` arm shows between the same kernels.

The **HIP API trace says the code path is the same call for call** (56 969 calls in both windows, equal counts
of `hipLaunchKernel` 7181, `hipMemcpyAsync` 263/264, `hipStreamWaitEvent` 282, `hipMemUnmap` 575,
`hipStreamSynchronize` 71) — the only differences are in the *durations* of blocking calls, which are
downstream of the GPU being slower (`hipStreamSynchronize` 267 → 414 ms, `hipHostFree` 13 → 58 ms).

### Candidates excluded this pass (each with the arm that excludes it)

| candidate | the arm | result |
|---|---|---|
| the mirror's registration kind: GUP/userptr BO vs driver host pool (rocm #14771) | **new arm `LLAMA_KV_STAGE_HOSTALLOC=1`** — `cudaMallocHost` for the mirror instead of `mmap` + `MADV_HUGEPAGE` + `cudaHostRegister` | **no change: 24.6 / 16.5.**  Non-vacuous: the arm reports `AnonHugePages` 0 and `VmLck` 0 (both 2 162 688 kB at the default) while RSS, GTT and VRAM are unchanged |
| the load mode by itself (any host-page provenance effect without the stage) | the stage-off 2x2 above | **excluded**: 539.8 vs 539.7 ms, 7 gaps each |
| the attention read and the FA kernel family | the per-kernel table | **excluded**: within ±6 %, equal counts |
| KFD queue-eviction figures (rocm #12528's `evicted_ms`) | `/sys/kernel/debug/kfd/proc/<pid>/`, sampled every 2 s **during** a run (`lm/kfdstat.sh`, sudo) | **not exposed on this kernel**: the per-process dir contains only `pasid_*` files with a queue id, so `evicted_ms` stays unmeasurable here |
| the fill's rate, size, count, and the wait exposure | §S3.7's instruments, re-read on r417 | unchanged (`fills 1856`, 55.6 vs 53.9 GB/s, 0.009 vs 0.006 ms) |

### Where this leaves the campaign

The defect is now precisely: **a copy-engine fill loses about half of its overlap with compute when the
process did not mmap-load the model**, and the small recurrent/quantize kernels that run alongside it inflate
3–6×.  The next two candidates, in the order I would spend the time:

1. **The driver-level trace the handover's ladder still owes** (`HANDOVER-LOADMODE.md` experiment 1's tool):
   `strace -f -e trace=ioctl` over the decode window in both modes, diffed by ioctl.  The HIP API set is
   identical, so if the difference exists at all below it, it is in the kernel driver's submission/eviction
   path — and that is where a *mechanism* rather than a correlation would come from.
2. **The maintainer's loader adapter** (`HANDOVER-LOADMODE.md` §4: non-mmap modes read into anonymous
   `mmap` + `MADV_HUGEPAGE` + `mlock` buffers we own).  Two of its premises are already refuted — the model
   buffers' placement (`LLAMA_DEVICE_INPUT=1`) and the process page fingerprint are excluded — so it should be
   A/B'd as the maintainer's own decision point, not assumed to be the fix.

Both are wip work; neither changes `patches/`, `release.json` or a default.  The fallback (override `dio`/
`none`/`mlock` to mmap with one WARN when a window is active) remains the maintainer's last resort and is
still *not* taken.

---

## S3.9 — SOLVED: the maintainer's adapter.  Every `--load-mode` reads 24.7 t/s, and the copy overlap comes
## back (86.5 %), so the whole `--load-mode` × stage interaction was the LOADER's host staging, not the ring

The maintainer's proposal from the outset (`HANDOVER-LOADMODE.md` §4) was: a non-mmap mode should read the
weights into buffers **we** own — anonymous `mmap` + `MADV_HUGEPAGE` + `mlock`, page-aligned, which `O_DIRECT`
needs anyway — instead of the two shapes the loader uses today (a per-tensor `malloc`'d staging buffer, and the
driver's `hipHostMalloc` upload ring).  It is 40 lines in `src/llama-model-loader.cpp` as
`LLAMA_LOAD_ANON_MLOCK=1`, and it is the fix.  **It should have been built first**; §S3.7/§S3.8's two passes
excluded the two *premises* it might have rested on and localised the loss, but the arm that settles it cost
twenty minutes, and the campaign spent the time on measurements instead.

### The matrix (63 015 tokens, `--kv-window 8192`, `-n 64`, one arm at a time, two runs where marked)

| `--load-mode` | family | without the adapter | with `LLAMA_LOAD_ANON_MLOCK=1` |
|---|---|---:|---:|
| `auto` | mmap | 24.7 | **24.7** |
| `mmap` | mmap | 24.7 / 24.7 | **24.7** |
| `mmap+mlock` | mmap | 24.7 | **24.7** |
| `buffered` | mmap (mapped master) | 24.7 | **24.7** |
| `mlock` | no mmap | 16.5 | **24.7** |
| `none` | no mmap | 16.5 / 16.6 | **24.7 / 24.7** |
| `dio` | no mmap | 16.5 | **24.7 / 24.7** |

So the split was never a property of `--load-mode` as such: it was **the loader's host staging**, and it happens
to be absent in the modes that map the GGUF.  §S3.8's "the load mode does nothing without the stage" and "the
process fingerprint is identical" both remain true — the difference was one allocation shape below both.

### Exactness: one text, everywhere, and it matches the pre-arm tree

Same seed, `--kv-window 8192`, `-n 64`: `262 chars sha=d9abefe5f103` in **all seven** arms above, in the staged
`mmap`/`none` arms of the pre-arm tree, and in the `LLAMA_KV_STAGE=0` control.  A loader change alters which
bytes are read from disk, so this is the arm that says it did not alter a byte of the model.

### The mechanism, confirmed at the engine level (`lm/overlap.py`, decode window, `-n 8`)

| | `none`, before | `none`, with the adapter | `mmap` |
|---|---:|---:|---:|
| copy busy (union) | 269.94 ms | 269.80 ms | 240.30 ms |
| kernel busy (union) | 348.48 ms | **307.52 ms** | 274.57 ms |
| copy time hidden behind compute | 62.7 % | **86.5 %** | 86.4 % |

The `none` arm now has the *same* overlap fraction as the `mmap` arm and the same kernel-busy shape: the fills
are hidden again, the 2681 holes and the 3–6× recurrent-kernel inflation are gone.

### What is NOT yet established (do not over-generalise yet)

1. **The arm currently drops the async-upload ring** (it needs a device-accessible pinned buffer, i.e. the
   driver's pool, which is what we are avoiding), so what is proven is *"own the pages, upload synchronously"*.
   The delivery-quality shape is *"own the pages AND keep the async upload"* — allocate the ring from anon+THP+
   `mlock` and register it — and that is **untested**.  It is the one experiment that decides how far this
   generalises: if registering our own pages keeps the decode healthy, the unified-allocator model holds (any
   disk→RAM transport, one H2D/D2H behaviour); if it does not, the poison is the driver-pool pinned allocation
   itself, which is a sharper and much more invasive finding (it would implicate every `hipHostMalloc` in the
   process — though `LLAMA_DEVICE_INPUT=1` already showed the model's `ROCm_Host` tensors are not enough on
   their own).
2. **We know the lever, not the cause** — no driver counter on this box names it (§S3.8: the KFD per-process
   dir exposes only `pasid_*`), and every API/ioctl call count is identical, so the cause is below that line.
3. The load-time cost of the arm is unmeasured (it gives up the async upload's overlap on a 17.5 GB read).

### If it generalises, the distilled campaign is three items

1. **One host allocation policy** for weight-side memory: anon `mmap` + `MADV_HUGEPAGE` + `mlock`, page-aligned,
   owned by us — used by the loader's staging path (this change).  Then, as separate decisions with their own
   gates: the **lazy reader's** on-demand tables (`--lazy-mode`), and the ring/transport users that today take
   the driver's pool.  The **KV spill** already allocates its own way (`cuMemCreate(HOST)`) and the host-expert
   pool already uses `thp` (`pool_mmap_thp_alloc`), so the drift is smaller than it looks: the loader is the
   remaining odd one out.
2. **The ring/prefetch** (this campaign's S2 mechanism) stays as it is — it was never the defect.
3. **The `--load-mode` surface** stops being a *transport* switch that also changes H2D behaviour: it selects
   only how bytes come off disk, and that is what the mode names already claim.

This is a **block `0012` (loader) amendment**, and a block-boundary decision is the maintainer's, not a gate
outcome — so it is asked, not taken.

---

## S4 — THE MULTI-GPU BOX: 2 and 3 devices, layer AND tensor splits  (2026-12-04)

**Reading rule for the dense 27B (the maintainer's ruling, 2026-12-04): `-ub`/`-b` 1024, never more.**  The
`-ub/-b 4096` in the arms below is `s3/README.md`'s **Flash-Next** prefill pin, not a 27B one — on this model a
wider ubatch buys nothing and only eats VRAM.  The decode figures below are VRAM/link bound and stand; a 27B arm
run from here uses 1024.

The handover's §2 arms, run on the 3x R9700 box (the campaign had only ever run on one).  Harness
[`gpu-multi/`](gpu-multi/README.md) — `arm.sh` (one arm, one process, the six pins of `s3/README.md` plus an
explicit device set and `--split-mode`) and `build.sh` (**fail loudly**: a build piped into `grep` reports
`grep`'s status, and that ran an arm on a stale binary once).  Model: `Qwen3.8-27B-UD-Q4_K_XL` (the campaign's
own dense model), 63 015-token prompt, `-ub/-b 4096`, `-c 131072`, `-n 64`, greedy, `-lm mmap`.

### The box is NOT symmetric, and that is the first thing to say

| | dev 0 | dev 1 | dev 2 |
|---|---|---|---|
| physical link | PCIe 5.0 **x8** (x16 bifurcation with dev 2) | PCIe 5.0 **x4** (M.2 riser) | PCIe 5.0 **x8** |
| H2D alone (`gpu-multi/hipmulti-h2d.cpp`, new) | 28.7 GB/s | **14.5 GB/s** | 28.7 GB/s |
| H2D with all three filling | 23.5 | 14.5 (never moves: at its ceiling) | 23.4 |

`LnkSta` reports x16 for all three; the achievable rate is the physical one.  Aggregate: 57.3 GB/s for 0+2, 61.4
for all three — **adding the x4 card to the x8 pair buys +4 GB/s while taking 5 from each of the others**.  The
1-GPU box's 54.6 GB/s fill is that card's x16 link; this box's 28.7 is x8, which is why every link-bound number
here lands at 0.6-0.68x of the §S3.4 record (resident 27.6 vs 28.0 = 0.99; `STAGE=0` 10.4 vs 15.3 = 0.68; staged
15.1 vs 24.7 = 0.61).  The §S3.9 load-mode interaction reproduces with the same factor (`mmap` 14.3 =
`mmap`+`LLAMA_LOAD_ANON_MLOCK` 14.3; `-lm dio` **9.4**; `dio`+the adapter 14.3 — 0.66, against the 1-GPU box's
0.67), so `mmap` is the adapted-equivalent path here and the loader is not the limiter.

### Three defects the multi-device arms found (all fixed; the first two are why it could not run at all)

1. **Both diagnostic event sets were PROCESS-GLOBAL**, i.e. created on whichever device reached them first and
   then recorded on another device's stream: `ROCm error: invalid resource handle` in `ggml_cuda_kv_stage_fill`
   (the fill-rate samples, at 0.14 s) and again in `ggml_cuda_kv_stage_begin` (the wait-exposure samples, under
   `GGML_CUDA_FA_STAGE_PROBE=1`).  **Every >=2-device staged run aborted.**  Both are now `[device][sample]` and
   created only under the diagnostic that reads them.
2. **The per-cache layer registry had to be per REGION.**  `g_kv_stage_caches` was keyed by the cache alone, so in
   a layer split both devices declared into one entry and the second child erased the first's pointers (`c.k[j] !=
   k_data` -> erase+replace): **44 of 176 launches declined** and the stage measured 11.0 t/s instead of 12.5 (2
   devices) / 8.9 instead of 11.8 (3, `-ts 2,1,2`).  Keyed by `(cache, region)` now: `staged 175 of 176`, declines 1.
3. **The tensor-split "decline" of DESIGN §6.2 was DEAD CODE.**  `ggml_backend_dev_is_meta(buft->device)` is false
   because a Meta buffer *type* carries no device, so the branch never ran; what the record credited to it was the
   range resolver failing on the Meta VA (`declare 336 / 0 ok`).  The predicate is `ggml_backend_buffer_is_meta`.

### The matrix (decode t/s; **text `sha=b9fb42a81e6f` in every arm**)

| config | resident (W 0) | windowed staged | windowed `LLAMA_KV_STAGE=0` |
|---|---:|---:|---:|
| 1 GPU (layer) | 27.6 | **15.1** | 10.4 |
| 2 GPU 0,2 (layer) | 23.0 | 12.5 | 9.4 |
| 3 GPU (layer, `-ts 2,1,2`) | 21.9 | 11.8 | 7.8 |
| 2 GPU 0,2 (tensor) | 42.3 | 18.4 in place / 15.7 fan-out | 18.4 |
| 3 GPU (tensor, even) | **50.3** | 14.8 in place / 14.1 fan-out | — |
| 3 GPU (tensor, `-ts 2,1,2`) | 46.2 | 17.4 in place / 14.1 fan-out | — |

* **A layer split is a serial chain and it LOSSES with device count**: resident 27.6 -> 17.2 -> 15.9, prefill flat
  (1 002 / 1 006 / 1 008 t/s), and the boot log says why the hops are not free — *"the driver refused peer access
  ... copies between those two devices stage through host memory"*.  ~11-22 ms per hop.
* **`-ts` is mode-dependent**: a resident tensor split wants an EVEN share (50.3 vs 46.2 — the step is the largest
  share) and a windowed one wants the bandwidth-proportional **`2:1:2`** (17.4 vs 14.8).  On the layer split the
  same ratio is worth +18…+33 % on the link-bound arms and nothing on resident.
* **For a windowed KV on this box, devices 0,2 is the configuration**; the x4 card is a net loss (2 gT 18.5 ->
  3 gT 14.8, or 17.4 with `-ts 2,1,2`).
* The best absolute numbers here are **resident** ones (3 devices tensor 50.3), which is the answer to "use the
  extra VRAM": a 27B at 131 k with a q8_0 KV needs 4.3 GiB, which three cards have — the window is a
  small-VRAM mechanism, and its cost is a *transport* cost, not a KV cost.

### The tensor-split fan-out: built, EXACT, and a measured LOSS (opt-in `LLAMA_KV_STAGE_META=1`)

Per child, the stage now engages (`declare 336 / 672 ok`, `begin 1056 / 0 declined`, `RING: 2 slot(s) of 60.00 MiB,
staged 463 of 464`, `bad 0` under `LLAMA_KV_STAGE_VERIFY=1`, text identical).  It is **not** a win:

| 2 devices (0,2) tensor, 63 k | decode |
|---|---:|
| windowed, stage declined (in-place read) | **18.4** (18.5 at exactly `STAGE=0`) |
| windowed, stage engaging | **15.7 (−15 %)** |
| 3 devices tensor | 14.8 vs 14.1 |
| 136 k, 2 devices | 10.0 vs 10.0 (wash) |

The reason is measured, not inferred: under a tensor split the KV is row-split, so a spilled cell is read **in
place on every card concurrently** (the window's own warning prints ~19.9 / 11.9 / 20.5 GB/s per device, "read in
parallel"), and that read already overlaps the kernel that consumes it.  The per-child fill re-copies the same
bytes through each child's copy engine out of the same host budget and adds a stream wait — a second consumer for
nothing.  **Graph capture is not the cause** (`STAGE=0 GGML_CUDA_DISABLE_GRAPHS=1` = 18.5 = with graphs).

Two things learned on the way there, both needed for any future attempt:
* a Meta KV's per-graph K/V **views are unallocated at declare time** (`k->data = 0x2000…`, `k->buffer = NULL`),
  so the children cannot be taken from them; the `view_src` **root** (the cache tensor) is allocated and is what
  `ggml_backend_meta_buffer_simple_tensor()` is keyed on — and the view must start at the root's origin, else it
  declines (loudly, once).  `ggml_backend_meta_buffer_n_bufs()` is now exported for the bound.
* a **declined** stage still builds and maintains the mirror: 1 344 MiB pinned per device plus 224 mirror fills
  per run, read by nobody.  It should be declined together with the ring.

### Flash-Next at 2 and 3 devices — decode solid, prefill NOT readable

See `gpu-multi/README.md` for the table.  In short: tensor split is the only mode that scales on the QSA shape
(decode 44.7 -> 53.2 -> 54.2), a layer split loses (27.6 at 2 devices), the window costs −8.7 % at 1 GPU but
−15.4 % / −18…−21 % on 2 / 3 devices under tensor split (**open: why, when the read is now parallel per card**),
and the same 3-device tensor + window prefill reads **576.7 / 2 585.4 / 1 815.2 t/s on three runs with identical
text** — not quotable, and not the §S3 transport flip (that config prints no `transport: fill` at all, because the
expert cache holds the whole 40 925 MiB set at 100 % residency).  Next instrument: `lm/probe.sh`.

### Still owed

`scripts/gate-prefill-logits.sh --ab "LLAMA_KV_STAGE=0"` at one multi-device point; `gate-kv-residency.sh`;
`check-gpu-faults.sh` over every quoted log; the Flash-Next arms 3-6 of `HANDOVER-3GPU.md` (resident-experts,
host-experts, window+pool, the 1 M-cell ceiling pair) once the prefill instability is settled; and the
`DIAGNOSTIC.md` §17.0 rows only when the mechanism lands in the delivery.

### Why the tensor-split fan-out loses: transport wins, system loses (measured, `gpu-multi/README.md`)

`rocprofv3` on both arms (dense 27B, `-n 64`, 63 k, 2 devices tensor, steady-state 1 s window): the FA decode kernel
goes **2.052 -> 0.190 ms per launch (10.8x faster)** — the stage does its job — while the all-reduce kernel goes
0.0113 -> 0.0555 ms (5x), `mul_mat_vec_q_ksplit` 1.4x, small norm/quantize kernels appear, and 145 ms/s of fill is
exposed.  Net **-12..-15 %**.  (The traces themselves — the last 2.0 s of each run, gzipped, with each run's
exact command line — are [`gpu-multi/logs/`](gpu-multi/logs/README.md); the prefill part was never quoted.)  **All five all-reduce arms (default / `nccl` / `ce` / `hybrid` / `q8ce`) give the same
pair** (in-place 17.8-18.4, staged 15.3-15.7), so the AR is exonerated; **ring depth (2/4/8 slots), a truly pinned
mirror (`HOSTALLOC`) and the registered alias change nothing**, and graph capture is declined in *both* arms.  The
signature is §S3.7/§S3.8's (small kernels inflated with equal dispatch counts while the copy engine runs), cause
still unnamed on this box (rocm #12528's `evicted_ms` is unreadable).  The untried lever is a **device-pull fill**
(a copy kernel reading the pinned mirror on the compute stream, no SDMA) — the only variant that matches how the
*winning* arms move their bytes.

### D1 decided: the loader adapter is implied by a WINDOWED run (maintainer, 2026-12-04)

The stage's transport win is measured away under a non-mapped load mode (§S3.9), so shipping the stage without the
loader arm would ship a trap.  The decision: `common_init_from_params()` now sets `LLAMA_LOAD_ANON_MLOCK=1` when a
window is requested (`--kv-window != 0`, or the deprecated `LLAMA_KV_RESIDENT_CELLS` alias) **and only then**, via
the portable `common_set_env`, never overriding an explicit value.  A non-windowed run sets nothing, so the loader
is byte-for-byte today's and the wider host-allocation policy stays with `wip/host-memory-unification/` (opened,
assessed, **not** activated by this).

Measured, 27B 1 GPU layer, `-lm dio`, W 8192, `-n 64`: **no env 15.1 t/s** (the mapped rate; `dio` alone 10.8,
9.4 on the pre-change build), `LLAMA_LOAD_ANON_MLOCK=0` **10.8**, `--kv-window 0` 27.7 with **no** anon-mlock line
in the loader (the scope's non-vacuity check, `-lv 5`).  Flash-Next at `-n 2000`: 40.7 with the default, 40.7
forced off — neutral on the shape where the stage is inert.  Text identical in every arm.
