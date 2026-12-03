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

`wip/adaptive-kv-stream-comparison/overlapped-kv-stage.patch` — S0 + S1 + S2 squashed, cut against
`release.json`'s tree at the r412 tip:

| | |
|---|---|
| patch | `overlapped-kv-stage.patch` (regenerate after any fork change: `git -C ~/llama.cpp diff 7a1ca31e1 HEAD`) |
| sha256 | `ff794ae8216d8afc…` — **re-read the file and re-state it whenever the patch is regenerated** (the table is a snapshot, the file is the truth) |
| applies to | `release.json` `.base` + the default apply (fork tip `7a1ca31e1`, tree `6621312e37`) |
| produces | the fork branch's HEAD tree `311002fe9ba28b5060709df023e071b6fcc4b1af` (see the note below) |
| size | 14 files, +1 303 / −23 |
| fork branch | `wip/adaptive-kv-stage`, four commits `1e8467e99` … `21cafc214` |

```bash
# on the other box
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout <release.json .base>
bash ~/llama-cpp-rdna-boosts/scripts/apply-all.sh .            # the 19 default blocks
git apply <this repo>/wip/adaptive-kv-stream-comparison/overlapped-kv-stage.patch
~/bin/build-llama-rocm
git diff --stat                                               # expect 14 files, +1303 / -23
```

Verified here with `git apply --check` on a clean export of the base: **applies cleanly**.  A tree-hash
comparison must use a real checkout (`git worktree add`), not a `git archive` export: archive honours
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

### What this does to the phase plan

* **S3 as chartered is not worth building.**  Its target was the 30-33 % the window appeared to cost; the real
  number is 0-3 %, and the honest upper bound for any staged-convert work is the **−2.2 %** the dense 27B pays at
  63 k with a 1.78 GiB spill (`S0` table: 1044.0 vs 1067.2) — which is what the arithmetic predicts (a 63 k
  prefill with 512-token ubatches reads the spilled prefix ~120 times: ~43 GB at the 22 GB/s in-place rate =
  ~2 s of a ~75 s prefill).  A staged convert would chase a ≤2 % term while the transport flip is worth 30 %.
* **The finding belongs to block 09**, not block 14: `sched_stage_exposure_decides` picks `STAGE` on this box at a
  ratio of 1.94-2.00 where staging measures **656-668 t/s against the gather's 829-869** (−22 % at 63 k, −30 % at
  21 k, −43 % at 5.2 k).  Also measured: on the resident (no-window) 5.2 k arm `GGML_SCHED_STAGE_SELECT=0` reads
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
cd wip/adaptive-kv-stream-comparison/s3 && P1=~/.cache/rdna-boosts/s3prompts/prose1.txt
CTX=8192 WINDOW=0    ./run.sh fn-W0-resident $P1 8
CTX=8192 WINDOW=4096 ./run.sh fn-W4096-tinyspill $P1 8          # the 'penalty'
CTX=8192 WINDOW=0    GGML_SCHED_STAGE_SELECT=0 ./run.sh fn-W0-gather $P1 8
CTX=8192 WINDOW=4096 GGML_SCHED_STAGE_SELECT=0 ./run.sh fn-W4096-gather $P1 8   # penalty gone
CTX=8192 WINDOW=0    GGML_SCHED_STAGE_FILL_RATIO=10 ./run.sh fn-W0-stage $P1 8
# and the decision itself, per wide graph:
CTX=8192 WINDOW=4096 RATE_LV='-lv 4' ./run.sh fn-W4096-lv4 $P1 8   # grep 'transport: fill'
```
