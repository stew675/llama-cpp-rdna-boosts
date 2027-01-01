# Greedy purity — the rulebook

**What this is.**  The delivery's purity contract: one entry per finding, in one shape -- the claim, the
**rule** a change must satisfy, the **numbers** that back it, and **where the record lives**.  Read the entry
for the `§` you are about to touch, and read the invariants below before shipping anything that changes a
decode or prefill kernel.

**Where the rest is.**  This file is the *current state* of every purity rule: correct an entry in place,
tagged with the revision that changed it.  The dated narrative -- how a finding was made, which instruments
failed, which false trails were ruled out -- is in `WORKLOG.md` and the `benchmarks/` record the entry names,
and in [`archive/docs/GREEDY-PURITY-FINDINGS.md`](archive/docs/GREEDY-PURITY-FINDINGS.md), which holds the
pre-r100 narratives (`§§1-42`) **and** the verbatim pre-compression text of every entry that carries a
`*Narrative:*` pointer (`§§11-76`, its "Part 2").  Section numbers are **stable** -- dozens of docs cite them
-- so they are never renumbered; a new finding appends and takes the next number, and an entry whose evidence
is worth keeping moves it to that archive under its own number rather than growing the rulebook.

> **Block numbering -- resolve a number before you act on it.**  A block was a *feature grouping* until
> r382 and is a **LAYER** since r383, and the numbers moved with it, so a bare number is not enough.  Three
> schemes appear below, and every reference is written in the one in force when its entry was written.
>
> * **r383 onward (current).**  Use it for all new text and for every *prescriptive* pointer (where a knob,
>   a kernel or a gate lives today): 20 official layer blocks `0000`-`0019` plus the temporary **`0300`**
>   and **`0301`** (Qwen4, r420); `optional/` is empty at r535 (`0100` two-lane prefill is block `0019`;
>   `0101` mixed K/V cache types is block `0004`).  Entries written
>   since r383 use it -- §114's block `0004` is the FA family layer, §115's block `0012` the
>   model/loader/graph seams layer.
> * **r288 .. r382** (a block is still a feature group; `00`-`16` + `0300`).  This is the numbering nearly
>   every dated entry uses.  Coarse map to today's layers -- the authoritative statement is
>   `archive/docs/patch-notes-history.md` -> *The r382 feature-block notes*, plus each layer section's
>   provenance column in `patches/README.md`: `00` -> `0000`/`0001`/`0012`, `01` -> `0002`, `02` -> `0013`,
>   `03` -> `0005`, `04`/`05` -> `0004`, `06` -> `0006`, `07` -> `0003`, `08` -> `0007`, `09` -> `0008`,
>   `10` -> `0001`/`0011`, `11` -> `0010`, `12` -> `0008`/`0012`, `13` -> `0013`, `14` -> `0014`,
>   `15` -> `0008`/`0015`, `16` -> `0016`, `17` -> `0009`, `0300` -> `0300`.
> * **Before r288.**  The r288 re-org mapped the r287 numbering (`0014` relaxed-tensor -> **`0300`**,
>   `0015` streamed KV -> **`0014`**, `0016` UMA GTT expert store -> **`0015`**, `0017` mixed K/V ->
>   **optional `0101`**; `WORKLOG.md` r288), so an entry that says "block 15 Goal B" means the streamed KV
>   and "block 16" the UMA GTT store.  Entries written before 2026-10-13 use the **pre-V2.0 16-block**
>   numbering ("block 10" = the k-quant/VDR umbrella, today's `0003`; "block 13" = fused MoE/`mmvq`,
>   today's `0006`; "block 14" = qwen4exp, today's `0010`; "block 15" = the campaign remainder, today's
>   `0008`/`0012`), and r109 split the old block 10 into block 10 = infrastructure and block 11 = qwen4exp.
>
> **"Block 17" has had four referents -- name the thing, never the number alone.**  Optional **`0101`**, the
> mixed K/V cache types (block 17 from r287 until r288); **the two-arm server** (block `0017` from r346 to
> r351, WITHDRAWN from the delivery at r352 and now frozen in `archive/work/prefill-decode-arms/artifact-r382/`,
> never applied); the
> **TQ1_0/TQ2_0 ternary path** (block 17 from r356 to r382, layer `0009` since r383, contributor PR #358);
> and today's `0017`, the CLI/args surface.  Prefer "the two-arm server", "the TQ block" and "the CLI/args
> layer".
>
> **Dated entries keep the block number they were written with** (the numbers are stable so the citations
> resolve).  A **record** pointer that names a block note written before r383 points into
> `archive/docs/patch-notes-history.md`'s r382-numbered block sections, which is where those per-feature
> notes live since the r383 restructure -- `patches/README.md` carries the layer sections only.  §39/§40
> appear twice in the original numbering and §87 twice in the r269/r270 pair; the *later* entry of each pair
> is labelled with a `b` suffix here, so the r269 per-device MMQ guard is **§87** and the r270 residency-fill
> entry is **§87b**.

## The invariants (everything below is evidence for these)

1. **Inside the decode/verify band, one arm — chosen from the `n_tokens` band and `n_kv`, never from the
   exact width, `n_kv` alone, or `n_tokens == 1`.**  A W=1 decode and a W=(`--spec-draft-n-max` + 1)
   verify of the same state must take the same kernels (§§11, 13-17, 25, 26, 32).  The one *measured*
   exception is a band arm gated on a **work** estimate of the padded used KV extent (§§96-99): it is pure
   between crossings and impure AT one, so it may not be called pure, the family is pinned where a run must
   be stable, and the KV *split* itself stays a run constant.  Every other width- or used-length-keyed
   selection is still the defect this invariant names.
2. **A batch you can roll back into must be written by the kernel whose snapshots you read** — the
   rollback bound is a purity bound, not a tuning knob, and it is derived from the widest enabled
   speculator, not from the snapshot depth (§27).
3. **Same real-number result, different rounding order.**  The k-quant/fused-MoE numerics changes are
   exactly that; stock is the reference *standard*, not the mathematically special order (§§1-9).
4. **A newly enabled KV type / op argument / fusion is a new kernel family** and needs the full band
   sweep, the text gate, the oracle and the perplexity comparison (§§20-22, 29).
5. **Purity outranks raw non-MTP throughput**: land bit-identical decode/verify even at a few percent of
   the widest verify batch, record the delta, then repay it structurally (§§19, 24).
6. **Use the instrument that can see the defect**: the raw-logit width probe for boundaries, a CPU
   reference or the dense-masked path for a fused tensor op, random text for a causal leak, and an
   *executed-graph* dump when a chain looks dead (§§11, 21, 23).
7. **A prefill-logit shift is a purity failure even when decode is clean.**  Same-seed text and MTP
   sample the decode distribution *from the post-prefill state* and cannot see a uniform prefill shift;
   run the prefill-logit KLD gate (`benchmarks/prefill-logit-methodology.md`) before shipping a prefill
   kernel.  Issue #113: the default-on BF16 chunked GDN passed coherence at mean KLD 0.03.
8. **A shape-scoped launch parameter must be forwarded to every kernel that reproduces that launch.**
   `nwarps` / `rows_per_block` / VDR are width-uniform only if the fused single-token kernels that
   replace a dense weight launch call the same selector (§19 addendum, §39).
9. **A split the op cannot serve locally must be rejected, never approximated.**  The Meta backend may
   accept a split only when no device **straddles the reduction** (empty-or-whole per device): a per-row
   op over whole rows, a rotation `mul_mat` over a whole contraction, and a flash-attention K/V slice that
   is whole on one device.  The straddling case must stay a hard refusal with a message saying it needs a
   cross-device reduction (§45).
10. **A device-side fast path for a host readback is pure only while the state it replaces the readback
    with is fresh.**  When a synchronized readback is removed in favour of a device map (or any cached
    residency state), every mutation of that state must invalidate the map -- a stale entry selects the
    wrong data and produces fluent wrong output, not a crash -- and the policy that consumes the state may
    only ever change *what is admitted*, never an address (`§82`, r203).
11. **A cross-start comparison is only a purity measurement if the external solution selection is pinned.**
   On ROCm before the `rocm-libraries` fix, hipBLASLt picks its solution for an untuned FP32 GEMM size in
   heap order — a **per-process-start** lottery (§44).  Compare fresh-process arms with
   `ROCBLAS_USE_HIPBLASLT=0`, and attribute a per-start difference to the library before blaming a kernel,
   a graph or a cache: every graph/capture arm of the r100 MTP hunt was this lottery (§44).

## Index

*status*: **doctrine** = read before shipping · **current** = live state · **fix** = closed finding.

| § | claim | status |
|---|---|---|
| **§1** | the k-quant VDR work computes the same real-number result through a different fp32 addition order | doctrine |
| **§2** | the two mechanisms: VDR constants + the RDNA3_5 parameter table | doctrine |
| **§3** | the dot products are exact; only the fp32 accumulation can round, and the cross-thread tree is identical | doctrine |
| **§4** | VDR changes *which* partials feed which leaves (and does not add rounding events) | doctrine |
| **§5** | "bit-identical to stock" is a reproducibility requirement, not a correctness one | doctrine |
| **§6** | speculative verify runs the same kernels on a wider batch, so the variance composes orthogonally | doctrine |
| **§7** | measured magnitude: max logit diff 0.184, PPL identical | current |
| **§8** | practical guidance: how to reproduce stock bits, and how to A/B | doctrine |
| **§9** | the fused-MoE `mmvq` rewrite is a **second** decode-numerics source | doctrine |
| **§10** | block 00 makes the verify width irrelevant on the small-batch FA path | doctrine |
| **§11** | the guarantee is `n_max <= 7`; the causes are one fixed AR dispatch and one deliberate kernel switch, and since r95 the RDNA3_0 band takes the same fusions | current |
| **§12** | the guarantee depends on the KV-cache type | fix + trade |
| **§13** | qwen4exp's hyper-connection band is `1 <= nt <= 8` | fix |
| **§14** | F1: the FA chooser spanned VEC and TILE inside the band — one family now | fix |
| **§15** | F2: upstream's per-type mmvq caps were numeric boundaries inside the band | fix |
| **§16** | cause 3: the QSA dense decode arm was `n_tokens == 1` | fix |
| **§17** | the MoE shared-expert epilogue is token-generic with `nwarps` pinned | fix |
| **§18** | the QSA sparse gfx1151 width-dependences did not reproduce; the residuals were two other findings | fix |
| **§19** | purity first: a correctness fix may cost a few percent — land it, record it, repay it | doctrine |
| **§20** | a newly enabled KV type is a new kernel family | doctrine |
| **§21** | a shared staging tile makes a block head-homogeneous (and width purity cannot see it) | doctrine |
| **§22** | `iq4_nl`: the type is not the only thing an enablement touches | fix |
| **§23** | a shadowed variable left the mask chain dead and unfilled | fix |
| **§24** | the cost of a band amendment can be structural, not arithmetic | doctrine |
| **§25** | the RDNA3_5 single-token-only mmvq fusions are not decode/verify bit-identical | current |
| **§26** | a regime policy is only pure if the *band* takes one arm — including the prefill half | doctrine |
| **§27** | a rollback bound is a purity bound (and since r91 it is *enforced*, not observed) | doctrine |
| **§28** | an export-only tail must not redefine the logits path | doctrine |
| **§29** | a flattened batch is not a token count | fix |
| **§30** | a support predicate decides the *layout*; the layout decides an address-gated fusion | doctrine |
| **§31** | an address-selected fusion must be bit-identical to the path it replaces | doctrine |
| **§32** | a decode/verify band policy must scale with the configured draft depth | fix |
| **§33** | a gate must run the content the axis intends, long enough to reach steady state | doctrine |
| **§34** | a K/V staging policy is a decode-depth policy (and can be a load margin) | doctrine |
| **§35** | a prefill kernel config must be arch- and split-keyed | doctrine |
| **§36** | §14's `W=1..8` purity is a *measured* claim; relax it for the coarse quants | doctrine |
| **§37** | a fully-masked KV group is an exact no-op, so skipping it is bit-identical — in prefill and, since r133, in the decode/verify band too (`GGML_CUDA_FA_BAND_SKIP=0` turns the band arm off; `GGML_CUDA_FA_MASK_SKIP=0` disables the whole mechanism) | doctrine + fix (r133, PR #223) |
| **§38** | the guarantee is scoped to a fixed batch; `--kv-unified` serving is not deterministic | doctrine |
| **§39** | a decode-only fusion must match the standalone launch it replaces | doctrine |
| **§39b** | the MoE expert-cache band follows the routed MMVQ band | current |
| **§40** | a thread count is a scheduling parameter, not a numerical one | doctrine |
| **§40b** | a reserve/measure graph must match its memory context's stream count | doctrine |
| **§41** | a runtime, address-selected fusion is a cross-process purity risk; a compile-time one is not | fix |
| **§42** | a width gate is not a purity rule: extending a fused chain *down* to one token | fix |
| **§43** | one split holds one consumer of a staged expert table | fix (r96) |
| **§44** | a per-start hipBLASLt solution pick is not a code defect; pin `ROCBLAS_USE_HIPBLASLT=0` before comparing starts | doctrine |
| **§45** | a split the op cannot serve locally must be rejected, never approximated — and "locally" means no device straddles the reduction | fix (r101) |
| **§46** | a tile→WMMA family switch is judged at a calibrated point (base PPL in the gate's domain) against a same-kernel ubatch control; the r102 head-512 rows pass there | doctrine (r102, TODO #81 closed 2026-10-21) |
| **§47** | an exact F32 GEMM in a different summation order is a family switch too; own the path in-code and judge it against the same-kernel control (12/12 fresh starts determinism, +4.2 % prefill) | fix (r104, TODO #82 closed; default extended to RDNA3_5 in r105) |
| **§48** | a draft-side vocabulary restriction cannot change an accepted token, but the verify *schedule* can change the text: gate it inside `n_max <= 7` | doctrine (r107, block 13) |
| **§49** | a fused chain's launch geometry comes from the *flat* projection, never from a consumer's `[…, n_seq_tokens, n_seqs]` view: gate the multi-sequence batch, not just `W = 1..8` single-stream | fix (r108, issue #204) |
| **§50** | a draft length is a verify width *and* a memory-tier parameter: with host experts served by the arena, a verify batch wider than the cache band leaves VRAM and streams the routed experts from host on every step | doctrine (r123, TODO #59 closed) |
| **§51** | a kernel-config row keyed on one tile dimension also configures every query width that reaches that tile: a decode/verify-band row must not be reachable from prefill | doctrine (`TODO` #97/#98, 2026-10-24) |
| **§52** | an op with no test case has no oracle: `HC_COMBINE` ran 0/0 in `test-backend-ops`, so a wrong fused residual combine was invisible to every gate — the op and the default-on fusion that consumes it are covered since r128 | fix (r128, TODO #100 closed) |
| **§53** | a draft with a window on every layer never reads the prompt rows before the window, so skipping their ingest is exact -- and on a partially reused prompt the skipped rows must be *dropped* from the draft's cache (r218) | doctrine/fix (r130; r218, issue #272) |
| **§54** | a fill of an input the graph may not consume is guarded on `buffer`, never on the pointer | fix (r131, PR #222) |
| **§55** | a quantize cache keyed on a root tensor must match the pointer it fills from, and validate its read range | fix (r132, PR #218) |
| **§56** | a per-arch dispatch decision keys on the running device, and the pass that consults it selects its own | fix (r132, PR #218) |
| **§57** | parking the idle slots restores the save-and-clear attention range for a request that runs alone; a memory whose second cache mirrors the attention cells parks both or neither (r146) | doctrine (r136, PR #225; r146, issue #227) |
| **§58** | a per-device scalar is sound only if its inverse is applied to that device's own partial *before* the reduction — a mode, not a default | doctrine, temporary (r137, block 14; `TODO` #104) |
| **§59** | a fused window must read a tensor the graph keeps alive for it — the one the emitter pins — never an unpinned ancestor whose last graph use runs *before* the window; and a fusion of a norm must reduce in the *same grouping* as the kernel it replaces, or it is only approximately that kernel | fix (r140 + r141, issue #226) |
| **§60** | a reduction-order change is a new numerics reference: one reduction (the strided one), and every fused norm kernel reduces like the chain it replaces | doctrine (r145, issue #229) |
| **§61** | a fused op must reproduce the *model's own chain*, not its fused sibling: an intermediate tensor's scale convention belongs to the emitter, so a pair of fused ops that agree with each other can still be wrong — and the arms they select into are the oracle | fix + doctrine (r148, issue #228; the DSV4 pre/post pair was re-baselined to a reported arm at r157 and made exact/hard at r566; the opt-in HC16 producer arm is the separate numerics arm) |
| **§62** | a captured graph is pure only while its **key** names every dimension the subgraph varies in and its **property compare** still sees every baked pointer: a cache key is not a guard, and an identity-free compare is not "purity-neutral" — it is the removal of the only check that a replay's baked kernel arguments still point at the tensors they were captured from. The compare runs on *every* `graph_compute` (its `uid` early-out cannot fire), so its cost is reduced by comparing the live tensors in place over a source-packed store, never by comparing less | doctrine (r149, TODO #107; r158 compare rework; `archive/work/graph-replay-keys/`) |
| **§63** | a verify batch is only as cheap as its *widest* sequence set: aligning the sequences of one step into one ubatch changes a slot's verify width, so the text-level oracle is the single-sequence arm and a verify-width control -- never a two-slot text diff, and a two-slot *aligned* pair is not stable run to run either, so per-config determinism is a single-slot statement.  **r185** bounds that width where there is no arena (`LLAMA_SPEC_ALIGN_WIDTH_BAND`, default 16): it is inert with one or two drafting sequences (`16/2-1 = 7 = n_max`, byte-identical text), and on a 3+ slot config it changes the width **by design**, so such a config is a new numerics reference exactly as `--spec-draft-n-max 4` vs `5` is -- judge it by the single-slot arms, the per-step ms per accepted token and the gate's bound line, never by a multi-slot text diff | fix + doctrine (r153, issue #234; the 2026-10-28 addendum scoped the determinism claim; the r185 width bound: `benchmarks/2026-10-31-multislot-verify-width.md`; `archive/work/spec-align-234/`) |
| **§64** | a restored state may stand in for a fresh save only because the restore re-establishes *everything* a save would capture: the guard is the position alone, so a new per-checkpoint payload must be restored (or stashed before the keep check), and the path only exists where a restore lands on the checkpoint's own position (a hybrid/recurrent memory) | doctrine (r155, PR #236; `archive/work/server-ckpt-reuse/`) |
| **§65** | a fusion's precondition belongs to the arm it dispatches to: an assert in a shared entry point must state the *union* of its arms', and each arm asserts its own where it dispatches — a dense-only `!ids` assert must not gate the routed fused-gate arm | fix (r161, issue #241) |
| **§66** | a copy that exists only to keep a tensor alive is a graph node, not a graph output: the copy's position in the node order is the whole memory win, the store's row index must be a graph input (never a baked view offset), and a graph built without the store must not be reused once the stores exist | doctrine (r163, issue #240) |
| **§67** | an all-reduce *arm* is a prefill-numerics reference, so swapping it is gated at the prefill-logit level (multi-device, `-sm tensor`) and never by text; and a device with **peer access enabled** charges the host submission path, which is invisible to a synced loop and to kernel microbenchmarks and only shows where the host limits a replaying decode | doctrine (r165, `TODO #109` closed; `benchmarks/2026-10-28-allreduce-peer-access.md`) |
| **§68** | a re-base that inherits an upstream **association-order** change is a *re-baseline*, not a purity break: classify a cross-release text move by *what* moved (a VDR/nwarps/norm-grouping carrier is a re-baseline; a scale or tensor-identity carrier is a defect), judge it by width purity and a distribution check, and answer a consumer's output-identity gate with a build-time escape — never a runtime arm | doctrine (r170, issue #228 follow-up; `prompts/` payload, gfx1151) |
| **§69** | a fusion that stands down for MMB must ask the **dispatch** predicate (the exact shape claim), never a weight-type test: a type-only answer stands down for shapes MMB does not take and, worse, disagrees with the graph optimizer's BF16-only activation marking, so the marking pass must also refuse to elide an activation whose reader a fusion may consume; a matcher that probes arbitrary node pairs owes null-safe predicates | fix + doctrine (r171, `TODO` #115; `benchmarks/2026-10-29-mmb-pair-ownership.md`) |
| **§70** | a second sequence in a batch is a **stride** in the mask predicate, not a new mask: sequence `k`'s cells and tokens shift by `k * 2^23`, so `tok_lo <= cell_pos <= tok_hi` stays exact with no kernel change — but only with one KV stream, one sequence per token, **no cell carrying two of the batch's sequences** (the shared-cell counter is a fast path, never the semantics), positions below the stride, and > 32 tokens; the reserve latch is a reserve optimization only, because `kq_mask_derivable()` re-runs per ubatch | doctrine + measured (r172, PR #247; `benchmarks/2026-10-29-derived-kq-multiseq.md`) |
| **§71** | a graph-reorder pass is pure only while it moves nodes alone: enumerate the positional consumers (a matcher that anchors at a fixed index and returns a skip count) and exclude every input they depend on, judge it at three ubatch widths, and quote the GGUF with any claim because a reorder's reach is a model property | doctrine + measured (r180, PR #252; `benchmarks/2026-10-30-graph-order-0003-r180.md`) |
| **§72** | a fold that merges two launches with an in-kernel barrier is pure only where it reproduces the first launch's arithmetic **and** keeps writing its output: the predicate must re-check the dispatcher's route in its own order, the width is the gate (one logits row), the elided launch's store stays, and the cross-block counter is a dedicated slot | doctrine + fix (r182, PR #253; `benchmarks/2026-10-30-router-topk-fold.md`) |
| **§73** | a fold that elides graph nodes is pure only while every reader it could serve is accounted for: an elided store's destination must be span-checked and reproduced exactly, an elided copy's reader must be the kernel (preload the row before writing it back), a compute-time disjunctive predicate must stay a **superset** of the structural one `graph_optimize` uses, a fold that stores no intermediate needs a whole-graph reader count, reach is a model **and device-count** property (r186 removed the single-device gate — multi-device reach is empirical, gate it with a multi-device width-probe arm), and a launch-order-only fold is judged by the **width probe across runs**, never by text or the single-token KLD | doctrine + fix (r183 PR #256 + r186; `benchmarks/2026-10-30-gdn-decode-folds.md`, `benchmarks/2026-10-31-conv-fusion-multi-device.md`) |
| **§74** | a fusion that exists for one cache-*quantizer* path (now q8_0, q4_0, q5_0 **and** iq4_nl, wave32) is sound only while it reproduces that quantizer's write exactly: an order-sensitive scale search (iq4_nl's 16-term serial sum) must be reproduced in the reference's **association order**, not a butterfly, and a non-quantized cache is out of scope rather than unfused because it carries no rotation at all: the V/rotation folds re-run the standalone kernel's in-warp FWHT and lane->element quantize map on the same row, an F32 intermediate whose only reader is the fold is a single-use (not-a-output) tensor whose source must not overlap the rows the fold writes, the FA-combine fold publishes the projection's Q8_1 **only** where the combine kernel actually runs (never on the fallback path, which would leave a cache entry nobody filled), and a reorder that defers nodes owes the "no remaining node reads a deferred one" check — the oracle is the `--ub 1` A/B plus the width probe, because every one of these is a 1-token-shape fusion except the rope-only form, which is prefill and owes the prefill-logit gate | doctrine + fix (r187, PR #258; `benchmarks/2026-10-31-kv-rotation-decode.md`) |
| **§75** | a Q8_1 publish that extends an existing one into a **second** consumer must be armed by the very predicate the kernel implements (here it is nested inside the routed term, so no entry can exist that nothing filled), must key the entry on the tensor the consumer looks up (the shared GLU node, never the routed `dst`) with counters in a **disjoint lane**, and must reproduce `quantize_q8_1` exactly; its **reach is a quant property**, because the delivery's own `shexp_down_gate` fusion (Q8_0 `ffn_down_shexp`) consumes the shared down and leaves the publish inert — so reach is measured with a launch census and quoted with the GGUF | doctrine + fix (r188, PR #259; `benchmarks/2026-10-31-shared-glu-q8.md`) |
| **§76** | a conservative guard that declines a fast path owes a fallback that is not pathological, and the refusal must be a distinct signal rather than inferred from a partially-filled out-parameter: a guard whose false positive routes a *large* copy to an element-per-thread kernel (three divisions and three modulos per element) is a regression waiting for a model that reaches it — so keep the guard, vectorise the fallback (bit-identical, alignment-checked), and never let a *different* refusal geometry (overlapping rows, which need the flat mapping) share the fallback's condition | doctrine + fix (r189, from the KV campaign's `f8e47e392`; `benchmarks/2026-10-31-cpy-2d-vec16.md`) |
| **§77** | a cache that keeps its **authoritative** copy where it is cheap and a cache of the hot part where it is fast must make the CHEAP copy authoritative, so every existing path (the `set_rows` writers, `state_write`/`state_read`, the K-shift, defrag, parking, `get_k`/`get_v`) needs no pool-aware code; the resolve then owes three rules — **mark before claim** (a claim must never evict a page the same launch reads), **distinct blocks only** (a claim per *attempt* wraps the cursor within one batch), and **no transient scratch inside a captured graph** (a fill list in a pool allocation bakes a pointer a replay then reuses) — plus a residency floor of one decode band so a verify batch cannot exhaust the slots; a cache that is pooled or windowed reports it is **streaming**, and taking the sparse arm there is a different attention **regime** (like §45/§63), so the oracle is the pooled arm against the resident **sparse** arm and a resident arm against itself, never a dense-vs-pooled text diff | doctrine + fix (r190, block 16; `../archive/work/kv-residency/BA-POOL-DESIGN.md` §7-§8) |
| **§78** | fuse a kernel over a *quantized* cache only by dequantizing with the library's own block decoder (`dequantize_q8_0/q4_0/…`), addressed in whole `nb0K` blocks, so the fused path returns the exact values the per-op chain's `get_rows` does — and gate it on **every** supported type plus the no-derived-cache arm, because the two paths must stay byte-identical per type (q8_0's one-element-per-byte packing and a 4/5-bit byte's low/high nibble split at `b` and `b + 16` are the two that differ).  A type whose block does not divide the indexed row (k-quants' 256-element superblock vs `idx_dim` 128) is an accepted limitation on the chain, not a defect | doctrine + fix (r190, block 11, from the KV campaign's A13; `../archive/work/kv-residency/BA-POOL-DESIGN.md` §9.3-§10) |
| **§79** | a memory module that relocates a live cell between two of one sequence's batches owes the relocation of **everything** that sequence's next batch reads from that cell: a rollback snapshot plane is part of the cell, not a side table.  Three conditions carry it, and each is a way the fix can be silently wrong: the copy must run **before** the ubatch writes its own snapshots (node order is the only ordering guarantee, since two views of one tensor create no dependency edge), the source ids must come from an accessor that does **not** consume the sequence's pending rollback index (`s_copy()` does, `s_src()` does not), and the new input must be created only where the batch really has an extra cell (`n_rs > n_seqs`), so every single-sequence batch and a 2-cell cache keep a byte-identical graph.  The instrument is a **two-arm logit comparison** (a batch that moves the cell vs the same tokens decoded alone), never text: the wrong read is another sequence's state, which the model still renders as fluent text.  The mechanism is upstream's, so the fix ships with the upstream copy | doctrine + fix (r195, PR #261, block 03; `archive/work/recurrent-moved-cell-snapshots/`) |
| **§80** | a refactor that shares a device kernel body changes the codegen of **every** instantiation, so a behaviourally inert change can move a dispatch-bound decode by 5-7 %: on gfx1201 an inlined `__device__` ksplit body recompiled the multi-column verify kernels (Q4_K ncols 5: 118 -> 97 VGPRs, 864 -> 1029 instructions) and cost 6-7 % of MTP decode with an identical kernel/graph census, compute buffers, text and acceptance, while gfx1100/gfx1151 were flat.  Share the body with an `#include` so the pre-existing kernel's source tokens are unchanged, prove it with a per-kernel VGPR/device-code census **and** the MTP arm (text and KLD are blind to it), and quote the arch.  A mixed-type continuation of a fusion must also route each segment's row stride explicitly (and keep every same-type segment on the launch tensor's stride), not infer it from the launch | doctrine + fix (r198, PR #260, block 10; `benchmarks/2026-11-01-row-concat-mixed-r198.md`) |
| **§81** | a fused kernel that stands in for a ggml chain must call that chain's **transcendental op verbatim**, and a decode-band fusion owes its purity check at the **verify width**, not only at `--ub 1`.  The SSM gate/beta fusions computed `logf(1.0f + expf(x))` where `unary.cu`'s `op_softplus` -- the node they replace -- computes `log1pf(expf(x))`; that is not the same float, and it made the fused path disagree with the chain at the widths an MTP verify batch runs (`gate-prefill-logits --ub 4`: 0.000562 KLD / 99.000 % on gfx1201, 0.000565 / 98.971 % on gfx1100) while `--ub 1` read 0.000000 -- **vacuously**, because at one token the SSM pre-scan fusion takes those same nodes on qwen3.5/3.6/3.8, so the Q8_0 sibling had no oracle at all.  The defect moved the target's own greedy text (4771 chars `sha=0ac05e4cb358` fused vs 4628 `sha=8631f9a3a623` chain on 27B `draft-mtp n3`) and its MTP acceptance (782/1247 vs 780/1257).  So: `--ub 1` **and** `--ub 4` for a decode-band fusion, `test-logits-width-probe` for a width-only fold, the type-correct unit oracle (extend `test-fusion-gate-beta-multiseq` to the Q8_0 sibling and the model's real K -- the test only exercised BF16 at K=1024), and a decoy width is not a substitute for the real one.  **A width-uniform result is not purity (r202, TODO #130 closed):** `GGML_CUDA_FUSE_GATE_BETA_VERIFY` gates **only the verify band** (the `ne[1] == 1` decode arm is unconditional), so pre-r201 the default build ran the wrong-softplus kernel at *every* width -- 0-diff against itself, and a width probe called it PASS -- while a fuse-off arm (W=1 fused vs W>=2 chain) was the only place the defect showed (gfx1100 `maxdiff 0.138`, `7def98c5` vs `5e1cbbb4`).  So a fusion whose switch covers only part of the band owes *three* arms: default, the switch, and `GGML_CUDA_DISABLE_FUSION=1` (the chain) -- and the chain is the reference, never the default | doctrine + fix (r201, issue #265; r202, issue #263; `benchmarks/2026-11-01-ssm-softplus-265.md`, `benchmarks/2026-11-01-kill-switch-arm-130.md`) |
| **§82** | a synchronized readback that a fast path removes must be replaced by a device-side map whose **freshness is the only thing that can make it wrong**: the decode band's slot-remap map is keyed on `slot_dirty` (set by every slot mutation -- fill/eviction/stand-down/slab eviction/shrink/migration/re-arm) and its cold encoding (`slots + e`) also depends on the slot COUNT, so a count change without a rebuild reads the **wrong expert / past the master** while a *stale policy* can only admit the wrong expert, never move a read address.  Keep the policy on the host, keep the lag policy-only, and prove it with byte-identical text plus identical MTP acceptance (r203, PR #266, block 09: 0.76089 = 1397/1836 both arms, prefill KLD 0.000000, +8.4 % TG) | doctrine + fix (r203, PR #266; `benchmarks/2026-11-01-host-expert-device-remap.md`, `archive/work/pinned-decode-remap/`) |
| **§83** | skipping a routed expert is not a speed-up — it is a *different model*: a tail skip may never be adopted, not even gated; a number measured with one may not be quoted, compared, promoted or used as a baseline anywhere in this repo, and "GSM8K is unchanged" is not evidence | doctrine (2026-11-02, the no-XNACK / Avalon analysis) |
| **§84** | a re-base owes a re-derivation of the **value** behind a renamed field, never a carry-over: `mmq_args.ncols_max` (count) -> `ntj` (J-tile count, consumed as `grid.x`) made the pair fusion's grid `ncols` instead of `ncols/J` (page fault at a large context, clean at a small one), and `tile_y_max_j` (max index) -> `tile_y_j_sup` (exclusive count) dropped a column per tile in the routed-compact kernel; the ids convention also moved the expert into `tile_spec` (`nchannels_y = 1`, `n_experts` in `nchannels_x`), which had silently turned that dispatch OFF since R09 and hidden the off-by-one behind it.  A re-based dispatch is proved by a census that it FIRES, and a fallback copy of upstream's dispatcher must be upstream's text verbatim (a merged copy re-enabled stale delivery duplicates, one of them not bit-identical in a state-carrying path) | doctrine + fix (r236, re-base R11) |
| **§85** | a re-derived call into a new API owes the **node type** that API is valid for, and a positional call into an extended parameter list is a silent mis-assignment: the fused `GGML_OP_INDEXER_SCORE` kernel took `ggml_rope_get_truncate(dst)` after `#30206` added an op-type assert (every sparse QSA decode arm aborted since R12, and no gate ran that arm), and `llama_kv_cache`'s ctor gained `is_indexer` **before** `v_enabled`, so the delivery's positional hybrid call put `kv_pool` into `v_enabled` — no V tensor, `cpy_v` null-deref, every GDN model segfaulted at load.  Name the arguments, audit every call site of the symbol, and give each re-derived fused kernel an arm that REACHES it | doctrine + fix (r236, re-base R16) |
| **§86** | an optimization may not change which kernel **variant** an op takes: "does this op have a mask" is ONE predicate asked by the chooser, the MMA `ncols2` dispatch, the RDNA band predicate and the tile `ncols2` dispatch, never a launcher-side `src[x] != nullptr` copy — after #29510 took `src[5]` for `kv_rows` and moved the derived form to `src[6..8]`, the two copies read `nullptr` on a derived op and took `ncols2 = 1` where the packed form took 4/8, on every layout whose chooser picks the TILE kernel (RDNA3_5/RDNA3_0 heads above their WMMA cap, RDNA2, `GGML_CUDA_FA_WMMA_256=0`); the band site is inert by construction (derived implies `n_tokens > 8`, the band requires `<= 8`) and is carried so the sites cannot drift.  The arm must reach the code: the op suite's only derived tile case has an unaligned `n_kv` and saw nothing (6978/6978 either way), so the aligned head-512 derived case + a forced-tile suite run are part of the fix | doctrine + fix (r268, contributor PR #303) |
| **§87** | a split expert upload's MMQ guard is **per device**: the 512-byte next-expert tail must be zero-filled in EVERY device's own slot (an axis-0 slice narrower than 512 B is filled across rows, a head partial row is not), or the MMQ over-read poisons the last device's tile | fix (r269; `benchmarks/2026-11-12-meta-split-tail-guard.md`) |
| **§87b** | a residency tier's fill **issue ORDER** and its fill **SET** are different things, and only the set is part of the answer: the slot an expert lands in is arbitrary (`pool_fill_empty_locked` takes the first free slot, `apply_heat_seed_locked` fills `0..k`), so a fill may be re-ordered for the file's benefit with no change to any expert byte — but the *set* is policy and may not move, and any mechanism that makes a **covering** tier incomplete (a lazy seed, a lazier prewarm) silently costs the sync-free decode remap rather than a few bytes.  Two orders of the same ranked set measured on the bounded pool: 12 546 ms against 7 774 ms for 42.7 GiB (3.67 -> 6.25 GB/s), text byte-identical both ways | doctrine + fix (r270, `TODO` #318; `benchmarks/2026-11-12-expert-seed-policy.md`) |
| **§88** | a speculator set must not choose the prefill split: the chunked-GDN threshold is the SNAPSHOT set (`K > 16 ? K : 16`), never the draft width, so `n_rs_batch` is a rollback guard and a reserve width and never a kernel-selection input | fix (r282, issue #309; `scripts/gate-spec-gdn-split.sh`) |
| **§89** | **the expert cache's residency state is an INPUT to greedy text**, so every text comparison across processes must pin it: with the drafter model loaded on a 2-device `-sm layer` split (Flash-Next GSQ-IQ3_XXS + its `mtp-...-shared` sidecar, `-ncmoe 48`, `-c 32768`, 64 tokens), one `<model>.moe-heatmap` state yields `7ca535e1da91` and another `7a3474cbe5f1`, each reproducible within its own state (2/2 + 2/2, and 6/6 frozen), and `MOE_EXPERT_HEATMAP=load` freezes it.  The prior is documented as a *placement* prior whose output is bit-identical; residency does move what the prefill reads (`MOE_EXPERT_PREFILL_IN_PLACE`, r258/r266), and the two arms are not bit-identical here: `MOE_EXPERT_PREFILL_IN_PLACE=0` collapses the two priors to one text while `GGML_MOE_DEVREMAP=0`, `MOE_EXPERT_CACHE_IDENTITY_PREF=0` and `GGML_CUDA_MMB=0` do not.  **CORRECTED r297:** the *cause* first recorded here -- "a fully resident table is served in place and its prefill fusions stand down" -- is **wrong**.  Those fusions cannot fire for a cache-managed table at all (a routed host-weight op is its own single-node split, so `gate`/`up`/`GLU` never share a graph: the `-lv 4` census reads all four kinds at zero on every `-ncmoe` arm, and `GGML_CUDA_MMB=0` moves MMB's *dense* GEMM instead), so the stand-down was dead code and its removal (`TODO` #327, `INVARIANTS.md` r297) changes no text.  The carrier is ~~the in-place **read** itself, in two shapes: a coherent near-tie (`TODO` #336, magnitude still unmeasured) and, under VRAM pressure, an outright degenerate output from a captured graph replaying an arena pointer whose table the slab evicted mid-run (`TODO` #335).~~ **CORRECTED r298:** the read is **not** the carrier and measures **KLD 0.000000 / same-top-p 100.000 %** against the staged arm on a config that really serves in place (Flash-Next, `--ctx 2048 --chunks 7`, 143 identity tables, `get_ok` 1280).  The carrier was a **stale expert-cache ALIAS**: `moe_cache_get_table` resolved a table from the scheduler's copy ADDRESS guarded by device + layer only, so a buffer recycled for a *sibling role of the same layer* served the neighbour's arena (measured: `blk.43.ffn_up_exps` read out of `blk.43.ffn_down_exps` -> `nan`, then `-2.1e7`) — one near-tie flip on the `-c 32768` arm, and a degenerate continuation where a capture bakes the wrong pointer in.  The hooks resolve the HOST master (right role) and the redirect resolved the COPY pointer, which is why the take-over declined and the copy was correct while the op read the wrong table.  Both pairs collapse with the role check (`835 chars 7a3474cbe5f1`); `GGML_MOE_DEVREMAP=0`, `GGML_CUDA_DISABLE_GRAPHS=1` and `GGML_SCHED_DEVGATHER=0` do not move the pre-fix pair.  **The comparison rule below still stands** (the prior is an input to residency, and residency is an input to which tables are served at all).  The flip lands ~60 tokens into the generation (a near-tie), not at the first token.  So: `scripts/gate-kv-residency.sh` (and any fresh-process text arm) forces `MOE_EXPERT_HEATMAP=load`, which took the multi-device pool section from three texts in three arms to `b08d3dbcb1e9` ×3 without weakening an assertion; ~~**the magnitude is unmeasured**~~ **MEASURED r298: 0.000000 / 100.000 %** on a drafter-less host-expert arm that really serves in place (`gate-prefill-logits.sh --ab "MOE_EXPERT_PREFILL_IN_PLACE=0"`, Flash-Next, `--ctx 2048 --chunks 7`), so what residency moves here is *which table is resolved*, not what the read computes | doctrine + finding (r284 -> corrected r297 -> **r298**, `TODO` #321 retired, `TODO` #335/#336 retired; `benchmarks/2026-11-14-residency-reproducibility.md`, `benchmarks/2026-11-16-in-place-read-alias-role.md`) |
| **§89 addendum (r310)** | on a **covering** pool the prior is *not* the carrier: the Flash-Next IQ3_XXS host-expert shape at 1 GPU `-ncmoe 47` (141 tensors / 40 012.5 MiB pinned, `h = 1.0000`, `evictions = 0`) reads the **same** text with `MOE_EXPERT_HEATMAP=load` and with `MOE_EXPERT_HEATMAP=0`, 3/3 each — the §89 mechanism needs a *partial* arena to bite.  What does move it there is `ROCBLAS_USE_HIPBLASLT` (`296/91ef8940d66e` off, 3/3, against `302/fb8da5c09068` on, 4/4), i.e. the §44 library rule.  So a host-expert text arm pins **both** states, and a KLD point records both in its identity (`gate-prefill-logits.sh --pin`, r310); `TODO` #344 retired | numbers + doctrine (r310, `benchmarks/2026-11-18-host-expert-prefill-oracle.md`) |
| **§90** | a mixed K/V pair is a new kernel family, and the tile instantiation, the F16-scratch allocator and the RDNA4 band must read **one** V-type function, or a native read and a staged scratch disagree: optional block `0101` (block 17 of r287 until the r288 re-org) gives `flash_attn_tile` a second type parameter (`type_V`) and instantiates head 256 only (K `q8_0` with V `q4_0` / `q5_0` / `q5_1`), and `ggml_cuda_fattn_tile_type_V()` is the function the launcher's `need_f16_V`, `ggml_cuda_flash_attn_ext_get_alloc_size` and the tile dispatch all ask, so a pair cannot be read natively while its F16 scratch is still reserved (the three earlier drifts: the missing q4_0 arm, the mixed-K/V NaNs that read raw q4_0 as F16, the missing RDNA2 bf16 scratch).  The pair is reachable only through two different `--cache-type-*` values; same-type caches are bit-identical, and `GGML_CUDA_FA_KV_MIXED=0` restores the staged path (11-12 % behind at 32768 cells, 25 % at 100000 on a 2-GPU tensor split).  A new pair owes the whole W=1..8 sweep, and the RDNA4 band and the tile are different families: gate **both** (`GGML_HIP_FA_BAND_WMMA=0` / `GGML_CUDA_FA_WMMA_256=0` for the tile) | doctrine + fix (r287, optional `0101` -- block 17 of r287 until the r288 re-org, PR #312; `scripts/gate-mixed-kv.sh`; `WORKLOG.md` r287) |
| **§91** | a kernel family chosen by the **exact verify width** is a purity break even when it is faster, so it may only ship as an opt-in whose floor cannot reach 1 column, and the release must prove the OFF arm is untouched: block 07's WMMA `iu8` verify family (`--wmma-verify off\|auto\|N`, default **off**) replaces the K-split `mmvq` kernel for N..8 columns and leaves 1 column on it, so while it is ON a W=1 decode and a W=8 verify of the same state take different kernels -- invariant 1 above, violated by construction.  Same real-number result, different accumulation order (**3.2e-7 relative** against the K-split kernel at widths 2..8, Q8_0 1.7e-7), but greedy text **does** move with it on (DFlash2 n7: recall, prose and code hashes all differ from the OFF arm), which is why it is not default-on and why `=1` is clamped to 2.  Its worth is width-shaped and **type-shaped** (content-fixed, `-npl 1..8`: -8.5 % at 2 columns, +1.9 % at 6, +9.4 % at 8 on 1 GPU; -5.7 %/-4.4 %/+10.6 % on a 2-GPU tensor split; Q8_0 -1.0 %/+1.4 %/+3.7 %), and the *reason* the floor cannot simply drop is measured: **at 2-4 columns the K-split kernel is at 92-98 % of the DRAM roof** (590-630 GB/s of 644 on a 253-479 MB matrix), so no narrower tile or dot-product form has anything to win there, and a full 16x16 tile whatever the column count (an `iu8` WMMA cannot be narrowed) is worth 3-8 % against a kernel that is at the roof (**r312**, `TODO` #329 retired -- the family stays opt-in and width-split; default-on is blocked by the W=1 purity break, not by the low band).  So since r312 `auto` is a **per-type** floor (5 for Q4_K/Q5_K, 8 for Q6_K/IQ4_XS/Q8_0, from a one-`MUL_MAT` DRAM-cold sweep) and an explicit `N` is the uniform calibration arm; a blanket 7 still paid Q6_K's -0.4 % at 7 and never reached the K-quants' 5- and 6-column wins, worth +2.9 % at 6 columns end to end and neutral elsewhere, on one card and on a 2-GPU `tensor` split.  Widths >8 are MMQ so an adaptive MTP `n_max 12` arm is neutral.  The OFF arm is byte-identical to r311 on both the spec and the plain-decode arms (spec `56612340f420`, and an explicit floor 7 `b7d28482ca5f` on both builds), which is the release's purity evidence | doctrine + an opt-in kernel family (r290, block 07, PR #317 by @burnoutIA; **r312** per-type `auto`; `scripts/gate-prefill-logits.sh` and the four-axis on the OFF arm; `WORKLOG.md` 261115.002, 261118.005) |
| **§92** | **a feature that splits the per-token chain across devices is a batch-width change, not a reordering of the collective it replaces -- and it may not be called rounding-neutral**: sequence parallelism (block 12, `LLAMA_SEQPAR`, default **on**, `LLAMA_SEQPAR=0` off) runs the qwen4exp hyper-connection mixers, gated norms, shared expert and their GEMMs on each device's own token slice of a 2+-device `-sm tensor` prefill ubatch, so that chain executes at `T/n` instead of `T`.  The claim that only the reduce-scattered sums' order changes is **false and is disproved by the feature's own switch**: `LLAMA_SEQPAR_RS=0` (all-reduce + local slice, the identical values) reads the **same** 0.014184 / 96.373 % as `RS=3`, so the divergence is the half-width GEMM tiling and reduction order across the whole per-token chain -- the same class as changing `-ub`. On the delivery's family-switch point (Flash-Next GSQ-RCO IQ3_XXS, 2 devices `--sm tensor`, `-ncmoe 47 -ot per_layer_token_embd.*=CPU`, `ROCBLAS_USE_HIPBLASLT=0`) it reads **0.014184 / 96.373 %** against a same-kernel `-ub 256` control of **0.013587 / 96.225 %** and a base PPL of 2.8450 (control 2.8502), i.e. it misses the absolute limits (0.005 / 98 %) and is 4 % above the control on KLD while *better* on top-p; the bf16 gather wire is exactly its own round-only control (`GGML_SEQPAR_GATHER_ROUND=1`, both 0.014372 on the reviewer's box).  The F32 wire reads **0.010644 / 96.833 %** (better than the control on both) but is **-2.1 %** on the default RCCL-ring chain where the gather bytes are the cost -- so the shipped default is the bf16 wire with that documented trade, and it can never be quoted as rounding-level. **The band it may engage in is the GRAPH's, not a threshold's**: a token-split ubatch at or below the fused hyper-connection decode band cannot be served (`GGML_OP_HC_MIX`/`HC_COMBINE` assert mirrored inputs), so `LLAMA_SEQPAR_MIN` is clamped to **17** since r296 and decode/verify graphs are below it by construction  **Superseded at r569 (A5, correctness audit):** the shipped gather wire is now the **exact F32 wire** and is bit-identical to `LLAMA_SEQPAR=0` across the 2/3-device Flash-Next and Qwen4 matrix (0.000000 / 99.990-100.000 %; greedy text identical), with the BF16 wire kept only as an opt-in lossy A/B arm (`LLAMA_SEQPAR_GATHER_BF16=1`); the Qwen4 divergence found in the matrix was a token-count MMB dispatch floor on the shared-expert gate, fixed by `ggml_mul_mat_set_full_tokens` reading the full batch token count in the MMB floor.  The remaining ~4 % exact-wire cost is PCIe link bytes (campaign `archive/work/seqpar-gather-overlap/`; r691 recovered ~1 % exactly with the 2-rank direct-write gather + 3-rank single-round scratch, `INVARIANTS.md` r691).  See §125. | doctrine + fix (r291, block 12, contributor PR #315 by @briansp2020; `scripts/gate-seqpar.sh`; `benchmarks/2026-11-15-seqpar.md`; `WORKLOG.md` 261115.004, 261116.003; **exact F32 default at r569**) |
| **§93** | **a fusion that reads an expert table DIRECTLY is only reachable above the decode/verify band when that table is DEVICE-resident, so an in-place contract for it is unverifiable — and must not be assumed to be the carrier of a residency-dependent text:** a routed `MUL_MAT_ID` whose weight is a host buffer is its own single-node scheduler split, so `gate`/`up`/`GLU` never share a graph and the four prefill MoE fusions (MMB routed GLU, the MMQ gate+up+GLU triple, the MMQ shared-quantize pair, the MMQ `swiglu→down` fold) decline for SHAPE on every `-ncmoe` arm (census 0/0 on 35B-A3B Q8_0/Q4_K_M/Q3_K_M and Flash-Next IQ3_XXS, `-sm layer` and `-sm tensor`; `pair=0/117` only on a fully device-resident model, where the cache has no tables).  So the r258/r266 in-place stand-down guarded a case that cannot occur, a 'residency selected the kernel set' differential must be re-attributed before it is fixed, and the contract is still worth carrying (three-state: NONE / IN_PLACE / MIXED-stand-down) because it is what makes the fusions residency-neutral *if* a config ever reaches them.  Read the `-lv 4` census (`prefill MoE fusions: <kind>=<in_place>/<staged> … mixed_lanes=N`) first | doctrine + finding (r297, blocks 09/10, `TODO` #327 retired; `benchmarks/2026-11-16-prefill-in-place-fusion-contract.md`) |
| **§94** | **a table resolved from a recycled scheduler buffer must be identified by its SEMANTIC ROLE, not by device + layer — and a take-over's "do not fill the copy" promise must be repairable:** a layer's `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps` share a device and a layer number, and a layer's routed ops are issued back to back, so the graph allocator's recycled `input_cpy` address is routinely a *sibling role's*; the hooks resolve the host master (right role) while the consumer's redirect resolved the copy pointer, so a stale alias made the redirect serve the neighbour's arena in place — `blk.43.ffn_up_exps` computed from `blk.43.ffn_down_exps` (`nan`, then `-2.1e7`, Flash-Next + MTP, 2 devices `-sm layer`, `-c 32768`), one near-tie flip, and a degenerate continuation where a capture bakes the wrong pointer in.  The role check is one in-place string compare per routed op and rejects once in a 24 K-token prompt; the fallback is the existing `(layer, sem_role, device)` key.  A byte validator cannot see it (`MOE_EXPERT_CACHE_VALIDATE=3` read 0 `MISMATCH` on the NaN arm: the arena held the model's bytes).  Separately, a hook's promise that the scheduler may skip `input_cpy` can be broken by an arena eviction landing between the hook and the consumer's launch, so the consumer re-fills the skipped buffer from the host master when the promise is still outstanding for that buffer (`MOE_EXPERT_TAKEOVER_FAULT=1` proves the path byte-identical to the staged arm; ordinary runs read `broken=0 repaired=0`) | doctrine + fix (r298, blocks 09/10/15, `TODO` #335 + #336 retired; `benchmarks/2026-11-16-in-place-read-alias-role.md`, `INVARIANTS.md` r298) |
| **§95** | a mid-run tier fault leaves a MIXTURE, and a mixture is gated on the LOGITS — its ~1e-5 association difference is a near-tie coin flip in the text, so a wholesale fault arm keeps the byte-identical assertion and a mixture arm additionally proves the mixture is REAL | doctrine + fix (r299, `TODO` #282; `scripts/gate-host-pool.sh` `pinlate`) |
| **§96** | **a band arm's selection attribute is the number of KV ITERATIONS it amortizes over — the padded USED extent, which is NOT run-constant** (`K->ne[1]` is `min(cells, max(256, GGML_PAD(used, 256)))`: 256 at d0, 5376 -> 5632 while generating, the full cache only in a prompt ubatch or the reservation pass): so the gate is a *work* test, never a width test (**never `Q->ne[1]`**), it is safe only between crossings (§97), a run that must be family-stable pins the family, and the cache size is NOT an alternative (it would band a shallow context on a large `-c`).  The band loses 1.05-2.5x at the decode width below the crossover and wins 2-7x above it | doctrine + fix (r314, block 05, contributor PR #329; **corrected r315** — the "cache size" reading was wrong) |
| **§97** | a family gate on the KV extent is pure *between* crossings and impure AT one — measure the crossing, record it, and pin the family (`GGML_HIP_FA_BAND_WMMA_H256`/`_H128`) where a run must be family-stable; a gate on a monotone function of the used extent is a WORK test and may never be described as pure | doctrine + fix (r315, `TODO` #345; `benchmarks/2026-11-18-fa-band-h256.md`) |
| **§98** | **a decode/verify kernel's fixup period is a NUMERIC-ORDER constant, so it must not depend on the query width or the KV extent — and the shipping value is the one the end-to-end arm ranks, not the op table**: the RDNA4 band's `P` (blocks per output tile) has a *width-dependent* optimum — the decode width wants 16 and the verify widths want 8 on gfx1201 (q8_0, medians of 3: 92.9 against 104.0 µs at kv 16384/n_q 1, 150.1 against 170.2 at kv 16384/n_q 8), so one constant is necessarily suboptimal somewhere and keying it on `n_q` would split a decode step from its own verify (invariant 1).  The quantized types' old default `nsm` (32) was 5-14 % off at every banded shape and shipped as `nsm/2` (r316); `P` 8 wins the verify rows and loses every end-to-end arm (40.86 against 42.45 t/s at d32768; 75.68 against 88.91 on a 20.5K MTP arm), and the attention-bound arm's +17.1 % token rate is only ~4.5 %/step of kernel — the rest is the acceptance re-roll a numeric-order change carries, so never quote a greedy speculative arm's t/s delta as the kernel's win.  A constant `P` is width-pure BY CONSTRUCTION (37 probe arms, maxdiff 0), which is what makes it cheap to gate: a *keyed* `P` would owe §97's crossing measurement | doctrine + fix (r316, block 05, `TODO` #346 closed; `INVARIANTS.md` r316; `benchmarks/2026-11-18-band-fixup-period.md`) |
| **§99** | **a decode/verify KV split is the summation order, so it must be a RUN CONSTANT — never a function of the padded used KV extent**: the tile FA launcher's `parallel_blocks` (`gridDim.y`) decides which block owns KV iterations b, b+P, b+2P, …, and the combine sums the P partials in block order, so P re-groups real iterations.  `K->ne[1]` is `GGML_PAD(used, 256)` computed AFTER the batch is applied, so a W-row verify at position p sees `pad(p+W)` against the plain decode's `pad(p+1)`; at a 256-cell multiple the old efficiency search picked a different P for the same row (176 against 175 at 27B 3-device tensor `nkv` 5632) and moved the logits by up to 0.232868 — a greedy near-tie flipped, so `plain != draft-mtp` (issue #330).  Pin P to the search's one-full-wave value for `Q->ne[1] <= 8`: deep KV then appends only masked no-ops, shallow KV is one iteration per block (ascending), and the `ntiles_KV = P_const` crossing is exact | fix (r319, block 05, issue #330; `INVARIANTS.md` r319; `benchmarks/2026-11-19-fa-split-boundary-purity.md`) |
| **§100** | **a fold's overlap test must test the buffers the kernel READS, not the nodes it was handed — a deferred gather makes the state node dead**: `gdn_conv_norm_match()` writes the GDN q/k norm outputs while the direct conv still streams `x`/state/`w`, so it refuses a SCALE output that overlaps them.  When the conv-state `GET_ROWS` is a **deferred** gather the kernel reads the cache row through the gather's row id and never touches `m.state->data`, so the allocator legitimately places the q output over that dead node — and the spans collide for any verify width >= 6 (`128*nk*T` against `3*C`; 27B: 20 480 B per row against 122 880 B), costing one norm launch per GDN layer per step.  Test `root->src[0]` (the cache tensor) in that case instead of dropping the test: the contributor form simply skipped it.  The reach is the CPY-snapshot verify shape ONLY — the rollback `SET_ROWS` store owns the DFlash2/MTP band and never enters the matcher — and the measured value there is **0.02 %** (38 692.4 -> 38 685.6 ms over 2048 tokens, 5 interleaved pairs, against 39 262.4 ms with the fold off), i.e. a correctness fix, not a decode win.  Because the decision moves no hash, the width-probe arm is vacuous without a matcher census (`deferred=1 base=overlap_state` -> `folded`) | doctrine + fix (r320, block 10, PR #316; `INVARIANTS.md` r320; `test-logits-width-probe KV=q8_0` `W=6..8`) |
| **§101** | **a fused launch's STAGED answer is a PLACEMENT, not a stand-down -- and it owes the broken-promise repair**: `moe_cache_fusion_serve()` is asked per lane, and five call sites pass `gate == nullptr` (the decode MoE down fold, the three single-lane routed bias/scale folds, the RDNA3_5 MMQ `swiglu -> down` fold); written as `gate == nullptr \|\| lane_serves(gate)` the gate term is vacuously TRUE, so a fully STAGED single-lane caller answered `MOE_CACHE_SERVE_MIXED` ("one lane served, one not") and every gate-less fusion stood itself down for as long as its table was staged -- residency selected the kernel set again, the impurity `TODO` #327 removed for the gated sites (issue #332, found by reading the code; the reporter's own Flash-Next `-sm tensor` shape reads `mixed_lanes=0` because flat staging is not the reach, "neither in place nor slot-remapped" is).  Census, r320 -> r321: 35B-A3B UD-Q3_K_M 1 GPU `-ncmoe 24` `mmvq_glu=166/0 mixed_lanes=112` -> `166/112 mixed_lanes=0` (text `ba65a38cf871` either way), the 5 246-token prose arm `121/0 mixed_lanes=80` -> `121/80 mixed_lanes=0` (`cd5e36218bd2`), and with every promise broken (`MOE_EXPERT_TAKEOVER_FAULT=1`) `mixed_lanes=200` -> `0` with `broken=216 repaired=216` and the same text.  Two consequences the fix must carry: the STAGED answer is where a broken take-over promise is re-filled (`moe_cache_repair_copy`), because a fused launch never passes the per-op dispatch that repairs -- putting it in the serve query instead of at each site is what covers the pair/MMB/triple arms that had no repair at all, and `gate-moe-promise.sh` still reads `repaired == broken` with unchanged text; and the newly fused launches must be **bit-identical** to the chain they replace (MTP acceptance identical to the digit on all four axes, prefill KLD 0.000000 / 100.000 %), which is the evidence that a fold's epilogue is the same arithmetic, not merely within tolerance | doctrine + fix (r321, block 10, issue #332; `INVARIANTS.md` r321; `scripts/gate-moe-promise.sh`) |
| **§102** | **a "same arithmetic" claim about a fold is a claim about the ROUNDING MODE, not the expression — and the two implementations that replace each other must be switched together**: the MoE expert weighted sum exists twice (`moe_weighted_reduction_f32_vec4`/`_f32` in the standalone kernel, and `mul_mat_vec_q_moe`'s `fusion.red_dst` fold), both accumulating `sum + (x * scale) * w`.  Written identically and compiled by HIP clang, BOTH contract that into `v_fmac_f32`; no unfused graph does, so the delivery's MoE decode text was **not** the `MUL`/`VIEW`/`ADD` chain's text on qwen35moe, qwen3moe and gemma4, and the `-ub 512` prefill point read mean KLD **0.006613 / 96.627 %** against the fully unfused graph on r323.  `__fmul_rn`/`__fadd_rn` do not fix it (HIP lowers them to plain ops and contracts them anyway); `#pragma clang fp contract(off)` at the head of a compound statement does, and it survives `__forceinline__` template instantiation (verified in the emitted ISA).  With it the same point reads **0.000000 / 100.000 %** and the greedy text EQUALS the unfused chain on all three families.  Three consequences: **(a)** ONE knob for both paths (`GGML_CUDA_MWR_EXACT`) — they replace each other at the same node, so an arm where only one is exact compares two arithmetics and a bisect blames the wrong one, and the `ENVIRONMENT.md` wording must say "own order *and expression*"; **(b)** a fold that displaces another fold must displace it only where it can SERVE it, so the serve predicate lives in one function enforced at the ARMING site (`ggml_cuda_mwr_fold_serve_ok()`), never duplicated at the stand-aside site; **(c)** the wrong instrument for this class is a short `-ub 1` KLD window (it reads ~0 on the broken build — 512 sequential steps do not accumulate what 256 greedy tokens do), and the right ones are the greedy text and a CENSUS (`MWR FOLD` / `MWR FOLD ASIDE` / `MWR FOLD DECLINE`) | doctrine + fix (r324, block 10, contributor PR #335; `INVARIANTS.md` r324; `scripts/gate-mwr-exact.sh`; `benchmarks/2026-11-19-mwr-exact.md`) |
| **§103** | **a concurrent two-slot text hash is not an oracle under a UNIFIED KV cache (§38), and the arm that wants one must fix the ADMISSION, not the delay**: `gate-server-arms.sh` asserted its two-slot texts while running `--kv-unified`, where a sequence's KV cells' tile indices follow the CO-RESIDENT session's allocation history, so the second sequence's arrival point re-rolls near ties (the item read 35b10's slot 1 as three texts at three acceptance values).  Every client-side way of choosing a *delay* was measured and fails -- a 0.5 s stagger (35b10: 3 texts in 3 runs), "release slot 1 on slot 0's first streamed token" (fn24: 4 runs, 4 text pairs -- the item's own prescribed fix, refuted), `id_slot`-pinned simultaneous firing (fn24: 1 flip in 4) -- and the fix is two-part: `--no-kv-unified`, plus a WARM-UP request on a spare slot whose first streamed token releases the pair so both real requests are queued before either is batched (3 fresh servers, 3 identical fn24 pairs).  With a non-unified cache `-c` is PER SLOT (3 slots = 3 x CTX), and the acceptance checks stay hard because a collapse to ~0 draft acceptance on a host-resident expert tier with two sequences in one decode step is what the arm exists for | doctrine + fix (r333, `TODO` #349 retired; `scripts/gate-server-arms.sh`; `WORKLOG.md` 261121.012; §38 is the rule it applies, §82 its oracle clause) |
| **§104** | **a gather/upload kernel's per-block predicate is a COST term, not a test: `n_split`-proportional redundant work makes a deep split lose at low residency, and the fix is the mechanism, not a smaller constant**: `moe_cache_gather_kernel` is `n_experts * n_split` blocks and each one scanned the whole routing (`n_used * n_tok` ids) to learn whether its expert is routed, so a call paid up to `n_experts * n_split` scans while the copies it exists for shrank with `n_split` -- at 54.7 % residency that made the shipped `n_split` 32 (r325) the WORST arm (1671.7 t/s against 1719.3 at 4, issue #350), while at 84 % residency the same constant was +7.5 %.  One used-expert bitmap pass (per-block shared-mem bitmap, one atomic per WORD) + one word read per block makes 32 the best arm at BOTH extremes (1741.0 / 3777.6) and turns `n_split` 64 at 84 % residency from -8 % into +12 %, which is what proves the scan was the cost.  Two rules for this class: **engage it on the work it replaces** (`n_experts * n_split * n_used * n_tok >= 1e8` ids measured; below that the extra pass is critical-path latency, -1.2..-2.3 %, and the decode/verify band is five orders below it so no op pays a launch and no captured graph changes shape), and **a replacement of a TEST owes byte-identity, not a numerics gate** (`172 chars sha=de61b9b1bed7` / `206 chars sha=cf7f8b23f404` across on/off and `n_split` 4/32; KLD -0.000000 / 100.000 %), with a FAIL-SOFT allocation so a first use inside a capture is a fallback rather than a capture-time `cudaMalloc` | doctrine + fix (r345, block 09, issue #350; `INVARIANTS.md` r345; `ENVIRONMENT.md` §2 `MOE_GATHER_MASK`; `benchmarks/2026-11-22-gather-bitmap.md`; `scripts/gate-prefill-logits.sh --ab`, `scripts/gate-host-pool.sh`) |
| **§105** | a BUDGETED arena is the residency class: an `auto` arena lets a two-arm text comparison land in two classes and makes the claim vacuous, "same text across three regimes" is an observation and not a per-regime reference, and a CO-BATCHED two-slot pair is stress only | doctrine (r346, the two-arm server = block `0017` of r346-r351, **WITHDRAWN at r352** — frozen in `archive/work/prefill-decode-arms/artifact-r382/`) |
| **§106** | an external draft head keeps its OWN cache and moves no token: `ctx_other` adopts a same-model context and DECLINES a cross-model one (a cell belongs to its own model's layer layout), and "the same model" is the wrong test for the generic arm | doctrine (r348, the two-arm server = block `0017` of r346-r351, **withdrawn at r352**; issue #351) |
| **§107** | a speculator on the two-arm server changes no token, and the pair-vs-single text oracle also needs the SAME idle-slot parking policy (`LLAMA_SERVER_PARK_IDLE_SLOTS=0` on every arm) or the two processes place the sequence at different cells and a near-tie flips | doctrine (r350, the two-arm server = block `0017` of r346-r351, **withdrawn at r352**; `TODO` #364) |
| **§108** | a fold's GATE OP is a matcher dimension, not a kernel one: a kernel that already carries the op template owes a matcher that can reach it, a dead matcher is invisible to every hash gate (so non-vacuity is a CENSUS, non-zero on both arms — never "the counters are equal"), and reach is a model property | doctrine + fix (r353, r382 block 10, contributor PR #357; r355 reader counts) |
| **§109** | an "identical to the CPU" kernel matches the CPU's ROUNDING, not its source: an unfused CPU mul+add is not an fma, so the accumulation must stay unfused — and the failure has a SHAPE (`k=256` exact, every `k>256` ~1e-14), invisible to text and to every kill-switch arm | doctrine + fix (r356, block `0009`, contributor PR #358; `scripts/gate-tq.sh`) |
| **§110** | an "exact" fast path may re-derive a chain's per-token transform, but it must re-derive the SAME one: a bounded, observable candidate set, the chain's own arithmetic and order for RANKING, raw inputs handed on, and a fallback on a TIE — with a census beside the oracle, because the failure mode is a slow text drift | doctrine + fix (r361, r382 block 12, issue #366; `scripts/gate-fast-topk-penalties.sh`) |
| **§111** | a per-TYPE hole in a per-ARCH kernel policy is invisible to every "is the output right" gate (sweep µs/call per type per width against the neighbouring types), a K-partition change moves that arch's greedy text ONCE and is a re-baseline not an impurity, and a kernel win's end-to-end size is set by where the weights LIVE | doctrine + fix (r368, r382 blocks 07/08/10 (the `0003` API/dispatch layer carries the dot products), issues #374/#403; the r405 correction: "pure integer reordering" was wrong) |
| **§112** | a fusion's "same rounding" claim is a claim about the EMITTED ISA and a comment is not a barrier: `__fmul_rn` is contracted too, decode==verify is a different claim from "the chain's arithmetic", and the instrument that sees it is the STORE-anchored disassembly | doctrine + fix (r371, r382 block 08, issue #377; `scripts/gate-shexp-down-gate.sh`) |
| **§113** | a launch must take back the idle slots' KV cells BEFORE it restores a prompt (a restore that fits lands above them and a per-cell consumer then declines all run long), a pinned slot with no cells must ask the cache, and a slot the policy EXCLUDED from a share must not be filtered by it | doctrine + fix (r380, r382 blocks 12/16 -- layer `0016` is the server half, contributor PR #380) |
| **§114** | a CONFIG ROW is arithmetic, not scheduling: `nbatch_fa` is a rounding constant, so a row that moves it moves the arch's greedy text and owes a `--family-switch` point, a re-record of that arch's references AND a build-time escape that restores the row (and its fence) exactly | doctrine (r405, block `0004`, issue #401) |
| **§115** | a device-built bitmap the next kernel TRUSTS is a correctness dependency: its memory type is an arm (fine-grained), the text hash cannot see its absence (so the census must be non-vacuous), and a platform variable belongs behind a kill switch with a loud fallback | doctrine + fix (r407, block `0012`, issue #398; `scripts/gate-gather-mask.sh`) |
| **§117** | a "bit-identical" fold is a claim about the EMITTED per-launch arithmetic, so its instrument is a per-call byte compare against the launches it replaces -- not text, not perplexity, not the prefill logits -- and the portability of that claim is per ARCH (the contraction is decided per kernel and per device pass), which is what an arch-gated default set means: gfx1151 compared equal and is on, RDNA2/CDNA and the non-AMD backends are off with `=1` as the escape hatch.  Two corollaries: a reorder that exists to FEED a matcher belongs to that matcher's switch (a kill switch that leaves the reorder running is a different graph under a name that says it is stock), and the fold's value must pass an empty `asm` before an F16 cache cast or the compiler folds the product into the conversion and rounds once where the standalone path rounds twice | doctrine + fix (r428, block `0011`, contributor PR #402; `scripts/gate-gemma4-decode-fusions.sh`, `benchmarks/2026-12-04-gemma4-decode2-fusions.md`) |
| **§116** | a graph-shape matcher is code that DIES SILENTLY: upstream re-expressing the same chain (a per-expert scale moved onto the matmul operand) makes the matcher dead code, a bit-identical fusion that stops matching reads the same text as one that runs -- so the census is the claim -- and a fusion that reuses its input's memory needs its OWN alias rule, because the general no-overlap checker does not protect it, it disables it | doctrine + fix (r411, block `0011`, contributor PR #396; `scripts/gate-gemma4-decode-fusions.sh`) |
| **§122** | a fused TWO-DESTINATION arm owes the `-1` slot its zero in every destination it writes (an unwritten one reads back NaN), and "no test can select this arm" must be checked against the test matrix — `-o MUL_MAT_FUSION` selects the routed MMQ pair on its `skip=1, 17-token` row | doctrine + fix (r491, blocks `0011`/`0012`; `TODO` #405 retired) |
| **§123** | a fused mixer for a Q6_K **or Q8_0** up weight must either **replay the unfused chain bit for bit** (then it may be default-on with a kill-switch) or be recorded as an over-limit numeric arm; r514 shipped the Q6_K mixer as a numeric arm (0.0225-0.0239 / ~93.8 %) and **r564 made it exact and default-on**; the Q8_0-up mixer was 0.0226 / 93.9 % on UD-Q4_K_XL at ub 8 and **r567/A2 made it exact and default-on** (exact down/inject ksplit nwarps + BPR 8/10 up butterfly + BPR=320 unroll and `y_v` finisher; -0.000000 / 100.000 % vs chain on Qwen4 UD-Q4_K_XL in-domain ub 8 layer/tensor, STEW675 lowrank-320 and gfx1100/gfx1151, greedy identical, width probe maxdiff 0, census `band320-rows-exact`), with `LLAMA_FUSED_HC_MIX=0` the chain fallback (and `LLAMA_HC_MIX_Q6K=0` for the Q6_K pair); the BF16-hc 0.000000/100 % reading is a different class/point and stays rounding-level, not a text-hard arm; a shared op constructor that admits a new type pair still owes the CPU reference and `test-backend-ops` oracle | doctrine + fix (r514/r564/r567, blocks `0003`/`0010`/`0012`, contributor PR #516; `DIAGNOSTIC.md` §59) |

---

**How to read an entry.**  Every `§` has a row above.  `doctrine` = read before shipping · `current` = live
behaviour · `fix` = a closed finding, kept because the *rule* it produced still binds.  The entries exist in
three shapes: `§§1-10` are the **Background** block below (the k-quant rounding-order doctrine they all rest
on), every numbered section after them is a **full entry**, and `§§77-81`, `§§90-93`, `§§100` and `§§101` are
**row-only** -- their whole record is the row plus the `WORKLOG.md` entry it names (§96 and §97 are full entries
that share one correction, and every entry from §105 on is a full entry).  A fact that changes is corrected in place, tagged with the revision that
changed it; the dated narrative is always `WORKLOG.md` or the `benchmarks/` record.

## Background: why a rounding-order change matters (§§1-10)

All of these are one shape: **the same real-number result through a different order of fp32 additions**.
Stock is not the mathematically special order; it is the *reference standard* that shipped first, so
"bit-identical to stock" is a **reproducibility** requirement (golden vectors, audit trails,
`verify == decode`), never a correctness one.

* **§1** the k-quant VDR work (pre-V2.0 "block 10", now **block 07**) does not make decode more or less
  correct than stock; it computes the same real-number result in a different addition order.
* **§2** two mechanisms only: the VDR constants (`VDR_Q4_K/Q5_K/Q8_0 2->4`, `VDR_Q6_K 1->2`) and the
  RDNA3_5 parameter table (`nwarps=2` for Q8_0 on gfx1151, split out of the RDNA2 fallback).
* **§3** the dot products are exact (`ggml_cuda_dp4a` is an integer SIMD dot, the scale is one multiply);
  only the fp32 accumulation rounds, and the per-thread serial chain and the cross-thread butterfly are
  identical to stock.
* **§4** `blocks_per_iter = vdr * nwarps*warp_size / qi` and `kqs = vdr * (tid % (qi/vdr))`, so VDR changes
  which partials feed which leaves -- and it does **fewer** serial rounding steps per thread (~17 % fewer
  fp32 adds), not more.
* **§5** "bit-identical to stock" is reproducibility, not correctness; reproducing it means reproducing
  stock's exact association order, which is why the block is structured as one excludable patch.
* **§6** speculative verify runs the same `mmvq` kernels at `ncols_dst = n_draft + 1`, and VDR is per-type
  with `ncols_dst <= MMVQ_MAX_BATCH_SIZE` forcing decode's `nwarps`, so the drift composes orthogonally
  (greedy may flip a near-tie; a stochastic sampler's distribution is preserved, PPL bit-unchanged).
* **§7** measured on gfx1201/ROCm 7.14: max abs logit diff **0.184** against a build without the block
  (flash-attn on/off is the 0.203 yardstick), ~20 % relative probability on that one token, **PPL
  bit-identical**, 1 of 3 greedy prompts diverging at one character.
* **§8** greedy output is fully deterministic *within* a build (the variance is across builds), so judge a
  change on distributions and on within-build text identity; to reproduce stock bits, drop block **07**
  (V2.1) and re-cut the series -- it is mid-series and later blocks edit the same `mmvq.cu` region.
* **§9** the fused-MoE `mmvq` rewrite (block 08) is a **second** decode-numerics source: the 2026-09-02 fix
  restored `ncols 2..8` and `ncols == 1` with `K >= 4096` to the K-split kernel, leaving `ncols == 1` with
  `K < 4096` (MoE down/router and other short-K projections) as the remaining surface.
* **§10** `launch_fattn`'s `parallel_blocks` used to key off `ntiles_dst` (a function of `Q->ne[1]`), so a
  decode and a verify grouped the online-softmax partials differently (issue #25); block 00 evaluates it
  as if `n_q == 1` for every `n_q <= 8`.  `n_q == 1` can still differ from a verify batch, because the FA
  *kernel* is chosen from `Q->ne[1]` -- a decode-vs-verify difference, not a draft-length one.

## 11. The real purity range: `n_max <= 7`
The boundary is on the **verify batch width** (`K = n_max + 1`), not on `n_max`.  Two causes, one fixed and
one deliberate:

* **Cause A (FIXED):** the size-based all-reduce dispatch switched to NCCL above a per-device-count element
  count, and the two paths are not bit-identical (the internal pipeline BF16-round-trips).  Under `-sm
  tensor` the reduced tensor scales with the batch width, so a 7-token verify crossed the old 2-device
  limit.  Crossover is now **131072**, and MTP throughput *rose* (+12 % at `n_max` 6 and 12) because the
  internal pipeline is faster there.
* **Cause B (deliberate):** the FA tile->WMMA switch at `Q->ne[1] > 8`, and (with FA off) the
  `mmvq`->`MMQ` switch at `ncols == 8`.  Beyond the band the fast kernels reduce in a different order;
  keeping the guarantee would mean giving up WMMA for 9..N-token batches.  There is **no corruption** in
  1..15 (deterministic recurrent-state sweep).

**The last pure width is 8 rows, and the notice threshold is exact, not conservative (r283).**  There is no
"the batcher corrects the offending row" margin to spend: every row of a verify batch is sampled by the
target (`common_sampler_sample_and_accept_n()` walks `idxs[0..draft.size()]`, one `common_sampler_sample()`
per row, and the token at the first mismatch **is** the row's token, emitted as-is).  So a flip at any row
changes the text, and the first width that can flip is the first width on the other kernel family.  Measured:
`W = 1..8` is one logits class and `W = 9..16` another (27B UD-Q4_K_XL, 2026-09-13, with FA disabled too, so
it is not only the FA chooser), i.e. `n_max 7` is pure and `n_max 8` is the first impure depth.  The
`--spec-draft-n-max > 7` notice therefore starts exactly where the guarantee ends.  Two caveats worth
keeping: the FA chooser divides by `ncols2` (`Q->ne[1] <= 16/ncols2` and friends in `fattn.cu`) and the
per-type MMVQ caps differ (NVIDIA's Ada/Blackwell tables return less than `MMVQ_MAX_BATCH_SIZE`), so "8 rows"
is a measurement on the validated head shapes, not a shape-independent theorem; and do not reason "the next
token is re-sampled at W=1 so depth+1 is safe", because the mismatch row's token is emitted before any
re-sample happens.  **The delivery's own dense MMVQ band moves the boundary out to 16 columns for a weight
whose output-row count is not a multiple of 128** (RDNA4/RDNA3_5, `ggml_cuda_should_use_mmvq()` declines the
shape and the band takes it, `ne11 <= MMVQ_MOE_MAX_BATCH_SIZE = 16`): measured 2026-11-28 with an op-level
per-column probe (`archive/work/batch-composition-determinism/`), `N = 1..16` is ONE numerics class at `M x K` =
100x4096 and 32x4096, and `GGML_CUDA_DISABLE_MMVQ_DENSE_BAND=1` restores the `N = 9` boundary on the same shape
(`WORKLOG.md` 261128.011).  The boundary is therefore **per layer, not per model**: one layer drawn from the
band is enough to make a whole-model W=9..16 step impure, which is what the 27B measurement above reads.

**Rules.**  Establish a boundary with the **raw-logit probe, not the text gate** -- text equality is
evidence *for* purity, never *against* divergence, because near-ties are rare.  Above the range, gate on
acceptance + MTP-vs-plain throughput; adaptive MTP's `n_max = 12` is deliberately outside it (and upstream
is worse: `9cf3bf256` diverges at the first width step on CPU).  **Say it out loud when a speculator puts
the user there by default** (r283): the draftless n-gram family has no clamp into the band and
`--spec-ngram-mod-n-max` defaults to 64, so `common_init_from_params` prints the same trade there, naming
the knob that narrows it.

**RDNA3_0 joins the band (r95).**  The boundary is about the *kernels* a width selects, not about an
architecture, so RDNA3_0 (gfx1100-1102) gets the same verify-band fusions RDNA4 has had since r78: the
2..8-token Q8_1 pre-quantize fusions (through the one `ggml_cuda_should_fuse_mul_mat_vec_q(...,
verify_band)` predicate all three share), the direct GDN conv for 2..255-token batches, and the batched f32
`GGML_OP_CPY` run.  It is a **purity** claim, measured at the widths: 6/6 cells (27B / 30B-A3B / 35B-A3B at
`P=256` and `P=3584`, `KV=q8_0`) read the same row-0 `W=1..8` hash on the default arm and on every
kill-switch arm, worst maxdiff **0**; greedy text identical (`none` vs `draft-mtp n3`, 400 tokens), prefill
KLD `-0.000000` / `100.000 %`, acceptance unchanged (R axis `0.52065`, acc per pos (0.722, 0.500, 0.340)).
RDNA3_5 stays excluded (`0x1150` is outside `GGML_CUDA_CC_IS_RDNA3_0`) and measured inert on gfx1151.
**gfx1101-1102 are inside the predicate but not explicitly validated**, and RDNA3_0 multi-device is an
accepted gap (`TODO.md` #79).

Record: `archive/work/rdna3-verify-fusions/RESOLUTION.md` (the per-cell hash table);
`archive/work/sm-tensor-plain-vs-spec/FOLLOWUPS-2026-09-11.md` Part 3.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §11.

## 12. The guarantee depends on the KV-cache type

| K/V (same type) | status |
|---|---|
| f16, bf16 | pure — the reference configuration |
| q8_0, q4_0 | **were impure** (`W=1,2` != `W=3..8`) — fixed by §14 |
| q4_1, q5_0, q5_1, iq4_nl | pure, but through the generic F16-staging fallback (~3.4x slower at the time) |

**Rule:** the impure set was exactly the two types with a *fast native* both-quantized FA path, so this is
a **trade, not an oversight** — any future native path must be width-invariant by construction.

## 13. qwen4exp's hyper-connection band is `1 <= nt <= 8`

`HC_MIX` / `HC_COMBINE` were gated to a single-token batch, so decode and verify took different arithmetic
(98 dispatches at `W=1`, **0** at `W>=2`).  The whole decode/verify band (`HC_FUSED_MAX_TOKENS`) now runs
the fused ops with the token index on `blockIdx.y`.  **Caveat:** a `<= 8`-token *prefill* chunk takes the
fused path too — indistinguishable from a verify batch, which is the point.

## 14. F1: the FA chooser spanned two kernel families inside the band

§12's `q8_0`/`q4_0` impurity was `ggml_cuda_get_best_fattn_kernel()` returning **VEC** for `n_q <= 2` with a
quantized K/V and **TILE** from `n_q = 3`.  Both VEC conditions sit inside the band, so the branch is
deleted and the band is TILE throughout.  Measured (3x gfx1201): 4B q8_0 `W=1..8` all `31a0c1bace68` (1 GPU),
`abebfb93` (2-GPU tensor), `7fe106f5` (3-GPU); 27B q8_0 KV `plain == n_max 3 == n_max 7` = `3537bc2b36be`.
Every new value equals that config's **previous verify** value, so only `W = 1,2` moved: MTP is
bit-unchanged and the cost is decode-only (-0.9 % 4B / -0.5 % 27B tg128).

**F3 reframing:** §12's "no native FA kernel" explanation is wrong in detail — `q4_1`/`q5_0`/`q5_1`/
`iq4_nl` are rejected by `ggml_cuda_fattn_kv_type_supported()` unless `GGML_CUDA_FA_ALL_QUANTS`, so
attention takes the generic fallback: width-invariant by construction, hence pure.

**Harness lesson:** apply backspaces, strip the banner and the `[ Prompt: … ]` footer before hashing
`llama-cli` output, and always run a control that must agree.

## 15. F2 cause 2: upstream's per-type mmvq caps were numeric boundaries inside the band

`get_mmvq_mmid_max_batch_*` sizes `mul_mat_vec_q_moe`'s launch bound *and* chooses mmvq vs MMQ, and the two
reduce in different orders — so every cap boundary inside the band is a numeric boundary.  (It is a
graph-identical bug: the same node counts at `W=4` and `W=5`; the mixed-quant UD file is what exposes it.)
**Fix:** floor the cap at `MMVQ_MAX_BATCH_SIZE` for every AMD lookup and size the MoE kernel's launch bound
at the band.  Every call site is `MUL_MAT_ID`-only, so dense models cannot be affected.  Result: `W=1..8`
one hash per split (each equal to that split's pre-fix `W=1` value), `n_max 7` **+16-18 %**, and
`llama-batched-bench` `pl=5..8` **+14-26 %** — upstream's caps were costing exactly the speculative-verify
widths on RDNA4.

## 16. Cause 3: the QSA dense decode arm was `n_tokens == 1`

The indexer has three arms (dense+store below the selection width, the dense arch policy, the sparse top-k
selection) and arm 2 was gated on `n_tokens == 1`.  From the first decode graph (`n_kv = 2304 > 2051`)
`--spec-type none` took the dense arm and `draft-mtp` took the sparse one — the same state, two attention
regimes, purely from the batch width.  **Fix:** `QSA_DECODE_BAND = 8` (arm 2 takes `n_tokens <= band`);
prefill keeps the sparse arm.  `plain == n_max 3 == n_max 7` = `804de0576868`.  The band became
depth-derived in §32.

## 17. The MoE shared-expert epilogue is band-uniform too

The fused down epilogue was gated decode-only, with an in-code note that the fused gate reduction does not
reproduce the standalone `mmvq` order.  **Fix:** the kernels are token-generic (one warp per token; one
block per `(output row, token)`) and the whole band takes the fused path with **`nwarps` pinned to the
single-token value** — `calc_nwarps` returns 4 for `ncols_dst 1..4` but 2 for `5..8`, and `nwarps` sets
`blocks_per_iter`, i.e. the reduction order.  `W = 1,2,3,4,8` all `ac8825358d9adfda`;
`GGML_CUDA_DISABLE_SHEXP_DOWN_GATE=1` gives the uniform unfused reference.  The band's `pl=8` cost was
repaid structurally in §24.

## 18. The QSA sparse gfx1151 width-dependences did not reproduce

Re-measured with the current delivery, neither recorded width-dependence holds: the fused indexer score is
byte-identical to the per-op chain, and the residual split was **§25's** RDNA3_5 single-token mmvq fusion
(reproduced exactly with `GGML_CUDA_ENABLE_RDNA3_5_SINGLE_TOKEN_FUSIONS=1`).  Default gfx1151 configs are
pure (dense decode on every KV type; deep sparse decode at ~74K on f16 and q8_0).  The remaining forced-arm
q8_0 shallow residual was root-caused to (a) the `embeddings_nextn` export deferral (§28) and (b) the
flattened indexer score crossing `MMVF_MAX_BATCH_SIZE` (§29) — both fixed, gfx1151 re-validated
2026-09-12 (14).

## 19. Purity first: the measured trade
**A purity fix may cost a few percent of raw non-MTP throughput; that is not a gate failure.**  The
asymmetry is structural: the draft's proposals *are* decode steps, so any arithmetic difference between
decode and verify shows up as draft-vs-verify disagreement, and lost acceptance costs a multiple of what the
"faster" path saved.

**Gate for a purity fix:** (1) **correctness** -- `plain == draft-mtp` across the whole band (`n_max <= 7`)
on every supported KV type, or a documented reason the regime is unreachable by default; (2) **MTP** -- pos-1
acceptance >= ~0.45 and `draft-mtp` >= `plain` at the default depth (`n_max 3`; a *fixed* high depth may lose
-- that is over-drafting, not a regression); (3) **perf** -- no hard requirement at the wide verify widths:
record the delta, file the follow-up, land the purity fix first, and prefer the side whose arithmetic is the
**decode** side.  Corollary: a "win" measured before a purity fix may have been measured on a
width-dependent path.

**Two corollaries (r93, r95).**  *Admitting an architecture to a band is a purity claim*, so it is gated by
the `W = 1..8` probe on every model class the band reaches (not by a throughput number), and it is only safe
because each fusion is already bit-identical to the path it replaces -- only the arch predicate changes.
*A shape-scoped launch parameter must be forwarded to every kernel that reproduces that launch*: the fused
single-token kernels replace a dense mmvq weight launch, so they must call the same `calc_nwarps_weight(...)`
selector, or `W=1` runs a different warp count than `W=2..8` (`§20`).

Numbers: §17's fix -2.4 % at `pl=8` for acceptance 0.51 -> 0.817 (167.3 vs 96.9 t/s); §16's -1.5-2 % at
`pl=5/6` for +28 % (63.9 vs 50.1); the r93 scope slip read 0.150 (35B-A3B) and **3.35** (gemma-26B) on the
width probe; the r95 admission is 6/6 cells at maxdiff 0 (§11).

Record: `archive/work/nwarps/` (r93), `archive/work/rdna3-verify-fusions/RESOLUTION.md` (r95).

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §19.

## 20. A newly enabled KV-cache type is a new kernel family

Each newly reachable (K,V) diagonal gets its own `W = 1..8` sweep on every split, its own
`plain == draft-mtp` text gate, its own MTP acceptance reading, and (per §21) the oracle and perplexity
comparison.

* **On gfx1201 the enabled types are band-uniform by construction** — a quantized cache always takes TILE
  with the launcher's F16 staging (that is F1, §14).  The new diagonal instances exist for the other
  backends and for predicate consistency.
* **A type the model's *other* attention ops cannot read is a correctness trap.**  qwen4exp + a quantized
  cache + `-sm tensor` aborted in the meta splitter because the graph kept building the fused sparse QSA
  op for a type its kernel cannot read, so that op was never split.  Block 14 now takes the dense masked
  path when the cache type is not QSA-native.  When a type is enabled for one op, check **every** op that
  consumes the cache, in every split mode.

## 21. A shared staging tile makes a block head-homogeneous

The QSA kernel gives one block up to `QSA_MAX_HEADS = 16` query heads (one warp each) and stages **one**
K/V tile for all of them, with each thread adding *its own head's* K/V offset.  That is only valid while
every q-head in the block maps to the same K/V head.  qwen4exp is 24 q-heads / 2 kv-heads = **gqa 12 < 16**,
so heads 12..15 wrote the *second* K/V head's rows into the same smem slots.  The chunking is now
`min(QSA_MAX_HEADS, gqa_ratio)`.

**The general rule:** whenever several heads/sequences/rows share one staged buffer, the block's work
partition must be homogeneous in every index that the *staging* reads but the *compute* does not re-apply.

**Why nothing caught it:**

1. **Width purity cannot see it** — the bug is perfectly width-uniform (every width takes the same wrong
   rows).  An internal consistency gate can prove widths agree with *each other*, never that they agree
   with the definition of the op.
2. **The probe was blind to the op** — `GGML_OP_FLASH_ATTN_QSA` is only built above the indexer selection
   width (`indexer_top_k + r - 1` = 2051) and the probe's `n_ctx` is 2048.  Run the QSA gate with
   `LLAMA_QSA_DENSE_SHORTCUT=0 LLAMA_QSA_DENSE_DECODE_UNTIL=0`.
3. **MTP acceptance points the wrong way** — draft and target run the same wrong attention, so the
   corrupted pair is self-consistent and accepts *more* (0.65 vs 0.49).  Acceptance is a quality signal
   only when both sides are known-good.
4. **What does catch it:** the **CPU reference** (`test_flash_attn_qsa`, 18 cases across KV types, cache
   widths, head sizes and `n_tps` — old kernel NMSE ~1.0, fixed < 5e-4) and the **dense masked path as an
   oracle** (PPL 7.3269 old vs 6.5306 dense; fixed 6.5267).  Keep the oracle in the test suite.

## 22. `iq4_nl`: the type is not the only thing an enablement touches

`iq4_nl` is a first-class FA cache type; the full checklist (§20) ran: pure everywhere, text
`acd18ad2d55c` (tensor) / `a38a6e2d8efa` (layer), MTP pos-1 0.757, `FLASH_ATTN_QSA` 22/22.

Three lessons that generalise:

* **A type rejected by the FA probe hides *unreachable code paths*.**  The non-contiguous staging
  converter never listed `iq4_nl`, and `launch_fattn` calls it unconditionally when K/V is a *view* — so
  the enablement turned a dormant `nullptr` into a null-pointer call on the first token (found by
  `test-backend-ops -o FLASH_ATTN_EXT`, whose 336 `iq4_nl` cases had only ever been skipped).  When a
  predicate starts accepting a type, assume its coverage in every consumer is stale.
* **"The type is 3.4x slower" is a statement about the pre-state, not the type** — that number was the
  no-FA path; with FA it is within 2 % of f16 on dense models.  Record the pre-state *with the regime*.
* **A type-specific cost can live outside the type's kernels** — the qwen4exp `iq4_nl` prefill delta is
  host/launch-side (`rocprofv3 --kernel-trace` + a full-graph dump; identical kernel sums and an identical
  1010-node graph).  Prove it with a profile before optimising.

## 23. A silently dead chain: the shadowed variable

An *outer* `ggml_tensor * kq_mask_top_k = nullptr;` was shadowed by a new local inside the mask chain, so
the dense masked arm attended with **no mask at all** (random-text PPL `1.0205` broken vs `19.0589`
healthy; qwen4exp `1.0558` vs `6.49-6.55`).

1. **A graph tensor with no consumer is silently dropped** — the chain was unreachable from the output, so
   it was never emitted, the packed mask was never allocated, and its `if (self_kq_mask->buffer)` fill guard
   skipped filling it.  "Created in the graph" proves nothing about being *filled*.
2. **When an executed-graph dump is *missing* nodes, suspect the graph builder, not the allocator.**
3. **`-Wshadow` would have caught this class outright** (see `archive/work/shadow-warnings/`).
4. **The leak instrument to reach for first is random text** — a model that can see the target predicts
   even noise; repetitive text scores ≈1 in a healthy build too.

## 24. The cost of a band amendment can be structural, not arithmetic

The §17 amendment's `pl=8` −2.4 % was the *launch shape* (`grid = (nrows, ncols)`, one block per
(output row, token): the down-weight row re-read per token and both barriers, the cross-warp reduction and
the epilogue duplicated per token), not the invariant.  A `ncols_dst`-templated kernel with the token loop
inside the k-block loop made it **+3.1 %** with zero numerical change.

1. **Band-uniformity constrains the arithmetic, not the launch shape.**  When a band fix costs a few
   percent, ask whether the cost is the *invariant* or the *shape* it was implemented with.
2. **The strongest control for "this changes nothing" is two binaries, not one hash** — keep both
   `libggml-hip.so` builds of the tip and swap them (`tools/sobench.sh`), so the two builds agree *with
   each other* at every gate.
3. **A no-op at the gate config can still be a large wall-clock win** — measure both.
4. **Check the premise of your own control** — the assumed "plain" reference model did take the RDNA4
   routed-compact MMQ dispatch (`rocprofv3`: 480 launches per `pp512`/`ub512`), so the usable control was
   the dispatch's *reach*, not the model choice.

## 25. The RDNA3_5 single-token-only mmvq fusions are not decode/verify bit-identical

Two fusions route `W=1` through kernels that do not reproduce the standalone arithmetic: the **dense
gate+up+GLU** fusion (`mmvq.cu` restricts fusion to `ncols_dst == 1`) and the **MoE weighted-down tail**
(RDNA3_5-only, single-token by shape fingerprint).  Measured (qwen4exp UD-IQ4_XS, f16, gfx1151):

| config | `W=1` | `W=8` |
|---|---|---|
| default | `8abc6206d1e80709` | `453eaa618738273d` |
| `GGML_CUDA_DISABLE_WEIGHTED_DOWN=1` | `8d036a7b8c8a5ce5` | `453eaa618738273d` |
| dense-GLU fusion disabled | `969940599c5426e9` | `453eaa618738273d` |
| **both disabled** | **`453eaa618738273d`** | **`453eaa618738273d`** |

**Fix:** skip both on RDNA3_5 unless `GGML_CUDA_ENABLE_RDNA3_5_SINGLE_TOKEN_FUSIONS=1` (A/B).  Post-fix
`W = 1,2,4,8` is one hash per config (qwen4exp f16 `453eaa61`, q8_0 `113696b9`, MoE `18999a78`); the
gfx1201 path is untouched.  **Cost** ≈ −0.9 % `tg128` on qwen4exp, prefill flat (§19's trade).  The
follow-up that would restore it: make the fused `ncols_dst == 1` kernel reproduce the standalone reduction
instead of skipping the fusion.

**Scope:** this is *within* the 8-wide band — it broke draft-vs-verify purity at `n_max <= 7`.

## 26. A regime policy is only pure if the band takes one arm — including the prefill half

**An arm may only be selected from state that is identical for every graph computing the same sequence
position: the `n_tokens` *band* (`<= QSA_DECODE_BAND` vs above) and `n_kv`.**  The prefill arm is defined
as `n_tokens > band && n_kv < threshold`, disjoint from the decode arm by construction.  An arm gated on
`n_tokens == 1` is what broke it in §§16/32.

**The prefill arm ships disabled, and that is its purity guarantee:** `LLAMA_QSA_DENSE_PREFILL_UNTIL`
defaults to `0` = QSA prefill always (the documented arch policy), so the delivered default selects one
arm at every depth and no reference hash moves.  Verified byte-identical to the pre-amendment build
(f16 `0fc4910d5824`, q8_0 `e8f8bba3942b` on gfx1151).

Corollaries if it is ever enabled: a regime knob is a quality knob and the default is the arbiter; a
self-limiting arm cannot lose at depth (long prefill keeps the faster sparse chunks).

## 27. A rollback bound is a purity bound

Only the **sequential** GDN kernel writes the `K = n_rs_seq + 1` snapshot planes; the whole-batch chunked
kernel writes slot 0 only, so it is safe for a batch only if that batch is never rolled back into.  The
original constant ("a batch longer than `max(K, 16)` cannot be a verify batch") was false for ngram-style
long drafts, so the bound now comes from the widest speculator draft:
`n_rs_batch = common_speculative_n_max() + 1`, consumed as
`GDN_CHUNKED_MIN_TOKENS = max(K > 16 ? K : 16, n_rs_batch)`.  A whole-batch rollback also needs a
**pre-batch plane** (`0 < n_tokens < K`), which the graph copies into slot `n_tokens`.

**Superseded in part by §88 (r282, issue #309).**  The `n_rs_batch` floor on the *kernel-selection*
threshold is gone: it was redundant once the fixed-`D` tail existed, and it made the speculator SET choose the
prefill split (so `ngram-mod`'s default width changed the model's own text).  What survives from this entry,
unchanged: `n_rs_batch` as the `seq_rm` guard and the slab's verify-band width, the pre-batch plane, the
tail, and the rule below.  Read §88 for the current threshold.

**Current state (r91, 2026-10-19).**  The bound is **enforced, not observed**: `common` sets
`cparams.n_rs_batch = common_speculative_n_max() + 1` over **every** speculator type (draft
simple/mtp/adaptive/eagle3/dflash/dspark *and* ngram simple/map/mod/cache, so ngram-mod's default n_max 64
gives 65), `llama_context` floors it at `n_rs_seq + 1`, and the GDN op's threshold is floored at it — so a
speculative verify batch can never take the chunked path.  The campaign's "ngram is an exposure" claim was
wrong.  The remaining source of a partial rollback is a **non-speculator** rewind into a prefill batch
(server cancel / `--cache-reuse`), which block 10's fixed-`D` sequential tail covers: the last
`D = max(K>16?K:16, n_rs_batch)` tokens of a single-sequence prefill batch run the sequential kernel in the
same launch (`GGML_CUDA_GDN_TAIL=0` is the A/B; probe NMSE 0.65 → 1e-3).  The **issue-#131 warning** was a
stale per-sequence tracker entry (block 03 now folds every ubatch in).  Record:
`archive/work/rs-rollback-boundary/RESOLUTION.md`.

**Rules:** every batch that can be rolled back into must run the kernel that writes the snapshots it will
read; derive the bound from the speculator, not from the snapshot depth; keep the guard as a real
invariant check.

## 28. An export-only tail must not redefine the logits path

An extra graph output (the MTP draft's `t_h_nextn`) may add work but must not move the arithmetic of the
*logits* path.  The trap: an unmasked export needs a hidden row for **every** token, so the last layer's
output-row gather was deferred until after the export was taken — and the last-layer tail then ran on the
full prefill ubatch instead of the gathered rows, shifting the prefill's last-position logits by a ULP
(`ad3acaa7…` vs `b624a79f…`).

**Fix (block 10):** always gather the output rows before the tail (exactly what `--spec-type none` does)
and build a **second, full-row tail** whose only consumer is `t_h_nextn`, only when the export is on and
the chunk drops rows.  It must be expanded explicitly (`ggml_build_forward_expand`) — `ggml_set_output()`
alone does not add a tensor to the graph.

**Generalise:** when a graph gains an output read by a different consumer, check the batch width of every
node the logits traverse, and prefer "compute the logits path exactly as the plain arm does, then compute
the export separately".

## 29. A flattened batch is not a token count

The "keep a verify batch on the MMVF family" guard keys on the matmul's `ne11`, which is the token count
only while N is the token count.  The QSA indexer score carries the **indexer heads** in N, so its `ne11`
is `4 * n_tps`: from `n_tps = 3` decode stayed on MMVF (`ne11 = 4`) while the verify batch fell to MMF
(`ne11 = 12`), and the families accumulate differently.

**Signature:** bit-identical to decode for many steps, then one divergence at a fixed position (a
selection flip, not drift); the greedy text may stay equal, so only a per-step logits replay (`mstep`)
sees it.

**Fix (block 10):** `MMVF_MAX_BATCH_SIZE_FLAT` (`= 32`) with `mul_mat_vec_f` instantiated for
`ncols_dst` 9..32.  **Rule:** the band guard's "batch size" must be the **maximum flattened N** the op can
produce in the band; audit any matmul whose N is a per-token × per-head/expert/group product.

## 30. A support predicate decides the *layout*, and the layout decides an address-gated fusion

A CUDA `GET_ROWS` predicate required `ne[0] % QK_K == 0`, so a 128-wide `iq4_nl` indexer-key gather was
rejected and that node ran on the CPU (13 host round trips per prefill graph, GPU busy/span 0.62 vs 0.96).
Widening it re-addressed the whole compute buffer, and the MoE-router `topk_moe` fusion is selected by
**buffer-address overlap** — so the model output moved (`c0d44c479ee1` → `14a1a3f257f4`) even though the
moved op itself is bit-exact.

**Rules:** a support predicate is a correctness surface for *layout*, not only for reachability — when you
widen one, re-run the full gate set, the observable can move in a *different* op.  And an
address-overlap-driven fusion whose arithmetic is not bit-identical makes the output allocation-dependent
(pre-existing upstream behaviour; the delivery's own invariants are unaffected because coverage is
width-uniform within a config).

**Instrument:** `GGML_SCHED_DEBUG=1` prints the per-graph split count, `=2` the per-node backend — cheaper
than a profiler for "which op left the GPU".  Both need **`-lv 5`** (`-lv 4` prints nothing).

## 31. An address-selected fusion must be bit-identical to the path it replaces

The fused MoE router (`ggml_cuda_op_topk_moe`) is selected by buffer-address overlap but was **not**
bit-identical to the generic `soft_max → argsort → get_rows → norm` chain, so the output was a function of
the allocation plan.  Three fixes make it transparent:

* **softmax reduction order** — the generic path's per-"virtual warp" butterfly then cross-warp phase, not
  one flat butterfly over `l + i*32` (36 % of random 512-value rows differed by up to 2.4e-7 relative);
* **normalization** — accumulate in `reduce_rows_f32` order and **divide**, not multiply by `1/sum`;
* **argsort tie-break** — the generic CUDA bitonic sort is non-stable; the fused argmax broke ties by
  smaller index and CUB's sort is stable.  The bitonic comparator now breaks ties by index (ties are real:
  4 occurred in one qwen4exp run).

**Rules:** a fusion selected by memory addresses must be numerically transparent; a non-stable sort is a
latent fusion hazard; verify with the kill-switch (`fused == GGML_CUDA_DISABLE_TOPK_MOE_FUSION=1` for every
native KV type on both split modes), not just `plain == draft-mtp` (both paths are internally width-uniform).

## 32. A decode/verify band policy must scale with the configured draft depth

`QSA_DECODE_BAND = 8` was a fixed constant while the verify width is `n_max + 1`.  Once the clamp moved
from 7 to 15, a depth-8..15 verify became a 9..16-token batch: above the indexer selection width
(`indexer_top_k + r - 1` = 2051) the W=1 decode took the dense arm and the verify fell to sparse — the
"diverges after ~2051 tokens" qwen4exp depth-15 bug.

| build | `W = 1..8` | `W = 9..16` |
|---|---|---|
| pre-fix | `643a8166d8dad677` | `1354757f9daf03db` (= the forced-sparse hash) |
| post-fix | `643a8166d8dad677` | `05be2f7f30dbc426` (the dense arm) |

**Fix:** `qsa_decode_band = max(QSA_DECODE_BAND, cparams.n_rs_batch)`; default configs leave the band at 8
and are byte-identical to the pre-amendment build.

**Rules:** derive a band constant from the quantity it is matching; a bug that only fires past a regime
threshold needs the threshold crossed in the test (the 1..8 probe was green because below 2051 the shortcut
arm covers every width); a depth-policy change re-runs the width matrix for every model family it touches.

## 33. A gate must run the content the axis intends, long enough to reach steady state

The four-axis adaptive-MTP gate was first run with the model's default reasoning mode at `-n 256`, which
invalidated it in both directions: the "code" axis never reached code (it measured the thinking trace,
acceptance 0.56 instead of 0.89-0.92), and `-n 256` measures warm-up, not the mode (code axis −5 % at 256
vs **+28 %** at 3000 — the ranking inverted).  Purity above `n_max 7` is a probabilistic near-tie property,
so it needs enough tokens to hit one.

**Rules:** run the gate at a length matching the workload (`-n 3000`, `-n 2000` floor); pin the content
mode (`--reasoning off` for P/C/K, `on` for R); a spot test that passes is not evidence a long run passes.

## 34. A K/V staging policy is a decode-depth policy

The V4/V5 native-staging arms were documented as a *memory* feature with decode "unaffected".  For a
quantized K/V the F16 staging pass is a **whole-cache conversion that runs every decode step and scales
with `n_kv`** — so the staging source is a decode-depth policy and can be the load margin: 27B q8_0
`tg64` d65536 18.92 → **23.29 t/s** for ~1.2 % prefill, and the same ~744 MiB scratch was the **260 MiB**
the draft context was short at `-c 196608`.

**Rules:** a native staging arm must reproduce the launcher's conversion bit-for-bit (same-seed text, then
the width matrix, then acceptance); the policy is per type class (native is the default for sub-F16 quants,
bf16's MMA-scratch arm stays opt-in; `GGML_CUDA_FA_KV_NATIVE` is three-state: unset = auto, 1 = force on,
0 = force staging); a memory win can be a load-time win — measure the *total* budget, not the failing
allocation.

## 35. A prefill kernel config must be arch- and split-keyed

Two globals were wrong: the `ncols=64` row was a gfx1151 "halo row" applied on gfx1201 too (delivery
prefill slope ~51 % steeper than stock, crossing at ~64K), and `ncols2` is a compute-vs-bandwidth trade —
a whole card is compute-bound and prefers a divisor of the GQA ratio, a tensor split is per-GPU
bandwidth-bound and prefers the wider value.

**Rules:** key the config on the arch with host/device agreement; treat the split regime as a first-class
axis and pass it explicitly (`ggml_set_fa_tensor_parallel`, set from `split_mode() == TENSOR &&
n_cuda_dev > 1` — `llama_model::n_devices()` is **1** under tensor split, so count CUDA sub-devices);
`op_params` is not a reliable channel (the graph copy loses it); `-sm tensor` hides single-card
regressions, so screen with a `t = a + b*n` slope fit **and** measure one card.

## 36. §14's `W=1..8` purity is a measured claim — relax it for the coarse quants

The kernel-family part holds (on AMD the whole band is TILE and the KV split is width-invariant).  What
remains is a **logits-level band edge** between `n_q = 1` and `n_q >= 2` that shows up only as a
rounding-boundary lottery (measured edges: bf16 at P=200, q4_0 at P=224/256, q4_1 at P=200 on the 4B).
At the measured edge the argmax is unchanged and the delta is 0.014-0.064 against a top-2 margin of 2.2-2.7,
i.e. one to two orders below the error the coarse cache itself imposes.  Pre-existing and independent of
the native arms; the launcher dump shows the reduction structure is identical at every width, so the
cause is in the FA path's *values* (leading hypothesis: the mask-derived KV support range), not proven.

**Decision (maintainer, 2026-09-15): won't fix.**  The reward is unmeasurable (greedy token never moved,
acceptance bit-identical), and the fix adds work to the latency-critical single-token width.  The trigger
to revisit is an **argmax change** (a quality event); a hash change with a 2.2+ margin is not one.

**Doctrine, tiered by coherence:**

* **f16 / bf16 / q8_0** — the guaranteed contract is a **text/acceptance** one, and it is *tested*: the
  greedy text is bit-identical across the band (`plain == draft-mtp` for `n_max <= 7`, acceptance
  unchanged).  Logits-level purity held at every (prompt, P) tested **except bf16 at P=200 on the 4B**.
* **q4_0 / q4_1 / q5_0 / q5_1 / iq4_nl** — a good-faith effort: values bit-identical to the reference
  conversion and a uniform kernel family, but **no logits-level promise**; a near-tie may flip, argmax
  stays.  The cache is already the dominant long-context loss at these quantizations, and every retrofit
  measured cost 0.5-9 % on the axis it touched.  Use f16/bf16/q8_0 when you need long-context coherence.

## 37. A fully-masked KV group is an exact no-op
A KV group whose kq-mask entries are all `-INF` contributes exact zeros and leaves
`KQ_max`/`KQ_rowsum`/`VKQ` unchanged, so skipping it is **bit-identical**.  `GGML_CUDA_FA_MASK_SKIP` (default
on) classifies the groups per (Q stream, query tile, 256-cell group) on the packed path and batch-wide on
the derived path.

**The decode/verify band is covered since r133** (`GGML_CUDA_FA_BAND_SKIP`, default on; the master switch
must be on too).  The band keeps its round-robin KV split (block `i` owns iterations `i, i+P, ...` and only
leaves out the fully-masked ones), so the accumulation order over the rest is unchanged and a block that
owns no unmasked iteration writes the neutral partial the fixup already treats as an exact no-op.  The gate
is the band's own predicate (RDNA4 + head 256 + GQA 5..12 + `n_q <= 8`); the tile-kernel decode keeps its
`Q->ne[1] > 8` gate.

**Why it is needed.**  A `--kv-unified` cache puts other slots' cells inside the attention range and
`flash_attn_mask_to_KV_max` only trims the tail, so the band read them all; `LLAMA_SERVER_LAZY_IDLE_SLOTS`
(r130) then made "an idle long conversation in front of an active one" the common case.  With nothing to
skip it is not a tax (the padded tail group is skipped too: -0.6 % at 9.8K, neutral at 105K single-slot).

Numbers: a resident ~105K context, active 9.8K request: **50.8 -> 41.7 ms/step (-18 %)**, token ids
identical; `FLASH_ATTN_EXT` **6414/6414** including 12 decode-width packed-hole cases (`nb` 1/2/3/8,
f16/bf16/q8_0, all four band variants) -- mutating the group test to skip one *visible* group fails all 14
holes; `W = 1..8` probe PASS (worst maxdiff 0), `plain == draft-mtp` text identical at `-n 3000` (1 and 2
GPU `-sm tensor`).  `§38`'s `--kv-unified` non-determinism applies: use a sequential schedule or
`test-backend-ops` as the oracle.

Record: `benchmarks/` (the r133 record), `archive/work/unified-cache-decode/`.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §37.

## 38. The guarantee is scoped to a fixed batch; `--kv-unified` serving is not deterministic

The bit-identity invariants hold for a **fixed** batch.  They do not promise that a *concurrent server* is
run-to-run deterministic, and it is not — the batch composition changes the kernel and reduction order.
It reproduces on **one GPU** with no all-reduce, so it is not the hybrid AR or `-sm tensor`; sequential
requests on the same server are byte-identical.

**The exact rule (closed 2026-10-19):** it is **unified KV** specifically.  A sequence's result is a function
of its KV cells' tile indices **modulo the per-launch KV-split period** (`pb × nbatch_fa`; `pb` is
`parallel_blocks` for the tile kernel, derived from the *shared* view length, and the fixed band `P`
otherwise).  A shift by exactly one period is bit-identical; any smaller shift can flip a near-tie.
Under `--kv-unified` every new **decode** token takes the shared head, so the residue follows the
co-resident session's allocation history.  Measured on r91 (gfx1151): period 960 cells on the 4B, 1920 on
35B-A3B, both verified bit-identical under a one-period shift.  It reproduces on unmodified upstream, so
it is upstream-inherent.  The cheap fix (chunk sessions by band width / align prompt starts) is
**refuted** — the quantum is the period, not the tile.  A sufficient fix (period-granular per-sequence cell
ownership, ~30-38 MiB per live session on the tested models) is an upstream allocator redesign with no
throughput win and is deliberately not implemented.

**Consequence:** **use `--no-kv-unified` when strict reproducibility is required**; never use a
concurrent-server text hash as a purity gate or a bisection oracle.  The reporter's separate HIP-graphs
start-to-start flip (surviving `--no-kv-unified`) is **not** this root, was not reproduced on Linux, and is
tracked as TODO #67.  **Accepted limitation (TODO #474 decision):** the issue-#538 residual — a prefix
computed while a neighbour was resident still carries this placement difference even after r540's solo
compaction — is inherent to `--kv-unified` and is not a delivery defect; strict reproducibility keeps
`--no-kv-unified`.  Record:
`archive/work/kv-cell-offset-nondeterminism/RESOLUTION.md`.

**Solo compaction and the mixed-batch fix (r540, issue #538).**  A **fresh solo** request after a concurrent
one no longer inherits its cell offset: `llama_memory_seq_compact()` (block `0012`, server hook block `0016`)
moves an unparked sequence's cells to `[0, n)` in position order when exactly one slot is processing, so its
range and indices match the lazy-off run (`scripts/gate-park-idle-slots.sh` now drives a concurrent E1/E2 pair
and a solo E follow-up).  A prefix **computed while another slot was co-batched** still carries this placement
difference (compaction moves cells, not the KV values), which is why `--no-kv-unified` remains the strict
reproducibility answer.  Independently of the KV cache, a hybrid/recurrent target's **GDN recurrent state** used
to depend on a co-batched neighbour's ubatch length: `split_equal()` now isolates sequence sets longer than 16
tokens and the server gives a continuing prompt whole-ubatch chunks, so `--no-kv-unified` clean and overlapped
prompts read the same recurrent state with `GGML_CUDA_GDN_CHUNKED` at its default (INVARIANTS.md r540).

**One-at-a-time serving since r136:** `LLAMA_SERVER_PARK_IDLE_SLOTS` (default on) parks the resident idle
slots at the top of a unified cache and moves the running slot to the low cells, so a request that runs
alone sees the same range and cell indices as with the idle slots saved and cleared.  That restores the
sequential case only; a concurrent batch still changes the kernel/reduction order.  See §57.

## 39. A decode-only fusion must match the standalone launch it replaces

A fusion that fires only in one width of the band (here `ne[1] == 1`) must reproduce the arithmetic of the
standalone kernel at that width, or the band is not width-uniform.  Block 08's `ssm_gate_beta` fused the
qwen35moe alpha/beta Q8_0 projections at `ne[1] == 1` but kept plain `calc_nwarps()` (1 warp) while the
standalone dense weight launch uses `calc_nwarps_weight()` (8 warps for Q8_0 with `K < 4096`) — so `W=1` and
`W>=2` reduced K with different warp counts.  Symptom: 35B-A3B `-ncmoe 99` `none = 6744006631df` vs
`n3 = 431bbf3a1605`, diverging ~200 tokens in.

**Fix:** select `calc_nwarps_weight(GGML_TYPE_Q8_0, 1, table, long_k = ne[0] >= 4096)` — exactly the
standalone selector; a no-op for `K >= 4096`.  `none == n1 == n3 == n7 == 431bbf3a1605`, acceptance
unchanged.

**Rule:** any new decode/verify fusion whose matcher has a width condition (`ne[1] == 1`, `ne[2] == 1`,
`n_tokens == 1`) must either be bit-identical to its unfused chain at that width (preferred) or serve the
whole band (`shexp_down_gate`).  A `ne[1] == 1` fusion that does neither is a latent width-impurity
everywhere it fires.

## 39b. The MoE expert-cache band follows the routed MMVQ band

(Originally mis-numbered `§39`.)  The cache took over a routed `MUL_MAT_ID` only for `<= 8` tokens, but the
cache serves such a batch only through the routed-expert **MMVQ** kernel, and since the extended routed
band landed that kernel serves **16** columns on RDNA4 — so 12-16-token verify batches were stranded on
the host path with the arena unused.

**Fix:** the band is `moe_cache_max_tok_dev(device)`, the narrowest `get_mmvq_mmid_max_batch` over the
device's quantized types (never below 8): **16 on RDNA4**, 8 on RDNA3 (where the 16-wide band is incorrect
on gfx1100) and NVIDIA.  It has a single owner through a `moe_cache_band` backend iface hook, so the
scheduler's band decisions and the Meta `moe_cache_update` cannot disagree.  `GGML_MOE_CACHE_MAX_TOK=8`
restores the old band.

**Purity:** nothing changes inside `n_max <= 7` (`none == draft-mtp n7` byte-identical to pre-r31), and at
the newly served widths (9-16) the arithmetic is the same routed MMVQ kernel all-VRAM already used, so the
band-16 cache path is bit-identical to all-VRAM at `n_max 8`.

## 40. A thread count is a scheduling parameter, not a numerical one

The CPU backend's op decomposition never lets the thread count change a result — every output element is
reduced by exactly one thread — so narrowing or widening the pool changes *when* work happens, not *how* it
adds up.  The r19 offloaded-MoE decode cap is byte-identical at `-t 1/8/12/16`, with
`GGML_CPU_MOE_OFFLOAD_THREADS=0/12`, with `GGML_CPU_DISABLE_TINY_GRAPH_SINGLE_THREAD=1` and under
`--cpu-mask`.

**Rule:** a change that only selects a thread count (graph, backend or op) is a perf change and needs no
purity re-run.  A change that moves a reduction boundary, a `vec_dot`, or a K-split *inside* an op does.
State which one a patch is before calling it purity-neutral.  (§39's `calc_nwarps_weight` is the contrast.)

## 40b. A reserve/measure graph must match its memory context's stream count

(Originally mis-numbered `§40`.)  `build_attn_mha` splits the query by the cache's stream dim
(`n_stream = k->ne[3]`) and `ggml_flash_attn_ext` asserts `q->ne[3] == k->ne[3]`; a graph built against a
memory context whose stream count differs cannot be made valid (the query view truncates, the attention
output has zero tokens).

**Fix:** the TODO #42 post-prefill re-reserve passed a hard-coded `n_seqs = 1` while holding the current
ubatch's context, so a multi-sequence decode reserved a 1-sequence graph and `llama-batched-bench -npl 4`
aborted.  It now uses `max(1, ubatch.n_seqs)`.  Single-sequence (MTP) reserves are unaffected.

## 41. A runtime, address-selected fusion is a cross-process purity risk; a compile-time one is not

Reproduced at the logits level (27B Q6_K, P=256, W=1 row-0): the only lever on the reporter's per-start
flip was the **address-overlap-gated fusion subset**, specifically the upstream `ROPE → VIEW → SET_ROWS`
fusion (disabling just it reproduced the all-fusions-off hash; disabling its sibling did not).  The
arithmetic was then separated from the layout side-effect: a canonicalised per-graph allocation dump is
byte-identical between the configs, both instantiations compute the same `x0`/`x1`/`cos`/`sin` and the
same float result — but `<float,__half>` stored -0.3562 while `<float,float>` + `k_set_rows` stored
-0.3564, because clang contracts the two instantiations' multiply-adds differently and one element of the
prefill write crosses an f16 rounding boundary.  **Fixed in r25** with `#pragma clang fp contract(off)` in
`ggml/src/ggml-cuda/rope.cu` (W=1 hash `60e77916673db071` for both configs).

**The residual per-start flip is hipBLASLt solution selection in ROCm** (the F32 `ssm_alpha`/`ssm_beta`
`mul_mat` at 512 prefill columns picks a per-process solution, reference pair `140231`/`140232` vs
deviating `140216`/`140217`).  It reproduces on stock upstream; this is
[ROCm/rocm-libraries#12126](https://github.com/ROCm/rocm-libraries/issues/12126), workaround
`ROCBLAS_USE_HIPBLASLT=0`.  Issue #67 is closed as external.  **See §44**: on Linux / ROCm 10.1 this is
not a rare near-tie but the *entire* residual of the `gemma4` MTP determinism item (3 logit classes in 18
starts), the differing GEMM is a different shape, and its two solutions are **not** bit-identical.

**Rule:** a per-type *compile-time* constant may move the rounding path uniformly across widths and starts;
a *runtime* selection that reads allocator addresses may not.  If a fusion's
`ggml_cuda_check_fusion_memory_ranges()` outcome can change with the allocator, its fused kernel must be
bit-identical to the chain it replaces.

## 42. A width gate is not a purity rule: extending a fused chain *down* to one token

Two r78 block-10 fusions extend an existing chain or move a launch, and both keep §39's rule:

* **ADD + `rms_norm_q8_1` at one token (PR #174).**  The matcher excluded `ne[1] <= 1` because the
  *attention* residual ADD is folded into the output projection's mmvq epilogue at one token — but the
  *FFN* residual ADD is not (its producer is not a matmul).  The fused kernel's values are the unfused
  pair's, and it is measured: same-seed text byte-identical to r77 (dense 27B `7ef45a05dcfe`, MoE 35B-A3B
  `e726a23ca0cc`, `-n 3000`, `none == draft-mtp n3`), width probe unchanged, prefill-logit unchanged.
  The lesson is the converse of §19: a band gate can be a *superset* of the shapes a fusion is safe for,
  and widening it needs its own measurement.
* **KV-rotation FWHT in the rope kernel, and the projection Q8_1 in the attention-output FWHT (PR #172).**
  Bit-identical by construction (same helper, same contraction mode; the Q8_1 write is `quantize_q8_1`'s
  own reduction under the mmvq launcher's own cache key) and measured: width probe maxdiff 0 at
  P=512/3584, Gemma4 prefill-logit **0.000000 / 100.000 %**, greedy text identical with and without
  `GGML_CUDA_GRAPH_OPT=1`.

**Reachability is part of the claim.**  #172 fires only for NORMAL/NEOX rope with the norm+mul+rope chain
(Gemma4, and gpt-oss-20b for the Q8_1 half); on `rope_multi` models it does nothing, so a "purity + speed"
claim from one model does not transfer.  PR #173 was rejected for r78 for exactly this reason — its matcher
cannot fire on any model here, so no correctness result about it could be produced at all.

## 43. One split holds one consumer of a staged expert table
**Rule:** a split may hold only **one** consumer of a staged host-expert table.  Two `MUL_MAT_ID` consumers of
one expert weight in one split (qwen4exp's 0-row gathered logits tail beside the full-row unmasked MTP export)
cannot share the pruning decision: the tail's ids are empty (nothing is staged) and the export's ids are
computed *by that split*, so at staging time neither routing is usable.  `ggml_backend_sched_copy_input`
therefore counts the consumers and, when there is more than one, takes the general path and copies the whole
table for every consumer (no pruned upload, no device gather, no cache takeover, no ids readback).  `num_equal`
in `ggml_backend_meta_graph_copy` already forbids two consumers of a host weight inside one meta split; this is
the single-device twin of that rule.

Numbers: the qwen4exp 3-GPU `-sm tensor` arm ran every step through the whole-table path before this and is
unchanged after it (the fix is correctness, not speed); same-seed text and acceptance are identical on the
qwen4exp/F1 and MTP arms that carry the two-consumer shape, and no other config we hold has one.

Record: `archive/docs/patch-notes-history.md` (r382 block 09), `WORKLOG.md` (r96).

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §43.

## 44. A per-start hipBLASLt solution pick is not a code defect — pin it before comparing starts
**Claim.**  On this box (gfx1201, Linux, **ROCm 10.1.0**) the whole run-to-run divergence of several configs
is ROCm's **hipBLASLt solution selection being random per process start** for an untuned FP32 GEMM size
(issue #67 / `ROCm/rocm-libraries#12126`).  `ROCBLAS_USE_HIPBLASLT=0` removes it -- and it is **not a switch
to ship**: it is the tester's determinism control (disabling hipBLASLt costs up to **-15 % decode**; the
delivery keeps it **enabled**, because the fix belongs at the source).

**Rule.**  A cross-start (fresh-process) purity, coherence or text comparison must pin the external solution
selection (`ROCBLAS_USE_HIPBLASLT=0`) or must not be used to accept/reject a code change: a per-start
difference is not evidence about a kernel, a graph or a cache until it survives that pin.  **Never pin it in
the delivery's default environment.**  Judge at the **logit** level -- greedy text can be identical across
class-varying starts, and the classes sit *inside* the prefill-logit gate by construction (mean KLD 0.003479 /
same-top-p 98.431 % between two classes), so the gate cannot flag it.  Decode at `n = 1` is mmvf and
unaffected: the exposure is **prefill-width**, which can move a *reference* recorded in another process.

**Two call sites, both reproduced here.**  The F32 **MoE router** (`ffn_gate_inp`, the one hipBLASLt shape of
a gemma4-26B-A4B MTP run) picked `solution_index` 140231 vs 140232 and produced **3 logit classes in 18
starts** (`6f6923ef36` x12, `51274cb0f2` x4, `10e1f21f4c` x2) vs **10/10 single-valued** with the pin; and
the GDN F32 `ssm_alpha`/`ssm_beta` GEMM gave **3 classes in 8 starts** on 35B-A3B vs 8/8 with the pin (the
three TensileLite spines `MT128x64x8` / `MT64x32x32` / `MT128x128x8`).  Stability is config-dependent, so a
config that does not flip is no evidence about the mechanism.

**Cost is model- and runtime-dependent, which is the whole reason it is not a default.**  35B-A3B 1 GPU:
**+1-3 % prefill**, decode flat, VRAM 21822 -> 21752 MiB; Flash-Next: hipBLASLt is worth **+51 % prefill**
(`-ub 8192`, 68 262-token prompt); gemma4-MTP: a small prefill + decode gain; the maintainer's wider arms: up
to -15 % decode.  Its outside-slab footprint is a **constant ~70 MiB** (TensileLite code objects plus a small
fixed arena; independent of ubatch, prompt length, context and model) -- do **not** attribute the slab's ~2 GiB
headroom floor to it.  ROCm 10.1.0 does **not** carry the fix (it is in `c50ea60130f`, develop 2026-10-02),
so this reproduces on Linux 10.x and §41's "7.14 does not reproduce it" is 7.14-specific.

**Retraction (do not re-derive the graph story).**  With the library path off, graphs on and graphs off land
on the *same* class, so graph capture/replay, stale baked pointers, the draft's input embedding and the
async-input ring were never implicated: every capture arm of the r100 hunt was this lottery resolving to a
particular class.

Record: `archive/work/fix-gemma-4/evidence/MEASUREMENTS-2026-10-21d.md`; discussion #196;
`archive/work/hipblaslt-bypass/` (§47's mmf32, the in-code alternative).

### §44 addendum (r336, contributor PR #340) — the pin's own cost is now 1-4 %, not 13-23 %
**The rule is unchanged: the delivery never pins it.**  What changed is what the pin costs when a *user* sets
it.  On a qwen4exp model the BF16 dense GEMMs (hyper-connection mixer, BF16 router, shared-expert gate — 484
tensors on a GSQ Flash-Next IQ3_S) left hipBLASLt's fallback to rocBLAS's Tensile kernels at 13-23 % of the
prefill; with `ROCBLAS_USE_HIPBLASLT=0` they now take MMB's bf16-WMMA tile (block 06, r336) and the pin
costs 1-4 % — on this box (2x gfx1201, 5.2k-token prompt, 3 reps) **1691 -> 2196 t/s (+29.9 %)**, which is
*faster* than the hipBLASLt-enabled arm (2027 t/s).

**This moves the pinned arm's numerics, and that is the point to record.**  A pinned run is a *different
kernel family*, so a base recorded before r336 does not reproduce after it (pinned text `542a82039180` ->
`880c932888f8` on the 5.2k prose arm; pinned-vs-r334-pinned prefill KLD **0.013781 / 96.427 %**, i.e. a FAIL
against the 0.005/98 % limits if it is read as a regression).  The calibration that makes it decididable:
**r334's own default-vs-pinned pair is 0.015033 / 96.24 %**, and with r336 the default-vs-pinned pair is
**0.014772 / 96.41 %** — the change lands no further from the default than the library already was, and
marginally closer.  So: re-record a pinned base once when this lands (the pin's *value* is unchanged), and
never judge a pinned arm by cross-release hash identity.  The delivery's own gates are unaffected because
every one of them runs with hipBLASLt enabled, where the change is inert (prefill-logit `-0.000000 / 100.000 %`,
identical text).  The ROCm-version relationship is in `README.md` and `ENVIRONMENT.md` §10.2: the pin is only
*needed* below hipBLASLt 1.5 (ROCm 10.2), and the feature keys on the user's actual pin rather than on a
version probe (`INVARIANTS.md` r336).

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §44.

### §44 addendum (r568, correctness audit A6) — the pinned BF16 dense GEMMs are now bit-identical to the stock chain; the r336 family switch is gone
**The rule is unchanged: the delivery never pins hipBLASLt.**  What changed is that a user who *does* pin it
no longer moves the arithmetic.  At r336 the pinned qwen4exp BF16 dense GEMMs (hyper-connection mixer, BF16
router, shared-expert gate) switched from rocBLAS/TensileLite to MMB's BF16 WMMA/tiny kernels: prefill recovered
+30 % over the stock pinned chain, but the pinned arm became a different kernel family (0.011824 / 96.638 % vs
stock on the Flash-Next pinned point).  **At r568 the pinned path is exact-order FP32-FMA kernels matching the
pinned chain bit for bit**: `mmb_bf16_exact_kernel` replays the measured `MT64x32x8_SE_AMAS2...GSU1` order
(per-64-row-tile cyclic StaggerU DepthU=8 blocks, sequential `fmaf`) and `mmb_bf16_exact_gsu3_kernel` replays
`MT128x32x16_SE...GSU3` + `PostGSU3` (16-K blocks dealt to 3 partials by `block % 3`, `(p0+p1)+p2`).  The
measured selection boundary is `T<=64` declined to stock, `M>64` GSU1, `M==64 && T<128` GSU1, `M<=64` otherwise
`K>=768` GSU3 / `K<768` GSU1.  The pinned default now reads **0.000000 / 99.992 % PASS** against the pinned stock
base with a **byte-identical `.kld`** (sha256 `9c06af09...`; the 99.992 % is the gate's uint16 base logprob top-tie
artifact, reproduced by stock-vs-stock), hipBLASLt-on stays 0.000000 / 100.000 %, stale r336 bases remain valid
for the pinned arm, and the old divergent WMMA/tiny family lives only behind `GGML_CUDA_MMB_BF16_LEGACY=1` for
A/B evidence (reproducing 0.011824 / 96.638 %).  A load-time `warn:` hint on stderr (visible without `-lv` in
`llama-cli`, `llama-perplexity` and `llama-server`) announces when the pinned exact default is active on RDNA4
with >= 8 MiB of eligible BF16 dense weights, naming `GGML_CUDA_MMB_BF16_LEGACY=1`, its ~3110 vs ~2537 t/s
benefit and its ~0.0118 / ~96.6 % KLD cost; it is silent when an arm is already chosen, on gfx11 and when the
weights are not on a GPU (`INVARIANTS.md` r568 item 7, `DIAGNOSTIC.md` §10.2).

**A fast WMMA path cannot be made exact.**  A 16x16x16 BF16 WMMA sums 16 products in hardware's tree order;
the products are exact in FP32 but the rounding is not sequential FMA.  Every non-bit-identical option measured
on this model reads ~0.013 KLD (rotated WMMA 0.013540 / 96.565 %, `v_dot2_f32_bf16` 0.012987 / 96.597 %), and a
bit-exact WMMA emulation would have to use one nonzero product per 16-K lane (16x waste), ~13x slower than the
exact scalar FMA kernel because the old WMMA arm is only 1.23x faster end-to-end (3109.6 vs 2537.4 t/s).  So the
fast lossy path was closed rather than promoted; the exact path recovers +18.3 % prefill over stock pinned
(2537.4 vs 2145.1 t/s) and pays -18.4 % against the old WMMA arm.  See `INVARIANTS.md` r568 and
`benchmarks/2026-12-19-mmb-bf16-exact-order.md`.

### §44 addendum (r340, `TODO` #362) — the 10.2 mapping is measured **structurally**: 10.2 offers ONE solution where 10.1 offers 18
**The rule is unchanged, and the delivery still never pins it.**  What is new is that the ROCm-version mapping
above was measured here, and that the measurement had to be made on the *container*, not on the logits: on this
tree **the delivery no longer sends §44's two call sites to hipBLASLt at all**.  Block 06's `mmf32` claims the
F32 router and the F32 GDN `ssm_alpha`/`ssm_beta` shapes (r336), and block 10's GDN gate/beta epilogue fusion
removes the per-layer `ssm` GEMMs — a 35B-A3B prefill dispatches **0** hipBLASLt GEMMs in the default
environment, and exactly 40 (one per layer) with `GGML_CUDA_MMF32=0`, the pre-block-06 routing.

**The counts (`N` = fresh processes, one logits class per arm on both lines; r339 tree `41a11cf04`).**
68 starts on ROCm 10.1.0 and 52 on 10.2.0 across five arms — a gemma-4-26B-A4B F32 router arm at `m=128`
(18/18 `49b8d53c10b8ebb9` on **both** lines), a Flash-Next BF16 dense prefill at `m=512` (18/18
`bd347f7b5c4c40f2` on both), a 27B BF16 dense prefill (16/16 on 10.1 `099c21da867debc6`), and the 35B-A3B GDN
arm with the delivery default (8/8 `c0706cdd9601708e` on both) and with `GGML_CUDA_MMF32=0` (8/8
`c35c06f93acd4030` on 10.1, `ac690ba06fe921d6` on 10.2) — read **one class each**.  By this section's own rule
that is **no evidence** about the mechanism: a config that does not flip says nothing.  The 10.1 install's
`getAllSolutions()` order was itself stable across starts (8/8), so this box cannot witness the pre-fix flip.

**What does decide it: the candidate list.**  `c50ea60130f` stably sorts the container a fresh process picks
from, and the trace prints it (`HIPBLASLT_LOG_LEVEL=4 HIPBLASLT_LOG_MASK=1 HIPBLASLT_LOG_FILE=…`; the
`HIPBLASLT_LOG_MASK=160` of the 2026-10-21 record emits nothing on either line today).  Per call, on the one
shape the delivery can still put there:

| line | candidates offered | log shape |
|---|---|---|
| ROCm 10.1.0 / hipBLASLt 1.4.1 | **18** (`140215, 140219, 140218, 140216, 140222, 140223, 140220, 140217, 140224 …`, tag `Equal`) | a `[Info][getBestSolutions]` header, then one `[Info][getAllSolutions] sol-idx = N` line per candidate |
| ROCm 10.2.0 / hipBLASLt 1.5.0 | **1** (`getBestSolutions(): sol-idx = 138457`, tag `Others`, no list) | the pick on the header line |

320 calls per line over 8 starts: 10.2 offered a single solution in **every** call, so **no per-start selection
can happen on that line** for these shapes — which is the fix, observed directly.  **Verdict:** the pin is not
*needed* on ROCm 10.2 for these shape classes (the tester's doctrine is retired there), it stays the control on
≤ 10.1 (where it is also cheap, 1-4 %, r336), and it stays a documented *kernel-family* switch either way.  A
10.2 result is only quotable as a line because `BASELINE.md` now records 10.2 as the canonical validated line.

**The instrument is repeatable**: `scripts/check-hipblaslt-lottery.sh` (`--starts N`, both arms) prints the
class/dispatch/candidate censuses and one verdict — `NO-CHOICE` (one candidate per call: the fix is present),
`EXPOSED` (several candidates *and* the order or the class varies: pin before comparing) or `STABLE-LIST`
(several candidates, one order, one class: the arm did **not** witness the lottery and must not be quoted as a
pass).  It is a check, not a release gate, and it is expected to read differently per line.

*Record:* `WORKLOG.md` 261121.021, `BASELINE.md` (*Validated ROCm lines*), `INVARIANTS.md` r340.

## 45. A split the op cannot serve locally is a refusal, not an approximation
**Claim.**  The Meta backend's per-op split-state handlers decide whether an op is **local** given how a
tensor is divided across devices.  The only splits they may accept are ones where no device **straddles the
reduction**: each device's slice along the reduction axis must be either empty or the whole thing.  A
straddling split needs a cross-device reduction these handlers do not implement, and the honest behaviour is
a hard refusal that says so -- never a "close enough" arm, because a wrong split state computes part of the
result on a device whose inputs are missing, which is silent corruption, not a rounding difference.

**The three shapes that are local (r101):**

* **Per-row ops** (`NORM`, `RMS_NORM`, `GROUP_NORM`, `L2_NORM`, `SUM_ROWS`, `MEAN`, `ARGMAX`, `ARGSORT`,
  `TOP_K`): dim 0 is the reduction axis, so an axis-0 split is normally cross-device; it is local when every
  per-device extent is empty or the **whole row** (gemma4's full-attention layers have one KV head, so their
  512-wide row lands whole on one device -- `[256, 256]` still aborts).  An elementwise companion (a split
  tensor times a **MIRRORED same-shape** operand) follows the split operand: nothing is reduced.
* **The rotated KV cache** (`-ctk q8_0` => `n_rot_k = 512`, `llama_mul_mat_hadamard`): `rot` is `512x512`
  MIRRORED and `Kcur` is `[n_rot_k, rows]`, so the contraction is axis 0 of `src1`.  Local iff every
  per-device contraction extent is empty or whole **and** `out->ne[0] == src1->ne[0]` -- a square
  contraction, so each device's output slice maps 1:1 onto its contraction slice and it owns the full dot.
* **Flash-attention K/V** with more than one sequence in the ubatch (`n_stream > 1`: `-np > 1`,
  `-npl > 1`, `llama-perplexity --kl-divergence`): the cache view spans the stream dimension, so a
  whole-on-one-device KV arrives split on the cache's **embd** axis; the extra condition is that the
  **query** is empty-or-whole on the same devices (a device with queries but no K/V would compute rows
  nothing serves -- keep refusing it).

Numbers: gemma4 12B Q8_0 `-sm tensor` is byte-identical to `-sm layer` (`c740be0e131a`, 143 chars) in f16
**and** rotated `-ctk/-ctv q8_0` at 2 and 3 GPU; the rotated single-device prefill-logit gate reproduces its
base to six digits (`-0.000000 / 99.990 %`), and under `-sm tensor` the rotated arm is indistinguishable from
f16 (`0.2041 / 86.0 %` vs `0.2134 / 86.7 %` -- the tensor split's own all-reduce rounding); the
multi-sequence fix runs `-npl 1,4` (3353 t/s at B=4 vs 2896 `-sm layer`) and two concurrent 400-token
requests on `-np 2` both return 200 where the process used to abort.

Record: `archive/work/fix-gemma-4/RESOLUTION.md`, `.../evidence/MEASUREMENTS-2026-10-21f.md`.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §45.

## 46. A tile→WMMA family switch is judged at a calibrated point, against a same-kernel control
**Claim.**  The prefill-logit gate's absolute limits decide a change *inside* a kernel family (a quant type, a
precision, an approximate path).  A **kernel-family switch** (the earlier FA head caps, the RDNA3_0 head-512
rows) does not share a reduction order with the kernel it replaces, so its divergence is the tuning, not a
defect.  Two guards make it decidable: the point must be one the model is **confident about** (base PPL
inside the gate's calibrated domain, ~6 -- at a hard point *every* reordering is far outside the limits), and
a **same-kernel control** (the same kernel at a different ubatch) must be measured on the spot, so the
candidate is compared with the floor a reordering costs there, not only with an absolute number.

**The calibrated measurement** (gfx1100, gemma-4-26B-A4B-QAT UD-Q4_K_XL, f16 K/V, one base per point/arm):

| point | base PPL | same-kernel control | head-256 vs fully tile | head-512, marginal |
|---|---:|---|---|---|
| wikitext-2 `-c 512 --chunks 40` (the default gate point) | 607 | **0.104989 / 85.000 %** | 0.044055 / 90.627 % | 0.029285 / 92.588 % |
| in-domain `-c 512 --chunks 30` | 13.7 | 0.036654 / 93.660 % | 0.022562 / 96.000 % | 0.011303 / 97.451 % |
| in-domain `-c 2048 --chunks 10` (`prompts/fa-family-switch-gemma4-26B-A4B.txt`) | **2.65** | 0.013962 / 97.221 % | 0.005994 / 98.324 % | **0.001778 / 98.967 %** |

At the calibrated point the head-512 rows are **PASS** (0.001778 / 98.967 %, 2.8x inside the KLD limit and 8x
better than the control); head-256 alone is 0.005994 / 98.324 % (20 % over the limit, 2.3x better than the
control) and the whole set is 0.006150 / 98.227 %.  So the delivery-relevant residual is the **head-256
rows**, not the head-512 ones: at every point the 512 rows are more faithful, and they are the bigger
*total* contributor only because there are 25 head-256 layers against 5.

**No row parameter moves the number** (gfx1100, deployable binary, same bases): an fp32 PV accumulator (the
one structural difference from the tile kernel) measured 0.030489 marginal at the wikitext point for **-32 %**
throughput; `nbatch_fa` 64 0.030865 at -19 %; `nbatch_fa` 128 + `Q_in_reg` 0.029081 at -14 %; `Q_in_reg`
alone is **bit-identical** at -29 %.  The divergence is the reduction order; the win is the spills.

**The op-level NMSE pair is the second, deterministic leg.**  `FA_DBG_NMSE=1 test-backend-ops -o
FLASH_ATTN_EXT` (`FA_DBG_SEED=1` pins the input, or NMSE moves up to 13x per run) on the model's own prefill
shape (`hsk=hsv=512, nr23=[8,1], kv=32768, nb=512`): f16 5.99e-5 WMMA vs 5.71e-5 tile, q8_0 2.30e-5 vs
1.64e-5, threshold 5e-4 -- within 1.3x, and at nb=24/64 WMMA is 1.1-2.8x *closer* to the CPU reference.

**Rule.**  For a family switch run `scripts/gate-prefill-logits.sh --family-switch` (protocol:
`benchmarks/prefill-logit-methodology.md`): it refuses a point above `--family-max-ppl` (default 10), records
and always prints a control base at `--control-ub` (default 256), and passes on the absolute limits or on "no
worse than the control" (`--allow-control-pass` is the explicit opt-in).  Record the NMSE pair too.  This is
**not** a licence for within-family changes: those still meet 0.005 / 98 % at the default point.

**Historical correction.**  The r102 numbers that motivated the campaign were the *marginal* pair
(0.0293 / 92.59 %) while the fully-tile absolute pair is 0.0462 / 90.42 % -- and the delivery's own head-256
rows already cost 0.0441 / 90.63 % against fully tile.  `WORKLOG.md` 261021.004 labels the marginal pair
"head-512 WMMA vs tile".

Record: `archive/work/fa-rdna3-head512-purity/` (per-variant attribution).

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §46.

## 47. An exact F32 GEMM in a different summation order is a family switch — and owning the path is the fix
**Claim.**  On RDNA the F32 prefill GEMMs with more than 16 token columns (the GDN `ssm_alpha`/`ssm_beta`
projections and the MoE routers) used to fall through `ggml_cuda_mul_mat_cublas()` to hipBLASLt.  That is a
*per-start* purity defect, not a numeric one (§44: a fresh process lands on a different TensileLite spine, 3
logits classes in 8 starts on 35B-A3B, 3 in 18 on gemma4), and it is slow (0.13-0.19 ms against 0.046 ms for a
well-chosen solution on `m=32 n=512 k=2048`).

**Fix (r104, block 06): own the path.**  `mmf32` is our own SIMT tiled GEMM for exactly those shapes.  RDNA
has no F32 MMA form (`amd_mfma_available` is CDNA-only), so it is a plain tiled kernel -- 32 output rows per
block, a 4x8 thread sub-tile, the k range split into contiguous chunks summed in increasing z: a **fixed
reduction tree with no atomics**, no approximation, 0.032 ms on `32x512x2048`.

**It is still a family switch, so it is gated as one** (§46; its divergence from rocBLAS *is* the reordering
and cannot be driven to zero).  Measured with `--family-switch` (2026-10-21, gfx1201):

| point | base PPL | candidate | same-kernel control | `ROCBLAS_USE_HIPBLASLT=0` |
|---|---:|---|---|---|
| wikitext, `-c 512 --chunks 40` | 5.8194 | **0.005787 / 96.480 %** | 0.006017 / 96.588 % | 0.005969 / 96.667 % |
| in-domain, `-c 2048 --chunks 7` (`prompts/kld-corpus-35b-in-domain.txt`) | **1.4345** | **0.014646 / 98.045 %** | 0.018100 / 97.808 % | -- |

At the confident point it is no worse than the control on **both** metrics (PASS with
`--allow-control-pass`); at the wikitext point it is closer to the default than both the control and the `=0`
arm.  Both points miss the absolute limits for *every* reordering, including the control -- that is §46's
calibration, not a defect.  The deterministic leg (`LLAMA_TEST_OP_NMSE=1 LLAMA_TEST_SEED=1 test-backend-ops
-o MUL_MAT`) puts the F32 kernels at **6.1e-14** (ours) vs **6.9e-13** (rocBLAS) against the CPU reference,
threshold 5e-4; a case the kernel does not take is bit-identical.

**Rule.**  A GEMM family we own must be (a) **exact** -- no precision change hiding behind a "faster kernel";
(b) **deterministic by construction** (fixed reduction order, no atomics, no per-start choice); (c) judged by
§46's family-switch protocol at a confident point **and** by the op-level NMSE pair; and (d) **re-baselined
once** -- a shipping default that moves the prefill arithmetic means the prefill-logit base is recorded on the
new arm (`benchmarks/prefill-logit-methodology.md` -> *"A base is only valid for the arm it was recorded on"*,
item 2: a deliberate family switch moves the base).  Later tiling tuning is a within-family change and must
meet the absolute limits at the default point.

**Scope / what is not claimed.**  F32 only, `m <= 256`, `17 <= n <= 65536`, `256 <= k <= 8192`: decode cannot
reach it (`n >= 17`, so `W = 1..8` band uniformity is untouched by construction) and BF16/f16 prefill is
untouched, so Flash-Next keeps hipBLASLt's +51 % *and* its own per-start lottery (a BF16 counterpart is a
separate job).  A full-F32 model's FFN GEMMs still reach hipBLASLt -- an accepted limitation
(`archive/docs/patch-notes-history.md`, r382 block 06).  **Default-on for RDNA4 and RDNA3_5** (r105); **RDNA3 stays opt-in** (gfx1100
measured -1.3..-2.2 % at `pp2048`, so the lever there is a per-arch tile, not the gate).  RDNA3_5 (gfx1151)
passed §19's arch-admission legs: 2444/2444 with NMSE 6.11e-14 vs rocBLAS 6.83e-13, **12/12** fresh starts one
class, +1.0 % pp512 / +1.6 % pp2048 with decode flat, and the family-switch protocol at the shipped point
(0.013016 / 98.673 % vs control 0.019125 / 97.975 %).

Record: `archive/work/hipblaslt-bypass/` (TODO #82, closed at r104).

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §47.

## 48. A draft-side vocabulary restriction cannot change an accepted token — the schedule can change the text

**Claim.**  `--spec-draft-mtp-vocab N` (block 13; block 12 before the r109 split) makes the MTP draft score only the LM-head rows for token ids
`< N` (+ control/user ids) and scatters them into a full-vocab row of `-inf`.  A speculative token is accepted
only if the *target* agrees, and the target still scores the full vocabulary, so the trim can only **lose
proposals** — it can never change an accepted token.  The `-inf` also guarantees the draft sampler cannot pick
a row outside the subset.

**Rule (the part that is easy to get wrong).**  Do **not** gate this feature on "trim == no-trim greedy bytes"
across arbitrary configurations.  The trim changes acceptance, acceptance changes the adaptive controller's
draft depth, and depth changes the verify batch width — and verify-width numerics can flip a near-tie.  That is
pre-existing behaviour of the delivery, measured with **no campaign code applied**: the r106 build gives three
different greedy texts on `prompts/code-reasoning-mixed.txt` (512 tok, `-sm tensor`) for `draft-mtp` n-max 3
(`92010829c9f6`), n-max 9 (`ec1a197011c4`) and `draft-mtp-adaptive` n-max 9 (`5612aa128fc3`); under `-sm layer`
n3 (`348b4bb78c8a`) and n9 (`921afe655051`) differ too.

**Why that is not a defect.**  §11 fixes the purity promise at `n_max <= 7` (an 8-token verify batch: the FA
tile->WMMA switch is at `Q->ne[1] > 8` and `mmvq`->MMQ at `ncols == 8`, and beyond it the reduction order
changes).  Inside the band, all widths take the same kernels, so the schedule does not matter.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §48.


## 49. A fused chain's launch geometry comes from the flat projection, not from a consumer's reshaped view
**Claim.**  The GDN gate/beta fusions replace an unfused chain whose tensors are reshaped for the graph
(`alpha = MUL_MAT(wa, y)` -> `RESHAPE3D` -> `ADD`, `SOFTPLUS`, `MUL`, `RESHAPE4D`).  When that chain collapses
into one `mmvf`/`mmvq` launch, the launch geometry must describe the **projection**: `dst->ne[1]` columns,
`dst->ne[2]` channels, `y`'s own shape.  The r102 form passed the chain's `MUL` as dst instead, so with more
than one sequence the launch saw `[nr, n_seq_tokens, n_seqs]` against a flat `y`: every channel past the first
re-ran the beta rows from `y`'s first `n_seq_tokens` columns, i.e. **every sequence but the first silently took
sequence 0's gates**.  Coherent text follows (the gates are plausible decays), so same-seed greedy text, the
`W = 1..8` width probes and MTP acceptance are all blind -- only multi-sequence serving sees it (issue #204:
4-stream draft acceptance 0.85 -> 0.82, throughput -3.5 %).  The fix launches with the projection's own shape
(`ggml_tensor dst_flat = *alpha_w; dst_flat.data = gate_mul->data;`): both are contiguous with the same
element count, so it is the same memory written flat and a single-sequence launch is byte-for-byte unchanged.

**Rule.**  Gate a fusion on the **multi-sequence** batch, not only the single-stream width band:
`tests/test-fusion-gate-beta-multiseq.cpp` builds the chain for a matrix of `(n_seq_tokens, n_seqs)` shapes
with no model, compares the fused launch against the same graph with the fusion made ineligible (one extra
consumer of the `ADD` output makes `ggml_can_fuse_subgraph` reject the window), requires bit-identical gate
and beta values, and proves the fusion fired by leaving the skipped `SOFTPLUS` output at a NaN sentinel -- so
a change that stops matching fails instead of passing vacuously.  Any new fusion that consumes a reshaped
chain belongs in that matrix.

**Two things a reviewer needs.**  (1) The exposure **band is per model**: a fusion only runs where the plain
matmul would be an `MMVF`/`MMVQ` of the right family, and `ggml_cuda_should_use_mmvf` returns `ne11 <= 3` for
BF16 with bf16 MMA, so a 48-row projection (27B/Flash-Next) keeps the whole 8-token band while a 32-row one
(4B) is limited to 3 -- "4 streams x 2 tokens" is exposed on 27B-class projections on gfx1201.  (2) The Q8_0
sibling (`GGML_CUDA_FUSE_GATE_BETA_VERIFY`, `mmvq.cu`) was **never** affected: it sizes itself from
`ggml_nelements(dst) == nrows*ncols` with contiguous dsts and asserts it.

Numbers: the lockstep probe (one token per sequence, distinct prompts) -- `n_seqs = 1` fused == unfused ==
pre-fix (bit-identical logits); pre-fix `n_seqs = 2, 3` differ from the unfused arm at every step, sequence 0
unaffected, sequences >= 1 wrong and equal to each other; post-fix all arms bit-identical and equal to the
pre-fix *unfused* reference (27B-BF16 3 GPU `-sm layer`/`-sm tensor`, Flash-Next GSQ IQ3_XXS 3 GPU).
`test-fusion-gate-beta-multiseq`: exit 2 with 7 failing rows on r107, **PASS 11/11** on r108.  Single-stream
unchanged: 4B/27B/35B-A3B greedy text identical pre/post and prefill KLD **0.000000** at `-ub 8` and `-ub 512`.

Record: `benchmarks/` (the r108 record), `WORKLOG.md` (issue #204).

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §49.

## 50. A draft length is a verify width *and* a memory-tier parameter

**Claim.**  On a config with host-resident MoE experts served by the expert-cache arena, a verify batch
wider than the arena's decode/verify band leaves the arena **entirely**: `moe_cache_update_host()` returns
false for `n_tok > MOE_EXPERT_CACHE_MAX_TOK` (`moe_cache_max_tok_dev()`; 16 tokens on RDNA4, 8 on
RDNA3/NVIDIA), so the routed `MUL_MAT_ID` is served by the per-op upload path and its experts are streamed
from the pinned host master on **every** step.  The transition is a cliff, not a slope, and it is one row
wide.

**Rule.**  Every speculator's draft length is a verify width (`n_tok = n_draft + 1`).  With the arena
active, keep every draft **inside** the band, and never generalise a wide-draft throughput number from a
run whose experts are not served through the arena:

* `--spec-draft-n-max` is clamped to 15 by `LLAMA_SPEC_DRAFT_N_MAX_CLAMP` — a 16-row verify, i.e. exactly
  the RDNA4 band (the bound itself is correctness: §27's `n_rs_batch`).
* The **draftless** n-gram speculators had no width bound at all (`ngram-mod` `n_max` 64 / `n_min` 48 by
  default), so `common` now clamps an enabled n-gram speculator to `band - 1` once the model (and the
  cache preflight's decision) is known, lowering `n_min` with it and refreshing `cparams.n_rs_batch`
  (r123, block 09; `LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP=0` is the A/B).  A deep draft also cost ~5 GiB of
  arena, because the slab's narrow verify floor is measured at `n_rs_batch` (32938 -> 27814 MiB).
* A model with **no active arena** — fully device-resident, or the CPU expert path
  (`MOE_EXPERT_CACHE_MIB=0`) — reports no band and is never clamped.  **A band is answered only where
  host-resident experts exist (r176, TODO #117):** `llama_model_moe_cache_band()` considers
  `model->moe_host_expert_bytes` alone, because `moe_cache_enabled()` is true by default (AUTO) even with no
  registered table, and the pre-r176 `model->devices` fallback made a **dense** model on a single GPU or any
  `-sm layer` run answer 16 — which clamped `ngram-mod --spec-ngram-mod-n-max 64` to 15 and bounded every
  multi-slot MTP/DFlash alignment to `band / n_drafting - 1` rows on a model with no routed expert at all.
  Measured on the dense 27B, 1 GPU, `prompts/recall.txt` (`-n 200`): **142.1 -> 186.8 t/s (+31 %)** with
  byte-identical text, the pre-fix `LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP=0` control reading 187.9.  The same holds for a host-expert
  config whose movable-boundary slab is armed and then **declines** (a card too small for the work buffer +
  `GGML_CUDA_SLAB_MIN_ARENA_MIB` + the ring hole): it runs the same streaming path, where the wide draft is
  the win (2x R9700: 67.6 wide vs 52.2 capped t/s).  **Since r129 that case is handled**: the clamp is
  applied *after* the context exists, so it sees the arena's real state rather than the model-load `armed`
  flag (issue #214's reporter class — slab armed, then declined, then streamed — kept its wide draft; the
  TODO #96 defect).  The deferral is why `cparams.n_rs_batch` is no longer refreshed by the clamp: it stays
  the **unclamped** safety bound (the widest batch a partial rollback can land in, floored into the
  chunked-GDN threshold), while the slab's narrow (decode/verify) reserve takes the band-limited width
  (`llama_context::verify_batch_width()`) so a live arena is still sized for the clamped draft (measured
  unchanged: narrow floor 1024/1280 MiB and `identity fast path ON` 142/142 with and without the
  speculator).  A decline that happens *after* the context exists (an OOM-yield arena release) still
  leaves the draft clamped: `LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP=0` is the escape.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §50.


## 51. A kernel-config row keyed on one tile dimension also configures every query width that reaches it
**Claim.**  The MMA flash-attention config table is selected at compile time by
`(DKQ, DV, ncols1*ncols2, ncols2)`, and its `nthreads`/`occupancy` feed `__launch_bounds__`, so a row is part
of the *kernel*, not a runtime choice.  `ncols` alone does not identify the regime: the query-width dispatch
gives `ncols1 = 8, ncols2 = 8` (ncols 64) to **both** the W=5..8 decode/verify band and every wide prefill
(`Q->ne[1] > 4`), so a band row placed there also re-tunes prefill.

**Rule.**  A config row that exists for the decode/verify band must be reachable **only** from the band: gate
it on a compile-time band flag (or a distinct instantiation), never on `ncols`, `n_kv` or `n_q` alone.  The
band's own widths must also share one geometry -- the per-column KV split (`np = nwarps*cols_per_warp/ncols`)
is part of the width contract, so a row that changes `np` changes the reduction and breaks width purity.  Write
in the comment which query widths reach the row.  When two regimes share an instantiation, the shared row must
be the one safe for the wider regime and the band gets its own instantiation, with a `static_assert` on the
pair (`np`, `nbatch_fa/K2/V2`, `nstages_target`, `Q_in_reg`) so a repeat is a build error.  A row that reaches
prefill owes `scripts/gate-prefill-logits.sh` plus the band arm's decode/verify A/B, so the band's measured
gain is not silently traded away.

**A width probe must reach the block it is probing.**  `tests/test-logits-width-probe` ran at `P=256` for years
and never touched widths 5..8: the wide launch's gate is `K->ne[1] >= 4096` and `K->ne[1]` is the context's
**used** length, so a fixed `n_ctx` was irrelevant.  The probe's `n_ctx` is now `P + W + 8` and a purity run
must pass **`P >= 4096`**: there the band-row geometry fails (worst maxdiff 0.199764 on q8_0 K/V, the row-0
hash splitting between W=4 and W=5) and the shipped one passes with maxdiff 0.  Since r166 the prompt buffer is
sized from `llama_tokenize(...)`, so a model's own in-domain corpus can be the prompt.

**Numbers.**  RDNA4 GQA-8/head-256: the band row in the shared 64-column slot ran the band geometry (16 warps,
occupancy 1, `nbatch_K2/V2` 64, combine 32) over prefill's 256 threads / occupancy 2 and lost **26 % of the FA
kernel / 10 % end to end** at `pp512 @ d98304`; deleting the row (r126) is +36 % at d98k, +19 % at d32k, +3 % at
d0 (from -10 % below upstream at depth to +20 % above).  The r134 fix (own 16-warp `band_wide` row for widths
5..8) was found by a width-purity failure the *old* probe could not see: dense head-256 GQA-6 (27B + DFlash2
`n_max 5`, 512 greedy tokens, q8_0 KV) differed from plain decode at token **325** (8K prompt) and **142**
(110K), identical with `GGML_HIP_FA_BAND_WIDE=0`.  End to end the single pass is at parity with the two-tile arm
(8K 75.2/74.6 vs 75.0/74.9 t/s; a 131072-cell FA range 61.0/60.6 vs 60.9/60.8; W=8 MoE 164.5/166.6 vs
166.3/164.9, text byte-identical).  The ratio axis is measured at **6, 8 and 12** (`ncols2 = 8` folds a whole
group in one pass, a partial one with a masked tail, 9..12 in two): dense 27B 24q/4kv = 6, Flash-Next 24/2 =
12, 35B-A3B 16q/2kv at head 256 = 8 -- the exact-fold case -- and all three are width-pure at `P=4096`
(maxdiff 0, both KV types, `-sm layer` and `-sm tensor`).  A gemma4 model is not a GQA-8 arm (its SWA layers are
head 256 at ratio 2, full attention ratio 8 at head 512, so neither enters the predicate).

Record: `TODO.md` #97/#98/#99 (closed) and #102 (closed r166), issue #224, `archive/docs/patch-notes-history.md` (r382 block 05),
`WORKLOG.md` 261024.006/007/010, `benchmarks/2026-10-25-fa-band-width-purity.md`,
`benchmarks/2026-10-28-fa-band-gqa8-arm.md`.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §51.

## 52. An op with no test case has no oracle — and a default-on fusion needs the pair covered, not just the op

**Claim.**  `GGML_OP_HC_COMBINE` (the qwen4exp hyper-connection residual combine,
`out[e,c,t] = residual[e,c,t] + block_out[e,t] * 2*sigmoid(inject[c,t]/hc)`) shipped for four releases with
**no `test-backend-ops` case at all**: `-o HC_COMBINE` ran **0/0**, so the op was never compared to a
reference.  Its sibling `HC_MIX` had 30 cases throughout, which is what made the gap invisible — the file
"has HC coverage" if you only look at the summary line.  A wrong combine (an inverted or mis-centred
`2*sigmoid` weight, a `stream`/`token` index swap, an in-place residual read) is a *uniform* corruption of
the residual stream: it changes no kernel's shape, so same-seed text, MTP acceptance and the width probe all
still agree with themselves, and on a MoE-bound decode the FA/mixer kernel is not the wall clock (§51).
`HC_MIX`'s 30 cases cannot see it either: its `x` is a random tensor in the test, so a combine that produced
garbage would just feed a different — equally random — input.

**Rule.**  Every op a block adds owes a `test-backend-ops` case whose reference is the *unfused* chain (for a
fused op, the CPU backend's implementation of the same op is that oracle).  Cover the shapes the model
actually runs (both broadcast forms, the `hc` values in use, the band widths), and when a **fusion** of two
ops is default-on, add a whole-graph case for the pair: `run_whole_graph()` reaches the fusion dispatcher,
a single-op case cannot.  Name the pair case after both ops (`HC_COMBINE_MIX`) so it is selectable, and run
both arms (`=0` kills the fusion) so the fused and unfused paths are each compared to the same CPU
reference.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §52.


## 53. A draft with a window on every layer never reads the prompt rows before the window, so skipping their ingest is exact

**Claim.**  A DFlash draft whose every layer attends over a sliding window of `n_swa` positions cannot
reach a prompt row older than the last `n_swa` positions of the prompt: the attention mask is
`is_masked_swa(n_swa, swa_type, p0, p1)` and DFlash sets `LLAMA_SWA_TYPE_STANDARD` unconditionally
(`src/models/dflash.cpp`, both the per-layer pattern path and the DSpark DSV4 path), so a query at `p1`
masks every key at `p1 - p0 >= n_swa`.  The first generation row sits at `p1 = prompt_end`, so its window
starts exactly at `prompt_end - n_swa`.  The draft's KV cache is sized for the window (SWA cell mapping is
position-modular: a row at `pos` owns cell `pos % n_swa` plus a per-sequence offset, and the `n_ubatch`
slack), so ingesting only the tail writes the same cells the full ingest leaves behind.  A skipped row can
therefore change no draft logit, and the target verifies every drafted token anyway.

**Rule.**  Skip only the rows a *mask* proves unreachable, and prove it from the arch's own window type, not
from `n_swa` alone: a `LLAMA_SWA_TYPE_CHUNKED` window reaches back to the chunk start (up to `2*n_swa - 1`)
and a `SYMMETRIC` one half a window forward, so either would need a wider tail.  Require **every** layer of
the draft to be windowed (a mixed pattern keeps full prompt ingest), and reset the per-sequence threshold
when the first generation row is seen so a later position shift (a new prompt on the same slot, a
checkpoint rewind) can never skip rows.  The skip must happen before the target synchronization, or the
speed-up it exists for (not waiting on the target for a batch the draft will not consume) is not obtained.

**The skipped rows must also be *removed* from the draft's cache on a partially reused prompt (r218, issue
#272).**  Skipping is only exact while the draft's cache stays contiguous with the rows it does ingest: the
batch check wants the first ingested position to be the cache's `seq_pos_max + 1`.  A slot keeps a prefix
from an earlier task, so when a turn adds more than `n_swa` tokens the new window starts past the rows the
draft kept, and the draft's cache ends below its first ingested row.  A strict (non-M-RoPE) draft is then
**rejected** (`inconsistent sequence positions`, HTTP 500 on the request); an M-RoPE draft is allowed the
forward jump and instead ingests a batch that attends to nothing.  The stale prefix cannot be attended by any
later row (that is the same mask argument, and the batch that would carry those positions is long gone), so
dropping it is exact: `spec_draft_align_cache()` drops it and the draft starts a fresh window at the first
ingested row, exactly as it does for a first-ever prompt.  Anything else in the same position (a draft found
AHEAD of the target after a checkpoint restore) is rejected by both rules, so that overlapping tail is trimmed
unconditionally.  Gate: `scripts/gate-spec-reuse-window.sh`.

**The alignment covers an embedding batch too, unless it is a pinned M-RoPE image (r580, issue #583).**  The
same contiguity contract holds when the first newly ingested batch is a vision model's image embeddings: a
non-M-RoPE model gives image rows consecutive positions, so the stale prefix must be dropped/trimmed there
exactly as on the token path.  Only a multi-row batch whose first and last rows share one position (an M-RoPE
image) is exempt from alignment and ingestion, because the batch check lets it jump forward.  Before r580 the
drafter skipped alignment for every embedding batch, so a reused prompt whose image chunk sat across the reuse
gap or `n_prompt - n_swa` boundary failed the strict batch check (`inconsistent sequence positions` ->
`failed to process mtmd chunk`, HTTP 500).  Gate: the same script's `vision`/`vision0` arms.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §53, `WORKLOG.md` 261105.004 (r218), `WORKLOG.md` 261221.006 (r580).


## 54. A fill of an input the graph may not consume is guarded on `buffer`, never on the pointer

**Claim.**  ggml-alloc allocates no buffer for an input tensor the executed graph never consumes, and
`llama_kv_cache::set_input_kq_mask` (and its siblings `set_input_k_idxs` / `set_input_v_idxs` /
`set_input_k_rot` / `set_input_v_rot`) open with
`GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer))`.  So a *fill* of an unconsumed input is a hard
abort before the first token, not a no-op: `if (tensor) fill(tensor)` is the wrong test, and
`if (tensor && tensor->buffer) fill(tensor)` is the right one.  Block 05's derived kq form is exactly a
producer of unconsumed masks — it is registered with `allow_derived = true`, and at one KV stream its
per-cell/per-query inputs *replace* the packed `n_kv x n_q` mask, which is still created but has no
consumer.  `bailingmoe3` (18 KDA + 6 MLA layers) at `-np 1` aborted in
`llm_graph_input_mem_hybrid_k::set_input` because of it.

**Rule.**  Every fill of a graph-input tensor goes through the `tensor && tensor->buffer` guard, in the
idiom `llm_graph_input_attn_kv` established (and `llm_graph_input_kq_derived` applies to all three of its
tensors).  A new `allow_derived = true` builder or a new hybrid/DSA input class inherits the requirement;
`can_reuse` does **not** need one (`can_reuse_kq_mask()` reads `ne[]` only).  Do not "fix" the abort by
dropping the mask from the graph or by making the setter tolerant: the guard states the invariant, and the
packed mask still has to be filled for every batch that does consume it.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §54.


## 55. A quantize cache keyed on a root tensor must match the pointer it fills from, and validate its read range

**Claim.**  The verify-band Q8_1 cache (`ggml_backend_cuda_context::q8_1_cache_get`) is keyed by the
**root** tensor's identity, but its arena is filled from the caller's (possibly offset) **view** pointer, and
the entry records the key tensor's `data`.  Walking a view chain to the root without checking the pointer
therefore lets an offset view store its quantized rows under the root's identity: a later op with the same
root and the same canonical row layout (`q8_1_rows_canon`) hits them and computes with another tensor's
activation.  It also leaves the entry's stored pointer valid after the view's compute buffer has been
reallocated (graph replay / pool reuse), so the quantize kernel can read a stale pointer — a GPU fault
(`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` on the reporter's RDNA2 decode) or silent stale reads.

**Rule.**  A key walk that crosses a view stops at the **first pointer change**, comparing with the NEXT
tensor before stepping (r654 corrected the earlier expression, which compared with the key it already stood on
and always overshot one step): `while (key->view_src && src->data == key->view_src->data) key = key->view_src;`.
Offset-free views keep sharing the root's entry (the common case, unchanged); an offset view gets its own entry.  Before every
`quantize_row_q8_1_cuda` / fused gated-Q8_1 launch, `q8_1_src_range_ok()` checks the source's read extent
against the root buffer's allocation and **aborts with the layout logged** rather than launching: a source
that has moved inside its buffer is a stale-pointer defect, not a tuning matter.  A new site that fills the
cache (or a new fused writer that fills it for a matmul) carries both halves.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §55.


## 56. A per-arch dispatch decision keys on the running device, and the pass that consults it selects its own

**Claim.**  MMB's policy predicates (`mmb_enabled`, `mmb_cfg`, `mmb_cfg_dump_once`, `mmb_dense_flag`,
`mmb_wtype_mask`, `mmb_dense_tmask`) read `ggml_cuda_info().devices[0].cc` — the **primary's** cc.  On a
mixed-arch box that freezes one architecture's policy for every device, so a gfx1030 (RDNA2, no WMMA)
secondary behind a gfx1100 primary ran RDNA3-tuned MMB kernels: byte-exact zero output-projection logits
(PPL == vocab size) or garbled tail-layer GEMMs, depending on which device held the output projection.

**Rule.**  A per-arch decision keys on the device the kernel runs on —
`ggml_cuda_info().devices[ggml_cuda_get_device()].cc`, the idiom `mmq`/`mmvq`/`fattn` already use — and a
per-arch table is cached per architecture **class**, not once per process.  A pass that consults such a
predicate without launching (the `graph_optimize` marking half) selects its own context's device first:
under the Meta backend the pass is forwarded per child from meta `graph_compute`, so the current device is
still the previously computed one, and a marking decision made on the wrong arch can elide an F32 output
that the launch path then never fills.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §56.


## 57. Parking the idle slots restores the save-and-clear attention range for a request that runs alone
**Claim.**  A unified KV cache makes a sequence's attention result depend on the cells of every resident
sequence (`§38`): the FA tiling/split reads `n_kv` and the cell indices.  `LLAMA_SERVER_LAZY_IDLE_SLOTS`
(r130) keeps idle slots resident, which made that placement dependence reach plain sequential serving: the
same 16 requests sent one at a time in two rounds agreed on 4/16 in the reporter's test (13/32 in ours).
Parking the idle slots at the top of the cache and moving the running slot to the low cells (`seq_park` /
`seq_unpark`) gives the running slot the same range and indices as when the idle slots are saved and
cleared, so it reproduces the `LLAMA_SERVER_LAZY_IDLE_SLOTS=0` output.

**Rule.**  `LLAMA_SERVER_PARK_IDLE_SLOTS` (on unless `0`) is part of the lazy-idle-slot path and applies
only to a `--kv-unified` cache.  A cache can park only when it has one stream, cells no other cache shares,
V not transposed and no sliding window (`llama_memory_can_park()`); anything else keeps #210 unchanged and
logs once.  New cells (`find_slot`) and `get_n_kv()` stop below the lowest parked cell, and every path that
moves or removes cells keeps the parked ranges honest (`park_refresh` on `seq_rm`/`seq_keep`; `seq_cp`
gives parking up).  An idle slot whose cells are not one run of its own (shared through `seq_cp`, e.g. a
cached prefix restore) cannot be parked: it is saved and cleared by default, or left resident with
`--no-cache-idle-slots`, so the output stays the lazy-off output either way.  Do not claim determinism for
concurrent decoding: parking does not change batch composition (§38).  **A memory whose second cache
mirrors the attention cells parks both or neither (r146, issue #227):** `llama_memory_hybrid_idx` (qwen4exp,
glm5-next) answers `can_park()` / `seq_park()` itself, moves the attention cache and then the indexer
(undoing the first if the second refuses), and refuses — leaving the slot to the save-and-clear fallback —
when the two no longer mirror each other (`attn_idx_in_step()`).  A successful move stales the pool layout
and drops the derived indexer pool's watermarks, because the derived rows are indexed by the block ordinal
of the cells *in the decode window*, which a park changes.  Never park a cache whose cells another cache
indexes by cell number without moving that cache: r136 matched `llama_memory_hybrid_idx` through its
`llama_memory_hybrid` base and left the indexer behind, which aborted the server on the model's own guard.

**Solo compaction (r540, issue #538).**  After the idle slots are parked or saved-and-cleared, a launch with
exactly one processing slot calls `llama_memory_seq_compact()` on that slot: the sequence's cells move into
`[0, n)` in position order, keeping every `(position, value)` pair, so a solo request's `n_kv`/tile range matches
a clean cache; an unparked sequence with shared cells, a region/pool cache, or an occupied low range is refused
unchanged.  The same hook runs on the non-lazy (`LLAMA_SERVER_LAZY_IDLE_SLOTS=0`) arm.  This restores the
sequential/solo placement only -- a concurrent batch still changes kernel/reduction order (§38).

Record: `archive/docs/patch-notes-history.md` (r382 block 12), `ENVIRONMENT.md` §15, `archive/work/server-park-idle-slots/`,
`WORKLOG.md` 261025.006, PR #225.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §57.

## 58. A per-device scalar is sound only if its inverse lands on that device's partial before the reduce (r137, block 14) — TEMPORARY

**Status: doctrine for a temporary block.**  `-sm relaxed-tensor` exists only so `flint`/`mellum`/`mistral4`
can tensor-split; it is expected to be dropped when upstream fixes the MoE amax under a tensor split
(`TODO` #104).  The rule below is what makes it sound, and it applies to any future "replicated tensor whose
values differ per device" `PER_DEVICE` state.

**The graph shape.**  `build_amax_src1_f16` takes the max of a whole matmul row and divides `cur` by a
power of two `e` derived from it, undoing it on the down-projection output.  Under a tensor split no device
holds a complete row (`n_ff_exp` is split on axis 0), so each device's `e` is the max of its own slice.  The
claim is that `sum_d W_d . (x_d / e_d) * e_d == sum_d W_d . x_d` **exactly**: `e_d` is a power of two, so the
scaling commutes with the sum and with the Q8_1 block quantization (whose block scale is `max/127`), and
`e_d <= e_global` (a local max cannot exceed the global one) means every device keeps at least the
reference's f16 headroom.

**The rule.**  That equality only holds if the multiply by `e_d` is part of the device's own subgraph, i.e.
if the reduce point stays **after** the per-device undo.  In the Meta backend that is the delayed-reduce
MUL-chain in `ggml_backend_meta_graph_compute`, and it must accept `PER_DEVICE` next to `MIRRORED`.  If it
stops matching, the all-reduce lands on the `mul_mat_id` output and the multiply then uses **one** device's
`e` on the **summed** partial.  That failure mode is silent in the common case: with the shipped divisor
(1024) `e = 1` unless a row max exceeds 1024, so a broken ordering and a correct one produce identical
output on ordinary prompts.  **Verify this mechanism with `e != 1` forced** (the r137 check temporarily
lowered the divisor to 1), not with the shipped one.

**What is permitted.**  The state may be produced only by `handle_pool_1d` for a whole-row `POOL_MAX` over
an axis-0 split (a windowed pool would change the output *shape* per device).  It may be consumed only
elementwise/broadcast on the device that produced it (`div` into `cur`, `mul` out of the down projection).
Every copy, gather, reconcile or read-back path aborts.  Anything else is `MIRRORED` semantics misapplied,
which is exactly what upstream #31081 removed.

**Scope.**  Exact on RDNA/HIP.  A backend whose in-kernel `src1` rescale is **non-linear** (Vulkan's
clamp-into-fp16-range, #30656) is not equivalent, which is why this is an opt-in mode and not part of
`-sm tensor`.  `ggml_pool_1d` has exactly one producer in the llama graph, so the state is unreachable from
any arch that does not build the amax rescale.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §58.


## 59. A fused window reads a tensor the graph keeps alive for it, never an unpinned ancestor
A backend-side fusion is invisible to the graph allocator: the allocator frees a tensor after its *last
graph use*, which for a fused window can be a node the fusion then skips or a node that runs *before* the
window.  So "the fused kernel reads tensor X later than the allocator thinks X dies" is only sound when X
is guaranteed to stay live, and the only such guarantee in a ggml graph is `GGML_TENSOR_FLAG_OUTPUT`
(`ggml-alloc` never recycles a pinned tensor) or a tensor the window itself writes (which the alias checks
cover).

The qwen4exp combine+norm matcher violated that in r138 (issue #226).  The repeat-anchored window starts at
the `REPEAT`, so the chain's `scale1 -> sigmoid -> scale2` nodes all run standalone **before** it.  The
matcher read `inject = scale1->src[0]` — the raw GEMM output — whose last graph use is `scale1`, so the
allocator handed its buffer to the chain's own SIGMOID, and the fused kernel applied the whole scale chain
to a sigmoid output.  r138's #31028 merge had made `inject` a `SCALE` node (the `1/hc` moved into
`build_hc_mix`), which is what put a node between the pinned tensor and the read; a `ggml_set_output` on
the *handed* tensor was still there, one node too late.

**Rule.**  Read the tensor the emitter pins, with **identity** op params if the pinned tensor is the output
of a chain the matcher would otherwise fold (here: `inject = scale1`, `s1 = 1`, `b1 = 0` — bit-identical,
because the SCALE kernel already stored `s1*x + b1` and `hc_mul_rn(1,x) = x`, `hc_add_rn(x,0) = x`), and
**require the pin** (`flags & GGML_TENSOR_FLAG_OUTPUT`): an unpinned emitter must lose the fusion, not read
a recycled buffer.  An emitter that hands a `SCALE` to such a matcher is the shape that breaks — a new one
must either pin the tensor the matcher reads or not fuse at all.

The companion case is the reason the rule is stated per-matcher rather than globally: the **scale1-anchored
A-chain** matcher anchors *at* `scale1`, so that node is elided and `scale1->src[0]` really is live at the
window (and `add`/`mulg`, the only writers, are alias-checked).  Descending is correct there and wrong in
the repeat-anchored one; both are documented in place so a future "simplification" cannot unify them.

**Second half of the rule: reduce like the kernel you replace (r141).**  Reading the right tensor is not
enough — the fused combine also *computes the RMS norm*, and a norm's result depends on the summation
grouping.  `hc_combine_norm_f32` owned three strided scalar columns per lane, while `rms_norm_f32`'s **vec4**
path (taken for `n_embd % 4 == 0` with aligned operands) gives a lane the four columns `4*i .. 4*i+3` and
sums them as one `a*a + b*b + c*c + d*d`.  (**r145, issue #229:** which of the two groupings the chain takes
is now the *numerics selector* of §60 — the **strided** one by default, the vec4 one only under
`GGML_CUDA_RMS_NORM_VEC=1` — and `hc_combine_norm_f32` follows it.  The rule is "mirror the chain", not
"mirror the vec4 path".)  Different partials -> a different `block_reduce` input -> a
different `scale`.  Measured on Flash-Next GSQ against the unfused chain: **0.018523** mean KLD / 95.588 %
same-top-p (and 0.021338 / 95.882 % on the pre-r138 r135 build, so it had always been there), which is
outside this rulebook's 0.005 / 98 % limits even though PPL agreed to 4 dp.  With the kernel owning the
chain's columns: **−0.000000 / 100.000 %** on `-sm tensor` and **0.000000 / 100.000 %** on
`-sm layer -ts 59,41`, and the *greedy text* of the fused arm is byte-identical to
`GGML_CUDA_DISABLE_HC_COMB=1` (182 chars sha `a99ccbd97ecb`).  Ruled out on the way (all measured, all
unchanged): `GGML_CUDA_MMB=0`, `GGML_CUDA_BF16_SRC1_CACHE=0` (so not the BF16 src1 cache write) and
`LLAMA_HC_PIN_BLOCK_OUT=1` (so not the `block_out` pool copy); the harness control (chain vs chain with the
*other* hc fusion disabled) is exactly 0.000000 / 100.000 %.

**Corollary — the pin is per tensor object (r141).**  A pin on a *view* does not keep the view's root alive,
so the repeat-anchored matcher now requires `inject->view_src == nullptr` as well as the pin.  That is what
lets a **merged-tensor** (post-#31028) GGUF take the fusion: its `inject` is a strided view of the merged
GEMM, so `build_hc_mix` materialises it with `ggml_cont` (a plain row copy) and `build_hc_combine` pins the
result.  The matcher no longer requires `inject` to be a `SCALE` at all — it reads `sigm->src[0]` with
identity op params, which is what a separate-tensor GGUF hands it too (the r140 shape).

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §59.

## 60. A reduction-order change is a new numerics reference; every fused norm kernel must reduce like the chain, and the delivery's reference is the pre-#29720 strided one
**Claim.**  An RMS-norm sum's *partial-sum grouping* decides its last bits.  Every layer then moves by
~1 ulp, and greedy MTP draft acceptance is a **discrete** function of that, so a grouping change is not a
neutral refactor and not a free prefill optimization -- it is a new numerics reference, and the reference is
whatever the fused kernels standing in for `rms_norm_f32` reproduce.

**Rule.**
1. **One reduction, and it is the strided one by default.**  `ggml_cuda_rms_norm_vec()` (`common.cuh`) is the
   single selector; `rms_norm_f32`'s dispatch and **every** kernel documented bit-identical to it consult it
   (`hc_combine_norm_f32` takes it as a launch argument).  Never hard-code the vec4 grouping.
2. **A new/changed fused norm kernel owes the `--ub 1` KLD probe** against its own disable switch
   (`GGML_CUDA_DISABLE_NORM_Q8_1`, `GGML_CUDA_DISABLE_NORM_PAIR`, `GGML_CUDA_DISABLE_CONV_FUSION`,
   `GGML_CUDA_FUSE_GDN_NORM_GATE=0`, `GGML_CUDA_DISABLE_RMS_NORM_MUL_ROPE`, `GGML_CUDA_DISABLE_HC_COMB`) and
   must read **0.000000 / 100.000 %**; same-seed greedy text is the weak instrument here.
3. **`GGML_CUDA_RMS_NORM_VEC=1` is an A/B arm, not a shipping mode**: it keeps every fusion *on* but makes
   them approximate, and it re-rolls the acceptance lottery.  Anything measured with it on is not comparable
   to a recorded MTP/acceptance number.
4. **Do not "fix" an MTP acceptance report by touching the draft.**  Measure the target's numerics first: if
   `plain == draft-mtp` holds, the band is consistent and the difference is the reduction order (§59), not
   the draft.

**Numbers** (r145, issue #229): the r127 re-base adopted upstream #29720's float4 `rms_norm_f32` path
unconditionally.  The reporter bisected a **-7..-9 % tg** regression to that commit (Qwen3.8-27B UD-Q5_K_XL,
`draft-mtp n3`) and `GGML_CUDA_RMS_NORM_VEC=0` restored r100/r126 bit-for-bit.  Reproduced in kind here (Q4_K_XL,
1 GPU, greedy, `draft-mtp n3`, 5.2k prompt) **with the SSM decode fusions disabled**: acceptance **0.611
(58.0 t/s) float4 vs 0.792 (68.7 t/s) strided**, deterministic over repeats; on the default (fusions on) arm
the same change is *positive* here (+0.7..+1.3 points, 94k and 5k contexts).  Both arms are pure
(`plain == draft-mtp` byte-identical), PPL agrees to 4 dp -- the sign is a coin flip on the payload, which is
why it cannot be a shipping default.  The decode-band kernels documented bit-identical to `rms_norm_f32`
(`rms_norm_q8_1_f32`, `gdn-conv.cu`'s folded q/k norms, the GDN norm gate, `rms_norm_scale_pair_f32`,
`rms_norm_mul_rope_f32`, `hc_combine_norm_f32`) became *approximate* under float4: **0.000511 / 0.000529 /
0.000441** mean KLD on the `--ub 1` probe where the contract says 0, and **-0.000000 / 100.000 %** for every
one under the strided reduction.

Record: `benchmarks/2026-10-26-rms-norm-float4-ab.md`, `WORKLOG.md` 261026.002, `ENVIRONMENT.md` §7.5.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §60.

## 61. A fused op must reproduce the model's own chain — an intermediate's scale convention belongs to the emitter, and a self-consistent op pair can still be wrong
**Claim.**  The oracle of a fused op is the **unfused chain the model emits** -- not the op's partner, not its
own CPU reference, not another build of itself.  An intermediate tensor's *scale convention* (where a `1/hc`
or a `2.0` lives) is a property of the **emitter**: when a model has two interchangeable emitters for the
same intermediate, each fused consumer must match the *chain*, never the sibling op.  A pair of fused ops
written hand in hand stays mutually consistent and can still both be wrong.

**Rule.**
1. **A fused op's reference is the model's chain, and the arms must be crossed - with EVERY switch pinned.**
   `scripts/gate-hc-fusions.sh MODEL.gguf` runs the mix/combine arms (plus the CUDA-side chain fusions and the
   DSV4 HC pre/post pair) with all four switches named, and fails unless each hard arm is **byte-identical to
   the true unfused chain** (all four off).  Leaving a *defaulted* switch alone is not a control: the two DSV4
   switches default non-uniformly (`fused_dsv4_hc_post` is `meta_split_active`) and the DSV4 ops are
   unreachable from a fused mix/combine graph, which made the old reference arm a DSV4-op arm on any tensor
   split (r309, `TODO` #341).  Run it once per hc-down weight class -- Q8_0/BF16 `hc_attn_down` takes the fused
   mixer, any other quant takes the chain (`--types MODEL.gguf` prints the class) -- and once per split state;
   the gate's `defaults` arm reports which state the run took.  Two arms of a two-way switch is not coverage.
2. **An intermediate's scale belongs to the emitter.**  If two emitters can produce the same intermediate the
   convention is stated once and both implement it; a `/hc` (or any scalar) inside a *consumer* is a
   convention claim a re-base can invalidate.  `GGML_OP_HC_MIX`'s inject tail now carries the scaled logit
   exactly as `build_hc_mix` does, and `GGML_OP_HC_COMBINE` divides by nothing.
3. **A kill-switch must be numerically inert, and an A/B knob must actually change the arm.**  `LLAMA_FUSED*=0`
   exists for A/B and bisection; an arm that changes the *result* invalidates every A/B taken with it and can
   hide a defect.  The converse bites too: `GGML_CUDA_DISABLE_HC_FUSION` / `_HC_MIX` / `_HC_COMB` look for
   patterns in the **unfused chain**, so on a default build they are **inert** and a "byte-identical" A/B with
   them proves nothing.  Verify the knob changes the graph or kernel under the arm being compared.  When an
   arm is approximate by design, the gate reports it, never passes it silently.  Since r566 the DSV4 pre/post
   ops are exactly the chain's arithmetic and are HARD arms; only the opt-in HC16 producer-slot arm
   (`GGML_CUDA_MMB_HC16=1`, §59) remains a separate documented numerics arm.
4. **Re-base checklist item:** a re-base that touches a model definition can invert an intermediate's
   convention.  Diff the model's `build_*` emitters against the fused ops' contract and run the
   fusion-equivalence gate -- "block 11 owns the HC ops" is not enough.

**Numbers.**  `gate-hc-fusions.sh` on three GGUFs of both classes (Flash-Next Q5_K_M and IQ4_NL = chain mixer,
GSQ-RCO IQ3_XXS = BF16/fused mixer): all 6 hard arms byte-identical to the chain (Q5_K 445 chars
`c8e579144ff1`, BF16-hc 449 `6a102dbc62d6`), while the pre-fix build fails every non-Q8_0/BF16 arm and
produces an **empty generation** on the BF16-hc model's combine-off arm.  The arm the delivery had right does
not move (`246463129328` before and after) -- which is why ten releases passed.  The fusions pay: GSQ-IQ3_XXS
`-p 512 -n 64` **34.78 t/s** vs **31.73** with both arms off (+8.7 %), prefill flat; IQ4_NL 34.49/34.35 and
Q5_K 33.80/33.57 (parity, chain-mixer class).  The DSV4 `HC_PRE` / `_POST` ops were **reported** arms from r157 on
(mean KLD 0.021542 / 95.814 % on the old Flash-Next IQ4_NL 40-chunk record; 0.023725 / 96.588 % on the PROJFIX
10-chunk re-measure), because their collapse contracted MUL+ADD into an FMA where the chain rounds each product
before the add.  **r566 made both ops, the post+RMS kernel and the fused mixer collapse replay the chain's separate
MUL and ADD roundings and fixed the post+rms matcher priority**, so every reaching class/split now reads
**0.000000 / 100.000 %** against its chain (Qwen4 UD-Q4_K_XL and UD-IQ4_XS in-domain layer/tensor; Flash-Next IQ4_NL
PROJFIX 10- and 40-chunk; BF16-hc GSQ-IQ3_XXS 10-chunk) and `dsv4_pre_op` / `dsv4_post_op` are **HARD** arms in
`gate-hc-fusions.sh`.  The opt-in HC16 producer-slot arm (`GGML_CUDA_MMB_HC16=1`, 0.015575 / 95.259 % at its own
point) is the remaining separate BF16-rounding numerics arm and is off by default.  The Flash-Next IQ4_NL base is
recorded from the shipped default and the hard oracle is unchanged.

**r309 correction (`TODO` #341).**  With every switch pinned the picture is sharper, and one earlier claim was
too strong.  On the IQ4_NL class at 3 devices `-sm tensor` the true chain, `mix_op`, `comb_op`, `both_ops` and
`GGML_CUDA_DISABLE_HC_FUSION=1` all read **450 `bc46095cf4c6`** -- the ops ARE exact there; what had looked
like a combine disagreement was DSV4_HC_POST vs HC_COMBINE (444 `7ea23f309705` for the pre op alone, 454
`9b4b033b33f7` for the post, 446 `a5d0ec7b809d` for all four).  On the *fused-mixer* class the mixer op is
**numeric, not an alias**: its inject half is the fused band dot where the chain's is the lora GEMM, measured
mean **KLD 0.000000 / same-top-p 100.000 %** against the chain (20 x 512 wikitext) -- rounding level -- and yet
a greedy near-tie flips under `-sm tensor` (chain 449 `d62340fbf566`, mixer 449 `6a102dbc62d6`; they coincide
under `-sm layer`).  So "byte-identical to the chain" holds for the combine op, the CUDA matchers and the
whole chain-mixer class, and does not hold for the mixer op on a fused-mixer class: anchor it, do not quote a
hash from one split as the class's oracle.

Record: `WORKLOG.md` 261026.006 (r148), 261027.007/008 (r157); `archive/docs/patch-notes-history.md` (r382 block 11);
`ENVIRONMENT.md` §7.4.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §61.

## 62. A replay is pure only while its identity is complete: the key must name the layer, and the property compare stays strict (r149, TODO #107)

A HIP/CUDA captured graph bakes every kernel launch argument: device pointers, shapes and the kernel
choice.  Replaying it is therefore *exactly* the direct node loop — same kernels, same arguments, same
numerics — but **only** while the property comparison can prove that nothing it baked has moved.

r149 closed `TODO #107` with the other half of that sentence.  The graph-cache key was
`(first node data, n_tokens)`, and under a split mode every layer's subgraph begins on the same activation
buffer, so all layers shared one entry and each was compared against the previous layer's properties — a
source `data` pointer that had moved by one layer's worth of weights.  The key must name the layer (the
weight it reads, plus a structural signature); the compare stays strict.  Both were measured: the key is
worth **+13.5 %** on a 2x R9700 `-ncmoe` decode, and the identity-free compare the upstream PR offered
alongside it **+0.2-0.3 %** — not a trade worth making, because that compare is the only thing standing
between a replay and a silent wrong answer.

Two corollaries that cost real time to learn:
* **A fingerprint that moves across a rebuild is worse than no fingerprint** (r115's object-address key, and
  PR #106 patch 0002's data-pointer key): it fragments the cache and turns replays into recaptures.
* **A raw device pointer passed as a kernel launch parameter is invisible to the compare.**  The expert
  cache hands the MoE kernels its arena slot table, remap staging, routing staging and both heat mirrors
  that way, so freeing any of them must bump `ggml_cuda_graph_mem_freed` — in the *helper* that returns the
  memory, so a new free site cannot forget.

**r158: the guard's cost, not its content.**  The `uid` early-out above cannot fire (the scheduler mints a
fresh `cgraph->uid` per split per compute, and the Meta rebuild mints fresh child uids), so the compare
runs on every `graph_compute` — with a 1048 B zero-filled temp, a 328 B `memcpy` and a 1048 B `memcmp` per
node, per call, on a hit path where nothing differs (`1.41 %` of a decode-only CPU profile).  r158 compares
`cgraph->nodes[i]` **in place** and only the non-null sources, from a store packed to the sources a node
has (1.4 per node; 70,752 -> 29,840 B per graph entry).  The compared information is unchanged, which is
the whole point: PR #230's follow-up later offered the identity-free compare as an opt-in
(`GGML_CUDA_GRAPH_PROPS_RELAXED=1`, census `properties_changed` 4129 -> 242) and it was declined again —
the honest read of its own numbers is that the ~10³ changes are the r149 collision's leftovers, each
costing one direct call, and its 4-pair confidence intervals cross zero.  Thinning the guard is not how to
get that time back; not doing the redundant work is.

## 63. A verify batch is only as cheap as its widest sequence set: aligning one step's sequences into one ubatch, and the oracle that can judge it (r153, issue #234)
**Claim.**  `llama_memory_hybrid::init_batch()` splits a decode batch with
`llama_batch_allocr::split_equal(...)`, which takes one token per sequence set per round and **stops when the
shortest set runs out** -- so a step in which two slots verify different draft lengths becomes **two ubatches**
(two complete passes of the target over that step).  Padding is not an option (a padded row advances the
recurrent state in `mem_recr->prepare()`), and nothing in the delivery caused it: a fixed
`--spec-draft-n-max` keeps the lengths equal, and the adaptive controller's **per-sequence** depth is what
exposes it.

**The rule: the sequences that verify in one step must present the same row count** -- and the alignment
belongs **inside the drafter whose per-sequence caps created the mismatch** (`draft-mtp-adaptive`:
`LLAMA_SPEC_ALIGN`, on): every drafting sequence gets the deepest cap in the same `draft()` call, bounded by
the call's smallest hard cap (a response running out of tokens) and by the expert cache's band.

**It is deliberately not a cut of the finished drafts.**  r153 shipped that cut and it is a **loss** on an
n-gram-first chain, where lengths differ by *content* (65.6 -> 61.7 t/s, -6 %, prose acceptance 74 % -> 50 %:
splits 12 -> 1, and the lost proposals cost more than the removed pass); r154 removed it.  So a mismatch is
worth equalizing only when a **CAP** caused it: content (including a drafter that gave up, `--spec-draft-p-min`)
is left alone.  A slot that could not draft at all (`get_n_draft_max() <= 0`: its last token, or a full context
waiting for a shift) is a cap that keeps splitting, measured **-0.3 %** to remove and deliberately declined
(`TODO` #111); the gate now *counts* it (`TAIL_MAX`, default 2) instead of excluding it.

**The oracle is per CONFIG, and a two-slot text diff is not an instrument.**  Any fix here changes some slot's
verify width, and a width is a numeric axis (§36, §45, §60): `LLAMA_SPEC_ALIGN=0` and `=1` are two configs,
exactly as `--spec-draft-n-max 4` and `5` are, and the rulebook promises greedy text *per config*.  What is
owed instead: **`n_seq == 1` byte-identical** (nothing to align: `llama-cli` on/off, and every single-slot
server request at 2 and 3 GPUs), the equal-length arm not regressing (-0.4..-2.1 %), and stability across runs
with `ROCBLAS_USE_HIPBLASLT=0` (§44).  **Two-slot pairs are not stable run to run**: four runs of one unchanged
3-GPU binary landed in two basins (1237 vs 1232 chars on the low-acceptance slot, 159 vs 174 t/s aggregate),
because the alignment makes one slot's width depend on its neighbour's adaptive state.  Judge this code by the
split count, the single-slot text and the pair's aggregate t/s -- never by cross-run pair text.

**Numbers** (r152 tree, 27B UD-Q4_K_XL, greedy, `-n 400`, `--parallel 2 --kv-unified`, concurrent high- and
low-acceptance prompts): the pair aggregates **108.1 t/s at 2 GPUs and 86.9 at 3** against **145.6 / 132.2**
for the same prompts with equal-length drafts (+35 % / +52 %, and the penalty grows with device count -- hence
both counts in the gate).  Aligned: **108.1 -> 140.6 (+30 %) at 2 GPU, 86.9 -> 133.7 (+54 %) at 3**, 35B-A3B
`-ncmoe 40` 116.2 -> 149.0 (+28 %), split decode steps 58 -> 0.  The fixed-depth control (fixed `draft-mtp`
depth 5 vs 4, both slots equal in both arms) moves the same slot at the same kind of point, so the delta is the
width and not the change; every emitted token remains the target's own greedy sample.

Corollary for any future verify-width change (a draft depth, a band bound, an alignment): text identity is owed
on the arms where the width does not change, plus a same-width control; a cross-width text difference is a new
per-config reference, not a defect.

Record: `WORKLOG.md` 261029.007-class entries (r153/r154), `benchmarks/2026-10-28-spec-align-111.md`,
`scripts/gate-spec-align.sh`, `ENVIRONMENT.md` (LLAMA_SPEC_ALIGN / LLAMA_SPEC_ALIGN_WIDTH_BAND).

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §63.

## 64. A restored context checkpoint may stand in for a fresh save only because the restore re-establishes everything that save would capture (r155, PR #236)

A hybrid/recurrent memory cannot roll back, so the server keeps **context checkpoints** and a prompt that
resumes from a cached prefix restores one.  It used to restore a checkpoint and then write the identical state
back at the same position before its first batch, which is pure waste (a fresh host buffer of the recurrent
state's size, 150 MiB on 27B).  Since r155 the checkpoint is kept instead (`LLAMA_SERVER_CKPT_REUSE`, on).

Two rules make that sound, and both are constraints on *future* edits rather than on this one:

* **The restore must re-establish everything a save captures.**  The keep is not "the checkpoint was not
  invalidated"; it is "the live state equals the checkpoint".  `common_prompt_checkpoint` currently carries the
  target's `PARTIAL_ONLY` state, the draft context's state and the drafter's stashed spec state, and the restore
  sets all three (the spec state through `common_speculative_set_state`).  A new per-checkpoint payload must be
  restored too, or stashed *before* the keep check, or the kept checkpoint silently describes a state the live
  context does not have - a wrong answer on the **next** resume, not a crash, which is why the gate compares the
  two arms' text rather than looking for a failure.
* **The guard is a position, so it must be invalidated by anything that moves the state.**  `n_tokens_ckpt_restored`
  is cleared by the task's own `SLOT_STATE_STARTED` entry, by `server_slot::reset()` and by the first
  `create_checkpoint()`; a decode in between advances the position and cannot match.  A checkpoint whose
  `data_tgt` is empty restored nothing (`load_tgt()` is a no-op for it) and is refused as a keep source.

And one scope fact worth recording, because it decides where a measurement can see the change: the keep only
fires on a **hybrid/recurrent** target.  `llama_memory_hybrid::seq_pos_min()` is the max of the two caches'
minima and the recurrent cache's single cell carries the last processed position, so the sequence reports
`pos_min == pos_max`, `pos_next` becomes the checkpoint's own `n_tokens`, and the first checkpoint of the
resumed task lands exactly there.  On a dense or SWA memory `pos_next = pos_max = n_tokens - 1`: the new
checkpoint is one token short, no re-save happens at the same position either way, and only the *buffer
recycling* half applies.  `scripts/gate-ckpt-reuse.sh` SKIPs in that case instead of passing vacuously, and it
fails unless the two arms differ in the **mechanism** (kept and never superseded / superseded and never kept),
not only in the timings.

Purity is therefore conditional on the restore being faithful, and the evidence is the arms: 36 requests over
six configurations (1 GPU and 2 slots + parking on the 4B, 27B + DFlash2 at 2 GPU `-sm layer`, 3 GPU
`-sm tensor`, with 16- and 128-token generations, plus a slot save/restore round trip) are **byte-identical**,
and the r154 build reproduces the switch-off text.

---

## 65. A fusion's precondition belongs to the arm it dispatches to: the dense-only `!ids` assert must not gate the routed fused-gate arm (r161, issue #241)

`ggml_cuda_mul_mat_q` serves **two** fused gate/up/GLU arms whose preconditions are disjoint:

* upstream #29948's dense interleaved arm (`has_fusion`): `ids == nullptr`, bias/scale allowed, NVIDIA-only by
  construction (its write-back relies on the MMA accumulator layout); and
* block 08's routed arm (`has_gate`, `ggml_cuda_mul_mat_q_switch_type_gate`): `ids != nullptr`, **no**
  bias/scale, both expert weight tables read with the same ids mapping, RDNA.

The r138 re-base took upstream's whole `if (fusion) { ... GGML_ASSERT(gate && !ids && !bias && !scale); }`
preamble into the function that also serves the routed arm, so the MoE gate/up+GLU prefill fusion -- which
passes `ids` and only `gate` -- aborted on **every** configuration that reached it (issue #241, r159:
`lfm2moe` server prefill).  The rule: an assert in a shared entry point must state the **union** of the arms'
preconditions, and each arm asserts its own where it dispatches (`ids == nullptr` -> dense,
`ids != nullptr` -> the routed kernel).  Bias/scale stay dense-only because the routed arm sets none.

**Guarding a matcher with `ids == nullptr` is not the fix**, and the reporter's branch-1 guard is provably
inert: `ggml_cuda_should_fuse_mul_mat_q` -> `ggml_cuda_mul_mat_q_fusion_matches` requires
`up->op == GGML_OP_MUL_MAT`, so the dense predicate can never match a `MUL_MAT_ID`.  Guarding branch 1 only
*looks* like a fix because the env kill switch (`GGML_CUDA_DISABLE_MOE_MMQ_FUSION=1`) is what actually
stopped the abort; the branch that fires is the routed one.

**Why it survived five releases** (r138-r160): the triple matcher only runs when the *pair* fusion stands
down, and the stand-down is arch-dependent.  On RDNA4 `mmb_cfg().routed = 0` (MMB's routed path is a
measured loss there), so `mul_mat_q_pair` takes the gate/up pair before the triple is ever considered; on
gfx1151 `routed = 1`, the pair stands down *for MMB*, and MMB's fused GLU usually takes the triple -- only a
model whose GLU shape MMB declines (the reporter's `lfm2moe`) falls through to the MMQ triple.  So every
maintainer arm (gfx1201 dense/MoE, gfx1151 Qwen3.x) missed it, and the issue is only reachable on an arch
whose MMB routed path is on with a model MMB's GLU does not cover.  Repro on gfx1201 is
`GGML_PAIR_OFF=1` (which stops the pair from hiding it); on gfx1151 it is the plain server path.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §65.


## 66. A copy that only exists to keep a tensor alive is a graph node, not an output (r163, issue #240)
**Claim.**  F1 (the DFlash device-resident layer inputs) is pure only because the store holds **exactly** the
bytes the post-graph extraction copied there, at the **same rows**.  Moving that copy inside the graph is a
relocation, not a numerics change: `GGML_OP_SET_ROWS` writes a value byte for byte, so the draft's
`ggml_get_rows` source is identical to the one the post-graph device copy produced.

**Rule.**  Three things must hold together, and any one of them missing is a silent wrong answer on the
*next* step rather than a crash:

1. **The row index is a graph input, never a baked offset.**  The store is indexed by the token's row in the
   decode batch, which changes per ubatch; a `ggml_cpy` into a view at a build-time offset would bake it into
   a captured HIP graph and a replay would write the wrong rows (the r149 key lesson, §62).  The indices ride
   in an `I32 [n_tokens]` input tensor filled per ubatch — the same shape the draft's own gather reads with.
2. **The copy's position in the node order is the whole point.**  `ggml-alloc` frees a tensor after its last
   consumer (§"the copy into a view of preallocated memory" idiom), so the copy must be expanded *after* the
   layer that reads the input and *before* the next layer.  An arch that records its layer inputs through
   `llm_graph_result::set_layer_inp()` gets that placement automatically (the next layer's recording expands
   the layer's nodes, then emits the copy); an arch that does not is still correct (the copy lands at the end
   of the graph) but keeps the memory cost it was supposed to remove.
3. **A graph built without an armed store must not be reused once the stores exist.**  The store changes the
   graph's topology (an output becomes a `SET_ROWS`), so `llm_graph_params::allow_reuse()` compares
   `cparams.lf_layer_inp_dev_store` (armed vs not) exactly as it already compares `lf_dev_inject`.
4. **An embedding ubatch still reads the host rows.**  A token row addresses its store row; an image/audio row
   does not (it has no token id), so the draft takes its host path there and the target must fill the host
   rows for that ubatch as well.  The rows are reserved on demand, so only a multimodal run pays for them.

**Cost.**  Five extra `SET_ROWS` launches per target graph (decode: 5 rows of `n_embd`): decode is flat
within noise (106.2 / 106.7 / 106.2 / 106.7 t/s over four alternating `-n 1000` arms), and the win is
**132 MiB of compute buffer** plus **200 MiB of pinned host rows** that F1 never read.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §66.

## 67. An all-reduce arm is a prefill-numerics reference — gate it at the prefill-logit level; and peer access is a host-submission tax (r165, `TODO #109` closed)

The large-tensor all-reduce implementation is a **reduction order**: RCCL's ring, the copy-engine
reduce-scatter/all-gather and the internal pipeline's own CE path sum the same bytes in different orders
(BF16 staging is common to all of them, but the tree does not match).  Swapping the arm therefore moves
prefill logits while leaving the decode band untouched, which puts it in §46's class, not §44's:

1. **The oracle is `scripts/gate-prefill-logits.sh`, and it only reaches the all-reduce on >= 2 devices
   with `-sm tensor`.**  A single-device arm has no comm layer at all, and the CLI's default split (`layer`)
   needs none either — so the gate grew `--sm MODE` and a `--device` *list* for exactly this.  r165's
   record: base arm `GGML_CUDA_ALLREDUCE=hybrid`, candidate the new default, 3 devices `-sm tensor`,
   4B Q8_0 → **mean KLD 0.001448 / same-top-p 98.676 %** (limits 0.005 / 98 %).
2. **Greedy text is not the oracle** (text moves *because* the prefill moved), but the *within-build*
   invariants still are: `plain == draft-mtp` at `n_max <= 7` (the verify widths stay on the internal arm,
   since the small/large crossover is unchanged) and same-arm repeats identical.  Both held at r165 on
   27B Q8_0 3 GPU `-sm tensor` and 35B-A3B 2 GPU `-ncmoe 40`.
3. **`hipDeviceEnablePeerAccess` is a host cost, not a GPU one.**  With the all-reduce path held constant,
   enabling peer access on 3 devices takes a replayed dense decode from 42.25 to 38.77 t/s; a per-token
   synced loop is *equal* (41.1 vs 41.4), the decode window's kernel census is identical, and a 3-device
   probe measures 0.0 % on streaming bandwidth, ALU throughput and GPU per-dispatch cost.  So: never judge
   this class of change by an unprofiled `tg` number alone, never "fix" it by relaxing the graph replay
   (r149/r158), and never assume a kernel microbenchmark can see it — the instrument is a synced-vs-async
   pair plus the AR profile.
4. **It is not reversible.**  After `ncclCommInitAll` has set up P2P, every `cudaDeviceDisablePeerAccess()`
   returns `no error` and the cost stays (37.9 t/s); the diagnostic conclusion is that the cost lives in
   the peer mappings, so a chain that does not want it must not enable it.  The delivery's default chain
   therefore leaves peer access off and routes the large arm by *whether the model offloads experts to
   host memory* (`g_comm_host_experts`, armed by the slab block): host experts → RCCL's ring (a PCIe-bound
   prefill wants it at every `-ncmoe` depth and at `-ub 4096`: 809 vs 604, 555 vs 414, 2901 vs 2344 t/s),
   dense → the copy-engine arm (which wins every dense shape, and an 8k-token prefill shows the staged peer
   copy costs nothing: 2100 vs 2096 t/s).  `GGML_CUDA_AR_CE_PEER=1` and `GGML_CUDA_ALLREDUCE=hybrid` are
   the opt-outs for a topology where the trade differs.

---

## 68. A re-base that inherits an upstream association-order change is a re-baseline, not a purity break (r170, issue #228 follow-up)
**Claim.**  A re-base that inherits an upstream **association-order** change (here llama.cpp #30517 /
`2744e48d1`, which set `VDR_Q6_K_Q8_1_MMVQ` 1 -> 2 and rewrote the q6_K `mmvq` kernel) is a **re-baseline**,
not a purity break.  Every purity claim in this file is a **within-build** invariance -- a verify batch
reproduces single-token decode (§6), a fused op reproduces the chain it replaces (§9/§59/§61), one arm spans
the band (§19/§24/§25/§26), a replay computes what its capture computed (§62).  None of them is "text matches
the previous release", and §5 says why: bit-identity is a **reproducibility** requirement, not a correctness
one.  A consumer's cross-release output-identity gate is a legitimate requirement *of theirs*; it is not a
contract this delivery ever made.

**Rule (doctrine).**
1. **Classify a cross-release move by its carrier.**  A reduction-order carrier (a VDR value, a `nwarps`
   choice, a tile/atom selection, a norm grouping) is a *re-baseline*: the invariants still hold within the
   build.  A scale/convention/identity carrier (§59, §61) is a *defect* -- and from the outside the two look
   the same (a different, still-coherent greedy stream), so bisect to the file and read it.
2. **The oracle for a re-baseline is width purity plus a distribution check, never a cross-release text
   hash**: `plain == draft-mtp` at `n_max <= 7` on the affected payload class, plus PPL unchanged.
3. **Answer a consumer's output-identity gate with a build-time escape, not a runtime arm.**  VDR is a
   `constexpr` the host K-split arithmetic also reads (`get_vdr_mmvq` -> `blocks_per_iter`, `kqs`,
   `calc_nwarps`), so a runtime knob would instantiate the Q6_K `mmvq` family twice and add a third numerics
   arm to every future gate -- for +1.2 % at one width.  `-DGGML_HIP_Q6K_DENSE_VDR1` gates the macro and the
   device selection together, so the host partition and the kernel cannot disagree.
4. **Re-base checklist item:** diff `vecdotq.cuh`'s `VDR_*` defines and the `get_vec_dot_q_cuda()` dispatch
   against the previous base -- an upstream default flip re-scopes the delivery's own per-arch gate silently.

**Numbers** (gfx1151, 2026-10-28, ROCm 10.1.0, `GGML_HIP_NO_VMM=ON`; payload Qwen3.8 Flash-Next Q5_K with
**13 Q6_K** tensors -- the lm_head and 12 attention outputs, exactly what the macro changes):

| arm | tg128 | batched B=1 | B=4 | B=8 | tg128 @ d16384 |
|---|---|---|---|---|---|
| VDR=2 (shipped default) | 33.86 / 33.86 | 33.50 / 33.49 | 81.76 / 81.72 | **104.14 / 103.98** | 31.86 |
| VDR=1 (pre-#30517 order) | 33.83 / 33.81 | 33.48 / 33.47 | 81.75 / 81.55 | 102.94 / 102.60 | 31.86 |

So VDR=2 stays on (neutral at B=1/B=4 and at depth, **+1.2 % at batched B=8**).  Greedy text moves between the
two builds (`d47f08557f75` vs `bf8ddd5271d1`, 128 tokens, one prompt), exactly as the association-order rule
predicts, while width purity is untouched: `plain`, `draft-mtp n3` and `n7` all produce the identical 1302-char
stream (`115141867744`) -- the property that matters, and the one a cross-release text gate cannot see.

Record: `benchmarks/2026-10-28-vdr-q6k-gfx1151.md`, `WORKLOG.md` 261031.00x (r170), issue #228 follow-up.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §68.

## 69. A fusion that stands down for MMB must ask the dispatch predicate, not a weight type (r171, `TODO` #115 closed)

**The claim.**  Two matchers decide who serves a routed (MoE) or dense gate+up pair, and one of them decided on a
different question than the other: `mul_mat_q_pair_try_fuse` stood down whenever
`ggml_cuda_mmb_routed_will_take(w)` / `_dense_will_take(w)` said MMB supported the **weight type**, while the later
`{MUL_MAT_ID, MUL_MAT_ID, GLU}` triplet matcher (and the `mmb` dispatch itself) decides on the **shape**
(`ggml_cuda_mmb_supported_mmid()` / `_supported_mm()`: `T >= mmb_min_t()`, `n_used <= 64`, `K` a whole super-block
count, a contiguous `dst` of the expected layout, ...).  The type-only predicate is a *superset*, so the pair stood
down for shapes MMB never claims — and the mmq/mmvq triple took the gate/up instead, i.e. the pair never ran as the
fallback it exists to be.

**Why it is a correctness rule and not only a preference.**  The same shape predicates are what the graph optimizer
uses to mark an activation **BF16-only**: when every consumer of an activation in the split is a bf16 reader, the
producer skips its F32 store entirely (`ggml_cuda_mmb_mark_bf16_only`, gfx1151's HC16 arm).  A fusion that preempts
one of those readers must therefore not read the F32 tensor — a pair or triple that fuses a pair of MMB-claimed
muls reads exactly the buffer the mark declared dead.  Two rules follow, and they are the invariant:

1. **A fusion stands down on the exact claim** — both muls `ggml_cuda_mmb_supported_mmid()` (routed) /
   `_supported_mm()` (dense).  That is a strict superset of the fused-GLU predicate (MMB's GLU additionally requires
   `mmb_glu()`, a plain unswapped SWIGLU and a matching `dst` layout), so the priority chain is well defined and can
   never preempt an MMB claim: **MMB's fused GLU -> the mmq/mmvq triple -> the shared-quantize pair -> the two plain
   muls**.  The pair is the fallback for the shapes none of them takes.
2. **The marking pass must not elide an activation whose reader a fusion may consume.**  A routed `MUL_MAT_ID`
   consumer no longer authorises `mark_bf16_only` (it marks the bf16 *copy* instead, so the MMB reader still finds
   it).  With (1) in place this is belt-and-braces — the fusion and the mark cannot both be wrong — but the two live
   in different passes (marking in `graph_optimize`, matchers in `graph_compute`), so each must hold on its own.

**Purity is preserved because the arms are the same arithmetic.**  The mmq pair and the mmq triple accumulate the
same dot products with the same `J` tile and apply the GLU elementwise, so the arms produce **bit-identical** output
on every model measured, not merely similar: gfx1151 (LFM2 Q6_K 765 chars, 35B-A3B Q4_K_M 723 chars) reads the same
text for pair == triple == unfused (`GGML_CUDA_DISABLE_MOE_MMQ_FUSION`) == `GGML_CUDA_MMB=0`, and gfx1201 is inert
(`mmb_cfg().routed = 0` there, so the pair already won).  The prefill-logit gate reads 0.000000 / 100.000 % on 27B
Q8_0 and 35B-A3B Q4_K_M.  Time is neutral: gfx1151 pair vs triple 3379/3399 vs 3348/3407 t/s (LFM2) and 2304/2312 vs
2296/2313 (35B-A3B) at pp512, interleaved `r=3` with the dense MMB path untouched.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §69.


## 70. A second sequence in a batch is a *stride* in the mask predicate, not a new mask (r172, PR #247)

**The claim.**  The derived kq mask's encoding is one predicate, `tok_lo <= cell_pos <= tok_hi`, evaluated per
(cell, query token) by both FA kernel families.  It separates "own" cells from "foreign" ones with the `INT32_MIN`
sentinel, which only works while a ubatch holds **one** sequence — so a `--parallel > 1 --kv-unified` context (two
slots prefilling or verifying together, one slot's prefill next to another's decode) kept the packed mask *and*
reserved it, because `sched_reserve()` measures with `n_seq_max` sequences.  Giving sequence `k` of the ubatch its own
position range — cells and tokens both shifted by `k * KQ_DERIVED_SEQ_STRIDE` (`2^23`) — makes the same predicate
exact for a batch of several sequences with **no kernel change**: for `0 <= pos < 2^23` and `k' != k`, a `k'`-cell
lands at `pos + k'*2^23`, which is `>= (k+1)*2^23 > tok_hi + k*2^23 <= (k+1)*2^23 - 1` for `k' > k` and
`<= k*2^23 - 1 < tok_lo + k*2^23` for `k' < k`, so the ranges cannot overlap.

**The rule.**  Four conditions, and every one of them is a refusal, not a fallback surprise: one KV stream
(`n_stream == 1`), every token in exactly one sequence (`n_seq_id == 1`), **no cell carrying two of the batch's
sequences** (a prefix copied with `llama_memory_seq_cp` — the shared system prompt — would have to be visible to two
ranges at once, which one shifted window cannot express), and every position below the stride.  A multi-sequence
batch of **at most 32 tokens** keeps the packed mask: that is exactly the multi-slot verify width
(`2 x 16` rows at `--spec-draft-n-max 15`), the reserve's slack covers its few MiB, and it keeps the per-ubatch
M-RoPE degeneracy scan and the O(used cells) sharing scan off the per-step path.

**Correctness never depends on the reserve latch.**  `kq_mask_derivable()` is evaluated per ubatch when the graph is
built and re-runs the whole predicate, so a batch the form cannot serve takes the packed mask by itself.  The latch
(`kq_mask_multiseq_seen`) exists only for the *reserve*: a pre-split batch that cannot be served sets it, `decode()`
re-reserves once with the packed mask, and no later batch has to grow the compute buffer (issue #42, the same pattern
as the r160 2-D latch).  A multi-sequence batch is the one shape whose refusal depends on the **cache**, not only on
the batch, which is why the reserve cannot predict it and the latch must exist.

**How to judge a change here.**  The oracle is the packed fill itself: the author's diagnostic
(`LLAMA_KQ_MASK_DERIVED_VERIFY=1`) rebuilds each derived ubatch's mask with `set_input_kq_mask` and compares
visibility cell by cell.  Re-run on gfx1201 with **0 mismatches** on every derived multi-sequence ubatch of
llama-perplexity at `-c 512 -b 2048 -ub 2048 --kv-unified` (4 sequences per batch) for dense 27B (1 GPU and 2 GPU
`-sm tensor`), Qwen3.5-4B (hybrid attention+GDN), Gemma4-12B and gpt-oss-20b (both iSWA, the latter with a live SWA
window), plus the 2-slot server shape.  Logit level:
`gate-prefill-logits.sh --ctx 512 --ub 2048 --ab "LLAMA_KQ_MASK_DERIVED_MULTISEQ=0"` reads **0.000000 / 100.000 %**
at f16 and q8_0 KV.  `gate-park-idle-slots.sh` passes (3 GPU tensor, Flash-Next + MTP, 3 slots).  Single-sequence
inputs are byte-identical by construction (offset 0, unbounded non-causal window): dense 27B, 35B-A3B `-ncmoe 30`
and hybrid 4B greedy text is unchanged, and `plain == draft-mtp` still holds (2 GPU tensor, 400 tokens).

**The shared-cell counter is the one thing that can silently lie.**  `llama_kv_cells::get_n_multi_seq()` is a
`uint32_t` maintained by every mutator (`rm`, `seq_rm`, `seq_keep`, `seq_add`, `pos_add`'s empty-out branch, both
`cp` forms, both `set` forms, `reset`; `mv` is net-neutral because its destination is asserted empty).  An
**under**-count is a wrong mask — the fast path would claim "no shared cells" and derive — so the counter is not a
cache: the O(used cells) scan is the semantic answer and the counter only licenses skipping it.  Validate it with the
randomized test (`wip`-side, 400 000 random operations of every kind on 512 cells x 6 sequences, counter == recount
after each, shared cells present in 96 % of the states), and re-run it when a new mutator appears.  The audit warning
the same way: a *new* way to put two sequences in one cell (a future `seq_cp` variant) must bump the counter or the
whole predicate is unsound.

*Narrative:* `archive/docs/GREEDY-PURITY-FINDINGS.md` §70.


## 71. A graph-reorder pass is pure only while it moves nodes alone and the positional matchers are excluded (r180, PR #252)

**The claim.**  Two structural passes in `ggml_backend_cuda_graph_optimize` move `MUL_MAT` nodes earlier in
the graph (`GGML_CUDA_QK_ROTATE`, r177; `GGML_CUDA_MMVQ_CONCAT_REORDER`, r180).  A reorder cannot change a
result: the moved node's sources (its activation and its own leaf weight) are already earlier in the graph,
and the nodes it crosses are guaranteed by topological order not to read it, so no reader is skipped and no
buffer lifetime shortens.  What a reorder *can* break is a **positional consumer** — a matcher that reads
`cgraph->nodes[i + k]` and, having declared the region fused, returns a skip count so those nodes are never
executed.

**The rule.**  Before a reorder is allowed, enumerate the try-fuse entries that (a) anchor at a fixed index
and (b) skip nodes without validating each one, and exclude every input they depend on:

* `ggml_cuda_ssm_conv_in_try_fuse` returns `j - i` having validated only its `MUL_MAT` and the `CONCAT` —
  so **never move a node whose output feeds a `CONCAT` within 8 nodes**: it would land inside the skipped
  window and silently never run;
* `ggml_cuda_ssm_prescan_try_fuse` matches a 16-node chain **by position** (`alpha_w` at `i + 7`,
  `beta_w` at `i + 13`) and only fires when both GDN small weights are `Q8_0` — so **never move a `Q8_0`
  weight**; doing so drops the whole conv + l2-norm + gate/beta fusion (a perf loss, not a wrong answer, but
  it silently disables a shipped win).

Both guards live in the r180 pass and are load-bearing, not tuning.  A pass that gathers *other* families'
small projections owes the same enumeration.

**How to judge a change here.**  A reorder runs at every ubatch size, so the prefill-logit gate must be run
at **three** widths, not one: the default ubatch (prefill shape), `-ub 1` (the decode-width graph) and
`-ub 8` (the captured-graph band).  All three read **0.000000 / 100.000 %** for r180
(`--ab GGML_CUDA_MMVQ_CONCAT_REORDER=0`, on the only GGUF the pass fires on).  Text is the second instrument
and it must be run **within** one device count: 1 / 2 / 3 devices, both MTP split modes, and the DFlash2
draft arm (whose `selector_hidden` is the only other `<= 256`-row quantized weight we hold and which the
pass deliberately does not match) are all byte-identical for r180.

**A reorder's *reach* is a model property, not a kernel property.**  The r180 pass fires only where a
**quantized `<= 256`-row** projection exists: llama.cpp-quantized GGUFs (lmstudio-community's Qwen3.6 range)
keep the GDN `ssm_alpha`/`ssm_beta` at Q4_K, while the unsloth UD quants keep them `F32` and the Q8_0 quant
is excluded — so the same build measures +2.8 % on one file and is inert on another.  Quote the GGUF's
sha256 with any claim about this pass; "inert on our models" is not "does not work".

**Record:** `WORKLOG.md` 261030.004, `archive/docs/patch-notes-history.md` (r382 block 10, "r180"),
`benchmarks/2026-10-30-graph-order-0003-r180.md`, `ENVIRONMENT.md` (`GGML_CUDA_MMVQ_CONCAT_REORDER`).

## 72. A fold that merges two launches with an in-kernel barrier is pure only where it reproduces the first launch's arithmetic *and* keeps writing its output (r182, PR #253)

**The claim.**  The r182 router fold merges a 1-token MoE router `MUL_MAT` with the fused `topk_moe` launch.
The router's logits are recomputed inside `topk_moe_cuda` by block `b` (one block per expert row) with the
**same** thread-to-column map, `float2` loads, unroll, `ggml_cuda_mad` calls and warp + cross-warp butterfly
as `mul_mat_vec_f<float,float,1,256>`, and the *last* block to finish — a `__threadfence()`, then one atomic
on a self-resetting counter — runs the unchanged selection.  The two launches become one with no float
reassociated, so a decode step is bit-identical to the two-launch path.

**The rule.**  Three conditions, each of which can fail on its own:

1. **The arithmetic must be the fused launch's, not "equivalent".**  The fold is only admissible where the
   dispatcher would pick the very kernel whose loop it inlines, so the predicate re-checks the route
   (`ggml_cuda_mmb_supported_mm` first, then `ggml_cuda_should_use_mmvf`, then the *same* block-size choice
   `launch_mul_mat_vec_f_cuda` makes) and refuses every shape where another path would run: a bias, a
   delayed softmax, a Hadamard-hinted `src0` (FWHT), a padded compute-buffer `src0` (cuBLAS), non-F32, a
   non-contiguous operand, an expert count outside 64/128/256, wave64.  Keep it in sync with
   `ggml_cuda_mul_mat` the way `ggml_cuda_mul_mat_takes_mmq` is kept in sync.
2. **The width is the gate, not a heuristic.**  `n_tokens == 1` is required (one logits row): at `ncols_dst
   > 1` `mul_mat_vec_f` accumulates in a different order and the selection's row map is per-row blocks.  A
   verify batch must never fold, which is why the fold is inert under any speculator.
3. **The elided launch's output must still be written, and the tensor still allocated.**  The fold elides
   the *kernel*, never the logits tensor or its store, so any other consumer of `logits` (always later in
   node order) keeps working and the allocator keeps the buffer live.  Turning the logits write into a
   private scratch buffer would silently drop such a consumer.

The in-kernel election is the r182 instance of the delivery's existing cross-block counter idiom (the MoE
down fold): a per (device, stream) counter, zeroed at allocation and reset before the kernel returns, here
taken from the **last** slot (`GGML_CUDA_MOE_RED_CNT - 1`) so it cannot collide with the down fold's
`red_cnt + blockIdx.x` range.  A launch aborted mid-kernel leaves it non-zero — the caveat both folds
carry.

**How to judge a change here.**  The prefill-logit gate at the **default ubatch cannot see this change**:
the fold never fires with more than one token, so the interesting probe is
`gate-prefill-logits.sh --ab "GGML_CUDA_ROUTER_TOPK=0" --ub 1`, which makes every token its own graph and
forces the fold on (confirm it with a `rocprofv3` census in the same build).  r182 reads **0.000000 KLD /
100.000 % same-top-p** there on Qwen3-30B-A3B (gfx1201, 128 experts) and Qwen3.6-35B-A3B (gfx1100, 256
experts), with greedy text byte-identical on/off.  `test-backend-ops -o TOPK_MOE` (608/608) is the op
oracle for the kernel refactor.

**Record:** `WORKLOG.md` 261030.006, `archive/docs/patch-notes-history.md` (r382 block 10, "r182"),
`benchmarks/2026-10-30-router-topk-fold.md`, `archive/work/router-topk-fold/PROMOTED.md`,
`ENVIRONMENT.md` (`GGML_CUDA_ROUTER_TOPK`).

## 73. A fold that elides graph nodes is pure only while every reader it could serve is accounted for, and the write it elides must still happen (r183, PR #256)

**The claim.**  r183 takes PR #256's three GDN decode folds and its shared-expert gate fold.  They are of two
kinds, and each has its own failure mode.

* The **snapshot fold** and the **conv-state gather fold** elide *nodes*: the direct conv kernel writes the
  3-column recurrent snapshot tails (so the `CONCAT` and the snapshot `CPY`s launch nothing), and it reads the
  conv cache row itself (so the deferred `GET_ROWS` launches nothing).  What they elide is a *store* whose
  value the kernel now produces, and a *copy* whose value it now reads directly — both are pure only while
  nothing else depends on the elided node having run.
* The **shared-expert gate fold** elides three nodes (`SIGMOID`, `MUL`, `ADD`) and never stores the gate, the
  sigmoid or the product, so it is pure only while no other reader exists.

**The rules.**

1. **An elided store's destination must be accounted for, and its value reproduced exactly.**  The snapshot
   fold writes what the `CPY`s would have written (`concat[c][col + j]`, i.e. `state[c*3+j]` for `j < 3` and
   `x[(j-3)*C + c]` otherwise) from the same sources, so it is bit-identical.  It is taken only when a runtime
   byte-span check shows that nothing between the `CONCAT` and the conv writes over `state`/`x` or touches a
   snapshot destination, and that the destinations are disjoint from the inputs and from each other.  A new
   writer, a new alias, or a new window in the graph needs that check extended, not bypassed.
2. **An elided copy's reader must be the kernel itself.**  The conv-state gather is deferred only for one
   sequence, at most 16 tokens, with the `CONCAT` as the gather's only reader and only folded snapshot `CPY`s
   writing the cache before the conv.  The kernel then reads the cache row at `src[1][0]`; it must preload the
   channel's three state values into registers **before** the snapshot writes, because one of those writes is
   the write-back to that same row.  Do not reorder that.
3. **The fallback must be a tripwire, not a silent read.**  The deferral and the conv take the same predicate,
   so a mismatch is a code error: `write_tail` and the `CONCAT` both abort rather than read an unwritten
   `GET_ROWS`.  That abort is deliberate; the escape hatch is `GGML_CUDA_FUSE_GDN_CONV_GATHER=0`.
4. **A compute-time predicate that reads data pointers must not be used before allocation.**  The 1-token
   direct conv is gated on the q/k-norm matcher (an allocator-overlap check) and on the decode-only
   `ssm_prescan` matcher, so it lives in `ggml_cuda_gdn_conv_match_at_concat` / `_at_conv`, which every
   compute-time site calls.  `graph_optimize` runs before allocation and uses the structural
   `ggml_cuda_gdn_conv_pattern_at_concat`, which must stay a **superset** (its alloc deps then cover every
   case the compute-time matchers take).  Inverting that would let a conv be taken with no alloc dep.
5. **A fold that never stores its intermediates needs a whole-graph reader count.**  The shared-expert gate
   fold refuses when the gate, the sigmoid or the product is an output or has more than one use (counted over
   every node's `src[]` and `view_src`), and it refuses F16 weights (whose `mul_mat_vec_f` can take a *half*
   accumulator, which the fused path does not reproduce).  It reproduces `op_sigmoid` verbatim and keeps
   `#pragma clang fp contract(off)` on `y + x*s`, the directive `sigmoid_mul_add_f32` carries.
6. **A launch-order-only change is judged by the width probe, never by text or the single-token KLD.**  The
   folds move work between launches on multi-token steps; they do not change any value.  So text identity,
   the canonical prefill-logit gate and even `gate-prefill-logits.sh --ub 1` can all read clean while the
   arm is **not reproducible between runs** — that is precisely how PR #177 was held out from r81 to r185
   (35B-A3B at P=3584: `2b1caf3bd5cfe4e3` x3 / `c2336484ebf6dab2` x2 against a stable stock arm, with clean
   text and clean KLD, and with the probe's own **within-run** `width_purity` reporting `PASS` — the whole
   signal was the between-runs difference).  `test-logits-width-probe` at `P=3584` and `P>=4096` is the
   instrument: the default arm's `W8` and row-0 hashes must be identical across `>= 3` runs and identical to
   each kill switch, with `GGML_CUDA_CONV_DEBUG=1` proving the fold fired (`GDN_CONV_DIRECT ... snap=1`).  A
   run that never reaches the fold is a **vacuous pass** and must be treated as a failure.  This is the
   project's general "that the probe ran is not that it reached the code" rule (§51) applied to a fold.

**Reach is a model property *and* a device-count property.**  Until r186 the GDN folds (and the direct conv
itself) rode a **single-device** gate: the kernel diverged from the reference under a 3x R9700 `-sm tensor`
split from 2026-09-23 and the fusion was kept off multi-device graphs until it was root-caused.  **r186 removed
that gate** because the divergence no longer reproduces (bit-identical post-prefill logits at P=4096 and
greedy text on 1/2/3 devices, `-sm tensor` and `-sm layer`, dense and MoE including `-ncmoe`, prefill-logit KLD
0.000000 / 99.990 %), so the folds now reach the recommended multi-GPU server shape — which is why every
earlier "this is inert on 2+ devices" statement in the records is now historical.  The divergence was never
root-caused, so **the reach is empirical**: a config that was not in the r186 matrix is unproven until the
width probe hashes it, and release gate 14 carries a multi-device arm for that reason.
the shared-expert gate fold needs a **BF16/F32** gate weight, which no quantized model we hold has (it is
inert on 35B-A3B / 4B / 27B / gpt-oss and fires on qwen4exp/Flash-Next).  A bench arm that says "no change"
on a quantized model says nothing about the fold.

**How to judge a change here.**  The prefill-logit gate is the instrument for the *values*, text identity
is the instrument for the *graph*, and `test-logits-width-probe` at `P=3584`/`P>=4096` is the instrument for
*reproducibility* (rule 6 — the only one of the three that saw this fold's defect class):
`gate-prefill-logits.sh --ab "<all four off>" --ub 1` (the decode width,
which is the only width the 1-token conv fires at) reads **0.000000 KLD / 100.000 % same-top-p**, and the
canonical gate at the default ubatch reads the same against the previous release's base.  Same-seed text must
be byte-identical on/off on a single device *and* on a 2-GPU `-sm tensor -ncmoe` arm (inert there, so it
proves the elision did not leak into the multi-device path).  MTP is the third: on 35B-A3B `n_max 7` the
draft/accept counts are identical (362/203), because a verify batch is the band where the snapshot fold runs
on `T >= 2`.  **All three of those passed on r183 while the width probe was not run at all** — run it
(`MANIFESTS.md` release gate 14, `scripts/validate-gpu.sh` step 4c), because a fold is a launch-order change
and only a cross-run instrument can see a launch-order change.

**Record:** `WORKLOG.md` 261030.008, `archive/docs/patch-notes-history.md` (r382 block 10, "r183"),
`benchmarks/2026-10-30-gdn-decode-folds.md`, `archive/work/gdn-decode-folds/PROMOTED.md`,
`archive/work/cpy-2d-memcpy-guard/README.md`, `ENVIRONMENT.md` (§7.1/§7.2).

## 74. A fusion that exists for one cache-quantizer path is sound only while it reproduces that quantizer's write exactly (r187, PR #258)

**The claim.**  With a **quantized** KV cache (`-ctk/-ctv q8_0`) `build_attn` inserts a Hadamard rotation:
Q and K after their ROPE, V before the cache write, and the attention output before the output projection.  Those
rotations broke every decode fusion the delivery had for an f16 cache, so a q8_0-KV Qwen3-30B-A3B ran **726 kernel
launches per token against 510** for the same model with an f16 cache: the V/K/Q row concat, the Q/K norm+rope
pair, the combine's Q8_1 publish and both `fwht_cuda` launches were all gone.  r187 adds five default-on terms
(block 10) that recover them — `GGML_CUDA_QK_ROTATE_HADAMARD`, `GGML_CUDA_FUSE_V_FWHT`,
`GGML_CUDA_FA_COMBINE_FWHT`, `GGML_CUDA_QK_PAIR_FWHT`, `GGML_CUDA_FUSE_ROPE_FWHT` — and the census is back to 510.

**The rule.**

1. **A folded write reproduces the kernel it replaces, not an equivalent one.**  The V row the fused K kernel
   rotates uses `ggml_cuda_fwht_warp<64, 32>` and `ggml_cuda_quantize_q8_0_group` with the *standalone* kernel's
   lane->element map (`col = e*warp_size + lane`), and the FA-combine fold reproduces `fwht_cuda<64, float, true>`'s
   reduction and rounding (`warp_reduce_max/sum<QK8_1>`, `d = amax/127`, `ds = make_half2(d, sum)`).  A
   re-associated FWHT or a rounding change here moves every q8_0-KV logit; the gate that sees it is the `--ub 1`
   prefill-logit A/B (`0.000000` KLD against the all-off arm) plus the width probe, not text.
2. **The elided tensor is single-use and must not alias what the fold writes.**  Both rotation folds require
   `use_count == 1`, not-a-graph-output, and (V) a source that does not overlap the K/V cache rows; the QK pair
   additionally checks Q's rotation output against *every* read of the K half and the K/V cache rows against
   *every* read of the Q half.  When the deferred Q has no K partner, the fallback must launch the form that was
   deferred (the FWHT one), not the plain norm+rope.
3. **The Q8_1 publish happens only on the path that fills it.**  The FA-combine fold creates the projection's
   quantize-cache entry **and** writes it in the same launch, so it may only be requested where the combine kernel
   runs (`parallel_blocks > 1`): on any other path the rotation runs as before and no entry is created.  This is
   the same invariant `GGML_CUDA_FA_COMBINE_Q8` already had (`GREEDY-PURITY.md` §55's range check applies too).
4. **A pass that defers nodes owes the reverse hazard check.**  The rotate moves V's rotation (the Hadamards, the
   views they read, everything downstream) behind the Q chain; a node left *in front* that reads a deferred one
   would reorder a read, so the pass verifies it.  It is 1-token only, which keeps prefill's order stock.
5. **Except the rope-only form, these are 1-token-shape fusions — and that is what the instruments must respect.**
   `GGML_CUDA_FUSE_ROPE_FWHT` takes **any** token count, so it is a prefill path and owes the prefill-logit gate
   (`--ab "GGML_CUDA_FUSE_ROPE_FWHT=0"`, plus `--ub 1`); the other four are invisible to a default-window gate and
   are judged by the `--ub 1` A/B and the `test-logits-width-probe` at `P=3584`/`P>=4096` (r187: 3-run stable,
   bit-identical to the all-off reference, single device and 3-GPU tensor/layer, on the one model that reaches the
   rope-only form).

6. **A second cache quantizer is admitted on its own quantizer alone, and its wave width is part of the
   predicate.**  Since r199 the same five folds also serve a **`q4_0`** cache (PR #262) through
   `ggml_cuda_quantize_q4_0_group`, which reproduces `quantize_f32_q4_0_block` statement for statement — the
   sequential scan's **first** largest `|v|` (an `fmaxf` butterfly, then a ballot for its lowest lane), a NaN
   never winning, `vmax = +0` for an all-zero group, and lane `j` packing element `j` with element `j + 16`.
   Its accumulator is **one 32-lane wave**, so `ggml_cuda_kv_fold_type_ok` takes the **running device's**
   `warp_size` (the caller's `ctx.device` — never a per-node `ggml_cuda_get_device()` and never the primary
   device) and the launch sites assert it: on a wave64 device the ballot would mix two blocks.  The quantizer
   must also stay a **compile-time** choice (the kernels' `kv` template value 0..4): a runtime select cost the
   q8_0 kernel 12.8 -> 15.1 us, i.e. it taxes the arm it was not added for.  `GGML_CUDA_KV_FOLD_Q4_0=0` is the
   kill switch.  **Since r205** the same predicate admits **`q5_0`** and **`iq4_nl`**
   (`ggml_cuda_quantize_q5_0_group`, `ggml_cuda_quantize_iq4_nl_group`; kill switches
   `GGML_CUDA_KV_FOLD_Q5_0=0` / `GGML_CUDA_KV_FOLD_IQ4_NL=0`, +10.2 %/+24.8 % tg128 on gfx1201) — and they add
   the second half of this rule: **a quantizer whose scale is an accumulation must be reproduced in its
   association order.**  `quantize_f32_iq4_nl_block` sums 16 terms into `sumqx`/`sumq2` one at a time, so the
   group form computes term `j` on lane `j` and broadcasts the terms in `j` order, adding each one (32 shuffles
   per block); a butterfly is a different float and would have flipped cache bytes.  A per-element quantizer
   (`q5_0`) needs no such care, but its `qh` word exists only as one ballot over the 32 lanes (bit `j` = lane
   `j`'s 5th bit), which is what makes it wave32 only.

**Scope.**  All five key on the cache `SET_ROWS` being `GGML_TYPE_Q8_0` — that is the quantizer they reproduce —
or, since r199/r205, `GGML_TYPE_Q4_0` / `GGML_TYPE_Q5_0` / `GGML_TYPE_IQ4_NL` on a wave32 device (rule 6).
`q5_1`/`q4_1` keep their separate launches (no group form yet).  **A non-quantized cache (`f16`, `bf16`, `f32`)
is not a scope gap at all**: `llama_kv_cache`'s `attn_rot_k`/`attn_rot_v` require
`ggml_is_quantized(type_k/type_v)`, so such a cache carries no Hadamard rotation (`n_rot_k = 0`) and these
matchers have no pattern to match — which is why r205 implements and ships **no** bf16 write arm (it was written,
measured and removed; the one arch family that forces a rotation on a non-quantized cache is the
DeepSeek32/DeepSeek4/GLM-DSA/DOTS3NOTE indexer exception, an accepted limitation).

**Numbers** (gfx1201, 3x R9700, ROCm 10.1.0, 1 GPU, `llama-bench -r 3`, 3 interleaved rounds, same build dir):
Qwen3-30B-A3B Q4_K_M `-ctk/-ctv q8_0` tg128 **141.2 -> 160.1 t/s (+13.4 %)**, @4096 **127.3 -> 140.1 (+10.1 %)**;
f16 KV **162.7 vs 163.1 / 138.7 vs 138.8** (unchanged); gpt-oss-20b MXFP4 q8_0 **149.0 -> 155.0 (+4.0 %)** and
@4096 **143.2 -> 151.9 (+6.1 %)**.  Purity: greedy text byte-identical on six arches (1 GPU), 3-GPU `-sm tensor`
and `-sm layer`, a `-ncmoe 16` host-expert arm, MTP four axes at `-n 3000` (**text and acceptance identical to the
last digit**, 0.61351 / 0.83360 / 0.89815 / 0.99200), prefill-logit `0.000000 / 100.000 %` against the recorded
bases for both f16 and q8_0 KV, `test-backend-ops -o ROPE,SET_ROWS,FLASH_ATTN_EXT` 7059/7059.  The submitter's own
gaps (multi-GPU/`-sm tensor`, and the rope-only prefill arm) are covered here.

**Numbers, `q4_0` (r199, PR #262).**  Same arms and box, `-ctk/-ctv q4_0`: Qwen3-30B-A3B Q4_K_M tg128
**145.9 -> 161.6 t/s (+10.7 %)** and @4096 **129.5 -> 141.7 (+9.5 %)** on gfx1201, **176.4 -> 197.5 (+12.0 %) /
161.6 -> 179.7 (+11.2 %)** on gfx1100 and **53.9 -> 55.3 (+2.5 %) / 51.5 -> 52.9 (+2.6 %)** on gfx1151;
f16 and q8_0 KV unchanged, and the kill-switch arm reads stock on all three.  Census on gfx1201 (graphs off)
**8547 -> 6915** launches per 12-step decode — the q8_0 arm's count.  Purity: `--kv q4_0 --ub 1` prefill-logit
`-0.000000 / 100.000 %`, the same at the default ubatch on gpt-oss (its rope-only form is the one of the five that
runs in prefill), `test-logits-width-probe` identical at `P=3584`/`P>=4096` (dense 27B and gpt-oss), greedy text
byte-identical on six arms and on all three arches, `test-backend-ops -o ROPE,SET_ROWS,FLASH_ATTN_EXT`
7059/7059, and MTP flat (1 GPU bf16 76.5 vs 76.4 t/s, q4_0 74.6 vs 74.5, 3 GPU tensor q4_0 130.9 vs 130.1,
acceptance identical) — the r191-era gfx1201 MTP cost that held this PR out of r192 does not reproduce at r198
(it was the compiled verify kernels, the same class r198's `mmvq-ksplit-body.inc` fixed for PR #260).

**Numbers, `q5_0` and `iq4_nl` (r205).**  Qwen3-Coder-30B-A3B Q4_K_M, `llama-bench -fa 1 -p 0 -n 128
-d 0,4096 -r 5 -t 8`, three interleaved rounds, `ROCBLAS_USE_HIPBLASLT=0`: `q5_0` KV tg128 **155.9 -> 171.8
(+10.2 %)** / @4096 **139.3 -> 151.5 (+8.8 %)**; `iq4_nl` KV tg128 **130.4 -> 162.7 (+24.8 %)** / @4096
**120.1 -> 146.6 (+22.1 %)** on gfx1201, **+12.2 %/+11.1 %** and **+23.4 %/+22.8 %** on gfx1100, and
**-0.1 %/-0.1 %** and **+0.5 %/+0.5 %** on gfx1151 (a 35B-A3B whose decode is not launch-bound; the fold does
fire there, 16139 -> 15839 launches).  `f16`, `q8_0` and `q4_0` KV unchanged against a pristine r204 build.
Census (gfx1201, graphs off, 12-token decode) **8547 -> 6915** (the q8_0 count) on the 30B-A3B and
**9831 -> 9063** on gpt-oss-20b (its rope-only form).  Purity: `--kv q5_0` / `--kv iq4_nl` `--ub 1`
prefill-logit A/B **0.000000 / -0.000000 / 100.000 %**, the gpt-oss default-ubatch rope-only arm
**0.000000 / 99.990 %** and **/ 100.000 %**, the width probe identical at `P=3584`/`P>=4096`, greedy text
byte-identical on 25 arms (three arches, `q8_0`/`q4_0`/`f16` controls included), `test-backend-ops -o
ROPE,SET_ROWS,FLASH_ATTN_EXT` 7059/7059, and MTP Protocol A flat (67.0 vs 67.1 t/s, drafts 2816 / accepted 2059
both).  `bf16` was **not** shipped: its arm is unreachable (above) and its `--ub 1` A/B read `-0.000001 /
100.000 %`, which the same-build noise-floor arm reproduces exactly.

**Record:** `WORKLOG.md` 261031.005, `WORKLOG.md` 261101.005 (r199, `q4_0`), `WORKLOG.md` 261101.017 (r205,
`q5_0`/`iq4_nl`), `archive/docs/patch-notes-history.md` (r382 blocks 10 / 11), `ENVIRONMENT.md` §7.4,
`benchmarks/2026-10-31-kv-rotation-decode.md`, `benchmarks/2026-11-01-kv-fold-q4_0-promotion.md`,
`benchmarks/2026-11-01-kv-fold-q5_0-iq4_nl-promotion.md`, `archive/work/kv-rotation-decode/`.

## 75. A Q8_1 publish that extends an existing one must be armed by the predicate the kernel implements, and its reach is a quant property (r188, PR #259)

**Claim.**  The 1-token fused MoE gate/up+GLU kernel (`mul_mat_vec_q_moe`, block 10) published the **routed**
lanes' GLU output as Q8_1 for the routed down `MUL_MAT_ID` but not the **shared-expert** lane (the last
`blockIdx.y`, writing `fusion.shared_dst`), so on a model with a shared expert the shared down `MUL_MAT` still
ran its own `quantize_q8_1`.  Since r188 that lane publishes too, into its own cache entry keyed on the
**shared GLU node** with its counters in the lane after the routed ones.  Worth one launch per layer: 40 on
Qwen3.6-35B-A3B, **+1.1 % tg128 / +0.8 % @4096** on gfx1201 and **+2.6 % / +2.3 %** on gfx1100, bit-identical.

**Rule.**

1. **The arming predicate must be the one the kernel implements.**  The shared term is nested inside the
   routed arming block (`glu_q8_on && ids && fusion->gate && warp_size == 32 && dst->ne[2] == dst->ne[3] == 1
   && dst->ne[0] % QK8_1 == 0 && ggml_is_contiguous(dst) && the counter budget`), so it inherits every gate the
   kernel's own `if constexpr (has_fusion)` branch checks — a 32-lane wave, one token, `use_gate`, the shared
   lane present.  That nesting is the invariant: a host-side arming that could be true while the kernel
   declines would leave a cache entry **nobody filled**, and the consumer (which finds entries, never re-checks
   them) would read stale arena and produce silent garbage.  Any future condition added to either side must be
   added to both, or the shared term must move inside it.
2. **The entry is keyed on the tensor the *consumer* looks up.**  The routed publish keys on `dst` (the packed
   routed GLU output); the shared publish keys on `fusion.shared_dst`, which is exactly the src1 of the shared
   down `MUL_MAT`, so the plain dense `ggml_cuda_mul_mat_vec_q` finds it with the same canonical row layout and
   skips its quantize.  The counters must be a **disjoint lane** (`lane = gridDim.y - 1 = nchannels_dst`; the
   routed lanes use `0..nchannels_dst-1`) and the budget must cover `n_used + 1` lanes, or two rows of two
   different lanes share a counter and the group either never completes or completes early.
3. **The write is `quantize_q8_1`'s, to the bit.**  Same 32-lane `warp_reduce_max/sum`, same `d = amax/127`
   and `roundf`, same `ds = make_half2(d, sum)`, and the block that completes a row's **last** group zeroes the
   row's padding blocks up to `MATRIX_ROW_PADDING` (the arena is reused across graphs, so a padded-row reader
   must not find stale blocks) — the shared row is `n_ff` wide and generally not `MATRIX_ROW_PADDING`-aligned.
   The oracle is the `--ub 1` A/B (`gate-prefill-logits.sh --ab "GGML_CUDA_MOE_SHARED_GLU_Q8=0" --ub 1`):
   r188 reads **0.000000 / 100.000 %**.  A default-window gate cannot see it at all (a verify batch is wider
   than one token, so nothing publishes), and neither can text.
4. **Reach is a *quant* property, not only a model one — measure it, do not infer it.**  Block 08's
   `shexp_down_gate` epilogue (`shexp_down_gated_q8_0`, `GGML_CUDA_DISABLE_SHEXP_DOWN_GATE`) already consumes
   the shared GLU + shared down when `ffn_down_shexp` is **Q8_0**, which is what every Unsloth **UD** quant
   keeps for its shared tensors: there the shared down node does not exist and this publish is **inert**
   (measured 839 launches/token before and after on `UD-Q4_K_M`, `shexp_down_gated_q8_0` in the census).  It
   fires on a conventional quant (Q6_K/Q4_K shared tensors: LMStudio `Q4_K_M`, `UD-IQ3_S`).  So a launch census
   decides whether a claim about it means anything, and any number is quoted **with the GGUF**.  The same
   question recurs for the *upstream* fused shared pair: on `UD-IQ3_S` at gfx1100 the matcher declines the
   shared lane entirely (`sup=0`), so even a non-Q8_0 shared down can be unreachable there.
5. **The one-token scope keeps prefill and every verify step stock.**  The publish needs
   `dst->ne[2] == dst->ne[3] == 1`, so an MTP/DFlash verify batch runs the unchanged launches; the only firing
   case inside a speculative run is a 1-token step (every draft rejected), and that step's Q8_1 is
   bit-identical, so text **and acceptance** are unchanged (measured on a dense 27B in both split modes and on
   a firing MoE arm: 7061 chars, acceptance 0.72137 on both builds).

**Numbers** (gfx1201 3x R9700 + gfx1100 1x 7900 XTX, ROCm 10.1.0, 1 GPU, same build dir, 3 interleaved
rounds, `ROCBLAS_USE_HIPBLASLT=0`): Qwen3.6-35B-A3B LMStudio `Q4_K_M` launches/token **748 -> 708**
(gfx1201) / **688 -> 648** (gfx1100); tg128 **139.54 -> 141.10 (+1.1 %)** and @4096 **136.47 -> 137.53
(+0.8 %)** on gfx1201; tg128 **177.90 -> 182.56 (+2.6 %)** and @4096 **178.16 -> 182.28 (+2.3 %)** on gfx1100.
Purity: `--ub 1` KLD **0.000000 / 100.000 %**; default-ub prefill logits unchanged; greedy text byte-identical
at 1 GPU, 2 GPU `-sm tensor` (both x8 pairs), 3 GPU `-sm tensor`, 3 GPU `-sm layer`, a `-ncmoe 20` arm and on
gfx1100; `test-backend-ops -o MUL_MAT_ID` 931/931; `llama-batched-bench -npl 1,4,8` +1.1 % at one slot and
flat at 4/8.

**Record:** `WORKLOG.md` 261031.006, `archive/docs/patch-notes-history.md` (r382 block 10), `ENVIRONMENT.md` §7.4,
`benchmarks/2026-10-31-shared-glu-q8.md`, `archive/work/shared-glu-q8/`.

## 76. A conservative guard owes a fallback that is not pathological, and the refusal must be signalled (r189, from the KV campaign)

**Claim.**  r183's driver-refusal guard in `ggml_cuda_cpy_as_memcpy_2d` (keep `cudaMemcpy2DAsync` only while a
copy's padded span fits the tensor) is correct and stays, but its fallback was
`cpy_scalar<cpy_1_scalar<float,float>>` — three integer divisions and three modulos **per element**.  The
delivery reaches that path: qwen4exp with a quantized indexer key cache (`-ctk q8_0`; the fused
`INDEXER_SCORE`/`INDEXER_FILL` path is F32/BF16/F16 only) takes the per-op chain and makes one refused copy per
layer per prefill chunk (`w=512 sp=2048 dp=512`, `h` = the QSA index-block count).  r189 adds `cpy_2d_vec16`
(one 16-byte unit per thread, row from the grid) for the F32, 16-B-aligned case.

**Rule.**

1. **The guard stays; the fallback is what gets fixed.**  Narrowing a guard whose exact driver rule is
   unverified would trade a silent wrong answer (or a load abort) for speed; making the fallback fast costs
   nothing and keeps the r183 load fix (re-verify that arm: Flash-Next GSQ-IQ3_XXS, 3 GPUs, `-sm tensor
   -ncmoe 48`).
2. **Vectorise only where alignment makes it bit-identical.**  F32 with `width`, `spitch` and `dpitch` all
   multiples of 16 B and both pointers 16-B aligned: 16 B is four whole floats at the same offsets.  Every
   other type and every unaligned geometry keeps the scalar kernel; the grid limits (`65535` per dim) are
   checked so a taller copy falls back rather than truncating.
3. **The refusal must be its own signal.**  `ggml_cuda_cpy_as_memcpy_2d` also writes `width` before rejecting
   `spitch < width || dpitch < width` — a *different* case (self-overlapping rows, which need the flat element
   mapping).  Inferring "the guard refused" from `width != 0` would send that geometry to a row-per-row copy
   that reads and writes the wrong bytes.  Pass an explicit flag (r189: `guard_refused`).
4. **Record it as a regression fix, and quote the arm.**  On the delivery's own arms the copies are
   prefill-phase and the wall time is flat (1010 -> 637 ms of a 105k prefill's copy time, ~0.3 % of its kernel
   time); the campaign that found it measures 5.20 -> 1.83 ms/token on its sparse/pool **decode** shape, which
   no delivery-only arm reproduced.  A "regression fix" that is presented as a speed-up gets re-litigated.
5. **A fresh-process text comparison still needs `ROCBLAS_USE_HIPBLASLT=0`.**  One verification run of this
   change without it read a different hash (the per-start hipBLASLt solution pick, §44), which looks exactly
   like a purity break.  Re-run with the env set before believing it.

**Numbers** (gfx1201, 1 GPU, Flash-Next GSQ-IQ3_XXS, `-ncmoe 48`, `-ctk/-ctv q8_0`): refused copies
**1010 -> 637 ms** of a 105k-token prefill; whole run 329.16 vs 329.28 s; `pp16384` 339.3 both, `tg64 @
d49152` 26.7 both, deep generation 30.9 vs 30.4 t/s.  Purity: text identical at 4k and 105k depth, 3-GPU
qwen4exp and dense 27B; prefill-logit 0.000000 / 100.000 % (qwen4exp q8_0) and -0.000000 / 100.000 % (dense
27B); `test-backend-ops -o CPY` 251/251; the r183 load arm loads; no GPU faults.

**Record:** `WORKLOG.md` 261031.007, `archive/docs/patch-notes-history.md` (r382 block 10), `benchmarks/2026-10-31-cpy-2d-vec16.md`,
`archive/work/cpy-2d-vec16/` (promoted beta, campaign commit `f8e47e392`), `archive/work/cpy-2d-memcpy-guard/`
(the r183 note, with the r189 follow-up).

---

## 82. Removing a synchronized readback from the decode band is pure only while the device map it replaces is fresh (r203, PR #266)

**The claim.**  The host-expert decode band can skip the per-op routing readback (and the device
`synchronize` it forces) by mapping the routing to slot ids on the device, as long as every expert is still
read from the bytes it was read from before **and** the map is rebuilt whenever the residency changes.  Both
hold in r203's fold: the arm is bit-identical to the eager one on every deterministic oracle, with identical
MTP acceptance and prefill KLD 0.000000.

**The rule -- three things a change must keep:**

1. **`slot_dirty` is the map's only freshness signal, and every slot mutation must set it.**  Fill, eviction,
   stand-down, slab eviction (`moe_cache_evict_slab_range`), shrink, device migration and re-arm all do;
   `free_table_buffers_locked` also frees the devremap state.  A stale map reads a slot that now holds a
   *different* expert (fluent wrong text), and the cold encoding makes it worse: cold ids are `slots + e`, so
   a slot-*count* change without a rebuild indexes the pinned master at the wrong offset, or past it.  Silent
   wrong answers, not a crash -- one clean-looking arm proves nothing.
2. **The lag is policy-only.**  The policy consumes the previous call's routing, so it may admit the wrong
   expert for one step.  That is safe because it cannot move a read address: an id is either a resident slot
   (arena) or `slots + e` (cold, pinned master), and both are that expert's bytes.  A device-side *policy* is
   the r40 family (`ENVIRONMENT.md` §1.2) and stays removed.
3. **An in-place read from the pinned host pool is guarded by the eager path's synchronize.**  The pool's
   demand path never evicts a resident and retiring slots are excluded, but `pool_rerank_from_heat_locked`
   rewrites slots with plain host copies from `moe_cache_update_host`, which runs after
   `ggml_backend_synchronize(input_backend)` and the ids readback's sync.  Remove that sync and the pool-cold
   read -- and the pool-sourced fills -- lose their guard.  **r221 answers this for the remap's own pool cold
   source by construction rather than by a sync**: a covering pool (the only one the remap may use -- a
   sub-complement pool declines every offer) has a *write-once* `expert -> slot` map after sizing, because
   the demand path never evicts a resident, `pool_rerank_from_heat_locked` now returns before any bookkeeping
   when `want` is every expert, and `keep_all` no longer retires a mirror's slot.  Coverage is a property of
   the budget, not of the run; a lazy `pool_rerank` would reintroduce the hazard.
4. **The take-over must be constant for a shape once `g_sized`.**  A captured graph bakes the redirect (the
   arena base and the `remap` pointer become kernel arguments), so a decision that flips later -- a cold
   source that becomes available mid-run, a table that stops being covered -- leaves a replayed node reading
   a baked address while the host has taken the eager path.  That is a wrong read, not a slow one: latch such
   predicates once, at sizing (`dr_pool_ok`), and re-check them only to *decline*, never to acquire.

**The oracle.**  Not a concurrent two-slot text diff (`§38`: the unchanged eager build read two text basins
run to run here).  Use single-sequence arms, a *sequentially* driven 2-slot server, the MTP acceptance counts
and the prefill-logit gate.

**Numbers** (gfx1201, 1 x R9700, 35B-A3B UD-Q4_K_M `-ncmoe 40`): 8/8 text arms identical (pinned x pool,
both switches, 128 and 1000 tokens, a 2048 MiB thrash arena, gpt-oss-20b MXFP4, sequential 2-slot); MTP
acceptance 0.76089 = 1397/1836 (P) and 0.83340 = 2141/2569 (R) on both arms; prefill KLD 0.000000 /
100.000 %; **+8.4 %** TG pinned (60.6 -> 65.7), **+4.8 %** pool (57.6 -> 60.4), +14.1 % / +9.2 % at
`-npl 4`/`-npl 8`.

**r221 broadened the scope to every split and to a covering pool** (`TODO` #269) and re-measured it there:
`-sm tensor` at 1 / 2 / 3 devices **+9.9 % / +16.1 % / +28.4 %** (the eager path's meta synchronize is what
the remap removes, so the win scales with the device count), the default `-lme auto` **pool mirror** (a
covering pool) **+9.9 %**, `llama-batched-bench -npl 1/4/8` +5.0..6.0 %, MTP +5.3 % with a bit-identical
0.75655 = 693/916.  A sub-complement pool declines (`0 of 3840 offers served`) and keeps the eager path.

**Record:** `WORKLOG.md` 261101.011 and 261105.007, `benchmarks/2026-11-01-host-expert-device-remap.md`,
`archive/work/pinned-decode-remap/`, `archive/docs/patch-notes-history.md` (r382 block 09).

## 83. Skipping a routed expert is not a speed-up — it is a different model (2026-11-02, from the no-XNACK / Avalon analysis)

**The claim.**  A "boutique" MoE engine can buy generation throughput by dropping, per token, the experts whose
routing rank falls below a threshold — Avalon ships it as `GGML_CUDA_MOE_TAIL_SKIP` (**on by default**, citing
`Strata` for the same practice) and reports its owners' own sensitivity as 66.1 vs 62.8 t/s on a short prompt and
57.3 vs 51.2 t/s at 250k filled, i.e. **+5.3 % and +11.9 % generation**, with "GSM8K the same with and without".

**The rule.**  **Never adopt this in the delivery, not even gated.**  A routed expert's output is multiplied by
its router weight and summed; dropping it removes a term from the layer's arithmetic.  That is not an
approximation of the same function — it is a *different model*, and the error compounds autoregressively, so it
is worst exactly where it is least measurable: deep context, long chains of thought, low-margin tokens.  Three
consequences follow, and they are policy, not preference:

* a number measured with a tail skip is **not a number about llama.cpp or about the model** — it may not be
  quoted, compared, promoted or used as a baseline anywhere in this repo, in a release note or in a reply;
* when benchmarking against an engine that ships it (Avalon, Strata), **turn their switch off** (`Avalon:
  `GGML_CUDA_MOE_TAIL_SKIP=0`) or state in the same sentence that the comparison is between two degraded
  engines; their published "44 % faster than Strata" is both-engines-degraded, which makes it apples-to-apples
  and still tells you nothing about quality;
* "GSM8K is unchanged" is not evidence.  It is a short, templated, near-greedy eval — the instrument that
  cannot see this class of defect, the same way a 32-token greedy oracle cannot see a uniform prefill-logit
  shift.  The instruments that *can* see it are the delivery's own: long-horizon same-seed greedy purity at
  depth, the MTP four-axis acceptance gate, and the prefill-logit KLD gate.  A tail skip fails all three by
  construction, which is why it can never be "validated" here.

**Numbers.**  Theirs, as published (Nov 2026, one 7900 XT, one 4090): +5.3 % / +11.9 % generation.  Ours: none,
and none is owed — the delivery does not implement it and will not.  The figure to remember is the *size* of the
temptation: a 5-12 % generation "win" for silently deleting part of the model, which is exactly the trade the
`GREEDY-PURITY` invariants exist to refuse.

**This repo already measured it once, in the engine's own log.**  `archive/work/moe-cache-coverage/
FINDINGS-2026-10-17-coverage-vs-defrag.md` row 3 dissects Strata's `STRATA_ROUTE_TAIL_SKIP=7` (**default ON**;
`src/core/expert_source.cpp:3702-3712`): a missed expert that every token of the window routes at rank >= 7 is
*neither copied nor computed*, its contribution dropped **without renormalisation**, and because it is not a
lookup it is not counted as a miss either.  It is worth **6.5 points** of that engine's reported hit rate, and in
the maintainer's own run it silently skipped **201 978 experts in one request** — the same run is 98.4 % as
reported and **91.9 %** on an apples-to-apples "was the expert resident" basis, against **90.6 %** for this
delivery's own cache at 38.3 % of pairs held, i.e. *within 1-2 points on comparable accounting*.

**Two inflations, and they are not the same thing.**  *The hit rate* is inflated **definitionally**: the skip
happens before the accounting, so it removes both the fetch and the miss — one cannot miss on an expert one has
decided not to fetch.  The rest of that engine's "astronomical" figure is not even the skip: it is routing
concentration (holding 63.7 % of the pairs serves 98 % of the lookups, because the routing distribution is
extremely peaked).  *The tokens/s* is inflated by **work not done**: the model computing less, not the engine
computing faster.  So a hit rate from such an engine is not a residency metric at all, and its throughput is not
comparable to an exact engine's — which is why both strictures in the rule above exist, and why the only fair
comparison is its switch **off** with both sides on the same accounting.

**Record.**  This entry.  Source analyses: `archive/work/moe-cache-coverage/FINDINGS-2026-10-17-coverage-vs-defrag.md`
(row 3, the numbers above — do not re-derive them) and `archive/work/no-xnack-and-avalon/README.md` (`~/Avalon`, commits to
`c24c03d84`); the no-XNACK constraint that makes such engines reach for it is `INVARIANTS.md`
(device-visible host memory must be resident).

## 84. A re-base owes a re-derivation of the value behind a renamed field, and a "fallback" dispatcher copy is only safe if it is upstream's text verbatim (r236, re-base R11)

**Claim.**  Two upstream renames in the `mmq` launch path changed what a value *means* while leaving the
arithmetic around it identical, and the re-base carried each value across with its old meaning.  Neither is a
grey area: one is a GPU page fault, the other is silently wrong arithmetic, and both were invisible for three
rungs because the third defect — a dispatch gate keyed on a field whose meaning had changed — made the kernel
that had the off-by-one unreachable.

| field | was | became | carrying the old value did |
|---|---|---|---|
| `mmq_args.ncols_max` | a column **count**, which the launcher divided by `J` | `ntj`, the **J-tile count**, used directly as `grid.x` | `ggml_cuda_mul_mat_q_pair` launched `grid.x = ncols` instead of `ncols/J` (512 vs 4) and enumerated tiles past `src1_q8_1`/`dst` → `mul_mat_q` page fault, `Aborted`, at `-c 8192`; clean at `-c 2048`, because the grid scales with the context |
| `mul_mat_q_process_tile`'s `tile_y_max_j` | inclusive max index | `tile_y_j_sup`, exclusive count | the routed-compact kernel's `col_diff - jt*J - 1` dropped the **last column of every tile** (`betwee 140000000000`), no fault, no warning |
| `args.nchannels_y` on the ids path | the expert count (z enumerated experts) | **1** (the expert lives in `tile_spec`, `n_experts` in `nchannels_x`) | the delivery's compact-MoE gate (`nchannels_y >= 8`) was **false for every routed launch** — `compact=0` on all 1551 routed launches of the 30B-A3B — so a validated +4-8 % dispatch ran nowhere while its own kernel was broken behind it |

**Rule.**  *(1) Re-derive, never carry.*  A renamed field is a new contract: re-read the launcher that consumes
it and the kernel that indexes it, and derive the value the way the *single-node reference path in the same
tree* derives it — that reference is already correct by construction, because upstream shipped it.  *(2) A
reachability bug is not cosmetic.*  A dispatch whose predicate reads a field whose meaning changed turns a
validated mechanism off silently; it also hides every defect in the code it no longer reaches, which is why the
off-by-one above survived three rungs of gates.  So a re-based dispatch gate is proved by a census that the arm
**fires** (a launch/decision count), not by "the build is green and the text matches".  *(3) A fallback copy of
upstream's dispatcher must be upstream's text verbatim.*  The interim two-copy merge
(`ggml_cuda_try_fuse_legacy()`) was ~490 lines larger than upstream's `ggml_cuda_try_fuse` because it had been
resolved merged with **stale duplicates of delivery arms**; the inline SSM conv-input fold then ran on
qwen35moe decode where the delivery's canonical arm declines, and it is not bit-identical to the unfused chain
(`b97e5d155ea3` vs `90decf558d96`) in a **state-carrying** path.  Auditing a merged copy against upstream is
the work; replacing it with upstream's body and folding the genuinely-missing arms into the delivery's
dispatcher is the fix (this closed `TODO` #290).

**Numbers.**  gfx1201, ROCm 10.1, VMM build.  The fault: `Qwen3.5-4B-Q8_0 -c 8192 -n 16 --temp 0` → exit 134,
`mul_mat_q<Q8_0,128,…>` grid `[16384, 576, 1]`; `GGML_CUDA_DISABLE_FUSION=1` and `GGML_PAIR_OFF=1` clean;
`GGML_CUDA_DISABLE_GRAPHS`, `GGML_CUDA_ASYNC_INPUT=0`, `NORM_Q8_1`, `NORM_ROWS`, `FUSED_ADDMUL`,
`FUSE_SWIGLU_MMQ` all still fault; the launch dump showed the pair launches at `ntj=512` against `ntj=4`
everywhere else.  After the fix: dense 4B `1472ebdadd46`, Qwen3-Coder-30B-A3B `013d09f165a5` and 3-GPU
`-sm tensor` Qwen3.6-35B-A3B Q8_0 `90decf558d96`, each identical across default / pair-off / routed-off /
`GGML_CUDA_DISABLE_FUSION=1`; `test-backend-ops -o MUL_MAT_ID` 931/931; `gate-norm-rows-alias.sh` PASS (180
fused, 0 declined, fused == chain `f476efaac086`).  The compact dispatch, once reachable and correct, is
bit-identical to the plain path and **+1.9 %** prefill (3489 vs 3423 t/s, 5256-token prompt, 2×2 reps).  Fusion
as a whole is worth +26 % decode on the 4B (87.4 vs 69.0) and +38 % on the 35B-A3B tensor arm (80.5 vs 58.4).

**Record.**  This entry; `INVARIANTS.md` (the renamed-field, ids-convention and single-dispatcher entries);
the rung log in `../archive/work/upstream-rebase-261108/RUNGS.md` (R11) and, at release, `WORKLOG.md`.


## 85. A re-derived call into a new API owes the *node type* that API is valid for, and a positional call into an extended parameter list is a silent mis-assignment (r236, re-base R16)

**Claim.**  A re-base produces two defect classes that the compiler cannot see, both of which keep the build
green and both of which a text-only gate passes *vacuously* because the arm that would reach them is not in the
ladder.

| defect | what the re-base did | what it looked like |
|---|---|---|
| `ggml_rope_get_truncate(dst)` in `ggml/src/ggml-cuda/indexer-score.cu` (R12, `b1b0fa807`) | the delivery's fused `GGML_OP_INDEXER_SCORE` kernel reuses the *rope* parameter block, so the re-derivation took upstream's new accessor after `#30206` gave `ggml_rope_yarn_corr_dims()` a `truncate` argument | the accessor asserts `a->op == GGML_OP_ROPE \|\| ROPE_BACK`; the fused node is neither.  **Every** sparse QSA decode run (`LLAMA_QSA_DENSE_DECODE_UNTIL=0`, and with it every attendance-pool arm) processed its whole prompt, generated, and then `GGML_ASSERT(... ) failed` at the next graph build — `ggml.c:4648`, core dumped.  It sat through R12–R15 because the coherence arms and both qwen4exp gates run the dense arm |
| `llama_kv_cache`'s ctor tail in `src/llama-memory-hybrid.cpp` (R16) | upstream inserted `is_indexer` **before** `v_enabled`; the delivery's call site was positional with the comment-labels of the *old* tail (`name_tag, v_enabled, kv_pool_capable`) | `is_indexer = true`, `v_enabled = kv_pool` (= false), `kv_pool_capable` = default.  The attention cache allocated **no V tensor**, and `llama_kv_cache::cpy_v` null-dereferenced at `+0x20` on the first graph build: **every hybrid (GDN) model segfaulted at load**, the dense 4B coherence arm included — four adjacent bare `bool`s, so nothing warns |

**Rule.**  *(1) An accessor carries its node type.*  When a delivery kernel stands in for a ggml node and reuses
that node's parameter block, every helper it borrows is valid only for the op it was copied from — re-read what
the helper *asserts on* (or indexes) and pass the value the fused node actually carries, derived from the
reference: the graph's own node for that step (`ggml_rope_multi` here) and, where a pre-re-base signature had no
such concept, from the pre-re-base helper's arithmetic (the 5-argument `ggml_rope_yarn_corr_dims` floor/ceil'd
unconditionally, i.e. `truncate = true`; the graph's rope node leaves `no_trunc` 0 and nothing calls
`ggml_rope_set_truncate` on the indexer-key node — both readings agree, which is the check to make).  *(2) A
positional call is a contract on parameter ORDER.*  Any ctor or function whose tail is bare `bool`s/ints must be
called with named arguments (or a designated init) after a re-base, and the audit must cover every call site of
that symbol, not only the ones the compiler flags: `hybrid-idx` already named `is_indexer`, `model.cpp` stops at
`share` and takes the defaults, and `dsa`/`dsa-iswa`/`msa`/`dsv4` are upstream's.  *(3) An arm that nothing runs
is not coverage.*  Both defects above are "the ladder never reached the code": the fix is a gate arm that
**reaches** it (the sparse decode arm; a hybrid model in the coherence set), not a note.  A re-base rung owes one
such arm per re-derived fused kernel.

**Numbers.**  gfx1201, ROCm 10.1, VMM build.  Indexer-score: 27B-class Flash-Next GSQ-IQ3_XXS (12 layers, 2.6
GiB of indexer KV), 25 763-token prompt, `-ncmoe 48`, q8_0, `LLAMA_QSA_DENSE_DECODE_UNTIL=0`; pre-fix the arm
completed its prompt at 383.2 t/s and 63 generated tokens (51.3 t/s, acceptance line present), then aborted;
post-fix `gate-kv-residency.sh` is PASS, `pref == pres == pfloor` `f260d1824ab3`, `bad 0`, 252 resolves, claims
137.7 → 217.1 per resolve (hits 91.02 → 89.63 %), and the multi-device `-sm layer` pool section
`pmref == pmres == pmfloor` `f260d1824ab3` with 2 counter blocks.  Ctor shift: `Qwen3.5-4B-Q8_0` 1 GPU,
`-ngl 99 -c 8192`, pre-fix `SIGSEGV` in `llama_kv_cache::cpy_v` (`llama-context` → `sched_reserve` →
`build_attn`, via the *fit probe* context), post-fix `1de99b7e6ee6`, and all four coherence arms match the R13
family (`1de99b7e6ee6` / `4b4d56191368` / `86b7f9b5aa80` / `7a8734a9f1a6`).

**Record.**  This entry; `INVARIANTS.md` (the ctor-order entry); `archive/work/upstream-rebase-261108/RUNGS.md` R16;
`TODO.md` #297 (the sparse arm's missing gate); `WORKLOG.md` at R17.

## 86. An optimization may not change which kernel VARIANT an op takes: "does this op have a mask" is one predicate, asked by every launcher (r268, contributor PR #303)

**Claim.**  The delivery's derived kq mask is an optimization that must be indistinguishable from the packed mask
at the logits, and that contract is only structural if *kernel selection* sees both forms.  `has_mask()` was
written for exactly that, in `fattn.cu`, as a `static` — so the two `.cuh` launchers kept hand-copies of an older
form of it (`mask != nullptr || src[5] != nullptr`) and asked upstream's `kv_rows` slot alone.  Since #29510 took
`src[5]` for `kv_rows` and moved the derived form to `src[6..8]`, a derived op read `nullptr` at both copies and
took the `ncols2 = 1` tile variants where the same op with a packed mask took `ncols2 = 4`/`8`: a kernel choice
that depended on which mask form the graph happened to use.

**Rule.**  *(1) One predicate per question.*  "Does this op have a mask" is asked by the kernel chooser
(`ggml_cuda_get_best_fattn_kernel`), the MMA `ncols2` dispatch, the RDNA band predicate and the tile `ncols2`
dispatch — four sites, one answer (`ggml_cuda_flash_attn_ext_has_mask()`, now in `fattn-common.cuh` ahead of the
`fattn-rdna.cuh` include).  A launcher-side copy of the test is the defect, not the fix, even when the copy is
correct today: the copies were correct for two of the three forms and drifted on the third.  *(2) Check the arm
before believing the effect.*  The report's own configuration (dense 27B, head 256, gfx1201) cannot execute either
changed line — a derived op with `n_kv % 256 == 0` and `n_q > 8` takes the WMMA route to `MMA_F16`, which was
already derived-aware — so a "within noise" measurement there says nothing about the change.  The live layouts are
the ones whose chooser picks the **tile** kernel: RDNA3_5/RDNA3_0 heads above their `GGML_CUDA_FA_WMMA_MAX_HEAD`
cap, RDNA2, and the `GGML_CUDA_FA_WMMA_256=0` escape hatch (which is how the arms below force it on gfx1201).
*(3) An inert site is recorded as inert.*  The band predicate can never see a derived op (`kq_mask_derivable()`
requires `n_tokens > 8` and one KV stream, so `Q->ne[1] > 8`; the band ends with `Q->ne[1] <= 8`) — it asks the
predicate anyway so the four sites cannot drift, and the record says so instead of claiming a fixed divergence.
*(4) Fix the oracle in the same change.*  `test-backend-ops -o FLASH_ATTN_EXT` had exactly one derived case that
reached the tile launcher and its `n_kv` (4090) is not `FATTN_KQ_STRIDE`-aligned, so `use_gqa_opt` stayed false
even with the fix: **6978/6978 either way**, i.e. the suite could not see the dispatch at all.  The aligned head-512
derived case added here, plus a second suite run with `GGML_CUDA_FA_WMMA_MAX_HEAD=128`, is the arm that reaches it.

**Numbers.**  gfx1201, 1x R9700, ROCm 10.1.0, `ROCBLAS_USE_HIPBLASLT=0`, fresh process per arm, tile launcher forced
with `GGML_CUDA_FA_WMMA_MAX_HEAD`.  **Numerics unchanged:** all-logits dumps (1.01 GB, `--save-all-logits`) are
byte-identical across derived / packed / pre-r268 on head 256-gqa 4 (`ncols2` 4 vs 1, md5
`ae3b6835dd0d8077bb14eb7cbeaae931`) and head 128-gqa 8 (`ncols2` 8 vs 1, md5 `dc4ef6213c8fb6a5f7bf709be7db4b56`);
`gate-prefill-logits.sh --ab "LLAMA_KQ_MASK_DERIVED=0"` with the launcher forced **0.000000 / 100.000 %** (base PPL
5.9326), and the canonical gates are unchanged (27B Q8_0 f16 and `--kv q8_0` both 0.000000 / 100.000 %; coherence
`d45e2221805a` / `1c5d32ac537d` / `a1b7eb2ee7a6`).  **Speed:** pp512 `-r 3`, interleaved: 4B 7853 → 7899-7928 t/s
(+0.6-1.0 %), 30B-A3B 3824 → 3873 t/s (+1.3 %), i.e. ~1 % inside the run-to-run spread — recorded as a consistency
fix that is slightly faster, not a win.  **The abort it closes:** the DKQ 320 and DKQ 576 tile instances have no
non-GQA arm (`GGML_ABORT`), so a derived op that reached them died; not observed (it needs a non-MLA head-320/576
model on a tile-selected layout — MLA builders pass `allow_derived = false`), so this is a closed class, not a
repro.  `test-backend-ops -o FLASH_ATTN_EXT`: **6979/6979** on both the default and the forced-tile arm.

**Record.**  This entry; `benchmarks/2026-11-12-fa-derived-tile-gqa.md`; `WORKLOG.md`
261112.004; contributor PR #303 (`overdoingism`).

## 87. A split expert upload's MMQ guard is per device: one contiguous source tail leaves the last device's slot uninitialised (r269, Qwen3.8-Flash-Next UD-Q4_K_XL)

**Claim.**  `copy_experts` guards the quantized `MUL_MAT_ID` MMQ's tail over-read with `min(expert_size, 512)` bytes
of the next expert.  Under `-sm tensor` the Meta splitter distributes that **source** range across the devices; the
guard a device needs is the first bytes of *its own* next-expert slot.  When a device's slice starts beyond the
512-byte source tail, the rest of that device's guard is uninitialised (normally NaN), and the over-read poisons the
tile — the repeated-`/` corruption.

**Rule.**  In the Meta setter's **partial-tail** path, after copying the bytes the source actually provides, zero the
remainder of the first 512 bytes of every device's next-expert **device slot** (contiguous across device rows; an
axis-0 slice narrower than 512 B is filled across rows).  Do not zero a head partial row — its prefix belongs to a
previous chunk — and apply the same fill to the segmented async and synchronous setters.  The guard bytes are not
real data, so zero is a legal value; the real expert bytes must not move.

**Numbers.**  Q8_0 `ffn_down_exps`: 640-element row = **680 B**; 3-device shares 128/256/256 elements =
**136/272/272 B**; the 512-byte tail writes 136 + 272 + **104**, leaving **168 B** of the last device's slice
uninitialised.  Pre-fix the reporter's config returns 512 `/` (and a simple prompt `3333...`); post-fix the same
config returns 2208 chars `53882027cf15`, max `/` run 1, three builds.  Cache off pre-fix 96 `/`, post-fix 388 chars;
`-sm layer` and cache-off `GGML_META_SPLIT_COPY=0` are coherent controls.  Q4_K_M (Q5_1 down, 400 B rows) is
byte-identical pre/post (**436 chars `21f493f3ab52`**); `gate-qwen4exp-quant-coherence.sh` on Q4_K_XL + Q4_K_M
(3 GPU, `-ncmoe 44`, `-c 32768`, 96 tokens) passes with gather ON == OFF (`b1af8904a110` / `7160cb056885`) and no
faults; prefill-logit KLD **0.000000 / 100.000 %**.

**Record.**  `WORKLOG.md` 261112.005; `benchmarks/2026-11-12-meta-split-tail-guard.md`;
`archive/docs/patch-notes-history.md` (r382 blocks 09/10).

## 87b. A residency tier's fill ORDER and its fill SET are different things, and only the set is part of the answer (r270, `TODO` #318)

**Claim.**  Both expert tiers start with a bulk fill at sizing, and the fill was being read as a cost to remove: the
item proposed making it lazy, since r266 serves the prefill band out of residency.  Measured on both tiers it is not
a cost, it is the *prefetch* — and the thing that actually was wrong with it is its **issue order**, which is
performance-only because the slot an expert lands in is arbitrary.

**Rule.**  *(1) The SET is policy, the ORDER is the file's business.*  `pool_fill_empty_locked` hands out the first
free slot and `apply_heat_seed_locked` fills `0..k`, so nothing may depend on which slot an expert holds; a fill may
therefore be re-ordered to walk the GGUF forwards (ascending expert id == ascending file offset, one table's experts
being contiguous) with no change to any expert byte.  The *set* may not move, and an ordering change must be proven
by the same text hash on both arms plus a census that the fill count is unchanged — `MOE_HOST_POOL_FILL_ORDER` is
the kill switch on both call sites.  *(2) A covering tier may not be made incomplete.*  The device remap resolves a
cold expert to `slots + pool slot` and refuses a map with a hole, so a lazy seed, a lazier prewarm or anything else
that leaves a mirror pool partly filled silently stands the sync-free decode path down (measured -18.6 % decode for
byte-identical text).  A mechanism that defers a fill must therefore test the covering case separately from the
subset one.  *(3) A deferred seed is not free even where it is cheap.*  Storage reads do not fall when the seed is
deferred (45-46 GiB in every arm at the delivered budgets): the bytes are the workload's, and what changes is
whether they are read up front at 6.25 GB/s or inline at ~1 GB/s.

**Numbers.**  Bounded pool (`soar`, Flash-Next GSQ-IQ3_XXS `-ncmoe 47`, `-lme 32` = 419/512 slots, cold page cache):
prewarm **12 546 -> 7 774 ms** for the same 42.7 GiB and set (3.67 -> 6.25 GB/s), TTFT **19.1-20.4 -> 15.5-16.1 s**,
whole run 30.7 -> 26.6-27.5 s, decode 40.80-40.93 -> 40.91-40.94 t/s, text `6e6d241acc25` in both orders.
Deferred seed on the same config: prompt eval **0.88 -> 7.24 s**, decode flat.  Mirror pool (`lazy`; `auto` is
inert there -- 13.30 s TTFT / 49.44 t/s against 13.58 / 49.17): remap 70 779 ops -> 0 and decode **49.17 -> 40.01 t/s**.  APU (`halo`, 122B-A10B Q5_K_XL, `-lme 70` of 79 GiB): TTFT 47.77 -> 28.99 s,
decode **11.73 -> 4.83 t/s**, reads 166 -> 236 GiB; the r269 binary against `MOE_EXPERT_SEED=eager` on this build is
byte-identical (`960bdbc9e2dc`) with an identical arena hit rate.

**Record.**  `WORKLOG.md` 261112.006; `benchmarks/2026-11-12-expert-seed-policy.md`;
`archive/work/expert-seed-policy/`; `archive/docs/patch-notes-history.md` (r382 block 16).

## 88. A speculator set must not choose the prefill split: the chunked-GDN threshold is the snapshot set, never the draft width (r282, issue #309)

**Claim.** `plain`, `draft-mtp` and `draft-mtp-adaptive,ngram-mod` must emit the model's OWN greedy text.  They
did not: adding `ngram-mod` to `--spec-type` moved the chunked-GDN prefill tail from 16 to 65 tokens and
changed the text, with no draft even being used, and independent of the model FILE (Bartowski and Unsloth
Q8_0 of qwen35 27B both do it).

**Rule.** A numeric kernel-selection input may depend on the MODEL (`n_rs_seq`, hence `K`, hence the tail), and
on nothing the user turned on for throughput.  The chunked-GDN threshold is
`GDN_CHUNKED_MIN_TOKENS = K > 16 ? K : 16`, i.e. the snapshot set; the rollback bound `n_rs_batch` is a GUARD
(`llama_memory_recurrent::seq_rm`) and a reserve width (`verify_batch_width()`), never a selection input.  A
change that wants to push a verify batch onto the sequential kernel for numerical identity must say that it
costs the prefill split, and the tools' own bound is `n_rs_seq` anyway (a draft deeper than that already takes
a full state checkpoint).

**Why the threshold alone is sufficient.**  Upstream bounds the rollback per cell:
`cell.rs_max = n_seq_tokens <= n_rs_seq + 1 ? n_seq_tokens - 1 : 0`.  A batch with more than `K` per-seq tokens
cannot be rolled back at all, so the chunked path is safe for it; a batch that can be is `<= K <= D` and is
therefore sequential, which writes every slot it may read.  The fixed-`D` tail (r91) is what makes the second
half true for a batch above `D` — which is why the 2026-09-12 floor was needed when it was written (no tail
then) and redundant after r91.

**Numbers** (`benchmarks/2026-11-14-spec-gdn-split.md`, qwen35 27B Q8_0, `-sm tensor` 3 devices, seed 42,
`--temp 0`, `prompts/prose-rdna-boosts.txt -n 600`).

| arm | `n_rs_batch` | prefill tail, pre-fix | pre-fix text | prefill tail, post-fix | post-fix text |
|---|---:|---:|---|---:|---|
| `none` | 0 | 16 | `fffe3d3d88fe` | 16 | `fffe3d3d88fe` |
| `draft-mtp n4` | 5 | 16 | `fffe3d3d88fe` | 16 | `fffe3d3d88fe` |
| `draft-mtp-adaptive,ngram-mod`, `n_max 15` | 16 | 16 | `fffe3d3d88fe` | 16 | `fffe3d3d88fe` |
| `draft-mtp-adaptive,ngram-mod`, default 64 | 65 | **65** | **`5c381ee010d7`** | 16 | `fffe3d3d88fe` |

The same split shows on the reporter's file: Bartowski Q8_0 (F32 `ssm_alpha/beta`, so it is the only
arrangement that also exercises the F32 GEMM) reads `fa09a6c3519d` in all four arms after the fix.
`GGML_CUDA_GDN_CHUNKED=0` collapsed the pre-fix difference, which is what identified the mechanism.  The
wide-draft win is untouched: verbatim-copy decode 528.2 t/s against 36.5 plain (the 15-token clamp cost it
480 -> 252 t/s, which is why the clamp was the wrong fix).  Ordinary prose: 96.3 vs 96.1, i.e. flat.

**Record.** `benchmarks/2026-11-14-spec-gdn-split.md`; gate `scripts/gate-spec-gdn-split.sh` (FAIL on the
pre-fix build: tail `65` and divergent text; PASS after); `WORKLOG.md` 261114.003; `archive/docs/patch-notes-history.md`
(r382 block 10).

## 94. An expert table resolved from a recycled scheduler buffer owes its ROLE, and a take-over's promise owes a repair (r298, blocks 09/10/15)

**Claim.**  The expert cache maps a routed op's weight to a table two ways: the *hooks* (`moe_cache_take_over`,
`moe_cache_update_host`, `moe_cache_remap_dev`) use the **host master** tensor, and the *consumer*
(`ggml_cuda_mul_mat_id` -> `moe_cache_get_table`) uses the scheduler's **copy** tensor address.  The alias that
connects them is written per copy-address and validated by device + layer — and a layer's `gate`/`up`/`down` tables
share both.

**Rule.**  Validate the semantic role (`sem_role`: `ffn_up_exps.weight`, ...) on every alias lookup, compare it in
place (no allocation on the decode path), and fall back to the `(layer, sem_role, device)` key.  And when a hook has
told the scheduler it may skip filling `input_cpy`, the consumer must be able to REPAIR that buffer if the table turns
out not to be servable at launch (the slab can take the arena between the hook and the launch), not read it.

**Numbers.**  Pre-fix, Flash-Next GSQ-RCO IQ3_XXS + `mtp-...-shared-Q8_0`, 2 devices `-sm layer`, `-ncmoe 48`,
`-c 32768`, prior absent, 64 tokens: `MOE_EXPERT_PREFILL_IN_PLACE=1` -> `837 chars f40ae789f219` against
`=0` -> `835 chars 7a3474cbe5f1`.  Per dispatch the two arms are the same kernel family with the same hashes for 276
ops; op 277 (`blk.43.ffn_up_exps`, T=42) returns `nan` in place because the alias named
`blk.43.ffn_down_exps` (`identity=1`, device 1, layer 43) while the op's own table was `identity=0`.  Post-fix both
arms read `835 chars 7a3474cbe5f1`, and the guard's first refusal names exactly that pair (1 refusal in the run).
The KLD instrument the arm was owed reads **0.000000 / 100.000 %** — before and after — so the in-place read itself
is a base-pointer swap.  Throughput: 35B-A3B Q8_0 `-ncmoe 48`, 2 devices, `tg128`, interleaved, `=0` 62.61 / 64.26
against the default 64.05 / 64.92 t/s.

**Record.**  [`benchmarks/2026-11-16-in-place-read-alias-role.md`](benchmarks/2026-11-16-in-place-read-alias-role.md),
`WORKLOG.md` 261116.005, `INVARIANTS.md` r298.  Environment: `MOE_EXPERT_ALIAS_ROLE_CHECK` (default 1, A/B),
`MOE_EXPERT_TAKEOVER_FAULT` (diagnostic, default off), and the census line `take-over promises broken=<n>
repaired=<n>`.

## 95. A mid-run tier fault leaves a MIXTURE, and a mixture is gated on the LOGITS — the text is a near-tie coin flip (r299, block 12, `TODO` #282)

**Claim.**  When the pinned host tier latches off mid-run (issue #278's Windows shape, emulated by
`MOE_HOST_POOL_PIN_FAULT=late`), the pools built before the refusal keep serving and the ops that can no longer be
filled are stood down to the scheduler — a *mixture* of cache-served and fallback-served ops.  The two ends of that
spectrum are bit-identical (the fallback computes the same logits as the cache: `fail`/`late`, `get_ok=0`, generate
`ref`'s text byte for byte on every build measured).  The mixture is not: it selects a different set of ops through
each path and therefore a different fp32 association order.

**Rule.**  **A mixture arm is gated on the logit instrument, never on the generated text.**  Text equality is
evidence *for* purity and never *against* divergence (§11, and this is its mixture-shaped case): the difference is
~1e-5, two orders inside tolerance, and whether it lands on a near tie is a property of the *layout*, not of the
code (below).  A WHOLESALE fault arm keeps the byte-identical text assertion — that is the check that the fallback
serves the right bytes, and it must keep failing loudly.  A gate for a mixture must additionally prove the mixture
is REAL (pools built before the latch, pre-latch fills, rolled-back fills, `get_ok`/`decline_all` both non-zero),
because a degenerate latch passes for the wrong reason: r254/r292 moved sizing to registration and the arm's
`g_sized`-only latch then fired with 1 of 141 pools built and 2 served ops out of 5 069.

**Numbers.**  Flash-Next GSQ-RCO IQ3_XXS shard 1, 1 x R9700, `-ncmoe 47`, `MOE_HOST_LIMIT_FRAC=40`,
`--load-mode mmap`, `-c 4096 -ub/-b 1024`, greedy `--seed 42 -n 32`.  Field-shape latch (141 pools, 30 791 MiB,
6 342 pre-latch fills, 151 rolled-back fills, `get_ok 660 / decline_all 1 082`): on r269 the mixture reads
**mean KLD 0.000001 / max 0.000051 / same-top-p 100.000 %** (`llama-perplexity -f wiki.test.raw -c 512 --chunks 2`)
and the text flips one token (158 `c634f36735fa` against `ref` 182 `a99ccbd97ecb`); on r298 + the latch fix both
read 182 `a99ccbd97ecb` and KLD 0.000000 / 100.000 % (text identical 5/5 runs).  The flip is layout-shaped, not
code-shaped: at r269 `MOE_HOST_POOL_SINK=0` gives a third text (175 `d3d1fe6b3db3`),
`MOE_EXPERT_PREFILL_IN_PLACE=0` changes nothing, and `MOE_HOST_POOL_FILL_ORDER=rank` reproduces `ref` exactly —
which is why r270's prewarm-ordering change (`TODO` #318) "fixed" it with no numerics change at all.

**Record.**  [`benchmarks/2026-11-16-pinlate-mixture-logits.md`](benchmarks/2026-11-16-pinlate-mixture-logits.md),
`WORKLOG.md` 261116.006, `INVARIANTS.md` r299, `scripts/gate-host-pool.sh` (its `pinlate` arm + the KLD checks),
`ENVIRONMENT.md` (`MOE_HOST_POOL_PIN_FAULT`).

## 96. A band arm's selection attribute is the number of KV iterations, and keying it costs one crossing per run (r314, block 05, contributor PR #329; corrected r315)

> **Correction (r315).**  This entry's *code* is right and its *justification* is wrong.  `K->ne[1]` at the FA
> op is **not** the layer's KV cache size — it is the **padded used length**
> (`min(cells.size(), max(256, GGML_PAD(used, 256)))`, measured: 256 at d0, 5376 → 5632 while generating,
> 8192 only during a prompt ubatch or in the graph-**reservation** pass, whose context sets
> `n_kv = kv->get_size()`).  So the gate quoted below *is* keyed on a value that moves with the context, and a
> verify batch straddling a 256-cell padding boundary selects the other kernel family for that one step:
> `test-logits-width-probe` at a straddle reads **maxdiff 0.327** where every constant-family arm reads 0
> (§97).  What r314 got right is the attribute's *meaning* — it is the number of KV iterations the kernel
> executes, which is what a per-launch cost is amortized over — and r314's measured numbers stand (its d0 row
> reads 0.0 %, which only a used-length key produces; a cache-size key would have banded those global layers
> at d0 and read -0.9 %).  A cache-size key is not a usable alternative either: it would band a shallow
> context on a large `-c` and reintroduce the shallow losses (§97).

**Claim.**  The PR extended the RDNA4 decode/verify band to 128-dim heads whose GQA ratio is not a multiple of
8 and shipped it unconditional with a kill switch, documenting a "loss below 4-8K cells, -5 % at depth 0".  The
kernel work is right (the submission's op-level numbers reproduce: ratio 7 kv 4096 nb 1 69.9 -> 50.4 us against
its 68.1 -> 49.6; ratio 5 kv 45056 nb 8 1794 -> 378 against 1789.5 -> 356.9), and so is its KLD claim: band vs
tile on the class measured `--family-switch` **0.001013 / 99.412 %** against a same-kernel `-ub` control of
0.002222 / 98.676 %, i.e. the band's own rounding is *smaller* than a plain ubatch change.

**Rule.**  Two things, and the second is the general one.

1. *The cost is per LAYER, not per depth.*  The band adds a fixed per-launch cost and its `P = nsm`
   round-robin split leaves most blocks idle on a short cache, so the crossover is `cells x passes_saved ~ 16-25k`
   (measured on gfx1201 with q8_0 at the decode width: ratio 5 crosses at 4096 cells, ratio 7 at 4096, ratio 10
   at 8192, ratio 12 at 32768; verify widths tilt the other way, winning from 1024-2048).  A sliding-window or
   hybrid model holds `n_swa + n_ubatch` cells for its windowed layers for the whole run, so it pays that cost
   at EVERY depth: ricursive 65B (64 of 80 layers windowed at 1024) lost **5.8 / 5.1 / 4.9 / 4.5 %** of tg64 at
   d0 / 4K / 16K / 32K.  A depth framing hides this -- the diagnostic question is "how many cells can this
   LAYER read", not "how deep is the context".
2. *The gate reads the number of KV iterations -- which is the padded used length, NOT the cache size.*  At the
   op, `K` is a permuted view whose extent is `min(cells.size(), max(256, GGML_PAD(used, 256)))`
   (`llama_kv_cache::get_n_kv`), so `K->ne[1]` is the **padded used length** and it *grows with the context*:
   measured 256 at d0, 5376 -> 5632 while generating, 1536 for a windowed layer, and 8192/16384 only in a
   prompt ubatch under the prefill pad or in the graph-RESERVATION pass (whose context sets
   `n_kv = kv->get_size()`) -- which is where r314's "cache size" reading came from (`INVARIANTS.md` r315
   corrects it).  It is the right attribute for a *work* test, because `iter_k = ceil(ne11/nbatch_fa)` is what
   the per-launch cost is amortized over, but it is **not** run-constant: a verify batch can straddle a 256-cell
   padding boundary and take the other kernel family for that one step, exactly the invariant-1 hazard r314
   attributed to the alternative.  Measure it (§97), record it, and pin the family (`GGML_HIP_FA_BAND_WMMA_H128`
   / `_H256` = `0`/`1`) where a run must be family-stable.  Never key on `Q->ne[1]`, and note the cache-size key
   is not a way out: it would band a shallow context on a large `-c` and give back these numbers.

**Numbers.**  With `K->ne[1] * (passes_tile - passes_band) >= 20000` (the measured crossover, one constant,
`GGML_HIP_FA_BAND_H128_MIN_WORK`), ricursive 65B reads **0.0 / 0.0 / -0.9 / -0.5 %** at d0 / 4K / 16K / 32K
instead of -5.8 / -5.1 / -4.9 / -4.5 %, `-c 2048` reproduces the r313 text byte for byte (`c1e00039b55c`), and
the 128-dim GQA-8 path is unchanged (0.998-1.002 on every op case).  The residual at depth is the 16 *global*
layers, whose ratio-10 op win is only 0.77 and does not survive a weight-bandwidth-bound 65B; a non-SWA 128-dim
model at a real context keeps the band everywhere (op 0.48-0.65 for ratio 5/7 from 8192 cells).

**Record.**  `INVARIANTS.md` r314 (corrected by r315), `MANIFESTS.md` gate 05, `WORKLOG.md` 261118.009,
`benchmarks/2026-11-18-fa-band-h128.md`.  The 256-dim arm had the same short-cache profile (3.94x at 512 cells
for GQA 6) and was left alone in r314; r315 gave it the same gate (§97, `TODO` #345 closed, `WORKLOG.md`
261118.010).

## 97. A family gate on the KV extent is pure *between* crossings and impure AT one — measure the crossing, pin the family if it matters (r315, block 05, `TODO` #345)

**Claim.**  §96's gate came back for the 256-dim arm (`TODO` #345), and the same class of question had to be
answered for it: **is a work/selection gate on the band safe at all**, given that its attribute moves with the
context?  Measured answer: safe between crossings, not at one — and the crossing is unavoidable.

**Rule.**  Four parts.

1. *The gate must be a work test, never a width test.*  The 256-dim band loses at the decode width below ~8192
   cells (2.64x q8_0 / 1.96x f16 at 512, 1.26/1.48 at 4096) and wins at verify widths from 1024-2048 (0.76/0.71,
   0.39/0.47, 0.31/0.40 … 0.18/0.25 at 32768).  Decode and its own verify cannot be given different *kernels*
   (invariant 1), so the decode loss decides and the gate is width-blind:
   `K->ne[1] * max(passes_tile - passes_band, 1) >= 20000`.
2. *`max(..., 1)` is what handles a ratio that already folds whole.*  GQA 8's tile `ncols2` is 8, so the band
   saves no passes and a rule that requires a positive saving would disable the band for the class — but the
   class still measures 2.46x *worse* at the decode width and 0.45 *better* at a deep verify width.  The floor
   gates it by cells alone (20000) instead of choosing one of those two.
3. *Any monotone function of the used extent has a crossing, and a W-row verify can straddle it.*  Shifting the
   threshold or quantizing it only moves the crossing; `min()/max()` with the cache size degenerates to one of
   the two.  So: measure the crossing (P=9980 on the 27B: 0.327 maxdiff, against 0 for every constant-family
   arm), record it, and offer `GGML_HIP_FA_BAND_WMMA_H256=0/1` (and `GGML_HIP_FA_BAND_WMMA_H128=0/1`) as the
   way to pin the family when a run must be family-stable.  Do **not** describe such a gate as pure.
4. *An adaptive fixup period `P` is not the answer, and it is not keyable either.*  Idle band blocks are free (a
   block that owns no iteration writes the neutral partial and exits), so shrinking `P` to the iteration count
   serialises the KV reads for nothing: at 512 cells P = 8 measures 52.6 us against 31.1 for P = 16, where
   `min(nsm, ceil(cells/nbatch_fa))` picks 8.  `P` = 16 is the optimum in 30 of 36 rows.

**Numbers.**  27B tg64 **+4.4 / +1.8 / +1.8 / 0.0 / 0.0 %** at d0/4K/8K/16K/32K, 35B-A3B **+7.4 / +3.1 %** at
d0/d8192, Flash-Next **+3.1 / +2.3 %**, 35B-A3B `draft-mtp n3` **+2.0 %**, 27B `draft-mtp n3` at a 5.2K prompt
**-1.1 %**, and the band kept where it pays (27B `draft-mtp n7` at a 20.5K prompt: band 79.0 vs tile 74.2 t/s,
**+6.4 %**, while the same config's plain decode is -1.5 %).  Every changed arm is byte-identical to the previous
build's all-tile arm.  `test-backend-ops -o FLASH_ATTN_EXT` 7381/7381 in four arms; width purity PASS maxdiff 0
on f16/bf16/q8_0 in 1-, 2- and 3-device `tensor`/`layer` splits and with the gate's own band selection; prefill
KLD 0.000000 / 100.000 % canonical and 0.004967 / 98.804 % on the family-switch point against a 0.005424 /
98.804 % same-kernel control.

**Record.**  `INVARIANTS.md` r315, `MANIFESTS.md` gate 05, `ENVIRONMENT.md` §8, `WORKLOG.md` 261118.010,
`benchmarks/2026-11-18-fa-band-h256.md`.

## 98. A fixup period is a numeric-order constant: one value per SHAPE, chosen end to end, never keyed on the width (r316, block 05, `TODO` #346; amended r322, issue #333)

**Claim.**  The RDNA4 band splits each output tile's KV over a fixed number `P` of blocks (`b = tile*P + i`, the
uniform fixup combines the `P` partials in a fixed order), so `P` is **numeric order** — a change to it moves the
output text of every banded model, on every head class, for every native K/V type.  `TODO` #346 asked whether the
native-quantized types should stop using `P = nsm` (32 on gfx1201) and take the 2-byte family's `nsm/2`.  They
should: but the reason is not "16 is the optimum" — it is that the optimum depends on the *width*, so the
constant has to be picked on the arm that pays.

**Rule.**  Four parts.

1. *A fixup period may not depend on `n_q` or on the KV extent.*  It must not, because decode and its own verify
   have to share one summation order (invariant 1), and it need not, because the fixup layout is exact for any
   constant `P` (a longer KV only appends masked no-op iterations).  Head class, K/V type and device (`nsm`) are
   all allowed inputs; the width is not.  This is also what makes such a change cheap to gate: a constant `P`
   **cannot straddle**, so `test-logits-width-probe` is a construction check, not a search.
2. *Do not infer the constant from one width's table.*  Measured on one R9700 (`test-backend-ops perf`, band
   forced, medians of 3): the decode width's minimum is 16 and the verify widths' is 8, monotonically in `P`
   (256-dim GQA 6 q8_0: 92.9 / 99.5 / 104.0 and 150.1 / 179.7 / 269.5 µs for `P` 16 / 32 / 8 at kv 16384,
   `n_q` 1 and 8).  The same holds for f16 (144.9 / 172.5 / 201.2 for `P` 8 / 16 / 32 at `n_q` 8).
3. *Pick the value on the end-to-end arms, and quote the kernel's share honestly.*  Compute width's optimum (8)
   loses every end-to-end arm; 16 wins or ties everywhere.  On a greedy *speculative* arm the token-rate delta
   is not the kernel's win: the 27B `draft-mtp n7` 20.5K row moved 75.8 → 88.9 t/s (+17.1 %) while the mean
   accepted length moved 3.26 → 3.82, i.e. 30.3 → 26.6 steps for the same 128 tokens — **~4.5 %/step**.  A
   numeric-order change re-rolls greedy near-ties, so acceptance moves in either direction and that is a
   property of the run.
4. *Re-check every gate whose constant was calibrated with the old `P`.*  Both band gates' boundaries are
   unchanged in cell terms and still land on the measured crossover with the new value (band/tile 1.07 at the
   256-dim 8192-cell row and 0.85 at 16384; 1.06 / 0.88 for 128-dim ratio 10 at 4096 / 8192), and the new value
   only improves the margins — so no constant moved, and that had to be *shown*, not assumed.

**Numbers.**  P16 against the old quantized default 32: **+5-14 %** per op at every banded shape (kv
16384-102400, both widths); end to end on q8_0 K/V, plain decode and the 128-dim class are noise (43.63/42.41
vs 43.52/42.61 t/s; 26.07/25.42 vs 25.96/25.44), the 27B `draft-mtp n7` arms are **+5.8 %** (79.2 vs 74.9) and
**+17.1 %** (88.9 vs 75.8, ~4.5 %/step of kernel).  One loss, at a short cache the gates keep off (1024 cells,
`n_q` 1: 55.0 vs 42.6 µs).  `test-backend-ops` 7381/7381 × four arms; 37 width-probe arms PASS maxdiff 0;
prefill KLD 0.000000 / 100.000 % canonical, and 0.002733 / 99.243 % (27B) and 0.000823 / 98.981 % (Ripple-65B)
on a *banded* `-ub 4` family-switch point against same-kernel controls of 0.004182 / 98.822 % and 0.004133 /
97.772 %; f16 K/V text byte-identical to r315 on five models, and the one moved q8_0 arm reproduces the r315
build's `GGML_HIP_FA_BAND_WMMA_SPLIT=16` arm byte for byte.

**Amendment (r322, issue #333): "one constant" means one value per SHAPE -- the period also has to FILL the
machine.**  The r316 text above is right that `P` may not depend on the width or the KV extent, and wrong in one
respect: it read the measured 16 as a device constant, when 16 is only the optimum for the shape it was measured
on.  The launch is `gridDim = (tiles, P)`, where `tiles` is the number of output tiles **this device's slice**
gets and a tensor split cuts it (`K->ne[2]`, the K/V head count, is per device), so the block count is
`tiles x P`: 4 tiles x 16 = 64 blocks is the saturation point (2 blocks/SM for the band's 8-warp block on nsm 32),
and 2 tiles x 16 = 32 blocks is **one** block per SM while 1 tile x 16 idles half the SMs.  A `P` that ignores
`tiles` therefore underfills on every multi-device split with few K/V heads per device -- qwen4exp (2 K/V heads,
GQA 12) is 4 tiles on one GPU and 2 on two, and its 2-device decode lost 4-9 % (issue #333).  So the fifth part
of the rule:

5. *Scale `P` with the tile count the device gets, and target the machine, not a number.*  `P = max(nsm/2,
   ceil(nsm * blocks_per_sm / tiles))` with `blocks_per_sm = max(1, 16 / nwarps)`: the measured per-tile-count
   optima are 1 -> 64, 2 -> 32, 4 -> 16, 8 -> 8, 16 -> 4 on the 256-dim class (q8_0, n_q 1 and 4, kv
   16384-102400; the op is 5-26 % slower off that point) and 2 -> 64 on the 128-dim one, i.e. **~16 warps in
   flight per SM in every row**.  `tiles` is a function of the K/V head count, the GQA ratio and `Q->ne[3]` --
   never of `n_q` (`ntiles_x` is 1 for widths 1..8 in both the 32- and 64-column band rows), so decode and its
   own verify still reduce identically: the width probe is PASS maxdiff 0 on q8_0 and bf16, and `plain ==
   draft-mtp` on both a 3-device 27B split (per-device `P` 32/64/64) and the reporter's 2-device qwen4exp one.
   End to end: 2-device qwen4exp plain decode **+2.8 % / +5.4 %** at 65k / 105k (kernel 103.2 -> 82.1 µs/launch)
   and the 3-device 27B arm flat (plain +0.4 %, 31.5 ms/step both with a draft); prefill KLD 0.000000.

**Record.**  `INVARIANTS.md` r316 / r322, `MANIFESTS.md` gate 05 / 36, `ENVIRONMENT.md` §8, `WORKLOG.md`
261118.011 / 261119.006, `benchmarks/2026-11-18-band-fixup-period.md`,
`benchmarks/2026-11-19-band-split-blocks-per-sm.md`.

## 99. A decode/verify KV split is the summation order, so it must be a run constant, never a function of the padded KV extent (r319, block 05, issue #330)

**Claim.**  The tile FA launcher splits each output tile's KV over `parallel_blocks` blocks (`gridDim.y`): block b owns
the KV iterations `b, b+P, b+2P, …` and `flash_attn_combine_results` sums the P partials **in block order**.  `P` is
therefore the reduction's association, and it is not allowed to move between a decode step and the verify of the same
state (invariant 1).  At the FA op `K->ne[1]` is the KV cache's **padded used extent**
(`min(cache, max(256, GGML_PAD(used, 256)))`), and the decode batch is applied *before* it is computed, so a W-row
verify batch at position `p` makes the extent `pad(p+W)` while the plain decode of the same row makes it `pad(p+1)`.
The two agree except in the W-1 cell window at each 256-cell multiple, where the verify steps one padding block ahead
— and the old efficiency search keyed `P` on `ntiles_KV = ceil(K->ne[1] / nbatch_fa)`, so at that one step it could
pick a different split and move the last bits.

**Rule.**  Three parts.

1. *A decode/verify KV split is a run constant.*  In the `Q->ne[1] <= 8` band, take `P` from the device and the
   width-independent tile count (as the launcher already evaluates `ntiles_dst` "as if n_q == 1" for issue #25), never
   from `ntiles_KV`.  The shipping form is `min(P_const, ntiles_KV)` with `P_const` the search's one-full-wave value
   (`nsm * max_blocks_per_sm`), which is exactly the split the old search returned whenever it did not trip the
   off-by-one, so the fix is free.
2. *The `min(ntiles_KV, …)` clamp is safe only because a short cache is one iteration per block.*  With `P >=`
   the row's own tile count the combine's order is ascending KV; the trailing blocks above it are neutral
   (`M = -inf` -> `expf(-inf - kqmax) = 0`) and are added as exactly 0, so a verify whose extent is one padding
   block ahead of the decode's produces the same bits.  The `ntiles_KV = P_const` crossing is exact for the same
   reason (the round-robin split is one iteration per block there).
3. *A width probe must straddle a padding boundary, or it cannot see this class.*  A flat prefix on a 256-cell
   multiple (256 / 4096 / 10240) puts every width in the same padding block, which is why
   `test-logits-width-probe` read PASS through r318 while a 3-device speculator diverged.  The probe now runs a
   second arm at `256*(P/256 + 1) - NW/2`, the prefix where W=1 lands below the multiple and W=8 above it.

**Numbers.**  Pre-fix (r318) the two manifests on 3 GPU `-sm tensor`, 27B Q8_0, `-n 512`, seed 42, temp 0: q8_0 prose
plain `120c74935967` against `draft-mtp n3` `c1f9d0b3f5b6`; bf16 reasoning plain `7dca501eeb0e` against
`759c1a4515c6`.  A sampler-level diff shows the first divergence at generated position 5630 (the verify's padded
extent 5888 against the plain's 5632; bit-identical top-2 logits over the preceding 373 positions), and the probe's
boundary arm reads **maxdiff 0.232868** (q8_0) / **0.196008** (bf16) pre-fix, **0** post-fix.  Post-fix both manifests
read one text (`c1f9d0b3f5b6` / `2fbc183348a8`), and `GGML_CUDA_FA_SPLIT_CONST=0` reproduces the pre-fix pair exactly.
Only the 3-device tensor layout moved (in A the plain arm onto the draft's text, in B both arms onto a new
common text, because the old search keyed every band batch on its own padded extent); 4B 1 GPU `-sm layer`
`be6407e421c8`, 27B 2 GPU tensor `b1c84ba23a2c` and 27B 3 GPU `-sm layer` `f59aa0be6536` are unchanged.  Decode is flat
at every depth to 131k (tg128 46.6 / 45.6 / 42.3 / 34.6 t/s at d0/8k/32k/131k, both arms) and prefill is untouched.

**Record.**  `INVARIANTS.md` r319, `MANIFESTS.md` gate 36, `ENVIRONMENT.md` §8 (`GGML_CUDA_FA_SPLIT_CONST`),
`WORKLOG.md` 261119.003, `benchmarks/2026-11-19-fa-split-boundary-purity.md`, `scripts/gate-spec-purity.sh`,
`tests/test-logits-width-probe.cpp` (the boundary arm), issue #330.

## 102. A "same arithmetic" claim about a fold is a claim about the ROUNDING MODE — and the two implementations that replace each other must be switched together (r324, block 10, contributor PR #335)

**Claim.**  `ENVIRONMENT.md` had said since r175 that the down + weighted-reduction fold sums "in
`moe_weighted_reduction`'s own order and expression".  Both halves were true of the *source*, and the identity
still failed: HIP clang contracts `sum + (x * scale) * w` into `v_fmac_f32` in the fold **and** in the standalone
kernel it replaces, while the graph's `MUL` / `VIEW` / `ADD` chain rounds each multiply and each add on its own.
So the fold matched the kernel exactly — and neither matched the chain.  Two separate sites had to move together,
which is why the first patch someone writes for this (the standalone kernel) is not a fix on its own: it makes
the kernel exact and leaves the fold contracted, i.e. makes the two *disagree*.

**Rule.**  Five parts.

1. *Round-mode equality is part of "the same expression".*  A fold that reproduces another implementation's source
   text has reproduced its ORDER and not necessarily its ARITHMETIC.  Say which one is being claimed, and if the
   claim is "bit-identical to the chain it replaces" (§101), the rounding mode is the whole claim.
2. *The mechanism has to be tested, not assumed.*  `__fmul_rn` / `__fadd_rn` do **not** work — HIP lowers them to
   plain ops and contracts those.  `#pragma clang fp contract(off)` does, but only (a) at file scope or at the
   start of a compound statement, and (b) under a toolchain whose default is `-ffp-contract=fast-honor-pragmas`
   (HIP clang's is); under plain `fast` (clang-CUDA) or nvcc both variants compile to the contracted one, so a
   non-AMD backend keeps its existing arithmetic and inherits nothing.  Verify the emitted ISA
   (`clang++ --offload-arch=… --cuda-device-only -S`: `v_fmac_f32` against `v_mul_f32` + `v_add_f32`) — including
   through `__forceinline__` template instantiation, which a helper's pragma must survive.
3. *One knob for implementations that replace each other.*  Two switches (`…_FOLD_CONTRACT` and `…_EXACT`) look
   tidier and are a trap: `EXACT=0` alone leaves the fold exact and the kernel contracted, which is a state no
   release ever shipped and which a bisect would read as "the fold is wrong".  The kill switch that matters is the
   pair's ("`=0` restores the pre-r324 contracted pair"), and it must be *proven* to revert: here
   `GGML_CUDA_MWR_EXACT=0 GGML_CUDA_MWR_FOLD_FIRST=0` reproduces the r323 text bit for bit.
4. *Displacing another fold is only allowed where you can serve the node.*  Making the reduction fold outrank the
   MUL-only down fold is worth a launch per MoE layer, but the MUL fold steps aside on an *armed* node, and the
   arming predicate was the graph pattern alone.  Any site that stands aside for another must ask that other's
   full node predicate, and the predicate must live in **one** function enforced at the **arming** site — then
   "armed implies servable" is a property of the code instead of a coincidence, and a warp-64 device (CDNA), an
   `n_embd` above the counter span, a non-contiguous down output or an `ne[3] != 1` graph cannot trade a fold for
   nothing.
5. *Pick the instrument that can see it.*  A short `-ub 1` KLD window reads ~0 on the **broken** build (512
   sequential steps over 2 chunks do not accumulate what 256 greedy tokens do), so it "confirms" the wrong
   conclusion — the submitter's own decode row did exactly that.  The instruments that see this class are
   same-seed greedy text against the fully unfused graph, and a census that names which arithmetic ran.

**Numbers** (`benchmarks/2026-11-19-mwr-exact.md`, gfx1201, 1×R9700, ROCm 10.1).  KLD against the fully unfused
graph (`GGML_CUDA_DISABLE_MOE_DOWN_FOLD=1 GGML_CUDA_MWR_FOLD=0 GGML_CUDA_DISABLE_MWR=1
GGML_CUDA_DISABLE_FUSED_ADDMUL=1`), `-c 512`, 10 chunks: **0.006613 / 96.627 % → 0.000000 / 100.000 %**, with the
unfused base logits byte-identical on both builds (sha256 `0a4a69973ab8…`) so the reference is the same object.
Greedy text, 256 tokens, `prompts/prose-rdna-boosts.txt`:

| arm | r323 default | r323 unfused | r324 default |
|---|---|---|---|
| Qwen3.6-35B-A3B Q4_K_M | `bd111389f051` | `abed0bf40d87` | `abed0bf40d87` |
| Qwen3-Coder-30B-A3B Q4_K_M | `553b730d2e24` | `fc94447651c1` | `fc94447651c1` |
| gemma-4-26B-A4B Q8_0 | `63f491378b41` | `6faaaeff2903` | `6faaaeff2903` |
| Qwen3.5-4B Q8_0 (dense, inert) | `18d8b09cd3d3` | — | `18d8b09cd3d3` |

Census (35B-A3B Q4_K_M, one graph capture): `MWR FOLD` 1 of 163 armed sites before, **163 of 163** after, with
`MWR FOLD ASIDE` 163 and `MWR FOLD DECLINE` 0; `GGML_CUDA_MWR_FOLD_FIRST=0` restores 0 / 0.
`GGML_CUDA_MWR_EXACT=0` alone is a third state (`0e1e59e500e8`, 859 chars) — that is what proves the knob is
not inert.  tg128 **+3.3 %** (121.66/121.71 → 125.90/125.33) on 35B-A3B Q4_K_M, **+2.2 %** on Qwen3-Coder-30B-A3B,
flat on gemma4 (which already took the larger fold); pp512 flat everywhere.

**Record.**  This entry; `INVARIANTS.md` r324; `benchmarks/2026-11-19-mwr-exact.md`; `scripts/gate-mwr-exact.sh`
(MANIFESTS gate 37 — 9 checks fail on the r323 build); `ENVIRONMENT.md` (`GGML_CUDA_MWR_EXACT`,
`GGML_CUDA_MWR_FOLD_FIRST`, `GGML_CUDA_MWR_DEBUG`); `WORKLOG.md` 261119.008; `archive/docs/patch-notes-history.md` (r382 block 10).

## 103. A concurrent two-slot text hash is not an oracle under a UNIFIED KV cache — and the arm that wants one must fix the ADMISSION, not the delay (r333, `TODO` #349 retired)

**Claim.**  `scripts/gate-server-arms.sh` asserts the two texts of its two-slot arms, and it ran the server with
`--kv-unified` — the configuration §38 forbids for exactly this purpose.  Under a unified cache a sequence's result
is a function of its KV cells' tile indices **modulo the per-launch KV-split period**, and the residue follows the
**co-resident session's allocation history**, so a second sequence's *arrival point* re-rolls near ties.  That is
what `TODO` #349 recorded (35b10's slot 1 reading three texts at three acceptances) and it is not a defect in the
arm's subject.

**What was measured, in order** (3 x R9700 gfx1201, `N=128`, prose prompt, one fresh server per arm):

| admission scheme, `--kv-unified` | fn24 | 35b10 |
|---|---|---|
| 0.5 s stagger (r324) | stable | **3 texts in 3 runs** — the item |
| slot 1 released on slot 0's **first streamed token** (what #349 prescribed) | **4 runs, 4 text pairs** (refuted) | 3 of 4 one state |
| `id_slot`-pinned, fired simultaneously | 1 flip in 4 | 4 of 4 one state |
| pinned + a **warm-up request on a third slot** holding the scheduler | 3 of 3 one state | — |

So every client-side way of *choosing the delay* leaves the pairing to arrival timing; the only deterministic form
is that **both requests are queued before the scheduler builds a batch**.

**Rule (doctrine).**

1. **An arm that asserts a concurrent two-slot text hash runs `--no-kv-unified`.**  With a unified cache the text
   is reported, and the gate's oracles are the things §38 still allows: per-slot acceptance, a *sequentially*
   driven two-slot run, single-sequence arms and the prefill-logit gate.
2. **"Make the delay deterministic" is not an admission fix.**  A stagger, a first-token trigger and a
   simultaneous+`id_slot` pin all leave it to wall-clock; a warm-up request on a spare slot (whose first streamed
   token releases the pair) makes the two real requests queue behind it, so they are co-batched from step 0.
3. **With a non-unified cache `-c` is PER SLOT**: three slots means `-c 3 x CTX`, and the slot count is part of
   the invocation that the anchor belongs to.
4. **The acceptance checks stay hard** — the arm exists for a collapse to ~0 draft acceptance on a host-resident
   expert tier with two sequences in one decode step, and serialising the requests would destroy that shape.

**Numbers** (r331 build, the gate's own invocation: `--parallel 3 --no-kv-unified -c 49152`, pinned `id_slot`,
warm-up on slot 2): fn24/fn10 `594368935245` / `b337648c3ef9` at acceptance **0.59259 / 0.77193**, and 35b10
`50f29e574939` / `a56117e02dcf` at **0.60741 / 0.69106**; three fresh servers reproduced fn24's pair to the digit
and the gate reproduced all three arms on repeat runs.  The r324 / r330 anchors recorded under `--kv-unified` are
retired (they were per-placement coin flips, not baselines).

**Record.**  This entry; `scripts/gate-server-arms.sh` (header + invocation); `TODO` #349 retired;
`WORKLOG.md` 261121.012; §38 (the rule this applies) and §82 (its oracle clause).

## 104. A split GRANULARITY is the reduction's grouping: judge it against that point's own reorder control, and ship it opt-in when it is above "rounding level" (r338, block 09, contributor PR #342)

**Claim.**  `-sm tensor` splits an FFN tensor at granularity `lcm(blck_size, 128)`, so a 640-wide expert set at
two devices splits **256 / 384** and the light GPU waits in every MoE layer's all-reduce.  Lowering the
granularity to `lcm(blck_size, 64)` when the size divides evenly splits it **320 / 320** and buys **+7 %
`draft-mtp` decode / +4 % prefill** on a 2-device Flash-Next host-expert shape — and must stay **opt-in**,
because a granularity change moves the logits of every shape it reaches.

**Rule.**

1. **A granularity (or a `-ts`, or an `-ub`) is a reduction ORDER, not an approximation.**  Nothing is rounded
   differently; the same quantized products are summed in a different grouping.  Do not gate it as a kernel
   change ("is the kernel right?") — gate it as a reordering ("is this within the point's reorder noise?").
2. **The instrument is a same-point control, not the absolute limit.**  Record the fallback arm and a control
   that is the SAME kernel at a different ubatch, then compare (`gate-prefill-logits.sh --family-switch`, or
   `--record --ab` + a second compare).  If the candidate is no worse than the control on **both** metrics, the
   change is a reordering; if it is within the limits on its own, it is rounding-level.
3. **Above "rounding level" is opt-in, and the switch is only reachable by name.**  The default set must not
   carry a shift a consumer cannot see; `-of <tag>` is the discoverable spelling of the switch
   (`ENVIRONMENT.md` §4.1), and the env var keeps working on its own.
4. **Re-record what the text reference is.**  A greedy text is a per-device-count reference (§3), so an enabled
   arm's text is a NEW reference, recorded next to the default one — never a `same as before` claim, and never
   both arms collapsed into one hash.
5. **Do not call a control "the" calibration when it is weak.**  A 6 %-of-tokens ubatch step is not the same
   perturbation as a granularity change that touches every token; say which comparison decided the question.

**Numbers** (r338 tree, gfx1201, ROCm 10.2, `HIP_VISIBLE_DEVICES=0,2`, Flash-Next GSQ-RCO IQ3_S,
`-ncmoe 47 -lme 47 --load-mode dio -ub 4096`, `gate-prefill-logits.sh --ctx 8192 --chunks 3`):

* change vs the recorded base: mean KLD **0.013963** / same-top-p **96.467 %** (the gate's limit is
  0.005 / 98 %) — 2.8x the limit, so NOT rounding-level;
* control (same kernel, `-ub 4096` vs `-ub 3840`): **0.015248 / 96.516 %**, base PPL 2.6963 -> 2.7290
  (+1.21 %); the candidate's own PPL moved +0.59 %, i.e. **half** the control's;
* so the change is *below* the point's reorder floor on KLD and inside the top-p CI (+-0.164 pp), which is what
  made it decidable — and 3-device points agree in class: `gpt-oss-20B` 0.033744 vs its control 0.032810
  (wikitext, base PPL 5754, so that point cannot decide anything on its own — §46), `gemma-4-26B-A4B`
  0.059479 / 95.350 % vs a **weak** control 0.049446 / 96.160 % (only the last 6 % of each chunk's tokens see
  the different ubatch), so that one is recorded as "same class, not resolved";
* the DEFAULT is bit-identical after the promotion: **-0.000000 / 100.000 %**, text `c420dfe04c42` unchanged;
* the enabled arm's references: 2-dev Flash-Next `-n 128` **`cbdb63954bbb`**, `draft-mtp -n 256`
  **`af7114ee8a62`**; 3-dev `gpt-oss-20B` `-n 128` **`78b0f879122c`**.

**Record.**  This entry; `benchmarks/2026-11-21-ffn-even-split.md`; `scripts/gate-ffn-even-split.sh`;
`archive/docs/patch-notes-history.md` (r382 block 09); `WORKLOG.md` 261121.017; §3 (the per-device-count text reference) and §46 (the
point-sensitivity calibration this extends from a kernel family to a split granularity).

## 105 (r346, the two-arm server) — a BUDGETED arena is the residency class; an `auto` arena makes a two-arm text claim vacuous, and "same text across three regimes" is an observation

**Claim.**  A text comparison between the two-arm server and the single-context server is an oracle **only
when both arms sit in the SAME residency class**.  On a host-expert tier the expert cache's admission is a
prior-dependent, capacity-dependent STATE (§89): an `auto` arena lets the pair and the single context land in
different classes (the pair's decode context reserves graph memory the single context does not), so the two
texts differ for a reason that has nothing to do with the change under test.  A **budgeted** arena
(`MOE_EXPERT_CACHE_MIB`, MiB **per device**, floor 2048) pins both arms into one class, and then the comparison
is exact.

**Rule.**  Any host-tier text claim for the pair names the arena budget and reports the **cache hit census of
both arms**.  If the two arms' `h` differs, the pair of texts is not an oracle — re-run with a budget that puts
them in one class (or say the claim is about a different class).  Never compare across an `auto` arena.

**Numbers** (gfx1201, 3 GPU `-sm tensor`, maintainer's shape incl. `-c 204800 --parallel 3`):

* **budgeted** `MOE_EXPERT_CACHE_MIB=13653` (40 GiB total): `h` **0.9352 / 0.9352** (single / pair), text
  **identical** `121ff7b5af176297` — PASS on all 3 capped arms;
* the same shapes with an `auto` arena: the arms differ in residency class, so the text pair is **not**
  decidable and was recorded as such, not as a failure;
* `-ncmoe 48` on one GPU, four models, default arena: `h` **0.6235/0.6295** (35B-A3B),
  **0.3489/0.3492** (Flint), **0.4815/0.4840** (Gemma4 26B-A4B), **0.3413/0.3414** (Flash-Next IQ4_NL) — every
  row non-vacuous (a `h` of 0.0000 would mean nothing was gathered and the arm proved nothing) and text
  identical in each row.

**Also recorded here:** **a co-batched two-slot pair is not a text oracle.**  Two resident conversations on
`--kv-unified` that are *never* co-batched in one step are a valid oracle (`TWO_SLOT=1`), but two slots resuming
**concurrently** in the same step are `CONCURRENT=1`: **stress only, no text claim** — the same rule as §63, and
the reuse gate states it in its own help.

**And a weaker one, because it will be quoted as if it were stronger:** *the same text across three residency
regimes is an observation, not a claim.*  The campaign saw identical text at full residency, at a 40 GiB
budgeted host tier and on a streamed shape.  Three regimes agreeing is evidence that nothing gross moved; it
is **not** a per-regime reference, because each regime is its own class (§38, §89, this entry).  A per-regime
claim needs the base build's own text **in that regime**.

**Record.**  This entry; `archive/work/prefill-decode-arms/RESULTS-2026-11-22.md` passes 12/17;
the withdrawn block's own handover `archive/work/prefill-decode-arms/artifact-r382/`; `WORKLOG.md` 261122.027; §38, §63, §89.

## 106 (r348, the two-arm server) — an external draft head keeps its own cache and moves no token, and "the same model" is the wrong test for `ctx_other`

**Claim.**  A speculative draft that is a **separate GGUF** (the shared-NextN MTP head) is its own `llama_model`
object, and `ctx_other` is how it names its target.  Two things follow, and both are purity rules:

1. it is **not** a memory co-owner.  `ctx_other_share_memory` needs a context of the SAME model; sharing a
   different model's cells is silent garbage because a cell belongs to its own model's layer layout.  The
   constructor therefore adopts a same-model `ctx_other`, **declines** a cross-model one (the draft keeps its own
   cache, exactly as before the two-arm server's generic arm existed) and refuses only the contradictory combination.
2. it **moves no token**.  A drafter that changes the target's greedy text is a defect, not a speed: the
   comparison `--spec-type none` vs `--spec-type draft-mtp` on the same seed must be byte-identical, and the
   draft acceptance must be non-zero so the comparison is not two plain runs wearing different flags.

**Rule.**  Any change to the context constructor's `ctx_other` adoption, or to `common/speculative.cpp`'s draft
context, runs `scripts/gate-draft-ctx.sh`: the external head loads, `none == draft-mtp` byte for byte (repeated,
pinned), the census shows the DECLINE line and a non-zero acceptance, and no same-model refusal.  **A gate that
can take an external head but defaults to an embedded one does not cover this class** — that is exactly how
r346 shipped a build where every separate-MTP-head server died at load while the ladder was green.

**Numbers** (gfx1201, Flash-Next GSQ-RCO IQ3_S + the Unsloth shared Q8_0 MTP head, `-ncmoe 48`,
`MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`, `--spec-draft-n-max 2`, `-n 128`, seed 42, temp 0):

* 1 device `-sm layer`: `none` == `draft-mtp` == `552 chars e7aae6034b4f`, two repeats; acceptance **0.80-0.85**
  (mean len 2.6-2.7); decode **34.0 -> 48.0 t/s**;
* 3 devices `-sm tensor`: `none` == `draft-mtp` == `645 chars af9171d90336`, two repeats; acceptance **0.77**;
  decode **40.0 -> 65.3 t/s**.  The two device counts read different texts, which is a tensor split's own
  property, not a drafter's (a greedy text is a per-device-count reference, `AGENTS.md`);
* the r347 build fails the gate at construction (`ctx_other must be a context of the same model`), 8 of 11 checks.

**Also recorded here:** the **embedded** head is unaffected by the rule and still takes the generic same-model
arm (`-lv 4`: `this context is the draft of the named context (generic)`), with Protocol A on both affected axes
at `-n 3000` reading `none` == `draft-mtp` (`6468 chars 6ed44a2da7b3` prose, `13121 chars 166f7d8b97bc` code) and
acceptance 0.824 / 0.876 — i.e. the amendment is bit-neutral for it.

**Record.**  This entry; `scripts/gate-draft-ctx.sh` (its header carries the arms and the negative control);
`INVARIANTS.md` r348; `WORKLOG.md` 261122.038; `archive/work/prefill-decode-arms/artifact-r382/`; issue #351.

## 107 (r350, the two-arm server) — a speculator on the two-arm server changes no token, and the pair-vs-single text oracle also needs the SAME idle-slot parking policy

**Claim.**  A speculator on the pair (`--prefill-decode-arms --spec-type draft-mtp`, `TODO` #364) is a
**three-way** text claim, and none of the three legs is free:

1. `pair + draft-mtp` == `pair + none` — the speculator changes no token (the class every speculator gate covers);
2. `pair + draft-mtp` == `single-context + draft-mtp` — the pair changes no token (§105's claim, extended to a
   shape where the decode arm owns the generation);
3. **both legs are only oracles if the two server processes PLACE the sequences the same way.**  The single
   server parks an idle slot's cells (`LLAMA_SERVER_PARK_IDLE_SLOTS`, block 16: on) and then places the next
   sequence at cell 0; the **co-owner guard declines parking on the pair** (block `0017` of r346-r351, withdrawn at r352), so it appends.  Two
   placements, two texts on any near-tie — §38's placement artifact, reached through the parking guard rather
   than through admission timing.

**Rule.**  A pair-vs-single text comparison sets `LLAMA_SERVER_PARK_IDLE_SLOTS=0` for every arm (or compares
first-request-per-process only, which is the cold oracle).  Any change to the decode arm's batch composition,
`common_speculative_add_target_ctx()`, the draft ingest's `arms_quiet` bracket, or `spec_slot_reset()` runs
`scripts/gate-arms-spec.sh`, whose `purity` arm is the three-way comparison at 3 devices f16 / q8_0 and 2 devices
f16, plus `draft-mtp-adaptive`, plus the MTP protocol's four axes and a concurrency arm (stress only: a
**co-batched** verify batch is not a text oracle, §63 — and a 3-slot speculative step is exactly that).

**Numbers** (gfx1201, 27B Q8_0, 3 devices `-sm tensor`, `-np 3 --kv-unified -c 32768`, `--spec-draft-n-max 3`,
`-n 256`, seed 42, temp 0, one cold prefill per request, three prompts):

* **three-way, byte-identical** on all three shapes: 3 devices f16 (`73bad5e2634a / c3bf1df7aa1d / f978d4f9353d`
  for prose / code / recall), 3 devices q8_0 (same three), 2 devices f16 (`cbb…`) — and
  `single-context + none` equals them too (a fourth arm, run on the 3-device f16 shape);
* **the speculator is not vacuous**: 199 accepted rounds of 215 drafted, mean accepted length **3.56** at
  `n_max 3`, and generation **~99-107 t/s against ~41 t/s** for the same pair without it (27B Q8_0, 3 devices,
  `-n 64`, same seed — the drafter is the model's own embedded MTP head);
* **`draft-mtp-adaptive`** reads the same three hashes (the controller moves the per-round depth, never the
  arithmetic);
* the MTP protocol's four axes on the pair (R with reasoning on, P/C/K off, `-n 512`): `none` == `draft-mtp` on
  every axis, acceptance not collapsed;
* **the placement finding, measured**: with parking at its default the single context read `c3bf1df7aa1d` where
  the pair read `38169dcc3325` on the second request (q8_0 KV), and the SAME single context with
  `LLAMA_SERVER_PARK_IDLE_SLOTS=0` read `38169dcc3325`.  `LLAMA_KV_DEBUG_CELLS=1` names the cause:
  `seq=1 ... runs=0-528` (parked) against `runs=5309-5837` (appended).

**Record.**  This entry; `scripts/gate-arms-spec.sh` (header carries the arms and the negative reasoning);
`INVARIANTS.md` r350; `WORKLOG.md` 261122.040; `archive/work/prefill-decode-arms/artifact-r382/`; `ENVIRONMENT.md` §23; `TODO` #364
(retired).

## 108 (r353, block 10) — a fold's GATE OP is a matcher dimension, not a kernel one: the kernel was templated on it all along, so the widening moves no hash, and the instruments are a CENSUS plus the exact-fallback KLD

**Claim.**  Block 10's GDN output-norm fold skips a GDN layer's `RMS_NORM -> MUL(w)` pair and lets the
`gate -> Q8_1` kernel compute the norm itself, which retires two launches per GDN layer per decode step (48 GDN
layers on the 27B).  Its matcher accepted `GGML_UNARY_OP_SIGMOID` only, i.e. qwen4exp; the qwen35 / qwen35moe /
qwen3next / clover-moe gate is `ggml_silu` (`build_norm_gated()`), so on the two GDN families the delivery
validates the fold was **dead code** (census `fused sigmoid=0`), and the kernel it feeds was templated on the op
all along (`unary_gated_q8_1_norm_kernel<op>`, `ggml_cuda_op_unary_mul_q8_1` dispatching `SILU -> op_silu`).
`ggml_cuda_can_fuse({UNARY, MUL})` admitted SILU too, so the entire change is the matcher's op predicate.

**Rule.**

1. **A kernel that already carries an op template (or a dispatch arm) owes a matcher that can reach it.**  The
   missing dimension is a defect in the *matcher*, and widening it is not a new kernel: it owes no new numerics
   reference — but it owes §60's exact-fallback point at **every width the fold reaches**, because the fold's
   input stops being materialized at all (the in-kernel norm must reduce exactly like `rms_norm_f32`'s strided
   path, which is what makes the widening bit-identical instead of "close").
2. **A dead matcher is invisible to every hash-based gate** — a fold that does not fire runs the chain and
   produces the same text — so non-vacuity must be a **CENSUS taken where the host walks the graph**, and the
   OFF arm needs its own non-zero counter or the switch arm proves nothing.  Count the DECLINE at the same node
   as the ACCEPT: an earlier revision counted it at the `RMS_NORM` and paid a full match per norm in an A/B arm;
   at the gate node it costs nothing when the census is off.
3. **Do not gate on the two counters being EQUAL.**  A two-slot `--kv-unified` server walk measured
   `fused=384` against `declined=672` (the arms capture different numbers of graphs per decode shape).  Non-zero
   on both is the invariant; equality is an artefact of a one-shape `llama-cli` arm.
4. **Reach is a model property, and the shape guard is part of the proof.**  Verify the census on every GDN
   family the delivery validates (dense `qwen35` + MoE `qwen35moe`), at the DECODE width and in the VERIFY band,
   and check the `xn->ne[3] != 1` guard is untouched: that guard is what keeps the fold out of a multi-sequence
   ubatch, i.e. out of §49's class.
5. **The A/B arm is the fold's own kill-switch**, not `GGML_CUDA_DISABLE_FUSION` (the sledgehammer also skips
   the `graph_optimize` alloc-dependency pass and the shared-expert reorder, so it is a different graph).

**Numbers** (r353, gfx1201, ROCm 10.2, `HIP_VISIBLE_DEVICES=0`).  Census: 27B UD-Q4_K_XL `fused sigmoid=0
silu=96` at `-ub 1` and `528` at `-ub 8`, OFF `declined silu=528`; 35B-A3B UD-Q4_K_M `60` / `300`, OFF
`declined silu=300`; a two-slot `--kv-unified` server `384` / `declined 672`.  Purity:
`gate-prefill-logits.sh --ab "GGML_CUDA_FUSE_GDN_NORM_GATE_SILU=0"` **−0.000000 / 100.000 %** at `--ub 1`,
`--ub 4` and the canonical point, and the canonical point against a base recorded from the r352 build on the
same line **0.000000 / 100.000 %**.  Text (no `-lv`): 27B `1129 2d0d685256cf` and 35B-A3B `1002
abed0bf40d87` identical r352 == default == switch-off; 3-GPU `-sm tensor` `406 9051286a12ae` identical; a
two-slot unified server answered `209 5cc901c01994` / `316 6f84cc5be35a` in both arms.  Rate: tg128 **+0.5 %**
(27B, d8192) and **+0.9 %** (35B-A3B, d8192), depth 0 within the run-to-run spread, `llama-batched-bench
-npl 1,4,8` +1.1 / +0.1 / +0.05 %, pp512 flat.

**Record.**  This entry; `scripts/gate-gdn-norm-gate.sh`; `archive/docs/patch-notes-history.md` (r382 block 10); `DIAGNOSTIC.md` §7.1;
`MANIFESTS.md` gate 41; `INVARIANTS.md` r353; `WORKLOG.md` 261123.004; §60 rule 2 (the fused-norm reduction
contract this inherits) and §49 (the multi-sequence fusion class the `ne[3]` guard keeps it out of).

## 109 (r356, block `0009`; block 17 before the r383 restructure) — an "identical to the CPU" kernel matches the CPU's ROUNDING, not its source: an unfused CPU mul+add is not an fma, and the fused version moves no hash

**Claim.**  Block `0009` (TQ1_0 / TQ2_0 on the GPU; block 17 from r356 to r382, contributor PR #358) is designed to be **bit-identical to the CPU
backend's x86 AVX2 path**, and the PR stated that `test-backend-ops … LLAMA_TEST_OP_NMSE=1` reported "every error
exactly 0".  On the delivery's own build it did not: **25 of 61** `MUL_MAT` cases read NMSE ≈ 1e-14.

**Rule.**  A kernel that reproduces a CPU dot product must reproduce the CPU's **arithmetic as compiled**, not the
arithmetic in the source.  `ggml_vec_dot_tq{1,2}_0_q8_K` writes
`sumf = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(sumi0), d), sumf)` and a Release clang build of `ggml-cpu`
emits `vmulps` + `vaddps` for it — **no `vfmadd` in either function** (disassembled, `-march=native`, the delivery's
own `build-llama-rocm`).  The kernel's per-block accumulation therefore has to be an unfused mul and add
(`TQ_FADD(TQ_FMUL(dot, y.d*x.d), acc)`), not `fmaf`.  The difference is 1 ULP per 256-value block and it is
**invisible to every instrument the repo normally uses**: the greedy text is identical in all three arms, the
`TQ_FUSE` kill-switch arm matches byte for byte, and the CPU-vs-GPU text comparison matches — because a 1e-14
relative logit shift cannot flip a near-tie.  Only the op oracle's NMSE column sees it.

**The diagnostic.**  The failure has a shape, and the shape is the diagnosis: with `fmaf` every `k=256` case (one
Q8_K block, one addition onto a zero accumulator) is exactly 0 and **every** `k>256` case is not.  When a future
change re-fuses the accumulation, `scripts/gate-tq.sh` prints exactly that split before it fails.  Generalised: a
reduction that accumulates over N blocks can only be judged at N > 1, so a bit-identity arm must include a
multi-block length (the same reason `hsum_float_8`'s order is checked at K ≥ 512).

**Numbers** (gfx1201, ROCm 10.2, the delivery build): before the fix 280 of 305 reported NMSE values were 0 and 25
were ~1e-14, with all 36 `k=256` cases 0 and all 25 `k>256` cases nonzero; after it **305/305 and 84/84 exactly 0**
(`GET_ROWS` was already exact — it is a dequantise, not a reduction).  Text was identical before and after
(`e5a9bb20d861`, `a3a0ae855c37`), as it is across the default / `GGML_CUDA_TQ_FUSE=0` / `GGML_CUDA_TQ=0` arms on
both models, on 1 GPU and on a 3-GPU `-sm layer`/`-sm tensor` split; the fix costs no rate (TQ2_0 tg128 181.5 →
180.7, TQ1_0 198.2 → 197.7, noise).

**Why it is worth a rule.**  The block's design is predicated on the identity — it is the reason the kernels carry the
CPU's eight-lane split and `hsum_float_8`'s summation order at all — so a fused accumulation is not a 1e-14
inaccuracy, it is the one property the block exists to provide, silently absent.  And the same class will recur:
every fusion this repo adds is an invitation to take one rounding out of a chain that a CPU oracle had as two.

**Record.**  This entry; `scripts/gate-tq.sh` (arm 1, with the `k=256`-vs-`k>256` diagnosis); `patches/README.md`
block `0009` (r382 block 17); `DIAGNOSTIC.md` §25; `MANIFESTS.md` gate 42; `INVARIANTS.md` r356; `WORKLOG.md` 261124.012;
`archive/work/tq-hip/` (the campaign record and the submitted patch's own claim).

## 110 (r361, block 12) — an "exact" fast path may re-derive a chain's per-token transform, but it must re-derive the SAME ONE: a filter is exact for free, a penalty has to reproduce the arithmetic and the order

**Claim.**  The S2 sampler fast path (`common_sampler_fast_topk_k()`, block 12) hands the chain only the `k` tokens
that top-k will keep instead of the whole vocabulary.  It is exact by a *candidate-set* argument: whatever the chain
does to a logit, it does per token, so the fast path only has to know WHICH tokens the samplers ahead of top-k can
move (the logit-bias set; since r361 the penalties sampler's last-n window too), score those tokens the way the
chain will, and take the `k + 1` largest.  It never has to score the other 248k tokens, and it never changes what
the chain then does to the `k` survivors — they still carry their RAW logits, so the bias sampler and the penalties
sampler run on them exactly as on the full array.

**Rule.**  A fast path around a sampler chain is exact only when (a) the set of tokens a sampler can move is bounded
and observable, (b) the value used for RANKING is the value the chain will produce, computed with that sampler's
own arithmetic and in the chain's order, and (c) the values handed on are the inputs the chain expects, not the
pre-computed outputs.  Break (a) and a moved token is dropped from the candidate set; break (b) and the `k` chosen
are not the chain's `k`; break (c) and the survivors are rounded twice.  And the *ordering* rule: a fast path that
emits a strictly descending `k` must fall back on a TIE among the `k + 1` largest, because the full path's order
inside a tie is decided by its array order, which the fast path does not reproduce.

**Numbers.**  RDNA4 (3× R9700, `-sm tensor`, MTP, `top-k 20`, `--presence-penalty 0.15`, 300 tokens): the fast path
is **+4.3 %** decode (78.26 vs 75.00 t/s, 5 alternating rounds, text byte-identical); the reporter measured
**+5.7 %** (69.7 → 73.7 t/s) on a gfx1201 + gfx1100 pair.  Exactness, over 7 profiles: presence / repeat /
frequency / all three / a penalty combined with a logit bias / no penalty / a second model — every fast arm's text
equals the `GGML_LF_FAST_TOPK=0` full-vocabulary arm byte for byte, including a 700-token run where the window
outgrew the 256-token cap mid-run (472 fast samples / 228 fallbacks, text identical).  Two independent oracles keep
it honest: the full-vocabulary text arm (the arithmetic), and `GGML_LF_FAST_TOPK_SELFCHECK=1`, which scores the whole
vocabulary per sample and compares the `k` (0 mismatches over 400 samples) — with `=2` as its control, a single
rank swap that fires the check on every sample and moves the text.

**Why this is a § and not a TODO.**  The trap is that the fast path's failure mode is a SLOW TEXT DRIFT, not a
crash: it survives every text arm that uses the same settings on both sides, and it survives a hash comparison
against a build that also fell back.  So the arm needs a census (did the fast path run?) next to the oracle.  Same
class as §109's "the claim was about the accumulation": here the claim is about which tokens the chain was allowed
to see.

**Record.**  This entry; `scripts/gate-fast-topk-penalties.sh`; `archive/docs/patch-notes-history.md` (r382 block 12, r361); `DIAGNOSTIC.md`
§27; `MANIFESTS.md` gate 45; `INVARIANTS.md` r361; `WORKLOG.md` 261125.006; `archive/work/fast-topk-penalties/`;
GitHub issue #366.

## 111 (r368, blocks 07/08/10) — a per-TYPE hole in a per-ARCH kernel policy is invisible to every gate that asks "is the output right", and a kernel win's end-to-end size is set by where the weights LIVE

**Claim.**  `get_vdr_mmvq_dense()` gave Q4_K a 32-element (`VDR=4`) dense `mmvq` dot product on RDNA3_0 and left
Q5_K on the generic 16-element form, so one k-quant was 30-45 % slower than its neighbours at every decode and
verify width (issue #374: a 7900 GRE at `m 4096 k 14336` reads Q5_K 36.5 µs against Q4_K's 22.6 at n = 1, and Q5_K
is slower than Q6_K although Q6_K carries more bits).  Q5_K shares Q4_K's scale/min layout, so
`vec_dot_q5_K_q8_1_vdr4_dense` is that kernel plus the `qh` fifth bit, and merging the MoE `VDR=4` kernel's two
half-chains into one chain per sub-block is a **pure integer reordering** (identical scale, identical `d8`,
`|dot1| <= 16*31*127` times a 6-bit scale < 2^22).  It is the default on RDNA3_0; RDNA4 opts in
(`-DGGML_HIP_RDNA4_Q5K_DENSE_VDR4`).  Two row-block policies were missing with it (Q5_K and IQ4_XS sat at 1 row
while Q4_K/Q6_K took 2) and that half is bit-identical by construction, because rows are a row-block decomposition.

**CORRECTED (r405, issue #403).  "Pure integer reordering" is true of the INTEGERS and false of the result, and the
kernel's own comment said "changes no arithmetic".**  The two integers are exact either way; what moves is the fp
chain around them: the 16-element form does one rounded `d8 * mul24(dot, scale)` **per half-chain** and its four
partials interleave the two q8_1 blocks, while the 32-element form does one per sub-block and finishes one block
before starting the other.  So it is the K-partition class of §2/§9, not a bit-identical rewrite, and it moves the
gfx1100 greedy text once -- which is what the reporter measured (`@tazmaniax`: 811 008 exact scaled-integer checks
over 512 basis cases and 16 384 pseudorandom blocks, both forms exact against a scalar decoder, one block reading
`-22.480655670` (VDR 2) against `-22.480649948` (VDR 4) against a double reference of `-22.480650632`, i.e. the
NEW form is the nearer one).  **A comment that claims bit-identity beside a merged accumulation is the same defect
§112 names one revision earlier**: the claim is about the rounding, so it needs the emitted chain, not the algebra.
The escape is `-DGGML_HIP_RDNA3_Q5K_DENSE_VDR2` (r405; build-time, because the VDR is a compile-time template
argument on both the device selection and the host K-split), and the win is intact at r405: gfx1100, `m 4096
k 14336`, µs/call at n = 1/2/3/4/5/8 **22.18 / 26.98 / 33.97 / 41.42 / 50.72 / 70.02** against the escape's
**32.52 / 41.98 / 51.75 / 61.40 / 74.91 / 99.22** (-31.8 / -35.7 / -34.4 / -32.5 / -32.3 / -29.4 %).

**Rule.**  Three, in order of how expensive they are to learn.
1. **A per-type asymmetry inside a per-arch dispatch table is not a defect any output gate can see.**  Q5_K
   computed a correct matvec; it was just slower than the type beside it.  Nothing in the delivery compares a
   type's kernel time against its neighbours' *per bpw* — the ladder asks "is the text right", the KLD gate asks
   "did the prefill move", the width probe asks "do the widths agree", and a uniformly slow type passes all three.
   So a change to a per-type table owes a **per-type per-width µs/call sweep** (here `test-backend-ops perf -o
   MUL_MAT` on the model's own shapes), with the neighbouring types as controls: they must not move.
2. **A K-partition change moves the greedy text once on the arch that takes it, and that is not an impurity.**
   Width purity is a *within-build* property (`W = 1..8` must agree), which the `test-logits-width-probe` PASS
   under three KV types and two prefixes establishes.  A cross-build text move is the documented association-order
   class (§2/§9) and it is asymmetric by arch here: gfx1201/gfx1151 keep every recorded text reference, every
   **gfx1100** reference recorded before r368 is superseded.
3. **"The kernel is 39 % faster" does not transfer to single-stream decode: the number's cache residency decides
   how much of it survives.**  The µs/call win above is measured on a 40 MB matrix, resident in a 96 MiB Infinity
   Cache, where the K-split kernel is instruction bound.  A 27B model's 15.3 GiB is not resident: single-stream
   decode sits at the DRAM roof, where the Q5_K tensors already were, and a cheaper dot product cannot show
   (tg128 **+0.85 %**).  At `B = 8`, and in a verify batch, eight columns share ONE weight read, which puts the
   same shape back on the instruction roof -- and that is where the win lands (`llama-batched-bench -npl 1,4,8`
   **+0.9 / +3.4 / +14.7 %**, MTP decode neutral).  Quote a kernel win together with the shape class it was
   measured in, or the next reader will spend a day looking for the missing 38 %.

**Numbers.**  gfx1100 (7900 XTX), 27B UD-Q4_K_M: Q5_K `m 4096 k 14336` **33.01 / 44.57 / 81.15 / 115.09 ->
22.23 / 27.20 / 51.08 / 70.21 µs** at n = 1 / 2 / 5 / 8; the model's own Q5_K shapes -29 % at n = 1; IQ4_XS (rows
only) `18.39 / 24.95 / 43.39 / 63.84 -> 18.40 / 22.06 / 34.84 / 47.37`; Q4_K and Q6_K controls within 0.5 %;
widths above 8 are MMQ and untouched (+0.6 % noise).  `test-backend-ops test -o MUL_MAT` **2753/2753**; prefill
KLD **0.000000 / 100.000 %**; 9B Q8_0 (no Q5_K/IQ4_XS) text byte-identical, 27B 2 of 6 prompt arms unchanged.

**Record.**  This entry; `archive/work/issue-374-kquant/README.md`; `archive/docs/patch-notes-history.md` (r382 blocks 07/08/10, r368);
`ENVIRONMENT.md` §14 + §30; `INVARIANTS.md` r368 and r405; `WORKLOG.md` 261126.008 and 261202.005; GitHub issues
#374 and #403; `scripts/check-credit.sh` (the r405 escape carries `Suggested-by:` from the reporter's own isolation).

## 112 (r371, block 08) — a fusion's "same rounding" claim is a claim about the EMITTED ISA, and a comment is not a barrier: `__fmul_rn` is contracted too, and the instrument that sees it is the store-anchored disassembly

**Claim.**  `shexp_down_gated_q8_0` replaces the shared-expert output chain's `MUL` (down·gate), `ADD` (moe_out)
and `ADD` (ffn_residual) with one epilogue, and its comment said so explicitly — "so the multiply must NOT be
contracted into an FMA here (an FMA would round once instead of twice and break decode == verify)" — over the code
`dst[o] = __fmul_rn(sum_down[t], gate_sig[t]) + moe_out[o] + ffn_residual[o]`.  HIP clang contracted it anyway:
`__fmul_rn` lowers to a plain op and is contracted like any other (§102.2).  Reported from the source plus the ISA
of the r366 object, GitHub issue #377; reproduced here on the delivery's toolchain (ROCm 10.2, clang 24, gfx1201),
where **144 of the 146** store-anchored epilogue chains across the kernel's 32 instantiations were contracted.

**Rule.**  Four parts.

1. *"The fused path rounds like the chain" is an ISA claim, and the barrier must be a real one.*  `__fmul_rn` and
   `__fadd_rn` are not barriers on HIP (they lower to plain ops, then contract); `#pragma clang fp contract(off)`
   is one, and so is inline `asm("v_mul_f32_e32 …")` — which is what this file's epilogue now uses
   (`mmvq_mul_rn`/`mmvq_add_rn`).  Pick one deliberately and say which; and keep the CUDA path on
   `__fmul_rn`/`__fadd_rn`, where nvcc never contracts and the arithmetic should not move.  A claim in a comment
   next to a fused epilogue is worth exactly as much as the emitted instruction, no more.
2. *Decode == verify is a separate claim from "the same arithmetic as the chain".*  Every instantiation here
   contracted identically, so every width computed the same thing — the invariant held perfectly while the
   arithmetic was not the one the comment named.  "Uniform across widths" answers "does W=1 match W=8", never "is
   this the chain's rounding".
3. *A scan of such a kernel must be anchored on the STORE.*  The natural window ("everything after the last
   `v_add_f32_dpp`") is right for the small instantiations and wrong for `<8,8>`, where the compiler interleaves
   the eight-token cross-warp reduction with the dot loop and software-pipelines the stores: in the FIXED object
   that window shows one `v_mul_f32` for eight tokens, and in the BROKEN one it misses the contraction entirely.
   Each output value is a chain that ends in a `global_store_b32`, so the rule is: look back from every store for
   the token's separate product, and fail if a contracted form sits in between (`scripts/gate-shexp-down-gate.sh`,
   which reports 144 findings on the pre-fix object and 0 on the fixed one).
4. *A single-sequence greedy arm and the prefill KLD are blind here, and the reason is the fusion's arming
   width.*  The matcher arms only at ≤ `MMVQ_MAX_BATCH_SIZE` (8) tokens, so a batched prefill runs the epilogue
   **only on its tail ubatch**: same-seed greedy text is byte-identical between the two arithmetics (four arms),
   the canonical prefill-logit point reads `0.000000 / 100.000 %`, and a two-chunk `--chunks 2` log-prob file is
   byte-identical (0 of 63 322 400 finite floats differ).  Two instruments do see it: **`-ub 1`** (every token takes
   the epilogue, and each step's hidden state feeds the next) reads **0.001354 KLD / 98.431 %** over 512 tokens, and
   a **verify-band arm** sees it too — `gate-server-arms.sh`'s two-slot DFlash run on 35B-A3B Q8_0 reproduces its
   recorded anchors on r370 (`50f29e574939 a56117e02dcf`, 0.60741/0.69106) and moves to `10050d7d1b2f df3deb00c56b`
   (0.59559/0.60000) on r371, deterministically on each build: a one-time reference move of the K-partition class
   (§111.2), so it is a re-record and not a defect, and it is why a rounding change owes a re-record as well as an
   ISA check.  What is *not* an oracle here is the *other* selection arm — `GGML_CUDA_DISABLE_SHEXP_DOWN_GATE=1`,
   the unfused chain — before or after the fix, because the fused gate reduction has its own documented order
   difference from the standalone `MUL_MAT` (`ggml-cuda-try-fuse.cu`): both arms read the same text in every arm
   measured.  Hence the census, which did not exist and now does (`GGML_CUDA_SHEXP_GATE_DEBUG=1`: 600 fused launches
   on a 4-token 35B-A3B Q8_0 run, 0 under the kill switch).

**Numbers** (`benchmarks/2026-11-27-shexp-down-epilogue-rounding.md`, gfx1201, the delivery's ROCm 10.2 build,
Qwen3.6-35B-A3B Q8_0).  ISA: 144 of 146 store-anchored epilogue chains contracted before, **0 of 146** after, all
32 instantiations; `<1,1>` `v_fma_f32 v1, v1, s4, s5` + `v_add_f32` → `v_mul_f32_e32` + `v_add_f32_e32` +
`v_add_f32_e32`.  Text: `2f79e37ca208` (short, 518 chars) and `a2cdef23588f` (prose, 504 chars) on both builds, on
a 3-GPU `-sm tensor` arm and a 1-GPU `-ncmoe 40 --host-experts pool` arm, and identical to both builds' chain
arms too.  Prefill-logit KLD: `-0.000000 / 100.000 %` at the canonical point (both directions), and
**0.001354 / 98.431 %** at `-ub 1` (PPL 4.0962 → 4.0521).  Rate: pp512 1663.7 vs 1651.2 t/s, tg128 63.2 vs 64.3
(±2 % band, flat as expected from two scalar instructions in a one-thread tail).

**Why it is worth a rule.**  This repo has many fused epilogues whose purity argument is a comment about
rounding, and the compiler has no obligation to honour either.  The class also shows the shape of the *evidence*:
"no gate moved" is exactly what this defect produces, so a rounding claim needs a mechanism instrument, and a
mechanism instrument needs a window that survives scheduling (here: the store).  §102 taught the arithmetic; this
is where the arithmetic has to be *shown*.

**Record.**  This entry; `scripts/gate-shexp-down-gate.sh` (`MANIFESTS.md` gate 48); `DIAGNOSTIC.md` §32;
`archive/docs/patch-notes-history.md` (r382 block 08, r371); `INVARIANTS.md` r371; `WORKLOG.md` 261127.022;
`benchmarks/2026-11-27-shexp-down-epilogue-rounding.md`; GitHub issue #377.

## 113 (r380, blocks 12/16) — a launch must take back the idle slots' KV cells BEFORE it restores a prompt, and a pinned slot with no cells must ask the cache; a slot the policy EXCLUDED from a share must not be filtered by it

**Claim.**  A `llama-server` workload of two long agents that take turns, with the lazy idle slots off
(`LLAMA_SERVER_LAZY_IDLE_SLOTS=0`), re-processed each agent's whole prompt on every turn after the first: r379
re-prefilled **42 397** tokens in 7.45 s on the second agent's turn, where restoring its own state reads **1 944**
in 0.48 s.  The submitted diagnosis (contributor PR #380, `briansp2020`) was exact: with `--cache-idle-slots` on a
unified KV cache, `process_single_task` restored the launching slot's prompt while the other idle slots still held
their cells and saved/cleared them only after the launch, so a restore that needed those cells failed
(`state_read_meta: failed to find 40464 available cells in kv cache` -> `failed to load prompt from cache`) and the
prompt was processed again — the room-making retry (`prompt_load_with_room`) runs only in the lazy arm, which is the
one that does not need it.  A restore that DID fit was placed ABOVE the idle slots' cells and kept that offset for
the sequence's whole life; the QSA indexer's top-k regular-layout path requires cell `j` to hold position `j`
(`ggml/src/ggml-cuda/indexer-topk.cu`, `indexer_topk_regular_check`), so it declined on every ubatch of it — the
reporter measured a first-turn append at **1 623 t/s** against **2 421 t/s** with the fix.

**Rule.**  Three parts.

1. *Cells an idle slot is holding are a resource the LAUNCH path must take back, not the post-launch pass.*  Anything
   the launch must reclaim from idle slots it reclaims BEFORE the restore, and it holds the entry it is about to
   consume out of the cache while the others are saved (`held`, the idiom `update_prompt_cache()` already used on
   the lazy path), because a save can evict it.  Child slots of an `n > 1` task are exempt — their prefix cells are
   shared with the parent through `seq_cp`.
2. *A restore's PLACEMENT is part of the fix, not a side effect.*  Making the retry work (clear-and-retry on failure)
   would have fixed the re-prefill and left the offset, and the offset is what a per-cell layout consumer refuses to
   decode with.  The pre-restore clear fixes both, which is why the fold is an ordering change rather than a retry.
3. *A pinned slot with no cells must ask the cache; a slot a policy EXCLUDED from a share must not be filtered by it.*
   `server_slot_sched::select()` gave `update_cache = false` on the `id_slot` path (upstream's shape), so a pinned
   empty slot — reachable in the DEFAULT configuration, because the lazy KV-full path saves the least recently used
   idle slot and clears it — re-prefilled from zero (**42 397** in 7.47 s).  It is now `update_cache = ret->prompt->
   tokens.empty()`, and a pinned slot that HOLDS a prompt keeps `false` on purpose (its cells are reused by the
   common-prefix path; the save would be a multi-gigabyte host copy per request).  The same class in the batch loop:
   `share_prompt_budget()` gives a `WAIT_OTHER` child no share, so the prompt-budget gate above the child check
   swallowed the wait — upstream's `test_systemone.py::test_systemone_shared_prompt` counted **0** where it expects
   2 per request, red since the gate landed and invisible to `check-offline-tests.sh` (C++ ctest only).

**Measured** (one R9700, Qwen3.5-4B-Q8_0, `-c 65536 -np 2 -kvu -cram 8192`, two agents — A 40.5 k tokens,
B 30.3 k, then A's next turn): stock r379, lazy slots off: **42 397** tokens re-prefilled in 7.45 s, with the
failed-restore pair in the log; r379 + the fold: **1 944** in 0.48 s and no failed restore.  Both-fit arm (32.3 k +
32.3 k): stock restores above the idle slot's cells, the fold restores at cell 0.  Pinned variant, DEFAULT lazy
config: 42 397 in 7.47 s -> 1 944 in 0.48 s.  Default configuration's eight greedy API responses hash identically
before and after (`cda382d1ef33b394`, `c7266567b3313dae`, `960783ba5808826b`, `93daea73d25babbf`).  Python server
suite: `test_kv_keep_only_active.py` 3/3, `test_systemone.py` + `test_rerank.py` all green (**103/103**).

**Record.** `WORKLOG.md` 261129.006; `archive/work/idle-clear-first/` (the campaign + `logs/r379-r380/`);
`benchmarks/2026-11-29-idle-clear-first.md`; `INVARIANTS.md` r380; `archive/docs/patch-notes-history.md` (r382 blocks 12 and 16).

## 114 (r405, block `0004`) — a CONFIG ROW is arithmetic, not scheduling: `nbatch_fa` is a rounding constant, so a row that moves it moves the arch's greedy text and owes an escape, and the fence must go with the row

**Claim.**  The `fattn_mma_config` struct's own comment says its fields "should not affect results, only
speed/register pressure/shared memory use".  That is true of `nthreads`, `nbatch_K2`/`nbatch_V2`,
`nbatch_combine`, `nstages_target` and `Q_in_reg` (where an operand is staged, not what is computed), and it is
**false of `nbatch_fa`**: that is the number of KV rows one online-softmax rescaling covers, so halving it
doubles the number of rescale steps and re-groups the prefill reduction.  r372 took upstream's #31746 row for
RDNA3_0 head-256 prefill (`256, 2, 32, 128, 128, 64, 1, false`: Q streamed from LDS, `nbatch_fa` 32 against the
generic row's 64) and recorded the move as a near-tie inside a 5.1e-5 KLD — but on one prompt.  At r405 the
same row still decides a gfx1100 greedy token: the reporter's SQL probe (`@tazmaniax`, issue #401) shares its
first **36** tokens and pivots at 37, ` Need` -1.0089 over ` For` -1.0850 on the default build, and ` For`
-0.8960 over ` Need` -1.1161 with the row dropped.  The row is worth its default (**+0.7 / +2.7 / +4.9 %**
prefill at depth 0 / 32768 / 81920 on gfx1100, 27B UD-Q4_K_M q8_0 KV `pp4096 -ub 1024`:
**1291.94 / 946.14 / 678.43** against **1282.62 / 921.51 / 646.95** t/s, decode flat 43.60/40.84/36.51 against
43.65/40.81/36.48), so it stays default-on and ships an escape.

**Rule.**  Three.
1. **Read the config row's fields for which ones are ROUNDING and which are PLACEMENT.**  A row change that
   touches `nbatch_fa` (or any field that groups a reduction) owes the same `--family-switch` KLD point plus
   same-kernel control a kernel change owes, AND a re-record of that arch's text references — the r372 record's
   single-prompt "q8_0 arm unchanged" observation was not evidence that q8_0 was unaffected, it was one prompt.
2. **A build-time escape must restore the row EXACTLY, including what the row turned on.**  The #31746 row's
   scheduling fence is guarded by `ggml_cuda_fattn_mma_q_lds_fence(...)`, whose predicate keys on `Q_in_reg ==
   false` — so compiling out the row compiles out the fence too, which is what makes the escape the pre-r372
   kernel rather than "the generic row plus a barrier that no longer matches".  A row that could not be removed
   cleanly would need a template parameter, and that is 2 instantiations per (K,V) pair of the widest FA shape;
   the escape is a `#ifndef` around the row for exactly that reason.
3. **A task pass/fail is not an oracle for WHICH change is wrong.**  The reporter's compose repro
   (`compose-hardening-r1`) failed on r368 with the Q5_K path reverted-only fixing it, and at r403 the same
   request passes on the default build — byte-identical (`e0a7aaa763cb5da8`, 2374 tokens, top-level `volumes`
   present) to the reporter's own passing arm — while dropping the FA row alone reproduces the reporter's FAILING
   answer byte for byte (`9c837d53d706065f`, 2365 tokens, no top-level `volumes`).  Both are association-order
   moves on a near-tie; which one lands on the passing side is a property of the whole build, so the honest
   answer is "these move that arch's greedy text, here are the escapes, pin the arithmetic you validated on",
   never "change X is the bug because this task passes without it".

**Numbers.**  gfx1100 (RX 7900 XTX), ROCm 10.2, the reporter's own requests against
`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS` + its MTP sidecar, one GPU, `-c 16384 -np 1 -b 128 -ub 128`, q8_0 KV,
`-ncmoe 48 --load-mode none -lme 44`, `MOE_EXPERT_HEATMAP=load` `ROCBLAS_USE_HIPBLASLT=0`: the table above,
`test-backend-ops test -o FLASH_ATTN_EXT -p hsk=256` OK in both arms, and the prefill A/B in rule's first
paragraph.  The perf half is measured with `-r 3` per depth, which is what makes +0.7 % at depth 0 readable
(stderr 1.3-2.1 t/s).

**Record.**  This entry; `ENVIRONMENT.md` §14 (`-DGGML_HIP_FA_RDNA3_Q256_REG`); `DIAGNOSTIC.md` §14;
`patches/README.md` block `0004`; `INVARIANTS.md` r405; `WORKLOG.md` 261202.005; GitHub issue #401; the same r405
release's §111 correction for the Q5_K half of the same report (issue #403).

## 115 (r407, block 0012) — a device-built bitmap the next kernel TRUSTS is a correctness dependency, so its memory type is an arm and a text hash cannot see it

**Claim.**  The MoE device gather's used-expert bitmap (r345) is not an optimisation that can fail safely.  One
kernel builds it (`atomicOr` per routed id) and the gather reads one word per block on the same stream; a block
whose bit is clear **returns without copying its expert's chunk**.  So a lost bitmap is not a slow path, it is
stale bytes in a layer's weights: on gfx1201 + Windows (`@DanoPTT`, issue #398) about one fresh start in four
reads zeros and the prefill is NaN from the first full `-ub 8192` ubatch.  The read-after-launch ordering is the
memory model's, and it was correct: what decided the outcome was the **allocation type** -- fine-grained never
failed (14/14 starts), `hipDeviceMallocUncached` still did (1/4), a private per-gather buffer still did (6/8), and
every global serialisation cured it while costing 6 % or more.

**Rule.**  Three.
1. **A "replaces a test, never a byte of a copy" claim is only true of the BYTES it copies; the TEST is still a
   correctness dependency.**  Such a switch has to be gated on a NON-VACUOUS census (did the optimisation run,
   and how often?) next to the text oracle, because its failure mode is the absence of work, which the text of a
   healthy run cannot show: all three arms of the gate -- fine-grained, plain device, and the per-block scan --
   read **one** text on this box, the pre-fix build included.
2. **When the platform is the variable, the memory type is a knob and must be one.**  An allocation type that
   changes visibility semantics (`hipExtMallocWithFlags(..., hipDeviceMallocFinegrained)`) belongs behind a
   kill switch with a loud fallback, so a platform whose driver refuses it says so instead of silently reverting
   to the arm that corrupts.
3. **Localise only where the allocation moves the bytes.**  The fix is HIP-wide rather than Windows-only because
   the fine-grained allocation is ordinary VRAM on gfx1201 + Linux (`hipPointerGetAttributes`:
   `hipMemoryTypeDevice`) and its access pattern is below the noise of the launch it sits in -- a
   platform-specific `#if` would have been an unverifiable branch with nothing to measure on either side.

**Numbers.**  Reporter's shape (Flash-Next GSQ-RCO IQ3_XXS, `-ncmoe 47`, `--host-experts pool` mirror, ~90k
tokens, `-b/-ub 8192`, `-np 2 --kv-unified`, cold prior): ~1/4 starts NaN from the first token after the corrupt
prefill, 14/14 with the fine-grained bitmap, byte-identical text between the fine, coarse and no-bitmap arms.  This
box, same shape, r406 (the same engine code): 4/4 visits clean, 141 of 423 gathers served by the bitmap, and the
gate's arms read `166 chars 97a8c2a4929b` three ways; the pre-fix build reads the same text and fails only the two
allocation checks (negative test).  Placement and cost on gfx1201 + Linux + ROCm 10.2: both allocation types are
`hipMemoryTypeDevice`, and the bitmap's read pattern is 4.3 / 12.7 us fine-grained against 6.6 / 24.4 us coarse on
a 920 / 6985 us launch floor (`n_split` 4 / 32).

**Why this is a § and not a TODO.**  The document's standing rule is that a green text gate is not evidence of
everything, and this is the sharpest instance so far: the arm that would have caught it (a census of the
optimisation, plus the allocation line) is orthogonal to every token the model produced.  Same class as §109's
"the claim was about the accumulation" and §110's "the claim was about which tokens the chain saw": here the claim
was about which experts the gather was allowed to skip.

**Record.**  This entry; `scripts/gate-gather-mask.sh`; `MANIFESTS.md` gate 51; `DIAGNOSTIC.md` §38;
`patches/README.md` block `0012`; `INVARIANTS.md` r407; `WORKLOG.md` 261202.008; `CONTRIBUTORS.md` (@DanoPTT);
GitHub issue #398.

## 116 (r411, block `0011`; contributor PR #396) — a graph-shape matcher is code that dies silently, and a fusion that reuses its input's memory needs its own alias rule (the general checker does not protect it, it disables it)

**Claim.**  A contributor's three gemma4 decode patches were reviewed against the current base: (1) a MoE down fold
that reads a per-expert scale through the expert ids, (2) a Q/K norm+rope pair that looks past a plain `RMS_NORM`, and
(3) three chained RMS norms as one launch.  Each was reported bit-identical, each was measured on the contributor's own
gfx1100 box, and two of them were worth real decode on RDNA4.  (1) turned out to be **dead code on this base** and its
skip path was wrong; (2) and (3) were exactly right and are now block `0011`'s.

**Rule 1 — an upstream re-expression kills a graph-shape matcher, and nothing fails.**  Patch (1) matched
`MUL_MAT_ID → [RESHAPE] → REPEAT → GET_ROWS → MUL`, which is how gemma4's `ffn_down_exps_s` reached the weighted
reduction on the contributor's r380 base.  Upstream `a38695013` moved that scale onto the **matmul operand** as a src
scale, so on the current base the graph reads `MUL_MAT_ID → MUL` and the delivery's fold already arms on all 30 layers
with `(weight scale: per-expert)`.  A patch that adds a matcher for a shape the builder no longer emits is not a
regression, it is nothing at all: it applies, compiles, costs one `if` per node, and its "903 → 813 kernels" claim is
about a tree that no longer exists.  The instrument that decides this class is the **existing census**, read on the
current base, before reading the patch's argument — and the same reading also caught the patch's own skip bug (it
returned one node where `REPEAT` + `GET_ROWS` needs two, so `GET_ROWS` still launched over a buffer the skipped
`REPEAT` never wrote).  Generalised: **a matcher's claim is a claim about a graph shape, so it is judged against the
current graph, and a patch carrying its own kernel counts is not evidence about the tree you are shipping.**

**Rule 2 — bit-identical is a reason to gate harder, not less.**  Both shipped matchers are exact: same-seed greedy
text identical on five models and four configurations, `llama-perplexity` identical to every printed digit, and the
prefill-logit exact-fallback A/B reads **0.000000 / 100.000 %** on both `-sm layer` and `-sm tensor`.  Which also means
every text-based gate is blind to them: on a build where they never fire, the whole ladder is green.  So the census is
the claim, and the gate asserts it: `GGML_CUDA_QK_PAIR_CENSUS` reads 30/30 arms by default and **0** on the kill
switch, `GGML_CUDA_FUSE_NORM3_CENSUS` reads 30/30 layers in **both** graph classes (`graph=single` decode,
`graph=multi` verify/prefill) and 0 off, and the `skip_plain=1` arm is reached deliberately with `GGML_CUDA_QK_ROTATE=0`
because with the rotation on the plain norm has already moved and that path would otherwise never be exercised.

**Rule 3 — an input-reuse alias rule is part of a fusion's contract.**  `rms_norm3_f32` writes into its first norm's
input on gemma4 in **every** graph (`dst == a`, 30/30 at every ubatch width), because the allocator hands `l_out-N` the
buffer the first norm read.  The delivery's standard
`ggml_cuda_check_fusion_memory_ranges()` refuses any overlap, so a re-base that "simplifies" this matcher to use it
would not make it unsafe — it would make it **never fire**, with no gate failing and no text moving (the pre-r411
four-launch path is bit-identical).  The rule itself is narrow on purpose: `dst` may BE `a`, or `b`, or `r` exactly,
never a partial overlap, never the weights or the layer scale, and it is safe only because every read of those operands
completes before the first write (a `block_reduce` + `__syncthreads` between them) and each block owns its row.
Generalised: **when a fusion's answer is "write over the input", the safety argument and the matcher's acceptance
window are the same object, so both ship as code and both are gated.**

**Numbers** (r411, gfx1201 unless stated): tg128 **+12.1 %** on gemma4-26B-A4B Q8_0 (3-device `-sm layer`, rotated
`-r 5` order; both kill switches off 63.31/63.62 → 71.54/70.92), pp512 +3.7 %, per-patch +7.3 % (pair) and +8.3 %
(norms); **+5.3 %** tg128 on gfx1100 (26B-A4B-QAT Q4_K_XL), +5–6 % under `draft-mtp`, neutral on gfx1151; kernel
dispatches 33,376 → 27,997 over a 6-token prompt + 64 decode tokens (the norm3 chain is exactly 3 launches per layer
per graph); prefill-logit KLD 0.000000 / 100.000 % on both splits; no GPU faults.

**Record.**  This entry; `scripts/gate-gemma4-decode-fusions.sh`; `MANIFESTS.md` gate 52; `DIAGNOSTIC.md` §39;
`patches/README.md` block `0011`; `INVARIANTS.md` r411; `WORKLOG.md` 261202.017; `CONTRIBUTORS.md` (@briansp2020);
`benchmarks/2026-12-02-gemma4-decode-fusions.md`; contributor PR #396.

## 117 (r417, block `0012`; `TODO` #423) — arming a rollback depth must not move the model's own logits, and a reader of a cache row the same pass stores into must read a copy

**Claim.**  In the r417 tree *and* the r416 tree, a delta-net/hybrid model's own row-0 logits moved when a rollback
depth was armed (`n_rs_seq = 0 -> 1`): worst maxdiff **6.40** (flat) / **3.81** (4348 boundary) on
`Qwen3.5-4B-Q8_0` from `test-logits-width-probe RS=from_w`, while every depth `1..7` agreed with every other and the
unarmed arm was perfectly pure (worst **0** at widths 1..8).  `scripts/gate-spec-gdn-split.sh` failed its HARD
cross-arm text check one level up (`plain=02c3e328c0ca`, `mtp=c424371538fc`, `ngram-narrow=080a9e2bd815`,
`ngram-default=1897791fa27f`, one prefill tail).  The r417 release was held rather than tagged with a red gate.  **The introduction point is not bisected:**
gate 10's r282 record reads PASS with all four texts identical, so it landed between r282 and r416; the conv
fusion is the prime suspect (it is what makes the two arms take different conv chains, and the fused kernel is
the one that orders its read before its write), but that is a hypothesis, not a measurement.

**Rule 1 — a rollback depth is not part of the model's math** (invariant 1/2, §27, §88, restated as a bound on the
*arming boundary*, not on the draft width): the plain and armed arms must be **bit-identical** for the same state.  A
fix is never "pin `n_rs_seq = 0` when no speculator is used", and never "the replay engine is a different arithmetic
order": both arms run the same kernels on the same values, which is also what the replay kernel's own comment says.

**Rule 2 — a reader of the recurrent cache row that the same pass stores into must read a COPY.**  `build_rs`'s
`from_cache` form returns a **live view of the cache row** and says so on the declaration: *"the returned states can be
a view of the cache, so callers must ... expand every reader of the returned tensor before the store into s"*.  A
graph builder that returns before its reader is built cannot honour that order, so it must pass `gathered = true` —
the copy — exactly as the pending k/v/g/beta gathers in `build_recurrent_attn_replay` already did.  The unarmed path is
safe **by construction** (its store's source is `conv_input`, so the store depends on the window's materialisation),
and a fusion that does the read and the write in one kernel is safe by its own order; the replay path's
`n_from_w == 0` fast path — the committed-prefill case, where the tail is a bare view of `x` — removed the only
dependency that ordered the store after the window gather.

**Mechanism (why it looked like a 0-vs-≥1 boundary and why it hid).**  `build_conv_state_replay` reads the conv history
through `build_rs(...)`, then stores the new window into the same row *in the same pass*.  With `keep=true` the stored
columns `0..n_conv-1` still hold the OLD window, so the aliasing is invisible; with `keep=false` and
`n_seq_tokens >= n_conv` they hold the last three tokens of `x`, and the conv convolves **its own output window**.  A
`keep=true` prefill is therefore bit-perfect, a committed prefill is not, and a 1-token or 2-token prefill
(`n_from_w != 0`, the concat branch) restores the dependency and is pure — which is why the boundary read as
`0 vs >= 1` and why the depth did not matter.  `SSMDUMP` on the conv input named it exactly: armed `c0` window
`[-0.07720416 -0.7061971 -0.0440487 | 0.09537488 ...]` = `x[5],x[6],x[7]`, unarmed `[0 0 0 | 0.09537488 ...]`.
The kernel census had already said which family it was *not* (`gdn_conv_direct_kernel` vs
`ssm_conv_long_token_f32` + `concat_transposed_src1_dim0` + `cpy_scalar_transpose`), and the conv fusion was proved
**bit-identical** by `GGML_CUDA_DISABLE_CONV_FUSION=1` in both arms (the switch moves no hash).

**Numbers** (gfx1201 unless stated).  Probe `RS=0`, `RS=1`, `RS=from_w`: `width_purity=PASS (worst maxdiff 0)` at
P=1/8/32/1024 and at the 256-cell boundary (before: 6.65 flat / 10.48 boundary at P=1024; `RS=1` also showed a third,
width-dependent answer for `W > depth+1`, which this fix also removes).  `gate-spec-gdn-split.sh` **PASS** on the
Unsloth Q8_0 *and* the Bartowski Q8_0: one tail (16), and `plain == mtp == ngram-narrow == ngram-default` —
`02c3e328c0ca` / `90476b7aec22`, **the plain arms unchanged**, so the fix moved the armed arms onto the unarmed
reference and no text reference moved.  `test-backend-ops -o GATED_DELTA_NET` 112/112 (gfx1201 and gfx1100);
`test-recurrent-state-depth` Phase B/C pass and Phase A's pre-existing failures are unchanged (gfx1201 64, band
boundary `n_rs_seq >= 8`).  Prefill-logit KLD **0.000000 / 100.000 %**.  Adaptive MTP at the **`n_max 7`** purity
ceiling, 4 axes, dense 27B Q8_0, 3-device `-sm tensor`, `-n 3000`: byte-identical on every axis
(`5ae5f7fc9846` / `d6be36a440d0` / `7c7bdb51a486` / `a87c4318b649`) at 37.1 -> 69.1, 36.7 -> 101.5, 36.9 -> 114.4,
37.1 -> 138.2 t/s.  MoE hybrid (qwen35moe 35B-A3B Q8_0): PASS both arms.

**Second and third arches.**  gfx1100 (fingon): the defect **reproduces** without the fix (`RS=from_w` FAIL) and
**PASSes** with it (worst 0); `plain == draft-mtp n_max 7` byte-identical (`acbdff298230`), 85.5 -> 147.1 t/s,
acceptance 0.550 (pos-1 0.858).  gfx1151 (halo): the fix is inert there because a **separate, pre-existing** defect
fails the *unarmed* arm — `RS=0` reads `W=1..6` against `W=7..8` (worst **1.011**), byte-identical on the r415 tree and
unchanged by the fix, so a verify batch legitimately diverges from plain decode on that arch (`TODO` #424).  The
arming boundary itself is pure on gfx1151 (`RS=0` and `RS=from_w` read the same row-0 hashes, `8c5c39977d86c9ea` /
`e68aceb74b6dcc31`), and decode is healthy (42.5 -> 75.9 t/s, acceptance 0.511).

**Record.**  This entry; `archive/work/gdn-arming-boundary/README.md`; `INVARIANTS.md` r417 (cont.); `WORKLOG.md` 261203.008;
`patches/README.md` block `0012`; `TODO` #423 (closed) and #424 (the gfx1151 width defect it uncovered);
`MANIFESTS.md` gate 10 (`gate-spec-gdn-split.sh`).

## 118 (r419, block `0003`; `TODO` #424) — the decode/verify band is a FAMILY contract: an arch's dense MMVQ gate may not stop below `MMVQ_MAX_BATCH_SIZE`, because where that boundary sits IS the arithmetic

**Claim.**  On gfx1151 (RDNA3_5, Radeon 8060S) an **unarmed** decode's own row-0 logits depended on how many tokens
shared the batch: `test-logits-width-probe RS=0` read `8c5c39977d86c9ea` for `W = 1..6` and `e68aceb74b6dcc31` for
`W = 7..8` (worst maxdiff **1.01122** at P=1024; **0.188655** at the 256-cell boundary P=1276) on
`Qwen3.5-4B-Q8_0`, and on *every* Q8_0 model tried (dense 27B **2.5443**; MoE 35B-A3B **0.796055**).  It was not a
kernel: it was one **upstream** row in `ggml_cuda_should_use_mmvq()` — `if (GGML_CUDA_CC_IS_RDNA3_5(cc)) { switch
(type) { case GGML_TYPE_Q8_0: return ne11 <= 6; ... } }`, upstream `c7518dbec` (PR #32308, "tuned on Radeon
8060S") — present in the release base, so a Q8_0 dense weight ran `mul_mat_vec_q` at 1..6 columns and `mul_mat_q`
from 7.  gfx1201 and gfx1100 have no such row (they return `ne11 <= MMVQ_MAX_BATCH_SIZE` = 8), which is exactly why
those two arches read **0** at every width.  The suspected families (the GDN launcher's `num_warps`/`nsm` shrink,
the FA tile band, the MoE/SSM gate-beta fusions, the per-arch dispatch tables) were all wrong: the 6-vs-7 boundary
was a literal `<= 6`.

**Rule.**  **The decode/verify band (`W = 1..MMVQ_MAX_BATCH_SIZE`) must resolve to ONE matmul family.**  A per-arch
gate below `MMVQ_MAX_BATCH_SIZE` puts `mul_mat_vec_q` and `mul_mat_q` on two sides of a width, and they are different
K-split accumulation orders, so a row's logits move with the batch width.  That breaks **invariant 1 at the base
configuration** — no speculator, no rollback depth — and its two consequences are the visible symptoms: the
speculator's `plain == draft-mtp` guarantee (`n_max <= 7`) does not hold, and `test-recurrent-state-depth` Phase A's
pass boundary drops by the same two widths.  A **throughput tuning may never live in where the family boundary
falls**; it goes in a band-*uniform* knob (`nwarps`, or `rows_per_block`, a row-block decomposition that leaves each
row's accumulation alone — §10/§11/§19/§24/§25).  Corollary: a band predicate is the one place a re-base can import
a purity defect with no local diff to review, so an arch whose gate row is narrower than the band is a **release
gate** question on that arch (`test-logits-width-probe RS=0`), not a tuning detail.

**Numbers** (gfx1151, ROCm 10.2, box idle; one build, the two library variants differ only in that one predicate, so
every A/B below is same-binary):

| arm | probe, 4B Q8_0 (P=1024 flat / boundary) | 27B Q8_0 | 35B-A3B Q8_0 | Phase A pass band |
|---|---|---|---|---|
| pre-fix (`ne11 <= 6`) | FAIL 1.01122 / 0.188655 | FAIL 2.5443 / 0.205616 | FAIL 0.796055 / 0.532269 | `n_rs_seq` 1..5 (92 failures) |
| fixed (`<= MMVQ_MAX_BATCH_SIZE`) | **PASS 0 / 0** | **PASS 0 / 0** | **PASS 0 / 0** | **1..7** (80 failures, fails from 8 = the other arches) |

The fix passes at P=8, 32, 1024 and 3584 (flat **and** boundary) on the 4B, with one row-0 hash per arm (e.g. flat
P=1024 `8c5c39977d86c9ea` at every `W`), and Phase B/C stay green.  Text (4B, `prompts/prose-rdna-boosts.txt`,
`-n 512`, seed 42, temp 0): `plain` **`2d33de66e433`** in both arms (3/3 runs, 42.5 t/s); `draft-mtp --spec-draft-n-max
7` **`671a41dea0f2`** (3/3, 75.9 t/s) pre-fix -> **`2d33de66e433`** (3/3, **77.5 t/s**) fixed, i.e. the speculator now
reproduces the model's own greedy text and is **2.1 % faster** for it.  `scripts/gate-spec-purity.sh --devices 0`
(1 device, 4B): **PASS** on the fix — both manifests and all eight four-axis arms `plain == draft`, the probe PASS at
`KV=q8_0` and `KV=bf16` — and **FAIL** on the pre-fix build (its probe arms diverge 0.187648 / 0.221047 and the text
arms differ), so the gate's arms are not vacuous on this box.  `test-backend-ops -o MUL_MAT -p type_a=q8_0`
**124/124** against the CPU reference.

**The row it removes was also a pessimisation on this tree** (so nothing is traded away for the purity): MUL_MAT
`type_a=q8_0 m=4096 k=14336 n=8` (the width the upstream row was tuned at, op level, 3 interleaved reps)
**303.23 / 303.72 / 303.70 -> 286.15 / 286.18 / 286.47 us** (**-5.7 %**); `llama-bench` on the 4B **pp7**
258.58 -> **276.37** t/s (**+6.9 %**), **pp8** 293.70 -> **312.86** (**+6.5 %**), **tg128** 44.32 -> 44.32
(unchanged, `W = 1` takes MMVQ either way); `llama-batched-bench -npp 512 -ntg 128` **B=8** TG 250.71 -> **266.43**
t/s (**+6.3 %**) with **B=1** (43.21 / 43.22) and **B=4** (153.95 / 153.98) unmoved.  The upstream tuning's premise
does not hold on the delivery's tree: this block's own `MMVQ_PARAMETERS_RDNA3_5` Q8_0 policy (`nwarps = 2` for the
whole band) is a different launch from the one the row was measured against, so MMVQ wins at 7..8 columns.

**Reachability, not a measurement.**  The changed branch is entered only under `GGML_CUDA_CC_IS_RDNA3_5(cc)`; gfx1201
(RDNA4) and gfx1100 (RDNA3_0) never evaluate it and their dispatch result is unchanged (`ne11 <= MMVQ_MAX_BATCH_SIZE`
before and after), so their probe and MTP four-axis texts **cannot** move — a compile-time-guarded branch, not a shared
predicate.  Both boxes were busy elsewhere in the closing session, and the maintainer's ruling (2026-12-03) is that the
guard is trusted on its own record rather than re-measured per change, so no gfx1201/gfx1100 arm is owed for it.

**Record.**  This entry; `archive/work/gfx1151-width-purity/README.md`; `INVARIANTS.md` r418; `WORKLOG.md` 261203.010;
`patches/README.md` block `0003`; `TODO` #424 (closed); `scripts/gate-spec-purity.sh` (its probe + text arms are the
gate, and they run on a 1-device gfx1151 with `--devices 0`); `benchmarks/` — the arm is small enough that its tables
are in this entry (the numbers above are the record).

## 119 (r455, block `0012`; issue #433 follow-up) — a weight TYPE is a fusion ADMISSION key, so the quantizer's floor for that type is a quality decision, and the FILE is the oracle

**Claim.**  A fusion can be bit-identical to its chain and still be worth a quantizer rule, because the fusion's
admission may depend on the WEIGHT TYPE a file ships.  The qwen4exp hyper-connection fused paths take Q8_0 or float
hc weights; a stock K/IQ quant of Qwen4-35B-A3B writes those 168 matrices at the quant's K type, so all 80 trunk
mixers silently run the unfused chain.  The weights are 0.3-0.6 % of the params and the KL difference is much larger
than the size cost, so "the file is a valid Q4_K_M" is not the same as "the file is the best Q4_K_M this tree can
produce".

**Rule.**  When a fusion's admission keys on a weight type, keep that weight class at the admitted type in the
quantizer (a floor; float targets unchanged; `--pure`/`--tensor-type` bypass), default-on.  The oracle is the
produced FILE, never a text arm: the fused path reproduces its chain bit for bit, so the decision is invisible to
every greedy-text gate.  The two arms are the fusion's own CENSUS on the produced file and a KLD comparison of two
files that differ only in that type.

**Numbers.**  Qwen4-35B-A3B Q4_K_M from the Q8_0 source, hc types the only difference: mean KLD 0.389487 → 0.090726
(−77 %), same-top-p 75.294 → 87.098 %, size +0.46 %; tg128 97.97 → 111.24 on 2× gfx1201 `-sm tensor` and 113.54 →
139.48 on gfx1100; census silent → `lowrank256-rows8`.  Full table and methodology:
`benchmarks/2026-12-08-qwen4exp-hc-q8-floor.md`.

**Record.**  This entry; `INVARIANTS.md` r455; `WORKLOG.md` 261208.003; `patches/README.md` block `0012` (and the
mechanism side in block `0010`); `scripts/gate-hc-fusions.sh`.

## 120 (r456, block `0004`; contributor PR #457) — a kernel FAMILY switch needs a point that REACHES it and a same-kernel control, and its fallback is not evidence

**Claim.**  A prefill kernel family (VEC -> packed WMMA) changes the reduction order and the input precision, so its
divergence is tuning, not a defect -- but three things make the naive measurement worthless: (a) the *fallback* path
is bit-correct by construction, so "it fell back and the text matched" measures nothing; (b) a dispatch that needs a
depth (gfx1201's QSA dense shortcut attends dense below `top_k + ratio - 1` = 2051 cells) reads **0.000000** at a
short point on both arms, i.e. the kernel was never executed; (c) the point's own same-kernel noise can exceed the
switch's divergence.  So: an **op-level** oracle at the model's own shape, a point that reaches the kernel, and a
same-kernel reordering control on the fallback arm.

**Rule.**  A new kernel family (or a new row map / packed type inside one) ships only with (1) an op case at the
shape the model builds -- for `qsa3`, `test-backend-ops -o FLASH_ATTN_QSA` with the packed views attached, one case
per `GQA` ratio the model set uses and per pack type; (2) `gate-prefill-logits.sh --family-switch` at a point with
`n_kv` past the dense-shortcut threshold; (3) the control arm reported beside the candidate.  A text hash is not an
oracle for the fallback *or* the family: the fallback is correct by construction and the family is rounding.

**Numbers.**  Qwen4-35B-A3B Q8_0, 2-3x R9700, ctx 8192/chunks 10 (wikitext, base PPL 5.79): candidate (qsa3, GQA=8,
F16 pack) **0.012641 / 95.519 %**, same-kernel control (`GGML_CUDA_QSA3=0`, `-ub 256`) **0.014361 / 95.145 %** --
absolute limits (0.005 / 98 %) missed, candidate no worse than the control.  At `--ctx 512` the same A/B reads
0.000000 / 100.000 % (vacuous: the dense shortcut).  Op matrix **29/29** (26 existing + 3 `GQA=8` cases, packed F16
128/192 and BF16 192, plus the unpacked control).  Wikitext PPL 5.7876 (VEC) -> 5.7917 (qsa3), inside the +-0.071
standard error; a 294k-token needle retrieves its code on both arms.  Throughput: 294k prefill 4238.3 vs 3725.8 t/s
(+13.8 %), 16k `-sm tensor` 4099.5 -> 4541.1 (+10.7 %).  Record: `benchmarks/2026-12-08-pr457-review.md`,
`WORKLOG.md` 261208.006, `TODO` #458.

## 121 (r483, block `0003`; contributor PR #476) — a ROUTE into another library is a family switch that depends on the LIBRARY's line, so its win is a measurement of that line and its A/B must reach the route's own width

**Claim.**  Routing a quantized GEMM away from the delivery's own kernel (here: dense `Q4_K`/`Q6_K` at `ne11 >= 1536`
from MMQ to a one-shot BF16 dequantize + hipBLASLt) is a **family switch**: the reduction order changes and so does the
input precision, so the prefill logits move and a text hash is the wrong oracle.  Two further properties make it
unlike the switches in §120.  (a) Its size belongs to the *external library's* line, not to the delivery: the same
patch measures **+29..30 %** on this box for `Q6_K` and **+2.2..2.4 %** for `Q4_K`, against the submitter's +40.5 % and
+17.1 % on Windows / ROCm 10.0, because hipBLASLt's BF16 GEMM on this line tops out where the delivery's own `Q4_K`
MMQ already is.  A route claim is therefore never carried over from the reporter's platform, and "the same patch" is
not "the same win".  (b) It has a **width**, so a KLD point run at the tool's default ubatch reads `0.000000` on both
arms: the route was never executed.

**Rule.**  A route into another library ships with (1) the win measured **on the delivery's own line, per weight
type** (a type-gated route can be a large win on one type and a wash on the next — say which is which, never the
best number alone); (2) a **kill switch that reaches every site** the route touches: where the routing decision and a
secondary decision (the cuBLAS compute type) must agree, they read ONE predicate, or the switch restores the old
kernel while the other site keeps the new precision and the A/B is not the old arithmetic; (3) the **crossovers** that
justify the width floor, measured by lowering the floor (below it the route must LOSE, or the floor is arbitrary);
(4) `gate-prefill-logits.sh --family-switch --ab <kill switch>` at a point whose ubatch **reaches** the route; and
(5) a decode-band pass (`test-logits-width-probe RS=0`) even though the route is width-gated, because "it cannot be
reached" is exactly the claim a routing change puts at risk.

**Numbers.**  gfx1201 / ROCm 10.2, one R9700, interleaved rounds, `-fa 1`, `GGML_CUDA_RDNA4_CUBLAS_KQUANT=0` as the
fallback arm.  Win: 27B Q6_K **+21 % pp1536, +29 % pp2048, +30 % pp3072/4096**, and **+29.6 % / +20.3 %** at 2 and 3
devices `-sm tensor` pp2048; 27B UD-Q4_K_M **+2.4 % pp2048, +2.2 % pp4096, +0.4 % pp1536**; 35B-A3B Q4_K_M
−0.5..−0.3 % (neutral); Gemma4-12B Q4_K_XL neutral; decode flat everywhere (tg64 within ±0.1 % on every split).  The
BF16 compute type alone (the route's second half) is **+4.0 %** over F16 (1460/1444 vs 1401/1392 t/s at pp2048).
Crossover, floor lowered to 128 for the probe and not shipped: `Q4_K` `-24 / -15 / -9 / -5 %` at 128 / 256 / 512 /
1024 and ±0 at 1536; `Q6_K` `-7 %` at 512, `+4.5 %` at 1024, `+21 %` at 1536 → a shared 1536 floor.  KLD at
`--ctx 2048 --chunks 3 --ub 2048` (wikitext, base PPL 6.2215): candidate **0.000486 / 99.022 %** against the MMQ
base, same-kernel ubatch control **0.000392 / 99.316 %** — inside the absolute limits (0.005 / 98 %), i.e. this
switch's divergence is the *point's* noise, not a defect; digit-identical over three fresh processes, so no hipBLASLt
solution lottery on this line for these shapes.  Greedy text identical route-on vs route-off at `-ub 512` **and**
`-ub 2048` (193 chars, `b98cbc2b089e`), `test-logits-width-probe RS=0` worst maxdiff **0** at P = 1024 / 4096 with the
route engaged, `test-backend-ops -o MUL_MAT` **159/159** (q4_K) and **86/86** (q6_K).  Record: `WORKLOG.md` 261211.008,
`archive/work/rdna4-cublas-kquant-r476/README.md`, switch `DIAGNOSTIC.md` §54.

## 122 (r491, blocks `0011`/`0012`) — a fused two-destination arm owes the `-1` slot its zero, and "no test can select this arm" is a claim about the TEST, not the arm

**Claim.**  `ggml_mul_mat_id`'s contract is "an id of -1 skips the slot: `c[:,e,t]` is set to zero".  The helper that
builds a routed matmul's compaction (`ggml_cuda_launch_mm_ids_helper`) is also where that zero is written — in
"zeroing" blocks the launch already starts — and it writes ONE destination.  The delivery's routed pair fusion
(`ggml_cuda_mul_mat_q_pair_try_fuse`: gate+up as one MMQ launch) has two, so it passed no dst at all, justified by two
facts: no graph in this tree emits `-1`, and a test can never select the pair fusion.  The second was false.

**Rule.**  (1) A fused arm that writes a routed matmul's destination owes the skipped-slot zero for **every**
destination it writes.  One unwritten destination is uninitialised compute memory, which reads back as a **NaN** — not
as a slightly wrong number — and it is the §116 class (a bit-identical-looking arm whose result depends on which
fusion a layout allowed) with a crash-shaped face.  (2) An unreachability argument needs the instrument that would
see it: `-o MUL_MAT_FUSION` builds its own graph and runs the whole graph through the dispatcher, so "no test can
select it" is a claim to check against the test matrix, never to reason about from the model set.  (3) The companion
half — a bit-identical fusion's census is its claim — is §116; here the census (`GGML_CUDA_FUSE_TRACE`, the
`FUSE_TRACE PAIR_SCALE …` line from the launch, silent under `GGML_CUDA_MMVQ_SCALE_FOLD=0`) grades the scale threading
that ships beside this fix.

**Numbers.**  The r490 tree reads `test-backend-ops -o MUL_MAT_FUSION` **1954/1955**, one case failing with
`[MUL] NaN at index 0`; `GGML_PAIR_ROUTED_OFF=1` (the arm off) reads **1955/1955**, and `GGML_CUDA_DISABLE_FUSION=1`
reads 161/161 on the `q4_K` slice — i.e. the arm, not the plain path.  The row is
`type=q4_K, use_id=1, n_used=8, b=1, skip=1` (17 tokens, above the MMVQ band, so the pair fusion is the arm it
selects).  With the helper taking a second destination (`dst2`, zeroed in the same launch, nothing written when no
`-1` is present): **1955/1955**, `MUL_MAT` 2998/2998, `MUL_MAT_ID` 1515/1515.

Record: `WORKLOG.md` 261211.021, `INVARIANTS.md` r491 items 3-4, `DIAGNOSTIC.md` §40, `MANIFESTS.md` gate-table row
`0011`.

## 123 (r514, blocks `0003`/`0010`/`0012`; contributor PR #516; **exact default-on at r564**) — the fused hc mixer for a Q6_K up weight is exact and default-on; its r514 numeric arm was superseded at r564

**Claim.**  Qwen4-35B-A3B `UD-IQ4_XS` stores `hc_attn_up` / `hc_ffn_up` as Q6_K beside a Q8_0 down/inject.  The r514
fused hc mixer took that pair at low rank 256 with its own arithmetic and measured mean KLD 0.022543 / 93.817 %
(gfx1201), 0.023572 / 93.836 % (gfx1100), 0.023945 / 93.824 % (gfx1151) against stock r513 at `ub = 8` -- over the
0.005 / 98.0 % limits, the same class as the shipped Q8_0 mixer's 0.0226 / 93.9 %.  The r564 resolution (correctness
audit A1) replaced that arithmetic with a path that **replays the unfused chain bit for bit** and kept the mixer
default ON; `LLAMA_HC_MIX_Q6K=0` remains the exact chain fallback.  Separately, the RDNA3_0 dense Q6_K short-K mmvq
block (block `0003`) is bit-identical at every width.

**Rule.**  (1) **A fused mixer is either bit-identical to its chain or it is a numeric arm.**  A path that replays the
chain may be default-on with a kill-switch (the r564/r567 rule); a path that is its own arithmetic moves the class's
default logits and must be recorded as an over-limit numeric arm/re-baseline (the r514 rule).  The r564 exact Q6_K
path fixes the Q8_0 down dots' per-arch `mul_mat_vec_q_ksplit` split/reduction, the Q6_K up dot entry point
(`vec_dot_q6_K_q8_1` on RDNA3_5/generic/VDR1, `_vdr2` on RDNA3_0/RDNA4) and the collapse contraction (r566/A3).  The
r567 exact Q8_0-up path shares the down/inject ksplit kernel (`hc_mix_down_dots_exact<NT,NW,BPR>` with the chain's
per-arch nwarps RDNA4 long-K 1 / short-K 8, RDNA3_5 2, RDNA3_0 8, BPR 256/320 unroll, hoisted weight block, w_up L2
prefetch, optional per-group `y_v` finisher) and adds `hc_mix_up_collapse_q8_exact<NT,QV,Q6K,BPR>` with the chain's
BPR 8/10 up butterfly (`x[a] = d[a] + (a<2 ? d[8+a] : 0)` at BPR 10) and the non-contracted collapse.
(2) **The exactness gate has four oracles**: full reaching-point (`UD-IQ4_XS`, `-c 512 -b 512 -ub 8 --chunks 64`)
mean KLD **0.000000 / 100.000 %** default vs `LLAMA_HC_MIX_Q6K=0` on gfx1201, gfx1100 and gfx1151 (both arms against
the chain base); greedy 256-token text identical on all three; width probe W=1..8 PASS maxdiff **0** with default and
off logs identical; and the `gate-hc-fusions.sh` census non-vacuous (default prints a `w_up=q6_K` `lowrank256-rows8`
line, `LLAMA_HC_MIX_Q6K=0` prints no Q6_K line).  (3) **The verification gate is not the canonical one**: the
dense-27B `gate-prefill-logits.sh` point has no qwen4exp hc mixer and reads 0.000017 / 99.922 %; the reaching point is
the ub <= 8 Q6_K-hc one.  (4) **A shared op constructor that admits a new type pair owes the CPU reference and the op
oracle**: `ggml_hc_mix`'s constructor is shared, the CPU `ggml-cpu/ops.cpp` has the Q6_K-up branch, and
`test-backend-ops -o HC_MIX` / `-o HC_COMBINE_MIX` carry Q6_K-up cases at `nt = 1..8` (23/23 per backend on gfx1201
and both gfx11 boxes).  (5) **The two halves have separate kill switches**: `LLAMA_HC_MIX_Q6K` (default-on exact
fused path; `=0` chain) and `GGML_CUDA_MMVQ_RDNA3_Q6K_SHORT_K` (the 8-warp block).  (6) The collapse's DSV4_HC_PRE
emulation was carried as a finding for audit A3 at r564; **r566 resolved it** by making `dsv4_hc_pre` /
`dsv4_hc_pre_f32_vec4` / `dsv4_hc_post` / `dsv4_hc_post_rms_f32` use explicit RN mul/add and removing
`ggml_hc_mix_set_dsv4_pre`, so `LLAMA_FUSED_DSV4_HC_PRE=1` and `=0` are bit-identical on every reaching class/split.

**Numbers (r564 exact default-on; tree `5ac4c796127e9cc16e07a71a816d18047348e6e1`, derived tip `4974c59d0`).**

| arch / box | default vs chain | `LLAMA_HC_MIX_Q6K=0` vs chain | greedy 256 (default == off) | width probe W=1..8 | tg128 default vs off |
|---|---:|---:|---|---|---:|
| gfx1201 (3× R9700) | **0.000000 / 100.000 %** | **0.000000 / 100.000 %** | 1064 chars `8e1cc9de1f6b` | PASS maxdiff 0 | **110.65/110.54 vs 76.77/76.02 (+44.8 %)** |
| gfx1100 (`fingon`) | **-0.000000 / 100.000 %** | **-0.000000 / 100.000 %** | 1140 chars `1c3534fdf5f4` | PASS maxdiff 0 | **144.85/145.63 vs 112.95/112.45 (+28.8 %)** |
| gfx1151 (`halo`) | **-0.000000 / 100.000 %** | **-0.000000 / 100.000 %** | 1186 chars `c3cd95203ee5` | PASS maxdiff 0 | **59.15/59.16 vs 55.93/55.92 (+5.8 %)** |

The exact path recovers the r514 speed: local gfx1201 110.6 tg128 against the old divergent kernel's ~111.6 (about
-0.9 %), versus the ~30-45 % loss of a default-off revert; pp128 is flat on all three boxes.  On halo the default
`DSV4_HC_PRE=1` matched the chain pre1 exactly at r564; the pre0-vs-pre1 difference was the pre-existing A3 numeric
arm, resolved at r566 (now 0.000000 / 100.000 % between both arms).
`gate-hc-fusions.sh` PASS on gfx1201 (`464 1dc9d7654a91`), gfx1100 (`462 dd4b8b6abb62`) and gfx1151
(`442 121688d4cf5f`); canonical prefill-logit 0.000017 / 99.922 %; `check-shlib-symbols.sh` 16/16;
`check-gen-docs.sh` OK; GPU journal clean; `validate-set.sh` PASS.

**Historical r514 numeric-arm numbers (superseded at r564).**  `UD-IQ4_XS`, stock r513 vs r514 default,
`llama-perplexity -c 512 -b 512 -ub 8 --chunks 64`: gfx1201 0.022543 / 93.817 % (PPL 7.1738 -> 7.2054), gfx1100
0.023572 / 93.836 % (7.2054 -> 7.1888), gfx1151 0.023945 / 93.824 % (7.1932 -> 7.1863); the `=0` arm read
-0.000000 / 100.000 % on all three.  Full r514 record: `benchmarks/2026-12-14-hc-mix-q6k-up.md`.

Record: `WORKLOG.md` 261214.001 and 261218.027; `INVARIANTS.md` r514/r564; `DIAGNOSTIC.md` §59;
`benchmarks/2026-12-18-hc-mix-q6k-exact.md`; `archive/work/correctness-audit-2026-12-15/RESOLUTION-A1.md`;
`archive/work/hc-mix-q6k-r512/`.

## 124 (r568, block `0006`, correctness audit A6) — a bit-exact BF16 dense GEMM must replay the pinned FMA order; WMMA tree accumulation is a numeric arm, and its exact emulation wastes 16x

**Claim.**  Under `ROCBLAS_USE_HIPBLASLT=0` on RDNA4, rocBLAS/TensileLite serves qwen4exp's BF16 dense GEMMs with
`MT64x32x8_SE_AMAS2...GSU1` (FP32 FMA on widened BF16 operands, per-M-tile cyclic StaggerU DepthU=8 blocks,
sequential `fmaf`) or `MT128x32x16_SE_AMAS0...GSU3` + `PostGSU3` (16-K blocks dealt to 3 partials by `block % 3`,
`(p0+p1)+p2`).  MMB's previous BF16 WMMA/tiny path was a different summation order and read 0.011824 / 96.638 %
against the pinned stock chain on Flash-Next GSQ-RCO-IQ3_S; every non-bit-identical variant tried (rotated WMMA
0.013540 / 96.565 %, `v_dot2_f32_bf16` 0.012987 / 96.597 %) also failed the 0.005 / 98.0 % limits.  The r568
fix replaces the default pinned path with exact-order FP32-FMA kernels and keeps the old divergent path behind
`GGML_CUDA_MMB_BF16_LEGACY=1`.

**Rule.**  (1) **Replay the pinned chain's FMA order when claiming an exact fast path** — widening BF16 to FP32
is exact, so the only variable is summation order; a WMMA/tensor-core 16-term dot is a different association and
is a numeric arm, never a default.  (2) **Measure the kernel selection boundary, including the N/T window**: the
sweep gives `T<=64` declined to stock, `M>64` GSU1, `M==64 && T<128` GSU1, `M<=64` otherwise `K>=768` GSU3 /
`K<768` GSU1; `M<=64 -> GSU3` alone is wrong for `M=64, T=65..127` and `K<768`.  (3) **The bit-identical oracle is
the `.kld` bytes plus KLD**: the candidate `.kld` is byte-identical to the pinned stock base and to the
stock-vs-stock control (sha256 `9c06af09...`); 99.992 % same-top-p with 0.000000 KLD is the gate's uint16 base
quantization top-tie artifact, not a divergence.  (4) **An exact WMMA emulation is not an escape**: it requires
one product per 16-K lane (16x waste) and is ~13x slower than scalar FMA because WMMA is only 1.23x faster
end-to-end here; report the ceiling and stop, do not churn on ~0.013 variants.  (5) **The exact FMA kernel's
ceiling is the widen-ALU/FMA ratio (1:4 -> ~80 % of the measured 12.9 TMAC/s FP32 peak); the 8x8 64-acc tile
reaches 63-70 % and is 1.27-1.75x faster than pinned rocBLAS on model shapes, all `diff=0`.  (6) **A faster
lossy alternative behind an opt-in is announced, not silent**: the load-time stderr `warn:` hint names
`GGML_CUDA_MMB_BF16_LEGACY=1`, the measured benefit and the KLD cost when the exact default is active, and is
silent once the operator has chosen an arm or on gfx11; write it to stderr because `llama-cli`'s default
verbosity filters library WARN.

**Numbers.**  Pinned base `r336-pinned-stock.kld` (PPL 2.7322, sha256 `9c06af09...`): default **0.000000 /
99.992 % PASS**, `.kld` byte-identical; hipBLASLt-on **0.000000 / 100.000 % PASS**; legacy `=1` 0.011824 /
96.638 %, `LEGACY+TINY_M_BF16=0` 0.012710 / 96.817 %, `LEGACY+TINY_BF16_XH=0` 0.012474 / 96.760 %; census 0
hipBLASLt-on / 160 pinned exact lines (80 gsu1 + 80 gsu3) / 0 pinned `BF16_DENSE=0` / 0 exact + 80 old pinned
legacy; greedy all arms `638 chars sha=9bd5ee1fc23e`; width probe `P=4096 ub=2048` PASS maxdiff 0 with hashes
identical to stock; `test-backend-ops -o MUL_MAT` 3070/3071 (known `f16`); canonical prefill-logit 0.000017 /
99.922 % PASS; remotes gfx1100/gfx1151 A8 Q5_0 -0.000005 / 100.000 % PASS with greedy `922 29c25dbc361b` /
`1026 4166b4906a48`; performance stock 2145.1, exact **2537.4** (+18.3 %), legacy 3109.6 t/s.

**Hint numbers (r568 follow-up, final tree `22c63e23...`).**  The stderr hint fires by default in `llama-cli`
(default verbosity), `llama-perplexity` and `llama-server` on the pinned Flash-Next point (340 tensors / 1449.4
MiB full load; 2 / 12.5 MiB at `-ngl 1`; 2-device `-sm tensor` Meta setup 1 line), and is silent on hipBLASLt
unset/`=1`, `BF16_DENSE=0`, `BF16_LEGACY=0|1`, `GGML_CUDA_MMB=0`, `GGML_CUDA_MMB_BF16W=0`, `-ngl 0`,
Qwen3.5-4B Q8_0 and gfx1100/gfx1151; pinned KLD 0.000000 / 99.992 %, canonical 0.000017 / 99.922 %, greedy
unchanged.

Record: `WORKLOG.md` 261219.004/261219.005; `INVARIANTS.md` r568; `DIAGNOSTIC.md` §10.2; `ENVIRONMENT.md` §10.2;
`MANIFESTS.md` gate 06; `patches/README.md` 261219.004/261219.005; `benchmarks/2026-12-19-mmb-bf16-exact-order.md`;
`archive/work/correctness-audit-2026-12-15/RESOLUTION-A6.md`.

## 125 (r569, blocks `0000`/`0006`/`0012`, correctness audit A5) — a sequence-parallel wire must be exact by default, and a token-split GEMM's dispatch floor must read the FULL batch's token count

**Finding.**  The r291 design shipped the bf16 gather wire as default on the argument that the per-layer
`hc_mixed` gathers feed BF16 GEMMs that round their src1 anyway.  On the r568 exact-default chain that was the
only over-limit arm: F32 wire bit-identical to `LLAMA_SEQPAR=0` on the Flash-Next gate point (gate 0.000000 /
100.000 %) while the bf16 wire read 0.012732 / 96.461 %.  The exact F32 wire also exposed a second class: the
Qwen4-35B-A3B files have an **F32** shared-expert gate (`ffn_gate_inp_shexp`, BF16 in Flash-Next) whose MMB
tiny-M path is admitted only at `T >= mmb_min_t` (512); seqpar's token-local slice (`T/n`) fell below the floor
and took a different kernel than the OFF graph, reading 0.020393 / 94.608 % (UD-Q4_K_XL), 0.023367 / 94.902 %
(UD-IQ4_XS) and 0.021819 / 93.971 % (Q8_0).

**Rule.**  (1) The shipped sequence-parallel gather wire is the exact F32 wire and must remain bit-identical to
`LLAMA_SEQPAR=0`; the lossy bf16 wire is A/B-only (`LLAMA_SEQPAR_GATHER_BF16=1`, `GGML_SEQPAR_GATHER_ROUND=1`
its control).  (2) A token-split local GEMM's arithmetic-family dispatch must key its token-count floors on the
FULL batch token count, not the local slice: `ggml_mul_mat_set_full_tokens` records it in `op_params[2]` (block
`0000`), `ggml_cuda_mmb_supported_mm` reads it for the MMB floors while shape/grid use the local slice (block
`0006`), and `build_layer_ffn` marks the shared gate under seqpar (block `0012`).  Never lower a global floor to
compensate — that moves the `LLAMA_SEQPAR=0` path.  (3) Per-site BF16 wire selection was measured and declined:
attention-site only 0.012924 KLD, FFN-site only 0.012326, both 0.012732 — every gathered `hc_mixed` also feeds a
quantized-weight GEMM whose src1 quantization is not bf16-equivalent on these models.

**Numbers.**  Default F32 wire vs OFF: Flash-Next ub512/1024/2048/4096, ub2048 ctx2048 ch10, 3 devices, RS=0,
relaxed-tensor, ce, IQ3_S/IQ4_NL/STEW675, and Qwen4 UD-Q4_K_XL ub512/1024/2048, UD-IQ4_XS, Q8_0 3 dev —
0.000000 / 99.990-100.000 % (greedy text Flash-Next `91ef8940d66e` = OFF, Qwen4 `f6dca7b22ebd` = OFF).
`gate-seqpar.sh` re-cut PASS (default arm absolute limits, BF16 arm 0.012732/96.461 % == its round-only control,
ON text == OFF text, census non-vacuous); canonical prefill-logit 0.000017 / 99.922 %; validate-set PASS tree
`416d7fddd6d26a52b2faab1138f8a5f9c68ac614` (derived tip `617e05cec`).  Performance (interleaved, `llama-bench
-p 8192/31500 -b/-ub 4096`): F32 default +8.8-9.0 % over OFF on 2 devices (auto/ce), +4.3-5.4 % on 3; 4.1-4.8 %
(2 dev)/7.1-7.3 % (3 dev) below BF16; batched `-npl 1,4,8` prefill +5.4/+11.0/+11.4 %, decode flat.  The ~4 % is
PCIe link bytes (96 gathers/ubatch x `[2560,T]` F32; ~2.0 GiB/rank at ub4096; raw peer copy 14/27 GB/s one-way/
bidirectional); overlap campaign `archive/work/seqpar-gather-overlap/` (closed r691: overlap refuted, exact direct-write 2-rank gather + single-round scratch promoted).

Record: `WORKLOG.md` 261219.008; `benchmarks/2026-12-19-seqpar-f32-exact.md`; `INVARIANTS.md` r569;
`archive/work/correctness-audit-2026-12-15/RESOLUTION-A5.md`; `MANIFESTS.md` gate 12; `patches/README.md` 261219.008.


## 126 (r604, correctness audit follow-up `TODO` #474, blocks `0006` + delivery records) — the default-on numeric policy and its register

**Rule.**  A default-on path whose arithmetic moves prefill logits is classified and recorded in
`scripts/numeric-defaults.tsv` (machine-checked by `scripts/check-numeric-policy.py`, `validate-set.sh` check 14),
with its exact command, gate mode, base/control PPL, mean KLD, same-top-p, hard-vs-reported and decision ref:
`exact` (bit-identical chain replay, 0.000000 / 100.000 %), `family-switch` (§46 confident point + same-kernel
control + base/control PPL, inside the absolute limits), `exception` (own arithmetic; over 0.005 / 98.0 % is never
default-on without an explicit maintainer decision named in the row), or `opt-in` (lossy by construction/over the
limits).  BF16/WMMA rounding is approximate on every arch unless bit-identical; it is not default-on on one arch
and opt-in on another without an exception.  The register's check fails any default-on row whose recorded point
exceeds 0.005 mean KLD or falls below 98.0 % same-top-p unless its class is `exception` and its `decision` names
the recorded maintainer decision.  An upstream-relative KLD table (discussion #600) is not a release gate; the
recorded-base prefill-logit point is.

**Resolution of the audit's record items.**  The q8ce "below the 98.0 % floor" sentence is corrected in
`DIAGNOSTIC.md` §6 and `INVARIANTS.md` r504 (the 98.196 -> 98.549 % pair is above the floor; the r503 vs-`ce`
measurement 0.000923 / 97.294 % is the pair below it; either way `q8ce` stays opt-in as a lossy wire).
`GGML_CUDA_MOE_KQ_F16` now states its RDNA4-only reach beside the default in `DIAGNOSTIC.md` §53 and
`ENVIRONMENT.md` §53.  `GGML_CUDA_MMB_TINY_BF16_XH` is stated as inert on the r568 exact default and only the
legacy-arm selector (with `GGML_CUDA_MMB_BF16_LEGACY=1`), distinct from the always-opt-in `GGML_CUDA_MMB_HC16`.
The r604 gatemix change makes the RDNA3/3.5 default the exact `IQ4_NL`/`Q8_0` INT8-WMMA path and keeps BF16
opt-in `LLAMA_HC_GATEMIX=2` on every arch.  The issue-#538 `--kv-unified` prefix residual is recorded as an
accepted limitation in §38; the r541/r542 cross-arch validation gap is closed by the r603/r604 gfx1100 and gfx1151
builds and gate runs.  The old divergent BF16 routed MMB kernels (`mmb_routed_kernel`/`mmb_routed_glu_kernel`)
are removed from block `0006`: the routed MMB path serves only the exact gfx11 `IQ4_NL`/`IQ4_XS` path and the
predicates reject everything else.

Record: `AGENTS.md` *Default-on numeric policy*; `scripts/numeric-defaults.tsv`;
`scripts/check-numeric-policy.py`; `INVARIANTS.md` r604; `WORKLOG.md` 261222.044.


## 127 (r608, `TODO` #484 / D407, blocks `0000` + `0016`) — the sparse-tile FA arm's sparse-vs-dense selection must be evaluated at ONE width inside the decode/verify band

**Claim.**  Upstream `9eb67f8fe` enables the sparse-tile `FLASH_ATTN_EXT` arm on RDNA3/4 (and CDNA1) with a cost
heuristic whose RDNA4 branch `2*n_kv_max <= n_kv < 4*n_kv_max → Q->ne[1]*n_kv_max <= n_kv` is **width-keyed**: at a
2–4x `n_kv/n_kv_max` ratio a W=1/W=2 decode takes sparse (n_gather <= n_kv) while a W=4..8 verify of the same
state takes dense (4*n_kv_max > n_kv), and `ggml_cuda_get_best_fattn_kernel`'s quantized-cache guard
`(!quantized_kv || Q->ne[1] > 2 || ...)` is width-keyed too.  The sparse and dense tile families reduce the online
softmax over different tile groups, so the two arms are not bit-identical; a decode/verify width split is therefore
the invariant-1 break.

**Rule.**  A sparse-tile selection decision (and its best-kernel routing) must evaluate the query width as the
decode width (`n_q_band = Q->ne[1] <= 8 ? 1 : Q->ne[1]`) throughout the decode/verify band; prefill (`n_q > 8`)
may keep its own width.  The sparse-tile predicate stays F16-only (upstream `9eb67f8fe`): BF16 cannot read the
indirection loader (its `static_assert` fires) and a quantized native instantiation would pay a whole-cache F16
conversion the dense native read avoids (measured 1.7x loss at `kv=4096`, 1.2x at `kv=16384`).  The two latent
defects that a widened predicate reaches — the V native loader ignoring `use_sparse` and the node scratch not
reserving the forced F16 buffer — are documented in `INVARIANTS.md` r608 and guarded.

**Numbers.**  `test-backend-ops -o FLASH_ATTN_EXT` 8024/8024 (gfx1201), 7968/7968 (gfx1100), 7968/7968 (gfx1151),
0 FAIL.  Sparse-hint perf with the band-uniform selection: F16 256/12 `kv=65536,n_kv_max=2048,nb=1` gfx1201
323.59 → 23.50 us (13.77x), gfx1100 212.45 → 25.50 (8.33x), gfx1151 573.87 → 28.59 (20.07x); boundary losses
recorded (gfx1201 hsk=576/512 `kv=4096` 0.85x, gfx1100 hsk=256 `kv=4096` 0.90x).  No model on this fleet sets
`n_kv_max > 0`, so all validated models stay bit-identical: canonical prefill-logit 0.000000 / 100.000 %,
coherence 4B `7e6229b260f6`, 9B `0fcee4c7c9cb`.

Record: `WORKLOG.md` 261223.010; `benchmarks/2026-12-23-rdna-sparse-tile-fa.md`; `INVARIANTS.md` r608;
`patches/README.md` 261223.010; `archive/work/upstream-rebase-261220/DECISIONS.md` D407.


## 128 (r614, contributor PR #619, block `0000`) — the RDNA3_0 `iq4_nl` KV loader shortens the scalar codebook path but its register count changes the KV split at depth

**Claim.**  On RDNA3_0 the `iq4_nl` KV dequantization can read its 8-value chunk once and look up
`kvalues_iq4nl` in registers with `v_perm_b32` (entries biased +128) plus an exact F16 `1024+u`
conversion; `d*k` is exact in FP32 (11+7 significant bits), so the F16 product and the scalar FP32
product round once from the same value and the dequantized values are identical.  The new kernel uses
fewer registers, so the attention launcher's occupancy query reads 9 instead of 10 blocks at widths 1
and 8 on gfx1100 (7900 XTX); from depth ~8K the KV split changes, which is a different summation order.

**Rule.**  Judge the loader by values and width purity, not by a short text hash: `test-backend-ops
-o FLASH_ATTN_EXT` against the CPU backend and the prefill-logit gate (staging off, `--kv iq4_nl`)
must be exact (0.000000 / 100.000 %); every width 1..8 must be bit-identical inside a build
(`test-logits-width-probe KV=iq4_nl`, flat + boundary, maxdiff 0 — PASS on both stock and patched).
The cross-build gfx1100 `iq4_nl` text movement at depth is a recorded reordering class, not a defect
(the submission's control: stock against stock with a forced split differs at mean KLD 0.0134 /
top-1 441/460 where patched-vs-stock reads 0.0141 / 448/460).  Consumers with recorded pre-r614 gfx1100
`iq4_nl` answers restore the scalar loader with the build-time escape `-DGGML_HIP_RDNA3_IQ4NL_SCALAR`
(`gate-rdna3-text-escapes.sh --arm iq4nl`).  The fast path is compiled only for `RDNA3_0`; RDNA3_5
and RDNA4 keep the scalar path.

**Numbers.**  gfx1100 Linux / ROCm 10.2, Glimmer Q4_K_XL and Qwen3.8-27B Q5_0: 7967/7967 op matrix,
prefill KLD 0.000000 / 100.000 % (base PPL 6.3077), width purity PASS, tg128 @ d32768 +1.5 % Glimmer /
+4.9 % Qwen3.8-27B, pp32768 staging off +3.4 % / +3.9 %, Glimmer pp131072 staging off +9.0 %.

Record: `WORKLOG.md` 261223.020; `benchmarks/2026-12-23-pr619-fa-rdna3-iq4nl-loader.md`;
`INVARIANTS.md` r614; `patches/README.md` 261223.020; `ENVIRONMENT.md` §14.

## 129 (r624, contributor PR #626, block `0014`) — an ngram-mod draft covered by the target's rollback window takes the device `seq_rm` rather than the host checkpoint; the rollback path is near-tie sensitive on a wide verify

**Claim.**  The delivery's `need_n_rs_seq()` sized the target's recurrent rollback window only for a model
drafter (MTP 3, DFlash2 7), while the n-gram speculators were not clamped by `--spec-draft-n-max` and a
draft longer than `n_rs_seq` used the server's host checkpoint (save the state before the verify, restore and
replay on partial acceptance).  Covering the ngram-mod draft length up to 15 (`LLAMA_SPEC_NGRAM_MOD_RS_SHARE`,
default on) makes those drafts device `seq_rm` rollbacks on configs where `n_min` can be that short (the
band-clamped MoE path) or the user narrowed `n_max`; it does not change the verify width.

**Rule.**  A rollback-path change inside the already-relaxed wide-verify band (`draft > 8` rows, the
existing ngram-mod warning and §11/§19 trade) may move greedy text on a near-tie; it must not move the
no-spec prefill logits (the share is `n_rs_seq` only, which a no-spec run keeps at 0), and it must not
change the prefill GDN split (`gate-spec-gdn-split.sh`).  Diff two builds or arms with
`LLAMA_SPEC_NGRAM_MOD_RS_SHARE=0` to isolate the pre-r624 rollback arithmetic; judge a speculator text claim
by its basins (`scripts/textbasin.sh`), not a single run on a wide verify.  A config whose ngram-mod drafts
cannot be shorter than the cap (dense/slab-declined, default `n_min` 48) keeps the pre-r624 depth.

**Numbers (gfx1201 / ROCm 10.2, 2 × R9700 `-sm tensor`, Flash-Next GSQ-RCO-IQ3_S + shared Q4_K_M MTP,
`-c 32768 -ub 2048 -ctk q8_0 -ctv q8_0 -ncmoe 48 --host-experts pool -np 4`, greedy seed 1, 1200 tokens).**
MTP n3 + ngram-mod: 4/5 repo prompts byte-identical across stock / final / `RS_SHARE=0` (kill switch
restores stock text and depth 3); `prompts/code-python.txt` moves from stock/kill `0093495042a3` to
`de7d0f0c4385` (the submitter's code prompt showed the same near-tie difference: their stock, replay and
patch arms disagreed there).  Recall (the ngram-mod-heavy prompt) reads one text `7937fa9e814c` and gains
+18.7 % over the kill switch (141.92 -> 168.47 t/s); ngram-mod alone on recall reads one text and gains
+10.0 % (214.51 -> 236.02 t/s, checkpoint restore 1 -> 0).  The submitted patch had the same trade at depth
<= 15; no prefill-only arm is affected (`gate-prefill-logits.sh` 0.000000 / 100.000 %).

Record: `WORKLOG.md` 261224.007; `benchmarks/2026-12-24-pr626-ngram-mod-rollback.md`; `INVARIANTS.md` r624;
`DIAGNOSTIC.md` §3; `patches/README.md` 261224.007.


## 130 (r642, contributor PR #645, blocks `0001`/`0012`/`0016`) — a CPU-miss MoE expert pool mixes CPU and GPU arithmetic: greedy purity is intentionally not guaranteed while active; the feature is opt-in default OFF

**Claim.**  Host-expert MoE misses can be split between GPU PCIe/L2 fills and an AVX2/scalar CPU
worker pool using a `< 64 KiB` mapped doorbell page, GPU-side `devremap` partitioning, and fused
`glu_q8`/`red_dst` delegation.  On gfx1201 / ROCm 10.2, Qwen3.6-35B-A3B UD-Q4_K_M, 1 GiB arena,
1024-token greedy `prompts/code-python.txt` generation: `MOE_CPU_MISS_POOL=0` read 36.9 t/s and
3915 chars `sha=f319c7f8056b`; the active pool read 44.9 t/s (+21.7 %) and 3805 chars
`sha=a3ca4c8b15f5`.  The KLD point (`gate-prefill-logits.sh` with the opt-in arm, ctx 128, ub 8,
base PPL 7.7226) reads mean KLD **0.001368 / 98.413 % same-top-p** — within rounding limits, but the
active arithmetic is not bit-identical to the GPU path.

**Rule.**  Mixing CPU and GPU accumulation for routed experts is a numeric arm, not an exact
optimisation: no greedy-hash identity is required or claimed **while the pool is active**, and the
feature ships **opt-in, default OFF** (`MOE_CPU_MISS_POOL` unset/`0` is inert; gate 87 proves the
default and explicit-off arms are byte-identical and silent).  The maintainer's decision (2026-12-27,
r662) keeps it **opt-in default OFF permanently** even after the Linux validation matrix
(`benchmarks/2026-12-27-todo501-moe-cpu-pool-linux-validation.md`, `INVARIANTS.md` r662): the active
arithmetic is not bit-identical (greedy text and some MTP verify/plain arms move; reaching point
0.001368 / 98.413 %, base PPL 7.7226), so the default-on promotion is declined.

**r648 hardening (PR #657).**  The auto-policy, graph-capture/fault, per-stream doorbell and
host-pool lifetime gaps recorded at r642 are addressed: `MOE_CPU_MISS_POOL=auto` now decides with a
wall-step `us_per_pass` ABBA oracle (startup CPU micro-bench, decode-only windows, live mapped
`pcie_q16`), captured graphs are invalidated on the `STEADY_DMA_ONLY` boundary/fault/teardown, up to 4
streams get isolated doorbell slots, host-pool eviction is Dekker-fenced against CPU readers, and a
timeout/invalid/overflow **recomputes the delegated rows on the GPU (0-ULP)** instead of zeroing them —
so the r648 fallback is bit-identical to the OFF arm (`0c2291183d46` on the 64-token gfx1201 shape;
gate 87's three fault-injection arms).  The healthy CPU path is still its own arithmetic and the
feature is still opt-in, default OFF; `MOE_CPU_MISS_POOL_INJECT_FAULT` is the test-only diagnostic hook.

**Numbers.**  Opt-in arm with explicit `MOE_CPU_MISS_POOL_PCIE_FRAC=0.2`: batches/jobs > 0,
`gpu_timeouts=0`, `gpu_overflows=0`, `l2_ram=99.7%`; default and `=0` arms print no `moe_cpu_pool:`
census and both read `e378db26a5fb` at the gate's 32-token arm.  Known auto-policy and
graph/fault/concurrency gaps are recorded in `INVARIANTS.md` r642.

**r662 validation (2026-12-27).**  Linux matrix on gfx1201/gfx1100 + gfx1151 dormant check: 128K/32K
coherence with `auto` coherent and fault-free; 1/2/3-device `-sm layer`/`-sm tensor` auto faster in every
arm (no short-run guard needed); `gate-park-idle-slots` and `llama-server -np 4` clean; MTP acceptance
healthy with embedded auto == off text; prefill 128K neutral; gate 87 + release ladder PASS.  The
campaign and TODO #501 are retired; the feature remains opt-in default OFF.

**r728 partial exact parity (contributor PR #712).**  On concrete `gfx1200`/`gfx1201` (wave32, matching
build flags) the pool takes an `RDNA4_V1` route for `Q4_K`, `IQ3_S` and `IQ2_S` whose CPU kernels reproduce
the GPU's VDR / 4-group K accumulation and 16->8->4->2->1 butterfly bit-for-bit (live: `Qwen4 Q4_K_M`
128/256-token greedy hash identical and `-ub 8` KLD equal to the OFF-vs-OFF floor / 100.000 %; `Qwen4
IQ3_S` 256-token hash identical, KLD 100.000 %, 2-device `-sm tensor`; `Flash-Next IQ3_S` IQ3_S/IQ2_S
KLD 0.000000 / 100.000 %); fused GLU activation is deferred to the GPU (`wait_acc_kernel`) and fails
closed instead of using CPU `std::exp`.  This does **not** change the default: `Q6_K` and `Q8_0` remain
the original divergent CPU kernels (measured `Qwen3.6-35B-A3B UD-Q6_K` KLD 0.001158 / 96.825 % with the
pool active; `UD-Q4_K_M` 0.000161 / 99.206 % from its 3 `Q6_K` down tables), `gfx1100`/`gfx1151` keep the
generic route, and `MOE_CPU_MISS_POOL` stays opt-in default OFF pending the remaining parity work.

Record: `WORKLOG.md` 261225.026, 261226.004 and 261227.007; `benchmarks/2026-12-25-pr645-moe-cpu-miss-pool.md`,
`benchmarks/2026-12-26-pr657-moe-cpu-overlap-hardening.md` and
`benchmarks/2026-12-27-todo501-moe-cpu-pool-linux-validation.md`; `archive/work/pr-645-moe-cpu-miss-pool-r635/`,
`archive/work/pr-657-moe-cpu-overlap-hardening-r646/` and `archive/work/moe-cpu-overlap-r662/`;
`ENVIRONMENT.md`/`DIAGNOSTIC.md` §69; `scripts/gate-moe-cpu-pool.sh` (gate 87);
`scripts/numeric-defaults.tsv` `r642-moe-cpu-miss-pool`; `INVARIANTS.md` r642/r648/r662.
Record (r728): `WORKLOG.md` 270101.015; `benchmarks/2027-01-01-pr712-moe-cpu-pool-rdna4-parity.md`; `archive/work/pr-712-moe-cpu-pool-rdna4-parity-r728/`.


## 131 (r650, contributor PR #658, block `0016`) — the RDNA3_0 head-128 GQA-16 attention over `iq4_nl` K/V is a lossy numerical arm; ship it opt-in default OFF

**Claim.**  The r638 RDNA3_0 WMMA attention kernel can also read `iq4_nl` K/V (same type on both sides)
through an in-register `v_perm_b32` codebook lookup (entries biased +128, the PR #619 idiom).  On gfx1100
(`fingon`, Linux / ROCm 10.2, Glimmer 1.5 30B UD-Q4_K_XL, `--kv iq4_nl`, default off vs
`GGML_CUDA_ATTN_RDNA3_IQ4NL=1`): prefill `--ctx 2048 --chunks 8 --ub 1024` mean KLD **0.011273** /
same-top-p **95.601 %** (base PPL 5.4199); decode `--ctx 512 --chunks 8 --ub 8` mean KLD **0.010155** /
**94.608 %** (base PPL 7.6501).  The contributor's r641 Windows arm read 0.01332 / 95.82 % prefill and
0.01408 / 95.20 % decode, with a same-kernel ubatch control at 0.01290 / 95.86 % -- the iq4_nl cache-type
reordering class, not a loader defect.  Width purity holds (P=4096 ub=512 flat + boundary PASS, maxdiff 0)
and `test-backend-ops -o FLASH_ATTN_EXT -p iq4_nl` reads 398/398 with the opt-in on.

**Rule.**  A default-on path whose recorded reaching point exceeds 0.005 mean KLD or falls below 98.0 %
same-top-p is not default-on without an explicit maintainer exception (§126); here the maintainer's
decision (2026-12-26) is to keep it **opt-in, default OFF** (`GGML_CUDA_ATTN_RDNA3_IQ4NL=1`, value-gated;
unset/`0` is the generic dispatch) and document it in `HIGH-SPEED.md` as a speed-for-fidelity mechanism.
The q8_0 arm of the kernel stays default ON; the existing `GGML_CUDA_PP_ATTN_RDNA3` /
`GGML_CUDA_DEC_ATTN_RDNA3` kill switches still disable the whole kernel, and the opt-in is inert on every
non-RDNA3_0 arch.  The gate-84 contract is default-off inertness (default iq4_nl text ==
`GGML_CUDA_PP_ATTN_RDNA3=0`), opt-in width purity/non-vacuous moved hashes and the filtered op matrix.

Record: `WORKLOG.md` 261226.010; `benchmarks/2026-12-26-pr658-rdna3-gqa16-iq4nl.md`; `INVARIANTS.md` r650;
`ENVIRONMENT.md` §8; `HIGH-SPEED.md`; `scripts/numeric-defaults.tsv` rows `r650-pp-attn-rdna3-iq4nl` /
`r650-dec-attn-rdna3-iq4nl`; `patches/README.md` 261226.010.


## 132 (r656, release r656, blocks `0000`/`0004`/`0005`/`0006`/`0007`/`0010`/`0012`/`0016`) — the NemoChonk sparse top-k attention + filtered indexer path is a family switch; judged by §46 at a confident point, all other promoted mechanisms are exact

**Claim.**  The promoted NemoChonk prefill subset replaces NemoChonk's dense `[n_kv, T]` kq mask + dense FA
over all keys and the dense lightning-indexer score rows with a direct sparse top-k attention path, a
filtered/streamed indexer + exact top-k op, and a derived causal kq visibility state (blocks `0004`, `0010`,
`0012`, `0000`).  That is a **different reduction family** (sparse union/list attention vs dense attention over
a mask), not an arithmetic tweak inside one family: the 8K pinned greedy text differs on a near-tie (`113 chars
sha=08925572e725` dense vs `117 chars sha=77e8cc853f26` sparse), and the 32K prefill logits move at the
rounding-class level (`0.000570 / 98.968 %` against the r646 dense base, base PPL `6.2072`).  Every other
promoted mechanism (`LLAMA_NEMOCHONK_STEP3`, RDNA4 MXFP4 grouped experts + tail tiling, the GDN front / qkv /
conv+front folds, STEP 6 graph/norm/indexer/GDN folds, the derived kq mask, `GGML_SCHED_SPLIT_AFTER_DOWN`) is
bit-identical (`exact` rows in `scripts/numeric-defaults.tsv`): each kill switch restores `117 chars
sha=77e8cc853f26` at 8K, and the full promoted chain reads `mean_KLD=0.000000 same_top1=True
maxabs=0.000000` on the 8K/32K final-token logits against the §22 dumps.

**§46 record — confident point (`gate-prefill-logits.sh --family-switch`, gfx1201 / ROCm 10.2).**
Command (base arm dense: `LLAMA_NEMOCHONK_SPARSE_ATTN=0 LLAMA_NEMOCHONK_FILTERED_INDEXER=0`; candidate
default; pinned `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`; wikitext-2-raw):

```
gate-prefill-logits.sh --record --family-switch \
  --ab "LLAMA_NEMOCHONK_SPARSE_ATTN=0 LLAMA_NEMOCHONK_FILTERED_INDEXER=0" \
  --model /llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf \
  --base-dir ~/.cache/rdna-boosts/nemochonk-prefill --kv q8_0 --ctx 8192 --chunks 1 \
  --ub 8192 --control-ub 4096 --extra "-ncmoe 40 --host-experts auto" \
  --pin "MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0"
```

| point | base PPL | candidate (sparse default) | same-kernel control (`-ub 4096`, dense) |
|---|---:|---|---|
| wikitext, `-c 8192 --chunks 1 -ub 8192`, gfx1201 | **6.5213** | **0.000589 / 98.852 %** | 0.000558 / 98.999 % (control PPL **6.5258**) |

The candidate meets the absolute limits (`mean KLD <= 0.005`, `same top p >= 98.0 %`) and the gate prints
`PASS`; the control is the same-kernel ubatch reordering floor and is the same order (the candidate is within
`0.000031` KLD / `0.147 pp` top-p of it, and both are far inside the limits).  The canonical 32K point against
the pre-existing r646 dense base `~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld` reads
**0.000570 / 98.968 % PASS** (base PPL 6.2072, `step23-promote-kld-32768-gate.log`).  The dense fallback
`LLAMA_NEMOCHONK_SPARSE_ATTN=0` reads `113 chars sha=08925572e725` at the 8K pinned anchor vs sparse `117 chars
sha=77e8cc853f26` (the family switch is visible in text and non-vacuous).

**Rule.**  The sparse-attention/filtered-indexer path is a default-on `family-switch` row
(`r656-nemochonk-sparse-attn`) with the `=0` kill switches; the §46 protocol at a confident point (base PPL
<= 10, same-kernel ubatch control, numeric base/control PPL) and the canonical prefill-logit gate are both
required on any change to it.  Its sub-steps keep their exact oracles (exact top-k set identity, the derived
mask 0.000000 logits, the op-level `FLASH_ATTN_EXT`/indexer tests) and every other promoted mechanism remains
`exact` (0.000000 / 100.000 % or a bit-identical kill-switch text arm); the register must not be reclassified
without that evidence.

Record: `WORKLOG.md` 261226.024; `benchmarks/2026-12-26-nemochonk-prefill-promotion.md`;
`archive/work/nemochonk-prefill/MEASUREMENTS.md` §22-§23; `INVARIANTS.md` r656;
`scripts/numeric-defaults.tsv` row `r656-nemochonk-sparse-attn` + 17 exact rows;
`archive/work/nemochonk-prefill/results/step23-promote-familyswitch-8k.log`,
`step23-promote-kld-32768-gate.log`; `patches/README.md` 261226.024; `DIAGNOSTIC.md` §70.

## 133 (r667, release r667, blocks `0010` + `0012`) — the NemoChonk decode/verify-width sparse top-k attention is a kernel-family switch; the fused decode indexer and the covering host-pool partial repair are exact

**Claim.**  At `n_tokens <= 8` the NemoChonk DSA/MQA layers now attend with the `kv_rows` + compact-mask sparse form
over the `top_k` selected cells (`flash_attn_ext_vec`) instead of the r657 dense top-k mask + dense attention over
the whole KV cache (`flash_attn_tile`).  The two forms do not share a reduction order (and the selected-cell set is
the same top-`top_k` keys, but the masked dense kernel reduces every KV cell while the sparse kernel reduces the
selected rows), so the change is a **family switch** in the §46 sense, not a bit-identical path.  The two other
mechanisms promoted with it are exact: the decode-width fused lightning indexer (`LLAMA_NEMOCHONK_DECODE_INDEXER=0`
restores the dense reference at `tokens <= 7`; the op oracle and a decode-width KLD point agree bit for bit) and the
covering host-pool partial repair (`MOE_HOST_POOL_PARTIAL_REPAIR=0` restores the pre-r667 async cold map; a placement
path change over the same expert bytes).

**Rule.**  The decode-width sparse arm is an opt-out (`LLAMA_NEMOCHONK_DECODE_SPARSE=0`) default ON with a
`family-switch` register row and this record; a near-tie greedy text difference is permitted and is not a purity
regression, while the op-level indexer oracle, the pinned 8K / 131K `n=64` anchors and the absolute prefill-logit
limits remain the hard checks.  Prefill width (`n_tokens > 8`) keeps the r656 sparse-direct family row
(`§132`, `r656-nemochonk-sparse-attn`); no other mechanism moves.

**Numbers.**  Decode-width numeric point (`gate-prefill-logits.sh --record --ab "LLAMA_NEMOCHONK_DECODE_SPARSE=0"`,
NemoChonk Q8_K_XL `-ncmoe 40 -lme mirror`, `--kv q8_0 --ctx 4096 --chunks 1 --ub 1`, 4096 scored tokens, `n_kv` grows
past `top_k = 2048` so the `n_tokens <= 8` branch is reached): base PPL **7.2156**, candidate mean KLD **0.000509** /
same-top-p **98.876 %** -- inside the absolute 0.005 / 98.0 % limits.  There is no §46 same-kernel ubatch control at
`ub = 1` (every ubatch is one token), so the point is recorded against the absolute limits beside the prefill family
row (`r656-nemochonk-sparse-attn`: 0.000589 / 98.852 %, control 0.000558 / 98.999 %).  The same point with
`LLAMA_NEMOCHONK_DECODE_INDEXER=0` reads **0.000000 / 100.000 %** (base PPL 7.2137) -- the exact leg.  Greedy text:
131K `-n 512` pinned default `efaa7f631349` vs nospares `09e9ab7224e3` (nospares == bothoff; the near-tie flip), the
131K `n=64` pinned anchor `271c568b23d5` identical across all four arms, short prompt `6ef84c3c8334` identical, 8K
anchors `c9756d944848` / `77e8cc853f26` unchanged.  Throughput (Q4_K_XL `-lme mirror -b/-ub 8192 -c 262144`,
pinned): 131K `-n 512` plain 57.2 vs 51.8 t/s (sparse on vs off), MTP-3 63.4 vs 52.3 t/s.

**Record.**  `scripts/numeric-defaults.tsv` rows `r667-nemochonk-decode-sparse`,
`r667-nemochonk-decode-indexer`, `r667-host-pool-partial-repair`; `INVARIANTS.md` r667; `DIAGNOSTIC.md` / `ENVIRONMENT.md`
§71; `benchmarks/2026-12-27-nemochonk-decode-promotion.md`; `archive/work/nemochonk-prefill/MEASUREMENTS.md` §30-§32;
`WORKLOG.md` 261227.020; gates `scripts/gate-nemochonk-decode.sh` (91) and `scripts/gate-moe-devremap-partial.sh` (88,
`pool-*` arms).

## 134 (r671, release r671, block `0012`) — F16 K/V decode/verify-width sparse attention moves to the sparse tile kernel; a kernel-family switch inside the same kill switch

**Claim.**  At decode/verify width (`n_tokens / k->ne[3] <= 8`) an F16 K/V pair now takes the dense `[n_kv, n_tokens]`
top-k mask branch with `attn_n_kv_max = n_top`, so the chooser runs the F16-only sparse tile kernel over the mask's
visible cells; the r667 `kv_rows` + compact-mask form remains the route for the other KV types (its q8_0/BF16 tile
fallback has no sparse arm at `ncols < 16`).  The two sparse forms do not share a reduction order with each other or
with the dense fallback, so F16 greedy text moves at a near tie; the dense mask is still materialised and stays exact
if a dense kernel is chosen (softcap/bias/shape ineligible).  `LLAMA_NEMOCHONK_DECODE_SPARSE=0` restores the dense
top-k mask + dense attention fallback for **every** KV type (the F16 route shares the same switch).

**Rule.**  The F16 decode route is a `family-switch` row (`r671-nemochonk-decode-sparse-f16`) beside the q8_0 row
(`r667-nemochonk-decode-sparse`), default ON with the existing `LLAMA_NEMOCHONK_DECODE_SPARSE=0` kill switch; a
near-tie text difference is permitted and the absolute limits plus the pinned anchors and gate 91 F16 census arms
remain the hard checks.  Non-F16 KV types keep their r667 path unchanged.

**Numbers.**  F16 decode-width point (`gate-prefill-logits.sh --record --ab "LLAMA_NEMOCHONK_DECODE_SPARSE=0"` on
NemoChonk Q8_K_XL, `--kv f16 --ctx 4096 --chunks 1 --ub 1 --extra "-ncmoe 40 -lme mirror"`, 4096 scored tokens, `n_kv`
grows past `top_k = 2048` so the branch is reached): base PPL **7.2074**, candidate mean KLD **0.000054** / same-top-p
**99.805 %** -- inside the absolute 0.005 / 98.0 % limits.  There is no §46 same-kernel ubatch control at `ub = 1`
(every ubatch is one token), so the point is recorded against the absolute limits beside the q8_0 sibling
(`r667-nemochonk-decode-sparse`: 0.000509 / 98.876 %; base PPL 7.2156).  F16 8K pinned text (`-n 20`, no
`-lv`): default **`110 chars sha=c9756d944848`**, nospares **`105 chars sha=6dc6594e5d70`** (the switch reaches F16
arithmetic); existing q8_0 anchors (`6ef84c3c8334`, `c9756d944848`, `271c568b23d5`, `efaa7f631349` vs `09e9ab7224e3`)
are unchanged.  Throughput A/B on 2x R9700 F16 KV, NemoChonk UD-Q4_K_XL (`-sm tensor -c 262144 -np 4 -kvu -ub 1024`,
MTP-3, greedy, `ROCBLAS_USE_HIPBLASLT=0`, fresh server): 32K/131K/261K ms/step **23.23 -> 22.35**, **27.90 -> 25.20**,
**32.12 -> 27.62**; plain 32K/131K **14.08 -> 13.17**, **14.59 -> 14.23** ms/token.

**Record.**  `scripts/numeric-defaults.tsv` row `r671-nemochonk-decode-sparse-f16`; `INVARIANTS.md` r671;
`DIAGNOSTIC.md` / `ENVIRONMENT.md` §71; `benchmarks/2026-12-27-pr672-nemochonk-f16-sparse-decode.md`;
`WORKLOG.md` 261227.028; gate 91 `scripts/gate-nemochonk-decode.sh` (F16 8K anchors + sparse-FA census arms);
`archive/work/pr-672-nemochonk-f16-sparse-decode-r665/` with `RESOLUTION.md`.

## 135 (r672, release r672, block `0006`) -- RDNA4 dense NVFP4 on MMB is a default-on BF16/WMMA numeric exception (maintainer-approved); RDNA3/3.5 stay opt-in

**Claim.**  `mmb_wtype_mask()` / `mmb_dense_tmask()` admit NVFP4 to the RDNA4 masks through `mmb_nvfp4_rdna4()`
(default ON, `GGML_CUDA_MMB_NVFP4=0` restores MMQ).  The MMB dense tile computes with BF16 activations where the
stock MMQ path it replaces uses q8_1, so this is a **numeric exception** (its own arithmetic), not an exact or
family-switch arm.  It is also the recorded **cross-arch exception**: default ON on RDNA4 while the generic dense
NVFP4 path stays opt-in on RDNA3/RDNA3_5 via `GGML_CUDA_MMB_DENSE=1` / `GGML_CUDA_MMB_DENSE_TYPES=nvfp4`.  The
maintainer approved promotion and default ON on 2026-12-27 with the measured points inside the 0.005 KLD / 98.0 %
same-top-p limits (register row `r672-rdna4-dense-nvfp4`).  The routed MMB path stays RDNA3-only, so NVFP4
`MUL_MAT_ID` experts remain on MMQ; other architectures are unchanged.

**Numbers.**  `gate-prefill-logits.sh --record --ab "GGML_CUDA_MMB_NVFP4=0"` on `Qwen3.8-27B-NVFP4-Q8_0`, `--ctx 2048
--chunks 6 --pin ROCBLAS_USE_HIPBLASLT=0`: base PPL **5.4749**, candidate PPL **5.4758**, mean KLD **0.000960** /
same-top-p **98.990 %** PASS.  The contributor's r662 QAD switch-on/off point was **0.000440 / 99.299 %** (their
table).  Canonical Q8_0 gate **0.000000 / 100.000 %**; greedy anchor default == switch off (`110 chars
sha=da2e2d192e21`).  Performance on 1x R9700, `llama-bench -fa on -r 3`, two interleaved rounds:
pp512/pp2048 +3.7/+3.5 % at ub 512 and +4.2/+9.6 % at ub 2048, tg64 flat (contributor's QAD table +4.1..+10.5 %).

**Rule.**  Keep `GGML_CUDA_MMB_NVFP4=0` as the kill switch and `r672-rdna4-dense-nvfp4` as the register row; any
change to the RDNA4 NVFP4 mask, the BF16 dense activation precision, or the routed-predicate gate requires the
prefill-logit A/B point above (and `test-backend-ops -o MUL_MAT`).  Do not extend the default-on exception to
RDNA3/RDNA3_5 without a new recorded decision and their own reaching point.

**Record.**  `scripts/numeric-defaults.tsv` row `r672-rdna4-dense-nvfp4`; `INVARIANTS.md` r672;
`DIAGNOSTIC.md` §10.3; `benchmarks/2026-12-27-pr673-mmb-nvfp4-dense-rdna4.md`; `WORKLOG.md` 261227.030;
`archive/work/pr-673-mmb-nvfp4-dense-rdna4-r665/` with `RESOLUTION.md`; `patches/README.md` 261227.030.

## 136 (r674, release r674, block `0011`) -- the Muse Glimmer sandwich-norms fusion is exact on RDNA3_0/RDNA4 and arch-gated off on RDNA3_5

**Claim.**  `ggml_cuda_rms_norm_post_pre_try_fuse()` (`norm.cu`, hooked into the `RMS_NORM MUL ADD` arm of
`ggml_cuda_try_fuse()`) runs a Muse Glimmer layer's `RMS_NORM MUL ADD` post norm + residual and the next
`RMS_NORM MUL` input norm with its Q8_1 rows as ONE `rms_norm_post_pre_f32` launch for 1..8 rows and
1024 <= ncols <= 8192 (`ncols % Q8_1 == 0`).  Each half repeats the code of the launch it replaces
(`rms_norm_f32` scalar wide path and `rms_norm_q8_1_f32`), with `out` held in `v[k]` behind an empty asm; it matches
after `norm_q8_1_match(i+3)` confirms the second norm really has a quantized-GEMV consumer, and carries its own
alias rule (add may exactly alias x/r; mul2 may alias x/r freely for one row / exactly for several; never weights
or each other).  `GGML_CUDA_FUSE_NORM_PP`: unset = on for RDNA3_0/RDNA4, `0` = off, `1` = every arch.

**Rule.**  The fusion is `class=exact` on the arches it defaults on: `r674-glimmer-sandwich-norms` in
`scripts/numeric-defaults.tsv`, proven by the exact-fallback logits point (0.000000 / 100.000 % at `--ub 1` and
`--ub 8` on gfx1201, and **-0.000000 / 100.000 %** at ub8 on gfx1100).  RDNA3_5 is NOT default-on: forced `=1`
measured **-0.000002 / 100.000 %** at ub8 there, a last-bit contraction difference, so it stays off as shipped by the
contributor (the same per-arch rule as §117).  A future change to the matcher shape, alias rule, or the scalar
launch arithmetic it duplicates owes the exact-fallback point again; the census (`GGML_CUDA_FUSE_NORM_PP_CENSUS=1`)
is the non-vacuity oracle because a bit-identical fusion that never fires reads the same text.

**Numbers.**  Glimmer 1.5 30B UD-Q4_K_XL, 1x R9700, `llama-bench -p 0 -n 128 -fa 1 -r 5`, interleaved default vs
`GGML_CUDA_FUSE_NORM_PP=0`: **36.85 / 36.87 vs 36.01 / 36.00 t/s (+2.35 %)**; gfx1100 49.08 vs 48.37 (+1.47 %).
Census: 103 unique `NORM_PP FUSE` chains on Glimmer (2*52-1), kill switch prints 0; text identical
(`144 chars sha=b5c2b418ada4`); width probe P=4096 ub=512 KV=q8_0 `width_purity=PASS` with identical W=1..8 arm
hashes on/off; `RMS_NORM` 121/121 and `MUL_MAT` 3796/3796.

**Record.**  `scripts/numeric-defaults.tsv` row `r674-glimmer-sandwich-norms`; `INVARIANTS.md` r674;
`DIAGNOSTIC.md` / `ENVIRONMENT.md` §72; `benchmarks/2026-12-27-pr674-glimmer-sandwich-norms.md`;
`WORKLOG.md` 261227.033/034; gate 92 `scripts/gate-glimmer-norms.sh`; `archive/work/pr-674-glimmer-sandwich-norms-r665/`
with `RESOLUTION.md`.


## 137 (r675, upstream re-base base `fa786e7e9`, block `0012`) -- BF16 activations (`--act-type bf16`) are opt-in, default F32 unchanged, and the delivery BF16 paths are guarded not narrowed

**Claim.**  Upstream's opt-in BF16 graph activations are unioned with the delivery: `resolve_act_type()` selects `bf16` only when requested (`--act-type bf16` / `LLAMA_ARG_ACT_TYPE`) and the arch/devices/ops probe passes; the default and off paths remain F32.  Delivery BF16 mechanisms that require F32 operands stand down under BF16 operands by explicit guards (MMB BF16-dense/FP8/I8/NVFP4 predicates, BF16 producer/src1 cache, fused qwen4exp HC mixer/combine on F32 streams), while BF16 K/V and the explicit BF16 switches stay independently selected.

**Rule.**  This is an **opt-in** numeric arm, not a default: do not flip the default or use it to justify a lossy default-on arm.  Any change to `resolve_act_type()`'s decline list, the reserved-graph BF16 plumbing, the qwen4exp F32-stream guard, or the `ggml_cuda_mul_mat_via_type` pool-stack yield owes the canonical prefill-logit point with the BF16 candidate, same-seed on/off arms, and a tensor-split/MoE arm.  `-sm tensor` and `-sm relaxed-tensor` are supported through the Meta device probe; host-MoE tiers and the delivery MoE arena stay supported by their F32 host-weight guard; the upstream `moe_cache_size` engine, LoRA, eval callbacks, CPU layers and non-LoRA host-memory matmuls remain clean WARN declines.

**Numbers.**  Canonical F32 default (Qwen3.8-27B-Q8_0, ctx 512 x 40 chunks) **0.000000 / 100.000 %** against the existing base; BF16 candidate (`--candidate-env "LLAMA_ARG_ACT_TYPE=bf16"`) **0.000783 mean KLD / 98.696 % same-top-p** (base PPL 5.9322), inside 0.005 / 98.0 %.  Coherence default Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU `-sm tensor`).  BF16 on/off arms exit 0 on dense/FA/GDN/qwen35moe/qwen4exp models, `--act-type bf16` wins over `LLAMA_ARG_ACT_TYPE=f32` and `LLAMA_ARG_ACT_TYPE=bf16` wins over `--act-type f32`; tensor/relaxed-tensor, `--moe-cache-mib`, `-ncmoe`, `--host-experts pool`, KV window/attendance and `-tlp` (with pipeline parallelism disabled) all log `resolve_act_type: act_type = bf16` and exit 0.  The mm.cu pool-stack yield fix was isolated by `GGML_CUDA_MMB=0` (rc 0 vs rc 134 for cache/producer switches).

**Record.**  `scripts/numeric-defaults.tsv` row `r675-act-type-bf16`; `INVARIANTS.md` r675; `ENVIRONMENT.md` / `DIAGNOSTIC.md` §4; `patches/README.md` 261227.039; `WORKLOG.md` 261227.039.

## 138 (r676, `upstream-rebase-261227`, block `0006`) -- invalidated MMB activation-cache blocks are zombie-marked and reused per stream, never killed mid-graph

**Claim.**  PR #550's overlap invalidation on `g_mmb_fp8_act` (shared Q8_1-PER32 / FP8 / I8-FWHT256 activation cache) eagerly `pool_stack_kill`ed same-stream entries on address overlap, dropping their blocks into the LIFO-blocked dead pile under newer cache blocks (the issue #290 class); `r548` passed the `gate-hc-base-copy` census (retained 159.1 MiB/dev, `mmb=4`) while `r549` read `dead=57/573.9 MiB` and retained 641.9 MiB.  `mmb_fp8_invalidate_data` and the acquire-time stale pass now zombie-mark entries (`root/data/data_bytes = 0`) and retain their buffers on the owning stream's cache for best-fit reuse; foreign-stream entries remain zombie-only (never killed by another stream) and all entries are released at graph end.

**Rule.**  A quantized activation-cache invalidation must make the cached entry unhittable, not free its pool-stack block while newer blocks sit above it.  Reuse is stream-ordered and capacity first-fit; only the pre-r549 full-cache FIFO eviction may still kill an unfitting buffer, and the gate census (per-device retained bytes, `mmb` live, `bf16` live, `hc=0` with `made>0`) is the oracle.  Do not replace this with a mid-graph `pool_stack_kill` on invalidation.

**Numbers.**  `gate-hc-base-copy` on the STEW675-IQ4_NL model, 3 devices `-sm layer -ts 33,34,33`: default `mmb=4 bf16=1 dead<=1`, retained 123.1/123.1/114.1 MiB per device (pre-fix `dead=40/551.1 MiB`, retained 619.2/649.6 MiB); cache-off `bf16=0`, retained 73.1/73.1/64.1 MiB; text anchor `153 chars sha=a6aa7c878368` (attributed to r537/r567/r584 and re-recorded with the chain in the gate header); `MUL_MAT_ID f8_e4m3` 119/119.

**Record.**  `INVARIANTS.md` r676; `patches/README.md` 261228.001; `scripts/gate-hc-base-copy.sh`; `WORKLOG.md` 261228.001.

## 139 (r676, `upstream-rebase-261227`, block `0014`) -- the delivery exact top-k fast path wins; upstream's top-k candidate path is gated behind its eligibility, and fresh-process top-k arms pin hipBLASLt

**Claim.**  `fd36a77cf` adds `k_first` + `common_sampler_top_k_logits`.  The union keeps the delivery exact top-k fast path, penalty arm, census and `GGML_LF_FAST_TOPK=0` full-vocabulary oracle.  Upstream's candidate path runs only when the delivery fast path is eligible but did not take the sample (`!fast && fast_k > 0`); the draft sampler's own top-k chain (`k_first=10`) therefore leaves the kill-switch arm as the full oracle.

**Rule.**  A fresh-process comparison of sampling arms must pin `ROCBLAS_USE_HIPBLASLT=0` (`INVARIANTS.md` §44): without it the 3-GPU `-sm tensor` MTP shape flips a near-tie between arms (`56d44a35ec73` vs `aedb82e71b86`).  `scripts/gate-fast-topk-penalties.sh` now exports the pin.

**Numbers.**  `gate-fast-topk-penalties.sh` PASS: all fast == full pairs (`56d44a35ec73`, `4d6d8584a17b`, `93ab18e82f2f`, `85cc75a090f0`, `20728e39c99f`, `f764f259f7b4`, `007ccf0fe930`), penalised census fast=128/full=0 with penalty window=128 vs killswitch fast=0/full=128, self-check 0 mismatches, cap arm fast=466/full=234 text equal.

**Record.**  `INVARIANTS.md` r676; `patches/README.md` 261228.001; `scripts/gate-fast-topk-penalties.sh`; `WORKLOG.md` 261228.001.

## 140 (r684, contributor PR #682, release `v20-96585a55b-r684`, blocks `0000`/`0001`/`0004`/`0007`/`0012`/`0016`) -- NemoChonk prefill: top-k filter, derived-mask indexer + token slices and bitmap sparse lists are exact; the query-head tensor split, prefill Q8_0 WMMA indexer and 8-head sparse-tile threshold are kernel-family switches

**Claim.**  PR #682's seven patches separate cleanly: the long-row top-k filter (`GGML_CUDA_TOP_K_FILTER=0`), the derived-mask prefill indexer with per-device token slices (`LLAMA_NEMOCHONK_DERIVED_MASK=0`, `LLAMA_NC_TP_INDEXER=0`) and the shared-memory bitmap sparse-list build (no switch) compute the same sets / the same accumulation order and read `0.000000 / 100.000 %` or identical output hashes.  The query-head tensor-split attention (`LLAMA_NC_TP_ATTN=0`), the prefill Q8_0 WMMA indexer (`GGML_CUDA_LIGHTNING_INDEXER4_Q8=0`) and the RDNA4 Q8_0 sparse-tile 8-head threshold (`GGML_CUDA_FA_TILE_Q8_SPARSE=0`) change the reduction/rounding family and are judged as `family-switch` rows at a confident point with a same-kernel `-ub` control (§46).

**Rule.**  Do not promote a family switch by claiming exactness: its point needs the §46 same-kernel control and must be recorded in `scripts/numeric-defaults.tsv`.  The top-k filter's sample only chooses the speed (a bad sample falls back to the radix pass), so a change to its fallback/gather/select ends the exactness claim and owes the tight KLD point and the tkh harness (637/637).  The bitmap list build is exact only while it preserves the dense/1A accumulation order; a cell-list order change is a numeric arm.  The 8-head `gqa_min` is gated on `GGML_CUDA_FA_TILE_Q8_SPARSE` in `ggml_cuda_get_best_fattn_kernel` (block `0016`), so `=0` must restore the pre-0004 12-head dispatch as well as the pre-r680 decode route.

**Numbers.**  Exact: 0001 top-k filter ctx 16384 q8_0 1 GPU vs `GGML_CUDA_TOP_K_FILTER=0` **0.000000 / 100.000 %** (base PPL 3.6965; tkh 637/637 across gfx1201/gfx1100/gfx1151; TOP_K 534/534); 0002/0006 derived mask + token slices ctx 8192 2-GPU tensor F16 vs `LLAMA_NEMOCHONK_DERIVED_MASK=0` **-0.000000 / 100.000 %** (base PPL 6.5271) and ctx 2048 vs derived=0 and vs `LLAMA_NC_TP_INDEXER=0` both **0.000000 / 100.000 %** (base PPL 5.1456); 0003 bitmap sparse lists `fah` harness **36/36** identical output hashes against r680/r683 on gfx1201.  Family switches (§46 control in parentheses): 0005 query-head split ctx 8192 2-GPU tensor q8_0 **0.001271 / 98.120 %** (base PPL 6.5264, control 6.5201; same-kernel `-ub 512` control 0.001236 / 98.120 %); 0007 prefill Q8_0 WMMA indexer ctx 8192 1 GPU q8_0 **0.001197 / 98.095 %** (base 6.5224 / control 6.5214; control 0.001337 / 97.851 %); 0004 sparse-tile 8-head ctx 3072 2-GPU tensor q8_0 **0.001019 / 98.502 %** (base 7.1434 / control 7.1471; control 0.001592 / 97.329 %; a ctx 4096 point read 97.460 % against the 97.362 % same-kernel control and is not the register row).  Gate 93 `scripts/gate-nemochonk-prefill.sh` PASS with all census arms and the GPU journal clean; LIGHTNING_INDEXER 374/374.

**Record.**  `scripts/numeric-defaults.tsv` rows `r684-topk-filter`, `r684-sparse-list-bitmap`, `r684-derived-mask-tp-indexer`, `r684-nc-tp-attn`, `r684-q8-wmma-indexer-prefill`, `r684-q8-sparse-tile-gqa8`; `INVARIANTS.md` r684; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §75; `benchmarks/2026-12-28-pr682-nemochonk-prefill.md`; gate 93; `archive/work/pr-682-nemochonk-prefill-r680/` with `RESOLUTION.md`; `WORKLOG.md` 261228.016.


## 141 (r685, `wip/bf16-activation-perf` promotion, release `v20-96585a55b-r685`, blocks `0000`/`0003`/`0006`/`0007`/`0010`/`0011`/`0012`/`0014`/`0016`/`0019`) -- the BF16 activation fast path is opt-in (`--act-type bf16`) and chain-exact to the unfused BF16 chain; the F32 default is unchanged

**Claim.**  The campaign replaces the r675 F32-temp wrappers on the opt-in BF16 activation path with native BF16 result stores/fusions across MMVQ/MMVF/MMQ/MMQ-MoE, BF16 GDN decode/prefill (including direct BF16 q/k/v reads in the RDNA4 chunked kernels), BF16 attention-gate `MUL -> Q8_1`, F32-weight MMVF/router/topk and MMB tiny-M/f32-split on BF16 activations, chain-exact BF16 MoE weighted-reduction/down fold, exact INT8-WMMA routed MoE on BF16 streams, BF16-stream HC mixer/combine + shared-expert gate, and the chain-exact BF16 `hc_gate_mix` fusion on the exact IQ4_NL/Q8_0 INT8-WMMA path.  Every default-on BF16 fusion reproduces the unfused BF16 chain bit for bit; the default F32 path is untouched.

**Rule.**  This is the delivery side of the **opt-in** `--act-type bf16` / `LLAMA_ARG_ACT_TYPE=bf16` arm (row `r675-act-type-bf16`); do not flip the default or let a BF16-result route leak into the F32 default.  A new BF16 fusion / epilogue / gate must stay bit-identical to the corresponding unfused BF16 chain (greedy hashes + the op matrix) or be an explicit opt-in; a BF16-weight (`wtype 2`) HC gate is deliberately NOT fused because its BF16-WMMA arithmetic is not chain-exact.  `GGML_CUDA_MWR_BF16_DECLINE=1` and `GGML_CUDA_GDN_CHUNKED_BF16_CVT=1` are A/B stand-downs only; `LLAMA_HC_GATEMIX_BF16=0` is the default-on kill-switch.  Any change to the `mul_mat_id_needs_sync` F32-result guard owes `test-backend-ops -o MUL_MAT_ID` (the guard was caught by the 1805-case matrix, rc 134 before).

**Numbers.**  Default F32 canonical prefill-logit **0.000000 / 100.000 %**; BF16 candidate **0.000866 / 98.833 %** (limits 0.005 / 98.0; r675 row 0.000783 / 98.696 %).  `test-backend-ops -o MUL_MAT` **4126/4126**, `-o MUL_MAT_ID` **1805/1805** (gfx1201).  F32 coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor).  BF16 Qwen4 Q4_K_M greedy hashes short 88 `21760620d4ab`, long 64 `09983a97bde5` (`8410e4da2a58` under `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`), 600-token multi-chunk 51 `54c4744ca136`, identical across default / `LLAMA_HC_GATEMIX=0` / `LLAMA_HC_GATEMIX_BF16=0`; MTP four-axis `none == draft-mtp` byte-identical on all four axes (`9f20550520db` / `5d7c8e4f5ae0` / `d76b20260d9b` / `a36b056175c4`), prose acceptance 0.55495; server target+draft BF16 0 declines with output parity; `llama-bench` Qwen4 Q4_K_M F32 pp512 4155.87 / tg32 96.46 vs BF16 4196.89 / 97.86.  `validate-set.sh` PASS (closure 17/32, block syntax 73/76, rung 0 unexplained / 17 new, 0 moved, tree `0ac6a157766c866bd56583ba288fa3faea4924d6`).

**Record.**  `scripts/numeric-defaults.tsv` rows `r685-bf16-activation-fusions` and `r675-act-type-bf16`; `INVARIANTS.md` r685; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §76 (extended §10.9/§10.10); `patches/README.md` 261228.031; `WORKLOG.md` 261228.031/032; `archive/work/bf16-activation-perf/` with `RESOLUTION.md`; `TODO` #507/#508/#509.

## 142 (r686, `archive/work/nemochonk-followup/` W2 promotion, release `v20-96585a55b-r686`, blocks `0007`/`0011`/`0012`/`0016`) -- the W2 NemoChonk prefill micro-optimisations are exact set/copy/store elisions; the elision predicate is the single BF16-GEMM route check

**Claim.**  The seven W2 candidates change no arithmetic: the top-k filter sample only picks the threshold and the exact select/radix fallback returns the same set (`GGML_CUDA_TOP_K_FILTER_COALESCED`/`_BLOCKS`/`_GATHER_VEC`); the balanced indexer concat tree and the uint4 `concat_cont` fast path copy the same values in the same order (`LLAMA_NEMOCHONK_INDEXER_CONCAT_TREE`, `GGML_CUDA_CONCAT_CONT_VEC`); the HC-norm and `ffn_act_f32` F32-store elisions skip a store only when the BF16 producer copy written in the same kernel is the only reader and the consumer GEMM is served by `bf16_src1_cache` (`GGML_CUDA_HC_NORM_BF16_ELIDE_F32`, `GGML_CUDA_FFN_ACT_BF16_PRODUCER`), and the copy is the same RNE rounding of the same value.

**Rule.**  A change to the coalesced sample margin/fallback, the gather candidate order or the concat tree/order ends the exactness claim and owes the tight point (0.000001 mean KLD / 99.99 % same-top-p) plus the top-k filter oracle; a change to the elision predicate, the `bf16_src1_cache` route or a new reader must keep the conservative rule (any non-BF16-GEMM reader or output flag keeps the F32 store) and owes the exact point plus the censuses.  Because `ROCBLAS_USE_HIPBLASLT=0` takes the r685 MMB BF16 dense path (so the helper declines and `elide_f32=0`), the non-vacuity census arm must run with hipBLASLt on (production default); the pinned arms are text/KLD oracles, not elision oracles.  A static `logged` census in a graph-build matcher is consumed by the `--fit` probe -- key it on the shape.

**Numbers.**  Exact: ctx 16384 chunks 1 ub 1024 q8_0 1 GPU `-ncmoe 40 -lme mirror` pinned, default vs the three top-k switches off **0.000000 / 100.000 %** (base PPL 3.6965, identical logits sha256 `70f4b7f5cf15edc5d7a3f215780b16864d5454e4a43ae0b8960e22ddc95bbf72`), vs all seven W2 switches off **0.000000 / 100.000 %** (same sha256), vs `GGML_CUDA_TOP_K_FILTER=0` **0.000000 / 100.000 %** (base PPL 3.6965); pinned 32K/131K Q8_K_XL anchors default == all-off (`a72574d9fb01` / `8b1fde871b3a`).  Censuses: `top_k_filter sample: coalesced=1 blocks=8 gather_vec=1` vs off `0/64/0`; `indexer concat: tree=1 parts=16` vs off `tree=0`; `concat_cont vec: dim=0/1 elem=4` vs off absent; unpinned `elide_f32=256` of `write_read_norm=284 read_norm=116 bf16_writes=400`, `ffn_act_bf16_elide_f32` fired, both 0/absent under the switches.  Measured gains: top-k trio -28 % @131K / -19 % @32K; indexer concat -66 % @131K / -64 % @32K; HC norm -9.2 % @131K / -8.0 % @32K; 6B -30 % @131K; paired `llama-bench` pp32768 +3.14 % / +2.77 %, pp131072 +3.16 %.  `gate-prefill-logits.sh`, gate 93 `scripts/gate-nemochonk-prefill.sh`, gate 91 `scripts/gate-nemochonk-decode.sh`, `gate-host-pool.sh`, `gate-moe-residency-repro.sh`, `gate-moe-devremap-partial.sh` PASS on the final tree; GPU journals clean.

**Record.**  `scripts/numeric-defaults.tsv` rows `r686-nemochonk-topk-filter-tuning` and `r686-nemochonk-concat-hc-ffn-elide`; `INVARIANTS.md` r686; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §77; `patches/README.md` 261228.035; `WORKLOG.md` 261228.035 + 261229.001; `archive/work/nemochonk-followup/` with `RESOLUTION.md` and `MEASUREMENTS.md` §9.

## 143 (r687, contributor PR #683, block `0016`) -- RDNA3_0 split-key attention short-read threshold raised to 48 tokens: same width-pure family, new reaching points measured

**Claim.**  Raising `P3_MAXQ_DEC` from 8 to 48 in `fattn-prefill-rdna3.cu` moves attention batches of 9..48 tokens
from the generic kernel to the existing RDNA3_0 split-key family (`p3_decode`, fixed 96-part key partition).  It
does not touch the W=1..8 decode/verify band (the threshold was already >= 8 and the 1..48 kernel is the same
code), and it does not add a kernel family: 1..48 now share the split-key kernel, 49..191 stay generic, `>=192`
prefill keeps the single-part path.  It is not bit-identical to the generic kernel at 9..48 (the PR discloses
this), so the new reaching widths are recorded as family-switch rows `r687-dec-attn-rdna3-ub16` and
`-ub48` (ub16 0.000428 / 98.431 % vs control 0.000536 / 99.216 %, base PPL 4.7906; ub48 0.000344 / 99.608 %
vs control 0.000462 / 99.608 %, base PPL 4.7790) beside `r638-dec-attn-rdna3`.

**Rule.**  A threshold raise onto an existing default-on numeric family is still a default-on numeric change:
the new reaching widths need their own points (or a point that reaches them), and an op-matrix case set that
exercises the new range (9/16/32/48 packed + derived) because the W=1..8 width probe is vacuous for it.  Do not
widen `P3_MAXQ_DEC` further without re-measuring the crossover (the contributor measured the two kernels about
even at 64 and the split-key one 5-7 % slower at 96) and the scratch cost (~1.5 MiB/token on a 32-head model).

**Record.**  `scripts/numeric-defaults.tsv` rows `r687-dec-attn-rdna3-ub16` / `-ub48`; `INVARIANTS.md` r687;
`DIAGNOSTIC.md` / `ENVIRONMENT.md` §8; `patches/README.md` 261229.002; `benchmarks/2026-12-29-pr683-attn-dec48.md`;
`archive/work/pr-683-attn-dec48-gfx11-r682/RESOLUTION.md`; `WORKLOG.md` 261229.002.

## 144 (r688, contributor PR #684, block `0000`) -- Q8_0 K/V tile loader int8 -> f16 through `v_perm_b32`: exact by exact-f16 arithmetic, gated to RDNA3/RDNA3.5/RDNA4

**Claim.**  The Q8_0 K/V tile loader's `v_perm_b32` conversion (`fa_tile_q8_convert_perm` in
`ggml/src/ggml-cuda/fattn-tile.cuh`) is bit-identical to the element-by-element conversion it replaces.  XOR `0x80`
under constant byte `0x64` reads as exact f16 `1024 + (q + 128)` (`0x64xx`, integer range ulp 1); one packed
`__hsub2` of 1152 recovers exact `half(q)`, so the block-scale multiply has the same operands and rounding.
`GGML_CUDA_FA_TILE_PERM=0` restores the old conversion (`c_perm=false`); the switch compiles the Q8_0 tile kernels
twice on HIP.

**Rule.**  A byte-splice conversion is exact only while the bias/scale pair lands every value in an f16 range
with ulp <= 1 and the subtract is exact (as here: 1024..1279 minus 1152); any change to the constants, the chunk
width, or the dequantised type ends the exactness claim and owes the exact KLD point.  Keep the kill switch: a
default-on exact mechanism ships with its A/B oracle even at a compile-size cost.  Guard clang/AMDGPU intrinsics
with `GGML_USE_HIP` (and arch macros where the path is arch-specific): `RDNA3` covers RDNA3_5/gfx1151 too, so name
the scope RDNA3/RDNA3.5/RDNA4.  The shared KLD point is only half the evidence (it reads 0.000000 even if the
kernel is inert), so pair it with the op matrix on every delivery arch and the measured gain.

**Numbers.**  Exact: gfx1201 **0.000000 / 100.000 %** (base PPL 6.2162), gfx1100 **-0.000000 / 100.000 %**
(6.2108), gfx1151 **-0.000000 / 100.000 %** (6.2168) at `--kv q8_0 --ctx 512 --chunks 8 --ub 8` vs
`GGML_CUDA_FA_TILE_PERM=0` (Qwen3.6-35B-A3B UD-Q4_K_M, pin `ROCBLAS_USE_HIPBLASLT=0`).  `FLASH_ATTN_EXT`
**8185/8185** gfx1201 both arms, **8121/8121** gfx1100/gfx1151 (q8_0 subset 876/876 both arms); canonical
`gate-prefill-logits.sh` 0.000000 / 100.000 %; greedy text identical on/off on all three arches (4B and 35B q8_0
KV, `787 chars sha=22eb4bc39cd1` on 35B); coherence 4B `7e6229b260f6` gfx1201/gfx1151, 9B `0fcee4c7c9cb` gfx1100.
Measured gain gfx1201 Qwen3-Coder-30B-A3B Q4_K_M q8_0 KV tg128@d32768 off 94.48/94.82/94.68 -> on
96.97/97.50/97.71 t/s (+2.9 %).  MTP four-axis `none == draft-mtp`; GPU journals clean.

**Record.**  `scripts/numeric-defaults.tsv` row `r688-fa-tile-q8-vperm`; `INVARIANTS.md` r688; `DIAGNOSTIC.md` §8;
`patches/README.md` 261229.004; `benchmarks/2026-12-29-pr684-q8-tile-vperm.md`;
`archive/work/pr-684-q8-tile-vperm-r683/RESOLUTION.md`; `WORKLOG.md` 261229.004.

## 145 (r689, contributor PR #685, block `0012`, release `v20-96585a55b-r689`) -- equal-length non-causal sequences share one ubatch: single-slot inert, multi-slot a new numerics reference (Kill-state in batching, not a kernel)

**Claim.**  `llama_batch_allocr::seqs_equal()` returns true only when an `embd_all` batch holds several sequences,
every token belongs to exactly one sequence (no coupled token), every sequence has the same token count, and the
whole batch fits `n_ubatch`.  `llama_kv_cache_iswa::init_batch()` then takes `split_equal(n_ubatch, !unified, 0)`
instead of `split_seq(n_ubatch)` (LLAMA_KV_ISWA_EQUAL_BATCH=0 restores `split_seq`).  Each sequence still stays
whole in one ubatch, but the draft blocks of several server slots on one iSWA KV cache with one stream per
sequence (`--no-kv-unified`) now run as ONE drafter pass instead of one pass per slot.  It is host-side batching
only: no kernel, no arithmetic expression or data layout changes.

**Rule.**  A batch-composition merge is NOT bit-identical across slot counts or across the merge switch: the
drafter's batch is wider, so its rounding (and acceptance and the reply text) changes with two or more slots.
Judge it exactly as §63/§103: the single-slot arm is the text oracle, multi-slot text is a new numerics reference
(not a regression), and the mechanism is proven by the per-driving-pass time plus the kill switch reproducing the
pre-change arm (2-slot greedy n7: `LLAMA_KV_ISWA_EQUAL_BATCH=0` == stock `e1e936565c`, 5941/7010 accepted, 68.0
ms; default `cf16f54016`, 5957/7047, 61.6 ms).  Do not widen the predicate past equal-length singleton sequence
sets, or past a batch that fits one ubatch: unequal lengths/coupled tokens rely on `split_seq` to keep them whole
in a way `split_equal` does not guarantee.  The plain `llama_kv_cache::init_batch()` has the same per-sequence
split and is deliberately untouched (no measured drafter there).

**Numbers (gfx1201, 1x R9700, ROCm 10.2, Glimmer 1.5 30B Q4_K_XL + DFlash2 Q4_K_M, q8_0 KV, 64K/slot,
`--no-kv-unified`, step = predicted_ms / (generated - accepted)).**  Single slot greedy n7 text and accepted count
identical (`20e7f3e5f5`, 1400/2036), step 53.8 -> 53.6 ms (~0).  2 slots: sampled n7 seed1500 60.2 -> 53.4 ms
(-11.3 %, 67.2 -> 73.0 t/s/slot), greedy n7 68.0 -> 61.7 ms (-9.3 %), greedy n3 63.5 -> 60.1 ms (-5.4 %, text
identical `148300076b`), greedy n15 67.2 -> 68.1 ms (+1.3..1.5 % per pass; PR's gfx1100 saw -1.5 %).  4 slots:
sampled n7 107.3 -> 91.2 ms (-15.1 %), greedy n7 136.2 -> 119.5 ms (-12.3 %, accepted 5787 -> 5809 of 7200,
matching the PR's 5809), greedy n3 92.3 -> 79.2 ms (-14.2 %).  Runs repeated are identical; GPU journals clean.
All eight arms and the PR's original numbers are in `benchmarks/2026-12-29-pr685-drafts-one-pass.md`.

**Record.**  `DIAGNOSTIC.md` / `ENVIRONMENT.md` §78; `INVARIANTS.md` r689; `patches/README.md` 261229.006;
`tests/test-batch-alloc.cpp` `seqs_equal_predicate`; `benchmarks/2026-12-29-pr685-drafts-one-pass.md`;
`archive/work/pr-685-drafts-one-pass-r684/RESOLUTION.md`; `WORKLOG.md` 261229.006.

## 146 (r694, contributor PR #687, block `0019`/feature `0016`, release `v20-96585a55b-r694`) -- short-prompt-first whole-ubatch ordering on a recurrent / hybrid server is text-identical to solo; scheduling, not arithmetic

**Claim.**  When a recurrent / hybrid model has more prompts waiting than a step has whole ubatches
(`budget / n_ubatch`; two prompts at `-b == -ub`), `share_prompt_ubatches()` gives the whole ubatches to the
prompts with the fewest tokens left (SRPT) and promotes any prompt that got nothing for 4 steps in a row; it
returns to the max-min fair share for non-recurrent models, room-for-every-prompt, less-than-one-whole-ubatch
and paused (`SLOT_STATE_PREEMPTED`) steps.  `LLAMA_SERVER_PREFILL_SHORT_FIRST=0` restores the pre-r694 policy.
Host-side scheduling only: no kernel, arithmetic expression or layout change.

**Rule.**  A recurrent/hybrid prompt keeps whole-ubatch boundaries (issue #538), so moving WHICH prompt gets the
whole ubatch in a step does not change that prompt's ubatch sequence or its greedy text: the solo request is the
text oracle, the overlapped request must reproduce it, and the kill switch must reproduce pre-r694 TTFT and text.
Do not extend the branch to a step that carries a decoding slot or less than one whole ubatch of budget (the
existing whole-ubatch fallback owns that trade), and keep the per-slot wait promotion (4 steps) so SRPT cannot
starve a long prompt under a continuous short-prompt stream.  Replaying an inactive slot's wait counter into a
new request is a defect (reset it); a paused request keeps the fair share.

**Numbers (gfx1201, ROCm 10.2, Qwen3.5-4B Q8_0 hybrid, 1 GPU, `-np 2 -c 65536 -b/-ub 2048 -kvu -ctk/ctv q8_0`,
greedy seed 42).**  600-token prompt on slot 1 arriving 250 ms into a 16K cold prompt on slot 0: short TTFT
**1.725 s -> 0.529 s (3.26x)**; kill switch reproduces stock (1.732 s, same text); short greedy text byte-identical
solo vs overlapped vs both arms (`2f3f7e44660a`); long first tokens identical (`e5a82702ea26`); under a continuous
1.5K-prompt stream the 16K prompt finishes 3.12 s vs 1.94 s solo (1.61x) with one hash (`e5a82702ea26`).  The
PR's NemoChonk-Nano table (2x R9700 `-sm tensor`, 1.6K follow-up behind 100K 19.2 -> 0.9 s at `-b 2048`, flat at
`-b 4096`) was not re-run here.

**Record.**  `DIAGNOSTIC.md` / `ENVIRONMENT.md` §80; `INVARIANTS.md` r694; `patches/README.md` 261229.025;
`scripts/gate-prefill-short-first.sh` (gate 94); `benchmarks/2026-12-29-pr687-prompt-order.md`;
`archive/work/pr-687-prompt-order-r692/RESOLUTION.md`; `WORKLOG.md` 261229.025.


## 147 (r695, `archive/work/q4kw-rdna4-general/` promotion, blocks `0006`/`0007`/`0012`/`0016`, release `v20-96585a55b-r695`) -- RDNA4 layout-preserving Q4_K/Q5_K/Q6_K prefill (Q4KW) is a prefill-only FP16-WMMA family switch: stock T<=32, guarded narrow widths, and a recorded KLD/greedy near-tie

**Claim.**  On RDNA4, eligible dense Q4_K/Q5_K/Q6_K `MUL_MAT`s at `T > 32` take the Path B layout-preserving FP16-WMMA prefill kernels (`ggml/src/ggml-cuda/q4kw-rdna4.cuh`, default ON, `GGML_CUDA_Q4KW=0` kill switch); `T <= 32` stays on the exact stock decode/verify path (bit-identical; ub4 KLD 0.000000 / 100.000 %).  It is NOT bit-identical to the stock k-quant prefill family: FP16-dequantised weights and FP16 activations against the stock MMQ/q8_1 chain give a family-switch arithmetic, with a same-kernel ubatch reordering control and a KLD point inside the absolute limits.  Fused same-type gate+up+SwiGLU (taken only for `T > 64`) and fused same-`src1` multi-projection launches replace only launch boundaries; they are part of the same recorded family-switch arithmetic, and every arm is judged against `GGML_CUDA_Q4KW=0` in the same session.

**Rule.**  Gate Q4KW with the family-switch KLD point (candidate default vs `GGML_CUDA_Q4KW=0`, with its same-kernel control), a decode-width ub4 exactness point (must read 0.000000 / 100.000 %), `test-logits-width-probe` P=4096 ub=512 (maxdiff 0), the weighted `MUL_MAT` fixture with the census proving the kernels fired for all three types, the `MUL_MAT` op matrix, and full-prompt temp-0 greedy text where a near-tie flip is recorded honestly rather than hidden.  Keep the narrow-width guard: the 128x128 cooperative tile pads the token width to a multiple of 128 and needs enough 128-row blocks, so rejected widths must stay on the exact stock path (guard thresholds in `INVARIANTS.md` r695); do not lower them or re-add Q8_0/IQ4_XS (stock paths faster) without new per-type measurements.  T<=32 must remain stock path: never widen Q4KW down into the decode/verify band.

**Numbers (gfx1201, 1x R9700, ROCm 10.2, f16 KV).**  Prefill family-switch KLD (`--ctx 2048 --chunks 3 --ub 2048`): Qwen3.8-27B UD-Q4_K_M **0.000288 / 99.218 %** vs same-kernel ub256 control 0.000433 / 99.088 % (base PPL 6.2275, control PPL 6.2326); Qwen3.8-27B Q6_K **0.000127 / 99.479 %** vs control 0.000473 / 99.511 % (base PPL 6.2235, control PPL 6.2195); decode ub4 (`--ctx 512 --chunks 2 --ub 4`) **0.000000 / 100.000 %** (control 0.000409 / 98.627 %, base PPL 6.1649).  Width purity `test-logits-width-probe` P=4096 ub=512 PASS worst maxdiff 0 on UD-Q4_K_M, Q6_K and Swift Q4_K_S.  Full 4.8k prompt temp-0 greedy `-n 128` ub1024 (temp-0 DFlash2 spec == plain per arm): UD-Q4_K_M stock 601 chars `e1b97a9dc517` vs default 604 `ad02f05dd32c` (near-tie flip); Q6_K stock 536 `efad2aa9a83e` vs default 537 `e058db857221` (one-char flip); Swift Q4_K_S stock == default 536 `af6e47095399`.  Speed: UD-Q4_K_M pp512/2048/8192 +8.1/+8.7/+8.0 %, Q6_K +5.9/+5.6/+5.5 %, Swift Q4_K_S +16.5/+16.3/+16.2 %, tg128 parity everywhere; guarded narrow widths stay on stock path and do not regress.

**Record.**  `scripts/numeric-defaults.tsv` row `r695-q4kw`; `INVARIANTS.md` r695; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §81; `patches/README.md` 261229.034; `archive/work/q4kw-rdna4-general/RESOLUTION.md`; `WORKLOG.md` 261229.034.

## 148 (r696, rdna4-to-rdna3 campaign promotion, blocks `0006`/`0007`/`0011`/`0012`/`0014`/`0016`/`0019`, release `v20-96585a55b-r696`) -- gfx11 I5 sparse prefill/derived indexer and indexer4 default are family switches; I3 k-quants, I4 NemoChonk fusions and gfx1151 `MMQ_FEW_MULTI` are exact; gfx11 Q4KW stays opt-in

**Claim.**  The r696 promotion classifies every default-on arithmetic change by its oracle.  **Exact (bit-identical)**: the I3 residual gfx11 routed-expert exact INT8-WMMA `Q4_K`/`Q5_K`/`Q6_K` kernels (same Q8_1/integer codes as stock routed MMQ; `MUL_MAT_ID` q4_K 181/181, q5_K 24/24, q6_K 24/24; prefill KLD `-0.000010 / 100.000 %` Q4_K_S gfx1100, `-0.000000 / 99.993 %` Q4_K_M gfx1100, `0.000000 / 99.995 %` Q4_K_M gfx1151 vs `GGML_CUDA_MMB_ROUTED=0`); the I4 NemoChonk/Qwen4 decode/prefill folds now admitted on RDNA3/RDNA3.5 (GDN front/verify/tail/conv+front, HC read/write + RMS-norm prefill + tiny-K, RMS narrow, gfx1151 GDN gate/beta/row folds, mmvq GDN epi/row-concat folds, q/k/v direct + qkvz reorder, router+topk bias fold, FFN-act Q8_1/xsplit: prefill KLD `-0.000000 / 100.000 %` gfx1100 and `0.000000 / 100.000 %` gfx1151 vs all switches off, all existing kill switches kept); and the one-line gfx1151 `MMQ_FEW_MULTI` admit (W16 census fires, greedy text identical `9c7d38614880`, op matrix 229/229, gate 85 PASS).  **Family switch (same-kernel `-ub` control, GREEDY-PURITY §46)**: I5 direct head-256 sparse prefill + derived-mask dense-parts prefill indexer on RDNA3/RDNA3.5 (candidate `0.001378 / 98.266 %` vs control `0.001412 / 98.413 %` on gfx1100, base PPL 6.7986 / control 6.7970; `0.001282 / 98.486 %` vs control `0.001377 / 98.242 %` on gfx1151, base PPL 6.7867 / control 6.7888; both within absolute limits and no worse than the control); the RDNA3_0 `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100` default flip (Qwen4 F16 indexer: `-0.000007 / 100.000 %` at ctx 16384 ub1024 vs env-off, control `0.019134 / 94.897 %`, base PPL 4.0130 / control 4.0231; greedy text unchanged `97 chars sha=01bd36d716b0` default/off/on; `LIGHTNING_INDEXER` 374/374).  **Opt-in (default OFF)**: the gfx11 Q4_K layout-preserving FP16-WMMA prefill-only Q4KW port (`GGML_CUDA_Q4KW=1`; `0.000389 / 99.153 %` gfx1100 and `0.000400 / 98.892 %` gfx1151 on Glimmer, decode-width ub1 exact `0.000001`/`-0.000001` / 100.000 %, Qwen4 GSQ over the absolute limits with control-pass `0.020691 / 94.412 %` vs `0.024325 / 93.824 %`), with RDNA4 Q4KW unchanged (§147).

**Rule.**  Judge each promoted class with its own instrument: I3/I4 and the gfx1151 few-multi admit with same-seed greedy text, op-matrix/matrix rows, censuses and an exact-vs-off KLD point; I5 sparse prefill and the indexer default with a family-switch KLD point carrying a same-kernel `-ub` control and the shared greedy text anchors (`NemoChonk 03538c6bf922`, `Qwen4 01bd36d716b0`, `Flash-Next 7a8734a9f1a6`, `Glimmer ffae1bf513fd`); the gfx11 Q4KW port stays opt-in default OFF (documented in `HIGH-SPEED.md`, priced against the opt-in policy, never for a lossy arm over limits) and does not change the RDNA4 Q4KW default or its narrow-width guard.  I5 C (Q8_0 sparse-tile decode) is an instrument only: the decode-width family-switch KLD gate failed (`0.001494 / 97.997 %` vs control `0.001703 / 98.095 %`) and the gain was marginal (+0.56..0.77 % at 32K), so it is kept backed up and not in the patches.

**Numbers.**  gfx1100 `fingon` and gfx1151 `halo`, ROCm 10.2, tree `481d50543e0e91e83045d4ad649e5815958977f1` (derived tip `a44257902`): I5 fp32 8K KLD rows above; I3 Qwen4 Q4_K_S/M rows above; I4 `r696-nemochonk-i4-rdna3`; Q4KW prefill `0.000389 / 99.153 %` (gfx1100) / `0.000400 / 98.892 %` (gfx1151), decode ub1 exact; `LIGHTNING_INDEXER` 374/374 both boxes; `FLASH_ATTN_EXT` 8129/8129 both boxes; `MUL_MAT_FUSION q4_K` 170/170 both boxes; both `all` builds rc 0, `check-shlib-symbols.sh` 16/16 both boxes, GPU journals clean.  Q4KW gfx1100/1151 timing remains the campaign record (+14.7..15.6 % / +15.3..16.5 % pp, tg128 parity).

**Record.**  `scripts/numeric-defaults.tsv` rows `r696-i5-nemochonk-sparse-indexer-rdna3`, `r696-i5-indexer4-gfx1100`, `r696-routed-kquant-gfx11`, `r696-nemochonk-i4-rdna3`, `r696-q4kw-gfx11`, `r696-mmq-few-multi-gfx1151`; `INVARIANTS.md` r696; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §10.12, §64, §70, §73, §75, §81; `patches/README.md` 261229.036; `WORKLOG.md` 261229.036; `wip/rdna4-to-rdna3/results/r696-promotion.md`; `wip/rdna4-to-rdna3/` campaign records.


## 149 (r697, `archive/work/gemma4-26b-perf/` promotion, blocks `0004`/`0012`/`0014`, release `v20-96585a55b-r697`) -- exact Gemma4 26B-A4B QAT RDNA4 fixes: bit-identical to the r695/r696 baselines; no numeric exception

**Claim.**  The r697 promotion carries only the exact candidate: the FA derived-mask per-CTA `tok_lo`/`tok_hi` preload + `int2` `cell_pos` + per-query-tile all-visible/all-masked skip with the shared preload/bounds placed **after** `Q_B` load/sync (so the `Q_in_reg=true` baseline head-512 row's `tile_K`-aliases-`tile_Q` layout is not corrupted), the dense Q4_0 `ncols_dst == 1` rpb=8 large-row launch (`nrows % 8 == 0 && nrows >= 8*GGML_MMVQ_RDNA4_WEIGHT_MIN_BLOCKS`), and the MoE Q4_0 RDNA4 `rows_abreast` enablement plus exact VDR-2 lean kernel for resident F32 no-fusion gate_up/red_dst-fold down decode.  All keep their family's arithmetic bit-for-bit; no default-on arithmetic exception, no new env var/option/`#define`/`TODO` and no block change.

**Rule.**  Judge an exact candidate with the calibrated in-domain logits points (Google prefill and decode-width ub8, plus the moved Unsloth path with `--allow-base-mismatch`), the Q4_0 `MUL_MAT`/`MUL_MAT_ID` op matrices, the FA derived/hsk=512 matrices, width purity at `P=32 ub=512`, same-seed greedy text against the baseline hash, and MTP four-axis text identity.  Do not fold the non-exact prototype fast head-512 row or the dense split-K `nwarps`: those are arithmetic-family changes and would need an opt-in or a maintainer numeric exception.  The deep head-512 long-KV structural gap stays in parked `archive/work/fa-longkv-prefill/` and is not a reason to widen this patch's default arithmetic.

**Numbers (gfx1201, 1x R9700, ROCm 10.2, tree `b8c71b8eebfc65c81845091591bf8d7c2a23c5a3`, derived tip `1dce914f4`).**  Google calibrated in-domain prefill **0.000000 / 100.000 %** (base PPL 2.1436; ctx 2048 chunks 3 q8_0), decode-width ub8 **-0.000000 / 100.000 %** (base PPL 1.4458; ctx 2048 chunks 2 q8_0); Unsloth moved path prefill/decode **-0.000000 / 100.000 %** (`--allow-base-mismatch`); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**.  `MUL_MAT` Q4_0 131/131, `MUL_MAT_ID` Q4_0 146/146; `FLASH_ATTN_EXT` derived 47/47, hsk=512 73/73; width probe `width_purity=PASS (worst maxdiff 0)` flat + boundary; greedy Google `149 chars sha=f6d00647c9c7` (== r695), coherence 4B Q8_0 `111 chars sha=7e6229b260f6`; MTP four-axis `none == draft-mtp` R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`; `llama-batched-bench -npl 1,4,8` rc 0.

**Record.**  `scripts/numeric-defaults.tsv` row `r697-gemma4-exact`; `INVARIANTS.md` r697; `patches/README.md` 261230.001; `WORKLOG.md` 261230.001; campaign archived at `archive/work/gemma4-26b-perf/`; parked structural follow-up `archive/work/fa-longkv-prefill/`.


## 150 (r698, contributor PR #689, blocks `0006`/`0016`/`0019`, release `v20-96585a55b-r698`) -- few-row WMMA Q8_1 cache key must carry the DS layout; the 2-rank seqpar gather scratch is not grown

**Claim.**  The r690 few-row WMMA Q8_1 cache reuse is bit-identical only if the cache key distinguishes the sum layout.  `quantize_mmq_few_wmma_q8_1_cuda` stores DS4 sums for Q4_K/Q5_K and D4 for Q6_K/IQ4_NL, but `ggml_cuda_mul_mat_q_few_wmma` keyed every launch as `layout=2`; when one graph's `src1` fed both families the second launch consumed the first's sums (Qwen4-35B-A3B Q4_K_M short prompts read `3333...`; reproduced here on Qwen3.8-27B UD-Q4_K_M at 16 tokens).  The key is now `2 + (int) mmq_few_ds_layout(src0->type)` (2 = D4, 3 = DS4).  The 2-rank seqpar gather-scratch cap is numeric-neutral: the direct-write F32 gather never read the scratch; only the retired VRAM growth is removed (`n > 2` gates the single-round growth).

**Rule.**  A cache of a quantized activation layout must key the layout component that changes the bytes (DS4 vs D4), not one constant for all callers.  Gate the mixed-layout case on a model whose same activation feeds both families (gate 85's `mixed-layout q8_1 cache key` arm compares default text against `GGML_CUDA_RDNA_FEW_WAVES=0`), and keep full-scratch growth for the 3+-rank buffered gather only (`scripts/gate-seqpar.sh` arm 4b).  Do not key a few-row cache on more than the layouts that actually differ, and do not let a 2-rank direct-write gather grow retired scratch.

**Numbers.**  Pre-fix r697 (gfx1201, 1 GPU, Qwen3.8-27B UD-Q4_K_M, raw `llama-completion -p "The capital of France is the city of" -n 16 --seed 42 --temp 0`): `3333333333333333`; fixed: byte-identical to `GGML_CUDA_RDNA_FEW_WAVES=0` (`The user is asking a simple factual question: ...`).  Contributor's Qwen4-35B-A3B Q4_K_M log: normal text at 7 prompts 5..14857 tokens with the patch vs `3333...` at 20/55/33-token prompts without it.  Seqpar: 2x R9700, Flash-Next GSQ-IQ3_XXS, `-ub 4096`: pre-fix all_gather scratch grew 13.39 -> 53.55 MiB per buffer per device, fixed stays at 13.39 MiB with the direct-write census intact; contributor's Flash-Next UD-IQ4_XS 2x R9700 measurement: 228 MiB/GPU less and the 260K prompt completes (pre-fix OOM); 3+ ranks unchanged.

**Record.**  `scripts/gate-seqpar.sh` arm 4b; `scripts/gate-rdna-verify-step.sh` mixed-layout arm; `INVARIANTS.md` r698; `patches/README.md` 261230.003; `benchmarks/2026-12-30-pr689-few-row-cache-gather-scratch.md`; `archive/work/pr-689-two-fixes-r690-r694/RESOLUTION.md`; `WORKLOG.md` 261230.003.

## 151 (r701, `archive/work/fa-longkv-prefill/` promotion, blocks `0004`/`0006`/`0012`/`0014`/`0016`, release `v20-96585a55b-r701`) -- RDNA4 FA long-KV prefill: the head>256 native q8_0 read and WP4/WP5/WP6 decode changes are exact; the head-512/GQA-8 PP kernel is the maintainer-approved prefill exception

**Claim.**  The r701 prefill/decode promotion classifies each mechanism by its oracle.  **Exact (bit-identical)**: the RDNA4 native q8_0 prefill read for head > 256 (`ggml_cuda_fa_prefill_stages`, shared by `launch_fattn` and `ggml_cuda_flash_attn_ext_stage_eligible`, calibrating Gemma4 `--ctx 2048 --chunks 3 --kv q8_0` at 0.000000 / 100.000 % with base PPL 2.1436; `FLASH_ATTN_EXT` head-512 cases 13/13); the WP4/WP5/WP6 decode changes -- flattened MoE Q4_0 lean schedule, single-warp lean weighted down fold (`mul_mat_vec_q_moe_q4_0_lean_weighted<2>`), dead `mul_mat_scale_id` skip when the MWR fold ran, GLU->Q8_1 for `MUL_MAT_ID` (mark before the expert-cache stand-down) and for the dense shared-FFN gate+up+GEGLU->down publish (per-32-row-group counter, `quantize_q8_1` arithmetic) -- all verified 0.000000 / 100.000 % against the r700 fallback base `26674a972` at P1 with `GGML_CUDA_Q4_0_VDR4=0` (base PPL 1.5824) and the WP6 dense ub1 A/B (`GGML_CUDA_FUSE_GLU_Q8_1=0`, base PPL 17.6185, -0.000000 / 100.000 %), greedy Gemma4 `761 chars sha=a0d3f5e2fdc5`, width probe PASS maxdiff 0.  **Family-switch exception (maintainer-approved)**: the head-512/GQA-8 dedicated prefill kernel `pp_attn_q512` behind `GGML_CUDA_PP_ATTN` (default on) is a different kernel family (f16 output accumulation, warp-pair D-split geometry BQ=8 / 8 warps / 256 threads / 57,856 B LDS / 256 VGPR / 0 B scratch) and moves logits past the 0.005 absolute mean-KLD limit on the Gemma4 in-domain point; it is accepted only under `--allow-control-pass` with its same-kernel control, on the maintainer's 2026-12-30 policy decision for this model (numeric row `r701-fa-pp-attn-head512`).

**Rule.**  Judge each exact item with its exact-fallback/two-tree KLD point, the op matrices and the width probe (native read is exact because the in-kernel q8_0 loader produces the same F16 values as the whole-prefix conversion; the decode items preserve each row's lane-group mapping, reduction order and `#pragma clang fp contract(off)` expression); do not treat the head-512 PP kernel as exact or as a free default: judge it with the family-switch gate (candidate no worse than the same-kernel ubatch control on both metrics or inside the absolute limits with a recorded decision), the head-512 FA op cases and the greedy/width checks.  Keep `GGML_CUDA_PP_ATTN=0` as the shared kill switch for both the head-256/GQA-6 and head-512/GQA-8 kernels; `GGML_CUDA_PREFILL_CHUNK` still sets the key-part size.  Do not quote the stale head-512 `ctx 2048 / chunks 10` number as this kernel's record (the recorded point is chunks 3).

**Numbers (gfx1201, 1x R9700, ROCm 10.2, tree `7ed5b6cbe27d723fe8076ea728c25735cc11c617`, derived tip `4331694f2`).**  Head-512 PP family switch: base PPL **2.1436**, control PPL **2.1458**, candidate **0.007057 / 98.110 %** vs same-kernel ub256 control **0.012379 / 97.198 %**; op **53.6-61.8 TF** at kv 16K-65K (vs r697 native ~19.5-21.7 TF / Vulkan ~50 TF); Gemma4 end-to-end pp512/pp8192 vs Vulkan +6.4/+8.6 % at d16384 and +10.9/+16.8 % at d65536; greedy Gemma4 default == `GGML_CUDA_PP_ATTN=0` at the r701 point (`761 chars sha=a0d3f5e2fdc5`; the earlier WP2 campaign point quoted `586 chars sha=0330134e3821` in its own record).  Native read: calibrated point **0.000000 / 100.000 %** (base PPL 2.1436); deep prefill +6.8..8.5 % at d16384 / +12.3..13.7 % at d65536.  WP6 dense ub1 A/B: **-0.000000 / 100.000 %** (base PPL 17.6185, `GGML_CUDA_FUSE_GLU_Q8_1=0`).  Op matrices `MUL_MAT` Q4_0 131/131, `MUL_MAT_ID` Q4_0 146/146; width probe PASS maxdiff 0; greedy Gemma4 `761 chars sha=a0d3f5e2fdc5`, Qwen3.8-27B UD-Q4_K_M coherent `139 chars sha=ad1333a99867`, coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6`.

**Record.**  `scripts/numeric-defaults.tsv` rows `r701-fa-prefill-native-q8`, `r701-fa-pp-attn-head512`, `r701-wp5-wp6-decode-exact`; `INVARIANTS.md` r701; `DIAGNOSTIC.md` §7.4/§8; `ENVIRONMENT.md` §7.4/§8; `patches/README.md` 261230.011; `WORKLOG.md` 261230.011; `archive/work/fa-longkv-prefill/` (`results/wp1.1-native-prefill-head512.md`, `results/wp2-pp-attn-head512.md`, `results/wp5-decode-wins.md`, `results/wp6-dense-glu-and-vdr4-kld.md`, `results/wp7-vdr4-calibration-and-r700-rebase.md`).


## 152 (r701, `archive/work/fa-longkv-prefill/` promotion, blocks `0003`/`0007`, release `v20-96585a55b-r701`) -- RDNA4 dense Q4_0 VDR-4 is a family switch at calibrated P1 (not exact, not an exception), with the archived ub4 point documented FAIL

**Claim.**  Dense Q4_0 on RDNA4 uses the one-lane-per-block VDR-4 dot product (`vec_dot_q4_0_q8_1_dense`) while MoE Q4_0 stays VDR-2; `GGML_CUDA_Q4_0_VDR4` (default on) is the kill switch, `=0` restoring stock VDR-2 (`vec_dot_q4_0_q8_1`).  The change is a **family switch**, not exact: the one-lane-per-block mapping defines its own reduction tree (VDR-2 sums half-blocks with two lanes per block, stride 16, parity trees combined at the butterfly root; VDR-4 sums each block in one lane, stride 32).  No exact VDR-4 exists under the one-lane mapping: preserving VDR-2's float order requires keeping VDR-2's mapping and fold, which is VDR-2 itself.

**Rule.**  Gate VDR4 with a family-switch KLD point that lies in the gate's calibrated in-domain domain, carries a true same-kernel `-ub` control recorded with the fallback binary (not the candidate compare-mode control), and meets the absolute limits or is no worse than that control on both metrics (`GREEDY-PURITY.md` §46); never record the archived decode-width point as passing.  A family switch over the absolute KLD limit without meeting the limits would be an exception, not a family-switch row; VDR4's P1 point stays inside both limits.  Record base and control with the fallback binary (`--ppl`), because the gate's compare-mode control uses the candidate binary when base meta `arm=<default>`.

**Numbers (gfx1201, 1x R9700, ROCm 10.2, Gemma4 26B-A4B Q4_0, corpus `prompts/fa-family-switch-gemma4-26B-A4B.txt` sha256 `f698f20a...`).**  **Primary P1** `--ctx 4096 --chunks 1 --ub 4 --control-ub 2 --kv q8_0 --pin ROCBLAS_USE_HIPBLASLT=0`: base PPL **1.5824**, same-kernel control **0.000000 / 100.000 %** (base/control files byte-identical, sha256 `5ee74cb7...`; WP2 ub 2/4/8 identical), candidate **0.001863 / 98.730 %** PASS, candidate PPL 1.5802; `GGML_CUDA_Q4_0_VDR4=0` at the same point reads **0.000000 / 100.000 %** (proving the point reaches VDR4); `--ub 2` and `--ub 8` read the same 0.001863 / 98.730 %.  Recorded on the r700 fallback build `26674a972` before the fold, base/control sha256 `5ee74cb7...`, candidate `715220af5` and the folded tree read 0.001863 / 98.730 %.  **Archived point `--ctx 2048 --chunks 2 --ub 4 --kv q8_0`**: base PPL 1.4458, true same-kernel control **0.000000 / 100.000 %**, candidate **0.003554 / 97.801 %** — **FAIL** (0.199 points below the 98.0 % same-top-p floor and worse than the true control on both metrics); it is documented as a FAIL and never the record.  Secondary passing point `--ctx 2048 --chunks 2 --ub 4 --kv f16`: base PPL 1.4517, **0.002582 / 98.289 %**.  End-to-end VDR4 on/off profile: total kernel **5510.04 vs 5565.46 us/token (-55.42 us/token)**, dense `mul_mat_vec_q_ksplit` 2814.82 vs 2870.93; `llama-bench` tg128 d0/16384/65536 **160.62/141.59/122.29 vs 159.09/140.09/121.17** (+1.0/+1.1/+0.9 %; profile is the oracle).  Greedy Gemma4 identical on/off.

**Record.**  `scripts/numeric-defaults.tsv` row `r701-q4-0-vdr4-rdna4`; `INVARIANTS.md` r701; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §7.4; `patches/README.md` 261230.011; `WORKLOG.md` 261230.011; `archive/work/fa-longkv-prefill/results/wp7-vdr4-calibration-and-r700-rebase.md`, `results/wp5-decode-wins.md` (with WP6/WP7 amendment), `results/wp6-dense-glu-and-vdr4-kld.md`.


## 153 (r702, `archive/work/rdna4-to-rdna3/` promotion, blocks `0000`/`0003`/`0007`/`0012`/`0014`/`0016`, release `v20-96585a55b-r702`) -- RDNA3/RDNA3.5 QSA/indexer parity, MoE plumbing and the RDNA3_5 verify-width row-block rule: two §46 control-calibrated exceptions, one family switch, two exact mechanisms

**Claim.**  The r702 promotion classifies each mechanism by its oracle.  **Exact (bit-identical)**: the I6 MoE plumbing on RDNA3_0/RDNA3_5 -- routed-compact MMQ on RDNA3_0 plus the `mmq_rdna3_id_iq_bands` IQ bands (same `mul_mat_q_process_tile`, only tile enumeration differs; `GGML_CUDA_DISABLE_MMQ_ROUTED=0`), `mm_ids_helper_512_10` on RDNA3_0 (same bucket-sort/`tile_spec` writer; `GGML_CUDA_DISABLE_MMID_512=0`) and the BF16-router 512-expert topk-moe verify fold on RDNA3 (same generic `ggml_cuda_mmvf_dot`/reduce helpers, re-checks the dispatched unfused route; `GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY=0`/`GGML_CUDA_ROUTER_TOPK=0`) -- verified at Qwen4 GSQ ub256 **-0.000009 / 100.000 %** vs all-off (base PPL 5.5812) and halo NemoChonk GSQ ub512 **0.000002 / 100.000 %** (base PPL 4.4292), `MUL_MAT_ID` **1805/1805** both boxes, all text anchors identical; and the I7 RDNA3_5 verify-width row-block rule (`ncols_dst 5..8` except `Q8_0`, `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB`, default ON, `=0` restores the single-row launch) -- each row keeps its own dot product/reduction, width probe **PASS worst maxdiff 0** with identical W=1..8 arm hashes in both arms, `MUL_MAT` **4132/4132** halo, text anchors identical default vs `=0`, and Glimmer `npl=8` TG 88.85/88.79 vs 65.67/65.42 t/s (NemoChonk GSQ 166.47/163.76 vs 160.25/157.64).  **Family switch (within limits, §46)**: the RDNA3_5/RDNA3_0 NemoChonk q8 dense decode/verify indexer (`GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` restores the filtered path) reads **0.000494 / 99.531 %** vs same-kernel ub8 control **0.001977 / 98.124 %** (base PPL 6.0382, control PPL 6.0572).  **§46 control-calibrated exceptions (maintainer-approved promotion 2026-12-30)**: the I2 Qwen4 RDNA3 always-QSA prefill default (`LLAMA_QSA_DENSE_SHORTCUT` off on gfx11xx; `=1` restores) and the auto fused-indexer threshold 0 on RDNA3_0 (`LLAMA_QSA_SCORE_WMMA_MB` restores) are family switches whose 8192/10 wikitext points miss the absolute limits but are no worse than their same-kernel ub256 controls on both metrics: shortcut **0.013591 / 94.857 %** vs control **0.015227 / 94.554 %** (base PPL 5.8611, control 5.8692); fused indexer **0.013430 / 94.894 %** vs control **0.015209 / 94.545 %** (base 5.8566, control 5.8714).  Greedy text moves near-ties on gfx1100 (Qwen4 default `101 chars 0c2176f046ff`, shortcut=1 `01bd36d716b0`, score_wmma=0 `705847fd24a5`); halo Qwen4 unchanged `705847fd24a5`.  The r696-recorded halo NemoChonk GSQ near-tie move (`5c2362c3baa6`) **did not reproduce** on the folded r702 tree: default and `=0` both read `03538c6bf922`, while the `-lv 4` census confirms the default takes the dense q8 decode path and `=0` the filtered path.

**Rule.**  Judge an exact arch-admission/launch-row change with an exact-fallback KLD point that REACHES the mechanism, the op matrix, the width probe (for a launch/row rule), and same-seed text on both sides; do not treat an over-limit §46 family-switch point as inside the limits -- record it as an `exception` with the maintainer decision and both control numbers (r692 qsa3 precedent), never silently as `family-switch`; record near-tie text moves honestly and re-measure them when the tree changes.  A row-block decomposition is bit-identical only while every row keeps its own dot product and reduction; the host kill switch must be forwarded to the launch grid AND the kernel template argument (never a device `getenv`).  Keep the existing `GGML_CUDA_LIGHTNING_INDEXER4_Q8`, `GGML_CUDA_DISABLE_MMQ_ROUTED`, `GGML_CUDA_DISABLE_MMID_512`, `GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY`, `LLAMA_QSA_DENSE_SHORTCUT` and `LLAMA_QSA_SCORE_WMMA` switches as the A/B arms.

**Numbers (r702 tree `115d4012fcba75285ce564fff159e22376ce2bbf`, derived tip `4606b46ef`, gfx1100 `fingon` + gfx1151 `halo`, ROCm 10.2).**  I2 KLD: shortcut 0.013591/94.857 % vs control 0.015227/94.554 %; fused indexer 0.013430/94.894 % vs control 0.015209/94.545 %; halo q8 decode 0.000494/99.531 % vs control 0.001977/98.124 %.  I6 KLD: Qwen4 GSQ ub256 -0.000009/100.000 % (base 5.5812); halo NemoChonk GSQ ub512 0.000002/100.000 % (base 4.4292).  I7 width probe PASS maxdiff 0 both arms identical hashes; halo batched-bench npl8 Glimmer default 88.85/88.79 vs 65.67/65.42 t/s, NemoChonk GSQ 166.47/163.76 vs 160.25/157.64 t/s, npl 1/4 flat; MTP four-axis Qwen4 halo acceptance R 0.48445 / P 0.46622 / C 0.58223 / K 0.65070 with draft > plain on all four.  Op matrices both boxes `LIGHTNING_INDEXER` 374/374, `MUL_MAT_ID` 1805/1805, `MUL_MAT` 4132/4132; `gate-qsa-multiseq-purity.sh` 12/12 PASS both boxes; `check-shlib-symbols.sh` 16/16 and GPU journal clean both boxes.

**Record.**  `scripts/numeric-defaults.tsv` rows `r702-i2-qsa-shortcut-rdna3`, `r702-i2-qsa-fused-indexer-rdna3`, `r702-i2-q8-decode-indexer-rdna3`, `r702-i6-moe-plumbing-rdna3`, `r702-i7-mmvq-rdna35-verify-rpb`; `INVARIANTS.md` r702; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §83; `patches/README.md` 261230.012; `WORKLOG.md` 261230.012; `archive/work/rdna4-to-rdna3/RESOLUTION.md` and `results/r702-promotion.md`.


## 154 (r703, GitHub issue #693 / PR #694, blocks `0004`/`0012`/`0014`/`0016`, release `v20-96585a55b-r703`) -- QSA3 never materialises the cache in the graph, and RDNA3 derived-mask ranges must clear the scalar-VKQ probability tile

**Claim.**  Two independent correctness/memory defects behind issue #693 are fixed without changing any default or adding a switch.  (1) `qwen4exp.cpp` used to build `ggml_cast(q4_0 -> F32 -> F16)` full-cache tensors for a KV type with no fused qsa3 pack kernel (`q4_0` K/V), adding +4 nodes per QSA layer and a n_ctx-linear compute buffer on RDNA3_0/RDNA3_5 (192k q4_0 KV: 428.17 -> 962.77 MiB main and 423.98 -> 876.86 MiB draft on gfx1100; 967.19 -> 280.79 MiB main on gfx1151).  A fused `qsa3_pack_keys_q4_0_kernel` plus `qwen4exp_qsa3_{key,value}_type` gating keeps the packed path only for fused-pack types with contiguous natural cache views, so the reserve returns to the r674 numbers (6308/201 nodes, 428.17/423.98 MiB) while the kernel is bit-identical to the old cast chain.  (2) r697 placed the derived-mask `s_tok_lo`/`s_tok_hi`/`s_bounds` over the RDNA3 scalar-VKQ probability tile (`tile_mask + ncols1*(nbatch_fa + 8)`), so half-visible K/V pairs corrupted the ranges and later tiles were masked wrong: `FLASH_ATTN_EXT` 8100/8121 on r697..r702 and a 2.244 % RMS Δp / 97.941 % same-top-p KLD shift vs r674 at the reporter's point.  PR #694 offsets the ranges by `ntile_prob` under `#if defined(RDNA3)`, restoring bit-identity vs r674 (-0.000010 / 100.000 %) and 8141/8141 `FLASH_ATTN_EXT` on gfx1100/gfx1151 (8205/8205 gfx1201).

**Rule.**  A graph-built kernel input must not materialise a whole-cache cast/cont tensor whose size scales with `n_ctx`: either the fused launcher reads the natural cache views directly or that cache type stays on the VEC path; keep `qwen4exp_qsa3_key_type`/`qwen4exp_qsa3_value_type`, `pack_view_ok` in `fattn-qsa3.cu` and the `ggml_flash_attn_qsa_set_packed` asserts in `ggml.c` in sync, and gate a new pack kernel with `test-backend-ops -o FLASH_ATTN_QSA` packed vs VEC cases plus bit-identity against the old cast path.  A shared-memory region written in a tile body must be accounted for in the same LDS layout the scalar-VKQ path uses; test the derived-mask RDNA3 path with `FLASH_ATTN_EXT` and the reporter's KLD point.

**Numbers (r703 tree `83d4804b88b3af870d192335f29a0e58586c98a1`, derived tip `1148a3feb`, gfx1100/gfx1151/gfx1201).**  Reserve at 192k q4_0 KV: gfx1100 main 428.17 MiB / draft 423.98 MiB (pre-fix 962.77 / 876.86), nodes 6308/201 (pre-fix 6348/205); gfx1151 main 280.79 MiB (pre-fix 967.19), draft 423.98 (pre-fix 875.93), nodes 6308/175 (pre-fix 6348/179).  KLD: q4_0 QSA3 new pack vs old graph cast -0.000010 / 100.000 % (ctx 2560 ub 2048 Qwen4 Swift); f16 wikitext ctx 512 chunks 20 vs r674 base -0.000010 / 100.000 % with `LLAMA_QSA_DENSE_SHORTCUT=1` (pre-fix 2.244 % RMS Δp / 97.941 %); halo stock-vs-fixed 0.001 % / 99.980 % (offset inert on its `nstages > 1` row).  `FLASH_ATTN_QSA` 59/59 and `FLASH_ATTN_EXT` 8141/8141 on both RDNA3 boxes; performance no regression (Qwen4 q4_0 `llama-bench` pp512/pp2048 +1..4 %, tg128 parity/slight gain).

**Record.**  `scripts/numeric-defaults.tsv` rows `r703-qsa3-q4_0-fused-pack`, `r703-fa-derived-mask-lds-rdna3`; `INVARIANTS.md` r703; `patches/README.md` 261230.014; `WORKLOG.md` 261230.014; `CONTRIBUTORS.md` PR #694 / issue #693.

## 155 (r704, contributor PR #695, block `0016`, release `v20-96585a55b-r704`) -- 24-wave prefill attention staging is exact against the prior p3_attn kernel

**Claim.**  `fattn-prefill-rdna3.cu` changes the RDNA3_0 prefill block from 8/12 waves to 24 waves staging three 32-key K/V tiles between two barriers (and rest blocks of 8/12/16/24 active waves), with mask-skip, ahead-loaded scales/cell positions and a rearranged softmax.  It is **not** a new numeric family and not a new default-on mechanism: within the existing RDNA3_0 GQA-16 attention family-switch (`GGML_CUDA_PP_ATTN_RDNA3`) the output is bit-identical to the prior p3_attn kernel, and the decode/verify/short-read split-key path, applicability predicate and switches are unchanged.

**Rule.**  Judge a GPU staging/geometry rewrite whose claim is byte-identical with a two-tree KLD at widths that REACH every dispatched path (full rounds, all rest-block codes, decode/short-read) and the opt-in arm, plus the op matrix and the existing family-switch points; a text hash alone cannot distinguish bit-identity from a moved near-tie and cannot prove the new block mapping covers every width.  Record it `exact` in `scripts/numeric-defaults.tsv` and keep the existing family-switch rows (`r638-pp-attn-rdna3`, `r638-dec-attn-rdna3`, `r687-dec-attn-rdna3-ub16`/`-ub48`) as the outside-family oracle.

**Numbers (gfx1100 tree `6c5d50b81d8c510cc4e7e08ca73dddf87fcf6c94`, derived tip `51967c036`, ROCm 10.2, Glimmer 30B UD-Q4_K_XL, q8_0 KV, `ROCBLAS_USE_HIPBLASLT=0`).**  Two-tree KLD vs r703: prefill ctx 2048 chunks 1 `-ub 192/256/320/448/1024` all **0.000000 / 100.000 %**; decode/short-read ctx 512 chunks 1 `-ub 8/16/48` **0.000000 / 100.000 %** (ub8 record-mode self-noise 0.000001); iq4_nl opt-in prefill ub1024 **0.000000 / 100.000 %**.  Recorded family-switch points reproduce exactly: prefill ub1024 0.000417 / 98.827 % (control 0.000420 / 98.827 %, base PPL 6.2969 / control 6.2939); decode ub8 0.000439 / 98.824 % (control 0.000517 / 98.824 %, base 4.7927 / control 4.7874); ub16 0.000428 / 98.431 % (control 0.000536 / 99.216 %, base 4.7906); ub48 0.000344 / 99.608 % (control 0.000462 / 99.608 %, base 4.7790).  `FLASH_ATTN_EXT` **8157/8157** gfx1100 (adds prefill dispatch widths 192/320/448/576), **8221/8221** gfx1201; gate 84 PASS gfx1100, inert gfx1201/gfx1151.  `llama-bench`: 2048@82K 947.8 -> 993.7 t/s (+4.8 %), 512@82K +4.2 %, 256@82K +5.4 %, depth 0 flat (+0.6 %, noise).

**Record.**  `scripts/numeric-defaults.tsv` row `r704-pp-attn-rdna3-24w`; `INVARIANTS.md` r704; `patches/README.md` 261230.016; `WORKLOG.md` 261230.016; `benchmarks/2026-12-30-pr695-attn-24w-gfx11.md`; `archive/work/pr-695-attn-24w-gfx11-r700/RESOLUTION.md`.
