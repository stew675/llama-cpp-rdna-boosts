# The register — ten items, each with its own oracle

**Read `README.md` §1 (the method) first.** Every item below is a *question answered by a measurement on our tree*,
not a feature to port. The surveyed branch appears only as the reason the question is worth asking — its own numbers
are evidence of a shape, never our result, and no code from it may be used (`README.md` §0).

Each item carries: the question, why it might be worth it *here*, **Step 1** (the measurement to take before writing
anything), what a "hold" would look like in our terms, the **oracle** it owes, and the risks/refusals. Anything that
would touch a block says so explicitly, and every one of those stops for the maintainer's go-ahead.

---

# Tier A — instruments (they make the later items observable)

## I1 — A value oracle per fused pattern: does the fused kernel compute the unfused answer?

**The question.** For each default-on fusion the delivery ships, is there a test that proves the *values* are the
unfused answer — not the text, the values?

**Why it might be worth it here.** `GREEDY-PURITY.md` §116 says a fusion that stopped matching reads the same text as
one that runs, so we observe *liveness* (a `GGML_CUDA_FUSE_TRACE` line, a census) and we trust *equivalence* because
each landing argued it by construction. Those are two different claims and we only test one of them. Our whole-graph
coverage is thin: the delivery adds **5** `test-backend-ops` structs (`test_hc_mix`, `test_hc_combine`,
`test_hc_combine_mix`, `test_indexer_topk_block`, `test_flash_attn_qsa`). Everything else is verified by text plus a
census — which is fine for a *firing* claim and weak for an *arithmetic* claim, exactly where the fused arms do their
own reductions in their own order.

**Step 1.** Inventory, no code: for every fusion the delivery enables by default, name (a) its kill switch, (b) the
census/trace line that proves it fired, and (c) any test that compares its *output values* to the unfused chain. The
third column is expected to be near-empty; the size of that column is the item's value.

**If it holds.** Add whole-graph cases in the shape our fusion matchers read, one per pattern, each building the
unfused node chain and comparing against the CPU reference at the model's own shapes (not synthetic ones): the hc
mix/combine pair, the shared-expert gate fold, the MoE weighted-reduction fold, the GDN conv fold's replay form, the
norm-rows fusion, the gate+up+GLU family, the attention-output gate, the GDN prep/out pair. One case per pattern, at
1 / 3 / 8 / 9 tokens (9 is the "does not fuse" control) — the same convention the existing cases use.

**Oracle.** `test-backend-ops` at the pattern's tolerance, on the fused arm **and** on the kill-switch arm, run by a
`check-offline-tests.sh`-style path so it is a gate and not a habit. Plus one **negative** case per pattern: a
deliberately mis-ordered reduction (or a skipped lane) must fail the case — an oracle that cannot fail is not one.

**Risks / refusals.** A new case is a delivery change (test TUs live in a block), so this is an amendment → ask
first. Do not "cover" a pattern by widening an existing op-level case's tolerance. Do not add a case for a fusion
whose shapes the box cannot build — a case that passes vacuously is worse than none.

**Prereq / size.** None. Medium: ~1 case per pattern, most of the cost is the harness, which exists.

---

## I2 — A fusion-liveness census table: which fusions fired, with which kernel, at which width?

**The question.** Can we turn "did every default-on fusion still fire?" from a per-change argument into a recorded
table we diff?

**Why it might be worth it here.** The delivery has **74** `GGML_CUDA_{FUSE,DISABLE}_*` switches plus a master
`GGML_CUDA_DISABLE_FUSION`. Each one is a matcher that can stop matching for a reason no text arm and no KLD point
can see: a shape guard, an allocator placement, a sibling matcher that got there first, a graph the model builder
reordered. We currently discover that when someone thinks to look.

**Step 1.** Record, for one release, a table of `(model class × arch × token width × fusion-name → count)` from the
existing trace/census lines, on a small fixed set: a dense model, a GDN/hybrid model, a MoE model, a qwen4exp model,
at 1 / 3 / 8 tokens. Diff it against the same table taken after a change. Today's table is the baseline.

**If it holds.** A repo instrument (`scripts/`-adjacent, no delivery code): the table format, a take-it script, and a
`check` mode that fails when a *default-on* row disappears without a decision row. Keep it out of `patches/` — it
observes the build, it is not part of it.

**Oracle.** The table diff itself, reviewed like a `release.json` diff. Any row that vanishes is explained in the
WORKLOG entry for the change that removed it, or the change is wrong.

**Risks / refusals.** It must not become a *pass criterion on numbers* (a count may legitimately move); its claim is
only "this fusion fired at all, with this kernel". The re-base campaigns are its first consumer and they own whatever
it shows them — this campaign does not chase an upstream conflict (`README.md` §0).

**Prereq / size.** Small-to-medium. Blocked only by the trace lines being emitted for all 74 (some are `WARN`, some
`INFO` at `-lv 4`; a few may have no line at all — that gap is itself a finding).

---

## I6 — One expression for "these decode paths off", over 74 switches

**The question.** Can an A/B arm or a bisect name a *family* of default-on decode paths in one variable, instead of
74?

**Why it might be worth it here.** We have a master off (`GGML_CUDA_DISABLE_FUSION`) and 74 specifics. The master is
too coarse to bisect with (it takes the fusion layer away wholesale and changes the graph's launch profile beyond the
question); the specifics are too fine to arm a gate with, so a gate that wants "everything of this class off" lists
them by hand and drifts when a new one is added. `DIAGNOSTIC.md` already catalogues all of them, so the registry
exists in prose.

**Step 1.** Read the catalogue and answer: how many arms in `scripts/` name **three or more** switches, and did any of
them drift (name a switch whose default, or whose owning block, changed since the arm was written)? That number is
the item's value.

**If it holds.** A single reader, resolved once per process, in the delivery's existing env-flag style: a family
selector (`GGML_CUDA_<FAMILY>_OFF=<name>[,<name>…]|all`, one family list per block, e.g. the hc/gdn/q8_1/fa decode
fusions), with the per-feature switches retained as the specific override. Default: inert. It is a **diagnostic
surface**, so it belongs in `DIAGNOSTIC.md` and never in `ENVIRONMENT.md`, and it must not become a configuration
anyone ships.

**Oracle.** A gate arm asserting that the family expression and the hand-written individual list produce the same
text hash and the same census on one model class; and that `=all` is a superset of every default-on decode fusion
(the non-vacuity check). Plus: no default changes.

**Risks / refusals.** A convenience surface that grows a *behaviour* is the failure mode; keep it strictly a
kill-switch aggregator. New variables must not be added to `ENVIRONMENT.md` for it.

**Prereq / size.** Small. It is the cheapest item in the register.

---

## I8 — Long-prompt graph-update robustness: is our multi-token capture policy still safe on our ROCm lines?

**The question.** On a long prompt that crosses many graph chunks, does our multi-token capture *update* path return
a clean update failure, or can it fault inside the runtime?

**Why it might be worth it here.** Our design deliberately captures multi-token graphs up to a node budget and a
token band (`ggml_cuda_graph_is_multi_token()`, `GGML_CUDA_GRAPH_MAX_TOKENS`, `gate-graph-replay-width.sh`). The
survey hit a `hipGraphExecUpdate` fault **inside `libamdhip64`** — a null write rather than an error return — while
updating the chunks of a 112K-token prompt on ROCm 7.2.4 / gfx1201, deterministic per prompt, never on one-token
graphs, and not fixed by re-instantiating changed chunks (their node counts had not changed). We run 10.2 / 10.1 and
have never run a long-prompt arm at that depth as a *robustness* test rather than a throughput test.

**Step 1.** One arm, no code: a prompt that crosses many chunks (32K / 96K / 128K) at our default `-ub`, `-fa on`,
N repeats (3 is enough to call it deterministic), on each validated arch, with graph capture at its default. Record:
completion, coherence, and — on any failure — `libamdhip64` in the backtrace via `check-gpu-faults.sh` and the
journal.

**If it holds (a fault).** Treat it as a delivery bug with our own root cause: our capture band, our node budget, our
chunking. Not as "adopt a one-token-only policy" — that would give up a measured delivery property (`gate-graph-replay-
width.sh`) on another library line's evidence.

**Oracle.** The arm above, added to whichever gate owns capture (`gate-graph-replay-width.sh` or a sibling), with a
completion assertion, not a tok/s assertion. If it passes, the item's output is a recorded fact: the policy is safe
at depth on 10.2 / 10.1, and that is what a future reader needs.

**Risks / refusals.** Do not carry the survey's workaround. Do not run it on a desktop session (idle-box rule) if the
arm also reports a rate incidentally.

**Prereq / size.** Small, mechanical, and independent of everything else. **Cheap to close either way.**

---

# Tier B — fusion and launch exploration (census first, always)

## I3 — Inkling 2 decode: rank the launches before folding anything

**The question.** On Inkling 2 at one token, which launches are left, and which of them are foldable *bit-transparently*
by construction?

**Why it might be worth it here.** Block `0011` ships three Inkling 2 decode fusions (depth-mix preload, loop
controller message view, FILL+PAD) and measured **+11.2 %** tg128 on gfx1201 (41.28 → 45.89) with prefill flat. The
survey's series goes much further on the same model (≈3.6k → ≈1.2k kernels per generated token across its Inkling
cluster) — which says the headroom is in *launch count*, and that we have only folded the first three items of the
list. We have never published a ranked census of what remains.

**Step 1.** A per-token node census on the shipped build (r456 at seeding): Inkling-2-Mini, gfx1201, `-ngl 99`, one token, the
graph's nodes ranked by count × measured cost (the survey's own instrument is a node prof; build ours on
`GGML_CUDA_FUSE_TRACE` + a launch census, not on its patch). 48 layer passes makes this cheap to read. Publish the
table in this campaign.

**If it holds.** Take **one** item at a time, top of the table first, and only if it is bit-transparent by
construction (the same lanes, the same order, the same sums) — the depth-mix preload shape we already use. Candidate
*shapes* the survey's cluster illustrates, to be re-derived against our graph: per-head attention prep of one token;
the SITU activation as one elementwise launch; loop controllers batched without the concat; the layer residual and
the MoE weighted sum inside the one-token conv step; the RMS norm into the depth mix; attention-out projection +
conv step; the one-token conv step carrying its state; `MUL(x,w) → L2_NORM → SCALE`; `TANH+MUL` as a fused unary.
Each lands as its own commit, its own census line and its own kill switch — never as one bundle, so a bisect stays
possible.

**Oracle.** Per item: one text hash across the fused arm, the kill-switch arm and the pre-change build; a
`FUSE_TRACE`-style census line proving it fired and suppressed by its own switch; the non-Inkling control inert; and
`gate-inkling-decode.sh` extended by the new arms (its section A/B pattern is exactly this). Bit-identity to the
*fused arm it replaces*, not merely to "some earlier build".

**Risks / refusals.** Several items in that cluster are only reachable on a shape our box can hold (a 24 GiB card
needs a sub-Q8 Inkling file, already a recorded trap in `gate-inkling-decode.sh`). Do not adopt its two
numeric-moving Inkling commits. Do not merge two items to make one number look better.

**Prereq / size.** Step 1 is hours; each fold is a small kernel plus a matcher plus a census. **Largest aggregate
value in the register**, and the model is one we already gate. Block `0011` → ask.

---

## I7 — Small-K matvec: re-derive the RDNA4 shape table at the shapes our fusions create

**The question.** After our fusions, the matvecs we launch have shapes that did not exist when the RDNA4
rows-per-block / warp-count table was tuned (`K = 256` hyper-connection up, `K = 512` expert down, 1..8 columns).
Is the table still right there?

**Why it might be worth it here.** We ship a large RDNA4 mmvq weight rule, a decode grid and a ksplit, but a table is
only right for a region — and a *fusion* is what changes the region under it. The survey's own series is the
cautionary shape: it extended `small_k` on RDNA4 for a measured win, then the next commit **reverted it for
multi-iteration rows** with per-shape µs (a row needing several iterations per warp is slower than the whole block).
Both readings were right for their region, which is why this is a sweep and not a fix.

**Step 1.** `test-backend-ops perf` on `MUL_MAT`/`MUL_MAT_ID` over the shapes the fusions actually produce —
`(type, K, nrows, ncols)` with `K` ∈ {256, 512, 2048}, `ncols` ∈ 1..8 (plus 9 as the boundary control), weight types
Q8_0 / Q6_K / Q4_K — against the current table, both arms selected by the existing switches. No code: a table of
µs and GB/s, read against the region rule.

**If it holds.** The win belongs in a **band-uniform** knob (`nwarps`, `rows_per_block`, or a region predicate), never
in where MMVQ stops and MMQ starts (`GREEDY-PURITY.md` §118). A per-shape special case inside the decode band is a
refusal: two arms of the same family that differ by shape are a speculator's divergence waiting to happen.

**Oracle.** `test-logits-width-probe RS=0` reading maxdiff **0** at the swept widths *and* at the 256-cell boundary;
`gate-spec-purity.sh` (`plain == draft-mtp`) on the verify widths for the arch under test; `gate-prefill-logits.sh`
unchanged; and `test-backend-ops -o MUL_MAT -p type_a=<type>` on the tuned type.

**Risks / refusals.** A win at a shape the delivery does not serve is not a win (name the model/layout in step 1). A
region rule measured on one arch is that arch's rule — no cross-arch extrapolation, which is the mistake §118 records.

**Prereq / size.** Small-to-medium, CPU-bound (one build, one bench matrix). Block `0003` → ask.

---

## I9 — Qwen4 QSA layer: what does the k-pool write still cost?

**The question.** In a qwen4exp QSA layer, how many launches does the k-pool cache write chain take, and are they
foldable bit-transparently?

**Why it might be worth it here.** Block `0010` owns the qwen4exp hyper-connection / lightning-indexer / QSA family and
block `0004` the FA family, and our QSA work so far is about *correctness* of the derived visibility (issue #445,
`gate-qsa-multiseq-purity.sh`) and about the sparse arm's reachability. The per-layer cache **write** is a
launch-count question we have not asked: the survey's chain is `FILL → CONCAT → SET_ROWS → GET_ROWS → CONT → ADD×n →
SCALE → RMS_NORM → MUL → ROPE → SET_ROWS`, and it reports folding it to one launch per QSA layer.

**Step 1.** A per-layer launch census at 1 / 3 tokens on a qwen4exp model: name every node the QSA layer builds, with
its count. Our graph differs from upstream's (merged layouts, the hc quantize floor, the row-concat band), so the
chain in our tree must be read off our tree — the survey's chain is a hypothesis about ours, not a description.

**If it holds.** One kernel for the chain, with the **rotation rounded to f32 before the f16 store** — the survey
records the trap explicitly: without a barrier hipcc folds the conversion into `v_fma_mixlo_f16` and roughly 1 in
2.5k pooled keys moves one f16 ulp. That is a `#pragma clang fp contract(off)`-class item in our tree (we already
carry one for the rope/SetRows fold, `GREEDY-PURITY.md` §41), and it must be an explicit, tested decision here.

**Oracle.** Byte-identical **pool contents** is the real oracle (not only text): a per-call compare of the pool
tensor between the fused and unfused arms over a few hundred calls, plus the text hash and a census line; and
`test-backend-ops` at the pool's own shape. If the pool cannot be compared directly, the arm does not land on text
alone.

**Risks / refusals.** A fused cache write is the class where a one-ulp difference is invisible for hours and then
flips a near-tie; the f16 rounding argument is the whole item. Do not fold the write while it is still the only
producer of a tensor other code reads back.

**Prereq / size.** Medium. Block `0010` → ask.

---

## I10 — MoE layer: is the shared-expert structure still one launch per layer too many? (may already be closed)

**The question.** In a MoE layer at one token, how many launches does the shared-expert path still cost, and is the
gate/sum fold we ship (r441) already the cheapest structure?

**Why it might be worth it here — and why it may be a no-op.** r441's shared-expert fold already recomputes the gate
inside the `HC_COMBINE` + `HC_MIX` that reads its ADD, so the gate launch is gone on the qwen4exp path
(`GGML_CUDA_FUSE_HC_SHEXP_GATE`, `GGML_CUDA_HC_SHEXP_LOG`). The survey instead runs the shared expert as an **extra
channel of the routed-expert kernels** (1..3 tokens), which is a different structure and only partly overlapping with
ours — our routed decode kernel, MMB routed prefill and the fold each own a piece of that epilogue. This item's most
likely honest outcome is "already closed, here is the arithmetic", and that is a result worth having.

**Step 1.** The census: `GGML_CUDA_HC_SHEXP_LOG=1` plus a per-layer launch count at 1 / 3 / 8 tokens on the MoE
qwen4exp build, and the same on a non-hc MoE (Flash-Next) where the fold does not apply. Count what is left per
layer and attribute each launch.

**If it holds.** Only then consider whether a channel-per-expert structure beats our fold on *our* shapes — and it
must beat it under our oracles, not theirs.

**Oracle.** Text hash + `gate-prefill-logits.sh` (`--ab` on the fold's switch) + `gate-host-pool.sh` (the MoE
epilogue touches the take-over path) + the launch census non-vacuity.

**Risks / refusals.** This is the item most likely to be *already done in a different shape*, so it must not start
with a design. Our `hc_*` quantize floor (r455) changes which files reach the fused epilogue at all — measure on the
file the delivery produces, not on a stock quant.

**Prereq / size.** Small for step 1; large if it holds. Block `0006`/`0010` → ask.

---

# Tier C — needs a decision before it needs code

## I4 — The QSA decode crossover on gfx1201: is "dense decode at every depth" still right?

**The question.** The delivery picks a dense or a sparse decode arm per arch from a **constant measured three months
ago** (`qsa_dense_decode_until`: gfx1151 → 32K, everything else → `1<<62`, i.e. dense at every depth). Both sides of
that comparison have been reworked since. Is the constant still right?

**What our tree actually ships (the thing to get right before touching this).** Sparse attention at head 256 on RDNA4
is **not** missing — it is the delivery's own QSA path: `qwen4exp_qsa_sparse()` (default on, `LLAMA_QSA_SPARSE_FA`),
gated on `flash_attn` plus the acting backend accepting the op, with the fused `GGML_OP_INDEXER_SCORE` / `INDEXER_TOPK`
kernels behind it. What is stale is the **policy over it**: `src/models/qwen4exp.cpp`'s decode crossover.

**Checked against r456 (this campaign's seed tree).** The constant is unchanged in block `0010` of
`v18-8e821c729-r456` — `qsa_arch_gfx() == 0x1151 ? 32768 : (1 << 62)` — so the item is stated against the current
release and not against r455. Two neighbouring items are the maintainer's, not this one's, and must not be folded in:
`TODO` #458 (`qsa3`'s packed-WMMA prefill is not the VEC QSA kernel's numbers — a **family switch no gate owns**, a
different mechanism in the same family) and `TODO` #459 (the derived indexer pool's fill is not the per-op chain's
numbers). Both are `qsa3`/pool numerics; this item is the dense-vs-sparse arm choice. If `I4`'s re-measurement is run
beside either, keep the arms separate — a crossover reading taken on a tree whose qsa3 or pool arm is mid-repair is
not a crossover reading.

**Why the constant may be stale — the delivery has already revised it once, and the record itself says moving
numbers are normal.** The tree's comment names the measurement basis; the record itself is explicit: *"Soar: QSA for
prefill ALWAYS (wins from ~8K … +181 % @160K); dense for decode ALWAYS (qsa trails a flat ~7-8 % at every depth
8K-160K)"*, with the Halo crossover at ~64K. Two things then happened to that same table: the gfx1151 half was
**revised down to 32K** by the derived indexer cache, and the record carries its own warning that the crossover is
build- and KV-type-dependent (*"this bf16/current-build halo table flips the old f16-era regime data … both the KV
type and the newer build moved it"*). So the constant is a moving quantity, and the sparse side has already moved it
once. Since then, on the **dense** side: the tile band and its fetch-ahead variant, the padded GQA-6 tile fold, the
RDNA tile/MMA band+GQA dispatch rule, the native K/V row loaders, the grid-stall pad, and the opt-in `kv_rows` path
(a measured loss, off). On the **sparse** side: the derived indexer cache, the fused indexer scorer over quantized
keys, native-K/V dequant inside the sparse read, the attendance pool taking the sparse arm, the per-sequence derived
visibility (r451), and the streaming-cache decode-arm default (B2). A gap that reads **flat in depth** is a *per-step*
constant, which is exactly the kind of number a per-step kernel win on either side moves.

**Two couplings that make this a policy item, not a kernel item.**

1. **The verify band is tied to the decode arm.** A speculative verify batch must take the dense decode arm whenever
   the W=1 decode does (`QSA_DECODE_BAND`, widened by `cparams.n_rs_seq + 1`; `LLAMA_SPEC_ALIGN_WIDTH_BAND`). Any
   crossover change must hold at W=1 **and** at the verify widths, and a design that gives the two arms different
   widths inside one family is refused on `GREEDY-PURITY.md` §118 grounds even if it measures faster.
2. **Dense and sparse decode are different attention regimes**, so their greedy text differs *by construction*
   (§45/§63). The oracle is arm-against-forced-arm, never a dense-vs-sparse text diff.

**Step 1.** Re-run the crossover in the shape the original tables used — **[`../../archive/work/wip-archive/qwen4exp/discovery/2026-09-07-qsa-dense-crossover-tables-soar-halo.md`](../../archive/work/wip-archive/qwen4exp/discovery/2026-09-07-qsa-dense-crossover-tables-soar-halo.md)**
is the protocol of record: `pp2048` *at depth* for prefill (the record explicitly rejects the whole-prompt banner
shape) and interleaved forced-dense vs forced-sparse decode at 8K / 16K / 32K / 48K / 64K / 96K / 128K / 160K. Its
decode arm ran `tg64` and it flags box drift on that number, so extend to **`-n 200`** and keep the alternation. On
gfx1201 at **1, 2 and 3 devices** — the original was 3× R9700 only, and a single-card or 2-card split is a different
regime — plus gfx1151 to confirm the 32K arm still holds. Arms: default (dense), `LLAMA_QSA_DENSE_DECODE_UNTIL=0`
(forced sparse), and `LLAMA_QSA_DENSE_DECODE_STREAM=0` as a control where the cache streams. Idle box; timing arms are
exclusive.

**If the crossing moved.** The change is **one constant plus its comment** (and: `LLAMA_QSA_DENSE_PREFILL_UNTIL`
stays 0 — prefill is always QSA by policy). Oracle: forced-sparse hash == the sparse arm's, default hash == the dense
arm's, both coherent; per-step ms at depth is the decision number, not a mixed run's tok/s;
`gate-qsa-multiseq-purity.sh` still green (the sparse arm must read bit-identical logits to the uploaded mask on a
multi-sequence batch); and the record updated with the new tables and the tree they were measured on. If the crossing
has *widened* against sparse, that is equally a finding — it makes the constant load-bearing rather than arbitrary.

**If it did not move.** Also done: a re-measurement with a date, which is what the next three months will need
anyway, recorded against the old table so the next reader sees two points and not one.

**Risks / refusals.** Do not answer this by instantiating upstream's GCN tile-sparse arm: that arm is inert on RDNA
for a **reachability/purity** reason (a compile-time gate so it cannot be built rather than merely unselected, and
`TODO` #409 records a width-dependent selection rule still owed inside it), not for a speed reason — the two
questions are unrelated and this item is the policy one. Do not evaluate at one device count. Do not take the
surveyed branch's 2/4-query sparse tile dispatch as given: our `ncols1` feeds `ntiles_x` → `blocks_per_wave`, the
non-bit-identical class by definition. Do not tune the sparse arm's kernels *and* the constant in the same
measurement — that is two items.

**Prereq / size.** One build, a model with a QSA layer, ~16-24 timing cells at depth, three device counts. Medium;
the change it might produce is a one-line constant.

---

## I5 — Long-context ubatch memory: what does the relative-position-bias chain cost us, and is a new op the only way?

**The question.** For a prompt batch on a model with a relative-position bias table, how much compute buffer does the
`GET_ROWS → PERMUTE → CONT → ADD → CAST` chain reserve as a function of `-ub` at 32K / 96K / 128K — and can our
allocator or our slab give back that reservation without a new ggml op?

**Why it might be worth it here.** The chain is fused at run time, but the *allocator* still reserves every link at
full size: the survey prices it at tens of GB at a 131k context and `-ub 512`, which is what forces a smaller ubatch —
and the win is a *prefill-at-depth* win, not a decode one. We ship Inkling 2 fusions (block `0011`) but nothing that
touches this chain's footprint, and our memory model is not upstream's: the movable-boundary slab, the carve/reserve
policy and the compute-buffer drop all decide what that reservation actually costs.

**Step 1.** Print the reservation, don't guess it: the graph's compute-buffer size (`-lv 4`'s reserve line, or
`GGML_SCHED_DEBUG`) for the chain at `-ub` ∈ {128, 256, 512} × depth ∈ {32K, 96K, 128K}, in both slab modes, against
the same model's weights. Then the arithmetic: what ubatch does the card actually allow if the chain costs only its
F16 result?

**If it holds.** Four options, cheapest first, and the item's job is to price them before choosing:
(a) an **allocator-side** saving — the intermediate is dead after the cast, so teach the rule that lets the chain's
links share one buffer (no new op, no backend problem); (b) a view/in-place allowance in the graph builder; (c) a new
op with a **capability gate** so a backend without it keeps the unfused chain (the survey's version is CUDA/HIP + CPU
only and has no gate, which by our scope policy would leave a 512-token bias on the CPU on Metal/Vulkan/SYCL);
(d) a model-side graph change only for the arch that has the table.
(a) and (b) are preference-order; (c) is a block decision and the last resort.

**Oracle.** The compute-buffer number itself (the item's whole claim), plus text + `gate-prefill-logits.sh` at the new
ubatch, plus the non-CUDA-backend fallback exercised (that a backend without the mechanism still produces the same
text on the CPU path), plus `gate-node-budget.sh` if graph nodes move.

**Risks / refusals.** A memory win that needs a new op pays for itself twice: it changes `ggml.h`, every backend's
`supports_op` and the generated docs. Do not take (c) without (a)/(b) measured and refuted. Do not bundle it with a
prefill-speed change — the number is the reservation, and a throughput delta is a different item.

**Prereq / size.** Medium for step 1 (one build, a printout, arithmetic). Structural for (c). **Decision first.**

---

## Cross-item notes

* **Every tier-B item ends in a delivery change and therefore in the maintainer's decision** — a measured win is not
  approval to cut, add or renumber a block (`AGENTS.md` → *Report findings before shipping*).
* **Tier A items are the reason tier B's claims are checkable.** If only three items are ever done, do `I1`, `I2` and
  `I8`: two instruments and one cheap robustness fact.
* **A refuted item is a finished item.** It keeps its numbers and its harness in its section here, a
  `CLOSED (refuted)` line, and (where it corrected a claim) an `INVARIANTS.md` correction. Nothing in this register
  is allowed to become a stub — when the campaign is done, the whole directory moves to `archive/work/`.
