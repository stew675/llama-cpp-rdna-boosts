# archive/work/mixed-ce-allreduce — a `-sm tensor` split that crosses architectures, served by a cross-architecture collective module (PROMOTED at r463; `TODO` #456 retired)

> **PROMOTED at r463 (2026-12-09) and moved here from `wip/mixed-ce-allreduce/`.**  S6 (the cut into block `0016`) is
> DONE, the six gates were re-run on the release tree `a5518b84` (the campaign's own graded tree `4cc3de75` plus the
> Windows loader shim and the two record-honesty fixes), and `TODO` #456 is retired.  §15's runbook is the step list
> that was executed; §14 stays the design of record.  Two statements in this file are now history rather than state:
> the module is opened through a platform shim (`multi-ar-dynlib.{h,cu}`) so Windows builds carry it too, and the rank
> table records ownership and stream separately (§14.3's two deferred items, fixed in the cut).  The tree ids quoted
> in §14.3 are the campaign's; the release's are `a5518b84` (tree) and `1de847b36` (tip).

**Read in this order: §0 (the decision and why), §14 (the design and the step order), §13.0 (the handoff, and where
everything lives).**  Everything else is the record behind them.

**Status.** REFRAMED 2026-12-09: the plan of record is §14, a module that holds only the collective's kernels for every
architecture, with `mixedce`'s per-rank exchange kept as the **fallback** transport.  The work is a **working-tree diff
in `/home/stew675/llama-r462`** (see §13.0); **nothing in `patches/`, nothing applied to the fork, no block cut**.
`TODO` **#456** is the handle; GitHub issue #453 is the report.  The defect, the RCCL evidence and the rejected
alternatives are §1-§3, and they are unchanged by the reframe.

**§14 S1-S3 AND S5 ARE DONE (§14.1, §14.2, §14.3).**  S1: the module links at all eleven image arches with no unresolved
symbol, is **700 KiB** (479.5 KiB of device code, 42.2-46.1 KiB per arch), and on gfx1201 its all-reduce reads
**byte-identical** results to the per-arch library's.  S2: the ABI, the CMake target, the private `dlopen` with its
version word and latch, the census that names the transport, and the image copy are built; a mixed split runs with the
module (`transport=multi-ar`) and falls back cleanly without it (`transport=mixedce`).  S3: the module serves the
**whole** collective, one launch per rank, and on 2 x R9700 with the 9B it reads **89.64 tg64 against the delivery's
89.96 (-0.4 %)** with prefill **+0.3 %** and the 9B oracle text unchanged; on the mixed shapes it is +2.4 % and
+9.6 % at decode.  **S5 (§14.3): all six gates PASS on tree `4cc3de75`**, including the `-DGGML_HIP_RCCL=OFF` build
and one container build that proves the `.devops` module step and the loader rule inside the image.  **Next: S6, the
block cut into `0016`** (the maintainer's decision, taken 2026-12-09); the release actions (tag, fork refresh, image
publish) are a separate sign-off.

**How new text in this file is written (maintainer's request, 2026-12-09).** Use Simplified Technical English: short
sentences, one fact or one instruction per sentence, active voice, plain words, no metaphors, no nicknames. Define a
term the first time you use it. Older text in this file does not follow this rule yet.

## 0. THE DECISION (2026-12-09, the maintainer's ruling): the answer is a cross-architecture COLLECTIVE module

**Read this first. §4 below is SUPERSEDED.**  The campaign's design of record is §14.  Everything in §1-§3 and
§5-§13 stays valid: the defect, the rejected alternatives, the measurements, the defect scoreboard, the verify hook,
the gate arms and the r462 re-base.  What changed is the *transport*: a per-rank exchange over the public backend API
cannot match the delivery's decode rate, and a campaign whose result is slower than a hand-built fat library will not
be used.

**The measurement that forced it.**  On two R9700s, 9B Q8_0, same build, `llama-bench -p 512 -n 64`:

| arm | tg64 | note |
|---|---|---|
| delivery default (the CE chain: the internal fused pipeline at decode) | **89.5** | one fused kernel per rank per collective |
| `mixedce` (per-rank graph + peer DMA, after every fix in this file) | **69.4** | three dependent steps per collective |

`mixedce` is **-23 % at decode**, and prefill is at parity (-1.3 %).  Four candidates were measured and eliminated:
r454's caller bracket (**was** 25 % and is fixed, §7.11), the public-API graph dispatch (**0 %** — 68.58 native
against 68.39 graph on the same cards), the bf16 staging kernel (**0 %** — the fp32 wire reads 69.61), and moving the
copy to its own stream (**much worse** — 69 becomes 35).  What is left is structural: the internal pipeline overlaps
the next collective's copies with this one's add (a chunked, event-pooled, double-buffered pipeline), and a
three-step sequence with a barrier per collective cannot.

**Why the internal pipeline cannot simply be armed for a mixed set.**  It does
`static_cast<ggml_backend_cuda_context *>(backends[i]->context)` and launches **its own** `add_kernel` on every rank.
One per-arch library holds one instruction set, so on a foreign rank that launch is `invalid kernel file` — the r401
trap.  A fat library works across architectures for one reason: both instruction sets are in one module.  The per-arch
split gave that up deliberately, to link at all (the 2 GiB TLS ceiling, `INVARIANTS.md` r401).

**The design of record, in one paragraph.**  Build **a cross-architecture module that holds ONLY the collective's
kernels** — the all-reduce pipeline and its add/convert kernels, for every architecture in `ROCM_DOCKER_ARCH`, a few
hundred kilobytes per arch instead of ~351 MB.  It is not a backend and the loader never sees it as one: the comm
layer `dlopen`s it privately, and only when a mixed split is created.  A homogeneous split keeps using its own
library's copy, so every shipped rate is untouched.  `mixedce` keeps its rank table, its comm-owned streams, its
event ordering, its wire, its census, its latch and its kill switch; the three per-rank call sites (`stage_rank`,
`add_chunk`, `convert_rank`) stop dispatching a graph through a foreign backend and **launch a kernel from this
module** on that rank's device instead.  That is the same single-kernel-per-rank structure the fat library has, which
is why it closes the decode gap by construction rather than by tuning.

**The novelty, stated as a property rather than a claim.**  The library split exists to make one module per
architecture linkable.  The bounded module keeps the split everywhere it matters and crosses it for exactly one
thing — the collective — so a split that spans architectures stops needing either RCCL or a per-user source build.
That property, not the all-reduce algorithm, is what this campaign is for.

**What `mixedce` becomes.**  It stays, and it is load-bearing: it is the **fallback** when the module is absent or its
ABI does not match (a build without it, a third-party image, a hand-built tree), and it is what makes the non-fat case
work at all.  Its per-rank-DMA form is also the correct answer for a split whose foreign rank cannot be reached any
other way.  The latch, the census and the kill switch all keep their meaning; the census gains one field naming which
transport served the call.

**Why not "accept the gap".**  The maintainer's ruling: the reporter's fundamental problem IS decode, so a mixed path
that is 23 % slower than a hand-built fat library leaves the standing recommendation as "compile your own fat library",
which is what this campaign exists to remove.

**Step 0 is DONE** (§7.4). **Step 1 is DONE** (§7.5): the arm is correct on its oracle shape. **Step 1b (the
asynchronous exchange) is DONE** (§7.6): the arm-9 shape read **25.29 t/s** tg256 against step 1's 12.51 (**2.02x**)
and the mixed pair was at parity or better on both axes. **Step 1c is DONE** (§7.7): the 3+ rank exchange now holds
one value on every rank, the arm serves every rank count, and the verify hook is a usable oracle. Steps **2-6** are
open (§9).

**The design in one sentence.** A new all-reduce arm, **`mixedce`**, reachable **only** when a split's devices come
from more than one per-arch backend library: it keeps the copy-engine arm's *shape* (reduce-scatter, then all-gather,
over bf16 staging) but **every per-rank kernel runs on that rank's own library through the public backend API**, and
the chunk exchange is a peer DMA issued by the comm layer. No library launches a kernel on a device it does not
serve, and RCCL is never involved.

**Why a new arm and not a fix to `ce`.** The copy-engine implementation (`ggml_backend_cuda_comm_allreduce_ce`,
`ggml-cuda.cu:6606`) is the delivery's best-measured all-reduce on 2 and 3 homogeneous cards (27B Q8_0 3-device
pp2048 2227 vs RCCL 2187; dense decode 42.2 vs 38.6 t/s against the P2P chain, `TODO` #109). A new arm cannot move
that. `mixedce` shares the *algorithm* and nothing else.

---

## 1. The defect this replaces

Reported as GitHub issue **#453** (`@slavap`): a Radeon Pro V620 (`gfx1030`) plus two RX 7900 XTX (`gfx1100`),
27B Q8_0, `-sm tensor -ts 1/2/2 -dev Rocm2/Rocm0/Rocm1`, `GGML_CUDA_ALLREDUCE=ce`.

| build | prefill / decode | what ran the all-reduce |
|---|---|---|
| pre-r401 image, ROCm 10.1 (the reporter's "it used to work") | **pp2048 1493.51 / tg256 31.00** | the **copy-engine** arm. One fat library served all three devices, `ALLREDUCE=ce` returned before RCCL was initialised at all (`ggml-cuda.cu:7369`, "RCCL never brought up") |
| r453 (the mixed comm domain is *declined*) | 90.99 / 17.82 | the Meta backend's generic per-device reduction (the "butterfly", `ggml-backend-meta.cpp:4795`) — correct, ~16x slow |
| r454 (the mixed split is *served*, by RCCL) | dies | RCCL. `-ts 1/2/2` prints `a4ba7598973d:13:13 [0] [FATAL ERROR]: HIP failure: 'the operation cannot be performed in the present state'` and stops; `-ts 1/1` (both cards, one library) is fine at 1831 / 39.47 |

Three facts about that trap, each verified:

* the `hostname:pid:tid [dev] [LEVEL]:` prefix is a format string **inside `librccl`** (`ncclDebugLog`, `.rodata+0xf6eee`
  on the 10.2 lib here), so the failing call is RCCL's, not ours. The text is `hipErrorIllegalState` (401)
  (`include/hip/hip_runtime_api.h:166`, string table in `libamdhip64`).
* the delivery's **own** record already names one mechanism for exactly that error (`ggml-cuda.cu:5979`): RCCL
  >= 2.30.4 refusing to dispatch a kernel whose code object declares `hidden_hostcall_buffer` on a PCIe root port
  without AtomicOp completer support (ROCm#6520). **Checked here and ruled out for our lines:** both
  `/opt/rocm-10.1.0-gfx120X/lib/librccl.so` and the 10.2 one carry **zero** `hidden_hostcall_buffer` notes
  (`readelf -n`, no `hostcall`/`__ockl` strings). Confirm on any reporting box with `dmesg | grep -i "PCIE atomic"`.
* the remaining candidate is RCCL itself across two architectures, which upstream does not validate: AMD's own answer
  on **rccl#2138** is that they have no such setup to verify; **rccl#2189** (open) has a gfx1200 + gfx1201 process
  where `ncclCommInitRank` succeeds and the **first collective** fails on the non-primary-arch device, with the
  co-rank then blocking forever in `ncclGroupEnd`; **rccl#876** is the same class with `hipErrorNoBinaryForGpu`.
  In 10.2 (RCCL 2.32.3, against 10.1's 2.30.7) the algorithm, protocol, unroll factor and CE eligibility are all
  resolved **per rank from `comm->archName`** with no cross-rank negotiation.

**The reframing that matters.** "10.1 works, 10.2 does not" is confounded twice, and the reporter's own logs show it:
10.1 was retired 2026-11-23 and the per-arch library split arrived at r401 on 2026-12-01, so no 10.1 image can carry
it (his 10.1 `backend` column reads `ROCm`, the r453/r454 ones read `ROCm,ROCm` — one entry per loaded library); and
his command selects `ce`, which on one fat library never brought RCCL up. **What changed is the library split, not
the ROCm version.** r454 then replaced the arm that used to carry this configuration with one that upstream does not
support, on a code path no box of ours can reach (§6).

**Why the libraries are separate at all — this is a design decision, not packaging taste.** One `libggml-hip.so` that
holds the device code for every architecture of the image cannot LINK: x86-64 has no 64-bit TLS relocation, so `.got`
must lie within ±2 GiB of every thread-local reference, and `.got` sits after the device bundles (~351 MB of device
code per architecture). Measured: 4 architectures 1.45 GB links, 5 architectures 1.80 GB links, 6 architectures
2.15 GB **fails** (`R_X86_64_GOTTPOFF out of range`), and the image covers 11. The **per-architecture library plus the
on-demand dynamic loader are ONE design, adopted as the answer to that ceiling** (`INVARIANTS.md` r401: "the way out of
that ceiling is one backend library PER ARCH, and the loader takes the union"). Two facts follow, and both matter to this
campaign: (a) an image is many libraries on purpose, so a split that spans two architectures spans two libraries and
that is a permanent property of the design, not a defect to remove by merging them back; (b) the loader must never
open a library it will close — opening registers a fat binary and closing unregisters it, and with 3 or more candidates
the runtime binds kernels to the wrong module (`invalid device function`), which is why `libggml-hip-arch.so` (runtime
API only, no device code) reports the visible architectures first and only the matches are opened. A library that holds
two architectures is possible (§3, kept as the stopgap), but it does not change (a): it only chooses which pairs avoid
the crossing.

## 2. What the tree does today (read this before writing any code)

1. **The mixed split forces RCCL.** `ggml_backend_cuda_comm_init` resolves a rank another library owns through the
   public device props (PCI bus id → runtime ordinal, `ggml-cuda.cu:5785`) and sets `mixed_ranks`
   (`ggml-cuda.cu:7535-7600`). The mixed branch (`~7608`) then admits **only** the RCCL FP32 arm and declines if
   RCCL is absent or the probe does not dispatch. That branch, and the probe at `:6290`, are what this campaign
   replaces.
2. **The generic path is already correct and already per-rank.** `allreduce_fallback`
   (`ggml-backend-meta.cpp:4795`) exchanges slices with `ggml_backend_tensor_copy_async` and does each rank's `ADD`
   as a one-node graph **on that rank's own backend**. That is why r453 is correct at 91 t/s. It is also the
   mechanism `mixedce` reuses for its arithmetic.
3. **The copy is host-staged because of one `return false`.** `ggml_backend_tensor_copy_async`
   (`ggml-backend.cpp:1292`) calls the *destination* backend's `cpy_tensor_async` with **both** backends; the CUDA
   implementation (`ggml-cuda.cu:10754`) bails at `if (!ggml_backend_is_cuda(backend_src) ...) return false;` and
   `ggml_backend_is_cuda` is **guid**-based (`:13253`) with the guid folding the arch list into its tail (r453's
   second fix). Base then synchronises both backends and stages through host memory (`ggml-backend.cpp:1308`).
4. **`ce` itself cannot be armed on a foreign rank, by construction.** Every buffer, event and kernel launch in it is
   `dev_ids[i]` (`ggml-cuda.cu:7282`), and `dev_ids[i] == -1` for a foreign rank, so `ggml_cuda_set_device(-1)`
   asserts. The CE *algorithm* is architecture-agnostic; that *implementation* is bound to one library.

## 3. What is NOT the fix (decision register — do not re-litigate without a new measurement)

| candidate | verdict |
|---|---|
| **RCCL across libraries** (r454, shipped) | **DELETE it in this campaign's change.** Upstream does not validate a mixed communicator (rccl#2138/#2189); our gate cannot reach the path (§6); and the failure mode is uncatchable — RCCL logs FATAL and the co-rank can spin, so the process dies or hangs at model load. Two mixed arms would also be the ambiguity that bites later. |
| **compile RCCL out of the image** (`-DGGML_HIP_RCCL=OFF`) | **Rejected.** It removes the crash and leaves the split on the butterfly (91 t/s, i.e. exactly r453), and it charges the *supported* homogeneous configurations the RCCL ring: `select_arm` then always falls to the copy engine, which is 809 vs 604 t/s on Flash-Next IQ4_NL `-ncmoe 20` and 555 vs 414 at `-ncmoe 32` (the numbers recorded at `ggml-cuda.cu:7460`), plus the `ce` chain's own fallback. Strictly worse than "keep RCCL, do not use it on a mixed set". |
| **pair libraries** (one library holding two arches, e.g. `libggml-hip-gfx1030-gfx1100.so`) | **Not the fix; keep it as the fallback if `mixedce` cannot be made useful.** It is feasible and cheap in image terms (757 MB at two arches against ~790 MB for the two singles, and the link ceiling is 4-5 arches per `INVARIANTS.md` r401 — a *pair* was never the problem), the loader already selects by filename tokens (`ggml-backend-reg.cpp:644`), and it would need only a covering-set preference. But it is a packaging fan-out that leaves the mixed *code* path unexercised, and it does not fix the class, only the pairs we choose to publish. **It is, however, the workaround we gave the reporter** (a source build with `AMDGPU_TARGETS="gfx1030;gfx1100"`, issue #453 comment of 2026-12-08) — see §8. |
| **a DMA transport for the butterfly** | **Rejected as the target.** Smaller (one branch in the copy hook) and bit-neutral (same summation order, so the same text), but it keeps the butterfly's traffic: for `n` ranks it moves a fold-in, `log2` rounds of full-size copies and a copy-back to the excess ranks, against `mixedce`'s `2(n-1)/n`. A cheap step whose shape is then thrown away is the same work twice. The butterfly stays as the **fallback** arm. |

## 4. The design (**SUPERSEDED 2026-12-09 — see §0 and §14**; kept because §5-§13 refer to it)

**Selection and lifecycle.** `mixedce` is installed as `try_allreduce` by `ggml_backend_cuda_comm_init` when
`mixed_ranks` is set — i.e. by circumstance, not by an env value. `GGML_CUDA_ALLREDUCE` keeps its meaning for
homogeneous sets and is *reported* (once) as unavailable for a mixed one. The r454 mixed-RCCL branch and its probe
are removed in the same change.

**Per-rank ownership.** One indirection table is the whole discipline: for each rank, `rank_physical` (runtime
ordinal), `rank_stream` (a comm-owned stream for a foreign rank; the rank's own compute stream for an owned one),
`rank_owned`, and `backends[i]` (the `ggml_backend_t`, which is the public handle every per-rank operation uses).
`rank_physical`/`rank_stream`/`rank_owned` already exist from r454 (`ggml-cuda.cu:5826-5837`); what is new is that
they carry the **kernel work** as well as the collective.

**Algorithm.** Keep CE's shape exactly:

1. stage this rank's contribution into a **send buffer allocated through that rank's own backend**
   (`ggml_backend_alloc_buffer(backends[i], n)`, `ggml-backend.cpp:742`), converted f32 → bf16 by a one-node `CPY`
   graph on that backend (`supports_op` accepts F32/BF16/F16 in both directions, `ggml-cuda.cu:13758`);
2. **reduce-scatter**: for each peer `p`, the comm issues `cudaMemcpyPeerAsync` of my chunk `c(p)` into `p`'s
   receive region, from a comm-owned stream with the destination ordinal current — a runtime call, no kernel;
3. each rank **sums the received slices** as an `ADD` graph on its own backend (an `n-1` chain or a small tree; the
   butterfly's `push_data` is the precedent);
4. **all-gather**: the comm issues the DMA back;
5. convert bf16 → f32 into the caller's tensor with a `CPY` graph on that rank's backend. **One** conversion after
   the gather, not per rank before it: every rank must read the *same* bf16 bytes, which is the property the
   homogeneous CE arm gets from both ranks converting the same wire bytes.

**The wire.** bf16 by default (prefill is the bandwidth-bound case; an fp32 wire doubles the transfer), with
`GGML_CUDA_AR_MIXED_CE_WIRE=fp32` as the exact-fallback arm. Precedent: `q8ce` (`ggml-cuda.cu:6360`) — a wire is an
algorithm property, and a lossy one is never implicit.

**Ordering.** A collective cannot be ordered against a foreign compute stream, so each call is bracketed:
`ggml_backend_synchronize` on every rank before the exchange (public API, r454's bracket) and a comm-stream sync
after. r454's `rank_stream`/`own_streams` machinery is reused as-is.

**Fallback, latched.** If any step declines — a peer copy the driver's grants do not cover
(`ggml_cuda_slab_peer_copy_ok`, `ggml-cuda.cu:10793`, the VMM hazard the copy hook already guards), an allocation
failure, a rank that cannot be resolved — `mixedce` returns false **once**, sets a latch, clears its sticky HIP
errors the way `ggml_backend_cuda_comm_nccl_failed` does (`:5997`), and the Meta backend's butterfly serves that call
and every later one. It must not oscillate between transports mid-run.

**Census and kill switch.** `GGML_CUDA_AR_MIXED_CE=0` restores the butterfly (default **on**, per the default-on
policy: beneficial and gated, the env can only turn it off). One INFO line at install time naming the rank count,
how many ranks are foreign, the wire, and — at `-lv 4`, per call — a sampled census that proves the arm ran and on
which ranks. A fast path that cannot be seen is not gateable.

**What it must not touch.** The homogeneous arms (internal pipeline, `ce`, `ce-q8`, RCCL, the auto/CE selection and
`g_comm_host_experts`), the seqpar collectives, and the Meta backend's own reduce/all-gather paths. The new code is
reachable only under `mixed_ranks`.

## 5. The two decisions that keep it clean

1. **The wire needs an fp32 arm, and it is the A/B, not the reference.** A reduce-scatter/all-gather in fp32 sums in a
   different *order* from the butterfly's pairwise rounds, so an fp32 `mixedce` is **not** bit-identical to the
   butterfly; do not claim it. What the fp32 arm buys is the exact-fallback control: `mixedce-bf16` against
   `mixedce-fp32` must read the same KLD class that `ce-bf16` against `ce-fp32` reads on a homogeneous pair. That is
   the whole claim about the wire, and it is measurable on a box that cannot be mixed.
2. **Verify the conversion is bit-identical to `to_bf16`.** `GGML_OP_CPY`'s f32 → bf16 and `ggml_get_to_bf16_cuda`'s
   must produce the same bytes. If they do not, the mixed path differs from the homogeneous CE path for a reason
   that has nothing to do with mixing. Measure it before writing the arm (a 4 MiB tensor, dump and `cmp`), and record
   the answer either way.

## 6. Oracles, controls and the gate

**The box we can prove it on, and why this is the campaign's real unlock:** `gfx1201` + the `gfx1036` iGPU on the
primary box is two libraries, two architectures and a real peer DMA — and `mixedce` needs **no librccl kernel for
the second arch**, which is exactly why r454's path could never be graded here (the iGPU has no RCCL kernel at all;
the r454 `DIAGNOSTIC.md` §46 entry says so itself). Cross-library peer copies to the iGPU are already exercised by
other delivery paths.

| arm | proves |
|---|---|
| mixed `-sm tensor` (R9700 + iGPU), default | the arm installs, the census fires, the run decodes and the text is stable over N repeats |
| the same, `GGML_CUDA_AR_MIXED_CE=0` | the butterfly still serves as the fallback (non-vacuity of the kill switch) |
| the same, `GGML_CUDA_AR_MIXED_CE_WIRE=fp32` | the wire A/B of §5.1 |
| homogeneous 2-device and 3-device `-sm tensor` | **untouched**: the delivery's existing text anchors and `ce`'s rates must not move (this is the arm that protects the shipped configurations) |
| `-sm layer` on the same mixed pair | the layer split keeps working with the new code present but unreachable |
| `gate-arch-variants.sh` arm 8 (mixed split) | the gate's existing contract (load, decode, repeat text, layer control on the same devices) now grades the **fast** arm rather than the decline, and arm 8's decline path becomes the `=0` arm |
| negative test on the pre-change binary | the gate must FAIL there: no census, and the shape that now passes at speed reads the butterfly's rate |

`gate-prefill-logits.sh` is owed in the campaign's own A/B (`--ab "GGML_CUDA_AR_MIXED_CE=0"`), and the release gate
that follows promotion is the ordinary mixed-split set in `AGENTS.md` → *Pick the gate*, plus `TODO` #455 (the iGPU
split-prefill fault) checked as a **separate** item — if it fires on the R9700 + iGPU arm, the arm's oracle becomes
its decode and its census, and the record must say so rather than reporting a passing text it did not read.

## 7. Measure first (one session, before any code)

On the r461 tree, on the mixed box, with the current butterfly serving the split:

1. **Where the 91 t/s goes.** `pp2048` and `tg256` on a mixed split (2 and 3 devices) with (a) the butterfly,
   (b) `GGML_STAGE_META_REDIRECT=1` if it still exercises the transport, and (c) a profile of one layer's
   all-reduce (host-staged copy time against the per-round graph dispatch). If host staging dominates, `mixedce`'s
   DMA is the whole fix. If per-round graph dispatch already dominates, the chunk shape helps less than expected —
   know that before porting, and say so in this file.
2. **The conversion identity of §5.2.**
3. **The existing homogeneous anchors**, so the "untouched" arm of §6 has a before-number on *this* tree.

### 7.4 Results (measured 2026-12-08 on the r461 tree, `v18-8e821c729-r461`)

**The harness state was itself a finding, and it matters for every earlier mixed-arm claim on this box.**
`~/llama.cpp/build-dl` was **not** a `GGML_BACKEND_DL=ON` build: its cache read `GGML_BACKEND_DL:BOOL=OFF`, its
`libggml-hip.so` exported neither `ggml_backend_init` nor `ggml_backend_score` (a versioned non-MODULE library, i.e.
the pre-r401 shape), and `bin/libggml-hip-gfx1201.so` was a stale 05:58 copy while the tree had been re-cut at 17:10.
So the loader never opened a *variant* at all -- it fell back to the plain library -- and a two-library process was
unreachable: `HIP_VISIBLE_DEVICES=0,3` registered **one** device, and with only the iGPU visible it registered
**none** (`load_backend` skips a library whose `ggml_backend_score()` is 0, silently). Reconfigured as the image
builds it (`-DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON`) and rebuilt, the same tree gives a
real two-registry box: `loaded 2 hip backend variant(s): libggml-hip-gfx1036.so, libggml-hip-gfx1201.so`, and
`HIP_VISIBLE_DEVICES=0,3` lists `ROCm0` (R9700, gfx1201) + `ROCm1` (Radeon Graphics, gfx1036). The lesson is the one
the r454 record already paid for, one layer deeper: a per-arch library pair must be built by ONE recipe from ONE
tree, and "the build exists" is not "the build is a DL build".

**Box.** 3x R9700 (gfx1201) + Ryzen iGPU (gfx1036); ROCm 10.2.0; quiet box (load ~0.4-1.7, browser closed for every
number below). Model: Qwen3.8-27B-Q8_0, 64 layers, so a tensor-split forward pass issues **129 collectives** (2 per
layer + the output) -- the number the transport cost multiplies.

**(7.3) Homogeneous anchors, `-sm tensor`, `-t 8`, r1-R2:**

| devices | pp2048 t/s | tg256 t/s | greedy text (prose prompt, n=64) |
|---|---|---|---|
| 2 (R9700 x2) | 2091.62 +- 25.81 | 36.19 +- 0.05 | `db556809f0e6` (96 chars) |
| 3 (R9700 x3) | 2205.51 +- 15.84 | 42.80 +- 0.31 | `db556809f0e6` (96 chars) |

(The 2- and 3-device hashes are identical on this prompt; that is a property of this arm, not a reference the mixed
arm may be compared against -- §10.)

**(7.1) Mixed split, the butterfly serving it.** The census says it once and correctly: `no comm domain: an
integrated device (ROCm1) is not used as a collective rank ... the all-reduce uses the generic per-device path
(correct, slow)`, then `ggml_backend_meta_context: no comm domain for this 2-device split`.

| arm | pp | tg |
|---|---|---|
| mixed 2 dev (`-ts 1/1`, iGPU as rank 1) | pp2048 **34.38** | tg256 **2.49** |
| mixed 3 dev (2x R9700 + iGPU, `-ts 1/1/1`) | pp2048 **46.90** | tg256 **3.44** |
| mixed 2 dev, `-sm layer` (no collectives at all) | pp512 **1506.37** | tg64 **20.58** |
| mixed 2 dev, `GGML_STAGE_META_REDIRECT=1` vs default (same shape) | 34.97 vs 34.99 | 2.49 vs 2.49 |

`GGML_STAGE_META_REDIRECT` is **inert** for this path (it steers the scheduler's staging, not the Meta backend's
all-reduce), so it is not an A/B for the comm -- recorded so nobody buys it as one again.

**Text arms: the prompt/context trap, and the corrected anchors (2026-12-08, later session).** An earlier revision of
this section published hashes from runs at `-c 4096` on **`prompts/prose-rdna-boosts.txt`, which is 5246 tokens**: every
one of those runs had its prompt REFUSED (`request (5298 tokens) exceeds the available context size`), so the hash
described a rejected prompt, not a prefill. The anchors here are on **`prompts/recall.txt` (551 tokens)** instead, at
`-c 4096`, `-n 64`, `--seed 42 --temp 0`, no `-lv`:

| arm | text |
|---|---|
| homogeneous 2 dev and 3 dev `-sm tensor` | 759 chars, `18f00253a900` |
| mixed 2 dev, butterfly (`GGML_CUDA_AR_MIXED_CE=0`) | 759 chars, `18f00253a900` on a *good* start (see §7.5: this pair is not reproducible across starts) |
| `mixedce` forced on 2x R9700 (`GGML_CUDA_AR_COMM_STREAM=1`) | 759 chars, `18f00253a900`, 4/4 starts |

Two rules that follow: a shipped prompt's token count is in `prompts/README.md` and the context must exceed it (the
prose prompt needs `-c >= 8192`); and on this box only the *homogeneous* shapes carry a text oracle (§7.5). The KLD arm
of §5.1 stays the wire's oracle either way.

**(7.1c) The per-collective decomposition.** `probe/arpair.cpp` (WIP tooling, this directory) times the three calls a
2-rank butterfly is made of, at the model's own hidden size (5120 f32 per row): the staged cross-backend
`tensor_copy`, one one-node `ADD` graph dispatched on the receiving rank, and a peer `hipMemcpyPeerAsync` under a
comm-owned stream (what `mixedce` would use). `hipDeviceCanAccessPeer` reports 1 in both directions on this pair.

Mixed pair, R9700 -> iGPU (the direction whose ADD lands on the weak device):

| batch | bytes | staged copy | ADD dispatch | peer DMA | copy / DMA |
|---|---|---|---|---|---|
| 1 (decode) | 20 KB | 0.046 ms | 0.015 ms | 0.010 ms | **4.6x** |
| 32 | 640 KB | 0.114 | 0.080 | 0.060 | 1.9x |
| 512 | 10 MB | 1.118 | 1.024 | 0.806 | 1.4x |
| 2048 (prefill) | 40 MB | 10.102 | 3.973 | 3.203 | **3.2x** |

Mixed pair, iGPU -> R9700 (the ADD lands on the card): 20 KB copy 0.046 / ADD 0.031 / DMA 0.023 ms; 40 MB copy
10.290 / ADD **0.493** / DMA **1.499** ms (copy is 6.9x the DMA, 94 % of the collective).

Homogeneous pair (R9700 -> R9700), the control that says what the *in-library* copy hook already does:

| batch | staged copy | ADD dispatch | peer DMA | copy / DMA |
|---|---|---|---|---|
| 1 | 0.033 | 0.032 | 0.032 | 1.03x |
| 32 | 0.076 | 0.036 | 0.075 | 1.01x |
| 512 | 0.752 | 0.157 | 0.740 | 1.02x |
| 2048 | 2.924 (14.3 GB/s) | 0.451 | 2.959 (14.2 GB/s) | 0.99x |

**What that says, and the win range it sets (before any porting).**

* The transport dominates the collective: **82 %** of a 2-rank collective at prefill size and **60-75 %** at decode
  size on this pair, and the mixed `tensor_copy` runs at **4.2 GB/s** against the **13-14 GB/s** a peer DMA reaches
  (which is exactly what the homogeneous hook already gets -- so the staged path is a cross-*library* artefact, not a
  PCIe limit).
* `mixedce` replaces the copy term and keeps the per-rank ADD, so its ceiling on a collective is **2.5-3.0x** at
  prefill sizes and **2.0-2.5x** at decode sizes on this pair, up to **4-6x** for the iGPU->card direction. That is the
  range to state, and the fp32 wire arm is what must not eat it.
* **End to end on this box the arm cannot grade itself**: 129 collectives x ~25 ms is ~3.2 s of a ~43 s pass
  (pp2048 = 46.9 t/s), i.e. ~7 %, because the iGPU's compute dominates the step (the layer split on the same pair
  reads pp512 1506 t/s / tg64 20.6 t/s). Expect **<= 10 %** here, and use the census -- not the rate -- as this
  box's arm oracle (§6, `TODO` #455).
* On the reporter's shape (three *similar* discrete cards, where compute is balanced) the comm is the dominant term,
  which is what his r453 `91 / 17.82` against the pre-r401 `1493.51 / 31.00` shows. The honest promise there is
  **2-4x of a comm-dominated gap**, never "back to 1493" -- his pre-r401 number came from a fat library whose copy
  hook never left the library at all.

**(7.2) The conversion identity: BIT-IDENTICAL, and by construction.** `probe/convcheck.cpp` converts 4 MiB of f32
(1 048 576 elements, a pattern built to hit bf16 rounding ties) twice on the same device -- once through a real
`GGML_OP_CPY` node and once by calling the exported `ggml_get_to_bf16_cuda(GGML_TYPE_F32)` that the CE arm stages
with -- and compares the two 2 MiB bf16 buffers byte for byte: **0 differing bytes on gfx1201 and 0 on gfx1036**. The
reason it must hold: both paths are `ggml_cuda_cast<nv_bfloat16>(float)` -> `__float2bfloat16` (`convert.cuh:41`),
called from `cpy_scalar_contiguous<float, nv_bfloat16>` and from `convert_unary_cont_vec4<float, nv_bfloat16>`, so
neither can round differently and no accumulation is involved. A mixed split therefore does **not** differ from the
homogeneous CE arm because of the conversion, and the wire A/B of §5.1 stays readable.

## 8. Issue #453: the workaround and the fix

**Told to the reporter (2026-12-08, comment on #453): try a source build with both architectures in one library and
no RCCL** — `-DGPU_TARGETS/-DAMDGPU_TARGETS="gfx1030;gfx1100"`, `-DGGML_HIP_RCCL=OFF`, `-DGGML_BACKEND_DL=OFF`. It is
the pre-r401 shape for that pair, so the copy-engine arm comes up, `ncclCommInitAll` is never called, and the failure
in his log cannot occur. **It is a workaround, not the fix:** it needs a source build, it is one published pair at a
time, and it protects only the arches that pair covers. His result also decides §3's fallback row: if a two-arch
library restores his ~1493 t/s, the pair image becomes a defensible stopgap for people who cannot build.

**The fix is this campaign**, and the issue thread must be answered that way: `mixedce` on the current image, all 11
per-arch libraries dynamic exactly as today, no compiled pairs, no RCCL in the mixed path.

### 7.5 Step 1 as built (2026-12-08, later session): the arm is CORRECT, and three bugs it took to get there

**State.** `mixedce` is implemented in `~/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu` behind `mixed_ranks` (bf16 wire,
census, kill switch, latched fallback, a verify test hook). It is a **working-tree diff, not a commit** — the fork
checkout's `rdna-boosts` branch must stay canonical — and a copy is saved beside this file as
`step1-mixed-ce.diff` (469+/116-, one file). **Nothing is in `patches/`, nothing is applied to the fork, no block is
cut.** The three bugs below are worth reading before touching the arm, because each one reported *success*.

1. **A hand-wired one-node graph silently does nothing.** `gf->nodes[0] = node; gf->n_nodes = 1;` followed by
   `ggml_backend_graph_compute_async()` returns `GGML_STATUS_SUCCESS` and performs **no work** in this backend. The arm
   was staging zeros and the model emitted `3333…`; the tell was `GGML_CUDA_AR_MIXED_CE_VERIFY` reading `acc0 = 0`
   while the input tensor read non-zero. The Meta backend gets away with the same pattern because its graphs come from
   its own builder. **Always `ggml_build_forward_expand` + `ggml_backend_graph_compute`.**
2. **`ggml_build_forward_expand` walks the CALLER's producer graph.** A `CPY` whose destination is the caller's tensor
   (or whose source is) follows `MUL_MAT` and the whole subgraph into a one-node graph and dies on
   `GGML_ASSERT(cgraph->n_nodes < cgraph->size)` (`ggml.c:8227`). Fix: **leaf aliases** — a tensor with the same
   type/shape/pointer and `op = GGML_OP_NONE`, on both sides. This is a reusable rule for any arm that drives the
   public backend API from inside a collective.
3. **A rank whose slice was not computed must contribute ZERO.** The butterfly FILLs such a node with 0 and `ce`
   memsets its staging; the first version staged the stale buffer instead. `GGML_TENSOR_FLAG_COMPUTE` is the test.

**The verify hook** (`GGML_CUDA_AR_MIXED_CE_VERIFY=1`, a test hook, DIAGNOSTIC.md class) reports two numbers after
phase 3: whether every rank holds the **same** bf16 bytes, and the worst **relative** error against the staged f32 sum.
On this box it reads `ranks-identical 0, worst RELATIVE error 0.000e+00, over 2 ulps 0/5120` — the bf16 wire is
*exact* here because the activations are already bf16-representable. (A first metric, an *absolute* worst diff, read
`27.8` and was meaningless: bf16 rounds ~0.4 % **relative**, so an absolute number says nothing at magnitude 5000.)

**A gate-shape finding that outranks the arm: the iGPU mixed pair's greedy text is NOT reproducible across process
starts -- and that is true of the unmodified butterfly too.** Same command, same seed: 4 starts gave one text, then a
run of starts split 759-char-coherent (`18f00253a900`) against 496-char-degenerate (`e5684cf23e3b`), with
`ROCBLAS_USE_HIPBLASLT=0` pinned and unpinned. So the mixed pair's hash **cannot** be this campaign's oracle (`§6`, and
the `TODO` #455 caveat it already carries).

**The oracle that does work — and it proves the arm without the iGPU.** Force the arm on a HOMOGENEOUS pair, which is
what `GGML_CUDA_AR_COMM_STREAM=1` now means (it used to force r454's RCCL mechanics; with that branch deleted the only
mixed mechanics left are these): **4/4 starts read the reference text `18f00253a900`, identical to the plain
homogeneous arm at 3/3.** That is bit-identical greedy text to the delivery's default, on a pair whose text *is*
stable, so `mixedce`'s arithmetic and its bf16 wire are proven there. Gate step 4 should be written around this shape
plus the mixed pair's census/rate, not around a mixed hash.

**Corrected rates** (r461, 27B Q8_0, quiet box; the numbers in an earlier revision of §7.4 were taken on the buggy arm
and are superseded):

| arm | pp2048 | tg256 |
|---|---|---|
| `mixedce` forced, 2x R9700 (`GGML_CUDA_AR_COMM_STREAM=1`) | 1769.88 | **12.51** |
| default, 2x R9700 | 2089.53 | 36.17 |
| mixed 2 dev, `mixedce` | 34.51 | 2.41 |
| mixed 2 dev, butterfly (`=0`) | 33.28 | 2.43 |
| mixed 3 dev, `mixedce` | 47.17 | 2.80 |
| mixed 3 dev, butterfly (`=0`) | 44.52 | 3.32 |

**Two honest readings of that table.** (a) On the *mixed* pair the arm is neutral on 2 devices (+3.7 % pp, -0.8 % tg)
and mixed on 3 (+6.0 % pp, **-15.7 % tg**) — consistent with §7.4's arithmetic: the collective is ~7 % of that step, so
this box cannot show the win, and the 3-device decode loss is the arm's own overhead. (b) The **12.51 t/s** on the
arm-9 shape is the **synchronous skeleton**, not the design's ceiling: every phase blocks (6 graph dispatches + 2
DMAs per collective, each followed by a synchronise), which at 20 KB per decode collective is pure launch latency. The
design's ordered, event-driven exchange (`ce`'s pattern: one stream per rank, events instead of device syncs) is
**not written yet** — that is step 2/3 work, and until it lands the arm must **not** be enabled for any shape where
the homogeneous arms are reachable.

### 7.6 Step 1b as built (2026-12-08, second session): the exchange is ASYNCHRONOUS, and five things it took

**State.** Still a **working-tree diff, not a commit**; a copy is `step1b-mixed-ce-async.diff` beside this file
(847+/116-, one file). It **supersedes** `step1-mixed-ce.diff`, which stays as step 1's record. Nothing in `patches/`.
What changed against step 1:

1. **The exchange is event-ordered, not synchronised.** `ce`'s pattern: every per-rank step is *stamped* (an event
   recorded on the stream it ran on) and every dependent step *waits* on that stamp. There is no per-phase device
   synchronise and no blocking graph dispatch any more.
2. **A foreign rank is ordered through the PUBLIC `ggml_backend_event_*` interface.** `ggml_backend_event_record()`
   records on that rank's own compute stream (which this library cannot address) and the raw `cudaEvent_t` behind the
   handle is what a comm stream waits on; `ggml_backend_event_wait()` makes a foreign stream wait on a comm stream's
   event. That is what removed the last host synchronises from the mixed path.
3. **ONE scratch context, reused** (`ggml_reset` per call) with `ggml_new_graph_custom(ctx, 8, ...)` graphs, instead of
   a fresh `ggml_init`/`ggml_free` and 8192-slot graphs per collective.
4. **The 2-rank form is `ce`'s single exchange** (each rank ships its whole staged partial; `GGML_CUDA_AR_CE_SINGLE`'s
   shape, r272/PR #304): one hop, `recv` receives it, one fused add-to-f32 kernel sums and converts.
5. **A rank this library owns runs a NATIVE kernel, not a graph.** A one-node `graph_compute` measured ~20 us of host
   time here against ~2 us for a launch; measured host time per collective fell **142 us -> 38 us**. (This did *not*
   move the rate on its own — see finding 4 — but it is what lets the arm be as cheap as `ce` once the GPU-side
   shape is right, and it is what a decode-shaped pass needs at 129 collectives per token.)

**Numbers (r461 tree, 27B Q8_0, quiet box, `llama-bench -p 2048 -n 256`, this box's 2x R9700).**

| arm | pp2048 | tg256 |
|---|---|---|
| step 1 (synchronous), mixedce forced on 2x R9700 | 1769.88 | 12.51 |
| **step 1b (asynchronous), mixedce forced on 2x R9700** | **1990.54** | **25.29** |
| default 2x R9700 (`auto` = the ce *chain*) | 2065.04 | 36.11 |
| `GGML_CUDA_ALLREDUCE=ce` (same chain, pinned) | 2068.40 | 36.15 |
| `GGML_CUDA_ALLREDUCE=internal` (pinned) | 1620.16 | 36.11 |

Mixed shapes (`-ts`, `llama-bench`, same box):

| arm | pp2048 | tg256 |
|---|---|---|
| mixed 2 dev, **mixedce** | **35.03** | **2.54** |
| mixed 2 dev, butterfly (`GGML_CUDA_AR_MIXED_CE=0`) | 34.58 | 2.51 |
| mixed 3 dev, arm reaches it | 46.83 | 3.49 |
| mixed 3 dev, butterfly | 46.93 | 3.44 |

The 3-device rows are **the butterfly in both arms**: mixedce declines a 3+ rank exchange (finding 5), so `on` and
`off` must read the same, and they do (within run-to-run noise) — the non-vacuity check for the decline.

**The oracle still holds.** `mixedce` forced on a homogeneous pair reads the reference greedy text
**`18f00253a900`, 4/4 starts**, and the plain homogeneous 2- and 3-device arms (no force) read the same, so the arm's
arithmetic and its bf16 wire are unchanged by 1b. (The mixed pair's own text is still NOT an oracle: this session read
`e5684cf23e3b`, the degenerate text §7.5 already records for the *unmodified* butterfly on this box.) `-sm layer` on
the same mixed pair still runs (881 t/s prefill / 20.6 t/s decode), `check-gpu-faults.sh` is clean on both a mixed and
an arm-9 log, and `GGML_CUDA_AR_MIXED_CE=0` restores the butterfly with zero mixedce census lines.

**What was found, and what is fixed.** The word *defect* means a fault in the code. Two defects were found and fixed
in step 1b. One defect already existed and is NOT fixed. One tool is broken and is NOT fixed. Two items are not
defects: one is a design choice, one is a wrong reference number.

| # | item | class | state |
|---|---|---|---|
| 1 | a whole-tensor in-place sum raced the peer's send | defect | **FIXED** |
| 2 | a wait used an event handle that the record side had not recorded | defect | **FIXED** |
| 3 | copy on the source stream or on the destination stream | design choice | decided by measurement (destination stream) |
| 4 | "`ce` reads 36 t/s at decode" is the internal pipeline's number, not a DMA arm's | wrong reference number | record below corrected; the §9 criterion must change |
| 5 | a 3+ device exchange leaves the ranks with different values | defect | **FIXED in step 1c** (§7.7): two missing ordering edges |
| 6 | the verify hook disagrees with its own reference on a later call | tool defect | **FIXED in step 1c** (§7.7): two independent causes |
| 7 | the zero stage built a `GGML_OP_FILL` on the bf16 wire, which the backend implements for F32/F16 only, so it aborted with `fill.cu:35: unsupported type` | defect, already existed | **FIXED in step 4** (§7.9): the node is built on an F16 view of the same bytes, because zero is zero in every float format |

The detail of each item follows. Items 1-5 have their own paragraphs; item 6 is the last paragraph of this section.

**The five items, in detail:**

1. **A whole-tensor in-place sum races the peer's own send.** The 2-rank form summed `acc[i] + recv[i]` *into*
   `acc[i]`, while the peer's send was still READING `acc[i]` (it waits on this rank's stage, so it is in flight).
   `ranks-identical` looked fine and **one start in eight** produced a different text. The chunked form is immune by
   construction — a rank sums the chunk it *keeps*, never the chunk it sends — which is why step 1 never saw it. Fix:
   the sum lands in `recv[i]`, which nobody else reads.
2. **A wait must be on the handle the record side actually used.** With public events for foreign ranks, `wait_kern()`
   preferred this context's own raw event (created for every rank, but only *recorded* for the ranks it owns), so a
   foreign rank's wait was on a never-recorded handle: **no ordering at all, and no error**. The verify hook caught it
   (`worst relative error 1.7`, ranks even disagreeing). The precedence is now "the rank's public handle when it has
   one".
3. **The copy's stream matters, and the measurement chose the non-obvious one.** `ce` enqueues the peer copy on the
   SOURCE's stream (where the stage just ran, so no event is needed before it). Copied here, it measured **23.26 t/s**
   tg256 and pp 1690.77 — *worse* than the destination-stream form (**25.29 / 1990.54**), which needs one cross-device
   wait instead. The destination stream stays, and this note is why nobody should "simplify" it back to `ce`'s shape.
4. **On this shape the default's 36 t/s is NOT a DMA arm's number.** `GGML_CUDA_ALLREDUCE=ce` is a *chain*: the
   internal fused pipeline for latency-bound small tensors, the copy engine for large ones (`comm_init_ce_chain`). Its
   decode 36.15 is the internal pipeline's — a single fused kernel, which no cross-library arm can be. Pinning
   `internal` alone reads the same 36.11, which is the proof. So the honest ceiling for a per-rank-DMA arm at decode
   size on this box is *not* 36. **Measured (§7.7, step 1c item b): the copy engine itself reaches 30.18 t/s at
   decode size when `ggml_backend_cuda_comm_is_small()` is forced false**, so that is the reference, and `mixedce`'s
   25.2 is **84 %** of it. The prefill side has the same property and both are DMA arms there.
   **Correction (2026-12-09): the attribution above to the graph dispatch is WRONG.**  Measured on the same two cards
   with the graph path forced on every rank: 68.58 native against 68.39 graph, i.e. **0 %**.  The gap these rates show
   against the delivery's chain is the *structure* — three dependent steps against one fused kernel — plus the caller's
   bracket, which was 25 % and is fixed in §7.11.  §14 S3 is where the structure is addressed; do not re-derive the
   graph attribution.
5. **The 3+ rank form is BROKEN and now declines.** The general reduce-scatter + all-gather path fails the verify hook
   on this box: a 3-rank exchange reads **3414 of 10240 elements differing between ranks** (they must be identical) and
   a 30x worst relative error. An earlier reading of that shape (tg 3.60 against the butterfly's 3.44) was therefore
   *wrong arithmetic that happened to be fast* — do not look for it, it is gone. `mixedce` now latches a decline for
   n != 2 in the same INFO line class as its other declines, so the butterfly serves 3+ ranks (correct, and the
   pre-campaign behaviour). **This is step 1c below: the general form needs its own validation, and until it has it the
   arm must not serve it.** The leading suspects, in order: the chunk-map/`rcv_chunk` pairing as the rank count grows,
   the `mark_xfer`/`wait_xfer` per-round stamping (a round's *received* chunk must be visible to that rank before its
   add, and the next round's send of the *reduced* chunk must follow the add), and a foreign rank's public event being
   recorded on a stream that is not the one the copy landed in.

**The verify hook itself needed fixing, and is still not trusted.** It read `acc` as "the result", which step 1b's
2-rank form no longer writes (the sum lands in `recv`), so it reported a fault on a correct arm; it now snapshots the
*inputs* before the stage and reads the caller's tensors after. Its **first** call is clean on the arm-9 and mixed
2-device shapes (`ranks-identical 0` differing elements, worst relative error 6.3e-03 with 0 of 10240 over 2 bf16
ulps on the mixed pair), but a **later** call in the same run disagrees with its own reference, which no ordering
story in the arm explains yet. Until that is understood the hook is a diagnostic, **not** an oracle: the oracle stays
the homogeneous-pair text (§7.5), and the KLD arm of §5.1 (step 2) is owed for the wire.

**Step 1c fixed that (2026-12-09, §7.7).** The item 6 symptom had two causes and neither was in the arm: the
reference read raced the producing graph, and the reported "relative" error divided by a sum that cancels. Both are
fixed. The hook now reads `ranks-identical 0` and `elements over the bound: 0` on every call of a 2685-call run, on
2- and 3-rank, homogeneous and mixed arms.

### 7.7 Step 1c as built (2026-12-09, third session): the 3+ rank form is CORRECT, and the verify hook is now an oracle

**State.** Still a **working-tree diff, not a commit**; a copy is `step1c-mixed-ce-3rank.diff` beside this file. It
**supersedes** `step1b-mixed-ce-async.diff`, which stays as step 1b's record. Nothing in `patches/`.

**The defect was two missing ordering edges, not the chunk map.** The chunk arithmetic was right all along. A full
quiesce after every phase made the ranks identical on the first attempt, which proved the fault was ordering.
Each phase then had exactly one edge that nothing enforced:

1. **The reduce-scatter reused `recv[p]` without waiting for the add that reads it.** Round k+1's DMA into `recv[p]`
   is enqueued on the stream the code reserves for rank `p` (`xstream(p)`). The add that read that region ran on
   `p`'s own compute stream. For a rank this library owns the two are the same stream, so stream order covered it --
   which is why the all-owned shapes never showed the fault. For a **foreign** rank they are different streams, and
   nothing ordered them: the incoming chunk overwrote the region while `p` was still summing the previous round out
   of it. Fix: wait on `stamp(p)` (that add's own stamp) before the DMA.
2. **The all-gather sent a chunk that a peer was still delivering.** Past round 0, the chunk rank `r` sends is one
   that arrived in `acc[r]` by a **peer's DMA**, not by any of `r`'s own compute. `wait_kern(xstream(p), r)` waits on
   `r`'s *compute* stamp, which knows nothing about that DMA. Fix: record a per-round event on `xstream(r)` after each
   round's sends (`mark_gathered`) and wait on it before the next round's send out of `acc[r]`
   (`wait_gathered`).

Both fixes are one event wait per rank per round. Neither adds a host synchronise to the hot path. The 2-rank path
got fix 1 as well, because its receive region is reused by the next call's exchange and the previous call's sum ran
on the peer's own stream.

**How each was proved, not guessed.**

* A 3-rank exchange read `3414 of 10240 elements` differing on its first call. `3414` is exactly the size of chunk 0
  of 3, i.e. one chunk, and the full-quiesce arm read `0`. That is the ordering signature.
* The general form then reads the **reference greedy text `18f00253a900` on 3/3 starts** on the arm-9 3-device shape
  (`HIP_VISIBLE_DEVICES=0,1,2 GGML_CUDA_AR_COMM_STREAM=1`), which is a text oracle. So the arithmetic is right, and
  the wire did not move.
* The 3-rank mixed arm reads `ranks-identical (max differing elements) 0` on **2685 of 2685** calls.

**Rates re-taken (r461, 27B Q8_0, `llama-bench -p 2048 -n 256 -r 2`, quiet box).** The 3.60 t/s figure that an
earlier broken build produced is **not** quoted and does not appear here.

| 3-device mixed arm (`-ts 1/1/1`, 2x R9700 + iGPU) | pp2048 | tg256 |
|---|---|---|
| `mixedce` (the general form) | **49.28 +- 0.10** | **3.45 +- 0.00** |
| butterfly (`GGML_CUDA_AR_MIXED_CE=0`) | 45.76 +- 0.04 | 3.39 +- 0.00 |

+7.7 % prefill, +1.8 % decode. That is the range §7.4 predicted for this box: the iGPU's compute dominates the step,
so the collective is a small part of it and this box cannot grade the comm's win.

**The 2-rank shapes did not move** (same commands, `-r 2`): arm-9 `2013.56 +- 35.30` / `25.24 +- 0.15` against step
1b's 1990.54 / 25.29; mixed 2-device `35.16 +- 0.01` / `2.53 +- 0.00` against 35.03 / 2.54. The oracle text is
`18f00253a900` on **4/4** starts. `GGML_CUDA_AR_MIXED_CE=0` still shows **0** mixedce census lines and prints its
own decline line, so the kill switch stays non-vacuous.

**Census (3-device mixed, `-lv 4`):**

```
census: call 1, 3 rank(s) x 10240 element(s), 2 rank(s) staged by another library (*), 20480 B staging/rank,
        bf16 wire, async exchange (2 reduce-scatter + 2 all-gather round(s), 1/3 rank(s) event-ordered),
        ranks: 0(dev 2) 1*(dev 0) 2*(dev 1)
```

**The like-for-like DMA reference at decode size (step 1c item b), measured.** `ggml_backend_cuda_comm_is_small()`
sends a decode-size collective to the internal fused pipeline on **every** arm, not only RCCL's, so `ce`'s decode
number is that pipeline's. Forcing it false in a scratch build makes the copy engine serve decode size, and then:

| 2x R9700, `llama-bench -p 2048 -n 256 -r 2`, scratch build with `is_small()` forced false | pp2048 | tg256 |
|---|---|---|
| `GGML_CUDA_ALLREDUCE=ce` (a DMA arm at decode size) | 2104.22 +- 29.35 | **30.18 +- 0.00** |
| default (`auto` -> the same chain, now CE at every size) | 2096.86 +- 25.42 | 30.13 +- 0.07 |
| `mixedce` forced on the same pair (unaffected: see below) | 1988.89 +- 35.22 | 25.17 +- 0.02 |

So the reference for a DMA arm at decode size on this pair is **30.18**, not 36. `mixedce`'s 25.2 is **84 %** of it.
The third row is the non-vacuity check: `mixedce` reads the same rate with the threshold forced false, because a mixed
set never consults `is_small` at all (`ar_pipeline` is null, so the small/large branch is skipped and `mixedce` serves
every size). The scratch change was reverted and the campaign diff rebuilt; it is not a proposal.

**Finding: `GGML_CUDA_AR_COMM_STREAM=1` no longer reaches the foreign mechanics.** It still marks every rank as
foreign in the rank table (`dev_ids = -1`, a comm-owned stream, `rank_owned = 0`), but `mce_kern` is decided by
`ggml_backend_is_cuda(backends[i])`, i.e. by backend identity, and on a single-architecture split every rank is this
library's. So the arm-9 shape runs the **native kernel** path for every rank, with no public event handles, and only
the census's `*` marker suggests otherwise ("2/2 rank(s) event-ordered" on a shape where nobody else stages
anything). That shape is still the right **text** oracle -- the pair's text is stable and the arithmetic is the
same -- but it is **not** an arm that exercises the per-rank public-API path. Only a real mixed set does that. Step 4
must say so when it writes the gate arms.

**The verify hook, fixed: two independent causes, neither in the arm.**

1. **The reference read raced the producing graph.** `ggml_backend_tensor_get` copies on a stream of its own
   (`cudaStreamPerThread`) and synchronises only that one, so a snapshot taken while the producer is in flight reads
   whatever the buffer held. On the mixed pair it read **all zeros** while the exchange was right. Fix: drain each
   rank (`ggml_backend_synchronize`) before the snapshot. Only the hook pays this.
2. **The reported error divided by a sum that cancels.** `|out - ref| / |ref|` is unbounded wherever the partials
   nearly cancel, which on a real activation tensor happens constantly: a correct 3-rank arm read **0.10 to 0.73**,
   moving with the data from call to call. That, and not any ordering story, is what "a later call disagrees with its
   own reference" (§7.6, item 6) was. Fix: divide by the **sum of the |inputs|**, and report the count of elements
   over the provable bound.

**The bound, and why it is an oracle.** A correct arm performs `2n-1` bf16 roundings per element (n staged values,
n-1 running sums). Each rounds a value of at most `sum |inputs|`, and a bf16 rounding moves a value by at most
`2^-8` of itself. So `|error| <= (2n-1) / 256 * sum |inputs|`, and `elements over the bound` must read **0** on a
correct arm at any rank count. A wrong chunk map or a wrong operand blows through it.

**And the arithmetic was proved exactly, not statistically.** For one 3-rank call the inputs were dumped and a host
emulation of the ring's rounding was run: each chunk's output is reproduced **byte for byte** by
`bf16(own_r + bf16(own_{r-1} + bf16(own_{r-2})))`, the order the ring adds in. The reference equals the sum of the
inputs byte for byte. So the result is the documented bf16 accumulation and nothing else.

**The audit (a 16-token generation, 2685 collectives per arm, so the prompt prefill is included):**

| arm | rank differences | elements over the bound | non-finite |
|---|---|---|---|
| forced homogeneous 2-dev | 0 | 0 | 0 |
| mixed 2-dev | 0 | 0 | 0 |
| mixed 3-dev | 0 | 0 | 0 |
| forced homogeneous 3-dev | 0 | 0 | 0 |

Measured error, for the record: `6.3e-03 .. 7.2e-03` of `sum |inputs|` at 2 ranks (bound `1.17e-02`), and
`7.1e-03 .. 1.07e-02` at 3 ranks (bound `1.95e-02`). `rms |error| / rms sum` reads `1.1e-03 .. 3.5e-03`.

**A NaN in the inputs is a model fault, and the hook now names it.** One `-ts 1/1/1` prefilled run read NaN in
**99840 of 215040** elements of the *inputs* on all three ranks, and the exchange carried it faithfully. That is
`TODO` #455 (the iGPU split-prefill fault), not the comm layer, so the hook counts non-finite elements separately
and excludes them from the bound. The earlier reading of "2429 of 2685 calls over the bound" on that arm was those
NaNs, counted as faults by the first version of the new metric.

### 7.8 Step 2 as built (2026-12-09, third session): the fp32 wire exists, and the wire's KLD is in the ce class

**State.** Still a **working-tree diff, not a commit**; a copy is `step1d-mixed-ce-fp32-wire.diff` beside this file.

**What the arm does.** `GGML_CUDA_AR_MIXED_CE_WIRE=fp32` selects an fp32 wire instead of the default bf16 one. The
algorithm is unchanged: the same 2-rank single hop, the same `n-1` reduce-scatter and `n-1` all-gather rounds, the
same per-rank ownership rules and the same event ordering. What changes is the staging type and the arithmetic: the
stage is a device copy instead of an f32->bf16 conversion, the sum is a plain fp32 add, and the final pass is a copy.
The staging therefore doubles (20480 B/rank becomes 40960 B/rank on a 10240-element collective) and the wire rounds
nothing. The census names the wire, and the verify hook's bound follows it (`(2n-1)/256` of the sum of the
`|inputs|` for bf16, `(2n-1)/2^24` for fp32).

**A property worth recording: on the fp32 wire at 2 ranks the arm is EXACT.** The verify hook reads
`worst |error| / sum |inputs| 0.000e+00` and `rms 0.000e+00`, because a 2-rank fp32 sum is the same two adds in the
same order the host reference makes. That is the sharpest available statement that the arm's *structure* is right:
any other wire's error is then attributable to the wire alone.

**The wire A/B, and the class it must sit in.** The reference class is the delivery's own: a bf16 copy-engine
all-reduce against an fp32 one, on the same devices, same corpus, same chunk count. All numbers below are from the
campaign build (`build-dl`), `llama-perplexity`, `-c 512`, `-fa on`, `-ctk/-ctv f16`, `ROCBLAS_USE_HIPBLASLT=0`
pinned (`INVARIANTS.md` sec 44), limit 0.005 and floor 98 %:

| measurement | point | mean KLD | same top p |
|---|---|---|---|
| **reference class**: `GGML_CUDA_ALLREDUCE=internal` (fp32) vs the default `ce` chain (bf16 wire) | 2x R9700, 10 chunks | **0.000474** | 98.471 % |
| **wire A/B**: `mixedce` fp32 wire vs `mixedce` bf16 wire | arm-9 shape, 10 chunks | **0.000460 +- 0.000020** (max 0.033182) | 98.235 +- 0.261 % |
| **wire A/B on the real mixed pair** | 0,3 `-ts 1/1`, 4 chunks | **0.000515 +- 0.000032** (max 0.014253) | 98.039 +- 0.434 % |

The wire's KLD (4.6e-4 at 10 chunks, 5.2e-4 on the mixed pair at 4) sits in the reference class's (4.74e-4) to
within the sample. Both are one order of magnitude inside the gate's 0.005 limit.

**A control that says the wire, not the algorithm, is the whole difference.** Recording the base arm as
`GGML_CUDA_AR_MIXED_CE=0` (the butterfly, an fp32 reduce) and comparing against the default `mixedce` (bf16 wire)
also reads **0.000460 / 98.235 %** -- the same numbers to three decimals as the wire A/B. So two *different*
algorithms that both sum in fp32 agree with each other, and the bf16 wire is the term that moves the logits.

**The homogeneous anchors did not move.** The reference-class A/B above is a PASS on the campaign build
(`build=7da160b70`). The oracle text is `18f00253a900` on **4/4** starts on the arm-9 shape and on the plain
2-device default arm. Rates (`llama-bench -p 2048 -n 256`, quiet box): arm-9 bf16 `2022.95 +- 34.18` /
`25.30 +- 0.15` (step 1c read 2013.56 / 25.24), 3-device mixed `49.18 +- 0.07` / `3.45 +- 0.00` (step 1c read
49.28 / 3.45).

**What the fp32 arm costs, and why it stays a control.** On the arm-9 shape the fp32 wire reads
`1674.80 / 25.06`: **-17 % prefill and no decode change**. That is the expected shape -- prefill is the
bandwidth-bound case and the wire doubles the bytes, while decode is latency-bound. So the fp32 arm is the
exact-fallback control and the A/B, never a supported default.

**The verify hook grades both wires.** A 1661-collective run per arm, `ranks-identical (max differing elements) 0`
and `elements over the bound: 0` on all four: mixed 2-device and mixed 3-device, each wire.

**Finding: the gate runs a DIFFERENT build unless `--ppl` is given.** `scripts/gate-prefill-logits.sh` defaults
`LLAMA_PPL` to `build-rocm/bin/llama-perplexity`, and `install-variants.sh` rebuilds `build-dl` and
`build-gfx1036`, never `build-rocm`. A campaign measurement that forgets `--ppl` therefore grades a build that
does not carry the campaign at all: the first attempts of this A/B read a flat `-0.000000`, because on that binary
neither `mixedce` nor the wire exists, so both arms of the "A/B" were the same delivery arm. The rule this belongs
beside is §13's "one build command that must never be shortcut", whose second half is: **the tool the gate runs must
be the campaign's build too**:

```bash
./scripts/gate-prefill-logits.sh --ppl /home/stew675/llama.cpp/build-dl/bin/llama-perplexity ...
```

The build-dl `llama-perplexity` binary itself is stale by design (only the `ggml-hip` target is rebuilt); with
`GGML_BACKEND_DL=ON` the backend code it actually runs comes from the freshly installed
`libggml-hip-<arch>.so`, which is why the one build command stays sufficient -- for the *backend*. The tool has to
be the one that loads it.

### 7.9 Step 4 as built (2026-12-09, third session): the two gate arms, and the defect they found

**State.** The gate change is **staged**, not applied: `gate-arch-variants-arms.patch` beside this file. It lands in
the same commit as the block, for the same reason §46 does — the gate must grade the code the delivery ships, and on
the r461 tree my arm 9 would FAIL (there is no `mixedce` census to find) and arm 8 would SKIP. Applying it now would
break the delivery's own release gate.

**A defect the gate found before it graded anything: `stage_rank`'s zero path aborted on the bf16 wire.** A rank whose
slice the split did not compute stages ZERO, and the zero path built a `GGML_OP_FILL` node on the *wire* type. The
backend implements FILL for F32 and F16 only (`fill.cu`), so on the default bf16 wire the first such call died with
`fill.cu:35: unsupported type`. Every arm this campaign had run until now missed it, because the arm-9 shape takes the
**native** `cudaMemsetAsync` path (`kern(i) != nullptr`) and the mixed shapes never reached the zero branch. The gate's
own arm-8 shape reached it at model load. **Fix:** zero is zero in every float format, so the node is built on an F16
view of the same byte range (2 bytes, the same elements, the same bytes) and the wire type is untouched. The defect was
in step 1's code, so it is scoreboard item 7.

**The second thing the gate found is a defect in the SHIPPED gate.** Arm 8 asserted `text == H` for the mixed pair.
That text is not reproducible across process starts on this box, on the unmodified butterfly too (§7.5). Measured on
this gate's **own** model (4B Q8_0, `-c 2048`, its exact command): six starts gave **four different hashes**, two of
them empty. So the shipped assertion is a latent flake, and its failure message blames the cross-library wire. The new
arm drops it, and says in the log that the text is not graded here and why. **This one is a delivery defect, not a
campaign one** — it is in `scripts/gate-arch-variants.sh` at r461 and it is independent of this campaign. It is fixed
by the staged patch; the maintainer may want it fixed earlier, on its own.

**Arm 8, rewritten.** It requires: the tensor split and a `-sm layer` control both decode with no abort; the census is
explicit (`mixed-architecture comm domain` **plus at least one `mixedce` census line**, or a `no comm domain:` line, in
which case the arm SKIPs with that reason); `mixedce` never LATches mid-run (a latch means the butterfly served the
run, so the arm FAILs and says the run graded nothing); `GGML_CUDA_AR_MIXED_CE=0` prints its own line and **zero**
mixedce censuses (the non-vacuity arm). The generated rate is **printed for both arms, never asserted**, and the log
says why: this box cannot grade the comm's rate (§7.4), and a degenerate start reads 0.0 t/s, which is the same
non-reproducibility. The RCCL-mid-run check is gone with that branch.

**Arm 9, rewritten.** It grades `mixedce`'s **arithmetic** and its kill switch on one architecture, and the header now
says what it does **not** reach: on one architecture every rank is still this library's backend, so the per-rank steps
run native kernels and only the rank TABLE is foreign (§7.7). Three arms, and the census proves each: default (bf16
wire, `text == H`), kill switch (its own line, no census at all, still `H`), and `WIRE=fp32` (must name an fp32 wire in
the census, so the control is not inert). The text oracle is legitimate here and was measured: this gate's own model,
**6/6** starts one hash, equal to the default chain's **3/3**.

**Tested both ways.**

* **Positive**, on this build (`--devices 2 --gpu 0,1`, the iGPU library as the second): arms 1-7 unchanged and green,
  arm 8 `PASS ... 2 rank(s), bf16 wire, no abort, no latch`, arm 9 `PASS ... text 787406751c1b == 787406751c1b`.
* **Negative**, with `GGML_CUDA_AR_MIXED_CE=0` in the environment, which is the pre-change behaviour from the gate's
  point of view: `FAIL arm 8 ... the census reports neither mixedce's calls nor a reason for their absence`, `FAIL arm
  9 ... the comm domain was NOT created, or served no call`, and the gate exits **1**.
* **Not tested:** the mid-run LATCH branch. It needs a peer copy or an allocation to fail, and there is no fault
  injection for it here. The branch is reviewed, not exercised, and this record says so rather than implying a test.

**What lands with the block:** `git apply archive/work/mixed-ce-allreduce/gate-arch-variants-arms.patch`, then re-run the gate
positive and negative on the cut tree. The patch also adds arms 8 and 9 to the header's arm list, which they were
missing from (the list stopped at arm 7).

### 7.10 The r462 re-base (2026-12-09): one conflict, in the one place it had to be

**What moved.** r462 keeps the same fork point (`8e821c729`) and changes the block content: the tree goes
`8a8e6e9d` -> `43b0d261` and the fork tip `7da160b70` -> `721dd1680`. The campaign's diff was cut against the r461
tree, so it had to be re-applied.

**The r462 delta inside `ggml-cuda.cu` is 25 lines, and all of it is RCCL bookkeeping**: `ggml_cuda_comm_rank_set_device`
moved out of the `#ifdef GGML_USE_NCCL` block, and `ggml_backend_cuda_comm_nccl_probe` gained an `#ifdef` with a
`GGML_USE_NCCL`-off body that returns false (that is r462's issue #459: a HIP build without RCCL compiles again).

**The campaign deletes that probe and its only caller**, so the re-base had exactly **one** conflict: the probe's body,
58 lines on r462's side and 0 on the campaign's. Resolution: take the deletion. r462's guard sat *inside* the function
the campaign removes, so it has nothing left to guard. Checked afterwards: `ggml_backend_cuda_comm_nccl_probe` has
**zero** references, and `ggml_cuda_comm_rank_set_device` keeps the new position r462 gave it with all three of its call
sites. Nothing dangles on either configuration.

**Where the re-based tree is.** `/home/stew675/llama-r462`: a `git clone --local` of `~/llama.cpp`, checked out at the
r462 tip, whose tree is verified `43b0d261` against `release.json`. **`~/llama.cpp` was not touched** — the r462 tip was
fetched (refs and objects only) and the repository still sits on `rdna-boosts` at `7da160b70` with its r461-based
working-tree diff. A campaign that has to watch a published branch must not move it to re-base a diff; the scratch tree
does that job. Build both views there with:

```bash
LLAMA=/home/stew675/llama-r462 archive/work/mixed-ce-allreduce/probe/install-variants.sh --build
```

**Re-verified on the r462 tree, and the numbers did not move:**

| check | result |
|---|---|
| oracle: `mixedce` forced on 2x R9700, `prompts/recall.txt` | `18f00253a900` on **4/4** starts |
| verify hook: mixed 2- and 3-device, bf16 and fp32 wires | **0** rank differences, **0** over the bound, 1661 calls each |
| 3-device mixed exchange over a 16-token run | **0** rank differences, **0** over the bound, 2685 calls |
| arm-9 rates | pp2048 2013.56 -> 2019.56, tg256 25.24 -> 25.20 |
| 3-device mixed rates | 49.28 / 3.45 -> 49.31 / 3.44 |

The re-based diff is `step1f-r462-rebase-bracket.diff`. It supersedes `step1e`, and it carries one change beyond the
re-base itself — §7.11.

### 7.11 Why the forced arm's decode is slower than the delivery's: the caller's bracket (2026-12-09)

**The question.** On 2x R9700 the delivery's default tensor split reads ~36.3 t/s tg256, and `mixedce` forced on the same
pair read 25.2. Both are all-reduces over the same two cards, so parity was the expectation.

**The answer has two parts, and the first part is a wrong comparison.** The delivery's decode rate is the **CE chain's**,
and the chain sends every decode-sized tensor to the **internal fused pipeline** — one kernel. Pinned alone,
`GGML_CUDA_ALLREDUCE=internal` reads the same 36.1 t/s. No per-rank-DMA arm can be a single fused kernel. The
like-for-like number for a DMA arm on this pair is **30.18** t/s: the copy engine itself, with
`ggml_backend_cuda_comm_is_small()` forced false in a scratch build (§7.7).

**The second part was a real cost, and it was not in the arm.** Every mixed collective is wrapped by
`ggml_backend_cuda_comm_bracket_in` / `_out`, which do a **blocking host stream synchronise per non-owned rank** before
and after the call. That bracket exists for r454's RCCL ring, which could not be ordered against a foreign compute
stream. `mixedce` can: step 1b gave every per-rank step an event through the PUBLIC backend API, or stream order when the
stream is nameable. So the bracket was charging the arm for ordering it had already done, and
`GGML_CUDA_AR_COMM_STREAM=1` marks **every** rank non-owned, so the arm-9 shape paid **four** host synchronises per
collective — 129 collectives per token.

**Fix and measurement.** The bracket now returns early when the comm domain's arm is `mixedce`. `llama-bench -p 2048
-n 256`, 27B Q8_0, quiet box, one build:

| 2x R9700 | pp2048 | tg256 |
|---|---|---|
| delivery default (the CE chain: internal fused pipeline at decode) | 2100.45 +- 24.45 | **36.31 +- 0.03** |
| `GGML_CUDA_ALLREDUCE=internal` pinned (what the chain uses at decode) | 1620.16 | **36.11** |
| copy engine, `is_small()` forced false (a DMA arm at decode) | 2104.22 +- 29.35 | **30.18 +- 0.00** |
| `mixedce` forced, **with** the caller's bracket | 2019.56 +- 37.47 | 25.20 +- 0.13 |
| `mixedce` forced, bracket skipped | 2073.71 +- 22.54 | **29.42 +- 0.15** |

So against a like-for-like DMA arm the arm went from **83.5 %** to **97.5 %** of 30.18, and its prefill is within 1.3 %
of the default's. **The remaining 19 % against 36.31 is algorithmic, not overhead**: `mixedce` is three dependent steps
(stage f32->bf16, the peer DMA, the fused add) where the internal pipeline is one kernel, and a tensor-split collective
is a *barrier* — the next layer cannot start until it returns — so those latencies add instead of overlapping. Two
further facts say the decode collective is latency-bound and not bandwidth-bound: the fp32 wire, which doubles the bytes,
reads 25.06 against the bf16 wire's 25.30.

**What this does and does not change.** No shipped configuration regresses: `mixedce` is installed only when a split
crosses per-arch libraries, so a homogeneous pair keeps the fused internal pipeline. But it does set the honest ceiling
for the reporter's box: on a mixed split the arm will sit ~19 % under what the same cards would do with one fat library
at decode size, and the promise stays "2-4x of the comm-dominated gap", never "back to 1493" (§8).

**Re-verified with the bracket skipped**: oracle `18f00253a900` 4/4 on the 27B, and the verify hook reads 0 rank
differences and 0 elements over the bound on 1661-call runs of all four arms (mixed 2- and 3-device, bf16 and fp32).
The 3-device mixed run reads clean over 2685 calls too.

**The development model changed with this session: use `/llm/models/Qwen3.5/9B/Q8_0/Qwen3.5-9B-Q8_0.gguf`.** 27B arms on
the iGPU pair take minutes each and their iGPU-dominated steps give the comm a ~7 % share, which is why they need `-r 2`
for a number. The 9B (8.9 GiB) runs in seconds, and on it the arm is visible: 3-device mixed `mixedce` **176.26 / 10.20**
against the butterfly's **158.04 / 9.86** (+11.5 % pp, +3.4 % tg), mixed pair `mixedce` **121.79 / 7.77** against
**119.36 / 7.50**. Its oracle text is `7972f0185e01` (default == `mixedce`, 2/2 each), so a text check costs seconds.
Keep the 27B for the numbers of record; use the 9B for every iteration.

## 9. The first session's steps

**Status 2026-12-09: REFRAMED (§0).**  The plan of record is now **§14: a cross-architecture module that holds only
the collective's kernels**, launched per rank by the comm layer.  `mixedce`'s per-rank-DMA exchange becomes the
fallback transport.  Reasons, with the numbers: §0.  Work already DONE and reused unchanged: step 0 (§7.4), step 1
(§7.5), step 1b (§7.6), step 1c (§7.7), the verify hook (§7.7), step 2 (§7.8), the gate arms (§7.9, staged), the
`DIAGNOSTIC.md` §46 text (§7.10, staged), the r462 re-base (§7.10), and the decode-cost fix (§7.11).  NOT started:
the module (S1 of §14).  The campaign lives on the delivery repo's `campaign/mixed-ce-allreduce` branch; `main` stays
at the released tip. `GGML_CUDA_AR_MIXED_CE` (kill switch, default ON) and
`GGML_CUDA_AR_MIXED_CE_VERIFY` (test hook) exist in the code and are **not yet in `DIAGNOSTIC.md`** — owed with step
3, together with §46 and these three edits: `GGML_CUDA_AR_COMM_STREAM` now forces **mixedce** on a
single-architecture split (its old meaning, r454's RCCL mechanics, is gone); `GGML_CUDA_AR_MIXED_ALL_SIZES` is
**deleted** (it was an RCCL-mixed A/B); and the r454 census lines §46 documents (`mixed-architecture comm domain: ...
RCCL ring`) are replaced by the copy-engine ones, whose current text names the form, the event-ordered rank count and
the per-call host cost is gone (it was a temporary instrument).

| step | what | exit criteria |
|---|---|---|
| 0 | read §1-§3, then run §7's three measurements on the r461 tree | **DONE** — the numbers are in §7.4, the win is stated as a range |
| 1 | the arm behind `mixed_ranks` with the census, **bf16 wire only** | **DONE except the rate**: decodes through `mixedce`, the census names the ranks and the foreign ones, `=0` reproduces the butterfly (non-vacuous: 0 mixedce lines in the `=0` arm), arm-9 text == the reference 4/4 starts. The `§6` "text stable over 3 repeats" criterion is **not satisfiable on the iGPU pair by either arm** (see §7.5) — graded on the arm-9 shape instead |
| 1b | **make the exchange asynchronous** (streams + events, no per-phase device sync), then re-measure the arm-9 and mixed shapes | **DONE for 2 devices**: arm-9 tg 12.51 -> **25.29**, pp 1769.88 -> 1990.54, the reference text still `18f00253a900` 4/4, the mixed 2-device pair at **35.03 / 2.54** against the butterfly's 34.58 / 2.51. **The "toward 36.17" half of the criterion was wrong**: `ce` sends decode-size tensors to the internal pipeline, so 36 t/s is not a number a DMA arm can reach (item 4 of §7.6). The fair comparison is the copy engine at prefill size: 1990.54 against 2068.40, -3.8 %. The 3-device half is **not met and not claimed**: the arm refuses 3+ devices (§7.6 item 5) |
| 1c | **fix the 3+ device form** (reduce-scatter + all-gather): the verify hook showed ranks that disagree (3414/10240 elements) on a 3-device mixed exchange, so the arm refused n != 2 | **(a) DONE**: two missing ordering edges, each one event wait per rank per round (§7.7). A 3-device mixed exchange reads `ranks-identical 0` on 2685 of 2685 calls, and the 3-device general form reads the reference text `18f00253a900` 3/3 on the arm-9 shape. The arm now serves every rank count. **(c) DONE**: 3-device mixed `49.28 / 3.45` against the butterfly's `45.76 / 3.39`, and the 2-rank shapes unmoved. **(b) DONE**: with `ggml_backend_cuda_comm_is_small()` forced false the copy engine reads `30.18` t/s at decode size on the same pair, so `mixedce`'s `25.2` is 84 % of a DMA arm and not 70 % of the internal pipeline's 36 (§7.7) |
| 1d | **fix the verify hook** (`GGML_CUDA_AR_MIXED_CE_VERIFY=1`), which disagreed with its own reference on a later call | **DONE**: two independent causes, neither in the arm — the snapshot read raced the producing graph, and the reported error divided by a sum that cancels. It now reports the error against the sum of the `|inputs|` with a `(2n-1)/256` bf16 bound, plus a separate non-finite count. `ranks-identical 0` and `elements over the bound: 0` on 2685 calls of each of four arms (§7.7) |
| 2 | the fp32 wire arm (`GGML_CUDA_AR_MIXED_CE_WIRE=fp32`) + the wire A/B | **DONE** (§7.8): the wire's mean KLD is `0.000460` on the arm-9 shape and `0.000515` on the mixed pair, against the reference class's `0.000474` (`ce`-bf16 vs an fp32 reduce) — the same class, one order of magnitude inside the 0.005 limit, same-top-p 98.2/98.0/98.5 %. The homogeneous anchors are unmoved (oracle text `18f00253a900` 4/4, arm-9 `2022.95 / 25.30`, 3-device mixed `49.18 / 3.45`, and the reference-class A/B is a PASS on this build). Two algorithms that both sum in fp32 agree to the same numbers, so the wire is the term that moves the logits. The fp32 arm costs -17 % prefill and no decode, which is why it is a control and not an option |
| 3 | rewrite `DIAGNOSTIC.md` §46 (census list, the three new variables, the `_COMM_STREAM` meaning, `_MIXED_ALL_SIZES` gone) | **TEXT WRITTEN, AND STAGED ON PURPOSE** in `DIAGNOSTIC-46-REWRITE.md`: it is graded against what the code prints today, and every quoted log line in it is copied from the source. It is **not** applied, because §46 documents the SHIPPED tree and r461 really does define `GGML_CUDA_AR_MIXED_ALL_SIZES` and really does mean r454's RCCL wire by `_COMM_STREAM`. Applying it before the block cut would be a delivery doc describing code the delivery does not carry. It lands in the **same commit as the block** (step 6). No `ENVIRONMENT.md` section is owed: all three variables are diagnostic-class. The verify hook's 2-call disagreement is fixed (§7.7) |
| 4 | the gate arm in `gate-arch-variants.sh`: arm 9 grades **`mixedce` on one architecture** (text + census + kill switch + wire control), arm 8's mixed pair grades **census + no-fault + no-latch**, its `=0` arm is the butterfly, and the rate is printed and NOT asserted; negative test on the pre-change behaviour | **WRITTEN, TESTED AND STAGED** as `gate-arch-variants-arms.patch` (§7.9). Positive: arms 1-9 green. Negative (`GGML_CUDA_AR_MIXED_CE=0`, the pre-change behaviour): arms 8 and 9 FAIL and the gate exits 1. It lands with the block, because on r461 arm 9 would fail. Two things it found: the zero-stage bf16 FILL abort (scoreboard 7, fixed) and that the **shipped** arm 8's `text == H` is a latent flake (4 hashes in 6 starts) |
| 5 | `gate-host-pool.sh`, `gate-prefill-logits.sh --ab "GGML_CUDA_AR_MIXED_CE=0"`, the coherence set, `check-shlib-symbols.sh` on **both** RCCL configurations (§12.2) | green, with the homogeneous anchors unmoved |
| 6 | cut the block | maintainer decided: **block `0016`**, r454's mixed branch deleted in the same change, no tombstones (§11) |
| 1e | **re-base onto r462**, then remove the caller's `bracket_in`/`bracket_out` from the arm's path | the re-base had one conflict, in the block the campaign deletes, and nothing dangles (§7.10); with the bracket gone the arm reads **29.42** t/s tg256 against a like-for-like DMA arm's **30.18** and the delivery chain's **36.31**, up from 25.20 (§7.11). Re-verified on r462: oracle 4/4, verify hook 0/0 over 1661-call runs of four arms, 3-device mixed 0/0 over 2685 calls |

## 10. Traps

* **Do not read the homogeneous arms' rates as "unchanged" without the before-number** (§7.3). They are the arm this
  change is most likely to disturb, and `ce`'s rates are the delivery's best-measured numbers.
* **Do not let the arm oscillate.** One decline latches to the butterfly for the process.
* **Do not use the destination's compute stream for a cross-library copy** — that is what r453 removed and r454
  bracketed. The comm's own stream, plus the public synchronise, is the whole contract.
* **Do not treat a passing text as evidence of the wire's exactness.** A bf16 wire is a numerics change; it is graded
  by KLD against the fp32 arm, and the text is only a coherence anchor.
* **Never divide a bf16 accumulation's error by its own sum.** The partials of a real activation cancel, so `|ref|` can
  be four orders of magnitude below the values that were added and a correct arm then reads a "relative error" of 0.5.
  Divide by the sum of the `|inputs|` (§7.7). The same trap hid a working arm for a session and was read as an ordering
  fault.
* **`GGML_CUDA_AR_COMM_STREAM=1` sets the rank TABLE, not the mechanics.** `mce_kern` follows backend identity, so on a
  single-architecture split every rank still runs this library's kernels. That shape proves the arithmetic (it is a
  text oracle) and does **not** exercise the per-rank public-API path (§7.7).
* **Do not "fix" the butterfly.** It is the fallback and it is correct; this campaign adds an arm, it does not
  rewrite the generic path.
* **A mixed split's arithmetic is not bit-identical to a single-architecture one** by construction (that is already
  recorded in the r454 reply). Do not chase a single-device hash.
* **Never sum IN PLACE into a buffer a peer's send is still reading.** The 2-rank form summed `acc[i] + recv[i]` into
  `acc[i]` while the peer's copy of `acc[i]` was in flight: one start in eight differed and nothing errored. Sum into
  the *receive* region (§7.6, finding 1).
* **A wait must name the handle the record side recorded.** A raw `cudaEvent_t` and a public
  `ggml_backend_event_t` are different handles for the same kind of thing; waiting on the wrong one is a silent
  no-op, not an error (§7.6, finding 2).
* **`ce`'s arrangement is not automatically the faster one.** The peer copy on the destination's stream measured 8 %
  *better* than on the source's here (§7.6, finding 3). Measure the arrangement; do not port one by symmetry.
* **`GGML_CUDA_ALLREDUCE=ce` is a CHAIN, not an arm.** Its decode number is the internal fused pipeline's; only its
  prefill number is the copy engine's. Comparing a per-rank-DMA arm's decode against it is comparing a DMA arm
  against a single fused kernel (§7.6, finding 4).
* **A 3+ rank exchange is unvalidated and must not be served** (§7.6, finding 5). The verify hook is what says so;
  a fast rate on a broken exchange is worse than the butterfly.

## 11. Definition of done, and promotion

**Done** = the six steps above; a mixed `-sm tensor` split on two architectures runs through `mixedce` at a rate
within the stated range of the homogeneous pair at the same device count, with the wire's KLD in the shipped class,
one stable text over N repeats, the census proving the arm ran, the kill switch reproducing the butterfly, the
homogeneous arms and the coherence set unmoved, the gate negative-tested, and `DIAGNOSTIC.md` §46 rewritten with no
RCCL mixed path left anywhere.

**Promotion — DECIDED by the maintainer (2026-12-08): block `0016`, and r454's mixed RCCL branch is RETIRED in the same
change (deleted outright, no tombstones, no default-off intermediate).** By layer this is comm code (block `0002`), but
`0002`'s rung no longer carries the code these hunks edit (a three-way apply there produced eight real conflicts),
while the last toucher `0016` replays clean — and `ce`'s own host arm lives in `0001`-with-amendments for the same
reason (a block is a layer, not a file set). **Deferred to step 6 (2026-12-09):** which session runs the release gates
(this campaign, or the release that carries the block). The campaign is four steps from a block cut, so the question is
not needed yet. Only the placement and the retirement are decided.

**Also recorded as facts, not claims:** block `0002` documents `ce`'s knobs and kernels but carries **zero**
`comm_allreduce_ce` lines — the host arm is `0001`'s, amended by `0003`/`0007`/`0012`/`0014`. That is why "the comm
layer is `0002`" and "the patch lands in `0016`" are both true.

**Handles.** `TODO` #456 (this work; the handle was first named by `WORKLOG.md` 261207.029 and had no row until
2026-12-08). Related and **separate**: `TODO` #455 (an iGPU second device faults in the split prefill on a gfx1100
box — a model/kernel-shape fault, not the comm layer), `TODO` #457 (`--fit` hangs when its trial reaches an arch this
ROCm has no kernel for).

## 12. The image builder must not be left behind (read this before touching the build)

The campaign's whole point is the **published image**, not a hand-built tree: the reporter runs an 11-arch image whose
per-arch libraries are what make his split mixed (§1). So the container build is a consumer of this change, and four
couplings have to be checked in the same change rather than "later":

1. **`.devops/rdna-rocm.Dockerfile` builds one `libggml-hip-<arch>.so` per entry of
   `ROCM_DOCKER_ARCH='gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1152;gfx1153;gfx1200;gfx1201'`**,
   with `-DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_NATIVE=OFF`, `-DGGML_HIP_RCCL=ON`, the five-pair
   `FA_QUANTS_IMAGE`, and `-DCMAKE_HIP_FLAGS="-mcmodel=large -ftls-model=initial-exec"`; it then copies only
   `libggml-hip-<arch>.so` + `libggml-hip-arch.so` into `/app/lib` (the plain `libggml-hip.so` is deliberately NOT
   shipped). **`mixedce` adds host code inside `ggml-cuda.cu`/`ggml-backend-meta.cpp`, so no Dockerfile edit and no new
   build rule is expected** — but the local test build must have the IMAGE's shape, or the arm is graded on a tree the
   image never builds. That is exactly what went wrong at the start of this session (§7.4): the local DL build was
   silently a non-DL build. Build both views the same way, from one tree.
2. **`-DGGML_HIP_RCCL=OFF` must keep compiling and working** — it is the workaround build handed to the reporter (§8)
   and the configuration of every consumer who removes RCCL. Deleting r454's mixed branch must not leave the new arm
   depending on an RCCL symbol: **two builds are owed** (RCCL on and off) plus `scripts/check-shlib-symbols.sh` on each,
   `MANIFESTS.md` gate 40's conditional-compilation rule. A symbol defined behind `GGML_USE_NCCL` and used outside it
   links here and breaks the consumer build — the class that already shipped once (#353).
3. **No new image argument is needed, and none may be added silently.** The two new variables (`GGML_CUDA_AR_MIXED_CE`,
   `GGML_CUDA_AR_MIXED_CE_WIRE`) are runtime switches, so they belong in `DIAGNOSTIC.md` §46 and nowhere in the
   Dockerfile — the image pins nothing for them (a build argument that lets one image differ from the next is exactly
   what the `FA_QUANTS_IMAGE` comment refuses).
4. **If the campaign ever proposes a published *pair* library (§3's fallback row), the arch list, the per-arch loop and
   `scripts/gate-arch-variants.sh` (arms 6 and 8) are the gates** — a group library must carry its gfx tokens in the
   file name for `ggml_backend_variant_serves()` to match, and the link ceiling (4-5 arches, `INVARIANTS.md` r401) is
   what decides whether a pair is even shippable. §3 keeps this as the fallback, not the fix.

**What to run when the campaign changes the build:** a local container smoke `scripts/build-containers.sh --arch
  gfx1201` (no `--push`; the real images are built off-host by the worker from the release tag's own scripts,
  `CONTAINERS.md`), `scripts/gate-arch-variants.sh` on the DL build, and `scripts/check-shlib-symbols.sh` on that
  build's `bin/` for both RCCL configurations. A Dockerfile or `.devops/` change is a delivery-level edit: it owes
  `WORKLOG.md` + `CONTAINERS.md` and, per `AGENTS.md`, the arch-list gate row — never a silent follow-up.

## 13. Resume state

### 13.0 THE HANDOFF (2026-12-09): **superseded -- start at §13.2**

**The next action, and it is the only one:** S5, the gates (§14.2 closed S2 and S3).  The staged arms 8/9 (§7.9) plus
a **new arm for the fallback** -- module present -> module, module absent -> `mixedce`, `GGML_CUDA_AR_MIXED_CE=0` ->
butterfly, each non-vacuous and each naming its transport; `scripts/check-shlib-symbols.sh` on both
`-DGGML_HIP_RCCL=ON` and `-OFF` (the module is a new shared library, and its `--no-undefined` link is what that check
grades); `gate-prefill-logits.sh` with `--device 0,1,2 --sm tensor` on the default path and
`--ab "GGML_CUDA_AR_MODULE=force"` against it (the module's wire must sit in the shipped class); `gate-host-pool.sh`;
the coherence set.  Read §14.2's five defects first: each of them reported success before it was caught.

| the thing | where it is |
|---|---|
| the campaign | delivery repo branch **`campaign/mixed-ce-allreduce`** (pushed).  `main` is pristine at the released tip `1af72de3` (r462) |
| the campaign tree | **`/home/stew675/llama-r462`** — a clone checked out at the r462 tip `721dd1680` (tree `43b0d26`) with `step1f-r462-rebase-bracket.diff` applied and built.  Build both views with `LLAMA=/home/stew675/llama-r462 archive/work/mixed-ce-allreduce/probe/install-variants.sh --build` |
| `~/llama.cpp` | at the **r461** tip `7da160b70` with the old r461-based diff.  **Not touched by the re-base and not used for development any more**; ask the maintainer before moving it |
| the development model | **`/llm/models/Qwen3.5/9B/Q8_0/Qwen3.5-9B-Q8_0.gguf`** (8.9 GiB).  27B arms take minutes each on the iGPU pair and give the comm a ~7 % share; the 9B runs in seconds and its collective is visible.  Keep the 27B for numbers of record.  9B oracle text: `7972f0185e01` (default == `mixedce`) |
| the numbers to beat | two R9700s, 9B: internal fused pipeline **89.5** tg64, `mixedce` **69.4** (§0).  Parity is within 5 % of 89.5 |
| staged, not applied | `gate-arch-variants-arms.patch` (the gate's arms 8/9, tested positive and negative) and `DIAGNOSTIC-46-REWRITE.md` (the `DIAGNOSTIC.md` §46 replacement).  Both land with the block |
| the module (S1-S3 DONE, §14.1/§14.2) | in the TREE: `ggml/src/ggml-hip/multi-ar.cu` (the ABI, the module's own host helpers, its allocator) and `ggml/src/ggml-cuda/allreduce-module.h`; the current diff is **`step1g-multi-ar-module.diff`**.  `ar-module/build-ar-module.sh` and `ar-module/support.cu` are the S1 SPIKE that measured the size and the byte identity -- superseded by the CMake target, kept as the record; `probe/arbytes.cpp` is the byte-identity probe |
| do not repeat | re-opening §2-§3; re-deriving the graph-dispatch attribution (§7.6 item 4 carries the correction); moving the exchange onto its own stream (69 -> 35) |

### 13.2 THE HANDOFF (2026-12-09, after S3): start at §14 S5, the gates

**The state, and it is verified.**  Sections §14.1 and §14.2 are what was built and what it measured; this section is
where everything lives and what to do next.

| the thing | where it is |
|---|---|
| the campaign repo | branch **`campaign/mixed-ce-allreduce`**, at `8f634a46`, pushed.  `main` is pristine at the released r462 tip `1af72de3` -- never commit to it, never move it |
| the campaign tree | **`/home/stew675/llama-r462`** -- the r462 tip `721dd1680` (tree `43b0d261`) with the campaign diff **uncommitted in the working tree**.  The current diff is `step1g-multi-ar-module.diff` beside this file; `git add -N` the two new files before `git diff HEAD`, or they are missing from it |
| the files the campaign adds | `ggml/src/ggml-hip/multi-ar.cu` (the module) and `ggml/src/ggml-cuda/allreduce-module.h` (the ABI) -- both UNTRACKED in the tree, which is why a plain `git diff` does not show them |
| the builds | `build-dl` (gfx1201, the DL shape), `build-gfx1036` (the iGPU variant library), and `build-multi-ar` (the module, `MODULE_ARCHS=gfx1201;gfx1036`).  All three are current and installed into `build-dl/bin`, including **`libggml-multi-ar.so` (225 KB)** |
| the model | **`/llm/models/Qwen3.5/9B/Q8_0/Qwen3.5-9B-Q8_0.gguf`**.  9B oracle text `7972f0185e01` (default == module-forced).  The 27B is for numbers of record only |
| `~/llama.cpp` | at the r461 tip, **not used for development**.  Ask before moving it |
| the numbers of record | 2 x R9700 / 9B / `-p 512 -n 64`: delivery **89.96** tg64 / 6203 pp512, module-forced **89.64** / 6223.  Mixed pair (0,3): `mixedce` 121.90 / 7.80, module 121.05 / 7.99.  3-device mixed (0,1,3): `mixedce` 176.18 / 10.16, module 174.64 / 11.14 |
| the staged docs | `DIAGNOSTIC-46-REWRITE.md` (now documents both transports and `GGML_CUDA_AR_MODULE`) and `gate-arch-variants-arms.patch`.  Both land with the block |

**The one build command that must never be shortcut** (it now rebuilds the module too, and prints its arches):

```bash
LLAMA=/home/stew675/llama-r462 archive/work/mixed-ce-allreduce/probe/install-variants.sh --build
```

**The next action: S5, the gates.**  Nothing has run yet.  In this order, and record each PASS with
`scripts/gate-evidence.sh record --tree <tree> --gate <name>`:

1. `scripts/validate-set.sh` is **not** owed (no patch artefact changed).  `scripts/check-shlib-symbols.sh --dir
   /home/stew675/llama-r462/build-dl/bin` is **green already** on this build (34 libraries, the module among them);
   re-run it after any rebuild, and run it once more on a `-DGGML_HIP_RCCL=OFF` build, because the module is a new
   shared library and `GGML_USE_NCCL` is defined for the whole HIP target.
2. **The coherence set** (text): 2- and 3-device homogeneous, default against `GGML_CUDA_AR_MODULE=force`, one hash
   per arm -- 2 devices `7972f0185e01` today, and no `-lv` on a text arm.
3. **`scripts/gate-prefill-logits.sh`** on the default path and `--ab "GGML_CUDA_AR_MODULE=force"` against it, with
   `--ppl /home/stew675/llama-r462/build-dl/bin/llama-perplexity` (the script defaults to `build-rocm`, a build this
   campaign never makes).  The module's bf16 wire must sit in the shipped class.
4. **`scripts/gate-host-pool.sh`**, and the `-sm tensor` arms of `scripts/gate-prefill-logits.sh`, because the
   campaign changed `ggml-cuda.cu`'s comm domain selection.
5. **`scripts/gate-arch-variants.sh`** with the staged step-4 arms (§7.9) on this build, positive and negative, plus a
   new arm for the fallback: module present -> `transport=multi-ar`, module renamed away -> `transport=mixedce`,
   `GGML_CUDA_AR_MIXED_CE=0` -> no comm domain at all (the non-vacuity control).
6. **One image build of the module**: `scripts/build-containers.sh --arch gfx1201` (no `--push`) proves the `.devops`
   step, which has never run.  It is delivery-level: it owes the `CONTAINERS.md` note, the `WORKLOG.md` entry and the
   arch gate row **at promotion**, not on this branch.

**What is deliberately not done.**  S4 (the cross-collective overlap) is not needed -- no gap remains.  S6 (the block
cut) is the maintainer's decision and has not been asked for.  The reporter's balanced 3-device box is still
unmeasured, so the campaign still cannot be reported as a fix for #453 (§13.1 item 1).

**Do not repeat.**  Re-deriving the four eliminated candidates (§0); re-opening §2-§3; moving the exchange onto its own
stream (69 -> 35); a bare `-shared` link for the module (it passes with four unresolved helpers and binds them to
whatever library is loaded); naming it `libggml-hip-*` (the loader opens it on every start); a `hipFree` in the
module's allocator (a device synchronise: -39 % prefill); a module launch without `visibility("hidden")` on its own
helpers (the hosting library interposes them: `invalid resource handle`).

### 13.1 Resume state (2026-12-09, end of the step-1c session)

**What exists, and where.**

| artefact | state |
|---|---|
| `~/llama.cpp`, branch `rdna-boosts` | at the canonical r461 tip `7da160b70` (tree `8a8e6e9d`), clean except the campaign diff. **Never commit the campaign work to this branch** — it is the fork's published branch. |
| **`/home/stew675/llama-r462`** (the campaign's tree since the r462 re-base) | a `git clone --local` of `~/llama.cpp`, checked out at the r462 tip `721dd1680` (tree `43b0d261`, verified). Its working-tree diff is **`step1f-r462-rebase-bracket.diff` (current)**, saved beside this file. Build both views with `LLAMA=/home/stew675/llama-r462 archive/work/mixed-ce-allreduce/probe/install-variants.sh --build`. |
| `~/llama.cpp` | at the canonical **r461** tip `7da160b70` with the old r461-based campaign diff in its working tree. **Not touched by the re-base** (the r462 tip was fetched, refs and objects only). It is now a second copy; do not develop in it, and do not commit to it. |
| diffs beside this file | `step1f-r462-rebase-bracket.diff` (current), `step1e-mixed-ce-zero-fill.diff`, `step1d-mixed-ce-fp32-wire.diff`, `step1c-mixed-ce-3rank.diff`, `step1b-mixed-ce-async.diff` and `step1-mixed-ce.diff` (all r461-based, superseded). |
| this directory | the six diffs, `probe/arpair.cpp` (per-collective cost), `probe/convcheck.cpp` (CPY vs `to_bf16`), `probe/dmaverify.cpp` (does the peer DMA carry data), `probe/install-variants.sh` (build both views + install the variant names), `DIAGNOSTIC-46-REWRITE.md` (**step 3's text, staged**), and `gate-arch-variants-arms.patch` (**step 4's gate change, tested both ways and staged**) — the last two land with the block |
| builds | `build-dl` (gfx1201 DL) and `build-gfx1036` (iGPU variant lib) are both built from this tree and installed into `build-dl/bin` |
| delivery repo | README + probes changed, **nothing in `patches/`, `release.json` untouched**, no gate owed (docs/WIP only) |

**What the arm does today, in one paragraph.** `mixedce` serves a mixed `-sm tensor` split of **two, three or more
devices**, and (forced by `GGML_CUDA_AR_COMM_STREAM=1`) a homogeneous one. For 2 ranks the exchange is `ce`'s single
hop. For 3 or more it is the general form: stage f32->bf16, then `n-1` reduce-scatter rounds and `n-1` all-gather
rounds over peer DMAs, then one conversion. Every phase is ordered by an event, and nothing is synchronised per phase.
A device this library owns gets its own kernels; a device another library owns gets a one-node graph through its
public backend API, ordered through the public `ggml_backend_event_*` interface. `GGML_CUDA_AR_MIXED_CE=0` restores the
butterfly.

**What is NOT ready. Read this before you plan a block cut.**

1. **The reporter's box has not been measured.** Step 1c closed the *reason* a 3-device mixed split could not use the
   arm, and the 3-device general form is correct and faster than the butterfly here (49.28 / 3.45 against
   45.76 / 3.39). On this box the comm is a small part of the step, so that is a small win: the iGPU's compute
   dominates. On the reporter's box, where three similar cards share the compute, the butterfly is the 16x loss he
   reported (90.99 / 17.82 against 1493.51 / 31.00), and the expected win is in the 2-4x range of a comm-dominated
   gap. **No box of ours can measure that.** Do not report this campaign as a fix for #453 until it is measured on a
   balanced 3-device mixed configuration.
2. **The like-for-like DMA reference at decode size exists on one pair only.** It is `30.18` t/s (2x R9700, the
   copy engine with `ggml_backend_cuda_comm_is_small()` forced false, §7.7). No such number exists for a mixed pair,
   because a mixed set never consults that threshold and no other arm can serve it.
3. **The wire's KLD is measured on this box only, at prefill.** Step 2 read `4.6e-4` against a `4.7e-4` reference class
   (§7.8). That is a prefill-logit point on 2x R9700 and on the iGPU pair; no decode-size and no balanced 3-device
   mixed point exists, and the `-ub 1` point the delivery uses for decode-width claims is not taken yet.
4. **No release gate has run except the arch-variant one.** `gate-arch-variants.sh` is green here with the staged
   step-4 arms (§7.9) and red with the kill switch forced, but that gate is about the loader and the comm domain, not
   about decode or prefill purity. Nothing in this campaign has passed the `MANIFESTS.md` release set yet (step 5).
   `DIAGNOSTIC.md` does not describe the three new variables yet: the text is staged in `DIAGNOSTIC-46-REWRITE.md`
   and lands with the block, because §46 must describe the shipped tree (step 3).
5. **The delivery has not been changed.** No patch was cut, `release.json` is unchanged, and the fork branch is clean.


**The one build command that must never be shortcut:**

```bash
archive/work/mixed-ce-allreduce/probe/install-variants.sh --build     # builds build-dl AND build-gfx1036, then installs
```

A mixed run's comm is hosted by the library that owns the **first** device, which on this box is the iGPU's
(`gfx1036`). Rebuilding only `build-dl` therefore leaves the host of every mixed arm stale and grades the previous
build — it happened twice in one session, and it is the same class as the r454 stale-library hour. The script refuses a
library that is not a DL module (`ggml_backend_init` missing, which is what a `GGML_BACKEND_DL=OFF` reconfigure
produces), and it never installs after a failed build.

**The arms to run, in order** (`HIP_VISIBLE_DEVICES` pinned, `-fit off` on every mixed arm, no `-lv` for a text arm,
`-lv 4` for a census arm):

```bash
M=/llm/models/Qwen3.8/27B/Q8_0/Qwen3.8-27B-Q8_0.gguf
P=prompts/recall.txt          # 551 tokens: -c 4096 is enough (the prose prompt is 5246 and needs -c >= 8192)

# 1. the ORACLE: mixedce forced on a homogeneous pair -- text must be 18f00253a900, 4/4 starts
HIP_VISIBLE_DEVICES=0,1 GGML_CUDA_AR_COMM_STREAM=1 build-dl/bin/llama-cli -m $M -ngl 99 -sm tensor \
  -c 4096 -n 64 --seed 42 --temp 0 -f $P --no-display-prompt --single-turn

# 2. the arm exists and is correct: verify hook (ranks identical, worst RELATIVE error).  First call only:
#    see sec 7.6 -- a later call in the same run is not trusted yet.
HIP_VISIBLE_DEVICES=0,3 GGML_CUDA_AR_MIXED_CE_VERIFY=1 build-dl/bin/llama-cli -m $M -ngl 99 -sm tensor \
  -ts 1/1 -fit off -c 512 -n 2 -p hi --no-display-prompt --single-turn -lv 4 | grep verify

# 3. non-vacuity of the kill switch: 0 mixedce censuses under =0, >0 without it
# 4. the mixed pair: census + no fault + rate -- its TEXT is not an oracle (§7.5)
# 5. the rates: the arm-9 shape (~1990 pp / ~25.3 tg) and the mixed 2-device pair (~35 / ~2.5, against the
#    butterfly's ~34.6 / ~2.5); 3+ ranks must read the SAME with and without the arm (it declines)
#    HIP_VISIBLE_DEVICES=0,1 GGML_CUDA_AR_COMM_STREAM=1 build-dl/bin/llama-bench -m $M -ngl 99 -sm tensor -p 2048 -n 256 -r 1
```

**Next action, in one line:** step 5 — the gates owed before the cut, on the r462 tree and with the campaign's own
tool (`--ppl /home/stew675/llama-r462/build-dl/bin/llama-perplexity`, §7.8): the coherence set (same-seed greedy text,
homogeneous 2- and 3-device), `scripts/gate-host-pool.sh`, `scripts/gate-prefill-logits.sh --ab
"GGML_CUDA_AR_MIXED_CE=0" --device 0,1,2 --sm tensor`, `scripts/gate-arch-variants.sh` with the staged step-4 arms on
this build (positive and negative), and `scripts/check-shlib-symbols.sh` on **both** `-DGGML_HIP_RCCL=ON` and `-OFF`
builds — the RCCL-off build matters more after the re-base, because the campaign deletes the probe r462 has just
guarded. Record each PASS with `scripts/gate-evidence.sh record --tree <tree> --gate <name>`. Use the **9B** for the
iteration runs (§7.11).

## 14. The path of record (2026-12-09): the cross-architecture collective module

**The one-line goal.**  A `-sm tensor` split that spans per-arch libraries runs its collectives through ONE module
that holds the collective's kernels for every architecture, so decode matches a fat library and no consumer needs a
source build.

**What is reused, unchanged.**  Everything measured and built so far: the rank table and the resolved runtime ordinals,
the comm-owned streams, the event ordering (`stamp`/`wait_kern`/`mark_xfer`/`wait_xfer`, and the two ordering edges
step 1c added), the wire and its fp32 control, the verify hook, the census, the latch, the kill switch, the fp32-wire
KLD result (§7.8), the staged gate arms (§7.9), and the r462 re-base (§7.10).  The per-rank-DMA exchange becomes the
**fallback transport**, not the answer.

**What is new, in four parts.**

1. **The module.**  A CMake target that compiles the collective's source list for every architecture in
   `ROCM_DOCKER_ARCH` — working name `libggml-hip-ar.so`.  It contains the pipeline (`ggml_cuda_ar_*`), the combined
   load-convert-add kernel and the chunked copy, and nothing else.  It exports a small versioned C ABI and owns no
   ggml interface.  It is **NOT** named `libggml-hip-<arch>.so`, because the loader would open it as a backend
   variant (r401's rule is that a library must never be opened and closed, and a variant must be opened only when the
   arch probe asks for it).
2. **The ABI and its use.**  `comm_init` `dlopen`s the module **only when it is about to create a mixed comm domain**,
   checks a version word, and latches to the per-rank-DMA transport on any mismatch or absence.  The ABI carries: an
   opaque handle, the rank list with each rank's device ordinal, an `allreduce(handle, ptrs, ne, type)` call, and a
   free.  The module allocates its own staging and owns its own streams; the comm orders it with the public event
   interface it already uses.
3. **The three call sites.**  `stage_rank`, `add_chunk` and `convert_rank` gain a "module launch" branch ahead of the
   graph branch.  The graph branch stays for the fallback transport, so no path is lost.
4. **The overlap, only if it is still needed.**  The internal pipeline's remaining edge is cross-collective overlap
   (chunked copy, an event slot per collective, a single-buffered temporary that waits on the previous add).  Do not
   build it speculatively: measure after part 3 and add it only if the gap is still there.

**Step order, and the exit criterion for each.**

| step | what | exit criterion |
|---|---|---|
| **S1** | **the spike, and nothing else**: build the AR-only module for all 11 image arches and read its size and its link result.  Also compile one arch's AR kernel both ways (module and per-arch library) and compare the outputs, the way `probe/convcheck.cpp` compared `CPY` against `to_bf16` | the module **links** at 11 arches and its size is recorded.  This is the decision gate: a few hundred KB per arch is expected, so a result in the tens of MB is still fine, and a result near the 2 GiB ceiling kills the design before any plumbing.  **DONE — §14.1**: links with `--no-undefined`, 700 KiB total / 479.5 KiB of device code, and the gfx1201 output is byte-identical to the per-arch library's |
| **S2** | the ABI, the CMake target, the `dlopen` glue with its latch, and the `.devops` copy of the module into `/app/lib` | a mixed split runs with the module present and **falls back cleanly** with it absent (both arms decode, the census names the transport).  A `.devops` change is delivery-level: it owes `WORKLOG.md`, `CONTAINERS.md` and the arch gate row |
| **S3** | the three call sites become module launches | **decode at parity**: on two R9700s with the 9B, the module-forced arm reads **within 5 % of the internal fused pipeline** (89.5 today, against `mixedce`'s 69.4).  Prefill must not regress, and the text must not move |
| **S4** | the overlap, if S3 leaves a gap | the same criterion, and the census must still prove the arm ran |
| **S5** | the gates | the staged arms 8/9 (§7.9) plus a **new arm for the fallback**: module absent → `mixedce` → butterfly, each graded non-vacuously; `check-shlib-symbols.sh` on both `-DGGML_HIP_RCCL=ON` and `-OFF`; `gate-prefill-logits.sh` with `--device 0,1,2 --sm tensor`; `gate-host-pool.sh`; the coherence set.  Record each PASS with `scripts/gate-evidence.sh record` |
| **S6** | the block cut | block `0016` plus the image change, per the recorded decisions (§11) |

**The closing condition, restated with decode in it.**  A mixed split on two architectures runs through the module at
**decode parity with a fat library** and prefill parity; the wire's KLD sits in the shipped class against its fp32
arm; the text holds over N repeats on the homogeneous oracle and the mixed pair carries its census; the module's
absence falls back to `mixedce` and `GGML_CUDA_AR_MIXED_CE=0` to the butterfly, both non-vacuously; the homogeneous
anchors and the coherence set are unmoved; and `gate-arch-variants.sh` is negative-tested on the pre-change behaviour.

**The three things that could still sink it, named now.**  (a) The module might not link at 11 arches — S1 answers
that first, which is why it is first.  (b) A kernel from a module that is not the rank's own backend might not be
bindable on that device; the r401 `invalid device function` class is what to watch, and the test is a launch, not a
link.  (c) The delivery's loader rule must not be weakened: if the module ever gets registered as a variant, r401's
defect returns.  None of the three is likely, and all three are cheap to test before the glue is written.

---

### 14.1 S1 as built (2026-12-09): the module LINKS at eleven arches, it is 700 KiB, and its kernel reads the same bytes

**S1 is the decision gate, and it passes on all three questions.**  The measurement is repeatable: the script below
rebuilds the module and prints every number in this section.

```bash
LLAMA=/home/stew675/llama-r462 archive/work/mixed-ce-allreduce/ar-module/build-ar-module.sh
```

**What it builds.**  One source file of the delivery — the collective's own `ggml/src/ggml-cuda/allreduce-hip.cu`
(the `ggml_cuda_ar_*` pipeline, its reduce kernel, its combined load-convert-add kernel, the chunked copy and the
copy-engine path) — plus one support file (`archive/work/mixed-ce-allreduce/ar-module/support.cu`, finding (b) below),
compiled for all eleven image arches and linked into one shared library.  It uses the image's HIP flags
(`-mcmodel=large -ftls-model=initial-exec`) and the same defines the backend library is built with.  A build takes
**13 s** on this box.  The arch list is `ROCM_DOCKER_ARCH` read verbatim from
`.devops/rdna-rocm.Dockerfile`.

The module is not a backend.  It has no `ggml_backend_init`, no `ggml_backend_score` and no registry entry.  It
needs six libraries: `libggml-base.so.1` (logging and abort only), `libamdhip64.so.7`, `libstdc++.so.6`,
`libm.so.6`, `libgcc_s.so.1` and `libc.so.6`.

| the S1 question | the answer |
|---|---|
| **Does it link at 11 arches?** | **Yes.** The link passes with `-Wl,--no-undefined -Wl,--no-allow-shlib-undefined`, so the library has no unresolved symbol at all. `ldd -r` reports none. |
| **How big is the device code?** | **479.5 KiB for all eleven arches**, i.e. 42.2–46.1 KiB per arch. The whole library is **715,040 bytes (700 KiB)**. |
| **Does one arch's kernel read the same bytes?** | **Yes.** On gfx1201 the module's all-reduce and the per-arch library's are byte-identical at three sizes, and both equal the BF16 wire's sum exactly. |

**Per-arch device code** (one code object per arch, measured from the bundle):

| arch | bytes | KiB | arch | bytes | KiB |
|---|---|---|---|---|---|
| gfx1030 | 43 304 | 42.2 | gfx1151 | 44 072 | 43.0 |
| gfx1100 | 44 392 | 43.3 | gfx1152 | 44 072 | 43.0 |
| gfx1101 | 44 072 | 43.0 | gfx1153 | 44 072 | 43.0 |
| gfx1102 | 44 392 | 43.3 | gfx1200 | 47 288 | 46.1 |
| gfx1103 | 44 072 | 43.0 | gfx1201 | 47 288 | 46.1 |
| gfx1150 | 44 072 | 43.0 | **total** | **491 096** | **479.5** |

**For scale.**  The gfx1201 backend library in the same build is **570,267,088 bytes**; the gfx1036 one is
166,277,496.  The module is **0.13 %** of one per-arch library.  The ceiling that stopped the one-library image is
about **2 GiB** (`INVARIANTS.md` r401), so the design is three orders of magnitude below the limit that killed the
fat build.  A few hundred KiB per arch was the expectation, and that is what it is.

**The byte check.**  `archive/work/mixed-ce-allreduce/probe/arbytes.cpp` runs the real pipeline twice on two R9700s: once
with its entry points `dlsym`ed from `libggml-hip-gfx1201.so`, once from the module.  Both arms get the same two
devices, the same pseudo-random shards and the same sizes.  Three sizes cover both transports: 32 KiB and 1.6 MB
take the chunked kernel path, and 16 MB takes the copy-engine path over its 1 MB threshold.  Both ranks' result
buffers are byte-identical between the arms at every size (md5 `7e02dcface02d1a1d31395d6e18ba1cd` at 16 MB).

```bash
HIP_VISIBLE_DEVICES=0,1 ./build-dl/bin/arbytes ROCm0 ROCm1 ./build-dl/bin/libggml-hip-gfx1201.so perarch
HIP_VISIBLE_DEVICES=0,1 ./build-dl/bin/arbytes ROCm0 ROCm1 ./libggml-ar.so module
cmp perarch.s2.r0 module.s2.r0      # and s0/s1, on both ranks
```

The check is not vacuous.  The probe also computes the wire's own answer, `bf16(a) + bf16(b)` in F32, and the
result matches it **exactly** with maxdiff 0.  The result is **not** `a + b` unrounded, and it is **not** a copy of
the local shard, so both the conversion and the exchange must have run.  Two earlier versions of the probe failed
this check and are worth remembering: without `GGML_TENSOR_FLAG_COMPUTE` on both shards the pipeline treats them as
inactive and the result is all zeros, and a plain device-local allocator puts the second rank's scratch on the
first rank's card (finding (c)).

**What S1 does NOT prove.**  The eleven-arch result is a **link** result.  A kernel **launch** was verified on
gfx1201 only, because that is the architecture this box has (the iGPU is gfx1036, which is not an image arch).  The
launch on the other ten arches is a launch, not a link, and §14's item (b) stays open until a box runs it — the
reporter's gfx1030 V620 is the first candidate.

#### The three findings S1 produced, and they are S2's business

**(a) The module must not be named `libggml-hip-ar.so`.**  The loader enumerates `libggml-<backend>-*` per backend,
and `ggml_backend_variant_serves()` returns **true** for any candidate whose file name carries no `gfx` token
(`ggml-backend-reg.cpp`: `return !has_gfx;`).  So a file called `libggml-hip-ar.so` in `/app/lib` or in `bin/` is a
HIP variant candidate on every start: the loader `dlopen`s it, its fat binary registers, `ggml_backend_init` is not
there, and the library is unloaded again.  That is the open-and-close side effect that r401's loader rule exists to
prevent.  Measured on this box: with the file present, `LD_DEBUG=files` shows the `dlopen`, the module's init, and
the two failed symbol lookups; with no file present, no such lines.  A name outside the backend namespace is
ignored: `libggml-ar.so` is referenced **0** times, and `HIP_VISIBLE_DEVICES=0,1 llama-cli --list-devices` is
unchanged.  The script and the probe therefore use `libggml-ar.so`.  S2 owns the final name and the `.devops` copy;
what S1 fixes is the rule — **the module's file name must not start `libggml-<backend>-`**.

**(b) A bare `-shared` link is not a pass.**  The collective's source calls five HOST helpers that
`ggml-cuda.cu` defines, not the runtime: `ggml_cuda_set_device`, `ggml_cuda_get_physical_device`,
`ggml_cuda_error`, `ggml_backend_cuda_context::new_pool_for_device` and `ggml_get_to_bf16_cuda`.  A plain
`-shared` link **succeeds** with all five undefined, and the module then binds them to whichever per-arch library
happens to be loaded — the coupling the module exists to remove, and the symbol class
`scripts/check-shlib-symbols.sh` fails.  `support.cu` supplies them privately, and `--no-undefined` is what turns
this into a check.  This is also the answer to "does the module need backend glue": it needed five thin host
helpers, and none of them needs backend state.

**(c) The module's allocator must name its device.**  The pipeline allocates its BF16 wire scratch **before** it
selects that rank's device (`allreduce-hip.cu`: pool assign and `alloc`, then `ggml_cuda_set_device`).  The
backend's pool hides this, because a VMM pool names its device per allocation.  A module pool built on `hipMalloc`
does not: both ranks' scratch landed on the first card and the 16 MB arm died with `Memory access fault ...
Reason: Page not present`.  The support unit's pool therefore stores its device and sets it around each allocation.
S2's ABI hands the module an ordinal per rank, so this is a property the module must keep, not a test-order
accident.

**One name change to carry into §14's item 1.**  §14 item 1 says "working name `libggml-hip-ar.so`".  Finding (a)
retires that name.  The reason §14 gives for not naming it `libggml-hip-<arch>.so` still holds; S1 adds that the
`libggml-hip-` prefix itself is the problem.

### 14.2 S2 AND S3 as built (2026-12-09): the module serves a mixed split, decode and prefill are at parity, and the text does not move

**S2 and S3 landed together, because S3's exit criterion is the only way to grade S2.**  A module that is loaded but
never serves a collective cannot be graded.  The tree carries them as one diff, `step1g-multi-ar-module.diff`.

**What S2 built.**

| the piece | where it is | what it does |
|---|---|---|
| the ABI | `ggml/src/ggml-cuda/allreduce-module.h` | one version word (`GGML_MULTI_AR_ABI_VERSION`), an opaque handle, and four calls: init(ordinals, streams, n), allreduce(handle, ptrs, ne, type, flags, streams), calls(handle), free(handle). The header is what the comm layer compiles against, so the backend library has **no link dependency** on the module. |
| the module | `ggml/src/ggml-hip/multi-ar.cu` | the module's own support: the four host helpers the collective expects from a backend library, its device-explicit staging allocator, and the ABI. It is **not** a backend: no `ggml_backend_init`, no registry entry, no `ggml_backend_score`. |
| the target | `ggml/src/ggml-hip/CMakeLists.txt` | `add_library(ggml-multi-ar SHARED multi-ar.cu ../ggml-cuda/allreduce-hip.cu)` for the whole arch list, linked with `-Wl,--no-undefined -Wl,--no-allow-shlib-undefined`. It is built when `GGML_BACKEND_DL` is on, which is the only configuration where a split can span libraries. |
| the loader | `ggml-cuda.cu`, `ggml_backend_cuda_comm_multi_ar_open` | `dlopen` from **next to the hosting backend library** (`dladdr` on this library, never a compiled-in path; `GGML_CUDA_AR_MODULE` overrides), then the version word, then init. A missing library, a missing symbol, a version mismatch and a refused init are all the same answer: false, and the caller keeps its fallback. |
| the latch | `ggml_backend_cuda_comm_multi_ar_latch` | a runtime refusal frees the handle and sets `try_allreduce` to the per-rank exchange, so a decline costs one call and never the run. |
| the census | `comm_init`, once per domain | `transport=multi-ar (libggml-multi-ar.so, ABI 1)` with the module, `transport=mixedce (…absent or refused)` without. The module's own pipeline init lines follow it. |
| the image | `.devops/rdna-rocm.Dockerfile` | one extra build directory configured for the whole `ROCM_DOCKER_ARCH`, `--target ggml-multi-ar`, copied to `/app/lib`. One configure plus ~13 s of compile. |

**What S3 built, and where it differs from §14's item 3.**  §14 said the three per-rank call sites (`stage_rank`,
`add_chunk`, `convert_rank`) would gain a module launch.  They did not, and that is the point: **those three steps
per collective are what costs the 23 %**, so a module that only replaces each step keeps the deficit.  The module
serves the **whole collective in one call** instead — its pipeline is the delivery's own fused pipeline, which is the
structure the fat library's rate comes from.  The comm layer hands it the rank ordinals, one device pointer per rank,
the type and the per-rank COMPUTE flag; ordering stays the comm layer's job, because that is the one thing a module
cannot do for a foreign rank:

* a rank this library owns is launched **on its own compute stream**, re-read per call because the backend rotates
  it, so the producer and the consumer are ordered by stream order and cost nothing;
* a foreign rank is launched on the comm-owned stream, ordered **in** by that rank's public event recorded on its own
  stream and **out** by an event of ours recorded on our stream and waited by that rank's backend.  No host
  synchronise on either side, which is the property r454's bracket cost 25 % of decode without (§7.11).

**The delivery path did not move, and it was measured.**  The pipeline gained a per-rank launch stream and allocator,
which the delivery's own entry fills from each rank's backend context once per call — the same values it used
inline before.  `allreduce-hip.cu` is now one core with two callers (`ggml_cuda_ar_allreduce_raw` for the module,
`ggml_cuda_ar_allreduce` for the delivery), so the two cannot drift.  Decode on 2 x R9700 with the 9B reads
**89.96 tg64** today against the 89.5 recorded in §0, and the text is the 9B oracle.

**The numbers of record** (9B Q8_0, `llama-bench`, box idle, `-r 3` on the homogeneous arm and `-r 2`/`-r 1` on the
mixed ones — the iGPU pair cannot be held to a tighter repeat count):

| shape | transport | pp512 | tg64 |
|---|---|---|---|
| 2 x R9700 (`0,1`) | delivery chain (default) | 6203.12 ± 352.33 | **89.96** ± 0.65 |
| 2 x R9700 (`0,1`) | **module forced** (`GGML_CUDA_AR_MODULE=force`) | 6223.13 ± 355.41 | **89.64** ± 0.76 |
| R9700 + iGPU (`0,3`) | `mixedce` (module absent) | 121.90 ± 0.01 | 7.80 ± 0.00 |
| R9700 + iGPU (`0,3`) | **module** | 121.05 ± 0.05 | **7.99** ± 0.00 |
| 2 x R9700 + iGPU (`0,1,3`) | `mixedce` (module absent) | 176.18 ± 0.00 | 10.16 ± 0.00 |
| 2 x R9700 + iGPU (`0,1,3`) | **module** | 174.64 ± 0.00 | **11.14** ± 0.00 |

**S3's exit criterion is met**: the module-forced arm reads **89.64 tg64 against 89.96**, i.e. **-0.4 %**, well
inside the 5 % band; prefill is **+0.3 %**; and the text does not move.  On the mixed shapes the module is **+2.4 %**
and **+9.6 %** at decode with prefill inside 1 %.  Those two shapes are iGPU-bound — the collective is a small part
of the step — so they are a correctness and fallback result, not the size of the win; the win a balanced 3-device
box sees is still unmeasured here (§13.1 item 1).

**What the text and the census prove.**  With the module forced on 2 and on 3 homogeneous devices the greedy text is
the 9B oracle `7972f0185e01`, identical to the default arm — that is 129 collectives per token through the module's
own kernels, allocator and streams.  On the mixed pair and the 3-device mixed set the census reads
`transport=multi-ar (libggml-multi-ar.so, ABI 1)`, and with the library moved aside it reads `transport=mixedce
(…absent or refused)` and the same shapes still run.  Both arms decode; both name their transport.

#### The five defects S2 produced, and each of them reported success first

**(a) A module loaded by a per-arch library must not let that library interpose its host helpers.**  The module
defines `ggml_cuda_set_device`, `ggml_cuda_get_physical_device`, `ggml_cuda_error` and `ggml_get_to_bf16_cuda` with
the same names the hosting backend library exports, and that library is loaded first.  A call from the module goes
through the PLT, so it ran the **library's** `ggml_cuda_set_device`, whose table lookup turned device 1 into device 0:
the module then launched a device-1 stream with device 0 current and every launch failed with
`invalid resource handle`.  The four are now `__attribute__((visibility("hidden")))`, which is what "the module owns
its own support" means in the linker as well as in the source.  Any future helper the module adds needs the same
treatment.

**(b) The rank list is not the device map.**  The module's `devices[]` are runtime ordinals and its
`ggml_cuda_get_physical_device()` is the identity, which is right.  Writing the **rank list** into that same array is
not: with the rank order `{iGPU, R9700}` it made `ggml_cuda_set_device(1)` resolve to ordinal 0, and the launch
failed exactly as in (a).  Measured, mixed pair.

**(c) The comm-owned streams belong to the shared ensure, not the staging one.**  The module launches on
`mce_stream[i]`, and that vector was created by `mixed_ce_ensure` — the staging path — so a module call that never
allocated staging indexed an empty vector.  A segfault, on the first mixed collective.  Streams and ordering events
are now created by `ggml_backend_cuda_comm_mixed_streams_ensure`, which both arms call first.

**(d) A pool's `free` must be a hand-back, not a release.**  The module's allocator first called `hipMalloc`/
`hipFree` per allocation.  `hipFree` is a **device-wide synchronise**, and the collective allocates its BF16 wire
scratch once per call, so a 512-token prefill serialised the pipeline: **3846 t/s against 6246** for the same code on
the backend's VMM pool.  The pool now caches a freed block by size and releases everything at teardown, which is what
the backend's VMM pool does (its `free` rewinds a bump pointer).  Reuse is safe for the reason it is safe there: the
pipeline's own events order a call's readers before the next call's writer.

**(e) The module needs a prefill path, because it has no second algorithm to hand large sizes to.**  The delivery's
chain sends prefill to the **`ce` arm** in `ggml-cuda.cu` and latency-bound smalls to the internal pipeline; a module
carries the internal pipeline only, so host-bounced prefill read **4877 against 6227** (-22 %).  The pipeline's own
peer-pulled copy-engine path (`GGML_CUDA_AR_P2P_LARGE`, one PCIe crossing instead of two) closes it: **5887**, and
after (d) and (b) were also fixed, **6223**.  The module therefore passes `GGML_CUDA_AR_INIT_P2P_LARGE` to its init,
which makes peer-pulled the **module's** default and leaves the delivery's default at 0; `GGML_CUDA_AR_P2P_LARGE=0`
still overrides it in both directions.

**(f) The module's build directory is a fourth thing that can go stale.**  `install-variants.sh` already rebuilds both
backend views because a mixed run's comm is hosted by the first device's library (§13.1).  The module is installed
next to that hosting library, so it has the same property and it cost a second hour here: a module built for one
arch, or not rebuilt after a source change, grades the previous code.  The script now builds and installs it too and
prints the arches it carries.

**What S2/S3 do not do, and what is left.**  No gate has run (S5).  The `.devops` change owes its `CONTAINERS.md`
note and the arch gate row at promotion (§12).  The ABI has one version and one provider; a second provider would
need the version word to carry more than an integer.  `DIAGNOSTIC.md` §46 is still staged
(`DIAGNOSTIC-46-REWRITE.md`) and now also owes the transport and `GGML_CUDA_AR_MODULE`.

### 14.3 S5 as built (2026-12-09): every gate PASSES, and the image builds the module

**S5 is done, and the tree it grades is `4cc3de75`** (the r462 tip `721dd1680` plus the campaign diff; the tree id is
the one `git add -A && git write-tree` gives in `/home/stew675/llama-r462`, and every PASS below is recorded against
it with `scripts/gate-evidence.sh record --tree 4cc3de75...`).

| gate | arms | result |
|---|---|---|
| `check-shlib-symbols` | RCCL=ON (`build-dl`, 33 libraries, the module among them) and a full **`-DGGML_HIP_RCCL=OFF`** build (`build-rccloff`: hip + module + base) | **PASS** both. `ldd -r` finds no unresolved symbol; neither build's library carries an RCCL dependency it does not link |
| `coherence` | 9B Q8_0, `prompts/recall.txt`, `-n 32`, seed 42: 2-device and 3-device, default against `GGML_CUDA_AR_MODULE=force` | **PASS**, `7972f0185e01` on **4/4** arms. A separate `-lv 4` run proves the force arms reached the module (`GGML_CUDA_AR_MODULE=force -- a homogeneous set is served by the collective module`) and the default arms opened none |
| `gate-prefill-logits` | 27B Q8_0, `--ppl build-dl/bin/llama-perplexity`: canonical `device 0`; `0,1` `-sm tensor` ch10 against the campaign's AR-pipeline base; `0,1` and `0,1,2` `-ab GGML_CUDA_AR_MODULE=force`; the mixed pair `0,3` `-ts 1/1` ch4 module against butterfly | **PASS** five points: 0.000000 / 100.0 %, 0.000474 / 98.471 %, 0.000474 / 98.471 %, 0.000436 / 98.078 %, 0.000469 / 98.725 % |
| `gate-host-pool` | 13 arms on Flash-Next IQ4_NL, including the two `-sm tensor` arms (the comm-domain code path) | **PASS** 61/61 checks; both split arms read `147 chars sha=e8e834bc572a`, `0 demoted / 0 retired` |
| `gate-arch-variants` | arms 1-10 on `build-dl`, `--devices 2 --gpu 0,1`; then the negative run | **PASS**, and the negative run exits 1 with arms 8/9/10 failing, as designed |
| `build-containers` | `.devops/rdna-rocm.Dockerfile`, `--target full`, ROCm 10.2.0-full, `ROCM_DOCKER_ARCH=gfx1201` | **PASS** (see below) |

**The number that is stronger than the gate asked for.**  The `-ab GGML_CUDA_AR_MODULE=force` base at `0,1` was
written to a fresh file, and its `base_sha256` came back `f9971028...` with `base_ppl=7.3491` -- **the same bytes as
the existing `GGML_CUDA_ALLREDUCE=internal` base**, which was recorded on the r461 build.  So on that point the
module's prefill logits are **byte-identical** to the internal pipeline's, across two builds, and the 0.000474 the
candidate reads is that arm's difference from the delivery's `ce` chain (the reference class of section 7.8, to three
decimals).  The mixed pair's point is 0.000469 against the butterfly, inside the same class.

**The image build, and the two things it proves.**  `scripts/build-containers.sh` reconstructs `release.json`'s tree
and refuses any other (`--force` recreates it, i.e. it would have deleted the campaign tree), so the same Dockerfile
and the same build args were driven by `podman build` against the campaign tree:

* the module step **runs and produces the module**: `libggml-multi-ar.so 168K (1 arches)` in the build stage, and
  `/app/libggml-multi-ar.so` (169 816 B) in the `full` image beside `libggml-hip-gfx1201.so` (433 663 992 B) and
  `libggml-hip-arch.so`;
* the loader **does not open it**: `LD_DEBUG=files` over a real `--list-devices` inside the image references
  `multi-ar` **0** times, and the device enumerates.  That is r401's loader rule proven on the artifact that ships,
  not only on the host build.

Two build environment notes, neither a campaign defect: the first attempt used the default rootless network and
stalled inside `pasta` on a 30.6 MB apt package (5 KB of progress in 30 s); `--network=host` completed the build in
11m20s with the compile layers already cached.  A second trap of my own: `rsync --exclude='build*'` silently drops
`common/build-info.cpp.in` and `cmake/build-info.cmake`, and the configure then fails -- anchor the patterns
(`'/build/'`, `'/build-*'`).

#### The gate needed two repairs, and the first is a fact worth keeping

**(a) Arm 8 assumed `mixedce` served every mixed split.**  It did, before S2/S3.  It now requires the transport the
census NAMES, and the served proof that belongs to it: `transport=multi-ar` requires **zero** `mixedce` censuses and
zero module declines (so a module that is loaded and idle cannot pass), `mixedce` requires at least one.  The text
stays ungraded, for the reason section 7.9 gives.

**(b) `GGML_CUDA_AR_COMM_STREAM=1` no longer reaches `mixedce`.**  It marks every rank as foreign, so the domain is
MIXED, so the module opens and serves it -- measured: `mixed-architecture comm domain: 2 rank(s), 2 of them owned by
another backend library, transport=multi-ar`.  The diagnostic arm therefore no longer tests what its name says.  The
arm now sets `GGML_CUDA_AR_MODULE=0` in every run and asserts that switch took (its own line, and no
`transport=multi-ar`), so it grades `mixedce` again either way.  **Whether the explicit diagnostic should take
precedence over the module in the CODE is the maintainer's decision**, and the arm is correct under both answers.

**(c) Arm 10 is new: the transport ladder.**  One run per rung, each graded by the census: module present ->
`transport=multi-ar`, 0 `mixedce` censuses, 0 declines; module renamed away -> `transport=mixedce`, 7 censuses; the
path override (`GGML_CUDA_AR_MODULE=/nonexistent/libggml-multi-ar.so`) -> `transport=mixedce` and the census names
the path; `GGML_CUDA_AR_MIXED_CE=0` -> **no comm domain at all** (0 domain lines, 0 censuses).  Every rung loads and
decodes, and the ladder is non-vacuous at both ends.  The arm restores the module inline, and the gate's own
`cleanup` restores it too, so an interrupted run cannot leave a build view without its module.

**Also staged here:** `BUILDING-REWRITE.md`, the `BUILDING.md` text for the two build shapes.  Its load-bearing fact
is measured, not assumed: the module target is inside `if (GGML_BACKEND_DL AND NOT CXX_IS_HIPCC)`, so it exists only
in the per-arch-split shape, and it links **no** RCCL (`ldd`: 0; neither source names it) while each per-arch library
does.  RCCL's remaining role is the host-resident-MoE ring on a homogeneous set
(`ggml_backend_cuda_comm_select_arm()`: `host_experts && nccl_ready -> nccl_arm`, else `ce`).

**What S5 does not do.**  No release action: no tag, no fork refresh, no image push, and `release.json` is untouched,
so `scripts/validate-set.sh` is not owed.  S6 (the block cut into `0016`) is the next step and the maintainer's
decision; the `.devops` change, `CONTAINERS.md`, the arch gate row, `DIAGNOSTIC.md` section 46 and `BUILDING.md` all
land with it.

#### The transport-precedence decision (2026-12-09, the maintainer's ruling): the module keeps precedence, and the ladder is inert on a supported shape

**The question.**  `GGML_CUDA_AR_COMM_STREAM=1` marks every rank foreign, so the domain is mixed, so the module opens
and serves it.  The flag therefore no longer reaches `mixedce` on its own.  Two answers were possible: keep the module
first (and reach the fallback with `GGML_CUDA_AR_MODULE=0`), or make the flag skip the module.

**The ruling: the module keeps precedence** (option A), on two conditions that were then measured.

1. **A normal homogeneous run must not be pushed onto the mixed path.**  It is not, and by construction: the
   module's open has exactly **two** call sites in the tree, both gated -- the mixed-domain branch
   (`ggml-cuda.cu:8814`, taken only when `ret->mixed_ranks`, which only a rank owned by ANOTHER per-arch library
   sets) and the `GGML_CUDA_AR_MODULE=force` block (`:8844`).  Measured with `LD_DEBUG=files` on this build, the same
   command twice: 2 x R9700 (homogeneous) references `libggml-multi-ar.so` **0** times -- it is not even `dlopen`ed
   -- while the mixed pair (0,3) references it **12** times, including the loader's `dynamically loaded by` line.  The
   homogeneous arm's own all-reduce chain is untouched.
2. **The gates must still be able to reach `mixedce`.**  They can: arm 9 sets `GGML_CUDA_AR_MODULE=0` in every run and
   asserts the switch took (the module's "disabled for this run" line present, no `transport=multi-ar` line), so it
   grades `mixedce` whatever the precedence becomes.

**What the decision costs: nothing in the tree.**  No code changes, so the graded tree stays `4cc3de75`, the cut keeps
reproducing it, and all six PASSes remain valid.  The change is the text: `DIAGNOSTIC.md` section 46 (staged in
`DIAGNOSTIC-46-REWRITE.md`) now says the flag selects the **ladder**, not a transport, names `GGML_CUDA_AR_MODULE=0`
as the way to reach `mixedce`, and carries a four-row operator table.

**What is deferred, and why.**  Two record-honesty items would each move the tree and buy no behaviour: the
`COMM_STREAM` comment in `ggml_backend_cuda_comm_init` still names a "FP32 RCCL wire" and a "synchronise bracket",
neither of which exists; and under the flag the census reports "N of N ranks staged by another library" for ranks the
module launches on their own compute stream.  Both are recorded in `TODO` #456 and belong to the next change that
moves the tree for its own reasons.

## 15. The promotion runbook (S6 and the release), for the session that runs it

**Not started.**  S5 is done and pushed; the cut is decided (block `0016`) and its risky half is MEASURED.  Two facts
were measured on 2026-12-09 and they are what make this runbook short:

* **the fold is exact.**  In a throwaway clone at `721dd1680 -- detach` (`/home/stew675/llama-cut`): checkout
  `cd517ff99` (block `0016`), `git apply` this directory's `step1g-multi-ar-module.diff` (**zero fuzz**, all six
  files), amend, then cherry-pick `47e8e3783` and `721dd1680`.  Both replay with **no conflict** (0017 and 0300
  touch none of the campaign's six files), and the resulting tip tree is **`4cc3de75`** -- the tree the six gates
  graded.  So the cut owes **no behavioural re-run**: `scripts/gate-evidence.sh check --tree 4cc3de75...` already
  answers `ok` for all six.
* **the optional artefacts need no re-cut.**  `optional/*/*.patch` (0100, 0101) both still `git apply --check` clean
  on the cut tree, even though 0100 edits `ggml-cuda.cu`.  Their recorded `optional_tree` does change, so
  `scripts/make-release.sh` must be re-run to re-record it.

**The steps, in order.**  Every one of these needs a clean tree and none may be left half-done.

1. Build a **canonical chain** at `release.json.base` with `scripts/apply-all.sh` in a scratch tree -- not in
   `~/llama.cpp` (it sits at the r461 tip and is not to be moved without asking), and not in a clone whose commits
   were made by hand: `apply-all.sh` pins the committer identity and stamps the committer date from the author date,
   and that is the reproducibility contract the new `.tip` depends on.
2. Fold the diff into block `0016` (`git apply`, then `commit --amend`).  The message must name the feature and
   `TODO` #456, and it must record that r454's mixed RCCL branch is deleted in the same change (no tombstone).
3. Replay `0017` and `0300`; assert the tip tree is **`4cc3de75`**.  If it is not, stop -- the cut is not the graded
   tree and every gate is owed again.
4. `scripts/make-patches.sh` (19 default patches + `rdna-boosts-all.patch`), then `scripts/make-release.sh`
   (`--base`/`--tip`/`--tree` are inherited from `release.json`; `.tree` moves `43b0d261` -> `4cc3de75`, `.tip` moves,
   `.base` does not).  **The revision is `r463`**: take it from the tags by the numeric suffix
   (`git tag --list 'v*-r*' | sed 's/.*-r//' | sort -n | tail -1` = 462), never with `sort -V` (AGENTS.md carries
   the measurement of why).
5. `scripts/validate-set.sh` (owed: patch artefacts changed), then `scripts/check-rung-file-sets.py`,
   `scripts/check-block-closure.py` (ratcheted -- 0016 gains six files, which the rung check treats as growth, and
   no block gains a symbol from a later one), `scripts/check-credit.sh`, `scripts/check-windows-paths.sh`,
   `scripts/check-windows-portability.sh`.  `check-gen-docs.sh` is **not** owed: no option is added.
   `scripts/gate-optional-build.sh` is not owed either, because no optional patch changed.
6. The docs, in the same commit as the cut: replace `DIAGNOSTIC.md` section 46 with `DIAGNOSTIC-46-REWRITE.md` and
   delete the staged file; add `BUILDING.md` from `BUILDING-REWRITE.md` and delete that; add the block `0016` note to
   `patches/README.md`; add the `CONTAINERS.md` note for the module in the image (it is ~46 KB of device code per
   arch and it is copied to `/app/lib`); add the `MANIFESTS.md` arch-gate row; write the `WORKLOG.md` entry with the
   revision; update `TODO` #456 (it stays OPEN -- no balanced 3-device box has been measured, so this is not yet a
   reportable fix for issue #453).  No `ENVIRONMENT.md` section is owed: all three variables are diagnostic-class.
7. **Move this campaign to `archive/work/mixed-ce-allreduce/`** and fix the paths that reference it (`TODO` #456,
   `WORKLOG.md`, `patches/README.md`), then delete the `wip/` entry and update `wip/CAMPAIGNS.md`.  A promoted
   campaign does not become a stub.
8. Merge `campaign/mixed-ce-allreduce` to `main` **after** the cut, never before: the branch carries the campaign
   record and the gate repair, and the cut carries the deliverable.

**Then the release actions, which are a separate sign-off** (`AGENTS.md` -> *Authorization stops*): the tag
`v18-8e821c729-r463`, `scripts/fork-refresh.sh --build --gates --push` (the personal fork only), and the off-host
image publish (the worker picks the tag up; `--verify-only` afterwards is what proves it resolved).

**The one thing no step above can close.**  The reporter's balanced 3-device box is still unmeasured, and the ten
non-gfx1201 arches are a **link** result, not a launch result.  Issue #453 cannot be reported as fixed on this
release; `TODO` #456 says so and stays open.
