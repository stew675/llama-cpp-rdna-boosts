# wip/mixed-ce-allreduce — a mixed-architecture `-sm tensor` split served by a new `mixedce` all-reduce (`TODO` #456, OPEN)

**Status (2026-12-08).** Design settled, **nothing implemented, nothing in `patches/`, nothing applied to the fork**.
This file is the whole handover: a fresh session should be able to start at §9 without reading the issue thread.
`TODO` **#456** is the handle. The design conversation, the RCCL evidence and the rejected alternatives are §2-§3.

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

## 4. The design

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

## 8. Issue #453: the workaround and the fix

**Told to the reporter (2026-12-08, comment on #453): try a source build with both architectures in one library and
no RCCL** — `-DGPU_TARGETS/-DAMDGPU_TARGETS="gfx1030;gfx1100"`, `-DGGML_HIP_RCCL=OFF`, `-DGGML_BACKEND_DL=OFF`. It is
the pre-r401 shape for that pair, so the copy-engine arm comes up, `ncclCommInitAll` is never called, and the failure
in his log cannot occur. **It is a workaround, not the fix:** it needs a source build, it is one published pair at a
time, and it protects only the arches that pair covers. His result also decides §3's fallback row: if a two-arch
library restores his ~1493 t/s, the pair image becomes a defensible stopgap for people who cannot build.

**The fix is this campaign**, and the issue thread must be answered that way: `mixedce` on the current image, all 11
per-arch libraries dynamic exactly as today, no compiled pairs, no RCCL in the mixed path.

## 9. The first session's steps

| step | what | exit criteria |
|---|---|---|
| 0 | read §1-§3, then run §7's three measurements on the r461 tree | the numbers are in this file, and the arm's expected win is stated as a range |
| 1 | the conversion-identity check and the arm's skeleton behind `mixed_ranks` with the census, running the **bf16 wire only** | a mixed split decodes through `mixedce`, the census names the ranks, the text is stable over 3 repeats, `=0` reproduces the butterfly |
| 2 | the fp32 wire arm + the wire A/B on the mixed box and the homogeneous control | the KLD of `mixedce-bf16` vs `fp32` sits in the same class as `ce-bf16` vs `fp32`; the homogeneous anchors are unmoved |
| 3 | remove r454's mixed RCCL branch and probe, and rewrite `DIAGNOSTIC.md` §46 | no mixed path can reach RCCL; the doc's census list matches what the code prints |
| 4 | the gate arm in `gate-arch-variants.sh` (+ arm 8's decline becomes the `=0` arm) and the negative test on the pre-change binary | the gate FAILS on the pre-change binary and PASSES on the campaign tree, with the vactity lines |
| 5 | `gate-host-pool.sh`, `gate-prefill-logits.sh --ab`, the coherence set, `check-shlib-symbols.sh` | the mixed change owes these because it edits the comm layer and the copy path's neighbours |
| 6 | the promotion ask (block placement below) | the maintainer's decision, recorded |

## 10. Traps

* **Do not read the homogeneous arms' rates as "unchanged" without the before-number** (§7.3). They are the arm this
  change is most likely to disturb, and `ce`'s rates are the delivery's best-measured numbers.
* **Do not let the arm oscillate.** One decline latches to the butterfly for the process.
* **Do not use the destination's compute stream for a cross-library copy** — that is what r453 removed and r454
  bracketed. The comm's own stream, plus the public synchronise, is the whole contract.
* **Do not treat a passing text as evidence of the wire's exactness.** A bf16 wire is a numerics change; it is graded
  by KLD against the fp32 arm, and the text is only a coherence anchor.
* **Do not "fix" the butterfly.** It is the fallback and it is correct; this campaign adds an arm, it does not
  rewrite the generic path.
* **A mixed split's arithmetic is not bit-identical to a single-architecture one** by construction (that is already
  recorded in the r454 reply). Do not chase a single-device hash.

## 11. Definition of done, and promotion

**Done** = the six steps above; a mixed `-sm tensor` split on two architectures runs through `mixedce` at a rate
within the stated range of the homogeneous pair at the same device count, with the wire's KLD in the shipped class,
one stable text over N repeats, the census proving the arm ran, the kill switch reproducing the butterfly, the
homogeneous arms and the coherence set unmoved, the gate negative-tested, and `DIAGNOSTIC.md` §46 rewritten with no
RCCL mixed path left anywhere.

**Promotion** is a **block decision and is the maintainer's**: by layer this is comm code (block `0002`), but r454
found that `0002`'s rung no longer carries the code these hunks edit and a three-way apply there produced eight real
conflicts, while the last-toucher route (`0016`) replayed with zero conflicts. Ask before cutting. Who pays the gate
ladder (this campaign or the release that carries it) is part of the same decision.

**Handles.** `TODO` #456 (this work; the handle was first named by `WORKLOG.md` 261207.029 and had no row until
2026-12-08). Related and **separate**: `TODO` #455 (an iGPU second device faults in the split prefill on a gfx1100
box — a model/kernel-shape fault, not the comm layer), `TODO` #457 (`--fit` hangs when its trial reaches an arch this
ROCm has no kernel for).
