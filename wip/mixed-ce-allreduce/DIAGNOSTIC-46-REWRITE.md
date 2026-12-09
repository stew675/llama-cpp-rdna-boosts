# The staged replacement for `DIAGNOSTIC.md` §46 (step 3 of `README.md` §9)

**State: STAGED, NOT APPLIED.**  This file is the §46 text the campaign owes, written against the code as it stands
in the campaign's working-tree diff (`step1d-mixed-ce-fp32-wire.diff`).  It is **not** in `DIAGNOSTIC.md` yet, and
that is deliberate.

**Why it is staged and not applied.**  `DIAGNOSTIC.md` describes the **shipped** tree, and today's §46 matches
r461 exactly: it documents `GGML_CUDA_AR_COMM_STREAM` as r454's FP32 RCCL wire, and it documents
`GGML_CUDA_AR_MIXED_ALL_SIZES`, which patch `0016` really does define.  The campaign deletes that RCCL branch and
both variables exist in no patch (`GGML_CUDA_AR_MIXED_CE*` name only this directory).  Applying this text now would
make a delivery doc describe code the delivery does not carry, and would delete the documentation of a variable
`0016` still ships.  §46 must therefore change in the **same commit** as the block cut (step 6,
`README.md` §11: block `0016`), not before it.

**What the promotion change owes, in docs:**

* replace `DIAGNOSTIC.md` §46 with the text in this file (the section keeps its number);
* **no** `ENVIRONMENT.md` section is owed: all three variables are diagnostic-class (one kill switch, one control
  arm, one test hook), so the two files' shared numbering does not gain a section;
* `scripts/gate-arch-variants.sh` arm 9 grades `GGML_CUDA_AR_COMM_STREAM` and arm 8 the mixed split, so step 4
  changes that script in the same commit;
* `patches/README.md` gains the block `0016` note, and `CONTRIBUTORS.md` needs no row (no external contribution).

---

## 46. The mixed-architecture comm domain: `mixedce` and its three switches (`GGML_CUDA_AR_MIXED_CE`, `_WIRE`, `_VERIFY`), and `GGML_CUDA_AR_COMM_STREAM` — block `0016`

A `-sm tensor` split whose devices come from more than one per-arch variant library is served by ONE library's comm
layer (issue #453).  A rank another library owns is resolved through the public device properties (PCI bus id to
runtime ordinal), and every per-rank step then runs through **that rank's own public backend API** -- a one-node graph
for the stage conversion and the sum, and a peer DMA this comm layer issues for the chunk exchange.  No library
launches a kernel on a device it does not serve, and RCCL is never involved: r454's mixed RCCL ring is deleted,
because upstream does not validate a mixed communicator (rccl#2138/#2189) and its failure mode is uncatchable (RCCL
logs FATAL and a co-rank can spin, so the process dies or hangs at model load).

The arm is called `mixedce` and it keeps the copy engine's shape: reduce-scatter, then all-gather, over a staging
buffer.  **Two ranks take one single-exchange hop**; **three or more take `n-1` reduce-scatter rounds and `n-1`
all-gather rounds**.  Every phase is ordered by an event; nothing is synchronised per phase.  It is installed as the
comm domain's only arm for a mixed set -- by circumstance, not by a variable -- and it serves **every** tensor size,
because a mixed set has no low-latency small-tensor arm to decline to.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_AR_MIXED_CE` | `1` | kill switch | `=0` restores the pre-campaign behaviour exactly: the Meta backend's generic per-device reduction (the "butterfly"), which is correct and slow. This is the non-vacuity arm of every mixed gate: with `=0` a run must print **no** `mixedce` census line at all, and it prints `GGML_CUDA_AR_MIXED_CE=0 -- a mixed-architecture split uses the generic per-device all-reduce (the butterfly; correct, slow)` once instead. |
| `GGML_CUDA_AR_MIXED_CE_WIRE` | `bf16` | A/B control | `fp32` selects an fp32 wire: the same algorithm, the same ordering, double the transferred bytes and no rounding. This is the arm the wire is graded against, never a supported default: on two R9700s it reads **-17 % prefill and no decode change** (1674.80 against 2022.95 t/s pp2048; 25.06 against 25.30 tg256), and the bf16 wire's mean prefill-logit KLD against it is **0.000460**, which is the same class as the delivery's own bf16-versus-fp32 all-reduce reference (0.000474). A wire is an algorithm property, so a lossy one is never implicit and the census always names it. |
| `GGML_CUDA_AR_MIXED_CE_VERIFY` | `0` | test hook | `=1` makes every collective read its own result back and print the `verify:` line below. It drains each rank and reads the caller's tensors, so a run under this hook is **not** a timing arm. Two numbers, because they fail differently: an exchange that moves the wrong bytes, and an exchange whose arithmetic is wrong. |

**What the lines say.**

* Init, a mixed set served by `mixedce` (one line per comm domain, so two for a model with two of them):

  ```
  ggml_backend_cuda_comm_init: mixed-architecture comm domain: 3 rank(s), 2 of them owned by another backend
  library, copy-engine shape (reduce-scatter then all-gather) over a peer DMA, bf16 wire unless
  GGML_CUDA_AR_MIXED_CE_WIRE=fp32 (issue #453)
  ```

* Per call, sampled (call 1, then every 64th), at `-lv 4`:

  ```
  ggml_backend_cuda_comm_allreduce_mixed_ce: census: call 1, 3 rank(s) x 10240 element(s), 2 rank(s) staged by
  another library (*), 20480 B staging/rank, bf16 wire, async exchange (2 reduce-scatter + 2 all-gather round(s),
  1/3 rank(s) event-ordered), ranks: 0(dev 2) 1*(dev 0) 2*(dev 1)
  ```

  `*` marks a rank whose backend belongs to another library (its stage and sum are that library's graph, ordered
  through the public `ggml_backend_event_*` handles).  `event-ordered k/n` counts the ranks whose compute stream
  this library can name.  The **form** is named because a 2-rank arm takes one hop where the general form takes
  rounds, and a census that cannot say which one ran is not a census.

* Test hook, after the exchange:

  ```
  ggml_backend_cuda_comm_allreduce_mixed_ce: verify: 3 rank(s), ranks-identical (max differing elements) 0,
  worst |error| / sum |inputs| 7.654e-03 (bf16 bound 1.953e-02), elements over the bound: 0/10240,
  non-finite elements (a model fault, not this arm's): 0, rms |error| / rms sum 1.788e-03
  ```

  Read it as three independent claims.  **`ranks-identical 0`** is the exchange's oracle: every rank must hold the
  same bytes, and a wrong chunk pairing breaks it immediately.  **The error is bounded, and the bound is the wire's
  own**: a correct arm performs `2n-1` roundings of the wire type, each at most half an ulp of the value rounded,
  and every such value is at most the sum of the `|inputs|` -- so `elements over the bound` must read **0** at any
  rank count and either wire, and a wrong operand or a wrong chunk map blows through it.  **The denominator is the
  sum of the `|inputs|`, never the sum**: the partials of a real activation cancel, so a correct arm divided by its
  own sum reads 0.1 to 0.7 and moves with the data.  `non-finite elements` is reported separately and excluded from
  the bound, because NaN in the *inputs* is a model fault (`TODO` #455), not a comm fault, and counting it as one
  sends the reader after the wrong layer.

**The declines, each said once, each latched for the process.**  `mixedce` never oscillates between transports: any
failure sets a latch and the butterfly serves that call and every later one.

* `mixedce declined at peer exchange -- the generic per-device all-reduce serves this call and every later one
  (latched; the arm never oscillates between transports)` -- a peer copy the driver refused, a failed graph
  dispatch, or a staging allocation (`staging allocation`) or scratch context (`scratch context`) that could not be
  created.  The failing HIP call's sticky error is cleared for every rank first, so the butterfly's own launches are
  not poisoned by it;
* `no comm domain: rank N (NAME, BUSID) is not a HIP device this process can address by PCI bus id`, or
  `... could not create a stream on rank N (runtime device D)` -- the rank cannot be a collective rank at all, so
  the whole split takes the butterfly.  An **integrated device is a first-class rank**: it is a real
  `GGML_BACKEND_DEVICE_TYPE_GPU` with a peer DMA, and r454's "an integrated device is not used as a collective
  rank" decline is gone;
* `GGML_CUDA_ALLREDUCE=<arm> is not available for a split across backend libraries (this library's kernels do not
  exist for a foreign architecture) -- using the mixed copy-engine arm, and RCCL is not involved` -- a request for
  `ce`/`q8ce`/`internal` on a mixed set.  `GGML_CUDA_ALLREDUCE` keeps its meaning for a homogeneous set and is only
  *reported* here;
* `GGML_CUDA_AR_MIXED_CE=0 ...` -- the kill switch, above.

None of the decline lines is an error: the split is still correct through the generic path.  A run that reports
NEITHER a comm domain NOR a reason is the only vacuous outcome.

**`GGML_CUDA_AR_COMM_STREAM` (default `0`) changed meaning.**  It now runs a **single-architecture** split through
the arm a mixed set uses -- `mixedce` for every size, with every rank marked foreign in the rank table (a comm-owned
stream per rank, `dev_ids = -1`, `rank_owned = 0`) -- so the mixed bookkeeping can be exercised and gated on a box
with one architecture, which is the only kind most boxes are.  Three facts about it, because they are easy to
over-read:

* it **no longer changes the wire**; r454's FP32 RCCL wire is gone with that branch;
* on one architecture every rank's backend is still this library's, so `mce_kern` is still nameable and the per-rank
  steps still run this library's own kernels.  The census is what says so: it prints `n/n rank(s) event-ordered`
  while marking all `n` ranks `*`.  The `*` is the **rank table**, not the mechanics;
* it is therefore an arm for the arithmetic and for the bookkeeping, **not** for the per-rank public-API path.  Only
  a real mixed set reaches that (gfx1201 + an iGPU is two libraries and a real peer DMA), and a gate that claims
  otherwise is grading the wrong thing.

It stays a diagnostic: the arm it selects reads the same text as the default chain on a stable pair, but it is not a
supported configuration and it is not what a consumer runs.

**`GGML_CUDA_AR_MIXED_ALL_SIZES` is DELETED.**  It existed to keep r454's RCCL ring for decode-sized tensors in a
mixed set, because a mixed set had no small-tensor arm and RCCL's per-call latency is what the internal pipeline
exists to avoid.  `mixedce` has no such latency to avoid (its per-rank work is one DMA plus one sum, the same count
the butterfly spends) and a mixed set never consults the small/large threshold at all, so it serves every size and
the switch has nothing left to choose.  A stale `GGML_CUDA_AR_MIXED_ALL_SIZES=1` in a script is now silently inert.
