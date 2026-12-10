# `mixed-split-boundary/` — everything that happens where two per-arch backend libraries meet

**Status: OPEN, nothing implemented, nothing in `patches/`.**  Opened 2026-12-09, the day r463 shipped
(`v18-8e821c729-r463`, tree `a5518b84`), on the maintainer's instruction that this be one campaign covering **all**
the outstanding work on a split that spans per-arch libraries, and that it be measured on a real RDNA3/RDNA4 pair
rather than inferred.

**The one-line goal.**  A `-sm tensor` (or `-sm layer`) split across two per-arch libraries should behave like a
split inside one library: the same decode rate, no per-collective ordering tax, one boundary crossing per graph,
and a transport that names itself.  Today it is correct and fast at prefill, and it loses about half of its decode
to the boundary.

---

## 0. Read this first

**What this campaign supersedes.**  It is the successor to `archive/work/mixed-ce-allreduce/` (promoted into block
`0016` at r463).  That campaign's §14 (the module) and §15 (the promotion runbook) are the provenance for what
shipped; read them once, and do not re-derive them.  Its §0 (the eliminated candidates) is still the reason the
design is what it is.

**What to read, in order.**

| file | for |
|---|---|
| `archive/work/mixed-ce-allreduce/README.md` §14-§15 | what the module is, what S1-S5 measured, and the six defects the effort produced |
| `DIAGNOSTIC.md` §46 | the two transports, the switches, the censuses and the decline lines, as shipped |
| `BUILDING.md` | the two build shapes.  Shape B is the only shape this campaign is about |
| `INVARIANTS.md` r453, r463 (`r401` for why the split exists at all) | the two rules the mixed path rests on: ownership is the backend's identity, and a library's device index is a position in ITS table |
| `WORKLOG.md` 261209.002 | the release entry, including the sentence that this campaign exists to test |
| `scripts/gate-arch-variants.sh` | arms 1-10, the transport ladder, and arm 9's `GGML_CUDA_AR_MODULE=0` |
| `benchmarks/prefill-logit-methodology.md` | the KLD protocol, which is the only oracle a mixed pair has for numerics |

**Do not re-open:** the four eliminated candidates in the archived campaign's §0; the choice of a
cross-architecture collective module over a per-rank staging exchange (§14); whether the module should be a backend
(it must not be, r401); the fused-pipeline source (`ggml/src/ggml-cuda/allreduce-hip.cu`) being shared by the module
and the delivery chain.

---

## 1. The state we start from

**r463 shipped the fused collective and it works.**  On this fleet: a homogeneous pair runs the module at parity
(2 x R9700, 9B Q8_0, `GGML_CUDA_AR_MODULE=force` **89.64** tg64 against the delivery chain's **89.96**, prefill +0.3
%, same text), the ladder is green in `gate-arch-variants` arms 8-10, the loader never opens the module on a
homogeneous run, and the mixed pair on this box reads a KLD of **0.000531 / 98.529 %** against the butterfly.

**The reporter then measured the first balanced mixed pair** (issue #453, gfx1100 + gfx1201).  His logs are the
starting point of this campaign and they are attached to the issue; the numbers that matter:

| arm (27B Q5_K_M, 2 devices, `-sm tensor`) | pp2048 | tg256 | note |
|---|---|---|---|
| shape A, one fat 2-arch library (r463 build) | 1443.68 | **47.67** | the target.  Not a mixed domain at all |
| shape B, `transport=multi-ar` | 1403.98 | 22.34 | the module, serving every collective |
| shape B, `transport=mixedce` | 1419.81 | 23.90 | the fallback, serving every collective |
| shape B, butterfly (`GGML_CUDA_AR_MIXED_CE=0`) | 349.57 | **32.59** | base's generic per-device path |
| shape B, `-sm layer` (no collective at all) | 684.33 | 12.29 | see item B below |

Everything above is from a build with `NDEBUG` undefined (`llama-bench` printed `warning: asserts enabled`), so it
needs one Release re-run before it is quoted as a record.  The *mechanism* conclusions below do not depend on that.

**Three measurements from his logs that this campaign is built on.**

1. **Decode is 640 collectives of latency.**  163,968 collectives for a 256-token generation, each **5,120
   elements** (10,240 B staged per rank in bf16).  Per token that is ~6.5 MB, about 0.5 ms at PCIe 4.0 x16, i.e.
   ~2 % of a 30 ms step.  So the bytes are irrelevant at decode and the per-call cost is everything.  Prefill
   collectives are **10,485,760 elements** (21 MB staged per rank), 768 per pass, and there the staged transports
   are 4x the butterfly.
2. **The per-call deficit is 17-22 us.**  Butterfly to `mixedce` is 11.2 ms/token over 640 calls; butterfly to the
   module is 14.1 ms/token.  Against a 0.4 us transfer.
3. **A layer split crosses the library boundary ~665 times per graph.**  170,373 cross-library copies in each tg256
   arm, each one base's blocked path (synchronise both backends, then a host bounce).

**And one reproduction from this fleet**, on the r463 tree, same model, same flags, only the library count changed:

| `-sm layer`, 2 devices | scheduler splits | compute buffers | 1 GB token embedding |
|---|---|---|---|
| one library (2 x R9700) | **3** | 176.22 + 105.80 MiB | `CPU_Mapped` |
| two libraries (R9700 + iGPU) | **77** | 1557.71 + 347.77 MiB | `ROCm_Host` |

a `-sm tensor` split is identical in both shapes (2 splits, 79.33 + 32.03 MiB), except that the embedding moves
from `CPU_Mapped` to a plain `CPU` buffer.  So the tensor path's boundary cost is the collective, and the layer
path has a placement defect of its own.

---

## 2. The register: everything outstanding

| id | symptom | what is known | instrument | where the code is |
|---|---|---|---|---|
| **A. BRACKET** | the module costs 22 us more per collective than base's generic path, on a mixed pair only | a rank this library owns is launched on its own compute stream (free ordering); a rank another library owns is launched on a comm-owned stream and bracketed by two events (record + wait in, record + wait out = four driver calls).  On a homogeneous pair there is no bracket and the module is at parity, so the bracket is the cost | per-collective timing probe (`archive/work/mixed-ce-allreduce/probe/arpair.cpp` as the base) with the bracket on and off; a bracket counter in the census | `ggml_backend_cuda_comm_allreduce_multi_ar`, `ggml-cuda.cu:7324-7411` |
| **B. PLACEMENT** | a layer split across two libraries does 77 splits where one library does 3, and ~665 cross-library copies per token | reproduced here (table above).  Weights are correctly 50/50 (9301 + 9581 MiB), so the layer assignment is right and the *node* placement is not.  Each crossing costs base's blocked copy | `GGML_SCHED_DEBUG=2` split counts on both shapes; a per-token copy count | the model's device placement (`llama_model::layer_weights()` / `load_tensors()`), `ggml-backend-meta.cpp`'s copy path, and whatever maps a node to a backend across libraries |
| **C. BUFT-ID** | the 1 GB token embedding lands in `ROCm_Host` in a layer split and in a plain `CPU` buffer in a tensor split, where one library gives `CPU_Mapped` | almost certainly the same root cause as B: a buffer type is chosen by an identity test that differs across two libraries (the class r453 fixed for the backend guid) | the `load_tensors:` buffer-size lines on both shapes; `ggml_backend_buft_is_*` / `supports_buft` across libraries | the loader's buffer choice, `llama-model-loader.cpp` |
| **D. GFX1100-LAUNCH** | the module's kernels on a non-gfx1201 architecture have never been *launched* by us, only linked | the image covers eleven arches; S1 proved a link and a gfx1201 launch, and the reporter's log is the first gfx1100 launch (`internal all-reduce is UNVERIFIED on gfx1100`).  No correctness oracle has run there | `GGML_CUDA_AR_MIXED_CE_VERIFY=1` on a balanced pair; `probe/arbytes.cpp` extended to gfx1100 (module against the per-arch library, byte identity) | none: this is a verification gap, not a defect |
| **E. MODULE-VACUITY** | a module arm cannot prove it served anything beyond its init line | `mar_calls` is counted (`ggml-cuda.cu:5903`, `:7393`) and `ggml_multi_ar_calls` exists in the ABI, but **nothing prints it**.  `mixedce` has a per-call census; the module has none | a teardown census line | `ggml-cuda.cu`, `multi-ar.cu` |
| **F. SIZE-ROUTE** | the butterfly beats both staged transports at decode on a balanced pair (32.59 against 22.34/23.90) | the homogeneous chain already routes by size (smalls to the internal pipeline, larges to the copy engine); a mixed domain has no small-tensor arm.  `comm_allreduce` returns bool and the meta backend falls back **per call**, so a size decline is nearly free to try.  The mixed branch currently *latches* on a decline, so this needs a non-latching path.  The sequence-parallel arm already counts the fallback (`sp_exec[2]`); the general subgraph path does not | a per-form fallback counter plus the per-collective probe at both sizes | `ggml-backend-meta.cpp:5150-5166`, the mixed branch of `ggml_backend_cuda_comm_init` |
| **G. DOCS** | four documentation defects, all reported by the tester | `BUILDING.md` defines `ARCHES` and never uses it (the secondary loop and the module's arch list hardcode `gfx1030`); `arch probe: visible '%s'` prints only `arches.front()`; nothing says a **layer** split has no comm domain, which is what made a layer run look like a contract violation; `-DGGML_HIP_NCCL` does not exist (the option is `GGML_HIP_RCCL`, default off) | reading | `BUILDING.md`, `ggml/src/ggml-backend-reg.cpp:782` |
| **H. GATE** | no gate has ever graded a real two-architecture split end to end on our own hardware | `gate-arch-variants` arms 8-10 reach the code with `GGML_CUDA_AR_COMM_STREAM=1` on one architecture, which is a *preview* of the selection and cannot reach the per-rank public-API path.  The radix pair makes a real one available | the gate itself | `scripts/gate-arch-variants.sh` |

**The reporter's outstanding asks**, tracked here so they are not lost: a Release rebuild with the cache lines; the
single-card control on the 24 GB card (`-dev ROCm1`); and the verify-hook run, which is the only correctness oracle
his pair can give us.

---

## 3. The hardware: `radix` plus the 7900 XTX

**The plan (the maintainer's, 2026-12-09).**  Move the RX 7900 XTX (gfx1100) out of `fingon` and into `radix`,
which holds one R9700 (gfx1201).  `radix` then IS the reporter's shape: two architectures, two libraries, one
`-sm tensor` split, and a balanced-ish pair (16 GB RDNA4 beside 24 GB RDNA3) instead of this box's iGPU tail.

**What it unlocks.**  Every item above except D's other nine architectures becomes measurable:
the bracket's end-to-end cost (A), the layer placement defect (B, C), a gfx1100 launch with an oracle (D), a
balanced-pair KLD point for `gate-prefill-logits` (the current mixed point is iGPU-bound), and a real mixed arm for
`gate-arch-variants` (H).

**What it cannot do.**  A **balanced three-device** mixed set needs a second RDNA3 card; the reporter's original
3-device report stays unmeasured here, and his run remains the only source for it.  The other nine image
architectures stay a link result (D), unless a box appears.

**Prerequisites, in order, before any measurement is believed.**

1. **The ROCm install on `radix` must cover gfx1100.**  This fleet's trees are named for their arch set
   (`/opt/rocm-10.2.0-gfx120X`), so a gfx120x-only Tensile set would fail the 7900 XTX exactly the way the iGPU
   fails here (`INVARIANTS.md` r401 / `WORKLOG.md` 261209.003: a listed device whose arch the install has no
   kernel for).  Prove it with one card: `llama-cli -m <27B-class> -ngl 99 -fa 1 -p <2k tokens> -n 2` on the 7900
   XTX alone.  If it fails there, it is a host install gap and no campaign work applies.
2. **Shape B, both arches**: `ARCHES="gfx1201 gfx1100"`, one library per arch, `libggml-hip-arch.so` beside them,
   and the module built with `-DAMDGPU_TARGETS="gfx1201;gfx1100"`.  Multi-arch modules have been *built* here before
   (the S1 spike and every image), but no run on this fleet has ever used one, so the launch path across two arches is
   as new as the hardware.
3. **The tree must be `release.json.tree`** (`a5518b84` today) or a campaign branch off it, and every number is
   quoted with the tree it came from.  A campaign patch is applied to the tree, never to the delivery set.
4. **Box hygiene**: one arm at a time, idle box, `HIP_VISIBLE_DEVICES` always pinned, no `-lv` on a text arm.

**What stays on the primary box -- which is `soar`, not `radix`.**  The delivery's own gates (a homogeneous 3-card
box is the anchor for text and for the prefill-logit canonical points), the builds for the delivery set, and the
container work.  `radix` is the mixed-shape box; it does not replace the primary.  See sec 9.0 for the fleet: no host
here has ever held 2 x R9700, so a "homogeneous pair" anchor exists only on `soar`.

---

## 4. The work plan

Each step has one exit criterion and none may be left half-done.  Steps A and B are independent and can be taken in
either order; D depends on S0 only.

| step | what | exit criterion |
|---|---|---|
| **S0** | `radix` stands up: the card moved, prerequisite 1 proven on both cards, shape B built for both arches with the module, `--list-devices` shows one device per library, and a mixed `-sm tensor` run prints `transport=multi-ar` | both cards run real work; the ladder prints; the build's tree is the release tree |
| **S1** | **instruments**: a per-collective timing probe (bracket on/off, at 5,120 and at 10.5M elements) and a diagnostic census that prints, per domain, the collectives served, the brackets issued and `mar_calls` (item E) | the two numbers are printed for module, `mixedce` and butterfly at both sizes, and the census is non-vacuous (0 brackets on a homogeneous arm) |
| **S2** | **A. BRACKET**: give the collective the rank's own compute stream.  A new proc address per per-arch library returns the rank's current stream (re-read per call, as the owned path already does), the module launches every rank on it, and the event bracket is kept **only** as the fallback for a library that cannot answer.  Refuse while the foreign backend is capturing | per-collective cost at 5,120 elements equals the homogeneous cost; brackets issued = 0 in the census; homogeneous module-forced arm unchanged (89.64 +- noise); the 9B oracle text unchanged; KLD 0.000000 against the fp32-wire arm; and the balanced pair's decode moves on `radix` |
| **S3** | **B. PLACEMENT**: find why a cross-library layer split plans 77 splits.  Candidates: a per-node backend choice that alternates, the `ROCm_Host` buffer winning a placement argument, or the layer mapping being read per-tensor.  The guid fold stays as it is (it is the r453 correctness fix) | `-sm layer` on two libraries plans <= 4 splits, the per-token cross-library copy count falls to the number of real boundaries, and layer decode on `radix` reaches the one-library rate (measured on the same pair with one library, if the model fits on one card, else against the 2 x gfx1201 anchor) |
| **S4** | **C. BUFT-ID**: the embedding's buffer type.  Almost certainly falls out of S3; if not, find the identity test | the embedding lands in the same buffer type in both shapes, and the load-time RSS difference is gone or explained |
| **S5** | **D + E verification**: `GGML_CUDA_AR_MIXED_CE_VERIFY=1` on the balanced pair, `arbytes` extended to gfx1100 (module against `libggml-hip-gfx1100.so`, byte identity at three sizes), and the new call census | `ranks-identical 0`, `elements over the bound 0/<n>`, byte-identical at all three sizes, `calls` printed and equal to the collective count |
| **S6** | **F. SIZE-ROUTE**: a non-latching per-call size decline, measured as an arm | one number per size on `radix`, and a decision.  Not shipped by default unless it wins somewhere the module does not |
| **S7** | **G + H**: the four doc fixes, and one gate arm that only a real two-architecture box can run (the ladder, plus splits <= 4, plus brackets = 0) | `gate-arch-variants` green with the new arm on `radix`, and refusing on the pre-change build |

**Report to the maintainer before any commit that touches `patches/`,** and before any promotion.  A block amendment
(most likely `0016`, plus whichever block owns the placement for S3/S4) is the maintainer's decision and is not a
gate outcome.

---

## 5. Measurement protocol

* **Text**: homogeneous shapes only, same-seed greedy, no `-lv`, `scripts/extract-generated.py` for the hash.  A
  mixed pair's greedy text is **not** reproducible across process starts (`BUILDING.md`); grade a mixed arm by its
  census, its per-collective cost and its KLD.
* **Numerics**: `scripts/gate-prefill-logits.sh` with `--ppl` pointed at the campaign build.  A mixed point is
  graded against its own control (butterfly, or the fp32 wire), and the shipped class is mean KLD <= 0.005 /
  top-p >= 98 %.  On `radix`, record a balanced-pair base once and keep it with the campaign.
* **Rate**: `llama-bench`, one arm at a time, idle box, `-r 3` on a homogeneous arm and `-r 2` on a mixed one (a
  mixed pair cannot be held tighter).  Always quote the tree and the build shape.
* **Mechanism**: `-lv 4` (llama-cli) or `-v` (llama-bench) for censuses; the transport line, the split count
  (`GGML_SCHED_DEBUG=2`), the bracket count and `mar_calls`.
* **A per-call number is the deliverable, not a rate.**  This fleet's mixed end-to-end rates are bound by the
  slowest card and cannot grade a 20 us change; the probe can, and it transfers.
* **A build is Release or it is not measured.**  `llama-bench` prints `warning: asserts enabled` on a build with
  `NDEBUG` undefined; a number from such a build is a mechanism hint, never a record.

---

## 6. Gates owed when this lands

Per `MANIFESTS.md`, a change to block `0016`'s comm domain or to the loader's placement owes:
`scripts/gate-arch-variants.sh` (arms 1-10 plus the new real-pair arm, positive and negative),
`scripts/gate-prefill-logits.sh` (the mixed points and the homogeneous anchors), `scripts/gate-host-pool.sh` (its
`-sm tensor` arms reach the comm domain), the coherence set on 2- and 3-device homogeneous shapes, and
`scripts/check-shlib-symbols.sh` on both `-DGGML_HIP_RCCL=ON` and `-OFF` (the stream-handle proc address is a new
export, so this is not optional).  If `optional/` artifacts are touched: `scripts/gate-optional-build.sh`.  If a
patch artifact changes: `scripts/validate-set.sh`, `check-rung-file-sets.py`, `check-block-closure.py`,
`check-credit.sh`.  Documentation: `DIAGNOSTIC.md` §46 for any new switch or census, `BUILDING.md` for S7,
`CONTAINERS.md` only if the image changes.

---

## 7. The risks, named now

1. **The stream-handle path may be unsafe under capture or under a stream rotation we cannot see.**  The delivery
   rotates `curr_stream_no` for its own ranks, and a foreign rank's stream is read through a proc address, so it is
   re-read per call exactly like the owned path.  A rank that is capturing is the real hazard and must decline.
2. **The placement defect may not be ours.**  If 77 splits is base's scheduler reacting to two buffers of the same
   name, the fix may belong in `ggml-backend`'s split planning rather than in the delivery, and it would then be an
   upstream-PR candidate (`upstream/`) as well as a block amendment.  Establish which before writing a fix.
3. **A two-card box cannot show a decode win bigger than its own noise** on this fleet's iGPU pair; `radix` is the
   box that can, and if the card move does not happen the campaign's A step can only report a per-collective cost,
   not a rate.
4. **The reporter's numbers are from an asserts-enabled build.**  If a Release re-run moves the ordering (the
   staged arms carry more host code per call, so asserts penalise them more), the size-route item F could lose its
   premise.  Re-ask before building F.

---

## 8. Do not repeat

* **Do not re-open "fused versus staged".**  The module carries the fused pipeline, one call per collective, the
  same TU the fat library runs; the gap is *ordering across the library boundary*, not staging.  Adding a host
  staging step to "simplify" ordering is the r454 defect (two host synchronises per rank cost 25 % of decode).
* **Do not remove the event bracket as a "cleanup"** before the stream-handle path exists and is measured; the
  bracket is what makes a foreign rank correct today.
* **Do not weaken the guid fold** to make cross-library copies fast again.  It exists because a device index is a
  position in its own library's table (r453).  Fix the placement (S3), not the identity.
* **Do not chase 640 collectives per token in this campaign.**  One library pays the same count and reads 47.67 t/s;
  the count is the graph's structure, not the boundary's.
* **Do not grade a mixed pair by its text.**  Not reproducible across starts.
* **Do not run a timing arm on a busy box**, and never two at once.
* **Do not quote a number from an asserts-enabled build as a record.**
* **Do not name the module inside the `libggml-hip-*` namespace** (r401: the loader opens it on every start).
* **Do not report issue #453 as fixed on a rate this fleet measured.**  The balanced-pair number comes from `radix`
  after S2, or from the reporter.

---

## 9. The state at handover (2026-12-09, session 1 of the campaign)

### 9.0 The fleet, named (this cost session 1 a wrong assumption -- do not repeat it)

| host | normally | role |
|---|---|---|
| `soar` | **3 x R9700** (gfx1201) | the main development box, and the ONLY host that can run a homogeneous multi-card anchor: 2- and 3-device text, `gate-host-pool`, the prefill-logit canonical points, the delivery builds and the container work |
| `radix` (this host) | **1 x R9700** | normally a single-card box.  For this campaign the 7900 XTX was moved here from `fingon`, so it is **temporarily the only two-architecture box** (`gfx1201` on PCIe5 x8 + `gfx1100` on PCIe4 x8), and it stays that way until the campaign and its follow-ups are complete |
| `fingon` | **1 x 7900 XTX** (gfx1100) | a single-card box.  **Never** a homogeneous pair, and never a 2 x R9700 configuration |
| `halo` | **gfx1151 / RDNA3.5** | the only RDNA3_5 device; the box for any gate that needs one (e.g. the MMB HC16 arm) |

**Consequences, and one of them is a correction.**  A homogeneous pair or triple cannot be run on `radix` or `fingon`
at all: it needs `soar`.  An iGPU-borne mixed split (r454's and `TODO` #455's shape) is a `radix` shape only while a
second discrete card is here.  And when the 7900 XTX returns to `fingon`, `radix` is a **one-card gfx1201** box again
-- so any mixed-shape measurement not taken now is a `soar` 3-card exercise or an inference, never a repeat of this
pair.

**Hardware this was measured on.**  The box is now `radix` with the RX 7900 XTX moved in beside the R9700: GPU0 =
R9700 (gfx1201, PCIe5 x8), GPU1 = 7900 XTX (gfx1100, PCIe4 x8), GPU2 = the 9825X3D iGPU (gfx1036, not served).  The
7900 XTX **goes back to its own box**, so every measurement that needs a real two-architecture pair has to be taken
now; a homogeneous gate plan stays as it is.

**Prerequisite 1 was a real gap and is now closed on this host.**  Every ROCm tree here was gfx120X-only, so a
gfx1100 launch died in rocBLAS (`Cannot read …/TensileLibrary.dat: Illegal seek for GPU arch : gfx1100`).  The
`/opt/rocm-10.2.0-gfx1100` tree (same ROCm 10.2.0 release, gfx110X arch set) was merged into the canonical
`/opt/rocm-10.2.0-gfx120X` **additively** — `lib/rocblas/library/*gfx11*`, `lib/hipblaslt/library/gfx11*`,
`share/miopen/db/*gfx11*`, `share/rocjitsu/configs/*gfx11*` — with the file list in
`~/rocm-10.2.0-arch-merge-manifest.txt` (613 entries, nothing overwritten).  One tree now covers both cards, which is
what the whole campaign needs.

### 9.1 Three defects found and fixed (campaign register items A, B and C)

All three are in `step2-shapeB-fixes.diff` (applies strictly to the r463 release tree `a5518b84`), and each was
measured:

| # | defect | block | effect |
|---|---|---|---|
| 1 | `ggml_backend_cuda_buffer_type()` names a device buffer type after the library's **table position**, so both per-arch libraries call theirs `ROCm0`; upstream's memory layer keys four `std::map<buft, ctx>` by buft **name** (`llama-kv-cache.cpp`, `llama-memory-recurrent.cpp`, `llama-memory-hybrid-idx.cpp`, `llama-kv-cache-dsv4.cpp`), so the second library's layers got the **first** device's KV/recurrent buffers | `0001` | `-sm layer`: 2004 splits → 48, compute buffer 5.65 GiB → 376 MiB, **pp2048 658.66 → 1298.88, tg256 14.85 → 27.93**.  The same class as issue #413, which fixed the *device* name and left the buffer type |
| 2 | a foreign rank's collective was bracketed by four driver calls per rank per collective; new proc address `ggml_backend_comm_rank_stream` returns the rank's own current compute stream (re-read per call, refused while that backend is capturing) | `0016` | **0 brackets issued** (`0 ordered by the event pair` at teardown); dense 27B `tg256 48.59 → 49.39` against a fat 2-arch library's **49.38** |
| 3 | `ggml_backend_cuda_buffer_cpy_tensor()` declined a buffer owned by the other per-arch library (`ggml_backend_buffer_is_cuda()` is a per-library function-pointer identity), so every cross-library scheduler copy took base's **synchronous host bounce** — measured **480 per prefill pass** | `0001`/`0016` (undecided) | Qwen4-35B-A3B tensor prefill **3472 → 5000**, no-comm-domain arm **1995 → 3578**, layer prefill **4697 → 5194**, dense unchanged |

Defect 3 is **not** re-opening r453: nothing indexes a foreign device table and no guid is folded into another
library's.  The peer's HIP ordinal is resolved from the buffer's **public device props** (PCI bus id →
`ggml_cuda_ordinal_of_bus_id`), which is the same "ask, never assume" route the comm layer already uses for a foreign
rank.  Anything that does not resolve still takes base's host bounce.

### 9.2 The numbers of record (27B Q5_K_M and Qwen4-35B-A3B Q8_0, both cards, `-sm tensor -ts 1/1`)

| arm | pp2048 | tg128/256 |
|---|---|---|
| **dense 27B, fat 2-arch library** (`build-rocm`, the target) | 2013.17 | 49.38 |
| dense 27B, two libraries, after all three fixes | 1945.13 | **49.33** |
| dense 27B, same algorithm inside one library (`internal`+`P2P_LARGE`) | 1954.51 | — |
| **MoE 35B-A3B, one fat-DL library** (control) | 7018.64 | 121.59 |
| MoE 35B-A3B, two libraries, before defect 3 | 3472.05 | 121.47 |
| MoE 35B-A3B, two libraries, after defect 3 | **5000.06** | **121.73** |
| MoE, one library, its own `internal` pipeline | 4817.19 | — |
| MoE, two libraries, `-sm layer` (no collective) | 5193.54 (one lib: 5273.10) | 80.43 (one lib: 96.56) |

**Decode is at parity with the fat library on both models.**  Prefill on dense is −2.9 %, and the residual is the
`ce`-vs-pipeline algorithm choice, not the boundary.

### 9.3 What is left, in priority order

1. **The `ce` single-exchange port — THE HANDOVER TASK.**  On MoE, prefill is comm-dominated and the delivery's `ce`
   arm is far ahead of the pipeline the module carries: one library reads **7018** on `ce` against **4817** on its own
   pipeline (−31 %), while the module reads **5000** — i.e. the module already beats the same pipeline in one library,
   and essentially the whole remaining MoE gap is the algorithm.  Port `ggml_cuda_ce_add_bf16_to_f32` and the 2-rank
   single-exchange stage/push/add from `ggml-cuda.cu` into `allreduce-hip.cu` behind a **raw-pointer entry** (the
   `ggml_cuda_ar_allreduce_raw` pattern), so the module and the delivery call one implementation.  On dense the same
   gap is only **2 %** (and shrinks on a weaker link — the reporter's own pre-fix numbers were 2.75 % on a box 28 %
   slower); on a fully-resident 35B MoE it is ~30 %.  Grade with the MoE shapes, not the dense one.
2. **`-sm layer` decode on MoE is −16.7 %** (80.43 against 96.56) and defect 3 did **not** move it (80.51 → 80.43).
   Layer mode has no collective at all, so this is a per-token cross-library path, not the comm.  Not yet localised;
   start with the same host-bounce counter (`step2-campaign-diagnostics.diff`) on a `-sm layer` decode arm.
3. **The module must DECLINE a rank whose architecture it does not carry, not abort** — see §9.6.
4. The register's remaining rows: **F** (size-route: on this box the module *beats* the butterfly at decode, so F's
   premise does not hold here — re-state or retire it), **G** (the doc fixes, now load-bearing, §9.6), **H** (arm 9 of
   `gate-arch-variants` needs `-dev`/`-ts` and a SKIP on a one-card-per-arch box; arms 1/3/4 assume a local library
   with ≥ 2 devices).

### 9.4 The measurement protocol corrections this session paid for

* **A fat-DL control is mandatory.**  `~/llama.cpp/build-rocm` is `GGML_NATIVE=1`; the shipped shape B is
  `GGML_CPU_ALL_VARIANTS=ON` and loads `libggml-cpu-zen4.so`.  That difference alone is **1.64× on dense host work and
  2.7× on a PLE model** — it produced a phantom "MoE boundary gap" that took an afternoon to disprove.  Build
  `build-fat-dl` (`GGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_NATIVE=OFF`, `AMDGPU_TARGETS="gfx1201;gfx1100"`)
  and compare **its** single library against the two-library view.  Its plain `libggml-hip.so` serves both cards and
  needs no variant installation.
* **`llama-bench`**: `-dev a/b` and `-ts 1/1` are ONE run over both devices; a comma is one run PER device.  `-fit`
  is not an option (`-fitt`/`-fitc` are); a rejected argument prints usage and the run silently produces nothing.
* **`llama-cli`**: `-p` is the prompt STRING (so `-p 2048` is the text "2048" — it is not a length); use `-f FILE`.
  `-dev` there is a comma list, not a pair.
* **Report a per-collective number, not a rate, on a mixed pair** (§5), but note that on MoE shapes the collective is
  comm-dominated, so the *rate* is the better instrument there.
* **A census line is worth more than a rate.**  The module's teardown census (collectives, rank-launches on the rank's
  own stream, brackets, largest `ne`) is what proved defects 2 and 3.

### 9.5 Where everything is

| the thing | where |
|---|---|
| the campaign tree | `~/llama-split` (a `--local` clone of `~/llama.cpp` at the r463 tip `1de847b36`, tree `a5518b84`), branch **`campaign/mixed-split-boundary`** |
| its two commits | `6aec61e76` the three fixes · `9bd1dc6b9` campaign diagnostics (**must not ship**) |
| the diffs | `step2-shapeB-fixes.diff` (fixes, applies to `a5518b84`) and `step2-campaign-diagnostics.diff` — both verified with `git apply --check` against a pristine archive |
| builds | `build-dl` (gfx1201 DL + executables), `build-gfx1100` (the foreign variant library), `build-multi-ar` (the module, both arches), **`build-fat-dl`** (the one-library control) |
| the build tool | `build-shapeB.sh --build` (builds **and installs** all three; `--check` prints state; `--install` alone re-installs) |
| the shape-A reference | `~/llama.cpp/build-rocm` — untouched and still valid |
| the host change | `~/rocm-10.2.0-arch-merge-manifest.txt` |

### 9.6 The slavap failure, and what it means for the delivery

slavap's report (`GGML_CUDA_AR_MODULE=0` works, the module aborts) is **not** the transport and not the 3-rank shape —
`mixedce` serves his three ranks across gfx1030 + 2 × gfx1100.  His log names it:

```
libggml-multi-ar error: invalid kernel file
  current device: 0, in function ggml_cuda_ar_allreduce_raw …
```

That is the module launching a kernel on a device it has **no code object for**.  kapitalmouse and this box build the
module for the architecture list they need; `BUILDING.md`'s shape-B recipe builds it with a **hardcoded**
`-DAMDGPU_TARGETS="gfx1201;gfx1030"` that ignores `$ARCHES` — the documentation defect kapitalmouse reported and
register item G.  Two things follow and both are delivery work:

1. **Docs (item G):** `BUILDING.md` must drive the secondary-arch loop and the module's arch list from `$ARCHES`, and
   must say that the module's list is the **union of every architecture any rank will run on**, not the local one.
2. **Robustness (new, and a defect in its own right):** a module that lacks a rank's architecture must **decline at
   init** — `ggml_multi_ar_init` returns null, the census says which architecture is missing, and the domain falls back
   to `mixedce` — instead of aborting the process from inside `allreduce-hip.cu`.  A per-arch library can already
   refuse a device it does not serve; the module must have the same property.  Cheapest correct form: the module
   exports the architecture list it carries (`ggml_multi_ar_arches`, new ABI word) and the comm layer compares it with
   each rank's `gcnArchName` before serving anything.  A trial launch per rank at init is the alternative.

### 9.7 Do not repeat (added this session)

* Do not compare a `GGML_NATIVE=1` build against a DL build on a host-heavy model (§9.4).
* Do not read a `-sm tensor`/`-sm layer` difference as "the comm" before the butterfly shows it: on MoE the *placement
  and copy* paths dominated the transport by 3× until defect 3 was fixed.
* Do not assume `llama-cli -p N` is a prompt length, or that a `llama-bench` comma is a pair.
* Do not ship `step2-campaign-diagnostics.diff`.
* Do not re-derive defects 1-3, and do not "fix" defect 3 by folding a foreign guid into this library's table.

### 9.8 Handover prompt (session 2)

The text below is self-contained: paste it into a fresh session.  It assumes `wip/mixed-split-boundary/README.md`
(this file, §9) is readable, and `~/llama-split` is on disk as described in §9.5.

```
Continue the mixed-split-boundary campaign (issue #453) in ~/llama-cpp-rdna-boosts, branch mixed-split-boundary.
Read wip/mixed-split-boundary/README.md section 9 and everything under "0. Read this first" first -- and
wip/mixed-split-boundary/README.md sec 9.3/9.4/9.7 in particular; they carry the state, the numbers, the
measurement protocol corrections and the traps that cost session 1 a day.

The box is `radix`: GPU0 = R9700 (gfx1201, PCIe5 x8), GPU1 = 7900 XTX (gfx1100, PCIe4 x8), GPU2 = iGPU gfx1036
(not served).  The fleet (README sec 9.0): `soar` = 3 x R9700 and the ONLY host that can run a homogeneous multi-card
anchor (2-/3-device text, gate-host-pool, the prefill-logit canonical points, the delivery builds, container work);
`radix` = normally ONE R9700; `fingon` = normally ONE 7900 XTX (never a pair, never 2 x R9700); `halo` = gfx1151.
So do not plan a homogeneous anchor here -- plan it on `soar`.

/opt/rocm-10.2.0-gfx120X now carries BOTH arch sets (session 1 merged the gfx110X arch data in additively;
manifest at ~/rocm-10.2.0-arch-merge-manifest.txt).  The 7900 XTX stays in `radix` until this campaign and its
follow-ups are complete, so the pair is available for grading the port; it returns to `fingon` afterwards, and then
`radix` is a one-card gfx1201 box again.

README sec 9.9 first if you are about to run a gate: `gate-arch-variants.sh` was re-run on the fully-fixed tree and
its campaign arms (8 mixed-split, 10 transport ladder) PASS.  Arms 1, 3 and 4 fail because they assume a box whose
LOCAL library serves >= 2 devices with a foreign architecture invisible -- neither holds on a one-card-per-arch box;
arm 9 omits `-dev`/`-ts` (arm 8 passes them) and cannot be constructed here at all.  None of the four is this
campaign's code failing, and all four are the S7 gate work.

The deliverable of session 1, all measured on the pair and all in
wip/mixed-split-boundary/step2-shapeB-fixes.diff:
  1. the device buffer type named after the DEVICE not the table position (fixed the -sm layer 2x loss:
     658.66/14.85 -> 1298.88/27.93 on a 27B; 2004 splits -> 48);
  2. ggml_backend_comm_rank_stream -- a collective served from another per-arch library launches on the
     rank's OWN compute stream, so the 4-driver-call event bracket is gone (dense 27B tg256 48.59 -> 49.39
     against a fat library's 49.38);
  3. the cross-library scheduler copy no longer takes base's synchronous host bounce (480 per prefill pass
     before): a foreign buffer's peer is resolved by PCI bus id through the PUBLIC device props, r453 intact.
     Qwen4-35B-A3B tensor prefill 3472 -> 5000 (one fat-DL library: 7018), butterfly 1995 -> 3578,
     layer prefill 4697 -> 5194.  Dense unchanged.

YOUR TASK, and it is TODO #461: port the `ce` arm's 2-rank SINGLE-EXCHANGE form into the shared collective core so
the module can use it.  Why it matters: on dense the gap is 2 %, but on a fully-resident MoE it is ~30 % -- `ce`
reads 7049.93 at pp2048 where the pipeline the module carries reads 4817.19 in the SAME library, while the module
already reads 5000.06 across the boundary.  MoE prefill is comm-dominated; that is where a mixed split is used.

The work: move ggml_cuda_ce_add_bf16_to_f32 and the 2-rank single-exchange stage/push/add out of ggml-cuda.cu into
ggml/src/ggml-cuda/allreduce-hip.cu behind a RAW-POINTER entry (the ggml_cuda_ar_allreduce_raw pattern -- it takes
device pointers, an element count, a type and the per-rank COMPUTE flags, and reads no backend state), then have the
module select it for 2 ranks.  One implementation, two callers, so they cannot drift.  Grade with
`-sm tensor` on Qwen4-35B-A3B Q8_0 fully resident (-ncmoe 0 -lzm off) and on the dense 27B, against
~/llama-split/build-fat-dl (the ONE-library control) -- and note AGENTS.md rule 13: a re-expression of delivery code
needs a measured A/B of that code on the shapes it serves, not an end-to-end rate alone.

Environment, in order:
  * the campaign tree is ~/llama-split, branch campaign/mixed-split-boundary, at 6aec61e76 (fixes) +
    9bd1dc6b9 (campaign diagnostics -- MUST NOT SHIP).  Both diffs are in the delivery repo's wip dir and both
    `git apply --check` clean against a pristine a5518b84.  ~/llama.cpp/build-rocm is the untouched shape-A
    reference (a fat 2-arch library) -- do not rebuild it.
  * build with wip/mixed-split-boundary/build-shapeB.sh --build (it builds AND installs build-dl, build-gfx1100
    and build-multi-ar; --check prints state).  build-fat-dl is the one-library control and needs no variants.
  * ccache is 120 GB; it was FULL at 30 GB in session 1, which is why builds looked like cache misses.

Non-negotiable from session 1:
  * A GGML_NATIVE=1 build is NOT a control for a DL build: 1.64x on dense host work, 2.7x on a PLE model.  Always
    compare against build-fat-dl.
  * llama-bench: `-dev a/b` + `-ts 1/1` is ONE run over both devices; a comma is one run PER device.  `-fit` is not
    an option there (a rejected argument prints usage and yields nothing).
  * llama-cli: `-p` is the prompt STRING, not a length; use `-f FILE`.  `-dev` there is a comma list.
  * Report a per-collective number rather than a rate on a mixed pair, EXCEPT on MoE shapes where the collective is
    comm-dominated and the rate is the better instrument.
  * A module arm proves itself with its censuses, not a rate: the comm domain line, the per-call census
    ("N of M foreign rank(s) launched on the RANK's own stream") and the teardown line (collectives served,
    rank-launches on the rank's own stream, brackets ordered by the event pair, largest ne).
  * Delete step2-campaign-diagnostics.diff before any block cut.  Report findings to the maintainer BEFORE any
    commit that touches patches/, and ask before a block cut: the maintainer has already said the buft-name fix
    belongs to block 0001 and S2 to block 0016, but the cross-library copy fix's block is UNDECIDED.

If the ce port lands with time to spare, TODO #462 (-sm layer decode on MoE is -16.7 % and the copy fix did not
move it; a layer split has no collective, so it is a per-token cross-library path) and TODO #463 (the module must
DECLINE a rank whose architecture it does not carry instead of aborting -- that is slavap's "flat fail", and its
trigger is BUILDING.md's hardcoded module arch list, register item G) are next.  Both are recorded with their
measurements already taken.
```

### 9.9 `gate-arch-variants.sh` on the fully-fixed tree (re-run, session 1 close)

Run on `build-dl` + `build-gfx1100` with **all three fixes in place** (`--devices 2 --gpu 0,1`), because the first run
predated defect 3.  **No regression**: the campaign's own arms pass.

| arm | verdict on this box | why |
|---|---|---|
| 8 mixed-split | **PASS** | `-sm tensor` over gfx1201+gfx1100 served by `transport=multi-ar`, 0 `mixedce` censuses, 0 declines, no abort; the butterfly control decodes too |
| 10 transport ladder | **PASS** | present → `multi-ar` · renamed away → `mixedce` (7 censuses) · path override → `mixedce` · `MIXED_CE=0` → no comm domain at all |
| 6 names / 7 offset-table | **PASS** | unique, selectable device names; `ROCM1` served at table position 0 |
| 2 mixed libraries | **PASS** | 2 devices, `787406751c1b` |
| 2c census | SKIP | the `arch probe: visible` line prints only the first architecture (register item G) |
| 5 union | SKIP | needs two architectures on one GPU |
| **1 / 3 / 4** | **FAIL — the gate's assumptions, not the code** | all three are written for a box whose LOCAL library serves ≥ 2 devices and whose foreign architecture is not visible.  On a one-card-per-arch box the local library serves 1 device and the foreign arch IS visible, so "expected 2", "exposes 0", "expected 2" cannot hold.  They need a per-arch-count guard, not a code fix |
| **9 mixedce** | **FAIL — a real gate defect** | it omits `-ts 1/1 -dev …` (arm 8 passes them), so on a two-library box `-sm tensor` picks devices itself and no comm domain is created.  It ALSO cannot be constructed here at all: its premise is "two devices of ONE architecture", which a one-card-per-arch box does not have.  Fix: pass `-dev` like arm 8, and SKIP when the box has no such pair — never PASS unproven |

So the arm set needs the S7 work (register item H) before it can be a release gate on a mixed box: arms 1/3/4 want a
shape guard and arm 9 wants `-dev` plus a SKIP.  None of that is this campaign's code failing.
