# `mixed-split-boundary/` — everything that happens where two per-arch backend libraries meet

**Status: PROMOTED at r467 (2026-12-10), register EMPTY, record CLOSED.**  This material is an archived record, not
a campaign: nothing here is applied, and nothing here is owed.  The seven shipping changes were cut into blocks
`0001` (the buft name, the arch-probe line, the loader's device order) and `0016` (the rank-stream bracket, the
cross-library copy fix, the shared `ce` single-exchange form, the module's arch decline, the ABI-2
sequence-parallel serve); the mapping argument and the measurements are `patches/README.md` -> *261210.001
amendment*, and the release is `v18-8e821c729-r467` (tree `0cba82e51`, `WORKLOG.md` 261210.001).  The two gates moved
into the delivery with the promotion: `scripts/gate-module-decline.sh` (gate 62) and `scripts/gate-module-bytes.sh`
(gate 63), both of which SKIP loudly and never pass on a box without a mixed pair.  `parity-467.sh` is this
campaign's retest harness (it writes the r467 parity table, `patches/README.md` -> *261210.001 amendment*).
`build-shapeB.sh` remains the shape-B build/install tool this record documents.

**Read the campaign's own `TODO` numbers as CAMPAIGN handles.**  `#461`-`#466` were allocated in this campaign's
working copy of `TODO.md`, and `#464` was re-issued in the delivery as the `gate-fusion-alias-copy.sh` KLD item at
r465.  The promotion's closure record is `WORKLOG.md` 261210.001, and no campaign handle is a delivery `TODO` row.

**What the campaign concluded, in one paragraph.**  The report that opened it had two causes: a module with no code
object for a rank's architecture (§9.11/§9.12 -- the r463 image shipped a gfx1030-only module, and the loader now
declines instead of aborting), and the transport itself (§9.10/§9.14 -- the `ce` single-exchange form and the
sequence-parallel slice forms moved into the shared collective core, so a mixed domain serves them instead of
falling back).  `-sm layer` decode turned out to be the 7900 XTX's DPM level (§9.14), and the parity table of record
is §9.15 plus the r467 re-take in `patches/README.md`.  Opened 2026-12-09, the day r463 shipped
(`v18-8e821c729-r463`, tree `a5518b84`), on the maintainer's instruction that this be one campaign covering **all**
the outstanding work on a split that spans per-arch libraries, and that it be measured on a real RDNA3/RDNA4 pair
rather than inferred.

**The one-line goal.**  A `-sm tensor` (or `-sm layer`) split across two per-arch libraries should behave like a
split inside one library: the same decode rate, no per-collective ordering tax, one boundary crossing per graph,
and a transport that names itself.  Prefill reached that goal in session 2 (§9.10); decode still loses about half of
its rate to the boundary (§9.3 items 2-3).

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
| `scripts/gate-arch-variants.sh` | arms 1-10, the transport ladder, and arm 9's `GGML_CUDA_AR_MODULE=0` — **read §9.9 before running it**: four of its arms cannot pass on a one-card-per-arch box |
| `benchmarks/prefill-logit-methodology.md` | the KLD protocol, which is the only oracle a mixed pair has for numerics |
| **this file §9.0-§9.16** | the state: §9.0 the fleet, §9.1 the three defects, §9.2 the numbers, §9.3 what is left, §9.4 the protocol corrections, §9.5 where everything is, §9.6 slavap's report, §9.7 traps, §9.9 the gate arms, **§9.10 the `ce` port, §9.11 the module's arch decline, §9.12 the image defect, §9.13 the session-3 handover, §9.14 the DPM finding + the module serving seqpar, §9.15 the parity table, §9.16 the block mapping + the closed register + the r466 note** |
| `scripts/gate-module-decline.sh` (moved into the delivery at r467) | the module's arch-decline gate (3 arms, both sides constructed on the pair; run it after touching the module or `allreduce-hip.cu`) |
| `scripts/gate-module-bytes.sh` (moved into the delivery at r467) | the module's ARITHMETIC, element by element, on the pair (`probe/module-bytes.cpp`): ranks byte-identical and every element equal to a documented rounding -- the only oracle this fleet can build for the gfx1100 fatbin (§9.16.2 item D) |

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

**EMPTY.**  The eight items this campaign opened (A bracket, B placement, C buft-id, D gfx1100 launch, E module
vacuity, F size-route, G docs, H gate) are closed, and the closing record — what each one measured, and the two that
are closed only as far as this fleet allows — is **§9.16.2**; the per-item findings are §9.1-§9.15.  Item F was
deleted rather than deferred: the hedge it described buys nothing once decode is at parity (§9.15).  Nothing in
`patches/` has been touched, and every block decision is still the maintainer's (§9.16.1 maps them).

**The reporter's outstanding asks** are his to take — they are on his hardware, from his numbers, and nothing here can
stand in for them: a Release rebuild with the cache lines, the single-card control on his 24 GB card (`-dev ROCm1`),
and the verify-hook run (the `GGML_CUDA_AR_MIXED_CE_VERIFY=1` arm, which is the only correctness oracle his pair can
give us at that scale — our own is `gate-module-bytes.sh`, §9.16.2).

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
| its commits | `6aec61e76` the three fixes · `9bd1dc6b9` campaign diagnostics (**must not ship**) · `95a0468d3` the `ce` port · `676cb745c` the module's arch decline (both session 2) |
| the diffs | `step2-shapeB-fixes.diff` (fixes, applies to `a5518b84`), `step2-campaign-diagnostics.diff` (**must not ship**), `step3-ce-port.diff` and `step4-module-decline.diff` (session 2; both verified with `git apply --check`, `step3` against `6aec61e76` and `step4` against `95a0468d3`) |
| the campaign gates | `gate-module-decline.sh` (the module's arch decline, `TODO` #463: three arms, both sides constructed on the pair, and the pre-fix build fails it) |
| builds | `build-dl` (gfx1201 DL + executables; **`build-dl/bin` is where the installed variants and the module live**), `build-gfx1100` (the foreign variant library), `build-multi-ar` (the module, both arches), **`build-fat-dl`** (the one-library control), `build-multi-ar-gfx1201` (the gate's deliberately DEGRADED one-arch module) |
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

### 9.8 Handover prompt (session 2) — HISTORICAL, superseded by §9.13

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

### 9.10 The `ce` port, and what it did and did not close (2026-12-09, session 2)

`TODO` #461, done in the campaign tree as commit `95a0468d3` on top of `9bd1dc6b9`, diff in
`step3-ce-port.diff` (applies clean to `6aec61e76`, i.e. the three fixes **without** the diagnostics commit).
The box, models, flags and control are session 1's: `radix`, gfx1201 + gfx1100, `-sm tensor -ts 1/1`, ub 2048,
Qwen4-35B-A3B Q8_0 fully resident (`-ncmoe 0 -lzm off`) and the dense 27B Q5_K_M, against `~/llama-split/build-fat-dl`
as the ONE-library control.  Everything below is a Release build at the r463 tree + the campaign fixes.

**What moved.**  `ggml_cuda_ce_add_bf16_to_f32` and the 2-rank single-exchange stage/push/add left
`ggml-cuda.cu` for `ggml/src/ggml-cuda/allreduce-hip.cu` behind `ggml_cuda_ar_ce_single_raw` -- the
`ggml_cuda_ar_allreduce_raw` pattern: rank devices, rank launch streams, one device pointer per rank, an element
count, a type, the per-rank COMPUTE flags, and (the one addition) a caller-owned scratch struct, because the two
callers account for that memory differently and neither may inherit the other's policy.  The SCRATCH is the only
argument that is not a pointer, a count or a type: the delivery keeps its copy-engine scratch and its
`GGML_CUDA_AR_CE_SCRATCH_MIB` budget, `multi-ar.cu` grows its own and retires superseded regions to teardown (a
peer's DMA may still be in flight into one).  `ggml_cuda_ar_ce_single_applies()` carries the selection rule and the
env switch, so `GGML_CUDA_AR_CE_SINGLE=0` means the same thing to both callers: *this form does not apply, serve the
call your own way* -- the delivery falls through to the two-phase reduce-scatter + all-gather, the module to its
peer-pulled copy-engine path.  `ggml_cuda_ce_add_bf16_to_f32_launch()` is exported because two more delivery sites
keep the same rounding (`seqpar`'s reduce-scatter, `mixedce`'s owned-rank arm) and a cross-TU kernel launch is the
one thing this tree has no precedent for.

**The numbers.**

| arm (Release, `-r 2`/`-r 3`, idle box) | pipeline (`CE_SINGLE=0`) / before | single exchange / after | one fat-DL library |
|---|---|---|---|
| MoE 35B-A3B pp2048, `LLAMA_SEQPAR=0` | 5913.81 | **5998.62** | 6003.92 |
| MoE 35B-A3B pp8192, `LLAMA_SEQPAR=0` | 4709.59 | **5137.36** (+9.1 %) | 5164.39 |
| MoE 35B-A3B pp2048, seqpar on (default) | 4996.10 | **5064.42** | 7041.56 |
| dense 27B pp2048 | 1934.82 | **2002.38** | 2011.82 |
| dense 27B tg256 | 49.04 | 49.05 | 49.09 |

**The delivery's own `ce` arm was re-expressed by that move, so it was A/B-ed (AGENTS rule 13).**  Same greedy text
byte for byte on the same prompt (`663 chars sha=b2db6562ec8e`, `prompts/reasoning.txt`, `-n 32 --temp 0 --seed 42`,
27B `-sm tensor` 2 devices, `GGML_CUDA_ALLREDUCE=ce`), and the same rates: dense pp2048 2009.49 → 2011.82, tg256
49.13 → 49.09, MoE pp2048 7038.51 → 7041.56.  It is literally the same sequence of calls on the same streams with
the same kernel, which is why the text is identical.

**What it closed, and the correction to §9.3 item 1.**  The ALL-REDUCE is closed: with sequence parallelism off the
mixed domain now reads **-0.1 %** of one library at pp2048 (5998.62/6003.92) and **-0.5 %** at pp8192
(5137.36/5164.39), and the dense 27B went from -3.7 % to **-0.5 %**.  But the port moved the MoE default arm by only
**+1.4 %**, not the ~30 % §9.3 expected, and the reason is that the 30 % was never the module's algorithm: the
module's large-tensor path is the **peer-pulled copy-engine** path (`GGML_CUDA_AR_INIT_P2P_LARGE`), and the 4817.19
that §9.3 compared `ce` against is the **delivery's `internal` pipeline**, which is the module's *small-tensor* arm
and never serves these sizes in a mixed domain.  So §9.3 item 1's premise -- "essentially the whole remaining MoE
gap is the algorithm" -- is wrong; the algorithm was worth 1.4 %, and the port is still correct (one implementation,
two callers, and the whole remaining gap to one library on the collective is gone).  On the dense 27B, where the
collective is a smaller fraction of the step, the same change reads +3.5 %, which is the shape of a bandwidth effect.

**The gap that is actually there is sequence parallelism, and it is new work (item 1 below).** With seqpar on, one
library reads 7041.56 and the mixed domain 5064.42 (-28 %); with it off they read 6003.92 and 5998.62 (parity).  In
one library seqpar *gains* 17 % (6003.92 → 7041.56); in a mixed domain it *costs* 16 % (5998.62 → 5064.42).  The
mechanism, from the censuses of the same run (`-v`):

* `reduce-scatter 0 by the comm backend (copy engine), 78 as all-reduce + slice` and
  `token all_gather 0 by the comm backend (copy engine), 80 as generic copies` -- both decline with
  *no copy-engine scratch (multi-process or not set up)*, because the seqpar forms launch THIS library's kernels on
  every rank and a foreign rank's device is not in its table.  In one library they are one copy-engine call each.
* `161 subgraphs` for the seqpar graph: each generic `all_gather` is a scheduler split with a cross-library copy,
  where one library has one comm-backend node.
* **0 host-bounce copies in either arm** (the campaign diagnostic counts them): defect 3 did its job, so the 16 % is
  *subgraph dispatch plus doubled link bytes*, not the synchronous bounce.
* The collective count is 160 with seqpar on AND off, so this is not "more collectives"; it is the form of two of
  the three collectives in the graph.

**Next, in priority order (item 1 above `TODO` #462/#463 now).**

1. **The mixed domain must be able to serve the seqpar SLICE collectives, or must not engage seqpar.**  Two forms,
   and the maintainer's call which comes first:
   * *decline*: the model's engage predicate (`qwen4exp_seqpar_enabled`, `src/models/qwen4exp.cpp`) asks the comm
     domain whether it can serve reduce-scatter/all-gather -- a proc address beside `ggml_backend_comm_rank_stream`,
     which is the delivery's own idiom.  Recovers ~18 % immediately (5064 → ~5998) and is a small change, but it
     leaves the win on the table;
   * *serve*: extend the module's ABI with the two slice forms, sharing the copy-engine staging with
     `allreduce-hip.cu` exactly as this port did for the all-reduce (ABI version word moves to 2; the module and the
     hosted library ship together, so the refusal of a mismatched ABI stays correct).  That is the +17 % path.
   Whichever is taken, the gate is the same three-arm census: seqpar's `sp_exec` must read `by the comm backend`,
   the two rates must land near one library's, and `LLAMA_SEQPAR=0` must stay the control.
2. `TODO` #462 (`-sm layer` decode, -16.7 %, a per-token cross-library path) -- unchanged and still measured.
   `TODO` #463 (the module must DECLINE a rank whose architecture it does not carry) was taken in this same session:
   **RETIRED**, see §9.11.
3. **Promotion still owes the docs**: `DIAGNOSTIC.md` §46 says the module "holds the all-reduce pipeline and nothing
   else" (it now also holds the 2-rank single-exchange form) and §6's `GGML_CUDA_AR_CE_SINGLE` row needs the module
   named as its third caller.  `BUILDING.md`'s module arch list is unchanged (item G, `TODO` #463).
4. `scripts/gate-arch-variants.sh` arms 1/3/4/9 (§9.9) are untouched by this session.

### 9.11 The module now declines a rank it has no code object for (2026-12-09, session 2, `TODO` #463 RETIRED)

slavap's "flat fail" (issue #453 comment 7570267279) was `libggml-multi-ar error: invalid kernel file` followed by
`ggml_abort()`, on a set that includes an architecture the module was not built for, while `GGML_CUDA_AR_MODULE=0`
worked.  **§9.12 corrects this section's framing**: he was running the published r463 image, whose module carries one
architecture (`gfx1030`) because of a container-build defect.  The decline below is still what turns the class into a
fallback on a build that has it, and §9.12 is the report's actual root cause.  A transport with a working fallback sitting behind it must not take the process down, and `BUILDING.md`'s
hardcoded arch list is exactly what produces such a module on a mixed box.  Done in the campaign tree as commit
`676cb745c`, diff `step4-module-decline.diff`; the gate is `gate-module-decline.sh` beside this file.

**The mechanism.**  The module exports `ggml_multi_ar_arches()` -- its own build's `GGML_CUDA_DEVICE_ARCHES` list,
which `ggml/src/ggml-hip/CMakeLists.txt` already sets for the target from `AMDGPU_TARGETS`.  It is an **optional**
symbol: a module that does not answer, or answers with an empty list, keeps the pre-#463 behaviour, because a decline
on MISSING information would take the transport away from a pair that works.  The comm layer asks it in the shared
open path (`ggml_backend_cuda_comm_multi_ar_open`, so the `GGML_CUDA_AR_MODULE=force` arm gets the same check),
compares it with **each rank's `gcnArchName` from the public device props** -- the route r453 already uses for a
foreign rank -- and uses the delivery's own device-serving rule (parsed-id equality, `ggml_cuda_device_served`), so
"covered" means one thing in this tree and a generic build target claims no concrete device, exactly as for a library.
A rank it does not cover is refused with one WARN naming the architecture **and the list the module carries**, the
library is closed, and the domain falls back to `mixedce`.  The ABI version word does not move: this answers a
question about the module's BUILD, not about the shape of a call.

**The gate (`gate-module-decline.sh`, three arms, both sides constructed on this box).**

| arm | what it installs | verdict |
|---|---|---|
| GOOD | the two-arch module (`build-multi-ar`, announces `gfx1201,gfx1100`) | `transport=multi-ar`, **1534 collectives served by the collective module**, exit 0, no decline line |
| **DEGRADED** | the same source built with `AMDGPU_TARGETS=gfx1201` (announces `gfx1201`) -- what a hardcoded list produces | `does not carry gfx1100 (it covers 'gfx1201')`, `transport=mixedce`, the per-rank exchange serves it, **run completes, exit 0** |
| RESTORE | the two-arch module again | as GOOD, so the box is left in its graded state |

**The negative control that makes the pass mean something.**  The pre-change build was rebuilt (`git stash`, the host
variant re-installed) and run against the same degraded module: it **aborts**, exit **134**,
`libggml-multi-ar error: invalid kernel file`, `current device: 1, in function ggml_cuda_ar_allreduce_raw` -- the
reported failure, reproduced on our pair.  So the DEGRADED arm fails before the change and passes after it.

**What the decline costs, so it is not sold as a win.**  Dense 27B Q5_K_M, `-sm tensor -ts 1/1`, ub 2048:
`mixedce` **tg256 37.07 / pp2048 1945.36** against the module's **48.96 / 1993.45** (-24 % decode, -2.4 % prefill).
A wrong-arch module is a correct build of the wrong thing, and the pair now says so instead of dying.

**`BUILDING.md` (item G's load-bearing half).**  Every architecture list in shape B is now derived from one
`ARCHES` line -- the `FIRST`/`OTHER` split, the per-arch loop and the module's list (`${ARCHES// /;}`) -- with the
statement that the module's list is the **union of every architecture any rank will run on**, never the local one;
plus the init check and how to read it (`nm -D`, the `transport=` line, the `does not carry` line).  Docs-only, so no
gate; the fix is what stops the next report.

**Not covered here, and owed.**  A **3-rank** mixed set (`mixedce` served slavap's three ranks and the aborted arm had
a 3-rank module) cannot be constructed on this box: it needs a third served device or `soar`.  The
`GGML_CUDA_AR_MODULE=force` homogeneous arm also cannot be graded here (it needs two devices of ONE architecture);
the check sits in the shared open path, so it applies to that arm by construction, and its positive case is the same
comparison.  Both belong to the S7 gate work (register item H), which also still owes arms 1/3/4/9 of
`gate-arch-variants.sh` (§9.9).

**Promotion owes** (with §9.10's list): `DIAGNOSTIC.md` §46 gains the new decline line
(`does not carry ARCH (it covers 'LIST') -- refusing it, so this rank set keeps the per-rank exchange`) and the
`ggml_multi_ar_arches` ABI word in the module's "what it is" paragraph, and `BUILDING.md`'s shape-B section travels
with the block that carries the module.

### 9.12 The r463 image shipped a one-architecture module -- the report's root cause (2026-12-09, session 2, after slavap's update)

**Correction to §9.11 and to the campaign's framing of the report.**  `@slavap` then reported on the same issue
(comment 7571464162) that he had read the arch list out of the **published r463 image**, not out of a source build:

```
llvm-objdump --offloading libggml-multi-ar.so | grep -oE 'gfx[0-9a-z]+' | sort -u
gfx1030
```

So his abort had **nothing to do with `BUILDING.md`'s hardcoded list** -- he was running our image, and the image's
module carried one architecture.  Both are real defects; his was the image.

**The cause, reproduced here in three steps.**  `.devops/rdna-rocm.Dockerfile`, build stage:

1. the module is built in its own `build-multi-ar` directory, for **every** arch in `ROCM_DOCKER_ARCH`, and copied to
   `/app/lib` (`gfx1100 gfx1201` on this box's 2-arch build);
2. then `RUN mkdir -p /app/lib && find build -name "*.so*" ! -name "libggml-hip*" -exec cp -P {} /app/lib \;` copies
   every `.so` from the **FIRST** architecture's build directory -- which is a *full* build, so it contains a
   `libggml-multi-ar.so` compiled for that one architecture.  The filter excluded `libggml-hip*` and **not** the
   module.
3. the result is the FIRST architecture's module.  In the published default image `FIRST` = `gfx1030` (the head of
   `ROCM_DOCKER_ARCH`), which is exactly the list slavap read.  Emulated locally with the campaign's own build
   outputs: step 1 `gfx1100 gfx1201` -> step 3 `gfx1201`.

The module's Dockerfile RUN first appears in `8f634a46` and its first tag is **r463** -- so *r463 is the only
release with a module and the module it ships is gfx1030-only*.  On any mixed split that reaches another
architecture the module is launched there and aborts, which is his `invalid kernel file`; `GGML_CUDA_AR_MODULE=0`
works because it never opens the module.

**Fixed in the delivery (not in this campaign's tree)**: the generic copy excludes `libggml-multi-ar*`, `/app/full`
drops the module, and a **guard RUN** reads the final `/app/lib/libggml-multi-ar.so` with
`llvm-objdump --offloading` and **fails the image build** if any architecture of `ROCM_DOCKER_ARCH` is missing.  Two
things worth keeping in mind:

* the campaign's `TODO` #463 decline is what turns this class from an abort into a fallback (`mixedce`) **on a build
  that has it** -- the r463 image predates it, so on r463 the abort stands; the workaround is
  `GGML_CUDA_AR_MODULE=0`;
* the image is the artifact a user runs.  §9.11's `BUILDING.md` fix prevents a *source* builder from making the same
  mistake; this prevents the *image* from shipping it.

### 9.13 Handover prompt (session 3) — HISTORICAL, its work is done and recorded in §9.14

**The state in one table** (all of it is in §9.1-§9.12 plus §9.14; this is the orientation, not a second record).
Two rows changed after this prompt was written: `TODO` #462 is CLOSED (a DPM-state artifact, §9.14) and `TODO` #464
is SERVED (module ABI 2, §9.14) -- read §9.14 before acting on either.

| item | state | where |
|---|---|---|
| the three shape-B defects (buft name, rank-stream bracket, cross-library copy) | done, measured, campaign commit `6aec61e76`, diff `step2-shapeB-fixes.diff` | §9.1 |
| `TODO` #461, the `ce` 2-rank single-exchange port into the shared core | **done** (all-reduce at parity with one library on a mixed pair), commit `95a0468d3`, diff `step3-ce-port.diff` | §9.10 |
| `TODO` #463, the module declines a rank it has no code object for | **RETIRED**, commit `676cb745c`, diff `step4-module-decline.diff`, gate `gate-module-decline.sh` (PASS, and the pre-fix build fails it) | §9.11 |
| the report's actual root cause: the r463 **image** shipped a one-architecture module | **fixed in the delivery** (`16d6e362`: the `.so` copy excludes the module, a guard RUN fails the image build if the module does not cover `ROCM_DOCKER_ARCH`), verified with a real 2-arch image build | §9.12, `CONTAINERS.md` |
| `TODO` #464, sequence parallelism costs 16 % in a mixed domain | **SERVED** (the maintainer's decision): module ABI 2 carries the two slice forms, commit `036182a57`, diff `step5-seqpar-serve.diff`; mixed pp2048 6505 vs one library 6521, census reads *by the comm backend* for both forms | §9.14 |
| `TODO` #462, `-sm layer` decode on MoE is -16.7 % | **CLOSED, not a software defect**: the 7900 XTX at the amdgpu `auto` performance level; pinned to `manual` the arms read 101.4 vs 102.8 (-1.4 %) with identical per-token kernel time. Fixed on the box by `~/bin/tune_gpu.sh` | §9.14 |
| the box's timing state | **every mixed arm is taken with both cards tuned** (`tune_gpu.sh`: `manual` + per-card UV/cap); absolute rates are not comparable across a session | §9.14 |
| `TODO` #465, the r463 images still carry the broken module | open, **maintainer's decision** (re-publish r463 by hand, or let the next release carry it; workaround `GGML_CUDA_AR_MODULE=0`) | §9.12 |
| promotion | **nothing in `patches/`**; block `0001` (buft name) and `0016` (rank stream) are decided, the **cross-library copy fix's block is undecided**, and a block is never cut without asking | `AGENTS.md`, §4 |

**The prompt.**  Paste this into a fresh session; it assumes this file (§9, especially §9.10-§9.13) is readable.

```
Continue the mixed-split-boundary campaign (issue #453) in ~/llama-cpp-rdna-boosts, branch mixed-split-boundary.

Read wip/mixed-split-boundary/README.md sec 9.13 FIRST (the state table and what to do next), then sec 9.10-9.12
(the two session-2 results and the image defect), sec 9.4/9.7 (the measurement-protocol corrections and the traps),
and sec 0 (the read-first list).  Do not re-derive anything in sec 9.1-9.12.

The box is `radix`: GPU0 = R9700 (gfx1201, PCIe5 x8), GPU1 = 7900 XTX (gfx1100, PCIe4 x8), GPU2 = iGPU gfx1036
(not served).  `soar` (3 x R9700) is the ONLY host that can run a homogeneous multi-card anchor; `fingon` is one
7900 XTX; `halo` is gfx1151.  The 7900 XTX leaves `radix` when this campaign and its follow-ups are done, so take
any mixed-shape measurement you need now.  /opt/rocm-10.2.0-gfx120X carries both arch sets.

ENVIRONMENT (all of it already built and installed as of 2026-12-09; rebuild with
`bash wip/mixed-split-boundary/build-shapeB.sh --build`, which builds AND installs --check prints state):
  * campaign tree ~/llama-split, branch campaign/mixed-split-boundary.  Its chain: 1de847b36 (the r463 tip) ->
    6aec61e76 (the three fixes) -> 9bd1dc6b9 (campaign diagnostics -- MUST NOT SHIP) -> 95a0468d3 (the ce port) ->
    676cb745c (the module decline, HEAD).  A cut taken from this branch must drop 9bd1dc6b9.
  * diffs in this repo's wip dir, all `git apply --check`-verified: step2-shapeB-fixes.diff (to a5518b84),
    step3-ce-port.diff (to 6aec61e76), step4-module-decline.diff (to 95a0468d3),
    step2-campaign-diagnostics.diff (MUST NOT SHIP).
  * builds: build-dl (gfx1201 + executables, bin/ carries the installed variants and the module), build-gfx1100,
    build-multi-ar (both arches), build-fat-dl (the ONE-library control), build-multi-ar-gfx1201 (the degraded
    one-arch module the gate installs).
  * ~/llama.cpp/build-rocm is the untouched shape-A reference -- do not rebuild it.
  * ccache is 120 GB and warm for these paths.
  * mixed arms: `HIP_VISIBLE_DEVICES=0,1`, llama-bench `-dev ROCm0/ROCm1 -ts 1/1 -sm tensor`; a comma in `-dev` is
    one run PER device, and `-fit` is not a llama-bench option.  llama-cli `-p` is the prompt STRING (use `-f`);
    its `-dev` is a comma list.  A module arm proves itself with its censuses (-lv 4 on llama-cli): the transport
    line, `N of M foreign rank(s) launched on the RANK's own stream`, and the teardown line.

DO THE WORK IN THIS ORDER, and report findings to the maintainer BEFORE any commit that touches patches/:

1. TODO #464 (the biggest number, and it needs a decision first): a mixed domain cannot serve sequence parallelism,
   so seqpar GAINS 17 % in one library (MoE pp2048 6003.92 -> 7041.56) and COSTS 16 % across two (5998.62 ->
   5064.42).  Ask which half to take -- (a) DECLINE: the model's engage predicate asks the comm domain whether it
   can serve reduce-scatter/all-gather through a proc address beside ggml_backend_comm_rank_stream (~18 % back,
   small change), or (b) SERVE: extend the module ABI with the two slice forms, sharing the copy-engine staging the
   way #461 did for the all-reduce (module ABI 2, the +17 % path).  Gate either way: seqpar's sp_exec must read
   `by the comm backend` for both slice forms, both rates near one library's, LLAMA_SEQPAR=0 stays the control,
   and the same two shapes at pp8192.  Measure on Qwen4-35B-A3B Q8_0 fully resident (-ncmoe 0 -lzm off) against
   build-fat-dl; a GGML_NATIVE=1 build is NOT a control for a DL build (1.64x dense / 2.7x on a PLE model).

2. TODO #462 (-sm layer decode on MoE is -16.7 %, and the cross-library copy fix did not move it: 80.51 -> 80.43).
   A layer split has NO collective, so this is a per-token cross-library path.  Start with the campaign's
   host-bounce counter (step2-campaign-diagnostics.diff is already in the tree) on a -sm layer DECODE arm; if it
   reads 0, the next instrument is the per-token cross-library copy/launch count (GGML_SCHED_DEBUG=2 on the decode
   graph).  Grade against build-fat-dl (one library: tg128 96.56 against 80.43).

3. The promotion questions, as a package for the maintainer: which blocks carry the three shape-B fixes (0001 for
   the buft name and 0016 for the rank stream are already decided; the CROSS-LIBRARY COPY FIX's block is
   undecided), whether #464's chosen form is a block amendment, and the docs owed at promotion: DIAGNOSTIC.md
   sec 46 (the module now holds the 2-rank single-exchange form and exports ggml_multi_ar_arches; its decline list
   gains `does not carry ARCH (it covers 'LIST')`), sec 6's GGML_CUDA_AR_CE_SINGLE row (a third caller),
   BUILDING.md (already updated in-tree), CONTAINERS.md (updated).  Never cut, add or renumber a block without
   explicit approval.

4. TODO #465 (the r463 images still carry the one-architecture module): a maintainer decision -- re-publish r463 by
   hand (scripts/build-containers.sh --push, ~20-40 min per arch set on the worker) or let the next release carry
   it.  The fix is already in the tree and verified with a real 2-arch image build; the workaround for a consumer is
   GGML_CUDA_AR_MODULE=0.

5. The campaign's own gate work (register item H, sec 9.9): gate-arch-variants.sh arms 1/3/4 assume a local library
   with >= 2 devices and arm 9 omits -dev/-ts and cannot be constructed on a one-card-per-arch box.  Run the
   campaign arms (8 and 10 PASS) plus gate-module-decline.sh after any change to allreduce-hip.cu or multi-ar.cu,
   and a 3-rank mixed set / the GGML_CUDA_AR_MODULE=force homogeneous arm need `soar`.

If a session has to stop early, add a sec 9.14 with the state and leave the prompt above intact.
```

**What a session-3 must not do.**  Do not ship `step2-campaign-diagnostics.diff`; do not fold a foreign guid into
this library's table (r453); do not re-open "fused versus staged"; do not grade a mixed pair by its text
(not reproducible across starts -- use the censuses and the KLD); do not quote a number from a `GGML_NATIVE=1` build
against a DL build; do not run two timing arms at once; and do not build the full 11-arch container images on the
primary box.

### 9.14 Session 3: `-sm layer` decode was the XTX's DPM state, and the module now serves seqpar (2026-12-09)

Two items closed, both on the same box, in its boot-time tuned state.  **Nothing in `patches/`; `release.json`
untouched; no patch artifact changed, so `validate-set.sh` is not owed.**

**First, a box fact that every earlier mixed number stands on: this box's 7900 XTX is not a stable timing
instrument at the amdgpu `auto` performance level.**  `~/bin/tune_r9700.sh` discovered its cards with
`lspci | grep -i R9700`, so the R9700 has run `manual` (with an undervolt) since 2026-06 and the XTX was left at
`auto`.  That asymmetry is worth 19 % on a `-sm layer` decode arm and it is invisible everywhere else.  It is now
`~/bin/tune_gpu.sh` (the old name is a symlink), generic over discrete AMD GPUs; the policy table is keyed by PCI
device id and power caps are clamped to each card's own range.  **Any mixed timing arm from here on is taken with
both cards in their tuned state, and absolute rates from different points of a session are not comparable** (one
library's pp2048 moved 7087 -> 6500 across this session with no setting change; only interleaved A/B is trusted).

**`TODO` #462 is closed: `-sm layer` decode was never a software path.**  The chain of instruments, in the order the
`TODO` asked for them:

| instrument | reading |
|---|---|
| the campaign's host-bounce counter (`step2-campaign-diagnostics.diff`) | **0** copies on a `-sm layer` decode arm |
| `GGML_SCHED_DEBUG=2` | **identical** graph: 4154 nodes, 3 splits, 4 sched copies, same per-device buffer sizes, in both arms |
| host CPU time (`/usr/bin/time -v`) | identical (6.13+6.71 s against 5.74+6.65 s) |
| rocprofv3, load excluded (n=10 minus n=6) | **444 + 365 kernels/token** in BOTH arms; the second split's device spends 5745 us/token against 3356 for one library -- and with its DPM level pinned, 3505 against 3505 |

So the same kernels ran for longer on one card, and the lever was the card's performance level, not the code:

| XTX performance level | two per-arch libraries | one fat-DL library |
|---|---|---|
| `auto` (as found) | 84.96 | 104.86 |
| `manual` (6 interleaved alternations) | 101.34 .. 101.48 | 102.80 .. 102.84 |
| `high` | 101.39 .. 101.48 | 102.81 .. 102.84 |

`manual` costs nothing on the prefill side (interleaved one-library pp2048: 6533 / 6536 / 6487 / 6520 t/s, manual ==
high == auto), and the per-device kernels are equal between the two builds in the first place (single-device 27B
tg128: R9700 28.85 vs 28.87, XTX 38.54 vs 38.49).  **The residual is -1.4 %, i.e. the two libraries ARE at parity at
`-sm layer` and the -16.7 % was the card.**

**`TODO` #464 is served, not declined** (the maintainer's decision): the module's ABI is now **2** and it carries the
two slice forms.  Campaign commit `036182a57`, diff `step5-seqpar-serve.diff` (applies to `676cb745c`, checked).

*What moved.*  `ggml_cuda_ar_ce_reduce_scatter_raw` and `ggml_cuda_ar_ce_all_gather_raw` in `allreduce-hip.cu` --
the file the module compiles -- hold both algorithms, which were the delivery's arms inside `ggml-cuda.cu`.  The
delivery's comm entries are now the thin wrappers (same scratch, same budget, same decline rules); the module exports
`ggml_multi_ar_reduce_scatter` / `ggml_multi_ar_all_gather` over its own scratch and streams; and the mixed transport
routes both through the module with the **same per-rank stream/event brackets the all-reduce uses**, factored out as
`ggml_cuda_mar_launch` so three collectives share one ordering argument instead of three copies of it.  The
all-gather's receive area is a region of its own (`ggml_cuda_ar_ce_scratch.gather[]`) with its own event pair,
because the two slice forms and the all-reduce interleave in one graph in any order; the module grows it to
`min(want, 24 MiB)` per rank and streams anything larger through it in rounds, the delivery's policy.

*The numbers* (interleaved, both cards tuned, `-r 3`, Qwen4-35B-A3B Q8_0 fully resident `-ncmoe 0 -lzm off`):

| arm | pp2048 | pp8192 |
|---|---|---|
| mixed, module (new) | **6505 .. 6518** | **5265** |
| one fat-DL library | 6500 .. 6536 | 5303 |
| mixed, `GGML_CUDA_AR_MODULE=0` (control) | 4712 | 3969 |
| seqpar off, mixed / one library | 5543 / 5535 | 4606 / 4638 |

`-0.2 %` at pp2048 and `-0.7 %` at pp8192 against one library, **+38 % / +33 %** over the fallback that ran until
now, and seqpar keeps its win inside one library (5535 -> 6521).

*The census, which is the gate* (`-lv 4`, the same run):

```
transport=multi-ar (libggml-multi-ar.so, ABI 2)
sequence parallelism executed so far: reduce-scatter 78 by the comm backend (copy engine), 0 as all-reduce + slice,
  0 as fallback all-reduce + slice; token all_gather 80 by the comm backend (copy engine), 0 as generic copies
mixed comm domain teardown: 320 collective(s) served by the collective module (316 of them the sequence-parallel
  reduce-scatter/all-gather), 4 rank-launch(es) on that rank's OWN stream, 0 ordered by the event pair, ...
```

Both slice forms read *by the comm backend*; the `GGML_CUDA_AR_MODULE=0` arm reads `reduce-scatter 0 ... 78 as
all-reduce + slice` and `token all_gather 0 ... 80 as generic copies`, so the census is the non-vacuity check and
the rate follows it.  `LLAMA_SEQPAR=0` stays the control.  A pp8192 arm leaves the journal clean
(`scripts/check-gpu-faults.sh`).

*The delivery's re-expressed path was A/B'd* (AGENTS rule 13: it is the same code in a new home, and a homogeneous
pair reaches it through the delivery's own CE forms): one library, seqpar on, pp2048 **6560.83 / 6547.31 before,
6533.22 / 6520.87 after** (-0.5 %, inside the run-to-run band), and the greedy text is byte-identical on both sides
(27B Q5_K_M, `-sm tensor` 2 devices, 663 chars `sha=b2db6562ec8e`, the hash §9.10 recorded).  On the mixed pair the
same prompt now reads that same hash too.

*A trap this leaves behind.*  The ABI word moved to **2**, which the existing refusal already handles -- but a
consumer who mixes a new `libggml-multi-ar.so` with an older backend library (or the reverse) gets `mixedce` and
the fallback census, not a crash.  An image carries both from one build, so it cannot happen there.

**Still open.**  `TODO` #465 (re-publish the r463 images, the maintainer's decision), the promotion package (which
block carries the cross-library copy fix; whether this ABI-2 serve is a block amendment to `0016` or joins it; the
`DIAGNOSTIC.md` §46/§6 and `BUILDING.md` doc pass -- §46 must gain the two slice forms, the ABI 2 word and the
`316 slice call(s)` line, and §6's `GGML_CUDA_AR_CE_SINGLE` row gains the module as a caller), and the
`gate-arch-variants.sh` arms 1/3/4/9 plus a 3-rank mixed set, which need `soar`.

### 9.15 The parity table, and the one shape where the mixed path beats one library's default (2026-12-09, session 3 close)

Everything below is **mixed pair against one fat-DL library**, measured adjacently with both cards in their tuned DPM
state (`~/.cache/rdna-boosts/mixed-453-s3`).  **The ratios are the measurement; the absolute t/s is not comparable
across a session** (one library's MoE pp2048 read 7087 in the morning and 6500 in the evening with no setting
change, and the dense 27B read 2002 at session 2 against 1596 now -- `INVARIANTS.md` r464).

| shape (all `-ts 1/1`) | mixed | one library | delta |
|---|---|---|---|
| MoE Qwen4-35B-A3B Q8_0, resident, `-sm tensor` pp2048, seqpar on | 6505 .. 6518 | 6500 .. 6536 | **-0.2 %** |
| the same, seqpar off | 5543 | 5535 | +0.1 % |
| the same, pp8192, seqpar on / off | 5265 / 4606 | 5303 / 4638 | **-0.7 %** |
| the same, `tg128` (decode) | 109.38 | 110.65 | **-1.1 %** |
| the same, `-sm layer` pp2048 | 5059 | 5071 | -0.2 % |
| the same, `-sm layer` `tg128` | 101.3 .. 101.5 | 102.8 | **-1.4 %** (the DPM residual, §9.14) |
| the same, HOST experts (`-ncmoe 39`, seqpar off) pp2048 | 4829 | 4847 (`GGML_CUDA_ALLREDUCE=ce`) / 4176 (default) | **-0.4 %** vs the best arm, **+15.6 %** vs the default |
| the same, pp8192 | 4246 | 4167 (ce) / 3819 (default) | **+1.9 %** vs the best arm, **+11.2 %** vs the default |
| dense 27B Q5_K_M, `-sm tensor` pp2048 / tg256 | 1596.3 / 46.55 | 1597.6 / 46.56 | **-0.1 % / 0.0 %** |

**So the mixed domain is at parity with one library on every shape this box can construct** -- worst case -1.4 %
(`-sm layer` decode, the residual after the DPM fix), and the seqpar arm went from -27 % to -0.2 % with the serve
(§9.14).

**The one shape where it is FASTER than one library is the host-expert one, and the reason is not the mixed domain:**
a mixed domain never reaches RCCL, so the module's copy engine serves the all-reduce, while a homogeneous pair with
host-resident experts selects the **RCCL ring** (`g_comm_host_experts`).  On this 2-card PCIe-x8 pair the ring is
**15.6 % / 11.2 % behind the copy engine** (pp2048 / pp8192), and with `GGML_CUDA_ALLREDUCE=ce` forced on the one
library the two arms meet (-0.4 % / +1.9 %).  The delivery's rule was tuned on 3 x R9700, where RCCL is "far ahead" on
a host-offloaded prefill (809 against 604 t/s on a Flash-Next `-ncmoe 20`), so this is **shape-dependent, not a
defect** -- but it is a delivery-level candidate: before anyone touches that rule, A/B it on `soar` (3 cards), because
that is the shape it was chosen from.  Recorded here rather than acted on: the mixed domain's own numbers are at
parity either way.

**Not measured, and not constructible here.**  A 3+-rank mixed set (needs a third served device) and the
`GGML_CUDA_AR_MODULE=force` homogeneous arm (needs two devices of ONE architecture) both need `soar`.  **The 7900 XTX
leaves `radix` when this campaign's follow-ups are done, so these are the mixed numbers we will have** -- take any
other mixed shape before then.

### 9.16 The promotion mapping (derived from the restructure's intent), the register closed out, and the r466 note

**The record's state at this close.**  Session 3's commit chain on `campaign/mixed-split-boundary`:
`6aec61e76` (the three shape-B fixes) -> `9bd1dc6b9` (campaign diagnostics, **MUST NOT SHIP**) -> `95a0468d3` (the
`ce` port) -> `676cb745c` (the module's arch decline) -> `036182a57` (the module serves the seqpar slice forms) ->
`1a692f359` (the loader's arch-probe line).  Diffs: `step2-shapeB-fixes.diff`, `step2-campaign-diagnostics.diff`,
`step3-ce-port.diff`, `step4-module-decline.diff`, `step5-seqpar-serve.diff`, `step6-arch-probe-line.diff` (each
`git apply --check`-verified against the commit it names).  **The next session must drop `9bd1dc6b9` when it cuts.**

#### 9.16.1 Which block carries what -- answered from `archive/work/patch-restructure/`'s intent, not by asking

The rule that decides it is the restructure campaign's own (`archive/work/patch-restructure/LAYER-MAP.md` §1): **R1
code closure** (a block's code may reference only lower blocks) and **R2 the seam rule** (an upward call is legal only
if it can decline, is registered, and *arrives with the block that owns it*).  A block is a LAYER: its label names the
highest feature it carries, its content is that layer plus the foundational infrastructure that feature needs.  So the
question "which block?" is answered by *which layer owns the code the change touches*, and the closure property then
decides any tie.

| change | block | why (per the map's intent) |
|---|---|---|
| **buft name** (`ggml-cuda.cu`'s own buffer type naming) | **`0001`** (F1, the CUDA backend scaffolding) -- *already decided* | naming one's own buft is scaffolding; `0001` carries the per-architecture build, the arch probe, `ggml_backend_score()` and `ggml_backend_load_all_variants()` (r401), i.e. the layer that makes one library an *identity* |
| **rank-stream bracket** (`ggml_backend_comm_rank_stream`, the bracket) | **`0016`** (F6) -- *already decided* | the comm layer and the module live there (r462's no-RCCL fix and the `mixedce`/`multi-ar` transports are `0016` amendments); `0001` must not reference them |
| **CROSS-LIBRARY COPY FIX** (`ggml_backend_cuda_buffer_cpy_tensor` accepting a tensor whose buffer another per-arch library owns) | **`0016`** | the change's whole premise is *another library's* buffer, which is the multi-library boundary `0016` owns; and its hunk calls `ggml_cuda_ordinal_of_bus_id`, **defined with the comm layer** (r453's foreign-rank route).  Landing it in `0001` would break R1 and need a `BLOCK-CLOSURE-ALLOW.tsv` row -- and the map's §1 is explicit that an allow row is for a *reviewed* seam, not for a misplaced hunk.  Its own dependencies (`ggml_cuda_pool_peer_copy_ok`/`ggml_cuda_peer_copy_staged`, the VMM/slab machinery) are F1 and already below it, so closure holds with no row |
| **the ABI-2 seqpar serve** (`allreduce-module.h`, `multi-ar.cu`, the shared raw forms in `allreduce-hip.cu`, the comm entries in `ggml-cuda.cu`) | **`0016`**, as an amendment | every file it touches is already `0016`'s (the module's ABI, the mixed transports, the seqpar slice arms), and `LLAMA_SEQPAR*`/the Meta backend stay where they are in `0000`/`0010` -- the serve adds no upward reference, it fills in forms the comm block already owns |
| **the loader's arch-probe line** (register G, `ggml/src/ggml-backend-reg.cpp`) | **`0001`** | the arch probe and the variant loader are `0001`'s (r401); this is the same layer's own log line |

So the undecided one comes out as **`0016`**, and the reason is mechanical rather than aesthetic: the fix needs the
comm layer's bus-id resolver, and R1 forbids `0001` from calling up.  If a later re-cut prefers the copy fix in
`0001`, the resolver has to move down with it -- that is a layer decision, not a hunk decision, and it would also move
`ggml_cuda_foreign_buft_ordinal`'s premise (the notion of another library) into the scaffolding layer.

#### 9.16.2 The register, closed

| item | state now |
|---|---|
| **A. BRACKET** | closed: `ggml_backend_comm_rank_stream` (S2) — the census reads `4 rank-launch(es) on that rank's OWN stream, 0 ordered by the event pair` |
| **B. PLACEMENT** | closed on the shapes measured: a `-sm layer` graph plans **3 splits in both arms** (`GGML_SCHED_DEBUG=2`, §9.14) and layer decode is -1.4 % (§9.15). The 77-splits shape was the synchronous cross-library copy |
| **C. BUFT-ID** | closed: the loader's buft identity fix (`0001`) |
| **D. GFX1100-LAUNCH** | **closed as far as this fleet allows**: `gate-module-bytes.sh` drives the module's own ABI on the pair and grades **1,048,576 elements of the single-exchange form and 65,536 of the pipeline form against exact host expectations** — ranks byte-identical, every element equal to a documented rounding (`stage-then-sum` for the copy engine, `stage-no-round` for the internal pipeline).  What still cannot be graded here is the *two-cards-of-one-non-gfx1201-architecture* comparison: `radix` has one card per architecture, `soar` is three gfx1201s, `fingon` is one gfx1100 |
| **E. MODULE-VACUITY** | closed: the teardown census (collectives, slice calls, rank launches, brackets, largest `ne`) |
| **G. DOCS** | closed: `BUILDING.md` derives every arch list from `$ARCHES` (§9.11), and the loader's `arch probe: visible` line now names **every** visible architecture and reaches a Release log (`1a692f359`, `step6-arch-probe-line.diff`) |
| **H. GATE** | closed for what a one-card-per-arch box can grade: `gate-arch-variants.sh` arms **1/3/4/9 SKIP with their premise named** (they need one visible architecture whose local library serves every device), **2c now grades** the open count against the *visible* architecture set instead of the constant 1, and **2/6/7/8/10 PASS** on `radix`.  The homogeneous `GGML_CUDA_AR_MODULE=force` arm stays unrun by the maintainer's decision |

Two smaller things fell out and are recorded rather than fixed: **arm 5** still skips ("one GPU on this box"), and a
gate view that carries no `libggml-hip-arch.so` now says so out loud, because without the probe the loader's arch
filter is inert and every arm would grade a different loader path from an image's.

#### 9.16.3 r466, and what the next session does

`r466` is the current release and the main branch has moved on; advances are paused for this campaign.  **The rebase
onto r466 and the promotion happen in a fresh session**, in this order: re-cut the campaign chain onto r466's tip
(dropping `9bd1dc6b9`), re-run the gate set that a re-base owes (`gate-prefill-logits.sh`, the seqpar three-arm
census, `gate-module-decline.sh`, `gate-module-bytes.sh`, `gate-arch-variants.sh`), then the block commits of
§9.16.1 with `scripts/check-block-closure.py` and the file-set reconciliation per rung.  Nothing in `patches/` has
been touched by this campaign.

