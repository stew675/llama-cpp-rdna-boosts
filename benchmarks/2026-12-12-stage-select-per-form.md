# The stage-vs-gather crossover is a property of the staging FORM (r497, `TODO` #387)

**Question.** `TODO` #387: the selector's crossover was one global number (`GGML_SCHED_STAGE_EXPOSE_US`, 38 µs/token,
calibrated on a one-device host-expert shape) while a two-card `-sm tensor` split has a different one.  r375 replaced
the exposure model with a MEASURED byte ratio (`GGML_SCHED_STAGE_FILL_RATIO`, 2.0) for every graph after the first
gather sample, so the first question was whether #387 is still live on the r496 tree.

**Answer.** It is live, in the measured rule rather than in the fallback.  On a `-sm tensor` split the ratio is
**1.10x-1.35x at every coverage** -- the staged fill and the device gather move about the same exposed set -- so the
band that the ratio rule needs (>2x) is never reached and the rule staged until the arena held the whole host set.
Measured on the r496 tree, 2 cards, 89k prompt, `-ub 8192`: staging wins at 60 % coverage (73.5 µs/token exposure,
+3.0 %) and the **gather** wins at 70/80/90 % (55/37/19 µs, +0.8/+4.3/+8.5 %), so the shipped default staged for a
**4-9 % loss** above ~70 % coverage.  The per-FORM crossover is real and measured: 38 µs/token for the slot form
(one device / `-sm layer`, unchanged, the r375 calibration), **62-70 µs/token** for the Meta backend's `stage_input`
form (no fill-ahead, one extra device-to-device copy).

## 0. Conditions

| | |
|---|---|
| box | 3 x R9700 gfx1201, ROCm 10.2.0, kernel hygiene `iommu=off processor.max_cstate=2 pcie_aspm=off` |
| build | the r496 tree (`tree 1de856c4e`) and the r497 candidate (`tree a72fbbff9`), `~/llama-scratch/build-rocm` |
| shape | the campaign's field shape: 89k-token prompt (`archive/work/flash-next-prefill/l1-90k.txt`, sha256 `620ac655bf71c7bc...`), `-ub 8192`, `--fit off -fa on -ctk q8_0 -ctv q8_0 -t 8 --cache-ram 4096`, `--host-experts pinned -lme mirror --lazy-mode off`, `MOE_EXPERT_HEATMAP=load` (residency is an input to greedy text) |
| arms | `staged` = `GGML_SCHED_DEVGATHER=0`, `gather` = `GGML_SCHED_DEVGATHER=2`, `default` = no knob |
| unit | **steady-state seconds per 8192-token ubatch** from the prompt-progress timestamps, not the end-to-end rate: the forced-staging arm pays a one-off ~9-12 s stall on its first wide ubatch (staging it has nothing to overlap with), which the default avoids by gathering ubatch 1 -- an end-to-end figure confuses that startup cost with the transport |
| coverage | set by `MOE_EXPERT_CACHE_MIB` (per DEVICE, so the total arena on 2 cards is 2x the value); read back from the settled-arena line |
| memory | `pswpout +0` on every arm used below (checked per arm with `/proc/vmstat` deltas, because this shape runs close to the paging cliff); one 13.7 %-coverage mixed-pair arm did swap ~35 MB and is not used for a rate claim |

## 1. Two cards, `-sm tensor`, Flash-Next GSQ-IQ3_XXS (host set 40 925 MiB)

| coverage | fill MB/tok | exposure | staged | gather | winner | default before r497 | default after r497 |
|---|---|---|---|---|---|---|---|
| 39.8 % | 3.15 | 110 µs | 3204 | 2922 | staged **+9.7 %** | 3228 (STAGE) | 3228 (STAGE) |
| 59.9 % | 2.11 | 73.5 µs | 3309 | 3214 | staged **+3.0 %** | 3311 (STAGE) | 3308 (STAGE) |
| 69.9 % | 1.58 | 55.0 µs | 3342 | 3368 | gather +0.8 % | 3327 (STAGE) | 3359 (gather) |
| 79.9 % | 1.05 | 36.7 µs | 3379 | 3542 | gather **+4.8 %** | 3376 (STAGE) | **3552** (gather) |
| 89.9 % | 0.53 | 18.5 µs | 3415 | 3713 | gather **+8.7 %** | 3422 (STAGE) | **3707** (gather) |

The r496 default's own decision lines name the mechanism (`fill ... = 1.13x/1.24x/1.35x vs 2.0x -> STAGE`): the
ratio never approaches the 2.0x band, so the measured rule could not gather before full residency.

## 2. Two cards, `-sm tensor`, Qwen4-35B-A3B (a smaller quant AND a smaller host set)

Host set differs by quant at a fixed `-ncmoe`, which is why this pair is the quant-independence test:

| model / host set | coverage | fill MB/tok | exposure | staged | gather | winner |
|---|---|---|---|---|---|---|
| Q8_0, 29 376 MiB | 39.8 % | 2.26 | 79 µs | 4589 | 4431 | staged +3.6 % |
| Q8_0 | 50.0 % | 1.88 | 65.7 µs | 4419 | 4470 | gather +1.2 % |
| Q8_0 | 59.8 % | 1.51 | 52.8 µs | 4480 | 4609 | gather +2.9 % |
| Q8_0 | 69.9 % | 1.13 | 39.5 µs | 4390 | 4780 | gather **+8.9 %** |
| UD-Q4_K_XL, 20 400 MiB (`-ncmoe 44`) | 19.9 % | 2.09 | 73 µs | -- | 4267 | gather +1.2 % (default stages: 4215) |
| UD-Q4_K_XL | 28.1 % | 1.88 | 65.7 µs | 4286 | 4366 | gather +1.9 % |
| UD-Q4_K_XL | 36.3 % | 1.66 | 58 µs | 4174 | 4480 | gather **+7.3 %** |
| UD-Q4_K_XL, 18 544 MiB (`-ncmoe 36`) | 39.8 % | 1.43 | 50 µs | 4384 | 4593 | gather +4.8 % |

**The flat percentages do not transfer between quants; the µs/token does.**  The Q8_0 shape crosses between 50 % and
60 % coverage, the larger-host-set Flash-Next between 60 % and 70 %, and the Q4_K_XL (different host set AND a
different VRAM:host split) around 70 µs -- i.e. the same microsecond band at different coverage.  The exposure is
fill BYTES per token over the link rate, so it is the quant- and residency-independent figure; coverage is not.

Crossovers, from a linear fit of (stage advantage %, µs) per shape: **Flash-Next ~62 µs, Qwen4 Q8_0 ~67 µs, Qwen4
Q4_K_XL ~70 µs.**  The default constant is the mean, **66 µs** (`GGML_SCHED_STAGE_EXPOSE_US_SPLIT`); the residual
error at any shape's crossing is <= ~1.5 %.

## 3. One device: the slot form's 38 µs is still right, and the ratio band is what protects it

Flash-Next, one card (host set 40 925 MiB):

| coverage | fill MB/tok | exposure | staged | gather | winner | ratio |
|---|---|---|---|---|---|---|
| 44.9 % | 1.26 | 44 µs | 2506 | 2111 | staged **+18.7 %** | 0.46x |
| 56.1 % | 0.97 | 34 µs | 2482 | 2205 | staged **+12.6 %** | 0.44x |
| 89.9 % | 0.09 | 3 µs | 2528 | 2521 | tie | 0.13x |

Qwen4 Q8_0 one card, 39.9 %: staged 3474 vs gather 2993 (**+16.1 %**), ratio 0.48x (fill 1.03 MB/tok against
the gather's measured 2.16).

At 56.1 % the exposure (34 µs) is BELOW the slot form's 38 µs, so an exposure-only rule would gather for a 12.6 %
loss.  That is why the rule is three bands: **the ratio carries the decision when it is meaningful** (`<= 1.0` =
the fill moves no more than the gather reads -> stage; `> 2.0` = nothing left for the overlap -> gather) and the
form-calibrated exposure decides only in the degenerate band where both transports move comparable volumes.

## 4. Mixed link speeds (x16 + x4)

The Meta backend reports the MINIMUM link over its children ("the slowest link gates"), which is the right model:
every staged chunk must land before its split's consumer.  Measured on the 0,1 pair (device 0 x16, device 1 x4),
Qwen4 Q8_0, 39.8 % coverage: the selector reads `link 14.4 GB/s` (the x4 card) while device 0 calibrates 28.6, and
staging wins at **3817 vs 3337 t/s (+14.4 %)** -- a larger relative win than the homogeneous 0,2 pair (+3.6 %), as
a gated split should.  The per-FORM threshold therefore needs no per-device term.

**The r381 fill-rate FLOOR (`GGML_SCHED_STAGE_FILL_GBPS`) was latched per PROCESS until r500** -- `g_transport_fill_verdict`
was set by the first device that asked, so the mixed run above printed its fill check for device 0 only and device 1
was never probed.  `TODO` #471 fixed it (a per-device memo plus a decline that wins process-wide); §8 records the
before/after and the gate arm that pins it.

## 5. What this cannot fix, and what moves the constants

* The exposure is computed over the **link CEILING** (the 512 MiB calibration), so 38/66 are "ceiling µs" and embed
  this box's fill:ceiling ratio (~0.64 at 2 MiB).  A latency-heavy box (a card behind a chipset: ceiling 12.5, fill
  7.9) crosses at a proportionally LOWER metric value; the guard for that class is r381's floor (below 10 GB/s fill
  the region is not carved at all), and both constants stay tunable.
* The pipeline's depth counts **splits**, and a host MoE layer is three of them (gate/up/down: 206-231 MiB each, down
  225-450 MiB).  Depth 3 therefore lands flush on a layer boundary -- "compute layer L while L+1 and L+2 stream in"
  needs depth `splits_per_layer + 1` or a layer-granular fill, and `GGML_SCHED_PIPE_MAX_BUFS` is 4 (the env is
  clamped to 0..3), so the design's intended lead is not expressible today.  A deeper lead hides more of the fill and
  would move these constants UP, so it is a separate amendment with its own measurement, not a fold into this one.

## 6. What shipped

`sched_stage_exposure_decides()` (block `0012`): the measured ratio keeps the byte comparison, the exposure test
applicable to the graph's staging FORM is the conjunct in the degenerate band, and the decision line prints the
exposure, the threshold and the form.  `GGML_SCHED_STAGE_EXPOSE_US` (38) is unchanged for the slot form;
`GGML_SCHED_STAGE_EXPOSE_US_SPLIT` (66) is new for the `stage_input` form.

Evidence for the shipped tree (`a72fbbff9`): `gate-stage-keepup` PASS (sections A-E, text identical across
default/decline/kill-switch, layer-split depth 3 intact), `gate-host-pool` PASS (61/61), `gate-prefill-logits`
PASS (mean KLD 0.000000, same-top-p 100.000 %), and the gate's own text oracle reads one hash across its
default / forced-decline / kill-switch arms -- the transport changes the rate, never the answer (the campaign's
r371 measurement recorded the same over the 40/80/100 % arms).

## 7. The depth-4 experiment (post-tag, `GGML_SCHED_PIPE_MAX_BUFS` 4 -> 5 in a scratch build only)

`TODO` #387's investigation raised the depth question: `GGML_SCHED_PIPE_MAX_BUFS` is 4 with the env clamped to 0..3,
and a host MoE layer is three splits, so depth 3 lands flush on a layer boundary and NO fill of the next layer is ever
in flight.  The minimal change that would cross a layer boundary is depth 4.  Measured in a scratch build (a 4-line
clamp change: `GGML_SCHED_PIPE_MAX_BUFS` 5, the scheduler's depth clamp 4, the CUDA backend's env and setter clamps
4): nothing was shipped.

One device (slot form, where the pipeline's priming loop actually runs), Flash-Next 89k, `-ub 8192`,
`GGML_SCHED_PIPELINE_BUFS` pinned, steady-state seconds per ubatch:

| coverage | depth 3 | depth 4 | delta | region carved |
|---|---|---|---|---|
| 39.9 % | 2516 / 2519 (repeat) | 2509 / 2518 (repeat) | **-0.3 % / -0.04 %** | 1350 -> 1800 MiB |
| 59.9 % | 2548 | 2521 | **-1.1 %** | 1350 -> 1800 MiB |
| 79.9 % | 2532 | 2548 | **+0.6 %** | 1350 -> 1800 MiB |
| 59.9 %, x4 card (14.4 GB/s, fill 11.3) | 2105 | 2130 | **+1.2 %** | 1350 -> 1800 MiB |

Two cards, `-sm tensor` (where `pipe_on` is OFF -- the Meta form primes nothing), Flash-Next, `-ub 8192`:

| coverage | depth 3 | depth 4 | delta | region carved | buffers log |
|---|---|---|---|---|---|
| 39.8 % | 3210 | 3203 | **-0.2 %** | 810 -> 1080 MiB | `3 -> 3` / `4 -> 4` |
| 79.9 % | 3533 | 3533 | **0.0 %** | 810 -> 1080 MiB | `3 -> 3` / `4 -> 4` |

**Result: a fourth buffer is worth nothing measurable, on either tier.**  On the slot form the fill-ahead is already
saturated at depth 3 (three splits of lead is more than the fill needs at these exposures, including on the half-rate
card where a deeper lead should help most if anywhere); on the tensor split the depth only enlarges the carved region,
because that form has no fill-ahead loop at all -- the extra slot can never hold a fill issued earlier.  So depth is
not what limits the crossover: what would move it is giving the `stage_input` form a real fill-ahead (a per-split
drain plus a `stage_prefilled` flag, `TODO` #388), or a layer-granular fill (one buffer per layer, which needs the
layer-sized unit REVIEW #24 removed).  Either would raise the crossovers measured in §1-§3 and owes its own
re-measurement; raising the cap alone does not.

## 8. The fill-floor latch is per DEVICE (r500, `TODO` #471)

Not a timing record: the floor is a GATE, so the question is whether the verdict follows the hardware.  Floor raised
between this box's two cards (`GGML_SCHED_STAGE_FILL_GBPS=15`), Flash-Next GSQ-IQ3_XXS, `--n-cpu-moe 47
--host-experts pool`, `GGML_CUDA_SLAB_STATS=1`, `-lv 4` (a short prompt: the layout is what is read, not a rate):

| arm | device 0 (x16) | device 1 (x4) | `SLAB_INIT transport_req` | verdict |
|---|---|---|---|---|
| pair `0,1`, pre-fix (r499 tree) | fill **19.8 GB/s** "at or above it" | **not probed** | `1.32 GiB` / `1.32 GiB` | carves |
| card 1 alone, same floor | -- | fill **11.4 GB/s** "BELOW it" | `0.00 GiB` | declines |
| pair `0,1`, r500 | **19.8** keep | **11.4** "BELOW it" | `0.00 GiB` / `0.00 GiB` | declines |
| pair `1,0`, r500 (reversed order) | 11.3 "BELOW it" | not probed (decline already latched) | `0.00` / `0.00` | declines |
| card 0 alone, r500, same floor | fill **18.1 GB/s** "at or above it" | -- | `1.32 GiB` | carves (non-vacuity) |
| pair `0,1`, r500, shipping floor 10 | 25.0 keep | 13.8 keep | `1.32` / `1.32` | carves (the delivery's own arms unchanged) |
| pair `0,1`, `-sm tensor`, floor 15, r500 | 20.0 keep | 12.0 "BELOW it" | `0.00` / `0.00` | declines (the §4 shape) |

`gate-stage-keepup.sh` section F derives the floor from the two cards' own measurements, so the arm travels: it read
`floor = 14 GB/s (between 11.4 and 17.9)` on a later run and PASSed the pair plus all three controls.  The pre-fix
build FAILS exactly the two defect assertions and passes the three controls.
