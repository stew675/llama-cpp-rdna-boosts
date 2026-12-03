# `gfx1151-width-purity` — the plain decode path on gfx1151 is width-dependent, so a speculator's verify batch cannot reproduce the model's own text

**Status: CLOSED at r419 (2026-12-03), fixed in block `0003`; `TODO` #424 closed; outcome in §8 below.**  The defect was **not** any of the suspects this handover ranked — it was one upstream row in `ggml_cuda_should_use_mmvq()` (a dense Q8_0 MMVQ cap of `ne11 <= 6` on RDNA3_5, upstream `c7518dbec` / PR #32308), present in the release base.  Read §8 for the mechanism, the numbers and the re-cut; §§1-7 are the original handover, kept because §1 is the reproduction.  `GREEDY-PURITY.md` §118 is the rule and `INVARIANTS.md` r419 the facts.  The fix is `mmvq-rdna35-dense-band.patch` beside this file.
Read this file top to bottom before touching anything; there is no other doc in this campaign.

**One-paragraph claim.**  On gfx1151 the **unarmed** decode path already depends on the batch WIDTH:
`test-logits-width-probe RS=0` reads row 0 as one value for `W = 1..6` and a different one for `W = 7..8`
(worst maxdiff **1.011** at P=1024, **0.1887** at the 256-cell boundary), where gfx1201 and gfx1100 read
**0** at every width.  That is `GREEDY-PURITY.md` invariant 1 broken at the *base* configuration — no
speculator, no rollback depth — and it has two visible consequences: the speculator purity guarantee
(`n_max <= 7` byte-identity) **does not hold on gfx1151** (a `draft-mtp` arm's text differs from `plain`,
measured below), and `test-recurrent-state-depth` Phase A fails from **`n_rs_seq = 6`** there (92 failures;
gfx1201/gfx1100 start at 8, i.e. outside the guaranteed band).  **It is pre-existing and not a regression
of the r417 replay engine or of `TODO` #423's fix**: the r415 delivery tree reads the *same numbers*, and the
#423 fix is inert here (`RS=0` and `RS=from_w` read identical row-0 hashes).  So this campaign is the
gfx1151 counterpart of the other two arches' purity work: find the 7-vs-8-row switch, make it band-uniform
(or prove which order is correct and pin it), and give gfx1151 the same guarantees the other arches have.

## 1. The measurement (reproduce these first)

The instrument is the delivery's own width probe, built from the release tree.  `RS` pins
`llama_context_params.n_rs_seq`; `RS=0` is plain decode and is what this campaign is about.

```bash
ssh halo
cd ~/llama.cpp && git log --oneline -1        # must be the r417+ release tree (see §6)
M=/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf
W=/llm/models/wikitext-2-raw/wiki.test.raw

HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/test-logits-width-probe $M $W 1024 512    # RS defaults to 0
```

Measured 2026-12-03 (gfx1151, ROCm 10.2, `Qwen3.5-4B-Q8_0`, `wiki.test.raw`, P=1024, ub=512):

```
arm=flat P=1024 W=1 rows=1 hash=983936270e1bca69 maxdiff_vs_W8=0.224479   <-- DIFFERS
arm=flat P=1024 W=2 rows=2 hash=05eb2cb1cfadc1c4 maxdiff_vs_W8=0.224479   <-- DIFFERS
arm=flat P=1024 W=3 rows=3 hash=76cfc24ca7361824 maxdiff_vs_W8=1.01122    <-- DIFFERS
arm=flat P=1024 W=4 rows=4 hash=6b4e374f81e12d32 maxdiff_vs_W8=1.01122    <-- DIFFERS
arm=flat P=1024 W=5 rows=5 hash=c98deede453b36b2 maxdiff_vs_W8=1.01122    <-- DIFFERS
arm=flat P=1024 W=6 rows=6 hash=37e3f1c85889dbc7 maxdiff_vs_W8=1.01122    <-- DIFFERS
arm=flat P=1024 W=7 rows=7 hash=beb6b26a67709979 maxdiff_vs_W8=0
arm=flat P=1024 W=8 rows=8 hash=c65890422fd4d73c maxdiff_vs_W8=0
arm=flat P=1024 row0_row1_hashes: 1:8c5c39977d86c9ea/… 6:8c5c39977d86c9ea/… 7:e68aceb74b6dcc31/… 8:e68aceb74b6dcc31/…
arm=flat width_purity=FAIL (worst maxdiff 1.01122)
arm=boundary P=1276 width_purity=FAIL (worst maxdiff 0.188655)
```

Read three things from that:

1. **Row 0 itself moves** (`8c5c39977d86c9ea` for `W <= 6`, `e68aceb74b6dcc31` for `W >= 7`), so this is
   not a downstream row-composition effect: the *first* token's logits depend on how many tokens share the
   batch.  The group boundary is **7**, i.e. a switch in the 7-vs-8-row range.
2. **The magnitude is large** (up to 1.011), so it is a different kernel/reduction group, not a last-bit
   rounding difference — expect to name a *branch*, not to chase an FMA.
3. **`RS=0` is enough.**  Do not start with a speculator: the defect is in the base path.

### 1.1 The user-visible consequence (the speculator arm)

```bash
cd ~/llama.cpp
P=$(cat ~/llama-cpp-rdna-boosts/prompts/prose-rdna-boosts.txt)
HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/llama-cli -m $M -ngl 99 -c 8192 -p "$P" -n 512 --seed 42 --temp 0 \
  --no-display-prompt --single-turn --spec-type none        > /tmp/plain.log 2>/dev/null
HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/llama-cli -m $M -ngl 99 -c 8192 -p "$P" -n 512 --seed 42 --temp 0 \
  --no-display-prompt --single-turn --spec-type draft-mtp --spec-draft-n-max 7 > /tmp/mtp.log 2>/dev/null
~/llama-cpp-rdna-boosts/scripts/extract-generated.py /tmp/plain.log
~/llama-cpp-rdna-boosts/scripts/extract-generated.py /tmp/mtp.log
```

Measured: `plain=2d33de66e433` (1765 chars) vs `draft-mtp n7=671a41dea0f2` (1769 chars), with **healthy**
decode — 42.5 -> 75.9 t/s and acceptance 0.51088 (pos-1 0.830).  The drafter works and verifies correctly;
the *plain* path is the one that moves when the batch width changes.  **This is why the arm matters:** a
user who enables a speculator on gfx1151 does not get the model's own greedy output.

> **Oracle caution.**  A single `plain != draft` is not evidence on a spread-prone shape (`gate-spec-purity.sh`
> re-runs the plain arm and passes when the draft text is one of the plain arm's basins — r400: eight
> identical runs landed in four basins on gfx1201).  **The probe is the deterministic instrument; use the
> text arm only as confirmation, with the spread-aware comparison.**  Here the probe already proves the
> width dependence, which is what makes the text difference causal rather than noise.

### 1.2 The rollback oracle

`test-recurrent-state-depth -m <model>` — Phase A passes `n_rs_seq = 1..5` and fails from **6** (92 failures
total); on gfx1201 and gfx1100 the same test passes 1..7 and fails from 8.  Phase B and C pass everywhere.
So gfx1151 loses ~2 depths of the rollback guarantee *inside* the `n_max <= 7` band.  Treat Phase A's
per-`n_rs_seq` PASS/FAIL boundary as this campaign's second gate (it should move to 8 when this is fixed).

### 1.3 What is already ruled out

| claim | evidence |
|---|---|
| **Ruled out: the r417 replay engine / the #423 fix.** | The **r415** tree (`~/llama.cpp` before the r417 re-cut, still on gfx1151's other checkouts) reads the *identical* per-W hashes and maxdiffs.  The #423 fix is inert: `RS=0` and `RS=from_w` read the same row-0 hashes and the same worst maxdiff |
| **Ruled out: a rollback depth / the arming boundary.** | Same as above — this is the `RS=0` arm |
| **Ruled out: the conv fusion / the GDN replay conv path.** | That was #423's mechanism, it is fixed on this tree, and this defect reads identically before and after |
| **Ruled out: the prefill split.** | `-ub 512` = one ubatch at P=1024 (the whole prefix is one batch); `W` is the *decode* batch and only alters the decode graph |
| **NOT ruled out (prime suspects)** | see §3 |

## 2. Where the box is (state at handover, 2026-12-03)

* `ssh halo`; **gfx1151** ("Radeon 8060S Graphics"), ROCm **10.2** at `/opt/rocm-10.2.0-gfx1151`,
  build script `~/bin/build-llama-rocm` (BUILD_DIR defaults to `build-rocm`, CWD = the source tree).
* `~/llama.cpp` is the delivery checkout.  `~/llama-cpp-rdna-boosts` is a delivery repo copy (it was at
  r415 at handover; `git -C ~/llama-cpp-rdna-boosts pull` after the r417 release).
* **Models**: `Qwen3.5/4B/Q8_0` (this file's arm), `Qwen3.5/9B/Q8_0`, `Qwen3.6/35B-A3B/{Q4_K_M,Q5_K_M,IQ4_NL}`,
  `Qwen3.8/27B/{Q4_K_M,IQ3_S,GQS-RCO-IQ3_S,…}`, `wikitext-2-raw/wiki.test.raw`.  Single device: pin
  `HIP_VISIBLE_DEVICES=0` (the box also enumerates an iGPU as a HIP device — never let a split enumerate it).
* A scratch **r417 candidate** worktree with the #423 fix was built and verified at `~/cand`
  (`git -C ~/llama.cpp worktree list`); delete it once `~/llama.cpp` is on the release tree.
* Build cost: the whole set is ~8-10 min cold on this box; ccache is on (keep it warm —
  `ccache --max-size=30G`).  There is **no per-block build requirement**; one build of the applied set is
  the gate (`AGENTS.md`, *Build the fork*).

## 3. Where to look — ranked hypotheses, each with its first experiment

The boundary is **`W = 6 -> 7`** (row 0 reads one value up to 6 rows, another from 7).  That is one row
*below* `MMVQ_MAX_BATCH_SIZE = 8` and one row below the `Q->ne[1] > 8` WMMA rule, so the first job is to
find which predicate flips exactly between 6 and 7 on **this** arch.  Grep the tree for every width
predicate before measuring anything (`grep -rn "ne\[1\] *[<>=]\+ *[0-9]" ggml/src/ggml-cuda | sort -u` plus
the `ncols`/`n_tokens`/`n_tok` forms), then bisect with the switches below.

**H1 — a decode-band matmul family switch (top).**  `MMVQ_MAX_BATCH_SIZE` / the MMVQ↔MMQ band, or the
`MMVF`/`MMQ-few` dispatch (`ggml/src/ggml-cuda/mmq-few.cu`, `mmvq.cu`).  The delivery already made the
`nwarps`/VDR knobs **band-uniform** for exactly this class (`GREEDY-PURITY.md` §10/§11); an arch-conditional
row may still split at 6/7 (the `mmq-few` variants, `ncols`-dependent `nwarps`, or the Q8_1 quantize-cache
fold's `ncols` gate).  *Experiment:* `GGML_CUDA_DISABLE_FUSION=1`, then the matmul band switches
(`GGML_CUDA_MMB=0`, the MMQ/MMVQ A/B knobs in `ENVIRONMENT.md`/`DIAGNOSTIC.md`), each with the probe; a
switch that makes `RS=0` **PASS** names the family.  Then a kernel census at W=6 vs W=7
(`rocprofv3 --kernel-trace`) — the kernel that only one width runs is the culprit.
**H2 — the GDN kernel's own column split.**  `launch_gated_delta_net` shrinks `num_warps` while
`H*n_seqs*(S_v/(cols_per_warp*num_warps)) < nsm`, where **`nsm` is a device property** (Strix Halo has far
fewer CUs than an R9700).  A different `num_warps` changes the column grouping and the
`warp_reduce_sum<lanes_per_col>` reduction.  *Experiment:* `GGML_CUDA_GDN_CHUNKED=0` (forces the sequential
kernel at every width — if `RS=0` then PASSes, the split/threshold is in the chunked family);
`GGML_CUDA_GDN_CHUNKED_BF16=0`; and a census of `gated_delta_net_cuda<…>` template params per width.  Also
check `ggml_cuda_get_physical_warp_size()` (wave32 vs wave64) and any `S_v / warp_size` split.
**H3 — the FA launcher / tile band.**  `pick_parallel_blocks`, `ggml_cuda_fattn_band_*`, `ncols2`, the
`K->ne[1] >= 4096` band (not reached at P=1024 — say so in the record), and `GGML_CUDA_FA_SPLIT_CONST`.
*Experiment:* `GGML_CUDA_FA_SPLIT_CONST=0` (must DIVERGE on gfx1201 per r400 — use it as a live-control that
your instrument can see this class at all), the `-fa off` arm, and `test-backend-ops -o FLASH_ATTN_EXT` at the
model's head size.
**H4 — the MoE/SSM gate/beta fusion band.**  `ssm_gate_beta_fused_q8_0<8, N>`'s `N` (a template parameter
that moves the reduction grouping) and the `H*n_seqs <= 4` RDNA2 rule in the GDN chunked dispatch.
*Experiment:* the census of `ssm_gate_beta_fused_q8_0<8, N>` between W=6 and W=7, and the `-lv 4` GDN census
lines.
**H5 — a device-table / per-arch row that gfx1151 falls through.**  `mmb_arch_defaults`, the FA per-arch
tables, `GGML_CUDA_DEVICE_ARCHES`, and the per-arch device-table filter.  *Experiment:* compare the `-lv 4`
startup lines for the tables' selected rows on gfx1151 against gfx1201's, and `GGML_CUDA_MMB_ROUTED=0|1` +
`GGML_CUDA_MMB_LOG=1` on the MoE shape.

**The instrument that will end it** is the census: `rocprofv3 --kernel-trace -f csv -o DIR -- <probe>` at
`W=6` and `W=7`, aggregated by `Kernel_Name` — the kernel (or template instantiation) that only one width
runs names the predicate.  `#423` was solved exactly that way (`GREEDY-PURITY.md` §117): the census narrowed
the family and a targeted value dump named the mechanism.

## 4. Definition of done

1. `RS=0` reads `width_purity=PASS (worst maxdiff 0)` at P=8/32/1024 **and** at the 256-cell boundary, on
   the 4B **and** on a 27B or a 35B-A3B (the same arm on a second model, because a near-tie can hide one).
2. `test-recurrent-state-depth` Phase A's PASS boundary moves from `n_rs_seq = 5` to **7** (ideally 15, if
   the cause is the same at depth); Phase B/C stay green.
3. `plain == draft-mtp --spec-draft-n-max 7` on gfx1151 with a **spread-aware** text oracle (and, once the
   probe is pure, on gfx1151's own copy of `gate-spec-purity.sh` — the delivery's gate is coded for a
   3-device box, so a 1-device variant is part of this campaign's tooling work).
4. **No movement on gfx1201 or gfx1100**: the probe still reads worst 0 there, and the MTP four-axis texts
   are unchanged (`GREEDY-PURITY.md` §117's table).  This is the re-base rule: a band predicate must be
   *uniform*, so a fix here must not re-cut the other arches' bands.
5. Records: a `GREEDY-PURITY.md` `§` (next free number at the time), an `INVARIANTS.md` entry with its `rNN`,
   a `WORKLOG.md` entry, the `TODO` #424 row closed, and `patches/README.md`'s note for the block that
   carries the predicate (likely `0005`/`0010`/`0012` — find the block whose files you touch).

## 5. Do not

* **Do not relax the probe or the invariant** ("gfx1151 is a small box, 1.01 is close enough").  A one-vocab-entry
  difference flips a greedy token; that is the whole point of the gate ladder.
* **Do not pin the width or the row count** to make a shape uniform — the fix is that the *predicate* is
  band-uniform, never that W is forced.
* **Do not blame the speculator, the replay engine or the arming boundary** until `RS=0` is pure: §1.3 has
  the evidence, and this trap already cost one campaign (`TODO` #423).
* **Do not treat a single `plain != draft` text as proof** either way (r400): the probe is the oracle.
* **Do not ship a gfx1151-only band** that leaves the other arches' text moved — the band rules are
  cross-arch consistency (`AGENTS.md`, *Scope policy*).

## 6. Getting the tree on this box

`~/llama.cpp` is re-cut to the release tree by the release itself; if it is stale:

```bash
cd ~/llama-cpp-rdna-boosts && git pull
git -C ~/llama.cpp branch -D rdna-boosts && \
  git -C ~/llama.cpp checkout -q $(python3 -c "import json;print(json.load(open('release.json'))['base'])") && \
  bash ~/llama-cpp-rdna-boosts/scripts/apply-all.sh ~/llama.cpp     # strict git am, 19 default blocks
cd ~/llama.cpp && ~/bin/build-llama-rocm                             # ROCm 10.2 gfx1151
```

**The candidate worktree `~/cand`** (r417 + the #423 fix, built 2026-12-03) is what the numbers in §1 were
taken on; the same numbers were reproduced on the r415 tree, so either is a valid starting point.  Remove it
once `~/llama.cpp` carries the release:
`git -C ~/llama.cpp worktree remove --force ~/cand`.

## 7. Reference numbers from the other arches (the target)

| arch | `RS=0` probe (P=1024) | `RS=from_w` | `plain == draft-mtp n7` |
|---|---|---|---|
| gfx1201 (R9700) | PASS, worst 0 | PASS, worst 0 | yes (`02c3e328c0ca` at GGUF level, four-axis table in §117) |
| gfx1100 (7900 XTX) | PASS, worst 0 | PASS (FAIL before #423's fix) | yes (`acbdff298230`), 85.5 -> 147.1 t/s |
| **gfx1151 (this one)** | **FAIL 1.011** | FAIL 1.011 (same numbers) | **no** (`2d33de66e433` vs `671a41dea0f2`) |

`GREEDY-PURITY.md` §117 is the sibling entry (#423, the arming boundary); its records section names every
instrument this campaign reuses.

---

## 8. Outcome (CLOSED, r419, 2026-12-03) — it was one upstream row, not a kernel

**The mechanism.**  `ggml/src/ggml-cuda/mmvq.cu`'s `ggml_cuda_should_use_mmvq()` carried, in the **release base**:

```c
if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
    switch (type) { // tuned on Radeon 8060S (gfx1151)
        case GGML_TYPE_Q8_0:  return ne11 <= 6;
        default:              return ne11 <= MMVQ_MAX_BATCH_SIZE;
    }
}
```

Upstream `c7518dbec` ("MMVQ: Tune ne11 Gate for RDNA3_5", PR #32308) — a **throughput** tuning with no purity check
behind it.  A Q8_0 dense weight therefore ran `mul_mat_vec_q` at `W = 1..6` and `mul_mat_q` (MMQ) from `W = 7`, and
the two are different K-split accumulation orders (`MMQ` tiles the K axis and reduces in another order), so a row's
own logits depend on how many rows share the batch.  That is why the boundary is exactly 6-vs-7 (this handover's
"one row below `MMVQ_MAX_BATCH_SIZE`" reading was right about the location and wrong about the family), why the
magnitude is large (a whole different kernel, not a rounding difference), why it appears on **every** Q8_0 model
(4B hybrid, 27B dense, 35B-A3B MoE) and why gfx1201/gfx1100 are pure: **neither has that row**.

**How it was found (cheaply).**  `grep -n "> 6\|>= 7\|<= 7\|< 7" ggml/src/ggml-cuda/*.cu*` over the whole backend —
the exact 6-vs-7 boundary has only a handful of candidates, and one of them was this row, guarded by
`GGML_CUDA_CC_IS_RDNA3_5(cc)`.  The planned `rocprofv3` census was never needed: a one-line A/B on one build is a
stronger instrument than a kernel trace (the trace would have shown `mul_mat_vec_q` vs `mul_mat_q` and stopped
there).  The lesson for the next campaign of this shape: **grep the boundary first, census second.**

**The fix.**  Uniform band for RDNA3_5: `return ne11 <= MMVQ_MAX_BATCH_SIZE;`, with a comment that a Q8_0 win at 7..8
columns belongs in a band-**uniform** knob (`nwarps`, `rows_per_block` — a row-block decomposition, which leaves each
row's accumulation alone), never in where the family boundary falls.  It is block `0003`'s diff (14 added / 6 removed
lines), kept beside this file as `mmvq-rdna35-dense-band.patch` (the delta against the r417 tree,
`16ab8bc9f -> 58de51f0f`).

**Verification (gfx1151, `ssh halo`, ROCm 10.2; one build, two library variants differing only in that predicate, so
every pair below is same-binary and box-idle).**

| check | pre-fix | fixed |
|---|---|---|
| probe 4B Q8_0, P=1024 flat / 256-cell boundary | FAIL **1.01122** / **0.188655** | **PASS 0 / 0** |
| probe 4B at P=8 / 32 / 3584 (flat + boundary) | — | **PASS 0**, one row-0 hash per arm |
| probe 27B Q8_0 (dense) | FAIL 2.5443 / 0.205616 | **PASS 0 / 0** |
| probe 35B-A3B Q8_0 (MoE) | FAIL 0.796055 / 0.532269 | **PASS 0 / 0** |
| `test-recurrent-state-depth` Phase A pass band | `n_rs_seq` 1..5 (92 FAILs) | **1..7** (80 FAILs, fails from 8) |
| `plain` vs `draft-mtp n_max 7`, 4B, `-n 512` | `2d33de66e433` vs `671a41dea0f2` | **`2d33de66e433` == `2d33de66e433`**, 3/3 runs |
| `gate-spec-purity.sh --devices 0` | **FAIL** (probe 0.187648 / 0.221047 + text arms) | **PASS** (2 manifests, 8 axes, probe q8_0+bf16) |
| `test-backend-ops -o MUL_MAT -p type_a=q8_0` | — | **124/124** vs CPU |

Phase B/C pass in both arms; the Phase A numbers were taken with the **same** binary in both arms (the handover's
92-failure figure had come from the older test binary on that checkout, which is why this file's §1.2 and the original
`TODO` row are still numerically right but were not an A/B).  Note also that `gate-spec-purity.sh` has grown
`--devices`, so the "1-device variant" this campaign planned as tooling work already exists: the gate runs unchanged
on gfx1151 with `--devices 0`.

**It was also slower, so the purity cost nothing** (op level and end-to-end agree):

| arm | MUL_MAT q8_0 `m=4096 k=14336 n=8` | 4B `pp7` | 4B `pp8` | 4B `tg128` | batched B=8 TG | 4B `draft-mtp n7` |
|---|---|---|---|---|---|---|
| pre-fix | 303.2-303.7 us | 258.58 t/s | 293.70 t/s | 44.32 t/s | 250.71 t/s | 75.9 t/s |
| fixed | **286.2-286.5 us (-5.7 %)** | **276.37 (+6.9 %)** | **312.86 (+6.5 %)** | 44.32 (same) | **266.43 (+6.3 %)** | **77.5 (+2.1 %)** |

Upstream's tuning premise does not transfer to this tree: block `0003`'s `MMVQ_PARAMETERS_RDNA3_5` Q8_0 policy is
`nwarps = 2` for the whole band, a different launch from the one the row was tuned against.  `n = 8` is the row's own
tuning width, so this is not a shape-picking contest.

**No movement on the other arches — argued, and the maintainer accepted the argument (2026-12-03).**  The changed
branch is entered only under `GGML_CUDA_CC_IS_RDNA3_5(cc)`; gfx1201 and gfx1100 never evaluate it and their
`ggml_cuda_should_use_mmvq()` answer is identical before and after, so their probe and MTP four-axis texts cannot move.
Both boxes were busy with other work during the closing session, so that run was not measured; the maintainer's ruling
is that the guard is trusted on its own record (a broken one would show up everywhere at once), so **DoD item 4 is
closed on the reachability argument and is not carried as a `TODO`** — `WORKLOG.md` 261203.013.

**DoD status.**  1 done (P=8/32/1024/3584 + boundary, 4B, and both a 27B **and** a 35B-A3B).  2 done (1..5 -> 1..7;
Phase B/C green).  3 done (`plain == draft-mtp n7` with a spread-aware oracle — the plain arm was 4/4 identical — plus
the gate run on 1 device, which needed no new tooling).  4 **done by accepted argument** (the branch is RDNA3_5-guarded; the
maintainer's ruling, 2026-12-03).  5 done (`GREEDY-PURITY.md` §118, `INVARIANTS.md` r419, `WORKLOG.md` 261203.012, `TODO` #424 closed,
`patches/README.md` block `0003`).
